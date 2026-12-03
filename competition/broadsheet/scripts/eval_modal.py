"""Generate Broadsheet and retention predictions on one H200 and grade them on the host.

modal run -m competition.broadsheet.scripts.eval_modal --run-name smoke --arm stock=base \
    --arm B=checkpoints/inkling2-B/checkpoint-20 --limit-dev 2 --limit-ret 4 --max-new-tokens-dev 2 --max-new-tokens-ret 2
"""

import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

import modal

from competition.broadsheet.scripts import eval_general_retention as retention
from competition.broadsheet.scripts.cpu_inkling2_baseline import END_MESSAGE, MODEL, PAD_TOKEN
from competition.broadsheet.scripts.dataset_pipeline.common import canonical_json, read_jsonl, write_json
from competition.broadsheet.scripts.eval_prompts import generate_rows, prepare_prompts
from competition.broadsheet.scripts.run_modal import ROOT, _hf_secret, _prepare_volume, image, volume

app = modal.App("halo-broadsheet-eval")
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
DEV = "dev_predictions.jsonl"
RET = "retention_predictions.jsonl"


def _validate_name(name):
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError("run_name must be a single directory name")


def _validate_sizes(dev_batch_size, ret_batch_size, limit_dev, limit_ret, max_new_tokens_dev, max_new_tokens_ret):
    if min(dev_batch_size, ret_batch_size, max_new_tokens_dev, max_new_tokens_ret) < 1:
        raise ValueError("batch sizes and generation token limits must be positive")
    if any(limit is not None and limit < 0 for limit in (limit_dev, limit_ret)):
        raise ValueError("item limits must be nonnegative")


def _prepare_arms(arms, dev_items, retention_items, *, dtype, use_grouped_gemm):
    from transformers import AutoTokenizer  # noqa: PLC0415 -- Halo image
    from transformers.tokenization_utils_base import TOKENIZER_CONFIG_FILE  # noqa: PLC0415

    from competition.broadsheet.loop_adapter import read_loop_adapter  # noqa: PLC0415

    prepared = {}
    plans = []
    names = set()
    for arm, adapter, run_name in arms:
        _validate_name(run_name)
        if run_name in names:
            raise ValueError(f"Duplicate run name: {run_name}")
        names.add(run_name)
        output = ROOT / "evals" / run_name
        if output.exists():
            raise FileExistsError(output)
        path = None
        if adapter is not None:
            path = (ROOT / adapter).resolve(strict=True)
            path.relative_to(ROOT.resolve())
        # Only share prompt IDs when both arms read the very same tokenizer files.
        source = path if path and (path / TOKENIZER_CONFIG_FILE).is_file() else MODEL
        if source not in prepared:
            tokenizer = AutoTokenizer.from_pretrained(
                source,
                revision=REVISION if source == MODEL else None,
                local_files_only=source != MODEL,
                trust_remote_code=False,
            )
            tokenizer.padding_side = "left"
            tokenizer.pad_token = PAD_TOKEN
            prepared[source] = (
                tokenizer,
                prepare_prompts(tokenizer, dev_items, dev=True),
                prepare_prompts(tokenizer, retention_items, dev=False),
            )
        spec = read_loop_adapter(path) if path else None
        if spec and (spec.base_name, spec.revision) != (MODEL, REVISION):
            raise ValueError(f"{path} is not pinned to {MODEL}@{REVISION}")
        if (
            spec
            and spec.manifest
            and (
                spec.manifest["dtype"] != str(dtype).removeprefix("torch.")
                or spec.manifest["use_grouped_gemm"] != use_grouped_gemm
            )
        ):
            raise ValueError(f"{path} is incompatible with dtype={dtype}, use_grouped_gemm={use_grouped_gemm}")
        plans.append((arm, output, spec, *prepared[source]))
    return plans


def _decoding(model, tokenizer):
    eos = model.generation_config.eos_token_id
    return {
        "use_cache": True,
        "do_sample": False,
        "eos_token_id": [*(eos if isinstance(eos, list) else [eos]), tokenizer.convert_tokens_to_ids(END_MESSAGE)],
        "pad_token_id": tokenizer.pad_token_id,
        "return_dict_in_generate": False,
    }


@app.function(image=image, volumes={ROOT: volume}, gpu="H200", timeout=24 * 3600)
def generate_eval(
    adapter_rel_or_none=None,
    dev_items=(),
    retention_items=(),
    *,
    max_new_tokens_dev=3072,
    max_new_tokens_ret=256,
    temperature=0.0,
    seed=17,
    run_name=None,
    arms=None,
    dev_batch_size=12,
    ret_batch_size=25,
    limit_dev=None,
    limit_ret=None,
):
    import torch  # noqa: PLC0415 -- GPU image only

    from competition.broadsheet.loop_adapter import (  # noqa: PLC0415
        load_adapter_view,
        load_loop_adapter,
        load_pristine_base,
    )

    _validate_sizes(dev_batch_size, ret_batch_size, limit_dev, limit_ret, max_new_tokens_dev, max_new_tokens_ret)
    single = arms is None
    if single:
        run_name = run_name or f"eval-{uuid4().hex}"
        arms = [(run_name, adapter_rel_or_none or None, run_name)]
    elif not arms or adapter_rel_or_none or run_name:
        raise ValueError("Pass arms or a single adapter/run_name")
    volume.reload()
    _prepare_volume()
    options = {"dtype": torch.bfloat16, "use_grouped_gemm": True}
    plans = _prepare_arms(arms, dev_items[:limit_dev], retention_items[:limit_ret], **options)
    modes = {spec.text_only if spec else False for _, _, spec, *_ in plans}
    if len(modes) != 1:
        raise ValueError("All arms must use the same composite or text-only base")
    torch.manual_seed(seed)
    if single and adapter_rel_or_none:
        # The standalone entry also supports saved PEFT configs that cannot share frozen storage.
        resident, warm_tokenizer = load_loop_adapter(
            ROOT / adapter_rel_or_none,
            device="cuda",
            attn_implementation="sdpa",
            **options,
        )
    else:
        resident, warm_tokenizer = load_pristine_base(
            MODEL,
            REVISION,
            device="cuda",
            attn_implementation="sdpa",
            text_only=modes.pop(),
            **options,
        )
    warm_tokenizer.pad_token = PAD_TOKEN
    with torch.inference_mode():
        probe = warm_tokenizer("Hello", return_tensors="pt").to(resident.device)
        resident.generate(**probe, min_new_tokens=2, max_new_tokens=2, **_decoding(resident, warm_tokenizer))

    results = {}
    for index, (arm, output, spec, tokenizer, dev, ret) in enumerate(plans, 1):
        started = monotonic()
        label = f"arm={arm} ({index}/{len(plans)})"
        print(f"{label} starting run={output.name}", flush=True)  # noqa: T201
        model = load_adapter_view(resident, spec, **options) if spec and not single else resident
        print(f"{label} ready elapsed={monotonic() - started:.1f}s", flush=True)  # noqa: T201
        decoding = _decoding(model, tokenizer)
        if temperature > 0:
            # In multi-arm calls the preceding checkpoint must not advance this arm's RNG.
            if not single:
                torch.manual_seed(seed)
            decoding.update(do_sample=True, temperature=temperature, top_p=0.95, top_k=0)
        output.mkdir(parents=True)
        payloads = {}
        for name, prompts, size, limit in (
            (DEV, dev, dev_batch_size, max_new_tokens_dev),
            (RET, ret, ret_batch_size, max_new_tokens_ret),
        ):
            suite = f"{label} suite={name}"
            print(f"{suite} rows={len(prompts)} starting", flush=True)  # noqa: T201
            suite_started = monotonic()
            with torch.inference_mode():
                payload = generate_rows(
                    model,
                    tokenizer,
                    prompts,
                    dev=name == DEV,
                    batch_size=size,
                    limit=limit,
                    decoding=decoding,
                    label=suite,
                )
            with TemporaryDirectory(dir=output) as tmp:
                staged = Path(tmp) / name
                staged.write_text(payload, encoding="utf-8")
                staged.rename(output / name)
            volume.commit()
            payloads[name] = payload
            print(f"{suite} committed elapsed={monotonic() - suite_started:.1f}s", flush=True)  # noqa: T201
        results[output.name] = payloads
        del model
        print(f"{label} finished elapsed={monotonic() - started:.1f}s", flush=True)  # noqa: T201
    return results[run_name] if single else results


def _grade_dev(item, prediction):
    if prediction["id"] != item["id"]:
        raise ValueError(f"unexpected prediction for {item['id']}")
    # The host interpreter owns the renderer dependencies (Pillow); uvx isolates Modal.
    python = shutil.which("python3", path=os.defpath)
    grader = Path(__file__).with_name("grade_broadsheet.py")
    with TemporaryDirectory() as tmp:
        source, response = Path(tmp) / "item.json", Path(tmp) / "completion.txt"
        source.write_text(canonical_json(item), encoding="utf-8")
        response.write_text(prediction["completion"], encoding="utf-8")
        result = subprocess.check_output([python, grader, "--item", source, "--completion", response, "--json"])
    return json.loads(result)


def _grade_run(output, payloads, dev, dataset, adapter, seed):
    output.mkdir(parents=True)
    for name in (DEV, RET):
        (output / name).write_text(payloads[name], encoding="utf-8")
    predictions = read_jsonl(output / DEV)
    if len(predictions) != len(dev):
        raise ValueError("dev prediction count does not match the input")
    # Each task owns a separate grader process and sandbox.
    with ThreadPoolExecutor(max_workers=8) as pool:
        grades = list(pool.map(_grade_dev, dev, predictions))
    metrics = (
        {
            "Mean D": mean(g["D"] for g in grades),
            "Compile rate": mean("pdf_sha256" in g for g in grades),
            "Envelope pass rate": mean(g["reason"] != "envelope" for g in grades),
            "Cap rate": mean(bool(g["caps"]) for g in grades),
            "Token limit rate": mean(row["finish_reason"] == "length" for row in predictions),
        }
        if dev
        else {}
    )
    table = {key: format(value, ".4f" if key == "Mean D" else ".1%") for key, value in metrics.items()}
    report = None
    if dataset:
        results = retention.evaluate(dataset, retention.load_predictions(output / RET, dataset))
        report = retention.score(dataset, results)
        report["accuracy"] = mean(passed for passed, _ in results.values())
        table["Retention overall"] = f"{report['accuracy']:.1%}"
        table.update({f"Retention {skill}": f"{row['pass_rate_pct']:.1f}%" for skill, row in report["skills"].items()})
        table["Broadsheet leakage"] = str(report["leakage"]["count"])
    else:
        table["Retention"] = "skipped"
    write_json(
        output / "summary.json",
        {
            "run_name": output.name,
            "adapter": adapter or None,
            "seed": seed,
            "dev_count": len(dev),
            "dev": metrics,
            "retention": report,
        },
    )
    for label, value in table.items():
        print(f"{label:<22} {value:>8}")  # noqa: T201


def _arm_runs(run_name, adapter, assignments):
    if run_name is not None:
        _validate_name(run_name)
    if not assignments:
        if not run_name:
            raise ValueError("--run-name is required for a single run")
        return [(run_name, adapter or None, run_name)]
    runs = []
    for assignment in assignments:
        arm, sep, path = assignment.partition("=")
        _validate_name(arm)
        if not sep or not path:
            raise ValueError("--arm requires NAME=ADAPTER_REL or NAME=base")
        runs.append((arm, None if path == "base" else path, f"{run_name}-{arm}" if run_name else arm))
    if len({arm for arm, _, _ in runs}) != len(runs):
        raise ValueError("Arm names must be unique")
    return runs


@app.local_entrypoint()
def main(*argv: str):
    """Evaluate --run-name NAME [--adapter PATH] or repeat --arm NAME=PATH (PATH=base for pristine)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", help="Single-run directory, or optional prefix for arm directories")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--adapter")
    selection.add_argument("--arm", metavar="NAME=ADAPTER_REL", action="append")
    parser.add_argument("--dev-path", default="/srv/gward/work/halo-compete/data/sealed_v1/dev.jsonl")
    parser.add_argument("--retention-path", default="/srv/gward/work/halo-compete/data/sealed_v1/retention_eval.jsonl")
    parser.add_argument("--out-dir", type=Path, default=Path("/srv/gward/work/halo-compete/results/evals"))
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--dev-limit", type=int, help="Legacy dev limit (0 means all)")
    limits.add_argument("--limit-dev", type=int)
    parser.add_argument("--limit-ret", type=int)
    parser.add_argument("--dev-batch-size", type=int, default=12)
    parser.add_argument("--ret-batch-size", type=int, default=25)
    parser.add_argument("--max-new-tokens-dev", type=int, default=3072)
    parser.add_argument("--max-new-tokens-ret", type=int, default=256)
    parser.add_argument("--skip-retention", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    arms = _arm_runs(args.run_name, args.adapter, args.arm)
    limit_dev = args.dev_limit or args.limit_dev
    _validate_sizes(
        args.dev_batch_size,
        args.ret_batch_size,
        limit_dev,
        args.limit_ret,
        args.max_new_tokens_dev,
        args.max_new_tokens_ret,
    )
    for _, _, name in arms:
        if (args.out_dir / name).exists():
            raise FileExistsError(args.out_dir / name)
    dev = [{k: row[k] for k in ("id", "mode", "source")} for row in read_jsonl(args.dev_path)[:limit_dev]]
    if (not dev and limit_dev != 0) or len({row["id"] for row in dev}) != len(dev):
        raise ValueError("dev needs at least one item and unique IDs")
    dataset = {}
    ret = []
    if not args.skip_retention and args.limit_ret != 0:
        dataset = retention.load_dataset(args.retention_path)
        # Keep reference answers and grading rules local. Preserve numeric types for the template.
        ret = [
            {k: row[k] for k in ("id", "messages", "tools") if k in row}
            for row in read_jsonl(args.retention_path)[: args.limit_ret]
        ]
        dataset = {row["id"]: dataset[row["id"]] for row in ret}
    selection = {"arms": arms} if args.arm else {"run_name": args.run_name, "adapter_rel_or_none": args.adapter}
    results = generate_eval.with_options(secrets=[_hf_secret()]).remote(
        **selection,
        dev_items=dev,
        retention_items=ret,
        dev_batch_size=args.dev_batch_size,
        ret_batch_size=args.ret_batch_size,
        max_new_tokens_dev=args.max_new_tokens_dev,
        max_new_tokens_ret=args.max_new_tokens_ret,
        seed=args.seed,
    )
    for _, adapter, name in arms:
        print(f"Grading {name}", flush=True)  # noqa: T201
        _grade_run(args.out_dir / name, results[name] if args.arm else results, dev, dataset, adapter, args.seed)
