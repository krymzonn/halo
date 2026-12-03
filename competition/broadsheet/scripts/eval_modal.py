"""Generate Broadsheet and retention predictions on one H200 and grade them on the host."""

import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from uuid import uuid4

import modal

from competition.broadsheet.scripts import eval_general_retention as retention
from competition.broadsheet.scripts.cpu_inkling2_baseline import (
    ASSISTANT_TEXT,
    END_MESSAGE,
    MODEL,
    PAD_TOKEN,
    render_prompt,
)
from competition.broadsheet.scripts.dataset_pipeline.common import canonical_json, read_jsonl, write_json
from competition.broadsheet.scripts.run_modal import ROOT, _hf_secret, _prepare_volume, image, volume

app = modal.App("halo-broadsheet-eval")
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
DEV = "dev_predictions.jsonl"
RET = "retention_predictions.jsonl"


def _validate_name(name):
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError("run_name must be a single directory name")


def _load_model(adapter):
    import torch  # noqa: PLC0415

    from competition.broadsheet.loop_adapter import load_loop_adapter  # noqa: PLC0415
    from halo.distributed.parallelism_config import ParallelismConfig  # noqa: PLC0415
    from halo.model_loading.parallel.loader import load_distributed_model  # noqa: PLC0415

    # Halo selects Inkling relative FlexAttention for prefill and eager for cached decode.
    options = {"attn_implementation": "sdpa", "dtype": torch.bfloat16}
    if adapter:
        path = (ROOT / adapter).resolve(strict=True)
        path.relative_to(ROOT)
        config = json.loads((path / "adapter_config.json").read_text())
        if (config.get("base_model_name_or_path"), config.get("revision")) != (MODEL, REVISION):
            raise ValueError(f"{path} is not pinned to {MODEL}@{REVISION}")
        return load_loop_adapter(path, device="cuda", use_grouped_gemm=True, **options)
    from transformers import AutoTokenizer  # noqa: PLC0415

    pc = ParallelismConfig(world_size=1, gpus_per_node=1, use_grouped_gemm=True)
    model = load_distributed_model(MODEL, pc, revision=REVISION, trust_remote_code=False, **options)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    return model, tokenizer


def _generate_rows(model, tokenizer, items, *, dev, limit, decoding, stops):
    lines = []
    # Left padding lets all responses start at the same column, independently of prompt length.
    for offset in range(0, len(items), 4):
        batch = items[offset : offset + 4]
        prompts = [
            render_prompt(tokenizer, item)
            if dev
            else tokenizer.apply_chat_template(
                item["messages"], tools=item.get("tools"), tokenize=False, reasoning_effort="none"
            )
            + ASSISTANT_TEXT
            for item in batch
        ]
        inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        sequences = model.generate(**inputs, max_new_tokens=limit, **decoding)
        for item, tokens in zip(batch, sequences[:, inputs.input_ids.shape[1] :].tolist(), strict=True):
            end = next((i for i, token in enumerate(tokens) if token in stops), len(tokens))
            text = tokenizer.decode(tokens[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            row = {
                "id": item["id"],
                "completion" if dev else "response": text,
                "finish_reason": "length" if end == len(tokens) else "eos",
            }
            lines.append(canonical_json(row) + "\n")
    return "".join(lines)


@app.function(image=image, volumes={ROOT: volume}, gpu="H200", timeout=3600)
def generate_eval(
    adapter_rel_or_none,
    dev_items,
    retention_items,
    *,
    max_new_tokens_dev=3072,
    max_new_tokens_ret=256,
    temperature=0.0,
    seed=17,
    run_name=None,
):
    import torch  # noqa: PLC0415 -- GPU image only

    run_name = run_name or f"eval-{uuid4().hex}"
    _validate_name(run_name)
    volume.reload()
    _prepare_volume()
    output = ROOT / "evals" / run_name
    if output.exists():
        raise FileExistsError(output)
    torch.manual_seed(seed)
    model, tokenizer = _load_model(adapter_rel_or_none)
    model.eval()
    tokenizer.padding_side = "left"
    tokenizer.pad_token = PAD_TOKEN
    eos = model.generation_config.eos_token_id
    stops = [*(eos if isinstance(eos, list) else [eos]), tokenizer.convert_tokens_to_ids(END_MESSAGE)]
    decoding = {
        "use_cache": True,
        "do_sample": False,
        "eos_token_id": stops,
        "pad_token_id": tokenizer.pad_token_id,
        "return_dict_in_generate": False,
    }
    with torch.inference_mode():
        # Force one prefill and one cached forward before processing either suite.
        probe = tokenizer("Hello", return_tensors="pt").to("cuda")
        model.generate(**probe, min_new_tokens=2, max_new_tokens=2, **decoding)
        if temperature > 0:
            decoding.update(do_sample=True, temperature=temperature, top_p=0.95, top_k=0)
        payloads = {
            name: _generate_rows(model, tokenizer, items, dev=name == DEV, limit=limit, decoding=decoding, stops=stops)
            for name, items, limit in (
                (DEV, dev_items, max_new_tokens_dev),
                (RET, retention_items, max_new_tokens_ret),
            )
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / run_name
        staged.mkdir()
        for name, payload in payloads.items():
            (staged / name).write_text(payload, encoding="utf-8")
        staged.rename(output)
    volume.commit()
    return payloads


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


@app.local_entrypoint()
def main(
    run_name: str,
    adapter: str = "",
    dev_path: str = "/srv/gward/work/halo-compete/data/sealed_v1/dev.jsonl",
    retention_path: str = "/srv/gward/work/halo-compete/data/sealed_v1/retention_eval.jsonl",
    out_dir: str = "/srv/gward/work/halo-compete/results/evals",
    dev_limit: int = 0,
    skip_retention: bool = False,
    seed: int = 17,
):
    _validate_name(run_name)
    if dev_limit < 0:
        raise ValueError("dev_limit must be nonnegative")
    dev = [{k: row[k] for k in ("id", "mode", "source")} for row in read_jsonl(dev_path)[: dev_limit or None]]
    if not dev or len({row["id"] for row in dev}) != len(dev):
        raise ValueError("dev needs at least one item and unique IDs")
    dataset = {} if skip_retention else retention.load_dataset(retention_path)
    # Keep reference answers and grading rules local. Preserve JSON numeric types for the template.
    ret = (
        []
        if skip_retention
        else [{k: row[k] for k in ("id", "messages", "tools") if k in row} for row in read_jsonl(retention_path)]
    )
    output = Path(out_dir) / run_name
    if output.exists():
        raise FileExistsError(output)
    payloads = generate_eval.with_options(secrets=[_hf_secret()]).remote(
        adapter or None, dev, ret, run_name=run_name, seed=seed
    )
    output.mkdir(parents=True)
    for name in (DEV, RET):
        (output / name).write_text(payloads[name], encoding="utf-8")
    predictions = read_jsonl(output / DEV)
    if len(predictions) != len(dev):
        raise ValueError("dev prediction count does not match the input")
    # Each task owns a separate grader process and sandbox.
    with ThreadPoolExecutor(max_workers=8) as pool:
        grades = list(pool.map(_grade_dev, dev, predictions))
    metrics = {
        "Mean D": mean(g["D"] for g in grades),
        "Compile rate": mean("pdf_sha256" in g for g in grades),
        "Envelope pass rate": mean(g["reason"] != "envelope" for g in grades),
        "Cap rate": mean(bool(g["caps"]) for g in grades),
        "Token limit rate": mean(row["finish_reason"] == "length" for row in predictions),
    }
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
            "run_name": run_name,
            "adapter": adapter or None,
            "seed": seed,
            "dev_count": len(dev),
            "dev": metrics,
            "retention": report,
        },
    )
    for label, value in table.items():
        print(f"{label:<22} {value:>8}")  # noqa: T201
