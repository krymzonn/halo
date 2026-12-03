"""Evaluate pinned Inkling-2-Mini weights on Broadsheet and General Retention."""

import argparse
import json
import math
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from urllib.parse import unquote

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from competition.broadsheet.scripts import eval_general_retention as retention
from competition.broadsheet.scripts.cpu_inkling2_baseline import MODEL
from competition.broadsheet.scripts.dataset_pipeline.common import (
    canonical_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from competition.broadsheet.scripts.eval_prompts import (
    decoding_options,
    generate_rows,
    load_policy_inputs,
    prepare_prompts,
)
from competition.broadsheet.scripts.hf_artifacts import DATA_REVISION, REVISION

PUBLIC_DATASET = "krymzonn/inkling2-broadsheet-v1"
GRADER = Path(__file__).with_name("grade_broadsheet.py")
METRICS = {
    "mean_d": "Mean D",
    "compile_rate": "Compile rate",
    "envelope_pass_rate": "Envelope pass rate",
    "cap_rate": "Cap rate",
    "truncation_rate": "Truncation rate",
    "retention_overall": "Retention overall",
    **{f"retention_{skill}": f"Retention {skill}" for skill in retention.SKILLS},
    "broadsheet_leakage": "Broadsheet leakage",
}


@dataclass(frozen=True)
class HubRef:
    repo_id: str
    revision: str | None


@dataclass
class Arm:
    name: str
    source: str
    path: Path | None
    spec: object
    tokenizer: object
    dev: list
    ret: list


def _hub_ref(value):
    repo, sep, rev = value.partition("@")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or any(
        part in {".", ".."} or "--" in part or ".." in part for part in repo.split("/")
    ):
        raise ValueError(f"Expected a Hub reference org/repo[@revision], got {value!r}")
    if sep and (not rev or "@" in rev or any(char.isspace() for char in rev)):
        raise ValueError(f"Invalid Hub revision in {value!r}")
    return HubRef(repo, rev if sep else None)


def parse_adapter_spec(value):
    """Return None for base, a resolved local directory, or a public Hub reference."""
    if value == "base":
        return None
    path = Path(value).expanduser()
    if path.is_dir() and value:
        return path.resolve()
    if path.exists() or value.startswith((".", "~", "/")):
        raise ValueError(f"Local adapter must be an existing directory: {value}")
    return _hub_ref(value)


def resolve_adapter(adapter):
    if isinstance(adapter, HubRef):
        from huggingface_hub import snapshot_download  # noqa: PLC0415 -- optional for local inputs

        return Path(snapshot_download(adapter.repo_id, revision=adapter.revision, token=False))
    return adapter


def _dataset_file(ref, filename):
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 -- optional for local inputs

    revision = ref.revision or (DATA_REVISION if ref.repo_id == PUBLIC_DATASET else None)
    return Path(hf_hub_download(ref.repo_id, filename, repo_type="dataset", revision=revision, token=False))


def resolve_split(args):
    if args.dataset_repo:
        filename = args.dataset_split
        if not filename.endswith(".jsonl"):
            filename += ".jsonl"
        return _dataset_file(_hub_ref(args.dataset_repo), filename)
    if args.split.startswith("hf://"):
        value = args.split.removeprefix("hf://").removeprefix("datasets/")
        parts = value.split("/", 2)
        if len(parts) != 3:
            raise ValueError("Expected hf://datasets/org/repo[@revision]/path.jsonl")
        repo, name, filename = map(unquote, parts)
        if not filename.endswith(".jsonl") or any(part in {"", ".", ".."} for part in filename.split("/")):
            raise ValueError("Expected hf://datasets/org/repo[@revision]/path.jsonl")
        return _dataset_file(_hub_ref(f"{repo}/{name}"), filename)
    return Path(args.split).expanduser()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Full runs require the isolated Broadsheet grader: Typst 0.15.1, Poppler utilities, "
        "IBM Plex fonts, and Linux Landlock ABI ≥3 and seccomp.",
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--adapter", help="base, a local adapter directory, or public org/repo[@revision]")
    selection.add_argument("--arm", action="append", metavar="NAME=SPEC", help="evaluate arms over one resident base")
    split = parser.add_mutually_exclusive_group(required=True)
    split.add_argument("--split", help="local JSONL or hf://datasets/org/repo[@revision]/path.jsonl")
    split.add_argument("--dataset-repo", help="public dataset org/repo[@revision]")
    parser.add_argument("--dataset-split", help="JSONL split name, e.g. heldout (with --dataset-repo)")
    ret = parser.add_mutually_exclusive_group()
    ret.add_argument("--retention-path", type=Path, default=retention.DEFAULT_DATASET)
    ret.add_argument("--skip-retention", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--dev-batch-size", type=int, default=12)
    parser.add_argument("--ret-batch-size", type=int, default=25)
    parser.add_argument("--max-new-tokens", type=int, default=3072)
    parser.add_argument("--max-new-tokens-ret", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, required=True, help="new or empty output directory")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--limit-ret", type=int)
    parser.add_argument("--font-path", action="append", help="grader font directory (repeatable)")
    parser.add_argument("--toolchain-lock", type=Path, help="require the grader toolchain profile in this JSON")
    parser.add_argument("--dry-run", action="store_true", help="validate inputs and render prompts without weights")
    args = parser.parse_args(argv)
    if (args.dataset_repo is None) != (args.dataset_split is None) or args.dataset_repo == "":
        parser.error("--dataset-repo and --dataset-split must be supplied together")
    if args.dataset_split is not None and not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.jsonl)?", args.dataset_split):
        parser.error("--dataset-split must be a JSONL split name")
    if any(not -(2**63) <= seed < 2**64 for seed in args.seeds) or len({seed % 2**64 for seed in args.seeds}) != len(
        args.seeds
    ):
        parser.error("--seeds must be distinct PyTorch RNG seeds")
    if not math.isfinite(args.temperature) or args.temperature < 0 or not 0 < args.top_p <= 1:
        parser.error("--temperature must be finite and nonnegative; --top-p must be in (0, 1]")
    sizes = (args.dev_batch_size, args.ret_batch_size, args.max_new_tokens, args.max_new_tokens_ret, args.workers)
    if any(size < 1 for size in (*sizes, *(n for n in (args.limit, args.limit_ret) if n is not None))):
        parser.error("batch sizes, token budgets, workers and item limits must be positive")
    if args.skip_retention and args.limit_ret is not None:
        parser.error("--limit-ret requires retention")
    args.arms = {}
    assignments = args.arm or [f"{'base' if args.adapter == 'base' else 'tuned'}={args.adapter}"]
    for assignment in assignments:
        name, sep, value = assignment.partition("=")
        if not sep or not value or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            parser.error("--arm requires NAME=SPEC with a safe output directory name")
        if name in args.arms or (name == "base" and value != "base"):
            parser.error("arm names must be unique and the base arm must use pristine weights")
        if name == "report.json":
            parser.error("arm name report.json is reserved for the evaluation report")
        args.arms[name] = value
    return args


def _inputs(args):
    split = resolve_split(args)
    dev = read_jsonl(split)
    ids = [item.get("id") for item in dev]
    if not ids or any(not isinstance(key, str) or not key.strip() for key in ids) or len(set(ids)) != len(ids):
        raise ValueError("Broadsheet split requires nonempty, unique string IDs")
    dev = dev[: args.limit]
    for item in dev:
        source = item.get("source")
        if not isinstance(source, str) or not source.strip() or "\0" in source:
            raise ValueError(f"Broadsheet item {item['id']!r} requires nonempty source text without NUL")
        item.setdefault("mode", "handbook")
    ret, prompt_items = {}, []
    if not args.skip_retention:
        ret = retention.load_dataset(args.retention_path.expanduser())
        # The scorer preserves decimals; the chat template takes ordinary JSON values.
        prompt_items = read_jsonl(args.retention_path.expanduser())[: args.limit_ret]
        ret = {row["id"]: ret[row["id"]] for row in prompt_items}
    plans = []
    paths = {}
    for name, source in args.arms.items():
        if source not in paths:
            paths[source] = resolve_adapter(parse_adapter_spec(source))
        path = paths[source]
        spec, tokenizer = load_policy_inputs(path, MODEL, REVISION, dtype="bfloat16", use_grouped_gemm=True)
        plans.append(
            Arm(
                name,
                source,
                path,
                spec,
                tokenizer,
                prepare_prompts(tokenizer, dev, dev=True),
                prepare_prompts(tokenizer, prompt_items, dev=False),
            )
        )
    if args.arm and len({arm.spec.text_only if arm.spec else False for arm in plans}) > 1:
        raise ValueError("Resident arms must agree on composite versus text-only base; evaluate these arms separately")
    return split, dev, ret, plans


def _models(plans, *, dtype, resident):
    from competition.broadsheet.loop_adapter import (  # noqa: PLC0415 -- requires the Halo GPU image
        load_adapter_view,
        load_loop_adapter,
        load_pristine_base,
    )

    options = {"device": "cuda", "dtype": dtype, "attn_implementation": "sdpa", "use_grouped_gemm": True}
    if not resident and plans[0].spec:
        model, _ = load_loop_adapter(plans[0].path, **options)
        yield model
        return
    text_only = next((arm.spec.text_only for arm in plans if arm.spec), False)
    base, _ = load_pristine_base(MODEL, REVISION, text_only=text_only, **options)
    for arm in plans:
        yield load_adapter_view(base, arm.spec, dtype=dtype, use_grouped_gemm=True) if arm.spec else base


def _grader_command(args):
    command = [sys.executable, str(GRADER), "--json"]
    for path in args.font_path or ():
        command.extend(["--font-path", path])
    if args.toolchain_lock:
        command.extend(["--toolchain-lock", str(args.toolchain_lock)])
    return command


def _grade_item(command, item, prediction):
    with TemporaryDirectory(prefix="broadsheet-grade-") as tmp:
        source, completion = Path(tmp) / "item.json", Path(tmp) / "completion.txt"
        write_json(source, item)
        completion.write_text(prediction["completion"], encoding="utf-8")
        proc = subprocess.run([*command, "--item", source, "--completion", completion], capture_output=True, text=True)
        if proc.returncode:
            raise ValueError(f"Grader failed for {item['id']!r}: {proc.stderr.strip() or f'exit {proc.returncode}'}")
        grade = json.loads(proc.stdout)
    return {"id": item["id"], **grade}


def _score_run(args, directory, arm, seed, dev, ret):
    predictions = read_jsonl(directory / "predictions.jsonl")
    if [row["id"] for row in predictions] != [item["id"] for item in dev]:
        raise ValueError("Broadsheet prediction IDs differ from the input order")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        grades = list(pool.map(partial(_grade_item, _grader_command(args)), dev, predictions))
    write_jsonl(directory / "grades.jsonl", grades)
    metrics = {
        "mean_d": mean(grade["D"] for grade in grades),
        "compile_rate": mean("pdf_sha256" in grade for grade in grades),
        "envelope_pass_rate": mean(grade["reason"] != "envelope" for grade in grades),
        "cap_rate": mean(bool(grade["caps"]) for grade in grades),
        "truncation_rate": mean(row["finish_reason"] == "length" for row in predictions),
    }
    details = None
    if ret:
        results = retention.evaluate(ret, retention.load_predictions(directory / "retention_predictions.jsonl", ret))
        details = retention.score(ret, results)
        metrics.update(
            retention_overall=mean(passed for passed, _ in results.values()),
            broadsheet_leakage=details["leakage"]["rate_pct"] / 100,
        )
        metrics.update({f"retention_{key}": value["pass_rate_pct"] / 100 for key, value in details["skills"].items()})
    summary = {
        "arm": arm.name,
        "seed": seed,
        "metrics": metrics,
        "dev_count": len(dev),
        "retention_count": len(ret),
        "retention": details,
    }
    write_json(directory / "summary.json", summary)
    return summary


def _mean_metrics(rows):
    return {key: mean(row[key] for row in rows) for key in rows[0]}


def aggregate(runs):
    """Average equally over seeds and compute differences on matched seeds and item sets."""
    baseline = {run["seed"]: run["metrics"] for run in runs.get("base", ())}
    arms = {}
    for name, summaries in runs.items():
        seeds = [run["seed"] for run in summaries]
        if len(set(seeds)) != len(seeds) or (baseline and set(seeds) != baseline.keys()):
            raise ValueError(f"Arm {name!r} requires distinct seeds matching the base arm")
        entry = {"mean": _mean_metrics([run["metrics"] for run in summaries]), "runs": summaries}
        if baseline and name != "base":
            deltas = [
                {
                    "seed": run["seed"],
                    "metrics": {key: value - baseline[run["seed"]][key] for key, value in run["metrics"].items()},
                }
                for run in summaries
            ]
            entry["paired_vs_base"] = {"mean": _mean_metrics([row["metrics"] for row in deltas]), "runs": deltas}
        arms[name] = entry
    return arms


def format_summary(arms, seeds):
    keys = [key for key in METRICS if any(key in arm["mean"] for arm in arms.values())]
    headers = ["Arm", *(METRICS[key] for key in keys)]
    lines = [
        f"Seed(s): {', '.join(map(str, seeds))}. Paired rate deltas are in percentage points (pp).",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---", *("---:" for _ in keys)]) + " |",
    ]
    for name, arm in arms.items():
        values = [f"{arm['mean'][key]:.4f}" if key == "mean_d" else f"{arm['mean'][key]:.1%}" for key in keys]
        lines.append("| " + " | ".join([name, *values]) + " |")
        if comparison := arm.get("paired_vs_base"):
            delta = comparison["mean"]
            values = [f"{delta[key]:+.4f}" if key == "mean_d" else f"{100 * delta[key]:+.1f} pp" for key in keys]
            lines.append("| " + " | ".join([f"{name} vs base", *values]) + " |")
    return "\n".join(lines)


def _seed_batch(torch, seed, suite, batch):
    # Earlier stopping in one arm must not shift another batch's random draws.
    keys = [(prompt.item_id, 0) for prompt in batch]
    digest = sha256(canonical_json([seed, suite, keys]).encode()).digest()
    torch.manual_seed(int.from_bytes(digest[:8]) >> 1)


def _evaluate(args, torch, split, dev, ret, plans, output):
    # An empty completion runs the grader's dependency and sandbox checks without rendering.
    toolchain = _grade_item(_grader_command(args), dev[0], {"completion": ""})["toolchain"]
    split_digest = sha256(split.read_bytes()).hexdigest()
    retention_digest = sha256(args.retention_path.expanduser().read_bytes()).hexdigest() if ret else None
    runs = {}
    models = _models(plans, dtype=torch.bfloat16, resident=bool(args.arm))
    for arm in plans:
        model = next(models)
        decoding = decoding_options(model, arm.tokenizer, args.temperature)
        if args.temperature > 0:
            decoding["top_p"] = args.top_p
        runs[arm.name] = []
        for seed in args.seeds:
            directory = output / arm.name / f"seed-{seed}"
            directory.mkdir(parents=True)
            for prompts, is_dev, size, limit, filename in (
                (arm.dev, True, args.dev_batch_size, args.max_new_tokens, "predictions.jsonl"),
                (arm.ret, False, args.ret_batch_size, args.max_new_tokens_ret, "retention_predictions.jsonl"),
            ):
                with torch.inference_mode():
                    payload = generate_rows(
                        model,
                        arm.tokenizer,
                        prompts,
                        dev=is_dev,
                        batch_size=size,
                        limit=limit,
                        decoding=decoding,
                        label=f"{arm.name}/seed-{seed}/{filename}",
                        progress_stream=sys.stderr,
                        seed_batch=partial(_seed_batch, torch, seed, "broadsheet" if is_dev else "retention"),
                    )
                (directory / filename).write_text(payload, encoding="utf-8")
            runs[arm.name].append(_score_run(args, directory, arm, seed, dev, ret))
        del model
    arms = aggregate(runs)
    write_json(
        output / "report.json",
        {
            "base": {"repo_id": MODEL, "revision": REVISION},
            "adapters": {
                arm.name: {"source": arm.source, "resolved_path": str(arm.path) if arm.path else None} for arm in plans
            },
            "split": {"path": str(split), "sha256": split_digest},
            "retention": {"path": str(args.retention_path), "sha256": retention_digest} if ret else None,
            "settings": {
                key: getattr(args, key)
                for key in (
                    "seeds",
                    "temperature",
                    "top_p",
                    "dev_batch_size",
                    "ret_batch_size",
                    "max_new_tokens",
                    "max_new_tokens_ret",
                    "limit",
                    "limit_ret",
                )
            },
            "toolchain": toolchain,
            "arms": arms,
        },
    )
    return arms


def _run(args, torch, split, dev, ret, plans):
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    # One rename publishes all arms and the report; a concurrent winner's nonempty directory cannot be replaced.
    with TemporaryDirectory(dir=args.out_dir.parent, prefix=".broadsheet-eval-") as scratch:
        output = Path(scratch)
        with torch.random.fork_rng():
            arms = _evaluate(args, torch, split, dev, ret, plans, output)
        output.replace(args.out_dir)
    print(format_summary(arms, args.seeds))  # noqa: T201


def _validate_output(path):
    if path.is_symlink() or (path.exists() and (not path.is_dir() or any(path.iterdir()))):
        raise ValueError(f"--out-dir must be a new or empty directory: {path}")
    for parent in path.parents:
        if parent.exists() and not parent.is_dir():
            raise ValueError(f"--out-dir has a non-directory parent: {parent}")


def main(argv=None):
    args = parse_args(argv)
    try:
        _validate_output(args.out_dir)
        split, dev, ret, plans = _inputs(args)
        if args.dry_run:
            print(f"Validated {len(dev)} Broadsheet and {len(ret)} retention prompts per arm.")  # noqa: T201
            for arm in plans:
                for seed in args.seeds:
                    print(args.out_dir / arm.name / f"seed-{seed}")  # noqa: T201
            print(args.out_dir / "report.json")  # noqa: T201
        else:
            import torch  # noqa: PLC0415 -- GPU weights are only required for a full run

            _run(args, torch, split, dev, ret, plans)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)  # noqa: T201
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
