#!/usr/bin/env python3
# ruff: noqa: T201 -- CLI results and progress
"""Evaluate pinned Mini or regrade saved Cohort-3 predictions offline."""

import argparse
import hashlib
import json
import math
import os
import re
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import monotonic

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from competition.broadsheet.scripts import eval_general_retention as general  # noqa: E402
from competition.broadsheet.scripts import eval_prompts  # noqa: E402
from competition.broadsheet.scripts import eval_std_retention_200 as standard  # noqa: E402
from competition.broadsheet.scripts import run_tersheet_v3_full as full  # noqa: E402
from competition.broadsheet.scripts.broadsheet.worker import InfraError  # noqa: E402
from competition.broadsheet.scripts.eval_std_retention_200 import MODEL_ROLE, TEXT, native_response  # noqa: E402
from competition.broadsheet.scripts.hf_artifacts import MODEL, REVISION, file_sha256  # noqa: E402
from competition.broadsheet.scripts.score_cohort3_sheets import pinned_renderer, score_sheets  # noqa: E402

PROMPT = Path(__file__).resolve().parents[1] / "prompts/tersheet/v0.3.5.kos"
END_TURN = "<|content_model_end_sampling|>"
RETENTION = "std_retention_200"
SHEET_BATCH = 8
BATCH_SIZES = {"tersheet": SHEET_BATCH, RETENTION: 32}
SEEDS = (17, 42, 73)
TEMPERATURE = 0.7
SHEET_LIMIT, RETENTION_LIMIT = 3072, 1024
SHEETS_FILE, RETENTION_FILE = "eval_48.jsonl", f"{RETENTION}.jsonl"
SEED_SECONDS = 2 * 60 * 60
SHEETS_SHA = "8214db741a7b42cb8e0de1841c9572594ffb5de7370971917ae4a4cc3f717491"
RETENTION_SHA = "ed1366631bb43a3ca3a2a28966aa61c84248b511aa7e8ba0cf7ac642efc12b43"
PROMPT_SHA = "ee956ea5acaac847b0ba47990a3b2673c93134be92e6bd290ff7211ca523ad4c"


def verify_eval_inputs(sheets, retention, prompt, *, fresh=False):
    for path, digest in ((retention, RETENTION_SHA), (prompt, PROMPT_SHA)):
        if file_sha256(path) != digest:
            raise ValueError(f"Frozen evaluation input differs: {path.name}")
    digest = file_sha256(sheets)
    if fresh:
        print(f"[eval] fresh tersheet sha256={digest}", file=sys.stderr, flush=True)
    elif digest != SHEETS_SHA:
        raise ValueError(f"Frozen evaluation input differs: {sheets.name}; use --fresh-tersheet for new sources")
    return digest


def load_sheets(path, system, *, fresh=False):
    rows = {}
    for line, row in general.read_jsonl(path):
        key = row["id"]
        if key in rows:
            raise ValueError(f"Duplicate sheet id: {key}")
        if fresh:
            # Extra metadata must not replace the pinned prompt or enable tool decoding.
            row = {k: row[k] for k in ("id", "title", "source", "band") if k in row}
        if "messages" not in row:
            if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("title", "source")):
                raise ValueError(f"{path}:{line}: expected nonempty title and source strings")
            row["messages"] = [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Source: Wikipedia, {row['title']}\n\n{row['source']}"},
            ]
        if not row["messages"] or row["messages"][-1]["role"] != "user":
            raise ValueError(f"Expected a sheet prompt ending in a user turn: {key}")
        rows[key] = row
    if not rows:
        raise ValueError("Empty tersheet dataset")
    return rows


@dataclass(frozen=True)
class Input:
    item_id: str
    input_ids: list
    native: bool


def prepare(tokenizer, items):
    prompts = []
    for key, row in items.items():
        if row.get("reasoning_effort", "none") != "none":
            raise ValueError(f"Unexpected reasoning_effort on {key}")
        native = bool(row.get("tools"))
        text = tokenizer.apply_chat_template(
            eval_prompts.canonicalize_messages(row["messages"]),
            tools=row.get("tools", []),
            tokenize=False,
            reasoning_effort="none",
            add_generation_prompt=False,
        )
        # The Mini template emits no assistant prefix itself. For tools the model
        # must be free to choose content_text *or* a name and invocation channel.
        prefix = MODEL_ROLE if native else MODEL_ROLE + TEXT
        prompts.append(Input(key, tokenizer.encode(text + prefix, add_special_tokens=False), native))
    return prompts


def telemetry_context(model):
    from competition.broadsheet.scripts.routing_telemetry import RoutingTelemetry  # noqa: PLC0415 -- generation only
    from halo.models.introspection.module_tree import backbone_with_layers  # noqa: PLC0415 -- generation only

    config = backbone_with_layers(model).config
    return RoutingTelemetry(model, num_visits=config.loop_num_passes, all_layers=True)


def snapshot(monitor):
    data = monitor.to_dict()
    n = monitor.num_visits
    # Align the final pass across stock (P0/P1/P2) and expanded (P0/P1a/P1b/P1c/P2).
    experts = monitor.counts.size(-1)

    def visits(indices):
        view = {
            "cache_offsets": [monitor.offsets[i] if i is not None else None for i in indices],
            "counts": [[layer[i] if i is not None else [0] * experts for i in indices] for layer in data["counts"]],
        }
        for field, sites in (("irou", (11, 14, 15, 16, 17)), ("sink_mass", (11, 17))):
            measured = data[field]
            view[field] = dict.fromkeys(map(str, sites))
            for key, stats in measured.items():
                view[field][key] = [stats[i] if i is not None else None for i in indices]
        return view

    indices = [*range(min(n - 1, 4)), *([None] * max(5 - n, 0)), n - 1]
    report = {"top_k": data["top_k"], **visits(indices)}
    if n > 5:
        report["additional_middle_visits"] = visits(range(4, n - 1))
    return report


def jsonl_bytes(rows):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode()


def atomic_write(path, payload):
    """Publish a flushed file by renaming a sibling on the same filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    try:
        with pending.open("wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def generate(
    model,
    tokenizer,
    prompts,
    *,
    seed,
    temperature,
    limit,
    sheets,
    telemetry,
    batch_size=None,
    deadline=None,
    checkpoint_path=None,
):
    """Decode in fixed batches. Reuse a checkpoint only with the same model, inputs and decoding settings."""
    import torch  # noqa: PLC0415 -- optional for saved prediction scoring

    name = "tersheet" if sheets else RETENTION
    if batch_size is None:
        batch_size = BATCH_SIZES[name]
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    tokenizer.padding_side = "left"
    text_options = dict(eval_prompts.decoding_options(model, tokenizer, temperature=temperature), logits_to_keep=1)
    if deadline is not None:
        from transformers import StoppingCriteriaList  # noqa: PLC0415 -- generation only

        def check_time(*args, **kwargs):
            if monotonic() >= deadline:
                raise TimeoutError(f"Cohort-3 evaluation deadline reached in {name}, seed={seed}")
            return False

        text_options["stopping_criteria"] = StoppingCriteriaList([check_time])
    # end_message delimits individual invocations; stopping there loses the second call.
    turn_stop = tokenizer.convert_tokens_to_ids(END_TURN)
    if turn_stop is None or turn_stop == tokenizer.unk_token_id:
        raise ValueError("Missing Mini end-of-turn token")
    native_options = dict(text_options, eos_token_id=[turn_stop])
    batches = []
    for native in (False, True):
        group = sorted(
            (i for i, p in enumerate(prompts) if p.native == native), key=lambda i: len(prompts[i].input_ids)
        )
        batches.extend(group[start : start + batch_size] for start in range(0, len(group), batch_size))
    predictions = [None] * len(prompts)
    completed = set()
    saved = b""
    response_key = "completion" if sheets else "response"
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        by_id = {p.item_id: i for i, p in enumerate(prompts)}
        if len(by_id) != len(prompts):
            raise ValueError("Checkpointed generation requires unique item IDs")
        if checkpoint_path.exists():
            for line, row in general.read_jsonl(checkpoint_path):
                index = by_id.get(row["id"])
                if (
                    index is None
                    or predictions[index] is not None
                    or row.keys() != {"id", response_key, "token_ids", "finish_reason"}
                ):
                    raise ValueError(f"{checkpoint_path}:{line}: unexpected or duplicate checkpoint prediction")
                predictions[index] = row
            for number, indices in enumerate(batches, 1):
                present = sum(predictions[i] is not None for i in indices)
                if present == len(indices):
                    completed.add(number)
                elif present:
                    raise ValueError(f"{checkpoint_path}: incomplete {name} batch {number}")
            saved = checkpoint_path.read_bytes()
            if saved and not saved.endswith(b"\n"):
                saved += b"\n"
    if completed:
        scope = "; routing telemetry covers only newly run batches" if telemetry else ""
        print(
            f"[eval] {name} seed={seed}: resuming with {len(completed)}/{len(batches)} saved batches{scope}",
            file=sys.stderr,
            flush=True,
        )

    started = monotonic()
    done = sum(len(batches[n - 1]) for n in completed)
    ran = 0
    with torch.inference_mode(), telemetry_context(model) if telemetry else nullcontext() as monitor:
        for number, indices in enumerate(batches, 1):
            if number in completed:
                continue
            if deadline is not None:
                check_time()
            batch = [prompts[i] for i in indices]
            first = batch[0]
            label = f"[eval] {name} batch {number}/{len(batches)}"
            print(f"{label} starting size={len(batch)} native={first.native} seed={seed}", file=sys.stderr, flush=True)
            seed_bytes = hashlib.sha256(f"{seed}:{number}:{first.item_id}".encode()).digest()
            torch.manual_seed(int.from_bytes(seed_bytes[:8], "big"))
            _, outputs = eval_prompts.generate_batch(
                model, tokenizer, batch, limit=limit, decoding=native_options if first.native else text_options
            )
            for i, (text, ids, stop) in zip(indices, outputs, strict=True):
                if first.native:
                    text = native_response(text) if stop is not None else MODEL_ROLE + text
                predictions[i] = {
                    "id": prompts[i].item_id,
                    response_key: text,
                    "token_ids": ids,
                    "finish_reason": "eos" if stop is not None else "length",
                }
            if checkpoint_path is not None:
                # Replace the small JSONL atomically so an interruption cannot expose half a batch.
                saved += jsonl_bytes(predictions[i] for i in indices)
                atomic_write(checkpoint_path, saved)
            done += len(batch)
            ran += 1
            elapsed = monotonic() - started
            eta = elapsed / ran * (len(batches) - len(completed) - ran)
            print(
                f"{label} ({done}/{len(prompts)}) elapsed={elapsed:.1f}s eta={eta:.1f}s", file=sys.stderr, flush=True
            )
    routing = snapshot(monitor) if telemetry else None
    if routing is not None and completed:
        routing["batch_coverage"] = {"new": ran, "total": len(batches)}
    return predictions, routing


def save_json(path, data, *, indent=None):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=indent, allow_nan=False) + "\n", encoding="utf8")


def score_retention(path, items):
    return standard.evaluate(items, general.load_predictions(path, items))


def run_seed(
    model,
    tokenizer,
    prompts,
    sheets_by_id,
    retention,
    out,
    *,
    seed,
    temperature,
    limits,
    telemetry,
    renderer,
    batch_sizes=BATCH_SIZES,
):
    out.mkdir(parents=True, exist_ok=False)
    report = {}
    started = monotonic()
    deadline = started + SEED_SECONDS
    for suite in ("tersheet", RETENTION):
        sheets = suite == "tersheet"
        checkpoint = out / f"{suite}.partial.jsonl"
        predictions, counts = generate(
            model,
            tokenizer,
            prompts[suite],
            sheets=sheets,
            seed=seed,
            temperature=temperature,
            limit=limits[suite],
            telemetry=telemetry,
            batch_size=batch_sizes[suite],
            deadline=deadline,
            checkpoint_path=checkpoint,
        )
        path = out / f"{suite}.jsonl"
        atomic_write(path, jsonl_bytes(predictions))
        telemetry_file = None
        if counts is not None:
            telemetry_file = f"{suite}.routing.json"
            save_json(out / telemetry_file, counts)
        checkpoint.unlink(missing_ok=True)
        if sheets:
            grades = score_sheets(path, sheets_by_id, out / "assessment", renderer=renderer)
        else:
            results = score_retention(path, retention)
            grades = standard.score(retention, results)
        report[suite] = {"predictions": path.name, "telemetry": telemetry_file, "grade": grades}
    full.check_deadline(deadline)
    report["elapsed_seconds"] = monotonic() - started
    return report, results


def across_seeds(reports):
    grades = [r[RETENTION]["grade"] for r in reports]
    sheets = [r["tersheet"]["grade"] for r in reports]
    return {
        "mean_retention_pct": mean(g["overall"]["pass_rate_pct"] for g in grades),
        "mean_skill_pct": {s: mean(g["skills"][s]["pass_rate_pct"] for g in grades) for s in general.SKILLS},
        "leaking_responses": sum(g["leakage"]["count"] for g in grades),
        "retention_responses": sum(g["overall"]["total"] for g in grades),
        **{metric: sum(g[metric] for g in sheets) for metric in ("strict", "clean", "valid")},
        "sheet_responses": sum(g["total"] for g in sheets),
    }


def add_batch_arguments(parser):
    parser.add_argument("--tersheet-batch-size", type=int, default=SHEET_BATCH)
    parser.add_argument("--retention-batch-size", type=int, default=BATCH_SIZES[RETENTION])


def batch_sizes_from(args, parser):
    if min(args.tersheet_batch_size, args.retention_batch_size) < 1:
        parser.error("batch sizes must be positive")
    return {"tersheet": args.tersheet_batch_size, RETENTION: args.retention_batch_size}


def main(argv=None, *, single=False):
    argv = list(sys.argv[1:] if argv is None else argv)
    single = single or "--eval-only" in argv
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--eval-only", action="store_true", help="run one model and seed with judge defaults")
    parser.add_argument("--score-dir", type=Path, help="regrade a directory containing both saved prediction JSONLs")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--tersheet", "--tersheet-eval", type=Path, help="frozen eval_48.jsonl")
    sources.add_argument("--fresh-tersheet", type=Path, help="new JSONL rows with id, title and source")
    parser.add_argument("--system-prompt", type=Path, default=PROMPT, help="contract for raw Wikipedia source rows")
    parser.add_argument("--retention", type=Path, help="frozen std_retention_200.jsonl")
    parser.add_argument("--data-repo", help="public Hub dataset for frozen evaluation files")
    parser.add_argument("--data-revision", help="full dataset commit SHA")
    adapter = parser.add_mutually_exclusive_group()
    adapter.add_argument("--adapter", type=Path, help="local Halo checkpoint")
    adapter.add_argument("--adapter-repo", help="public Hub repository containing an unmerged Halo checkpoint")
    parser.add_argument("--adapter-revision", help="full commit SHA for --adapter-repo")
    parser.add_argument("--skip-stock", action="store_true", help="evaluate the adapter alone")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, help="run only this seed")
    seeds.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--cache-dir", type=Path, help="external Hugging Face Hub cache")
    parser.add_argument(
        "--fetch",
        action=argparse.BooleanOptionalAction,
        default=single,
        help="fetch the pinned public base anonymously",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="new output directory")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda", help="CPU is for eager fixtures only")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE, help="0 selects greedy decoding")
    parser.add_argument("--tersheet-limit", type=int, default=SHEET_LIMIT)
    parser.add_argument("--retention-limit", type=int, default=RETENTION_LIMIT)
    parser.add_argument("--allow-root", action="store_true", help="permit container grading on restricted kernels")
    parser.add_argument("--telemetry", action=argparse.BooleanOptionalAction, default=not single)
    parser.add_argument(
        "--font-dir", type=Path, required=True, help="directory containing the pinned Cohort-3 font pack"
    )
    parser.add_argument("--figure-mono-font", type=Path, help="pinned DejaVuSansMono.ttf if absent from system fonts")
    add_batch_arguments(parser)
    args = parser.parse_args(argv)
    args.seeds = [args.seed] if args.seed is not None else (args.seeds or ([42] if single else list(SEEDS)))
    batch_sizes = batch_sizes_from(args, parser)
    if (
        len(set(args.seeds)) != len(args.seeds)
        or not math.isfinite(args.temperature)
        or args.temperature < 0
        or min(args.tersheet_limit, args.retention_limit) < 1
    ):
        parser.error("Require unique seeds, finite nonnegative temperature, and positive token budgets")
    if args.out_dir.exists():
        parser.error("--out-dir must be a new directory")
    if args.out_dir.resolve().is_relative_to(full.HALO):
        parser.error("--out-dir must be outside the submitted checkout")
    has_adapter = args.adapter is not None or args.adapter_repo is not None
    if bool(args.adapter_repo) != bool(args.adapter_revision) or (
        args.adapter_revision and not re.fullmatch(r"[0-9a-f]{40}", args.adapter_revision)
    ):
        parser.error("--adapter-repo and a full --adapter-revision commit SHA are required together")
    if args.score_dir and has_adapter:
        parser.error("--score-dir and adapter options are mutually exclusive")
    if args.skip_stock and not has_adapter:
        parser.error("--skip-stock requires --adapter or --adapter-repo")
    if single and (args.score_dir or len(args.seeds) != 1):
        parser.error("--eval-only runs inference for exactly one seed")
    args.skip_stock = args.skip_stock or (single and has_adapter)
    if args.score_dir and args.out_dir.resolve().is_relative_to(args.score_dir.resolve()):
        parser.error("--out-dir must be outside --score-dir")
    if args.data_repo:
        if args.tersheet or args.retention:
            parser.error("--data-repo supplies the frozen files; use --fresh-tersheet to replace the sheets")
    elif args.data_revision or not args.retention or not (args.tersheet or args.fresh_tersheet):
        parser.error("provide --data-repo and --data-revision or local sheet and retention paths")
    try:
        fresh = args.fresh_tersheet is not None
        if args.data_repo:
            files = [RETENTION_FILE] if fresh else [SHEETS_FILE, RETENTION_FILE]
            data = fetch_public_files(args.data_repo, args.data_revision, args.cache_dir, files, repo_type="dataset")
            args.retention = data / RETENTION_FILE
            args.tersheet = data / SHEETS_FILE
        if fresh:
            args.tersheet = args.fresh_tersheet
        args.sheet_sha256 = verify_eval_inputs(args.tersheet, args.retention, args.system_prompt, fresh=fresh)
        items = general.load_dataset(args.retention)
        sheets = load_sheets(args.tersheet, args.system_prompt.read_text(encoding="utf-8"), fresh=fresh)
        with pinned_renderer(args.font_dir, args.figure_mono_font, allow_root=args.allow_root) as renderer:
            if args.score_dir:
                results = score_retention(args.score_dir / f"{RETENTION}.jsonl", items)
                report = {
                    "sha256": {"tersheet": args.sheet_sha256, RETENTION: RETENTION_SHA, "system_prompt": PROMPT_SHA},
                    "tersheet": score_sheets(
                        args.score_dir / "tersheet.jsonl",
                        sheets,
                        args.out_dir / "assessment",
                        renderer=renderer,
                    ),
                    RETENTION: standard.score(items, results),
                }
                save_json(args.out_dir / "summary.json", report, indent=2)
                print(json.dumps(report, allow_nan=False))
            else:
                run_generation(args, batch_sizes, sheets, items, renderer)
    except (InfraError, ValueError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


def fetch_public_files(repo_id, revision, cache_dir, files, *, repo_type):
    if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"Expected a full {repo_type} commit SHA")
    from huggingface_hub import constants, snapshot_download  # noqa: PLC0415 -- optional Hub fetch

    cache = Path(cache_dir or constants.HF_HUB_CACHE).expanduser().resolve()
    if cache.is_relative_to(full.HALO):
        raise ValueError("Use a Hub cache outside the submitted checkout")
    snapshot = Path(
        snapshot_download(
            repo_id,
            repo_type=repo_type,
            revision=revision,
            token=False,
            endpoint="https://huggingface.co",
            cache_dir=cache,
            allow_patterns=files,
        )
    )
    if snapshot.name != revision:
        raise ValueError(f"Hub returned an unexpected {repo_type} revision")
    return snapshot


def run_generation(args, batch_sizes, sheets, items, renderer):
    from competition.broadsheet.loop_adapter import read_loop_adapter  # noqa: PLC0415 -- optional for saved scores

    adapter_path = args.adapter
    if args.adapter_repo:
        adapter_path = fetch_public_files(
            args.adapter_repo,
            args.adapter_revision,
            args.cache_dir,
            ["adapter_config.json", "adapter_model.safetensors", "router_design.json"],
            repo_type="model",
        )
    spec = read_loop_adapter(adapter_path) if adapter_path else None
    if spec and (spec.base_name, spec.revision) != (MODEL, REVISION):
        raise ValueError("Checkpoint must be pinned to the same stock Mini revision")
    with full.offline_base(args.cache_dir, fetch=args.fetch):
        evaluate_models(args, batch_sizes, sheets, items, renderer, spec)


def evaluate_models(args, batch_sizes, sheets, items, renderer, spec):
    import torch  # noqa: PLC0415 -- optional for saved prediction scoring

    from competition.broadsheet.loop_adapter import (  # noqa: PLC0415 -- optional for saved prediction scoring
        load_adapter_view,
        load_pristine_base,
    )

    manifest = spec.manifest if spec and spec.manifest else {}
    dtype = manifest.get("dtype", "float32" if args.device == "cpu" else "bfloat16")
    grouped = manifest.get("use_grouped_gemm", args.device == "cuda")
    attention = manifest.get("attn_implementation", "eager" if args.device == "cpu" else "sdpa")
    options = {"dtype": getattr(torch, dtype), "use_grouped_gemm": grouped}
    base, tokenizer = load_pristine_base(
        MODEL,
        REVISION,
        text_only=bool(spec and spec.text_only),
        device=args.device,
        attn_implementation=attention,
        **options,
    )
    tokenizer.pad_token = "<|endoftext|>"
    prompts = {"tersheet": prepare(tokenizer, sheets), RETENTION: prepare(tokenizer, items)}
    limits = {"tersheet": args.tersheet_limit, RETENTION: args.retention_limit}
    args.out_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "base": MODEL,
        "revision": REVISION,
        "adapter": (args.adapter_repo or spec.path.name) if spec else None,
        "adapter_revision": args.adapter_revision,
        "adapter_manifest": {k: v for k, v in manifest.items() if "sha256" in k or k == "schema"},
        "seeds": args.seeds,
        "temperature": args.temperature,
        "token_limits": limits,
        "dtype": dtype,
        "use_grouped_gemm": grouped,
        "attn_implementation": attention,
        "device": args.device,
        "reasoning_effort": "none",
        "batch_sizes": batch_sizes,
        "fresh_tersheet": args.fresh_tersheet is not None,
        "sha256": {"tersheet": args.sheet_sha256, RETENTION: RETENTION_SHA, "system_prompt": PROMPT_SHA},
        "across_seeds": {},
        "runs": {},
    }
    stock = {}
    arms = ("adapter",) if args.skip_stock else ("stock", "adapter") if spec else ("stock",)
    for arm in arms:
        model = base if arm == "stock" else load_adapter_view(base, spec, **options)
        for seed in args.seeds:
            directory = f"{arm}/seed-{seed}"
            report, results = run_seed(
                model.eval(),
                tokenizer,
                prompts,
                sheets,
                items,
                args.out_dir / directory,
                seed=seed,
                temperature=args.temperature,
                limits=limits,
                telemetry=args.telemetry,
                renderer=renderer,
                batch_sizes=batch_sizes,
            )
            if arm == "stock":
                stock[seed] = results
            elif seed in stock:
                comparison = standard.compare(items, stock[seed], results)
                report[RETENTION]["vs_stock"] = {
                    k: comparison[k] for k in ("paired", "paired_overall", "gate", "leakage_delta_pp")
                }
            summary["runs"][directory] = report
        summary["across_seeds"][arm] = across_seeds([summary["runs"][f"{arm}/seed-{s}"] for s in args.seeds])
    save_json(args.out_dir / "summary.json", summary, indent=2)
    print(json.dumps({"report": str(args.out_dir / "summary.json"), "runs": len(summary["runs"])}))


if __name__ == "__main__":
    main()
