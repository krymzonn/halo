"""Resident Inkling generation on mounted HF Jobs inputs, with replayable prediction shards."""

import hashlib
import json
import math
import os
import shutil
from dataclasses import dataclass
from functools import partial
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from competition.broadsheet.scripts.cpu_inkling2_baseline import PAD_TOKEN
from competition.broadsheet.scripts.dataset_pipeline.common import canonical_json, prompt_for, sha256
from competition.broadsheet.scripts.eval_prompts import (
    decoding_options,
    generate_batch,
    load_policy_inputs,
    prepare_prompts,
)
from competition.broadsheet.scripts.hf_artifacts import (
    DATA_REVISION,
    MODEL,
    REVISION,
    SEALED,
    checkpoint_source,
    file_sha256,
    job_metadata,
    materialize_checkpoint,
    publish_files,
    run_dir,
    safe_name,
    verified_manifest,
)


@dataclass
class Suite:
    name: str
    items: list
    sha256: str
    batch_size: int
    limit: int
    retention: bool = False
    pinned: bool = False
    fresh_manifest_sha256: str | None = None


def parse_arms(tokens):
    """Return ordered {label: checkpoint spec or None} for names and NAME=SPEC assignments."""
    arms = {}
    for token in tokens:
        for assignment in token.split(","):
            name, sep, spec = assignment.strip().partition("=")
            safe_name(name)
            if name in arms or (sep and not spec):
                raise ValueError(f"Duplicate or incomplete arm assignment: {assignment!r}")
            spec = spec if sep else name
            if name == "base" and spec != "base":
                raise ValueError("The base arm must use pristine weights")
            arms[name] = None if spec == "base" else spec
    if not arms:
        raise ValueError("Select at least one arm")
    return arms


def load_suite(args, name):
    """Verify the mounted split and project only fields allowed in generation prompts."""
    expected = None
    manifest_hash = None
    retention = name == "retention"
    grpo = name == "grpo"
    fresh = name == "fresh"
    custom = False
    if name == "fresh":
        if args.fresh is None:
            raise ValueError("The fresh split requires --fresh")
        path = Path(args.fresh)
        raw_manifest = path.with_name(path.name + ".manifest.json").read_bytes()
        manifest_hash = hashlib.sha256(raw_manifest).hexdigest()
        manifest = json.loads(raw_manifest)
        if manifest["status"] != "complete" or manifest["overlap_scope"] != "frozen-index-and-run":
            raise ValueError("Fresh items require a completed generator manifest checked against the frozen index")
        expected = manifest["output_sha256"]
        if str(manifest["seed"]) in {str(seed) for seed in args.seeds}:
            raise ValueError("The fresh item nonce must differ from the decoding seeds")
    elif name in SEALED:
        filename, expected = SEALED[name]
        path = args.sealed_dir / filename
    else:
        path = Path(name)
        if path.suffix != ".jsonl" or not path.is_file():
            raise ValueError(f"Unknown evaluation split or JSONL path: {name}")
        name = safe_name(path.stem)
        custom = True
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"{path} does not match its pinned digest")
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    ids = [row["id"] for row in rows]
    if not ids or len(set(ids)) != len(ids) or any(not isinstance(key, str) or not key for key in ids):
        raise ValueError(f"{name} requires nonempty unique item IDs")
    if not custom and not retention and any(row["partition"] != name for row in rows):
        raise ValueError(f"Mixed partitions in {path}")
    if fresh and (
        manifest["accepted_count"] != len(rows)
        or manifest["requested_count"] != len(rows)
        or [item["id"] for item in manifest["items"]] != ids
    ):
        raise ValueError("Fresh generator manifest does not match the item count and order")
    if retention:
        items = [{k: row[k] for k in ("id", "messages", "tools") if k in row} for row in rows[: args.limit_ret]]
        size, limit = args.ret_batch_size, args.max_new_tokens_ret
    else:
        if grpo:
            size, limit = args.batch_size, args.max_new_tokens
        else:
            rows = rows[: args.limit_dev]
            size, limit = args.dev_batch_size, args.max_new_tokens_dev
        items = [{k: row[k] for k in ("id", "mode", "source")} for row in rows]
    return Suite(name, items, digest, size, limit, retention, not custom and not fresh, manifest_hash)


def _tree_hash(path):
    files = {}
    for file in sorted(path.rglob("*")):
        if file.is_file():
            files[file.relative_to(path).as_posix()] = file_sha256(file)
    return sha256(canonical_json(files))


def _checkpoint(args, spec, destination):
    if spec is None:
        return None, None
    source = checkpoint_source(args, spec)
    if source.is_dir() and (source / "adapter_config.json").is_file():
        return source, _tree_hash(source)
    if destination.exists():
        digest = _tree_hash(destination)
        with TemporaryDirectory(dir=destination.parent) as tmp:
            restored = materialize_checkpoint(source, Path(tmp) / "checkpoint")
            if _tree_hash(restored) != digest:
                raise ValueError(f"Existing staged checkpoint differs from {source}: {destination}")
        return destination, digest
    path = materialize_checkpoint(source, destination)
    return path, _tree_hash(path)


class Resident:
    """Own one warmed base and create independent, unmerged adapter views on demand."""

    def __init__(self):
        import torch  # noqa: PLC0415 -- GPU worker

        self.torch = torch
        self.options = {"dtype": torch.bfloat16, "use_grouped_gemm": True}
        self.base = None

    def policy(self, spec, *, standalone):
        from competition.broadsheet.loop_adapter import (  # noqa: PLC0415
            load_adapter_view,
            load_loop_adapter,
            load_pristine_base,
        )

        options = {"device": "cuda", "attn_implementation": "sdpa", **self.options}
        if standalone:
            model, _ = load_loop_adapter(spec.path, **options)
            return model
        text_only = spec.text_only if spec else False
        if self.base is None:
            self.base, warm_tokenizer = load_pristine_base(MODEL, REVISION, text_only=text_only, **options)
            warm_tokenizer.pad_token = PAD_TOKEN
            with self.torch.inference_mode():
                probe = warm_tokenizer("Hello", return_tensors="pt").to(self.base.device)
                self.base.generate(
                    **probe, min_new_tokens=2, max_new_tokens=2, **decoding_options(self.base, warm_tokenizer)
                )
        return load_adapter_view(self.base, spec, **self.options) if spec else self.base


def _completed(directory, filename, request, manifest):
    if not (directory / manifest).exists():
        return False
    record = verified_manifest(directory, manifest=manifest)
    if set(record["files"]) != {filename} or record["metadata"]["request"] != request:
        raise ValueError(f"Completed artifact was generated with different inputs: {directory}")
    return True


def _batch_seed(seed, suite, keys):
    # HF samples a rectangular batch from one global RNG. Reset at each batch so a longer
    # completion in an earlier arm or a skipped pilot shard cannot advance this batch's RNG.
    return int(sha256(canonical_json([seed, suite, keys]))[:16], 16) >> 1


def _generate_shard(directory, filename, manifest, request, lanes, runtime, model, tokenizer, suite, scratch):
    """Decode length-sorted lanes, then publish rows in dataset/sample order."""
    if _completed(directory, filename, request, manifest):
        return
    rows = []
    started = monotonic()
    runtime.torch.cuda.reset_peak_memory_stats()
    useful = padding = 0
    if "samples" in request:
        lanes = sorted(lanes, key=lambda lane: len(lane[0].input_ids))
    prompts = {p.index: p for p, _ in lanes}
    for start in range(0, len(lanes), suite.batch_size):
        batch = lanes[start : start + suite.batch_size]
        keys = [(p.item_id, ordinal) for p, ordinal in batch]
        seed = _batch_seed(request["seed"], suite.name, keys)
        runtime.torch.manual_seed(seed)
        with runtime.torch.inference_mode():
            width, outputs = generate_batch(
                model, tokenizer, [p for p, _ in batch], limit=suite.limit, decoding=request["decoding"]
            )
        longest = max(len(tokens) for _, tokens, _ in outputs)
        for slot, ((prompt, ordinal), (text, tokens, stop)) in enumerate(zip(batch, outputs, strict=True)):
            row = {
                "id": prompt.item_id,
                "source_index": prompt.index,
                "sample_ordinal": ordinal,
                "split": suite.name,
                "arm": request["arm"],
                "model": MODEL,
                "model_revision": REVISION,
                "checkpoint_sha256": request["checkpoint_sha256"],
                "seed": request["seed"],
                "batch_seed": seed,
                "batch_index": start // suite.batch_size,
                "batch_slot": slot,
                "batch_size": len(batch),
                "padded_input_width": width,
                "prompt_sha256": sha256(prompt.text),
                "generation_token_ids": tokens,
                "generated_tokens": len(tokens),
                "stop_token_id": stop,
                "finish_reason": "length" if stop is None else "eos",
                "response" if suite.retention else "completion": text,
            }
            if "samples" not in request:
                row.update(rendered_prompt=prompt.text, prompt_token_ids=prompt.input_ids)
            row["sample_sha256"] = sha256(canonical_json(row))
            rows.append(row)
            useful += len(tokens)
            padding += longest - len(tokens)
    elapsed = monotonic() - started
    rows.sort(key=lambda row: (row["source_index"], row["sample_ordinal"]))
    staged = scratch / filename
    with staged.open("w", encoding="utf-8") as stream:
        if "samples" in request:
            for index, group in groupby(rows, key=lambda row: row["source_index"]):
                item = suite.items[index]
                record = {
                    **item,
                    "prompt": prompt_for(item["mode"], item["source"]),
                    "rendered_prompt": prompts[index].text,
                    "prompt_token_ids": prompts[index].input_ids,
                    "prompt_sha256": sha256(prompts[index].text),
                    "samples": list(group),
                }
                stream.write(canonical_json(record) + "\n")
        else:
            for row in rows:
                stream.write(canonical_json(row) + "\n")
    metrics = {
        "seconds": elapsed,
        "useful_tokens": useful,
        "useful_tokens_per_second": useful / elapsed,
        "tail_padding_tokens": padding,
        "peak_reserved_bytes": runtime.torch.cuda.max_memory_reserved(),
        "rows": len(rows),
    }
    publish_files(
        directory,
        {filename: staged},
        {**job_metadata(), "request": request, "metrics": metrics},
        manifest=manifest,
    )


def _rollout_shards(directory, request, prompts, write_shard, scratch):
    start, stop = request["range"]
    filename = f"{start}_{stop}.jsonl"
    manifest = f"{start}_{stop}.manifest.json"
    if _completed(directory, filename, request, manifest):
        return
    # A completed pilot counts toward the pool. A later shard cannot resample those IDs
    # or change the policy/sampler for the remaining IDs under the same arm name.
    reservations = directory / "ranges"
    receipt = f"{start}_{stop}.json"
    for previous in reservations.glob("*.manifest.json"):
        other = verified_manifest(reservations, manifest=previous.name)["metadata"]["request"]
        first, end = other["range"]
        if {**other, "range": request["range"]} != request:
            raise ValueError(f"Rollout inputs differ from {previous}; choose a new run or arm")
        if (start, stop) != (first, end) and max(start, first) < min(stop, end):
            raise ValueError(f"Rollout range overlaps {first}:{end}; retry that range or select uncollected IDs")
    marker = f"{start}_{stop}.manifest.json"
    if not _completed(reservations, receipt, request, marker):
        staged = scratch / receipt
        staged.write_text(canonical_json(request) + "\n", encoding="utf-8")
        publish_files(reservations, {receipt: staged}, {"request": request}, manifest=marker)
    ordered = sorted(prompts, key=lambda p: p.index)
    # End a part at a whole prompt group and a whole batch, so no sample is replayed on retry.
    samples = request["samples"]
    groups = request["batch_size"] // math.gcd(samples, request["batch_size"])
    with (scratch / filename).open("wb") as combined:
        for first in range(start, stop, groups):
            end = min(first + groups, stop)
            lanes = [(p, ordinal) for p in ordered[first:end] for ordinal in range(samples)]
            part = directory / "parts" / f"{first}_{end}"
            write_shard(part, "groups.jsonl", "manifest.json", {**request, "range": [first, end]}, lanes)
            with (part / "groups.jsonl").open("rb") as stream:
                shutil.copyfileobj(stream, combined)
    publish_files(directory, {filename: scratch / filename}, {**job_metadata(), "request": request}, manifest=manifest)


def _generate(args, arms, suites, seeds, *, rollout_range=None):
    if os.getenv("MODEL", MODEL) != MODEL or os.getenv("MODEL_SHA", REVISION) != REVISION:
        raise ValueError(f"HF worker must use {MODEL}@{REVISION}")
    root = run_dir(args)
    runtime = Resident()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.work_dir) as tmp:
        scratch = Path(tmp)
        plans = []
        for arm, source in arms.items():
            path, checkpoint = _checkpoint(args, source, args.work_dir / "ckpt" / arm)
            spec, tokenizer = load_policy_inputs(path, MODEL, REVISION, **runtime.options)
            prepared = [(suite, prepare_prompts(tokenizer, suite.items, dev=not suite.retention)) for suite in suites]
            plans.append((arm, spec, tokenizer, checkpoint, prepared))
        if len({bool(spec and spec.text_only) for _, spec, *_ in plans}) != 1:
            raise ValueError("Arms must use the same composite or text-only base")
        if rollout_range is None:
            # Fix batch membership by pristine-tokenizer length even for a later, candidate-only eval.
            reference = next((prepared for _, spec, _, _, prepared in plans if spec is None), None)
            if reference is None:
                _, base_tokenizer = load_policy_inputs(None, MODEL, REVISION, **runtime.options)
                reference = [(s, prepare_prompts(base_tokenizer, s.items, dev=not s.retention)) for s in suites]
            order = {s.name: {p.index: i for i, p in enumerate(prompts)} for s, prompts in reference}
        for arm, spec, tokenizer, checkpoint, prepared in plans:
            model = runtime.policy(spec, standalone=rollout_range is not None)
            decoding = decoding_options(model, tokenizer, args.temperature)
            if rollout_range is not None:
                decoding["top_p"] = args.top_p
            for suite, prompts in prepared:
                if rollout_range is None:
                    prompts = sorted(prompts, key=lambda p: order[suite.name][p.index])
                write_shard = partial(
                    _generate_shard, runtime=runtime, model=model, tokenizer=tokenizer, suite=suite, scratch=scratch
                )
                prompt_hash = sha256(canonical_json([(p.index, p.item_id, p.text, p.input_ids) for p in prompts]))
                for seed in seeds:
                    request = {
                        "version": 1,
                        "code_sha": os.getenv("CODE_SHA"),
                        "model": MODEL,
                        "model_revision": REVISION,
                        "data_revision": DATA_REVISION if suite.pinned else None,
                        "split": suite.name,
                        "split_sha256": suite.sha256,
                        "fresh_manifest_sha256": suite.fresh_manifest_sha256,
                        "prompts_sha256": prompt_hash,
                        "seed": seed,
                        "batch_size": suite.batch_size,
                        "max_new_tokens": suite.limit,
                        "decoding": decoding,
                        "arm": arm,
                        "checkpoint_sha256": checkpoint,
                    }
                    if rollout_range is None:
                        label = Path(suite.name) / f"seed-{seed}"
                        write_shard(
                            root / "eval" / arm / label,
                            "predictions.jsonl",
                            "manifest.json",
                            request,
                            [(p, 0) for p in prompts],
                        )
                    else:
                        request["samples"] = args.samples
                        request["range"] = list(rollout_range)
                        _rollout_shards(root / "rollouts" / arm, request, prompts, write_shard, scratch)
                del write_shard
            del model


def evaluate(args):
    """Generate each requested task suite and optional retention for every paired arm and seed."""
    names = [name.strip() for name in args.split.split(",")]
    if args.with_retention and "retention" not in names:
        names.append("retention")
    if "grpo" in names:
        raise ValueError("Use rollout for the grpo split")
    suites = [load_suite(args, name) for name in names]
    if len({suite.name for suite in suites}) != len(suites):
        raise ValueError(f"Expected unique evaluation suites, got {names}")
    _generate(args, parse_arms(args.arms), suites, args.seeds)


def rollout(args):
    """Generate complete frozen-policy groups for the requested half-open range of sealed GRPO IDs."""
    if args.split != "grpo" or args.samples < 1 or args.temperature <= 0:
        raise ValueError("Rollouts require the grpo split, positive temperature and sample count")
    arms = parse_arms([args.arm])
    if len(arms) != 1 or None in arms.values():
        raise ValueError("Rollouts require one frozen SFT checkpoint")
    suite = load_suite(args, "grpo")
    start, stop = args.range
    if not 0 <= start < stop <= len(suite.items):
        raise ValueError(f"Invalid half-open range [{start}, {stop}) for {len(suite.items)} train prompts")
    _generate(args, arms, [suite], [args.seed], rollout_range=args.range)
