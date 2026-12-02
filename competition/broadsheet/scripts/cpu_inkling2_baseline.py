#!/usr/bin/env python3
"""Evaluate Inkling-2-Mini on CPU with PyTorch 2.15 and Transformers 5.24.1.

From the repo root on the host (where /models points to the local snapshots),
or from the mounted checkout inside halo-rocm:

    OMP_NUM_THREADS=24 python3 -u scripts/cpu_inkling2_baseline.py --mode probe \\
        --model-path /models/Inkling-2-Mini --threads 24 --samples 8 \\
        --input data/sol_synthetic/sol62_gold_270.jsonl --out results/inkling2-probe.json

    OMP_NUM_THREADS=24 python3 -u scripts/cpu_inkling2_baseline.py --mode generate \\
        --model-path /models/Inkling-2-Mini --threads 24 --offset 0 --samples 24 \\
        --input data/sol_synthetic/grpo_sources_240.jsonl --out results/inkling2-generate.jsonl

Generation needs the local grade_broadsheet.py toolchain. Rerun with the same
input and generation settings to resume a JSONL, or use a new one to compare runs.
"""

from __future__ import annotations

import argparse
from array import array
from collections import Counter
from contextlib import ExitStack, contextmanager
import fcntl
from functools import partial
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import resource
from statistics import mean
import subprocess
import sys
import tempfile
import time

if __package__ in (None, ""):
    from dataset_pipeline.common import canonical_json, prompt_for, read_jsonl, write_json
else:
    from .dataset_pipeline.common import canonical_json, prompt_for, read_jsonl, write_json


MODEL = "thinkingmachines/Inkling-2-Mini"
CORE_LAYERS = range(6, 18)
CACHE_OFFSETS = (0, 18, 30)
NUM_PASSES = len(CACHE_OFFSETS)
PASS_PAIRS = tuple(combinations(range(NUM_PASSES), 2))
TOP_K = 8
PAD_TOKEN = "<|endoftext|>"
ASSISTANT_TEXT = "<|message_model|><|content_text|>"
END_MESSAGE = "<|end_message|>"
REGIMES = ("all", "prompt", "kos", "typst")

# Match only the completion. KOS can contain triple-backtick plot records.
ENVELOPE = re.compile(
    r"\s*````kos\r?\n"
    r"(?P<kos>(?:(?!^`{4,})[^\n]*\n)*)````\r?\n"
    r"\s*```typst\r?\n"
    r"(?P<typst>(?:(?!^`{3,})[^\n]*\n)*)```\s*",
    re.MULTILINE,
)


def segment_tokens(prompt, completion, offsets):
    """Label input positions by character overlap; fence-only tokens are all-only.

    A token spanning the prompt boundary belongs to the prompt. On the
    completion side a token intersecting a block body belongs to that block.
    """
    match = ENVELOPE.fullmatch(completion)
    if match is None:
        raise ValueError("gold completion needs a four-backtick kos and a three-backtick typst block")
    prompt_end = len(prompt)
    kos_start, kos_end = (prompt_end + n for n in match.span("kos"))
    typst_start, typst_end = (prompt_end + n for n in match.span("typst"))
    regimes = []
    for start, end in offsets:
        if start == end:
            regimes.append(None)
        elif start < prompt_end:
            regimes.append("prompt")
        elif max(start, kos_start) < min(end, kos_end):
            regimes.append("kos")
        elif max(start, typst_start) < min(end, typst_end):
            regimes.append("typst")
        else:
            regimes.append(None)
    return regimes


def top8_margin(ranked_scores):
    """Subtract the ninth selection score from the eighth (rank axis first)."""
    return ranked_scores[TOP_K - 1] - ranked_scores[TOP_K]


def margin_summary(margins):
    if not margins:
        return {"n": 0, "p10": None, "p50": None, "mean": None}
    ordered = sorted(margins)

    def percentile(fraction):
        position = fraction * (len(ordered) - 1)
        lower, upper = math.floor(position), math.ceil(position)
        return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])

    return {"n": len(ordered), "p10": percentile(0.1), "p50": percentile(0.5),
            "mean": math.fsum(ordered) / len(ordered)}


def load_js_bits(left, right):
    """Jensen–Shannon divergence of expert counts, in bits (0 to 1)."""
    left_total, right_total = sum(left.values()), sum(right.values())
    if not left_total or not right_total:
        return None
    terms = []
    for expert in sorted(left.keys() | right.keys()):
        p = left.get(expert, 0) / left_total
        q = right.get(expert, 0) / right_total
        if p:
            terms.append(p * math.log2(2 * p / (p + q)))
        if q:
            terms.append(q * math.log2(2 * q / (p + q)))
    return max(0.0, math.fsum(terms) / 2)


def overlap_summary(overlaps):
    report = {}
    for regime, pairs in overlaps.items():
        report[regime] = {}
        for (p, q), intersections in pairs.items():
            n = sum(intersections.values())
            report[regime][f"{p}_vs_{q}"] = {
                "n": n,
                "jaccard": math.fsum(count * size / (2 * TOP_K - size)
                                     for size, count in intersections.items()) / n if n else None,
                "exact_match": intersections[TOP_K] / n if n else None,
            }
    return report


class LayerStats:
    def __init__(self):
        self.overlaps = {regime: {pair: Counter() for pair in PASS_PAIRS} for regime in REGIMES}
        self.margins = [array("f") for _ in CACHE_OFFSETS]
        self.loads = [{"kos": Counter(), "typst": Counter()} for _ in CACHE_OFFSETS]

    def add_item(self, regimes, passes):
        if len(passes) != NUM_PASSES:
            raise ValueError(f"expected {NUM_PASSES} router passes")
        masks_by_pass = []
        for p, (routes, margins) in enumerate(passes):
            if len(routes) != len(regimes) or len(margins) != len(regimes):
                raise ValueError("router outputs and token offsets differ in length")
            self.margins[p].extend(margins)
            masks = []
            for regime, selected in zip(regimes, routes):
                if regime in self.loads[p]:
                    self.loads[p][regime].update(selected)
                # Router top-k IDs are distinct. A bitmask preserves set membership.
                masks.append(sum(1 << expert for expert in selected))
            masks_by_pass.append(masks)

        for regime, *masks in zip(regimes, *masks_by_pass):
            for pair in PASS_PAIRS:
                p, q = pair
                size = (masks[p] & masks[q]).bit_count()
                self.overlaps["all"][pair][size] += 1
                if regime is not None:
                    self.overlaps[regime][pair][size] += 1

    def report(self):
        return {
            "overlap": overlap_summary(self.overlaps),
            "by_pass": {
                p: {
                    "margin": margin_summary(margins),
                    "kos_typst_js_bits": load_js_bits(load["kos"], load["typst"]),
                    "expert_load": load,
                }
                for p, (margins, load) in enumerate(zip(self.margins, self.loads))
            },
        }


def routing_report(layers):
    overall = {regime: {pair: Counter() for pair in PASS_PAIRS} for regime in REGIMES}
    for stats in layers.values():
        for regime, pairs in stats.overlaps.items():
            for pair, intersections in pairs.items():
                overall[regime][pair].update(intersections)
    return {"overall_overlap": overlap_summary(overall),
            "layers": {layer: stats.report() for layer, stats in layers.items()}}


def peak_rss_mb():
    # Linux ru_maxrss is in KiB. This is the process high-water mark.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _load_dotenv(path: Path | None = None) -> None:
    env_path = path or (Path(__file__).resolve().parent.parent / ".env")
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)


def load_model(args):
    _load_dotenv()
    # The stock Inkling2Loop converter expands the packed experts to BF16.
    # Defer tensor copies until each conversion to limit host memory pressure.
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    import torch
    from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForConditionalGeneration

    torch.set_num_threads(args.threads)
    config = AutoConfig.from_pretrained(args.model_path)
    if config.model_type != "inkling2_loop":
        raise ValueError(f"expected model_type inkling2_loop, got {config.model_type!r}")
    text = config.text_config
    layout = (text.loop_layer_index_start, text.loop_layer_index_end, text.loop_num_passes,
              text.num_hidden_layers, text.num_experts_per_tok, text.num_local_experts, text.scoring_func)
    if layout != (CORE_LAYERS.start, CORE_LAYERS.stop, NUM_PASSES, 24, TOP_K, 128, "sigmoid"):
        raise ValueError(f"unexpected Inkling-2-Mini router layout: {layout}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.pad_token = PAD_TOKEN
    model, load_info = Inkling2LoopForConditionalGeneration.from_pretrained(
        args.model_path, config=config, device_map={"": "cpu"}, dtype=torch.bfloat16,
        attn_implementation="eager", experts_implementation="eager", output_loading_info=True,
    )
    for kind in ("missing_keys", "mismatched_keys", "error_msgs"):
        if load_info.get(kind):
            raise ValueError(f"checkpoint load reported {kind}: {list(load_info[kind])[:8]}")
    return torch, model.eval(), tokenizer


def render_prompt(tokenizer, item):
    messages = prompt_for(item["mode"], item["source"])
    # The released Jinja template emits completed turns only.
    return tokenizer.apply_chat_template(
        messages, tokenize=False, reasoning_effort="none",
    ) + ASSISTANT_TEXT


def probe_forward(torch, model, inputs):
    """Capture one full-sequence routing trace, checking decoder offsets where present."""
    captures = {layer: [] for layer in CORE_LAYERS}
    offsets = {}
    token_count = inputs["input_ids"].shape[-1]

    def decoder_pre_hook(layer, _module, args, kwargs):
        # Pass zero normally uses the decoder default; later passes supply this kwarg.
        offsets[layer] = kwargs.get("cache_offset", args[7] if len(args) > 7 else None)

    def router_hook(layer, gate, _args, output):
        calls = len(captures[layer])
        p = calls % NUM_PASSES
        if calls >= NUM_PASSES:
            raise ValueError(f"layer {layer}: router called more than {NUM_PASSES} times")
        offset = offsets[layer]
        if offset not in (None, CACHE_OFFSETS[p]):
            raise ValueError(f"layer {layer} pass {p}: unexpected cache_offset={offset}")
        logits, _, indices = output
        if indices.shape != (token_count, TOP_K):
            raise ValueError(f"layer {layer} pass {p}: unexpected router indices shape {indices.shape}")
        scores = logits.float().sigmoid() + gate.e_score_correction_bias
        ranked = scores.topk(TOP_K + 1, dim=-1).values
        captures[layer].append((indices, top8_margin(ranked.T)))

    layers = model.model.language_model.layers
    with ExitStack() as hooks:
        for layer in CORE_LAYERS:
            decoder = layers[layer]
            pre = decoder.register_forward_pre_hook(partial(decoder_pre_hook, layer), with_kwargs=True)
            hooks.callback(pre.remove)
            router = decoder.mlp.gate.register_forward_hook(partial(router_hook, layer))
            hooks.callback(router.remove)
        with torch.no_grad():
            start = time.perf_counter()
            # Router positions are unchanged by avoiding the full sequence × vocabulary head.
            model(**inputs, use_cache=False, logits_to_keep=1)
            seconds = time.perf_counter() - start

    for layer, passes in captures.items():
        if len(passes) != NUM_PASSES:
            raise ValueError(f"layer {layer}: expected {NUM_PASSES} router calls, got {len(passes)}")
    return captures, seconds


def run_probe(args, items):
    torch, model, tokenizer = load_model(args)
    stats = {layer: LayerStats() for layer in CORE_LAYERS}
    timings = []
    for _, item in items:
        prompt = render_prompt(tokenizer, item)
        completion = item.get("completion")
        if not isinstance(completion, str):
            raise ValueError(f"{item['id']}: probe requires a gold completion string")
        encoded = tokenizer(prompt + completion, add_special_tokens=False,
                            return_offsets_mapping=True, return_tensors="pt")
        regimes = segment_tokens(prompt, completion, encoded.pop("offset_mapping")[0].tolist())
        captures, seconds = probe_forward(torch, model, encoded)
        for layer, passes in captures.items():
            stats[layer].add_item(regimes, [(ids.tolist(), margins.tolist()) for ids, margins in passes])

        timings.append({"item_id": item["id"], "tokens": len(regimes),
                        "prefill_seconds": seconds, "prefill_tok_s": len(regimes) / seconds,
                        "peak_rss_mb": peak_rss_mb()})
        print(f"{item['id']}: {len(regimes)} tokens at {len(regimes) / seconds:.2f} tok/s", flush=True)

    tokens = sum(item["tokens"] for item in timings)
    seconds = math.fsum(item["prefill_seconds"] for item in timings)
    write_json(args.out, {
        "model": args.model_path, "cache_offsets": CACHE_OFFSETS, "top_k": TOP_K,
        "items": timings, "tokens": tokens, "prefill_seconds": seconds,
        "prefill_tok_s": tokens / seconds, "peak_rss_mb": peak_rss_mb(),
        **routing_report(stats),
    })
    print(f"Probed {len(timings)} items at {tokens / seconds:.2f} tok/s → {args.out}")


@contextmanager
def open_resume_log(path):
    """Read completed IDs under a writer lock, recovering an interrupted final write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"{path}: another writer is active") from None
        stream.seek(0)
        completed = {}
        line_no = 0
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            line_no += 1
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                if line.endswith(b"\n"):
                    raise ValueError(f"{path}:{line_no}: invalid JSON") from None
                stream.truncate(start)
                break
            if not isinstance(row, dict) or not isinstance(row.get("item_id"), str) or not row["item_id"]:
                raise ValueError(f"{path}:{line_no}: missing item_id")
            completed[row["item_id"]] = row
            if not line.endswith(b"\n"):
                stream.write(b"\n")
        stream.flush()
        yield stream, completed


def append_completed(stream, row):
    stream.write((canonical_json(row) + "\n").encode("utf-8"))
    stream.flush()
    os.fsync(stream.fileno())


def generate_item(args, torch, model, tokenizer, index, item):
    inputs = tokenizer(render_prompt(tokenizer, item), add_special_tokens=False, return_tensors="pt")
    prompt_tokens = inputs["input_ids"].shape[-1]
    eos = model.generation_config.eos_token_id
    stop_ids = list(eos if isinstance(eos, list) else [eos])
    # The text payload ends with end_message; the release EOS follows it in the template.
    stop_ids.append(tokenizer.convert_tokens_to_ids(END_MESSAGE))
    decoding = {"do_sample": args.temperature > 0}
    if decoding["do_sample"]:
        # The absolute input index keeps sampling invariant to slices and resumed skips.
        torch.manual_seed((args.seed + index) % (1 << 64))
        decoding.update(temperature=args.temperature, top_p=args.top_p, top_k=0)

    forward_starts = []
    prefill_finished = None

    def record_forward_start(*_):
        if len(forward_starts) < 2:
            forward_starts.append(time.perf_counter())

    def prefill_end(*_):
        nonlocal prefill_finished
        if prefill_finished is None:
            prefill_finished = time.perf_counter()

    with ExitStack() as hooks, torch.no_grad():
        hooks.callback(model.register_forward_pre_hook(record_forward_start).remove)
        hooks.callback(model.register_forward_hook(prefill_end).remove)
        sequences = model.generate(
            **inputs, use_cache=True, max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=stop_ids,
            return_dict_in_generate=False, **decoding,
        )
        finished = time.perf_counter()

    tokens = sequences[0, prompt_tokens:].tolist()
    if not tokens or prefill_finished is None or len(forward_starts) != min(2, len(tokens)):
        raise ValueError(f"{item['id']}: no measured generation")
    stopped = tokens[-1] in stop_ids
    finish_reason = "eos" if stopped else "length" if len(tokens) == args.max_new_tokens else "stopped"
    completion = tokenizer.decode(
        tokens[:-1] if stopped else tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False,
    )
    return {
        "completion": completion, "gen_tokens": len(tokens), "peak_rss_mb": peak_rss_mb(),
        "finish_reason": finish_reason,
        "prefill_tok_s": prompt_tokens / (prefill_finished - forward_starts[0]),
        # The first output token comes from the prefill forward.
        "decode_tok_s": (len(tokens) - 1) / (finished - forward_starts[1]) if len(tokens) > 1 else None,
    }


def grade_completion(item, completion):
    grader = Path(__file__).with_name("grade_broadsheet.py")
    scratch = Path("/tmp/opencode")
    with tempfile.TemporaryDirectory(dir=scratch if scratch.is_dir() and os.access(scratch, os.W_OK)
                                     else None, prefix="inkling2-grade-") as directory:
        source = Path(directory) / "item.json"
        response = Path(directory) / "completion.txt"
        source.write_text(canonical_json({"source": item["source"], "mode": item["mode"]}), encoding="utf-8")
        response.write_text(completion, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(grader), "--item", str(source), "--completion", str(response), "--json"],
            stdout=subprocess.PIPE, text=True,
        )
        if result.returncode:
            raise ValueError(f"{item['id']}: grader exited with status {result.returncode}")
        return json.loads(result.stdout)


def print_summary(rows, skipped):
    print(f"\n{len(rows)} graded items in slice ({skipped} resumed)")
    if not rows:
        return
    grades = [row["grade"] for row in rows]
    metrics = {
        "Mean D": f"{mean(grade['D'] for grade in grades):.4f}",
        "Compile rate (grader render)": f"{mean('pdf_sha256' in grade for grade in grades):.1%}",
        "Token cap-hit rate": f"{mean(row['finish_reason'] == 'length' for row in rows):.1%}",
        "Grading cap rate": f"{mean(bool(grade['caps']) for grade in grades):.1%}",
    }
    for key, label in (("prefill_tok_s", "Mean prefill tok/s"), ("decode_tok_s", "Mean decode tok/s")):
        speeds = [row[key] for row in rows if row[key] is not None]
        metrics[label] = f"{mean(speeds):.2f}" if speeds else "—"
    width = max(map(len, metrics))
    print(f"{'Metric':<{width}}  {'Value':>8}")
    for label, value in metrics.items():
        print(f"{label:<{width}}  {value:>8}")


def run_generate(args, items):
    selected = {}
    for index, item in items:
        selected.setdefault(item["id"], (index, item))
    with open_resume_log(args.out) as (stream, completed):
        pending = [entry for item_id, entry in selected.items() if item_id not in completed]
        if pending:
            torch, model, tokenizer = load_model(args)
            for index, item in pending:
                metrics = generate_item(args, torch, model, tokenizer, index, item)
                grade = grade_completion(item, metrics["completion"])
                row = {"item_id": item["id"], **metrics, "grade": grade}
                append_completed(stream, row)
                completed[item["id"]] = row
                print(f"{item['id']}: D={grade['D']:.4f} {grade['reason']} "
                      f"({row['gen_tokens']} tokens, {row['finish_reason']})", flush=True)
        print_summary([completed[item_id] for item_id in selected], len(selected) - len(pending))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--mode", required=True, choices=("probe", "generate"))
    parser.add_argument("--model-path", default=MODEL, help="checkpoint path or HF ID (default: %(default)s)")
    parser.add_argument("--input", required=True, type=Path, help="input JSONL")
    parser.add_argument("--out", required=True, type=Path, help="probe JSON or resumable generation JSONL")
    parser.add_argument("--threads", type=int, default=24, help="PyTorch CPU threads (default: %(default)s)")
    parser.add_argument("--offset", type=int, default=0, help="zero-based input row offset")
    parser.add_argument("--samples", type=int, help="number of input rows (default: through end)")
    parser.add_argument("--max-new-tokens", type=int, default=3072, help="generation cap (default: %(default)s)")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 for greedy (default: %(default)s)")
    parser.add_argument("--top-p", type=float, default=0.95, help="sampling nucleus (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=17, help="base sampling seed (default: %(default)s)")
    args = parser.parse_args(argv)
    if args.offset < 0 or (args.samples is not None and args.samples < 1):
        parser.error("--offset must be nonnegative and --samples must be positive")
    if args.threads < 1 or args.max_new_tokens < 1:
        parser.error("--threads and --max-new-tokens must be positive")
    if not math.isfinite(args.temperature) or args.temperature < 0 or not 0 < args.top_p <= 1:
        parser.error("--temperature must be finite and nonnegative and --top-p in (0, 1]")

    try:
        if args.out.exists() and args.out.samefile(args.input):
            raise ValueError("--input and --out must be different files")
        rows = read_jsonl(args.input)
        stop = len(rows) if args.samples is None else args.offset + args.samples
        items = list(enumerate(rows[args.offset:stop], args.offset))
        if not items:
            raise ValueError("no input rows in the requested slice")
        for _, item in items:
            item["id"] = item.get("item_id", item.get("id"))
            if not isinstance(item["id"], str) or not item["id"].strip():
                raise ValueError("input row requires a nonempty id or item_id")
            if not isinstance(item.get("source"), str):
                raise ValueError(f"{item['id']}: source must be a string")
            item.setdefault("mode", "handbook")
            if item["mode"] not in ("handbook", "briefing"):
                raise ValueError(f"{item['id']}: mode must be handbook or briefing")
        if args.mode == "probe":
            run_probe(args, items)
        else:
            run_generate(args, items)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"CPU Inkling-2-Mini baseline: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
