"""Build the train-only rollout prompts and sample local Mini adapters using the original batch semantics."""

import argparse
import json
from collections import Counter
from pathlib import Path

from competition.broadsheet.generation.teachers import load_sheets
from competition.broadsheet.scripts import build_cohort3_eval_48 as wiki
from competition.broadsheet.scripts import build_cohort3_stage2 as stage2
from competition.broadsheet.scripts import eval_cohort3_suite as suite
from competition.broadsheet.scripts import eval_prompts
from competition.broadsheet.scripts import eval_std_retention_200 as native
from competition.broadsheet.scripts import run_tersheet_v3_full as full
from competition.broadsheet.scripts.build_rehearsal_200 import OverlapIndex, audit_fields
from competition.broadsheet.scripts.stage_tersheet_pilot import file_sha, require, text_sha

PROMPTS_SHA = {
    "tool50": "5d4e022806d4e81ab2a5fa012399fb5637f091b9cb64f6db9638a97144e4392a",
    "long24": "b0fa0769d2da036d6cd67963d4daf19ae24aba1545b747bd9b25d7c1ae779d0b",
    "rollouts_72": "1379deb5e84591018b401bd7a1747ae03e387edacf78bfd7af6ec3640fa0b369",
}
V5_WEIGHTS = "ed88d873a1061849c12b1c5ea4ea75bec393d1814acae713cbb341298902db1f"
RESUME_WEIGHTS = "d2f8a54e6fd61a060a65dd3604beb93ede6cf74d6c2b9ea6981f312a5607bd1b"
# Additional R2 exclusions beyond the 20 transferred contrasts.
EXCLUDED = (
    "wp-deterrence-penology",
    "wp-dinosaur-egg",
    "wp-economy-of-cornwall",
    "wp-girih",
    "wp-haeco-csg",
    "wp-pyrotherium",
    "wp-quantum-potential",
    "wp-rail-transport-in-iceland",
    "wp-urban-horticulture",
    "wp-bus-rapid-transit-in-new-jersey",
    "wp-good-party",
    "wp-queensbury-lines",
    "wp-rail-transport-in-malaysia",
    "wp-spho-a",
    "wp-walt-disney-studios-division",
    "wp-wide-field-infrared-survey-explorer",
    "wp-xhtml",
)


def tool_prompt(row):
    messages = row["messages"]
    require(
        row["provenance"]["split"] == "train" and row["tools"] and row["reasoning_effort"] == "none",
        f"Expected train-only native tools: {row['id']}",
    )
    target = next(
        (i for i, turn in enumerate(messages) if turn["role"] == "assistant" and turn.get("tool_calls")),
        len(messages) - 1,
    )
    answer = messages[target]
    require(
        target > 0 and messages[target - 1]["role"] == "user" and answer["role"] == "assistant",
        f"Missing target assistant turn: {row['id']}",
    )
    if calls := answer.get("tool_calls"):
        expected = []
        for call in calls:
            name, args = call["function"]["name"], call["function"]["arguments"]
            expected.append({"name": name, "arguments": json.loads(args) if isinstance(args, str) else args})
        grader = {"mode": "parallel" if len(calls) > 1 else "single", "calls": expected}
    else:
        grader = {"mode": "no_call", "answer": answer["content"]}
    # The rollout file was written with sorted keys, including nested grader objects.
    return {**row, "messages": messages[:target], "grader": json.loads(json.dumps(grader, sort_keys=True))}, answer


def build_prompts(data):
    sheets, _ = load_sheets(data)
    retention = full.rows_from(stage2.pinned_payload(data / "std_retention_200.jsonl", suite.RETENTION_SHA, 200))
    held = full.rows_from(stage2.pinned_payload(data / "eval_48.jsonl", suite.SHEETS_SHA, 48))
    replay = full.rows_from(stage2.pinned_payload(data / stage2.REHEARSAL_NAME, stage2.REHEARSAL_SHA, 241))
    pairs = full.rows_from(stage2.pinned_payload(data / stage2.PAIRS_NAME, stage2.PAIRS_SHA, stage2.PAIR_COUNT))
    excluded = {dim: set() for dim in wiki.DIMS}
    overlap = OverlapIndex()
    r2 = [r["id"] for r in pairs if "r2_bucket" in r] + list(EXCLUDED)
    # The one absent article (Good Party) can only be excluded by ID here.
    excluded["id"].update(r2)
    for row in [*held, *retention, *(sheets[key] for key in r2 if key in sheets)]:
        for dim, keys in wiki.identities(row).items():
            excluded[dim].update(keys)
        overlap.add(audit_fields(row))

    schema = held[0].keys()
    counts = Counter()
    long = []
    for key in sorted(sheets, key=lambda k: text_sha(f"42:{k}")):
        row = sheets[key]
        meta = row["provenance"]["source"]
        if key != meta["id"] or meta["band"] != "long" or not 5001 <= meta["mini_source_tokens"] <= 8500:
            continue
        band = min(7, meta["mini_source_tokens"] // 1000)
        if counts[band] == 8 or not schema <= meta.keys() | {"initial", "source"}:
            continue
        source = row["messages"][1]["content"].partition("\n\n")[2]
        record = {**meta, "initial": wiki.wiki.label(meta["title"])[0].upper(), "source": source}
        item = {k: record[k] for k in schema}
        keys = wiki.identities(item)
        if wiki.intersects(keys, excluded) or overlap.matches(audit_fields(item)):
            continue
        long.append(item)
        counts[band] += 1
        for dim, values in keys.items():
            excluded[dim].update(values)
    tools = [tool_prompt(row)[0] for row in replay[:200] if row["skill"] == "tool"]
    require(all(not overlap.matches(audit_fields(row)) for row in tools), "Overlapping tool prompt")
    payloads = {
        "long24": full.jsonl_bytes(long),
        "tool50": b"".join(
            (json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for r in tools
        ),
    }
    for name, payload in payloads.items():
        require(full.sha256(payload) == PROMPTS_SHA[name], f"{name}: rollout prompts differ")
    return payloads


def tool_pair(dialogue, raw, ids):
    """Build a native preference, preserving sampled channel markers, parallel calls and EOS."""
    item, chosen = tool_prompt(dialogue)
    response = native.native_response(raw)
    passed = native.grade(item, response)
    reasons = []
    if "calls" in item["grader"]:
        if native.INVOKE not in raw:
            reasons.append("omitted_call")
        else:
            if raw.startswith(native.THINKING):
                reasons.append("thinking_with_effort_none")
            elif raw.startswith(native.TEXT):
                reasons.append("visible_call_preamble")
            calls = raw.partition(native.END + native.MODEL_ROLE)[2] if raw.startswith(native.TEXT) else raw
            if not native.grade(item, native.native_response(calls)):
                reasons.append("wrong_calls_or_arguments")
    elif raw.startswith(native.THINKING):
        reasons.append("thinking_with_effort_none")
    elif not passed:
        # Text-only decisions on this frozen sample, including three acceptable paraphrases.
        decisions = {
            "33": "unrequested_publishing_discussion",
            "34": "drops_location_from_title",
            "39": "verbose_refusal",
            "44": "omits_required_pickup_time",
            "35": None,
            "37": None,
            "43": None,
        }
        if decision := decisions[item["id"][-2:]]:
            reasons.append(decision)
    if not reasons:
        return None
    return {
        "id": "stage2-" + item["id"],
        "bucket": "A",
        "prompt_messages": item["messages"],
        "tools": item["tools"],
        "reasoning_effort": "none",
        "chosen_message": chosen,
        "rejected_text": raw,
        "rejected_token_ids": ids,
        "reason": reasons,
        "grader": item["grader"],
        "stock_grader_pass": passed,
        "provenance": item["provenance"],
        "rejected_origin": "v5_tool50",
    }


def _historical(model, tokenizer, prompts, torch):
    torch.manual_seed(42)
    batch = eval_prompts.prepare_prompts(
        tokenizer, [{"id": p["id"], "messages": p["prompt_messages"]} for p in prompts], dev=False
    )
    options = dict(
        eval_prompts.decoding_options(model, tokenizer, 0.7), num_beams=1, num_return_sequences=1, logits_to_keep=1
    )
    rows = [None] * len(batch)
    with torch.inference_mode():
        for i in range(0, len(batch), 12):
            group = batch[i : i + 12]
            _, outputs = eval_prompts.generate_batch(model, tokenizer, group, limit=3072, decoding=options)
            for p, (text, ids, stop) in zip(group, outputs, strict=True):
                rows[p.index] = {
                    "id": p.item_id,
                    "completion": text,
                    "generated_tokens": len(ids),
                    "finish_reason": "length" if stop is None else "eos",
                    "stop_token_id": stop,
                }
    return rows


def sample(payloads, adapter, cache, out):
    import torch  # noqa: PLC0415 -- optional GPU replay

    from competition.broadsheet.loop_adapter import (  # noqa: PLC0415
        load_adapter_view,
        load_pristine_base,
        read_loop_adapter,
    )

    historical = "rollouts_72" in payloads
    require(
        file_sha(adapter / "adapter_model.safetensors") == (RESUME_WEIGHTS if historical else V5_WEIGHTS),
        "Wrong rollout parent adapter",
    )
    spec = read_loop_adapter(adapter)
    require((spec.base_name, spec.revision) == (full.MODEL, full.REVISION), "Wrong Mini revision")
    runtime = {"dtype": torch.bfloat16, "use_grouped_gemm": True}
    with full.offline_base(cache):
        base, tokenizer = load_pristine_base(
            full.MODEL, full.REVISION, device="cuda", attn_implementation="sdpa", text_only=spec.text_only, **runtime
        )
        tokenizer.padding_side = "left"
        tokenizer.pad_token = "<|endoftext|>"
        model = load_adapter_view(base, spec, **runtime).eval()
        if historical:
            rows = _historical(model, tokenizer, full.rows_from(payloads["rollouts_72"]), torch)
            (out / "rollouts_72.jsonl").write_bytes(full.jsonl_bytes(rows))
            return
        for name, size, limit in (("tool50", 32, 1024), ("long24", 8, 3072)):
            tools = name == "tool50"
            items = (
                {r["id"]: r for r in full.rows_from(payloads[name])}
                if tools
                else suite.load_sheets(out / "rollout_prompts_long24.jsonl", suite.PROMPT.read_text())
            )
            rows, _ = suite.generate(
                model,
                tokenizer,
                suite.prepare(tokenizer, items),
                seed=42,
                temperature=0.7,
                limit=limit,
                sheets=not tools,
                telemetry=False,
                batch_size=size,
                checkpoint_path=out / f"{name}.partial.jsonl",
            )
            if tools:
                for row in rows:
                    ids = row["token_ids"]
                    row["raw_completion"] = tokenizer.decode(
                        ids[:-1] if row["finish_reason"] == "eos" else ids,
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
            (out / f"{name}.jsonl").write_bytes(full.jsonl_bytes(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--data", type=Path)
    inputs.add_argument("--prompts-72", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--adapter", type=Path, help="Enable local GPU sampling with the exact historical parent")
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    require(bool(args.adapter) == bool(args.cache), "Provide both adapter and local cache for sampling")
    payloads = (
        build_prompts(args.data)
        if args.data
        else {"rollouts_72": stage2.pinned_payload(args.prompts_72, PROMPTS_SHA["rollouts_72"], 72)}
    )
    args.out.mkdir(parents=True, exist_ok=False)
    for name, payload in payloads.items():
        (args.out / f"rollout_prompts_{name}.jsonl").write_bytes(payload)
    if args.adapter:
        sample(payloads, args.adapter, args.cache, args.out)


if __name__ == "__main__":
    main()
