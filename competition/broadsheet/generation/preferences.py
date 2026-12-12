"""Reconstruct all five preference buckets from accepted outputs, measurements and editorial decisions."""

import argparse
import json
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from competition.broadsheet.generation import assessment, edits, grounding, r2, rollouts, teachers
from competition.broadsheet.scripts import build_cohort3_stage2 as stage2
from competition.broadsheet.scripts import run_tersheet_dpo as dpo
from competition.broadsheet.scripts import run_tersheet_v3_full as full
from competition.broadsheet.scripts.score_cohort3_sheets import pinned_renderer
from competition.broadsheet.scripts.stage_tersheet_pilot import file_sha, require, text_sha

SAMPLES = {
    "tool50.jsonl": (50, "007f35798c6c7b5aaa558be3549d237dd96a4c69f7f51ecc391c639edf248695"),
    "long24.partial.jsonl": (8, "823a4bfc57ebcc1e377899676b44cd66ab35c8298d171e97e1ef0e15d09de3ff"),
    "rollouts_72.jsonl": (72, "98f7b48eb7e9f2f3533f36eb03e2209002cfa25f7296cef89d44ce68aed537fa"),
}


def _samples(directory):
    samples = {}
    for name, (count, digest) in SAMPLES.items():
        for row in full.rows_from(stage2.pinned_payload(directory / name, digest, count)):
            key = name, row["id"]
            require(key not in samples, f"Duplicate sample: {key}")
            samples[key] = row
    return samples


def _tool_rows(replay, evidence, samples):
    rows = []
    for dialogue in replay:
        if dialogue["skill"] != "tool":
            continue
        key = dialogue["id"]
        if samples:
            sample = samples["tool50.jsonl", key]
            require(sample["finish_reason"] == "eos", f"{key}: truncated native response")
            raw, ids = sample["raw_completion"], sample["token_ids"]
        else:
            pair = evidence.get("stage2-" + key)
            if pair is None:
                require(key[-2:] in {"35", "37", "43"}, f"{key}: missing sampled rejection")
                continue
            raw, ids = pair["rejected_text"], pair["rejected_token_ids"]
        row = rollouts.tool_pair(dialogue, raw, ids)
        if row:
            rows.append(row)
    return rows


def construct_sheet(row, sheets, samples):
    """Regenerate trainable fields. Retain key order, edit metadata and external measurement receipts."""
    key = row["id"]
    teacher_id = row.get("teacher_id", key)
    teacher = sheets[teacher_id]
    provenance = teacher["provenance"]
    source = provenance["source"]
    require(source["id"] == key, f"{key}: wrong teacher")
    text = teacher["messages"][-1]["content"]
    updates = {"prompt_messages": teacher["messages"][:-1]}
    if "provenance" in row:
        updates["provenance"] = provenance
    sample = None
    if row.get("rejected_origin") in ("v5_long24_partial", "rollout72"):
        name = "rollouts_72.jsonl" if row["rejected_origin"] == "rollout72" else "long24.partial.jsonl"
        sample = samples[name, key]["completion"] if samples else row["rejected_text"]
    if "r2_bucket" in row:
        require(row["chosen_wc"]["source_sha256"] == source["source_sha256"], f"{key}: wrong R2 source")
        updates.update(r2.construct(row, text, sample))
    elif row["bucket"] == "C":
        updates.update(chosen_text=text, rejected_text=edits.factual_reject(text, row["edit"]))
        grounding.verify_contrast(row, source["source_sha256"])
    elif row["rejected_origin"] == "single_layout_edit":
        reject, reason = edits.layout_reject(key, text)
        updates.update(chosen_text=text, rejected_text=reject, reason=[reason])
    else:
        chosen, origin = edits.long_winner(key, text)
        updates.update(
            chosen_text=chosen, rejected_text=sample, chosen_origin=origin, reason=[edits.LONG_REASONS[key]]
        )
    result = {**row, **updates}
    grades = row["cohort3_render"]
    for side, grade in grades.items():
        require(
            grade["id"] == key and text_sha(result[side + "_text"]) == grade["completion_sha256"],
            f"{key}: {side} edit disagrees with render",
        )
    require(grades["chosen"]["clean_one_page"], f"{key}: winner is not clean")
    if "r2_bucket" in row:
        require(r2.survives(result, **grades), f"{key}: R2 contrast lost after reflow")
    elif not sample:
        require(grades["rejected"]["clean_one_page"], f"{key}: unmatched layout")
    lengths = row["lengths"]
    c, r = (lengths[s + "_completion_tokens"] for s in ("chosen", "rejected"))
    require(85 * r <= 100 * c <= 115 * r and lengths["completion_ratio"] == c / r, f"{key}: length mismatch")
    return result


def _render_pair(renderer, row):
    grades = {}
    with TemporaryDirectory() as tmp:
        for side in ("chosen", "rejected"):
            folder = Path(tmp) / side
            text = row[side + "_text"]
            grade = assessment.assess(renderer, folder, text, cohort3=True)
            grades[side] = grade
            if "cohort3_render" in row:
                saved = row["cohort3_render"][side]
                require(
                    all(grade[k] == saved[k] for k in ("strict_pass", "valid_render", "clean_one_page")),
                    f"{row['id']}: {side} render class changed",
                )
            if row["bucket"] == "C" and "cohort3_render" in row:
                source = row["prompt_messages"][1]["content"].partition("\n\n")[2]
                _, keys = grounding.batch(source, text, (folder / "strict.pdf").read_bytes())
                require(all(row[side + "_wc"][k] == v for k, v in keys.items()), f"{row['id']}: WC payload drift")
    return grades


def _verify_transfer(renderer, path, selected):
    original = full.rows_from(stage2.pinned_payload(path, r2.ORIGINAL_SHA, 37))
    survivors = []
    for row in original:
        if r2.survives(row, **_render_pair(renderer, row)):
            survivors.append(row)
    require(len(survivors) == len(selected), f"R2 survivor count changed: {len(survivors)}")
    for old, new in zip(survivors, selected, strict=True):
        require(
            old["bucket"] == new["r2_bucket"]
            and all(
                old[k] == new[k]
                for k in (
                    "id",
                    "prompt_messages",
                    "chosen_text",
                    "rejected_text",
                    "reason",
                    "edit",
                    "lengths",
                    "weight",
                )
            ),
            f"R2 derivation changed: {old['id']}",
        )


def _verify_tokens(snapshot, pins, pairs):
    from transformers import AutoTokenizer  # noqa: PLC0415 -- optional Mini retokenization

    for name, digest in pins["snapshot_sha256"].items():
        require(file_sha(snapshot / name) == digest, f"Changed Mini tokenizer input: {name}")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    for row, sides in zip(pairs, dpo.encode_pairs(tokenizer, pairs), strict=True):
        if row["bucket"] == "A":
            continue
        for side, tokens in zip(("chosen", "rejected"), sides, strict=True):
            lengths = row["lengths"]
            require(
                len(tokens.targets) == lengths[side + "_completion_tokens"]
                and len(tokens.ids) == lengths.get(side + "_full_tokens", len(tokens.ids)),
                f"{row['id']}: retokenized length drift",
            )


def rebuild(data, *, samples_dir=None, renderer=None, historical=None, snapshot=None):
    sheets, marker = teachers.load_sheets(data)
    replay = stage2.pinned_payload(data / stage2.REHEARSAL_NAME, stage2.REHEARSAL_SHA, stage2.REHEARSAL_COUNT)
    base = b"".join(replay.splitlines(keepends=True)[:200])
    require(full.sha256(base) == stage2.REHEARSAL_200_SHA, "Wrong rehearsal parents")
    pool = full.rows_from(base)
    require(base + full.jsonl_bytes(stage2.call_only_rehearsal(pool)) == replay, "Replay slice mismatch")
    samples = _samples(samples_dir) if samples_dir else {}
    pairs = full.rows_from(stage2.pinned_payload(data / stage2.PAIRS_NAME, stage2.PAIRS_SHA, stage2.PAIR_COUNT))
    evidence = {r["id"]: r for r in pairs}
    tools = _tool_rows(pool, evidence, samples)
    transfer, long, layout, factual = [], [], [], []
    for row in pairs:
        if row["bucket"] == "A":
            continue
        rebuilt = construct_sheet(row, sheets, samples)
        if renderer:
            grades = _render_pair(renderer, rebuilt)
            if "r2_bucket" in row:
                require(r2.survives(rebuilt, **grades), f"{row['id']}: R2 failure not reproduced")
        if "r2_bucket" in row:
            transfer.append(rebuilt)
        elif row["bucket"] == "C":
            factual.append(rebuilt)
        elif row["rejected_origin"] == "single_layout_edit":
            layout.append(rebuilt)
        else:
            long.append(rebuilt)
    if historical:
        require(renderer, "The 37-pair R2 check needs renderer paths")
        _verify_transfer(renderer, historical, transfer)
    require(Counter(r["r2_bucket"] for r in transfer) == {"A": 1, "C": 18, "D": 1}, "Unexpected R2 mix")
    buckets = {}
    for (name, count, digest), rows in zip(stage2.BUCKETS, (tools, transfer, long, layout, factual), strict=True):
        payload = full.jsonl_bytes(rows)
        require(len(rows) == count and full.sha256(payload) == digest, f"Reconstructed bucket differs: {name}")
        buckets[name] = payload
    rebuilt_pairs = b"".join(buckets.values())
    require(full.sha256(rebuilt_pairs) == stage2.PAIRS_SHA, "Combined preference digest differs")
    if snapshot:
        _verify_tokens(snapshot, marker["pins"], full.rows_from(rebuilt_pairs))
    return {**buckets, "rehearsal_200.jsonl": base}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, help="Write verified buckets and rehearsal prefix to a new directory")
    parser.add_argument("--samples-dir", type=Path, help="Join all three historical rollout files")
    parser.add_argument("--snapshot", type=Path, help="Retokenize all pairs with a local Mini snapshot")
    parser.add_argument("--font-dir", type=Path)
    parser.add_argument("--figure-mono-font", type=Path)
    parser.add_argument("--allow-root", action="store_true")
    parser.add_argument("--historical-r2", type=Path, help="Rerender the full historical pool and verify transfer")
    args = parser.parse_args()
    require(bool(args.font_dir) == bool(args.figure_mono_font), "Supply both renderer paths")
    context = (
        pinned_renderer(args.font_dir, args.figure_mono_font, allow_root=args.allow_root)
        if args.font_dir
        else nullcontext()
    )
    with context as renderer:
        payloads = rebuild(
            args.data,
            samples_dir=args.samples_dir,
            renderer=renderer,
            historical=args.historical_r2,
            snapshot=args.snapshot,
        )
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, payload in payloads.items():
            (args.out / name).write_bytes(payload)
    sys.stdout.write(json.dumps({name: full.sha256(payload) for name, payload in payloads.items()}) + "\n")


if __name__ == "__main__":
    main()
