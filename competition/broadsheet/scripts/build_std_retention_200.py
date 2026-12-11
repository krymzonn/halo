#!/usr/bin/env python3
"""Rebuild the frozen retention evaluation from pinned local inputs."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from competition.broadsheet.scripts import build_rehearsal_200 as rehearsal  # noqa: E402
from competition.broadsheet.scripts.build_rehearsal_200 import (  # noqa: E402
    audit_fields,
    canonical,
    local_reference,
    message,
    require,
)
from competition.broadsheet.scripts.cohort3_build_files import (  # noqa: E402
    digest,
    file_sha256,
    publish_dataset,
    verify_sha256,
)
from competition.broadsheet.scripts.cohort3_tool_cases import tool_rows  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
DATASET_SHA256 = "ed1366631bb43a3ca3a2a28966aa61c84248b511aa7e8ba0cf7ac642efc12b43"
GSM, ARC, _, MMLU, *_ = rehearsal.BENCHMARK_EXCLUSIONS
IF_FILE = "ifeval_input_data.jsonl"
IF_PIN = {
    "source": "google/IFEval",
    "config": "default",
    "split": "train",
    "revision": "966cd89545d6b6acfd7638bc708b98261ca58e84",
    "license": "Apache-2.0",
    "path": IF_FILE,
    "sha256": "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2",
}
# Reviewed across 18 self-contained constraint families, including conjunctions.
IF_KEYS = (
    3563,
    3224,
    3263,
    1098,
    3743,
    2136,
    1367,
    1759,
    3753,
    1075,
    1148,
    1131,
    357,
    2314,
    1934,
    1886,
    2752,
    3057,
    1322,
    2567,
    2602,
    1675,
    3595,
    3109,
    2716,
    3478,
    201,
    2921,
    2977,
    3615,
    32,
    2398,
    3001,
    2015,
    281,
    2395,
    1508,
    1107,
    3376,
    1242,
    1658,
    3084,
    3680,
    1619,
    142,
    3619,
    1305,
    2616,
    1705,
    1237,
)
SUBJECTS = (
    "abstract_algebra",
    "astronomy",
    "business_ethics",
    "college_mathematics",
    "conceptual_physics",
    "econometrics",
    "electrical_engineering",
    "elementary_mathematics",
    "formal_logic",
    "global_facts",
    "high_school_geography",
    "high_school_macroeconomics",
    "high_school_mathematics",
    "high_school_microeconomics",
    "high_school_physics",
    "high_school_psychology",
    "high_school_statistics",
    "high_school_us_history",
    "high_school_world_history",
    "logical_fallacies",
    "management",
    "marketing",
    "philosophy",
    "sociology",
    "world_religions",
)


def rank(value):
    return digest("cohort3-standard-v1:" + str(value))


def benchmark_row(source, idx, raw, skill, system, prompt, answer, **details):
    return {
        "id": f"c3-{source.repo.split('/')[1]}-{idx}",
        "skill": skill,
        "tools": [],
        "reasoning_effort": "none",
        "messages": [message("system", system), message("user", prompt)],
        "grader": {"answer": answer},
        "provenance": {**rehearsal.provenance(source, idx, raw, **details), "split": source.split},
    }


def math_rows(cache):
    groups = defaultdict(list)
    for idx, raw in enumerate(rehearsal.source_rows(GSM, cache)):
        verified = rehearsal.format_math(raw)
        if verified:
            groups[min(len(verified[1]), 5)].append((idx, raw))
    for ops in range(1, 6):
        candidates = sorted(groups[ops], key=lambda pair: rank(pair[0]))
        require(len(candidates) >= 10, "Insufficient GSM8K stratum")
        for idx, raw in candidates[:10]:
            answer = raw["answer"].rsplit("####", 1)[1].strip().replace(",", "")
            yield benchmark_row(
                GSM,
                idx,
                raw,
                "math",
                "Finish with the numeric answer alone on the last line.",
                raw["question"],
                answer,
                operation_stratum=str(ops) if ops < 5 else "5+",
            )


def mc_rows(source, cache):
    groups = defaultdict(list)
    for idx, raw in enumerate(rehearsal.source_rows(source, cache)):
        # Missing story context (179); ambiguous or poor distractors (747, 523).
        if source == ARC and idx in {179, 747, 523}:
            continue
        choices, pos = rehearsal.read_choices(source, raw)
        if len(choices) != 4 or len(set(choices)) != 4 or not all(choices):
            continue
        if source == MMLU and raw["subject"] not in SUBJECTS:
            continue
        if len(raw["question"].strip()) < 12:
            continue
        groups[raw.get("subject"), pos].append((idx, raw, choices))
    # Balance by selection, never by moving an option that refers to another option.
    for i in range(25):
        pos = (i + (1 if source == MMLU else 0)) % 4
        subject = SUBJECTS[i] if source == MMLU else None
        group = groups[subject, pos]
        idx, raw, choices = min(group, key=lambda v: rank(v[0]))
        group.remove((idx, raw, choices))
        options = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCD", choices, strict=True))
        yield benchmark_row(
            source,
            idx,
            raw,
            "gk",
            "Answer with the single correct option letter.",
            raw["question"].strip() + "\n\n" + options,
            "ABCD"[pos],
            benchmark_answer=raw.get("answerKey", pos),
            **({"subject": subject} if subject else {}),
        )


def if_rows(cache):
    path = verify_sha256(cache / IF_FILE, IF_PIN["sha256"])
    for i, raw in enumerate(local_reference(path)):
        if raw["key"] in IF_KEYS:
            yield {
                "id": f"c3-ifeval-{raw['key']}",
                "skill": "if",
                "tools": [],
                "reasoning_effort": "none",
                "messages": [message("user", raw["prompt"])],
                "grader": {k: raw[k] for k in ("instruction_id_list", "kwargs")},
                "provenance": {
                    **{k: IF_PIN[k] for k in ("source", "config", "split", "revision", "license")},
                    "source_id": f"google/IFEval:{raw['key']}",
                    "key": raw["key"],
                    "source_row_index": i,
                    "source_row_sha256": digest(canonical(raw)),
                },
            }


def audit(rows, reference_root):
    # Index the small eval side and stream *every* reference, including long wiki texts.
    # Check individual paragraph containment too, so an embedded prompt isn't hidden by an article.
    index = rehearsal.OverlapIndex()
    short_shapes = set()

    def numeric_shapes(fields):
        # The shared near-duplicate index starts at seven words; a short
        # identifier lookup can still differ only in its numbers.
        return {
            rehearsal.normalize(rehearsal.NUMBERS.sub(" NUM ", text))
            for text in fields["exact_prompt"]
            if len(text.split()) < 7 and rehearsal.NUMBERS.search(text)
        }

    for row in rows:
        fields = audit_fields(row)
        shapes = numeric_shapes(fields)
        require(not index.matches(fields) and not shapes & short_shapes, f"Within-suite overlap: {row['id']}")
        short_shapes.update(shapes)
        index.add(fields)
    refs = {}

    def check(path, records, count):
        checks = Counter(dict.fromkeys(rehearsal.AUDIT_CHECKS, 0))
        ids = set()
        for row in records:
            require(row["id"] not in ids, f"Duplicate reference ID in {path}")
            ids.add(row["id"])
            fields = audit_fields(row)
            matches = index.matches(fields)
            if not matches and short_shapes & numeric_shapes(fields):
                matches = ["near_prompt"]
            if not matches and any(
                index.is_near(p)
                for s in fields["exact_prompt"]
                if len(s) > 500
                for p in s.splitlines()
                if len(p.split()) >= 7
            ):
                matches = ["near_prompt"]
            checks.update(matches)
            require(not matches, f"{path}:{row['id']}: {matches}")
        require(len(ids) == count, f"Wrong number of reference IDs: {path}")
        refs[path] = {"rows": count, "sha256": file_sha256(reference_root / path), "checks": dict(checks)}

    for path, count in (
        ("data/tersheet_v3_rehearsal/rehearsal_200.jsonl", 200),
        ("data/tersheet_v3_sft_pilot/retention_100.jsonl", 100),
        ("data/tersheet_v3_full_wc406/train.jsonl", 469),
    ):
        check(path, local_reference(reference_root / path), count)
    stage = "data/tersheet_v3_ag94_reh100/train.jsonl"
    accepted = {
        r["id"]: r["provenance"]["source"]["source_sha256"]
        for r in local_reference(reference_root / stage)
        if r["provenance"]["stage_kind"] == "tersheet"
    }
    require(len(accepted) == 94, "Expected 94 staged Astra-Gold articles")
    for batch, n, expected in (
        ("astra_gold30_iter3", 30, 27),
        ("astra_gold40_b2", 40, 32),
        ("astra_gold40_b3", 40, 35),
    ):
        path = f"results/{batch}/sources_{n}.jsonl"
        selected = [r for r in local_reference(reference_root / path) if r["id"] in accepted]
        for row in selected:
            require(digest(row["source"]) == accepted.pop(row["id"]), "Astra-Gold source mismatch")
        check(path, selected, expected)
        refs[path]["selected_ids"] = sorted(r["id"] for r in selected)
    require(not accepted, "Missing Astra-Gold article")
    return {
        "overlap": 0,
        "within_pool_overlap": 0,
        "references": refs,
        "gold_selection": {"path": stage, "sha256": file_sha256(reference_root / stage)},
        "method": (
            "Plan-28 audit_fields and OverlapIndex: exact and NFKC/casefold IDs and prompts, "
            "raw/canonical/source/normalized SHA-256, choice-order invariant stems, numeric masking; "
            "8-gram Jaccard >0.15 or 3-gram Jaccard >=0.55 / containment >=0.82 (>=4 hits), "
            "or 3-gram Jaccard >=0.28 with sequence ratio >=0.82. Also test article paragraphs."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, help="directory containing pinned benchmark files")
    parser.add_argument(
        "--reference-root", type=Path, required=True, help="root containing the historical exclusion files"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = sorted(
        [
            *math_rows(args.cache),
            *mc_rows(ARC, args.cache),
            *mc_rows(MMLU, args.cache),
            *if_rows(args.cache),
            *tool_rows(),
        ],
        key=lambda r: rank(r["id"]),
    )
    skills = Counter(r["skill"] for r in rows)
    require(skills == dict.fromkeys(("math", "if", "gk", "tool"), 50), "Wrong skill counts")
    overlap = audit(rows, args.reference_root)
    data = "".join(canonical(row) + "\n" for row in rows).encode()
    require(digest(data) == DATASET_SHA256, "Rebuilt std_retention_200 differs from the frozen digest")
    manifest = {
        "dataset": "std_retention_200.jsonl",
        "rows": len(rows),
        "per_skill": skills,
        "sha256": DATASET_SHA256,
        "chat": {
            "model": rehearsal.MODEL,
            "revision": rehearsal.MODEL_REV,
            "reasoning_effort": "none",
            "template_sha256": rehearsal.SNAPSHOT_HASHES["chat_template.jinja"],
        },
        "source_counts": Counter(r["provenance"]["source"] for r in rows),
        "split": "eval-only",
        "sources": [
            GSM.pin(),
            ARC.pin(),
            MMLU.pin(),
            IF_PIN,
            {
                "source": "local-original",
                "config": "native-tools",
                "license": "CC0-1.0",
                "revision": "cohort3-tools-v1",
                "split": "eval",
            },
        ],
        "gk_positions": Counter(r["grader"]["answer"] for r in rows if r["skill"] == "gk"),
        "if_strata": Counter(k for r in rows if r["skill"] == "if" for k in r["grader"]["instruction_id_list"]),
        "if_strict_reference": "https://github.com/google-research/google-research/blob/"
        "e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/instructions.py",
        "sampling": "SHA-ranked; 10 per GSM8K verified annotated operation count 1/2/3/4/5+; original ARC/MMLU option order, "
        "one MMLU item per selected subject. IFEval official prompts stratified by strict constraint "
        "type (dataset labels this file train); source keys and kwargs preserved verbatim.",
        "tool_modes": Counter(r["grader"]["mode"] for r in rows if r["skill"] == "tool"),
        "overlap_audit": overlap,
        "code_sha256": {
            p: file_sha256(SCRIPTS / p)
            for p in (
                "build_std_retention_200.py",
                "build_rehearsal_200.py",
                "cohort3_tool_cases.py",
                "cohort3_build_files.py",
                "eval_std_retention_200.py",
                "eval_general_retention.py",
            )
        },
    }
    receipt = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    publish_dataset(args.out_dir, {manifest["dataset"]: data, "std_retention_200_manifest.json": receipt})


if __name__ == "__main__":
    main()
