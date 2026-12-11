# ruff: noqa: T201 -- CLI receipts
"""Rebuild and verify the frozen Cohort-3 SFT bundle using local inputs."""

import argparse
import csv
import fcntl
import json
import math
import os
import random
import subprocess
import sys
import tarfile
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory

from competition.broadsheet.scripts import run_tersheet_v3_full as runner
from competition.broadsheet.scripts import stage_tersheet_pilot as pilot
from competition.broadsheet.scripts.build_cohort3_eval_48 import combined, identities, intersects
from competition.broadsheet.scripts.build_rehearsal_200 import OverlapIndex, audit_fields, normalize
from competition.broadsheet.scripts.dataset_pipeline.common import canonical_json, read_jsonl, write_jsonl
from competition.broadsheet.scripts.run_tersheet_dpo import encode_rehearsal
from competition.broadsheet.scripts.stage_tersheet_pilot import file_sha, indexed, require, text_sha
from competition.broadsheet.scripts.tersheet.lint import _fences, split_response

CHECKOUT = Path(__file__).resolve().parents[3]
TEMPLATE = Path(__file__).with_name("tersheet") / "tersheet_cohort3.typ"
CANONICAL_STAGE_SHA = "d48fdd9cfeb836270184220d38d82c9a05b9db1ac1b7bb60ba41136417128b03"
STAGE_REPORT = "stage_report.json"
TRAIN_FILES = ("train.jsonl", "packed_train.jsonl")
BATCHES = (("astra_gold30_iter3", 30), ("astra_gold40_b2", 40), ("astra_gold40_b3", 40))
HOLDOUTS = {
    "eval_24.jsonl": "data/tersheet_v3_sft_pilot",
    "eval_48.jsonl": "data/cohort3",
    "retention_100.jsonl": "data/tersheet_v3_sft_pilot",
    "std_retention_200.jsonl": "data/cohort3",
}
RATING_MODEL = "openai/gpt-6.2-astra-fast#medium"
PROTECTED, CANDIDATES, KEEP = 89, 308, 111
QUOTAS = {"math": 38, "gk": 37, "if": 37, "tool": 38}
CAP, SEED = 12_288, 42


def load_marker(path):
    require(path.is_file() and not path.is_symlink(), "Provide the regular canonical stage_report.json")
    marker = path.read_bytes()
    require(sha256(marker).hexdigest() == CANONICAL_STAGE_SHA, "Canonical stage report digest differs")
    return marker, json.loads(marker)


def verify_payload(bundle, canonical):
    for name in TRAIN_FILES:
        path = bundle / name
        require(
            path.is_file() and not path.is_symlink() and file_sha(path) == canonical["sha256"][name],
            f"{name}: payload differs from the canonical stage report",
        )


def require_digest(path, digest):
    require(file_sha(path) == digest, f"{path.name}: frozen input digest differs")
    return path


def load_metrics(path, template_sha):
    metrics = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for entry in csv.DictReader(stream):
            if entry["template"] != "v2" or entry["group"] not in ("gold", "wc406"):
                continue
            key = entry["group"], entry["id"]
            require(key not in metrics and entry["template_sha256"] == template_sha, f"Duplicate/stale {key}")
            require(
                entry["strict_one_page"] == "True"
                and entry["strict_pages"] == "1"
                and entry["strict_warnings"] == "0",
                f"Missing strict one-page pass: {key}",
            )
            metrics[key] = entry
    require(Counter(group for group, _ in metrics) == {"wc406": 406, "gold": 94}, "Incomplete v2 benchmark")
    return metrics


def sheet_features(row, entry, bench):
    _, user, assistant = row["messages"]
    source = user["content"].partition("\n\n")[2]
    completion = assistant["content"]
    require(
        entry["source_sha256"] == text_sha(source) == row["provenance"]["source"]["source_sha256"]
        and entry["completion_sha256"]
        == text_sha(completion)
        == row["provenance"]["accepted_target"]["completion_sha256"],
        f"{row['id']}: benchmark inputs differ from staged sheet",
    )
    kos, typst, findings = split_response(completion)
    kinds = [json.loads(body)["kind"] for label, body, _, _ in _fences(kos) if label == "plot"]
    require(kos.strip() and not findings and len(kinds) <= 1, f"{row['id']}: invalid Tersheet blocks")
    kind = kinds[0] if kinds else "none"
    figure = (bench / entry["report"]).with_name("figure.svg")
    require(
        kind in ("flow", "timeline", "bar", "curve", "regime", "none") and bool(kinds) == figure.is_file(),
        f"{row['id']}: invalid assessed plot",
    )
    return kos, kind, r"\$" in typst


def select_gold(root, name, count, expected, report, reserved_ids, reserved_titles):
    folder = root / "results" / name
    sources = indexed(folder / f"sources_{count}.jsonl")
    checkpoints = indexed(folder / "checkpoint.jsonl")
    require(len(sources) == count and sources.keys() == checkpoints.keys(), f"Expected {count} gold candidates")
    routing = json.loads((folder / "routing.json").read_bytes())
    require(routing["prompt_sha256"] == report["pins"]["prompt_sha256"], "Gold authoring prompt differs")
    receipts = {}
    for row in read_jsonl(folder / "wc/wc_audit.jsonl"):
        key = tuple(row[field] for field in ("id", "source_sha256", "completion_sha256", "pdf_sha256"))
        require(key not in receipts, f"Duplicate WC receipt for {key[0]}")
        receipts[key] = row["W"]

    ids, titles = set(reserved_ids), set(reserved_titles)
    targets = {}
    for key, doc in checkpoints.items():
        (grade,) = [a for a in doc["attempts"] if a["attempt"] == doc["best_attempt"]]
        if grade["strict_pass"] is not True:
            continue
        source = sources[key]
        attempt = folder / "documents" / key / f"attempt-{grade['attempt']}"
        assessed, pdf = (root / grade[field] for field in ("report", "pdf"))
        require(
            assessed.is_relative_to(attempt / "assessment")
            and assessed.name == "report.json"
            and assessed.is_file()
            and pdf == assessed.with_name("strict.pdf")
            and file_sha(folder / "best" / key / "source.md") == doc["source_sha256"] == text_sha(source["source"]),
            f"{key}: best artifacts differ from checkpoint",
        )
        generation = json.loads((attempt / "generation.json").read_bytes())
        completion = generation["completion"]
        receipt = key, doc["source_sha256"], text_sha(completion), file_sha(pdf)
        if receipts[receipt] == 1.0 and grade["fill"]["combined_pct"] >= 70 and grade["body_imbalance"] <= 0.25:
            title = source["title"].strip().casefold()
            require(key.casefold() not in ids and title not in titles, f"Gold ID/title overlap: {key}")
            ids.add(key.casefold())
            titles.add(title)
            targets[key] = {
                "id": key,
                "report": grade["report"],
                "origin": name,
                "teacher_model": generation["model"],
                "completion": completion,
            }
    require(len(targets) == expected, f"Expected {expected} pristine gold targets, found {len(targets)}")
    return sources, targets


def load_scores(path, kos_hashes, agent_hash):
    scores = indexed(path)
    require(scores.keys() == kos_hashes.keys(), "Kospec checkpoint does not match the candidate pool")
    sessions = set()
    for key, score in scores.items():
        value, reason = score["score"], score["reason"]
        costs, session = score["step_finish_costs"], score["session_id"]
        require(
            type(value) is int
            and 0 <= value <= 100
            and isinstance(reason, str)
            and len(reason.split()) == 10
            and isinstance(costs, list)
            and costs
            and all(type(cost) in (int, float) and cost == 0 for cost in costs)
            and isinstance(session, str)
            and session.startswith("ses_")
            and session not in sessions
            and score["model"] == RATING_MODEL
            and score["auth"] == "openai_oauth"
            and score["kos_sha256"] == kos_hashes[key]
            and score["agent_sha256"] == agent_hash,
            f"{key}: invalid or stale score receipt",
        )
        sessions.add(session)
    return scores


def select_elite(wc_rows, wc_receipts, metrics, bench, scores_path, report):
    pristine = {key for key, receipt in wc_receipts.items() if receipt["W"] == 1.0}
    sheets = {key: row for key, row in wc_rows.items() if row["provenance"]["stage_kind"] == "tersheet"}
    require(sheets.keys() == pristine, "wc406 differs from W=1.0 receipt set")
    protected_counts, dropped = Counter(), {}
    protected_ids, candidates, kos_hashes, kinds = [], {}, {}, {}
    layout_passes = protected_exceptions = 0
    for key, row in sheets.items():
        entry = metrics.pop(("wc406", key))
        require(
            all(entry[k] == wc_receipts[key][k] for k in ("source_sha256", "completion_sha256")),
            f"{key}: WC audit receipt mismatch",
        )
        kos, kind, currency = sheet_features(row, entry, bench)
        fill, imbalance = float(entry["assessment_page1_fill_pct"]), float(entry["body_imbalance"])
        layout_pass = fill >= 65 and imbalance <= 0.25
        kinds[key] = kind
        layout_passes += layout_pass
        if kind in ("curve", "regime"):
            protected_counts[kind] += 1
        protected_counts["escaped_currency"] += currency
        if kind in ("curve", "regime") or currency:
            protected_ids.append(key)
            protected_exceptions += not layout_pass
        elif layout_pass:
            candidates[key] = fill, imbalance
            kos_hashes[key] = text_sha(kos)
        else:
            dropped[key] = {"page1_fill_pct": fill, "body_imbalance": imbalance}
    require(not metrics, "Unmatched benchmark IDs")
    require(len(protected_ids) == PROTECTED and len(candidates) == CANDIDATES, "Unexpected wc406 selection pool")
    scores = load_scores(scores_path, kos_hashes, report["pins"]["kospec_agent_sha256"])
    # Preserve the source file's order after breaking score/fill/imbalance ties by ID.
    ranked = sorted(candidates, key=lambda key: (-scores[key]["score"], -candidates[key][0], candidates[key][1], key))
    elite_ids = set(protected_ids) | set(ranked[:KEEP])
    elite = [row for key, row in sheets.items() if key in elite_ids]
    require(len(elite) == PROTECTED + KEEP, "Unexpected elite wc406 count")
    values = sorted(row["score"] for row in scores.values())
    report["wc406"] = {
        "layout_passes": layout_passes,
        "min_page1_fill_pct": 65,
        "max_body_imbalance": 0.25,
        "protected_by_feature": protected_counts,
        "protected_union": len(protected_ids),
        "protected_below_thresholds": protected_exceptions,
        "dropped": dropped,
        "protected_ids": sorted(protected_ids),
        "selected_ranked_ids": ranked[:KEEP],
        "kospec_model": RATING_MODEL,
        "kospec_scores": {
            "rated": len(values),
            "min": values[0],
            "median": median(values),
            "p75": quantiles(values, n=4, method="inclusive")[2],
            "max": values[-1],
            "top_111_cutoff": values[-KEEP],
        },
    }
    return elite, Counter(kinds[key] for key in elite_ids)


def select_sheets(root, tokenizer, report, references):
    pins = report["pins"]
    bench = root / "results/cohort3/template_v2"
    metrics_path = require_digest(bench / "benchmark_rows.csv", pins["benchmark_sha256"])
    require_digest(TEMPLATE, pins["template_sha256"])
    metrics = load_metrics(metrics_path, pins["template_sha256"])
    wc_rows = indexed(require_digest(root / "data/tersheet_v3_full_wc406/train.jsonl", pins["wc406_train_sha256"]))
    wc_receipts = indexed(
        require_digest(root / "results/tersheet_v3_wc_audit/wc_audit.jsonl", pins["wc_audit_sha256"])
    )
    scores = require_digest(root / "results/cohort3/wc406_kospec_scores.jsonl", pins["kospec_scores_sha256"])
    reserved_ids, reserved_titles = set(), set()
    for source_rows in (wc_rows, references["eval_24.jsonl"], references["retention_100.jsonl"]):
        for row in source_rows.values():
            reserved_ids.add(row["id"].strip().casefold())
            title = row.get("title") or row.get("provenance", {}).get("source", {}).get("title")
            if title:
                reserved_titles.add(title.strip().casefold())

    system = require_digest(pilot.PROMPT, pins["prompt_sha256"]).read_text(encoding="utf-8")
    gold, gold_plots = [], Counter()
    for name, count in BATCHES:
        for path, digest in report["gold_sha256"][name].items():
            require_digest(root / "results" / name / path, digest)
        sources, targets = select_gold(
            root, name, count, report["gold_unique_per_batch"][name], report, reserved_ids, reserved_titles
        )
        batch, _ = pilot.build_task_rows(sources, targets, system, tokenizer)
        for row in batch:
            _, kind, _ = sheet_features(row, metrics.pop(("gold", row["id"])), bench)
            gold_plots[kind] += 2
            gold.extend({**row, "id": f"{row['id']}#ag{copy}"} for copy in (1, 2))
    require(len(gold) == 188, "Unexpected Astra-Gold count")
    elite, elite_plots = select_elite(wc_rows, wc_receipts, metrics, bench, scores, report)
    report["plots_by_training_row"] = {
        "gold": gold_plots,
        "elite_wc406": elite_plots,
        "all_sheets": gold_plots + elite_plots,
    }
    return gold, elite


def audit_holdouts(rows, references):
    eval48 = combined({key: identities(row) for key, row in references["eval_48.jsonl"].items()})
    indexes = {}
    for name, reference in references.items():
        idx = OverlapIndex()
        for row in reference.values():
            idx.add(audit_fields(row))
        indexes[name] = idx
    seen_titles = {
        normalize(row["title"]) for name in ("eval_24.jsonl", "eval_48.jsonl") for row in references[name].values()
    }
    seen_sources = set()
    for row in rows:
        key = row["id"]
        require(not intersects(identities(row), eval48), f"{key}: eval_48 identity overlap")
        fields = audit_fields(row)
        if row["provenance"]["stage_kind"] == "tersheet":
            meta = row["provenance"]["source"]
            # Audit the unsuffixed article ID, wiki ID and the exact source body.
            raw = row["messages"][1]["content"].partition("\n\n")[2]
            for field, values in audit_fields({**meta, "source": raw}).items():
                fields[field].update(values)
            if key.endswith("#ag2"):
                require(meta["id"] in seen_sources, "Gold copy lacks its first occurrence")
            else:
                title = normalize(meta["title"])
                require(meta["id"] not in seen_sources and title not in seen_titles, f"Repeated article: {key}")
                seen_sources.add(meta["id"])
                seen_titles.add(title)
        for name, idx in indexes.items():
            matches = idx.matches(fields)
            require(not matches, f"{key}: {name} overlap: {matches}")


def sample_rehearsal(pool, expected_counts):
    require(len(pool) == 200 and Counter(row["skill"] for row in pool) == expected_counts, "Unexpected rehearsal pool")
    rng = random.Random(SEED)
    return [
        row for skill in pilot.SKILLS for row in rng.sample([r for r in pool if r["skill"] == skill], QUOTAS[skill])
    ]


def pack_rows(bundle, rows, groups, tokenizer, config, eos_ids):
    pack = {"max_seq_length": CAP, "packing_strategy": "bfd", "assistant_only": True, "sft_eos_ids": eos_ids}
    _, examples = runner.build_packed_batches(rows, tokenizer, config, None, CAP, pack)
    expected, supervised = Counter(), Counter()
    for row, side in zip(rows, encode_rehearsal(tokenizer, rows), strict=True):
        labels = [-100] * len(side.ids)
        for i in side.targets:
            labels[i] = side.ids[i]
        expected[tuple(side.ids), tuple(labels)] += 1
        supervised[groups[row["id"]]] += len(side.targets)
    require(expected == runner.packed_document_counts(examples), "Packed documents or assistant labels changed")
    require(max(len(p["input_ids"]) for p in examples) <= CAP, "Oversize BFD pack")
    write_jsonl(bundle / "packed_train.jsonl", examples)
    pack.update(
        packs=len(examples),
        documents=len(rows),
        tokens=sum(len(p["input_ids"]) for p in examples),
        max_full_tokens=max(max(p["seq_lengths"]) for p in examples),
        supervised_tokens=supervised.total(),
        steps_per_epoch_at_grad_accum_8=math.ceil(len(examples) / 8),
        supervised_tokens_by_group=supervised,
        supervised_share_pct={group: n * 100 / supervised.total() for group, n in supervised.items()},
    )
    return pack


def stage(bundle, root, tokenizer, config, canonical):
    report = {key: canonical[key] for key in ("pins", "gold_sha256", "gold_unique_per_batch")}
    report.update(ready=True, stage="cohort3", shuffle_seed=SEED)
    references = {}
    for name, directory in HOLDOUTS.items():
        receipt = canonical["holdouts"][name]
        references[name] = indexed(require_digest(root / directory / name, receipt["sha256"]))
        require(len(references[name]) == receipt["rows"], f"Unexpected size: {name}")
    gold, elite = select_sheets(root, tokenizer, report, references)
    pool = require_digest(root / "data/tersheet_v3_rehearsal/rehearsal_200.jsonl", report["pins"]["rehearsal_sha256"])
    sample = sample_rehearsal(list(indexed(pool).values()), report["pins"]["rehearsal_pool_counts"])
    report["rehearsal"] = {"sample_seed": SEED, "per_skill": QUOTAS, "rows": len(sample)}
    mix = {"gold": gold, "elite_wc406": elite, "rehearsal": sample}
    rows = gold + elite + sample
    groups = {row["id"]: group for group, docs in mix.items() for row in docs}
    require(len(groups) == len(rows), "Duplicate training IDs")
    report["doc_breakdown"] = {group: len(docs) for group, docs in mix.items()}
    report["doc_share_pct"] = {group: len(docs) * 100 / len(rows) for group, docs in mix.items()}
    audit_holdouts(rows, references)
    report["holdouts"] = {name: canonical["holdouts"][name] | {"overlap": 0} for name in references}
    random.Random(SEED).shuffle(rows)
    write_jsonl(bundle / "train.jsonl", rows)
    report["halo"] = pack_rows(bundle, rows, groups, tokenizer, config, canonical["halo"]["sft_eos_ids"])
    report["sha256"] = {name: file_sha(bundle / name) for name in TRAIN_FILES}
    return report


def configure_historical_halo(scratch, pins):
    require("halo" not in sys.modules, "Run staging in a fresh process without Halo preloaded")
    archive = scratch / "halo.tar"
    subprocess.run(
        ["git", "-C", str(CHECKOUT), "archive", f"--output={archive}", pins["halo_commit"], "halo"],
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
        check=True,
    )
    with tarfile.open(archive) as source:
        source.extractall(scratch, filter="data")
    sys.path.insert(0, str(scratch))
    sys.dont_write_bytecode = True
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        CUDA_VISIBLE_DEVICES="",
        HF_HOME=str(scratch / "hf"),
        HF_DATASETS_CACHE=str(scratch / "cache"),
        TMPDIR=str(scratch),
    )


def rebuild(root, scratch, snapshot, marker, canonical):
    require(
        all(not scratch.is_relative_to(path) for path in (root, CHECKOUT, snapshot.resolve())),
        "Scratch must be outside the checkout, historical inputs and tokenizer snapshot",
    )
    output = scratch / "train_cohort3"
    if output.exists() or output.is_symlink():
        require(output.is_dir() and not output.is_symlink(), "Existing output must be a regular bundle directory")
        require(load_marker(output / STAGE_REPORT)[0] == marker, "Existing output marker differs")
        verify_payload(output, canonical)
        return output
    pins = canonical["pins"]
    for name, digest in pins["snapshot_sha256"].items():
        require_digest(snapshot / name, digest)
    require(not (snapshot / "generation_config.json").exists(), "Unexpected Mini generation config")
    for pkg, expected in pins["cpu_dependencies"].items():
        require(version(pkg) == expected, f"Expected {pkg}=={expected} in the CPU staging environment")

    with TemporaryDirectory(dir=scratch, prefix=".stage-cohort3-") as temp:
        work = Path(temp)
        configure_historical_halo(work, pins)

        from transformers import AutoConfig, AutoTokenizer  # noqa: PLC0415 -- optional outside CPU rebuild

        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        tokenizer.pad_token = "<|endoftext|>"
        config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
        config._attn_implementation = "sdpa"
        bundle = work / "bundle"
        bundle.mkdir()
        report = stage(bundle, root, tokenizer, config, canonical)
        verify_payload(bundle, canonical)
        require((canonical_json(report) + "\n").encode("utf-8") == marker, "Rebuilt stage report differs")
        (bundle / STAGE_REPORT).write_bytes(marker)
        bundle.rename(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("rebuild", help="Rebuild and audit both training JSONLs in scratch")
    build.add_argument("--inputs-root", type=Path, required=True, help="Root of the historical data and receipt tree")
    build.add_argument(
        "--tokenizer-snapshot", type=Path, required=True, help="Directory with pinned local Mini assets"
    )
    build.add_argument(
        "--scratch", type=Path, required=True, help="Existing external directory for the rebuilt bundle"
    )
    verify = subparsers.add_parser("verify", help="Match an existing training payload to the canonical marker")
    verify.add_argument("--bundle", type=Path, required=True)
    for command in (build, verify):
        command.add_argument("--canonical-marker", type=Path, required=True, help="Unmodified SFT stage_report.json")
    args = parser.parse_args(argv)
    marker, canonical = load_marker(args.canonical_marker)
    if args.command == "verify":
        verify_payload(args.bundle, canonical)
    else:
        root, scratch = args.inputs_root.resolve(), args.scratch.resolve()
        lock = os.open(scratch, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            rebuild(root, scratch, args.tokenizer_snapshot.absolute(), marker, canonical)
        finally:
            os.close(lock)
    print(json.dumps({"stage_sha256": CANONICAL_STAGE_SHA, "sha256": canonical["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
