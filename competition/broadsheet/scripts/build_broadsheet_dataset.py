#!/usr/bin/env python3
"""Ingest, seal, and audit broadsheet data without spending API credits by default."""

import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    from dataset_pipeline import common, dedup
    from dataset_pipeline.partners import configure_firecrawl, configure_teachers, run_firecrawl, run_teachers
else:
    from .dataset_pipeline import common, dedup
    from .dataset_pipeline.partners import configure_firecrawl, configure_teachers, run_firecrawl, run_teachers


def _read_text(path):
    return path.read_bytes().decode("utf-8")


def intake_item(row):
    """Pin the exact prompted cut and retain raw/full provenance for dedup."""
    provenance = row.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("provenance must be an object")
    if "license" not in provenance and "license" in row:
        provenance = {**provenance, "license": row["license"]}
    row = {**row, "provenance": provenance}
    raw = row.get("raw_source", row.get("full_source", row.get("source")))
    cut = row.get("cut_offsets", provenance.get("cut_offsets"))
    source = row.get("excerpt", row.get("source"))
    if cut is not None:
        if not (isinstance(raw, str) and isinstance(cut, list) and len(cut) == 2
                and all(type(pos) is int for pos in cut) and 0 <= cut[0] < cut[1] <= len(raw)):
            raise ValueError("cut_offsets must be a valid [start, end) in the full source")
        sliced = raw[cut[0]:cut[1]]
        if source not in (None, raw, sliced, sliced.replace("\r\n", "\n").replace("\r", "\n")):
            raise ValueError("excerpt differs from the supplied cut")
        source = sliced
    elif isinstance(raw, str) and isinstance(source, str):
        offset = raw.find(source)
        if offset >= 0:
            cut = [offset, offset + len(source)]
    if not isinstance(source, str) or not isinstance(raw, str):
        raise ValueError("source and full/raw source must be text")
    if cut is None:
        raise ValueError("excerpt must be a verbatim substring with a recoverable cut")
    common.review_source({**row, "source": source})
    clean = dedup.normalize(source)
    if not clean:
        raise ValueError("source contains no indexable evidence")
    row = {**row, "source": source, "cut_offsets": cut, "raw_sha256": common.sha256(raw),
           "scrubbed_sha256": common.sha256(clean)}
    if raw != source.replace("\r\n", "\n").replace("\r", "\n"):
        row["raw_source"] = raw
    row.pop("excerpt", None)
    for key in ("domain", "shape", "page_demand"):
        if key in row and (not isinstance(row[key], str) or not row[key].strip()):
            raise ValueError(f"{key} must be nonempty text")
    if "quantitative" in row and type(row["quantitative"]) is not bool:
        raise ValueError("quantitative must be boolean when supplied")
    kind = row.get("kind", provenance.get("kind", "real"))
    if kind not in ("real", "synthetic"):
        raise ValueError("kind must be real or synthetic")
    item = common.make_item({**row, "kind": kind})
    if kind == "synthetic" and not any(k.startswith(("scenario-", "family:")) for k in dedup.lineage_keys(item)):
        raise ValueError("synthetic sources need explicit scenario lineage; a seed is not a family")
    if dedup.is_fresh_lineage(item):
        raise ValueError("judge-fresh scenario families cannot enter dataset intake or splits")
    return item


def ingest_local(args):
    if any(path.resolve() == args.out.resolve() for path in args.inputs):
        raise ValueError("local input and output paths must be distinct")
    defaults = {"provenance": {}}
    for key in ("mode", "kind", "domain"):
        if (value := getattr(args, key)) is not None:
            defaults[key] = value
    for key in ("license", "family"):
        if (value := getattr(args, key)) is not None:
            defaults["provenance"][key] = value
    items = []
    for path in args.inputs:
        if path.suffix.lower() == ".jsonl":
            rows = common.read_jsonl(path)
        elif path.suffix.lower() in (".md", ".markdown", ".txt"):
            rows = [{"source": _read_text(path), "provenance": {"local_name": path.name}}]
        else:
            raise ValueError("local input must have .md, .markdown, .txt or .jsonl extension")
        for number, row in enumerate(rows, 1):
            try:
                provenance = row.get("provenance", {})
                if not isinstance(provenance, dict):
                    raise ValueError("provenance must be an object")
                items.append(intake_item({**defaults, **row, "provenance": {**defaults["provenance"], **provenance}}))
            except ValueError as error:
                raise ValueError(f"{path}: row {number}: {error}") from None
    if not items:
        raise ValueError("no approved sources")
    if not args.dry_run:
        common.write_jsonl(args.out, items)
    return {"dry_run": args.dry_run, "items": len(items)}


def _retention_row(row):
    if row.get("partition") not in ("sft", "retention_eval"):
        raise ValueError("retention rows require partition sft or retention_eval")
    if row.get("source") or not (row.get("messages") or row.get("prompt")):
        raise ValueError("retention rows require ordinary chat messages or prompt, not broadsheet source")
    if any(marker in common.canonical_json(row) for marker in ("# kospec-sheet", "````kos", "```typst", common.SYSTEM)):
        raise ValueError("sheet markers are not allowed in retention rows")
    row_id = row.get("id", common.sha256(common.canonical_json(row)))
    row = {**row, "id": row_id, "general": True, "_locked_partition": row["partition"]}
    for _, text in dedup._texts(row):
        common.review_source({"source": text, "provenance": row.get("provenance", {})})
    return row


def _publish(dest, emit):
    dest = dest.absolute()
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError("use a new or empty output directory; sealed files are immutable")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".seal-", dir=dest.parent) as tmp:
        staged = Path(tmp) / "dataset"
        staged.mkdir()
        emit(staged)
        os.rename(staged, dest)


def _split_audit(audit, rows):
    counts = Counter()
    slices = Counter()
    for row in rows:
        partition = row["partition"]
        counts[partition] += 1
        tag = (partition, "general" if row.get("general") else row["kind"], row.get("domain", "unknown"),
               row.get("shape", "unknown"), row.get("quantitative"), row.get("page_demand", "unknown"))
        slices[tag] += 1
    audit["counts"] = {p: counts[p] for p in (*dedup.PARTITIONS, "retention_eval")}
    audit["strata"] = [
        {"partition": p, "kind": k, "domain": d, "shape": s, "quantitative": q, "page_demand": page, "items": n}
        for (p, k, d, s, q, page), n in sorted(slices.items(), key=lambda pair: common.canonical_json(pair[0]))
    ]
    return audit


def split(args):
    rows, excluded = [], []
    for path in args.inputs:
        for number, row in enumerate(common.read_jsonl(path), 1):
            if row.get("partition") in (*dedup.PARTITIONS, "retention_eval") and "family_id" in row:
                raise ValueError("previously sealed rows cannot be repartitioned")
            try:
                item = intake_item(row)
            except ValueError as error:
                excluded.append({"file": path.name, "row": number, "reason": str(error)})
                continue
            item.pop("_locked_partition", None)
            if item.get("fixture") is True or item.get("dev_only") is True or any(
                    item["provenance"].get(k) is True for k in ("fixture", "dev_only")):
                item["_locked_partition"] = "dev"
            rows.append(item)
    for path in args.retention:
        rows.extend(_retention_row(row) for row in common.read_jsonl(path))
    if not rows:
        raise ValueError("no approved rows to split")
    assigned, index, audit = dedup.split_families(rows, args.seed, args.weights)
    audit = _split_audit(audit, assigned)
    audit["excluded"] = excluded
    if not args.dry_run:
        def emit(dest):
            for partition in (*dedup.PARTITIONS, "retention_eval"):
                common.write_jsonl(dest / f"{partition}.jsonl",
                                   (row for row in assigned if row["partition"] == partition))
            index.save(dest / "train_index.json")
            common.write_json(dest / "split_audit.json", audit)

        _publish(args.out_dir, emit)
    return {"dry_run": args.dry_run, "counts": audit["counts"], "families": len(audit["families"]),
            "excluded": len(excluded), "cross_split_matches": audit["cross_split_matches"]}


_ARTIFACTS = ("kos", "typst", "visible_typst", "visible_units", "claim_signatures", "inputs",
              "outputs", "output", "completion", "completions", "messages", "chosen", "rejected",
              "prompt", "candidate_completion", "tools")


def audit_artifacts(args):
    """Recheck generated evidence without moving a single frozen family."""
    index = dedup.FrozenIndex.load(args.index)
    origins = {entry.id: entry for entry in index.entries}
    clear, quarantine = [], []
    for row in common.read_jsonl(args.input):
        item_id = row.get("item_id", row.get("id"))
        origin = origins.get(item_id)
        if not origin:
            raise ValueError("artifact item_id must refer to an existing sealed source")
        candidate = {"id": item_id, "partition": origin.partition, "family_id": origin.family,
                     **{key: row[key] for key in _ARTIFACTS if key in row}}
        if "source" in row:
            candidate["source"] = row["source"]  # Includes any reworded or newly selected prompt source.
        if not any(key in candidate for key in _ARTIFACTS):
            raise ValueError("no auditable artifacts in row")
        hit = index.collision(candidate, cross_only=True)
        if hit:
            quarantine.append({"item_id": item_id, "artifact_sha256": common.sha256(common.canonical_json(row)), **hit})
        else:
            index.add(candidate)
            clear.append({**row, "item_id": item_id, "partition": origin.partition, "family_id": origin.family})
    report = {"noncolliding": len(clear), "quarantined": len(quarantine), "collisions": quarantine,
              "input_index_sha256": common.sha256(_read_text(args.index)), "gold_accepted": 0}
    if not args.dry_run:
        def emit(dest):
            common.write_jsonl(dest / "overlap_clear.jsonl", clear)
            index.save(dest / "train_index.json")
            common.write_json(dest / "artifact_audit.json", report)

        _publish(args.out_dir, emit)
    return report


def _weights(text):
    try:
        weights = tuple(map(int, text.split(",")))
    except ValueError:
        weights = ()
    if len(weights) != 4 or min(weights) < 0 or not sum(weights):
        raise argparse.ArgumentTypeError("give four nonnegative weights SFT,GRPO,DEV,HELDOUT with positive total")
    return weights


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", dest="global_dry_run", action="store_true",
                        help="preview/validate without writing rows or calling a provider")
    commands = parser.add_subparsers(dest="command", required=True)
    local = commands.add_parser("ingest-local", help="prepare licensed local Markdown, text or JSONL")
    local.add_argument("inputs", nargs="+", type=Path)
    local.add_argument("--out", type=Path, required=True)
    local.add_argument("--license")
    local.add_argument("--family")
    local.add_argument("--domain")
    local.add_argument("--mode", choices=("handbook", "briefing"))
    local.add_argument("--kind", choices=("real", "synthetic"))
    local.add_argument("--dry-run", action="store_true")
    local.set_defaults(run=ingest_local)
    firecrawl = commands.add_parser("ingest-firecrawl", help="plan or mock bounded Firecrawl ingestion")
    configure_firecrawl(firecrawl)
    firecrawl.set_defaults(run=run_firecrawl)
    seal = commands.add_parser("split", help="seal connected source families and freeze overlap index")
    seal.add_argument("inputs", nargs="+", type=Path)
    seal.add_argument("--out-dir", type=Path, required=True)
    seal.add_argument("--seed", default="0")
    seal.add_argument("--weights", type=_weights, default=dedup.DEFAULT_WEIGHTS)
    seal.add_argument("--retention", type=Path, action="append", default=[])
    seal.add_argument("--dry-run", action="store_true")
    seal.set_defaults(run=split)
    teachers = commands.add_parser("draft-teachers", help="plan or mock the three teacher stages")
    configure_teachers(teachers)
    teachers.set_defaults(run=run_teachers)
    artifacts = commands.add_parser("audit-artifacts", help="quarantine generated cross-split duplicates")
    artifacts.add_argument("--index", type=Path, required=True)
    artifacts.add_argument("--input", type=Path, required=True)
    artifacts.add_argument("--out-dir", type=Path, required=True)
    artifacts.add_argument("--dry-run", action="store_true")
    artifacts.set_defaults(run=audit_artifacts)
    args = parser.parse_args(argv)
    args.dry_run = args.global_dry_run or args.dry_run
    try:
        result = args.run(args)
        if result is not None:
            print(common.canonical_json(result))
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
