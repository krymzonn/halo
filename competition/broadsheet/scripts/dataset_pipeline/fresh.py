"""Compose a replayable judge set using only local sources and code."""

import hashlib
import json
import re
from collections import Counter, deque
from collections.abc import Iterator
from pathlib import Path
from random import Random

from .common import canonical_json, make_item, review_source, sha256, write_json, write_jsonl
from .dedup import FrozenIndex, is_fresh_lineage, normalize
from .fresh_scenarios import program_cells, shallow_programs, shallow_row, synthetic_row


VERSION = "broadsheet-fresh-v1"
DEFAULT_COUNT = 96
MAX_SOURCE_BYTES = 5600  # Intake size guard; this is not a tokenizer.
EXTRA_SOURCE_FIELDS = ("full_source", "raw_source", "excerpt")
TEXT_STRATA = ("domain", "shape", "page_demand", "format")
NUMERIC_EVIDENCE = re.compile(r"(?<![\w.])(?:\d+(?:[.,]\d+)?|\.\d+)(?!\w|\.\d)")


class RejectedSource(ValueError):
    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def random_for(seed: str, *stream: object) -> Random:
    return Random(int(sha256(canonical_json([VERSION, seed, *stream])), 16))


def parse_judge_line(raw: bytes) -> dict:
    try:
        row = json.loads(raw.decode("utf-8"))
        canonical_json(row).encode("utf-8")  # Reject non-finite numbers and unpaired surrogates.
    except (ValueError, RecursionError):
        raise RejectedSource("invalid_json", "expected one finite UTF-8 JSON object") from None
    if not isinstance(row, dict):
        raise RejectedSource("invalid_row", "expected an object")
    return row


def judge_item(row: dict) -> tuple[dict, dict]:
    source = row.get("source")
    if not isinstance(source, str) or not source.strip() or "\x00" in source:
        raise RejectedSource("invalid_source", "source must be nonempty text without NUL")
    if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise RejectedSource("source_too_long", f"source exceeds {MAX_SOURCE_BYTES} UTF-8 bytes")
    if not any(ch.isalnum() for ch in normalize(source)):
        raise RejectedSource("no_indexable_source", "source contains no indexable words or numbers")

    provenance = row.get("provenance")
    if not isinstance(provenance, dict):
        raise RejectedSource("invalid_provenance", "provenance must be an object")
    provenance = dict(provenance)
    if provenance.get("kind") == "synthetic" or is_fresh_lineage({"provenance": provenance}):
        raise RejectedSource("reserved_synthetic_lineage", "generated scenarios use the local catalog")
    if "license" not in provenance and (
        provenance.get("owned") is True or provenance.get("kind") in ("judge-authored", "judge-owned")
    ):
        provenance["license"] = "LicenseRef-Judge-Owned"
    if not isinstance(provenance.get("license"), str) or not provenance["license"].strip():
        raise RejectedSource("missing_license", "declare a redistribution license or owned excerpt")
    provenance["license"] = provenance["license"].strip()
    provenance.setdefault("kind", "real")
    if isinstance(row.get("id"), str) and row["id"].strip():
        provenance.setdefault("source_id", row["id"])
    if isinstance(provenance.get("work_id"), str) and provenance["work_id"].strip():
        provenance.setdefault("canonical_id", provenance["work_id"])
    try:
        review_source({**row, "provenance": provenance})
    except ValueError as error:
        message = str(error)
        reason = "license_not_cleared" if "license" in message else "source_not_cleared"
        raise RejectedSource(reason, message) from None

    mode = row.get("mode", "handbook")
    if mode not in ("handbook", "briefing"):
        raise RejectedSource("invalid_mode", "mode must be handbook or briefing")
    quantitative = row.get("quantitative", bool(NUMERIC_EVIDENCE.search(source)))
    if not isinstance(quantitative, bool):
        raise RejectedSource("invalid_stratum", "quantitative must be a boolean")
    strata = {key: row.get(key, "unknown") for key in TEXT_STRATA}
    for key, value in strata.items():
        if not isinstance(value, str) or not value.strip():
            raise RejectedSource("invalid_stratum", f"{key} must be a nonempty string")
    item = make_item({
        "source": source,
        "mode": mode,
        "provenance": provenance,
        "partition": "fresh",
        "quantitative": quantitative,
        **strata,
    })
    # Larger parent texts, when supplied, participate in overlap checking but are
    # not copied to the public evaluation item.
    overlap_row = dict(item)
    for field in EXTRA_SOURCE_FIELDS:
        if isinstance(row.get(field), str):
            overlap_row[field] = row[field]
    return item, overlap_row


def imported_rows(data: bytes, seed: str) -> list[tuple[int, bytes]]:
    rows = [(i, line) for i, line in enumerate(data.split(b"\n"), 1) if line.strip()]
    random_for(seed, "judge-order").shuffle(rows)
    return rows


def take_judge_docs(
    candidates: list[tuple[int, bytes]], quota: int, index: FrozenIndex, rejected: list[dict]
) -> tuple[list[dict], dict[str, dict], int]:
    accepted = []
    accepted_inputs = {}
    examined = 0
    for line, raw in candidates:
        if len(accepted) == quota:
            break
        examined += 1
        record = {"origin": "judge", "input_line": line, "input_line_sha256": digest(raw)}
        try:
            original = parse_judge_line(raw)
            if isinstance(original.get("source"), str):
                record["input_source_sha256"] = sha256(original["source"])
            item, overlap_row = judge_item(original)
        except RejectedSource as error:
            rejected.append({**record, "reason": error.reason, "detail": str(error)})
            continue
        hit = index.collision(overlap_row)
        if hit is not None:
            rejected.append({**record, "id": item["id"], "reason": hit["reason"], "collision": hit})
            continue
        index.add(overlap_row)
        accepted.append({**item, "origin": "judge"})
        accepted_inputs[item["id"]] = {
            key: record[key] for key in ("input_line", "input_line_sha256", "input_source_sha256")
        }
    return accepted, accepted_inputs, examined


def try_synthetic(raw: dict, index: FrozenIndex, rejected: list[dict]) -> dict | None:
    item = make_item({**raw, "partition": "fresh", "origin": "synthetic"})
    hit = index.collision(item)
    if hit is not None:
        rejected.append({
            "origin": "synthetic",
            "id": item["id"],
            "scenario_program": raw["provenance"]["scenario_program"],
            "source_sha256": sha256(item["source"]),
            "reason": hit["reason"],
            "collision": hit,
        })
        return None
    index.add(item)
    return item


def shallow_candidates(seed: str) -> Iterator[dict]:
    # Walk all domains before considering the second taxonomy in a domain.
    groups: dict[str, list] = {}
    for domain, title, statements in shallow_programs():
        groups.setdefault(domain, []).append((title, statements))
    domains = list(groups)
    random_for(seed, "taxonomy-order").shuffle(domains)
    for domain in domains:
        random_for(seed, "taxonomy-order", domain).shuffle(groups[domain])
    for band in zip(*(groups[domain] for domain in domains), strict=True):
        for domain, (title, statements) in zip(domains, band, strict=True):
            yield shallow_row(domain, title, statements, random_for(seed, "taxonomy", domain, title))


def take_synthetic(
    quota: int, seed: str, index: FrozenIndex, rejected: list[dict]
) -> tuple[list[dict], int]:
    accepted = []
    shallow = shallow_candidates(seed)
    target_shallow = (quota + 8) // 16
    for _ in range(target_shallow):
        for candidate in shallow:
            if (item := try_synthetic(candidate, index, rejected)) is not None:
                accepted.append(item)
                break
        else:
            break

    groups = list(program_cells())
    random_for(seed, "cell-order").shuffle(groups)
    for group in groups:
        random_for(seed, "program-order", group[0].domain, group[0].shape).shuffle(group)
    cells = deque(deque(group) for group in groups)
    while cells and len(accepted) < quota:
        cell = cells.popleft()
        while cell:
            program = cell.popleft()
            candidate = synthetic_row(program, random_for(seed, "program", program.key))
            if (item := try_synthetic(candidate, index, rejected)) is not None:
                accepted.append(item)
                break
        if cell:
            cells.append(cell)

    # A heavily blocked index can exhaust quantitative families. Taxonomies
    # still have to pass the exact same check; the manifest records actual mix.
    while len(accepted) < quota:
        candidate = next(shallow, None)
        if candidate is None:
            break
        if (item := try_synthetic(candidate, index, rejected)) is not None:
            accepted.append(item)
    return accepted, target_shallow


def summarize_item(row: dict, judge_inputs: dict[str, dict]) -> dict:
    summary = {
        "id": row["id"],
        "origin": row["origin"],
        "source_sha256": sha256(row["source"]),
        "prompt_sha256": sha256(canonical_json(row["prompt"])),
    }
    if row["origin"] == "synthetic":
        summary["scenario_program"] = row["provenance"]["scenario_program"]
    else:
        summary.update(judge_inputs[row["id"]])
    return summary


def code_digests() -> dict[str, str]:
    directory = Path(__file__).parent
    modules = ("fresh.py", "fresh_catalog.py", "fresh_scenarios.py", "common.py", "dedup.py")
    paths = [*(directory / name for name in modules), directory.parent / "generate_broadsheet_eval.py"]
    return {path.name: file_digest(path) for path in paths}


def generate(
    *, seed: str, out: Path, train_index: Path, count: int = DEFAULT_COUNT, sources: Path | None = None
) -> dict:
    """Write JSONL plus its replay manifest; insufficient quotas write only a manifest."""
    if not seed.strip() or type(count) is not int or count < 1:
        raise ValueError("seed must be nonempty and count must be positive")
    manifest_path = out.with_name(out.name + ".manifest.json")
    targets = {out.resolve(), manifest_path.resolve()}
    if len(targets) != 2 or any(path.resolve() in targets for path in (train_index, sources) if path is not None):
        raise ValueError("distinct input, output, and manifest paths are required")
    index_sha256 = file_digest(train_index)
    index = FrozenIndex.load(train_index)
    if file_digest(train_index) != index_sha256:
        raise ValueError("frozen index changed while being read")
    source_bytes = sources.read_bytes() if sources is not None else None
    candidates = imported_rows(source_bytes, seed) if source_bytes is not None else []
    rejected: list[dict] = []
    quota = count // 2
    docs, judge_inputs, examined = take_judge_docs(candidates, quota, index, rejected)
    synthetic, target_shallow = take_synthetic(count - len(docs), seed, index, rejected)
    items = docs + synthetic
    random_for(seed, "output-order").shuffle(items)
    if len({row["id"] for row in items}) != len(items):
        raise ValueError("fresh run produced duplicate item IDs")
    if len({row["provenance"]["scenario_program"] for row in synthetic}) != len(synthetic):
        raise ValueError("fresh run reused a scenario program")

    complete = len(items) == count
    output_sha256 = None
    if complete:
        write_jsonl(out, items)
        output_sha256 = file_digest(out)
    manifest = {
        "version": VERSION,
        "status": "complete" if complete else "failed",
        "seed": seed,
        "requested_count": count,
        "accepted_count": len(items),
        "inputs": {
            "frozen_index_sha256": index_sha256,
            "judge_sources_sha256": digest(source_bytes) if source_bytes is not None else None,
            "code_sha256": code_digests(),
        },
        "overlap_scope": "frozen-index-and-run",
        "output_sha256": output_sha256,
        "mix": {
            "judge_quota": quota,
            "judge_candidates": len(candidates),
            "judge_examined": examined,
            "judge_unexamined": len(candidates) - examined,
            "judge": len(docs),
            "synthetic": len(synthetic),
            "synthetic_examined": len(synthetic) + sum(row["origin"] == "synthetic" for row in rejected),
            "judge_shortfall": quota - len(docs),
            "synthetic_shallow_target": target_shallow,
            "synthetic_shallow": sum(not row["quantitative"] for row in synthetic),
            "strata": {
                key: dict(Counter(row[key] for row in items))
                for key in (*TEXT_STRATA, "mode", "origin")
            },
            "quantitative": sum(row["quantitative"] for row in items),
            "qualitative": sum(not row["quantitative"] for row in items),
        },
        "rejection_counts": dict(Counter(row["reason"] for row in rejected)),
        "rejections": rejected,
        "items": [summarize_item(row, judge_inputs) for row in items],
    }
    if not complete:
        manifest["failure"] = "candidate_catalog_exhausted"
    write_json(manifest_path, manifest)
    return manifest
