#!/usr/bin/env python3
# ruff: noqa: T201 -- CLI progress and output digests
"""Freeze or verify the 48-document Cohort-3 Wikipedia holdout."""

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from statistics import median
from string import ascii_lowercase
from urllib.parse import unquote, urlsplit

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from competition.broadsheet.scripts import cohort3_wikipedia as wiki  # noqa: E402
from competition.broadsheet.scripts.cohort3_build_files import (  # noqa: E402
    digest,
    directory_lock,
    file_sha256,
    publish_dataset,
    verify_sha256,
)

EVAL_NAME = "eval_48.jsonl"
MANIFEST_NAME = "eval_48_manifest.json"
EVAL_SHA256 = "8214db741a7b42cb8e0de1841c9572594ffb5de7370971917ae4a4cc3f717491"
TOKENIZER_SHA256 = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
PILOT = Path("data/tersheet_v3_sft_pilot")
DATASET = "wikimedia/wikipedia@20231101.en"
SEED = 20261210
BANDS = {"short": (2500, 5000), "long": (5001, 8500)}
SHARD_HASHES = {
    0: "382e7f6f09e488b24793a7f7cfc659879d5a22da2cf2efec6491665f0c019677",
    1: "6cd57a5825312ca966313d4a1b614690b5c4fb53cee9b124bc0e999977eb36cf",
    2: "b18674f163d4f106e43396fd58412a79b80a418c72bb728c20af439e7ca4d5b7",
    3: "0b8a6f452f5ef59d0986a067f70110feb16d7c1d281ba2db0b3df32933618fcc",
    4: "1424300f113c13ee022b7929185fa4f7e20c6195ba563d728e8a3dc47c8e9aba",
    9: "465bd99719b0f2d1974402b7922a7a66399675dc6218a0a40057e0512592c07b",
    18: "64fb53939ab6aae24299cdafa2ce88e115d91930be35609b2dcfc1fc3b9f85eb",
    24: "eb9818bff41110829f39f8100aee5936cf6088c72a5925c2b08bcd3c37ac0170",
}
DIMS = ("id", "title", "normalized_title", "topic_root", "url", "wiki_id", "source_hash")
PREFIX = "Source: Wikipedia, "


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


def identities(row):
    """Collect comparable keys across raw sources, chat records and provenance."""
    keys = {name: set() for name in DIMS}
    titles, sources = set(), set()
    provenance = row.get("provenance") or {}
    nested = provenance.get("source")
    for record in (row, provenance, nested if isinstance(nested, dict) else {}):
        for field in ("id", "doc_id", "slug"):
            if record.get(field):
                keys["id"].add(str(record[field]))
        if record.get("wiki_id"):
            keys["wiki_id"].add(str(record["wiki_id"]))
        if record.get("topic_root"):
            keys["topic_root"].add(wiki.label(record["topic_root"]))
        if record.get("title"):
            keys["title"].add(record["title"])
            titles.add(record["title"])
        for field in ("source_sha256", "raw_sha256", "cleaned_article_sha256", "scrubbed_sha256"):
            if record.get(field):
                keys["source_hash"].add(record[field])
        for value in (record.get("url"), record.get("source_url"), *(record.get("source_urls") or [])):
            if not value:
                continue
            url = urlsplit(value)
            host = url.netloc.lower().replace("en.m.wikipedia.org", "en.wikipedia.org")
            path = unquote(url.path).replace("_", " ").rstrip("/")
            keys["url"].add(host + path.casefold())
            if host == "en.wikipedia.org" and path.startswith("/wiki/"):
                titles.add(path[6:])
        if isinstance(record.get("source"), str):
            sources.add(record["source"])
    for message in row.get("messages", []):
        if message["role"] != "user" or not isinstance(message["content"], str):
            continue
        text = message["content"]
        sources.add(text)
        if text.startswith(PREFIX):
            head, _, body = text.partition("\n\n")
            keys["title"].add(head.removeprefix(PREFIX))
            titles.add(head.removeprefix(PREFIX))
            sources.add(body)
    for source in sources - {""}:
        keys["source_hash"].add(digest(source))
        lead, _, body = source.partition("\n")
        if lead.startswith("# "):
            titles.add(lead[2:])
        else:
            body = source
        keys["source_hash"].update(digest(" ".join(wiki.words(text))) for text in (source, body) if text)
    for title in titles:
        keys["normalized_title"].add(wiki.label(title))
        keys["topic_root"].update(wiki.topic_aliases(title))
    # Word-normalized ID aliases link wiki-/wp- variants and title-derived slugs.
    keys["normalized_title"].update(wiki.label(value) for value in keys["id"])
    return {name: values - {""} for name, values in keys.items()}


def exclusions(reference_root):
    paths = [
        PILOT / "eval_24.jsonl",
        PILOT / "retention_100.jsonl",
        Path("results/astra_gold30_iter3/sources_30.jsonl"),
        Path("results/astra_gold40_b2/sources_40.jsonl"),
        Path("results/astra_gold40_b3/sources_40.jsonl"),
        Path("results/astra_gold_pilot4/sources_4.jsonl"),
        Path("results/inkling2small_or_pilot20/sources_20.jsonl"),
    ]
    for name in ("tersheet_v3_full", "tersheet_v3_full_wc406"):
        directory = reference_root / "data" / name
        if not (directory / "train.jsonl").is_file():
            raise ValueError(f"Missing training artifact in {directory}")
        paths.extend(path.relative_to(reference_root) for path in sorted(directory.rglob("*.jsonl")))
    indexes, receipts = {}, {}
    for relative_path in paths:
        path = reference_root / relative_path
        index = {name: set() for name in DIMS}
        data = path.read_bytes()
        rows = 0
        for line in data.splitlines():
            row = json.loads(line)
            rows += 1
            if path.name == "packed_train.jsonl":
                if not row.keys() <= {"input_ids", "labels", "seq_lengths"}:
                    raise ValueError(f"Unexpected packed-file schema: {path}")
                continue
            for name, values in identities(row).items():
                index[name].update(values)
        if not rows:
            raise ValueError(f"Empty exclusion artifact: {path}")
        relative = str(relative_path)
        receipts[relative] = {"sha256": digest(data), "rows": rows}
        if path.name == "packed_train.jsonl":
            if not path.with_name("train.jsonl").is_file():
                raise ValueError(f"Missing unpacked counterpart: {path}")
            receipts[relative]["identity_input"] = str(relative_path.with_name("train.jsonl"))
        else:
            indexes[relative] = index
    return indexes, receipts


def combined(indexes):
    return {name: set().union(*(idx[name] for idx in indexes.values())) for name in DIMS}


def intersects(keys, index):
    return any(keys[name] & index[name] for name in DIMS)


def audit(rows, indexes, receipts):
    internal = {name: set() for name in DIMS}
    matches = {path: {name: 0 for name in DIMS} for path in indexes}
    for row in rows:
        keys = identities(row)
        if any(not v for v in keys.values()) or intersects(keys, internal):
            raise ValueError(f"Missing or shared identity within eval_48: {row['id']}")
        for name in DIMS:
            internal[name].update(keys[name])
            for path, index in indexes.items():
                matches[path][name] += bool(keys[name] & index[name])
    if any(any(counts.values()) for counts in matches.values()):
        raise ValueError("Published sources overlap a reference artifact")
    return {
        "overlap": 0,
        "internal_matches": dict.fromkeys(DIMS, 0),
        "files": {
            path: {
                **receipt,
                "matches": matches[receipt.get("identity_input", path)],
                "indexed_keys": {
                    key: len(values) for key, values in indexes[receipt.get("identity_input", path)].items()
                },
            }
            for path, receipt in receipts.items()
        },
    }


def candidate(rec, position, tok):
    title, raw = rec["title"], rec["text"]
    initial = wiki.label(title)[:1]
    if (
        not initial
        or initial not in ascii_lowercase
        or len(raw) < 7500
        or not 3 <= len(title) <= 100
        or wiki.SKIP_TITLE_RE.search(title)
        or wiki.SKIP_SUBSTR_RE.search(title)
        or wiki.NON_SUBJECT.search(title)
        or wiki.RISK.search(title + "\n" + raw)
    ):
        return None
    cleaned = wiki.clean_wiki_text(title, raw)
    enc = tok.encode(cleaned)
    count = len(enc.ids)
    if count < BANDS["short"][0]:
        return None
    source, length = cleaned, count
    if count > BANDS["long"][1]:
        end = enc.offsets[BANDS["long"][1] - 1][1]
        for match in reversed(list(re.finditer(r"[.!?][”\"')]*[ \t]*\n", cleaned[:end]))):
            source = cleaned[: match.end()].rstrip() + "\n"
            length = len(tok.encode(source).ids)
            if length <= BANDS["long"][1]:
                break
        else:
            return None
        if length < BANDS["long"][0]:
            return None
    paragraphs = [line for line in source.splitlines()[1:] if len(line.strip()) >= 120]
    if len(paragraphs) < 8 or sum(map(len, paragraphs)) < 0.75 * len(source):
        return None
    return {
        "id": wiki.slugify(title),
        "title": title,
        "url": rec["url"],
        "wiki_id": str(rec["id"]),
        "dataset": DATASET,
        "license": "CC-BY-SA-4.0",
        "band": "short" if length <= 5000 else "long",
        "initial": initial.upper(),
        "mini_source_tokens": length,
        "raw_mini_tokens": count,
        "source_chars": len(source),
        "source_words": len(source.split()),
        "clipped": length < count,
        "source_sha256": digest(source),
        "raw_sha256": digest(raw),
        "cleaned_article_sha256": digest(cleaned),
        "parquet_location": list(position),
        "source": source,
    }


def choose(pool):
    # Each band omits two distinct letters; the omissions must be disjoint.
    rng = random.Random(SEED)
    alph = set(ascii_lowercase.upper())
    omissions = {}
    for band in BANDS:
        missing = {letter for letter in alph if not pool[band, letter]}
        omissions[band] = [set(pair) for pair in combinations(sorted(alph), 2) if missing <= set(pair)]
    pairs = [(short, long) for short, long in product(*omissions.values()) if not short & long]
    rng.shuffle(pairs)
    for short, long in pairs:
        slots = [
            (band, letter)
            for band, omitted in zip(BANDS, (short, long), strict=True)
            for letter in sorted(alph - omitted)
        ]
        slots.sort(key=lambda slot: len(pool[slot]))
        selected = []
        used = {name: set() for name in DIMS}
        for slot in slots:
            for row, keys in pool[slot]:
                if not intersects(keys, used):
                    selected.append(row)
                    for name in DIMS:
                        used[name].update(keys[name])
                    break
            else:
                break
        if len(selected) == 48:
            rng.shuffle(selected)
            first = next(i for i, row in enumerate(selected) if row["band"] == "short")
            selected.insert(0, selected.pop(first))
            return selected
    return None


def sample(cache, tok, excluded):
    import pyarrow.parquet as pq  # noqa: PLC0415 -- needed only to build, not to audit identities

    parquet, snapshots, pool = {}, {}, defaultdict(list)
    rng = random.Random(SEED)
    for shard, expected in SHARD_HASHES.items():
        path = verify_sha256(cache / f"train-{shard:05d}-of-00041.parquet", expected)
        parquet[shard] = pq.ParquetFile(path)
        snapshots[path.name] = expected
    groups = [(shard, group) for shard, pf in parquet.items() for group in range(pf.num_row_groups)]
    rng.shuffle(groups)
    tally = Counter()
    for i, (shard, group) in enumerate(groups, 1):
        table = parquet[shard].read_row_group(group, columns=["id", "url", "title", "text"])
        rows = table.to_pylist()
        order = list(range(len(rows)))
        rng.shuffle(order)
        for pos in order:
            tally["scanned"] += 1
            row = candidate(rows[pos], (shard, group, pos), tok)
            if row:
                keys = identities(row)
                if intersects(keys, excluded):
                    tally["excluded_overlap"] += 1
                else:
                    pool[row["band"], row["initial"]].append((row, keys))
                    tally["eligible"] += 1
        chosen = choose(pool)
        if i % 20 == 0 or chosen:
            print(
                f"{i} row groups scanned; initials per band: "
                + ", ".join(f"{b}={sum(bool(pool[b, letter]) for letter in ascii_lowercase.upper())}" for b in BANDS),
                flush=True,
            )
        if chosen:
            for row in chosen:
                shard, group, pos = row["parquet_location"]
                upstream = parquet[shard].read_row_group(group).slice(pos, 1).to_pylist()[0]
                if candidate(upstream, (shard, group, pos), tok) != row:
                    raise ValueError(f"Pinned upstream replay failed: {row['id']}")
            return chosen, snapshots, groups[:i], tally
    raise ValueError("Could not fill all 48 band and alphabet slots")


def statistics(rows, tok):
    result = {}
    for band, (low, high) in BANDS.items():
        group = [row for row in rows if row["band"] == band]
        initials = Counter(wiki.label(row["title"])[0].upper() for row in group)
        tokens = [len(tok.encode(row["source"]).ids) for row in group]
        if (
            len(group) != 24
            or len(initials) != 24
            or not initials.keys() <= set(ascii_lowercase.upper())
            or any(
                not low <= n <= high
                or n != row["mini_source_tokens"]
                or row["initial"] != wiki.label(row["title"])[0].upper()
                or digest(row["source"]) != row["source_sha256"]
                for n, row in zip(tokens, group, strict=True)
            )
        ):
            raise ValueError(f"Invalid {band} identities, counts, letters or token lengths")
        result[band] = {
            "count": 24,
            "inclusive_token_bounds": [low, high],
            "min": min(tokens),
            "max": max(tokens),
            "sum": sum(tokens),
            "mean": sum(tokens) / 24,
            "mean_exact": f"{sum(tokens)}/24",
            "median": median(tokens),
            "initials": dict(sorted(initials.items())),
            "clipped": sum(r["clipped"] for r in group),
        }
    initials = Counter(result["short"]["initials"]) + Counter(result["long"]["initials"])
    if len(rows) != 48 or set(initials) != set(ascii_lowercase.upper()):
        raise ValueError("The combined holdout must cover A–Z")
    return result, dict(sorted(initials.items()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, help="directory containing the eight pinned Wikipedia Parquet files")
    parser.add_argument(
        "--reference-root", type=Path, required=True, help="root containing the historical exclusion files"
    )
    parser.add_argument("--tokenizer", type=Path, required=True, help="pinned Inkling-2-Mini tokenizer.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="recompute token counts and exclusion proof from disk")
    args = parser.parse_args(argv)
    if not args.verify and args.cache_dir is None:
        parser.error("--cache-dir is required unless --verify is set")

    import tokenizers  # noqa: PLC0415 -- optional for identity-only callers

    pin = json.loads((args.reference_root / PILOT / "split_audit.json").read_bytes())["tokenizer"]
    if pin["tokenizer_json_sha256"] != TOKENIZER_SHA256:
        raise ValueError("Mini tokenizer checksum mismatch")
    tok = tokenizers.Tokenizer.from_file(str(verify_sha256(args.tokenizer, TOKENIZER_SHA256)))
    indexes, receipts = exclusions(args.reference_root)
    eval_path = args.out_dir / EVAL_NAME
    manifest_path = args.out_dir / MANIFEST_NAME
    if args.verify:
        with directory_lock(args.out_dir):
            manifest = json.loads(manifest_path.read_bytes())
            data = eval_path.read_bytes()
            rows = [json.loads(line) for line in data.splitlines()]
            if (
                digest(data) != EVAL_SHA256
                or manifest["eval_48_sha256"] != EVAL_SHA256
                or audit(rows, indexes, receipts) != manifest["exclusion_proof"]
                or statistics(rows, tok) != (manifest["bands"], manifest["initials"])
            ):
                raise ValueError("Frozen eval_48 does not match its manifest")
    else:
        rows, snapshots, groups, tally = sample(args.cache_dir, tok, combined(indexes))
        bands, initials = statistics(rows, tok)
        data = jsonl(rows)
        if digest(data) != EVAL_SHA256:
            raise ValueError("Rebuilt eval_48 differs from the frozen digest")
        manifest = {
            "eval_48_sha256": EVAL_SHA256,
            "rows": len(rows),
            "seed": SEED,
            "dataset": DATASET,
            "dataset_revision": wiki.WIKI_REV,
            "license": "CC-BY-SA-4.0",
            "tokenizer": pin,
            "tokenizers_version": tokenizers.__version__,
            "bands": bands,
            "initials": initials,
            "parquet_sha256": snapshots,
            "scanned_groups_in_order": groups,
            "screening": dict(tally),
            "sampling": "Seeded shuffle of row groups across the eight pinned shards, then rows in "
            "each group. Stop on the first feasible allocation of 24 distinct initials "
            "per band with all 26 across both bands. Final order seeded, short smoke first.",
            "source_preparation": "Remove reference tail using pilot extractor. Keep natural short "
            "and long articles; clip >8,500 tokens at a complete prose line.",
            "overlap_method": "Exact IDs and titles, Unicode-folded normalized title/ID/URL/heading aliases, "
            "pilot last non-stopword roots with and without qualifiers, scope/family "
            "keys, canonical URL, numeric Wikipedia ID, raw/cleaned/source and "
            "word-normalized body/text SHA-256. Hits count eval rows per dimension. "
            "Packed tensors are represented by their corresponding unpacked training rows.",
            "exclusion_proof": audit(rows, indexes, receipts),
            "selected": [
                {k: r[k] for k in ("id", "title", "band", "mini_source_tokens", "source_sha256", "parquet_location")}
                for r in rows
            ],
            "builder_sha256": file_sha256(Path(__file__)),
        }
        receipt = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        publish_dataset(args.out_dir, {EVAL_NAME: data, MANIFEST_NAME: receipt})
    print(f"Frozen eval_48: 48 rows, overlap=0, SHA-256 {manifest['eval_48_sha256']}")
    print(f"Manifest SHA-256 {file_sha256(manifest_path)}")


if __name__ == "__main__":
    main()
