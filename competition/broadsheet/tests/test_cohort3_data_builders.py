import json
from collections import Counter, defaultdict
from string import ascii_uppercase
from types import SimpleNamespace

import pytest

from competition.broadsheet.scripts import build_cohort3_eval_48 as wiki
from competition.broadsheet.scripts import build_rehearsal_200 as rehearsal
from competition.broadsheet.scripts import build_std_retention_200 as retention
from competition.broadsheet.scripts.cohort3_build_files import digest, file_sha256, publish_dataset
from competition.broadsheet.scripts.cohort3_tool_cases import tool_rows


def test_wikipedia_identities_across_nested_provenance_and_chat():
    source = "# Water supply and sanitation in Perú\n\nReservoir capacity increased."
    raw = {
        "id": "wp-water-supply-and-sanitation-in-per",
        "title": "Water supply and sanitation in Perú",
        "url": "https://en.m.wikipedia.org/wiki/Water_supply_and_sanitation_in_Per%C3%BA/",
        "wiki_id": "171",
        "source": source,
    }
    chat = {
        "provenance": {"source": {"wiki_id": 171, "source_sha256": digest(source)}},
        "messages": [
            {"role": "user", "content": f"Source: Wikipedia, Water supply and sanitation in Peru\n\n{source}"}
        ],
    }
    keys = wiki.identities(raw)
    assert keys["url"] == {"en.wikipedia.org/wiki/water supply and sanitation in perú"}
    assert {"peru", "water supply and sanitation"} <= keys["topic_root"]
    overlap = wiki.identities(chat)
    assert keys["wiki_id"] & overlap["wiki_id"] == {"171"}
    assert digest(source) in keys["source_hash"] & overlap["source_hash"]
    assert wiki.intersects(overlap, wiki.combined({"raw.jsonl": keys}))


def test_wikipedia_selection_replays_balanced_slots():
    pool = defaultdict(list)
    for band, omitted in (("short", "AB"), ("long", "YZ")):
        for letter in ascii_uppercase:
            if letter not in omitted:
                row = {"id": f"{band}-{letter}", "band": band, "initial": letter}
                pool[band, letter].append((row, wiki.identities(row)))
    selected = wiki.choose(pool)
    assert selected == wiki.choose(pool)
    assert selected[0]["band"] == "short"
    assert Counter(row["band"] for row in selected) == {"short": 24, "long": 24}
    assert {row["initial"] for row in selected} == set(ascii_uppercase)
    pool["short", "C"].clear()
    assert wiki.choose(pool) is None


def test_wikipedia_sampling_replays_pinned_parquet(tmp_path, monkeypatch):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    rows = []
    for letter in ascii_uppercase:
        for band, count in (("short", 8), ("long", 16)):
            title = f"{letter} {band} {letter}{band}"
            fragments = [f"{title} provides shade and space for visitors. " * count for _ in range(8)]
            raw = "\n\n".join(fragments) + "\nReferences\n" + "Bibliographical notes. " * 300
            rows.append(
                {"id": str(len(rows)), "url": f"https://en.wikipedia.org/wiki/{title}", "title": title, "text": raw}
            )

    path = tmp_path / "train-00000-of-00041.parquet"
    parquet.write_table(arrow.Table.from_pylist(rows), path, row_group_size=13)
    monkeypatch.setattr(wiki, "SHARD_HASHES", {0: file_sha256(path)})

    class CharacterTokenizer:
        def encode(self, text):
            return SimpleNamespace(ids=range(len(text)))

    tokenizer = CharacterTokenizer()
    chosen, snapshots, groups, tally = wiki.sample(tmp_path, tokenizer, wiki.combined({}))
    assert (chosen, snapshots, groups, tally) == wiki.sample(tmp_path, tokenizer, wiki.combined({}))
    assert snapshots == {path.name: file_sha256(path)}
    assert len(groups) == 4
    assert tally == {"eligible": 52, "scanned": 52}
    assert all("Bibliographical notes" not in row["source"] for row in chosen)
    assert wiki.statistics(chosen, tokenizer)[0]["short"]["count"] == 24


def test_overlap_detects_choice_order_and_numeric_shapes():
    index = rehearsal.OverlapIndex()
    original = "What is the best way to measure a shelf?\n\nA. Tape\nB. Watch\nC. Bowl\nD. Thermometer"
    index.add(rehearsal.audit_fields({"id": "original", "question": original}))
    reordered = "What is the best way to measure a shelf?\n\nA. Watch\nB. Tape\nC. Bowl\nD. Thermometer"
    assert "exact_prompt" in index.matches(rehearsal.audit_fields({"id": "other", "question": reordered}))

    prompt = "Read the humidity in storage room 37 at noon"
    index.add(rehearsal.audit_fields({"id": "humidity", "question": prompt}))
    assert index.matches(rehearsal.audit_fields({"id": "different", "question": prompt.replace("37", "815")})) == [
        "near_prompt"
    ]
    with pytest.raises(ValueError, match="Within-suite overlap"):
        retention.audit([{"id": "one", "prompt": "Find lot 63"}, {"id": "two", "prompt": "Find lot 18"}], None)


def test_retention_audit_checks_paragraphs_inside_articles(tmp_path):
    path = tmp_path / "data/tersheet_v3_rehearsal/rehearsal_200.jsonl"
    path.parent.mkdir(parents=True)
    prompt = "Echo echo echo echo echo echo echo."
    article = "The orchard supplies fruit to neighboring households. " * 15 + f"\n\n{prompt}"
    path.write_text(json.dumps({"id": "article", "source": article}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"article: \['near_prompt'\]"):
        retention.audit([{"id": "test", "prompt": prompt}], tmp_path)


def test_local_source_missing_and_wrong_bytes_fail_without_touching_cache(tmp_path):
    source = rehearsal.GSM_TRAIN
    path = tmp_path / source.cache_name
    with pytest.raises(FileNotFoundError, match=source.cache_name):
        list(rehearsal.source_rows(source, tmp_path))
    assert not list(tmp_path.iterdir())
    path.write_bytes(b"not pinned")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        list(rehearsal.source_rows(source, tmp_path))
    assert path.read_bytes() == b"not pinned"


def test_authored_rows_match_frozen_projections():
    def row_hash(rows):
        return digest("".join(rehearsal.canonical(row) + "\n" for row in rows))

    eval_rows = sorted(tool_rows(), key=lambda row: retention.rank(row["id"]))
    assert row_hash(eval_rows) == "fbcfa3f62ec1f0fba58355fd74cc31a2e5d6e2f2d24efc4a76668f32cf83e57a"
    train_rows = [*rehearsal.instruction_rows(), *rehearsal.tool_rows()]
    assert row_hash(train_rows) == "4ec4aa11948832746bd669844cac15f6f5a8ee94783eb209c0d88f498c40a85f"


def test_publication_recovers_missing_receipt_and_refuses_overwrite(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    row = b'{"id":"a"}\n'
    (out / "data.jsonl").write_bytes(row)
    receipt = json.dumps({"sha256": digest(row)}).encode()
    files = {"data.jsonl": row, "manifest.json": receipt}
    publish_dataset(out, files)
    publish_dataset(out, files)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == files

    with pytest.raises(FileExistsError, match="data.jsonl"):
        publish_dataset(out, {"data.jsonl": b'{"id":"b"}\n', "manifest.json": b"{}"})
    assert {path.name: path.read_bytes() for path in out.iterdir()} == files
