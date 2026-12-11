"""CPU-only assembly tests with small explicit source files."""

import json

import pytest

from competition.broadsheet.scripts import build_cohort3_stage2 as stage2
from competition.broadsheet.scripts import run_tersheet_v3_full as full


@pytest.fixture
def input_files(tmp_path, monkeypatch):
    bucket_dir = tmp_path / "inputs" / "buckets"
    bucket_dir.mkdir(parents=True)
    buckets = []
    pairs = b""
    for i, name in enumerate(("z-first.jsonl", "a-second.jsonl")):
        row = {"id": f"pair-{i}", "prompt_messages": [{"role": "user", "content": f"Practice {i}?"}]}
        # Deliberately use compact JSON for one bucket to catch accidental reserialization.
        payload = full.jsonl_bytes([row]) if i else (json.dumps(row, separators=(",", ":")) + "\n").encode()
        (bucket_dir / name).write_bytes(payload)
        buckets.append((name, 1, full.sha256(payload)))
        pairs += payload
    monkeypatch.setattr(stage2, "BUCKETS", tuple(buckets))
    monkeypatch.setattr(stage2, "PAIRS_SHA", full.sha256(pairs))
    monkeypatch.setattr(stage2, "PAIR_COUNT", 2)

    first = {"role": "assistant", "content": None, "tool_calls": [{"id": "call-1"}, {"id": "call-2"}]}
    dialogue = {
        "id": "practice-tool",
        "messages": [
            {"role": "user", "content": "Look up a practice item."},
            {"role": "assistant", "content": "Which item?"},
            {"role": "user", "content": "The green one."},
            first,
            {"role": "tool", "content": "Green result."},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "call-3"}]},
        ],
        "provenance": {"case": "clarified-call"},
        "reasoning_effort": "none",
        "skill": "tool",
        "tools": [{"type": "function"}],
    }
    no_call = {
        **dialogue,
        "id": "practice-no-call",
        "messages": [{"role": "user", "content": "Can you answer?"}, {"role": "assistant", "content": "Yes."}],
    }
    rows = [dialogue, no_call, *({"id": f"base-{i}", "skill": "math", "messages": []} for i in range(198))]
    base = full.jsonl_bytes(rows)
    expected = base + full.jsonl_bytes(
        [
            {
                **dialogue,
                "id": "practice-tool-call-only",
                "messages": [
                    {"role": "user", "content": "Look up a practice item.\n\nThe green one."},
                    first,
                ],
                "provenance": {"case": "clarified-call", "parent_id": "practice-tool", "call_turn_index": 3},
            }
        ]
    )
    rehearsal_path = tmp_path / "inputs" / "rehearsal.jsonl"
    rehearsal_path.write_bytes(base)
    monkeypatch.setattr(stage2, "REHEARSAL_200_SHA", full.sha256(base))
    monkeypatch.setattr(stage2, "REHEARSAL_SHA", full.sha256(expected))
    monkeypatch.setattr(stage2, "REHEARSAL_COUNT", 201)
    return bucket_dir, rehearsal_path, pairs, expected


def test_assembly_preserves_bucket_order_and_base_bytes(input_files):
    buckets, rehearsal_path, pairs, expected = input_files
    assert stage2.assemble(buckets, rehearsal_path) == (pairs, expected)
    assert expected.startswith(rehearsal_path.read_bytes())
    altered = buckets / stage2.BUCKETS[0][0]
    altered.write_bytes(altered.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Frozen input SHA-256 mismatch"):
        stage2.assemble(buckets, rehearsal_path)


def test_assembly_cli_verifies_then_publishes(tmp_path, input_files, monkeypatch, capsys):
    buckets, rehearsal_path, pairs, expected = input_files
    sheet_path = tmp_path / "inputs" / "sheets.jsonl"
    sheet_path.write_bytes(full.jsonl_bytes({"id": f"sheet-{i}", "source": f"Held article {i}."} for i in range(48)))
    retention_path = tmp_path / "inputs" / "retention.jsonl"
    retention_path.write_bytes(
        full.jsonl_bytes({"id": f"held-{i}", "messages": [{"role": "user", "content": "Other?"}]} for i in range(200))
    )
    monkeypatch.setattr(stage2, "SHEETS_SHA", full.file_sha(sheet_path))
    monkeypatch.setattr(stage2, "RETENTION_SHA", full.file_sha(retention_path))
    args = [
        "--bucket-dir",
        str(buckets),
        "--rehearsal-200",
        str(rehearsal_path),
        "--tersheet-eval",
        str(sheet_path),
        "--retention",
        str(retention_path),
    ]
    out = tmp_path / "out"
    before = set(tmp_path.iterdir())
    stage2.main([*args, "--check-only"])
    manifest = capsys.readouterr().out
    assert set(tmp_path.iterdir()) == before
    assert str(tmp_path) not in manifest
    for forbidden in (buckets / "out", rehearsal_path.parent / "out", full.HALO / "out"):
        with pytest.raises(ValueError, match="outside the checkout and input directories"):
            stage2.main([*args, "--out-dir", str(forbidden)])
    stage2.main([*args, "--out-dir", str(out)])
    assert (out / stage2.PAIRS_NAME).read_bytes() == pairs
    assert (out / stage2.REHEARSAL_NAME).read_bytes() == expected
    assert (out / "manifest.json").read_text() == manifest
    assert json.loads(manifest)["outputs"][stage2.PAIRS_NAME] == {"rows": 2, "sha256": full.sha256(pairs)}


@pytest.mark.parametrize("training", ["pairs", "rehearsal"])
@pytest.mark.parametrize(
    "collision",
    ["sheet-id", "sheet-prompt", "article-title", "retention-id", "retention-prompt", "near-prompt", "source-hash"],
)
def test_train_eval_disjointness(training, collision):
    key = "prompt_messages" if training == "pairs" else "messages"
    sheet = {"id": "sheet", "title": "Example Article", "source": "An article."}
    retention = {
        "id": "held",
        "messages": [{"role": "user", "content": "How many seats are left after selling 50 tickets to a show?"}],
        "provenance": {"source_row_sha256": "a" * 64},
    }
    row = {"id": "unique", key: [{"role": "user", "content": "Other question."}]}
    train = ([row], []) if training == "pairs" else ([], [row])
    stage2.verify_disjoint(*train, [sheet], [retention])
    if collision.endswith("-id"):
        row["id"] = "sheet" if collision.startswith("sheet") else "held"
    elif collision == "source-hash":
        row["provenance"] = {"source_row_sha256": "a" * 64}
    else:
        text = {
            "sheet-prompt": "SOURCE: Wikipedia, Other\n\nAn article.",
            "article-title": "Source: Wikipedia, Example Article\n\nAn entirely different excerpt.",
            "retention-prompt": "How MANY seats are left after selling 50 tickets to a show !",
            "near-prompt": "How many seats are left after selling 72 tickets to a concert?",
        }[collision]
        row[key].append({"role": "user", "content": text})
    with pytest.raises(ValueError, match="Held-out"):
        stage2.verify_disjoint(*train, [sheet], [retention])


def test_duplicate_across_pairs_and_rehearsal():
    with pytest.raises(ValueError, match="Duplicate training ID"):
        stage2.verify_disjoint([{"id": "repeat", "prompt_messages": []}], [{"id": "repeat", "messages": []}], [], [])
