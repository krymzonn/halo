"""Regression coverage for frozen Cohort-3 selection, audits and payload verification."""

import json
from types import SimpleNamespace

import pytest

from competition.broadsheet.scripts import stage_cohort3_train as stage
from competition.broadsheet.scripts import stage_tersheet_pilot as pilot
from competition.broadsheet.scripts.dataset_pipeline.common import write_jsonl


class WordCounter:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return text.split()


def build_sheet(key, *, currency=False):
    text = "The assembly team recorded durable ceramic finishes."
    source = {"id": key, "title": key.title(), "source": text, "band": "short", "wiki_id": "54321"}
    typst = r"Price: \$3" if currency else "An assembly report"
    completion = f"```kos\n# {key}\n```\n```typst\n{typst}\n```"
    (row,), _ = pilot.build_task_rows(
        {key: source}, {key: {"id": key, "completion": completion}}, "Make a sheet.", WordCounter()
    )
    return row


def test_elite_uses_receipts_protects_currency_and_breaks_ties_by_id(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "PROTECTED", 1)
    monkeypatch.setattr(stage, "CANDIDATES", 3)
    monkeypatch.setattr(stage, "KEEP", 1)
    wc_rows, receipts, metrics, scores = {}, {}, {}, []
    agent_hash = "a" * 64
    for key in ("z", "a", "dropped", "money", "b"):
        row = build_sheet(key, currency=key == "money")
        wc_rows[key] = row
        provenance = row["provenance"]
        receipt = {
            "source_sha256": provenance["source"]["source_sha256"],
            "completion_sha256": provenance["accepted_target"]["completion_sha256"],
        }
        receipts[key] = {"W": 1.0, **receipt}
        metrics["wc406", key] = {
            **receipt,
            "assessment_page1_fill_pct": "64" if key in ("money", "dropped") else "65",
            "body_imbalance": "0.25",
            "report": f"{key}/report.json",
        }
        if key not in ("money", "dropped"):
            scores.append(
                {
                    "id": key,
                    "score": 92,
                    "reason": "This outline preserves scope and nests details by their topics.",
                    "step_finish_costs": [0],
                    "session_id": f"ses_{key}",
                    "model": stage.RATING_MODEL,
                    "auth": "openai_oauth",
                    "kos_sha256": pilot.text_sha(f"# {key}"),
                    "agent_sha256": agent_hash,
                }
            )
    scores_path = tmp_path / "scores.jsonl"
    write_jsonl(scores_path, scores)
    report = {"pins": {"kospec_agent_sha256": agent_hash}}
    elite, plots = stage.select_elite(wc_rows, receipts, metrics, tmp_path, scores_path, report)
    assert [row["id"] for row in elite] == ["a", "money"]
    assert report["wc406"]["selected_ranked_ids"] == ["a"]
    assert report["wc406"]["protected_below_thresholds"] == 1
    assert list(report["wc406"]["dropped"]) == ["dropped"]
    assert plots == {"none": 2}


def test_rehearsal_draw_uses_frozen_skill_order_and_candidate_order():
    counts = {"if": 45, "gk": 45, "math": 60, "tool": 50}
    pool = [{"id": f"{skill}-{index}", "skill": skill} for skill, count in counts.items() for index in range(count)]
    rows = stage.sample_rehearsal(pool, counts)
    assert len(rows) == 150
    assert [rows[i]["id"] for i in (0, 1, 36, 37, 38, 73, 74, 75, 111, 112, 113, 149)] == [
        "if-40",
        "if-7",
        "if-12",
        "gk-6",
        "gk-5",
        "gk-25",
        "math-22",
        "math-13",
        "math-12",
        "tool-41",
        "tool-29",
        "tool-0",
    ]


def test_holdout_audit_checks_original_identity_of_both_gold_copies():
    row = build_sheet("train")
    first, second = ({**row, "id": f"train#ag{copy}"} for copy in (1, 2))
    references = {name: {} for name in stage.HOLDOUTS}
    stage.audit_holdouts([first, second], references)
    with pytest.raises(ValueError, match="Gold copy lacks its first occurrence"):
        stage.audit_holdouts([second], references)
    references["retention_100.jsonl"]["held"] = {"id": "held", "wiki_id": "54321"}
    with pytest.raises(ValueError, match="retention_100.*overlap"):
        stage.audit_holdouts([first, second], references)


def test_packing_audits_document_multiplicity_and_assistant_labels(tmp_path, monkeypatch):
    rows = [{"id": "gold#ag1"}, {"id": "gold#ag2"}]
    groups = dict.fromkeys((row["id"] for row in rows), "gold")
    side = SimpleNamespace(ids=[4, 5], targets=[1])
    monkeypatch.setattr(stage, "encode_rehearsal", lambda _tokenizer, rows: [side] * len(rows))
    example = {"input_ids": [4, 5, 4, 5], "labels": [-100, 5, -100, 5], "seq_lengths": [2, 2]}
    monkeypatch.setattr(stage.runner, "build_packed_batches", lambda *_args: (None, [example]))
    pack = stage.pack_rows(tmp_path, rows, groups, None, None, [5])
    assert pack["documents"] == 2
    assert pack["supervised_tokens_by_group"] == {"gold": 2}
    example["labels"][3] = -100
    with pytest.raises(ValueError, match="assistant labels changed"):
        stage.pack_rows(tmp_path, rows, groups, None, None, [5])


def test_verify_checks_marker_bytes_and_both_payloads(tmp_path, monkeypatch):
    for name in stage.TRAIN_FILES:
        (tmp_path / name).write_bytes(b"{}\n")
    marker = tmp_path / stage.STAGE_REPORT
    canonical = {"sha256": {name: pilot.file_sha(tmp_path / name) for name in stage.TRAIN_FILES}}
    marker.write_text(json.dumps(canonical), encoding="utf-8")
    monkeypatch.setattr(stage, "CANONICAL_STAGE_SHA", pilot.file_sha(marker))
    args = ["verify", "--bundle", str(tmp_path), "--canonical-marker", str(marker)]
    stage.main(args)
    (tmp_path / "packed_train.jsonl").write_bytes(b"{ }\n")
    with pytest.raises(ValueError, match="packed_train.jsonl: payload differs"):
        stage.main(args)
    marker.write_text(json.dumps(canonical, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="Canonical stage report digest differs"):
        stage.main(args)
