"""Offline tests for authoring and preference lineage."""

import asyncio
import json
from collections import Counter
from unittest.mock import AsyncMock, Mock

import pytest

from competition.broadsheet.generation import edits, grounding, r2, rollouts, sol, teachers
from competition.broadsheet.scripts import eval_std_retention_200 as native
from competition.broadsheet.scripts.stage_tersheet_pilot import file_sha, text_sha


def test_writers_and_rater_use_distinct_contracts():
    require_hash = "eaf833df858460bdbd981eb070c0e52e20e621ea36149752a6f749316629d004"
    assert file_sha(teachers.RATER) == require_hash
    row = {
        "messages": [
            {"content": "Contract\n"},
            {"content": "Source: Wikipedia, Test\n\nArticle"},
            {"content": "```kos\n! Claim\n```\n```typst\nBody\n```"},
        ],
        "provenance": {
            "source": {"id": "test", "mini_source_tokens": 7000},
            "accepted_target": {"teacher_model": sol.SOL, "origin": "new"},
        },
    }
    medium = teachers.initial(row)
    assert medium["budget"] == 1738
    assert "Keep the display title" not in medium["user"]
    row["provenance"]["accepted_target"]["teacher_model"] = sol.FAST
    fast = teachers.initial(row)
    assert "Keep the display title" in fast["user"]
    assert fast["user"].endswith("Contract\n\nSource: Wikipedia, Test\n\nArticle")
    rating = teachers.outline_request(row)
    assert rating["user"].strip() == "! Claim"
    assert rating["kos_sha256"] == text_sha(rating["user"])
    assert rating["model"] != fast["model"]
    command, timeout = teachers.invocation("test", rating)
    assert command[-2:] == ["--", rating["user"]] and timeout == 300
    with pytest.raises(ValueError, match="fresh session"):
        teachers.invocation("test", fast, "previous")


def test_rating_requires_integer_unique_score_and_ten_words():
    reason = "one two three four five six seven eight nine ten"
    assert teachers.rating(json.dumps({"score": 92, "reason": reason}))["score"] == 92
    for bad in (True, -1, 101, 1.0):
        with pytest.raises(ValueError):
            teachers.rating(json.dumps({"score": bad, "reason": reason}))
    with pytest.raises(ValueError, match="duplicate"):
        teachers.rating('{"score":1,"score":2,"reason":"' + reason + '"}')
    with pytest.raises(ValueError):
        teachers.rating('{"score":100,"reason":"too short"}')


def _events(session, text):
    return [
        {"sessionID": session, "type": "text", "part": {"text": text}},
        {"sessionID": session, "type": "step_finish", "part": {"reason": "stop", "cost": 0}},
    ]


def _grade(**kwargs):
    return {
        "strict_pass": True,
        "valid_render": True,
        "fill": {"combined_pct": 80, "left_pct": 82, "right_pct": 78},
        "body_imbalance": 0.1,
        "plot_declared": False,
        "plot_kind": None,
        "left_body_mm": 180,
        "right_body_mm": 162,
        "strict_failures": [],
        **kwargs,
    }


def test_rater_retries_only_malformed_text_in_fresh_sessions():
    bad = _events("first", "no score")
    good = _events("second", '{"score":90,"reason":"one two three four five six seven eight nine ten"}')
    replies = iter([bad, good])
    assert teachers.rate({}, lambda _: next(replies))["score"] == 90
    with pytest.raises(ValueError, match="Reused"):
        teachers.rate({}, lambda _: bad)
    bad[-1]["part"]["cost"] = 1
    with pytest.raises(ValueError, match="metered"):
        teachers.rate({}, lambda _: bad)


def test_astra_repair_in_same_session_and_diversity_tie_break():
    requests = []

    def ask(turn):
        requests.append(turn["user"])
        return _events("one", str(len(requests)))

    def render(draft):
        return None, _grade(body_imbalance=0.15 if draft == "1" else 0.05), None

    request = {"model": teachers.ASTRA, "batch": 3, "user": "Article"}
    assert teachers.author("test", request, ask, render, None, Counter()) == "2"
    assert len(requests) == 2 and "imbalance 0.1500" in requests[-1]
    grades = [_grade(attempt=1, plot_kind="flow"), _grade(attempt=2, plot_kind="bar")]
    assert teachers.best_attempt(grades, Counter(flow=3))["attempt"] == 2
    with pytest.raises(ValueError, match="continuity"):
        teachers.author("test", request, lambda turn: _events(turn["user"], "draft"), render, None, Counter())


def test_wc_reduction_rejects_shadow_only_missing_duplicate_or_nonboolean():
    assert grounding.VERSION == "9531b13204b565955eb16ae4f6c936eb08ae1b212fb06cbf8c55060f8a298ffb"
    policies = {str(i): {"name": name, "flagged": i == 1} for i, name in enumerate(grounding.NAMES)}
    source = {"event_id": "source", "status": "completed"}
    sheet = {"event_id": "sheet", "status": "completed", "flagged": True, "policies": policies}
    result = grounding.verdict({"messages": [sheet, source]})
    assert result["W"] == 0.75 and result["flagged_policies"] == ["tersheet-v3-wrong-binding"]
    for broken in (
        {},
        {**policies, "extra": policies["1"]},
        {**policies, "1": {**policies["1"], "flagged": 1}},
        {**policies, "1": {**policies["1"], "shadow": True}},
    ):
        with pytest.raises(ValueError):
            grounding.verdict({"messages": [source, {**sheet, "policies": broken}]})


def test_wc_payload_extracts_raw_text_and_declared_plot_only(monkeypatch):
    def extract(command, **options):
        assert command == ["pdftotext", "-raw", "-enc", "UTF-8", "-", "-"]
        assert options["input"] == b"pdf"
        return type("Result", (), {"stdout": b"Printed text\n\f"})()

    monkeypatch.setattr(grounding.subprocess, "run", extract)
    request, keys = grounding.batch("Article", 'Notes\n```plot\n{"kind":"bar"}\n```\nTypst', b"pdf")
    user, assistant = request["events"]
    assert user["content"] == "Article"
    body = 'Printable sheet (PDF text, including captions):\nPrinted text\n\nDeclared figure data:\n{"kind": "bar"}'
    assert assistant["content"] == body and keys["payload_sha256"] == text_sha(body)
    assert len(request["inline_policies"]) == 4
    reply = Mock(status_code=200)
    reply.json.return_value = {
        "messages": [
            {"event_id": "source", "status": "completed"},
            {
                "event_id": "sheet",
                "status": "completed",
                "flagged": False,
                "policies": {name: {"name": name, "flagged": False} for name in grounding.NAMES},
            },
        ]
    }
    client = AsyncMock()
    client.post.return_value = reply
    result = asyncio.run(grounding.audit(client, "environment", "run", "Article", "Body", b"pdf"))
    assert result["W"] == 1 and "run_id" not in result and "environment_id" not in result
    assert client.post.await_args.args == ("/api/events",)


def test_raw_channel_contrast_and_clarification_history():
    fn = {"name": "lookup", "arguments": '{"n":2}'}
    target = {"role": "assistant", "content": None, "tool_calls": [{"type": "function", "function": fn}]}
    dialogue = {
        "id": "case",
        "skill": "tool",
        "provenance": {"split": "train"},
        "reasoning_effort": "none",
        "messages": [
            {"role": "user", "content": "Find it."},
            {"role": "assistant", "content": "Which one?"},
            {"role": "user", "content": "2"},
            target,
            {"role": "tool", "content": "ok"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {"n": {"type": "integer"}},
                        "required": ["n"],
                        "additionalProperties": False,
                    },
                },
            }
        ],
    }
    raw = "lookup" + native.INVOKE + '{"name":"lookup","args":{"n":2}}' + native.END
    assert rollouts.tool_pair(dialogue, raw, [1, 2]) is None
    prefix = native.THINKING + "plan" + native.END + native.MODEL_ROLE
    row = rollouts.tool_pair(dialogue, prefix + raw, [7, 1, 2])
    assert row["stock_grader_pass"] and row["reason"] == ["thinking_with_effort_none"]
    assert row["rejected_text"] == prefix + raw and row["rejected_token_ids"] == [7, 1, 2]
    assert row["prompt_messages"] == dialogue["messages"][:3] and row["chosen_message"] == target
    preamble = native.TEXT + "Checking." + native.END + native.MODEL_ROLE
    bad = rollouts.tool_pair(dialogue, preamble + raw.replace(":2", ":3"), [8, 9])
    assert bad["reason"] == ["visible_call_preamble", "wrong_calls_or_arguments"]


def test_single_edit_is_scoped_to_printable_passage():
    text = "```kos\n! Less than 7\n```\n```typst\nLess than 7\n```"
    edit = {"before": "Less than 7", "after": "Exactly 7"}
    assert edits.factual_reject(text, edit) == "```kos\n! Less than 7\n```\n```typst\nExactly 7\n```"
    with pytest.raises(ValueError, match="ambiguous"):
        edits.factual_reject(text + "Less than 7", edit)
    sheet = '```kos\n! Site\n```\n```typst\n#show: sheet.with(right: [\n  #fig("figure.svg")\n])\n```'
    moved, _ = edits.layout_reject("wp-zona-austral", sheet)
    assert '], bottom: [\n#fig("figure.svg")\n])' in moved and moved.count("#fig") == 1


def test_r2_inherited_receipt_must_bind_the_unedited_sample():
    draft = '````kos\n```plot\n{"kind":"bar"}\n```\n````\n```typst\nBody\n#note[Source: Test]\n```'
    row = {
        "id": "wp-telepsychiatry",
        "r2_bucket": "C",
        "plot_kind": {"chosen": "bar", "rejected": "bar"},
        "r2_render": {"chosen_strict_pass": True, "chosen_layout": {"left_body_mm": 150, "right_body_mm": 145}},
        "chosen_wc": {
            "W": 1,
            "version": grounding.VERSION,
            "finish_reason": "eos",
            "inheritance": "syntactic_or_layout_edit",
            "completion_sha256": text_sha(draft),
        },
    }
    result = r2.construct(row, "other teacher", draft)
    assert result["weight"] == 0.925 and result["rejected_text"] == draft
    assert '#fig("figure.svg")\n\n#note' in result["chosen_text"]
    row["chosen_wc"]["completion_sha256"] = text_sha(result["chosen_text"])
    with pytest.raises(ValueError, match="correct parent"):
        r2.construct(row, "other teacher", draft)


def test_r2_reflow_filters_historical_faults():
    pair = {"reason": ["body_imbalance"], "lengths": {"completion_ratio": 0.95}}
    chosen = {"clean_one_page": True, "body_imbalance": 0.14}
    assert r2.survives(pair, chosen, {"strict_pass": True, "body_imbalance": 0.33})
    assert not r2.survives(pair, chosen, {"strict_pass": True, "body_imbalance": 0.30})
    pair["reason"] = ["plot_schema"]
    assert not r2.survives(pair, chosen, {"policy_findings": ["masthead"]})
    assert r2.survives(pair, chosen, {"policy_findings": ["plot_schema"]})
