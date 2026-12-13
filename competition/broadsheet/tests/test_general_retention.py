"""Exercise the legacy grader and CLI without any evaluation corpus."""

import json
import subprocess
import sys

import pytest

from competition.broadsheet.scripts import eval_general_retention as ev


@pytest.mark.parametrize(
    ("rule", "good", "bad"),
    [
        ({"kind": "exact", "answer": "YES"}, "YES", ["yes", "YES\n"]),
        ({"kind": "bullets", "prefix": "* ", "items": ["a", "b"], "ordered": False}, "* b\n* a", ["* a\n* a"]),
        (
            {"kind": "json", "answer": {"n": 3, "ok": True}},
            ' {"ok":true, "n":3} ',
            ['{"n":3,"ok":1}', '{"n":3.0,"ok":true}', '{"n":3,"ok":false,"ok":true}', '{"n":3,"ok":true,"x":0}'],
        ),
        (
            {"kind": "words", "min": 2, "max": 3, "forbidden_words": ["and"], "forbidden_letters": ["z"]},
            "red blue",
            ["one", "one two three four", "A AND B", "red Zinc", "red, blue"],
        ),
    ],
)
def test_format_constraints(rule, good, bad):
    item = {"skill": "if", "grader": rule}
    assert ev.grade(item, good)
    for text in bad:
        assert not ev.grade(item, text)


def test_fact_aliases_and_exact_math():
    fact = {"skill": "gk", "grader": {"answer": "sodium", "aliases": ["Na"]}}
    assert ev.grade(fact, " NA. ")
    assert not ev.grade(fact, "It is sodium.")
    number = {"skill": "math", "grader": {"form": "number", "answer": "2/3"}}
    assert ev.grade(number, "4/6")
    for answer in ("0.66667", "1/0", "$2/3"):
        assert not ev.grade(number, answer)
    polynomial = {"skill": "math", "grader": {"form": "polynomial", "answer": "x^2+2x+1"}}
    assert ev.grade(polynomial, "1 + 2*x + x^2")
    assert not ev.grade(polynomial, "(x+1)^2")


def native_call(arguments, name="lookup"):
    function = {"name": name, "arguments": arguments}
    return {"content": None, "tool_calls": [{"type": "function", "function": function}]}


def test_tool_calls_require_exact_schema_and_arguments():
    properties = {
        "count": {"type": "integer"},
        "values": {"type": "array", "items": {"type": "number"}},
        "optional": {"type": "boolean"},
    }
    schema = {"type": "object", "properties": properties, "required": ["count", "values"]}
    args = {"count": 1, "values": [2, 3]}
    answer = {"name": "lookup", "arguments": args}
    item = {
        "skill": "tool",
        "tools": [{"function": {"name": "lookup", "parameters": schema}}],
        "grader": {"mode": "call", "answer": answer},
    }
    call = native_call(json.dumps(args))
    assert ev.grade(item, call)
    assert ev.grade(item, json.dumps(answer))
    assert ev.grade(item, native_call(json.dumps(args | {"values": [2.0, 3]})))
    assert not ev.grade(item, call | {"content": "Sure!"})
    assert not ev.grade(item, call | {"tool_calls": call["tool_calls"] * 2})
    assert not ev.grade(item, native_call(json.dumps(args), "other"))
    for invalid in ("{", "[]", "{}", '{"count":1,"count":1,"values":[2,3]}'):
        assert not ev.grade(item, native_call(invalid))
    for change in (
        {"count": True},
        {"count": 1.0},
        {"count": "1"},
        {"count": 2},
        {"values": [3, 2]},
        {"values": ["2", 3]},
        {"extra": 0},
        {"optional": False},
    ):
        assert not ev.grade(item, native_call(json.dumps(args | change)))
    for mode in ("abstain", "synthesis"):
        item["grader"] = {"mode": mode, "kind": "exact", "answer": "none"}
        assert ev.grade(item, "none")
        assert not ev.grade(item, call)
        assert not ev.grade(item, "none extra")


def test_leakage_markers_and_normal_code():
    for text in (
        "before ```kos\nx",
        "````typst\nx",
        "~~~ KOSPEC",
        "#masthead",
        "#twocol([a], [b])",
        "#threecol[x]",
        "#sec[x]",
        "a  rel:xor",
        "prio:p1",
        "# kospec-sheet v0.1.4",
        "style:runin",
        native_call(r'{"q":"\u0023twocol"}'),
        r'{"name":"lookup","arguments":{"q":"\u0023twocol"}}',
    ):
        assert ev.response_leaks(text)
    for text in (
        "```json\n{}\n```",
        "```python\npass",
        "a masthead",
        "#section",
        "rel:xors",
        "#twocolumns",
        "```kotlin",
    ):
        assert not ev.response_leaks(text)
    assert not ev.response_leaks(
        {"content": None, "tool_calls": [{"id": "#masthead", "function": {"name": "lookup"}}]}
    )


def test_cli_pairing_thresholds_and_coverage(tmp_path):
    rules = {
        "if": {"kind": "exact", "answer": "ok"},
        "math": {"form": "number", "answer": "2"},
        "gk": {"answer": "blue", "aliases": []},
        "tool": {"mode": "abstain", "kind": "exact", "answer": "none"},
    }
    rows = [
        {"id": f"{skill}{i}", "skill": skill, "messages": [{"role": "user", "content": skill}], "grader": rule}
        for skill, rule in rules.items()
        for i in range(2)
    ]

    def write(name, records):
        path = tmp_path / name
        path.write_text("".join(json.dumps(row) + "\n" for row in records))
        return path

    dataset = write("proxy", rows)
    perfect = [{"id": row["id"], "response": row["grader"]["answer"]} for row in rows]
    base = write("base", perfect)

    def run(*args, status=0):
        command = [sys.executable, ev.__file__, "--dataset", dataset, "--json", *args]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        assert result.returncode == status, result.stderr
        if status == 2:
            assert not result.stdout
            return result.stderr
        return json.loads(result.stdout)

    assert run("--score-jsonl", base)["failed_ids"] == []
    tuned = write("tuned", reversed([perfect[0] | {"response": ""}, *perfect[1:]]))
    report = run("--compare", base, tuned, status=1)
    assert report["gate"]["failures"] == ["if:drop"]
    assert report["paired"]["if"]["delta_pp"] == -50
    assert run("--compare", base, tuned, "--max-drop-pp", "50")["gate"]["passed"]
    swapped = write("swap", [perfect[0], perfect[1] | {"response": ""}, *perfect[2:]])
    pair = run("--compare", tuned, swapped)["paired"]["if"]
    assert (pair["gains"], pair["losses"], pair["delta_pp"]) == (1, 1, 0)
    leak = write("leak", [perfect[0] | {"response": "#masthead"}, *perfect[1:]])
    assert run("--compare", tuned, leak, status=1)["gate"]["failures"] == ["tuned:leakage"]
    assert run("--compare", tuned, leak, "--max-leakage-pct", "12.5")["gate"]["passed"]
    report = run("--compare", base, base, "--require-noninferiority", status=1)
    assert report["gate"]["failures"] == [f"{s}:noninferiority" for s in ev.SKILLS]
    for records, error in (
        (perfect[1:], "missing 1 prediction"),
        ([*perfect, perfect[0]], "duplicate id"),
        ([*perfect, {"id": "unknown", "response": ""}], "unknown id"),
        ([perfect[0] | {"response": None}, *perfect[1:]], "response must be"),
    ):
        assert error in run("--score-jsonl", write("bad", records), status=2)
