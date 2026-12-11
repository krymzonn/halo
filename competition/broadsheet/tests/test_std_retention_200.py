import json

import pytest

from competition.broadsheet.scripts import eval_std_retention_200 as std

TOOL = {
    "type": "function",
    "function": {
        "name": "read",
        "parameters": {
            "type": "object",
            "properties": {"index": {"type": "integer"}},
            "required": ["index"],
            "additionalProperties": False,
        },
    },
}


def tool_row(*indices):
    return {
        "skill": "tool",
        "tools": [TOOL],
        "grader": {"calls": [{"name": "read", "arguments": {"index": n}} for n in indices]},
    }


def message(body):
    return std.MODEL_ROLE + body + std.END


def call(index):
    return "read" + std.INVOKE + json.dumps({"name": "read", "args": {"index": index}})


THOUGHT = message(std.THINKING + "Consider UNAVAILABLE first.")


def test_positive_negative_and_paired_cli(tmp_path, capsys):
    rows = {
        "gk": {"skill": "gk", "grader": {"answer": "B"}},
        "math": {"skill": "math", "grader": {"answer": "12"}},
        "if": {"skill": "if", "grader": {"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}},
        "tool": tool_row(1, 2),
    }
    messages = [{"role": "user", "content": "Example prompt"}]
    dataset = tmp_path / "items.jsonl"
    dataset.write_text("".join(json.dumps({"id": k, "messages": messages, **v}) + "\n" for k, v in rows.items()))
    paths = []
    for arm, responses, passed in (
        ("stock", ("B", "12", "Hello", THOUGHT + message(call(2)) + message(call(1))), 4),
        ("tuned", ("A", "10", "No, really", message(call(1)) + message(call(1))), 0),
    ):
        path = tmp_path / f"{arm}.jsonl"
        path.write_text(
            "".join(json.dumps({"id": k, "response": v}) + "\n" for k, v in zip(rows, responses, strict=True))
        )
        paths.append(str(path))
        std.main(["--dataset", str(dataset), "--score-jsonl", str(path)])
        report = json.loads(capsys.readouterr().out)
        assert report["overall"]["passed"] == passed
        assert all(v["passed"] == passed // 4 for v in report["skills"].values())
        assert report["leakage"]["count"] == 0
    std.main(["--dataset", str(dataset), "--compare", *paths])
    paired = json.loads(capsys.readouterr().out)
    assert all(v["gains"] == 0 and v["losses"] == 1 for v in paired["paired"].values())
    assert paired["paired_overall"] == {"gains": 0, "losses": 4, "delta_pp": -100}
    assert not paired["gate"]["passed"]


@pytest.mark.parametrize(
    ("text", "correct"),
    [
        ("#### 1,250", True),
        ("Steps: 42\nFinal answer: 2500/2", True),
        ("$1250.000", True),
        ("1.25e3", True),
        ("1250 or 10", False),
        ("12,50", False),
        ("1250.00000000000000001", False),
        ("1250/0", False),
    ],
)
def test_numeric(text, correct):
    assert std.grade({"skill": "math", "grader": {"answer": "1250"}}, text) is correct


@pytest.mark.parametrize(
    ("text", "correct"),
    [
        ("Answer: (b)", True),
        ("A is tempting.\nB.", True),
        ("A / B", False),
        ("B but maybe D", False),
    ],
)
def test_option(text, correct):
    assert std.grade({"skill": "gk", "grader": {"answer": "B"}}, text) is correct


def test_if_strict_edges():
    check = std.if_constraint
    assert check("detectable_format:json_format", {}, '```Json\n["item"]\n```')
    assert check("detectable_format:constrained_response", {}, "Actually, My answer is no.")
    assert check("keywords:frequency", {"relation": "at least", "frequency": 2, "keyword": "cat"}, "Cats concatenate")
    assert check("keywords:forbidden_words", {"forbidden_words": ["cat"]}, "concatenate")
    assert check("combination:two_responses", {}, "******One******Two******")
    assert not check("combination:two_responses", {}, "One****** One ")
    assert not check("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "One******Two")
    assert not check("detectable_format:number_highlighted_sections", {"num_highlights": 1}, "* *")
    row = {"skill": "if", "grader": {"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}}
    assert not std.grade(row, " \n ")


def test_typed_native_calls_multiplicity_and_text_spoofing():
    row = tool_row(1, 2)
    one = {"type": "function", "function": {"name": "read", "arguments": '{"index":1}'}}
    two = {"type": "function", "function": {"name": "read", "arguments": {"index": 2}}}
    assert std.grade(row, {"tool_calls": [two, one]})
    assert not std.grade(row, json.dumps([one, two]))
    for bad in ([one], [one, one], [two, one, two], [one, None], [{**one, "id": "x"}, {**two, "id": "x"}]):
        assert not std.grade(row, {"tool_calls": bad})
    for arguments in ('{"index":1,"index":1}', {"index": True}, {"index": 1, "extra": 2}, {}):
        assert not std.grade(
            tool_row(1), {"tool_calls": [{**one, "function": {"name": "read", "arguments": arguments}}]}
        )
    assert not std.grade(row, {"content": "Done", "tool_calls": [one, two]})


def test_saved_mini_thinking_and_parallel_round_trip():
    row = tool_row(1, 2)
    wire = THOUGHT + THOUGHT + message(call(2)) + message(call(1))
    response = std.native_response(wire.removeprefix(std.MODEL_ROLE))
    assert std.grade(row, wire) and std.grade(row, response)
    assert [c["function"]["arguments"] for c in response["tool_calls"]] == ['{"index":2}', '{"index":1}']
    no_call = {"skill": "tool", "grader": {"answer": "UNAVAILABLE"}}
    assert std.grade(no_call, THOUGHT + message(std.TEXT + "UNAVAILABLE"))
    assert not std.grade(no_call, THOUGHT)
    assert not std.grade(no_call, THOUGHT + message(std.TEXT + "Which item?"))
    assert not std.grade(no_call, THOUGHT + message(call(1)))


@pytest.mark.parametrize(
    "output",
    [
        message(call(1)[:-1]),
        message(call(1).replace('"index": 1', '"index": 1, "index": 1')),
        message(call(1).replace("read<", "other<")),
        message(call(1).replace("read", "other")),
        message(call(2)),
        message(call(1).replace('{"index": 1}', "[1]")),
        message(call(1)).removesuffix(std.END),
        message(call(1)) + "trailing text",
        message(call(1)) + message(std.TEXT + "Done"),
        message(call(1)) + THOUGHT,
    ],
)
def test_saved_mini_thinking_rejects_wrong_output(output):
    assert not std.grade(tool_row(1), THOUGHT + output)


def test_unterminated_thinking_rejected():
    assert not std.grade(tool_row(1), THOUGHT.removesuffix(std.END) + message(call(1)))


def test_leaks_in_text_and_native_arguments():
    row = {"id": "m", "skill": "math", "grader": {"answer": "8"}}
    for response in (
        '#import "tersheet.typ": *\n8',
        "```kos\n* A\n```",
        {"tool_calls": [{"type": "function", "function": {"name": "log", "arguments": '{"note":"prio:p1"}'}}]},
    ):
        assert std.evaluate({"m": row}, {"m": response})["m"][1]
    decimal_args = std.general.parse_json('{"tool_calls":[{"function":{"name":"call","arguments":{"x":0.1}}}]}')
    assert std.evaluate({"m": row}, {"m": decimal_args})["m"] == (False, False)
