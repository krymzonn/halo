"""Offline dataset invariants, grader edge cases, and CLI regression tests."""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path

from scripts import eval_general_retention as ev


def multiply(left, right):
    out = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            out[i + j] += a * b
    return tuple((out + [0] * 4)[:4])


def math_references():
    """Independent calculations from the problem givens, in dataset order."""
    colors = list("R" * 5 + "G" * 4 + "B" * 3)
    same_color = sum(a == b for a, b in combinations(colors, 2))
    # One winning face out of three for heads, four independent six-face dice.
    two_heads = sum(rolls.count(0) == 2 for rolls in product(range(3), repeat=5))
    at_least_one_six = sum(6 in rolls for rolls in product(range(1, 7), repeat=4))
    committees = sum(any(i in team for i in (0, 1)) for team in combinations(range(9), 3))
    through_point = sum(sum(east) == 3 and sum(east[:3]) == 1
                        for east in product((0, 1), repeat=7))
    rectangle_length = math.isqrt(17**2 - 8**2)
    p22 = list(multiply((-3, 2), (4, 1)))
    p22[2] -= 1
    p23 = list(multiply(multiply((-2, 1), (-2, 1)), (-2, 1)))
    p23[1] += 3
    p24 = tuple(4 * a - b for a, b in zip((-2, 3, 0, 0), (9, 7, 0, 0)))
    return (
        48 * 37 - 695,
        (F(17, 24) - F(5, 18)) / F(7, 12),
        F(84) * F(115, 100) * F(80, 100),
        F(18 + 21 + 5, 14 - 3),
        F(41 + 3 * 3, 4 + 3 * 2),
        -7 + 18 * 5,
        sum(range(8, 8 + 14 * 3, 3)),
        rectangle_length * 8,
        F("2.75") * 1000,
        F(72 * 1000, 60 * 60),
        F(same_color, math.comb(len(colors), 2)),
        F(two_heads, 3**5),
        F(at_least_one_six, 6**4),
        committees,
        F(math.factorial(6), math.factorial(3) * math.factorial(2)),
        through_point,
        F(6 * 15 - 6 * 5, 4),
        F(18 + 30, F(18, 12) + F(30, 20)),
        F(27) / (F(3, 4) - F(3, 8)),
        F(550 - 34 * 10, 25 - 10),
        next(n for n in range(1, 36) if n % 5 == 2 and n % 7 == 3),
        tuple(p22),
        tuple(p23),
        p24,
        F(2 * 15 + 3 * 40, 2 + 3),
    )


WORD_MOCKS = {
    "if-13": "swift brown fox jumps",
    "if-14": "A short phrase can fit",
    "if-15": "go north now and then stop",
    "if-16": "swift brown fox jumps with joy this morning",
    "if-22": "map ink sand tide",
    "if-24": "ponies trot past hills",
}


def perfect_answer(item):
    rule = item["grader"]
    kind = rule.get("kind")
    if kind == "words":
        return WORD_MOCKS[item["id"]]
    if kind == "bullets":
        return "\n".join(rule["prefix"] + value for value in rule["items"])
    if kind == "json" or rule.get("mode") == "call":
        return json.dumps(rule["answer"], separators=(",", ":"))
    return rule["answer"]


def native_call(name, arguments, content=None):
    return {"role": "assistant", "content": content, "tool_calls": [
        {"id": "call_mock", "type": "function", "function": {
            "name": name,
            "arguments": json.dumps(arguments) if not isinstance(arguments, str) else arguments,
        }},
    ]}


class RetentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = ev.load_dataset(ev.DEFAULT_DATASET)
        cls.perfect = {key: perfect_answer(item) for key, item in cls.items.items()}

    def test_dataset_balance_unique_messages_and_clean_content(self):
        self.assertEqual(len(self.items), 100)
        self.assertEqual(sum(1 for _ in ev.read_jsonl(ev.DEFAULT_DATASET)), 100)
        self.assertEqual(Counter(item["skill"] for item in self.items.values()),
                         dict.fromkeys(ev.SKILLS, 25))
        prompts = set()
        for key, item in self.items.items():
            with self.subTest(key=key):
                self.assertRegex(key, rf"^{item['skill']}-[0-9]{{2}}$")
                self.assertTrue(item["messages"])
                for msg in item["messages"]:
                    self.assertIn(msg["role"], {"system", "user", "assistant", "tool"})
                    self.assertTrue(msg.get("content") or msg.get("tool_calls"))
                user = [msg["content"] for msg in item["messages"] if msg["role"] == "user"]
                self.assertTrue(user)
                normalized = " ".join(" ".join(user).casefold().split())
                self.assertNotIn(normalized, prompts)
                prompts.add(normalized)
                self.assertFalse(ev.has_leakage(item))
                self.assertNotRegex(json.dumps(item).lower(), r"broadsheet|\.(?:kos|typ)\b")
                self.assertEqual("tools" in item, item["skill"] == "tool")

    def test_math_against_independent_calculations(self):
        for i, expected in enumerate(math_references(), 1):
            with self.subTest(i=i):
                rule = self.items[f"math-{i:02}"]["grader"]
                value = (F(rule["answer"]) if rule["form"] == "number"
                         else ev.math_value(rule["answer"], "polynomial"))
                self.assertEqual(value, expected)

    def test_all_tool_modes_and_linked_history(self):
        modes = Counter()
        for item in self.items.values():
            if item["skill"] != "tool":
                continue
            mode = item["grader"]["mode"]
            modes[mode] += 1
            tools = {tool["function"]["name"]: tool for tool in item["tools"]}
            self.assertEqual(len(tools), len(item["tools"]))
            self.assertTrue(tools)
            for tool in tools.values():
                self.assertEqual(tool["type"], "function")
                schema = tool["function"]["parameters"]
                self.assertEqual(schema["type"], "object")
                self.assertIs(schema["additionalProperties"], False)
                self.assertLessEqual(set(schema["required"]), schema["properties"].keys())
            if mode == "synthesis":
                seen = {}
                for msg in item["messages"]:
                    if msg["role"] == "assistant":
                        for call in msg["tool_calls"]:
                            func = call["function"]
                            schema = tools[func["name"]]["function"]["parameters"]
                            self.assertTrue(ev.valid_argument(json.loads(func["arguments"]), schema))
                            self.assertNotIn(call["id"], seen)
                            seen[call["id"]] = False
                    elif msg["role"] == "tool":
                        self.assertIs(seen[msg["tool_call_id"]], False)
                        seen[msg["tool_call_id"]] = True
                        json.loads(msg["content"])
                self.assertTrue(seen and all(seen.values()))
        self.assertEqual(modes, {"call": 12, "abstain": 6, "synthesis": 7})

    def test_exact_formats_and_word_constraints(self):
        for key, bad in (
            ("if-01", "- jade\n- ivory"),
            ("if-02", self.perfect["if-02"] + "\n"),
            ("if-04", self.perfect["if-04"].lower()),
            ("if-08", '{"count":3,"ready":1}'),
            ("if-08", '{"count":3.0,"ready":true}'),
            ("if-08", '{"count":3,"ready":false,"ready":true}'),
            ("if-08", '{"count":3,"ready":true,"note":null}'),
            ("if-08", '```json\n{"count":3,"ready":true}\n```'),
            ("if-13", "swift brown fox leaps"),
            ("if-13", "swift fox"),
            ("if-14", "This AND that can fit"),
            ("if-15", "go north now then stop"),
            ("if-16", "swift brown fox jumps with joy this Morning"),
        ):
            with self.subTest(key=key, bad=bad):
                self.assertFalse(ev.grade(self.items[key], bad))
        self.assertTrue(ev.grade(self.items["if-08"], ' {"ready":true,"count":3} '))
        self.assertTrue(ev.grade(self.items["if-02"], "\n".join(
            reversed(self.perfect["if-02"].splitlines()))))

    def test_fact_aliases_and_exact_math(self):
        for key, good, bad in (
            ("gk-01", "  WOLFRAM. ", "It is tungsten."),
            ("gk-15", "the bosphorus", "Dardanelles"),
            ("math-02", "62/84", "0.738095"),
            ("math-03", "1932/25", "$77.28"),
            ("math-11", "38/132", "1/0"),
            ("math-22", "-12 + 5*x + x^2", "(2x-3)(x+4)-x^2"),
        ):
            with self.subTest(key=key):
                self.assertTrue(ev.grade(self.items[key], good))
                self.assertFalse(ev.grade(self.items[key], bad))

    def test_tool_calls_require_exact_schema_and_arguments(self):
        item = self.items["tool-01"]
        expected = item["grader"]["answer"]
        name, args = expected["name"], expected["arguments"]
        self.assertTrue(ev.grade(item, native_call(name, args)))
        self.assertTrue(ev.grade(item, {"content": self.perfect["tool-01"], "tool_calls": []}))
        self.assertFalse(ev.grade(item, native_call(name, args, content="Sure!")))
        self.assertFalse(ev.grade(item, native_call("wrong_tool", args)))
        self.assertFalse(ev.grade(item, native_call(name, {**args, "extra": 0})))
        self.assertFalse(ev.grade(item, native_call(name, "{invalid")))
        self.assertFalse(ev.grade(item, native_call(name, [])))
        self.assertFalse(ev.grade(item, native_call(name, {})))
        multi = native_call(name, args)
        multi["tool_calls"] *= 2
        self.assertFalse(ev.grade(item, multi))
        for field, value in args.items():
            if type(value) is int:
                for bad in (str(value), float(value), True, value + 1):
                    mut = {**args, field: bad}
                    self.assertFalse(ev.grade(item, native_call(name, mut)))
                break
        else:
            self.fail("tool-01 test fixture needs an integer argument")
        for key in ("tool-13", "tool-19"):
            self.assertFalse(ev.grade(self.items[key], native_call(name, args)))
            self.assertFalse(ev.grade(self.items[key], self.perfect[key] + " extra"))

    def test_tool_nested_arrays_optional_fields_and_numbers(self):
        for key, field, bad in (
            ("tool-02", "direct_only", 1),
            ("tool-03", "unit", "kelvin"),
            ("tool-04", "amount", "125"),
            ("tool-05", "subjects", ["Crafts", "Art"]),
            ("tool-05", "subjects", "Art,Crafts"),
            ("tool-06", "window", {"date": "2027-06-12", "start": "14:00"}),
            ("tool-08", "quarter", 1),
            ("tool-12", "range", {"first": 12, "last": 15, "extra": False}),
        ):
            with self.subTest(key=key, field=field, bad=bad):
                item = self.items[key]
                expected = item["grader"]["answer"]
                call = native_call(expected["name"], expected["arguments"] | {field: bad})
                self.assertFalse(ev.grade(item, call))
        item = self.items["tool-04"]
        expected = item["grader"]["answer"]
        call = native_call(expected["name"], expected["arguments"] | {"amount": 125.0})
        self.assertTrue(ev.grade(item, call))

    def test_leakage_markers_and_normal_code(self):
        for text in ("before ```kos\nx", "````typst\nx", "~~~ KOSPEC", "#masthead",
                     "#twocol([a], [b])", "#threecol[x]", "#sec[x]", "a  rel:xor",
                     "prio:p1", "# kospec-sheet v0.1.4", "style:runin"):
            with self.subTest(text=text):
                self.assertTrue(ev.response_leaks(text))
        for text in ("```json\n{}\n```", "```python\npass", "a masthead", "#section",
                     "rel:xors", "#twocolumns", "```kotlin", "plain text"):
            with self.subTest(text=text):
                self.assertFalse(ev.response_leaks(text))
        self.assertTrue(ev.response_leaks(native_call("lookup", r'{"q":"\u0023twocol"}')))
        self.assertTrue(ev.response_leaks(r'{"name":"lookup","arguments":{"q":"\u0023twocol"}}'))
        self.assertFalse(ev.response_leaks(
            {"content": None, "tool_calls": [{"id": "#masthead", "function": {"name": "lookup"}}]}))

    def run_cli(self, *args, expected_exit=0):
        out = subprocess.run([sys.executable, str(Path(ev.__file__)), *map(str, args)],
                             text=True, capture_output=True, check=False)
        self.assertEqual(out.returncode, expected_exit, out.stderr or out.stdout)
        return out

    def make_preds(self, directory, name, predictions, *, extra_rows=()):
        path = Path(directory) / name
        rows = [{"id": key, "response": value} for key, value in predictions.items()]
        path.write_text("".join(json.dumps(row) + "\n" for row in (*rows, *extra_rows)),
                        encoding="utf-8")
        return path

    def test_cli_perfect_regression_and_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.make_preds(tmp, "base.jsonl", self.perfect)
            out = self.run_cli("--score-jsonl", base, "--dataset", ev.DEFAULT_DATASET, "--json")
            report = json.loads(out.stdout)
            self.assertEqual(report["failed_ids"], [])
            self.assertEqual(report["leakage"], {"count": 0, "total": 100, "rate_pct": 0, "ids": []})
            for row in report["skills"].values():
                self.assertEqual(row, {"passed": 25, "total": 25, "pass_rate_pct": 100})
            # Pair by id, not by position; 1/25 = 4 pp, 2/25 = 8 pp.
            tuned = self.make_preds(tmp, "tuned.jsonl", dict(reversed(list(self.perfect.items())))
                                    | {"math-01": ""})
            report = json.loads(self.run_cli("--compare", base, tuned, "--json").stdout)
            self.assertTrue(report["gate"]["passed"])
            self.assertEqual(report["paired"]["math"]["delta_pp"], -4)
            tuned = self.make_preds(tmp, "tuned.jsonl", self.perfect | {"math-01": "", "math-02": ""})
            report = json.loads(self.run_cli("--compare", base, tuned, "--max-drop-pp", "5.0",
                                            "--json", expected_exit=1).stdout)
            self.assertEqual(report["gate"]["failures"], ["math:drop"])
            self.assertEqual(report["paired"]["math"]["losses"], 2)
            self.assertEqual(report["paired"]["math"]["delta_pp"], -8)
            self.run_cli("--compare", base, tuned, "--max-drop-pp", "8", "--json")
            swapped = self.make_preds(tmp, "swap.jsonl", self.perfect | {"math-03": ""})
            report = json.loads(self.run_cli("--compare", tuned, swapped, "--json").stdout)
            paired = report["paired"]["math"]
            self.assertEqual((paired["gains"], paired["losses"], paired["delta_pp"]), (2, 1, 4))

    def test_cli_leakage_threshold_and_optional_noninferiority(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.make_preds(tmp, "base.jsonl", self.perfect)
            tuned = self.make_preds(tmp, "tuned.jsonl", self.perfect | {"gk-01": "```kos\nx\n```"})
            report = json.loads(self.run_cli("--compare", base, tuned, "--json", expected_exit=1).stdout)
            self.assertEqual(report["gate"]["failures"], ["tuned:leakage"])
            self.assertEqual(report["tuned"]["leakage"]["ids"], ["gk-01"])
            self.assertEqual(report["leakage_delta_pp"], 1)
            self.run_cli("--compare", base, tuned, "--max-leakage-pct", "1", "--json")
            report = json.loads(self.run_cli("--compare", base, base, "--require-noninferiority",
                                            "--json", expected_exit=1).stdout)
            self.assertEqual(report["gate"]["failures"], [f"{s}:noninferiority" for s in ev.SKILLS])
            self.assertTrue(all(row["lower_95_pp"] < -5 for row in report["paired"].values()))

    def test_bad_prediction_coverage_and_payload_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = self.make_preds(tmp, "bad.jsonl", self.perfect | {"if-01": None})
            cases = (
                (missing, "response must be"),
                (self.make_preds(tmp, "missing.jsonl", {k: v for k, v in self.perfect.items()
                                                       if k != "gk-01"}), "missing 1 prediction"),
                (self.make_preds(tmp, "duplicate.jsonl", self.perfect, extra_rows=[
                    {"id": "if-01", "response": "extra"}]), "duplicate id"),
                (self.make_preds(tmp, "unknown.jsonl", self.perfect | {"other-01": ""}), "unknown id"),
            )
            for path, error in cases:
                with self.subTest(error=error):
                    result = self.run_cli("--score-jsonl", path, "--json", expected_exit=2)
                    self.assertIn(error, result.stderr)
                    self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
