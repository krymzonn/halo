#!/usr/bin/env python3
# ruff: noqa: T201 -- CLI score reports
"""Offline proxy for the competition General Check; no inference or tool execution.

# NOTE: Re-check Discord and the whitecircle/halo competition branch for new
# official General Check details before release. This is not the official check.

Dataset rows: id, skill, messages, grader; tool rows also carry OpenAI `tools`.
Only messages and tools go to the model. Use identical chat templates, tools,
generation settings and seeds for base and tuned; save one response per ID per
run. Prediction rows are {"id": "...", "response": "text"}, or use an OpenAI
assistant message object as `response` (with `content` and/or `tool_calls`).
For a text-only backend, the requested tool-call form is {"name": "...",
"arguments": {...}}. Do not wrap, extract, or repair model responses.

Exit codes: 0 scored / gate passed, 1 regression gate failed, 2 input error.
The default gates are point estimates: at most 5.0 pp drop per skill and 0%
tuned leakage. Optional --require-noninferiority also gates on each skill's
one-sided 95% paired lower bound (conservative; not adjusted across skills).
"""

import argparse
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

SKILLS = ("if", "gk", "math", "tool")
DEFAULT_DATASET = Path(__file__).resolve().parents[1] / "data/eval/general_retention_100.jsonl"
LEAKAGE = re.compile(
    r"(?:`{3,}|~{3,})[ \t]*(?:kos(?:pec)?|typst)\b"
    r"|#\s*(?:masthead|twocol|threecol|runin|ltable|supp|tint)(?![\w-])"
    r"|#\s*(?:sec|ex|note|fig|pagebreak)\s*[(\[]"
    r"|\b(?:rel:(?:xor|ortho|vs|seq)|prio:p[012]|style:runin|kospec-sheet)\b",
    re.IGNORECASE,
)
NUMBER = re.compile(r"[+-]?(?:[0-9]+/[0-9]+|[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
TERM = re.compile(r"([+-]?)(?:([0-9]*)\*?x(?:\^([0-3]))?|([0-9]+))")


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def invalid_constant(name):
    raise ValueError(f"not a JSON number: {name}")


def parse_json(text):
    return json.loads(text, object_pairs_hook=unique_object, parse_float=Decimal,
                      parse_constant=invalid_constant)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            try:
                row = parse_json(line)
                if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
                    raise ValueError("expected an object with a nonempty string id")
            except (ValueError, InvalidOperation) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            yield line_no, row


def load_dataset(path):
    items = {}
    for line_no, row in read_jsonl(path):
        key = row["id"]
        if key in items:
            raise ValueError(f"{path}:{line_no}: duplicate id {key!r}")
        if (row.get("skill") not in SKILLS or not isinstance(row.get("grader"), dict)
                or not isinstance(row.get("messages"), list) or not row["messages"]):
            raise ValueError(f"{path}:{line_no}: invalid skill, grader, or messages")
        items[key] = row
    if {row["skill"] for row in items.values()} != set(SKILLS):
        raise ValueError(f"{path}: dataset must contain every skill: {', '.join(SKILLS)}")
    return items


def load_predictions(path, items):
    predictions = {}
    for line_no, row in read_jsonl(path):
        key = row["id"]
        if key in predictions:
            raise ValueError(f"{path}:{line_no}: duplicate id {key!r}")
        if key not in items:
            raise ValueError(f"{path}:{line_no}: unknown id {key!r}")
        response = row.get("response")
        if isinstance(response, dict):
            if (response.get("role", "assistant") != "assistant"
                    or not ("content" in response or "tool_calls" in response)
                    or (response.get("content") is not None
                        and not isinstance(response["content"], str))
                    or (response.get("tool_calls") is not None
                        and not isinstance(response["tool_calls"], list))):
                raise ValueError(f"{path}:{line_no}: invalid assistant message")
        elif not isinstance(response, str):
            raise ValueError(f"{path}:{line_no}: response must be text or an assistant message")
        predictions[key] = response
    if missing := sorted(items.keys() - predictions.keys()):
        raise ValueError(f"{path}: missing {len(missing)} prediction(s): {', '.join(missing[:5])}")
    return predictions


def json_equal(actual, expected):
    """Compare JSON values without treating true as 1 or a float as an int."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            json_equal(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(map(json_equal, actual, expected))
    return actual == expected


def check_format(text, grader):
    kind = grader["kind"]
    if kind == "exact":
        return text == grader["answer"]
    if kind == "json":
        return json_equal(parse_json(text), grader["answer"])
    if kind == "bullets":
        actual = text.split("\n")
        expected = [grader["prefix"] + value for value in grader["items"]]
        return actual == expected if grader["ordered"] else Counter(actual) == Counter(expected)
    if kind == "words":
        pattern = grader.get("pattern", r"[A-Za-z]+(?: [A-Za-z]+)*")
        if not re.fullmatch(pattern, text):
            return False
        words = text.lower().split(" ")
        return (grader["min"] <= len(words) <= grader["max"]
                and not set(words).intersection(grader.get("forbidden_words", ()))
                and not set(text.lower()).intersection(grader.get("forbidden_letters", ())))
    raise ValueError(f"unknown format grader: {kind!r}")


def normalize_fact(text):
    text = unicodedata.normalize("NFKC", text).strip().casefold()
    return " ".join(text.removesuffix(".").split())


def math_value(text, form):
    text = text.strip().replace("−", "-")
    if not text or len(text) > 256:
        raise ValueError("invalid math answer length")
    if form == "number" and NUMBER.fullmatch(text):
        return Fraction(text)
    if form == "polynomial":
        # Expanded integer polynomial in x; order, spaces, and * optional.
        text = re.sub(r"[ \t]*(?=[+*\-^])|(?<=[+*\-^])[ \t]*", "", text)
        coefficients = {}
        pos = 0
        while pos < len(text):
            match = TERM.match(text, pos)
            if not match:
                break
            sign, coefficient, power, constant = match.groups()
            if (pos and not sign) or (coefficient == "" and match.group().lstrip("+-").startswith("*")):
                break
            degree = 0 if constant is not None else int(power if power is not None else "1")
            if degree in coefficients:
                break
            coefficients[degree] = (-1 if sign == "-" else 1) * int(constant or coefficient or "1")
            pos = match.end()
        if pos == len(text):
            return tuple(coefficients.get(i, 0) for i in range(4))
    raise ValueError(f"invalid {form} answer")


def valid_argument(value, schema):
    """Validate the closed JSON Schema subset used by this suite."""
    kind = schema["type"]
    if "enum" in schema and not any(json_equal(value, option) for option in schema["enum"]):
        return False
    if kind == "object":
        if not isinstance(value, dict):
            return False
        properties = schema["properties"]
        return (set(schema["required"]) <= value.keys() <= properties.keys()
                and all(valid_argument(entry, properties[key]) for key, entry in value.items()))
    if kind == "array":
        return isinstance(value, list) and all(valid_argument(entry, schema["items"]) for entry in value)
    if kind == "number":
        return type(value) in (int, Decimal)
    return type(value) is {"string": str, "integer": int, "boolean": bool}[kind]


def arguments_equal(actual, expected, schema):
    if schema["type"] == "object":
        return actual.keys() == expected.keys() and all(
            arguments_equal(actual[key], expected[key], schema["properties"][key]) for key in expected
        )
    if schema["type"] == "array":
        return len(actual) == len(expected) and all(
            arguments_equal(a, b, schema["items"]) for a, b in zip(actual, expected, strict=True)
        )
    return actual == expected if schema["type"] == "number" else json_equal(actual, expected)


def check_call(item, text, calls):
    if calls:
        if text or len(calls) != 1:
            return False
        call = calls[0]
        if (not isinstance(call, dict) or call.keys() - {"id", "type", "function"}
                or call.get("type") != "function"
                or ("id" in call and (not isinstance(call["id"], str) or not call["id"]))):
            return False
        function = call.get("function")
        if (not isinstance(function, dict) or function.keys() != {"name", "arguments"}
                or not isinstance(function["arguments"], str)):
            return False
        function = {"name": function["name"], "arguments": parse_json(function["arguments"])}
    else:
        function = parse_json(text)
    expected = item["grader"]["answer"]
    if (not isinstance(function, dict) or function.keys() != expected.keys()
            or function["name"] != expected["name"]):
        return False
    schema = next(tool["function"]["parameters"] for tool in item["tools"]
                  if tool["function"]["name"] == expected["name"])
    return (valid_argument(function["arguments"], schema)
            and arguments_equal(function["arguments"], expected["arguments"], schema))


def grade(item, response):
    if isinstance(response, str):
        text, calls = response, []
    else:
        text, calls = response.get("content") or "", response.get("tool_calls") or []
    skill, rule = item["skill"], item["grader"]
    try:
        if skill == "tool" and rule["mode"] == "call":
            return check_call(item, text, calls)
        if calls:
            return False
        if skill in ("if", "tool"):
            return check_format(text, rule)
        if skill == "gk":
            return normalize_fact(text) in {
                normalize_fact(answer) for answer in (rule["answer"], *rule["aliases"])
            }
        return math_value(text, rule["form"]) == math_value(rule["answer"], rule["form"])
    except (ValueError, ZeroDivisionError, InvalidOperation, RecursionError):
        return False


def has_leakage(value):
    # Check model-authored content, including structured tool-call arguments.
    if isinstance(value, str):
        return bool(LEAKAGE.search(value))
    if isinstance(value, dict):
        return any(has_leakage(key) or has_leakage(entry) for key, entry in value.items())
    if isinstance(value, list):
        return any(map(has_leakage, value))
    return False


def text_leaks(text):
    if has_leakage(text):
        return True
    # Treat markers encoded inside JSON strings the same as literal markers.
    if text and "\\" in text and text.lstrip().startswith(("{", "[", '"')):
        try:
            return has_leakage(parse_json(text))
        except (ValueError, InvalidOperation, RecursionError):
            pass
    return False


def response_leaks(response):
    if isinstance(response, str):
        return text_leaks(response)
    calls = response.get("tool_calls") or []
    for call in calls:
        if not isinstance(call, dict):
            if has_leakage(call):
                return True
            continue
        # IDs/roles can be assigned by the serving backend, not the model.
        function = call.get("function")
        if has_leakage(function):
            return True
        if (isinstance(function, dict) and isinstance(function.get("arguments"), str)
                and text_leaks(function["arguments"])):
            return True
    return text_leaks(response.get("content"))


def evaluate(items, predictions):
    return {key: (grade(item, predictions[key]), response_leaks(predictions[key]))
            for key, item in items.items()}


def score(items, results):
    by_skill = {}
    for skill in SKILLS:
        keys = [key for key, item in items.items() if item["skill"] == skill]
        if not keys:
            continue
        passed = sum(results[key][0] for key in keys)
        by_skill[skill] = {"passed": passed, "total": len(keys), "pass_rate_pct": 100 * passed / len(keys)}
    leaking_ids = [key for key in items if results[key][1]]
    return {"skills": by_skill, "leakage": {
        "count": len(leaking_ids), "total": len(items),
        "rate_pct": 100 * len(leaking_ids) / len(items), "ids": leaking_ids,
    }, "failed_ids": [key for key in items if not results[key][0]]}


def binomial_upper(count, n, alpha):
    """One-sided exact (Clopper–Pearson) upper limit via binomial CDF inversion."""
    if count == n:
        return 1.0
    if count == 0:
        return -math.expm1(math.log(alpha) / n)
    # Log coefficients precomputed once; stable even when the tails underflow.
    log_coeffs = [math.log(math.comb(n, i)) for i in range(count + 1)]
    lo, hi = 0.0, 1.0
    for _ in range(52):
        mid = (lo + hi) / 2
        log_p, log_q = math.log(mid), math.log1p(-mid)
        cdf = math.fsum(math.exp(coef + i * log_p + (n - i) * log_q)
                        for i, coef in enumerate(log_coeffs))
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def compare(items, base, tuned, max_drop_pp, max_leakage_pct, require_noninferiority=False):
    base_score, tuned_score = score(items, base), score(items, tuned)
    deltas, failures = {}, []
    for skill in SKILLS:
        keys = [key for key, item in items.items() if item["skill"] == skill]
        gains = sum(not base[key][0] and tuned[key][0] for key in keys)
        losses = sum(base[key][0] and not tuned[key][0] for key in keys)
        n = len(keys)
        # Paired difference = P(gain) - P(loss). Bound both marginals with
        # one-sided 97.5% limits; union bound does not assume independence.
        gain_lower = 1 - binomial_upper(n - gains, n, 0.025)
        loss_upper = binomial_upper(losses, n, 0.025)
        lower_pp = 100 * (gain_lower - loss_upper)
        deltas[skill] = {"gains": gains, "losses": losses, "delta_pp": 100 * (gains - losses) / n,
                         "lower_95_pp": lower_pp}
        if Fraction(100 * (losses - gains), n) > max_drop_pp:
            failures.append(f"{skill}:drop")
        if require_noninferiority and lower_pp <= -float(max_drop_pp):
            failures.append(f"{skill}:noninferiority")
    base_n, tuned_n = base_score["leakage"]["count"], tuned_score["leakage"]["count"]
    if Fraction(100 * tuned_n, len(items)) > max_leakage_pct:
        failures.append("tuned:leakage")
    return {"base": base_score, "tuned": tuned_score, "paired": deltas,
            "leakage_delta_pp": 100 * (tuned_n - base_n) / len(items),
            "gate": {"passed": not failures, "failures": failures, "max_drop_pp": float(max_drop_pp),
                     "max_leakage_pct": float(max_leakage_pct),
                     "require_noninferiority": require_noninferiority}}


def percent(text):
    try:
        value = Decimal(text)
        if not value.is_finite() or not 0 <= value <= 100:
            raise ValueError
        return value
    except (InvalidOperation, ValueError) as exc:
        raise argparse.ArgumentTypeError("expected a finite percentage in [0, 100]") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--score-jsonl", type=Path, metavar="PREDICTIONS", help="score one JSONL run")
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("BASE", "TUNED"),
                      help="compare two runs paired by item ID")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                        help=f"dataset JSONL (default: {DEFAULT_DATASET.name})")
    parser.add_argument("--max-drop-pp", type=percent, default="5.0",
                        help="maximum drop per skill, in percentage points (default: 5.0)")
    parser.add_argument("--max-leakage-pct", type=percent, default="0.0",
                        help="maximum tuned responses with leakage, in percent (default: 0.0)")
    parser.add_argument("--require-noninferiority", action="store_true",
                        help="also require each 95%% lower bound to clear the drop margin")
    parser.add_argument("--json", action="store_true", help="emit machine-readable results")
    args = parser.parse_args(argv)
    try:
        items = load_dataset(args.dataset)
        if args.compare:
            base, tuned = (evaluate(items, load_predictions(path, items)) for path in args.compare)
            report = compare(items, base, tuned, args.max_drop_pp, args.max_leakage_pct,
                             args.require_noninferiority)
        else:
            report = score(items, evaluate(items, load_predictions(args.score_jsonl, items)))
    except (OSError, ValueError, InvalidOperation, RecursionError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    elif args.compare:
        print("skill   base%   tuned%   delta pp   lower 95% pp   gains/losses")
        for skill, paired in report["paired"].items():
            b, t = (report[arm]["skills"][skill]["pass_rate_pct"] for arm in ("base", "tuned"))
            print(f"{skill:5s} {b:7.2f} {t:8.2f} {paired['delta_pp']:10.2f}"
                  f" {paired['lower_95_pp']:14.2f}   {paired['gains']}/{paired['losses']}")
        b, t = (report[arm]["leakage"]["rate_pct"] for arm in ("base", "tuned"))
        print(f"Leakage: {b:.2f}% -> {t:.2f}%")
        print("Gate: PASS" if report["gate"]["passed"]
              else "Gate: FAIL (" + ", ".join(report["gate"]["failures"]) + ")")
    else:
        for skill, row in report["skills"].items():
            print(f"{skill}: {row['passed']}/{row['total']} ({row['pass_rate_pct']:.2f}%)")
        print(f"Leakage: {report['leakage']['rate_pct']:.2f}%")
    return int(args.compare is not None and not report["gate"]["passed"])


if __name__ == "__main__":
    sys.exit(main())
