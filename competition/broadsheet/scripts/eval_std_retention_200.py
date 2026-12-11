#!/usr/bin/env python3
# ruff: noqa: T201 -- CLI score reports
"""Score Cohort-3 predictions (id, response) locally. No model or tokenizer needed."""

import argparse
import json
import re
import sys
from decimal import InvalidOperation
from fractions import Fraction
from itertools import dropwhile
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from competition.broadsheet.scripts import eval_general_retention as general  # noqa: E402

MODEL_ROLE = "<|message_model|>"
THINKING = "<|content_thinking|>"
TEXT = "<|content_text|>"
INVOKE = "<|content_invoke_tool_json|>"
END = "<|end_message|>"
# Only extract the standalone answer on the last nonblank line. An occurrence
# in scratch work, a list of alternatives or a malformed thousands group is not an answer.
NUMBER = re.compile(
    r"(?:####\s*|(?:final )?answer:\s*|the answer is\s+)?[$£€]?([+-]?(?:"
    r"\d+/\d+|(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:e[+-]?\d{1,3})?))",
    re.IGNORECASE,
)
OPTION = re.compile(r"(?:(?:final )?answer:\s*)?(?:\(([A-D])\)|([A-D]))[.]?", re.IGNORECASE)
SHEET = re.compile(
    r'(?im)#import\s+["\'][^"\']*tersheet\.typ["\']|'
    r"#show:\s*sheet\.with\s*\(|^\s*`{3,}\s*tersheet\b|#(?:tersheet|leftcol|rightcol)\s*[\[(]|"
    r"^[ \t]*[*+-] [^\n]+\n[ \t]{2,}[!=\[\]?] \S"
)


def relation(count, op, threshold):
    if op == "less than":
        return count < threshold
    if op == "at least":
        return count >= threshold
    raise ValueError(f"Unknown IFEval relation {op}")


def if_constraint(kind, a, text):
    """Strict check_following semantics for the frozen subset, including regex quirks.

    Adapted from Google Research, instruction_following_eval/instructions.py
    (Apache-2.0; copyright The Google Research Authors; revision in manifest).
    No response transformations from the optional 'loose' metric.
    """
    match kind:
        case "keywords:existence":
            return all(re.search(k, text, re.IGNORECASE) for k in a["keywords"])
        case "keywords:forbidden_words":
            return not any(re.search(r"\b" + k + r"\b", text, re.IGNORECASE) for k in a["forbidden_words"])
        case "keywords:frequency":
            return relation(len(re.findall(a["keyword"].strip(), text, re.IGNORECASE)), a["relation"], a["frequency"])
        case "keywords:letter_frequency":
            return relation(text.lower().count(a["letter"].strip().lower()), a["let_relation"], a["let_frequency"])
        case "punctuation:no_comma":
            return "," not in text
        case "startend:quotation":
            value = text.strip()
            return len(value) > 1 and value[0] == value[-1] == '"'
        case "startend:end_checker":
            return text.strip().strip('"').lower().endswith(a["end_phrase"].strip().lower())
        case "combination:repeat_prompt":
            return text.strip().lower().startswith(a["prompt_to_repeat"].strip().lower())
        case "combination:two_responses" | "length_constraints:number_paragraphs":
            parts = text.split("******") if kind == "combination:two_responses" else re.split(r"\s?\*\*\*\s?", text)
            if any(not part.strip() for part in parts[1:-1]):
                return False
            parts = [part.strip() for part in parts if part.strip()]
            if kind == "combination:two_responses":
                return len(parts) == 2 and parts[0] != parts[1]
            return len(parts) == a["num_paragraphs"]
        case "detectable_content:number_placeholders":
            return len(re.findall(r"\[.*?\]", text)) >= a["num_placeholders"]
        case "detectable_content:postscript":
            marker = a["postscript_marker"]
            pattern = {"P.P.S": r"p\.\s?p\.\s?s", "P.S.": r"p\.\s?s\."}.get(marker, marker.lower())
            return bool(re.search(r"\s*" + pattern + r".*$", text.lower(), re.MULTILINE))
        case "detectable_format:title":
            return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", text))
        case "detectable_format:number_bullet_lists":
            patterns = (r"^\s*\*[^\*].*$", r"^\s*-.*$")
            return sum(len(re.findall(p, text, re.MULTILINE)) for p in patterns) == a["num_bullets"]
        case "detectable_format:number_highlighted_sections":
            single = re.findall(r"\*[^\n\*]*\*", text)
            double = re.findall(r"\*\*[^\n\*]*\*\*", text)
            return sum(bool(t.strip("*").strip()) for t in single + double) >= a["num_highlights"]
        case "detectable_format:multiple_sections":
            return len(re.findall(r"\s?" + a["section_spliter"].strip() + r"\s?\d+\s?", text)) >= a["num_sections"]
        case "detectable_format:constrained_response":
            return any(f"My answer is {w}." in text for w in ("yes", "no", "maybe"))
        case "detectable_format:json_format":
            value = text.strip()
            for prefix in ("```json", "```Json", "```JSON", "```"):
                value = value.removeprefix(prefix)
            try:
                json.loads(value.removesuffix("```").strip())
                return True
            except (ValueError, RecursionError):
                return False
    raise ValueError(f"Unsupported IFEval instruction {kind}")


def native_response(body):
    """Decode a Mini turn after the first model role token, or return the raw turn."""
    raw = MODEL_ROLE + body
    if not body.endswith(END):
        return raw
    parts = body.removesuffix(END).split(END + MODEL_ROLE)
    if any(END in part or MODEL_ROLE in part for part in parts):
        return raw
    parts = list(dropwhile(lambda part: part.startswith(THINKING), parts))
    if not parts:
        return raw
    if len(parts) == 1 and parts[0].startswith(TEXT):
        return {"role": "assistant", "content": parts[0].removeprefix(TEXT)}
    calls = []
    for part in parts:
        name, marker, payload = part.partition(INVOKE)
        if not marker or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
            return raw
        try:
            obj = json.loads(payload, object_pairs_hook=general.unique_object, parse_constant=general.invalid_constant)
            if (
                not isinstance(obj, dict)
                or obj.keys() != {"name", "args"}
                or obj["name"] != name
                or not isinstance(obj["args"], dict)
            ):
                return raw
            args = json.dumps(obj["args"], ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except (ValueError, RecursionError):
            return raw
        calls.append({"type": "function", "function": {"name": name, "arguments": args}})
    return {"role": "assistant", "tool_calls": calls}


def check_calls(row, calls):
    """Compare a multiset of native function calls as typed JSON trees; never execute calls."""
    expected = list(row["grader"]["calls"])
    if len(calls) != len(expected):
        return False
    schemas = {s["function"]["name"]: s["function"]["parameters"] for s in row["tools"]}
    ids = set()
    for call in calls:
        if not isinstance(call, dict) or call.keys() - {"type", "id", "function"} or call.get("type") != "function":
            return False
        if "id" in call:
            ident = call["id"]
            if not isinstance(ident, str) or not ident or ident in ids:
                return False
            ids.add(ident)
        fn = call.get("function")
        if not isinstance(fn, dict) or fn.keys() != {"name", "arguments"} or not isinstance(fn["name"], str):
            return False
        schema = schemas.get(fn["name"])
        args = fn["arguments"]
        if isinstance(args, str):
            args = general.parse_json(args)
        if schema is None or not general.valid_argument(args, schema):
            return False
        for i, target in enumerate(expected):
            if target["name"] == fn["name"] and general.arguments_equal(args, target["arguments"], schema):
                expected.pop(i)
                break
        else:
            return False
    return True


def grade(row, response):
    if row["skill"] == "tool" and isinstance(response, str) and response.startswith(MODEL_ROLE):
        response = native_response(response.removeprefix(MODEL_ROLE))
        if isinstance(response, str):
            return False
    text = response if isinstance(response, str) else response.get("content") or ""
    calls = [] if isinstance(response, str) else response.get("tool_calls") or []
    rule = row["grader"]
    if calls:
        try:
            return "calls" in rule and not text.strip() and check_calls(row, calls)
        except (ValueError, InvalidOperation, RecursionError):
            return False
    if not text.strip() or "calls" in rule:
        return False
    last = text.strip().splitlines()[-1].strip()
    if row["skill"] == "math":
        match = NUMBER.fullmatch(last.replace("−", "-"))
        if not match or len(match[1]) > 256:
            return False
        try:
            return Fraction(match[1].replace(",", "")) == Fraction(rule["answer"])
        except (ValueError, ZeroDivisionError):
            return False
    if row["skill"] == "gk":
        match = OPTION.fullmatch(last)
        return bool(match and (match[1] or match[2]).upper() == rule["answer"])
    if row["skill"] == "if":
        return all(
            if_constraint(kind, args, text)
            for kind, args in zip(rule["instruction_id_list"], rule["kwargs"], strict=True)
        )
    return text.strip() == rule["answer"]


def sheet_syntax(value):
    if isinstance(value, dict):
        return any(sheet_syntax(k) or sheet_syntax(v) for k, v in value.items())
    if isinstance(value, list):
        return any(map(sheet_syntax, value))
    if isinstance(value, str):
        if SHEET.search(value):
            return True
        if "\\" in value and value.lstrip().startswith(("{", "[")):
            try:
                return sheet_syntax(general.parse_json(value))
            except (ValueError, InvalidOperation, RecursionError):
                pass
    return False


def leaks(response):
    if general.response_leaks(response):
        return True
    if isinstance(response, str):
        return sheet_syntax(response)
    return sheet_syntax(response.get("content")) or any(
        sheet_syntax(c.get("function")) for c in response.get("tool_calls") or [] if isinstance(c, dict)
    )


def evaluate(items, predictions):
    return {key: (grade(row, predictions[key]), leaks(predictions[key])) for key, row in items.items()}


def score(items, results):
    report = general.score(items, results)
    passed = sum(correct for correct, _ in results.values())
    report["overall"] = {"passed": passed, "total": len(items), "pass_rate_pct": 100 * passed / len(items)}
    return report


def compare(items, stock, tuned):
    report = general.compare(items, stock, tuned, 5, 0)
    for arm, results in (("base", stock), ("tuned", tuned)):
        report[arm]["overall"] = score(items, results)["overall"]
    gains = sum(r["gains"] for r in report["paired"].values())
    losses = sum(r["losses"] for r in report["paired"].values())
    report["paired_overall"] = {"gains": gains, "losses": losses, "delta_pp": 100 * (gains - losses) / len(items)}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--score-jsonl", type=Path)
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("STOCK", "TUNED"))
    parser.add_argument("--dataset", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        items = general.load_dataset(args.dataset)
        if args.compare:
            stock, tuned = [evaluate(items, general.load_predictions(path, items)) for path in args.compare]
            report = compare(items, stock, tuned)
        else:
            report = score(items, evaluate(items, general.load_predictions(args.score_jsonl, items)))
    except (ValueError, InvalidOperation, OSError, RecursionError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
