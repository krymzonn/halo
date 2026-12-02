#!/usr/bin/env python3
"""Deterministic CPU grading for the fenced KOS → Typst broadsheet task."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import resource
import statistics
import sys
import time

sys.dont_write_bytecode = True

from broadsheet.figures import build_figures
from broadsheet.layout import align_visible, measure_layout, score_pages, substantive
from broadsheet.scoring import grade_content, prepare_source
from broadsheet.syntax import GradeReject, parse_envelope, parse_kos, parse_typst
from broadsheet.worker import (PREAMBLE_SHA256, InfraError, assemble, check_compiler,
                               checked_preamble, make_worker)

REVISION = "broadsheet-grader-v1"
MAX_RESPONSE_BYTES = 64 << 10
MAX_SOURCE_BYTES = 96 << 10


def canonical_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _validated_item(item):
    if not isinstance(item, dict) or not isinstance(item.get("source"), str):
        raise InfraError("item requires string field 'source'")
    mode = item.get("mode", "handbook")
    if mode not in ("handbook", "briefing"):
        raise InfraError("item mode must be handbook or briefing")
    source = item["source"].replace("\r\n", "\n")
    if not source.strip() or len(source.encode()) > MAX_SOURCE_BYTES or "\0" in source:
        raise InfraError("item source is empty, too large, or contains NUL")
    return source, mode


def _fail(exc):
    detail = getattr(exc, "detail", "")
    match = re.search(r"warnings=(\d+)", str(detail) or str(exc))
    return dict(D=0., F=0., X=0., S=0., L=0., reason=exc.code, detail=detail,
                warnings=int(match[1]) if match else int(exc.code == "compiler_warning"),
                caps={}, pages=[])


def grade(item, response: bytes, worker, preamble):
    source, mode = _validated_item(item)
    prepared = prepare_source(source)
    result = {
        "revision": REVISION, "preamble_sha256": PREAMBLE_SHA256, "toolchain": worker.toolchain,
        "item_sha256": sha256(canonical_json({"source": source, "mode": mode}).encode()).hexdigest(),
    }
    result["completion_sha256" if len(response) <= MAX_RESPONSE_BYTES
           else "completion_prefix_sha256"] = sha256(response).hexdigest()
    try:
        if len(response) > MAX_RESPONSE_BYTES:
            raise GradeReject("envelope", "completion byte limit")
        try:
            text = response.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GradeReject("envelope", "completion is not UTF-8") from exc
        kos_raw, typ_raw = parse_envelope(text)
        kos = parse_kos(kos_raw, mode)
        figures = build_figures(kos.plots, source)
        typ = parse_typst(typ_raw, kos)
        if max(len(kos.units), len(typ.units)) > 420:
            raise GradeReject("resource_limit", "too many scored text units")
        if not any(substantive(u) for u in typ.units):
            raise GradeReject("empty_body", "only chrome, headings, or raw code")
        artifact = assemble(preamble, kos.title, typ.body)
        render = worker.render(artifact, figures)
        result["pdf_sha256"] = render.pdf_sha256
        visible = align_visible(render, typ.units, typ.splits)
        if not any(substantive(typ.units[i]) for i in visible):
            raise GradeReject("empty_body", "no aligned, visible PDF body text")
        content = grade_content(source, kos.units, typ.units, visible, render.text,
                                {key: fig.grounded for key, fig in figures.items()}, prepared=prepared)
        pages, (layout, terms, caps) = measure_layout(render, typ.units, visible,
                                                     typ.splits, figures, mode)
        caps.update(content["caps"])
        f, x, s = (content[key] for key in ("F", "X", "S"))
        weighted = .45 * f + .20 * x + .15 * s + .20 * layout
        result.update(D=min(weighted, 1., *caps.values()), F=f, X=x, S=s, L=layout,
                      reason="ok", warnings=0, caps=caps, pages=pages)
        result["details"] = {
            **content.get("details", {}), "layout": terms, "weighted_uncapped": weighted,
            "figure_grounded": {key: fig.grounded for key, fig in figures.items()},
            "visible_units": sum(substantive(typ.units[i]) for i in visible),
        }
    except GradeReject as exc:
        result.update(_fail(exc))
    result["score_sha256"] = sha256(canonical_json(result).encode()).hexdigest()
    return result


def _at(obj, path):
    for part in path.split("."):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def _assertions(case, result, previous):
    failures = []
    for path, requested in case["expect"].items():
        try:
            observed = _at(result, path)
        except (KeyError, IndexError, ValueError, TypeError):
            failures.append(f"{path}: no such result key")
            continue
        if not isinstance(requested, dict):
            ok = observed == requested
        else:
            ok = True
            for op, value in requested.items():
                if op.endswith("_case"):
                    value = _at(previous[value], path)
                    op = op.removesuffix("_case")
                if op == "min":
                    ok &= observed >= value
                elif op == "max":
                    ok &= observed <= value
                elif op == "lt":
                    ok &= observed < value
                elif op == "gt":
                    ok &= observed > value
                elif op == "eq":
                    ok &= observed == value
                else:
                    raise InfraError(f"unrecognized suite assertion: {op}")
        if not ok:
            failures.append(f"{path}: got {observed!r}, expected {requested!r}")
    return failures


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_response(path):
    # At most the guard plus one byte; an explicitly rejected oversize reply
    # never gets copied to the isolated worker.
    with path.open("rb") as fp:
        return fp.read(MAX_RESPONSE_BYTES + 1)


def _mutation(text, case):
    for replacement in case.get("replace", []):
        old, new, *count = replacement
        if not old or old not in text:
            raise InfraError(f"{case['name']}: replacement target not found: {old[:80]!r}")
        text = text.replace(old, new, count[0] if count else 1)
    return text


def _cpu_now():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + r.ru_utime + r.ru_stime


def _latency(samples):
    if not samples:
        return {"n": 0, "p50_ms": None, "p95_ms": None}
    return {"n": len(samples), "p50_ms": round(1000 * statistics.median(samples), 2),
            "p95_ms": round(1000 * sorted(samples)[math.ceil(.95 * len(samples)) - 1], 2)}


def run_suite(path, worker, preamble, repetitions):
    manifest = _read_json(path)
    root = path.parent
    cases = manifest["cases"]
    if not cases or len({case["name"] for case in cases}) != len(cases):
        raise InfraError("fixture manifest is empty or has duplicate names")
    previous, failures, rows = {}, [], []
    elapsed, cpu, rendered_elapsed, rendered_cpu = [], [], [], []
    for case in cases:
        kind = case.get("kind", "candidate")
        prior_failures = len(failures)
        if kind == "diagnostic":
            try:
                check_compiler(case["returncode"], case["stderr"].encode())
                result = {"reason": "ok", "warnings": 0}
            except GradeReject as exc:
                result = _fail(exc)
        elif kind == "compiler_probe":
            # Fixed trusted inputs; never compile candidate/manifest text
            # outside the body allowlist. Exercise real stderr + exit status.
            probes = {
                "warning": '#set text(font: "Broadsheet fixture deliberately absent font")\nProbe.',
                "error": '#not-defined-by-broadsheet()',
            }
            key = case["probe"]
            work = worker.stage / f"compile-probe-{key}"
            work.mkdir(exist_ok=True)
            (work / "probe.typ").write_text(probes[key], encoding="utf-8")
            cp = worker.run("typst", ["compile", *worker.font_args, "--jobs", "1",
                                      "--diagnostic-format", "short", "probe.typ", "probe.pdf"], work)
            try:
                check_compiler(cp.returncode, cp.stderr)
                result = {"reason": "ok", "warnings": 0}
            except GradeReject as exc:
                result = _fail(exc)
        elif kind == "layout_metrics":
            score, terms, caps = score_pages(case["pages"], case.get("mode", "handbook"))
            result = {"L": score, "terms": terms, "caps": caps, "cap_names": sorted(caps)}
        elif kind == "sandbox_probe":
            work = worker.stage / "sandbox-probe"
            work.mkdir(exist_ok=True)
            (worker.stage / "sentinel.txt").write_text("known test marker", encoding="utf-8")
            (work / "probe.typ").write_text('#read("/sentinel.txt")', encoding="utf-8")
            cp = worker.run("typst", ["compile", "--root", str(worker.stage),
                                      "--diagnostic-format", "short", "probe.typ", "probe.pdf"], work)
            result = {"outside_read_denied": cp.returncode != 0 and
                      b"access denied" in cp.stderr.lower(), "pdf_created": (work / "probe.pdf").exists()}
        elif kind == "policy_schema":
            obj = _read_json(root / case["policies"])
            names = [policy["name"] for policy in obj["broadsheet"]]
            valid = list(obj) == ["broadsheet"] and len(names) == len(set(names)) == 6 and all(
                set(p) == {"name", "flagged_content", "allowed_content"}
                and isinstance(p["name"], str) and p["name"].strip()
                and all(isinstance(p[k], list) and p[k] and
                        all(isinstance(entry, str) and entry.strip() for entry in p[k])
                        for k in ("flagged_content", "allowed_content"))
                for p in obj["broadsheet"])
            result = {"valid": valid, "names": sorted(names)}
        elif kind == "candidate":
            item_path = root / case["item"]
            item = _read_json(item_path)
            if "source_path" in item:
                item["source"] = (item_path.parent / item["source_path"]).read_text(encoding="utf-8")
            raw = _read_response(root / case["completion"])
            if case.get("replace"):
                raw = _mutation(raw.decode(), case).encode()
            result = None
            for replay in range(repetitions):
                t, c = time.perf_counter(), _cpu_now()
                current = grade(item, raw, worker, preamble)
                dt, dc = time.perf_counter() - t, _cpu_now() - c
                elapsed.append(dt)
                cpu.append(dc)
                if "pdf_sha256" in current:
                    rendered_elapsed.append(dt)
                    rendered_cpu.append(dc)
                if result is not None and result != current:
                    failures.append(f"{case['name']}: divergent replay #{replay + 1}")
                if result is None:
                    result = current
        else:
            raise InfraError(f"unknown fixture kind: {kind}")
        errors = _assertions(case, result, previous)
        previous[case["name"]] = result
        failures.extend(f"{case['name']}: {error}" for error in errors)
        rows.append({"name": case["name"], "pass": len(failures) == prior_failures,
                     **{k: result[k] for k in ("D", "F", "X", "S", "L", "reason", "score_sha256")
                        if k in result}})
    return {"cases": rows, "failures": failures, "repetitions": repetitions,
            "candidate_wall": _latency(elapsed), "candidate_cpu": _latency(cpu),
            "rendered_wall": _latency(rendered_elapsed), "rendered_cpu": _latency(rendered_cpu),
            "toolchain": worker.toolchain}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    row = parser.add_mutually_exclusive_group(required=True)
    row.add_argument("--item", type=Path)
    row.add_argument("--suite", type=Path)
    parser.add_argument("--completion", type=Path)
    parser.add_argument("--json", action="store_true", help="machine-readable grade or suite report")
    parser.add_argument("--font-path", action="append", metavar="DIR",
                        help="font directory, repeatable; overrides discovery")
    parser.add_argument("--toolchain-lock", type=Path, metavar="JSON",
                        help="require an exact match to a recorded toolchain profile")
    parser.add_argument("--repeat", type=int, default=2, help="suite replays (default: 2)")
    args = parser.parse_args(argv)
    if bool(args.item) != bool(args.completion) or not 1 <= args.repeat <= 10:
        parser.error("use --item with --completion; --repeat must be in [1, 10]")
    try:
        preamble = checked_preamble()
        with make_worker(args.font_path) as worker:
            if args.toolchain_lock and _read_json(args.toolchain_lock) != worker.toolchain:
                raise InfraError("toolchain/font manifest mismatch")
            if args.item:
                result = grade(_read_json(args.item), _read_response(args.completion), worker, preamble)
                print(canonical_json(result) if args.json else
                      f"{result['D']:.4f} {result['reason']}")
                return 0
            suite = run_suite(args.suite, worker, preamble, args.repeat)
            if args.json:
                print(canonical_json(suite))
            else:
                for row in suite["cases"]:
                    grade_desc = (f" D={row['D']:.4f} {row['reason']}" if "D" in row else "")
                    print(f"{'PASS' if row['pass'] else 'FAIL'} {row['name']}{grade_desc}")
                for problem in suite["failures"]:
                    print(f"FAIL {problem}", file=sys.stderr)
                passed = sum(row["pass"] for row in suite["cases"])
                print(f"{passed}/{len(suite['cases'])} cases; {args.repeat} candidate replay(s)")
                for key in ("candidate_cpu", "candidate_wall", "rendered_cpu", "rendered_wall"):
                    stats = suite[key]
                    print(f"{key}: n={stats['n']} p50={stats['p50_ms']} ms p95={stats['p95_ms']} ms")
            return int(bool(suite["failures"]))
    except (InfraError, OSError, ValueError) as exc:
        print(f"grader infrastructure/item error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
