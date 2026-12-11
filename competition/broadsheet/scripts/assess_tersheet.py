#!/usr/bin/env python3
"""Locally assess saved Tersheet completions with the repo-owned Typst template."""

import argparse
import json
import re
import shutil
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from competition.broadsheet.scripts.broadsheet.syntax import GradeReject  # noqa: E402
from competition.broadsheet.scripts.broadsheet.worker import (  # noqa: E402
    InfraError,
    Worker,
    diagnostic_warnings,
)
from competition.broadsheet.scripts.tersheet.layout import measure_layout, measure_masthead, pdf_info  # noqa: E402
from competition.broadsheet.scripts.tersheet.lint import (  # noqa: E402
    lint_typst,
    render_declared_figure,
    split_response,
)

TEMPLATE = Path(__file__).with_name("tersheet") / "tersheet.typ"
MAX_COMPLETION_BYTES = 100_000


class TersheetWorker(Worker):
    tool_names = ("typst", "pdfinfo", "pdftoppm", "pdftohtml")

    def preflight(self, font_dirs):
        digest = self.stage_fonts(font_dirs, additional_families=("iosevkaslab", "newcomputermodern"))
        version = self.typst_version()
        if not re.match(r"typst 0\.15\.\d+\b", version):
            raise InfraError(f"expected Typst 0.15.x, got {version or 'no version'}")
        return {"typst": version, "external_fonts_sha256": digest}

    def options(self, work):
        return [
            "--root",
            str(work),
            "--package-path",
            str(work / ".packages"),
            "--package-cache-path",
            str(work / ".cache"),
            *self.font_args,
            "--jobs",
            "1",
            "--diagnostic-format",
            "short",
        ]

    def compile(self, work, artifacts, mode):
        log = artifacts / f"{mode}.log"
        options = self.options(work)
        if mode == "assess":
            options += ["--input", "mode=assess"]
        pdf = f"{mode}.pdf"
        try:
            cp = self.run("typst", ["compile", *options, "sheet.typ", pdf], work, candidate=True)
        except GradeReject as error:
            log.write_text(str(error) + "\n", encoding="utf-8")
            return {"status": "failed", "reason": error.code, "log": log.name}
        log.write_bytes(cp.stderr)
        result = {"status": "rendered", "log": log.name, "warnings": diagnostic_warnings(cp.stderr)}
        if cp.returncode or not (work / pdf).is_file():
            reason = "compiler_error"
            if re.search(rb"^tersheet\.typ:\d+:\d+: error:.*Tersheet overflow:", cp.stderr, re.M):
                reason = "overflow_guard"
            result.update(status="failed", reason=reason, exit_code=cp.returncode)
        return result

    def diagnostics(self, work, artifacts):
        # Evaluate in the same paged document context. This output is advisory:
        # arbitrary submitted Typst can spoof or suppress metadata.
        expr = """(
            sheet: query(<tersheet-assessment>).map(it => it.value),
            regions: query(<tersheet-region>).map(it => it.value),
        )"""
        try:
            cp = self.run(
                "typst",
                ["eval", *self.options(work), "--input", "mode=assess", "--in", "sheet.typ", expr],
                work,
                candidate=True,
            )
            (artifacts / "metadata.log").write_bytes(cp.stderr)
            if cp.returncode == 0:
                return json.loads(cp.stdout)
        except (GradeReject, ValueError, RecursionError) as error:
            (artifacts / "metadata.log").write_text(str(error) + "\n", encoding="utf-8")
        return None


def _layout_inputs(diagnostics):
    if not isinstance(diagnostics, dict):
        return None, {}
    sheets, marks = diagnostics.get("sheet"), diagnostics.get("regions")
    share = None
    if isinstance(sheets, list) and len(sheets) == 1 and isinstance(sheets[0], dict):
        value = sheets[0].get("effective_left_share_pct")
        if type(value) in (int, float) and 50 <= value <= 64:
            share = value
    regions = {}
    if isinstance(marks, list):
        for mark in marks:
            if isinstance(mark, dict) and mark.get("region") in ("left", "right", "bottom"):
                name = mark["region"]
                regions[name] = None if name in regions else mark
    return share, regions


def assess(worker, artifacts, completion, *, kos=None, strict_check=False, template=TEMPLATE, figure_fonts=None):
    if len(completion.encode("utf-8")) > MAX_COMPLETION_BYTES:
        return {"compile": {"status": "unavailable", "reason": "completion_too_large"}}
    findings = []
    if kos is None:
        kos, typst, findings = split_response(completion)
    else:
        typst = completion
    svg, plot_findings = render_declared_figure(kos, fonts=figure_fonts)
    findings.extend(plot_findings)
    if typst is not None:
        findings.extend(lint_typst(typst, svg is not None))
    report = {"policy_findings": [asdict(finding) for finding in findings]}
    if kos:
        (artifacts / "sheet.kos").write_text(kos + "\n", encoding="utf-8")
    if not typst or not typst.strip():
        report["compile"] = {"status": "unavailable", "reason": "no_typst_source"}
        return report

    with tempfile.TemporaryDirectory(dir=worker.stage, prefix="render-") as directory:
        work = Path(directory)
        shutil.copyfile(template, work / "tersheet.typ")
        (work / "sheet.typ").write_text(typst + "\n", encoding="utf-8")
        for name in ("sheet.typ", "tersheet.typ"):
            shutil.copyfile(work / name, artifacts / name)
        if svg is not None:
            (work / "figure.svg").write_text(svg, encoding="utf-8")
            shutil.copyfile(work / "figure.svg", artifacts / "figure.svg")
        if strict_check:
            report["strict_compile"] = worker.compile(work, artifacts, "strict")
            if report["strict_compile"]["status"] == "rendered":
                shutil.copyfile(work / "strict.pdf", artifacts / "strict.pdf")
                try:
                    report["strict_geometry"], _ = pdf_info(worker.run, work, "strict.pdf")
                except GradeReject as error:
                    report["strict_geometry_unavailable"] = str(error)
            # Keep the strict-run output unavailable to the assess document.
            (work / "strict.pdf").unlink(missing_ok=True)
        report["compile"] = worker.compile(work, artifacts, "assess")
        if report["compile"]["status"] != "rendered":
            return report
        (work / "assess.pdf").rename(work / "sheet.pdf")
        shutil.copyfile(work / "sheet.pdf", artifacts / "sheet.pdf")

        try:
            report["assessment_geometry"], skip = pdf_info(worker.run, work)
            count = report["assessment_geometry"]["pages"]
            report["pdf_pages"] = count
            # Query the source without granting a read of its previously generated PDF.
            (work / "sheet.pdf").unlink()
            diagnostics = worker.diagnostics(work, artifacts)
            shutil.copyfile(artifacts / "sheet.pdf", work / "sheet.pdf")
            report["template_diagnostics"] = diagnostics
            share, regions = _layout_inputs(diagnostics)
            if skip:
                report["layout_unavailable"] = skip
            elif share is None:
                report["layout_unavailable"] = "no_unique_template_share"
            else:
                report["layout"] = measure_layout(worker.run, work, artifacts, count, share, regions)
                report["masthead"] = measure_masthead(worker.run, work, share, regions)
        except GradeReject as error:
            report["layout_unavailable"] = str(error)
    return report


def _read_text(path):
    with path.open("rb") as handle:
        data = handle.read(MAX_COMPLETION_BYTES + 1)
    if len(data) > MAX_COMPLETION_BYTES:
        raise ValueError(f"input too large: {path}")
    return data.decode("utf-8")


def submissions(path):
    if path.suffix != ".jsonl":
        yield 1, path.stem, _read_text(path), None
        return
    with path.open("rb") as handle:
        for line, raw in enumerate(iter(lambda: handle.readline(1 << 20), b""), 1):
            if len(raw) == 1 << 20:
                raise ValueError(f"{path}:{line}: oversized JSONL row")
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
                if not isinstance(row, dict) or not isinstance(row.get("completion"), str):
                    raise ValueError("expected a completion string")
                # Detect isolated surrogate escapes before attempting to stage the file.
                row["completion"].encode("utf-8")
            except (ValueError, RecursionError) as error:
                raise ValueError(f"{path}:{line}: {error}") from error
            yield line, row.get("id", str(line)), row["completion"], row.get("finish_reason")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="saved Mini .jsonl, fenced output, or extracted .typ")
    parser.add_argument("--out-dir", type=Path, required=True, help="new directory for reports and artifacts")
    parser.add_argument("--id", action="append", help="select only these JSONL row IDs (repeatable)")
    parser.add_argument("--kos", type=Path, help="extracted kos sidecar for one .typ input")
    parser.add_argument("--strict-check", action="store_true", help="also attempt a default strict compilation")
    parser.add_argument("--font-dir", action="append", help="trusted local font directory (repeatable)")
    args = parser.parse_args()
    if args.kos and (len(args.inputs) != 1 or args.inputs[0].suffix != ".typ"):
        parser.error("--kos requires one extracted .typ input")
    try:
        args.out_dir.mkdir(parents=True)
        with tempfile.TemporaryDirectory(prefix="tersheet-") as stage:
            worker = TersheetWorker(Path(stage))
            toolchain = worker.preflight(args.font_dir)
            index = []
            for path in args.inputs:
                for line, item_id, completion, finish_reason in submissions(path):
                    if args.id and item_id not in args.id:
                        continue
                    slug = re.sub(r"[^A-Za-z0-9_-]", "-", str(item_id))[:80]
                    artifacts = args.out_dir / f"{len(index) + 1:03d}-{slug}"
                    artifacts.mkdir()
                    kos = (_read_text(args.kos) if args.kos else "") if path.suffix == ".typ" else None
                    report = assess(worker, artifacts, completion, kos=kos, strict_check=args.strict_check)
                    report.update(
                        input=str(path), line=line, id=item_id, finish_reason=finish_reason, toolchain=toolchain
                    )
                    report_file = artifacts / "report.json"
                    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
                    index.append(str(report_file))
        if not index:
            raise ValueError("no submissions matched")
        print(json.dumps({"reports": index}, indent=2))  # noqa: T201 -- CLI result
    except (InfraError, OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
