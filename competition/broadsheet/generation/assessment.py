"""Assess a draft with the historical template or repeat the Cohort-3 render check."""

import argparse
import io
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from competition.broadsheet.scripts import assess_tersheet
from competition.broadsheet.scripts import score_cohort3_sheets as rubric
from competition.broadsheet.scripts.stage_tersheet_pilot import file_sha, require, text_sha
from competition.broadsheet.scripts.tersheet.lint import _fences, split_response

AUTHOR_TEMPLATE_SHA = "5b286120679e49f03ba6a6431a86c180d7358b00211301c1e31af2e00691e601"


def measure(worker, pdf, share):
    """Measure page-one occupied bands at 4 px/mm, excluding 12 mm margins and a 6 mm gutter."""
    with TemporaryDirectory(dir=worker.stage) as tmp:
        work = Path(tmp)
        shutil.copyfile(pdf, work / "sheet.pdf")
        args = ["-f", "1", "-l", "1", "-singlefile", "-r", "101.6", "-gray", "sheet.pdf"]
        raster = worker.run("pdftoppm", args, work)
        raster.check_returncode()
    ink = np.asarray(Image.open(io.BytesIO(raster.stdout))) < 224
    require(ink.shape[0] > ink.shape[1] and 50 <= share <= 64, "Expected portrait sheet with a known column split")
    content = ink[48:-48, 48:-48]
    split = round((content.shape[1] - 24) * share / 100)
    columns = [content[:, :split], content[:, split + 24 :]]
    percentages = []
    for column in columns:
        bands = (column[start : start + 24] for start in range(0, len(column), 24))
        occupied = sum(len(band) for band in bands if band.any(axis=0).sum() >= 4)
        percentages.append(100 * occupied / len(column))
    total = np.average(percentages, weights=[col.shape[1] for col in columns])
    return {
        "left_pct": round(percentages[0], 1),
        "right_pct": round(percentages[1], 1),
        "combined_pct": round(float(total), 1),
    }


def _failures(report, folder, kos, typst):
    failures = [
        f"{f['code']}{' line ' + str(f['line']) if f.get('line') else ''}: {f['detail']}"
        for f in report.get("policy_findings", [])
    ]
    for field in ("strict_compile", "compile"):
        result = report.get(field) or {}
        if result.get("status") != "rendered":
            failures.append(f"{field}: {result.get('reason', 'unavailable')}")
        if result.get("warnings"):
            failures.append(f"{field}: {result['warnings']} warning(s)")
        if log := result.get("log"):
            for line in (folder / log).read_text(errors="replace").splitlines():
                if re.search(r"(?:error|warning):", line) or (result.get("status") == "failed" and line.strip()):
                    failures.append(line)
    for label, field in (("Strict PDF", "strict_geometry"), ("Assessment PDF", "assessment_geometry")):
        geometry = report.get(field)
        if geometry and (geometry["pages"] != 1 or not geometry["portrait_a4"]):
            shape = "portrait A4" if geometry["portrait_a4"] else "not portrait A4"
            failures.append(f"{label}: {geometry['pages']} page(s), {shape}")
    if report.get("pdf_pages"):
        diagnostics = (report.get("template_diagnostics") or {}).get("sheet") or []
        if len(diagnostics) != 1:
            failures.append("Expected exactly one template diagnostics block")
        else:
            failures.extend(diagnostics[0].get("violations") or [])
        masthead = report.get("masthead") or {}
        if not masthead.get("pass"):
            failures.append(f"Title/subtitle must print on one line each: {json.dumps(masthead, ensure_ascii=False)}")
    if not kos.strip():
        failures.append("Missing kospec notes")
    if not re.search(r"#note\s*\[", typst or ""):
        failures.append("Missing #note[...] attribution")
    return list(dict.fromkeys(failures))


def assess(renderer, folder, text, *, cohort3=False):
    worker, fonts, _ = renderer
    template = rubric.TEMPLATE if cohort3 else assess_tersheet.TEMPLATE
    require(file_sha(template) == (rubric.TEMPLATE_SHA256 if cohort3 else AUTHOR_TEMPLATE_SHA), "Template drift")
    folder.mkdir(parents=True, exist_ok=False)
    report = assess_tersheet.assess(worker, folder, text, strict_check=True, template=template, figure_fonts=fonts)
    metrics = rubric.grade_one(report, folder, "stop")
    kos, typst, _ = split_response(text)
    failures = _failures(report, folder, kos, typst)
    strict = metrics["clean_one_page"] and not failures
    pdf = folder / ("strict.pdf" if strict else "sheet.pdf")
    layout = report.get("layout") or {}
    fill = None
    if metrics["valid_render"] and layout.get("left_share_pct") is not None:
        fill = measure(worker, pdf, layout["left_share_pct"])
    plots = [body for kind, body, _, _ in _fences(kos) if kind == "plot"]
    figure = (folder / "figure.svg").is_file()
    grade = {
        **metrics,
        "completion_sha256": text_sha(text),
        "strict_failures": failures,
        "strict_pass": metrics["strict_pass"] if cohort3 else strict,
        "fill": fill,
        "fill_error": None,
        "plot_declared": bool(plots),
        "plot_kind": json.loads(plots[0])["kind"] if figure and len(plots) == 1 else None,
        **{k: layout.get(k) for k in ("body_imbalance", "left_body_mm", "right_body_mm")},
    }
    if (folder / "strict.pdf").is_file():
        grade["strict_pdf_sha256"] = file_sha(folder / "strict.pdf")
    (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False) + "\n")
    (folder / "grade.json").write_text(json.dumps(grade, ensure_ascii=False) + "\n")
    return grade


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("completion", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--font-dir", required=True, type=Path)
    parser.add_argument("--figure-mono-font", required=True, type=Path)
    parser.add_argument("--cohort3", action="store_true")
    parser.add_argument("--allow-root", action="store_true")
    args = parser.parse_args()
    with rubric.pinned_renderer(args.font_dir, args.figure_mono_font, allow_root=args.allow_root) as renderer:
        assess(renderer, args.out, args.completion.read_bytes().decode(), cohort3=args.cohort3)


if __name__ == "__main__":
    main()
