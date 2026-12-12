"""Render saved completions and apply the frozen Cohort-3 sheet rubric."""

import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import ImageFont

from competition.broadsheet.scripts import assess_tersheet, eval_general_retention
from competition.broadsheet.scripts.broadsheet.worker import InfraError, diagnostic_warnings
from competition.broadsheet.scripts.hf_artifacts import file_sha256
from competition.broadsheet.scripts.renderer_runtime import Cohort3Renderer

TEMPLATE = assess_tersheet.TEMPLATE.with_name("tersheet_cohort3.typ")
TEMPLATE_SHA256 = "34391b103851235c468cb7c57f1cbcb1124a9a8669f2c6e81f7e25e46f1221f3"
TYPST_VERSION = "typst 0.15.1 (9dfd3a08)"
TYPST_SHA256 = "ad8b334d2972ccff26030c65ec1364b524fd99e7d6eedf441b3dcd1203b01d87"
FONTS_SHA256 = "77bfa7e8d5f40f2648bb98aa69cffdd588b081323e6d03d6132ee61b084993ff"
MONO_SHA256 = "b5babc084554ebdd142fe099d8b7c573ff161738bca913723d3e84f5c3df1c78"


@contextmanager
def pinned_renderer(font_dir, mono_font=None, *, allow_root=False):
    if file_sha256(TEMPLATE) != TEMPLATE_SHA256:
        raise InfraError("Cohort-3 template checksum mismatch")
    with TemporaryDirectory(prefix="cohort3-", dir="/tmp" if allow_root else None) as stage:
        worker = Cohort3Renderer(Path(stage), allow_root=allow_root)
        if file_sha256(worker.bins["typst"]) != TYPST_SHA256:
            raise InfraError("Expected the pinned Typst 0.15.1 binary (9dfd3a08)")
        toolchain = worker.preflight([font_dir])
        if toolchain["typst"] != TYPST_VERSION or toolchain["external_fonts_sha256"] != FONTS_SHA256:
            raise InfraError("Typst version or Cohort-3 font pack checksum mismatch; check --font-dir")
        plex = ImageFont.truetype(worker.fonts / "IBMPlexSans-Regular.ttf", 36)
        try:
            mono = ImageFont.truetype(mono_font or "DejaVuSansMono.ttf", 36)
        except OSError as exc:
            raise InfraError("Cannot load pinned DejaVuSansMono.ttf; check --figure-mono-font") from exc
        if file_sha256(Path(mono.path)) != MONO_SHA256:
            raise InfraError("DejaVuSansMono.ttf checksum mismatch; check --figure-mono-font")
        toolchain["landlock_abi"] = worker.abi
        probe = assess_tersheet.assess(
            worker,
            worker.stage / "probe",
            '#import "tersheet.typ": *\n#show: sheet.with(title: [Probe], subtitle: [Test], right: [Sample])\n'
            "#sec[Evidence]\nSample text.\n#note[Source: Local fixture]",
            kos="",
            strict_check=True,
            template=TEMPLATE,
            figure_fonts=(plex, mono),
        )
        if not grade_one(probe, worker.stage / "probe", "stop")["clean_one_page"] or "layout" not in probe:
            raise InfraError("Cohort-3 compile or Poppler preflight failed")
        yield worker, (plex, mono), toolchain


def grade_one(report, artifacts, finish_reason):
    missing = {"pages": 0, "portrait_a4": False}
    strict = report.get("strict_geometry", missing)
    assess = report.get("assessment_geometry", missing)
    warnings = {
        phase: diagnostic_warnings(log.read_bytes())
        for phase in ("strict", "assess", "metadata")
        if (log := artifacts / f"{phase}.log").is_file()
    }
    strict_pass = strict["pages"] == 1 and strict["portrait_a4"] and warnings.get("strict") == 0
    valid_render = assess["pages"] > 0 and assess["portrait_a4"]
    compiles = (report.get("strict_compile", {}), report["compile"])
    failures = {compile_report["reason"] for compile_report in compiles if "reason" in compile_report}
    if max(strict["pages"], assess["pages"]) > 1:
        failures.add("multipage")
    if any(pdf["pages"] and not pdf["portrait_a4"] for pdf in (strict, assess)):
        failures.add("non_portrait_a4")
    if warnings.get("strict"):
        failures.add("compile_warning")
    clean_findings = {finding["code"] for finding in report.get("policy_findings", [])}
    if valid_render:
        diagnostics = report.get("template_diagnostics")
        sheets = diagnostics.get("sheet") if isinstance(diagnostics, dict) else None
        violations = None
        if isinstance(sheets, list) and len(sheets) == 1 and isinstance(sheets[0], dict):
            violations = sheets[0].get("violations")
        if isinstance(violations, list) and all(isinstance(code, str) for code in violations):
            clean_findings.update(violations)
        else:
            clean_findings.add("missing_template_diagnostics")
        if not report.get("masthead", {}).get("pass"):
            clean_findings.add("masthead")
    finish_reason = "stop" if finish_reason == "eos" else finish_reason
    if finish_reason != "stop":
        clean_findings.add(f"finish_{finish_reason}")
    if warnings.get("assess") or warnings.get("metadata"):
        clean_findings.add("assessment_warning")
    return {
        "strict_pass": strict_pass,
        "valid_render": valid_render,
        "clean_one_page": strict_pass and valid_render and assess["pages"] == 1 and not clean_findings,
        "failure_modes": sorted(failures) if not strict_pass else [],
        "policy_findings": sorted(clean_findings),
        "strict_geometry": strict,
        "assessment_geometry": assess,
        "warnings": warnings,
        "finish_reason": finish_reason,
    }


def score_sheets(path, items, out, *, renderer):
    predictions = {}
    for line, row in eval_general_retention.read_jsonl(path):
        key = row["id"]
        if key not in items or key in predictions:
            raise ValueError(f"{path}:{line}: unexpected or duplicate sheet ID {key!r}")
        if not isinstance(row.get("completion"), str) or not isinstance(row.get("finish_reason"), str):
            raise ValueError(f"{path}:{line}: expected a completion and finish_reason")
        predictions[key] = row
    if missing := items.keys() - predictions.keys():
        raise ValueError(f"{path}: missing {len(missing)} sheet prediction(s)")

    worker, fonts, toolchain = renderer
    out.mkdir(parents=True, exist_ok=False)
    grades = []
    for number, (key, item) in enumerate(items.items(), 1):
        row = predictions[key]
        artifacts = out / f"{number:03d}"
        artifacts.mkdir()
        completion = row["completion"]
        report = assess_tersheet.assess(
            worker,
            artifacts,
            completion,
            strict_check=True,
            template=TEMPLATE,
            figure_fonts=fonts,
        )
        metrics = grade_one(report, artifacts, row["finish_reason"])
        grades.append(metrics)
        receipt = {
            **report,
            "id": key,
            "band": item.get("band"),
            "finish_reason": row["finish_reason"],
            "completion_sha256": sha256(completion.encode()).hexdigest(),
            "toolchain": toolchain,
            "template_sha256": TEMPLATE_SHA256,
            "metrics": metrics,
        }
        (artifacts / "report.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return {
        "total": len(grades),
        "strict": sum(grade["strict_pass"] for grade in grades),
        "clean": sum(grade["clean_one_page"] for grade in grades),
        "valid": sum(grade["valid_render"] for grade in grades),
        "reports": out.name,
        "template_sha256": TEMPLATE_SHA256,
        "toolchain": toolchain,
    }
