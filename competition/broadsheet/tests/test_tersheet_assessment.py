import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from assess_tersheet import TersheetWorker, assess, submissions  # noqa: E402
from tersheet.lint import lint_typst, render_declared_figure, split_response  # noqa: E402


def sheet(*, options="", right="A concise comparison.", body="#sec[Evidence]\nAn observation and its explanation."):
    return (
        '#import "tersheet.typ": *\n'
        f'#show: sheet.with(title: [A test sheet], subtitle: [The thesis], right: [{right}], {options})\n'
        f'{body}\n'
        '#note[Source: Local fixture]\n'
    )


@pytest.fixture(scope="module")
def worker(tmp_path_factory):
    if any(not shutil.which(name) for name in TersheetWorker.tool_names):
        pytest.skip("requires Typst and Poppler")
    worker = TersheetWorker(tmp_path_factory.mktemp("tersheet-worker"))
    worker.preflight(None)
    return worker


def run(worker, tmp_path, source, kos=""):
    return assess(worker, tmp_path, source, kos=kos, strict_check=True)


def test_fitting_sheet_preserves_strict_typography(worker, tmp_path):
    report = run(worker, tmp_path, sheet(options="meta: [FREIGHT | INTERMODAL],"))
    assert report["policy_findings"] == []
    assert report["strict_compile"]["status"] == report["compile"]["status"] == "rendered"
    assert report["pdf_pages"] == 1
    assert report["masthead"] == {"title": {"lines": 1, "pass": True},
                                  "subtitle": {"lines": 1, "pass": True}, "pass": True}
    assert report["layout"]["spill_page_equivalents"] == 0
    diag, = report["template_diagnostics"]["sheet"]
    assert diag["effective_left_share_pct"] == diag["requested_left_share_pct"] == 57
    assert 0 < diag["meta_width_pt"] <= diag["meta_slot_width_pt"]
    assert diag["violations"] == []
    raster = ["pdftoppm", "-singlefile", "-r", "101.6", "-gray"]
    assert (subprocess.check_output([*raster, tmp_path / "strict.pdf"]) ==
            subprocess.check_output([*raster, tmp_path / "sheet.pdf"]))


@pytest.mark.parametrize("role", ["title", "subtitle"])
def test_masthead_wrap_is_a_separate_evaluation_failure(worker, tmp_path, role):
    source = sheet().replace(f"{role}: [", f"{role}: [Several more words that wrap onto another line. ")
    report = run(worker, tmp_path, source)
    assert report["strict_compile"]["status"] == "rendered"
    assert report["masthead"][role]["lines"] > 1
    assert not report["masthead"]["pass"]


@pytest.mark.parametrize(("meta", "code", "strict_message"), [
    ("123", "meta_plain_text", "plain text only"),
    ("(foo: [text])", "meta_plain_text", "plain text only"),
    ("(1, 2)", "meta_plain_text", "plain text only"),
    ("text", "meta_plain_text", "plain text only"),
    ("[DOMAIN | *EMPHASIS*]", "meta_plain_text", "plain text only"),
    ('"DOMAIN | SCOPE | EXTRA"', "meta_slots", "two plain-text slots"),
    ('"DOMAIN | 2003"', "meta_year_span", "multi-year span"),
    ('"DOMAIN | 2024–2022"', "meta_year_span", "multi-year span"),
    ('"DOMAIN | 14 August"', "meta_event_date", "event dates"),
    ('"DOMAIN | " + "overwide" * 30', "meta_width", "Shorten meta"),
])
def test_meta_fallback(worker, tmp_path, meta, code, strict_message):
    report = run(worker, tmp_path, sheet(options=f"meta: {meta},"))
    assert report["strict_compile"]["status"] == "failed"
    assert strict_message in (tmp_path / "strict.log").read_text()
    assert report["compile"]["status"] == "rendered"
    diag, = report["template_diagnostics"]["sheet"]
    assert code in diag["violations"]
    if code == "meta_plain_text":
        assert diag["meta_width_pt"] is None
    if code == "meta_width":
        assert diag["meta_width_pt"] > diag["meta_slot_width_pt"]


@pytest.mark.parametrize(("share", "requested", "effective", "code"), [
    ("45%", 45, 50, "left_share_range"),
    ("88%", 88, 64, "left_share_range"),
    ('"62%"', None, 57, "left_share_type"),
    ("(x: 62%)", None, 57, "left_share_type"),
    ("float.inf * 1%", None, 64, "left_share_range"),
])
def test_share_clamp_and_default(worker, tmp_path, share, requested, effective, code):
    report = run(worker, tmp_path, sheet(options=f"left-share: {share},"))
    assert report["strict_compile"]["status"] == "failed"
    assert "left-share must be" in (tmp_path / "strict.log").read_text()
    assert report["compile"]["status"] == "rendered"
    diag, = report["template_diagnostics"]["sheet"]
    assert diag["requested_left_share_pct"] == requested
    assert diag["effective_left_share_pct"] == report["layout"]["left_share_pct"] == effective
    assert diag["violations"] == [code]


def test_hard_api_and_typst_errors_do_not_render(worker, tmp_path):
    for name, source, message in (
        ("api", sheet().replace("title: [A test sheet],", ""), "Supply title, subtitle and right column"),
        ("syntax", sheet() + "\n#let broken =\n", "expected expression"),
        ("outside_root", sheet() + '\n#read("../probe/secret.txt")\n', "would escape the project root"),
    ):
        dest = tmp_path / name
        dest.mkdir()
        (worker.stage / "probe" / "secret.txt").write_text("MUST NOT BE RENDERED")
        report = run(worker, dest, source)
        assert report["compile"]["reason"] == report["strict_compile"]["reason"] == "compiler_error"
        assert "pdf_pages" not in report
        assert message in (dest / "assess.log").read_text()


def test_overflow_body_and_actual_pdf_pages(worker, tmp_path):
    source = sheet(right="", options="meta: [TOPIC | SCOPE],",
                   body="\n".join(f"- Left rail observation number {n} has some detail." for n in range(60)))
    report = run(worker, tmp_path, source)
    assert report["strict_compile"]["reason"] == "overflow_guard"
    assert report["pdf_pages"] == 2
    assert report["layout"]["pages"][0]["right_occupied_mm"] > 0  # Meta ink
    assert report["layout"]["right_body_mm"] == 0
    assert report["layout"]["body_imbalance"] == 1
    assert 0 < report["layout"]["spill_page_equivalents"] < 1
    assert not (tmp_path / "strict.pdf").exists()


PLOT = """* A sequence
```plot
{"kind":"timeline","events":[{"at":"2003","label":"First event"},{"at":"2004","label":"Second event"}]}
```
"""


def test_figures_and_spanning_bottom(worker, tmp_path):
    none, plot = tmp_path / "no-plot", tmp_path / "plot"
    none.mkdir()
    plot.mkdir()
    baseline = run(worker, none, sheet(right=""))
    summary = "A spanning summary across both columns. " * 9
    source = sheet(right='#fig("figure.svg", caption: [Read across the two events.])',
                   options=f"bottom: [{summary}],")
    output = f"````kos\n{PLOT}````\n```typst\n{source}```\n"
    report = assess(worker, plot, output, strict_check=True)
    assert report["policy_findings"] == []
    assert report["pdf_pages"] == 1
    assert (plot / "figure.svg").is_file()
    assert report["layout"]["right_body_mm"] >= baseline["layout"]["right_body_mm"] + 10
    assert report["layout"]["right_body_mm"] < report["layout"]["pages"][0]["right_occupied_mm"]
    assert report["strict_compile"]["status"] == "rendered"


def test_lint_only_targets_code_and_declared_plot():
    clean = "/* prelude /* nested */ */\n" + sheet(body=r'''
Set text(size: 2pt); display show rules in prose.
Escaped \#set page(paper: "us-letter").
`#set page(paper: "us-letter")` and `#image("foreign.svg")`.
```typst
#import "foreign.typ": *
#set text(size: 2pt)
```
// #show: [fake]
#("image.decode(<svg>) and set page(...)")
#text("#set text(size: 5pt)")
#context [Plain] prose set text(size: 4pt).
$"image() set" + h(t) + v(t) + image("a symbol")$
''')
    assert lint_typst(clean, False) == []
    findings = lint_typst(sheet(body='''
#set text(size: 7pt)
#show heading: it => it
#v(-4pt)
#{pad(2pt)[Text]; image.decode(bytes("<svg/>"))}
#let in-js = read("/outside")
#include "@preview/outside:1.0.0"
#fig("../undeclared.svg")
$std.image("foreign.svg")$
'''), False)
    assert [item.code for item in findings] == [
        "style_override", "style_override", "style_override", "style_override",
        "external_asset", "external_asset", "external_asset", "plot_reference", "external_asset",
    ]
    assert {item.code for item in lint_typst("a prelude\n" + sheet(), False)} == {"template_import"}
    assert {item.code for item in lint_typst("#set page(paper: \"a4\")", False)} == {
        "template_import", "sheet_show", "style_override",
    }


def test_envelope_and_plot_json_failures_are_policy_findings():
    kos, typst, findings = split_response("prose\n````kos\n" + PLOT + "````\n```typst\nhello\n```")
    assert typst == "hello"
    assert findings[0].code == "envelope"
    assert render_declared_figure(kos)[0].startswith("<svg")
    for replacement, wanted in (
        ('"kind":"bar","kind":"timeline"', "plot_json"),
        ('"kind":"timeline","x":NaN', "plot_json"),
        ('"kind":"wrong"', "plot_schema"),
    ):
        svg, errors = render_declared_figure(kos.replace('"kind":"timeline"', replacement))
        assert svg is None
        assert errors[0].code == wanted
    assert render_declared_figure(PLOT + PLOT)[1][0].code == "plot_count"
    assert lint_typst(sheet(body='#fig("figure.svg")'), False)[0].code == "plot_reference"


def test_policy_finding_does_not_become_a_compile_failure(worker, tmp_path):
    report = run(worker, tmp_path, sheet(body="#set text(size: 9pt)\nStill renders."))
    assert [finding["code"] for finding in report["policy_findings"]] == ["style_override"]
    assert report["compile"]["status"] == "rendered"
    assert report["pdf_pages"] == 1


def test_cli_reports_spill_only_for_selected_row(tmp_path):
    if any(not shutil.which(name) for name in TersheetWorker.tool_names):
        pytest.skip("requires Typst and Poppler")
    target = "overflow"
    path = tmp_path / "completions.jsonl"
    body = "\n".join(f"- Left rail observation number {n} has some detail." for n in range(60))
    with path.open("w") as handle:
        for key, source in [("fits", sheet()), (target, sheet(body=body, right=""))]:
            output = f"```kos\n* Observations\n```\n```typst\n{source}```"
            handle.write(json.dumps({"id": key, "completion": output, "finish_reason": "eos"}) + "\n")
    assert any(item == target for _, item, _, _ in submissions(path))
    dest = tmp_path / "results"
    output = subprocess.check_output(
        [sys.executable, SCRIPTS / "assess_tersheet.py", "--strict-check", "--id", target,
         "--out-dir", dest, path], text=True,
    )
    report_path, = json.loads(output)["reports"]
    report = json.loads(Path(report_path).read_text())
    assert (report["id"], report["line"], report["finish_reason"]) == (target, 2, "eos")
    assert report["policy_findings"] == []
    assert report["strict_compile"]["reason"] == "overflow_guard"
    assert report["compile"]["status"] == "rendered"
    assert report["pdf_pages"] == 2
    assert report["layout"]["body_imbalance"] > .95
    assert 0 < report["layout"]["spill_page_equivalents"] < 1
