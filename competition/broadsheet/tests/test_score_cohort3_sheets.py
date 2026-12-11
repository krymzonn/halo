import json
import shutil
from contextlib import nullcontext

import pytest

from competition.broadsheet import loop_adapter
from competition.broadsheet.scripts import eval_cohort3_suite as suite
from competition.broadsheet.scripts.assess_tersheet import TersheetWorker
from competition.broadsheet.scripts.score_cohort3_sheets import TEMPLATE_SHA256, grade_one

SHEET = """```kos
* An observation and its explanation
```
```typst
#import "tersheet.typ": *
#show: sheet.with(title: [A test sheet], subtitle: [The thesis], right: [A concise comparison.])
#sec[Evidence]
An observation and its explanation.
#note[Source: Local fixture]
```
"""


def test_saved_driver_uses_frozen_template_and_normalizes_eos(tmp_path, monkeypatch):
    if any(not shutil.which(name) for name in TersheetWorker.tool_names):
        pytest.skip("requires Typst and Poppler")
    stage = tmp_path / "worker"
    stage.mkdir()
    worker = TersheetWorker(stage)
    toolchain = worker.preflight(None)
    fonts = worker.run("typst", ["fonts", *worker.font_args], stage / "probe")
    if b"Iosevka Slab" not in fonts.stdout.splitlines():
        pytest.skip("requires Iosevka Slab from the Cohort-3 font pack")
    monkeypatch.setattr(suite, "pinned_renderer", lambda *args: nullcontext((worker, None, toolchain)))
    monkeypatch.setattr(loop_adapter, "load_pristine_base", pytest.fail)
    saved = tmp_path / "saved"
    saved.mkdir()
    sheet_path = tmp_path / "sheets.jsonl"
    scores = tmp_path / "scores"
    sheet_path.write_bytes(suite.jsonl_bytes([{"id": key, "title": "A", "source": "B"} for key in ("a", "b")]))
    (saved / "tersheet.jsonl").write_bytes(
        suite.jsonl_bytes(
            [
                {"id": key, "completion": SHEET, "finish_reason": reason}
                for key, reason in (("a", "eos"), ("b", "length"))
            ]
        )
    )
    messages = [{"role": "user", "content": "Example prompt"}]
    retention = tmp_path / "retention.jsonl"
    items = [
        ("gk", {"answer": "B"}, "B"),
        ("math", {"answer": "8"}, "8"),
        ("if", {"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}, "Yes"),
        ("tool", {"answer": "UNAVAILABLE"}, "UNAVAILABLE"),
    ]
    retention.write_bytes(
        suite.jsonl_bytes(
            [{"id": skill, "skill": skill, "grader": grader, "messages": messages} for skill, grader, _ in items]
        )
    )
    (saved / "std_retention_200.jsonl").write_bytes(
        suite.jsonl_bytes([{"id": skill, "response": response} for skill, _, response in items])
    )
    before = {p.name: p.read_bytes() for p in saved.iterdir()}
    suite.main(
        [
            "--score-dir",
            str(saved),
            "--tersheet",
            str(sheet_path),
            "--retention",
            str(retention),
            "--font-dir",
            str(tmp_path),
            "--out-dir",
            str(scores),
        ]
    )
    assert {p.name: p.read_bytes() for p in saved.iterdir()} == before
    report = json.loads((scores / "summary.json").read_bytes())
    assert report["std_retention_200"]["overall"]["passed"] == 4
    assert {k: report["tersheet"][k] for k in ("total", "strict", "valid", "clean")} == {
        "total": 2,
        "strict": 2,
        "valid": 2,
        "clean": 1,
    }
    clean, truncated = [json.loads((scores / "assessment" / n / "report.json").read_bytes()) for n in ("001", "002")]
    assert clean["template_sha256"] == TEMPLATE_SHA256
    assert clean["finish_reason"] == "eos" and clean["metrics"]["finish_reason"] == "stop"
    assert clean["metrics"]["policy_findings"] == []
    assert truncated["metrics"]["policy_findings"] == ["finish_length"]


@pytest.mark.parametrize(
    ("phase", "strict_pages", "assess_pages", "portrait", "expected"),
    [
        (None, 1, 1, True, (True, True, True)),
        ("strict", 1, 1, True, (False, True, False)),
        ("assess", 1, 1, True, (True, True, False)),
        ("metadata", 1, 1, True, (True, True, False)),
        (None, 2, 2, True, (False, True, False)),
        (None, 1, 2, True, (True, True, False)),
        (None, 1, 1, False, (False, False, False)),
    ],
)
def test_geometry_and_warning_rules(tmp_path, phase, strict_pages, assess_pages, portrait, expected):
    for name in ("strict", "assess", "metadata"):
        (tmp_path / f"{name}.log").write_text("sheet.typ:1:1: warning: example\n" if name == phase else "")
    report = {
        "strict_geometry": {"pages": strict_pages, "portrait_a4": portrait},
        "assessment_geometry": {"pages": assess_pages, "portrait_a4": portrait},
        "compile": {"status": "rendered"},
        "masthead": {"pass": True},
        "template_diagnostics": {"sheet": [{"violations": []}]},
    }
    grade = grade_one(report, tmp_path, "stop")
    assert tuple(grade[k] for k in ("strict_pass", "valid_render", "clean_one_page")) == expected
    assert ("assessment_warning" in grade["policy_findings"]) == (phase in ("assess", "metadata"))


@pytest.mark.parametrize(
    "diagnostics, findings",
    [
        ({"sheet": [{"violations": ["meta_year_span"]}]}, {"meta_year_span"}),
        ({"sheet": [{"violations": [{}]}]}, {"missing_template_diagnostics"}),
        (None, {"missing_template_diagnostics"}),
    ],
)
def test_clean_combines_policy_masthead_template_and_finish_findings(tmp_path, diagnostics, findings):
    (tmp_path / "strict.log").write_text("")
    geometry = {"pages": 1, "portrait_a4": True}
    grade = grade_one(
        {
            "strict_geometry": geometry,
            "assessment_geometry": geometry,
            "compile": {"status": "rendered"},
            "policy_findings": [{"code": "envelope"}],
            "template_diagnostics": diagnostics,
        },
        tmp_path,
        "length",
    )
    assert grade["strict_pass"] and grade["valid_render"] and not grade["clean_one_page"]
    assert set(grade["policy_findings"]) == findings | {"masthead", "envelope", "finish_length"}
