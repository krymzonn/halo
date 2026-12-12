import json
import shutil
from contextlib import nullcontext
from unittest.mock import Mock

import huggingface_hub
import pytest

from competition.broadsheet import loop_adapter
from competition.broadsheet.scripts import eval_cohort3_suite as suite
from competition.broadsheet.scripts import eval_prompts, run_cohort3_train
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


@pytest.fixture
def renderer(tmp_path, monkeypatch):
    if any(not shutil.which(name) for name in TersheetWorker.tool_names):
        pytest.skip("requires Typst and Poppler")
    stage = tmp_path / "worker"
    stage.mkdir()
    worker = TersheetWorker(stage)
    toolchain = worker.preflight(None)
    fonts = worker.run("typst", ["fonts", *worker.font_args], stage / "probe")
    if b"Iosevka Slab" not in fonts.stdout.splitlines():
        pytest.skip("requires Iosevka Slab from the Cohort-3 font pack")
    monkeypatch.setattr(suite, "pinned_renderer", Mock(return_value=nullcontext((worker, None, toolchain))))


@pytest.mark.usefixtures("renderer")
def test_saved_driver_uses_frozen_template_and_normalizes_eos(tmp_path, monkeypatch):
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
    monkeypatch.setattr(suite, "SHEETS_SHA", suite.file_sha256(sheet_path))
    monkeypatch.setattr(suite, "RETENTION_SHA", suite.file_sha256(retention))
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


@pytest.mark.usefixtures("renderer")
@pytest.mark.parametrize("arm", ["stock", "adapter"])
def test_fresh_eval_only_grades_generated_sheet(arm, tmp_path, monkeypatch, capsys):
    sheet = tmp_path / "judge.jsonl"
    sheet.write_text('{"id":"new","title":"Fresh","source":"New excerpt."}\n')
    revision = "a" * 40
    data = tmp_path / revision
    data.mkdir()
    retention = data / suite.RETENTION_FILE
    graders = {
        "gk": {"answer": "B"},
        "math": {"answer": "8"},
        "tool": {"answer": "UNAVAILABLE"},
        "if": {"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
    }
    retention.write_bytes(
        suite.jsonl_bytes(
            {"id": k, "messages": [{"role": "user", "content": k}], "skill": k, "grader": v}
            for k, v in graders.items()
        )
    )
    monkeypatch.setattr(suite, "RETENTION_SHA", suite.file_sha256(retention))
    download = Mock(return_value=str(data))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr(suite.full, "offline_base", Mock(return_value=nullcontext()))
    tokenizer = Mock(unk_token_id=0)
    tokenizer.convert_tokens_to_ids.return_value = 99
    tokenizer.apply_chat_template.return_value = "prompt"
    tokenizer.encode.return_value = [1]
    base, view = Mock(), Mock()
    monkeypatch.setattr(loop_adapter, "load_pristine_base", Mock(return_value=(base, tokenizer)))
    spec = loop_adapter.LoopAdapterSpec(tmp_path, suite.MODEL, suite.REVISION, False, None)
    monkeypatch.setattr(loop_adapter, "read_loop_adapter", Mock(return_value=spec))
    monkeypatch.setattr(loop_adapter, "load_adapter_view", Mock(return_value=view))
    monkeypatch.setattr(eval_prompts, "decoding_options", lambda *a, **kw: {})

    def decode(model, tokenizer, batch, **kwargs):
        assert model is (base if arm == "stock" else view).eval.return_value
        return 0, [(SHEET if item.item_id == "new" else "B", [1], 99) for item in batch]

    monkeypatch.setattr(eval_prompts, "generate_batch", decode)
    out = tmp_path / "out"
    args = [
        "--eval-only",
        "--seed",
        "73",
        "--device",
        "cuda",
        "--tersheet-batch-size",
        "8",
        "--retention-batch-size",
        "32",
        "--no-telemetry",
        "--fresh-tersheet",
        str(sheet),
        "--data-repo",
        "org/data",
        "--data-revision",
        revision,
        "--font-dir",
        str(tmp_path),
        "--out-dir",
        str(out),
        "--allow-root",
    ]
    if arm == "adapter":
        args.extend(["--skip-stock", "--adapter", str(tmp_path)])
    run_cohort3_train.main(args)
    suite.pinned_renderer.assert_called_once_with(tmp_path, None, allow_root=True)
    assert download.call_args.kwargs["token"] is False
    assert download.call_args.kwargs["allow_patterns"] == [suite.RETENTION_FILE]
    digest = suite.file_sha256(sheet)
    assert digest in capsys.readouterr().err
    report = json.loads((out / "summary.json").read_bytes())
    assert report["fresh_tersheet"] and report["sha256"]["tersheet"] == digest
    assert list(report["runs"]) == [f"{arm}/seed-73"]
    grade = report["runs"][f"{arm}/seed-73"]["tersheet"]["grade"]
    assert grade["strict"] == grade["clean"] == grade["total"] == 1
    assert grade["template_sha256"] == TEMPLATE_SHA256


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
