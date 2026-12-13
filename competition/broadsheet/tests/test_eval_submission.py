"""CPU tests for the judge-facing submission command."""

import json
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from competition.broadsheet.scripts import eval_prompts, eval_submission
from competition.broadsheet.scripts.dataset_pipeline.common import read_jsonl, write_jsonl
from competition.broadsheet.scripts.hf_generation import _batch_seed


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return json.dumps(messages)

    def __call__(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(input_ids=list(text.encode()))


@pytest.fixture
def inputs(tmp_path):
    split = tmp_path / "heldout.jsonl"
    write_jsonl(split, [{"id": "long", "source": "longer source"}, {"id": "short", "source": "short"}])
    return ["--split", str(split), "--out-dir", str(tmp_path / "out")]


def test_cli_defaults_and_named_arms(inputs):
    with pytest.raises(SystemExit, match="2"):
        eval_submission.parse_args([*inputs, "--adapter", "base"])
    inputs.append("--skip-retention")
    args = eval_submission.parse_args([*inputs, "--adapter", "base"])
    assert args.arms == {"base": "base"}
    assert args.seeds == [17]
    assert (args.temperature, args.top_p) == (0.0, 0.95)
    assert (args.dev_batch_size, args.ret_batch_size) == (12, 25)
    assert (args.max_new_tokens, args.max_new_tokens_ret, args.workers) == (3072, 256, 8)
    args = eval_submission.parse_args(
        [*inputs, "--arm", "base=base", "--arm", "tuned=org/repo@v1", "--seeds", "17", "47", "83"]
    )
    assert list(args.arms.items()) == [("base", "base"), ("tuned", "org/repo@v1")]
    assert args.seeds == [17, 47, 83]


@pytest.mark.parametrize(
    "flags",
    [
        ["--adapter", "base", "--arm", "tuned=org/repo"],
        ["--arm", "../base=base"],
        ["--arm", "report.json=base"],
        ["--arm", "base=org/repo"],
        ["--arm", "again=base", "--arm", "again=base"],
        ["--adapter", "base", "--seeds", "17", "17"],
        ["--adapter", "base", "--temperature", "nan"],
        ["--adapter", "base", "--top-p", "0"],
        ["--adapter", "base", "--dev-batch-size", "0"],
        ["--adapter", "base", "--limit-ret", "1"],
        ["--adapter", "base", "--dataset-split", "heldout"],
    ],
)
def test_cli_rejects_invalid_combinations(inputs, flags):
    with pytest.raises(SystemExit, match="2"):
        eval_submission.parse_args([*inputs, "--skip-retention", *flags])


@pytest.mark.parametrize("concurrent_report", [False, True])
def test_failed_publication_preserves_output(inputs, monkeypatch, concurrent_report):
    args = eval_submission.parse_args([*inputs, "--adapter", "base", "--skip-retention"])
    args.out_dir.mkdir()

    rng = ["caller"]

    @contextmanager
    def fork_rng():
        previous = rng[:]
        try:
            yield
        finally:
            rng[:] = previous

    def evaluate(*params):
        rng[:] = ["seeded by evaluator"]
        (params[-1] / "predictions.jsonl").write_text("partial")
        if concurrent_report:
            (args.out_dir / "report.json").write_text("other run")
            return {}
        raise ValueError("inference interrupted")

    monkeypatch.setattr(eval_submission, "_evaluate", evaluate)
    with pytest.raises(OSError if concurrent_report else ValueError):
        eval_submission._run(args, SimpleNamespace(random=SimpleNamespace(fork_rng=fork_rng)), None, [], {}, [])
    assert rng == ["caller"]
    assert not (args.out_dir / "predictions.jsonl").exists()
    if concurrent_report:
        assert (args.out_dir / "report.json").read_text() == "other run"
    else:
        assert not list(args.out_dir.iterdir())
    assert not list(args.out_dir.parent.glob(".broadsheet-eval-*"))


def test_adapter_resolution(tmp_path, monkeypatch):
    local = tmp_path / "adapter"
    local.mkdir()
    download = Mock(return_value=str(local))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    with pytest.raises(ValueError, match="existing directory"):
        eval_submission.parse_adapter_spec(str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="revision"):
        eval_submission.parse_adapter_spec("org/repo@")
    for value, result in (("base", None), (str(local), local)):
        assert eval_submission.resolve_adapter(eval_submission.parse_adapter_spec(value)) == result
    download.assert_not_called()
    ref = eval_submission.parse_adapter_spec("org/repo@refs/pr/42")
    assert ref == eval_submission.HubRef("org/repo", "refs/pr/42")
    assert eval_submission.resolve_adapter(ref) == local
    download.assert_called_once_with("org/repo", revision="refs/pr/42", token=False)


def test_public_dataset_split_resolution(tmp_path, monkeypatch):
    local = tmp_path / "heldout.jsonl"
    download = Mock(return_value=str(local))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    flags = ["--adapter", "base", "--skip-retention", "--out-dir", str(tmp_path / "out")]
    repo = eval_submission.PUBLIC_DATASET
    args = eval_submission.parse_args([*flags, "--dataset-repo", repo, "--dataset-split", "heldout"])
    assert eval_submission.resolve_split(args) == local
    download.assert_called_once_with(
        repo, "heldout.jsonl", repo_type="dataset", revision=eval_submission.DATA_REVISION, token=False
    )
    args = eval_submission.parse_args([*flags, "--split", "hf://datasets/org/data@v1/eval/fresh.jsonl"])
    assert eval_submission.resolve_split(args) == local
    assert download.call_args == call("org/data", "eval/fresh.jsonl", repo_type="dataset", revision="v1", token=False)


@pytest.mark.parametrize("args", ['{"x":NaN}', '{"x":1,"x":2}'])
def test_invalid_string_tool_arguments_identify_the_row(args):
    row = {"id": "example", "messages": [{"role": "assistant", "tool_calls": [{"function": {"arguments": args}}]}]}
    with pytest.raises(ValueError, match="Cannot render retention prompt 'example'"):
        eval_prompts.prepare_prompts(Tokenizer(), [row], dev=False)


def test_end_message_stops_generation_without_a_model_eos():
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=None))
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: 7, pad_token_id=0)
    assert eval_prompts.decoding_options(model, tokenizer)["eos_token_id"] == [7]


def test_resident_arms_reuse_one_hub_revision_and_bucket_by_their_own_tokenizer(inputs, tmp_path, monkeypatch):
    args = eval_submission.parse_args(
        [*inputs, "--skip-retention", "--arm", "base=base", "--arm", "a=org/repo", "--arm", "b=org/repo"]
    )
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))

    class AdapterTokenizer(Tokenizer):
        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=[1] if "longer source" in text else [1, 2])

    monkeypatch.setattr(
        eval_submission,
        "load_policy_inputs",
        lambda path, *a, **kw: (SimpleNamespace(text_only=False), AdapterTokenizer()) if path else (None, Tokenizer()),
    )
    _, _, _, plans = eval_submission._inputs(args)
    download.assert_called_once_with("org/repo", revision=None, token=False)
    assert [[p.item_id for p in arm.dev] for arm in plans] == [["short", "long"], ["long", "short"], ["long", "short"]]


@pytest.mark.parametrize("arms", [("base=base", "t=org/repo"), ("t=org/repo", "base=base")])
def test_resident_base_keeps_its_standalone_architecture(inputs, monkeypatch, arms):
    args = eval_submission.parse_args([*inputs, "--skip-retention", "--arm", arms[0], "--arm", arms[1]])
    monkeypatch.setattr(eval_submission, "resolve_adapter", lambda ref: ref)
    monkeypatch.setattr(
        eval_submission,
        "load_policy_inputs",
        lambda path, *args, **kwargs: (SimpleNamespace(text_only=True) if path else None, Tokenizer()),
    )
    with pytest.raises(ValueError, match="composite versus text-only"):
        eval_submission._inputs(args)


@pytest.mark.parametrize(
    "error", ["missing tool: typst", "missing tool: pdftotext", "missing required Typst fonts: IBM Plex Mono"]
)
def test_grader_error_reaches_cli(inputs, tmp_path, monkeypatch, error, capsys):
    monkeypatch.setattr(eval_submission, "load_policy_inputs", lambda *a, **kw: (None, Tokenizer()))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(random=SimpleNamespace(fork_rng=nullcontext)))
    monkeypatch.setattr(
        eval_submission.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=2, stderr=error)
    )
    assert eval_submission.main([*inputs, "--adapter", "base", "--skip-retention"]) == 2
    assert error in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("seeds", [[1], [1, 1], [1, 2, 3]])
def test_unmatched_seeds_cannot_produce_a_paired_delta(seeds):
    def runs(seeds):
        return [{"seed": seed, "metrics": {"mean_d": 0.0}} for seed in seeds]

    with pytest.raises(ValueError, match="seeds matching"):
        eval_submission.aggregate({"base": runs([1, 2]), "tuned": runs(seeds)})


def test_dry_run_renders_and_canonicalizes_without_model_loading(inputs, tmp_path, monkeypatch, capsys):
    tokenizer = Tokenizer()
    template = Mock(wraps=tokenizer.apply_chat_template)
    tokenizer.apply_chat_template = template
    load = Mock(return_value=(None, tokenizer))
    monkeypatch.setattr(eval_submission, "load_policy_inputs", load)
    models = Mock(side_effect=AssertionError("dry run must not load weights"))
    monkeypatch.setattr(eval_submission, "_models", models)
    ret = tmp_path / "retention.jsonl"
    messages = [{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": '{"x":1}'}}]}]
    rows = [
        {"id": skill, "skill": skill, "grader": {}, "messages": messages} for skill in eval_submission.retention.SKILLS
    ]
    write_jsonl(ret, rows)
    args = [*inputs, "--adapter", "base", "--retention-path", str(ret), "--limit-ret", "1", "--dry-run"]
    assert eval_submission.main([*args, "--seeds", "17", "47"]) == 0
    load.assert_called_once_with(
        None, eval_submission.MODEL, eval_submission.REVISION, dtype="bfloat16", use_grouped_gemm=True
    )
    arguments = template.call_args.args[0][0]["tool_calls"][0]["function"]["arguments"]
    assert arguments == {"x": 1}
    assert read_jsonl(ret) == rows
    result = capsys.readouterr()
    assert "Validated 2 Broadsheet and 1 retention prompts" in result.out
    assert "base/seed-17" in result.out and "base/seed-47" in result.out and "report.json" in result.out
    assert not (tmp_path / "out").exists()
    models.assert_not_called()

    messages[0]["tool_calls"][0]["function"]["arguments"] = "[]"
    write_jsonl(ret, rows)
    assert eval_submission.main(args) == 2
    assert "Cannot render retention prompt 'if'" in capsys.readouterr().err
    models.assert_not_called()

    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "report.json").write_text("keep", encoding="utf-8")
    assert eval_submission.main(args) == 2
    assert "new or empty directory" in capsys.readouterr().err


def test_model_factory_reuses_one_pristine_base(tmp_path, monkeypatch):
    base, view, standalone = object(), object(), object()
    loader = SimpleNamespace(
        load_pristine_base=Mock(return_value=(base, object())),
        load_loop_adapter=Mock(return_value=(standalone, object())),
        load_adapter_view=Mock(return_value=view),
    )
    monkeypatch.setitem(sys.modules, "competition.broadsheet.loop_adapter", loader)
    spec = SimpleNamespace(text_only=False)
    tuned = SimpleNamespace(path=tmp_path, spec=spec)
    assert list(eval_submission._models([tuned], dtype="bf16", resident=False)) == [standalone]
    loader.load_loop_adapter.assert_called_once()
    loader.load_pristine_base.assert_not_called()
    assert list(eval_submission._models([SimpleNamespace(spec=None), tuned], dtype="bf16", resident=True)) == [
        base,
        view,
    ]
    loader.load_pristine_base.assert_called_once_with(
        eval_submission.MODEL,
        eval_submission.REVISION,
        device="cuda",
        dtype="bf16",
        attn_implementation="sdpa",
        use_grouped_gemm=True,
        text_only=False,
    )
    loader.load_adapter_view.assert_called_once_with(base, spec, dtype="bf16", use_grouped_gemm=True)


def test_multi_seed_report_and_paired_summary(inputs, tmp_path, monkeypatch, capsys):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    ret = tmp_path / "retention.jsonl"
    write_jsonl(
        ret,
        [
            {
                "id": skill,
                "skill": skill,
                "grader": {"kind": "exact", "answer": "ok"},
                "messages": [{"role": "user", "content": "Reply with ok."}],
            }
            for skill in eval_submission.retention.SKILLS
        ],
    )
    monkeypatch.setattr(
        eval_submission,
        "load_policy_inputs",
        lambda path, *args, **kwargs: (SimpleNamespace(text_only=False) if path else None, Tokenizer()),
    )
    seed_state = Mock()
    torch = SimpleNamespace(
        bfloat16="bf16",
        manual_seed=seed_state,
        inference_mode=nullcontext,
        random=SimpleNamespace(fork_rng=nullcontext),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(eval_submission, "_models", lambda plans, **kwargs: iter(["base", "tuned"]))
    monkeypatch.setattr(eval_submission, "decoding_options", lambda *args: {"do_sample": True})

    def generate_batch(model, tokenizer, batch, *, limit, decoding):
        assert decoding["top_p"] == 0.8
        seed = seed_state.call_args.args[0]
        if batch[0].item_id in {"long", "short"}:
            assert len(batch) == 1
            run_seed = next(s for s in (17, 47) if seed == _batch_seed(s, "broadsheet", [(batch[0].item_id, 0)]))
            value = {("base", 17): 0, ("base", 47): 0.2, ("tuned", 17): 0.5, ("tuned", 47): 0.7}[model, run_seed]
            return 100, [(str(value), [], 1 if model == "tuned" else None) for _ in batch]
        response = "ok" if model == "base" else "```typst"
        return 100, [(response, [], 1) for _ in batch]

    def grade_item(command, item, prediction):
        if not prediction["completion"]:
            return {"toolchain": {"profile": "mock"}}
        score = float(prediction["completion"])
        grade = {"id": item["id"], "D": score, "reason": "ok" if score else "envelope", "caps": {}}
        if score:
            grade["pdf_sha256"] = "rendered"
        return grade

    monkeypatch.setattr(eval_prompts, "generate_batch", generate_batch)
    monkeypatch.setattr(eval_submission, "_grade_item", grade_item)
    assert (
        eval_submission.main(
            [
                *inputs,
                "--arm",
                "base=base",
                "--arm",
                f"tuned={adapter}",
                "--seeds",
                "17",
                "47",
                "--retention-path",
                str(ret),
                "--limit-ret",
                "1",
                "--temperature",
                "0.4",
                "--dev-batch-size",
                "1",
                "--top-p",
                "0.8",
            ]
        )
        == 0
    )
    root = tmp_path / "out"
    for arm in ("base", "tuned"):
        for seed in (17, 47):
            run = root / arm / f"seed-{seed}"
            assert {file.name for file in run.iterdir()} == {
                "summary.json",
                "predictions.jsonl",
                "grades.jsonl",
                "retention_predictions.jsonl",
            }
            for file in ("predictions.jsonl", "grades.jsonl"):
                assert [row["id"] for row in read_jsonl(run / file)] == ["long", "short"]
    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    assert report["arms"]["tuned"]["mean"]["mean_d"] == pytest.approx(0.6)
    comparison = report["arms"]["tuned"]["paired_vs_base"]
    assert [run["seed"] for run in comparison["runs"]] == [17, 47]
    assert [run["metrics"]["mean_d"] for run in comparison["runs"]] == pytest.approx([0.5, 0.5])
    assert comparison["mean"] == pytest.approx(
        {
            "mean_d": 0.5,
            "compile_rate": 0.5,
            "cap_rate": 0,
            "envelope_pass_rate": 0.5,
            "truncation_rate": -1,
            "retention_overall": -1,
            "retention_if": -1,
            "broadsheet_leakage": 1,
        }
    )
    assert seed_state.call_args_list == [
        call(_batch_seed(seed, suite, [(item, 0)]))
        for seed in (17, 47) * 2
        for suite, item in [("broadsheet", "short"), ("broadsheet", "long"), ("retention", "if")]
    ]
    assert "| tuned vs base | +0.5000 | +50.0 pp | +50.0 pp | +0.0 pp | -100.0 pp |" in capsys.readouterr().out
