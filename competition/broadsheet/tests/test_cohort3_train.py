"""Exercise SFT parameter geometry, receipts and CPU checkpoint generation."""

import json
import stat
from unittest.mock import Mock

import pytest
import torch
from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

import halo  # noqa: F401 -- kernel dispatch before Transformers
from competition.broadsheet.loop_adapter import (
    load_adapter_view,
    load_pristine_base,
    local_loop_base_identity,
    read_loop_adapter,
)
from competition.broadsheet.scripts import run_cohort3_train as runner
from competition.broadsheet.tests.test_tersheet_v3_full_runner import pristine as pristine
from halo.distributed.expert_parallel import config as ep_config
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_VISION
from tests.common.tiny_models import word_level_tokenizer

full, suite = runner.full, runner.suite
RELEASE_TEXT = {
    **TINY_INKLING2_LOOP_TEXT,
    "num_hidden_layers": 24,
    "hidden_size": 2304,
    "n_routed_experts": 128,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3},
    "n_layers_per_attn_res_block": 6,
    "d_rel": 16,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "swa_num_attention_heads": 24,
    "swa_num_key_value_heads": 8,
    "swa_head_dim": 128,
}


def test_checkpoint_export_readable_by_host(tmp_path):
    source = tmp_path / "scratch"
    source.mkdir(mode=0o700)
    weights = source / "adapter_model.safetensors"
    weights.write_bytes(b"weights")
    weights.chmod(0o600)
    artifacts = full.Artifacts(tmp_path / "run")
    for name in ("checkpoint-epoch-1", "adapter"):
        artifacts.checkpoint(name, source)
        target = artifacts.dest / name
        assert stat.S_IMODE(target.stat().st_mode) == 0o755
        assert stat.S_IMODE((target / weights.name).stat().st_mode) == 0o644
        assert full.file_sha(target / weights.name) == artifacts.hashes[f"{name}/{weights.name}"]
    assert stat.S_IMODE(source.stat().st_mode) == 0o700
    assert stat.S_IMODE(weights.stat().st_mode) == 0o600


def test_cpu_preflight_and_tamper_detection(tmp_path, monkeypatch, capsys):
    sheets = tmp_path / "sheets.jsonl"
    sheets.write_text('{"id":"sheet","title":"Fixture","source":"Held-out source"}\n')
    retention = tmp_path / "retention.jsonl"
    graders = {
        "gk": {"answer": "B"},
        "math": {"answer": "12"},
        "tool": {"answer": "UNAVAILABLE"},
        "if": {"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
    }
    retention.write_bytes(
        full.jsonl_bytes(
            {
                "id": f"{skill}-{i}",
                "skill": skill,
                "messages": [{"role": "user", "content": f"Held-out {skill} {i}"}],
                "grader": grader,
            }
            for skill, grader in graders.items()
            for i in range(50)
        )
    )
    monkeypatch.setattr(suite, "SHEETS_SHA", full.file_sha(sheets))
    monkeypatch.setattr(suite, "RETENTION_SHA", full.file_sha(retention))
    monkeypatch.setattr(runner, "RETENTION_SHA", full.file_sha(retention))
    (tmp_path / "train.jsonl").write_bytes(
        full.jsonl_bytes([{"id": "train", "messages": [{"role": "user", "content": "A training question"}]}])
    )
    (tmp_path / "packed_train.jsonl").write_bytes(
        full.jsonl_bytes([{"input_ids": [1, 2, 3], "labels": [-100, 2, 3], "seq_lengths": [3]}])
    )
    stage = {
        "ready": True,
        "sha256": {name: full.file_sha(tmp_path / name) for name in full.TRAIN_FILES},
        "pins": {
            "model": full.MODEL,
            "model_revision": full.REVISION,
            "snapshot_sha256": full.SNAPSHOT_SHA,
            "halo_commit": full.STAGE_HALO_COMMIT,
            "prompt_sha256": suite.PROMPT_SHA,
        },
        "halo": {
            "assistant_only": True,
            "packing_strategy": "bfd",
            "max_full_tokens": 3,
            "max_seq_length": 12_288,
            "documents": 1,
            "packs": 1,
        },
    }
    marker = tmp_path / "stage_report.json"
    marker.write_bytes(full.json_bytes(stage))
    monkeypatch.setattr(full, "verify_snapshot", Mock(return_value={"text_config": RELEASE_TEXT}))
    monkeypatch.setattr(runner, "run_training", Mock(side_effect=AssertionError("CPU preflight attempted training")))
    args = [
        "--dry-run",
        "--data-dir",
        str(tmp_path),
        "--snapshot",
        str(tmp_path),
        "--tersheet",
        str(sheets),
        "--retention",
        str(retention),
        "--stage-sha256",
        full.file_sha(marker),
    ]
    runner.main(args)
    plan = json.loads(capsys.readouterr().out)
    assert plan["parameter_counts"]["total"] == 30_712_980 and plan["training_documents"] == 1
    assert plan["input_sha256"]["stage_report.json"] == full.file_sha(marker)
    assert (plan["epochs"], plan["max_seq_length"], plan["grad_accum"], plan["train_seed"]) == (3, 12288, 8, 42)
    (tmp_path / "train.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="2"):
        runner.main(args)
    assert "training file digest differs" in capsys.readouterr().err


@pytest.mark.parametrize(
    "arm,expected",
    [
        (full.CONTROL, {"base": (22_855_680, 3e-5)}),
        (full.G64_SUBPASS_L11, {"base": (30_635_008, 3e-5), "gate": (77_968, 6e-4), "alpha": (4, 3e-3)}),
    ],
)
def test_release_trainables_and_rates(arm, expected):
    with torch.device("meta"):
        base = Inkling2LoopForConditionalGeneration(
            Inkling2LoopConfig(
                text_config=RELEASE_TEXT,
                vision_config={**TINY_INKLING2_VISION, "text_hidden_size": RELEASE_TEXT["hidden_size"]},
            )
        )
    base.requires_grad_(False)
    base._apply(lambda t: torch.zeros((), dtype=t.dtype).expand(t.shape))
    model = full.fresh_adapter_view(base, arm, dtype=torch.float32, use_grouped_gemm=False)
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    settings = runner.training_settings(arm)
    groups = full.optimizer_groups(
        params, settings["learning_rate"], settings["gate_lr_mult"], settings["alpha_lr_mult"]
    )
    assert {g["name"] for g in groups} == expected.keys()
    assert sum(p.numel() for p in params.values()) == runner.TOTALS[arm.name] == sum(n for n, _ in expected.values())
    for group in groups:
        count, lr = expected[group["name"]]
        assert sum(p.numel() for p in group["params"]) == count
        assert group["lr"] == pytest.approx(lr)
        for name in group["param_names"]:
            gate = name.endswith(
                (".irou.refine.weight", ".sink_offset", ".sink_to_router.weight", ".subpass_slope_up")
            )
            assert (group["name"] == "gate") == gate
            assert (group["name"] == "alpha") == name.endswith(".middle_pass_alpha")


@pytest.mark.parametrize(
    "pristine",
    [{"n_routed_experts": 128, "num_experts_per_tok": 8, "moe_intermediate_size": 8}],
    indirect=True,
    scope="module",
)
@pytest.mark.parametrize("arm", [None, full.CONTROL, full.G64_SUBPASS_L11], ids=["stock", "control", "v5"])
def test_instrumented_predictions(pristine, arm, tmp_path, monkeypatch):  # noqa: F811 -- pytest fixture
    # Use Halo's EP1 CPU fixture: like the H200, this path bypasses gate.forward.
    path = pristine[0].name_or_path
    runtime = {"dtype": torch.bfloat16, "use_grouped_gemm": True}
    monkeypatch.setattr(ep_config, "supports_grouped_mm", lambda: True)
    base, _ = load_pristine_base(
        path, local_loop_base_identity(path), device="cpu", attn_implementation="eager", **runtime
    )
    tokenizer = word_level_tokenizer(["question", "yes", "no"])
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                suite.MODEL_ROLE,
                suite.TEXT,
                suite.standard.INVOKE,
                suite.standard.END,
                suite.END_TURN,
                "<|endoftext|>",
            ]
        }
    )
    tokenizer.chat_template = "{% for m in messages %}{{ m.content }} {% endfor %}"
    tokenizer.pad_token = "<|endoftext|>"
    artifacts = full.Artifacts(tmp_path / "out")
    model = base
    if arm:
        # Train/save/reload the same adapter as the remote workload, scaled to fixture widths.
        count = full.parameter_counts(base.config.to_dict(), arm)["total"]
        monkeypatch.setitem(runner.TOTALS, arm.name, count)
        ids = torch.tensor([[3, 4, 5, 6]])
        batches = [{"input_ids": ids, "labels": ids}] * 4
        settings = {**runner.training_settings(arm), "grad_accum": 1}
        runner.train_adapter(base, tokenizer, arm, batches, settings, runtime, float("inf"), tmp_path, artifacts)
        spec = read_loop_adapter(artifacts.dest / "adapter")
        assert spec.manifest["schema"] == (5 if arm.subpass_blap else 2)
        for epoch in range(1, 4):
            path = artifacts.dest / f"checkpoint-epoch-{epoch}"
            assert read_loop_adapter(path).manifest["schema"] == spec.manifest["schema"]
        assert full.file_sha(path / "adapter_model.safetensors") == full.file_sha(
            spec.path / "adapter_model.safetensors"
        )
        record = json.loads((artifacts.dest / "training/weight_evolution.jsonl").read_bytes())
        assert (record["epoch"], record["step"]) == (3, 10)
        assert (record["middle_pass_alpha"] is not None) == arm.subpass_blap
        for i in full.CORE:
            stats = record["layers"][str(i)]
            assert len(stats["up_map_cosine"]) == (10 if arm.subpass_blap else 3)
            assert -1.00001 <= stats["up_map_cosine"]["P0:P2"] <= 1.00001
            assert ("sink_to_router.weight" in stats["control_l2"]) == (arm.subpass_blap and i in (11, 17))
        model = load_adapter_view(base, spec, **runtime)
    if arm and arm.subpass_blap:
        summary = json.loads((artifacts.dest / "v5_routing_summary.json").read_bytes())
        assert torch.tensor(summary["middle_pass_alpha"]).shape == (2, 2)
        for i in full.CORE:
            layer = summary["layers"][str(i)]
            assert len(layer["up_map_cosine"]) == 3
            assert ("sink_offset" in layer["control_l2"]) == (i in (11, 17))
            assert ("irou.refine.weight" in layer["control_l2"]) == (i in arm.irou_layers)
    rows = {"sheet": {"messages": [{"role": "user", "content": "question"}]}}
    prompts = suite.prepare(tokenizer, rows)
    plain, _ = suite.generate(
        model, tokenizer, prompts, sheets=True, seed=42, temperature=0.7, limit=2, telemetry=False
    )
    monitored, routing = suite.generate(
        model, tokenizer, prompts, sheets=True, seed=42, temperature=0.7, limit=2, telemetry=True
    )
    assert monitored == plain
    counts = torch.tensor(routing["counts"])
    assert counts.shape == (24, 5, 128) and counts.sum() > 0
    assert set(routing["irou"]) == {"11", "14", "15", "16", "17"} and set(routing["sink_mass"]) == {"11", "17"}
    if arm and arm.subpass_blap:
        assert all(v["set_flip_rate"] is not None for stats in routing["irou"].values() for v in stats)
        assert all(v["mean"] for stats in routing["sink_mass"].values() for v in stats)
    else:
        assert not counts[:, 2:4].any() and all(v is None for v in routing["irou"].values())
