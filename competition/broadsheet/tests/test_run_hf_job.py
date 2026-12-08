"""CPU tests for the Hugging Face Jobs CLI, checkpoint bundles and generation shards."""

import hashlib
import json
import sys
import tarfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from ruamel.yaml import YAML

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from competition.broadsheet.scripts import hf_artifacts as artifacts
from competition.broadsheet.scripts import hf_generation as generation
from competition.broadsheet.scripts import hf_training as training
from competition.broadsheet.scripts import run_hf_job as worker


@pytest.fixture
def mounts(tmp_path):
    return [
        "--sealed-dir",
        str(tmp_path / "sealed"),
        "--work-dir",
        str(tmp_path / "work"),
        "--store-dir",
        str(tmp_path / "store"),
        "--run",
        "experiment",
    ]


def dry_run(argv, capsys):
    worker.main([*argv, "--dry-run"])
    lines = capsys.readouterr().out.splitlines()
    commands = [json.loads(line) for line in lines if line.startswith("[")]
    recipe = YAML(typ="safe").load("\n".join(line for line in lines if not line.startswith("[")))
    return recipe, commands


@pytest.mark.parametrize(
    ("arm", "template", "mode", "untied", "tied"),
    [
        ("B", "B", "off", False, False),
        ("B_untied", "B", "off", True, False),
        ("C", "C", "pass_bias", False, False),
        ("C_tied", "C_tied", "pass_bias", False, True),
        ("C_untied", "C_untied", "pass_bias", True, False),
        ("D_untied", "D", "message_readout", True, False),
        ("E_blap", "E_blap", "blap", True, False),
        ("E_blap_m2", "E_blap_m2", "blap_message_readout", True, False),
    ],
)
def test_sft_epoch_recipes(mounts, tmp_path, capsys, arm, template, mode, untied, tied):
    recipe, commands = dry_run(["sft", *mounts, "--arm", arm], capsys)
    stock = YAML(typ="safe").load(Path(f"competition/configs/inkling2-{template}.yaml"))
    assert recipe["model_revision"] == artifacts.REVISION
    assert recipe["inkling2_loop_router"] == mode
    assert recipe["untied_loop_attn_lora"] is untied
    assert recipe["tied_pass_control"] is tied
    for key in ("lora_modules_to_save", "max_length", "packing", "gradient_accumulation_steps", "lora_target_modules"):
        assert recipe[key] == stock[key]
    if arm in ("D_untied", "E_blap_m2"):
        assert recipe["message_readout_layers"] == [14, 15, 16, 17]
    if arm in ("E_blap", "E_blap_m2"):
        assert recipe["learning_rate"] == recipe["loop_router_control_lr"] == 1e-5
        assert recipe["lora_modules_to_save"] == ["mlp.gate", "loop_router_control"]
        assert (recipe["blap_rank"], recipe["blap_late_rank"], recipe["blap_late_layers"]) == (8, 16, [14, 15, 16, 17])
        assert ("message_readout_layers" in recipe) is (arm == "E_blap_m2")
    if arm == "B_untied":
        assert recipe["lora_modules_to_save"] == ["mlp.gate"]
    assert recipe["dataset"] == str(tmp_path / "work/sft")
    assert recipe["output_dir"] == str(tmp_path / f"work/sft-{arm}")
    assert (recipe["seed"], recipe["data_seed"]) == (42, 42)
    assert (recipe["max_steps"], recipe["num_train_epochs"]) == (-1, 3)
    assert recipe["eval_strategy"] == recipe["save_strategy"] == "epoch"
    assert recipe["save_total_limit"] == 3
    stage = next(cmd for cmd in commands if any(s.endswith("stage_sft.py") for s in cmd))
    assert stage[-4:] == ["--source", str(tmp_path / "sealed"), "--output", str(tmp_path / "work/sft")]
    assert any(arg.endswith("scripts/training/sft.py") for arg in commands[-1])
    assert {
        "--max_steps=-1",
        "--save_strategy=epoch",
        "--eval_strategy=epoch",
        "--report_to=none",
        "--push_to_hub=false",
        "--save_total_limit=3",
    } <= set(commands[-1])
    assert not (tmp_path / "store").exists()


@pytest.mark.parametrize("arm", ["B", "E_blap", "E_blap_m2"])
def test_step_limited_sft(arm, mounts, capsys):
    recipe, commands = dry_run(
        [
            "sft",
            *mounts,
            "--arm",
            arm,
            "--max-steps",
            "2",
            "--epochs",
            "5",
            "--seed",
            "8",
            "--lr",
            "0.0002",
            "--lr-scheduler",
            "cosine",
            "--warmup-ratio",
            "0.15",
        ],
        capsys,
    )
    assert recipe["eval_strategy"] == recipe["save_strategy"] == "steps"
    assert recipe["save_steps"] == recipe["eval_steps"] == recipe["max_steps"] == 2
    assert recipe["num_train_epochs"] == 5
    assert recipe["lr_scheduler_type"] == "cosine"
    assert recipe["learning_rate"] == 0.0002
    assert recipe.get("loop_router_control_lr") == (None if arm == "B" else 0.0002)
    assert recipe["data_seed"] == recipe["seed"] == 8
    assert recipe.get("warmup_ratio", recipe.get("warmup_steps")) == 0.15
    assert {"--max_steps=2", "--save_steps=2", "--eval_steps=2"} <= set(commands[-1])


def test_trainer_publishes_before_rotation_and_on_exit(tmp_path, mounts, monkeypatch):
    store = tmp_path / "store/runs/experiment/sft/B"
    output = tmp_path / "work/sft-B"
    state = SimpleNamespace(global_step=0, max_steps=2, epoch=0, num_input_tokens_seen=42)

    def rotate(trial):
        bundle = store / f"checkpoint-{state.global_step}"
        assert artifacts.verified_manifest(bundle)["metadata"]["global_step"] == state.global_step
        assert not (store / "manifest.json").exists()
        if state.global_step == 1:
            raise RuntimeError("preempted after save")

    trainer = SimpleNamespace(
        state=state,
        _get_output_dir=lambda **_: str(output),
        _rotate_checkpoints_after_sidecars=rotate,
    )

    def train(model):
        resume = f"--resume_from_checkpoint={output}/checkpoint-1" in sys.argv
        if resume:
            assert (output / "checkpoint-1/optimizer.pt").read_bytes() == b"fixture"
        for step in range(2 if resume else 1, 3):
            state.global_step = state.epoch = step
            checkpoint = output / f"checkpoint-{step}"
            checkpoint.mkdir(parents=True)
            for name in (
                "adapter_model.safetensors",
                "tokenizer_config.json",
                "tokenizer.json",
                "optimizer.pt",
                "rng_state.pth",
                "scheduler.pt",
            ):
                (checkpoint / name).write_bytes(b"fixture")
            (checkpoint / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "base_model_name_or_path": artifacts.MODEL,
                        "revision": artifacts.REVISION,
                        "peft_type": "LORA",
                    }
                )
            )
            (checkpoint / "trainer_state.json").write_text(
                json.dumps(
                    {
                        "global_step": step,
                        "max_steps": 2,
                        "log_history": [{"num_unmasked_output_tokens_seen": 8, "num_attended_tokens_seen": 40}],
                    }
                )
            )
            model._rotate_checkpoints_after_sidecars(None)

    script = SimpleNamespace(run_trainer=train, install_log_tee=lambda _: None)
    monkeypatch.setitem(sys.modules, "halo.entrypoints", SimpleNamespace(script=script))
    sealed = tmp_path / "sealed"
    sealed.mkdir()
    (sealed / "train.jsonl").write_bytes(b"{}\n")
    monkeypatch.setitem(
        sys.modules,
        "competition.broadsheet.scripts.stage_sft",
        SimpleNamespace(
            DIGESTS={"train.jsonl": artifacts.file_sha256(sealed / "train.jsonl")},
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(
                max_memory_reserved=lambda: 4096,
                max_memory_allocated=lambda: 2048,
            )
        ),
    )
    monkeypatch.setattr(
        worker, "import_module", lambda _: SimpleNamespace(__file__=str(Path.cwd() / "halo/__init__.py"))
    )
    monkeypatch.setattr(training.runpy, "run_path", lambda *_, **kwargs: script.run_trainer(trainer))
    commands = []
    monkeypatch.setattr(training.subprocess, "run", lambda cmd, **_: commands.append(cmd))
    args = ["sft", *mounts, "--arm", "B", "--max-steps", "2"]
    with pytest.raises(RuntimeError, match="preempted after save"):
        worker.main(args)
    (tmp_path / "work").rename(tmp_path / "lost-scratch")
    with pytest.raises(ValueError, match="provenance|recipe"):
        worker.main([*args, "--seed", "3"])
    worker.main(args)
    assert ["hf", "download", artifacts.MODEL, "--revision", artifacts.REVISION] in commands
    manifest = artifacts.verified_manifest(store)
    assert {"checkpoint.tar", "trainer_state.json", "resolved.yaml"} <= manifest["files"].keys()
    assert manifest["metadata"]["peak_reserved_bytes"] == 4096
    assert manifest["metadata"]["duration_seconds"] >= 0
    assert manifest["metadata"]["num_attended_tokens_seen"] == 40
    assert manifest["metadata"]["num_unmasked_output_tokens_seen"] == 8
    parent = artifacts.materialize_checkpoint(store, tmp_path / "parent")
    assert (parent / "optimizer.pt").read_bytes() == b"fixture"
    assert json.loads((parent / "trainer_state.json").read_bytes())["global_step"] == 2
    commands.clear()
    worker.main(args)
    assert not commands


def test_offline_command(mounts, tmp_path, capsys):
    config = tmp_path / "pilot.yaml"
    config.write_text("kl_beta: 0.025\n")
    recipe, commands = dry_run(
        [
            "offline",
            *mounts,
            "--candidate",
            "round1",
            "--arm",
            "C_tied",
            "--scored",
            str(tmp_path / "store/scored.jsonl"),
            "--config",
            str(config),
        ],
        capsys,
    )
    assert recipe["dataset"] == [str(tmp_path / "work/scored.jsonl")]
    assert recipe["loss_type"] == "dapo" and recipe["advantage_method"] == "quantile_norm"
    assert recipe["kl_beta"] == 0.025
    assert recipe["tied_pass_control"] and recipe["inkling2_loop_router"] == "pass_bias"
    assert not {"packing", "train_on_completions_only", "conversation_field"} & recipe.keys()
    assert any(arg.endswith("scripts/training/grpo/offline.py") for arg in commands[-1])
    assert {
        f"--initial_adapter_dir={tmp_path}/work/parent",
        f"--output_dir={tmp_path}/work/round1",
        "--report_to=none",
    } <= set(commands[-1])
    assert not (tmp_path / "store").exists()


def test_offline_dry_run_uses_archived_parent_design(tmp_path, mounts, capsys):
    parent = tmp_path / "checkpoint"
    parent.mkdir()
    (parent / "adapter_config.json").write_text("{}")
    (parent / "router_design.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "halo_implementation": "halo-inkling2-loop-routing-v1",
                "router_mode": "message_readout",
                "untied_loop_attn_lora": True,
                "tied_pass_control": False,
                "message_readout_layers": [12, 17],
            }
        )
    )
    archive = tmp_path / "store" / "selected.tar"
    archive.parent.mkdir()
    with tarfile.open(archive, "w") as tar:
        tar.add(parent, arcname="checkpoint-133")
    command = ["offline", *mounts, "--arm", str(archive), "--scored", str(tmp_path / "store/rewards.jsonl")]
    recipe, _ = dry_run([*command, "--candidate", "round1"], capsys)
    assert recipe["untied_loop_attn_lora"] and recipe["message_readout_layers"] == [12, 17]
    assert not any(key.startswith("blap_") for key in recipe)
    with pytest.raises(ValueError, match="disjoint"):
        worker.main([*command, "--candidate", "parent", "--dry-run"])


def test_offline_rejects_unverified_parent_before_recipe(tmp_path, mounts, monkeypatch):
    source = tmp_path / "checkpoint"
    source.mkdir()
    (source / "adapter_config.json").write_text("{}")
    (source / "router_design.json").write_text('{"blap_rank": 1000000000}')

    def reject(source_dir):
        assert Path(source_dir) == tmp_path / "work/parent"
        assert (Path(source_dir) / "router_design.json").is_file()
        raise ValueError("BLAP rank disagrees with adapter header")

    monkeypatch.setitem(
        sys.modules, "halo.checkpoint.loop_routing", SimpleNamespace(read_loop_routing_manifest=reject)
    )
    monkeypatch.setattr(
        worker, "import_module", lambda _: SimpleNamespace(__file__=str(Path.cwd() / "halo/__init__.py"))
    )
    monkeypatch.setattr(training, "_recipe", lambda *a, **kw: pytest.fail("built recipe from unverified parent"))
    args = ["offline", *mounts, "--arm", str(source), "--scored", str(tmp_path / "scored"), "--candidate", "round1"]
    with pytest.raises(ValueError, match="BLAP rank disagrees with adapter header"):
        worker.main(args)


@pytest.mark.parametrize(("arm", "mode"), [("E_blap", "blap"), ("E_blap_m2", "blap_message_readout")])
def test_offline_blap_recipe_uses_named_defaults_or_archived_ranks(arm, mode, mounts, tmp_path, capsys):
    command = [
        "offline",
        *mounts,
        "--candidate",
        "round1",
        "--scored",
        str(tmp_path / "scored.jsonl"),
    ]
    recipe, commands = dry_run([*command, "--arm", arm], capsys)
    assert recipe["learning_rate"] == recipe["loop_router_control_lr"] == 5e-6
    assert (recipe["blap_rank"], recipe["blap_late_rank"], recipe["blap_late_layers"]) == (8, 16, [14, 15, 16, 17])
    assert recipe["inkling2_loop_router"] == mode and recipe["untied_loop_attn_lora"]
    assert recipe.get("message_readout_layers") == ([14, 15, 16, 17] if arm == "E_blap_m2" else None)
    assert commands[0][1].endswith("scripts/training/grpo/offline.py")
    assert f"--initial_adapter_dir={tmp_path}/work/parent" in commands[0]
    assert not (tmp_path / "work").exists()

    parent = tmp_path / "checkpoint"
    parent.mkdir()
    (parent / "adapter_config.json").write_text("{}")
    (parent / "router_design.json").write_text(
        json.dumps(
            {
                "schema": 2,
                "halo_implementation": "halo-inkling2-loop-routing-v2",
                "router_mode": mode,
                "untied_loop_attn_lora": True,
                "tied_pass_control": False,
                "blap_layers": list(range(6, 18)),
                "blap_rank": 4,
                "blap_late_rank": 12,
                "blap_late_layers": [15, 17],
                "message_readout_layers": [16] if arm == "E_blap_m2" else [],
            }
        )
    )
    archive = tmp_path / "parent.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(parent, arcname="checkpoint-133")
    archived = [*command, "--arm", str(archive)]
    recipe, _ = dry_run(archived, capsys)
    assert (recipe["blap_rank"], recipe["blap_late_rank"], recipe["blap_late_layers"]) == (4, 12, [15, 17])
    assert "blap_layers" not in recipe
    assert recipe.get("message_readout_layers") == ([16] if arm == "E_blap_m2" else None)
    bundle = tmp_path / "store/runs/experiment/sft" / arm
    artifacts.publish_files(bundle, {"checkpoint.tar": archive}, {})
    named_recipe, _ = dry_run([*command, "--arm", arm], capsys)
    assert named_recipe == recipe
    config = tmp_path / "offline.yaml"
    config.write_text("blap_late_rank: 16\n")
    with pytest.raises(ValueError, match="blap_late_rank disagrees with parent recipe"):
        worker.main([*archived, "--config", str(config), "--dry-run"])


@pytest.mark.parametrize(
    ("mode", "untied", "controls", "preset"),
    [("blap", True, False, "blap"), ("blap", True, True, "blap_irou_sink17"), ("off", False, False, "off")],
)
def test_offline_job_inherits_repeat_schedule(tmp_path, mounts, capsys, mode, untied, controls, preset):
    parent = tmp_path / "checkpoint"
    parent.mkdir()
    manifest = {
        "schema": 4,
        "halo_implementation": "halo-inkling2-loop-routing-v4",
        "router_mode": mode,
        "untied_loop_attn_lora": untied,
        "tied_pass_control": False,
        "middle_pass_repeats": 3,
    }
    if mode == "blap":
        manifest.update(blap_layers=list(range(6, 18)), blap_rank=8, blap_late_rank=16, blap_late_layers=[16, 17])
        manifest.update(irou=controls, irou_dim=64, sink17=controls)
    (parent / "adapter_config.json").write_text("{}")
    (parent / "router_design.json").write_text(json.dumps(manifest))
    command = ["offline", *mounts, "--arm", str(parent), "--candidate", "round1", "--scored", str(tmp_path / "scored")]
    recipe, _ = dry_run(command, capsys)
    assert recipe["middle_pass_repeats"] == 3 and recipe["inkling2_loop_router"] == preset
    assert recipe["lora_modules_to_save"] == ["mlp.gate", "loop_router_control"]
    config = tmp_path / "offline.yaml"
    config.write_text("middle_pass_repeats: 1\n")
    with pytest.raises(ValueError, match="middle_pass_repeats disagrees with parent"):
        worker.main([*command, "--config", str(config), "--dry-run"])


def test_eval_assignments_and_seeds(mounts):
    args = worker.parse_args(
        [
            "eval",
            *mounts,
            "--arms",
            "base,B",
            "other=/store/x.tar",
            "stock=base",
            "--seeds",
            "17,47",
            "83",
            "--no-with-retention",
        ]
    )
    assert args.seeds == [17, 47, 83] and not args.with_retention
    assert generation.parse_arms(args.arms) == {"base": None, "B": "B", "other": "/store/x.tar", "stock": None}
    for bad in (["A,A=base"], ["unsafe/name=x"], ["=base"], ["A="]):
        with pytest.raises(ValueError):
            generation.parse_arms(bad)


@pytest.fixture
def fake_gpu(monkeypatch):
    events = []
    torch = SimpleNamespace(
        bfloat16="bfloat16",
        inference_mode=nullcontext,
        manual_seed=lambda _: None,
        cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None, max_memory_reserved=lambda: 123),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    model = SimpleNamespace(
        device="cpu",
        generation_config=SimpleNamespace(eos_token_id=7),
        generate=lambda **_: events.append("warm"),
    )

    class Tokenizer:
        pad_token_id = 0

        def __call__(self, text, **kwargs):
            if kwargs.get("return_tensors"):
                return SimpleNamespace(to=lambda _: {})
            return SimpleNamespace(input_ids=[len(text), *range(len(text) % 5)])

        def convert_tokens_to_ids(self, _):
            return 8

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["reasoning_effort"] == "none"
            return json.dumps(messages)

    tokenizer = Tokenizer()

    def base(*_, **kwargs):
        events.append("base")
        return model, tokenizer

    def adapter(path, **kwargs):
        events.append(("standalone", path))
        return model, tokenizer

    def view(resident, spec, **kwargs):
        assert resident is model
        events.append(("view", spec.path))
        return model

    def inputs(path, *_, **kwargs):
        return (SimpleNamespace(text_only=False, path=path) if path else None), tokenizer

    def batch(_, tokenizer, prompts, *, decoding, limit):
        assert decoding["eos_token_id"] == [7, 8]
        if decoding["do_sample"]:
            assert decoding["top_k"] == 0 and decoding["top_p"] == 0.95
        events.append([p.item_id for p in prompts])
        return max(len(p.input_ids) for p in prompts), [(p.item_id, [44, 8], 8) for p in prompts]

    monkeypatch.setitem(
        sys.modules,
        "competition.broadsheet.loop_adapter",
        SimpleNamespace(
            load_pristine_base=base,
            load_adapter_view=view,
            load_loop_adapter=adapter,
        ),
    )
    monkeypatch.setattr(generation, "load_policy_inputs", inputs)
    monkeypatch.setattr(generation, "generate_batch", batch)
    monkeypatch.setattr(
        worker, "import_module", lambda _: SimpleNamespace(__file__=str(Path.cwd() / "halo/__init__.py"))
    )
    return events


def write_split(root, name, rows, monkeypatch):
    filename, _ = generation.SEALED[name]
    root.mkdir(exist_ok=True)
    path = root / filename
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setitem(generation.SEALED, name, (filename, hashlib.sha256(path.read_bytes()).hexdigest()))


def test_scored_pool_keeps_ties_and_refuses_misaligned_groups(tmp_path, monkeypatch):
    item = {"id": "g1", "source": "example", "mode": "handbook", "partition": "grpo"}
    write_split(tmp_path, "grpo", [item], monkeypatch)
    row = {
        "prompt": training.prompt_for(item["mode"], item["source"]),
        "completions": [[{"role": "assistant", "content": ""}]] * 6,
        "rewards": [0.0] * 6,
    }
    (saved,) = training._scored_groups(json.dumps(row).encode(), tmp_path)
    assert saved == {**row, "id": "g1", "reasoning_effort": "none"}
    for overrides in ({"id": "dev1"}, {"rewards": [0.0]}, {"rewards": [float("nan")] * 6}):
        with pytest.raises(ValueError, match="Scored row"):
            list(training._scored_groups(json.dumps({**row, **overrides}).encode(), tmp_path))


def test_eval_one_base_suite_commits(tmp_path, mounts, fake_gpu, monkeypatch):
    dataset = tmp_path / "custom.jsonl"
    dataset.write_text('{"id":"task","mode":"briefing","source":"public text","completion":"SECRET ANSWER"}\n')
    write_split(
        tmp_path / "sealed",
        "retention",
        [
            {"id": "ret", "messages": [{"role": "user", "content": "hello"}], "grader": "SECRET RUBRIC"},
        ],
        monkeypatch,
    )
    adapter = tmp_path / "adapter_config.json"
    adapter.write_text("{}")
    archive = tmp_path / "adapter.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(adapter, arcname="checkpoint-4/adapter_config.json")
    output = tmp_path / "store/runs/experiment/eval"
    generate = generation.generate_batch

    def check_committed(*args, **kwargs):
        if args[2][0].item_id == "ret":
            assert (output / "base/custom/seed-47/manifest.json").is_file()
        return generate(*args, **kwargs)

    monkeypatch.setattr(generation, "generate_batch", check_committed)
    worker.main(
        [
            "eval",
            *mounts,
            "--arms",
            "base",
            f"tuned={archive}",
            "--split",
            str(dataset),
            "--seeds",
            "17,47",
            "--temperature",
            "0.4",
            "--with-retention",
        ]
    )
    assert fake_gpu.count("base") == fake_gpu.count("warm") == 1
    assert fake_gpu.count(("view", tmp_path / "work/ckpt/tuned")) == 1
    for arm in ("base", "tuned"):
        for suite, item_id, field in (("custom", "task", "completion"), ("retention", "ret", "response")):
            for seed in (17, 47):
                directory = output / arm / suite / f"seed-{seed}"
                request = artifacts.verified_manifest(directory)["metadata"]["request"]
                assert request["decoding"]["do_sample"] and request["seed"] == seed
                payload = (directory / "predictions.jsonl").read_text()
                assert "SECRET" not in payload
                assert json.loads(payload)[field] == item_id


def test_bad_retention_prompt_stops_before_base_load(tmp_path, mounts, fake_gpu, monkeypatch):
    write_split(
        tmp_path / "sealed",
        "dev",
        [
            {"id": "ok", "partition": "dev", "mode": "handbook", "source": "text"},
        ],
        monkeypatch,
    )
    write_split(
        tmp_path / "sealed",
        "retention",
        [
            {
                "id": "bad-call",
                "messages": [{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "null"}}]}],
            }
        ],
        monkeypatch,
    )
    with pytest.raises(ValueError, match="bad-call"):
        worker.main(["eval", *mounts, "--split", "dev", "--arms", "base"])
    assert not fake_gpu
    assert not (tmp_path / "store").exists()


def test_rollouts_resume_verified_groups(tmp_path, mounts, fake_gpu, monkeypatch):
    rows = [{"id": f"g{i}", "mode": "handbook", "source": str(i), "partition": "grpo"} for i in range(204)]
    write_split(tmp_path / "sealed", "grpo", rows, monkeypatch)
    checkpoint = tmp_path / "local/B"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_config.json").write_text("{}")
    monkeypatch.setattr(generation, "checkpoint_source", lambda *_: checkpoint)
    command = ["rollout", *mounts, "--arm", "B", "--range"]
    output = tmp_path / "store/runs/experiment/rollouts/B"
    generate = generation.generate_batch

    def preempt(*args, **kwargs):
        if any(prompt.item_id == "g2" for prompt in args[2]):
            raise RuntimeError("preempted")
        return generate(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(generation, "generate_batch", preempt)
        with pytest.raises(RuntimeError, match="preempted"):
            worker.main([*command, "0:12"])
    assert not (output / "0_12.manifest.json").exists()
    for start, stop in ((0, 12), (12, 204)):
        worker.main([*command, f"{start}:{stop}"])
        filename = f"{start}_{stop}.jsonl"
        record = artifacts.verified_manifest(output, manifest=f"{start}_{stop}.manifest.json")
        assert record["files"][filename]["bytes"] > 0
        groups = [json.loads(line) for line in (output / filename).read_text().splitlines()]
        assert [group["id"] for group in groups] == [row["id"] for row in rows[start:stop]]
        for group in groups:
            assert group["prompt"][-1]["role"] == "user"
            assert [sample["sample_ordinal"] for sample in group["samples"]] == list(range(6))
            for sample in group["samples"]:
                assert (sample["completion"], sample["stop_token_id"], sample["finish_reason"]) == (
                    group["id"],
                    8,
                    "eos",
                )
                assert len(sample["sample_sha256"]) == 64
    batches = [event for event in fake_gpu if isinstance(event, list)]
    assert all(len(batch) == 12 for batch in batches)
    assert sum(batch.count("g0") for batch in batches) == 6
    assert sum(map(len, batches)) == 204 * 6
    assert fake_gpu.count(("standalone", checkpoint)) == 3
    with pytest.raises(ValueError, match="overlaps"):
        worker.main([*command, "1:3"])
    with pytest.raises(ValueError, match="inputs differ"):
        worker.main([*command, "1:3", "--temperature", "0.2"])


def test_checkpoint_tar_round_trip(tmp_path, mounts):
    checkpoint = tmp_path / "checkpoint-7"
    checkpoint.mkdir()
    (checkpoint / "adapter_config.json").write_text('{"peft_type":"LORA"}')
    (checkpoint / "trainer_state.json").write_text('{"global_step":7}')
    archive = tmp_path / "final.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(checkpoint, arcname=checkpoint.name)

    args = worker.parse_args(["eval", *mounts, "--arms", "base", f"adapter={archive}"])
    bundle = artifacts.run_dir(args) / "sft/B"
    artifacts.publish_files(bundle, {"final.tar": archive}, {"global_step": 7})
    assert artifacts.checkpoint_source(args, "B") == bundle
    assert artifacts.verified_manifest(bundle)["files"]["final.tar"]["bytes"] == archive.stat().st_size
    for name, source in (
        ("raw", archive),
        ("managed", bundle),
        ("explicit", bundle / "final.tar"),
        ("dir", checkpoint),
    ):
        target = args.work_dir / "ckpt" / name
        assert artifacts.materialize_checkpoint(source, target) == target
        assert json.loads((target / "trainer_state.json").read_bytes()) == {"global_step": 7}
    with (bundle / "final.tar").open("ab") as output:
        output.write(b"truncated transfer retry")
    with pytest.raises(ValueError, match="manifest"):
        artifacts.materialize_checkpoint(bundle, tmp_path / "corrupt")
    assert not (tmp_path / "corrupt").exists()


def test_publish_after_interruption(tmp_path, monkeypatch):
    destination = tmp_path / "store"
    payload = tmp_path / "payload"
    payload.write_text("suite results\n")

    def interrupted(_source, target):
        target.write_text("suite")
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(artifacts.shutil, "copyfile", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            artifacts.publish_files(destination, {"suite.jsonl": payload}, {})
    assert not (destination / "manifest.json").exists()
    artifacts.publish_files(destination, {"suite.jsonl": payload}, {"seed": 17})
    assert artifacts.verified_manifest(destination)["metadata"] == {"seed": 17}
    assert (destination / "suite.jsonl").read_bytes() == payload.read_bytes()
    with pytest.raises(FileExistsError):
        artifacts.publish_files(destination, {"suite.jsonl": payload}, {})


def test_archive_rejects_escaping_link(tmp_path):
    source = tmp_path / "bad.tar"
    with tarfile.open(source, "w") as tar:
        entry = tarfile.TarInfo("checkpoint/adapter_config.json")
        entry.type = tarfile.SYMTYPE
        entry.linkname = "../../outside"
        tar.addfile(entry)
    with pytest.raises(ValueError, match="archive member"):
        artifacts.materialize_checkpoint(source, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_import_origin_verified_before_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "import_module", lambda _: SimpleNamespace(__file__=str(tmp_path / "halo.py")))
    monkeypatch.setattr(worker, "train", lambda _: pytest.fail("trainer was called"))
    with pytest.raises(RuntimeError, match="extracted checkout"):
        worker.main(["sft", "--run", "x", "--arm", "B"])


@pytest.mark.parametrize(("value", "expected"), [("0:12", (0, 12)), ("12:204", (12, 204))])
def test_rollout_range_defaults(mounts, value, expected):
    args = worker.parse_args(["rollout", *mounts, "--arm", "B", "--range", value])
    assert args.range == expected
    assert (args.samples, args.seed, args.temperature, args.top_p) == (6, 42, 0.7, 0.95)
    assert (args.split, args.batch_size, args.max_new_tokens) == ("grpo", 12, 3072)


@pytest.mark.parametrize("value", ["12:12", "204:12", ":-1", "-1:2", "all", "1:2:3"])
def test_invalid_rollout_range(mounts, value):
    with pytest.raises(SystemExit):
        worker.parse_args(["rollout", *mounts, "--arm", "B", f"--range={value}"])
