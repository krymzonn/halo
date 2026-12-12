"""CPU checks for the single-command training path."""

import json
import shutil
import tomllib
from pathlib import Path
from unittest.mock import Mock

import pytest

from competition.broadsheet.scripts import run_cohort3_reproduce as launch

full, suite, stage2 = launch.full, launch.suite, launch.stage2


@pytest.mark.parametrize(
    "name,gib,count,valid",
    [
        ("H200", 141, 1, True),
        ("B200", 180, 1, True),
        ("B300", 288, 1, True),
        ("other", 130, 1, True),
        ("H100", 80, 1, False),
        ("H200", 129, 1, False),
        ("B200", 180, 2, False),
        ("none", 0, 0, False),
    ],
)
def test_gpu_capacity(name, gib, count, valid):
    cuda = Mock()
    cuda.device_count.return_value = count
    cuda.get_device_name.return_value = name
    cuda.get_device_properties.return_value.total_memory = gib * 1024**3
    if valid:
        full.verify_training_gpu(cuda)
    else:
        with pytest.raises(ValueError, match="130 GiB|exactly one"):
            full.verify_training_gpu(cuda)


def test_source_pin_without_git(tmp_path, monkeypatch):
    for folder in ("halo", "jinja-templates"):
        shutil.copytree(full.HALO / folder, tmp_path / folder, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("pyproject.toml", "competition/broadsheet/loop_adapter.py"):
        (tmp_path / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(full.HALO / name, tmp_path / name)
    monkeypatch.setattr(full, "HALO", tmp_path)
    monkeypatch.setenv("PATH", "")
    full.verify_halo_source()
    (tmp_path / "halo/__init__.py").write_text("changed")
    with pytest.raises(ValueError, match="Runtime source"):
        full.verify_halo_source()


@pytest.mark.parametrize("pin", ["PAIRS_SHA", "REHEARSAL_SHA"])
def test_training_only_requires_audited_pins(monkeypatch, pin):
    sft = launch.sft
    assert sft.training_holdouts(None, None, sft.STAGE_SHA) == ({}, {})
    with pytest.raises(ValueError, match="both frozen"):
        sft.training_holdouts(None, Path("retention.jsonl"), sft.STAGE_SHA)
    monkeypatch.setattr(stage2, pin, "0" * 64)
    with pytest.raises(ValueError, match="Unaudited release"):
        sft.training_holdouts(None, None, sft.STAGE_SHA)


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    recipe = launch.RECIPE.read_text()
    pins = tomllib.loads(recipe)["sft"]
    (data / "train.jsonl").write_bytes(full.jsonl_bytes([{"id": "train", "messages": []}]))
    (data / "packed_train.jsonl").write_bytes(
        full.jsonl_bytes([{"input_ids": [1, 2], "labels": [-100, 2], "seq_lengths": [2]}])
    )
    stage = {
        "ready": True,
        "pins": {
            "model": full.MODEL,
            "model_revision": full.REVISION,
            "snapshot_sha256": full.SNAPSHOT_SHA,
            "halo_commit": full.STAGE_HALO_COMMIT,
            "prompt_sha256": suite.PROMPT_SHA,
        },
        "halo": {
            "documents": 1,
            "packs": 1,
            "supervised_tokens": 1,
            "assistant_only": True,
            "packing_strategy": "bfd",
            "max_full_tokens": 2,
            "max_seq_length": 12288,
        },
        "sha256": {name: full.file_sha(data / name) for name in full.TRAIN_FILES},
    }
    for name in full.TRAIN_FILES:
        recipe = recipe.replace(pins[f"{Path(name).stem}_sha256"], stage["sha256"][name])
    for key in ("rows", "packs", "supervised_tokens"):
        recipe = recipe.replace(f"{key} = {pins[key]}", f"{key} = 1")
    for owner, key, name, payload in (
        (launch.sft, "STAGE_SHA", "stage_report.json", full.json_bytes(stage)),
        (suite, "SHEETS_SHA", suite.SHEETS_FILE, b'{"id":"sheet","title":"Title","source":"Excerpt"}\n'),
        (
            suite,
            "RETENTION_SHA",
            suite.RETENTION_FILE,
            full.jsonl_bytes(
                {"id": f"{s}-{i}", "skill": s, "messages": [{"role": "user", "content": s}], "grader": {}}
                for s in suite.general.SKILLS
                for i in range(50)
            ),
        ),
        (
            stage2,
            "PAIRS_SHA",
            stage2.PAIRS_NAME,
            full.jsonl_bytes({"id": f"pair-{i}", "prompt_messages": []} for i in range(90)),
        ),
        (
            stage2,
            "REHEARSAL_SHA",
            stage2.REHEARSAL_NAME,
            full.jsonl_bytes({"id": f"replay-{i}", "messages": []} for i in range(241)),
        ),
    ):
        (data / name).write_bytes(payload)
        recipe = recipe.replace(getattr(owner, key), full.sha256(payload))
        monkeypatch.setattr(owner, key, full.sha256(payload))
    monkeypatch.setattr(launch.sft, "RETENTION_SHA", suite.RETENTION_SHA)
    path = tmp_path / "recipe.toml"
    path.write_text(recipe)
    return ["--recipe", str(path), "--data-dir", str(data), "--out-dir", str(tmp_path / "output")]


def test_reproduce_dry_run(tmp_path, bundle, monkeypatch, capsys):
    monkeypatch.setattr(full, "prepare_base_snapshot", pytest.fail)
    monkeypatch.setattr(launch.subprocess, "run", pytest.fail)
    launch.main([*bundle, "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert (plan["pairs"], plan["rehearsal"], plan["dpo_updates"]) == (90, 241, 46)
    assert not (tmp_path / "output").exists()
    recipe = tmp_path / "recipe.toml"
    original = recipe.read_text()
    recipe.write_text(original.replace("epochs = 2", "epochs = 3"))
    with pytest.raises(SystemExit, match="2"):
        launch.main([*bundle, "--dry-run"])
    assert "dpo.epochs" in capsys.readouterr().err
    recipe.write_text(original)
    (tmp_path / "data" / stage2.PAIRS_NAME).write_bytes(b"changed")
    with pytest.raises(SystemExit, match="2"):
        launch.main([*bundle, "--dry-run"])
    assert "SHA-256 mismatch" in capsys.readouterr().err


@pytest.mark.parametrize("corrupt", [False, True])
def test_handoff_requires_new_receipt(tmp_path, bundle, monkeypatch, corrupt):
    out = tmp_path / "output"
    monkeypatch.setattr(full, "prepare_base_snapshot", Mock(return_value=tmp_path / full.SNAPSHOT_PATH))
    stages = []

    def train(cmd, *, cwd, check):
        dest = cmd[cmd.index("--out-dir") + 1]
        stages.append(dest.name)
        artifacts = full.Artifacts(dest)
        design = {
            "schema": 5,
            "base_model": full.MODEL,
            "base_revision": full.REVISION,
            "dtype": "bfloat16",
            "use_grouped_gemm": True,
        }
        for name, key in launch.worker.PARENT_FILES.items():
            artifacts.write(f"adapter/{name}", dest.name.encode())
            design[key] = artifacts.hashes[f"adapter/{name}"]
        artifacts.write("adapter/router_design.json", full.json_bytes(design))
        if dest.name == "sft":
            assert "--train" in cmd and cmd[2] == launch.sft.__name__
            artifacts.write("run.json", b"{}")
            if corrupt:
                artifacts.hashes["adapter/router_design.json"] = launch.worker.PARENT_SHA
        else:
            assert cmd[2] == launch.worker.__name__
            digest = cmd[cmd.index("--parent-sha256") + 1]
            assert digest == full.file_sha(out / "sft/adapter/router_design.json") != launch.worker.PARENT_SHA
            artifacts.write("run.json", full.json_bytes({"parent_sha256": digest}))
            artifacts.write("dpo_metrics.json", full.json_bytes({"training_seconds": 4}))
        artifacts.write("COMPLETE.json", full.json_bytes({"sha256": artifacts.hashes, "training_seconds": 7}))

    monkeypatch.setattr(launch.subprocess, "run", train)
    if corrupt:
        with pytest.raises(SystemExit, match="2"):
            launch.main(bundle)
        assert stages == ["sft"] and not (out / "COMPLETE.json").exists()
    else:
        launch.main(bundle)
        assert stages == ["sft", "dpo"]
        receipt = json.loads((out / "COMPLETE.json").read_bytes())
        assert receipt["adapter_sha256"] == full.file_sha(out / "dpo/adapter/router_design.json")
        timing = json.loads((out / "timing.json").read_bytes())
        assert (timing["sft_training_seconds"], timing["dpo_training_seconds"]) == (7, 4)
