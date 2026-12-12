"""Offline worker preflight, input pins and artifact publication."""

import json
from itertools import chain
from unittest.mock import Mock

import pytest
from transformers import AutoTokenizer

from competition.broadsheet.scripts import run_cohort3_dpo_worker as worker

full, dpo, stage2 = worker.full, worker.dpo, worker.stage2


@pytest.fixture
def local_run(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    config = full.json_bytes({"base_model_name_or_path": full.MODEL, "revision": full.REVISION})
    (parent / "adapter_config.json").write_bytes(config)
    (parent / "adapter_model.safetensors").write_bytes(b"fixture weights")
    design = {
        "schema": 5,
        "dtype": "bfloat16",
        "use_grouped_gemm": True,
        "base_model": full.MODEL,
        "base_revision": full.REVISION,
        "adapter_weights_sha256": full.sha256(b"fixture weights"),
        "adapter_config_sha256": full.sha256(config),
    }
    design_path = parent / "router_design.json"
    design_path.write_bytes(full.json_bytes(design))
    monkeypatch.setattr(worker, "PARENT_SHA", full.file_sha(design_path))
    stage_dir = tmp_path / "sft"
    stage_dir.mkdir()
    for name in ("stage_report.json", *full.TRAIN_FILES):
        (stage_dir / name).write_bytes(b"fixture SFT stage")
    snapshot = tmp_path / "cache" / full.SNAPSHOT_PATH
    snapshot.mkdir(parents=True)

    def data(name, rows):
        path = tmp_path / name
        path.write_bytes(full.jsonl_bytes(rows))
        return path, full.file_sha(path)

    pairs, pairs_sha = data("pairs.jsonl", [{"id": "pair", "prompt_messages": [], "weight": 1.25}])
    replay, replay_sha = data("replay.jsonl", [{"id": "replay", "messages": []}])
    sheets, sheets_sha = data("sheets.jsonl", [{"id": f"sheet-{i}", "source": "held sheet"} for i in range(48)])
    retention, retention_sha = data("retention.jsonl", [{"id": f"holdout-{i}"} for i in range(200)])
    monkeypatch.setattr(stage2, "PAIRS_SHA", pairs_sha)
    monkeypatch.setattr(stage2, "REHEARSAL_SHA", replay_sha)
    monkeypatch.setattr(stage2, "PAIR_COUNT", 1)
    monkeypatch.setattr(stage2, "REHEARSAL_COUNT", 1)
    monkeypatch.setattr(worker, "SHEETS_SHA", sheets_sha)
    monkeypatch.setattr(worker.cohort, "RETENTION_SHA", retention_sha)
    monkeypatch.setattr(worker.cohort.suite, "SHEETS_SHA", sheets_sha)
    monkeypatch.setattr(worker.cohort.suite, "RETENTION_SHA", retention_sha)
    held = tuple({row["id"]: row for row in full.rows_from(p.read_bytes())} for p in (sheets, retention))
    monkeypatch.setattr(worker.cohort, "read_eval", Mock(return_value=held))
    monkeypatch.setattr(worker.cohort, "validate_stage", Mock(return_value=([], {"documents": 538})))
    monkeypatch.setattr(full, "verify_halo_source", Mock())
    monkeypatch.setattr(full, "verify_snapshot", Mock(return_value={}))
    monkeypatch.setattr(full, "parameter_counts", Mock(return_value={"total": 30_712_980}))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", Mock())
    monkeypatch.setattr(dpo, "encode_pairs", Mock(return_value=[(dpo.Side([1, 2], [1]), dpo.Side([1, 3], [1]))]))
    monkeypatch.setattr(dpo, "encode_rehearsal", Mock(return_value=[dpo.Side([1, 4, 2], [1, 2])]))
    return [
        "--parent-adapter-dir",
        str(parent),
        "--sft-stage-dir",
        str(stage_dir),
        "--pairs-jsonl",
        str(pairs),
        "--rehearsal-jsonl",
        str(replay),
        "--tersheet-eval",
        str(sheets),
        "--retention",
        str(retention),
        "--snapshot",
        str(snapshot),
        "--out-dir",
        str(tmp_path / "output"),
        "--scratch-dir",
        str(tmp_path),
    ]


def test_offline_dry_run(tmp_path, local_run, monkeypatch, capsys):
    monkeypatch.setattr(worker, "train_worker", Mock(side_effect=AssertionError("unexpected GPU path")))
    worker.main(["--preflight", *local_run])
    plan = json.loads(capsys.readouterr().out)
    assert plan["arm"] == full.G64_SUBPASS_L11.name
    assert (plan["pairs"], plan["rehearsal_rows"], plan["steps_per_epoch"]) == (1, 1, 1)
    assert (plan["epochs"], plan["beta"], plan["rehearsal_nll_weight"]) == (2, 0.1, 0.25)
    assert plan["sft_stage_documents"] == 538
    assert (plan["preference_sides"], plan["longest_side"], plan["longest_rehearsal"]) == (2, 2, 3)
    assert str(tmp_path) not in json.dumps(plan)
    assert not (tmp_path / "output").exists()
    full.verify_halo_source.assert_called_once()
    worker.cohort.validate_stage.assert_called_once()
    assert AutoTokenizer.from_pretrained.call_args.kwargs == {"local_files_only": True, "trust_remote_code": False}

    changed = tmp_path / "pairs.jsonl"
    changed.write_bytes(changed.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Frozen input SHA-256"):
        worker.main(["--preflight", *local_run])


def test_parent_checks(tmp_path, local_run):
    parent = tmp_path / "parent"
    design_path = parent / "router_design.json"
    design = json.loads(design_path.read_bytes())
    design_path.write_bytes(full.json_bytes({**design, "schema": 4}))
    with pytest.raises(ValueError, match="Parent router_design.json SHA-256"):
        worker.main(["--preflight", *local_run])
    with pytest.raises(ValueError, match="Wrong parent schema"):
        worker.main(["--preflight", *local_run, "--parent-sha256", full.file_sha(design_path)])
    design_path.write_bytes(full.json_bytes(design))
    weights = parent / "adapter_model.safetensors"
    weights.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Parent SHA-256.*adapter_model"):
        worker.main(["--preflight", *local_run])
    weights.write_bytes(b"fixture weights")
    (tmp_path / "COMPLETE.json").write_bytes(full.json_bytes({"sha256": {"parent/router_design.json": "a" * 64}}))
    with pytest.raises(ValueError, match="Parent receipt differs"):
        worker.main(["--preflight", *local_run])


def test_stage2_balanced_batches():
    for size, widths in ((90, [3] * 2 + [4] * 21), (241, [10] * 12 + [11] * 11)):
        items = list(reversed(range(size)))
        batches = list(dpo.balanced_batches(items, 23))
        assert list(chain.from_iterable(batches)) == items
        assert sorted(map(len, batches)) == widths


@pytest.mark.parametrize("fail_copy", [False, True])
def test_publish_complete_only_after_checkpoints(tmp_path, monkeypatch, local_run, fail_copy):
    out = tmp_path / "output"

    def train(parent, arm, snapshot, pairs, rehearsal, rows, plan, scratch, artifacts, deadline):
        assert parent == scratch / "parent"
        assert scratch.parent == tmp_path
        assert parent != tmp_path / "parent"
        assert {path.name for path in parent.iterdir()} == {"router_design.json", *worker.PARENT_FILES}
        assert (parent / "adapter_model.safetensors").read_bytes() == b"fixture weights"
        assert arm == full.G64_SUBPASS_L11
        assert snapshot == tmp_path / "cache" / full.SNAPSHOT_PATH
        assert pairs == dpo.encode_pairs.return_value
        assert rehearsal == dpo.encode_rehearsal.return_value
        assert [row["id"] for row in rows] == ["pair"]
        assert (plan["beta"], plan["learning_rate"], plan["gate_lr_mult"], plan["alpha_lr_mult"]) == (0.3, 1e-5, 2, 3)
        assert plan["rehearsal_nll_weight"] == 0.5
        for epoch in range(1, 3):
            source = scratch / str(epoch)
            source.mkdir()
            (source / "adapter_model.safetensors").write_bytes(bytes([epoch]))
            artifacts.write(f"dpo_history_epoch_{epoch}.jsonl", full.jsonl_bytes([{"epoch": epoch}]))
            artifacts.checkpoint(f"checkpoint-epoch-{epoch}", source)
            assert not (out / "COMPLETE.json").exists()
        artifacts.checkpoint("adapter", source)
        return {"peak_allocated_bytes": 0, "peak_reserved_bytes": 0}

    monkeypatch.setattr(worker, "train_worker", train)
    args = [
        *local_run,
        "--beta",
        "0.3",
        "--lr",
        "1e-5",
        "--gate-lr-mult",
        "2",
        "--alpha-lr-mult",
        "3",
        "--rehearsal-weight",
        "0.5",
    ]
    if fail_copy:
        copytree = full.shutil.copytree

        def corrupt(source, target, *args, **kwargs):
            copied = copytree(source, target, *args, **kwargs)
            weights = target / "adapter_model.safetensors"
            if weights.is_file():
                weights.write_bytes(b"corrupt checkpoint")
            return copied

        monkeypatch.setattr(full.shutil, "copytree", corrupt)
        with pytest.raises(ValueError, match="checkpoint|Checkpoint"):
            worker.main(args)
        assert not (out / "COMPLETE.json").exists()
        return
    worker.main(args)
    assert (out / "adapter/adapter_model.safetensors").read_bytes() == b"\x02"
    assert json.loads((out / "dpo_metrics.json").read_bytes())["steps"] == [{"epoch": 1}, {"epoch": 2}]
    assert json.loads((out / "COMPLETE.json").read_bytes())["sha256"] == {
        str(path.relative_to(out)): full.file_sha(path)
        for path in out.rglob("*")
        if path.is_file() and path.name != "COMPLETE.json"
    }
    with pytest.raises(ValueError, match="fresh output directory"):
        worker.main(args)


def test_parent_copy_is_verified_before_training(tmp_path, monkeypatch, local_run):
    copyfile = worker.shutil.copyfile

    def corrupt(source, target):
        copyfile(source, target)
        if target.name == "adapter_model.safetensors":
            target.write_bytes(b"corrupt copy")

    monkeypatch.setattr(worker.shutil, "copyfile", corrupt)
    monkeypatch.setattr(worker, "train_worker", Mock(side_effect=AssertionError("unexpected GPU path")))
    with pytest.raises(ValueError, match="Parent SHA-256 mismatch"):
        worker.main(local_run)
    assert not (tmp_path / "output").exists()
