"""Exercise the offline CLI, batch replay and CPU Mini generation with and without hooks."""

import hashlib
import json
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch
from transformers import GenerationConfig

from competition.broadsheet import loop_adapter
from competition.broadsheet.scripts import eval_cohort3_suite as suite
from competition.broadsheet.scripts import eval_prompts
from competition.broadsheet.tests.test_routing_telemetry import tiny_mini as tiny_mini
from tests.common.tiny_models import word_level_tokenizer


@pytest.mark.parametrize("sheets,size,width", [(True, None, 16), (False, None, 32), (False, 3, 3)])
def test_batch_partition_order_and_seeds(monkeypatch, capsys, sheets, size, width):
    prompts = [suite.Input(str(i), [1] * ((i * 5) % 9 + 1), i % 2 == 0) for i in range(69)]
    calls = []

    def decode(model, tokenizer, batch, *, limit, decoding):
        native = batch[0].native
        assert tokenizer.padding_side == "left"
        assert decoding["eos_token_id"] == ([99] if native else [42])
        assert all(p.native == native for p in batch)
        calls.append([p.item_id for p in batch])
        digest = hashlib.sha256(f"17:{len(calls)}:{batch[0].item_id}".encode()).digest()
        assert torch.initial_seed() == int.from_bytes(digest[:8], "big")
        return 0, [
            (
                suite.TEXT + p.item_id + suite.standard.END if native else p.item_id,
                [int(p.item_id)],
                99 if native else None,
            )
            for p in batch
        ]

    monkeypatch.setattr(eval_prompts, "generate_batch", decode)
    monkeypatch.setattr(eval_prompts, "decoding_options", lambda *a, **kw: {"eos_token_id": [42]})
    tokenizer = Mock(unk_token_id=0, padding_side="right")
    tokenizer.convert_tokens_to_ids.return_value = 99
    rows, monitor = suite.generate(
        None, tokenizer, prompts, sheets=sheets, batch_size=size, seed=17, temperature=0.7, limit=2, telemetry=False
    )
    expected = []
    for native in (False, True):
        ordered = sorted((p for p in prompts if p.native == native), key=lambda p: len(p.input_ids))
        expected.extend([p.item_id for p in ordered[i : i + width]] for i in range(0, len(ordered), width))
    assert calls == expected and monitor is None
    for row, p in zip(rows, prompts, strict=True):
        assert row == {
            "id": p.item_id,
            "token_ids": [int(p.item_id)],
            "finish_reason": "eos" if p.native else "length",
            "completion" if sheets else "response": {"role": "assistant", "content": p.item_id}
            if p.native
            else p.item_id,
        }
    assert f"batch {len(calls)}/{len(calls)} (69/69) elapsed=" in capsys.readouterr().err


def test_checkpoint_resumes_batches_with_original_seeds_and_order(tmp_path, monkeypatch, capsys):
    prompts = [suite.Input(str(i), [1] * (8 - i), i % 2 == 0) for i in range(8)]
    options = {"sheets": False, "seed": 42, "temperature": 0.7, "limit": 2, "batch_size": 2}
    tokenizer = Mock(unk_token_id=0)
    tokenizer.convert_tokens_to_ids.return_value = 99
    checkpoint = tmp_path / "retention.partial.jsonl"
    calls = []
    interrupt_at = None

    def decode(model, tokenizer, batch, **kwargs):
        ids = [p.item_id for p in batch]
        if len(calls) == interrupt_at:
            assert [row["id"] for _, row in suite.general.read_jsonl(checkpoint)] == [
                item for previous in calls for item in previous
            ]
            raise TimeoutError("interrupted generation")
        calls.append(ids)
        return 0, [(f"{p.item_id}é", torch.randint(0, 1000, (2,)).tolist(), None) for p in batch]

    monkeypatch.setattr(eval_prompts, "generate_batch", decode)
    monkeypatch.setattr(eval_prompts, "decoding_options", lambda *a, **kw: {})
    monkeypatch.setattr(suite, "telemetry_context", lambda model: nullcontext())
    monkeypatch.setattr(suite, "snapshot", lambda monitor: {"batches_seen": len(calls)})
    expected, _ = suite.generate(None, tokenizer, prompts, telemetry=False, **options)
    schedule = calls.copy()
    calls.clear()
    interrupt_at = 2
    with pytest.raises(TimeoutError, match="interrupted generation"):
        suite.generate(None, tokenizer, prompts, telemetry=False, checkpoint_path=checkpoint, **options)
    saved = checkpoint.read_bytes()
    assert len(saved.splitlines()) == 4
    assert calls == schedule[:2]

    calls.clear()
    interrupt_at = None
    rows, routing = suite.generate(None, tokenizer, prompts, telemetry=True, checkpoint_path=checkpoint, **options)
    assert calls == schedule[2:]
    assert rows == expected and [row["id"] for row in rows] == [p.item_id for p in prompts]
    assert routing == {"batches_seen": 2, "batch_coverage": {"new": 2, "total": 4}}
    assert "routing telemetry covers only newly run batches" in capsys.readouterr().err
    assert checkpoint.read_bytes().startswith(saved)
    assert len(checkpoint.read_bytes().splitlines()) == len(prompts)
    assert list(tmp_path.iterdir()) == [checkpoint]

    calls.clear()
    resumed, routing = suite.generate(None, tokenizer, prompts, telemetry=True, checkpoint_path=checkpoint, **options)
    assert resumed == expected and not calls
    assert routing["batch_coverage"] == {"new": 0, "total": 4}


def test_seeded_driver_identity_and_reports(tiny_mini, tmp_path, monkeypatch):  # noqa: F811 -- pytest fixture
    # Fill the fixture vocab so differences in sampled IDs cannot collapse to an
    # empty decoded string. The additional wire tokens stay within its 512 rows.
    tokenizer = word_level_tokenizer([f"word{i}" for i in range(485)])
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                suite.MODEL_ROLE,
                suite.TEXT,
                suite.standard.END,
                suite.END_TURN,
                suite.standard.INVOKE,
                "<|endoftext|>",
            ]
        }
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m.content }} {% endfor %}{% if tools %}{{ tools[0].function.name }}{% endif %}"
    )
    monkeypatch.setattr(tiny_mini, "generation_config", GenerationConfig(eos_token_id=2))
    monkeypatch.setattr(loop_adapter, "load_pristine_base", lambda *args, **kwargs: (tiny_mini, tokenizer))
    # Decoded fixture tokens cannot render a sheet. The separate scorer tests use real PDFs.
    monkeypatch.setattr(suite, "pinned_renderer", lambda *args: nullcontext((None, None, {})))
    sheet_path = tmp_path / "sheet.jsonl"
    sheet_path.write_text(json.dumps({"id": "short", "messages": [{"role": "user", "content": "word1"}]}) + "\n")
    messages = [{"role": "user", "content": "word2 word3"}]
    graders = {
        "gk": {"answer": "B"},
        "math": {"answer": "12"},
        "tool": {"answer": "UNAVAILABLE"},
        "if": {"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
    }
    rows = [{"id": skill, "skill": skill, "messages": messages, "grader": grader} for skill, grader in graders.items()]
    retention_path = tmp_path / "retention.jsonl"
    retention_path.write_bytes(suite.jsonl_bytes(rows))
    for mode in ("on", "off"):
        suite.main(
            [
                "--tersheet",
                str(sheet_path),
                "--retention",
                str(retention_path),
                "--font-dir",
                str(tmp_path),
                "--seeds",
                "17",
                "42",
                "73",
                "--tersheet-limit",
                "2",
                "--retention-limit",
                "2",
                "--out-dir",
                str(tmp_path / mode),
                "--device",
                "cpu",
                "--telemetry" if mode == "on" else "--no-telemetry",
            ]
        )
    on, off = (tmp_path / name for name in ("on", "off"))
    summary, control = (json.loads((p / "summary.json").read_bytes()) for p in (on, off))
    assert len(summary["runs"]) == 3 and summary["seeds"] == [17, 42, 73]
    assert summary["across_seeds"]["stock"]["retention_responses"] == 12
    assert summary["across_seeds"]["stock"]["sheet_responses"] == 3
    seeded_outputs = set()
    for seed in summary["seeds"]:
        directory = f"stock/seed-{seed}"
        run = summary["runs"][directory]
        assert run["tersheet"]["grade"]["total"] == 1
        assert run[suite.RETENTION]["grade"]["overall"]["total"] == 4
        totals = {}
        for name in ("tersheet", suite.RETENTION):
            files = run[name]
            assert files["grade"] == control["runs"][directory][name]["grade"]
            preds = (on / directory / files["predictions"]).read_bytes()
            assert preds == (off / directory / files["predictions"]).read_bytes()
            assert control["runs"][directory][name]["telemetry"] is None
            if name == suite.RETENTION:
                seeded_outputs.add(preds)
            data = json.loads((on / directory / files["telemetry"]).read_bytes())
            counts = torch.tensor(data["counts"])
            assert counts.shape == (24, 5, 128) and data["top_k"] == 8
            total = int(counts[0].sum())
            totals[name] = total
            assert total > 0 and (counts[:6, 0].sum(-1) == total).all()
            assert not counts[:6, 1:].any() and not counts[18:, 1:].any()
            assert data["cache_offsets"] == [0, 18, None, None, 30]
            assert (counts[6:18, [0, 1, 4]].sum(-1) == total).all()
            assert all(v is None for v in (*data["irou"].values(), *data["sink_mass"].values()))
        assert totals[suite.RETENTION] > totals["tersheet"]
    assert len(seeded_outputs) == 3


def test_pluggable_raw_and_chat_inputs(tmp_path):
    path = tmp_path / "sheet.jsonl"
    path.write_text('{"id":"example","source":"Example source","title":"A"}\n')
    raw = suite.load_sheets(path, "Contract")
    messages = [
        {"role": "system", "content": "Contract"},
        {"role": "user", "content": "Source: Wikipedia, A\n\nExample source"},
    ]
    assert raw["example"]["messages"] == messages
    path.write_bytes(suite.jsonl_bytes([{"id": "example", "messages": messages}]))
    assert suite.load_sheets(path, "")["example"]["messages"] == messages
    path.write_bytes(path.read_bytes() * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        suite.load_sheets(path, "")
