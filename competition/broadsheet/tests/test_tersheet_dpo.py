"""Stage-2 encoding and optimizer checks on CPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from competition.broadsheet.loop_adapter import load_adapter_view, read_loop_adapter
from competition.broadsheet.scripts import eval_cohort3_suite as suite
from competition.broadsheet.scripts import run_tersheet_dpo as dpo
from competition.broadsheet.scripts import run_tersheet_v3_full as full
from competition.broadsheet.tests.test_tersheet_v3_full_runner import pristine  # noqa: F401
from tests.common.tiny_models import word_level_tokenizer

INVOKE = "<|content_invoke_tool_json|>"


@pytest.fixture
def chat_tokenizer():
    tokenizer = word_level_tokenizer(("question", "yes", "no", "thinking", "north", "south"))
    tokenizer.add_special_tokens({"additional_special_tokens": [dpo.MODEL_ROLE, dpo.TEXT, INVOKE]})
    tokenizer.chat_template = (
        "{% for m in messages %}{% if m.role == 'assistant' %}"
        "{% generation %}<|message_model|>"
        "{% if m.tool_calls %}{% for call in m.tool_calls %}"
        "<|content_invoke_tool_json|>{{ call.function.arguments.place }}"
        "{% endfor %}{% else %}<|content_text|>{{ m.content }}{% endif %}"
        "{{ eos_token }}{% endgeneration %}{% else %}{{ m.content }}{% endif %}{% endfor %}"
    )
    return tokenizer


def test_native_pair_scores_channel_and_exact_sample(chat_tokenizer):
    tokenizer = chat_tokenizer
    prompt = [{"role": "user", "content": "question"}]
    calls = [
        {"function": {"name": "read", "arguments": '{"place":"north"}'}},
        {"function": {"name": "read", "arguments": {"place": "south"}}},
    ]
    sampled = tokenizer.encode(f"thinking{dpo.TEXT}no{tokenizer.eos_token}", add_special_tokens=False)
    rejected_text = tokenizer.decode(sampled[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    row = {
        "id": "native",
        "prompt_messages": prompt,
        "tools": [{"type": "function", "function": {"name": "read"}}],
        "chosen_message": {"role": "assistant", "content": None, "tool_calls": calls},
        "rejected_token_ids": sampled,
        "rejected_text": rejected_text,
        "reason": ["call_missing"],
    }
    (prefix,) = suite.prepare(tokenizer, {"native": {**row, "messages": prompt}})
    ((chosen, rejected),) = dpo.encode_pairs(tokenizer, [row])
    offset = len(prefix.input_ids)
    for side in (chosen, rejected):
        assert side.ids[:offset] == prefix.input_ids
        assert side.targets == range(offset, len(side.ids))
    assert chosen.ids[offset:] == tokenizer.encode(
        f"{INVOKE}north{INVOKE}south{tokenizer.eos_token}", add_special_tokens=False
    )
    assert rejected.ids[offset:] == sampled
    assert isinstance(calls[0]["function"]["arguments"], str)
    with pytest.raises(ValueError, match="Raw rollout/token mismatch"):
        dpo.encode_tool_pair(tokenizer, {**row, "rejected_text": ""})


def test_sheet_pair_excludes_text_channel_and_prompt(chat_tokenizer):
    row = {
        "id": "sheet",
        "prompt_messages": [{"role": "user", "content": "question"}],
        "chosen_text": "yes",
        "rejected_text": "no",
        "reason": ["invalid_sheet"],
    }
    (prompt,) = suite.prepare(chat_tokenizer, {"sheet": {**row, "messages": row["prompt_messages"]}})
    ((chosen, rejected),) = dpo.encode_pairs(chat_tokenizer, [row])
    for answer, side in (("yes", chosen), ("no", rejected)):
        assert side.ids[: len(prompt.input_ids)] == prompt.input_ids
        assert [side.ids[i] for i in side.targets] == [
            chat_tokenizer.convert_tokens_to_ids(answer),
            chat_tokenizer.eos_token_id,
        ]


def test_exact_weighted_one_side_gradients(pristine, monkeypatch, tmp_path):  # noqa: F811
    base, tokenizer = pristine
    runtime = {"dtype": torch.float32, "use_grouped_gemm": False}
    arm = full.G64_SUBPASS_L11
    parent = full.fresh_adapter_view(base, arm, **runtime)
    rng = torch.Generator().manual_seed(52)
    with torch.no_grad():
        for param in (param for param in parent.parameters() if param.requires_grad):
            param.add_(0.01 * torch.randn(param.shape, generator=rng))
    full.save_adapter(parent, tokenizer, tmp_path / "parent")
    model = full.resume_adapter_view(base, arm, tmp_path / "parent", **runtime)
    diagnostics = dpo.subpass_diagnostics(model)
    assert torch.as_tensor(diagnostics["middle_pass_alpha"]).shape == (2, 2)
    assert all(min(stats["subpass_slope_up_l2"]) > 0 for stats in diagnostics["layers"].values())
    params = {name: param for name, param in model.named_parameters() if param.requires_grad}
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pair = (dpo.Side([3, 12, 15, 8, 19, 2], range(2, 6)), dpo.Side([3, 12, 8, 11, 2], range(2, 5)))
    ref = (-14.0, -9.0)
    scale, weight = 1 / 3, 1.75
    # Independent oracle: both policy graphs, shifted target gather and one autograd loss.
    scores = []
    for side in pair:
        ids = torch.tensor([side.ids])
        logits = model(input_ids=ids, use_cache=False).logits[0, :-1].log_softmax(-1)
        scores.append(logits.gather(1, ids[0, 1:, None]).flatten()[1:].sum())
    c, r = scores
    loss = -F.logsigmoid(dpo.BETA * ((c - ref[0]) - (r - ref[1]))) - dpo.CHOSEN_NLL * c / 4
    (loss * scale * weight).backward()
    expected = {name: param.grad.clone() for name, param in params.items()}
    model.zero_grad(set_to_none=True)
    events = []
    original = dpo.logprob

    def traced(policy, side):
        score = original(policy, side)
        label = "chosen" if side is pair[0] else "rejected"
        events.append((label, "forward" if score.requires_grad else "no_grad"))
        if score.requires_grad:
            score.register_hook(lambda _: events.append((label, "backward")))
        return score

    monkeypatch.setattr(dpo, "logprob", traced)
    dpo_loss, margin = dpo.backward_pair(model, pair, ref, scale, weight)
    assert margin == pytest.approx(dpo.BETA * ((c.item() - ref[0]) - (r.item() - ref[1])), abs=1e-5)
    assert dpo_loss == pytest.approx(-weight * F.logsigmoid(torch.tensor(margin)).item())
    assert events == [
        ("chosen", "no_grad"),
        ("rejected", "no_grad"),
        ("chosen", "forward"),
        ("chosen", "backward"),
        ("rejected", "forward"),
        ("rejected", "backward"),
    ]
    for name, param in params.items():
        torch.testing.assert_close(param.grad, expected[name], atol=1e-5, rtol=0, msg=name)
    for marker in (
        "middle_pass_alpha",
        "subpass_slope_up",
        ".irou.refine.",
        "sink_offset",
        "sink_to_router",
        "lora_A",
        "lora_B",
    ):
        assert any(marker in name and value.count_nonzero() for name, value in expected.items()), marker


def test_training_caches_parent_and_reloads_epoch_checkpoints(pristine, tmp_path):  # noqa: F811
    base, tokenizer = pristine
    runtime = {"dtype": torch.float32, "use_grouped_gemm": False}
    arm = full.G64_SUBPASS_L11
    parent = full.fresh_adapter_view(base, arm, **runtime)
    full.save_adapter(parent, tokenizer, tmp_path / "parent")
    model = full.resume_adapter_view(base, arm, tmp_path / "parent", **runtime)
    pair = (dpo.Side([1, 3, 7, 2], range(2, 4)), dpo.Side([1, 3, 9, 2], range(2, 4)))
    rehearsal = dpo.Side([4, 3, 5, 8, 2], [1, 3, 4])
    with torch.no_grad():
        before = [dpo.logprob(model, side).item() for side in pair]
    plan = {
        "grad_accum": 4,
        "epochs": 2,
        "learning_rate": 5e-6,
        "alpha_lr_mult": 4,
        "gate_lr_mult": 2,
        "rehearsal_nll_weight": 0.25,
        "beta": dpo.BETA,
    }
    artifacts = full.Artifacts(tmp_path / "run")
    dpo.train(model, tokenizer, [pair], [rehearsal], [{"id": "tiny"}], plan, tmp_path, artifacts, float("inf"))
    (receipt,) = full.rows_from((artifacts.dest / "reference_logprobs.jsonl").read_bytes())
    assert [receipt["chosen"], receipt["rejected"]] == pytest.approx(before)
    for epoch in (1, 2):
        spec = read_loop_adapter(artifacts.dest / f"checkpoint-epoch-{epoch}")
        assert spec.manifest["schema"] == 5
        restored = load_adapter_view(base, spec, **runtime)
        with torch.no_grad():
            after = [dpo.logprob(restored, side).item() for side in pair]
        assert after != before
        before = after
    assert (artifacts.dest / "adapter/router_design.json").read_bytes() == (
        artifacts.dest / "checkpoint-epoch-2/router_design.json"
    ).read_bytes()


def test_uneven_accumulation_matches_full_epoch_gradient(monkeypatch, tmp_path):
    model = torch.nn.Module()
    model.scores = torch.nn.Parameter(torch.linspace(-4, -1, 180).reshape(90, 2))
    model.gradient_checkpointing_enable = Mock()
    monkeypatch.setattr(dpo, "logprob", lambda model, side: model.scores[side.ids[0], side.ids[1]])
    pairs = [(dpo.Side([i, 0, 0], [1, 2]), dpo.Side([i, 1], [1])) for i in range(90)]
    weights = torch.linspace(0.5, 1.5, 90)
    rows = [{"id": str(i), "weight": weight.item()} for i, weight in enumerate(weights)]
    chosen, rejected = model.scores.unbind(dim=1)
    margin = dpo.BETA * ((chosen - chosen.detach()) - (rejected - rejected.detach()))
    objective = (-F.logsigmoid(margin) - dpo.CHOSEN_NLL * chosen / 2) * weights
    (expected,) = torch.autograd.grad(objective.mean(), model.scores)

    captured = []
    monkeypatch.setattr(
        torch.nn.utils, "clip_grad_norm_", lambda *args, **kwargs: captured.append(model.scores.grad.clone())
    )
    monkeypatch.setattr(full, "save_adapter", lambda *args: None)
    artifacts = full.Artifacts(tmp_path / "balanced")
    plan = {
        "learning_rate": 0,
        "gate_lr_mult": 1,
        "alpha_lr_mult": 1,
        "grad_accum": 4,
        "epochs": 1,
        "rehearsal_nll_weight": 0,
        "beta": dpo.BETA,
    }
    dpo.train(model, None, pairs, [], rows, plan, tmp_path, artifacts, float("inf"))
    gradients = torch.stack(captured)
    assert sorted(gradients[:, :, 0].count_nonzero(dim=1).tolist()) == [3] * 2 + [4] * 21
    torch.testing.assert_close(gradients.mean(dim=0), expected, rtol=0, atol=1e-9)


def test_all_rehearsal_masks_contribute_to_dpo_step(chat_tokenizer, monkeypatch, tmp_path):
    n_rows = 241
    rows = [
        {
            "id": str(i),
            "tools": [],
            "messages": [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "yes" if i % 2 else "no"},
            ],
        }
        for i in range(n_rows)
    ]
    replay = dpo.encode_rehearsal(chat_tokenizer, rows)
    assert len(replay) == n_rows
    assert all(side.targets == [1, 2, 3, 4] for side in replay)

    class Policy(torch.nn.Module):
        device = torch.device("cpu")

        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(torch.zeros(len(chat_tokenizer), len(chat_tokenizer)))

        def gradient_checkpointing_enable(self, **kwargs):
            pass

        def forward(self, input_ids, logits_to_keep, use_cache):
            return SimpleNamespace(logits=self.table[input_ids[:, logits_to_keep]])

    model = Policy()
    pair = (dpo.Side([1, 2, 3], [2]), dpo.Side([1, 2, 4], [2]))
    expected = sum(-0.25 * dpo.logprob(model, side) / (n_rows * len(side.targets)) for side in replay)
    (grad,) = torch.autograd.grad(expected, model.table)
    captured = []
    clip = torch.nn.utils.clip_grad_norm_

    def check_gradient(parameters, *args, **kwargs):
        captured.append(model.table.grad.clone())
        return clip(parameters, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", check_gradient)
    monkeypatch.setattr(full, "save_adapter", lambda *args: None)
    artifacts = full.Artifacts(tmp_path / "replay")
    plan = {
        "learning_rate": 5e-6,
        "gate_lr_mult": 1,
        "alpha_lr_mult": 1,
        "grad_accum": 4,
        "epochs": 1,
        "rehearsal_nll_weight": 0.25,
        "beta": dpo.BETA,
    }
    dpo.train(
        model,
        chat_tokenizer,
        [pair],
        replay,
        [{"id": "single", "weight": 0.0}],
        plan,
        tmp_path,
        artifacts,
        float("inf"),
    )
    assert len(captured) == 1 and grad.count_nonzero()
    torch.testing.assert_close(captured[0], grad, rtol=0, atol=1e-8)
