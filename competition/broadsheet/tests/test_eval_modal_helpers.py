"""CPU checks for evaluating Inkling checkpoints against one resident base."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from competition.broadsheet import loop_adapter
from competition.broadsheet.scripts.eval_prompts import canonicalize_messages, generate_rows, prepare_prompts
from halo.checkpoint.format import ADAPTER_SAFETENSORS_FILE
from halo.checkpoint.parallel.adapters import live_adapter_tensors, save_peft_adapters
from tests import test_inkling2_loop_routing as routing
from tests.common.checkpoint_io import save_context
from tests.common.tiny_models import word_level_tokenizer

pytestmark = pytest.mark.cpu
_cpu_model_settings = routing._cpu_model_settings
pristine_checkpoint = routing.pristine_checkpoint


def test_canonicalize_assistant_history():
    nested = {"list": [{"value": False}, 0]}
    messages = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "tool_calls": [
                {"function": {"name": "f", "arguments": arg}} for arg in (json.dumps(nested), nested, "{}")
            ],
        },
        {"role": "assistant", "tool_calls": []},
    ]
    original = deepcopy(messages)
    converted = canonicalize_messages(messages)
    assert [call["function"]["arguments"] for call in converted[1]["tool_calls"]] == [nested, nested, {}]
    assert messages == original
    assert canonicalize_messages([]) == []


@pytest.mark.parametrize("bad", ["", "null", "[1]", "bad json"])
def test_bad_tool_arguments_identify_the_row_before_decode(bad):
    messages = [{"role": "assistant", "tool_calls": [{"function": {"arguments": bad}}]}]
    with pytest.raises(ValueError, match="retention prompt 'broken'"):
        prepare_prompts(word_level_tokenizer(), [{"id": "broken", "messages": messages}], dev=False)


def test_bucketed_predictions_follow_input_order():
    tokenizer = word_level_tokenizer(["a", "b", "c", "d", "e"])
    tokenizer.padding_side = "left"
    tokenizer.chat_template = "{{ messages[0].content }} "
    texts = ["a a a a", "b", "c c c", "d", "e e"]
    items = [{"id": text[0], "messages": [{"role": "user", "content": text}]} for text in texts]
    prompts = prepare_prompts(tokenizer, items, dev=False)
    assert [prompt.item_id for prompt in prompts] == ["b", "d", "e", "c", "a"]
    sizes = []

    def echo(input_ids, attention_mask, **kwargs):
        assert torch.equal(attention_mask, input_ids != tokenizer.pad_token_id)
        first = input_ids.gather(1, attention_mask.argmax(dim=1, keepdim=True))
        sizes.append(tuple(input_ids.shape))
        return torch.cat([input_ids, first, torch.full_like(first, tokenizer.eos_token_id)], dim=1)

    payload = generate_rows(
        SimpleNamespace(generate=echo, device="cpu"),
        tokenizer,
        prompts,
        dev=False,
        batch_size=2,
        limit=2,
        decoding={"eos_token_id": [tokenizer.eos_token_id]},
        label="test",
    )
    assert sizes == [(2, len(prompts[1].input_ids)), (2, len(prompts[3].input_ids)), (1, len(prompts[4].input_ids))]
    assert [json.loads(line) for line in payload.splitlines()] == [
        {"id": text[0], "response": text[0], "finish_reason": "eos"} for text in texts
    ]


def _save_arm(pristine, directory, arm, backend, monkeypatch):
    if arm == "D":
        return routing._train_and_save(pristine, directory, backend, monkeypatch)
    base = routing._load_base(pristine, backend, monkeypatch)
    routing._install(base, arm)
    model = routing._wrap(base, arm).eval()
    routing._perturb(model)
    # Correction biases are saved buffers. Distinct values expose a restore into shared storage.
    with torch.no_grad():
        gate = routing._active(routing._layers(base)[0].mlp.gate)
        gate.e_score_correction_bias[0] += 1 if arm == "B" else -1
    grouped = backend != "native"
    parallelism = routing.make_parallelism_config(world_size=1, gpus_per_node=1, use_grouped_gemm=grouped)
    save_peft_adapters(save_context(model, parallelism, has_ep_layers=grouped), str(directory))
    return model


def _generation(model):
    generated = routing._read_generation(model)
    return generated.sequences, *generated.logits


def _assert_generation(model, expected):
    for actual, reference in zip(_generation(model), expected, strict=True):
        routing._assert_bytes(actual, reference)


@pytest.mark.parametrize("backend", ["native", "grouped-reference"])
def test_resident_views_match_saved_checkpoints_across_arm_switches(
    pristine_checkpoint, tmp_path, monkeypatch, backend
):
    grouped = backend != "native"
    if grouped:
        monkeypatch.setattr(routing.ep_config, "supports_grouped_mm", lambda: True)
    stock = routing._load_base(pristine_checkpoint, backend, monkeypatch).eval()
    expected = {"base": _generation(stock)}
    del stock
    specs = {}
    for arm in ("D", "B", "C_untied"):
        directory = tmp_path / arm
        policy = _save_arm(pristine_checkpoint, directory, arm, backend, monkeypatch)
        expected[arm] = _generation(policy)
        assert not torch.equal(expected[arm][1], expected["base"][1]), arm
        specs[arm] = loop_adapter.read_loop_adapter(directory)
        del policy

    base, _ = loop_adapter.load_pristine_base(
        str(pristine_checkpoint),
        loop_adapter.local_loop_base_identity(str(pristine_checkpoint)),
        device="cpu",
        dtype=torch.float32,
        attn_implementation="eager",
        use_grouped_gemm=grouped,
    )
    base_modules = dict(base.named_modules())
    base_grad_flags = {name: p.requires_grad for name, p in base.named_parameters()}
    expert_name = next(name for name, p in base.named_parameters() if ".mlp." in name and p.ndim == 3)
    expert = base.get_parameter(expert_name)
    first_d = None
    for arm in ("D", "B", "base", "C_untied", "D"):
        if arm == "base":
            _assert_generation(base, expected["base"])
            continue
        view = loop_adapter.load_adapter_view(base, specs[arm], dtype=torch.float32, use_grouped_gemm=grouped)
        tree = view.get_base_model()
        assert tree.get_parameter(expert_name).data_ptr() == expert.data_ptr()
        assert tree.get_parameter(expert_name) is not expert
        assert tree.config is not base.config
        assert tree._forward_hooks is not base._forward_hooks
        original_gate = routing._layers(tree)[0].mlp.gate.original_module
        stock_gate = routing._layers(base)[0].mlp.gate
        assert original_gate.weight.data_ptr() != stock_gate.weight.data_ptr()
        assert original_gate.e_score_correction_bias.data_ptr() != stock_gate.e_score_correction_bias.data_ptr()
        if grouped:
            mlp = routing._layers(tree)[0].mlp
            assert mlp._fused_glu_mul.__self__ is mlp.act_fn
            assert mlp.act_fn is not routing._layers(base)[0].mlp.act_fn
        saved = load_file(tmp_path / arm / ADAPTER_SAFETENSORS_FILE)
        restored = live_adapter_tensors(view)
        assert restored.keys() == saved.keys()
        for name, tensor in restored.items():
            routing._assert_bytes(tensor, saved[name])
        _assert_generation(view, expected[arm])

        assert dict(base.named_modules()) == base_modules
        assert {name: p.requires_grad for name, p in base.named_parameters()} == base_grad_flags
        _assert_generation(base, expected["base"])
        if first_d is None:
            first_d = view
        else:
            previous = {tensor.data_ptr() for tensor in live_adapter_tensors(first_d).values()}
            assert previous.isdisjoint(tensor.data_ptr() for tensor in restored.values())
            _assert_generation(first_d, expected["D"])
