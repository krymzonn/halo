"""CPU acceptance tests for Inkling-2-Mini's pass-conditioned PEFT adapters."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora.layer import Linear as LoraLinear
from safetensors.torch import load_file, save_file
from transformers import Trainer, TrainingArguments
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration
from trl import SFTConfig

from competition.broadsheet.loop_adapter import (
    load_adapter_view,
    load_loop_adapter,
    load_pristine_base,
    local_loop_base_identity,
    read_loop_adapter,
)
from competition.broadsheet.scripts.stage_sft import OUTPUT, build_splits
from halo.checkpoint.format import ADAPTER_CONFIG_FILE, ADAPTER_SAFETENSORS_FILE
from halo.checkpoint.loop_routing import LOOP_ROUTING_MANIFEST_FILE, read_loop_routing_manifest, stamp_loop_routing_run
from halo.checkpoint.parallel.adapters import live_adapter_tensors, restore_adapters, save_peft_adapters
from halo.checkpoint.parallel.optimizer import OptimizerShardStore
from halo.checkpoint.tools.adapter_merge import merge_peft_adapter
from halo.checkpoint.weights_source import LOADED_WEIGHTS_FROM_ATTR
from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.data.collators.factory import select_data_collator
from halo.data.sources.loading import load_dataset_from_source
from halo.distributed.expert_parallel import config as ep_config
from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.entrypoints import model_setup
from halo.entrypoints.script import ScriptContext
from halo.model_loading.dtype import cast_parameters_to_run_dtype
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.parallel.peft_setup import build_peft_config
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_loop_frame import loop_frame
from halo.models.families.inkling2_loop_routing import (
    IterativeRouter,
    LoopPassLinear,
    LoopRouterControl,
    add_loop_delta,
    apply_inkling2_loop_routing,
    irou_diagnostics,
    resolve_inkling2_loop_design,
    resolve_loop_pass,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.moe.family_specs import INKLING2_ATTENTION_LINEARS
from halo.trainers.construction.optimizer_selection import build_optimizer
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.parallelism.mode_setup import ModeSetupMixin
from halo.trainers.sft import DistributedSFTTrainer
from scripts.training.grpo.offline import resolve_initial_adapter_dir
from tests.common.checkpoint_io import load_context, save_context
from tests.common.inkling2 import excite_messages
from tests.common.parallelism import make_parallelism_config, single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model, word_level_tokenizer
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm

pytestmark = pytest.mark.cpu

DEPTH, START, END, PASSES, HIDDEN, EXPERTS, TOP_K = 8, 2, 6, 3, 128, 8, 2
OFFSETS = (0, 6, 10)
READOUT_LAYERS = (4, 5)
BLAP_ARMS = ("E_blap", "E_blap_m2")
BLAP_OPTIONS = {"blap_rank": 8, "blap_late_rank": 16, "blap_late_layers": READOUT_LAYERS}
ARMS = {
    "B": ("off", False, False, None),
    "B_untied": ("off", False, True, None),
    "C": ("pass_bias", False, False, None),
    "C_tied": ("pass_bias", True, False, None),
    "C_untied": ("pass_bias", False, True, None),
    "D": ("message_readout", False, True, READOUT_LAYERS),
    "E_blap": ("blap", False, True, None),
    "E_blap_m2": ("blap_message_readout", False, True, READOUT_LAYERS),
}
ATTENTION_TARGETS = (
    r".*(?:language_model|model)\.layers\.\d+\.self_attn\."
    r"(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
)
BACKENDS = ("native", "grouped", "grouped-reference")


@pytest.fixture(autouse=True, scope="module")
def _cpu_model_settings():
    apply_inkling2_patches()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(previous_threads)


def _tiny(*, composite=True, passes=PASSES, **overrides):
    family = TINY_MOE_VLM_FAMILIES["inkling2_loop"] if composite else TINY_MOE_FAMILIES["inkling2_loop_text"]
    torch.manual_seed(0)
    model = tiny_family_model(family, overrides={"loop_num_passes": passes, **overrides})
    excite_messages(model)
    return model


def _layers(model):
    return backbone_with_layers(model).layers


def _ids(seed=1):
    return torch.randint(3, 500, (1, 24), generator=torch.Generator().manual_seed(seed))


def _prepare_backend(model, backend, monkeypatch):
    if backend == "native":
        return
    if backend == "grouped-reference":
        monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    with monkeypatch.context() as setup:
        setup.setattr(ep_config, "supports_grouped_mm", lambda: True)
        apply_ep_layers(model, single_process_ep_config(use_grouped_gemm=True))
    for layer in _layers(model):
        assert isinstance(layer.mlp, EPInkling2LoopMoELayer)
        assert layer.mlp.ep_size == 1
        assert layer.mlp._use_grouped_mm


def _install(model, arm):
    mode, tied, untied, readout = ARMS[arm]
    design = resolve_inkling2_loop_design(
        model,
        router_mode=mode,
        tied_pass_control=tied,
        message_readout_layers=readout,
        untied_loop_attn_lora=untied,
        **(BLAP_OPTIONS if arm in BLAP_ARMS else {}),
    )
    apply_inkling2_loop_routing(model, design)
    return design


def _model_arguments(arm):
    mode, tied, untied, readout = ARMS[arm]
    return ModelArguments(
        use_peft=True,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        lora_task_type="CAUSAL_LM",
        lora_target_modules=ATTENTION_TARGETS,
        lora_modules_to_save=["mlp.gate"] if mode == "off" else ["mlp.gate", "loop_router_control"],
        inkling2_loop_router=mode,
        tied_pass_control=tied,
        message_readout_layers=list(readout) if readout is not None else None,
        untied_loop_attn_lora=untied,
        **(BLAP_OPTIONS if arm in BLAP_ARMS else {}),
    )


def _wrap(model, arm):
    return get_peft_model(model, build_peft_config(model, _model_arguments(arm)), autocast_adapter_dtype=False)


def _assert_bytes(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.equal(
        actual.detach().flatten().contiguous().view(torch.uint8),
        expected.detach().flatten().contiguous().view(torch.uint8),
    )


def _active(module):
    return module.modules_to_save["default"]


def _visit_offset(args, kwargs):
    return args[7] if len(args) > 7 else kwargs.get("cache_offset", 0)


def _replace_observer(stack, obj, method, observe):
    """Observe a real bound method's result without replacing its arithmetic."""
    original = getattr(obj, method)

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        observe(args, result)
        return result

    scoped = stack.enter_context(pytest.MonkeyPatch.context())
    scoped.setattr(obj, method, record)


@contextmanager
def _router_observers(model, token_count):
    """Observe source offsets at decoder entry and the real routing/compute of each visit."""
    visits, grouped_calls = {}, Counter()
    offsets, logits_by_visit = {}, {}
    with ExitStack() as stack:
        for index, layer in enumerate(_layers(model)):

            def decoder_entry(_module, args, kwargs, *, index=index):
                offsets[index] = _visit_offset(args, kwargs)

            def route(logits, weights, indices, *, index=index):
                key = (index, offsets[index])
                assert key not in visits
                visits[key] = tuple(t.detach().clone() for t in (logits, weights, indices))

            stack.callback(layer.register_forward_pre_hook(decoder_entry, with_kwargs=True).remove)
            block = layer.mlp
            if isinstance(block, EPInkling2LoopMoELayer):

                def record_logits(_args, result, *, index=index):
                    logits_by_visit[index] = result

                def record_selection(_args, result, *, index=index):
                    indices, weights = result
                    route(logits_by_visit.pop(index), weights, indices, index=index)

                def record_compute(args, _result, *, index=index):
                    assert args[0].shape == (token_count, HIDDEN)
                    grouped_calls[index, offsets[index]] += 1

                _replace_observer(stack, block, "_router_logits", record_logits)
                _replace_observer(stack, block, "route_tokens_to_experts", record_selection)
                _replace_observer(stack, block, "_compute_experts_grouped", record_compute)
            else:

                def record_native(_module, _args, result, *, index=index):
                    route(*result, index=index)

                stack.callback(block.gate.register_forward_hook(record_native).remove)
        yield visits, grouped_calls


@pytest.mark.parametrize("offsets", [(0, 18, 30), OFFSETS])
def test_offsets_identify_visits(offsets):
    message = torch.zeros(1, 2, 4, HIDDEN)
    assert resolve_loop_pass(offsets, 0, None) == 0
    assert resolve_loop_pass(offsets, offsets[1], message) == 1
    assert resolve_loop_pass(offsets, offsets[2], message) == 2
    for offset, data in [(0, message), (offsets[1], None), (offsets[1] + 1, message), (False, None), (0.0, None)]:
        with pytest.raises(ValueError, match=r"offset|message"):
            resolve_loop_pass(offsets, offset, data)


def test_zero_delta_is_bitwise_identity_with_addition_backward():
    logits = torch.tensor([[-0.0, 1.5], [0.0, -2.0]], requires_grad=True)
    delta = torch.zeros(2, requires_grad=True)
    weights = torch.tensor([[1.0, 2.0], [4.0, -3.0]])
    out = add_loop_delta(logits, delta)
    _assert_bytes(out, logits)
    (out * weights).sum().backward()
    assert torch.equal(logits.grad, weights)
    assert torch.equal(delta.grad, weights.sum(0))


@pytest.mark.parametrize("arm", ARMS)
def test_design_and_pass_map(arm):
    model = _tiny()
    mode, tied, untied, readout = ARMS[arm]
    layers = _layers(model)
    pristine = {name: id(param) for name, param in model.named_parameters()}
    rng = torch.random.get_rng_state()
    design = _install(model, arm)
    if arm == "B":
        assert design is None
    else:
        assert (design.core_start, design.core_end, design.num_passes) == (START, END, PASSES)
        assert design.cache_offsets == OFFSETS
        assert design.message_readout_layers == (readout or ())
    assert torch.equal(torch.random.get_rng_state(), rng)
    installed = {name: id(param) for name, param in model.named_parameters()}
    apply_inkling2_loop_routing(model, design)
    assert {name: id(param) for name, param in model.named_parameters()} == installed
    assert set(pristine.values()) <= set(installed.values())
    controls = {}
    expected_count = 0
    rows = 1 if tied else PASSES
    for index, layer in enumerate(layers):
        in_core = START <= index < END
        for path in INKLING2_ATTENTION_LINEARS:
            assert isinstance(layer.self_attn.get_submodule(path), LoopPassLinear) is (in_core and untied)
        if not in_core or mode == "off":
            assert not hasattr(layer, "loop_router_control")
            continue
        control = layer.loop_router_control
        controls[index] = control
        assert isinstance(control, LoopRouterControl)
        readout_names = {"message_down.weight", "message_up.weight"} if readout and index in readout else set()
        if readout_names:
            expected_count += 8 * (HIDDEN + EXPERTS)
        if arm in BLAP_ARMS:
            rank = 16 if index in READOUT_LAYERS else 8
            assert control.pass_bias is None
            assert control.slope_down.weight.shape == (rank, HIDDEN)
            assert control.slope_down.bias is None
            assert control.slope_up.shape == (rows, EXPERTS, rank)
            assert torch.count_nonzero(control.slope_down.weight) > 0
            assert torch.count_nonzero(control.slope_up) == 0
            assert set(dict(control.named_parameters())) == {"slope_down.weight", "slope_up", *readout_names}
            expected_count += rank * (HIDDEN + rows * EXPERTS)
        else:
            assert control.pass_bias.shape == (rows, EXPERTS)
            assert torch.count_nonzero(control.pass_bias) == 0
            assert set(dict(control.named_parameters())) == {"pass_bias", *readout_names}
            expected_count += rows * EXPERTS
        assert {param.dtype for param in control.parameters()} == {torch.float32}
    assert sum(param.numel() for control in controls.values() for param in control.parameters()) == expected_count
    if readout:
        reordered = resolve_inkling2_loop_design(
            model,
            router_mode=mode,
            message_readout_layers=list(reversed(readout)),
            untied_loop_attn_lora=untied,
            **(BLAP_OPTIONS if arm in BLAP_ARMS else {}),
        )
        assert reordered == design
        left, right = (controls[index] for index in readout)
        assert torch.count_nonzero(left.message_down.weight) > 0
        assert not torch.equal(left.message_down.weight, right.message_down.weight)
        for control in (left, right):
            assert torch.count_nonzero(control.message_up.weight) == 0

    model = _wrap(model, arm)
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    lora = sum(isinstance(module, LoraLinear) for module in model.modules())
    assert lora == (DEPTH + (PASSES - 1) * (END - START) * untied) * 5
    assert sum(param.numel() for name, param in trainable.items() if ".mlp.gate." in name) == DEPTH * HIDDEN * EXPERTS
    assert sum(param.numel() for name, param in trainable.items() if ".loop_router_control." in name) == expected_count
    assert all(
        name.endswith(".mlp.gate.modules_to_save.default.weight")
        or ".loop_router_control.modules_to_save.default." in name
        or (".self_attn." in name and ".lora_" in name)
        for name in trainable
    )
    assert all(not any(part in name for part in ("vision", "gate_proj", "original_module")) for name in trainable)


@pytest.mark.parametrize("readout", [[], [4, 4], [True], [4.0], [-1], [START - 1], [END]])
def test_invalid_readout_layers_are_refused_without_installing(readout):
    model = _tiny()
    with pytest.raises(ValueError, match=r"readout|layer"):
        design = resolve_inkling2_loop_design(model, router_mode="message_readout", message_readout_layers=readout)
        apply_inkling2_loop_routing(model, design)
    assert all(not hasattr(layer, "loop_router_control") for layer in _layers(model))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("blap_rank", 0),
        ("blap_rank", True),
        ("blap_late_rank", 1.5),
        ("blap_late_layers", []),
        ("blap_late_layers", [START, START]),
        ("blap_late_layers", [END]),
    ],
)
def test_invalid_blap_options_are_refused(field, value):
    model = _tiny()
    with pytest.raises(ValueError, match=field):
        resolve_inkling2_loop_design(model, router_mode="blap", **{field: value})


def test_blap_resolver_defaults_and_tied_control():
    model = _tiny()
    for field in BLAP_OPTIONS:
        for mode in ("off", "pass_bias", "message_readout"):
            with pytest.raises(ValueError, match=r"blap_\*"):
                resolve_inkling2_loop_design(model, router_mode=mode, **{field: BLAP_OPTIONS[field]})
            with pytest.raises(ValueError, match=r"blap_\*"):
                ModelArguments(inkling2_loop_router=mode, use_peft=True, **{field: BLAP_OPTIONS[field]})
    with pytest.raises(ValueError, match="message_readout_layers"):
        resolve_inkling2_loop_design(model, router_mode="blap", message_readout_layers=READOUT_LAYERS)

    design = resolve_inkling2_loop_design(model, router_mode="blap", tied_pass_control=True, blap_rank=5)
    assert design.blap_layers == design.blap_late_layers == tuple(range(START, END))
    assert design.blap_rank == design.blap_late_rank == 5
    apply_inkling2_loop_routing(model, design)
    control = _layers(model)[START].loop_router_control
    assert control.slope_up.shape == (1, EXPERTS, 5)
    flat = torch.randn(3, HIDDEN)
    logits = torch.randn(3, EXPERTS)
    for bad_input in (None, flat[1:], flat.unsqueeze(0)):
        with pytest.raises(ValueError, match="router_input"):
            control(logits, pass_idx=0, messages=None, router_input=bad_input)
    with torch.no_grad():
        control.slope_up.normal_(std=0.1)
        expected = control(logits, pass_idx=0, messages=None, router_input=flat)
        assert not torch.equal(expected, logits)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            for p in range(PASSES):
                _assert_bytes(control(logits, pass_idx=p, messages=None, router_input=flat), expected)


def test_only_mini_core_is_tagged_and_a_conflicting_install_is_refused():
    small = tiny_family_model(TINY_MOE_FAMILIES["inkling2_text"])
    with pytest.raises(ValueError, match=r"Inkling|inkling"):
        design = resolve_inkling2_loop_design(small, router_mode="pass_bias")
        apply_inkling2_loop_routing(small, design)
    assert all(not hasattr(layer, "_inkling_loop_owner") for layer in _layers(small))

    one_pass = _tiny(passes=1)
    _install(one_pass, "B")
    with torch.no_grad():
        assert torch.isfinite(one_pass(input_ids=_ids(), use_cache=False).logits).all()

    model = _tiny()
    _install(model, "C")
    with pytest.raises(ValueError, match=r"already|conflict"):
        _install(model, "D")
    layers = _layers(model)
    assert [index for index, layer in enumerate(layers) if hasattr(layer, "_inkling_loop_owner")] == list(
        range(START, END)
    )
    hidden = torch.zeros(1, 2, HIDDEN)
    blocks = torch.zeros(1, 2, 0, HIDDEN)
    for kwargs in ({"messages": hidden, "cache_offset": OFFSETS[1]}, {"cache_offset": OFFSETS[1]}):
        with pytest.raises(ValueError, match=r"message"):
            layers[START](hidden, blocks, **kwargs)


def test_bad_tail_projection_fails_before_core_install():
    model = _tiny()
    tail = _layers(model)[-1]
    tail.self_attn.q_proj.linear = torch.nn.Identity()
    with pytest.raises(ValueError, match="unbiased nn.Linear"):
        _install(model, "D")
    assert all(not hasattr(layer, "_inkling_loop_owner") for layer in _layers(model))


def test_frames_restore_the_outer_model_after_an_exception():
    first, second = _tiny(), _tiny()
    for model in (first, second):
        _install(model, "C")
    outer, inner = _layers(first)[START], _layers(second)[START]
    hidden = torch.ones(2, HIDDEN)
    with torch.no_grad():
        outer.loop_router_control.pass_bias[1].fill_(1)
        inner.loop_router_control.pass_bias[2].fill_(2)
    with pytest.raises(RuntimeError, match=r"owning decoder"):
        outer.mlp.gate(hidden)
    with loop_frame(outer._inkling_loop_owner, 1, hidden, outer.loop_router_control):
        expected = outer.mlp.gate(hidden)[0]
        with pytest.raises(LookupError, match="inner"):
            with loop_frame(inner._inkling_loop_owner, 2, hidden, inner.loop_router_control):
                delta = inner.mlp.gate(hidden)[0] - F.linear(hidden, inner.mlp.gate.weight)
                torch.testing.assert_close(delta, torch.full_like(delta, 2.0))
                with pytest.raises(RuntimeError, match=r"owning decoder"):
                    outer.mlp.gate(hidden)
                raise LookupError("inner")
        _assert_bytes(outer.mlp.gate(hidden)[0], expected)
    with pytest.raises(RuntimeError, match=r"owning decoder"):
        outer.mlp.gate(hidden)

    def fail_attention(_module, _args):
        raise LookupError("interrupted decoder")

    with ExitStack() as stack:
        stack.callback(outer.self_attn.register_forward_pre_hook(fail_attention).remove)
        with torch.no_grad(), pytest.raises(LookupError, match="interrupted decoder"):
            first(input_ids=_ids(), use_cache=False)
    with pytest.raises(RuntimeError, match=r"owning decoder"):
        outer.mlp.gate(hidden)
    assert outer.post_attention_convolution.document_positions is None


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(("arm", "composite"), [*((arm, True) for arm in ARMS), ("D", False)])
def test_zero_step_matches_stock(arm, composite, backend, monkeypatch):
    top_k = {"n_routed_experts": 16, "num_experts_per_tok": 8} if arm in BLAP_ARMS else {}
    stock = _tiny(composite=composite, **top_k)
    model = copy.deepcopy(stock)
    for base in (stock, model):
        _prepare_backend(base, backend, monkeypatch)
    _install(model, arm)
    candidate = _wrap(model, arm).eval()
    stock.eval()
    ids = _ids()
    with torch.no_grad(), _router_observers(stock, ids.numel()) as (expected_visits, expected_grouped):
        expected = stock(input_ids=ids, labels=ids, use_cache=False)
    with torch.no_grad(), _router_observers(model, ids.numel()) as (actual_visits, actual_grouped):
        actual = candidate(input_ids=ids, labels=ids, use_cache=False)
    expected_keys = {
        (index, offset) for index in range(DEPTH) for offset in (OFFSETS if START <= index < END else (0,))
    }
    assert actual_visits.keys() == expected_visits.keys() == expected_keys
    assert actual_grouped == expected_grouped == (Counter(expected_keys) if backend != "native" else Counter())
    for key in sorted(expected_keys):
        for got, want in zip(actual_visits[key], expected_visits[key], strict=True):
            _assert_bytes(got, want)
    assert torch.isfinite(actual.logits).all()
    assert torch.isfinite(actual.loss)
    _assert_bytes(actual.logits, expected.logits)
    _assert_bytes(actual.loss, expected.loss)
    if arm in BLAP_ARMS:
        assert all(indices.shape[-1] == 8 for _, _, indices in actual_visits.values())
        _assert_cached_generation(candidate, _read_generation(stock))


def _reference_route(flat, gate, control, p, message, eps):
    logits = F.linear(flat, gate.weight)
    if control is not None:
        logits = logits + control.pass_bias[p]
        if p:
            normed = message * torch.rsqrt(message.square().mean(-1, keepdim=True) + eps)
            logits = logits + F.linear(F.linear(normed, control.message_down.weight), control.message_up.weight)
    scores = logits.sigmoid()
    indices = (scores + gate.e_score_correction_bias).topk(TOP_K, dim=-1, sorted=False).indices
    weights = scores.gather(-1, indices)
    weights = (weights / (weights.sum(-1, keepdim=True) + 1e-20)) * gate.routed_scaling_factor
    return logits, weights, indices


def _route_in_frame(layer, flat, p, message):
    with loop_frame(layer._inkling_loop_owner, p, message, layer.loop_router_control):
        if isinstance(layer.mlp, EPInkling2LoopMoELayer):
            logits = layer.mlp._router_logits(flat)
            indices, weights = layer.mlp.route_tokens_to_experts(logits)
            return logits, weights, indices
        return layer.mlp.gate(flat)


def test_condition_moves_both_routers_once(monkeypatch):
    model = _tiny()
    grouped = copy.deepcopy(model)
    _prepare_backend(grouped, "grouped", monkeypatch)
    models = (model, grouped)
    for base in models:
        _install(base, "D")
    # PEFT draws random A factors. Install both readouts from the same RNG state before wrapping either.
    for base in models:
        _wrap(base, "D")
    layers = [_layers(base)[READOUT_LAYERS[0]] for base in models]
    flat = torch.randn(5, HIDDEN, generator=torch.Generator().manual_seed(7))
    messages = [None, flat.roll(1, -1), flat.roll(2, -1)]
    eps = backbone_with_layers(model).config.rms_norm_eps
    for layer in layers:
        gate, control = _active(layer.mlp.gate), _active(layer.loop_router_control)
        with torch.no_grad():
            gate.e_score_correction_bias.copy_(torch.linspace(-0.08, 0.11, EXPERTS))
            control.pass_bias.copy_(torch.linspace(-0.3, 0.3, EXPERTS).repeat(PASSES, 1))
            control.pass_bias[1, 0] = 6
            control.pass_bias[2, 1] = -5
            control.message_up.weight.normal_(std=0.1, generator=torch.Generator().manual_seed(8))

    native, ep = ([_route_in_frame(layer, flat, p, message) for p, message in enumerate(messages)] for layer in layers)
    for p, message in enumerate(messages):
        gate, control = _active(layers[0].mlp.gate), _active(layers[0].loop_router_control)
        expected = _reference_route(flat, gate, control, p, message, eps)
        for native_tensor, ep_tensor, expected_tensor in zip(native[p], ep[p], expected, strict=True):
            _assert_bytes(native_tensor, ep_tensor)
            torch.testing.assert_close(native_tensor, expected_tensor, rtol=1e-6, atol=1e-7)
    assert not torch.equal(native[1][2].sort(-1).values, native[0][2].sort(-1).values)

    for layer, before in zip(layers, (native, ep), strict=True):
        gate, control = _active(layer.mlp.gate), _active(layer.loop_router_control)
        with torch.no_grad():
            control.pass_bias[1, 1] += 4
        for p, message in enumerate(messages):
            after = _route_in_frame(layer, flat, p, message)[0]
            assert torch.equal(after, before[p][0]) is (p != 1)
            changed = flat.roll(3, -1).requires_grad_()
            _, weights, _ = _route_in_frame(layer, flat, p, changed)
            if p == 0:
                _assert_bytes(weights, before[p][1])
            else:
                assert not torch.equal(_route_in_frame(layer, flat, p, changed)[0], after)
                (weights * torch.tensor([0.2, 1.7])).sum().backward()
                assert changed.grad is not None and torch.count_nonzero(changed.grad) > 0
        for param in (gate.weight, control.pass_bias, control.message_up.weight):
            assert param.grad is not None and torch.count_nonzero(param.grad) > 0


@pytest.mark.parametrize("arm", BLAP_ARMS)
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
def test_blap_router_parity_and_pass_isolation(arm, input_dtype, monkeypatch):
    native = _tiny()
    grouped = copy.deepcopy(native)
    _prepare_backend(grouped, "grouped", monkeypatch)
    for base in (native, grouped):
        _install(base, arm)
    for base in (native, grouped):
        _wrap(base, arm)
    flat = torch.randn(5, HIDDEN, generator=torch.Generator().manual_seed(7)).to(input_dtype).requires_grad_()
    messages = (None, flat.detach().roll(1, -1), flat.detach().roll(2, -1))

    def check_router_input(_module, _args, kwargs):
        _assert_bytes(kwargs["router_input"], flat)

    for index in (START, READOUT_LAYERS[0]):
        layers = [_layers(base)[index] for base in (native, grouped)]
        for layer in layers:
            control = _active(layer.loop_router_control)
            rng = torch.Generator().manual_seed(index)
            with torch.no_grad():
                control.slope_up.normal_(std=0.1, generator=rng)
                if control.message_up is not None:
                    control.message_up.weight.normal_(std=0.1, generator=rng)
            with control.register_forward_pre_hook(check_router_input, with_kwargs=True):
                _route_in_frame(layer, flat, 0, None)
        gate, control = _active(layers[0].mlp.gate), _active(layers[0].loop_router_control)
        assert control.slope_down.out_features == (8 if index == START else 16)
        before = []
        for p, message in enumerate(messages):
            left, right = (_route_in_frame(layer, flat, p, message) for layer in layers)
            for actual, expected in zip(left, right, strict=True):
                _assert_bytes(actual, expected)
            # The gate and slope each cast their own input; their gradients meet at the run dtype.
            want = F.linear(flat.float(), gate.weight)
            delta = F.linear(
                F.linear(F.rms_norm(flat.float(), (HIDDEN,), eps=control.eps), control.slope_down.weight),
                control.slope_up[p],
            )
            if p and control.message_down is not None:
                normed = F.rms_norm(message.float(), (HIDDEN,), eps=control.eps)
                delta = delta + F.linear(F.linear(normed, control.message_down.weight), control.message_up.weight)
            torch.testing.assert_close(left[0], want + delta, rtol=1e-6, atol=1e-7)
            assert not torch.equal(left[0], want)
            native_grad = torch.autograd.grad(left[0].sum(), flat)[0]
            grouped_grad = torch.autograd.grad(right[0].sum(), flat)[0]
            _assert_bytes(grouped_grad, native_grad)
            expected_grad = torch.autograd.grad((want + delta).sum(), flat)[0]
            torch.testing.assert_close(native_grad, expected_grad)
            before.append(left[0].detach())
        for layer in layers:
            with torch.no_grad():
                _active(layer.loop_router_control).slope_up[1].add_(0.2)
            for p, message in enumerate(messages):
                after = _route_in_frame(layer, flat, p, message)[0]
                if p == 1:
                    assert not torch.equal(after, before[p])
                else:
                    _assert_bytes(after, before[p])


@pytest.mark.parametrize("arm", BLAP_ARMS)
@pytest.mark.parametrize("backend", ("native", "grouped"))
@pytest.mark.parametrize("checkpointing", (False, True))
def test_blap_two_step_gradients_in_one_decoder_pass(arm, backend, checkpointing, monkeypatch):
    base = _tiny()
    _prepare_backend(base, backend, monkeypatch)
    _install(base, arm)
    model = _wrap(base, arm).eval()
    layer = _layers(base)[READOUT_LAYERS[0]]
    inputs = []

    def capture_pass(_module, args, kwargs):
        if _visit_offset(args, kwargs) == OFFSETS[1]:
            inputs.append((args, kwargs))

    with ExitStack() as stack, torch.no_grad():
        stack.callback(layer.register_forward_pre_hook(capture_pass, with_kwargs=True).remove)
        model(input_ids=_ids(), use_cache=False)
    [(args, kwargs)] = inputs
    model.train()
    if checkpointing:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    control = _active(layer.loop_router_control)
    optimizer = torch.optim.SGD(control.parameters(), lr=0.01)
    calls = []

    def record_pass(_module, _args, kwargs, _out):
        calls.append((kwargs["pass_idx"], torch.is_grad_enabled()))

    with ExitStack() as stack:
        stack.callback(control.register_forward_hook(record_pass, with_kwargs=True).remove)
        for step in (1, 2):
            optimizer.zero_grad(set_to_none=True)
            calls.clear()
            layer(*args, **kwargs).square().mean().backward()
            assert calls == ([(1, False), (1, True)] if checkpointing else [(1, True)])
            assert torch.count_nonzero(control.slope_up.grad, dim=(1, 2)).ne(0).tolist() == [False, True, False]
            assert bool(torch.count_nonzero(control.slope_down.weight.grad)) is (step == 2)
            optimizer.step()
            assert torch.count_nonzero(control.slope_up[[0, 2]]) == 0


def test_decoder_readout_uses_the_actual_fourth_message_without_detaching():
    base = _tiny()
    _install(base, "D")
    model = _wrap(base, "D").eval()
    layer = _layers(base)[READOUT_LAYERS[0]]
    previous_calls = []

    def retain_later_call(_module, args, kwargs):
        if _visit_offset(args, kwargs) == OFFSETS[1]:
            previous_calls.append((args, kwargs))

    with ExitStack() as stack, torch.no_grad():
        stack.callback(layer.register_forward_pre_hook(retain_later_call, with_kwargs=True).remove)
        model(input_ids=_ids(), use_cache=False)
    [(args, kwargs)] = previous_calls
    hidden, blocks, messages = args
    with torch.no_grad():
        _active(layer.mlp.gate).weight.zero_()
        _active(layer.loop_router_control).message_up.weight.fill_(0.125)

    routed = []

    def record(_module, _args, out):
        routed.append(out[0])

    changed_others = messages.clone()
    changed_others[..., :3, :].mul_(-2)
    changed_fourth = messages.clone()
    changed_fourth[..., 3, :].mul_(-1)
    changed_fourth.requires_grad_()
    with ExitStack() as stack:
        stack.callback(layer.mlp.gate.register_forward_hook(record).remove)
        layer(*args, **kwargs)
        layer(hidden_states=hidden, block_states=blocks, messages=changed_others, **kwargs)
        positional = ("attention_mask", "relative_distance", "conv_mask", "cache", "cache_offset")
        layer(
            hidden,
            blocks,
            changed_fourth,
            *(kwargs[name] for name in positional),
            **{name: value for name, value in kwargs.items() if name not in positional},
        )
    original, others, fourth = routed
    _assert_bytes(others, original)
    assert not torch.equal(fourth, original)
    (gradient,) = torch.autograd.grad(fourth.sum(), changed_fourth)
    assert torch.count_nonzero(gradient[..., :3, :]) == 0
    assert torch.count_nonzero(gradient[..., 3, :]) > 0


def test_message_readout_keeps_fp32_arithmetic_under_autocast():
    model = _tiny()
    _install(model, "D")
    layer = _layers(model)[READOUT_LAYERS[0]]
    control = layer.loop_router_control
    with torch.no_grad():
        control.message_up.weight.fill_(0.1)
        flat = torch.randn(2, HIDDEN, generator=torch.Generator().manual_seed(31))
        logits = torch.randn(2, EXPERTS, generator=torch.Generator().manual_seed(32))
        expected = control(logits, 1, flat)
        assert not torch.equal(expected, logits)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _assert_bytes(control(logits, pass_idx=1, messages=flat), expected)
            with loop_frame(layer._inkling_loop_owner, 1, flat, control):
                with pytest.raises(ValueError, match="fp32"):
                    layer.mlp.gate(flat)


def test_attention_uses_one_pass_bank():
    base = _tiny()
    _install(base, "D")
    model = _wrap(base, "D")
    for index, layer in enumerate(_layers(base)):
        for path in INKLING2_ATTENTION_LINEARS:
            selector = layer.self_attn.get_submodule(path)
            if not START <= index < END:
                assert isinstance(selector, LoraLinear)
                continue
            assert isinstance(selector, LoopPassLinear)
            weight = selector.by_pass[0].base_layer.weight
            assert not weight.requires_grad
            assert len(selector.by_pass) == PASSES
            assert all(bank.base_layer.weight is weight for bank in selector.by_pass)
            factors = [(bank.lora_A["default"].weight, bank.lora_B["default"].weight) for bank in selector.by_pass]
            assert len({id(param) for pair in factors for param in pair}) == PASSES * 2
            x = torch.randn(3, weight.shape[1], generator=torch.Generator().manual_seed(19))
            for p, (a, b) in enumerate(factors):
                assert torch.count_nonzero(a) > 0
                assert torch.count_nonzero(b) == 0
                with torch.no_grad():
                    a.zero_()
                    a[0, p] = p + 1.0
                    b[p, 0] = -0.25
            for p, (a, b) in enumerate(factors):
                model.zero_grad(set_to_none=True)
                with loop_frame(layer._inkling_loop_owner, p, None, layer.loop_router_control):
                    got = selector(x)
                expected = F.linear(x, weight) + 2.0 * F.linear(F.linear(x, a), b)
                _assert_bytes(got, expected)
                got.square().sum().backward()
                assert all((param.grad is not None) is (i == p) for i, pair in enumerate(factors) for param in pair)
            with model.disable_adapter(), loop_frame(layer._inkling_loop_owner, 1, None, layer.loop_router_control):
                _assert_bytes(selector(x), F.linear(x, weight))

    model.zero_grad(set_to_none=True)
    ids = _ids()
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    core_banks = [param for name, param in model.named_parameters() if ".by_pass." in name and ".lora_B." in name]
    assert len(core_banks) == (END - START) * PASSES * 5
    assert all(param.grad is not None and torch.count_nonzero(param.grad) > 0 for param in core_banks)


@pytest.mark.parametrize(("mode", "parameter_count"), [("blap", 344_064), ("blap_message_readout", 421_888)])
def test_release_geometry_and_fp32_control_parameters(mode, parameter_count):
    with torch.device("meta"):
        model = tiny_family_model(
            TINY_MOE_FAMILIES["inkling2_loop_text"],
            overrides={
                "num_hidden_layers": 24,
                "loop_layer_index_start": 6,
                "loop_layer_index_end": 18,
                "n_layers_per_attn_res_block": 6,
                "hidden_size": 2304,
                "n_routed_experts": 128,
            },
        )
    design = resolve_inkling2_loop_design(model, router_mode="message_readout")
    assert design.cache_offsets == (0, 18, 30)
    assert design.message_readout_layers == (14, 15, 16, 17)
    core_layers = design.core_end - design.core_start
    assert core_layers * design.num_passes * design.num_experts == 4608
    assert core_layers * design.num_experts == 1536
    assert (
        len(design.message_readout_layers) * design.readout_rank * (design.hidden_size + design.num_experts) == 77824
    )
    blap = resolve_inkling2_loop_design(model, router_mode=mode, blap_late_rank=16)
    assert blap.blap_layers == tuple(range(6, 18))
    assert blap.blap_late_layers == (14, 15, 16, 17)
    assert blap.message_readout_layers == ((14, 15, 16, 17) if mode == "blap_message_readout" else ())
    assert blap.blap_rank == 8 and blap.blap_late_rank == 16
    # Only the gates need storage to install the controls; the release-sized experts stay on meta.
    for layer in _layers(model):
        layer.mlp.gate.to_empty(device="cpu")
    apply_inkling2_loop_routing(model, blap)
    controls = [module for module in model.modules() if isinstance(module, LoopRouterControl)]
    parameters = [parameter for control in controls for parameter in control.parameters()]
    assert {parameter.dtype for parameter in parameters} == {torch.float32}
    assert sum(parameter.numel() for parameter in parameters) == parameter_count


@pytest.mark.parametrize(
    ("irou", "sink17", "expected"), [(True, False, 65_536), (False, True, 1_096), (True, True, 66_632)]
)
def test_late_controls_release_parameter_delta(irou, sink17, expected):
    with torch.device("meta"):
        model = tiny_family_model(
            TINY_MOE_FAMILIES["inkling2_loop_text"],
            overrides={
                "num_hidden_layers": 24,
                "loop_layer_index_start": 6,
                "loop_layer_index_end": 18,
                "n_layers_per_attn_res_block": 6,
                "hidden_size": 2304,
                "n_routed_experts": 128,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
            },
        )
    design = resolve_inkling2_loop_design(model, router_mode="blap", blap_late_rank=16, irou=irou, sink17=sink17)
    for layer in _layers(model):
        layer.mlp.gate.to_empty(device="cpu")
    apply_inkling2_loop_routing(model, design)
    parameters = []
    for i in range(6, 18):
        control = _layers(model)[i].loop_router_control
        assert isinstance(control.irou, IterativeRouter) == (irou and i >= 14)
        assert (control.sink_offset is not None) == (sink17 and i == 17)
        parameters.extend(control.parameters())
    assert all(p.requires_grad and p.dtype == torch.float32 for p in parameters)
    assert sum(p.numel() for p in parameters) - 344_064 == expected


def test_irou_diagnostics_count_corrected_expert_sets_not_positions():
    z1 = torch.tensor([[3, 2, -2, -3], [3, 2, 1, 0]], dtype=torch.float32)
    z2 = torch.tensor([[2, 3, -2, -3], [0, -1, 2, 3]], dtype=torch.float32)
    correction = torch.tensor([0, 0, 0.18, 0])
    stats = irou_diagnostics(z1, z2, correction, top_k=2)
    assert stats["token_flip_rate"].item() == 0.5
    assert stats["id_flip_rate"].item() == 0.25
    norms = torch.tensor([2.0, 28.0]).sqrt()
    torch.testing.assert_close(stats["mean_delta_l2"], norms.mean())
    torch.testing.assert_close(stats["max_delta_l2"], norms.max())


def _perturb(model):
    generator = torch.Generator().manual_seed(23)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad and any(
                term in name for term in ("pass_bias", "message_up", "slope_up", ".lora_B.")
            ):
                param.normal_(std=0.04, generator=generator)


def _fingerprint(tensor):
    return tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()


@contextmanager
def _replay_observers(base):
    """Trace the attention, selected leaf, message and routing from inside the checkpointed forward."""
    records = {True: Counter(), False: Counter()}
    offsets, banks, messages, controlled = {}, {}, {}, {}
    with ExitStack() as stack:
        for index in range(START, END):
            layer = _layers(base)[index]

            def attention_entry(_module, _args, kwargs, *, index=index):
                offsets[index] = kwargs["cache_offset"]

            def record_bank(_module, _args, _out, *, index=index, p=None):
                assert index not in banks
                banks[index] = p

            def record_message(_module, args, _out, *, index=index):
                messages[index] = args[1]

            def record_control(_module, args, kwargs, logits, *, index=index):
                (baseline,) = args
                p, message = kwargs["pass_idx"], kwargs["messages"]
                offset, bank = offsets.pop(index), banks.pop(index)
                assert offset == OFFSETS[p]
                assert bank == p
                if p:
                    _assert_bytes(message, messages.pop(index))
                else:
                    assert message is None and index not in messages
                controlled[index] = (
                    index,
                    offset,
                    p,
                    bank,
                    _fingerprint(baseline),
                    _fingerprint(kwargs["router_input"]),
                    _fingerprint(message) if message is not None else None,
                    _fingerprint(logits - baseline),
                )

            def record_route(logits, weights, indices, *, index=index):
                record = (*controlled.pop(index), *map(_fingerprint, (logits, indices, weights)))
                records[torch.is_grad_enabled()][record] += 1

            stack.callback(layer.self_attn.register_forward_pre_hook(attention_entry, with_kwargs=True).remove)
            for p, bank in enumerate(layer.self_attn.q_proj.linear.by_pass):
                stack.callback(
                    bank.register_forward_hook(
                        lambda *args, index=index, p=p: record_bank(*args, index=index, p=p)
                    ).remove
                )
            stack.callback(layer.mlp_message_gate.register_forward_hook(record_message).remove)
            stack.callback(
                _active(layer.loop_router_control).register_forward_hook(record_control, with_kwargs=True).remove
            )
            if isinstance(layer.mlp, EPInkling2LoopMoELayer):

                def record_grouped(args, result, *, index=index):
                    indices, weights = result
                    record_route(args[0], weights, indices, index=index)

                _replace_observer(stack, layer.mlp, "route_tokens_to_experts", record_grouped)
            else:

                def record_native(_module, _args, result, *, index=index):
                    record_route(*result, index=index)

                stack.callback(layer.mlp.gate.register_forward_hook(record_native).remove)
        yield records
    assert not (offsets or banks or messages or controlled)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("arm", ("D", *BLAP_ARMS))
def test_reentrant_replay_gradients(arm, backend, monkeypatch):
    base = _tiny()
    _prepare_backend(base, backend, monkeypatch)
    _install(base, arm)
    eager = _wrap(base, arm).train()
    _perturb(eager)
    checkpointed = copy.deepcopy(eager).train()
    enable_scoped_gradient_checkpointing(checkpointed, gradient_checkpointing_kwargs={"use_reentrant": True})
    variants = (eager, checkpointed)
    losses, traces = [], []
    for model in variants:
        model.enable_input_require_grads()
        with _replay_observers(model.get_base_model()) as trace:
            batch_losses = [model(input_ids=ids, labels=ids, use_cache=False).loss for ids in (_ids(), _ids(2))]
            sum(batch_losses).backward()
        traces.append(trace)
        losses.append(torch.stack(batch_losses))

    ordinary, replay = traces
    assert not ordinary[False]
    assert ordinary[True] == replay[False] == replay[True]
    assert Counter((record[0], record[1]) for record in replay[True]) == Counter(
        {(index, offset): 2 for index in range(START, END) for offset in OFFSETS}
    )
    assert set(replay[True].values()) == {1}
    torch.testing.assert_close(*losses, rtol=1e-5, atol=1e-7)
    for (name, param), (replayed_name, replayed) in zip(
        eager.named_parameters(), checkpointed.named_parameters(), strict=True
    ):
        assert name == replayed_name
        if not param.requires_grad:
            assert param.grad is None and replayed.grad is None
        else:
            if name.endswith((".slope_down.weight", ".slope_up")):
                assert param.grad is not None and torch.count_nonzero(param.grad) > 0, name
            assert (param.grad is None) == (replayed.grad is None), name
            if param.grad is not None:
                torch.testing.assert_close(param.grad, replayed.grad, rtol=1e-5, atol=1e-7, msg=name)


def test_first_step_gradients_and_tied_row_accumulation():
    stock = _tiny()
    ids = _ids()
    rows = {}
    for arm in ("C", "C_tied", "D"):
        base = copy.deepcopy(stock)
        _install(base, arm)
        model = _wrap(base, arm)
        with ExitStack() as stack:
            calls = Counter()
            if arm == "D":
                for index in READOUT_LAYERS:
                    control = _active(_layers(base)[index].loop_router_control)
                    for name in ("message_down", "message_up"):

                        def record(_module, _inputs, _output, *, index=index, name=name):
                            calls[index, name] += 1

                        stack.callback(getattr(control, name).register_forward_hook(record).remove)
            model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
        rows[arm] = []
        for layer in _layers(base)[START:END]:
            control = _active(layer.loop_router_control)
            gradient = control.pass_bias.grad
            assert gradient is not None and (torch.count_nonzero(gradient, dim=-1) > 0).all()
            rows[arm].append(gradient)
        if arm == "D":
            assert calls == Counter(
                {(index, name): 2 for index in READOUT_LAYERS for name in ("message_down", "message_up")}
            )
            for index in READOUT_LAYERS:
                control = _active(_layers(base)[index].loop_router_control)
                assert torch.count_nonzero(control.message_up.weight.grad) > 0
                assert torch.count_nonzero(control.message_down.weight.grad) == 0
                with torch.no_grad():
                    control.message_up.weight.add_(control.message_up.weight.grad, alpha=-0.05)
            model.zero_grad(set_to_none=True)
            model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
            for index in READOUT_LAYERS:
                control = _active(_layers(base)[index].loop_router_control)
                assert torch.count_nonzero(control.message_down.weight.grad) > 0
    for untied, tied in zip(rows["C"], rows["C_tied"], strict=True):
        torch.testing.assert_close(tied[0], untied.sum(0), rtol=1e-5, atol=1e-7)


@pytest.fixture(scope="module")
def pristine_checkpoint(tmp_path_factory):
    directory = tmp_path_factory.mktemp("pristine-mini")
    _tiny().save_pretrained(directory)
    word_level_tokenizer(("question", "yes", "no")).save_pretrained(directory)
    return directory


@pytest.mark.parametrize("source", ["model_init_kwargs", "model_config_overrides"])
def test_loop_adapter_refuses_unreplayed_top_k_before_loading(source, pristine_checkpoint, monkeypatch, tmp_path):
    model = _model_arguments("C")
    model.model_name_or_path = str(pristine_checkpoint)
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)
    context = ScriptContext(parallelism, 0, None, model.model_name_or_path, object)
    training = SFTConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False)
    script = SFTScriptArguments(dataset="unused", assistant_message_template="<a>")
    override = {"num_experts_per_tok": TOP_K + 1}
    load = Mock()
    monkeypatch.setattr(model_setup, "load_distributed_model", load)
    training.model_init_kwargs = override if source == "model_init_kwargs" else None
    with pytest.raises(ValueError, match="num_experts_per_tok"):
        model_setup.load_model_and_tokenizer(
            context,
            training,
            model,
            script,
            model_config_overrides=override if source == "model_config_overrides" else None,
        )
    load.assert_not_called()
    if source == "model_init_kwargs":
        assert training.model_init_kwargs == override


@pytest.mark.parametrize(
    ("option", "irou", "sink17", "repeats"),
    [
        ("blap_message_readout", False, False, 1),
        ("blap_irou", True, False, 1),
        ("blap_sink17", False, True, 1),
        ("blap_irou_sink17", True, True, 1),
        ("blap_irou_sink17", True, True, 2),
    ],
)
def test_model_setup_installs_configured_blap(
    pristine_checkpoint, monkeypatch, tmp_path, option, irou, sink17, repeats
):
    arm = "E_blap_m2" if option == "blap_message_readout" else "E_blap"
    model = replace(_model_arguments(arm), inkling2_loop_router=option, middle_pass_repeats=repeats)
    model.model_name_or_path = str(pristine_checkpoint)
    model.blap_rank, model.blap_late_rank, model.blap_late_layers = 3, 5, [START + 1]
    base = _tiny()
    monkeypatch.setattr(model_setup, "load_distributed_model", Mock(return_value=(base, "tokenizer")))
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1, use_grouped_gemm=False)
    context = ScriptContext(parallelism, 0, None, model.model_name_or_path, object)
    training = SFTConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False, use_liger_kernel=False)
    script = SFTScriptArguments(dataset="unused", assistant_message_template="<a>")
    loaded, _ = model_setup.load_model_and_tokenizer(context, training, model, script)
    controls = [layer.loop_router_control for layer in _layers(loaded)[START:END]]
    assert [control.slope_down.out_features for control in controls] == [3, 5, 3, 3]
    assert all((control.irou is not None) == irou for control in controls)
    assert (controls[-1].sink_offset is not None) == sink17
    ids = _ids()
    with _router_observers(loaded, ids.numel()) as (visits, _):
        loaded(input_ids=ids, use_cache=False)
    assert len(visits) == DEPTH + (END - START) * (repeats + 1)


@pytest.mark.parametrize("parallelism", [None, SimpleNamespace()], ids=["no-config", "missing-control-lr"])
def test_stock_load_accepts_missing_control_lr_and_forwards_overrides(parallelism, monkeypatch):
    context = ScriptContext(parallelism, 0, "checkpoint-1", "checkpoint-1", object)
    override = {"num_experts_per_tok": TOP_K + 1}
    training = SimpleNamespace(model_init_kwargs=override, bf16=True, use_liger_kernel=False, liger_kernel_config=None)
    load = Mock(return_value=(SimpleNamespace(config=SimpleNamespace()), "tokenizer"))
    monkeypatch.setattr(model_setup, "load_distributed_model", load)
    model, _ = model_setup.load_model_and_tokenizer(
        context,
        training,
        ModelArguments(model_name_or_path="org/base"),
        SFTScriptArguments(dataset="unused", assistant_message_template="<a>"),
    )
    assert load.call_args.kwargs["model_config_overrides"] == override
    assert training.model_init_kwargs is None
    assert model.config._name_or_path == "org/base"


def _digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _load_base(directory, backend, monkeypatch, *, dtype=torch.float32):
    base = Inkling2LoopForConditionalGeneration.from_pretrained(
        directory, local_files_only=True, dtype=dtype, attn_implementation="eager"
    )
    cast_parameters_to_run_dtype(base, dtype)
    finalize_loaded_model(base, str(directory))
    base.name_or_path = str(directory)
    setattr(base, LOADED_WEIGHTS_FROM_ATTR, str(directory))
    base._inkling_loop_fixture_identity = local_loop_base_identity(str(directory))
    _prepare_backend(base, backend, monkeypatch)
    stamp_loop_routing_run(base, use_grouped_gemm=backend != "native", dtype=dtype)
    return base


def _train_and_save(pristine, directory, backend, monkeypatch):
    base = _load_base(pristine, backend, monkeypatch)
    _install(base, "D")
    model = _wrap(base, "D").train()
    before = {name: param.detach().clone() for name, param in live_adapter_tensors(model).items()}
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
    ids = _ids()
    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    changed = {name for name, param in live_adapter_tensors(model).items() if not torch.equal(param, before[name])}
    for suffix in (".mlp.gate.weight", ".loop_router_control.pass_bias", ".message_up.weight", ".lora_B.weight"):
        assert any(key.endswith(suffix) for key in changed), suffix
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1, use_grouped_gemm=backend != "native")
    save_peft_adapters(save_context(model, parallelism, has_ep_layers=backend != "native"), str(directory))
    return model.eval()


def _read_generation(model, *, use_cache=True):
    ids = _ids()
    return model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        do_sample=False,
        min_new_tokens=3,
        max_new_tokens=3,
        pad_token_id=0,
        use_cache=use_cache,
        return_dict_in_generate=True,
        output_scores=True,
        output_logits=True,
    )


def _assert_cached_generation(model, expected):
    actual = _read_generation(model)
    _assert_bytes(actual.sequences, expected.sequences)
    for name in ("scores", "logits"):
        for got, want in zip(getattr(actual, name), getattr(expected, name), strict=True):
            _assert_bytes(got, want)


def _strict_reload(base, path, arm="D"):
    _install(base, arm)
    model = get_peft_model(base, LoraConfig.from_pretrained(path), autocast_adapter_dtype=False).eval()
    assert restore_adapters(str(path), model, is_cp_mode=False) == str(path / ADAPTER_SAFETENSORS_FILE)
    return model


_FRESH_RELOAD = """
from pathlib import Path
import sys

import torch

from competition.broadsheet.loop_adapter import load_loop_adapter
from tests.test_inkling2_loop_routing import _read_generation

torch.set_num_threads(1)
directory, output = map(Path, sys.argv[1:])
model, tokenizer = load_loop_adapter(
    str(directory), device="cpu", dtype=torch.float32, attn_implementation="eager", use_grouped_gemm=False,
)
assert tokenizer.padding_side == "left"
for merge in (model.merge_adapter, model.merge_and_unload):
    try:
        merge()
    except ValueError as error:
        assert "unmerged" in str(error)
    else:
        raise AssertionError("pass-specific adapter merged into its shared base")
assert tokenizer("question yes no", add_special_tokens=False).input_ids == [2, 3, 4]
generated = _read_generation(model)
torch.save((generated.sequences, generated.scores), output)
"""


@pytest.mark.parametrize("backend", BACKENDS)
def test_adapter_roundtrip_and_generate(pristine_checkpoint, backend, monkeypatch, tmp_path):
    directory = tmp_path / "adapter"
    model = _train_and_save(pristine_checkpoint, directory, backend, monkeypatch)
    manifest = json.loads((directory / LOOP_ROUTING_MANIFEST_FILE).read_text())
    assert manifest["schema"] == 1
    assert manifest["base_revision"] is None
    assert manifest["fixture_identity"] == local_loop_base_identity(str(pristine_checkpoint))
    assert manifest["cache_offsets"] == list(OFFSETS)
    assert manifest["message_readout_layers"] == list(READOUT_LAYERS)
    assert manifest["use_grouped_gemm"] is (backend != "native")
    assert manifest["adapter_config_sha256"] == _digest(directory / ADAPTER_CONFIG_FILE)
    assert manifest["adapter_weights_sha256"] == _digest(directory / ADAPTER_SAFETENSORS_FILE)
    config = json.loads((directory / ADAPTER_CONFIG_FILE).read_text())
    assert config["peft_type"] == "LORA"
    assert "router_mode" not in config
    saved = load_file(directory / ADAPTER_SAFETENSORS_FILE)
    assert sum(key.endswith(".mlp.gate.e_score_correction_bias") for key in saved) == DEPTH
    assert sum(key.endswith(".loop_router_control.pass_bias") for key in saved) == END - START
    assert sum(".by_pass." in key and key.endswith(".lora_A.weight") for key in saved) == (END - START) * PASSES * 5
    assert all(not any(part in key for part in ("experts", "original_module", "base_layer")) for key in saved)
    assert saved.keys() == live_adapter_tensors(model).keys()
    base = _load_base(pristine_checkpoint, backend, monkeypatch)
    restored = _strict_reload(base, directory)
    for candidate in (model, restored):
        for key, param in live_adapter_tensors(candidate).items():
            _assert_bytes(param, saved[key])

    stock = _load_base(pristine_checkpoint, backend, monkeypatch).eval()
    ids = _ids()
    with torch.no_grad():
        stock_logits = stock(input_ids=ids, use_cache=False).logits
        recorded = []
        for candidate in (model, restored):
            with candidate.disable_adapter():
                _assert_bytes(candidate(input_ids=ids, use_cache=False).logits, stock_logits)
            with _router_observers(candidate.get_base_model(), ids.numel()) as (routes, _):
                logits = candidate(input_ids=ids, use_cache=False).logits
            assert not torch.equal(logits, stock_logits)
            recorded.append((logits, routes))
        (first_logits, first_routes), (second_logits, second_routes) = recorded
        _assert_bytes(first_logits, second_logits)
        assert first_routes.keys() == second_routes.keys()
        for key in first_routes:
            for actual, expected in zip(first_routes[key], second_routes[key], strict=True):
                _assert_bytes(actual, expected)

        ordinary_dir = tmp_path / "peft"
        model.save_pretrained(ordinary_dir, save_embedding_layers=False)
        ordinary_base = _load_base(pristine_checkpoint, backend, monkeypatch)
        _install(ordinary_base, "D")
        ordinary = PeftModel.from_pretrained(ordinary_base, ordinary_dir, autocast_adapter_dtype=False).eval()
        for key, param in live_adapter_tensors(ordinary).items():
            _assert_bytes(param, saved[key])
        _assert_bytes(ordinary(input_ids=ids, use_cache=False).logits, first_logits)

    visits = {}
    with ExitStack() as stack:
        for index, layer in enumerate(_layers(base)):
            visits[index] = []

            def record(_module, args, kwargs, *, index=index):
                hidden = args[0] if args else kwargs["hidden_states"]
                visits[index].append((hidden.shape[1], _visit_offset(args, kwargs)))

            stack.callback(layer.register_forward_pre_hook(record, with_kwargs=True).remove)
        generated = _read_generation(restored)
    expected = _read_generation(model)
    assert generated.sequences.shape == (1, ids.shape[1] + 3)
    assert len(generated.cache.layers) == DEPTH + (PASSES - 1) * (END - START)
    assert torch.equal(generated.sequences, expected.sequences)
    for index in range(DEPTH):
        offsets = OFFSETS if START <= index < END else (0,)
        assert visits[index] == [(length, offset) for length in (ids.shape[1], 1, 1) for offset in offsets]
    for left, right in zip(generated.scores, expected.scores, strict=True):
        _assert_bytes(left, right)
    uncached = _read_generation(restored, use_cache=False)
    assert torch.equal(generated.sequences, uncached.sequences)
    for cached_logits, uncached_logits in zip(generated.logits, uncached.logits, strict=True):
        gap = (cached_logits - uncached_logits).abs().max() / uncached_logits.abs().max().clamp(min=1e-12)
        assert gap < 1e-4

    if backend == "native":
        output = tmp_path / "fresh.pt"
        subprocess.run(
            [sys.executable, "-c", _FRESH_RELOAD, str(directory), str(output)],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            timeout=180,
        )
        fresh_ids, fresh_scores = torch.load(output, weights_only=True)
        assert torch.equal(fresh_ids, generated.sequences)
        for actual, want in zip(fresh_scores, generated.scores, strict=True):
            _assert_bytes(actual, want)


def _v1_manifest_bytes(directory, pristine, arm, *, grouped, eps):
    mode, tied, untied, readout = ARMS[arm]
    fields = {
        "schema": 1,
        "halo_implementation": "halo-inkling2-loop-routing-v1",
        "model_type": "inkling2_loop",
        "router_mode": mode,
        "tied_pass_control": tied,
        "untied_loop_attn_lora": untied,
        "message_readout_layers": list(readout or ()),
        "readout_rank": 8 if readout else None,
        "core_start": START,
        "core_end": END,
        "num_passes": PASSES,
        "cache_offsets": list(OFFSETS),
        "hidden_size": HIDDEN,
        "num_experts": EXPERTS,
        "rms_norm_eps": eps,
        "base_model": str(pristine),
        "base_revision": None,
        "fixture_identity": local_loop_base_identity(str(pristine)),
        "use_grouped_gemm": grouped,
        "attn_implementation": "eager",
        "dtype": "float32",
        "adapter_config_sha256": _digest(directory / ADAPTER_CONFIG_FILE),
        "adapter_weights_sha256": _digest(directory / ADAPTER_SAFETENSORS_FILE),
    }
    return (json.dumps(fields, indent=2, sort_keys=True) + "\n").encode()


@pytest.mark.parametrize("backend", ("native", "grouped-reference"))
def test_blap_roundtrip_and_resident_arm_switches(pristine_checkpoint, backend, monkeypatch, tmp_path):
    grouped = backend != "native"
    if grouped:
        monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
        monkeypatch.setattr(ep_config, "supports_grouped_mm", lambda: True)
    load_options = {
        "device": "cpu",
        "dtype": torch.float32,
        "attn_implementation": "eager",
        "use_grouped_gemm": grouped,
    }
    resident, _ = load_pristine_base(
        pristine_checkpoint, local_loop_base_identity(str(pristine_checkpoint)), **load_options
    )
    pristine = _read_generation(resident)
    pristine_state = {name: tensor.detach().clone() for name, tensor in resident.state_dict().items()}
    expected, specs = {}, {}
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1, use_grouped_gemm=grouped)
    for arm in (*BLAP_ARMS, "B", "D", "B_untied", "C", "C_untied"):
        directory = tmp_path / arm
        base = _load_base(pristine_checkpoint, backend, monkeypatch)
        _install(base, arm)
        model = _wrap(base, arm).eval()
        _perturb(model)
        expected[arm] = _read_generation(model)
        assert not torch.equal(expected[arm].logits[0], pristine.logits[0])
        save_peft_adapters(save_context(model, parallelism, has_ep_layers=grouped), str(directory))
        manifest_path = directory / LOOP_ROUTING_MANIFEST_FILE
        specs[arm] = spec = read_loop_adapter(directory)
        if arm in BLAP_ARMS:
            assert spec.manifest["schema"] == 2
            assert spec.manifest["halo_implementation"] == "halo-inkling2-loop-routing-v2"
            assert spec.manifest["blap_layers"] == list(range(START, END))
            assert spec.manifest["blap_rank"] == 8 and spec.manifest["blap_late_rank"] == 16
            assert spec.manifest["blap_late_layers"] == list(READOUT_LAYERS)
            assert spec.manifest["message_readout_layers"] == (list(READOUT_LAYERS) if arm == "E_blap_m2" else [])
        elif arm == "B":
            assert not manifest_path.exists()
        else:
            assert manifest_path.read_bytes() == _v1_manifest_bytes(
                directory,
                pristine_checkpoint,
                arm,
                grouped=grouped,
                eps=backbone_with_layers(base).config.rms_norm_eps,
            )
        standalone, _ = load_loop_adapter(directory, **load_options)
        saved, restored = live_adapter_tensors(model), live_adapter_tensors(standalone)
        assert restored.keys() == saved.keys()
        for name, tensor in restored.items():
            _assert_bytes(tensor, saved[name])
        _assert_cached_generation(standalone, expected[arm])
        with standalone.disable_adapter():
            _assert_cached_generation(standalone, pristine)
        del base, model, standalone

    first = None
    for arm in ("E_blap_m2", "B", "base", "D", "invalid", "E_blap"):
        if arm == "invalid":
            # Fail during restore, after PEFT has wrapped the private view.
            failed = shutil.copytree(specs["E_blap_m2"].path, tmp_path / arm)
            weights = failed / ADAPTER_SAFETENSORS_FILE
            tensors = load_file(weights)
            key = next(key for key in tensors if key.endswith(".lora_B.weight"))
            tensors[key] = tensors[key][1:].contiguous()
            save_file(tensors, weights)
            manifest_path = failed / LOOP_ROUTING_MANIFEST_FILE
            manifest = json.loads(manifest_path.read_text())
            manifest["adapter_weights_sha256"] = _digest(weights)
            manifest_path.write_text(json.dumps(manifest))
            bad_spec = read_loop_adapter(failed)
            rng = torch.get_rng_state()
            with pytest.raises(ValueError, match="shape"):
                load_adapter_view(resident, bad_spec, dtype=torch.float32, use_grouped_gemm=grouped)
            _assert_bytes(torch.get_rng_state(), rng)
            _assert_cached_generation(first, expected["E_blap_m2"])
        elif arm != "base":
            view = load_adapter_view(resident, specs[arm], dtype=torch.float32, use_grouped_gemm=grouped)
            _assert_cached_generation(view, expected[arm])
            with view.disable_adapter():
                _assert_cached_generation(view, pristine)
            if first is None:
                first = view
            else:
                first_storage = {p.data_ptr() for p in live_adapter_tensors(first).values()}
                assert first_storage.isdisjoint(p.data_ptr() for p in live_adapter_tensors(view).values())
        _assert_cached_generation(resident, pristine)
        assert resident.state_dict().keys() == pristine_state.keys()
        for name, tensor in resident.state_dict().items():
            _assert_bytes(tensor, pristine_state[name])
    _assert_cached_generation(first, expected["E_blap_m2"])


def test_v2_manifest_rejects_mismatched_fields_and_payload(pristine_checkpoint, monkeypatch, tmp_path, subtests):
    directory = tmp_path / "adapter"
    base = _load_base(pristine_checkpoint, "native", monkeypatch)
    _install(base, "E_blap_m2")
    model = _wrap(base, "E_blap_m2")
    save_peft_adapters(save_context(model), str(directory))
    manifest_path = directory / LOOP_ROUTING_MANIFEST_FILE
    manifest = read_loop_routing_manifest(str(directory))
    cached = read_loop_adapter(directory)
    for key in ("blap_rank", "blap_late_rank", "blap_layers", "blap_late_layers"):
        with subtests.test(missing=key):
            manifest_path.write_text(json.dumps({k: v for k, v in manifest.items() if k != key}))
            with pytest.raises(ValueError, match="schema"):
                read_loop_routing_manifest(str(directory))
    for fields, pattern in (
        ({"schema": 3}, "schema"),
        ({"schema": 1}, "schema"),
        ({"halo_implementation": "halo-inkling2-loop-routing-v1"}, "schema"),
        ({"router_mode": "message_readout"}, "router/attention design"),
        ({"router_mode": "blap"}, "message readout"),
        ({"blap_layers": [START, END - 1]}, "blap_layers"),
        ({"blap_rank": True}, "blap_rank"),
        ({"blap_late_rank": 0}, "blap_late_rank"),
        ({"blap_late_layers": list(reversed(READOUT_LAYERS))}, "blap_late_layers"),
        ({"blap_late_layers": [START]}, "shape"),
        ({"blap_late_rank": 8}, "shape"),
        ({"tied_pass_control": True}, "shape"),
        ({"adapter_config_sha256": "0" * 64}, "SHA-256 mismatch"),
        ({"adapter_weights_sha256": "0" * 64}, "SHA-256 mismatch"),
    ):
        with subtests.test(fields=fields):
            manifest_path.write_text(json.dumps({**manifest, **fields}))
            with pytest.raises(ValueError, match=pattern):
                read_loop_routing_manifest(str(directory))

    manifest_path.write_text(json.dumps(manifest))
    cached.manifest["blap_rank"] = 2**40
    resident, _ = load_pristine_base(
        pristine_checkpoint,
        local_loop_base_identity(str(pristine_checkpoint)),
        device="cpu",
        dtype=torch.float32,
        attn_implementation="eager",
        use_grouped_gemm=False,
    )
    monkeypatch.setattr(
        "competition.broadsheet.loop_adapter.apply_inkling2_loop_routing",
        Mock(side_effect=AssertionError("installed controls before checking saved ranks")),
    )
    with pytest.raises(ValueError, match="differs from the verified checkpoint"):
        load_adapter_view(resident, cached, dtype=torch.float32, use_grouped_gemm=False)
    manifest_path.write_text(json.dumps(cached.manifest))
    with pytest.raises(ValueError, match="slope.*shape"):
        read_loop_adapter(directory)
    with pytest.raises(ValueError, match="slope.*shape"):
        load_adapter_view(resident, cached, dtype=torch.float32, use_grouped_gemm=False)
    with pytest.raises(ValueError, match="slope.*shape"):
        restore_adapters(str(directory), model, is_cp_mode=False)
    with pytest.raises(ValueError, match="shape"):
        load_loop_adapter(
            directory, device="cpu", dtype=torch.float32, attn_implementation="eager", use_grouped_gemm=False
        )


@pytest.mark.parametrize(
    ("mode", "repeats", "per_block", "sink_layers"),
    [
        pytest.param("blap", 1, False, [START], id="custom-placement"),
        pytest.param("off", 3, True, [], id="alpha-only"),
        pytest.param("blap", 2, False, [], id="subpass-only"),
        pytest.param("blap", 3, True, [START, END - 1], id="all-controls"),
    ],
)
@torch.no_grad()
def test_v5_roundtrip(mode, repeats, per_block, sink_layers, tmp_path, monkeypatch):
    pristine = tmp_path / "pristine"
    layer_types = ["hybrid" if i in (START, END - 1) else "hybrid_sliding" for i in range(DEPTH)]
    _tiny(layer_types=layer_types).save_pretrained(pristine)
    word_level_tokenizer(("question", "yes", "no")).save_pretrained(pristine)
    base = _load_base(pristine, "native", monkeypatch)
    blap = mode == "blap"
    untied = blap and repeats > 1
    irou_layers = [START + 1] if sink_layers else []
    design = resolve_inkling2_loop_design(
        base,
        router_mode=mode,
        middle_pass_repeats=repeats,
        per_block_middle_pass_alpha=per_block,
        subpass_blap=blap and repeats > 1,
        irou_layers=irou_layers or None,
        sink_layers=sink_layers or None,
        untied_loop_attn_lora=untied,
        **(BLAP_OPTIONS if blap else {}),
    )
    apply_inkling2_loop_routing(base, design)
    args = replace(
        _model_arguments("E_blap" if blap else "B"),
        middle_pass_repeats=repeats,
        untied_loop_attn_lora=untied,
        lora_modules_to_save=["mlp.gate", "loop_router_control"],
        lora_dropout=0.125 if repeats == 1 else 0.0,
    )
    model = get_peft_model(base, build_peft_config(base, args), autocast_adapter_dtype=False).eval()
    ids = _ids()
    initial = model(input_ids=ids, use_cache=False).logits
    live = live_adapter_tensors(model)
    rng = torch.Generator().manual_seed(35)
    for key, tensor in live.items():
        if ".loop_router_control." in key:
            tensor.normal_(std=0.1, generator=rng)
    expected = model(input_ids=ids, use_cache=False).logits
    assert not torch.equal(initial, expected)

    directory = tmp_path / "adapter"
    save_peft_adapters(save_context(model), str(directory))
    manifest = read_loop_adapter(directory).manifest
    assert manifest["schema"] == 5 and manifest["middle_pass_repeats"] == repeats
    assert manifest["per_block_middle_pass_alpha"] is per_block
    assert manifest["num_message_blocks"] == (2 if per_block else 0)
    assert manifest["subpass_blap"] is (blap and repeats > 1)
    assert manifest["irou_layers"] == irou_layers and manifest["sink_layers"] == sink_layers
    restored, _ = load_loop_adapter(
        directory, device="cpu", dtype=torch.float32, attn_implementation="eager", use_grouped_gemm=False
    )
    rebuilt = live_adapter_tensors(restored)
    saved = load_file(directory / ADAPTER_SAFETENSORS_FILE)
    assert rebuilt.keys() == saved.keys() == live.keys()
    for key, tensor in rebuilt.items():
        _assert_bytes(saved[key], live[key])
        _assert_bytes(tensor, live[key])
    _assert_bytes(restored(input_ids=ids, use_cache=False).logits, expected)
    _assert_cached_generation(restored, _read_generation(model))


@pytest.mark.parametrize("repeats", [1, 3])
def test_v5_rejects_inconsistent_manifest_and_payload(pristine_checkpoint, monkeypatch, tmp_path, repeats, subtests):
    base = _load_base(pristine_checkpoint, "native", monkeypatch)
    design = resolve_inkling2_loop_design(
        base,
        router_mode="blap",
        untied_loop_attn_lora=True,
        irou_layers=[START],
        sink17=True,
        middle_pass_repeats=repeats,
        subpass_blap=repeats > 1,
        per_block_middle_pass_alpha=repeats > 1,
        **BLAP_OPTIONS,
    )
    apply_inkling2_loop_routing(base, design)
    save_peft_adapters(save_context(_wrap(base, "E_blap")), str(tmp_path))
    manifest = read_loop_adapter(tmp_path).manifest
    assert manifest["schema"] == 5 and manifest["middle_pass_repeats"] == repeats
    assert manifest["irou_layers"] == [START] and manifest["sink_layers"] == [END - 1]
    manifest_path = tmp_path / LOOP_ROUTING_MANIFEST_FILE
    manifest_path.write_text(json.dumps({k: v for k, v in manifest.items() if k != "sink_layers"}))
    with pytest.raises(ValueError, match="schema"):
        read_loop_adapter(tmp_path)
    cases = [
        ({"subpass_blap": 1}, "subpass_blap"),
        ({"per_block_middle_pass_alpha": 0}, "per_block_middle_pass_alpha"),
        ({"num_message_blocks": True}, "num_message_blocks"),
        ({"irou_layers": []}, "irou_layers"),
        ({"irou_layers": [START, START]}, "irou_layers"),
        ({"irou_layers": [END, START]}, "irou_layers"),
        ({"sink_layers": [False]}, "sink_layers"),
        ({"sink_layers": [END - 1, START]}, "sink_layers"),
        ({"irou_layers": [START + 1]}, r"missing.*irou"),
        ({"sink_layers": [START]}, r"missing.*sink"),
    ]
    if repeats == 1:
        cases.extend(
            [
                ({"per_block_middle_pass_alpha": True}, "per_block_middle_pass_alpha"),
                ({"subpass_blap": True}, "subpass_blap"),
                ({"num_message_blocks": 1}, "num_message_blocks"),
                ({"irou_layers": list(range(START, END))}, "legacy schema"),
            ]
        )
    else:
        cases.extend(
            [
                ({"num_message_blocks": 0}, "num_message_blocks"),
                ({"num_message_blocks": 1}, r"middle_pass_alpha.*shape"),
                ({"subpass_blap": False}, r"unexpected.*subpass_slope_up"),
            ]
        )
    for changes, reason in cases:
        with subtests.test(changes=changes):
            manifest_path.write_text(json.dumps(manifest | changes))
            with pytest.raises(ValueError, match=reason):
                read_loop_adapter(tmp_path)

    if repeats > 1:
        weights = tmp_path / ADAPTER_SAFETENSORS_FILE
        saved = load_file(weights)
        alpha = next(k for k in saved if k.endswith(".middle_pass_alpha"))
        slope = next(k for k in saved if k.endswith(f".layers.{END - 1}.loop_router_control.subpass_slope_up"))
        assert saved[alpha].shape == (repeats - 1, 2)
        assert saved[slope].shape == (repeats - 1, BLAP_OPTIONS["blap_late_rank"], EXPERTS)
        for key, bad_tensor in (
            (alpha, saved[alpha][:, 0]),
            (slope, saved[slope].transpose(1, 2)),
            (slope, saved[slope].to(torch.bfloat16)),
        ):
            with subtests.test(key=key, shape=bad_tensor.shape, dtype=bad_tensor.dtype):
                replacement = tmp_path / "replacement.safetensors"
                save_file(saved | {key: bad_tensor.contiguous()}, replacement)
                replacement.replace(weights)
                manifest_path.write_text(json.dumps(manifest | {"adapter_weights_sha256": _digest(weights)}))
                with pytest.raises(ValueError, match=rf"{key} .*requires shape .* and dtype F32"):
                    read_loop_adapter(tmp_path)


def test_strict_restore_refuses_corrupt_adapters_before_copying(pristine_checkpoint, monkeypatch, tmp_path, subtests):
    source = tmp_path / "adapter"
    _train_and_save(pristine_checkpoint, source, "native", monkeypatch)
    base = _load_base(pristine_checkpoint, "native", monkeypatch)
    _install(base, "D")
    model = _wrap(base, "D")
    live = live_adapter_tensors(model)
    before = {key: param.detach().clone() for key, param in live.items()}
    cases = {
        "missing-manifest": r"router_design.json.*missing",
        "wrong-backend": r"use_grouped_gemm",
        "wrong-design": r"message_readout_layers",
        "wrong-fixture": r"fixture_identity",
        "wrong-scaling": r"scaling|lora_alpha",
        "missing-pass-target": r"pass-indexed attention",
        "bad-digest": r"SHA-256",
        "missing-key": r"missing",
        "missing-gates": r"mlp.gate",
        "extra-key": r"extra|unexpected",
        "wrong-shape": r"shape",
        "wrong-dtype": r"dtype",
    }
    for corruption, reason in cases.items():
        with subtests.test(corruption):
            target = shutil.copytree(source, tmp_path / corruption)
            manifest_path = target / LOOP_ROUTING_MANIFEST_FILE
            config_path = target / ADAPTER_CONFIG_FILE
            manifest = json.loads(manifest_path.read_text())
            config = json.loads(config_path.read_text())
            weights = target / ADAPTER_SAFETENSORS_FILE
            if corruption == "missing-manifest":
                manifest_path.unlink()
            else:
                if corruption == "wrong-backend":
                    manifest["use_grouped_gemm"] = True
                elif corruption == "wrong-design":
                    manifest["message_readout_layers"] = [START, END - 1]
                elif corruption == "wrong-fixture":
                    manifest["fixture_identity"] = config["revision"] = "different-pristine-weights"
                elif corruption == "wrong-scaling":
                    config["lora_alpha"] *= 2
                elif corruption == "missing-pass-target":
                    config["target_modules"] = [t for t in config["target_modules"] if not t.endswith("by_pass.1")]
                elif corruption == "bad-digest":
                    manifest["adapter_weights_sha256"] = "0" * 64
                else:
                    state = load_file(weights)
                    key = next(key for key in sorted(state) if key.endswith(".lora_B.weight"))
                    if corruption == "missing-key":
                        del state[key]
                    elif corruption == "missing-gates":
                        config["modules_to_save"].remove("mlp.gate")
                        state = {k: v for k, v in state.items() if ".mlp.gate." not in k}
                    elif corruption == "extra-key":
                        state[f"{key}.extra"] = state[key].clone()
                    elif corruption == "wrong-shape":
                        state[key] = state[key][1:].contiguous()
                    else:
                        state[key] = state[key].to(torch.bfloat16)
                    save_file(state, weights)
                    manifest["adapter_weights_sha256"] = _digest(weights)
                config_path.write_text(json.dumps(config))
                manifest["adapter_config_sha256"] = _digest(config_path)
                manifest_path.write_text(json.dumps(manifest))
            with pytest.raises(ValueError, match=reason):
                restore_adapters(str(target), model, is_cp_mode=False)
            for key, parameter in live.items():
                _assert_bytes(parameter, before[key])
    for adapter in (source, tmp_path / "missing-manifest"):
        for streaming in (False, True):
            with pytest.raises(ValueError, match="cannot be merged"):
                merge_peft_adapter(str(adapter), str(tmp_path / "merged"), streaming=streaming)
    assert not (tmp_path / "merged").exists()


def test_unrelated_by_pass_adapter_needs_no_manifest(tmp_path):
    (tmp_path / ADAPTER_CONFIG_FILE).write_text(json.dumps({"target_modules": ["encoder.by_pass.0"]}))
    save_file({"encoder.by_pass.0.lora_A.weight": torch.ones(1, 1)}, tmp_path / ADAPTER_SAFETENSORS_FILE)
    assert read_loop_routing_manifest(str(tmp_path)) is None


def test_legacy_adapter_initialization_checks_base_and_revision(pristine_checkpoint, monkeypatch, tmp_path):
    base = _load_base(pristine_checkpoint, "native", monkeypatch)
    model = _wrap(base, "B")
    directory = tmp_path / "legacy"
    save_peft_adapters(save_context(model), str(directory))
    assert not (directory / LOOP_ROUTING_MANIFEST_FILE).exists()
    fresh = _wrap(_load_base(pristine_checkpoint, "native", monkeypatch), "B")
    assert restore_adapters(str(directory), fresh, is_cp_mode=False, weights_only=True)

    path = directory / ADAPTER_CONFIG_FILE
    config = json.loads(path.read_text())
    for field in ("base_model_name_or_path", "revision"):
        path.write_text(json.dumps({**config, field: "wrong-pristine-base"}))
        with pytest.raises(ValueError, match="Adapter base mismatch"):
            restore_adapters(str(directory), fresh, is_cp_mode=False, weights_only=True)


@pytest.mark.parametrize("arm", ("D", "E_blap_m2"))
@pytest.mark.parametrize("bf16_optimizer", [False, True], ids=["stock-adamw", "adamw-bf16"])
def test_optimizer_control_lr_and_same_round_resume(arm, bf16_optimizer, tmp_path):
    base = _tiny()
    _install(base, arm)
    model = _wrap(base, arm)
    args = TrainingArguments(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        optim="adamw_torch",
        learning_rate=0.001,
        weight_decay=0.02,
        report_to="none",
    )
    decay_names = {name for name, _ in model.named_parameters() if not name.endswith((".pass_bias", ".slope_up"))}
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}

    def build(policy, control_lr):
        config = make_parallelism_config(world_size=1, gpus_per_node=1, loop_router_control_lr=control_lr)
        return build_optimizer(
            policy,
            args,
            decay_names,
            bf16_optimizer=bf16_optimizer,
            config=config,
            has_ep_layers=False,
            get_optimizer_cls_and_kwargs=Trainer.get_optimizer_cls_and_kwargs,
        )

    legacy = build(model, None)
    if bf16_optimizer:
        assert [group["param_names"] for group in legacy.param_groups] == [
            [name for name in trainable if name in decay_names],
            [name for name in trainable if name not in decay_names],
        ]
    else:
        assert legacy is None

    control_lr = args.learning_rate * 3
    optimizer = build(model, control_lr)
    assert len(optimizer.param_groups) == 4
    assert Counter(id(p) for group in optimizer.param_groups for p in group["params"]) == Counter(
        id(p) for p in trainable.values()
    )
    for group, (control, decay) in zip(
        optimizer.param_groups, [(False, True), (False, False), (True, True), (True, False)], strict=True
    ):
        names = [
            name
            for name in trainable
            if ("loop_router_control" in name.split(".")) is control and (name in decay_names) is decay
        ]
        assert group["param_names"] == names
        assert all(param is trainable[name] for name, param in zip(names, group["params"], strict=True))
        assert group["weight_decay"] == (args.weight_decay if decay else 0.0)
        assert group["lr"] == (control_lr if control else args.learning_rate)

    def step(policy, optimizer, scheduler):
        ids = _ids(2)
        optimizer.zero_grad(set_to_none=True)
        policy(input_ids=ids, labels=ids, use_cache=False).loss.backward()
        optimizer.step()
        scheduler.step()

    schedule = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    step(model, optimizer, schedule)
    assert optimizer.param_groups[2]["lr"] / optimizer.param_groups[0]["lr"] == pytest.approx(3.0)
    torch.save(optimizer.state_dict(), tmp_path / "optimizer.pt")
    torch.save(schedule.state_dict(), tmp_path / "scheduler.pt")
    rebuilt = copy.deepcopy(model)

    def resume(requested_control_lr):
        trainer = Trainer(model=rebuilt, args=args, optimizers=(build(rebuilt, requested_control_lr), None))
        trainer.create_optimizer()
        trainer.lr_scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, step_size=1, gamma=0.5)
        ctx = load_context(
            rebuilt,
            make_parallelism_config(world_size=1, gpus_per_node=1, loop_router_control_lr=requested_control_lr),
            optimizer=trainer.optimizer,
            lr_scheduler=trainer.lr_scheduler,
            super_load_optimizer_and_scheduler=trainer._load_optimizer_and_scheduler,
        )
        OptimizerShardStore(ctx).load(str(tmp_path))
        return trainer.optimizer, trainer.lr_scheduler

    with pytest.raises(RuntimeError, match="weights-only"):
        resume(control_lr * 2)
    with pytest.raises(RuntimeError, match="weights-only"):
        resume(None)
    restored_optimizer, restored_schedule = resume(control_lr)
    step(model, optimizer, schedule)
    step(rebuilt, restored_optimizer, restored_schedule)
    assert restored_schedule.get_last_lr() == schedule.get_last_lr()
    for name, param in rebuilt.named_parameters():
        if param.requires_grad:
            _assert_bytes(param, trainable[name])


def _offline_trainer(base, output_dir, tokenizer, parallelism, *, bf16=False, arm="D"):
    dataset = Dataset.from_dict(
        {
            "prompt": ["question question"],
            "completions": [["yes yes", "no no"]],
            "rewards": [[1.0, -1.0]],
        }
    )
    return OfflineGRPOTrainer(
        model=base,
        peft_config=build_peft_config(base, _model_arguments(arm)),
        args=OfflineGRPOConfig(
            output_dir=str(output_dir),
            kl_beta=0.1,
            use_cpu=True,
            bf16=bf16,
            gradient_checkpointing=False,
            max_steps=1,
            learning_rate=0.01,
            max_prompt_length=16,
            max_completion_length=16,
            dataset_num_proc=1,
            per_device_train_batch_size=2,
            remove_unused_columns=False,
            save_strategy="no",
            report_to="none",
        ),
        train_dataset=dataset,
        processing_class=tokenizer,
        parallelism_config=parallelism,
        moe_balancing="none",
    )


def test_offline_round_begins_with_saved_policy_and_stock_kl(pristine_checkpoint, monkeypatch, tmp_path):
    directory = tmp_path / "trained"
    trained = _train_and_save(pristine_checkpoint, directory, "native", monkeypatch)
    base = _load_base(pristine_checkpoint, "native", monkeypatch)
    _install(base, "D")
    tokenizer = word_level_tokenizer(("question", "yes", "no"))
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)
    model_config = _model_arguments("D")
    options = SimpleNamespace(output_dir=str(tmp_path / "round"), resume_from_checkpoint=None)
    source = resolve_initial_adapter_dir(str(directory), options, model_config)
    trainer = _offline_trainer(base, options.output_dir, tokenizer, parallelism)
    assert restore_adapters(source, trainer.model, is_cp_mode=False, weights_only=True)
    assert trainer.state.global_step == 0 and trainer.optimizer is None and trainer.lr_scheduler is None
    assert trainer.ref_model is None

    stock = _load_base(pristine_checkpoint, "native", monkeypatch).eval()
    batch = trainer.data_collator([trainer.train_dataset[index] for index in range(len(trainer.train_dataset))])
    assert batch["advantage"].numel() == 2 and batch["advantage"].min() < 0 < batch["advantage"].max()
    joined = trainer._joined_rows(batch)
    trainer.model.eval()
    with torch.no_grad():
        start = trainer._get_per_token_logps(trainer.model, *joined)
        _assert_bytes(start, trainer._get_per_token_logps(trained, *joined))
        stock_logps = trainer._get_per_token_logps(stock, *joined)
        with trainer._reference_policy() as reference:
            _assert_bytes(trainer._get_per_token_logps(reference, *joined), stock_logps)
    assert not torch.equal(start, stock_logps)

    trainer.train()
    assert trainer.state.global_step == 1 and trainer.optimizer.state
    trainer.model.eval()
    with torch.no_grad():
        updated = trainer._get_per_token_logps(trainer.model, *joined)
    assert torch.isfinite(updated).all()
    assert not torch.equal(updated, start)

    options.resume_from_checkpoint = "true"
    with pytest.raises(ValueError, match=r"initial_adapter_dir.*resume_from_checkpoint"):
        resolve_initial_adapter_dir(source, options, model_config)
    options.resume_from_checkpoint = None
    (Path(options.output_dir) / "stale").touch()
    with pytest.raises(ValueError, match="fresh"):
        resolve_initial_adapter_dir(source, options, model_config)
    options.output_dir = str(tmp_path / "next")
    missing_config = shutil.copytree(directory, tmp_path / "incomplete")
    (missing_config / ADAPTER_CONFIG_FILE).unlink()
    with pytest.raises(FileNotFoundError, match=ADAPTER_CONFIG_FILE):
        resolve_initial_adapter_dir(str(missing_config), options, model_config)
    missing_payload = shutil.copytree(directory, tmp_path / "missing-payload")
    (missing_payload / ADAPTER_SAFETENSORS_FILE).unlink()
    with pytest.raises(ValueError, match=r"unmerged PEFT adapter"):
        resolve_initial_adapter_dir(str(missing_payload), options, model_config)


def _assert_live_dtypes(model, original_gates):
    base = model.get_base_model()
    for index, layer in enumerate(_layers(base)):
        _assert_bytes(_active(layer.mlp.gate).weight, original_gates[index])
        if START <= index < END:
            control = _active(layer.loop_router_control)
            assert all(param.dtype == torch.float32 for param in control.parameters())
            for path in INKLING2_ATTENTION_LINEARS:
                banks = layer.self_attn.get_submodule(path).by_pass
                assert all(bank.base_layer.weight is banks[0].base_layer.weight for bank in banks)
    factors = [p for name, p in model.named_parameters() if p.requires_grad and ".lora_" in name]
    assert len(factors) == (DEPTH + (PASSES - 1) * (END - START)) * 5 * 2
    assert {p.dtype for p in factors} == {torch.bfloat16}


def test_legacy_mini_peft_gates_follow_fp32_master_casts():
    base = _tiny().to(torch.bfloat16)
    model = _wrap(base, "B")
    gates = [layer.mlp.gate for layer in _layers(base)]
    trainer = SimpleNamespace(
        model=model,
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1, fp32_non_ep_params=True),
        _get_ep_param_ids=set,
        _top_level_model=lambda: model,
    )
    assert all(_active(gate).weight.dtype == torch.bfloat16 for gate in gates)
    ModeSetupMixin._cast_peft_params_to_compute_dtype(trainer)
    assert all(_active(gate).weight.dtype == torch.float32 for gate in gates)
    assert all(gate.original_module.weight.dtype == torch.bfloat16 for gate in gates)
    ModeSetupMixin._upcast_non_ep_params_to_fp32(trainer)
    assert all(gate.original_module.weight.dtype == torch.float32 for gate in gates)


@pytest.mark.parametrize("arm", ("D", "E_blap_m2"))
@pytest.mark.parametrize("backend", ["native", "grouped-reference"])
def test_trainer_preserves_control_dtype(pristine_checkpoint, backend, arm, monkeypatch, tmp_path):
    tokenizer = word_level_tokenizer(("question", "yes", "no"))
    base = _load_base(pristine_checkpoint, backend, monkeypatch, dtype=torch.bfloat16)
    pristine_gates = [layer.mlp.gate.weight.detach().clone() for layer in _layers(base)]
    assert {gate.dtype for gate in pristine_gates} == {torch.bfloat16}
    _install(base, arm)
    parallelism = make_parallelism_config(
        world_size=1, gpus_per_node=1, use_grouped_gemm=backend != "native", bf16_optimizer=False
    )
    args = SFTConfig(
        output_dir=str(tmp_path / "sft"),
        use_cpu=True,
        bf16=True,
        max_length=24,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        report_to="none",
    )
    ids = _ids()[0].tolist()
    trainer = DistributedSFTTrainer(
        model=base,
        peft_config=build_peft_config(base, _model_arguments(arm)),
        args=args,
        train_dataset=Dataset.from_dict({"input_ids": [ids], "labels": [ids]}),
        processing_class=tokenizer,
        parallelism_config=parallelism,
        moe_balancing="none",
    )
    _assert_live_dtypes(trainer.model, pristine_gates)
    directory = tmp_path / "sft-adapter"
    save_peft_adapters(save_context(trainer.model, parallelism, has_ep_layers=backend != "native"), str(directory))
    offline = _load_base(pristine_checkpoint, backend, monkeypatch, dtype=torch.bfloat16)
    _install(offline, arm)
    round_trainer = _offline_trainer(offline, tmp_path / "offline", tokenizer, parallelism, bf16=True, arm=arm)
    assert restore_adapters(str(directory), round_trainer.model, is_cp_mode=False, weights_only=True)
    _assert_live_dtypes(round_trainer.model, pristine_gates)
    tokenizer.pad_token = "yes"
    tokenizer.save_pretrained(directory)
    with monkeypatch.context() as setup:
        setup.setattr(ep_config, "supports_grouped_mm", lambda: True)
        rebuilt, tokenizer = load_loop_adapter(
            directory,
            device="cpu",
            dtype=torch.bfloat16,
            attn_implementation="eager",
            use_grouped_gemm=backend != "native",
        )
    assert tokenizer.pad_token == "yes" and rebuilt.generation_config.pad_token_id == tokenizer.pad_token_id
    saved = live_adapter_tensors(trainer.model)
    actual = live_adapter_tensors(rebuilt)
    assert actual.keys() == saved.keys()
    for key in saved:
        _assert_bytes(actual[key], saved[key])


def test_recipe_inputs(tmp_path, subtests):
    parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    root = Path(__file__).resolve().parents[1] / "competition" / "configs"
    cpu_flags = ["--use_cpu=true", "--bf16=false"]
    sources = set()
    for name in (*ARMS, "smoke"):
        with subtests.test(name):
            template = "B" if name == "B_untied" else name
            flags = [*cpu_flags, "--untied_loop_attn_lora=true"] if name == "B_untied" else cpu_flags
            filename = str(root / f"inkling2-{template}.yaml")
            script, training, model, parallel = parser.parse_dict(parser.load_values([filename, *flags]))
            expected = ARMS["D" if name == "smoke" else name][:3]
            assert (model.inkling2_loop_router, model.tied_pass_control, model.untied_loop_attn_lora) == expected
            readout = [14, 15, 16, 17] if expected[0] in ("message_readout", "blap_message_readout") else None
            assert model.message_readout_layers == readout
            assert (model.blap_rank, model.blap_late_rank, model.blap_late_layers) == (
                (8, 16, [14, 15, 16, 17]) if name in BLAP_ARMS else (None, None, None)
            )
            assert parallel.loop_router_control_lr == (None if template == "B" else 1e-5)
            assert script.assistant_message_template == "<|message_model|>"
            assert script.train_on_completions_only and training.packing
            assert script.test_size is None and not training.padding_free
            assert model.attn_implementation == "sdpa" and parallel.expert_parallel_size == 1
            assert parallel.use_grouped_gemm and parallel.frozen_quantized_experts is False
            assert training.max_steps == (2 if name == "smoke" else 20)
            sources.add(script.dataset)
    assert sources == {str(OUTPUT)}
    recipe = str(root / "inkling2-D.yaml")
    values = parser.load_values([recipe, *cpu_flags, "--loop_router_control_lr=3e-5"])
    script, training, _, parallel = parser.parse_dict(values)
    assert parallel.loop_router_control_lr == 3e-5
    with pytest.raises(ValueError, match="Unknown CLI override.*loop_router_control_lrr"):
        parser.load_values([recipe, *cpu_flags, "--loop_router_control_lrr=3e-5"])
    for layers in ([], [14, 14], [True], ["14"], [-1]):
        with pytest.raises(ValueError, match="message_readout_layers"):
            parser.parse_dict({**values, "message_readout_layers": layers})
    with pytest.raises(ValueError, match="lora_target_parameters"):
        parser.parse_dict(
            {
                **parser.load_values([str(root / "inkling2-C.yaml"), *cpu_flags]),
                "use_grouped_gemm": False,
                "lora_target_parameters": ["mlp.experts.gate_up_proj"],
            }
        )

    dataset_path = tmp_path / "local-sealed-splits"
    train = [{"id": "train-1", "messages": [{"role": "assistant", "content": None, "tool_calls": []}]}]
    dev = [{"id": "dev-1", "messages": []}]
    rehearsal = [{"id": "train-1", "tools": [{"type": "function"}]}]
    with pytest.raises(ValueError, match="Duplicate"):
        build_splits(train, train, rehearsal)
    build_splits(train, dev, rehearsal).save_to_disk(dataset_path)
    loaded = load_dataset_from_source(str(dataset_path))
    assert set(loaded) == {"train", "test"}
    assert set(loaded["train"]["id"]) == {"train-1"}
    assert set(loaded["test"]["id"]) == {"dev-1"}
    assert json.loads(loaded["train"][0]["messages"]) == train[0]["messages"]
    assert json.loads(loaded["train"][0]["tools"]) == rehearsal[0]["tools"]
    assert json.loads(loaded["test"][0]["tools"]) == []

    marker = script.assistant_message_template
    words = ("sys", "system", "usr", "user", marker, "thinking", "call", "tool", "result", "answer", "pad")
    tokenizer = word_level_tokenizer(words)
    tokenizer.backend_tokenizer.add_special_tokens([marker])
    tokenizer.pad_token = "pad"
    collator = select_data_collator(
        tokenizer,
        train_on_completions_only=script.train_on_completions_only,
        packing=training.packing,
        assistant_message_template=marker,
    )
    tokens = tokenizer.convert_tokens_to_ids(
        [
            "sys",
            "system",
            "usr",
            "user",
            marker,
            "thinking",
            "call",
            "<eos>",
            "tool",
            "result",
            marker,
            "answer",
            "<eos>",
        ]
    )
    packed = collator(
        [
            {"input_ids": tokens + tokens, "seq_lengths": [len(tokens), len(tokens)]},
            {"input_ids": tokens, "seq_lengths": [len(tokens)]},
        ]
    )
    expected = [-100] * len(tokens)
    # Packed completion spans include the assistant marker and the terminating EOS.
    expected[4:8] = tokens[4:8]
    expected[10:13] = tokens[10:13]
    assert packed["input_ids"].tolist() == [tokens * 3]
    assert packed["labels"].tolist() == [expected * 3]
    assert packed["position_ids"].tolist() == [list(range(len(tokens))) * 3]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
