"""Repeated middle visits on a tiny Inkling-2-Mini: adapter selection, cache state, training and reload."""

import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import replace

import pytest
import torch
from peft import get_peft_model
from safetensors.torch import load_file

from competition.broadsheet.loop_adapter import load_adapter_view, load_pristine_base, read_loop_adapter
from halo.checkpoint.format import ADAPTER_SAFETENSORS_FILE
from halo.checkpoint.loop_routing import LOOP_ROUTING_MANIFEST_FILE
from halo.checkpoint.parallel.adapters import live_adapter_tensors, save_peft_adapters
from halo.model_loading.dtype import cast_parameters_to_run_dtype
from halo.model_loading.parallel.peft_setup import build_peft_config
from halo.models.families.inkling2_loop_routing import apply_inkling2_loop_routing, resolve_inkling2_loop_design
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.moe.family_specs import INKLING2_ATTENTION_LINEARS
from tests.common.checkpoint_io import save_context
from tests.common.tiny_models import word_level_tokenizer
from tests.cpu.models.test_inkling2_irou_sink17 import _base, _controls, _enabled, _perturb_new_controls
from tests.test_inkling2_loop_routing import (
    BLAP_OPTIONS,
    DEPTH,
    END,
    START,
    _active,
    _assert_bytes,
    _assert_cached_generation,
    _cpu_model_settings,  # noqa: F401 - installs the family patches and limits tiny CPU matmuls to one thread
    _ids,
    _install,
    _layers,
    _load_base,
    _model_arguments,
    _perturb,
    _prepare_backend,
    _read_generation,
    _wrap,
)


def _repeated_model(base, repeats, *, late_controls=True, perturb=True):
    design = resolve_inkling2_loop_design(
        base,
        router_mode="blap",
        untied_loop_attn_lora=True,
        irou=late_controls,
        sink17=late_controls,
        middle_pass_repeats=repeats,
        **BLAP_OPTIONS,
    )
    apply_inkling2_loop_routing(base, design)
    model = _wrap(base, "E_blap").eval()
    if perturb:
        _perturb(model)
        if late_controls:
            _perturb_new_controls(model)
    return model


@pytest.mark.parametrize("repeats", [0, -1, True, 1.5])
def test_repeats_requires_a_positive_integer(repeats):
    with pytest.raises(ValueError, match="middle_pass_repeats"):
        resolve_inkling2_loop_design(_base(), router_mode="blap", middle_pass_repeats=repeats)


@pytest.mark.parametrize(
    ("repeats", "late_controls", "backend"),
    [
        (1, False, "native"),
        (1, True, "native"),
        (2, False, "native"),
        (2, True, "native"),
        (2, True, "grouped"),
        (3, True, "native"),
    ],
)
@torch.no_grad()
def test_zero_gates_preserve_stock_e_blap_and_run_the_middle_banks(repeats, late_controls, backend, monkeypatch):
    def base_for_run():
        base = _base()
        if backend == "grouped":
            cast_parameters_to_run_dtype(base, torch.bfloat16)
            _prepare_backend(base, backend, monkeypatch)
        return base

    if late_controls:
        baseline = _enabled(base_for_run())
        _perturb_new_controls(baseline)
    else:
        base = base_for_run()
        _install(base, "E_blap")
        baseline = _wrap(base, "E_blap").eval()
    _perturb(baseline)
    model = _repeated_model(base_for_run(), repeats, late_controls=late_controls)

    stock = live_adapter_tensors(baseline)
    live = live_adapter_tensors(model)
    for key, tensor in stock.items():
        _assert_bytes(live[key], tensor)
    added = live.keys() - stock.keys()
    if repeats == 1:
        assert not added
    else:
        [gate_key] = added
        assert gate_key.endswith(f".layers.{END - 1}.loop_router_control.middle_pass_alpha")
        gate = live[gate_key]
        assert gate.requires_grad and gate.dtype == torch.float32
        _assert_bytes(gate, torch.zeros(repeats - 1))
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == (
        sum(p.numel() for p in baseline.parameters() if p.requires_grad) + repeats - 1
    )

    ids = _ids()
    expected = baseline(input_ids=ids, labels=ids, use_cache=False)
    schedule = [0, *([1] * repeats), 2]
    selected = defaultdict(list)
    with ExitStack() as stack:
        for index, (layer, control) in enumerate(zip(_layers(model)[START:END], _controls(model), strict=True), START):
            for path in INKLING2_ATTENTION_LINEARS:
                banks = layer.self_attn.get_submodule(path).by_pass
                assert len(banks) == 3
                for bank_id, bank in enumerate(banks):

                    def record_bank(_module, _args, *, visits=selected[index, path], bank_id=bank_id):
                        visits.append(bank_id)

                    stack.enter_context(bank.register_forward_pre_hook(record_bank))

            def record_row(_module, _args, kwargs, *, visits=selected[index, "BLAP"]):
                visits.append(kwargs["pass_idx"])

            stack.enter_context(control.register_forward_pre_hook(record_row, with_kwargs=True))
        actual = model(input_ids=ids, labels=ids, use_cache=False)
    for site, visits in selected.items():
        assert visits == schedule, site
    assert torch.isfinite(actual.logits).all() and torch.isfinite(actual.loss)
    _assert_bytes(actual.logits, expected.logits)
    _assert_bytes(actual.loss, expected.loss)
    _assert_cached_generation(model, _read_generation(baseline))


@pytest.mark.parametrize("alpha", [0.65, 1.0])
@torch.no_grad()
def test_each_gate_can_independently_enable_one_shared_middle_visit(alpha):
    two = _repeated_model(_base(), 2)
    three = _repeated_model(_base(), 3)
    ids = _ids()

    def forward_with_messages(model):
        messages = []
        message_gate = _layers(model)[START].mlp_message_gate
        with message_gate.register_forward_pre_hook(lambda _module, args: messages.append(args[1])):
            logits = model(input_ids=ids, use_cache=False).logits
        return logits, messages

    skipped = two(input_ids=ids, use_cache=False).logits
    _controls(two)[-1].middle_pass_alpha.fill_(alpha)
    one_extra, (_, original_source, advanced_source) = forward_with_messages(two)
    assert not torch.equal(original_source, advanced_source)
    assert not torch.equal(one_extra, skipped)
    gate = _controls(three)[-1].middle_pass_alpha
    for index in range(2):
        gate.zero_()
        gate[index] = alpha
        actual, (_, first_extra_source, second_extra_source, final_source) = forward_with_messages(three)
        _assert_bytes(first_extra_source, original_source)
        _assert_bytes(second_extra_source, advanced_source if index == 0 else original_source)
        _assert_bytes(final_source, advanced_source)
        _assert_bytes(actual, one_extra)
    gate.fill_(alpha)
    both_extra = three(input_ids=ids, use_cache=False).logits
    assert not torch.equal(both_extra, one_extra)


def _uncached_histories(model, ids):
    """Collect K/V projection outputs and the input token histories retained by each short convolution."""
    histories = defaultdict(list)
    with ExitStack() as stack:
        for index, layer in enumerate(_layers(model)):
            attention = layer.self_attn
            for field, projection in (("keys", attention.k_proj), ("values", attention.v_proj)):

                def record_kv(_module, _args, output, *, visits=histories[index, field]):
                    visits.append(output)

                stack.enter_context(projection.register_forward_hook(record_kv))

            for convolution in (
                attention.k_proj.sconv,
                attention.v_proj.sconv,
                layer.post_attention_convolution,
                layer.post_mlp_convolution,
            ):

                def record_conv(_module, args, *, visits=histories[index, convolution.conv_idx]):
                    visits.append(args[0].float().transpose(1, 2))

                stack.enter_context(convolution.register_forward_pre_hook(record_conv))
        logits = model(input_ids=ids, use_cache=False).logits
    return logits, histories


@pytest.mark.parametrize("alpha", [0.0, 0.65])
@torch.no_grad()
def test_every_cached_kv_and_convolution_slot_agrees_with_uncached_tokens(alpha):
    repeats = 2
    model = _repeated_model(_base(), repeats)
    _controls(model)[-1].middle_pass_alpha.fill_(alpha)
    ids = _ids()
    full, histories = _uncached_histories(model, ids)
    layers = _layers(model)
    # The first slots keep their physical layer index; each later visit appends a contiguous core.
    physical = [*range(DEPTH), *(list(range(START, END)) * (repeats + 1))]
    slots = defaultdict(list)
    for slot, index in enumerate(physical):
        slots[index].append(slot)
    cache = None
    start = 0
    for chunk in ids.split((ids.shape[1] - 3, 1, 1, 1), dim=1):
        end = start + chunk.shape[1]
        output = model(input_ids=chunk, use_cache=True, cache=cache)
        torch.testing.assert_close(output.logits, full[:, start:end], atol=3e-6, rtol=1e-4)
        cache = output.cache
        assert len(cache.layers) == len(physical)
        for index, layer in enumerate(layers):
            window = layer.self_attn.sliding_window
            length = min(end, window - 1) if window is not None else end
            for field in ("keys", "values", 0, 1, 2, 3):
                for slot_idx, tokens in zip(slots[index], histories[index, field], strict=True):
                    slot = cache.layers[slot_idx]
                    assert slot.get_seq_length() == end
                    if isinstance(field, str):
                        actual = getattr(slot, field)
                        expected = tokens[:, :, end - length : end, :]
                    else:
                        actual = slot.conv_states[field]
                        config = layer.self_attn.config
                        kernel = config.sconv_kernel_size if field < 2 else config.conv_kernel_size
                        expected = tokens[..., end - kernel : end]
                    torch.testing.assert_close(actual, expected, atol=5e-6, rtol=1e-4)
        start = end
    cached = _read_generation(model)
    uncached = _read_generation(model, use_cache=False)
    _assert_bytes(cached.sequences, uncached.sequences)
    for got, want in zip(cached.logits, uncached.logits, strict=True):
        torch.testing.assert_close(got, want, atol=3e-6, rtol=1e-4)


def test_blend_reaches_the_active_peft_message_input_copy():
    ids = _ids()
    models = []
    for repeats in (1, 2):
        base = _base()
        args = replace(_model_arguments("E_blap"), middle_pass_repeats=repeats)
        args.lora_modules_to_save = [*args.lora_modules_to_save, "message_input"]
        design = resolve_inkling2_loop_design(
            base, router_mode="blap", untied_loop_attn_lora=True, middle_pass_repeats=repeats, **BLAP_OPTIONS
        )
        apply_inkling2_loop_routing(base, design)
        models.append(get_peft_model(base, build_peft_config(base, args)))
    stock, repeated = models
    with torch.no_grad():
        expected = stock(input_ids=ids, use_cache=False).logits
    output = repeated(input_ids=ids, labels=ids, use_cache=False)
    _assert_bytes(output.logits, expected)
    output.loss.backward()
    grad = _controls(repeated)[-1].middle_pass_alpha.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.count_nonzero() == 1


def test_cold_e_blap_first_backward_reaches_gate_and_shared_middle_bank():
    model = _repeated_model(_base(), 2, late_controls=False, perturb=False).train()
    controls = _controls(model)
    gate = controls[-1].middle_pass_alpha
    cold = [p for name, p in live_adapter_tensors(model).items() if name.endswith((".lora_B.weight", ".slope_up"))]
    assert cold and all(p.count_nonzero() == 0 for p in (*cold, gate))
    ids = _ids()
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()

    assert gate.grad is not None and torch.isfinite(gate.grad).all() and gate.grad.ne(0).all()
    for layer, control in zip(_layers(model)[START:END], controls, strict=True):
        assert control.slope_up.grad is not None
        middle_grads = [control.slope_up.grad[1]]
        for path in INKLING2_ATTENTION_LINEARS:
            middle_grads.append(layer.self_attn.get_submodule(path).by_pass[1].lora_B["default"].weight.grad)
        for grad in middle_grads:
            assert grad is not None and torch.isfinite(grad).all() and grad.count_nonzero() > 0


@pytest.fixture(scope="module")
def pristine(tmp_path_factory):
    pristine = tmp_path_factory.mktemp("pristine-mini")
    _base().save_pretrained(pristine)
    word_level_tokenizer(("question", "yes", "no")).save_pretrained(pristine)
    return pristine


def _load_resident(spec):
    resident, _ = load_pristine_base(
        spec.base_name,
        spec.revision,
        device="cpu",
        dtype=torch.float32,
        attn_implementation="eager",
        use_grouped_gemm=False,
    )
    return resident


def test_three_checkpointed_updates_and_resident_adapter_reload(pristine, tmp_path, monkeypatch):
    repeats = 3
    model = _repeated_model(_load_base(pristine, "native", monkeypatch), repeats).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001)
    controls = _controls(model)
    gate = controls[-1].middle_pass_alpha
    experts = [p for layer in _layers(model) for p in layer.mlp.experts.parameters()]
    assert experts and all(not p.requires_grad for p in experts)
    frozen = [p.detach().clone() for p in experts]

    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        ids = _ids(seed=step + 1)
        visits = []

        def record_visit(_module, _args, kwargs):
            visits.append(kwargs["pass_idx"])

        with controls[-1].register_forward_pre_hook(record_visit, with_kwargs=True):
            loss = model(input_ids=ids, labels=ids, use_cache=False).loss
            assert torch.isfinite(loss)
            loss.backward()
        assert visits[: repeats + 2] == [0, 1, 1, 1, 2]
        assert Counter(visits[repeats + 2 :]) == Counter([0, 1, 1, 1, 2])
        assert gate.grad is not None and torch.isfinite(gate.grad).all() and gate.grad.ne(0).all()
        for control, layer in zip(controls, _layers(model)[START:END], strict=True):
            assert control.slope_up.grad is not None
            gradients = [control.slope_up.grad[1], control.slope_down.weight.grad]
            for path in INKLING2_ATTENTION_LINEARS:
                middle = layer.self_attn.get_submodule(path).by_pass[1]
                gradients.extend((middle.lora_A["default"].weight.grad, middle.lora_B["default"].weight.grad))
            for gradient in gradients:
                assert gradient is not None and torch.isfinite(gradient).all() and gradient.count_nonzero() > 0
        assert all(p.grad is None and not p.requires_grad for p in experts)
        before = gate.detach().clone()
        optimizer.step()
        assert gate.ne(before).all()
    for parameter, original in zip(experts, frozen, strict=True):
        _assert_bytes(parameter, original)

    model.eval()
    directory = tmp_path / "adapter"
    save_peft_adapters(save_context(model), str(directory))
    spec = read_loop_adapter(directory)
    assert spec.manifest["schema"] == 4
    assert spec.manifest["middle_pass_repeats"] == repeats
    assert spec.manifest["num_passes"] == repeats + 2
    assert spec.manifest["irou"] and spec.manifest["sink17"]
    resident = _load_resident(spec)
    pristine_generation = _read_generation(resident)
    view = load_adapter_view(resident, spec, dtype=torch.float32, use_grouped_gemm=False)
    live = live_adapter_tensors(model)
    saved = load_file(directory / ADAPTER_SAFETENSORS_FILE)
    restored = live_adapter_tensors(view)
    assert live.keys() == saved.keys() == restored.keys()
    for key, tensor in live.items():
        _assert_bytes(saved[key], tensor)
        _assert_bytes(restored[key], tensor)
    with torch.no_grad():
        ids = _ids()
        expected = model(input_ids=ids, labels=ids, use_cache=False)
        actual = view(input_ids=ids, labels=ids, use_cache=False)
        _assert_bytes(actual.logits, expected.logits)
        _assert_bytes(actual.loss, expected.loss)
        _assert_cached_generation(view, _read_generation(model))
        _assert_cached_generation(resident, pristine_generation)


@torch.no_grad()
def test_repeat_only_gate_roundtrips_with_router_off_and_shared_attention(pristine, tmp_path, monkeypatch):
    base = _load_base(pristine, "native", monkeypatch).eval()
    ids = _ids()
    stock = base(input_ids=ids, use_cache=False).logits
    args = replace(
        _model_arguments("B"), middle_pass_repeats=2, lora_modules_to_save=["mlp.gate", "loop_router_control"]
    )
    apply_inkling2_loop_routing(base, resolve_inkling2_loop_design(base, middle_pass_repeats=args.middle_pass_repeats))
    model = get_peft_model(base, build_peft_config(base, args), autocast_adapter_dtype=False).eval()
    _assert_bytes(model(input_ids=ids, use_cache=False).logits, stock)
    control = _active(_layers(model)[END - 1].loop_router_control)
    control.middle_pass_alpha.fill_(0.75)
    expected = model(input_ids=ids, use_cache=False).logits
    assert not torch.equal(expected, stock)

    save_peft_adapters(save_context(model), str(tmp_path))
    spec = read_loop_adapter(tmp_path)
    assert spec.manifest["schema"] == 4 and spec.manifest["middle_pass_repeats"] == 2
    assert spec.manifest["router_mode"] == "off" and spec.manifest["untied_loop_attn_lora"] is False
    saved = load_file(tmp_path / ADAPTER_SAFETENSORS_FILE)
    [gate_key] = [name for name in saved if ".loop_router_control." in name]
    assert gate_key.endswith(f".layers.{END - 1}.loop_router_control.middle_pass_alpha")
    assert not any(".by_pass." in name for name in saved)
    _assert_bytes(saved[gate_key], control.middle_pass_alpha)
    view = load_adapter_view(_load_resident(spec), spec, dtype=torch.float32, use_grouped_gemm=False)
    _assert_bytes(live_adapter_tensors(view)[gate_key], saved[gate_key])
    _assert_bytes(view(input_ids=ids, use_cache=False).logits, expected)
    _assert_cached_generation(view, _read_generation(model))


def test_v4_rejects_inconsistent_visit_counts_offsets_and_gate_payload(pristine, tmp_path, monkeypatch):
    model = _repeated_model(_load_base(pristine, "native", monkeypatch), 2)
    save_peft_adapters(save_context(model), str(tmp_path))
    manifest = read_loop_adapter(tmp_path).manifest
    offsets = manifest["cache_offsets"]
    assert manifest["schema"] == 4 and len(offsets) == 4
    five_visits = [*offsets, offsets[-1] + END - START]
    for changes, reason in (
        ({"middle_pass_repeats": 3}, "Invalid loop geometry"),
        ({"cache_offsets": [*offsets[:-1], offsets[-2]]}, "Invalid loop geometry"),
        # Internally valid N=3 geometry, but the unchanged safetensors file has only one gate.
        ({"middle_pass_repeats": 3, "num_passes": 5, "cache_offsets": five_visits}, r"middle_pass_alpha.*shape"),
    ):
        (tmp_path / LOOP_ROUTING_MANIFEST_FILE).write_text(json.dumps(manifest | changes))
        with pytest.raises(ValueError, match=reason):
            read_loop_adapter(tmp_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
