"""Inkling-2-Mini's block-wise message blend, visit-specific BLAP residuals and physical-layer sink readouts."""

from contextlib import ExitStack

import pytest
import torch

from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families.inkling2_loop_routing import apply_inkling2_loop_routing, resolve_inkling2_loop_design
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.introspection.module_tree import backbone_with_layers
from tests.cpu.models.test_inkling2_relative_flex import kernel_on_cpu
from tests.test_inkling2_loop_routing import (
    END,
    START,
    _active,
    _assert_bytes,
    _cpu_model_settings,  # noqa: F401 - patches the family and sets the CPU thread count
    _ids,
    _layers,
    _perturb,
    _tiny,
    _wrap,
)


def _base(**geometry):
    return _tiny(
        composite=False,
        hidden_size=32,
        head_dim=8,
        swa_head_dim=8,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        moe_intermediate_size=16,
        **geometry,
    )


def _adapter(base, **options):
    design = resolve_inkling2_loop_design(
        base, router_mode="blap", middle_pass_repeats=3, untied_loop_attn_lora=True, blap_rank=3, **options
    )
    apply_inkling2_loop_routing(base, design)
    return _wrap(base, "E_blap")


def _control(model, index):
    return _active(_layers(model)[index].loop_router_control)


def _l11_l17_adapter():
    base = _base(
        num_hidden_layers=24, loop_layer_index_start=6, loop_layer_index_end=18, n_layers_per_attn_res_block=6
    )
    return _adapter(
        base,
        per_block_middle_pass_alpha=True,
        subpass_blap=True,
        irou_layers=[11, 14, 15, 16, 17],
        sink_layers=[11, 17],
    )


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"middle_pass_repeats": 1, "subpass_blap": True}, "middle_pass_repeats"),
        ({"middle_pass_repeats": 1, "per_block_middle_pass_alpha": True}, "middle_pass_repeats"),
        ({"router_mode": "pass_bias", "subpass_blap": True}, "BLAP"),
        ({"irou_layers": [START - 1]}, "irou_layers"),
        ({"irou_layers": [START, START]}, "irou_layers"),
        ({"sink_layers": [END - 1, START]}, "full attention"),
        ({"sink_layers": [END]}, "sink_layers"),
    ],
)
def test_invalid_subpass_and_physical_layer_requests_are_rejected(options, reason):
    with pytest.raises(ValueError, match=reason):
        resolve_inkling2_loop_design(_base(), **({"router_mode": "blap", "middle_pass_repeats": 3} | options))


@torch.no_grad()
def test_uniform_block_coefficients_reproduce_the_scalar_gate():
    scalar = _adapter(_base(n_layers_per_attn_res_block=1)).eval()
    blocks = _adapter(_base(n_layers_per_attn_res_block=1), per_block_middle_pass_alpha=True).eval()
    for model in (scalar, blocks):
        _perturb(model)
    scalar_alpha = _control(scalar, END - 1).middle_pass_alpha
    block_alpha = _control(blocks, END - 1).middle_pass_alpha
    _assert_bytes(scalar_alpha, torch.zeros(2))
    _assert_bytes(block_alpha, torch.zeros(2, 4))
    assert block_alpha.requires_grad
    ids = _ids()
    cold = scalar(input_ids=ids, labels=ids, use_cache=False)
    initial = blocks(input_ids=ids, labels=ids, use_cache=False)
    _assert_bytes(initial.loss, cold.loss)
    _assert_bytes(initial.logits, cold.logits)

    scalar_alpha.copy_(torch.tensor([0.375, 0.875]))
    block_alpha.copy_(scalar_alpha[:, None])
    expected = scalar(input_ids=ids, labels=ids, use_cache=False)
    actual = blocks(input_ids=ids, labels=ids, use_cache=False)
    assert not torch.equal(expected.logits, cold.logits)
    _assert_bytes(actual.loss, expected.loss)
    _assert_bytes(actual.logits, expected.logits)


@torch.no_grad()
def test_nonuniform_coefficients_blend_completed_and_partial_blocks_before_the_message_queries():
    model = _adapter(_base(n_layers_per_attn_res_block=1), per_block_middle_pass_alpha=True).eval()
    coefficients = torch.tensor([[1.0, 0.0, 0.25, 0.75], [0.0, 0.625, 1.0, 0.375]])
    _control(model, END - 1).middle_pass_alpha.copy_(coefficients)
    message_input = backbone_with_layers(model.get_base_model()).message_input
    candidates, reads = [], []

    def candidate(_module, args):
        completed, partial, layer = args
        if layer == 0:
            candidates.append(torch.cat([completed, partial.unsqueeze(-2)], dim=-2))

    with (
        message_input.register_forward_pre_hook(candidate),
        message_input.norm.register_forward_pre_hook(lambda _module, args: reads.append(args[0])),
    ):
        model(input_ids=_ids(), use_cache=False)
    width = END - START
    assert len(candidates) == 4 and len(reads) == len(candidates) * width
    for visit, raw in enumerate(candidates):
        assert raw.shape[-2] == 4
        if visit < 2:
            expected = raw
        else:
            # Independently mix each block, including the trailing partial block, on both extra visits.
            assert (raw != expected).any(dim=-1).any(dim=1).all()
            expected = torch.stack(
                [
                    torch.lerp(old, new, weight.item())
                    for old, new, weight in zip(
                        expected.unbind(-2), raw.unbind(-2), coefficients[visit - 2], strict=True
                    )
                ],
                dim=-2,
            )
        for actual in reads[visit * width : (visit + 1) * width]:
            _assert_bytes(actual, expected)


@pytest.mark.parametrize("tied", [False, True], ids=["three_banks", "tied_banks"])
@torch.no_grad()
def test_only_extra_middle_visits_add_their_own_blap_residual(tied):
    model = _adapter(
        _base(), subpass_blap=True, tied_pass_control=tied, blap_late_layers=[END - 1], blap_late_rank=5
    ).eval()
    counts = dict.fromkeys(range(START, END), 0)
    rng = torch.Generator().manual_seed(653)
    with ExitStack() as hooks:
        for index in counts:
            control = _control(model, index)
            rank = 5 if index == END - 1 else 3
            residual = control.subpass_slope_up
            _assert_bytes(residual, torch.zeros(2, rank, control.num_experts))
            assert residual.requires_grad
            control.slope_up.normal_(std=0.1, generator=rng)
            residual.normal_(std=0.1, generator=rng)
            assert not torch.equal(residual[0], residual[1])

            def check(module, args, kwargs, actual, *, index=index):
                visit = counts[index]
                bank = (0, 1, 1, 1, 2)[visit]
                assert kwargs["pass_idx"] == bank
                flat = kwargs["router_input"].float()
                x = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + module.eps)
                down = x @ module.slope_down.weight.T
                expected = args[0] + down @ module.slope_up[0 if tied else bank].T
                if visit in (2, 3):
                    expected = expected + down @ module.subpass_slope_up[visit - 2]
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
                counts[index] += 1

            hooks.enter_context(control.register_forward_hook(check, with_kwargs=True))
        model(input_ids=_ids(), use_cache=False)
    assert all(count == 5 for count in counts.values())


@torch.no_grad()
def test_zero_residual_preserves_single_token_blap_gemv_bits():
    model = _adapter(_base(n_routed_experts=128), subpass_blap=True, blap_late_layers=[END - 1], blap_late_rank=16)
    control = _control(model, END - 1)
    rng = torch.Generator().manual_seed(29)
    control.slope_up.normal_(generator=rng)
    x = torch.randn(1, control.hidden_size, generator=rng)
    logits = torch.zeros(1, control.num_experts)
    first = control(logits, pass_idx=1, messages=None, router_input=x, visit=1)
    for repeat in (2, 3):
        _assert_bytes(control(logits, pass_idx=1, messages=None, router_input=x, visit=repeat), first)


@torch.no_grad()
def _excite_controls(model, start, end):
    rng = torch.Generator().manual_seed(347)
    _perturb(model)
    for index in range(start, end):
        control = _control(model, index)
        control.subpass_slope_up.normal_(std=0.05, generator=rng)
        if control.irou is not None:
            control.irou.refine.weight.normal_(std=0.12, generator=rng)
        if control.sink_offset is not None:
            control.sink_offset.normal_(std=0.8, generator=rng)
            control.sink_to_router.weight.normal_(std=0.2, generator=rng)
    alpha = _control(model, end - 1).middle_pass_alpha
    alpha.uniform_(0.2, 0.9, generator=rng)


def test_l11_l17_nonreentrant_checkpoint_replays_every_trainable_gradient_with_three_middle_visits():
    model = _l11_l17_adapter().train()
    _excite_controls(model, 6, 18)
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    ids = _ids()[:, :12]

    def backward(expected_visits):
        model.zero_grad(set_to_none=True)
        inputs = []

        def record(_module, _args, kwargs):
            inputs.append(kwargs["router_input"].detach())

        with _control(model, 17).register_forward_pre_hook(record, with_kwargs=True):
            out = model(input_ids=ids, labels=ids, use_cache=False)
            out.loss.backward()
        assert len(inputs) == expected_visits
        assert not torch.equal(inputs[2], inputs[3]), "L17's two extra visits must see distinct router inputs"
        assert torch.isfinite(out.loss)
        for name, p in parameters.items():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            assert p.grad.count_nonzero() > 0, name
        return out

    expected = backward(5)
    gradients = {name: p.grad.clone() for name, p in parameters.items()}
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    actual = backward(10)
    _assert_bytes(actual.logits, expected.logits)
    _assert_bytes(actual.loss, expected.loss)
    for name, p in parameters.items():
        _assert_bytes(p.grad, gradients[name])
    for index in range(6, 18):
        control = _control(model, index)
        first_extra, second_extra = control.subpass_slope_up.grad
        assert first_extra.count_nonzero() and second_extra.count_nonzero()
        assert not torch.equal(first_extra, second_extra), index
        assert control.slope_up.grad.flatten(1).ne(0).any(dim=1).all()
    assert _control(model, 17).middle_pass_alpha.grad.ne(0).all()


def _forward_with_sink_masses(model, ids, **kwargs):
    masses = {11: [], 17: []}
    with ExitStack() as hooks:
        for index, visits in masses.items():

            def record(_module, args, *, visits=visits):
                visits.append(args[0].detach())

            hooks.enter_context(_control(model, index).sink_to_router.register_forward_pre_hook(record))
        output = model(input_ids=ids, **kwargs)
    for visits in masses.values():
        assert len(visits) == 5
        assert all(mass.shape == (ids.numel(), 2) for mass in visits)
    return output, {index: torch.stack(visits) for index, visits in masses.items()}


def test_l11_l17_sink_mass_in_relative_flex_training_and_eager_cached_decode():
    model = _l11_l17_adapter()
    layers = _layers(model)
    for index in range(6, 18):
        control = _control(model, index)
        assert (control.irou is not None) == (index in (11, 14, 15, 16, 17))
        assert (control.sink_offset is not None) == (index in (11, 17))
        assert (control.sink_to_router is not None) == (index in (11, 17))
        if index in (11, 17):
            attention = layers[index].self_attn
            assert not attention.is_sliding
            assert (attention.num_heads, attention.num_key_value_heads) == (4, 2)
            assert control.sink_offset.shape == (3, 4)
            assert control.sink_to_router.weight.shape == (control.num_experts, 2)
    _assert_bytes(_control(model, 17).middle_pass_alpha, torch.zeros(2, 2))
    _excite_controls(model, 6, 18)
    ids = _ids()
    model.eval()
    model.config._attn_implementation = "eager"
    with torch.no_grad():
        eager, expected_mass = _forward_with_sink_masses(model, ids, labels=ids, use_cache=False)

    model.train()
    register_inkling2_relative_flex()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    calls = []
    layer_calls = 24 + 4 * 12
    with kernel_on_cpu(calls):
        flex, mass = _forward_with_sink_masses(model, ids, labels=ids, use_cache=False)
        assert len(calls) == layer_calls
        torch.testing.assert_close(flex.logits, eager.logits, atol=5e-6, rtol=1e-4)
        torch.testing.assert_close(flex.loss, eager.loss)
        for index in mass:
            torch.testing.assert_close(mass[index], expected_mass[index], atol=2e-6, rtol=1e-4)
        flex.loss.backward()
        for index in (11, 17):
            control = _control(model, index)
            for p in (control.sink_to_router.weight, control.sink_offset, control.irou.refine.weight):
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.count_nonzero() > 0
            assert control.sink_offset.grad.ne(0).any(dim=1).all()

        model.eval()
        cache = None
        start = 0
        calls.clear()
        with torch.no_grad():
            for chunk in ids.split((ids.shape[1] - 2, 1, 1), dim=1):
                end = start + chunk.shape[1]
                cached, mass = _forward_with_sink_masses(model, chunk, use_cache=True, cache=cache)
                cache = cached.cache
                assert cache is not None
                assert len(calls) == layer_calls  # Only prefill uses Flex; single-token decode uses eager.
                torch.testing.assert_close(cached.logits, eager.logits[:, start:end], atol=5e-6, rtol=1e-4)
                for index in mass:
                    torch.testing.assert_close(mass[index], expected_mass[index][:, start:end], atol=2e-6, rtol=1e-4)
                start = end


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
