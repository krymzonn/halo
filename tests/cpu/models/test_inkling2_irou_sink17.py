"""Inkling-2-Mini's iterative router and sink readout through PEFT training, cached decoding and adapter reload."""

from contextlib import ExitStack, nullcontext

import pytest
import torch
from safetensors.torch import load_file

from competition.broadsheet.loop_adapter import load_adapter_view, load_pristine_base, read_loop_adapter
from halo.checkpoint.format import ADAPTER_SAFETENSORS_FILE
from halo.checkpoint.parallel.adapters import live_adapter_tensors, save_peft_adapters
from halo.model_loading.dtype import cast_parameters_to_run_dtype
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families.inkling2_loop_routing import apply_inkling2_loop_routing, resolve_inkling2_loop_design
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.checkpoint_io import save_context
from tests.common.tiny_models import word_level_tokenizer
from tests.cpu.models.test_inkling2_relative_flex import kernel_on_cpu
from tests.test_inkling2_loop_routing import (
    BLAP_OPTIONS,
    DEPTH,
    END,
    OFFSETS,
    PASSES,
    START,
    _active,
    _assert_bytes,
    _assert_cached_generation,
    _cpu_model_settings,  # noqa: F401 - shares the routing suite's autouse CPU fixture
    _ids,
    _install,
    _layers,
    _load_base,
    _perturb,
    _prepare_backend,
    _read_generation,
    _router_observers,
    _tiny,
    _wrap,
)

EXPERTS, SELECTED, WIDTH = 16, 8, 64
HEADS, KV_HEADS = 4, 2


def _base():
    return _tiny(n_routed_experts=EXPERTS, num_experts_per_tok=SELECTED)


def _enabled(base):
    design = resolve_inkling2_loop_design(
        base, router_mode="blap", untied_loop_attn_lora=True, irou=True, sink17=True, **BLAP_OPTIONS
    )
    assert design.irou_dim == WIDTH
    apply_inkling2_loop_routing(base, design)
    return _wrap(base, "E_blap").eval()


def _controls(model):
    return [_active(layer.loop_router_control) for layer in _layers(model.get_base_model())[END - 4 : END]]


@torch.no_grad()
def _perturb_new_controls(model):
    rng = torch.Generator().manual_seed(37)
    controls = _controls(model)
    for control in controls:
        control.irou.expert_descriptors.normal_(std=0.3, generator=rng)
        control.irou.refine.weight.normal_(std=0.4, generator=rng)
    sink = controls[-1]
    sink.sink_offset.copy_(torch.linspace(-2.0, 2.0, PASSES * HEADS).reshape(PASSES, HEADS))
    sink.sink_to_router.weight.normal_(std=0.8, generator=rng)


@pytest.mark.parametrize(("backend", "dtype"), [("native", torch.float32), ("grouped", torch.bfloat16)])
@torch.no_grad()
def test_step_zero_matches_e_blap_at_every_router_and_output(backend, dtype, monkeypatch):
    def base_for_run():
        base = _base()
        cast_parameters_to_run_dtype(base, dtype)
        _prepare_backend(base, backend, monkeypatch)
        return base

    baseline = base_for_run()
    _install(baseline, "E_blap")
    baseline = _wrap(baseline, "E_blap").eval()
    model = _enabled(base_for_run())
    for candidate in (baseline, model):
        _perturb(candidate)
    ids = _ids()
    enabled_tensors = live_adapter_tensors(model)
    for name, tensor in live_adapter_tensors(baseline).items():
        _assert_bytes(tensor, enabled_tensors[name])
    controls = _controls(model)
    for control in controls:
        assert control.irou.expert_descriptors.shape == control.irou.refine.weight.shape == (EXPERTS, WIDTH)
        assert control.irou.expert_descriptors.count_nonzero() > 0
        assert control.irou.refine.weight.count_nonzero() == 0
    sink = controls[-1]
    assert sink.sink_offset.shape == (PASSES, HEADS)
    assert sink.sink_to_router.weight.shape == (EXPERTS, KV_HEADS)
    assert sink.sink_offset.count_nonzero() == sink.sink_to_router.weight.count_nonzero() == 0
    assert all(p.dtype == torch.float32 and p.requires_grad for control in controls for p in control.parameters())

    with _router_observers(baseline.get_base_model(), ids.numel()) as (expected_visits, expected_grouped):
        expected = baseline(input_ids=ids, labels=ids, use_cache=False)
    with _router_observers(model.get_base_model(), ids.numel()) as (visits, grouped):
        actual = model(input_ids=ids, labels=ids, use_cache=False)
    all_visits = {(i, offset) for i in range(DEPTH) for offset in (OFFSETS if START <= i < END else (0,))}
    assert expected_visits.keys() == visits.keys() == all_visits
    assert expected_grouped == grouped == (dict.fromkeys(all_visits, 1) if backend == "grouped" else {})
    for key, (logits, weights, indices) in visits.items():
        assert logits.shape == (ids.numel(), EXPERTS)
        assert weights.shape == indices.shape == (ids.numel(), SELECTED)
        for got, want in zip((logits, weights, indices), expected_visits[key], strict=True):
            _assert_bytes(got, want)
    assert torch.isfinite(actual.logits).all() and torch.isfinite(actual.loss)
    _assert_bytes(actual.logits, expected.logits)
    _assert_bytes(actual.loss, expected.loss)
    _assert_cached_generation(model, _read_generation(baseline))


def _forward_with_mass(model, ids, **kwargs):
    mass = []

    def capture(_module, args):
        (grouped,) = args
        assert grouped.shape == (ids.numel(), KV_HEADS) and grouped.dtype == torch.float32
        assert ((grouped >= 0) & (grouped <= 1)).all()
        mass.append(grouped.detach().clone())

    with (
        _controls(model)[-1].sink_to_router.register_forward_pre_hook(capture),
        _router_observers(model.get_base_model(), ids.numel()) as (routes, _),
    ):
        output = model(input_ids=ids, **kwargs)
    assert len(mass) == PASSES
    return output, torch.stack(mass), routes


@pytest.mark.parametrize("attention", ["eager", INKLING2_RELATIVE_FLEX])
@torch.no_grad()
def test_nonzero_cached_logits_and_grouped_mass_match_full_on_every_pass(attention):
    model = _enabled(_base())
    register_inkling2_relative_flex()
    model.config._attn_implementation = attention
    ids = _ids()
    flex_calls = []
    _perturb_new_controls(model)
    sink_offset = _controls(model)[-1].sink_offset
    offsets = sink_offset.clone()
    sink_offset.zero_()
    with kernel_on_cpu(flex_calls) if attention == INKLING2_RELATIVE_FLEX else nullcontext():
        initial, initial_mass, _ = _forward_with_mass(model, ids, use_cache=False)
        sink_offset.copy_(offsets)
        full, full_mass, full_routes = _forward_with_mass(model, ids, use_cache=False)
        assert not torch.equal(full.logits, initial.logits)
        for p in range(PASSES):
            assert not torch.allclose(full_mass[p], initial_mass[p], atol=1e-5, rtol=1e-4)

        # Teacher-force two single-token decode steps beyond the tiny model's 16-token window.
        cache = None
        logits, masses = [], []
        start = 0
        for chunk in ids.split((ids.shape[1] - 2, 1, 1), dim=1):
            output, mass, routes = _forward_with_mass(model, chunk, cache=cache, use_cache=True)
            cache = output.cache
            assert cache is not None
            end = start + chunk.numel()
            assert routes.keys() == full_routes.keys()
            for key, (router_logits, _, _) in routes.items():
                torch.testing.assert_close(router_logits, full_routes[key][0][start:end], atol=3e-6, rtol=1e-4)
            start = end
            logits.append(output.logits)
            masses.append(mass)
    if attention == INKLING2_RELATIVE_FLEX:
        visits = DEPTH + (PASSES - 1) * (END - START)
        assert len(flex_calls) == 3 * visits  # two full forwards and one prefill; decode uses eager
    torch.testing.assert_close(torch.cat(logits, dim=1), full.logits, atol=3e-6, rtol=1e-4)
    torch.testing.assert_close(torch.cat(masses, dim=1), full_mass, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("backend", ["native", "grouped"])
@torch.no_grad()
def test_nonzero_refinement_and_sink_readout_feed_the_final_top_eight(backend, monkeypatch):
    base = _base()
    _prepare_backend(base, backend, monkeypatch)
    for layer in _layers(base)[END - 4 : END]:
        layer.mlp.gate.e_score_correction_bias.copy_(torch.linspace(-0.15, 0.15, EXPERTS))
    model = _enabled(base)
    _perturb(model)
    _perturb_new_controls(model)
    controls = _controls(model)
    ids = _ids()
    refinements = [[] for _ in controls]
    with ExitStack() as stack:
        for control, visits in zip(controls, refinements, strict=True):

            def record(irou, args, z2, *, visits=visits):
                (z1,) = args
                weighted = z1.softmax(-1) @ irou.expert_descriptors
                torch.testing.assert_close(z2, z1 + weighted @ irou.refine.weight.T)
                assert not torch.equal(z1, z2)
                visits.append((z1, z2))

            stack.enter_context(control.irou.register_forward_hook(record))

            def check_blap(module, args, kwargs, _out, *, visits=visits):
                flat = kwargs["router_input"]
                normed = torch.nn.functional.rms_norm(flat, (flat.shape[-1],), eps=module.eps)
                slope = (normed @ module.slope_down.weight.T) @ module.slope_up[kwargs["pass_idx"]].T
                torch.testing.assert_close(visits[-1][0], args[0] + slope)

            stack.enter_context(control.register_forward_hook(check_blap, with_kwargs=True))
        _, mass, routes = _forward_with_mass(model, ids, use_cache=False)
    for index, visits in enumerate(refinements, END - 4):
        gate = _active(_layers(model.get_base_model())[index].mlp.gate)
        for offset, (_, z2), grouped_mass in zip(OFFSETS, visits, mass, strict=True):
            expected = z2
            if index == END - 1:
                expected = expected + grouped_mass @ controls[-1].sink_to_router.weight.T
            logits, weights, indices = routes[index, offset]
            torch.testing.assert_close(logits, expected)
            scores = expected.sigmoid()
            chosen = (scores + gate.e_score_correction_bias).topk(SELECTED, sorted=False).indices
            unbiased = scores.topk(SELECTED).indices
            assert not torch.equal(chosen.sort(-1).values, unbiased.sort(-1).values)
            selected = scores.gather(-1, chosen)
            _assert_bytes(indices, chosen)
            torch.testing.assert_close(weights, selected / selected.sum(-1, keepdim=True) * gate.routed_scaling_factor)


@pytest.mark.parametrize("checkpointing", [False, True], ids=["ordinary", "nonreentrant"])
def test_two_optimizer_steps_reach_descriptors_after_refine_and_train_each_sink_row(checkpointing):
    model = _enabled(_base()).train()
    if checkpointing:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    controls = _controls(model)
    optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0.1)
    ids = _ids()
    for step in (1, 2):
        optimizer.zero_grad(set_to_none=True)
        visits = []
        with controls[-1].irou.register_forward_pre_hook(lambda _module, _args: visits.append(None)):
            loss = model(input_ids=ids, labels=ids, use_cache=False).loss
            assert torch.isfinite(loss)
            loss.backward()
        assert len(visits) == (2 if checkpointing else 1) * PASSES
        for control in controls:
            for weight in (control.irou.refine.weight, control.irou.expert_descriptors):
                assert weight.grad is not None and torch.isfinite(weight.grad).all()
            assert control.irou.refine.weight.grad.count_nonzero() > 0
            assert bool(control.irou.expert_descriptors.grad.count_nonzero()) is (step == 2)
        sink = controls[-1]
        for weight in (sink.sink_to_router.weight, sink.sink_offset):
            assert weight.grad is not None and torch.isfinite(weight.grad).all()
            assert weight.grad.count_nonzero() > 0
        assert sink.sink_offset.grad.count_nonzero(dim=-1).gt(0).all()
        assert all(
            not p.requires_grad and p.grad is None for layer in _layers(model) for p in layer.mlp.experts.parameters()
        )
        optimizer.step()


@torch.no_grad()
def test_saved_manifest_live_tensors_and_resident_view_roundtrip(tmp_path, monkeypatch):
    pristine = tmp_path / "pristine"
    _base().save_pretrained(pristine)
    word_level_tokenizer(("question", "yes", "no")).save_pretrained(pristine)
    model = _enabled(_load_base(pristine, "native", monkeypatch))
    _perturb(model)
    _perturb_new_controls(model)
    expected, mass, _ = _forward_with_mass(model, _ids(), use_cache=False)
    saved_generation = _read_generation(model)
    directory = tmp_path / "adapter"
    save_peft_adapters(save_context(model), str(directory))
    spec = read_loop_adapter(directory)
    assert spec.manifest["schema"] == 3
    assert spec.manifest["irou"] is True and spec.manifest["sink17"] is True
    assert (spec.manifest["irou_dim"], spec.manifest["sink_heads"], spec.manifest["sink_groups"]) == (
        WIDTH,
        HEADS,
        KV_HEADS,
    )
    live = live_adapter_tensors(model)
    for index, control in enumerate(_controls(model), END - 4):
        names = ["irou.expert_descriptors", "irou.refine.weight"]
        if index == END - 1:
            names.extend(("sink_offset", "sink_to_router.weight"))
        for name in names:
            [key] = [key for key in live if key.endswith(f".layers.{index}.loop_router_control.{name}")]
            assert live[key] is control.get_parameter(name)
    saved = load_file(directory / ADAPTER_SAFETENSORS_FILE)
    resident, _ = load_pristine_base(
        spec.base_name,
        spec.revision,
        device="cpu",
        dtype=torch.float32,
        attn_implementation="eager",
        use_grouped_gemm=False,
    )
    view = load_adapter_view(resident, spec, dtype=torch.float32, use_grouped_gemm=False)
    restored = live_adapter_tensors(view)
    assert live.keys() == saved.keys() == restored.keys()
    for key, tensor in live.items():
        _assert_bytes(tensor, saved[key])
        _assert_bytes(restored[key], tensor)
    actual, restored_mass, _ = _forward_with_mass(view, _ids(), use_cache=False)
    _assert_bytes(actual.logits, expected.logits)
    _assert_bytes(restored_mass, mass)
    _assert_cached_generation(view, saved_generation)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
