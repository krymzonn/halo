"""Inference telemetry on the 24-layer CPU fixture, with the release's top-8 of 128."""

import json
from collections import defaultdict
from contextlib import ExitStack

import pytest
import torch
from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

from competition.broadsheet.scripts.routing_telemetry import RoutingTelemetry
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_loop_routing import apply_inkling2_loop_routing, resolve_inkling2_loop_design
from halo.models.introspection.module_tree import backbone_with_layers
from tests.common.ep_reference import captured_picks
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_VISION
from tests.test_inkling2_loop_routing import _prepare_backend


@pytest.fixture(scope="module")
def tiny_mini():
    apply_inkling2_patches()
    config = Inkling2LoopConfig(
        text_config={
            **TINY_INKLING2_LOOP_TEXT,
            "num_hidden_layers": 24,
            "n_layers_per_attn_res_block": 6,
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3},
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 8,
        },
        vision_config=dict(TINY_INKLING2_VISION),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = Inkling2LoopForConditionalGeneration(config)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield model.eval()
    finally:
        torch.set_num_threads(previous_threads)


@pytest.fixture(scope="module", params=["native", "grouped"], ids=["native-fp32", "grouped-bf16"])
def model(tiny_mini, request):
    dtype = torch.bfloat16 if request.param == "grouped" else torch.float32
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = Inkling2LoopForConditionalGeneration(tiny_mini.config.__class__.from_dict(tiny_mini.config.to_dict()))
    model.to(dtype)
    with pytest.MonkeyPatch.context() as patch:
        _prepare_backend(model, request.param, patch)
    design = resolve_inkling2_loop_design(model, router_mode="blap", irou=True, sink17=True, middle_pass_repeats=3)
    apply_inkling2_loop_routing(model, design)
    rng = torch.Generator().manual_seed(43)
    # Exercise real set changes and nonzero sink feedback, which zero-init masks.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if ".irou.refine." in name:
                p.normal_(std=1.2, generator=rng)
            elif any(key in name for key in ("sink_", "e_score_correction_bias", "slope_up", "middle_pass_alpha")):
                p.normal_(std=0.04, generator=rng)
    return model.eval()


def test_cached_generation_and_logits_are_byte_identical(model):
    prompt = torch.tensor([[3, 5, 7, 9], [0, 0, 6, 4]])
    mask = prompt.ne(0).long()

    @torch.inference_mode()
    def run():
        logits = model(input_ids=prompt, attention_mask=mask, use_cache=False).logits
        result = model.generate(
            prompt,
            attention_mask=mask,
            do_sample=False,
            use_cache=True,
            min_new_tokens=3,
            max_new_tokens=3,
            pad_token_id=0,
            return_dict_in_generate=True,
            output_logits=True,
        )
        return [t.contiguous().view(torch.uint8) for t in (logits, result.sequences, *result.logits)]

    expected = run()
    rng = torch.get_rng_state()
    versions = [p._version for p in model.parameters()]
    with RoutingTelemetry(model, all_layers=True) as telemetry:
        actual = run()
    assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))
    assert torch.equal(torch.get_rng_state(), rng)
    assert [p._version for p in model.parameters()] == versions
    counts = telemetry.counts
    assert counts.shape == (24, 5, 128) and counts.dtype == torch.int64
    # Both lanes, including left pads: standalone + cached prefill + 2 decode steps.
    picks = 2 * (4 + 4 + 2) * 8
    totals = counts.sum(-1)
    assert (totals[6:18] == picks).all()
    for outside in (totals[:6], totals[18:]):
        assert (outside[:, 0] == picks).all() and not outside[:, 1:].any()
    snapshot = counts.clone()
    run()
    assert torch.equal(snapshot, counts)


def test_counts_irou_and_sink_match_token_oracles(model):
    layers = backbone_with_layers(model).layers
    dispatched, transitions, masses = defaultdict(list), defaultdict(list), []

    def capture_ids(i):
        def hook(module, args, output):
            dispatched[i].append(output[2].tolist())

        return hook

    def capture_irou(i):
        bias = layers[i].mlp.gate.e_score_correction_bias

        def hook(module, args, output):
            # Independent row-wise Python set oracle (ignore rank order).
            scores = [(x.sigmoid() + bias).argsort(descending=True)[:, :8].tolist() for x in (args[0], output)]
            transitions[i].append([(set(a), set(b)) for a, b in zip(*scores, strict=True)])

        return hook

    def capture_mass(module, args, kwargs):
        masses.append(kwargs["sink_mass"].double().clone())

    with torch.inference_mode(), ExitStack() as stack:
        # Grouped EP1 bypasses gate.forward. The test oracle reads the actual
        # pre-dispatch IDs using Halo's capture mode; the telemetry never arms it.
        grouped = getattr(layers[6].mlp, "_use_grouped_mm", False)
        if grouped:
            captured = stack.enter_context(captured_picks(model))
        for i in range(6, 18):
            if not grouped:
                stack.callback(layers[i].mlp.gate.register_forward_hook(capture_ids(i)).remove)
            if i >= 14:
                stack.callback(layers[i].loop_router_control.irou.register_forward_hook(capture_irou(i)).remove)
        stack.callback(layers[17].loop_router_control.register_forward_pre_hook(capture_mass, with_kwargs=True).remove)
        with RoutingTelemetry(model) as telemetry:
            for ids in ([[3, 6, 9, 4]], [[10, 11], [12, 13]]):
                model(input_ids=torch.tensor(ids), use_cache=False)

    if grouped:
        dispatched = {i: [chunk.tolist() for chunk in chunks] for i, chunks in enumerate(captured)}
    data = json.loads(json.dumps(telemetry.to_dict(), allow_nan=False))
    assert data["top_k"] == 8 and set(data["irou"]) == {"14", "15", "16", "17"}
    assert set(data["sink_mass"]) == {"17"}
    assert not telemetry.counts[:6].any() and not telemetry.counts[18:].any()
    rates = []
    for v in range(5):
        for i in range(6, 18):
            ids = torch.tensor(dispatched[i][v] + dispatched[i][5 + v])
            assert data["counts"][i][v] == torch.bincount(ids.flatten(), minlength=128).tolist()
            if i >= 14:
                pairs = transitions[i][v] + transitions[i][5 + v]
                n = len(pairs)
                rate = sum(a != b for a, b in pairs) / n
                rates.append(rate)
                assert data["irou"][str(i)][v] == pytest.approx(
                    {
                        "tokens": n,
                        "set_flip_rate": rate,
                        "mean_jaccard": sum(len(a & b) / len(a | b) for a, b in pairs) / n,
                    }
                )
        raw = torch.cat(masses[v::5])
        stats = data["sink_mass"]["17"][v]
        assert stats["tokens"] == len(raw) == 8
        assert stats["mean"] == pytest.approx(raw.mean(0).tolist())
        assert stats["std"] == pytest.approx(raw.std(0, correction=0).tolist())
    assert max(rates) > 0 and min(rates) < 1
