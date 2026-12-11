"""Exercise Halo packing and private Mini adapter views without public weights."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from peft.utils.other import get_pattern_key
from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

import halo  # noqa: F401 -- kernel dispatch before Transformers
from competition.broadsheet.loop_adapter import (
    load_adapter_view,
    load_pristine_base,
    local_loop_base_identity,
    read_loop_adapter,
)
from competition.broadsheet.scripts import run_tersheet_v3_full as runner
from halo.checkpoint.parallel.adapters import live_adapter_tensors
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_loop_routing import get_inkling2_loop_design
from halo.models.introspection.module_tree import backbone_with_layers
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_VISION
from tests.common.tiny_models import word_level_tokenizer


@pytest.fixture(scope="module")
def pristine(tmp_path_factory, request):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        apply_inkling2_patches()
        path = tmp_path_factory.mktemp("pristine-mini")
        text = {
            **TINY_INKLING2_LOOP_TEXT,
            "num_hidden_layers": 24,
            "n_layers_per_attn_res_block": 6,
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3},
            **getattr(request, "param", {}),
        }
        config = Inkling2LoopConfig(text_config=text, vision_config=dict(TINY_INKLING2_VISION))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            Inkling2LoopForConditionalGeneration(config).save_pretrained(path)
        word_level_tokenizer(("question", "yes", "no")).save_pretrained(path)
        yield load_pristine_base(
            str(path),
            local_loop_base_identity(str(path)),
            device="cpu",
            dtype=torch.float32,
            attn_implementation="eager",
            use_grouped_gemm=False,
        )
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("arm", [runner.CONTROL, runner.G64_L11B16, runner.G64_SUBPASS_L11])
def test_peft_patterns_match_all_and_only_global_pass_leaves(pristine, arm):
    base, _ = pristine
    model = runner.fresh_adapter_view(base, arm, dtype=torch.float32, use_grouped_gemm=False)
    assert sum(
        p.numel() for name, p in model.named_parameters() if p.requires_grad and name.endswith(".middle_pass_alpha")
    ) == (arm.middle_pass_repeats - 1) * (2 if arm.per_block_middle_pass_alpha else 1)
    config = model.peft_config["default"]
    # PEFT can compress target_modules into a shorter set of suffixes. Check
    # the concrete wrapped paths rather than the stored target expressions.
    leaves = {path: leaf for path, leaf in model.get_base_model().named_modules() if hasattr(leaf, "lora_A")}
    assert len(leaves) == 240
    global_layers = arm.global_layers
    expected = (
        {
            (layer, projection, visit)
            for layer in global_layers
            for projection in runner.PROJECTIONS
            for visit in (range(3) if layer in runner.CORE else (None,))
        }
        if arm.global_rank > 16
        else set()
    )
    assert len(config.rank_pattern) == len(config.alpha_pattern) == len(expected)
    matched = set()
    for path, leaf in leaves.items():
        layer_path, projection_path = path.split(".self_attn.")
        layer = int(layer_path.rsplit(".", 1)[1])
        projection = projection_path.split(".", 1)[0]
        rank = arm.global_rank if layer in global_layers else 16
        assert leaf.lora_A["default"].weight.shape[0] == leaf.lora_B["default"].weight.shape[1] == rank
        assert leaf.lora_alpha["default"] == 2 * rank
        assert leaf.scaling["default"] == 2
        if get_pattern_key(config.rank_pattern.keys(), path) in config.rank_pattern:
            visit = int(path.rsplit(".", 1)[1]) if ".by_pass." in path else None
            matched.add((layer, projection, visit))
    assert matched == expected
    if matched:
        path = next(path for path in leaves if ".11." in path)
        for near_miss in (
            path.replace(".11.", ".111."),
            path.replace(".11.", "X11."),
            path.rsplit(".by_pass.", 1)[0],
            path + ".extra",
        ):
            assert get_pattern_key(config.rank_pattern.keys(), near_miss) == near_miss
            assert get_pattern_key(config.alpha_pattern.keys(), near_miss) == near_miss


@pytest.mark.parametrize("tail", [0, 3, 12])
def test_tail_pack_order_every_epoch(tail):
    generator = torch.Generator().manual_seed(runner.TRAIN_SEED)
    reference = torch.Generator().manual_seed(runner.TRAIN_SEED)
    for _ in range(3):
        order = runner.epoch_order(12, tail, generator)
        assert order == torch.randperm(12 - tail, generator=reference).tolist() + list(range(12 - tail, 12))
        assert sorted(order) == list(range(12))


def test_runtime_rebuild_keeps_independent_bfd_partitions(pristine):
    base, _ = pristine
    tokenizer = word_level_tokenizer(("question", "first", "second"))
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|message_model|>"]})
    tokenizer.chat_template = (
        "{% for m in messages %}{% if m.role == 'assistant' %}"
        "{% generation %}<|message_model|>{{ m.content }}<eos>{% endgeneration %}"
        "{% else %}{{ m.content }}{% endif %}{% endfor %}"
    )
    train, sealed = [], []
    for answer in ("first", "second"):
        messages = [{"role": "user", "content": "question"}, {"role": "assistant", "content": answer}]
        train.append({"messages": messages, "tools": [], "reasoning_effort": "none"})
        ids = tokenizer.encode(f"question<|message_model|>{answer}<eos>", add_special_tokens=False)
        sealed.append({"input_ids": ids, "labels": [-100, *ids[1:]], "seq_lengths": [len(ids)]})
    pack = {
        "tokens": 8,
        "packs": 2,
        "sft_eos_ids": [1],
        "max_seq_length": 16,
        "bfd_row_counts": [1, 1],
        "supervised_tokens": 6,
    }
    config = deepcopy(base.config)
    config.text_config.eos_token_id = 1
    batches = runner.packed_examples(train, tokenizer, config, None, 16, pack, sealed)
    assert [batch["input_ids"][0].tolist() for batch in batches] == [row["input_ids"] for row in sealed]
    with pytest.raises(ValueError, match="pack order"):
        runner.packed_examples(train, tokenizer, config, None, 16, pack, sealed[::-1])


def test_blap_manifest_round_trip_over_unchanged_pristine_storage(pristine, tmp_path):
    base, tokenizer = pristine
    options = {"dtype": torch.float32, "use_grouped_gemm": False}
    arm = replace(runner.G64_L11B16, blap_rank=16, blap_late_rank=64, irou=False, sink17=False, middle_pass_repeats=1)
    model = runner.fresh_adapter_view(base, arm, **options)
    layers = backbone_with_layers(model.get_base_model()).layers
    pristine_layers = backbone_with_layers(base).layers
    assert get_inkling2_loop_design(base) is None
    immutable = {name: parameter.clone() for name, parameter in base.named_parameters()}
    for index in range(24):
        layer = layers[index]
        if index not in runner.CORE:
            assert not hasattr(layer, "loop_router_control")
            continue
        control = layer.loop_router_control.modules_to_save["default"]
        rank = 64 if index in (11, 14, 15, 16, 17) else 16
        assert control.slope_down.weight.shape == (rank, 128)
        assert control.slope_up.shape == (3, 8, rank)
        assert control.slope_up.count_nonzero() == 0
        leaves = layer.self_attn.q_proj.linear.by_pass
        assert len({id(leaf.lora_A["default"].weight) for leaf in leaves}) == 3
        assert all(
            leaf.get_base_layer().weight.data_ptr() == pristine_layers[index].self_attn.q_proj.linear.weight.data_ptr()
            for leaf in leaves
        )

    initial = {key: tensor.detach().clone() for key, tensor in live_adapter_tensors(model).items()}
    ids = torch.tensor([[3, 12, 15, 8, 19, 2]])
    labels = ids.clone()
    labels[:, :2] = -100
    history = []
    runner.tune(
        model,
        [{"input_ids": ids, "labels": labels}],
        {"epochs": 1, "learning_rate": 3e-5, "warmup": 0, "grad_accum": 8},
        float("inf"),
        lambda epoch, rows: history.extend(rows),
    )
    assert history[0]["supervised_tokens"] == 4
    current = live_adapter_tensors(model)
    assert any(not torch.equal(initial[key], tensor) for key, tensor in current.items() if ".slope_up" in key)
    assert any(not torch.equal(initial[key], tensor) for key, tensor in current.items() if ".lora_B." in key)
    for name, parameter in base.named_parameters():
        assert not parameter.requires_grad
        assert torch.equal(parameter, immutable[name])

    path = tmp_path / "adapter"
    runner.save_adapter(model, tokenizer, path)
    spec = read_loop_adapter(path)
    assert spec.manifest["schema"] == 2
    assert spec.manifest["router_mode"] == "blap"
    assert spec.manifest["blap_layers"] == list(range(6, 18))
    assert spec.manifest["blap_late_layers"] == [11, 14, 15, 16, 17]
    assert (spec.manifest["blap_rank"], spec.manifest["blap_late_rank"]) == (16, 64)
    assert spec.manifest["cache_offsets"] == [0, 18, 30]
    assert spec.manifest["untied_loop_attn_lora"] is True
    assert spec.manifest["tied_pass_control"] is False
    restored = load_adapter_view(base, spec, **options)
    reloaded = live_adapter_tensors(restored)
    assert current.keys() == reloaded.keys()
    for key, value in current.items():
        torch.testing.assert_close(reloaded[key], value, atol=0, rtol=0)
    with torch.no_grad():
        expected = model.eval()(input_ids=ids, use_cache=False).logits
        torch.testing.assert_close(restored(input_ids=ids, use_cache=False).logits, expected, atol=0, rtol=0)


def test_resume_trained_g64_adapter(pristine, tmp_path):
    base, tokenizer = pristine
    arm = runner.G64_L11B16
    runtime = {"dtype": torch.float32, "use_grouped_gemm": False}
    model = runner.fresh_adapter_view(base, arm, **runtime)
    ids = torch.tensor([[3, 12, 15, 8, 19, 2]])
    model.train()
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3, weight_decay=0).step()
    trained = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    (alpha,) = [t for n, t in trained.items() if n.endswith(".middle_pass_alpha")]
    assert alpha.count_nonzero() == 2
    checkpoint = tmp_path / "checkpoint-epoch-2"
    runner.save_adapter(model, tokenizer, checkpoint)

    with pytest.raises(ValueError, match="loop design"):
        runner.resume_adapter_view(base, replace(arm, middle_pass_repeats=2), checkpoint, **runtime)
    with pytest.raises(ValueError, match="Wrong rank"):
        runner.resume_adapter_view(base, replace(arm, global_layers=(11, 17)), checkpoint, **runtime)
    resumed = runner.resume_adapter_view(base, arm, checkpoint, **runtime)
    params = {n: p for n, p in resumed.named_parameters() if p.requires_grad}
    assert sum(p.numel() for p in params.values()) == runner.parameter_counts(base.config.to_dict(), arm)["total"]
    assert params.keys() == trained.keys()
    assert all(torch.equal(p, trained[n]) for n, p in params.items())
    optimizer = torch.optim.AdamW(params.values(), lr=1e-3, weight_decay=0)
    resumed(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    optimizer.step()
    for marker in (".lora_A.", ".lora_B.", ".mlp.gate.", ".irou.refine.", ".sink_to_router.", ".middle_pass_alpha"):
        assert any(
            marker in n
            and p.grad is not None
            and torch.isfinite(p.grad).all()
            and p.grad.count_nonzero()
            and not torch.equal(p, trained[n])
            for n, p in params.items()
        ), marker
    assert all(not p.requires_grad and p.grad is None for p in base.parameters())


def test_relative_ttl_uses_only_the_containers_monotonic_clock(monkeypatch):
    container_time = 900.0

    def clock():
        return container_time

    monkeypatch.setattr(runner.time, "time", lambda: pytest.fail("A host/container wall clock was read"))
    soft, hard = runner.relative_deadlines(600, clock=clock)
    assert (soft, hard) == (1470, 1500)
    container_time = 1469.99
    runner.check_deadline(soft, clock=clock)
    container_time = 1470
    with pytest.raises(TimeoutError):
        runner.check_deadline(soft, clock=clock)
    with pytest.raises(ValueError, match="TTL"):
        runner.relative_deadlines(30, clock=clock)
    with pytest.raises(ValueError, match="TTL"):
        runner.relative_deadlines(runner.MAX_TTL + 1, clock=clock)


@pytest.mark.parametrize("invalid", [True, 2.0, "2", 0, -1])
def test_invalid_middle_pass_repeats(invalid):
    with pytest.raises(ValueError, match="middle_pass_repeats"):
        runner.validate_arm(replace(runner.CONTROL, middle_pass_repeats=invalid))
