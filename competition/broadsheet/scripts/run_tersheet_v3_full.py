# ruff: noqa: T201 -- training progress
"""Pinned Mini snapshot, Halo packing and single-GPU adapter training."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import time
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path

from competition.broadsheet.scripts.hf_artifacts import MODEL, REVISION, file_sha256

HALO = Path(__file__).resolve().parents[3]
MAX_TTL, SHUTDOWN_SECONDS = 86_400, 30
STAGE_HALO_COMMIT = "ae9ea2811c9022c06f3c741a33467e73c7bdcee9"
HALO_COMMIT = "bbdc84c4214aaaf64a474a637fd17dd9c7dba827"
ARCHIVE_SHA = "17a464e2c6a1316b12a09d3c9c7859bb6d8fad4f53fb61ab5869f0d8508100d1"
SOURCE_SHA = "7f19da84b5270c128e6cb4b72f70896a5e01ca40e4a88d515bd94c26e1c6b3c6"
SNAPSHOT_PATH = Path(f"models--thinkingmachines--Inkling-2-Mini/snapshots/{REVISION}")
SNAPSHOT_SHA = {
    "config.json": "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
    "chat_template.jinja": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    "special_tokens_map.json": "c16f44b3594563d82743ddb0417a2be1bfe3e2000dfad2da4b8f32554593e1a0",
    "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "tokenizer_config.json": "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636",
}
TRAIN_FILES = ("train.jsonl", "packed_train.jsonl")
CORE = range(6, 18)
GLOBAL_LAYERS = (11, 17)
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "relative_position_bias", "o_proj")
ATTENTION_TARGETS = r".*language_model\.layers\.\d+\.self_attn\.(" + "|".join(PROJECTIONS) + r")\.linear"
LOCAL_RANK = 16
TRAIN_SEED = 42
DEFAULT_TTL = 28_800
ARTIFACT_LIMIT = 2**30
file_sha = file_sha256


@dataclass(frozen=True)
class Arm:
    name: str
    global_rank: int
    blap_rank: int
    blap_late_rank: int
    blap_late_layers: tuple[int, ...]
    irou: bool = False
    sink17: bool = False
    middle_pass_repeats: int = 1
    global_layers: tuple[int, ...] = GLOBAL_LAYERS
    per_block_middle_pass_alpha: bool = False
    subpass_blap: bool = False
    irou_layers: tuple[int, ...] | None = None
    sink_layers: tuple[int, ...] | None = None

    def rank(self, layer):
        return self.global_rank if layer in self.global_layers else LOCAL_RANK

    def slope_rank(self, layer):
        return self.blap_late_rank if layer in self.blap_late_layers else self.blap_rank


CONTROL = Arm("E_blap", 16, 8, 16, (14, 15, 16, 17))
G64_L11B16 = replace(
    CONTROL,
    irou=True,
    sink17=True,
    middle_pass_repeats=3,
    name="E_blap_g64_l11b16_irou_sink17_p1x3",
    global_rank=64,
    global_layers=(5, 11, 17, 23),
    blap_late_layers=(11, 14, 15, 16, 17),
)
G64_SUBPASS_L11 = replace(
    G64_L11B16,
    name="E_blap_g64_l11b16_subpass_l11",
    per_block_middle_pass_alpha=True,
    subpass_blap=True,
    irou_layers=(11, 14, 15, 16, 17),
    sink_layers=(11, 17),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_training_gpu(cuda):
    require(cuda.device_count() == 1, "Select exactly one training GPU with CUDA_VISIBLE_DEVICES")
    require(cuda.get_device_properties(0).total_memory >= 130 * 1024**3, "Training requires at least 130 GiB of VRAM")


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def rows_from(payload):
    return [json.loads(line) for line in payload.splitlines()]


def validate_arm(arm):
    require(
        type(arm.middle_pass_repeats) is int and arm.middle_pass_repeats >= 1,
        f"{arm.name}: middle_pass_repeats must be an integer >= 1",
    )
    require(
        arm.global_rank in (16, 32, 64) and 0 < arm.blap_rank <= arm.blap_late_rank <= 64,
        f"{arm.name}: invalid attention or BLAP ranks",
    )
    layers = arm.blap_late_layers
    require(
        layers and list(layers) == sorted(set(layers)) and set(layers) <= set(CORE),
        f"{arm.name}: BLAP late layers must be distinct, sorted physical layers in [6, 18)",
    )
    require(
        arm.middle_pass_repeats > 1 or not (arm.subpass_blap or arm.per_block_middle_pass_alpha),
        f"{arm.name}: subpass BLAP and per-block alpha require middle_pass_repeats > 1",
    )
    for field, sites, allowed in (
        ("irou_layers", arm.irou_layers, CORE),
        ("sink_layers", arm.sink_layers, GLOBAL_LAYERS),
    ):
        if sites is not None:
            require(
                sites and len(sites) == len(set(sites)) and set(sites) <= set(allowed),
                f"{arm.name}: {field} must name distinct eligible physical layers",
            )


def attention_patterns(layer_root, arm):
    """PEFT uses end-anchored regexes against the leaf path during injection."""
    ranks = {}
    if arm.global_rank != LOCAL_RANK:
        for layer in arm.global_layers:
            for projection in PROJECTIONS:
                path = f"{layer_root}.{layer}.self_attn.{projection}.linear"
                leaves = [f"{path}.by_pass.{visit}" for visit in range(3)] if layer in CORE else [path]
                for leaf in leaves:
                    ranks["^" + re.escape(leaf)] = arm.global_rank
    return ranks, {key: 2 * rank for key, rank in ranks.items()}


def verify_snapshot(snapshot):
    for name, digest in SNAPSHOT_SHA.items():
        require(file_sha(snapshot / name) == digest, f"Pristine snapshot changed: {name}")
    return json.loads((snapshot / "config.json").read_bytes())


def default_snapshot():
    home = Path(
        os.environ.get("HF_HOME", Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface")
    )
    cache = Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", home / "hub")))
    return cache / SNAPSHOT_PATH


def prepare_base_snapshot(cache_dir=None, *, fetch=False):
    """Resolve pinned Mini in the HF cache, optionally fetching anonymously first."""
    from huggingface_hub import constants, snapshot_download  # noqa: PLC0415 -- optional Hub fetch

    cache = Path(cache_dir or constants.HF_HUB_CACHE).expanduser().resolve()
    require(not cache.is_relative_to(HALO), "Use a model cache outside the checkout")
    snapshot = cache / SNAPSHOT_PATH
    if fetch:
        downloaded = snapshot_download(
            MODEL,
            revision=REVISION,
            token=False,
            endpoint="https://huggingface.co",
            cache_dir=cache,
            ignore_patterns=["*/*"],
        )
        require(Path(downloaded).resolve() == snapshot.resolve(), "Hub returned an unexpected Mini revision")
    verify_snapshot(snapshot)
    return snapshot


@contextmanager
def offline_base(cache_dir=None, *, fetch=False):
    """Use one verified cache for the base and adapters, with Hub access disabled."""
    from huggingface_hub import constants  # noqa: PLC0415 -- needed only to load the model

    snapshot = prepare_base_snapshot(cache_dir, fetch=fetch)
    previous = constants.HF_HUB_CACHE, constants.HF_HUB_OFFLINE
    # PEFT reads the environment directly before probing the base config on main.
    previous_offline = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    constants.HF_HUB_CACHE = str(snapshot.parents[2])
    constants.HF_HUB_OFFLINE = True
    try:
        yield snapshot
    finally:
        constants.HF_HUB_CACHE, constants.HF_HUB_OFFLINE = previous
        if previous_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = previous_offline


def verify_halo_source():
    """Check runtime paths and bytes against HALO_COMMIT without requiring Git objects."""
    names = ["pyproject.toml", "competition/broadsheet/loop_adapter.py"]
    for folder in ("halo", "jinja-templates"):
        for path in (HALO / folder).rglob("*"):
            if "__pycache__" not in path.parts and not path.is_dir():
                names.append(path.relative_to(HALO).as_posix())
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(name.encode() + b"\0" + bytes.fromhex(file_sha(HALO / name)))
    require(digest.hexdigest() == SOURCE_SHA, "Runtime source differs from the pinned Halo revision")


def parameter_counts(config, arm):
    """Count serialization-independent trainable elements from the pinned release geometry."""
    validate_arm(arm)
    text = config["text_config"]
    depth, hidden, experts = (text[key] for key in ("num_hidden_layers", "hidden_size", "n_routed_experts"))
    loop = text["loop_config"]
    passes = loop["num_passes"]
    stride = text["n_layers_per_attn_res_block"]
    global_layers = set(range(stride - 1, depth, stride))
    require(
        range(loop["core_start"], loop["core_end"]) == CORE
        and passes == 3
        and global_layers.intersection(CORE) == set(GLOBAL_LAYERS),
        "Unexpected Mini loop geometry",
    )
    attention = 0
    for layer in range(depth):
        prefix = "" if layer in global_layers else "swa_"
        heads, kv_heads, head_dim = (
            text[prefix + key] for key in ("num_attention_heads", "num_key_value_heads", "head_dim")
        )
        # q/o, k/v, then the relative-bias projection. No other attention weights train.
        rank_unit = 5 * hidden + 2 * (heads + kv_heads) * head_dim + heads * text["d_rel"]
        attention += rank_unit * arm.rank(layer) * (passes if layer in CORE else 1)
    gates = depth * hidden * experts
    slope_ranks = sum(arm.slope_rank(layer) for layer in CORE)
    blap = (hidden + passes * experts) * slope_ranks
    repeats = arm.middle_pass_repeats - 1
    irou_sites = len(arm.irou_layers) if arm.irou_layers is not None else (4 if arm.irou else 0)
    sink_sites = len(arm.sink_layers) if arm.sink_layers is not None else int(arm.sink17)
    irou = irou_sites * 2 * experts * 64
    sink17 = sink_sites * (passes * text["num_attention_heads"] + text["num_key_value_heads"] * experts)
    alpha_width = max(1, sum(layer % stride == 0 for layer in CORE)) if arm.per_block_middle_pass_alpha else 1
    components = {
        "attention_lora": attention,
        "gates": gates,
        "blap": blap,
        "irou": irou,
        "sink17": sink17,
        "subpass_blap": repeats * experts * slope_ranks if arm.subpass_blap else 0,
        "middle_pass_alpha": repeats * alpha_width,
    }
    return {**components, "total": sum(components.values())}


def relative_deadlines(ttl_seconds, *, clock: Callable[[], float] = time.monotonic):
    require(
        type(ttl_seconds) is int and SHUTDOWN_SECONDS < ttl_seconds <= MAX_TTL,
        f"TTL must be an integer in [{SHUTDOWN_SECONDS + 1}, {MAX_TTL}] seconds",
    )
    hard = clock() + ttl_seconds
    return hard - SHUTDOWN_SECONDS, hard


def check_deadline(deadline, *, clock=time.monotonic):
    if clock() >= deadline:
        raise TimeoutError("Cohort-3 exhausted its run time budget")


def build_packed_batches(train, tokenizer, config, generation_config, max_length, pack):
    """Build completion-only BFD batches and their serializable CPU audit rows."""
    from datasets import Dataset, concatenate_datasets  # noqa: PLC0415 -- packing only

    from halo.data.collators.factory import select_data_collator  # noqa: PLC0415 -- packing only
    from halo.data.pipeline.coordinated_map import coordinated_pack  # noqa: PLC0415 -- packing only
    from halo.data.pipeline.text_rows import build_chat_row_processor  # noqa: PLC0415 -- packing only
    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415 -- packing only

    eos = resolve_eos_token_ids(tokenizer, config, generation_config)
    require(sorted(eos) == pack["sft_eos_ids"], "SFT EOS IDs differ from the full CPU stage")
    processor = build_chat_row_processor(
        tokenizer,
        max_length,
        eos_token_ids=eos,
        conversation_field="messages",
        tools_field="tools",
        reasoning_effort_field="reasoning_effort",
    )
    previous_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        collator = select_data_collator(
            tokenizer,
            train_on_completions_only=True,
            packing=True,
            assistant_message_template="<|message_model|>",
            model_config=config,
            generation_config=generation_config,
            emit_varlen_one_document=True,
        )
        docs = [processor(row) for row in train]
        require(all(0 < len(doc["input_ids"]) <= max_length for doc in docs), "Runtime dropped a training row")
        sizes = pack.get("bfd_row_counts", [len(docs)])
        caps = pack.get("bfd_pack_lengths", [max_length] * len(sizes))
        require(
            all(size > 0 for size in sizes) and sum(sizes) == len(docs) and len(caps) == len(sizes),
            "Invalid BFD partitions",
        )
        partitions = []
        start = 0
        for size, cap in zip(sizes, caps, strict=True):
            partitions.append(
                coordinated_pack(
                    Dataset.from_list(docs[start : start + size]), min(cap, max_length), strategy="bfd", num_proc=1
                )
            )
            start += size
        packed = concatenate_datasets(partitions) if len(partitions) > 1 else partitions[0]
        batches = [collator([row]) for row in packed]
    finally:
        tokenizer.padding_side = previous_side
    examples = []
    for batch, row in zip(batches, packed, strict=True):
        lengths = row["seq_lengths"]
        require(
            batch["position_ids"][0].tolist() == [pos for length in lengths for pos in range(length)],
            "Runtime packed positions do not reset at each document boundary",
        )
        examples.append(
            {
                "input_ids": batch["input_ids"][0].tolist(),
                "labels": batch["labels"][0].tolist(),
                "seq_lengths": lengths,
            }
        )
    return batches, examples


def packed_examples(train, tokenizer, config, generation_config, max_length, pack, sealed):
    """Build batches through Halo and check every document against the CPU audit."""
    batches, examples = build_packed_batches(train, tokenizer, config, generation_config, max_length, pack)
    require(
        packed_document_counts(sealed) == packed_document_counts(examples),
        "Runtime packing changed the reviewed documents, labels or boundaries",
    )
    if max_length == pack["max_seq_length"]:
        require(examples == sealed and len(examples) == pack["packs"], "Runtime BFD pack order differs from CPU stage")
    require(
        sum(len(row["input_ids"]) for row in examples) == pack["tokens"]
        and sum(int((batch["labels"][..., 1:] != -100).sum()) for batch in batches) == pack["supervised_tokens"],
        "Runtime token totals differ from the CPU stage",
    )
    return batches


def packed_document_counts(examples):
    docs = Counter()
    for row in examples:
        offset = 0
        for length in row["seq_lengths"]:
            end = offset + length
            require(length > 1 and row["labels"][offset] == -100, "Expected a masked first token per document")
            docs[tuple(row["input_ids"][offset:end]), tuple(row["labels"][offset:end])] += 1
            offset = end
        require(offset == len(row["input_ids"]) == len(row["labels"]), "Invalid packed document boundaries")
    return docs


def arm_loop_design(base, arm):
    from halo.models.families.inkling2_loop_routing import (  # noqa: PLC0415 -- modeling only
        resolve_inkling2_loop_design,
    )

    return resolve_inkling2_loop_design(
        base,
        router_mode="blap",
        tied_pass_control=False,
        untied_loop_attn_lora=True,
        blap_rank=arm.blap_rank,
        blap_late_rank=arm.blap_late_rank,
        blap_late_layers=arm.blap_late_layers,
        irou=arm.irou,
        sink17=arm.sink17,
        middle_pass_repeats=arm.middle_pass_repeats,
        per_block_middle_pass_alpha=arm.per_block_middle_pass_alpha,
        subpass_blap=arm.subpass_blap,
        irou_layers=arm.irou_layers,
        sink_layers=arm.sink_layers,
    )


def fresh_adapter_view(base, arm, *, dtype, use_grouped_gemm):
    """Install fresh BLAP and PEFT onto a private tree over one pristine base."""
    import torch  # noqa: PLC0415 -- modeling only
    from peft import get_peft_model  # noqa: PLC0415 -- modeling only

    from halo.checkpoint.loop_routing import (  # noqa: PLC0415 -- modeling only
        get_loop_fixture_identity,
        stamp_loop_routing_run,
    )
    from halo.checkpoint.parallel.adapters import live_adapter_tensors  # noqa: PLC0415 -- modeling only
    from halo.checkpoint.weights_source import weights_read_at, weights_read_from  # noqa: PLC0415 -- modeling only
    from halo.configs.script_arguments import ModelArguments  # noqa: PLC0415 -- modeling only
    from halo.model_loading.parallel.peft_setup import (  # noqa: PLC0415 -- modeling only
        build_peft_config,
        verify_inkling2_loop_peft_wrap,
    )
    from halo.models.families.inkling2_loop_routing import (  # noqa: PLC0415 -- modeling only
        apply_inkling2_loop_routing,
    )
    from halo.models.introspection.module_tree import backbone_with_layers  # noqa: PLC0415 -- modeling only

    validate_arm(arm)
    # Mirror load_adapter_view's ownership: only immutable weight storage is
    # shared. PEFT needs a private, mutable router and a private original router.
    require(not any(p.requires_grad for p in base.parameters()), "Expected a frozen pristine base")
    gates = {id(p) for layer in backbone_with_layers(base).layers for p in layer.mlp.gate.parameters()}
    aliases = {
        id(p): torch.nn.Parameter(p.detach(), requires_grad=False) for p in base.parameters() if id(p) not in gates
    }
    model = deepcopy(base, aliases)
    if use_grouped_gemm:
        require(
            all(layer.mlp._fused_glu_mul.__self__ is layer.mlp.act_fn for layer in backbone_with_layers(model).layers),
            "Grouped GEMM is bound to a different model view",
        )
    device = next(base.parameters()).device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(TRAIN_SEED)
        apply_inkling2_loop_routing(model, arm_loop_design(model, arm))
        stamp_loop_routing_run(model, dtype=dtype, use_grouped_gemm=use_grouped_gemm)
        config = build_peft_config(
            model,
            ModelArguments(
                use_peft=True,
                lora_r=LOCAL_RANK,
                lora_alpha=2 * LOCAL_RANK,
                lora_dropout=0.0,
                lora_task_type="CAUSAL_LM",
                lora_target_modules=ATTENTION_TARGETS,
                lora_modules_to_save=["mlp.gate", "loop_router_control"],
                untied_loop_attn_lora=True,
                inkling2_loop_router="blap",
                middle_pass_repeats=arm.middle_pass_repeats,
            ),
        )
        layers = backbone_with_layers(model).layers
        layer_root = next(name for name, module in model.named_modules() if module is layers)
        config.rank_pattern, config.alpha_pattern = attention_patterns(layer_root, arm)
        wrapped = get_peft_model(model, config, autocast_adapter_dtype=False)
        config.base_model_name_or_path = weights_read_from(base)
        config.revision = weights_read_at(base) or get_loop_fixture_identity(base)
        verify_inkling2_loop_peft_wrap(wrapped)
        verify_attention_ranks(layers, arm)
    trainable = {id(p) for p in wrapped.parameters() if p.requires_grad}
    saved = {id(tensor) for tensor in live_adapter_tensors(wrapped).values() if isinstance(tensor, torch.nn.Parameter)}
    require(
        trainable == saved and not trainable.intersection(id(p) for p in aliases.values()),
        "Only private, checkpointed adapter parameters may train",
    )
    return wrapped


def resume_adapter_view(base, arm, resume_path, **runtime):
    import torch  # noqa: PLC0415 -- modeling only

    from competition.broadsheet.loop_adapter import (  # noqa: PLC0415 -- modeling only
        load_adapter_view,
        read_loop_adapter,
    )
    from halo.checkpoint.parallel.adapters import live_adapter_tensors  # noqa: PLC0415 -- modeling only
    from halo.models.families.inkling2_loop_routing import get_inkling2_loop_design  # noqa: PLC0415 -- modeling only
    from halo.models.introspection.module_tree import backbone_with_layers  # noqa: PLC0415 -- modeling only

    spec = read_loop_adapter(resume_path)
    model = load_adapter_view(base, spec, **runtime)
    design = get_inkling2_loop_design(model)
    target_design = arm_loop_design(base, arm)
    require(design == target_design, f"Checkpoint loop design differs from {arm.name}")
    verify_attention_ranks(backbone_with_layers(model.get_base_model()).layers, arm)
    # Halo restores a verified inference view; activate only its private PEFT adapter for training.
    model.peft_config["default"].inference_mode = False
    model.train()
    model.set_adapter("default", inference_mode=False)
    saved = {id(t) for t in live_adapter_tensors(model).values() if isinstance(t, torch.nn.Parameter)}
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    require({id(p) for p in params.values()} == saved, "Resumed trainables differ from saved adapter parameters")
    actual = sum(p.numel() for p in params.values())
    require(
        actual == parameter_counts(base.config.to_dict(), arm)["total"],
        f"{arm.name}: unexpected trainable count {actual}",
    )
    return model


def verify_attention_ranks(layers, arm):
    for index, layer in enumerate(layers):
        require(
            layer.self_attn.is_sliding == (index not in (5, 11, 17, 23)),
            f"Unexpected attention window at physical layer {index}",
        )
        rank = arm.rank(index)
        for path in PROJECTIONS:
            linear = layer.self_attn.get_submodule(f"{path}.linear")
            leaves = linear.by_pass if index in CORE else (linear,)
            for leaf in leaves:
                require(
                    (leaf.r["default"], leaf.lora_alpha["default"], leaf.scaling["default"]) == (rank, 2 * rank, 2),
                    f"Wrong rank, alpha or scaling at layer {index}, {path}",
                )


def save_adapter(model, tokenizer, path):
    from halo.checkpoint.loop_routing import write_loop_routing_manifest  # noqa: PLC0415 -- modeling only
    from halo.models.introspection.unwrapping import base_transformers_model  # noqa: PLC0415 -- modeling only

    model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    tokenizer.save_pretrained(path)
    write_loop_routing_manifest(str(path), base_transformers_model(model))


def optimizer_groups(params, lr, gate_lr_mult, alpha_lr_mult):
    rates = {"base": lr, "gate": lr * gate_lr_mult, "alpha": lr * alpha_lr_mult}
    groups = {key: {"name": key, "lr": rate, "params": [], "param_names": []} for key, rate in rates.items()}
    for name, param in params.items():
        key = "base"
        if "middle_pass_alpha" in name:
            key = "alpha"
        elif any(marker in name for marker in ("irou.refine", "sink_offset", "sink_to_router", "subpass_slope_up")):
            key = "gate"
        groups[key]["params"].append(param)
        groups[key]["param_names"].append(name)
    return [group for group in groups.values() if group["params"]]


def epoch_order(pack_count, tail_packs, generator):
    import torch  # noqa: PLC0415 -- training only

    require(0 <= tail_packs <= pack_count, "Invalid --tail-packs for this stage")
    prefix = pack_count - tail_packs
    return torch.randperm(prefix, generator=generator).tolist() + list(range(prefix, pack_count))


def tune(model, batches, plan, deadline, on_epoch, *, on_step=None):
    """Token-weighted completion CE, including the final short accumulation group."""
    import torch  # noqa: PLC0415 -- training only
    from transformers import get_cosine_schedule_with_warmup  # noqa: PLC0415 -- training only

    from halo.optimizers.adamw_bf16 import AdamWBF16  # noqa: PLC0415 -- training only

    torch.manual_seed(TRAIN_SEED)
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    groups = optimizer_groups(
        params, plan["learning_rate"], plan.get("gate_lr_mult", 1.0), plan.get("alpha_lr_mult", 1.0)
    )
    for group in groups:
        count = sum(p.numel() for p in group["params"])
        print(f"AdamWBF16 group={group['name']} parameters={count} lr={group['lr']}", flush=True)
    optimizer = AdamWBF16(groups, lr=plan["learning_rate"], weight_decay=0.0)
    steps = plan["epochs"] * math.ceil(len(batches) / plan["grad_accum"])
    scheduler = get_cosine_schedule_with_warmup(optimizer, math.ceil(steps * plan["warmup"]), steps)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    generator = torch.Generator().manual_seed(TRAIN_SEED)
    counts = [int((batch["labels"][..., 1:] != -100).sum()) for batch in batches]
    require(all(count > 0 for count in counts), "Packed batch has no supervised labels")
    step = 0
    for epoch in range(1, plan["epochs"] + 1):
        history = []
        order = epoch_order(len(batches), plan.get("tail_packs", 0), generator)
        for start in range(0, len(order), plan["grad_accum"]):
            group = order[start : start + plan["grad_accum"]]
            tokens = sum(counts[index] for index in group)
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for index in group:
                check_deadline(deadline)
                batch = {
                    key: value.to(model.device) if isinstance(value, torch.Tensor) else value
                    for key, value in batches[index].items()
                }
                loss = model(**batch, use_cache=False).loss
                require(torch.isfinite(loss).item(), "Nonfinite completion CE")
                weighted = loss * (counts[index] / tokens)
                weighted.backward()
                total += weighted.item()
            torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
            lr = scheduler.get_last_lr()[0]
            optimizer.step()
            scheduler.step()
            step += 1
            history.append({"epoch": epoch, "step": step, "lr": lr, "supervised_tokens": tokens, "loss": total})
            if on_step is not None:
                on_step(epoch, step)
            print(f"epoch={epoch} step={step}/{steps} tokens={tokens} lr={lr:.6g} loss={total:.4f}", flush=True)
        require(sum(row["supervised_tokens"] for row in history) == sum(counts), "Missing supervised tokens")
        check_deadline(deadline)
        on_epoch(epoch, history)
    optimizer.zero_grad(set_to_none=True)


def jsonl_bytes(rows):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode()


class Artifacts:
    """Publish files or whole checkpoints under a fresh run directory."""

    def __init__(self, dest):
        require(not dest.resolve().is_relative_to(HALO), "Use an artifact directory outside the submitted checkout")
        self.dest = dest
        self.bytes = 0
        self.hashes = {}
        dest.mkdir(parents=True, exist_ok=False)

    def reserve(self, name, size):
        target = self.dest / name
        require(not target.exists() and self.bytes + size <= ARTIFACT_LIMIT, f"Cannot publish {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        self.bytes += size
        return target

    def write(self, name, payload, *, append=False):
        size = len(payload)
        if append and name in self.hashes:
            target = self.dest / name
            previous = target.read_bytes()
            require(
                sha256(previous) == self.hashes[name] and self.bytes + size <= ARTIFACT_LIMIT, f"Cannot extend {name}"
            )
            payload = previous + payload
            self.bytes += size
        else:
            target = self.reserve(name, size)
        staging = target.with_name(f".{target.name}.pending")
        staging.write_bytes(payload)
        staging.rename(target)
        self.hashes[name] = sha256(payload)

    def checkpoint(self, name, source):
        files = sorted(path for path in source.rglob("*") if path.is_file())
        target = self.reserve(name, sum(path.stat().st_size for path in files))
        staging = target.with_name(f".{target.name}.pending")
        shutil.copytree(source, staging)
        # copytree preserves private scratch (0700) and safetensors (0600)
        # modes. A host-side collector may run as a different user.
        for directory, _, filenames in os.walk(staging):
            os.chmod(directory, 0o755)
            for filename in filenames:
                os.chmod(Path(directory) / filename, 0o644)
        staging.rename(target)
        for path in files:
            self.hashes[f"{name}/{path.relative_to(source)}"] = file_sha(path)
