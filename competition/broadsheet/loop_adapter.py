"""Rebuild and load an unmerged Broadsheet Inkling-2-Mini adapter for generation."""

from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import halo  # noqa: F401 - install Halo's kernel dispatch before importing Transformers' modeling code

# isort: split
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
)
from transformers.tokenization_utils_base import TOKENIZER_CONFIG_FILE
from transformers.utils import CONFIG_NAME

from halo.checkpoint.adapters import find_adapter_weight_file, read_adapter_config
from halo.checkpoint.format import SAFETENSORS_INDEX_FILE, WHOLE_MODEL_WEIGHT_FILES
from halo.checkpoint.loop_routing import (
    get_loop_fixture_identity,
    read_loop_routing_manifest,
    stamp_loop_routing_run,
    verify_loop_adapter_design,
)
from halo.checkpoint.parallel.adapters import live_adapter_tensors, restore_adapters
from halo.checkpoint.reading import resolve_checkpoint_weights
from halo.checkpoint.weights_source import (
    LOADED_WEIGHTS_FROM_ATTR,
    LOADED_WEIGHTS_REVISION_ATTR,
    weights_read_at,
    weights_read_from,
)
from halo.distributed.expert_parallel.families.inkling2 import verify_inkling2_loop_expert_backend
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.model_loading.dtype import cast_parameters_to_run_dtype, configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches, resolve_build_config
from halo.model_loading.parallel.loader import load_distributed_model
from halo.model_loading.parallel.model_source import resolve_model_source
from halo.model_loading.parallel.peft_setup import verify_inkling2_loop_peft_wrap
from halo.model_loading.tokenizer_setup import sync_special_token_id
from halo.models.families.inkling2_loop_routing import (
    IROU_DIM,
    apply_inkling2_loop_routing,
    get_inkling2_loop_design,
    resolve_inkling2_loop_design,
)
from halo.models.introspection.config_access import narrow_to_text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.moe.family_specs import INKLING2_ATTENTION_LINEARS, INKLING2_LOOP
from halo.models.peft_targets import lora_target_paths
from halo.runtime.ranks import get_local_rank, launcher_global_world_size

_CPU_GEMV_ALIGNMENT = 64


@dataclass(frozen=True)
class LoopAdapterSpec:
    path: Path
    base_name: str
    revision: str
    text_only: bool
    manifest: dict | None


def local_loop_base_identity(base_dir: str) -> str:
    """Digest a local CPU fixture's pristine base config, index and weight files."""
    layout = resolve_checkpoint_weights(base_dir)
    weights = (layout.legacy_bin,) if layout.legacy_bin else layout.shard_files
    if not weights:
        raise ValueError(f"No whole-model fixture weights in {base_dir}")
    index = (SAFETENSORS_INDEX_FILE,) if layout.index is not None else ()
    digest = hashlib.sha256()
    for name in (CONFIG_NAME, *index, *sorted(weights)):
        with open(layout.path(name), "rb") as handle:
            digest.update(name.encode("utf-8") + b"\0")
            digest.update(hashlib.file_digest(handle, "sha256").digest())
    return f"sha256:{digest.hexdigest()}"


def _load_cpu_base(base_name, revision, dtype, pc, *, text_only):
    configure_float32_matmul_precision()
    ep_config = pc.ep_config() if pc.use_grouped_gemm else None
    if ep_config is not None and not ep_config.grouped_gemm_enabled:
        raise ValueError("CPU grouped inference requires an explicit EP1 grouped-mm fixture")
    source = resolve_model_source(base_name, revision, tag="loop_adapter_cpu")
    config = resolve_build_config(source.local_dir, revision=None, trust_remote_code=False)
    if config.model_type not in INKLING2_LOOP.model_types:
        raise ValueError(f"Expected an Inkling-2-Mini base, got {config.model_type!r}")
    if text_only:
        config = narrow_to_text_config(config)
    attn = apply_family_patches(config, "eager")
    model_class = (
        Inkling2LoopForConditionalGeneration if config.model_type == "inkling2_loop" else Inkling2LoopForCausalLM
    )
    model = from_pretrained_verified(
        model_class, source.local_dir, config=config, dtype=dtype, attn_implementation=attn, trust_remote_code=False
    )
    cast_parameters_to_run_dtype(model, dtype)
    finalize_loaded_model(model, source.local_dir)
    if ep_config is not None:
        apply_ep_layers(model, ep_config)
    model.name_or_path = base_name
    setattr(model, LOADED_WEIGHTS_FROM_ATTR, base_name)
    setattr(model, LOADED_WEIGHTS_REVISION_ATTR, source.revision if not Path(base_name).is_dir() else None)
    tokenizer = AutoTokenizer.from_pretrained(source.local_dir, trust_remote_code=False)
    return model, tokenizer


def _reject_live_loop_merge():
    raise ValueError("Inkling-2-Mini loop adapters must stay unmerged; generate with the live adapter.")


def read_loop_adapter(adapter_dir) -> LoopAdapterSpec:
    """Read a local, unmerged LoRA checkpoint's pinned base and verified loop design."""
    path = Path(adapter_dir).expanduser().resolve()
    adapter_dir = str(path)
    if find_adapter_weight_file(adapter_dir) is None or any(
        (path / name).exists() for name in WHOLE_MODEL_WEIGHT_FILES
    ):
        raise ValueError("adapter_dir must be a local unmerged adapter directory")
    config = read_adapter_config(adapter_dir)
    if config.get("peft_type") != "LORA":
        raise ValueError("The Broadsheet loader requires an unmerged PEFT LORA adapter")
    manifest = read_loop_routing_manifest(adapter_dir)
    base_name = config.get("base_model_name_or_path")
    if not isinstance(base_name, str) or not base_name:
        raise ValueError("The adapter config is missing base_model_name_or_path")
    revision = config.get("revision")
    pattern = r"sha256:[0-9a-f]{64}" if Path(base_name).is_dir() else r"[0-9a-f]{40}"
    if not isinstance(revision, str) or not re.fullmatch(pattern, revision):
        raise ValueError("The adapter config must pin the base to a full Hub commit or a local fixture digest")
    return LoopAdapterSpec(
        path, base_name, revision, manifest is not None and manifest["model_type"] == "inkling2_loop_text", manifest
    )


def load_pristine_base(base_name, revision, *, device, dtype, attn_implementation, use_grouped_gemm, text_only=False):
    """Load and finalize one pinned, frozen base for inference and resident views."""
    base_name = str(base_name)
    device = torch.device(device)
    if launcher_global_world_size() != 1 or device.type not in ("cpu", "cuda"):
        raise ValueError("Inkling-2-Mini adapter inference requires one CPU or CUDA process")
    local_base = Path(base_name).is_dir()
    fixture_identity = None
    if local_base:
        if device.type != "cpu" or revision != local_loop_base_identity(base_name):
            raise ValueError("A local base requires CPU and a matching pristine fixture digest in the adapter config")
        fixture_identity, revision = revision, None
    elif not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("The adapter config must pin the base to a full Hub commit")

    pc = ParallelismConfig(world_size=1, gpus_per_node=1, use_grouped_gemm=use_grouped_gemm)
    if device.type == "cpu":
        if attn_implementation not in (None, "eager"):
            raise ValueError("The CPU fixture loader requires eager attention")
        model, tokenizer = _load_cpu_base(base_name, revision, dtype, pc, text_only=text_only)
        if fixture_identity is not None:
            model._inkling_loop_fixture_identity = fixture_identity
    else:
        rank = get_local_rank()
        if device.index is not None and device.index != rank:
            raise ValueError(f"Halo places the base on cuda:{rank}; select the GPU with CUDA_VISIBLE_DEVICES")
        with torch.cuda.device(rank):
            model, tokenizer = load_distributed_model(
                base_name,
                pc,
                revision=revision,
                dtype=dtype,
                trust_remote_code=False,
                attn_implementation=attn_implementation,
                text_only_model=text_only,
            )
    if model.config.model_type not in INKLING2_LOOP.model_types:
        raise ValueError(f"Expected an Inkling-2-Mini base, got {model.config.model_type!r}")
    verify_inkling2_loop_expert_backend(model, use_grouped_gemm=use_grouped_gemm)
    model._broadsheet_base_options = (dtype, text_only)
    tokenizer.padding_side = "left"
    return model.eval().requires_grad_(False), tokenizer


def _verify_resident_config(config, model, manifest):
    # PiSSA, OLoRA and other PEFT initializers can rewrite frozen base weights at injection.
    if config.init_lora_weights not in (True, False, "gaussian"):
        raise ValueError(f"Resident LoRA does not support init_lora_weights={config.init_lora_weights!r}")
    plain = LoraConfig(
        task_type="CAUSAL_LM",
        base_model_name_or_path=config.base_model_name_or_path,
        revision=config.revision,
        inference_mode=config.inference_mode,
        r=config.r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        init_lora_weights=config.init_lora_weights,
        use_rslora=config.use_rslora,
        target_modules=config.target_modules,
        exclude_modules=config.exclude_modules,
        modules_to_save=config.modules_to_save,
        rank_pattern=config.rank_pattern,
        alpha_pattern=config.alpha_pattern,
    ).to_dict()
    unsupported = [key for key, value in config.to_dict().items() if key != "peft_version" and value != plain[key]]
    if unsupported:
        raise ValueError(f"Resident views require ordinary attention LoRA; unsupported PEFT options: {unsupported}")
    saved_modules = {"mlp.gate"}
    if manifest and (manifest["router_mode"] != "off" or manifest.get("middle_pass_repeats", 1) > 1):
        saved_modules.add("loop_router_control")
    if set(config.modules_to_save or ()) != saved_modules:
        raise ValueError(f"Resident views require modules_to_save={sorted(saved_modules)}")
    layers = decoder_layers(backbone_with_layers(model))
    leaves = {
        child
        for layer in layers
        for path in INKLING2_ATTENTION_LINEARS
        for child in layer.self_attn.get_submodule(path).modules()
        if type(child) is torch.nn.Linear
    }
    matched = lora_target_paths(model, config)
    if {model.get_submodule(name) for name in matched} != leaves:
        raise ValueError("Resident LoRA targets must select the five attention projections of every layer and pass")


def _load_adapter(model, spec, *, dtype, use_grouped_gemm, pristine=None):
    manifest = spec.manifest
    adapter_dir = str(spec.path)
    if manifest is not None:
        design = resolve_inkling2_loop_design(
            model,
            router_mode=manifest["router_mode"],
            tied_pass_control=manifest["tied_pass_control"],
            message_readout_layers=manifest["message_readout_layers"] or None,
            blap_rank=manifest.get("blap_rank"),
            blap_late_rank=manifest.get("blap_late_rank"),
            blap_late_layers=manifest.get("blap_late_layers"),
            untied_loop_attn_lora=manifest["untied_loop_attn_lora"],
            irou=manifest.get("irou", False),
            irou_dim=manifest.get("irou_dim", IROU_DIM),
            sink17=manifest.get("sink17", False),
            middle_pass_repeats=manifest.get("middle_pass_repeats", 1),
            per_block_middle_pass_alpha=manifest.get("per_block_middle_pass_alpha", False),
            subpass_blap=manifest.get("subpass_blap", False),
            irou_layers=manifest.get("irou_layers") or None,
            sink_layers=manifest.get("sink_layers") or None,
        )
        stamp_loop_routing_run(model, use_grouped_gemm=use_grouped_gemm, dtype=dtype)
        verify_loop_adapter_design(adapter_dir, model, manifest, design)
        apply_inkling2_loop_routing(model, design)

    config = LoraConfig.from_pretrained(adapter_dir)
    if pristine is not None:
        _verify_resident_config(config, model, manifest)
    model = get_peft_model(model, config, autocast_adapter_dtype=False)
    verify_inkling2_loop_peft_wrap(model)
    if pristine is not None:
        shared_storage = {
            tensor.untyped_storage().data_ptr() for tensor in (*pristine.parameters(), *pristine.buffers())
        }
        for key, tensor in live_adapter_tensors(model).items():
            if tensor.untyped_storage().data_ptr() in shared_storage:
                raise ValueError(f"Restoring {key} would overwrite the resident base")
    if restore_adapters(adapter_dir, model, is_cp_mode=False, weights_only=True, align_saved_precision=True) is None:
        raise ValueError(f"No PEFT weights restored from {adapter_dir}")
    if manifest is not None or pristine is not None:
        # PEFT calls this instance guard before either merge_adapter or merge_and_unload touches a weight.
        model.base_model._check_merge_allowed = _reject_live_loop_merge
    return model.eval()


def load_adapter_view(base, spec, *, dtype, use_grouped_gemm):
    """Restore one unmerged inference view with private adapter tensors over the pristine base's storage."""
    verified = read_loop_adapter(spec.path)
    if verified != spec:
        raise ValueError(f"Resident adapter spec differs from the verified checkpoint at {spec.path}")
    spec = verified
    if (
        getattr(base, "_broadsheet_base_options", None) != (dtype, spec.text_only)
        or weights_read_from(base) != spec.base_name
        or (weights_read_at(base) or get_loop_fixture_identity(base)) != spec.revision
        or getattr(base, "peft_config", None)
        or get_inkling2_loop_design(base) is not None
    ):
        raise ValueError("Resident adapter requires its pristine pinned base, dtype and text_only mode")
    verify_inkling2_loop_expert_backend(base, use_grouped_gemm=use_grouped_gemm)
    # PEFT keeps the original router for disable_adapter(). Copy it along with every
    # buffer; seed the other weights before deepcopy so it never duplicates the expert banks.
    gates = [layer.mlp.gate for layer in decoder_layers(backbone_with_layers(base))]
    gate_params = {id(p) for gate in gates for p in gate.parameters()}
    aliases = {
        id(p): torch.nn.Parameter(p.detach(), requires_grad=False)
        for p in base.parameters()
        if id(p) not in gate_params
    }
    for gate in gates:
        weight = gate.weight
        if weight.device.type == "cpu" and weight.is_contiguous():
            # Single-token CPU GEMV can round differently when the copied weight has a different alignment.
            padding = _CPU_GEMV_ALIGNMENT // weight.element_size() - 1
            storage = weight.new_empty(weight.numel() + padding)
            offset = (weight.data_ptr() - storage.data_ptr()) % _CPU_GEMV_ALIGNMENT // weight.element_size()
            copied = storage.narrow(0, offset, weight.numel()).view_as(weight).copy_(weight.detach())
            aliases[id(weight)] = torch.nn.Parameter(copied, requires_grad=False)
    model = copy.deepcopy(base, aliases)
    if use_grouped_gemm:
        for layer in decoder_layers(backbone_with_layers(model)):
            if layer.mlp._fused_glu_mul.__self__ is not layer.mlp.act_fn:
                raise ValueError("The copied grouped expert activation is not bound to its own layer")
    # PEFT initializes adapter weights before restore. Loading (or rejecting) a view
    # must not advance the sampler of another policy sharing this process.
    device = next(base.parameters()).device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        return _load_adapter(model, spec, dtype=dtype, use_grouped_gemm=use_grouped_gemm, pristine=base)


def load_loop_adapter(adapter_dir, *, device, dtype, attn_implementation, use_grouped_gemm):
    """Load a standalone adapter, honoring a tokenizer saved with the checkpoint."""
    spec = read_loop_adapter(adapter_dir)
    base, tokenizer = load_pristine_base(
        spec.base_name,
        spec.revision,
        device=device,
        dtype=dtype,
        attn_implementation=attn_implementation,
        use_grouped_gemm=use_grouped_gemm,
        text_only=spec.text_only,
    )
    model = _load_adapter(base, spec, dtype=dtype, use_grouped_gemm=use_grouped_gemm)
    if (spec.path / TOKENIZER_CONFIG_FILE).is_file():
        tokenizer = AutoTokenizer.from_pretrained(spec.path, local_files_only=True, trust_remote_code=False)
        if tokenizer.pad_token_id is not None:
            sync_special_token_id(model, "pad_token_id", tokenizer.pad_token_id)
    tokenizer.padding_side = "left"
    return model, tokenizer
