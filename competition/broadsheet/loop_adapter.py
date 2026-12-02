"""Rebuild and load an unmerged Broadsheet Inkling-2-Mini adapter for generation."""

from __future__ import annotations

import hashlib
import re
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
from halo.checkpoint.loop_routing import read_loop_routing_manifest, stamp_loop_routing_run
from halo.checkpoint.parallel.adapters import restore_adapters
from halo.checkpoint.reading import resolve_checkpoint_weights
from halo.checkpoint.weights_source import LOADED_WEIGHTS_FROM_ATTR, LOADED_WEIGHTS_REVISION_ATTR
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
from halo.models.families.inkling2_loop_routing import apply_inkling2_loop_routing, resolve_inkling2_loop_design
from halo.models.introspection.config_access import narrow_to_text_config
from halo.models.moe.family_specs import INKLING2_LOOP
from halo.runtime.ranks import get_local_rank, launcher_global_world_size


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


def load_loop_adapter(adapter_dir, *, device, dtype, attn_implementation, use_grouped_gemm):
    """Load the pinned base, rebuild the adapter topology and restore its weights for ``generate()``."""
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

    device = torch.device(device)
    if launcher_global_world_size() != 1 or device.type not in ("cpu", "cuda"):
        raise ValueError("Inkling-2-Mini adapter inference requires one CPU or CUDA process")
    local_base = Path(base_name).is_dir()
    revision = config.get("revision")
    fixture_identity = None
    if local_base:
        if device.type != "cpu" or revision != local_loop_base_identity(base_name):
            raise ValueError("A local base requires CPU and a matching pristine fixture digest in the adapter config")
        fixture_identity, revision = revision, None
    elif not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("The adapter config must pin the base to a full Hub commit")

    text_only = manifest is not None and manifest["model_type"] == "inkling2_loop_text"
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

    if manifest is not None:
        design = resolve_inkling2_loop_design(
            model,
            router_mode=manifest["router_mode"],
            tied_pass_control=manifest["tied_pass_control"],
            message_readout_layers=manifest["message_readout_layers"] or None,
            untied_loop_attn_lora=manifest["untied_loop_attn_lora"],
        )
        apply_inkling2_loop_routing(model, design)
        stamp_loop_routing_run(model, use_grouped_gemm=use_grouped_gemm, dtype=dtype)

    model = get_peft_model(model, LoraConfig.from_pretrained(adapter_dir), autocast_adapter_dtype=False)
    verify_inkling2_loop_peft_wrap(model)
    if restore_adapters(adapter_dir, model, is_cp_mode=False, weights_only=True, align_saved_precision=True) is None:
        raise ValueError(f"No PEFT weights restored from {adapter_dir}")
    if manifest is not None:
        # PEFT calls this instance guard before either merge_adapter or merge_and_unload touches a weight.
        model.base_model._check_merge_allowed = _reject_live_loop_merge
    if (path / TOKENIZER_CONFIG_FILE).is_file():
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        if tokenizer.pad_token_id is not None:
            sync_special_token_id(model, "pad_token_id", tokenizer.pad_token_id)
    tokenizer.padding_side = "left"
    return model.eval(), tokenizer
