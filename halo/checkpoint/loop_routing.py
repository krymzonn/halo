"""Inkling 2 loop adapter manifests, immutable base identity and payload verification."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import get_args

import torch
from huggingface_hub.utils import validate_repo_id
from safetensors import safe_open

from halo.checkpoint.adapters import find_adapter_weight_file, read_adapter_config, read_adapter_keys
from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import ADAPTER_CONFIG_FILE, ADAPTER_SAFETENSORS_FILE
from halo.checkpoint.weights_source import weights_read_at, weights_read_from
from halo.models.families.inkling2_loop_routing import (
    BLAP_MODES,
    IROU_DIM,
    LOOP_ADAPTER_PASSES,
    MESSAGE_READOUT_MODES,
    READOUT_RANK,
    Inkling2LoopDesign,
    LoopRouterMode,
    get_inkling2_loop_design,
)
from halo.models.introspection.config_access import text_config
from halo.models.moe.family_specs import INKLING2_ATTENTION_LINEARS, INKLING2_LOOP

LOOP_ROUTING_MANIFEST_FILE = "router_design.json"
_SCHEMA = 1
_BLAP_SCHEMA = 2
_BLAP_CONTROL_SCHEMA = 3
_REPEATED_MIDDLE_SCHEMA = 4
_SUBPASS_SCHEMA = 5
_IMPLEMENTATION_PREFIX = "halo-inkling2-loop-routing-v"
_BLAP_FIELDS = frozenset({"blap_layers", "blap_rank", "blap_late_layers", "blap_late_rank"})
_BLAP_CONTROL_FIELDS = frozenset({"irou", "irou_dim", "sink17", "sink_heads", "sink_groups"})
_SUBPASS_FIELDS = frozenset(
    {"per_block_middle_pass_alpha", "subpass_blap", "num_message_blocks", "irou_layers", "sink_layers"}
)
_RUN_ATTR = "_inkling_loop_checkpoint_run"
_HUB_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_RUN_DTYPES = frozenset({"float32", "bfloat16", "float16"})
_STRING_FIELDS = ("base_model", "model_type", "router_mode", "attn_implementation", "dtype")
_INT_FIELDS = ("core_start", "core_end", "num_passes", "hidden_size", "num_experts")
_BOOL_FIELDS = ("tied_pass_control", "untied_loop_attn_lora", "use_grouped_gemm")
_DIGEST_FIELDS = ("adapter_config_sha256", "adapter_weights_sha256")
_MANIFEST_FIELDS = frozenset(
    (
        "schema",
        "halo_implementation",
        "base_revision",
        "fixture_identity",
        "message_readout_layers",
        "readout_rank",
        "cache_offsets",
        "rms_norm_eps",
        *_STRING_FIELDS,
        *_INT_FIELDS,
        *_BOOL_FIELDS,
        *_DIGEST_FIELDS,
    )
)


def stamp_loop_routing_run(base_model, *, use_grouped_gemm: bool, dtype: torch.dtype) -> None:
    """Record the resolved expert path and run dtype of a loaded base."""
    setattr(base_model, _RUN_ATTR, (use_grouped_gemm, str(dtype).removeprefix("torch.")))


def get_loop_fixture_identity(base_model) -> str | None:
    """An explicitly stamped immutable local fixture identity, or None."""
    identity = getattr(base_model, "_inkling_loop_fixture_identity", None)
    if identity is not None and (not isinstance(identity, str) or not identity.strip()):
        raise ValueError("_inkling_loop_fixture_identity must be a nonempty string identifying the pristine base.")
    return identity


def has_loop_routing_manifest(adapter_dir: str) -> bool:
    """Whether the directory has a manifest entry, including an unreadable or broken one."""
    return os.path.lexists(os.path.join(adapter_dir, LOOP_ROUTING_MANIFEST_FILE))


def is_loop_control_key(key: str) -> bool:
    return "loop_router_control" in key.split(".")


def _loop_markers(config: Mapping, keys: Iterable[str]) -> tuple[bool, bool]:
    """Whether the config or payload names a loop control or a pass-indexed attention leaf."""
    targets = config.get("target_modules") or ()
    if isinstance(targets, str):
        targets = (targets.replace(r"\.", "."),)
    module_names = config.get("modules_to_save") or ()
    if isinstance(module_names, str):
        module_names = (module_names,)
    paths = tuple(keys)
    return (
        any(is_loop_control_key(key) for key in (*module_names, *paths)),
        any(
            f".self_attn.{projection}.by_pass." in f".{key}."
            for key in (*targets, *paths)
            for projection in INKLING2_ATTENTION_LINEARS
        ),
    )


def reject_loop_routing_merge(adapter_dir: str) -> None:
    """Refuse folding pass-specific weights, even if the manifest is missing or unreadable."""
    if not has_loop_routing_manifest(adapter_dir):
        config = read_adapter_config(adapter_dir, missing_ok=True) or {}
        if not any(_loop_markers(config, ())) and not any(_loop_markers({}, read_adapter_keys(adapter_dir))):
            return
    raise ValueError(
        f"The Inkling 2 loop adapter at {adapter_dir} changes per-pass routing or attention and cannot be merged. "
        "Load the unmerged adapter with competition/broadsheet/loop_adapter.py::load_loop_adapter."
    )


def _require_hub_identity(name: str, revision: str | None) -> None:
    if not isinstance(revision, str) or not _HUB_COMMIT.fullmatch(revision):
        raise ValueError(f"Base {name!r} has no verified loaded Hub commit. Load the base at its pinned revision.")
    validate_repo_id(name)


def _base_identity(base_model) -> tuple[str, str | None, str | None]:
    name, revision = weights_read_from(base_model), weights_read_at(base_model)
    fixture = get_loop_fixture_identity(base_model)
    if not name:
        raise ValueError("The adapter's live base has no loaded weight source. Load it from the pristine base.")
    if os.path.isdir(name):
        if revision is not None or fixture is None:
            raise ValueError(
                f"Local base {name!r} needs an explicit _inkling_loop_fixture_identity; a path is not a Hub revision."
            )
        return name, None, fixture
    if fixture is not None:
        raise ValueError(f"Fixture identity {fixture!r} belongs to a local base directory: {name!r} is not one.")
    _require_hub_identity(name, revision)
    return name, revision, None


def _legacy_control_layers(fields: Mapping) -> tuple[tuple[int, ...], tuple[int, ...]]:
    start, end = fields["core_start"], fields["core_end"]
    irou = tuple(range(max(start, end - 4), end)) if fields.get("irou") else ()
    sink = (end - 1,) if fields.get("sink17") else ()
    return irou, sink


def _uses_subpass_schema(fields: Mapping) -> bool:
    return (
        fields["per_block_middle_pass_alpha"]
        or fields["subpass_blap"]
        or (tuple(fields["irou_layers"]), tuple(fields["sink_layers"])) != _legacy_control_layers(fields)
    )


def _live_manifest_fields(base_model, design: Inkling2LoopDesign | None) -> dict:
    if design is None:
        raise ValueError("An Inkling 2 loop adapter manifest requires a resolved loop design.")
    run = getattr(base_model, _RUN_ATTR, None)
    if run is None:
        raise ValueError("Inkling 2 loop adapter requires stamp_loop_routing_run after loading the base.")
    name, revision, fixture = _base_identity(base_model)
    fields = asdict(design)
    repeated = design.middle_pass_repeats > 1
    subpass_schema = _uses_subpass_schema(fields)
    schema = _SCHEMA
    if design.router_mode in BLAP_MODES:
        schema = _BLAP_SCHEMA
        fields["blap_layers"] = list(design.blap_layers)
        fields["blap_late_layers"] = list(design.blap_late_layers)
    else:
        for key in _BLAP_FIELDS:
            del fields[key]
    if design.irou or design.sink17 or (repeated and design.router_mode in BLAP_MODES):
        schema = _BLAP_CONTROL_SCHEMA
    else:
        for key in _BLAP_CONTROL_FIELDS:
            del fields[key]
    if subpass_schema:
        schema = _SUBPASS_SCHEMA
        fields["irou_layers"] = list(design.irou_layers)
        fields["sink_layers"] = list(design.sink_layers)
    else:
        for key in _SUBPASS_FIELDS:
            del fields[key]
        if repeated:
            schema = _REPEATED_MIDDLE_SCHEMA
        else:
            del fields["middle_pass_repeats"]
    return {
        "schema": schema,
        "halo_implementation": f"{_IMPLEMENTATION_PREFIX}{schema}",
        **fields,
        "message_readout_layers": list(design.message_readout_layers),
        "cache_offsets": list(design.cache_offsets),
        "readout_rank": design.readout_rank,
        "base_model": name,
        "base_revision": revision,
        "fixture_identity": fixture,
        "use_grouped_gemm": run[0],
        "attn_implementation": text_config(base_model.config)._attn_implementation,
        "dtype": run[1],
    }


def _validate_subpass_fields(manifest: dict, where: Path) -> None:
    start, end = manifest["core_start"], manifest["core_end"]
    for field in ("per_block_middle_pass_alpha", "subpass_blap"):
        if type(manifest[field]) is not bool or (manifest[field] and manifest["middle_pass_repeats"] == 1):
            raise ValueError(f"Invalid {field} in {where}: must be boolean and requires repeated middle passes.")
    if manifest["subpass_blap"] and manifest["router_mode"] not in BLAP_MODES:
        raise ValueError(f"Invalid subpass_blap in {where}: requires a BLAP router.")
    blocks = manifest["num_message_blocks"]
    if (
        type(blocks) is not int
        or (manifest["per_block_middle_pass_alpha"] and not 1 <= blocks <= end - start)
        or (not manifest["per_block_middle_pass_alpha"] and blocks != 0)
    ):
        raise ValueError(f"Invalid num_message_blocks in {where} for the saved per_block_middle_pass_alpha.")
    for field, flag in (("irou_layers", "irou"), ("sink_layers", "sink17")):
        layers = manifest[field]
        if (
            not isinstance(layers, list)
            or any(type(index) is not int or not start <= index < end for index in layers)
            or layers != sorted(set(layers))
            or bool(layers) != manifest.get(flag, False)
        ):
            raise ValueError(f"Invalid {field} in {where}: expected sorted, distinct core indices matching {flag}.")
    if not _uses_subpass_schema(manifest):
        raise ValueError(f"Invalid schema {_SUBPASS_SCHEMA} in {where}: the saved design requires a legacy schema.")


def _validate_manifest_fields(manifest: dict, where: Path) -> None:
    schema = manifest.get("schema") if isinstance(manifest, dict) else None
    if type(schema) is not int or not _SCHEMA <= schema <= _SUBPASS_SCHEMA:
        raise ValueError(f"{where} does not describe a supported Inkling 2 loop adapter schema/implementation.")
    records_repeats = schema >= _REPEATED_MIDDLE_SCHEMA
    blap = manifest.get("router_mode") in BLAP_MODES if records_repeats else schema != _SCHEMA
    expected_fields = _MANIFEST_FIELDS | _BLAP_FIELDS if blap else _MANIFEST_FIELDS
    blap_controls = schema == _BLAP_CONTROL_SCHEMA or (records_repeats and blap)
    if blap_controls:
        expected_fields |= _BLAP_CONTROL_FIELDS
    if records_repeats:
        expected_fields |= {"middle_pass_repeats"}
    if schema == _SUBPASS_SCHEMA:
        expected_fields |= _SUBPASS_FIELDS
    if manifest.keys() != expected_fields or manifest["halo_implementation"] != f"{_IMPLEMENTATION_PREFIX}{schema}":
        raise ValueError(f"{where} does not describe a supported Inkling 2 loop adapter schema/implementation.")
    for fields, kind in ((_STRING_FIELDS, str), (_INT_FIELDS, int), (_BOOL_FIELDS, bool), (_DIGEST_FIELDS, str)):
        for field in fields:
            value = manifest[field]
            if type(value) is not kind or (kind is str and not value.strip()):
                raise ValueError(f"Invalid {field} in {where}: {value!r}.")
    for field in _DIGEST_FIELDS:
        if not _SHA256.fullmatch(manifest[field]):
            raise ValueError(f"Invalid {field} in {where}: expected a lowercase SHA-256.")
    if manifest["model_type"] not in INKLING2_LOOP.model_types or manifest["dtype"] not in _RUN_DTYPES:
        raise ValueError(f"Unsupported model_type or run dtype in {where}.")

    revision, fixture = manifest["base_revision"], manifest["fixture_identity"]
    if fixture is None:
        _require_hub_identity(manifest["base_model"], revision)
    elif revision is not None or not isinstance(fixture, str) or not fixture.strip():
        raise ValueError(f"{where} must record either a Hub commit or a nonempty local fixture identity.")

    repeats = manifest.get("middle_pass_repeats", 1)
    if type(repeats) is not int or repeats < 1 or (schema == _REPEATED_MIDDLE_SCHEMA and repeats == 1):
        raise ValueError(f"Invalid middle_pass_repeats in {where} for schema {schema}.")
    repeated = repeats > 1
    mode, tied, untied = (manifest[key] for key in ("router_mode", "tied_pass_control", "untied_loop_attn_lora"))
    if (
        mode not in get_args(LoopRouterMode)
        or (mode == "off" and (tied or not (untied or repeated)))
        or blap != (mode in BLAP_MODES)
    ):
        raise ValueError(f"Invalid installed router/attention design in {where}.")
    start, end, passes, hidden, experts = (manifest[key] for key in _INT_FIELDS)
    offsets = manifest["cache_offsets"]
    eps = manifest["rms_norm_eps"]
    if (
        not (0 <= start < end and passes == repeats + 2 and hidden > 0 and experts > 0)
        or not isinstance(offsets, list)
        or any(type(offset) is not int for offset in offsets)
        or len(offsets) != passes
        or offsets[0] != 0
        or offsets[1] < end - start
        or any(offset != offsets[1] + i * (end - start) for i, offset in enumerate(offsets[2:], 1))
        or type(eps) not in (float, int)
        or not 0 < eps < math.inf
    ):
        raise ValueError(f"Invalid loop geometry in {where}.")
    layers, rank = manifest["message_readout_layers"], manifest["readout_rank"]
    if (
        not isinstance(layers, list)
        or any(type(layer) is not int or not start <= layer < end for layer in layers)
        or layers != sorted(set(layers))
        or (mode in MESSAGE_READOUT_MODES and (not layers or type(rank) is not int or rank != READOUT_RANK))
        or (mode not in MESSAGE_READOUT_MODES and (layers or rank is not None))
    ):
        raise ValueError(f"Invalid physical message readout layers or rank in {where}.")

    if blap:
        core = manifest["blap_layers"]
        late = manifest["blap_late_layers"]
        if (
            not isinstance(core, list)
            or len(core) != end - start
            or any(type(layer) is not int or layer != index for index, layer in enumerate(core, start))
        ):
            raise ValueError(f"Invalid blap_layers in {where}: expected the complete physical core.")
        if (
            not isinstance(late, list)
            or not late
            or any(type(layer) is not int or not start <= layer < end for layer in late)
            or late != sorted(set(late))
        ):
            raise ValueError(f"Invalid blap_late_layers in {where}: expected distinct sorted core indices.")
        for field in ("blap_rank", "blap_late_rank"):
            if type(manifest[field]) is not int or manifest[field] <= 0:
                raise ValueError(f"Invalid {field} in {where}: expected a positive integer.")

    if blap_controls:
        irou, sink17 = manifest["irou"], manifest["sink17"]
        if type(irou) is not bool or type(sink17) is not bool or not (irou or sink17 or repeated):
            raise ValueError(f"Invalid irou or sink17 flags for schema {schema} in {where}.")
        dim = manifest["irou_dim"]
        if type(dim) is not int or dim <= 0 or (not irou and dim != IROU_DIM):
            raise ValueError(f"Invalid irou_dim in {where}: expected a positive integer or its default with irou off.")
        for field in ("sink_heads", "sink_groups"):
            value = manifest[field]
            if type(value) is not int or (value <= 0 if sink17 else value != 0):
                raise ValueError(f"Invalid {field} in {where}: expected a positive count with sink17, zero otherwise.")
        if sink17 and manifest["sink_heads"] % manifest["sink_groups"]:
            raise ValueError(f"Invalid sink_groups in {where}: sink_heads must be divisible by sink_groups.")
    if schema == _SUBPASS_SCHEMA:
        _validate_subpass_fields(manifest, where)


def _adapter_digest(path: str | Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _safetensors_path(adapter_dir: str) -> str:
    path = find_adapter_weight_file(adapter_dir)
    if path is None or os.path.basename(path) != ADAPTER_SAFETENSORS_FILE:
        raise ValueError(f"Inkling 2 loop adapter at {adapter_dir} requires {ADAPTER_SAFETENSORS_FILE}.")
    return path


def _verify_control_payload(manifest: dict, keys: tuple[str, ...], path: str) -> None:
    """Verify the physical layers, ranks and precision against the saved tensor headers before building controls."""
    hidden, experts = manifest["hidden_size"], manifest["num_experts"]
    rows = 1 if manifest["tied_pass_control"] else LOOP_ADAPTER_PASSES
    extra_visits = manifest.get("middle_pass_repeats", 1) - 1
    if manifest["schema"] == _SUBPASS_SCHEMA:
        irou_layers, sink_layers = manifest["irou_layers"], manifest["sink_layers"]
    else:
        irou_layers, sink_layers = _legacy_control_layers(manifest)
    expected = {}
    for key in keys:
        gate = re.search(r"\.layers\.(\d+)\.mlp\.gate\.weight$", key)
        if gate is None:
            continue
        index = int(gate[1])
        if not manifest["core_start"] <= index < manifest["core_end"]:
            continue
        prefix = key.removesuffix("mlp.gate.weight") + "loop_router_control."
        if index == manifest["core_end"] - 1 and extra_visits:
            alpha_shape = (extra_visits,)
            if manifest.get("per_block_middle_pass_alpha"):
                alpha_shape += (manifest["num_message_blocks"],)
            expected[prefix + "middle_pass_alpha"] = alpha_shape
        if manifest["router_mode"] == "off":
            continue
        if manifest["router_mode"] in BLAP_MODES:
            rank = manifest["blap_late_rank"] if index in manifest["blap_late_layers"] else manifest["blap_rank"]
            expected[prefix + "slope_down.weight"] = (rank, hidden)
            expected[prefix + "slope_up"] = (rows, experts, rank)
            if manifest.get("subpass_blap"):
                expected[prefix + "subpass_slope_up"] = (extra_visits, rank, experts)
        else:
            expected[prefix + "pass_bias"] = (rows, experts)
        if index in manifest["message_readout_layers"]:
            expected[prefix + "message_down.weight"] = (manifest["readout_rank"], hidden)
            expected[prefix + "message_up.weight"] = (experts, manifest["readout_rank"])
        if index in irou_layers:
            expected[prefix + "irou.expert_descriptors"] = (experts, manifest["irou_dim"])
            expected[prefix + "irou.refine.weight"] = (experts, manifest["irou_dim"])
        if index in sink_layers:
            expected[prefix + "sink_offset"] = (LOOP_ADAPTER_PASSES, manifest["sink_heads"])
            expected[prefix + "sink_to_router.weight"] = (experts, manifest["sink_groups"])
    actual = {key for key in keys if is_loop_control_key(key)}
    if actual != expected.keys():
        raise ValueError(
            f"{path} disagrees with the saved router_mode, message_readout_layers, irou, sink17 or middle_pass_repeats: "
            f"missing {sorted(expected.keys() - actual)}, unexpected {sorted(actual - expected.keys())}."
        )
    with safe_open(path, framework="pt") as handle:
        for key, shape in expected.items():
            header = handle.get_slice(key)
            if tuple(header.get_shape()) != shape or header.get_dtype() != "F32":
                raise ValueError(
                    f"{key} in {path} has shape {header.get_shape()} and dtype {header.get_dtype()}; "
                    f"the saved router design requires shape {shape} and dtype F32."
                )


def _verify_manifest_config(
    manifest: dict, config: Mapping, keys: Iterable[str], where: Path, weight_path: str
) -> None:
    """Check the PEFT identity and the saved gate and control layout."""
    if (
        config.get("peft_type") != "LORA"
        or config.get("base_model_name_or_path") != manifest["base_model"]
        or config.get("revision") != (manifest["base_revision"] or manifest["fixture_identity"])
    ):
        raise ValueError(f"{where} disagrees with the PEFT config's type, base_model_name_or_path or revision.")
    repeated = manifest.get("middle_pass_repeats", 1) > 1
    if repeated and config.get("lora_dropout", 0) != 0:
        raise ValueError(f"{where} requires lora_dropout: 0 for repeated middle passes.")
    keys = tuple(keys)
    markers = (
        manifest["router_mode"] != "off" or repeated,
        manifest["untied_loop_attn_lora"],
    )
    config_control, config_attention = _loop_markers(config, ())
    targets = config.get("target_modules")
    if isinstance(targets, list):
        # PEFT minimizes a list of module paths to suffixes (e.g. "by_pass.0").
        # Resolve those against the actual attention leaves, not arbitrary by_pass modules.
        leaves = {key.rsplit(".lora_", 1)[0] for key in keys if ".lora_" in key and _loop_markers({}, (key,))[1]}
        if leaves:
            config_attention = all(any(f".{leaf}".endswith(f".{target}") for target in targets) for leaf in leaves)
    if (config_control, config_attention) != markers or _loop_markers({}, keys) != markers:
        raise ValueError(f"{where} disagrees with the saved loop control/pass-indexed attention keys or PEFT config.")
    depth = manifest["core_start"] + manifest["cache_offsets"][1]
    gates = {
        (int(match[1]), match[2])
        for key in keys
        if (match := re.search(r"\.layers\.(\d+)\.mlp\.gate\.(weight|e_score_correction_bias)$", key))
    }
    if (
        "mlp.gate" not in (config.get("modules_to_save") or ())
        or len(gates) != 2 * depth
        or any(index >= depth for index, _ in gates)
    ):
        raise ValueError(f"{where} requires the saved mlp.gate weight and correction bias at every decoder layer.")
    _verify_control_payload(manifest, keys, weight_path)


def write_loop_routing_manifest(adapter_dir: str, base_model) -> None:
    """Publish the live installed design and hashes of the closed PEFT files."""
    where = Path(adapter_dir) / LOOP_ROUTING_MANIFEST_FILE
    path = _safetensors_path(adapter_dir)
    manifest = {
        **_live_manifest_fields(base_model, get_inkling2_loop_design(base_model)),
        "adapter_config_sha256": _adapter_digest(where.with_name(ADAPTER_CONFIG_FILE)),
        "adapter_weights_sha256": _adapter_digest(path),
    }
    _validate_manifest_fields(manifest, where)
    _verify_manifest_config(manifest, read_adapter_config(adapter_dir), read_adapter_keys(adapter_dir), where, path)
    with staged_file(where.parent, where.name) as staged, staged.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def read_loop_routing_manifest(
    adapter_dir: str, *, adapter_keys: Iterable[str] | None = None, weight_path: str | None = None
) -> dict | None:
    """Read a supported manifest and verify both PEFT files; None only for an adapter without loop markers."""
    where = Path(adapter_dir) / LOOP_ROUTING_MANIFEST_FILE
    config = read_adapter_config(adapter_dir, missing_ok=True) or {}
    if adapter_keys is None:
        adapter_keys = read_adapter_keys(adapter_dir)
    if not has_loop_routing_manifest(adapter_dir):
        if any(_loop_markers(config, adapter_keys)):
            raise ValueError(f"{where} is missing for an Inkling 2 loop adapter. Use the complete adapter directory.")
        return None
    with where.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    _validate_manifest_fields(manifest, where)
    path = _safetensors_path(adapter_dir)
    if weight_path is not None and path != weight_path:
        raise ValueError(f"{where} describes a different file than the adapter payload read from {weight_path}.")
    for field, filename in zip(_DIGEST_FIELDS, (where.with_name(ADAPTER_CONFIG_FILE), path), strict=True):
        if manifest[field] != _adapter_digest(filename):
            raise ValueError(f"{where} has a SHA-256 mismatch for {filename}. Use the complete adapter directory.")
    _verify_manifest_config(manifest, config, adapter_keys, where, path)
    return manifest


def verify_loop_adapter_design(
    adapter_dir: str, base_model, manifest: dict, design: Inkling2LoopDesign | None
) -> None:
    """Compare a resolved or installed design and its stamped base against a verified manifest."""
    differing = [
        f"{field}: saved {manifest.get(field)!r}, live {value!r}"
        for field, value in _live_manifest_fields(base_model, design).items()
        if not (field == "base_model" and manifest["fixture_identity"] is not None) and manifest.get(field) != value
    ]
    if differing:
        raise ValueError(f"Loop routing design mismatch at {adapter_dir} ({'; '.join(differing)}).")


def verify_loop_adapter_base(adapter_dir: str, base_model, manifest: dict | None, *, require_base: bool) -> None:
    """Verify the live loop design and base, and the PEFT base of a strict initializer without a manifest."""
    design = get_inkling2_loop_design(base_model)
    if (manifest is None) != (design is None):
        raise ValueError(
            f"Loop routing design mismatch at {adapter_dir}: the checkpoint and live base must both have the "
            f"same installed design, including its {LOOP_ROUTING_MANIFEST_FILE}, or both have it off."
        )
    if manifest is not None:
        verify_loop_adapter_design(adapter_dir, base_model, manifest, design)
    elif require_base:
        config = read_adapter_config(adapter_dir)
        name, revision, fixture = _base_identity(base_model)
        saved_name = config.get("base_model_name_or_path")
        if config.get("peft_type") != "LORA" or saved_name != name or config.get("revision") != (revision or fixture):
            raise ValueError(
                f"Adapter base mismatch at {adapter_dir}: saved {saved_name!r} at {config.get('revision')!r}, "
                f"live base {name!r} at {(revision or fixture)!r}. Use the same pinned base and revision."
            )
