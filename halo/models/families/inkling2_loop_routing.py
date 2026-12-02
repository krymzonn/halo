"""Pass-local router controls and attention projection selection for Inkling-2-Mini."""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal, get_args

import torch
from torch import nn
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopFullLoopDecoderLayer,
    Inkling2LoopSlidingLoopDecoderLayer,
)

from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.family_specs import INKLING2_ATTENTION_LINEARS, INKLING2_LOOP

LoopRouterMode = Literal["off", "pass_bias", "message_readout"]
READOUT_RANK = 8


@dataclass(frozen=True)
class Inkling2LoopDesign:
    model_type: str
    router_mode: LoopRouterMode
    tied_pass_control: bool
    message_readout_layers: tuple[int, ...]
    untied_loop_attn_lora: bool
    core_start: int
    core_end: int
    num_passes: int
    cache_offsets: tuple[int, ...]
    hidden_size: int
    num_experts: int
    rms_norm_eps: float

    @property
    def readout_rank(self) -> int | None:
        return READOUT_RANK if self.router_mode == "message_readout" else None


def get_inkling2_loop_design(model: nn.Module) -> Inkling2LoopDesign | None:
    return getattr(base_transformers_model(model), "_inkling_loop_design", None)


def validate_message_readout_layers(layers: Sequence[int]) -> tuple[int, ...]:
    """Require distinct nonnegative physical indices and return them in canonical order."""
    if (
        not isinstance(layers, Sequence)
        or not layers
        or any(type(index) is not int or index < 0 for index in layers)
        or len(set(layers)) != len(layers)
    ):
        raise ValueError("message_readout_layers must be a nonempty sequence of distinct nonnegative integers")
    return tuple(sorted(layers))


def resolve_inkling2_loop_design(
    model: nn.Module,
    *,
    router_mode: LoopRouterMode = "off",
    tied_pass_control: bool = False,
    message_readout_layers: Sequence[int] | None = None,
    untied_loop_attn_lora: bool = False,
) -> Inkling2LoopDesign | None:
    """Resolve the experiment against the loaded text stack; return None for the off design."""
    if router_mode not in get_args(LoopRouterMode):
        raise ValueError(f"Unknown inkling2_loop_router: {router_mode!r}")
    if type(tied_pass_control) is not bool or type(untied_loop_attn_lora) is not bool:
        raise ValueError("tied_pass_control and untied_loop_attn_lora must be booleans")
    if router_mode != "message_readout" and message_readout_layers is not None:
        raise ValueError("message_readout_layers requires inkling2_loop_router='message_readout'")
    if router_mode == "off":
        if tied_pass_control:
            raise ValueError("tied_pass_control requires an enabled Inkling-2-Mini loop router")
        if not untied_loop_attn_lora:
            return None

    config = model.config
    text = text_config(config)
    if config.model_type not in INKLING2_LOOP.model_types or text.model_type not in INKLING2_LOOP.model_types:
        raise ValueError("Loop routing and pass-untied attention LoRA require Inkling-2-Mini")
    backbone = backbone_with_layers(model)
    layers = decoder_layers(backbone)
    depth = text.num_hidden_layers
    start, end, passes = text.loop_layer_index_start, text.loop_layer_index_end, text.loop_num_passes
    if layers is None or len(layers) != depth or not 0 <= start < end <= depth or passes != 3:
        raise ValueError("Inkling-2-Mini loop experiments require a valid core and exactly three passes")
    eps = text.rms_norm_eps
    if not 0 < eps < math.inf:
        raise ValueError("Inkling-2-Mini loop experiments require a positive finite rms_norm_eps")

    readout_layers: tuple[int, ...] = ()
    if router_mode == "message_readout":
        readout_layers = (
            tuple(range(max(start, end - 4), end))
            if message_readout_layers is None
            else validate_message_readout_layers(message_readout_layers)
        )
        if any(not start <= index < end for index in readout_layers):
            raise ValueError(f"message_readout_layers must name distinct physical layer indices in [{start}, {end})")

    return Inkling2LoopDesign(
        model_type=config.model_type,
        router_mode=router_mode,
        tied_pass_control=tied_pass_control,
        message_readout_layers=readout_layers,
        untied_loop_attn_lora=untied_loop_attn_lora,
        core_start=start,
        core_end=end,
        num_passes=passes,
        cache_offsets=(0, *(depth - start + (p - 1) * (end - start) for p in range(1, passes))),
        hidden_size=text.hidden_size,
        num_experts=text.n_routed_experts,
        rms_norm_eps=eps,
    )


def resolve_loop_pass(offsets: tuple[int, ...], cache_offset: int, messages: torch.Tensor | None) -> int:
    """Identify the decoder pass from its cache offset, including on uncached calls."""
    if type(cache_offset) is not int or cache_offset not in offsets:
        raise ValueError(f"Inkling loop cache_offset must be one of {offsets}, got {cache_offset!r}")
    p = offsets.index(cache_offset)
    if (p == 0 and messages is not None) or (p > 0 and not isinstance(messages, torch.Tensor)):
        raise ValueError(
            f"Inkling loop pass {p} requires {'no previous-pass messages' if p == 0 else 'a message tensor'}"
        )
    return p


class _AddLoopDelta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, delta):
        ctx.delta_shape = delta.shape
        # Preserve signed zero in the baseline while keeping the derivative of addition.
        return torch.where(delta == 0, logits, logits + delta)

    @staticmethod
    def backward(ctx, grad):
        return grad, grad.sum_to_size(ctx.delta_shape)


def add_loop_delta(logits: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Add an fp32 broadcastable delta, preserving the baseline bits where the delta is zero."""
    if logits.dtype != torch.float32 or delta.dtype != torch.float32 or logits.device != delta.device:
        raise ValueError("Inkling loop router logits and controls must be fp32 on the same device")
    return _AddLoopDelta.apply(logits, delta)


class LoopRouterControl(nn.Module):
    def __init__(self, design: Inkling2LoopDesign, *, device: torch.device, read_message: bool):
        super().__init__()
        rows = 1 if design.tied_pass_control else design.num_passes
        self.pass_bias = nn.Parameter(torch.zeros(rows, design.num_experts, device=device, dtype=torch.float32))
        self.tied = design.tied_pass_control
        self.hidden_size = design.hidden_size
        self.eps = design.rms_norm_eps
        self.message_down = self.message_up = None
        if read_message:
            self.message_down = nn.Linear(
                design.hidden_size, READOUT_RANK, bias=False, device=device, dtype=torch.float32
            )
            self.message_up = nn.Linear(
                READOUT_RANK, design.num_experts, bias=False, device=device, dtype=torch.float32
            )
            nn.init.kaiming_uniform_(self.message_down.weight, a=math.sqrt(5))
            nn.init.zeros_(self.message_up.weight)

    def forward(self, logits: torch.Tensor, p: int, mlp_message: torch.Tensor | None) -> torch.Tensor:
        delta = self.pass_bias[0 if self.tied else p]
        if logits.ndim != 2 or logits.shape[-1] != delta.shape[-1]:
            raise ValueError("Inkling loop router logits must have shape [tokens, experts]")
        if logits.dtype != torch.float32 or delta.dtype != torch.float32 or logits.device != delta.device:
            raise ValueError("Inkling loop router conditioning requires fp32 base logits and control on one device")
        if p > 0 and self.message_down is not None:
            if mlp_message is None:
                raise ValueError("Inkling loop message readout requires the previous pass's MLP message")
            with torch.autocast(logits.device.type, enabled=False):
                message = mlp_message.reshape(-1, self.hidden_size).float()
                if message.shape[0] != logits.shape[0]:
                    raise ValueError("Inkling loop MLP message and router logits have different token counts")
                message = message * torch.rsqrt(message.square().mean(-1, keepdim=True) + self.eps)
                delta = delta + self.message_up(self.message_down(message))
        return add_loop_delta(logits, delta)


@dataclass(frozen=True)
class LoopFrame:
    owner_key: int
    p: int
    mlp_message: torch.Tensor | None
    control: nn.Module | None


_active_loop_frame: ContextVar[LoopFrame | None] = ContextVar("inkling2_loop_frame", default=None)


@contextmanager
def loop_frame(owner_key: int, p: int, mlp_message: torch.Tensor | None, control: nn.Module | None):
    """Bind the pass and its message to one decoder invocation, including recompute."""
    token = _active_loop_frame.set(LoopFrame(owner_key, p, mlp_message, control))
    try:
        yield
    finally:
        _active_loop_frame.reset(token)


def _require_frame(owner_key: int) -> LoopFrame:
    frame = _active_loop_frame.get()
    if frame is None or frame.owner_key != owner_key:
        raise RuntimeError("Inkling loop router or attention called outside its owning decoder invocation")
    return frame


def condition_loop_logits(gate: nn.Module, logits: torch.Tensor) -> torch.Tensor:
    """Apply the active decoder's control only to a gate tagged for that decoder."""
    owner_key = getattr(gate, "_inkling_loop_owner", None)
    if owner_key is None:
        return logits
    frame = _require_frame(owner_key)
    return logits if frame.control is None else frame.control(logits, frame.p, frame.mlp_message)


class LoopPassLinear(nn.Module):
    """Three PEFT-addressable linears over one base weight; only the current pass's leaf runs."""

    def __init__(self, original: nn.Linear, owner_key: int):
        super().__init__()
        self._inkling_loop_owner = owner_key
        self.by_pass = nn.ModuleList([original])
        for _ in range(2):
            alias = nn.Linear(
                original.in_features, original.out_features, bias=False, device="meta", dtype=original.weight.dtype
            )
            alias.weight = original.weight
            self.by_pass.append(alias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.by_pass[_require_frame(self._inkling_loop_owner).p](x)


def verify_loop_attention_aliases(model: nn.Module) -> None:
    """Verify that dtype/device placement and PEFT wrapping preserved base parameter identity."""
    for name, module in model.named_modules():
        if not isinstance(module, LoopPassLinear):
            continue
        leaves = [leaf.get_base_layer() if hasattr(leaf, "get_base_layer") else leaf for leaf in module.by_pass]
        if (
            len(leaves) != 3
            or len({id(leaf) for leaf in leaves}) != 3
            or any(type(leaf) is not nn.Linear or leaf.weight is not leaves[0].weight for leaf in leaves)
            or leaves[0].weight.requires_grad
            or leaves[0].weight.is_meta
        ):
            raise RuntimeError(f"{name} must retain three distinct pass linears over one frozen, materialized weight")


def apply_inkling2_loop_routing(model: nn.Module, design: Inkling2LoopDesign | None) -> None:
    """Attach the resolved design to core layers after the base has been loaded and placed."""
    installed = get_inkling2_loop_design(model)
    if installed == design:
        return
    if installed is not None:
        raise ValueError("Inkling-2-Mini loop routing is already installed with a different design")
    resolved = resolve_inkling2_loop_design(
        model,
        router_mode=design.router_mode,
        tied_pass_control=design.tied_pass_control,
        message_readout_layers=design.message_readout_layers or None,
        untied_loop_attn_lora=design.untied_loop_attn_lora,
    )
    if design != resolved:
        raise ValueError("Inkling-2-Mini loop design does not match the loaded model")

    layers = decoder_layers(backbone_with_layers(model))
    core = []
    devices = set()
    for index, layer in enumerate(layers):
        in_core = design.core_start <= index < design.core_end
        if in_core and not isinstance(layer, (Inkling2LoopFullLoopDecoderLayer, Inkling2LoopSlidingLoopDecoderLayer)):
            raise ValueError(f"Inkling-2-Mini physical layer {index} is not a loop decoder layer")
        gate = layer.mlp.gate
        if gate.weight.shape != (design.num_experts, design.hidden_size) or any(
            tensor.is_meta for tensor in (*gate.parameters(), *gate.buffers())
        ):
            raise ValueError(f"Inkling-2-Mini physical layer {index} has an invalid or unmaterialized router")
        projections = []
        if design.untied_loop_attn_lora:
            for path in INKLING2_ATTENTION_LINEARS:
                projection = layer.self_attn.get_submodule(path.removesuffix(".linear"))
                linear = projection.linear
                if type(linear) is not nn.Linear or linear.bias is not None or linear.weight.is_meta:
                    raise ValueError(f"Inkling-2-Mini layer {index} {path} needs a materialized, unbiased nn.Linear")
                projections.append((projection, linear))
                devices.add(linear.weight.device)
        if in_core:
            core.append((index, layer, gate, projections))
        devices.add(gate.weight.device)
    if len(devices) != 1 or next(iter(devices)).type not in ("cpu", "cuda"):
        raise ValueError("Inkling-2-Mini loop experiments require one CPU or CUDA device")

    cuda_devices = [device for device in devices if device.type == "cuda"]
    with torch.random.fork_rng(devices=cuda_devices):
        for index, layer, gate, projections in core:
            owner = id(layer)
            layer._inkling_loop_owner = gate._inkling_loop_owner = owner
            layer._inkling_loop_offsets = design.cache_offsets
            if design.router_mode != "off":
                layer.loop_router_control = LoopRouterControl(
                    design, device=gate.weight.device, read_message=index in design.message_readout_layers
                )
            for projection, linear in projections:
                linear.requires_grad_(False)
                projection.linear = LoopPassLinear(linear, owner)
    model._inkling_loop_design = design
    if design.untied_loop_attn_lora:
        verify_loop_attention_aliases(model)
