"""Pass-local router controls and attention projection selection for Inkling-2-Mini."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopFullLoopDecoderLayer,
    Inkling2LoopSlidingLoopDecoderLayer,
)

from halo.config_validation import require_int
from halo.models.families.inkling2_loop_frame import LoopFrame as LoopFrame
from halo.models.families.inkling2_loop_frame import loop_frame as loop_frame
from halo.models.families.inkling2_loop_frame import require_loop_frame
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.family_specs import INKLING2_ATTENTION_LINEARS, INKLING2_LOOP

LoopRouterMode = Literal["off", "pass_bias", "message_readout", "blap", "blap_message_readout"]
LoopRouterOption = Literal[LoopRouterMode, "blap_irou", "blap_sink17", "blap_irou_sink17"]
BLAP_MODES = ("blap", "blap_message_readout")
MESSAGE_READOUT_MODES = ("message_readout", "blap_message_readout")
READOUT_RANK = 8
IROU_DIM = 64
# P0, P1 and P2 each own a bank. Every middle visit reuses P1.
LOOP_ADAPTER_PASSES = 3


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
    blap_layers: tuple[int, ...] = ()
    blap_rank: int | None = None
    blap_late_layers: tuple[int, ...] = ()
    blap_late_rank: int | None = None
    irou: bool = False
    irou_dim: int = IROU_DIM
    sink17: bool = False
    sink_heads: int = 0
    sink_groups: int = 0
    middle_pass_repeats: int = 1
    per_block_middle_pass_alpha: bool = False
    subpass_blap: bool = False
    num_message_blocks: int = 0
    irou_layers: tuple[int, ...] = ()
    sink_layers: tuple[int, ...] = ()

    @property
    def readout_rank(self) -> int | None:
        return READOUT_RANK if self.router_mode in MESSAGE_READOUT_MODES else None


def get_inkling2_loop_design(model: nn.Module) -> Inkling2LoopDesign | None:
    return getattr(base_transformers_model(model), "_inkling_loop_design", None)


def _validate_layer_indices(field: str, layers: Sequence[int]) -> tuple[int, ...]:
    if (
        not isinstance(layers, Sequence)
        or not layers
        or any(type(index) is not int or index < 0 for index in layers)
        or len(set(layers)) != len(layers)
    ):
        raise ValueError(f"{field} must be a nonempty sequence of distinct nonnegative integers")
    return tuple(sorted(layers))


def validate_message_readout_layers(layers: Sequence[int]) -> tuple[int, ...]:
    """Require distinct nonnegative physical indices and return them in ascending order."""
    return _validate_layer_indices("message_readout_layers", layers)


def _router_preset(option: LoopRouterOption) -> tuple[LoopRouterMode, bool, bool]:
    """Expand a training recipe's router choice into the canonical checkpoint mode and flags."""
    if option == "blap_irou":
        return "blap", True, False
    if option == "blap_sink17":
        return "blap", False, True
    if option == "blap_irou_sink17":
        return "blap", True, True
    return option, False, False


def validate_loop_router_options(
    router_mode: LoopRouterOption,
    *,
    message_readout_layers: Sequence[int] | None,
    blap_rank: int | None,
    blap_late_rank: int | None,
    blap_late_layers: Sequence[int] | None,
    middle_pass_repeats: int = 1,
) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    """Validate mode-specific options and return supplied layer indices in ascending order."""
    require_int("Inkling-2-Mini", ge=1, middle_pass_repeats=middle_pass_repeats)
    router_mode, _, _ = _router_preset(router_mode)
    if message_readout_layers is not None:
        if router_mode not in MESSAGE_READOUT_MODES:
            raise ValueError(
                "message_readout_layers requires inkling2_loop_router: message_readout or blap_message_readout"
            )
        message_readout_layers = validate_message_readout_layers(message_readout_layers)
    if any(value is not None for value in (blap_rank, blap_late_rank, blap_late_layers)):
        if router_mode not in BLAP_MODES:
            raise ValueError("blap_* options require inkling2_loop_router: blap or blap_message_readout")
        for field, rank in (("blap_rank", blap_rank), ("blap_late_rank", blap_late_rank)):
            if rank is not None and (type(rank) is not int or rank <= 0):
                raise ValueError(f"{field} must be a positive integer")
        if blap_late_layers is not None:
            blap_late_layers = _validate_layer_indices("blap_late_layers", blap_late_layers)
    return message_readout_layers, blap_late_layers


def resolve_inkling2_loop_design(
    model: nn.Module,
    *,
    router_mode: LoopRouterOption = "off",
    tied_pass_control: bool = False,
    message_readout_layers: Sequence[int] | None = None,
    blap_rank: int | None = None,
    blap_late_rank: int | None = None,
    blap_late_layers: Sequence[int] | None = None,
    untied_loop_attn_lora: bool = False,
    irou: bool = False,
    irou_dim: int = IROU_DIM,
    sink17: bool = False,
    middle_pass_repeats: int = 1,
    per_block_middle_pass_alpha: bool = False,
    subpass_blap: bool = False,
    irou_layers: Sequence[int] | None = None,
    sink_layers: Sequence[int] | None = None,
) -> Inkling2LoopDesign | None:
    """Resolve the experiment against the loaded text stack; return None for the off design."""
    if router_mode not in get_args(LoopRouterOption):
        raise ValueError(f"Unknown inkling2_loop_router: {router_mode!r}")
    if type(tied_pass_control) is not bool or type(untied_loop_attn_lora) is not bool:
        raise ValueError("tied_pass_control and untied_loop_attn_lora must be booleans")
    if type(irou) is not bool or type(sink17) is not bool:
        raise ValueError("irou and sink17 must be booleans")
    if type(per_block_middle_pass_alpha) is not bool or type(subpass_blap) is not bool:
        raise ValueError("per_block_middle_pass_alpha and subpass_blap must be booleans")
    router_mode, preset_irou, preset_sink17 = _router_preset(router_mode)
    if irou_layers is not None:
        irou_layers = _validate_layer_indices("irou_layers", irou_layers)
    if sink_layers is not None:
        sink_layers = _validate_layer_indices("sink_layers", sink_layers)
    irou = irou or preset_irou or irou_layers is not None
    sink17 = sink17 or preset_sink17 or sink_layers is not None
    if (irou or sink17) and router_mode not in BLAP_MODES:
        raise ValueError("irou and sink17 require a BLAP router")
    if type(irou_dim) is not int or irou_dim <= 0 or (not irou and irou_dim != IROU_DIM):
        raise ValueError("irou_dim must be positive and a nondefault width requires irou")
    readout_layers, late_layers = validate_loop_router_options(
        router_mode,
        message_readout_layers=message_readout_layers,
        blap_rank=blap_rank,
        blap_late_rank=blap_late_rank,
        blap_late_layers=blap_late_layers,
        middle_pass_repeats=middle_pass_repeats,
    )
    if (per_block_middle_pass_alpha or subpass_blap) and middle_pass_repeats == 1:
        raise ValueError("per_block_middle_pass_alpha and subpass_blap require middle_pass_repeats > 1")
    if subpass_blap and router_mode not in BLAP_MODES:
        raise ValueError("subpass_blap requires a BLAP router")
    if router_mode == "off":
        if tied_pass_control:
            raise ValueError("tied_pass_control requires an enabled Inkling-2-Mini loop router")
        if not untied_loop_attn_lora and middle_pass_repeats == 1:
            return None

    config = model.config
    text = text_config(config)
    if config.model_type not in INKLING2_LOOP.model_types or text.model_type not in INKLING2_LOOP.model_types:
        raise ValueError("Loop routing and pass-untied attention LoRA require Inkling-2-Mini")
    backbone = backbone_with_layers(model)
    layers = decoder_layers(backbone)
    depth = text.num_hidden_layers
    start, end = text.loop_layer_index_start, text.loop_layer_index_end
    installed = get_inkling2_loop_design(model)
    expected_passes = installed.num_passes if installed is not None else LOOP_ADAPTER_PASSES
    if (
        layers is None
        or len(layers) != depth
        or not 0 <= start < end <= depth
        or text.loop_num_passes != expected_passes
    ):
        raise ValueError("Inkling-2-Mini loop experiments require a valid core and a three-pass base checkpoint")
    if middle_pass_repeats > 1 and text.attention_dropout != 0:
        raise ValueError(
            "middle_pass_repeats > 1 requires attention_dropout: 0 to preserve step-zero training outputs"
        )
    passes = middle_pass_repeats + 2
    eps = text.rms_norm_eps
    if not 0 < eps < math.inf:
        raise ValueError("Inkling-2-Mini loop experiments require a positive finite rms_norm_eps")
    last_four = tuple(range(max(start, end - 4), end))
    irou_layers = irou_layers or (last_four if irou else ())
    sink_layers = sink_layers or ((end - 1,) if sink17 else ())
    if router_mode in MESSAGE_READOUT_MODES and readout_layers is None:
        readout_layers = last_four
    blap_layers = ()
    if router_mode in BLAP_MODES:
        blap_layers = tuple(range(start, end))
        blap_rank = blap_rank or 8
        blap_late_rank = blap_late_rank or blap_rank
        late_layers = late_layers or last_four
    for field, indices in (
        ("message_readout_layers", readout_layers),
        ("blap_late_layers", late_layers),
        ("irou_layers", irou_layers),
        ("sink_layers", sink_layers),
    ):
        if indices is not None and any(not start <= index < end for index in indices):
            raise ValueError(f"{field} must name distinct physical layer indices in [{start}, {end})")

    sink_heads = sink_groups = 0
    for index in sink_layers:
        attention = layers[index].self_attn
        if attention.is_sliding:
            raise ValueError(f"sink17/sink_layers requires full attention at physical core layer {index}")
        heads, groups = attention.num_heads, attention.num_key_value_heads
        if groups <= 0 or heads <= 0 or heads % groups:
            raise ValueError(f"sink17/sink_layers requires equally sized GQA groups at layer {index}")
        if sink_heads and (heads, groups) != (sink_heads, sink_groups):
            raise ValueError("sink_layers requires matching query-head and KV-group counts across selected layers")
        sink_heads, sink_groups = heads, groups
    num_message_blocks = 0
    if per_block_middle_pass_alpha:
        # The text loop skips the first core boundary in its previous-block slice, then appends the partial state.
        num_message_blocks = max(1, sum(layer.is_block_boundary for layer in layers[start:end]))

    return Inkling2LoopDesign(
        model_type=config.model_type,
        router_mode=router_mode,
        tied_pass_control=tied_pass_control,
        message_readout_layers=readout_layers or (),
        untied_loop_attn_lora=untied_loop_attn_lora,
        core_start=start,
        core_end=end,
        num_passes=passes,
        middle_pass_repeats=middle_pass_repeats,
        cache_offsets=(0, *(depth - start + (p - 1) * (end - start) for p in range(1, passes))),
        hidden_size=text.hidden_size,
        num_experts=text.n_routed_experts,
        rms_norm_eps=eps,
        blap_layers=blap_layers,
        blap_rank=blap_rank,
        blap_late_layers=late_layers or (),
        blap_late_rank=blap_late_rank,
        irou=irou,
        irou_dim=irou_dim,
        sink17=sink17,
        sink_heads=sink_heads,
        sink_groups=sink_groups,
        per_block_middle_pass_alpha=per_block_middle_pass_alpha,
        subpass_blap=subpass_blap,
        num_message_blocks=num_message_blocks,
        irou_layers=irou_layers,
        sink_layers=sink_layers,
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


class IterativeRouter(nn.Module):
    """One soft read of layer-local expert descriptors; shared by all visits to this layer."""

    def __init__(self, experts: int, width: int, *, device: torch.device):
        super().__init__()
        self.expert_descriptors = nn.Parameter(torch.empty(experts, width, dtype=torch.float32, device=device))
        nn.init.normal_(self.expert_descriptors, std=0.02)
        self.refine = nn.Linear(width, experts, bias=False, dtype=torch.float32, device=device)
        nn.init.zeros_(self.refine.weight)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        summary = logits.softmax(-1) @ self.expert_descriptors
        return add_loop_delta(logits, self.refine(summary))


@torch.no_grad()
def irou_diagnostics(
    z1: torch.Tensor, z2: torch.Tensor, correction: torch.Tensor, top_k: int = 8
) -> dict[str, torch.Tensor]:
    """Measure changed top-k sets and per-token logit shifts from an IterativeRouter forward hook."""
    before, after = ((z.sigmoid() + correction).topk(top_k, dim=-1, sorted=False).indices for z in (z1, z2))
    retained = (before.unsqueeze(-1) == after.unsqueeze(-2)).any(-1)
    norms = torch.linalg.vector_norm(z2 - z1, dim=-1)
    return {
        "token_flip_rate": (~retained.all(-1)).float().mean(),
        "id_flip_rate": (~retained).float().mean(),
        "mean_delta_l2": norms.mean(),
        "max_delta_l2": norms.max(),
    }


class LoopRouterControl(nn.Module):
    def __init__(
        self, design: Inkling2LoopDesign, *, device: torch.device, read_message: bool, layer_rank: int | None = None
    ):
        super().__init__()
        rows = 1 if design.tied_pass_control else LOOP_ADAPTER_PASSES
        self.tied = design.tied_pass_control
        self.hidden_size = design.hidden_size
        self.num_experts = design.num_experts
        self.eps = design.rms_norm_eps
        self.irou = self.sink_offset = self.sink_to_router = None
        self.pass_bias = None
        if design.router_mode in ("pass_bias", "message_readout"):
            self.pass_bias = nn.Parameter(torch.zeros(rows, self.num_experts, device=device, dtype=torch.float32))
        self.slope_down = self.slope_up = self.subpass_slope_up = None
        if layer_rank is not None:
            self.slope_down = nn.Linear(self.hidden_size, layer_rank, bias=False, device=device, dtype=torch.float32)
            self.slope_up = nn.Parameter(
                torch.zeros(rows, self.num_experts, layer_rank, device=device, dtype=torch.float32)
            )
            if design.subpass_blap:
                self.subpass_slope_up = nn.Parameter(
                    self.slope_up.new_zeros((design.middle_pass_repeats - 1, layer_rank, self.num_experts))
                )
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

    def forward(
        self,
        logits: torch.Tensor,
        pass_idx: int,
        messages: torch.Tensor | None,
        *,
        router_input: torch.Tensor | None = None,
        sink_mass: torch.Tensor | None = None,
        visit: int | None = None,
    ) -> torch.Tensor:
        if logits.ndim != 2 or logits.shape[-1] != self.num_experts:
            raise ValueError("Inkling loop router logits must have shape [tokens, experts]")
        if self.slope_down is None and self.pass_bias is None:
            return logits  # Router off: this control holds only the middle-pass blend gates.
        row = 0 if self.tied else pass_idx
        with torch.autocast(logits.device.type, enabled=False):
            if self.slope_down is not None:
                if router_input is None or router_input.shape != (logits.shape[0], self.hidden_size):
                    raise ValueError("Inkling BLAP requires router_input with shape [tokens, hidden_size]")
                slope_up = self.slope_up[row]
                if self.subpass_slope_up is not None and pass_idx == 1:
                    if visit is None or not 1 <= visit <= self.subpass_slope_up.shape[0] + 1:
                        raise ValueError("subpass_blap requires the physical middle visit index")
                    if visit > 1:
                        # Keep slope_up's row-major GEMV in one-token decode, including at zero residual.
                        residual = self.subpass_slope_up[visit - 2].T.contiguous()
                        slope_up = add_loop_delta(slope_up, residual)
                delta = F.linear(self.slope_down(self._normalize(router_input)), slope_up)
            else:
                delta = self.pass_bias[row]
                if delta.dtype != torch.float32 or delta.device != logits.device:
                    raise ValueError("Inkling loop router conditioning requires fp32 control on the logits device")
            if pass_idx > 0 and self.message_down is not None:
                if messages is None:
                    raise ValueError("Inkling loop message readout requires the previous pass's MLP message")
                message = messages.reshape(-1, self.hidden_size)
                if message.shape[0] != logits.shape[0]:
                    raise ValueError("Inkling loop MLP message and router logits have different token counts")
                delta = delta + self.message_up(self.message_down(self._normalize(message)))
            logits = add_loop_delta(logits, delta)
            if self.irou is not None:
                logits = self.irou(logits)
            if self.sink_to_router is not None:
                if sink_mass is None or sink_mass.shape != (logits.shape[0], self.sink_to_router.in_features):
                    raise ValueError("sink17 requires the current attention's grouped sink mass for every token")
                logits = add_loop_delta(logits, self.sink_to_router(sink_mass))
            return logits

    def _normalize(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs.float()
        return inputs * torch.rsqrt(inputs.square().mean(-1, keepdim=True) + self.eps)


def condition_loop_logits(
    gate: nn.Module, logits: torch.Tensor, router_input: torch.Tensor | None = None
) -> torch.Tensor:
    """Apply the active decoder's control only to a gate tagged for that decoder."""
    owner_key = getattr(gate, "_inkling_loop_owner", None)
    if owner_key is None:
        return logits
    frame = require_loop_frame(owner_key)
    if frame.control is None:
        return logits
    return frame.control(
        logits,
        pass_idx=frame.p,
        messages=frame.mlp_message,
        router_input=router_input,
        sink_mass=frame.sink_mass,
        visit=frame.visit,
    )


class LoopPassLinear(nn.Module):
    """Three PEFT-addressable linears over one base weight; only the current pass's leaf runs."""

    def __init__(self, original: nn.Linear, owner_key: int):
        super().__init__()
        self._inkling_loop_owner = owner_key
        self.by_pass = nn.ModuleList([original])
        for _ in range(1, LOOP_ADAPTER_PASSES):
            alias = nn.Linear(
                original.in_features, original.out_features, bias=False, device="meta", dtype=original.weight.dtype
            )
            alias.weight = original.weight
            self.by_pass.append(alias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.by_pass[require_loop_frame(self._inkling_loop_owner).p](x)


def verify_loop_attention_aliases(model: nn.Module) -> None:
    """Verify that dtype/device placement and PEFT wrapping preserved base parameter identity."""
    for name, module in model.named_modules():
        if not isinstance(module, LoopPassLinear):
            continue
        leaves = [leaf.get_base_layer() if hasattr(leaf, "get_base_layer") else leaf for leaf in module.by_pass]
        if (
            len(leaves) != LOOP_ADAPTER_PASSES
            or len({id(leaf) for leaf in leaves}) != LOOP_ADAPTER_PASSES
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
        blap_rank=design.blap_rank,
        blap_late_rank=design.blap_late_rank,
        blap_late_layers=design.blap_late_layers or None,
        untied_loop_attn_lora=design.untied_loop_attn_lora,
        irou=design.irou,
        irou_dim=design.irou_dim,
        sink17=design.sink17,
        middle_pass_repeats=design.middle_pass_repeats,
        per_block_middle_pass_alpha=design.per_block_middle_pass_alpha,
        subpass_blap=design.subpass_blap,
        irou_layers=design.irou_layers or None,
        sink_layers=design.sink_layers or None,
    )
    if design != resolved:
        raise ValueError("Inkling-2-Mini loop design does not match the loaded model")

    backbone = backbone_with_layers(model)
    layers = decoder_layers(backbone)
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
            blend = index == design.core_end - 1 and design.middle_pass_repeats > 1
            if design.router_mode != "off" or blend:
                rank = design.blap_late_rank if index in design.blap_late_layers else design.blap_rank
                layer.loop_router_control = LoopRouterControl(
                    design,
                    device=gate.weight.device,
                    read_message=index in design.message_readout_layers,
                    layer_rank=rank,
                )
                if blend:
                    shape = (design.middle_pass_repeats - 1,)
                    if design.per_block_middle_pass_alpha:
                        shape += (design.num_message_blocks,)
                    alpha = torch.zeros(shape, device=gate.weight.device, dtype=torch.float32)
                    layer.loop_router_control.middle_pass_alpha = nn.Parameter(alpha)
            for projection, linear in projections:
                linear.requires_grad_(False)
                projection.linear = LoopPassLinear(linear, owner)
        # Draw the legacy late descriptors before any extra sites so adding earlier layers preserves their seed.
        for index in sorted(design.irou_layers, key=lambda i: i < design.core_end - 4):
            layer = layers[index]
            layer.loop_router_control.irou = IterativeRouter(
                design.num_experts, design.irou_dim, device=layer.mlp.gate.weight.device
            )
        for index in design.sink_layers:
            layer = layers[index]
            layer.self_attn._inkling_sink_owner = id(layer)
            control = layer.loop_router_control
            device = layer.mlp.gate.weight.device
            control.sink_offset = nn.Parameter(
                torch.zeros(LOOP_ADAPTER_PASSES, design.sink_heads, device=device, dtype=torch.float32)
            )
            control.sink_to_router = nn.Linear(
                design.sink_groups, design.num_experts, bias=False, device=device, dtype=torch.float32
            )
            nn.init.zeros_(control.sink_to_router.weight)
    if design.untied_loop_attn_lora:
        verify_loop_attention_aliases(model)
    text_config(model.config).loop_num_passes = design.num_passes
    model._inkling_loop_design = backbone._inkling_loop_design = design
