"""Inkling-2-Mini's text-forward message states and decoder-local attention and routing controls."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class LoopFrame:
    owner_key: int
    # Semantic adapter bank: all middle visits read P1.
    p: int
    mlp_message: torch.Tensor | None
    control: nn.Module | None
    sink_mass: torch.Tensor | None = None
    visit: int | None = None


_active_loop_frame: ContextVar[LoopFrame | None] = ContextVar("inkling2_loop_frame", default=None)


@contextmanager
def loop_frame(
    owner_key: int, p: int, mlp_message: torch.Tensor | None, control: nn.Module | None, *, visit: int | None = None
):
    """Bind the pass and its message to one decoder invocation, including recompute."""
    frame = LoopFrame(owner_key, p, mlp_message, control, visit=visit)
    token = _active_loop_frame.set(frame)
    try:
        yield frame
    finally:
        _active_loop_frame.reset(token)


def require_loop_frame(owner_key: int) -> LoopFrame:
    frame = _active_loop_frame.get()
    if frame is None or frame.owner_key != owner_key:
        raise RuntimeError("Inkling loop router or attention called outside its owning decoder invocation")
    return frame


def loop_sink_logits(owner: int, sinks: torch.Tensor) -> torch.Tensor:
    """Add this decoder visit's query-head offset to the projected sink in fp32."""
    frame = require_loop_frame(owner)
    return sinks.float() + frame.control.sink_offset[frame.p].view(1, -1, 1, 1)


def record_loop_sink_mass(owner: int, mass: torch.Tensor) -> None:
    """Keep mean mass per contiguous KV group, in router token order, for this invocation only."""
    frame = require_loop_frame(owner)
    groups = frame.control.sink_to_router.in_features
    grouped = mass.unflatten(1, (groups, -1)).mean(2)
    frame.sink_mass = grouped.transpose(1, 2).reshape(-1, groups)


@dataclass
class _MiddlePassFrame:
    message_query: torch.Tensor
    alpha: torch.Tensor
    source_visit: int = -1
    states: torch.Tensor | None = None


_middle_pass_frame: ContextVar[_MiddlePassFrame | None] = ContextVar("inkling2_middle_pass_frame", default=None)


@contextmanager
def middle_pass_frame(message_input: nn.Module, alpha: torch.Tensor):
    """Scope the accepted message source to one text forward, outside the checkpointed decoder calls."""
    # PEFT's modules_to_save wrapper delegates query to the active copy that executes the forward.
    token = _middle_pass_frame.set(_MiddlePassFrame(message_input.query, alpha))
    try:
        yield
    finally:
        _middle_pass_frame.reset(token)


def loop_message_states(message_input, block_states, partial_block_states, loop_layer_idx) -> torch.Tensor:
    """Return the complete message source before its layer-specific queries attend over it."""
    frame = _middle_pass_frame.get()
    blending = frame is not None and frame.message_query is message_input.query
    # Each later visit asks once per layer for messages from the same previous visit.
    if blending and loop_layer_idx != 0:
        return frame.states
    states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    if blending:
        if frame.alpha.ndim == 2 and frame.alpha.shape[1] != states.shape[-2]:
            raise ValueError(
                f"per_block_middle_pass_alpha has {frame.alpha.shape[1]} gates for {states.shape[-2]} message blocks"
            )
        frame.source_visit += 1
        if frame.source_visit >= 2:
            alpha = frame.alpha[frame.source_visit - 2]
            if alpha.ndim:
                alpha = alpha.unsqueeze(-1)  # Broadcast each block gate over tokens and hidden channels.
            states = torch.lerp(frame.states, states, alpha)
        frame.states = states
    return states
