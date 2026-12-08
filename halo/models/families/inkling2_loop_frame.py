"""Pass-local data shared by Inkling-2-Mini attention and routing within one decoder invocation."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class LoopFrame:
    owner_key: int
    p: int
    mlp_message: torch.Tensor | None
    control: nn.Module | None
    sink_mass: torch.Tensor | None = None


_active_loop_frame: ContextVar[LoopFrame | None] = ContextVar("inkling2_loop_frame", default=None)


@contextmanager
def loop_frame(owner_key: int, p: int, mlp_message: torch.Tensor | None, control: nn.Module | None):
    """Bind the pass and its message to one decoder invocation, including recompute."""
    frame = LoopFrame(owner_key, p, mlp_message, control)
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
