"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.models.families.inkling2_loop_routing import condition_loop_logits
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine. The latch takes the bound ``forward``: assigning
        the module would register it as a submodule and leave the class-level ``None`` latch in place."""
        self.act_fn = experts.act_fn
        self._fused_glu_mul = experts.act_fn.forward


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        return condition_loop_logits(self.gate, super()._router_logits(flat), router_input=self._router_input(flat))


def verify_inkling2_loop_expert_backend(model: nn.Module, *, use_grouped_gemm: bool) -> None:
    """Verify the loaded Mini decoder uses the requested native or grouped EP1 backend."""
    layers = decoder_layers(backbone_with_layers(model))
    modes = {
        ("grouped" if layer.mlp._use_grouped_mm else "ungrouped EP")
        if isinstance(layer.mlp, EPInkling2LoopMoELayer)
        else "native"
        for layer in layers
    }
    expected = "grouped" if use_grouped_gemm else "native"
    if modes != {expected}:
        raise ValueError(
            f"Inkling-2-Mini loaded expert backends {sorted(modes)}, but use_grouped_gemm={use_grouped_gemm} "
            f"requires {expected} experts."
        )
