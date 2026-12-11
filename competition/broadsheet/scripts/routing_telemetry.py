"""Read-only per-rank routing counters for eager Inkling-2-Mini inference, including padding."""

from contextlib import ExitStack
from functools import partial

import torch

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.models.introspection.module_tree import backbone_with_layers


class RoutingTelemetry:
    def __init__(self, model, num_visits=5, *, all_layers=False):
        backbone = backbone_with_layers(model)
        self.layers = backbone.layers
        config = backbone.config
        self.core = range(config.loop_layer_index_start, config.loop_layer_index_end)
        self.num_visits = num_visits
        self.indices = range(len(self.layers)) if all_layers else self.core
        # The physical cache offsets identify repeated P1 visits even in uncached forwards.
        self.offsets = getattr(self.layers[self.core.start], "_inkling_loop_offsets", None)
        if self.offsets is None:
            self.offsets = (
                0,
                *(len(self.layers) - self.core.start + p * len(self.core) for p in range(config.loop_num_passes - 1)),
            )
        if num_visits != len(self.offsets):
            raise ValueError(f"Expected {len(self.offsets)} visits from model, got {num_visits}")
        gate = self.layers[self.core.start].mlp.gate
        self.k = gate.top_k
        self.counts = torch.zeros(
            len(self.layers), num_visits, gate.weight.shape[0], dtype=torch.int64, device=gate.weight.device
        )
        self._visits = [0] * len(self.layers)
        self._overlaps = {}
        self._sink = {}
        self._hooks = None

    def __enter__(self):
        if self._hooks is not None:
            raise RuntimeError("Telemetry already active")
        with ExitStack() as stack:
            for i in self.indices:
                layer = self.layers[i]
                gate = layer.mlp.gate
                control = getattr(layer, "loop_router_control", None)
                if isinstance(layer.mlp, EPInkling2LoopMoELayer):
                    # EP1 projects gate.weight directly. Observe the final conditioned
                    # logits; on a layer without controls only the small gate matmul
                    # needs replaying. Never arm or drain the model's replay buffers.
                    if layer.mlp.n_group != 1 or layer.mlp._forced_topk_indices is not None:
                        raise ValueError("Grouped telemetry expects natural, unforced Mini inference routing")
                    if control is None:
                        hook = layer.mlp.register_forward_pre_hook(partial(self._grouped_no_control, i))
                    else:
                        hook = control.register_forward_hook(partial(self._grouped_count, i, layer.mlp))
                    stack.callback(hook.remove)
                else:
                    stack.callback(gate.register_forward_hook(partial(self._count, i)).remove)
                if i not in self.core:
                    continue
                stack.callback(layer.register_forward_pre_hook(partial(self._visit, i), with_kwargs=True).remove)
                irou = getattr(control, "irou", None)
                if irou is not None:
                    self._overlaps.setdefault(i, self.counts.new_zeros(self.num_visits, self.k + 1))
                    stack.callback(irou.register_forward_hook(partial(self._irou, i, gate)).remove)
                sink = getattr(control, "sink_to_router", None)
                if sink is not None:
                    shape = (self.num_visits, 2, sink.in_features)
                    self._sink.setdefault(
                        i, (sink.weight.new_zeros(shape, dtype=torch.float64), [0] * self.num_visits)
                    )
                    stack.callback(sink.register_forward_hook(partial(self._mass, i)).remove)
            self._hooks = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self._hooks.close()
        self._hooks = None

    def _visit(self, layer, module, args, kwargs):
        offset = args[7] if len(args) > 7 else kwargs.get("cache_offset", 0)
        self._visits[layer] = self.offsets.index(offset)

    @staticmethod
    def _histogram(destination, indices):
        flat = indices.reshape(-1)
        # Fixed size; no per-router GPU -> CPU synchronization to infer a bin count.
        destination.scatter_add_(0, flat, destination.new_ones(()).expand_as(flat))

    @torch.no_grad()
    def _count(self, layer, module, args, output):
        self._histogram(self.counts[layer, self._visits[layer]], output[2])

    @torch.no_grad()
    def _grouped_count(self, layer, mlp, module, args, logits):
        scores = mlp._selection_scores(logits.sigmoid())
        ids = scores.topk(self.k, sorted=False).indices
        self._histogram(self.counts[layer, self._visits[layer]], ids)

    @torch.no_grad()
    def _grouped_no_control(self, layer, mlp, args):
        hidden = args[0]
        logits = mlp._router_logits(hidden.reshape(-1, hidden.size(-1)))
        self._grouped_count(layer, mlp, None, (), logits)

    @torch.no_grad()
    def _irou(self, layer, gate, module, args, output):
        # Same corrected sigmoid selection as Halo. L17's later sink readout
        # belongs in final dispatch counts, not in the Step-1/Step-2 comparison.
        before, after = (
            (z.sigmoid() + gate.e_score_correction_bias).topk(self.k, sorted=False).indices for z in (args[0], output)
        )
        shared = (before.unsqueeze(-1) == after.unsqueeze(-2)).any(-1).sum(-1)
        self._histogram(self._overlaps[layer][self._visits[layer]], shared)

    @torch.no_grad()
    def _mass(self, layer, module, args, output):
        mass = args[0].double()
        visit = self._visits[layer]
        moments, sizes = self._sink[layer]
        moments[visit, 0].add_(mass.sum(0))
        moments[visit, 1].add_(mass.square().sum(0))
        sizes[visit] += mass.shape[0]

    def to_dict(self):
        """JSON-ready snapshot. Undefined (unobserved) visit statistics are null."""
        irou, sink = {}, {}
        for i, hist in self._overlaps.items():
            rows = []
            for bins in hist.tolist():
                n = sum(bins)
                jaccard = sum(count * shared / (2 * self.k - shared) for shared, count in enumerate(bins))
                rows.append(
                    {
                        "tokens": n,
                        "mean_jaccard": jaccard / n if n else None,
                        "set_flip_rate": (n - bins[-1]) / n if n else None,
                    }
                )
            irou[str(i)] = rows
        for i, (moments, sizes) in self._sink.items():
            rows = []
            for (total, squares), n in zip(moments.cpu(), sizes, strict=True):
                mean = total / n if n else None
                std = (squares / n - mean.square()).clamp_min(0).sqrt() if n else None
                rows.append({"tokens": n, "mean": mean.tolist() if n else None, "std": std.tolist() if n else None})
            sink[str(i)] = rows
        return {"top_k": self.k, "counts": self.counts.tolist(), "irou": irou, "sink_mass": sink}
