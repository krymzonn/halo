# ruff: noqa: T201 -- CLI progress
"""Encode Stage-2 examples and train against a frozen adapter reference."""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from competition.broadsheet.scripts import run_tersheet_v3_full as full
from competition.broadsheet.scripts.eval_prompts import canonicalize_messages
from competition.broadsheet.scripts.eval_std_retention_200 import MODEL_ROLE, TEXT
from competition.broadsheet.scripts.run_tersheet_v3_full import require

CAP = 12_288
BETA = 0.1
CHOSEN_NLL = 0.15


@dataclass(frozen=True)
class Side:
    ids: list[int]
    # Targets are one position after the logits that score them.
    targets: range | list[int]


def encode_tool_pair(tokenizer, row):
    messages = canonicalize_messages(row["prompt_messages"])
    options = {"tools": row["tools"], "reasoning_effort": "none", "tokenize": False}
    prompt = tokenizer.apply_chat_template(messages, **options) + MODEL_ROLE
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    chosen = row["chosen_message"]
    require(
        chosen["role"] == "assistant" and (chosen.get("content") or chosen.get("tool_calls")),
        f"Missing native assistant target: {row['id']}",
    )
    text = tokenizer.apply_chat_template(canonicalize_messages([*messages, chosen]), **options)
    chosen_ids = tokenizer.encode(text, add_special_tokens=False)
    # Preserve the sampled channel boundaries and EOS without retokenizing.
    sampled = row["rejected_token_ids"]
    require(
        sampled
        and sampled[-1] == tokenizer.eos_token_id
        and tokenizer.decode(sampled[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        == row["rejected_text"],
        f"Raw rollout/token mismatch: {row['id']}",
    )
    require(
        chosen_ids[: len(prefix)] == prefix
        and len(chosen_ids) > len(prefix)
        and chosen_ids[-1] == tokenizer.eos_token_id
        and chosen_ids[len(prefix) :] != sampled,
        f"Invalid native preference: {row['id']}",
    )
    return tuple(Side(ids, range(len(prefix), len(ids))) for ids in (chosen_ids, prefix + sampled))


def encode_sheet_pair(tokenizer, row):
    chosen, rejected = row["chosen_text"], row["rejected_text"]
    require(
        isinstance(chosen, str) and chosen and isinstance(rejected, str) and chosen != rejected,
        f"Invalid sheet preference: {row['id']}",
    )
    messages = row["prompt_messages"]
    text = tokenizer.apply_chat_template(messages, tokenize=False, reasoning_effort="none")
    # Match Halo's text generation prefix; Mini emits no assistant prefix itself.
    prefix = tokenizer.encode(text + MODEL_ROLE + TEXT, add_special_tokens=False)
    sides = []
    for completion in (chosen, rejected):
        ids = tokenizer.apply_chat_template(
            [*messages, {"role": "assistant", "content": completion}], reasoning_effort="none", return_dict=True
        )["input_ids"]
        require(
            ids[: len(prefix)] == prefix and len(ids) > len(prefix), f"Mini completion prefix mismatch: {row['id']}"
        )
        sides.append(Side(ids, range(len(prefix), len(ids))))
    return tuple(sides)


def pair_weight(row):
    value = row.get("weight", 1.0)
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0, f"Invalid weight: {row['id']}")
    return value


def encode_pairs(tokenizer, rows):
    require(rows and len({row["id"] for row in rows}) == len(rows), "Empty or duplicate preference pairs")
    pairs = []
    for row in rows:
        pair_weight(row)
        sides = encode_tool_pair(tokenizer, row) if row.get("tools") else encode_sheet_pair(tokenizer, row)
        require(
            row["reason"] and all(side.targets and len(side.ids) <= CAP for side in sides),
            f"Empty or oversize preference: {row['id']}",
        )
        pairs.append(sides)
    return pairs


def encode_rehearsal(tokenizer, rows):
    sides = []
    for row in rows:
        tokens = tokenizer.apply_chat_template(
            canonicalize_messages(row["messages"]),
            tools=row["tools"],
            reasoning_effort="none",
            return_assistant_tokens_mask=True,
            return_dict=True,
        )
        targets = [i for i, flag in enumerate(tokens["assistant_masks"]) if i and flag]
        require(targets and len(tokens["input_ids"]) <= CAP, f"Invalid rehearsal: {row['id']}")
        sides.append(Side(tokens["input_ids"], targets))
    return sides


def logprob(model, side):
    """Sum shifted target log probabilities without allocating logits for the prompt."""
    import torch  # noqa: PLC0415 -- training stack
    import torch.nn.functional as F  # noqa: PLC0415

    ids = torch.tensor([side.ids], device=model.device)
    targets = torch.tensor(side.targets, device=model.device)
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=targets - 1).logits
    return -F.cross_entropy(logits[0].float(), ids[0, targets], reduction="sum")


def backward_pair(model, pair, reference, scale, pair_weight=1.0, *, beta=BETA):
    """Differentiate DPO and mean chosen CE, retaining at most one side's graph."""
    import torch  # noqa: PLC0415 -- training stack

    chosen, rejected = pair
    with torch.no_grad():
        c = logprob(model, chosen)
        r = logprob(model, rejected)
        margin = beta * ((c - reference[0]) - (r - reference[1]))
        weight = beta * torch.sigmoid(-margin)
        chosen_weight = -weight - CHOSEN_NLL / len(chosen.targets)
    logprob(model, chosen).backward(chosen_weight * (scale * pair_weight))
    logprob(model, rejected).backward(weight * (scale * pair_weight))
    return pair_weight * torch.nn.functional.softplus(-margin).item(), margin.item()


def balanced_batches(items, steps):
    for step in range(steps):
        yield items[step * len(items) // steps : (step + 1) * len(items) // steps]


def train(model, tokenizer, pairs, rehearsal, rows, plan, scratch, artifacts, deadline):
    import torch  # noqa: PLC0415 -- training stack
    from transformers import get_cosine_schedule_with_warmup  # noqa: PLC0415

    from halo.optimizers.adamw_bf16 import AdamWBF16  # noqa: PLC0415

    model.train()
    require(
        not any(isinstance(module, torch.nn.Dropout) and module.p for module in model.modules()),
        "Exact replay requires dropout-free forwards",
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    refs = []
    with torch.no_grad():
        for pair in pairs:
            full.check_deadline(deadline)
            refs.append(tuple(logprob(model, side).item() for side in pair))
    artifacts.write(
        "reference_logprobs.jsonl",
        full.jsonl_bytes(
            {"id": row["id"], "chosen": c, "rejected": r} for row, (c, r) in zip(rows, refs, strict=True)
        ),
    )
    params = {name: param for name, param in model.named_parameters() if param.requires_grad}
    lr = plan["learning_rate"]
    optimizer = AdamWBF16(
        full.optimizer_groups(params, lr, plan["gate_lr_mult"], plan["alpha_lr_mult"]), lr=lr, weight_decay=0
    )
    steps = math.ceil(len(pairs) / plan["grad_accum"])
    # Scale the epoch mean to the update count, independent of group size.
    pair_scale = steps / len(pairs)
    schedule = get_cosine_schedule_with_warmup(optimizer, 0, steps * plan["epochs"])
    rng = random.Random(full.TRAIN_SEED)
    for epoch in range(1, plan["epochs"] + 1):
        order = rng.sample(range(len(pairs)), len(pairs))
        replay = rng.sample(rehearsal, len(rehearsal))
        history = []
        batches = zip(balanced_batches(order, steps), balanced_batches(replay, steps), strict=True)
        for step, (group, replay_group) in enumerate(batches):
            optimizer.zero_grad(set_to_none=True)
            losses, margins = [], []
            for i in group:
                full.check_deadline(deadline)
                loss, margin = backward_pair(
                    model, pairs[i], refs[i], pair_scale, pair_weight(rows[i]), beta=plan["beta"]
                )
                losses.append(loss)
                margins.append(margin)
            for side in replay_group:
                full.check_deadline(deadline)
                weight = -plan["rehearsal_nll_weight"] * steps / (len(replay) * len(side.targets))
                (logprob(model, side) * weight).backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            metrics = {
                "epoch": epoch,
                "step": (epoch - 1) * steps + step + 1,
                "dpo_loss": sum(losses) / len(group),
                "beta_scaled_margin": sum(margins) / len(group),
            }
            history.append(metrics)
            print(json.dumps(metrics, allow_nan=False), flush=True)
        artifacts.write(f"dpo_history_epoch_{epoch}.jsonl", full.jsonl_bytes(history))
        with TemporaryDirectory(dir=scratch) as directory:
            path = Path(directory)
            full.save_adapter(model, tokenizer, path)
            artifacts.checkpoint(f"checkpoint-epoch-{epoch}", path)
            if epoch == plan["epochs"]:
                artifacts.checkpoint("adapter", path)


def subpass_diagnostics(model):
    """Compare effective expert-by-rank BLAP up maps across the middle visits."""
    import torch  # noqa: PLC0415 -- training stack

    from halo.models.introspection.module_tree import backbone_with_layers  # noqa: PLC0415

    layers = backbone_with_layers(model.get_base_model()).layers
    (alpha,) = [
        param.detach()
        for name, param in model.named_parameters()
        if param.requires_grad and name.endswith(".middle_pass_alpha")
    ]
    require(alpha.shape == (2, 2), "Expected two repeat gates over two blocks")
    diagnostics = {}
    for i in full.CORE:
        control = layers[i].loop_router_control.modules_to_save["default"]
        residual = control.subpass_slope_up.detach().float()
        a = control.slope_up[1].detach().float()
        b, c = a + residual[0].T, a + residual[1].T
        diagnostics[i] = {
            "subpass_slope_up_l2": residual.flatten(1).norm(dim=1).tolist(),
            "subpass_slope_up_max_abs": residual.flatten(1).abs().amax(dim=1).tolist(),
            "up_map_cosine": {
                label: torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0).item()
                for label, x, y in (("P1a:P1b", a, b), ("P1a:P1c", a, c), ("P1b:P1c", b, c))
            },
        }
    return {"middle_pass_alpha": alpha.tolist(), "layers": diagnostics}
