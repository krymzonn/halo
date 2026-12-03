"""Render evaluation prompts once and decode length-sorted batches in input order."""

import json
from copy import deepcopy
from dataclasses import dataclass
from time import monotonic

from competition.broadsheet.scripts.cpu_inkling2_baseline import ASSISTANT_TEXT, render_prompt
from competition.broadsheet.scripts.dataset_pipeline.common import canonical_json


def canonicalize_messages(messages):
    messages = deepcopy(messages)
    for message in messages:
        if message["role"] == "assistant":
            for call in message.get("tool_calls") or ():
                function = call["function"]
                arguments = function["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("assistant tool call arguments must be a JSON object")
                function["arguments"] = arguments
    return messages


@dataclass
class Prompt:
    index: int
    item_id: str
    input_ids: list[int]


def prepare_prompts(tokenizer, items, *, dev):
    prompts = []
    for index, item in enumerate(items):
        try:
            if dev:
                text = render_prompt(tokenizer, item)
            else:
                text = (
                    tokenizer.apply_chat_template(
                        canonicalize_messages(item["messages"]),
                        tools=item.get("tools"),
                        tokenize=False,
                        reasoning_effort="none",
                    )
                    + ASSISTANT_TEXT
                )
            tokens = tokenizer(text, add_special_tokens=False).input_ids
        except Exception as exc:
            raise ValueError(f"Cannot render {'dev' if dev else 'retention'} prompt {item['id']!r}: {exc}") from exc
        prompts.append(Prompt(index, item["id"], tokens))
    return sorted(prompts, key=lambda prompt: len(prompt.input_ids))


def generate_rows(model, tokenizer, prompts, *, dev, batch_size, limit, decoding, label):
    lines = [""] * len(prompts)
    batches = (len(prompts) + batch_size - 1) // batch_size
    for number, start in enumerate(range(0, len(prompts), batch_size), 1):
        batch = prompts[start : start + batch_size]
        inputs = tokenizer.pad(
            {"input_ids": [prompt.input_ids for prompt in batch]},
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        ).to(model.device)
        width = inputs.input_ids.shape[1]
        progress = f"{label} batch={number}/{batches} size={len(batch)} padded_prompt_len={width}"
        print(f"{progress} starting", flush=True)  # noqa: T201
        started = monotonic()
        sequences = model.generate(**inputs, max_new_tokens=limit, **decoding)
        for prompt, tokens in zip(batch, sequences[:, width:].tolist(), strict=True):
            end = next((i for i, token in enumerate(tokens) if token in decoding["eos_token_id"]), len(tokens))
            text = tokenizer.decode(tokens[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            row = {
                "id": prompt.item_id,
                "completion" if dev else "response": text,
                "finish_reason": "length" if end == len(tokens) else "eos",
            }
            lines[prompt.index] = canonical_json(row) + "\n"
        print(f"{progress} elapsed={monotonic() - started:.1f}s", flush=True)  # noqa: T201
    return "".join(lines)
