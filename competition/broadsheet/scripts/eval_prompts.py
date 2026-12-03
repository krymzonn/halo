"""Render evaluation prompts once and decode length-sorted batches in input order."""

import json
from copy import deepcopy
from dataclasses import dataclass
from time import monotonic

from competition.broadsheet.scripts.cpu_inkling2_baseline import ASSISTANT_TEXT, END_MESSAGE, PAD_TOKEN, render_prompt
from competition.broadsheet.scripts.dataset_pipeline.common import canonical_json
from competition.broadsheet.scripts.eval_general_retention import invalid_constant, unique_object


def canonicalize_messages(messages):
    messages = deepcopy(messages)
    for message in messages:
        if message["role"] == "assistant":
            for call in message.get("tool_calls") or ():
                function = call["function"]
                arguments = function["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments, object_pairs_hook=unique_object, parse_constant=invalid_constant)
                if not isinstance(arguments, dict):
                    raise ValueError("assistant tool call arguments must be a JSON object")
                function["arguments"] = arguments
    return messages


@dataclass
class Prompt:
    index: int
    item_id: str
    input_ids: list[int]
    text: str = ""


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
        prompts.append(Prompt(index, item["id"], tokens, text))
    return sorted(prompts, key=lambda prompt: len(prompt.input_ids))


def load_policy_inputs(path, model_name, revision, *, dtype, use_grouped_gemm):
    """Read the pinned adapter spec and its tokenizer, falling back to the pinned base tokenizer."""
    from transformers import AutoTokenizer  # noqa: PLC0415 -- GPU image
    from transformers.tokenization_utils_base import TOKENIZER_CONFIG_FILE  # noqa: PLC0415

    spec = None
    if path:
        from competition.broadsheet.loop_adapter import read_loop_adapter  # noqa: PLC0415

        spec = read_loop_adapter(path)
    if spec and (spec.base_name, spec.revision) != (model_name, revision):
        raise ValueError(f"{path} is not pinned to {model_name}@{revision}")
    if (
        spec
        and spec.manifest
        and (
            spec.manifest["dtype"] != str(dtype).removeprefix("torch.")
            or spec.manifest["use_grouped_gemm"] != use_grouped_gemm
        )
    ):
        raise ValueError(f"{path} is incompatible with dtype={dtype}, use_grouped_gemm={use_grouped_gemm}")
    local = path is not None and (path / TOKENIZER_CONFIG_FILE).is_file()
    tokenizer = AutoTokenizer.from_pretrained(
        path if local else model_name,
        revision=None if local else revision,
        local_files_only=local,
        trust_remote_code=False,
    )
    tokenizer.padding_side = "left"
    tokenizer.pad_token = PAD_TOKEN
    return spec, tokenizer


def decoding_options(model, tokenizer, temperature=0.0):
    eos = model.generation_config.eos_token_id
    stops = list(eos) if isinstance(eos, list) else ([] if eos is None else [eos])
    end_message = tokenizer.convert_tokens_to_ids(END_MESSAGE)
    if end_message is None or end_message == getattr(tokenizer, "unk_token_id", None):
        raise ValueError(f"Tokenizer lacks the required stop token {END_MESSAGE}")
    if end_message not in stops:
        stops.append(end_message)
    options = {
        "use_cache": True,
        "do_sample": temperature > 0,
        "eos_token_id": stops,
        "pad_token_id": tokenizer.pad_token_id,
        "return_dict_in_generate": False,
    }
    if temperature > 0:
        options.update(temperature=temperature, top_p=0.95, top_k=0)
    return options


def generate_batch(model, tokenizer, batch, *, limit, decoding):
    """Return (decoded text, generated IDs including first stop, stop ID) in lane order."""
    inputs = tokenizer.pad(
        {"input_ids": [prompt.input_ids for prompt in batch]},
        padding=True,
        return_attention_mask=True,
        return_tensors="pt",
    ).to(model.device)
    width = inputs.input_ids.shape[1]
    sequences = model.generate(**inputs, max_new_tokens=limit, **decoding)
    outputs = []
    for tokens in sequences[:, width:].tolist():
        end = next((i for i, token in enumerate(tokens) if token in decoding["eos_token_id"]), len(tokens))
        text = tokenizer.decode(tokens[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        stop = tokens[end] if end < len(tokens) else None
        outputs.append((text, tokens[: end + 1], stop))
    return width, outputs


def generate_rows(
    model, tokenizer, prompts, *, dev, batch_size, limit, decoding, label, progress_stream=None, seed_batch=None
):
    lines = [""] * len(prompts)
    batches = (len(prompts) + batch_size - 1) // batch_size
    for number, start in enumerate(range(0, len(prompts), batch_size), 1):
        batch = prompts[start : start + batch_size]
        progress = f"{label} batch={number}/{batches} size={len(batch)}"
        print(f"{progress} starting", file=progress_stream, flush=True)  # noqa: T201
        started = monotonic()
        if seed_batch is not None:
            seed_batch(batch)
        width, outputs = generate_batch(model, tokenizer, batch, limit=limit, decoding=decoding)
        for prompt, (text, _, stop) in zip(batch, outputs, strict=True):
            row = {
                "id": prompt.item_id,
                "completion" if dev else "response": text,
                "finish_reason": "length" if stop is None else "eos",
            }
            lines[prompt.index] = canonical_json(row) + "\n"
        print(  # noqa: T201
            f"{progress} padded_prompt_len={width} elapsed={monotonic() - started:.1f}s",
            file=progress_stream,
            flush=True,
        )
    return "".join(lines)
