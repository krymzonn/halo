"""Check rehearsal tokenization and assistant-only labels against pinned Halo."""

import argparse
import json
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import halo
from halo.data.collators.factory import select_data_collator
from halo.data.conversation import parse_tool_call_arguments
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_chat_row_processor
from halo.data.sources.loading import load_dataset_from_source
from halo.data.turn_markers import resolve_eos_token_ids

# isort: split
from transformers import AutoConfig, AutoTokenizer
from transformers.utils import logging

from competition.broadsheet.scripts.build_rehearsal_200 import (
    CAP,
    COUNTS,
    HALO_REV,
    MODEL,
    MODEL_REV,
    SNAPSHOT_HASHES,
    local_reference,
    require,
)


def stat_summary(values):
    return {"min": min(values), "max": max(values), "mean": round(mean(values), 2), "total": sum(values)}


def audit_tokens(rows, raw_path, snapshot):
    logging.set_verbosity_error()
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, padding_side="right")
    tokenizer.pad_token = "<|endoftext|>"
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    config._attn_implementation = "sdpa"
    eos = resolve_eos_token_ids(tokenizer, config, None)
    process = build_chat_row_processor(
        tokenizer,
        CAP,
        eos_token_ids=eos,
        conversation_field="messages",
        tools_field="tools",
        reasoning_effort_field="reasoning_effort",
    )
    collate = select_data_collator(
        tokenizer,
        model_config=config,
        packing=True,
        train_on_completions_only=True,
        assistant_message_template="<|message_model|>",
        emit_varlen_one_document=True,
    )
    dataset = load_dataset_from_source(str(raw_path))["train"]
    require(list(dataset["id"]) == [row["id"] for row in rows], "Halo JSON loader dropped or reordered rows")
    stop = tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>")
    end = tokenizer.convert_tokens_to_ids("<|end_message|>")
    invoke = tokenizer.convert_tokens_to_ids("<|content_invoke_tool_json|>")
    tool_result = tokenizer.convert_tokens_to_ids("<|message_tool|>")
    tokens_seen = set()
    lengths = defaultdict(list)
    turns = Counter()
    for row, loaded in zip(rows, dataset, strict=True):
        id_ = row["id"]
        mapped = process(loaded)
        require(is_valid_example(mapped), f"{id_}: rejected by Halo's row processor")
        ids = mapped["input_ids"]
        require(0 < len(ids) <= CAP and tuple(ids) not in tokens_seen, f"{id_}: invalid or duplicate token sequence")
        tokens_seen.add(tuple(ids))
        messages = parse_tool_call_arguments(row["messages"])
        call_count = sum(len(m.get("tool_calls", [])) for m in messages)
        expect_turns = sum(m["role"] == "assistant" for m in messages)
        require(
            all(isinstance(call["function"]["arguments"], dict) for m in messages for call in m.get("tool_calls", [])),
            f"{id_}: tool-call arguments are not native objects",
        )
        native = tokenizer.apply_chat_template(
            messages,
            tools=row["tools"],
            reasoning_effort="none",
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
        )
        require(native["input_ids"] == ids, f"{id_}: loaded Halo input differs from Mini's native render")
        mask = native["assistant_masks"]
        labels = collate([{"input_ids": ids, "seq_lengths": [len(ids)]}])["labels"][0].tolist()
        require(
            labels == [token if supervised else -100 for token, supervised in zip(ids, mask, strict=True)]
            and labels[0] == -100,
            f"{id_}: assistant-only supervision differs from the pinned template",
        )
        require(
            ids[-2:] == [end, stop]
            and labels.count(stop) == expect_turns
            and all(labels[i - 1 : i + 1] == [end, stop] for i, token in enumerate(ids) if token == stop),
            f"{id_}: an assistant turn is missing its supervised terminators",
        )
        require(
            ids.count(invoke) == labels.count(invoke) == ids.count(tool_result) == call_count
            and tool_result not in labels,
            f"{id_}: tool calls/results are missing, duplicated or mis-masked",
        )
        lengths[row["skill"]].append((len(ids), sum(mask)))
        turns.update(assistant=expect_turns, tool_calls=call_count)
    lengths["all"] = [pair for skill in COUNTS for pair in lengths[skill]]
    return {
        "model": MODEL,
        "revision": MODEL_REV,
        "halo_revision": HALO_REV,
        "snapshot_sha256": SNAPSHOT_HASHES,
        "reasoning_effort": "none",
        "supervision": "assistant_only",
        "token_cap": CAP,
        "stack": {
            name: version(name)
            for name in ("transformers", "tokenizers", "datasets", "pyarrow", "torch", "jinja2", "huggingface-hub")
        },
        "rows_verified": len(tokens_seen),
        "rows_dropped": 0,
        "supervised_turns": dict(turns),
        "stats": {
            skill: {
                "full_tokens": stat_summary([total for total, _ in pairs]),
                "supervised_tokens": stat_summary([supervised for _, supervised in pairs]),
            }
            for skill, pairs in lengths.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    expected_halo = args.dataset.parent / "source" / "halo"
    require(Path(halo.__file__).resolve().parent == expected_halo, "Token audit must load the archived Halo source")
    rows = list(local_reference(args.dataset))
    receipt = audit_tokens(rows, args.dataset, args.snapshot)
    args.receipt.write_text(json.dumps(receipt), encoding="utf-8")


if __name__ == "__main__":
    main()
