"""Build Tersheet chat rows and validate their source and target receipts."""

import re
from hashlib import file_digest
from pathlib import Path

from competition.broadsheet.scripts.dataset_pipeline.common import read_jsonl
from competition.broadsheet.scripts.dataset_pipeline.common import sha256 as text_sha

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / "prompts/tersheet/v0.3.5.kos"
SKILLS = ("if", "gk", "math", "tool")
TRANSITION = re.compile(
    r"\A\s*(?P<fence>`{3,})[ \t]*kos[ \t]*\r?\n.*?"
    r"^(?P<transition>[ \t]{0,3}(?P=fence)[ \t]*\r?\n(?:[ \t]*\r?\n)*"
    r"[ \t]{0,3}`{3,}[ \t]*typst[ \t]*\r?\n)",
    re.MULTILINE | re.DOTALL,
)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def indexed(path):
    """Read JSONL in file order, rejecting empty or duplicate IDs."""
    by_id = {}
    for row in read_jsonl(path):
        key = row.get("id")
        require(
            isinstance(key, str) and key.strip() and key not in by_id, f"{path.name}: invalid/duplicate ID {key!r}"
        )
        by_id[key] = row
    return by_id


def source_messages(system, title, source):
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Source: Wikipedia, {title}\n\n{source}"},
    ]


def build_task_rows(sources, accepted, system, tokenizer):
    require(accepted and accepted.keys() <= sources.keys(), "Accepted targets are empty or contain unknown IDs")
    rows, stats = [], {}
    for key, target in accepted.items():
        source = sources[key]
        title, text, band = (source[name] for name in ("title", "source", "band"))
        completion = target.get("completion")
        require(isinstance(completion, str) and TRANSITION.match(completion), f"{key}: missing kos → typst transition")
        require(band in ("short", "long") and title.strip() and text.strip(), f"{key}: invalid source/title/band")
        source_sha = text_sha(text)
        source_length = len(tokenizer.encode(text, add_special_tokens=False))
        require(source.get("source_sha256", source_sha) == source_sha, f"{key}: source digest mismatch")
        require(
            source.get("mini_source_tokens", source_length) == source_length, f"{key}: source token count mismatch"
        )
        rows.append(
            {
                "id": key,
                "messages": [*source_messages(system, title, text), {"role": "assistant", "content": completion}],
                "tools": [],
                "reasoning_effort": "none",
                "provenance": {
                    "stage_kind": "tersheet",
                    "source": {k: v for k, v in source.items() if k != "source"} | {"source_sha256": source_sha},
                    "accepted_target": {k: v for k, v in target.items() if k != "completion"}
                    | {"completion_sha256": text_sha(completion)},
                },
            }
        )
        stats[key] = {"band": band, "source_tokens": source_length}
    return rows, stats
