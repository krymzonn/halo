#!/usr/bin/env python3
# ruff: noqa: T201 -- CLI audit summary and failures
"""Offline, read-only audit of the expansion inputs and the actual Halo training file."""

import argparse
import json
import posixpath
import re
import sys
import unicodedata
from copy import deepcopy
from hashlib import sha256 as byte_digest
from pathlib import Path
from urllib.parse import unquote, urlsplit

from dataset_pipeline.common import canonical_json, prompt_for, sha256
from dataset_pipeline.dedup import lineage_keys, normalize
from eval_general_retention import has_leakage

ROOT = Path(__file__).resolve().parents[1]
MODEL = "thinkingmachines/Inkling-2-Mini"
REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
SEALED_SHA256 = {
    "sft_broadsheet": "c7a5ca2923696731b13e7f91638b6a910c27859d265f4e25a71a5588d89e112e",
    "train_index": "bf5001f5e403b02fdc8c4447aaaf8dbb9129647a45b64cdd32b6e67bf2c77a72",
    "dev": "9c6320f78e44f42b991e8971afe4550f469cf91f317e3c89488b511383ba3c86",
    "heldout": "a53685291fc1c94c106dea94d47384b00421ac43409cced7203f1d355c03084e",
    "grpo": "a9ece140450b2f6c47322a9a591ec4a0e86b8e491e0fd8bfcfebe2c221e22f32",
    "retention_eval": "d5df1209ac4d29e2bf4e8520f876cce582c3967f27c57626b41a749f221581c5",
    "sft_general_rehearsal": "3fb2879b28feea83cd2d28ccecc83dc7a8b959f925ba56da528c52447d049eb8",
    "sft_halo_messages": "7dd4f68c42fc8a5e0a19609628f191a896c19d64362a1fa5da6e1a25d9acf21e",
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def distinct_keys(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def rows(directory, stem, *, expected_digest=None):
    path = directory / (stem + ".jsonl")
    result = {}
    digest = byte_digest()
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            try:
                row = json.loads(line.decode("utf-8"), object_pairs_hook=distinct_keys)
                canonical_json(row)  # reject non-finite numbers, including overflow
                key = row["id"]
                require(isinstance(key, str) and key.strip(), "missing string ID")
                require(key not in result, f"duplicate ID {key}")
                result[key] = row
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if expected_digest is not None:
        require(digest.hexdigest() == expected_digest, f"frozen file changed: {path}")
    return result


def url_key(url):
    parts = urlsplit(url)
    require(parts.scheme in ("https", "http") and parts.hostname, f"invalid source URL {url!r}")
    return (
        "url",
        parts.hostname.lower().rstrip(".").removeprefix("www."),
        posixpath.normpath("/" + unquote(parts.path).strip("/")).casefold(),
    )


def keys(row):
    values = {("id", row["id"])}
    for url in row.get("source_urls", []):
        values.add(url_key(url))
    for part in (row, row.get("provenance", {})):
        for key in ("url", "source_url"):
            if part.get(key):
                values.add(url_key(part[key]))
    for key in lineage_keys(row):
        if key.startswith("url:"):
            values.add(url_key(key[4:]))
    titles = [part.get("title") for part in (row, row.get("provenance", {}))]
    if row.get("source"):
        source = row["source"].strip()
        titles.append(source.splitlines()[0])
        if heading := re.search(r"(?m)^#\s+([^\n]+)", source):
            titles.append(heading[1])
    for title in filter(None, titles):
        words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", title).casefold())
        if words:
            values.add(("title", " ".join(words)))
    return values


class OverlapIndex:
    def __init__(self):
        self.keys = {}
        self.profiles = {}

    def text(self, item_id, normalized, check):
        if normalized in self.profiles:
            require(not check, f"{item_id}: exact text of {self.profiles[normalized][0]}")
            return
        tokens = normalized.split()
        grams = set(zip(*(tokens[i:] for i in range(8)), strict=False))
        if check and grams:
            for other, reference in self.profiles.values():
                # Necessary size bound; final comparison is exact (no MinHash).
                if 20 * min(len(reference), len(grams)) <= 3 * max(len(reference), len(grams)):
                    continue
                shared = len(reference & grams)
                require(
                    23 * shared <= 3 * (len(reference) + len(grams)), f"{item_id}: 8-gram Jaccard > 0.15 with {other}"
                )
        self.profiles[normalized] = item_id, grams

    def add(self, row, check=False, chat=False):
        for key in keys(row):
            if check and key in self.keys:
                raise ValueError(f"{row['id']}: {key[0]} collision with {self.keys[key]}")
            self.keys[key] = row["id"]
        if chat:
            texts = [m["content"] for m in row["messages"] if m["role"] == "user"]
            texts.extend(
                m["content"]
                for m in row["messages"]
                if m["role"] != "user"
                and isinstance(m.get("content"), str)
                and len(normalize(m["content"]).split()) >= 8
            )
        else:
            texts = [row["source"]]
        for text in set(texts):
            self.text(row["id"], normalize(text), check)


def sealed_index(directory):
    index = OverlapIndex()
    for name, count in (
        ("dev", 24),
        ("heldout", 72),
        ("grpo", 204),
        ("retention_eval", 100),
        ("sft_broadsheet", 329),
        ("sft_general_rehearsal", 48),
    ):
        records = rows(directory, name, expected_digest=SEALED_SHA256[name])
        require(len(records) == count, f"unexpected sealed {name} count")
        for row in records.values():
            index.add(row, chat=name in ("retention_eval", "sft_general_rehearsal"))
    data = (directory / "train_index.json").read_bytes()
    require(byte_digest(data).hexdigest() == SEALED_SHA256["train_index"], "frozen train_index.json changed")
    frozen = json.loads(data)
    digest = frozen.pop("sha256")
    require(digest == sha256(canonical_json(frozen)), "invalid train_index checksum")
    for entry in frozen["entries"]:
        item_id = entry["id"]
        index.keys["id", item_id] = item_id
        for key in entry["lineage"]:
            if key.startswith("url:"):
                index.keys[url_key(key[4:])] = item_id
        for profile in entry["profiles"]:
            if profile["label"] in ("source", "messages"):
                index.text(item_id, profile["normalized"], False)
    return index


def legacy_projection(row):
    """The sealed loader parses string arguments before applying the Inkling template."""
    row = deepcopy(row)
    for message in row["messages"]:
        for call in message.get("tool_calls", []):
            fn = call["function"]
            if isinstance(fn["arguments"], str):
                fn["arguments"] = json.loads(fn["arguments"])
    return row


def rehearsal_messages(row):
    messages = row["messages"]
    require(not has_leakage(messages) and not has_leakage(row.get("tools")), "broadsheet leakage in rehearsal")
    require(row["skill"] in ("if", "gk", "math", "tool"), "unknown rehearsal skill")
    roles = [m["role"] for m in messages]
    require(roles in (["user", "assistant"], ["user", "assistant", "tool", "assistant"]), "invalid rehearsal turns")
    declarations = {}
    require(isinstance(row.get("tools", []), list), "tools must be a list")
    for tool in row.get("tools", []):
        fn = tool["function"]
        require(tool["type"] == "function" and fn["name"] not in declarations, "invalid tool")
        declarations[fn["name"]] = fn["parameters"]
    calls = {}
    for m in messages:
        allowed = {"role", "content"}
        if m["role"] == "assistant":
            allowed.add("tool_calls")
        if m["role"] == "tool":
            allowed.add("tool_call_id")
        require(m.keys() <= allowed, "unexpected message field")
        if "tool_calls" in m:
            require(
                m["role"] == "assistant"
                and isinstance(m["tool_calls"], list)
                and m["tool_calls"]
                and m["content"] is None,
                "invalid tool_calls",
            )
            for call in m["tool_calls"]:
                fn = call["function"]
                require(
                    call["type"] == "function"
                    and isinstance(fn["arguments"], dict)
                    and isinstance(call["id"], str)
                    and call["id"]
                    and call["id"] not in calls,
                    "expected structured function call, unique ID and object arguments",
                )
                from jsonschema import FormatChecker, validate  # noqa: PLC0415 -- tool rows only
                from referencing import Registry  # noqa: PLC0415

                validate(
                    fn["arguments"], declarations[fn["name"]], format_checker=FormatChecker(), registry=Registry()
                )  # no remote schema downloads
                calls[call["id"]] = fn["name"]
        else:
            require(isinstance(m["content"], str) and m["content"].strip(), "empty message")
        if m["role"] == "tool":
            require(m["tool_call_id"] in calls, "unmatched tool response")
    # Sealed tool rehearsal also includes intentionally declining to call an offered tool.
    require(bool(declarations) == (row["skill"] == "tool"), "skill/tool declaration mismatch")
    return messages


def verify_grade(row, grader, worker, preamble, policies, min_d):
    for field in ("domain", "source_type", "teacher_model"):
        require(isinstance(row[field], str) and row[field].strip(), f"invalid {field}")
    if row["source_type"].lower() in ("web", "real", "firecrawl", "tavily") or row["id"].startswith(("fc2-", "tv2-")):
        require(row.get("url"), "missing web source URL")
    for field in ("prompt_tokens", "completion_tokens"):
        require(type(row[field]) is int and row[field] > 0, f"invalid {field}")
    require(row["source_sha256"] == sha256(row["source"]), "source checksum mismatch")
    require(type(row["W"]) in (int, float) and row["W"] == 1, "invalid W")
    require(
        row["wc_flags"].keys() == policies and all(v is False for v in row["wc_flags"].values()),
        "expected six named false boolean policy verdicts",
    )
    result = grader.grade(row, row["completion"].encode(), worker, preamble)
    require(
        type(row["D"]) in (int, float)
        and row["D"] == result["D"] >= min_d
        and result["reason"] == "ok"
        and result["caps"] == {}
        and row.get("caps", {}) == {},
        f"D/caps mismatch: recorded {row['D']}, replay {result['D']} "
        f"(minimum {min_d}, {result['reason']}, {result['caps']})",
    )
    if "grade" in row:
        for field, recorded in row["grade"].items():
            require(
                field in result and canonical_json(recorded) == canonical_json(result[field]),
                f"recorded grade.{field} differs from replay",
            )
    require(
        row.get("finish_reason", "stop") == "stop" and row.get("eos", True) is True,
        "generation did not finish normally",
    )
    kos, _ = grader.parse_envelope(row["completion"])
    require(not re.search(r"(?im)^[ \t]*\*[ \t]+source[ \t]+provenance[ \t]*:", kos), "invalid '* source provenance:'")
    sheet = grader.parse_kos(kos, row["mode"]).sheet
    require("source" not in sheet or sheet["source"].strip(), "empty provenance key")
    keyed = "source" in sheet
    require(row.get("has_provenance_key", keyed) is keyed, "incorrect recorded provenance coverage")
    return keyed


def token_lengths(tokenizer, row):
    kwargs = {"tokenize": False, "reasoning_effort": "none", "tools": row.get("tools") or None}
    messages = row["messages"]
    prompt = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, **kwargs)
    full = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **kwargs)
    prefix = tokenizer.encode(prompt, add_special_tokens=False, truncation=False)
    ids = tokenizer.encode(full, add_special_tokens=False, truncation=False)
    require(
        ids[: len(prefix)] == prefix and len(ids) > len(prefix) and ids[-1] == tokenizer.eos_token_id,
        "invalid rendered assistant boundary/EOS",
    )
    return len(prefix), len(ids) - len(prefix)


def audit(args):
    snapshot = args.hf_cache_dir / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REV
    require(snapshot.is_dir(), f"missing cached tokenizer for {MODEL}@{REV}")
    import grade_broadsheet as grader  # noqa: PLC0415 -- help needs no renderer or Pillow
    from transformers import AutoTokenizer  # noqa: PLC0415 -- offline audit dependency

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    sheets = rows(args.directory, "v2_broadsheets")
    rehearsal = rows(args.directory, "v2_rehearsal")
    merged = rows(args.directory, "sft_v2_halo_messages")
    base = rows(args.sealed_dir, "sft_halo_messages", expected_digest=SEALED_SHA256["sft_halo_messages"])
    base_rehearsal = rows(
        args.sealed_dir, "sft_general_rehearsal", expected_digest=SEALED_SHA256["sft_general_rehearsal"]
    )
    require(sheets and len(base) == 377, "empty expansion or incomplete sealed SFT")
    for actual, requested, name in (
        (sheets, args.expect_sheets, "broadsheet"),
        (rehearsal, args.expect_rehearsal, "rehearsal"),
    ):
        require(requested is None or len(actual) == requested, f"unexpected new {name} count")
    require(
        len(merged) == len(base) + len(sheets) + len(rehearsal)
        and merged.keys() == base.keys() | sheets.keys() | rehearsal.keys(),
        "merged rows must contain each sealed and new ID exactly once",
    )
    index = sealed_index(args.sealed_dir)
    policies = {p["name"] for p in json.loads((ROOT / "configs/whitecircle_policies.json").read_bytes())["broadsheet"]}
    require(len(policies) == 6, "invalid policy configuration")
    environments = {row["wc_environment_sha256"] for row in sheets.values() if "wc_environment_sha256" in row}
    require(
        not environments or (len(environments) == 1 and re.fullmatch("[a-f0-9]{64}", next(iter(environments)))),
        "mixed or malformed WC environment digests",
    )
    keyed = 0
    expected = {k: legacy_projection(v) for k, v in base.items()}
    preamble = grader.checked_preamble()
    with grader.make_worker() as worker:
        for key, row in sheets.items():
            try:
                index.add(row, check=True)
                if key.startswith(("tv2-", "fc2-")):
                    require(row["source_type"] != "synthetic", "web ID with synthetic source")
                    min_d = args.min_web_d
                else:
                    require(
                        key.startswith("syn2-") and row["source_type"] == "synthetic",
                        "expected syn2- ID with synthetic source",
                    )
                    min_d = args.min_syn_d
                keyed += verify_grade(row, grader, worker, preamble, policies, min_d)
                prompt = prompt_for(row["mode"], row["source"])
                messages = prompt + [{"role": "assistant", "content": row["completion"]}]
                require(
                    row.get("prompt", prompt) == prompt and row.get("messages", messages) == messages,
                    "raw prompt/messages mismatch",
                )
                expected[key] = {
                    "messages": messages,
                    "mode": row["mode"],
                    "domain": row["domain"],
                    "kind": "synthetic" if row["source_type"] == "synthetic" else "real",
                }
                if "page_demand" in row:
                    expected[key]["page_demand"] = row["page_demand"]
            except Exception as exc:
                raise ValueError(f"{key}: {exc}") from exc
    # ~50%: allow a 40–60% split, or nearest halves for very small pilots.
    require(
        abs(2 * keyed - len(sheets)) <= max(1, len(sheets) // 5),
        f"unbalanced Sheet provenance: {keyed}/{len(sheets)} keyed",
    )
    for key, row in rehearsal.items():
        try:
            index.add(row, check=True, chat=True)
            expected[key] = {
                "messages": rehearsal_messages(row),
                "mode": "chat",
                "kind": "general_rehearsal",
                "domain": row["skill"],
            }
        except Exception as exc:
            raise ValueError(f"{key}: {exc}") from exc

    lengths, failures = {}, []
    over_limit = 0
    for key, row in merged.items():
        try:
            ref = expected[key]
            for field, value in ref.items():
                require(canonical_json(row[field]) == canonical_json(value), f"merged {field} mismatch")
            raw = sheets.get(key, rehearsal.get(key, base_rehearsal.get(key, {})))
            require(
                row.get("reasoning_effort") == "none" and raw.get("reasoning_effort", "none") == "none",
                "invalid reasoning_effort",
            )
            require(row["partition"] == "sft", "invalid partition")
            if key in sheets:
                require(row["kind"] in ("real", "synthetic"), "invalid Halo broadsheet kind")
                require(row["page_demand"] in ("1p", "2p"), "invalid Halo page demand")
            if key in rehearsal:
                require(row["page_demand"] == "n/a", "invalid Halo rehearsal page demand")
            require(row.get("tools", []) == raw.get("tools", []), "tool declarations mismatch")
            before, after = token_lengths(tokenizer, row)
            lengths[key] = before + after
            limit = args.max_inherited_tokens if key in base else args.max_new_tokens
            if lengths[key] > limit:
                over_limit += 1
                failures.append(f"{key}: rendered length {lengths[key]} exceeds {limit}")
            for field, count in (("prompt_tokens", before), ("completion_tokens", after)):
                if field in raw:
                    require(
                        type(raw[field]) is int and raw[field] == count,
                        f"recorded {field} differs from rendered count {count}",
                    )
        except Exception as exc:
            failures.append(f"{key}: {exc}")
    print(
        f"rows={len(merged)} sealed={len(base)} new_sheets={len(sheets)} "
        f"new_rehearsal={len(rehearsal)} provenance={keyed}/{len(sheets)}"
    )
    ordered = sorted(lengths.values())
    if ordered:
        print(
            f"measured={len(ordered)} p50_tokens={ordered[(len(ordered) - 1) // 2]} "
            f"p95_tokens={ordered[(95 * len(ordered) - 1) // 100]} "
            f"max_tokens={ordered[-1]} over_limit={over_limit}"
        )
    require(not failures, "\n".join(failures))


def external_directory(value):
    directory = Path(value).expanduser().resolve()
    if not directory.is_dir() or directory.is_relative_to(ROOT.parents[1]):
        raise argparse.ArgumentTypeError("expected an existing directory outside the checkout")
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-inherited-tokens",
        type=int,
        default=10240,
        help="rendered token ceiling for sealed v1 rows (default: %(default)s)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=6144,
        help="rendered token ceiling for all new v2 rows (default: %(default)s)",
    )
    parser.add_argument(
        "--min-web-d", type=float, default=0.80, help="minimum uncapped D for new web sheets (default: %(default)s)"
    )
    parser.add_argument(
        "--min-syn-d",
        type=float,
        default=0.85,
        help="minimum uncapped D for new synthetic sheets (default: %(default)s)",
    )
    parser.add_argument(
        "directory",
        type=external_directory,
        help="external v2 directory with v2_broadsheets, v2_rehearsal and sft_v2_halo_messages JSONL",
    )
    parser.add_argument(
        "--sealed-dir",
        type=external_directory,
        required=True,
        help="external sealed v1 dataset snapshot with frozen JSONL shards and train_index.json",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=external_directory,
        required=True,
        help=f"external Hugging Face Hub cache containing the tokenizer for {MODEL}@{REV}",
    )
    parser.add_argument("--expect-sheets", type=int, help="require this many new broadsheets")
    parser.add_argument("--expect-rehearsal", type=int, help="require this many new rehearsal rows")
    try:
        audit(parser.parse_args())
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
