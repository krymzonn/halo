# ruff: noqa: T201 -- CLI receipt
"""Assemble Stage-2 from frozen preference buckets and the train-only rehearsal pool."""

import argparse
from pathlib import Path

from competition.broadsheet.scripts import run_tersheet_v3_full as full
from competition.broadsheet.scripts.build_cohort3_eval_48 import DIMS, PREFIX, identities
from competition.broadsheet.scripts.build_rehearsal_200 import OverlapIndex, audit_fields
from competition.broadsheet.scripts.eval_cohort3_suite import RETENTION_SHA, SHEETS_SHA
from competition.broadsheet.scripts.run_tersheet_v3_full import require

# Public buckets omit WC receipt identifiers; model inputs and pair weights are unchanged.
PAIRS_SHA = "25115c72ca43cf01770cafe35e64a00210b61247865043224f66adbe853b1df8"
REHEARSAL_SHA = "8da07a4c3e8d2dd492ca145683a5308fa149a7bd6d73017b6ef01d113454196b"
REHEARSAL_200_SHA = "47cb16f3b5c0c62c36ffdcf421be584a522a2ede09189f5144cc23bcd418e2ad"
PAIR_COUNT, REHEARSAL_COUNT = 90, 241
PAIRS_NAME, REHEARSAL_NAME = "pairs_cohort3_stage2.jsonl", "rehearsal_stage2.jsonl"
BUCKETS = (
    ("bucket_a_tool_onpolicy.jsonl", 47, "10e129a555177a8bd1e8b291ec4a882e949cb4458aad89f737140a58a0c11e53"),
    ("bucket_b_r2_cohort3.jsonl", 20, "02cd383ed0c31ed3085b2bce47f72a68b0c0c9e4a56d951414c1f48d2dfc0be4"),
    ("bucket_b_v5_long_onpolicy.jsonl", 8, "93c29bf64389506982eb414c65ea1d0fc5c24eabb72f7fc024dea4c665593bae"),
    ("bucket_b_layout.jsonl", 3, "c62aece3c2ff174fac2a41717672670dd7c985c0a105f19b56ebd473a5ab78e2"),
    ("bucket_c_factual_wc.jsonl", 12, "30e43db2509358e36a50601464a88e89fc90a035f216e63bb50ce3dfc94a198e"),
)


def pinned_payload(path, digest, count):
    payload = path.read_bytes()
    require(full.sha256(payload) == digest, f"Frozen input SHA-256 mismatch: {path.name}")
    require(payload.endswith(b"\n") and len(payload.splitlines()) == count, f"Invalid row count: {path.name}")
    return payload


def verify_disjoint(pairs, rehearsal, sheets, retention):
    """Reject duplicate training IDs and held-out IDs, prompts, source hashes or article identities."""
    prompts = OverlapIndex()
    for row in (*sheets, *retention):
        prompts.add(audit_fields(row))
    articles = {dim: set() for dim in DIMS}
    for row in sheets:
        for dim, values in identities(row).items():
            articles[dim].update(values)

    seen = set()
    for rows, key in ((pairs, "prompt_messages"), (rehearsal, "messages")):
        for row in rows:
            item_id = row["id"]
            require(item_id not in seen, f"Duplicate training ID: {item_id}")
            seen.add(item_id)
            item = {**row, "messages": row[key]}
            matches = prompts.matches(audit_fields(item))
            require(not matches, f"Held-out prompt, ID or source in training: {item_id} ({', '.join(matches)})")
            item["messages"] = [
                {**message, "content": PREFIX + message["content"][len(PREFIX) :]}
                if message["role"] == "user" and message["content"].casefold().startswith(PREFIX.casefold())
                else message
                for message in item["messages"]
            ]
            matches = [dim for dim, values in identities(item).items() if articles[dim] & values]
            require(not matches, f"Held-out article in training: {item_id} ({', '.join(matches)})")


def call_only_rehearsal(rows):
    """Keep the first tool-call turn and join its preceding user messages with blank lines."""
    for row in rows:
        if row["skill"] != "tool":
            continue
        for i, turn in enumerate(row["messages"]):
            if not turn.get("tool_calls"):
                continue
            require(turn["role"] == "assistant" and not turn.get("content"), f"Expected call-only target: {row['id']}")
            user = "\n\n".join(message["content"] for message in row["messages"][:i] if message["role"] == "user")
            require(user, f"Missing user request for tool calls: {row['id']}")
            yield {
                **row,
                "id": f"{row['id']}-call-only",
                "messages": [{"role": "user", "content": user}, turn],
                "provenance": {**row["provenance"], "parent_id": row["id"], "call_turn_index": i},
            }
            break


def assemble(bucket_dir, rehearsal_200):
    pairs = b"".join(pinned_payload(bucket_dir / name, digest, count) for name, count, digest in BUCKETS)
    base = pinned_payload(rehearsal_200, REHEARSAL_200_SHA, 200)
    rehearsal = base + full.jsonl_bytes(call_only_rehearsal(full.rows_from(base)))
    require(
        len(full.rows_from(pairs)) == PAIR_COUNT and full.sha256(pairs) == PAIRS_SHA, "Assembled pairs differ from pin"
    )
    require(
        len(full.rows_from(rehearsal)) == REHEARSAL_COUNT and full.sha256(rehearsal) == REHEARSAL_SHA,
        "Assembled rehearsal differs from pin",
    )
    return pairs, rehearsal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket-dir", type=Path, required=True)
    parser.add_argument("--rehearsal-200", type=Path, required=True)
    parser.add_argument("--tersheet-eval", type=Path, required=True)
    parser.add_argument("--retention", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-only", action="store_true", help="Verify assembly without writing outputs")
    action.add_argument("--out-dir", type=Path, help="New directory for the two JSONLs and their manifest")
    args = parser.parse_args(argv)
    output = None
    if args.out_dir:
        output = args.out_dir.resolve()
        inputs = (
            args.bucket_dir.resolve(),
            *(path.resolve().parent for path in (args.rehearsal_200, args.tersheet_eval, args.retention)),
        )
        require(
            not args.out_dir.is_symlink()
            and not output.exists()
            and not any(output.is_relative_to(path) for path in (full.HALO, *inputs)),
            "Use a fresh output directory outside the checkout and input directories",
        )
    pairs, rehearsal = assemble(args.bucket_dir, args.rehearsal_200)
    sheets = pinned_payload(args.tersheet_eval, SHEETS_SHA, 48)
    retention = pinned_payload(args.retention, RETENTION_SHA, 200)
    verify_disjoint(*(full.rows_from(payload) for payload in (pairs, rehearsal, sheets, retention)))
    manifest = full.json_bytes(
        {
            "inputs": {
                "preference_buckets_in_order": [
                    {"name": name, "rows": count, "sha256": digest} for name, count, digest in BUCKETS
                ],
                "rehearsal_200.jsonl": {"rows": 200, "sha256": REHEARSAL_200_SHA},
                "eval_48.jsonl": {"rows": 48, "sha256": SHEETS_SHA},
                "std_retention_200.jsonl": {"rows": 200, "sha256": RETENTION_SHA},
            },
            "outputs": {
                PAIRS_NAME: {"rows": PAIR_COUNT, "sha256": PAIRS_SHA},
                REHEARSAL_NAME: {"rows": REHEARSAL_COUNT, "sha256": REHEARSAL_SHA},
            },
        }
    )
    if output is not None:
        artifacts = full.Artifacts(output)
        artifacts.write(PAIRS_NAME, pairs)
        artifacts.write(REHEARSAL_NAME, rehearsal)
        artifacts.write("manifest.json", manifest)
    print(manifest.decode(), end="")


if __name__ == "__main__":
    main()
