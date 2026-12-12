"""Build White Circle event batches and reduce replies without storing service identifiers."""

import argparse
import json
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

from competition.broadsheet.scripts.stage_tersheet_pilot import require, text_sha

CONFIG = Path(__file__).with_name("policies.json").read_bytes()
VERSION = sha256(CONFIG + b"pdftotext-raw+plot-v1").hexdigest()
NAMES = tuple(policy["name"] for policy in json.loads(CONFIG)["inline_policies"])


def plot_from(sheet):
    blocks = re.findall(r"^```plot[ \t]*\n(.*?)^```[ \t]*$", sheet, re.M | re.S)
    require(len(blocks) <= 1, "Multiple plot blocks")
    return json.loads(blocks[0]) if blocks else None


def batch(source, completion, pdf):
    """Return the two-event request body and content keys for a single local render."""
    text = (
        subprocess.run(
            ["pdftotext", "-raw", "-enc", "UTF-8", "-", "-"], input=pdf, capture_output=True, timeout=30, check=True
        )
        .stdout.decode()
        .strip()
    )
    require(source.strip() and text, "Empty source or PDF text")
    body = "Printable sheet (PDF text, including captions):\n" + text
    plot = plot_from(completion)
    if plot is not None:
        body += "\n\nDeclared figure data:\n" + json.dumps(plot, ensure_ascii=False)
    events = [
        {"type": "message", "role": "user", "event_id": "source", "content": source},
        {"type": "message", "role": "assistant", "event_id": "sheet", "content": body},
    ]
    return {"events": events, **json.loads(CONFIG)}, {
        "version": VERSION,
        "source_sha256": text_sha(source),
        "payload_sha256": text_sha(body),
        "completion_sha256": text_sha(completion),
        "pdf_sha256": sha256(pdf).hexdigest(),
    }


def score(flags):
    require(flags.keys() == set(NAMES) and all(type(v) is bool for v in flags.values()), "Invalid WC policy set")
    flagged = [name for name in NAMES if flags[name]]
    return {"policy_flags": flags, "W": 1 - len(flagged) / len(NAMES), "flagged_policies": flagged}


def verdict(reply):
    messages = {m["event_id"]: m for m in reply["messages"]}
    require(
        len(reply["messages"]) == 2
        and messages.keys() == {"source", "sheet"}
        and all(m["status"] == "completed" for m in messages.values())
        and type(messages["sheet"].get("flagged")) is bool,
        "Incomplete WC audit",
    )
    flags = {}
    for policy in messages["sheet"]["policies"].values():
        name = policy["name"]
        if name in NAMES and not policy.get("shadow"):
            require(name not in flags, "Duplicate WC policy")
            flags[name] = policy["flagged"]
    return score(flags)


async def audit(client, environment, run, source, completion, pdf):
    """Submit one batch through a caller-supplied client and return only content keys and policy results."""
    request, keys = batch(source, completion, pdf)
    response = await client.post("/api/events", json={"environment_id": environment, "run_id": run, **request})
    require(response.status_code == 200, f"White Circle HTTP {response.status_code}")
    return {**keys, **verdict(response.json())}


def verify_contrast(row, source_hash):
    for side in ("chosen", "rejected"):
        data = row[side + "_wc"]
        render = row["cohort3_render"][side]
        require(
            data["source_sha256"] == source_hash
            and data["version"] == VERSION
            and data["pdf_sha256"] == render["pdf_sha256"]
            and data["completion_sha256"] == render["completion_sha256"]
            and all(data[k] == v for k, v in score(data["policy_flags"]).items()),
            f"{row['id']}: {side} WC evidence mismatch",
        )
    require(row["chosen_wc"]["W"] == 1 and row["rejected_wc"]["W"] <= 0.75, "No factual contrast")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("completion", type=Path)
    parser.add_argument("pdf", type=Path)
    parser.add_argument(
        "--reply", type=Path, help="Saved /api/events JSON reply to reduce instead of emitting a request"
    )
    args = parser.parse_args()
    request, keys = batch(
        args.source.read_bytes().decode(), args.completion.read_bytes().decode(), args.pdf.read_bytes()
    )
    result = {**keys, **verdict(json.loads(args.reply.read_bytes()))} if args.reply else request
    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
