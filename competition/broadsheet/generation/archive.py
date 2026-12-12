"""Check upstream authoring checkpoints and recover the 72-prompt pool from the historical inputs."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from competition.broadsheet.generation import grounding, rollouts, sol, teachers
from competition.broadsheet.scripts import eval_cohort3_suite as suite
from competition.broadsheet.scripts import run_tersheet_v3_full as full
from competition.broadsheet.scripts import stage_cohort3_train as stage
from competition.broadsheet.scripts.dataset_pipeline.common import canonical_json, read_jsonl
from competition.broadsheet.scripts.stage_tersheet_pilot import indexed, require, source_messages, text_sha


def _check_wc(receipt):
    require(
        receipt["version"] == grounding.VERSION
        and all(receipt[k] == v for k, v in grounding.score(receipt["policy_flags"]).items()),
        f"{receipt['id']}: WC policy or score mismatch",
    )


def _gold(root, sheets, marker):
    contract = suite.PROMPT.read_text()
    for batch, (name, count) in enumerate(stage.BATCHES, 1):
        folder = root / "results" / name
        for path, digest in marker["gold_sha256"][name].items():
            stage.require_digest(folder / path, digest)
        for receipt in read_jsonl(folder / "wc/wc_audit.jsonl"):
            _check_wc(receipt)
        sources, targets = stage.select_gold(root, name, count, marker["gold_unique_per_batch"][name], marker, (), ())
        kinds = Counter()
        for doc in read_jsonl(folder / "checkpoint.jsonl"):
            key = doc["id"]
            best = teachers.best_attempt(doc["attempts"], kinds)
            require(best and best["attempt"] == doc["best_attempt"], f"{key}: author ranking changed")
            if best["plot_kind"]:
                kinds[best["plot_kind"]] += 1
            source = sources[key]
            messages = source_messages(contract, source["title"], source["source"])
            request = messages[1]["content"]
            for grade in doc["attempts"]:
                turn = folder / "documents" / key / f"attempt-{grade['attempt']}" / "generation.json"
                saved = json.loads(turn.read_bytes())
                require(
                    saved["request_sha256"] == text_sha(request) and saved["model"] == teachers.ASTRA,
                    f"{key}: Astra request differs",
                )
                request = teachers.feedback(grade, batch)
            if key in targets:
                require(sheets[key]["messages"][-1]["content"] == targets[key]["completion"], f"{key}: gold changed")
                if batch <= 2:
                    yield sheets[key], name


def _wc406(root, sheets, marker):
    pins = marker["pins"]
    receipts = indexed(
        stage.require_digest(root / "results/tersheet_v3_wc_audit/wc_audit.jsonl", pins["wc_audit_sha256"])
    )
    accepted = indexed(root / "results/tersheet_v3_full/accepted.jsonl")
    pilot = indexed(root / "data/tersheet_v3_sft_pilot/train_sources.jsonl")
    for key, receipt in receipts.items():
        _check_wc(receipt)
        target = accepted[key]
        require(
            receipt["completion_sha256"] == text_sha(target["completion"])
            and receipt["strict_pdf_sha256"] == target["strict_pdf_sha256"]
            and receipt["source_sha256"] == target["source_sha256"],
            f"{key}: Sol audit join changed",
        )
        if key not in sheets:
            continue
        request = teachers.initial(sheets[key], pilot.get(key, {}).get("source"))
        require(target["completion"] == sheets[key]["messages"][-1]["content"], f"{key}: Sol target changed")
        if request["pilot"]:
            folder = root / "results/tersheet_v3_sft_pilot/teachers" / key
            require(
                text_sha(request["user"]) == (folder / "attempt-1/request.sha256").read_text().strip(),
                f"{key}: pilot request changed",
            )
        else:
            folder = root / "results/tersheet_v3_full/teachers" / key
            turn = request["user"]
            for i in range(1, 5):
                attempt = folder / f"attempt-{i}"
                require((attempt / "request.txt").read_text() == turn, f"{key}: Sol request changed")
                draft = json.loads((attempt / "submitted.jsonl").read_bytes())["completion"]
                if draft == target["completion"]:
                    break
                issues = json.loads((attempt / "issues.json").read_bytes())
                turn = sol.revise(request["user"], draft, issues, pilot=False)
            else:
                raise ValueError(f"{key}: missing accepted draft")

    rows = indexed(stage.require_digest(root / "data/tersheet_v3_full_wc406/train.jsonl", pins["wc406_train_sha256"]))
    selection = marker["wc406"]
    skip = set(selection["protected_ids"]) | set(selection["dropped"])
    candidates = {
        key: teachers.outline_request(row)["kos_sha256"]
        for key, row in rows.items()
        if row["provenance"]["stage_kind"] == "tersheet" and key not in skip
    }
    require(len(candidates) == stage.CANDIDATES, "Wrong outline pool")
    scores = stage.require_digest(root / "results/cohort3/wc406_kospec_scores.jsonl", pins["kospec_scores_sha256"])
    stage.load_scores(scores, candidates, pins["kospec_agent_sha256"])
    bench = root / "results/cohort3/template_v2"
    metrics = stage.load_metrics(
        stage.require_digest(bench / "benchmark_rows.csv", pins["benchmark_sha256"]), pins["template_sha256"]
    )
    report = {"pins": pins}
    stage.select_elite(rows, receipts, {k: v for k, v in metrics.items() if k[0] == "wc406"}, bench, scores, report)
    require(report["wc406"] == selection, "WC406 protected set or ranking changed")
    currency = [
        r
        for r in rows.values()
        if r["provenance"]["stage_kind"] == "tersheet"
        and "$" in r["messages"][1]["content"]
        and 5000 <= r["provenance"]["source"]["mini_source_tokens"] <= 7500
    ]
    currency.sort(key=lambda row: (-row["provenance"]["source"]["mini_source_tokens"], row["id"]))
    for row in currency[:13]:
        yield row, "wc406"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("root", type=Path, help="Historical reference root used by the SFT stager")
    parser.add_argument("--prompts-72", type=Path, help="New output file")
    args = parser.parse_args()
    sheets, marker = teachers.load_sheets(args.data)
    rows = []
    for row, origin in [*_gold(args.root, sheets, marker), *_wc406(args.root, sheets, marker)]:
        meta = row["provenance"]["source"]
        rows.append(
            {
                "id": meta["id"],
                "title": meta["title"],
                "origin": origin,
                "mini_source_tokens": meta["mini_source_tokens"],
                "prompt_messages": row["messages"][:-1],
                "reference_chosen": row["messages"][-1]["content"],
            }
        )
    payload = "".join(canonical_json(row) + "\n" for row in rows).encode()
    require(full.sha256(payload) == rollouts.PROMPTS_SHA["rollouts_72"], "Earlier prompt pool differs")
    if args.prompts_72:
        with args.prompts_72.open("xb") as stream:
            stream.write(payload)
    sys.stdout.write(full.sha256(payload) + "\n")


if __name__ == "__main__":
    main()
