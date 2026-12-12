# ruff: noqa: T201 -- CLI receipts
"""Verify the frozen Cohort-3 release and train v5 SFT followed by Surgical DPO."""

import argparse
import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path
from time import monotonic

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from competition.broadsheet.scripts import build_cohort3_stage2 as stage2  # noqa: E402
from competition.broadsheet.scripts import eval_cohort3_suite as suite  # noqa: E402
from competition.broadsheet.scripts import run_cohort3_dpo_worker as worker  # noqa: E402
from competition.broadsheet.scripts import run_cohort3_train as sft  # noqa: E402
from competition.broadsheet.scripts import run_tersheet_v3_full as full  # noqa: E402
from competition.broadsheet.scripts import score_cohort3_sheets as scoring  # noqa: E402
from competition.broadsheet.scripts.run_tersheet_v3_full import require  # noqa: E402

RECIPE = Path(__file__).resolve().parents[1] / "configs/cohort3_recipe.toml"
ARM = full.G64_SUBPASS_L11
FILES = [
    *full.TRAIN_FILES,
    "stage_report.json",
    stage2.PAIRS_NAME,
    stage2.REHEARSAL_NAME,
    suite.SHEETS_FILE,
    suite.RETENTION_FILE,
]


def verify_recipe(recipe, stage):
    """Compare the whole manifest with worker defaults and the authenticated stage report."""
    settings = sft.training_settings(ARM)
    settings["seed"] = settings.pop("train_seed")
    expected = {
        "halo": {
            "image": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
            "runtime_commit": full.HALO_COMMIT,
            "runtime_archive_sha256": full.ARCHIVE_SHA,
            "runtime_tree_sha256": full.SOURCE_SHA,
            "packing_commit": full.STAGE_HALO_COMMIT,
        },
        "model": {"repo": full.MODEL, "revision": full.REVISION},
        "sft": {
            **settings,
            "arm": ARM.name,
            "rows": stage["halo"]["documents"],
            "packs": stage["halo"]["packs"],
            "supervised_tokens": stage["halo"]["supervised_tokens"],
            "stage_report_sha256": sft.STAGE_SHA,
            "train_sha256": stage["sha256"]["train.jsonl"],
            "packed_train_sha256": stage["sha256"]["packed_train.jsonl"],
        },
        "dpo": {
            "parent": "cohort3-v5-sft3e-v1",
            "parent_router_design_sha256": worker.PARENT_SHA,
            "pairs": stage2.PAIRS_NAME,
            "pairs_rows": stage2.PAIR_COUNT,
            "pairs_sha256": stage2.PAIRS_SHA,
            "rehearsal": stage2.REHEARSAL_NAME,
            "rehearsal_rows": stage2.REHEARSAL_COUNT,
            "rehearsal_sha256": stage2.REHEARSAL_SHA,
            "seed": full.TRAIN_SEED,
            "max_seq_length": worker.dpo.CAP,
            "epochs": worker.EPOCHS,
            "grad_accum": worker.GRAD_ACCUM,
            "learning_rate": worker.LEARNING_RATE,
            "beta": worker.dpo.BETA,
            "chosen_nll_weight": worker.dpo.CHOSEN_NLL,
            "rehearsal_nll_weight": worker.REHEARSAL_WEIGHT,
        },
        "evaluation": {
            "seeds": list(suite.SEEDS),
            "temperature": suite.TEMPERATURE,
            "sheet_batch_size": suite.SHEET_BATCH,
            "retention_batch_size": suite.BATCH_SIZES[suite.RETENTION],
            "sheet_limit": suite.SHEET_LIMIT,
            "retention_limit": suite.RETENTION_LIMIT,
            "sheets_sha256": suite.SHEETS_SHA,
            "retention_sha256": suite.RETENTION_SHA,
            "prompt_sha256": suite.PROMPT_SHA,
            "template_sha256": scoring.TEMPLATE_SHA256,
            "typst_version": scoring.TYPST_VERSION.split()[1],
        },
    }
    require(recipe.keys() == expected.keys(), "Unexpected or missing recipe section")
    for section, defaults in expected.items():
        actual = recipe[section]
        require(isinstance(actual, dict) and actual.keys() == defaults.keys(), f"Unexpected keys in [{section}]")
        for key, value in defaults.items():
            require(actual[key] == value and type(actual[key]) is type(value), f"Recipe mismatch: {section}.{key}")


def verify_bundle(data, recipe):
    full.verify_halo_source()
    stage = data if (data / "stage_report.json").exists() else data / "train_cohort3"
    prefs = data if (data / stage2.PAIRS_NAME).exists() else data / "dpo_stage2"
    marker = (stage / "stage_report.json").read_bytes()
    require(full.sha256(marker) == sft.STAGE_SHA, "Frozen stage_report.json differs")
    verify_recipe(recipe, json.loads(marker))
    require(full.file_sha(scoring.TEMPLATE) == scoring.TEMPLATE_SHA256, "Frozen template differs")
    sheet_path, retention_path = data / suite.SHEETS_FILE, data / suite.RETENTION_FILE
    live = any(path.exists() or path.is_symlink() for path in (sheet_path, retention_path))
    sheets, retention = sft.training_holdouts(
        sheet_path if live else None, retention_path if live else None, sft.STAGE_SHA
    )
    inputs = {name: (stage / name).read_bytes() for name in full.TRAIN_FILES}
    rows, pack = sft.validate_stage({**inputs, "stage_report.json": marker}, sft.STAGE_SHA, sheets, retention)
    packed = full.rows_from(inputs["packed_train.jsonl"])
    require(len(packed) == pack["packs"] and full.packed_document_counts(packed).total() == len(rows), "Invalid packs")
    pairs = stage2.pinned_payload(prefs / stage2.PAIRS_NAME, stage2.PAIRS_SHA, stage2.PAIR_COUNT)
    replay = stage2.pinned_payload(prefs / stage2.REHEARSAL_NAME, stage2.REHEARSAL_SHA, stage2.REHEARSAL_COUNT)
    if live:
        stage2.verify_disjoint(full.rows_from(pairs), full.rows_from(replay), sheets.values(), retention.values())
    return stage, prefs, live


def run_stage(module, out, args):
    # Separate processes release all CUDA allocations between stages.
    started = monotonic()
    subprocess.run(
        [sys.executable, "-m", module.__name__, "--out-dir", out, "--scratch-dir", out.parent, *args],
        cwd=full.HALO,
        check=True,
    )
    elapsed = monotonic() - started
    receipt = json.loads((out / "COMPLETE.json").read_bytes())
    digest = full.file_sha(out / "adapter/router_design.json")
    worker.verify_parent(out / "adapter", ARM, digest)
    for name in ("run.json", *(f"adapter/{file}" for file in worker.PARENT_FILES)):
        require(receipt["sha256"].get(name) == full.file_sha(out / name), f"Stage receipt mismatch: {name}")
    return digest, elapsed, receipt


def reproduce(args):
    started = monotonic()
    out = args.out_dir.resolve()
    require(
        not args.out_dir.is_symlink() and not out.exists() and not out.is_relative_to(full.HALO),
        "Use a new output directory outside the checkout",
    )
    payload = args.recipe.read_bytes()
    recipe = tomllib.loads(payload.decode())
    data = args.data_dir or suite.fetch_public_files(
        args.data_repo, args.data_revision, args.cache_dir, FILES, repo_type="dataset"
    )
    data = data.resolve(strict=True)
    require(not out.is_relative_to(data), "Keep outputs outside the data directory")
    stage, prefs, live = verify_bundle(data, recipe)
    plan = {
        "recipe_sha256": full.sha256(payload),
        "runtime_tree_sha256": full.SOURCE_SHA,
        "arm": ARM.name,
        "sft_updates": recipe["sft"]["epochs"] * math.ceil(recipe["sft"]["packs"] / recipe["sft"]["grad_accum"]),
        "dpo_updates": worker.EPOCHS * math.ceil(stage2.PAIR_COUNT / worker.GRAD_ACCUM),
        "pairs": stage2.PAIR_COUNT,
        "rehearsal": stage2.REHEARSAL_COUNT,
        "dry_run": args.dry_run,
        "holdout_check": "live" if live else sft.AUDITED_RELEASE_SHA,
    }
    print(full.json_bytes(plan).decode(), end="", flush=True)
    if args.dry_run:
        return
    snapshot = full.prepare_base_snapshot(args.cache_dir, fetch=args.fetch)
    artifacts = full.Artifacts(out)
    artifacts.write("recipe.toml", payload)
    common = ["--arm", ARM.name]
    if live:
        common.extend(["--tersheet-eval", data / suite.SHEETS_FILE, "--retention", data / suite.RETENTION_FILE])
    parent, sft_wall, sft_receipt = run_stage(
        sft, out / "sft", ["--train", "--data-dir", stage, "--cache-dir", snapshot.parents[2], *common]
    )
    adapter, dpo_wall, dpo_receipt = run_stage(
        worker,
        out / "dpo",
        [
            "--snapshot",
            snapshot,
            "--sft-stage-dir",
            stage,
            "--parent-adapter-dir",
            out / "sft/adapter",
            "--parent-sha256",
            parent,
            "--pairs-jsonl",
            prefs / stage2.PAIRS_NAME,
            "--rehearsal-jsonl",
            prefs / stage2.REHEARSAL_NAME,
            *common,
        ],
    )
    require(json.loads((out / "dpo/run.json").read_bytes())["parent_sha256"] == parent, "DPO used a different parent")
    metrics = out / "dpo/dpo_metrics.json"
    require(dpo_receipt["sha256"].get(metrics.name) == full.file_sha(metrics), "DPO metrics receipt mismatch")
    timing = {
        "sft_training_seconds": sft_receipt["training_seconds"],
        "dpo_training_seconds": json.loads(metrics.read_bytes())["training_seconds"],
        "sft_wall_seconds": sft_wall,
        "dpo_wall_seconds": dpo_wall,
        "total_wall_seconds": monotonic() - started,
    }
    artifacts.write("timing.json", full.json_bytes(timing))
    hashes = {name: full.file_sha(out / name) for name in ("sft/COMPLETE.json", "dpo/COMPLETE.json")}
    artifacts.write(
        "COMPLETE.json",
        full.json_bytes(
            {
                **plan,
                "parent_sha256": parent,
                "adapter_sha256": adapter,
                "sha256": {**artifacts.hashes, **hashes},
            }
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=RECIPE)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--data-dir", type=Path)
    data.add_argument("--data-repo", help="public Hub dataset")
    parser.add_argument("--data-revision", help="full dataset commit SHA")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, help="external Hub cache")
    parser.add_argument("--fetch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true", help="verify recipe, source and data without model weights")
    args = parser.parse_args(argv)
    if bool(args.data_repo) != bool(args.data_revision):
        parser.error("--data-repo and --data-revision are required together")
    try:
        reproduce(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
