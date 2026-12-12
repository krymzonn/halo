# ruff: noqa: T201 -- CLI reports
"""Preflight or run one Cohort-3 SFT stage, or score one model and seed."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from competition.broadsheet.scripts import build_cohort3_stage2 as stage2  # noqa: E402
from competition.broadsheet.scripts import eval_cohort3_suite as suite  # noqa: E402
from competition.broadsheet.scripts import run_tersheet_v3_full as full  # noqa: E402
from competition.broadsheet.scripts.run_tersheet_dpo import subpass_diagnostics  # noqa: E402
from competition.broadsheet.scripts.run_tersheet_v3_full import require  # noqa: E402

HALO_COMMIT = full.HALO_COMMIT
SOURCE_SHA = full.SOURCE_SHA
SHEETS_SHA = suite.SHEETS_SHA
RETENTION_SHA = suite.RETENTION_SHA
STAGE_SHA = "d48fdd9cfeb836270184220d38d82c9a05b9db1ac1b7bb60ba41136417128b03"
# SHA-256 over the five binary digests below, audited together against both suites.
AUDITED_RELEASE_SHA = "7424cac7d6ae117bbaede17fc9b52903a80f011ef79ec6bf6146b85a93680823"
ARMS = {arm.name: arm for arm in (full.CONTROL, full.G64_SUBPASS_L11)}
TOTALS = {full.CONTROL.name: 22_855_680, full.G64_SUBPASS_L11.name: 30_712_980}


def read_eval(sheets_path, retention_path, prompt):
    require(full.file_sha(retention_path) == RETENTION_SHA, "Frozen std_retention_200 differs")
    sheets = suite.load_sheets(sheets_path, prompt)
    retention = suite.general.load_dataset(retention_path)
    skills = Counter(row["skill"] for row in retention.values())
    require(skills == dict.fromkeys(suite.general.SKILLS, 50), "Expected 50 retention items per skill")
    require(sheets.keys().isdisjoint(retention), "Evaluation IDs overlap")
    return sheets, retention


def training_holdouts(sheets_path, retention_path, stage_sha):
    """Recheck supplied holdouts, or require the exact already-audited training-only release."""
    if sheets_path is None and retention_path is None:
        require(full.file_sha(suite.PROMPT) == suite.PROMPT_SHA, "Frozen system prompt differs")
        pins = (stage_sha, stage2.PAIRS_SHA, stage2.REHEARSAL_SHA, SHEETS_SHA, RETENTION_SHA)
        require(
            full.sha256(bytes.fromhex("".join(pins))) == AUDITED_RELEASE_SHA, "Unaudited release; supply both holdouts"
        )
        return {}, {}
    require(sheets_path and retention_path, "Supply both frozen evaluation files together")
    suite.verify_eval_inputs(sheets_path, retention_path, suite.PROMPT)
    return read_eval(sheets_path, retention_path, suite.PROMPT.read_text(encoding="utf8"))


def validate_stage(inputs, stage_sha, sheets, retention):
    require(full.sha256(inputs["stage_report.json"]) == stage_sha, "Training stage report digest differs")
    stage = json.loads(inputs["stage_report.json"])
    require(
        stage["ready"] is True and stage["sha256"] == {name: full.sha256(inputs[name]) for name in full.TRAIN_FILES},
        "Stage is not ready or training file digest differs",
    )
    pins, pack = stage["pins"], stage["halo"]
    if not sheets and not retention:
        for name, digest in ((suite.SHEETS_FILE, SHEETS_SHA), (suite.RETENTION_FILE, RETENTION_SHA)):
            audit = stage["holdouts"][name]
            require(audit["sha256"] == digest and audit["overlap"] == 0, f"Holdout receipt differs: {name}")
    require(
        (pins["model"], pins["model_revision"], pins["snapshot_sha256"], pins["halo_commit"], pins["prompt_sha256"])
        == (full.MODEL, full.REVISION, full.SNAPSHOT_SHA, full.STAGE_HALO_COMMIT, suite.PROMPT_SHA),
        "Training stage uses a different Mini, stager or system prompt",
    )
    require(
        pack["assistant_only"] is True
        and pack["packing_strategy"] == "bfd"
        and 0 < pack["max_full_tokens"] <= pack["max_seq_length"] == 12_288,
        "Expected a completion-only BFD stage capped at 12288 tokens",
    )
    rows = full.rows_from(inputs["train.jsonl"])
    ids = {row["id"] for row in rows}
    require(
        0 < len(rows) == len(ids) == pack["documents"] and ids.isdisjoint(sheets) and ids.isdisjoint(retention),
        "Invalid training IDs or training/evaluation overlap",
    )
    held_users = {
        m["content"] for row in (*sheets.values(), *retention.values()) for m in row["messages"] if m["role"] == "user"
    }
    require(
        not any(m["content"] in held_users for row in rows for m in row["messages"] if m["role"] == "user"),
        "Training contains a held-out prompt",
    )
    return rows, pack


def training_settings(arm):
    return {
        "epochs": 3,
        "max_seq_length": 12288,
        "grad_accum": 8,
        "learning_rate": 3e-5,
        "gate_lr_mult": 20 if arm.subpass_blap else 1,
        "alpha_lr_mult": 100 if arm.subpass_blap else 1,
        "warmup": 0.05,
        "lr_scheduler": "cosine",
        "train_seed": full.TRAIN_SEED,
    }


def control_norms(control):
    return {
        name: p.detach().float().norm().item()
        for name, p in control.named_parameters()
        if name.startswith(("irou.", "sink_offset", "sink_to_router."))
    }


def routing_summary(model):
    from halo.models.introspection.module_tree import backbone_with_layers  # noqa: PLC0415 -- training only

    summary = subpass_diagnostics(model)
    layers = backbone_with_layers(model.get_base_model()).layers
    for index, stats in summary["layers"].items():
        control = layers[index].loop_router_control.modules_to_save["default"]
        stats["control_l2"] = control_norms(control)
    return summary


def weight_evolution(model):
    """Cosines of effective BLAP up maps (all physical visits), per recurrent layer."""
    import torch  # noqa: PLC0415 -- training only

    from halo.models.introspection.module_tree import backbone_with_layers  # noqa: PLC0415 -- training only

    layers = backbone_with_layers(model.get_base_model()).layers
    alpha = next(
        (
            p.detach().tolist()
            for name, p in model.named_parameters()
            if p.requires_grad and name.endswith(".middle_pass_alpha")
        ),
        None,
    )
    stats = {}
    with torch.no_grad():
        for i in full.CORE:
            control = layers[i].loop_router_control.modules_to_save["default"]
            first, middle, last = control.slope_up.float().unbind()
            maps = {"P0": first, "P1a": middle}
            if control.subpass_slope_up is not None:
                b, c = control.subpass_slope_up.float().unbind()
                maps.update(P1b=middle + b.T, P1c=middle + c.T)
            maps["P2"] = last
            unit = torch.nn.functional.normalize(torch.stack(list(maps.values())).flatten(1))
            cosine = (unit @ unit.T).tolist()
            stats[i] = {
                "up_map_cosine": {
                    f"{a}:{b}": cosine[j][k] for j, a in enumerate(maps) for k, b in enumerate(maps) if j < k
                },
                "control_l2": control_norms(control),
            }
    return {"middle_pass_alpha": alpha, "layers": stats}


def train_adapter(base, tokenizer, arm, batches, plan, runtime, deadline, scratch, artifacts):
    model = full.fresh_adapter_view(base, arm, **runtime)
    actual = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require(actual == TOTALS[arm.name], f"{arm.name}: unexpected live trainables {actual}")

    def history(epoch, rows):
        artifacts.write(f"training/epoch-{epoch}.jsonl", full.jsonl_bytes(rows))
        with TemporaryDirectory(dir=scratch) as directory:
            full.save_adapter(model, tokenizer, Path(directory))
            artifacts.checkpoint(f"checkpoint-epoch-{epoch}", Path(directory))
            if epoch == plan["epochs"]:
                artifacts.checkpoint("adapter", Path(directory))

    def sample(epoch, step):
        if step % 10 == 0:
            record = {"epoch": epoch, "step": step, **weight_evolution(model)}
            artifacts.write("training/weight_evolution.jsonl", full.jsonl_bytes([record]), append=True)

    artifacts.write("training/weight_evolution.jsonl", b"")
    full.tune(model, batches, plan, deadline, history, on_step=sample)
    if arm.subpass_blap:
        artifacts.write("v5_routing_summary.json", full.json_bytes(routing_summary(model)))


def run_training(args, arm, rows, packed, pack, plan):
    """Train over the verified pack and write complete local adapter checkpoints."""
    import torch  # noqa: PLC0415 -- training only

    from competition.broadsheet.loop_adapter import load_pristine_base  # noqa: PLC0415 -- training only
    from halo.models.attention.selection import (  # noqa: PLC0415 -- training only
        effective_attn_implementation,
        is_document_isolating_attn_implementation,
    )
    from halo.models.introspection.context_window import resolve_model_context_window  # noqa: PLC0415 -- training only

    full.verify_training_gpu(torch.cuda)
    runtime = {"dtype": torch.bfloat16, "use_grouped_gemm": True}
    deadline, _ = full.relative_deadlines(args.ttl_seconds)
    with full.offline_base(args.cache_dir, fetch=args.fetch) as snapshot:
        if plan["parameter_counts"] is None:
            counts = full.parameter_counts(full.verify_snapshot(snapshot), arm)
            require(counts["total"] == TOTALS[arm.name], "Unexpected release geometry")
            plan["parameter_counts"] = counts
        base, tokenizer = load_pristine_base(
            full.MODEL, full.REVISION, device="cuda", attn_implementation="sdpa", **runtime
        )
        tokenizer.pad_token = "<|endoftext|>"
        require(
            plan["max_seq_length"] <= resolve_model_context_window(base, tokenizer)
            and is_document_isolating_attn_implementation(effective_attn_implementation(base.config)),
            "Invalid training context or packed attention backend",
        )
        batches = full.packed_examples(
            rows, tokenizer, base.config, base.generation_config, plan["max_seq_length"], pack, packed
        )
        artifacts = full.Artifacts(args.out_dir)
        artifacts.write("run.json", full.json_bytes(plan))
        with TemporaryDirectory(dir=args.scratch_dir) as scratch:
            started = monotonic()
            train_adapter(base, tokenizer, arm, batches, plan, runtime, deadline, Path(scratch), artifacts)
            elapsed = monotonic() - started
    artifacts.write("COMPLETE.json", full.json_bytes({"sha256": artifacts.hashes, "training_seconds": elapsed}))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--eval-only" in argv:
        return suite.main(argv)

    parser = argparse.ArgumentParser(
        epilog="Use --eval-only --help for single-model evaluation options.", description=__doc__
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", "--preflight", action="store_true", help="verify without loading model weights (default)"
    )
    mode.add_argument("--train", action="store_true", help="run SFT on an allocated local GPU")
    parser.add_argument("--arm", choices=ARMS, default=full.G64_SUBPASS_L11.name)
    parser.add_argument("--data-dir", type=Path, required=True, help="directory with the reviewed training stage")
    parser.add_argument("--stage-sha256", default=STAGE_SHA, help="approved stage report digest")
    parser.add_argument("--tersheet", "--tersheet-eval", type=Path)
    parser.add_argument("--retention", type=Path)
    parser.add_argument("--snapshot", type=Path, help="Mini metadata snapshot for the CPU preflight")
    parser.add_argument("--cache-dir", type=Path, help="external HF Hub cache")
    parser.add_argument("--fetch", action="store_true", help="fetch pinned Mini anonymously before training")
    parser.add_argument("--scratch-dir", type=Path, help="existing external directory for temporary adapter saves")
    parser.add_argument("--out-dir", type=Path, help="new output directory outside the checkout")
    parser.add_argument("--ttl-seconds", type=int, default=full.DEFAULT_TTL)
    args = parser.parse_args(argv)
    if args.train and (args.out_dir is None or args.scratch_dir is None or args.snapshot is not None):
        parser.error("--train requires --out-dir and --scratch-dir; use --cache-dir for its snapshot")
    if args.fetch and not args.train:
        parser.error("--fetch requires --train")
    for path in (args.out_dir, args.scratch_dir):
        if path is not None and any(
            path.resolve().is_relative_to(parent) for parent in (full.HALO, args.data_dir.resolve())
        ):
            parser.error("Output and scratch must be outside the submitted checkout and training input directory")
    if args.out_dir is not None and args.out_dir.exists():
        parser.error("--out-dir must be a new directory")
    if args.scratch_dir is not None and not args.scratch_dir.is_dir():
        parser.error("--scratch-dir must be an existing directory")

    try:
        full.relative_deadlines(args.ttl_seconds)
        full.verify_halo_source()
        sheets, retention = training_holdouts(args.tersheet, args.retention, args.stage_sha256)
        inputs = {name: (args.data_dir / name).read_bytes() for name in (*full.TRAIN_FILES, "stage_report.json")}
        rows, pack = validate_stage(inputs, args.stage_sha256, sheets, retention)
        packed = full.rows_from(inputs["packed_train.jsonl"])
        require(sum(full.packed_document_counts(packed).values()) == len(rows), "Packed training count differs")
        if args.stage_sha256 == STAGE_SHA:
            require(len(rows) == 538 and len(packed) == pack["packs"] == 321, "Frozen SFT stage dimensions differ")
        snapshot = args.snapshot or (
            args.cache_dir.expanduser() / full.SNAPSHOT_PATH if args.cache_dir else full.default_snapshot()
        )
        arm = ARMS[args.arm]
        # A cold-cache training run verifies all snapshot files after the anonymous fetch.
        counts = None if args.fetch else full.parameter_counts(full.verify_snapshot(snapshot), arm)
        if counts is not None:
            require(counts["total"] == TOTALS[arm.name], "Unexpected release geometry")
        plan = {
            **training_settings(arm),
            "arm": arm.name,
            "ttl_seconds": args.ttl_seconds,
            "halo_commit": HALO_COMMIT,
            "source_sha256": SOURCE_SHA,
            "model": full.MODEL,
            "model_revision": full.REVISION,
            "training_documents": len(rows),
            "holdout_check": "live" if sheets else AUDITED_RELEASE_SHA,
            "parameter_counts": counts,
            "input_sha256": {
                **{name: full.sha256(data) for name, data in inputs.items()},
                "eval_48.jsonl": SHEETS_SHA,
                "std_retention_200.jsonl": RETENTION_SHA,
                "v0.3.5.kos": suite.PROMPT_SHA,
            },
        }
        print(full.json_bytes(plan).decode(), end="", flush=True)
        if args.train:
            run_training(args, arm, rows, packed, pack, plan)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
