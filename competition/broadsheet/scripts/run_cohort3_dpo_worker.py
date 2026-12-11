# ruff: noqa: T201 -- CLI results
"""Train a local Stage-2 adapter, or verify the full recipe on CPU with --preflight."""

import argparse
import json
import math
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from competition.broadsheet.scripts import build_cohort3_stage2 as stage2
from competition.broadsheet.scripts import run_cohort3_train as cohort
from competition.broadsheet.scripts import run_tersheet_dpo as dpo
from competition.broadsheet.scripts import run_tersheet_v3_full as full
from competition.broadsheet.scripts.eval_cohort3_suite import PROMPT, PROMPT_SHA, SHEETS_SHA
from competition.broadsheet.scripts.run_tersheet_v3_full import require

PARENT_SHA = "0b11a1bda6d4c045d73f272a3be227edcb4d8481f11ce872b224cecff48f210d"
PARENT_FILES = {
    "adapter_config.json": "adapter_config_sha256",
    "adapter_model.safetensors": "adapter_weights_sha256",
}
GRAD_ACCUM = 4
STAGE2_TTL = 5100


def verify_parent(path, arm, digest):
    """Verify the parent design and the adapter files it binds."""
    payload = (path / "router_design.json").read_bytes()
    require(full.sha256(payload) == digest, "Parent router_design.json SHA-256 mismatch")
    design = json.loads(payload)
    require(design["schema"] == (5 if arm.subpass_blap else 2), f"Wrong parent schema for {arm.name}")
    require(
        (design["base_model"], design["base_revision"], design["dtype"], design["use_grouped_gemm"])
        == (full.MODEL, full.REVISION, "bfloat16", True),
        "Expected verified Cohort-3 bf16 grouped-GEMM parent",
    )
    for file, key in PARENT_FILES.items():
        require(full.file_sha(path / file) == design[key], f"Parent SHA-256 mismatch: {file}")
    receipt = path.parent / "COMPLETE.json"
    if receipt.is_file():
        recorded = json.loads(receipt.read_bytes())["sha256"].get(f"{path.name}/router_design.json")
        require(recorded == digest, "Parent receipt differs from approved digest")
    return design


def train_worker(parent, arm, snapshot, pairs, rehearsal, rows, plan, scratch, artifacts, deadline):
    import torch  # noqa: PLC0415 -- GPU training

    from competition.broadsheet.loop_adapter import load_pristine_base  # noqa: PLC0415
    from halo.models.attention.selection import INKLING2_RELATIVE_FLEX, effective_attn_implementation  # noqa: PLC0415
    from halo.models.introspection.context_window import resolve_model_context_window  # noqa: PLC0415

    require(torch.cuda.device_count() == 1 and "H200" in torch.cuda.get_device_name(), "Expected exactly one H200")
    runtime = {"dtype": torch.bfloat16, "use_grouped_gemm": True}
    with full.offline_base(snapshot.parents[2]):
        base, tokenizer = load_pristine_base(
            full.MODEL, full.REVISION, device="cuda", attn_implementation="sdpa", **runtime
        )
    require(
        effective_attn_implementation(base.config) == INKLING2_RELATIVE_FLEX
        and resolve_model_context_window(base, tokenizer) >= dpo.CAP,
        "Invalid attention backend or training context",
    )
    tokenizer.pad_token = "<|endoftext|>"
    model = full.resume_adapter_view(base, arm, parent, **runtime)
    torch.manual_seed(full.TRAIN_SEED)
    torch.cuda.reset_peak_memory_stats()
    dpo.train(model, tokenizer, pairs, rehearsal, rows, plan, scratch, artifacts, deadline)
    return {
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", default=full.G64_SUBPASS_L11.name, choices=cohort.ARMS)
    parser.add_argument("--parent-adapter-dir", type=Path, required=True)
    parser.add_argument(
        "--parent-sha256", default=PARENT_SHA, help="Override with an explicitly approved parent digest"
    )
    parser.add_argument("--sft-stage-dir", type=Path, required=True, help="Frozen 538-row SFT stage")
    parser.add_argument("--pairs-jsonl", type=Path, required=True)
    parser.add_argument("--rehearsal-jsonl", type=Path, required=True)
    parser.add_argument("--tersheet-eval", type=Path, required=True)
    parser.add_argument("--retention", type=Path, required=True)
    parser.add_argument(
        "--snapshot", type=Path, required=True, help="Pinned Mini snapshot; training uses the HF layout"
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Fresh output directory outside the checkout")
    parser.add_argument(
        "--scratch-dir", type=Path, required=True, help="Existing scratch directory outside the checkout"
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--beta", type=float, default=dpo.BETA)
    parser.add_argument("--rehearsal-weight", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--gate-lr-mult", type=float, default=1)
    parser.add_argument("--alpha-lr-mult", type=float, default=1)
    parser.add_argument("--ttl-seconds", type=int, default=STAGE2_TTL)
    parser.add_argument("--preflight", "--dry-run", action="store_true")
    args = parser.parse_args(argv)
    deadline, hard = full.relative_deadlines(args.ttl_seconds)
    require(
        args.epochs > 0
        and 0 < args.beta < math.inf
        and 0 < args.lr < math.inf
        and all(
            0 <= value < math.inf
            for value in (args.lr * args.gate_lr_mult, args.lr * args.alpha_lr_mult, args.rehearsal_weight)
        ),
        "Invalid DPO settings",
    )
    require(re.fullmatch(r"[0-9a-f]{64}", args.parent_sha256), "Expected a full lowercase parent SHA-256")
    arm = cohort.ARMS[args.arm]
    parent = args.parent_adapter_dir.resolve(strict=True)
    snapshot = args.snapshot.resolve(strict=True)
    scratch_root = args.scratch_dir.resolve(strict=True)
    output = args.out_dir.resolve()
    require(
        not args.out_dir.is_symlink()
        and not output.exists()
        and all(
            not output.is_relative_to(path) for path in (full.HALO, parent, snapshot, args.sft_stage_dir.resolve())
        ),
        "Use a fresh output directory outside the checkout and inputs",
    )
    require(
        scratch_root.is_dir()
        and all(
            not scratch_root.is_relative_to(path)
            for path in (full.HALO, parent, snapshot, args.sft_stage_dir.resolve())
        ),
        "Use an existing scratch directory outside the checkout and inputs",
    )
    require(
        args.preflight or snapshot.parts[-len(full.SNAPSHOT_PATH.parts) :] == full.SNAPSHOT_PATH.parts,
        "Training requires the pinned snapshot under its HF cache directory",
    )
    full.verify_halo_source()
    design = verify_parent(parent, arm, args.parent_sha256)
    pairs = full.rows_from(stage2.pinned_payload(args.pairs_jsonl, stage2.PAIRS_SHA, stage2.PAIR_COUNT))
    replay = full.rows_from(stage2.pinned_payload(args.rehearsal_jsonl, stage2.REHEARSAL_SHA, stage2.REHEARSAL_COUNT))
    sheets_payload = stage2.pinned_payload(args.tersheet_eval, SHEETS_SHA, 48)
    retention_payload = stage2.pinned_payload(args.retention, cohort.RETENTION_SHA, 200)
    stage2.verify_disjoint(pairs, replay, full.rows_from(sheets_payload), full.rows_from(retention_payload))
    prompt = PROMPT.read_bytes()
    require(full.sha256(prompt) == PROMPT_SHA, "Frozen system prompt differs")
    sheets, retention = cohort.read_eval(args.tersheet_eval, args.retention, prompt.decode())
    stage = {name: (args.sft_stage_dir / name).read_bytes() for name in ("stage_report.json", *full.TRAIN_FILES)}
    _, packing = cohort.validate_stage(stage, cohort.STAGE_SHA, sheets, retention)
    config = full.verify_snapshot(snapshot)

    from transformers import AutoTokenizer  # noqa: PLC0415 -- CPU encoding

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    encoded_pairs = dpo.encode_pairs(tokenizer, pairs)
    rehearsal = dpo.encode_rehearsal(tokenizer, replay)
    plan = {
        "arm": arm.name,
        "parent_sha256": args.parent_sha256,
        "parent_config_sha256": design["adapter_config_sha256"],
        "parent_weights_sha256": design["adapter_weights_sha256"],
        "halo_commit": full.HALO_COMMIT,
        "halo_source_sha256": full.SOURCE_SHA,
        "model": full.MODEL,
        "revision": full.REVISION,
        "snapshot_sha256": full.SNAPSHOT_SHA,
        "parameter_counts": full.parameter_counts(config, arm),
        "epochs": args.epochs,
        "beta": args.beta,
        "chosen_nll_weight": dpo.CHOSEN_NLL,
        "learning_rate": args.lr,
        "gate_lr_mult": args.gate_lr_mult,
        "alpha_lr_mult": args.alpha_lr_mult,
        "rehearsal_nll_weight": args.rehearsal_weight,
        "seed": full.TRAIN_SEED,
        "grad_accum": GRAD_ACCUM,
        "steps_per_epoch": math.ceil(len(pairs) / GRAD_ACCUM),
        "pairs": len(pairs),
        "preference_sides": sum(len(pair) for pair in encoded_pairs),
        "pair_weight_sum": sum(dpo.pair_weight(row) for row in pairs),
        "rehearsal_rows": len(rehearsal),
        "longest_side": max(len(side.ids) for pair in encoded_pairs for side in pair),
        "longest_rehearsal": max(len(side.ids) for side in rehearsal),
        "rehearsal_target_tokens": sum(len(side.targets) for side in rehearsal),
        "max_seq_length": dpo.CAP,
        "sft_stage_documents": packing["documents"],
        "ttl_seconds": args.ttl_seconds,
        "input_sha256": {
            "pairs": stage2.PAIRS_SHA,
            "rehearsal": stage2.REHEARSAL_SHA,
            "eval_48": SHEETS_SHA,
            "std_retention_200": cohort.RETENTION_SHA,
            "system_prompt": PROMPT_SHA,
            "sft_stage_report": cohort.STAGE_SHA,
            **{f"sft_{name}": full.sha256(stage[name]) for name in full.TRAIN_FILES},
        },
    }
    print(full.json_bytes(plan).decode(), end="", flush=True)
    if args.preflight:
        return

    with TemporaryDirectory(dir=scratch_root) as directory:
        scratch = Path(directory)
        local_parent = scratch / "parent"
        local_parent.mkdir()
        for name in ("router_design.json", *PARENT_FILES):
            shutil.copyfile(parent / name, local_parent / name)
        verify_parent(local_parent, arm, args.parent_sha256)
        full.check_deadline(deadline)
        artifacts = full.Artifacts(output)
        artifacts.write("run.json", full.json_bytes(plan))
        memory = train_worker(
            local_parent, arm, snapshot, encoded_pairs, rehearsal, pairs, plan, scratch, artifacts, deadline
        )
        history = [
            row
            for epoch in range(1, args.epochs + 1)
            for row in full.rows_from((output / f"dpo_history_epoch_{epoch}.jsonl").read_bytes())
        ]
        artifacts.write("dpo_metrics.json", full.json_bytes({**memory, "steps": history}))
        for name, digest in artifacts.hashes.items():
            require(full.file_sha(output / name) == digest, f"Published artifact differs: {name}")
        full.check_deadline(hard)
        artifacts.write("COMPLETE.json", full.json_bytes({"sha256": artifacts.hashes}))


if __name__ == "__main__":
    main()
