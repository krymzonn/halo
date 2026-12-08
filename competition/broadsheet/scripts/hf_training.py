"""Resolve Broadsheet recipes, run the checkout's trainer, and persist each completed save."""

import hashlib
import json
import math
import os
import runpy
import subprocess
import sys
import tarfile
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from competition.broadsheet.scripts.dataset_pipeline.common import canonical_json, prompt_for
from competition.broadsheet.scripts.hf_artifacts import (
    DATA_REVISION,
    MODEL,
    REVISION,
    SEALED,
    checkpoint_source,
    file_sha256,
    job_metadata,
    materialize_checkpoint,
    publish_files,
    run_dir,
    verified_manifest,
)

ROOT = Path(__file__).resolve().parents[3]
SFT_ARMS = {
    "B": "B",
    "B_untied": "B",
    "C": "C",
    "C_tied": "C_tied",
    "C_untied": "C_untied",
    "D_untied": "D",
    "E_blap": "E_blap",
    "E_blap_m2": "E_blap_m2",
}
_BLAP_RECIPE_FIELDS = ("blap_rank", "blap_late_rank", "blap_late_layers")
_SFT_FIELDS = frozenset(
    {
        "conversation_field",
        "tools_field",
        "assistant_message_template",
        "train_on_completions_only",
        "train_on_last_assistant_only",
        "packing",
        "padding_free",
        "max_length",
    }
)
_RESUME_FILES = ("optimizer.pt", "rng_state.pth", "scheduler.pt", "trainer_state.json")


def _checkpoint_manifest(parent, *, verify=False):
    if verify:
        from halo.checkpoint.loop_routing import read_loop_routing_manifest  # noqa: PLC0415 -- worker image only

        return read_loop_routing_manifest(str(parent))
    sidecar = parent / "router_design.json"
    return json.loads(sidecar.read_bytes()) if sidecar.is_file() else None


def _checkpoint_design(parent, manifest):
    if manifest is None:
        return "B", {}
    schema = manifest.get("schema")
    repeated = schema == 4
    by_design = {
        ("off", True, False): "B_untied",
        ("pass_bias", False, False): "C",
        ("pass_bias", False, True): "C_tied",
        ("pass_bias", True, False): "C_untied",
        ("message_readout", True, False): "D_untied",
        ("blap", True, False): "E_blap",
        ("blap_message_readout", True, False): "E_blap_m2",
    }
    if repeated:
        by_design["off", False, False] = "B"
    arm = by_design.get((manifest["router_mode"], manifest["untied_loop_attn_lora"], manifest["tied_pass_control"]))
    if not arm:
        raise ValueError("Parent checkpoint is outside the Broadsheet SFT ladder")
    blap = arm in ("E_blap", "E_blap_m2")
    supported = (2, 3, 4) if blap else (1, 4)
    if (
        type(schema) is not int
        or schema not in supported
        or manifest.get("halo_implementation") != f"halo-inkling2-loop-routing-v{schema}"
    ):
        raise ValueError(f"Unsupported router design schema for {arm} in {parent}")
    inherited = _BLAP_RECIPE_FIELDS if blap else ()
    if arm in ("D_untied", "E_blap_m2"):
        inherited = (*inherited, "message_readout_layers")
    if not all(key in manifest for key in inherited) or (blap and "blap_layers" not in manifest):
        raise ValueError(f"Incomplete router design for {arm} in {parent}")
    fields = {key: manifest[key] for key in inherited}
    if repeated:
        repeats = manifest.get("middle_pass_repeats")
        if type(repeats) is not int or repeats <= 1:
            raise ValueError(f"Invalid middle_pass_repeats for {arm} in {parent}")
        fields["middle_pass_repeats"] = repeats
        if manifest["router_mode"] == "off":
            fields["lora_modules_to_save"] = ["mlp.gate", "loop_router_control"]
    if blap and schema >= 3:
        if any(type(manifest.get(name)) is not bool for name in ("irou", "sink17")):
            raise ValueError(f"Incomplete BLAP controls for {arm} in {parent}")
        controls = [name for name in ("irou", "sink17") if manifest[name]]
        if controls:
            # These are the three BLAP presets exposed by ModelArguments; iRou has a fixed width there.
            if arm != "E_blap" or ("irou" in controls and manifest.get("irou_dim") != 64):
                raise ValueError(f"Parent BLAP controls have no matching training preset in {parent}")
            fields["inkling2_loop_router"] = "_".join(["blap", *controls])
    return arm, fields


def _recipe(args, arm, work, yaml, *, parent_fields):
    offline = args.command == "offline"
    template = ROOT / "competition/configs" / f"inkling2-{SFT_ARMS[arm]}.yaml"
    recipe = yaml.load(template)
    if arm == "B_untied":
        recipe["untied_loop_attn_lora"] = True
    recipe["dataset"] = [str(work / "scored.jsonl")] if offline else str(work / "sft")
    recipe["include_num_input_tokens_seen"] = "all"
    recipe["save_only_model"] = False
    overrides = {
        "output_dir": str(work / (args.candidate if offline else f"sft-{arm}")),
        "report_to": "none",
        "push_to_hub": False,
    }
    for key in ("eval_steps", "save_steps"):
        recipe.pop(key, None)
    if not offline:
        overrides.update(
            seed=args.seed,
            data_seed=args.seed,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            save_strategy="epoch",
            eval_strategy="epoch",
            save_total_limit=3,
        )
        if args.max_steps > 0:
            interval = min(20, args.max_steps)
            overrides.update(save_strategy="steps", eval_strategy="steps", save_steps=interval, eval_steps=interval)
        if arm == "B_untied":
            overrides["untied_loop_attn_lora"] = True
        if args.lr is not None:
            overrides["learning_rate"] = args.lr
            if "loop_router_control_lr" in recipe:
                overrides["loop_router_control_lr"] = args.lr
        if args.lr_scheduler is not None:
            overrides["lr_scheduler_type"] = args.lr_scheduler
        if args.warmup_ratio is not None:
            # Halo interprets values >= 1 as step counts; it rounds a fractional warm-up up.
            overrides["warmup_steps"] = min(args.warmup_ratio, math.nextafter(1.0, 0.0))
        return {**recipe, **overrides}, overrides

    recipe.update(parent_fields)
    for key in _SFT_FIELDS:
        recipe.pop(key, None)
    overrides["initial_adapter_dir"] = str(work / "parent")
    recipe.update(
        loss_type="dapo",
        advantage_method="quantile_norm",
        kl_beta=0.0,
        drop_degenerate_groups=True,
        test_size=0.1,
        max_prompt_length=3072,
        max_completion_length=3072,
        learning_rate=5e-6,
        max_steps=-1,
        num_train_epochs=1,
        save_strategy="epoch",
        eval_strategy="epoch",
        save_total_limit=3,
    )
    if "loop_router_control_lr" in recipe:
        recipe["loop_router_control_lr"] = recipe["learning_rate"]
    custom = yaml.load(args.config) if args.config is not None else {}
    if not isinstance(custom, dict):
        raise ValueError("--config must hold a mapping of offline GRPO fields")
    fixed = {
        "model_name_or_path",
        "model_revision",
        "text_only_model",
        "attn_implementation",
        "expert_parallel_size",
        "use_grouped_gemm",
        "frozen_quantized_experts",
        "bf16",
        "bf16_optimizer",
        "use_peft",
        "merge_expert_lora_on_save",
        "inkling2_loop_router",
        "middle_pass_repeats",
        "untied_loop_attn_lora",
        "tied_pass_control",
        "message_readout_layers",
        *_BLAP_RECIPE_FIELDS,
        "reasoning_effort_field",
        "pad_token",
        "chat_template",
        "force_chat_template",
        "added_special_tokens",
        "eos_token",
    }
    fixed.update(k for k in recipe if k.startswith("lora_"))
    for key in fixed & custom.keys():
        if custom[key] != recipe.get(key, 1 if key == "middle_pass_repeats" else None):
            raise ValueError(f"--config {key} disagrees with parent recipe")
    if custom.get("resume_from_checkpoint") or custom.keys() & _SFT_FIELDS:
        raise ValueError("--config must describe a fresh offline round without SFT fields")
    if custom.get("hub_token"):
        raise ValueError("Do not put credentials in a persisted training recipe")
    managed = {key: recipe[key] for key in ("dataset", "include_num_input_tokens_seen", "save_only_model")}
    recipe.update(custom, **managed, **overrides)
    if recipe.get("save_strategy") not in {"epoch", "steps"}:
        raise ValueError("Offline persistence requires save_strategy: epoch or steps")
    for key in ("max_prompt_length", "max_completion_length"):
        if type(recipe.get(key)) is not int or recipe[key] <= 0:
            raise ValueError(f"Offline {key} must be a positive integer")
    if not isinstance(recipe["test_size"], (float, int)) or not 0 < recipe["test_size"] < 1:
        raise ValueError("Offline test_size must split prompt groups between training and validation")
    return recipe, overrides


def _scored_groups(data, sealed):
    allowed = {}
    filename, expected = SEALED["grpo"]
    source = (sealed / filename).read_bytes()
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError(f"{sealed / filename} does not match the pinned GRPO split")
    for line in source.splitlines():
        item = json.loads(line)
        allowed[canonical_json(prompt_for(item["mode"], item["source"]))] = item["id"]
    seen = set()
    for number, line in enumerate(data.splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Scored row {number}: expected one object per prompt")
        prompt = canonical_json(row.get("prompt"))
        if prompt not in allowed or prompt in seen or row.get("id", allowed[prompt]) != allowed[prompt]:
            raise ValueError(f"Scored row {number}: duplicate prompt or not a grpo training prompt")
        seen.add(prompt)
        completions, rewards = row.get("completions"), row.get("rewards")
        if (
            not isinstance(completions, list)
            or not isinstance(rewards, list)
            or len(completions) != 6
            or len(rewards) != 6
        ):
            raise ValueError(f"Scored row {number}: expected six aligned completions and rewards")
        for completion, reward in zip(completions, rewards, strict=True):
            if (
                not isinstance(completion, list)
                or len(completion) != 1
                or not isinstance(completion[0], dict)
                or completion[0].get("role") != "assistant"
                or not isinstance(completion[0].get("content"), str)
                or type(reward) not in (int, float)
                or not math.isfinite(reward)
            ):
                raise ValueError(f"Scored row {number}: expected a text assistant message and finite numeric reward")
        if row.get("reasoning_effort", "none") != "none":
            raise ValueError(f"Scored row {number}: expected reasoning_effort=none")
        yield {
            "id": allowed[prompt],
            "prompt": row["prompt"],
            "completions": completions,
            "rewards": rewards,
            "reasoning_effort": "none",
        }


def _stage_scored(args, work, recipe):
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig  # noqa: PLC0415 -- image only

    from halo.data.pipeline.prompt_completion import tokenize_prompt_completions  # noqa: PLC0415
    from halo.data.sources.loading import load_dataset_from_source, split_train_test  # noqa: PLC0415
    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415
    from scripts.training.grpo.offline import render_offline_grpo_row  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(work / "parent", local_files_only=True)
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    generation = GenerationConfig.from_pretrained(MODEL, revision=REVISION)
    ends = resolve_eos_token_ids(tokenizer, config, generation)
    data = args.scored.read_bytes()
    scored_digest = hashlib.sha256(data).hexdigest()
    marker = args.scored.parent / "manifest.json"
    if marker.is_file():
        files = json.loads(marker.read_bytes())["files"]
        if files.get(args.scored.name) != {"bytes": len(data), "sha256": scored_digest}:
            raise ValueError(f"Scored pool does not match {marker}")
    groups = list(_scored_groups(data, args.sealed_dir))
    if not groups or not any(len(set(row["rewards"])) > 1 for row in groups):
        raise ValueError("Scored pool has no non-degenerate groups")
    local = work / "scored.jsonl"
    with local.open("x", encoding="utf-8") as stream:
        for row in groups:
            rendered = render_offline_grpo_row(dict(row), tokenizer, None, "reasoning_effort")
            prompt, completions = tokenize_prompt_completions(
                rendered["prompt"],
                rendered["completions"],
                tokenizer,
                max_prompt_length=None,
                max_completion_length=None,
                truncation_mode="keep_end",
                joint_boundary=False,
                eos_token_ids=ends,
            )
            if len(prompt) > recipe["max_prompt_length"] or any(
                len(c) > recipe["max_completion_length"] for c in completions
            ):
                raise ValueError(f"Offline token caps would truncate scored group {row['id']!r}")
            stream.write(canonical_json(row) + "\n")
    source = load_dataset_from_source(str(local))
    splits = split_train_test(source["train"], recipe["test_size"])
    split_ids = {}
    for name, split in splits.items():
        if not any(len(set(rewards)) > 1 for rewards in split["rewards"]):
            raise ValueError(f"Offline {name} split has no non-degenerate groups")
        split_ids[name] = list(split["id"])
    return {
        "scored_sha256": scored_digest,
        "normalized_scored_sha256": file_sha256(local),
        "split_prompt_ids": split_ids,
    }


def _verify_checkpoint(path, arm=None, *, resume):
    required = ["adapter_config.json", "tokenizer_config.json"]
    if resume:
        required.extend(_RESUME_FILES)
    missing = [key for key in required if not (path / key).is_file() or not (path / key).stat().st_size]
    if missing:
        raise ValueError(f"Incomplete checkpoint {path}: missing {missing}")
    if arm is not None and _checkpoint_design(path, _checkpoint_manifest(path))[0] != arm:
        raise ValueError(f"Saved router design disagrees with {arm}")
    config = json.loads((path / "adapter_config.json").read_bytes())
    if (config.get("base_model_name_or_path"), config.get("revision"), config.get("peft_type")) != (
        MODEL,
        REVISION,
        "LORA",
    ):
        raise ValueError(f"Saved adapter is not LoRA on {MODEL}@{REVISION}")
    for weight_name in ("adapter_model.safetensors", "adapter_model.bin"):
        weights = path / weight_name
        if weights.is_file() and weights.stat().st_size:
            return weights
    raise ValueError(f"Incomplete adapter: no weights in {path}")


def _recover(destination, output, recipe, identity, arm, yaml):
    """Return (finished, resume checkpoint); only a checksummed publication is eligible."""
    if destination.exists() and not destination.is_dir():
        raise FileExistsError(f"Expected a training artifact directory: {destination}")
    final = (destination / "manifest.json").is_file()
    source = destination
    if not final:
        steps = (
            (int(p.name.removeprefix("checkpoint-")), p)
            for p in destination.glob("checkpoint-*")
            if p.name.removeprefix("checkpoint-").isdigit() and (p / "manifest.json").is_file()
        )
        _, source = max(steps, default=(0, None))
        if source is None:
            return False, None
    record = verified_manifest(source)
    files, saved = record["files"], record["metadata"]
    if not {"checkpoint.tar", "resolved.yaml", "trainer_state.json"} <= files.keys():
        raise ValueError(f"Incomplete training bundle: {source}")
    # These four fields are worker-owned scratch paths. The mounted inputs are compared by content below.
    local_paths = {"dataset", "output_dir", "initial_adapter_dir", "resume_from_checkpoint"}
    previous = yaml.load(source / "resolved.yaml")
    previous_settings = {k: v for k, v in previous.items() if k not in local_paths}
    settings = {k: v for k, v in recipe.items() if k not in local_paths}
    if previous_settings != settings or any(k not in saved or saved[k] != v for k, v in identity.items()):
        raise ValueError(f"Training recipe or provenance differs from {source}; use a new run")
    state = json.loads((source / "trainer_state.json").read_bytes())
    step = state["global_step"]
    if not (0 < step <= state["max_steps"] and step == saved["global_step"]):
        raise ValueError(f"Invalid training step in {source}")
    if recipe["max_steps"] > 0 and recipe["max_steps"] != state["max_steps"]:
        raise ValueError(f"Saved training horizon disagrees with max_steps in {source}")
    if not final and source.name != f"checkpoint-{step}":
        raise ValueError(f"Trainer state does not match step directory {source}")
    if final and step != state["max_steps"]:
        raise ValueError(f"Final bundle was published before training finished: {source}")
    if step == state["max_steps"]:
        if not final:
            publish_files(destination, {name: source / name for name in files}, saved)
        return True, None
    checkpoint = materialize_checkpoint(source, output / source.name)
    _verify_checkpoint(checkpoint, arm, resume=True)
    if file_sha256(checkpoint / "trainer_state.json") != files["trainer_state.json"]["sha256"]:
        raise ValueError(f"Archived trainer state disagrees with {source}")
    return False, checkpoint


def _run_with_saves(command, resolved, destination, metadata, arm, started):
    import torch  # noqa: PLC0415 -- image only

    from halo.entrypoints import script  # noqa: PLC0415

    run_trainer = script.run_trainer
    log_tee = script.install_log_tee
    work = resolved.parent
    files = {"resolved.yaml": resolved}
    saved = {}

    def persist(trainer, trial):
        state = trainer.state
        checkpoint = Path(trainer._get_output_dir(trial=trial)) / f"checkpoint-{state.global_step}"
        _verify_checkpoint(checkpoint, arm, resume=True)
        on_disk = json.loads((checkpoint / "trainer_state.json").read_bytes())
        if on_disk["global_step"] != state.global_step:
            raise ValueError(f"Checkpoint step mismatch at {checkpoint}")
        archive = work / "checkpoint.tar"
        with tarfile.open(archive, "w", dereference=True) as output:
            output.add(checkpoint, arcname=checkpoint.name)
        # Persist only numeric trainer metrics; arbitrary console lines can contain prompts or credentials.
        logs = [{k: v for k, v in row.items() if type(v) in (float, int)} for row in on_disk["log_history"]]
        log_path = work / "metrics.jsonl"
        log_path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in logs))
        counters = {
            key: next((row[key] for row in reversed(logs) if key in row), None)
            for key in ("num_unmasked_output_tokens_seen", "num_attended_tokens_seen")
        }
        files.update(
            {
                "checkpoint.tar": archive,
                "metrics.jsonl": log_path,
                "trainer_state.json": checkpoint / "trainer_state.json",
            }
        )
        saved.update(
            global_step=state.global_step,
            epoch=state.epoch,
            num_input_tokens_seen=state.num_input_tokens_seen,
            **counters,
            duration_seconds=monotonic() - started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        publish_files(destination / checkpoint.name, files, {**metadata, **saved})

    def train_and_persist(trainer, *args, **kwargs):
        rotate = trainer._rotate_checkpoints_after_sidecars

        def persist_before_rotation(trial):
            persist(trainer, trial)
            rotate(trial)

        with patch.object(trainer, "_rotate_checkpoints_after_sidecars", persist_before_rotation):
            run_trainer(trainer, *args, **kwargs)
        if (
            not saved
            or saved["global_step"] != trainer.state.max_steps
            or trainer.state.global_step != saved["global_step"]
        ):
            raise RuntimeError("Training ended without a complete final checkpoint")

    # The offline initializer requires an empty output_dir *after* parse_script_args has installed the log tee.
    with (
        patch.object(script, "install_log_tee", lambda output_dir: log_tee(str(work))),
        patch.object(script, "run_trainer", train_and_persist),
        patch.object(sys, "argv", command[1:]),
    ):
        runpy.run_path(command[1], run_name="__main__")
    if not saved:
        raise RuntimeError("No trainer checkpoint was published")
    publish_files(destination, files, {**metadata, **saved, "duration_seconds": monotonic() - started})


def train(args):
    """Run a fresh single-rank SFT arm or offline round; dry-run prints the recipe and argument arrays."""
    from ruamel.yaml import YAML  # noqa: PLC0415 -- required only when resolving training YAML

    started = monotonic()
    offline = args.command == "offline"
    name = args.candidate if offline else args.arm
    destination = run_dir(args) / args.command / name
    other_phase = "sft" if offline else "offline"
    if name == "base" or (offline and name == args.arm) or (run_dir(args) / other_phase / name).exists():
        raise ValueError(f"Checkpoint name {name!r} would collide with another policy in this run")
    if os.getenv("MODEL", MODEL) != MODEL or os.getenv("MODEL_SHA", REVISION) != REVISION:
        raise ValueError(f"HF worker must use {MODEL}@{REVISION}")
    work = args.work_dir.resolve()
    control_dir = work / "recipes" / args.command / name
    resolved = control_dir / "resolved.yaml"
    script_path = ROOT / "scripts/training" / ("grpo/offline.py" if offline else "sft.py")
    warm = ["hf", "download", MODEL, "--revision", REVISION]
    stage = [
        sys.executable,
        str(ROOT / "competition/broadsheet/scripts/stage_sft.py"),
        "--source",
        str(args.sealed_dir),
        "--output",
        str(work / "sft"),
    ]
    output = work / (name if offline else f"sft-{name}")
    inputs = {work / "parent", work / "scored.jsonl"} if offline else {work / "sft"}
    if output in inputs or output in control_dir.parents or (offline and output.resolve() == args.scored.resolve()):
        raise ValueError("Parent, data, recipe and training output paths must be disjoint")
    arm = args.arm
    parent_fields = {}
    metadata = {
        "run": args.run,
        "phase": args.command,
        "arm": name,
        "model": MODEL,
        "model_revision": REVISION,
        **job_metadata(),
    }
    final = (destination / "manifest.json").is_file()
    if not args.dry_run and not final:
        for path in (output, control_dir, *inputs):
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Training requires a fresh path: {path}")
    preview_template = (
        offline
        and args.dry_run
        and arm in SFT_ARMS
        and not Path(arm).exists()
        and not any((run_dir(args) / phase / arm).exists() for phase in ("sft", "offline"))
    )
    if offline and not preview_template:
        source = checkpoint_source(args, args.arm)
        if source.resolve().is_relative_to(output.resolve()) or output.resolve().is_relative_to(source.resolve()):
            raise ValueError("Offline parent checkpoint and output must be disjoint")
        with TemporaryDirectory() as tmp:
            inspect_only = args.dry_run or final
            parent = source
            if not (inspect_only and (parent / "adapter_config.json").is_file()):
                parent = materialize_checkpoint(source, (Path(tmp) if inspect_only else work) / "parent")
            manifest = _checkpoint_manifest(parent, verify=not args.dry_run)
            actual, parent_fields = _checkpoint_design(parent, manifest)
            if not args.dry_run:
                weights = _verify_checkpoint(parent, resume=False)
                hashes = {}
                if manifest is not None:
                    hashes["adapter_config.json"] = manifest["adapter_config_sha256"]
                    hashes[weights.name] = manifest["adapter_weights_sha256"]
                for path in parent.rglob("*"):
                    name_in_checkpoint = path.relative_to(parent).as_posix()
                    if path.is_file() and name_in_checkpoint not in hashes:
                        hashes[name_in_checkpoint] = file_sha256(path)
                metadata.update(
                    parent=str(source),
                    parent_arm=actual,
                    parent_adapter_sha256=hashes[weights.name],
                    parent_checkpoint_sha256=hashlib.sha256(canonical_json(hashes).encode()).hexdigest(),
                    scored_sha256=file_sha256(args.scored),
                )
        if args.arm in SFT_ARMS and actual != args.arm:
            raise ValueError(f"{args.arm} checkpoint has design {actual}")
        arm = actual
    yaml = YAML(typ="safe")
    yaml.default_flow_style = False
    recipe, overrides = _recipe(args, arm, work, yaml, parent_fields=parent_fields)
    metadata["data_revision"] = DATA_REVISION
    if not args.dry_run:
        if not offline:
            from competition.broadsheet.scripts.stage_sft import DIGESTS  # noqa: PLC0415 -- datasets in worker image

            if any(file_sha256(args.sealed_dir / key) != digest for key, digest in DIGESTS.items()):
                raise ValueError("Sealed SFT inputs do not match the pinned dataset")
            metadata["sft_source_sha256"] = DIGESTS
        identity = {k: v for k, v in metadata.items() if k not in {"job_id", "parent"}}
        finished, resume = _recover(destination, output, recipe, identity, arm, yaml)
        if finished:
            return
        if resume is not None:
            for values in (recipe, overrides):
                values.pop("initial_adapter_dir", None)
                values["resume_from_checkpoint"] = str(resume)
    command = [sys.executable, str(script_path), str(resolved)]
    for key, value in overrides.items():
        command.append(f"--{key}={str(value).lower() if isinstance(value, bool) else value}")
    rendered = StringIO()
    yaml.dump(recipe, rendered)
    if args.dry_run:
        for argv in [command] if offline else [warm, stage, command]:
            print(json.dumps(argv))  # noqa: T201
        print("---\n" + rendered.getvalue(), end="")  # noqa: T201
        return

    control_dir.mkdir(parents=True)
    resolved.write_text(rendered.getvalue())
    metadata["command"] = command
    if offline:
        scored = _stage_scored(args, work, recipe)
        if scored["scored_sha256"] != metadata["scored_sha256"]:
            raise ValueError("Scored pool changed while staging the round")
        metadata.update(scored)
    else:
        subprocess.run(warm, cwd=ROOT, check=True)
        subprocess.run(stage, cwd=ROOT, check=True)
    _run_with_saves(command, resolved, destination, metadata, arm, started)
