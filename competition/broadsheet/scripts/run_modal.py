"""Run Broadsheet CPU tests or single-H200 SFT against the local Halo checkout."""

import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

WORKSPACE = Path("/workspace")
ROOT = Path("/mnt/halo")
STAGER = WORKSPACE / "competition/broadsheet/scripts/stage_sft.py"
CPU_TESTS = (
    "tests/test_inkling2_loop_routing.py",
    "tests/cpu/models/test_inkling2_loop.py",
    "tests/cpu/models/test_inkling2_loop_stock_parity.py",
    "tests/cpu/models/test_inkling2_router_patch.py",
    "tests/cpu/parallelism/test_ep_gc_replay.py",
)

app = modal.App("halo-broadsheet")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": str(WORKSPACE),
            "HF_HOME": str(ROOT / "hf"),
            "HF_DATASETS_CACHE": str(ROOT / "hf/datasets"),
            "TMPDIR": str(ROOT / "tmp"),
            "HALO_DATA_ROOT": str(ROOT),
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)
if modal.is_local():
    REPO_ROOT = Path(__file__).resolve().parents[3]
    image = image.add_local_dir(
        REPO_ROOT, "/workspace", ignore=[".git", ".pytest_cache", ".ruff_cache", "**/__pycache__", "logs", "results"]
    )


def _hf_secret():
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        env_file = Path("/srv/gward/work/halo-compete/.env")
        for line in env_file.read_text().splitlines():
            key, _, value = line.strip().removeprefix("export ").partition("=")
            if key.strip() == "HF_TOKEN":
                fields = shlex.split(value, comments=True)
                hf_token = fields[0] if len(fields) == 1 else None
                break
    if not hf_token:
        raise ValueError("Set HF_TOKEN in the environment or halo-compete/.env")
    return modal.Secret.from_dict({"HF_TOKEN": hf_token})


def _prepare_volume():
    for name in ("hf/datasets", "tmp", "checkpoints"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)


def _manifest(dataset, paths):
    # The stager contains both the pinned revision and the verified source hashes.
    files = {}
    for path in paths:
        with (dataset / path).open("rb") as stream:
            files[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"stager": hashlib.sha256(STAGER.read_bytes()).hexdigest(), "files": files}


def _stage_dataset():
    dataset = ROOT / "sealed_v1"
    if dataset.exists():
        expected = json.loads((dataset / ".manifest.json").read_text())
        if _manifest(dataset, expected["files"]) != expected:
            raise ValueError(f"Staged dataset failed verification: {dataset}")
    else:
        with TemporaryDirectory(dir=ROOT) as temp:
            staged = Path(temp) / "dataset"
            subprocess.run([sys.executable, STAGER, "--output", staged], cwd=WORKSPACE, check=True)
            paths = [path.relative_to(staged) for path in staged.rglob("*") if path.is_file()]
            (staged / ".manifest.json").write_text(json.dumps(_manifest(staged, paths), sort_keys=True))
            staged.rename(dataset)
        volume.commit()
    return dataset


@app.function(image=image, volumes={ROOT: volume}, cpu=4, memory=16384, timeout=900)
def run_cpu_tests():
    _prepare_volume()
    subprocess.run(["pytest", "-q", "-m", "cpu", *CPU_TESTS], cwd=WORKSPACE, check=True)


@app.function(image=image, volumes={ROOT: volume}, gpu="H200", timeout=3600)
def run_h200_job(config_rel, run_name, run_tests_first=False, extra_args=()):
    from ruamel.yaml import YAML  # noqa: PLC0415 -- provided by the Halo image

    if not run_name or Path(run_name).name != run_name or run_name == "..":
        raise ValueError("run_name must name a single checkpoint directory")
    config = (WORKSPACE / config_rel).resolve(strict=True)
    config.relative_to(WORKSPACE)
    _prepare_volume()
    if run_tests_first:
        subprocess.run(
            ["pytest", "-q", "-m", "cpu", CPU_TESTS[0]],
            cwd=WORKSPACE,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            check=True,
        )
    dataset = _stage_dataset()
    output = ROOT / "checkpoints" / run_name
    yaml = YAML()
    recipe = yaml.load(config)
    recipe["dataset"] = str(dataset)
    with TemporaryDirectory(dir=ROOT / "tmp") as temp:
        staged_config = Path(temp) / config.name
        yaml.dump(recipe, staged_config)
        try:
            subprocess.run(
                ["halo", "launch", "sft", staged_config, "--", *extra_args, f"--output_dir={output}"],
                cwd=WORKSPACE,
                check=True,
            )
        finally:
            volume.commit()
    for path in sorted(output.rglob("*")):
        if path.is_file():
            print(path)  # noqa: T201
            if path.name == "trainer_state.json":
                history = json.loads(path.read_text()).get("log_history", [])
                if history:
                    print(json.dumps(history[-1], sort_keys=True))  # noqa: T201


@app.local_entrypoint()
def main(
    action: str = "test",
    config: str = "competition/configs/inkling2-smoke.yaml",
    run_name: str = "inkling2-smoke",
    timeout_min: int = 0,
):
    """Run test or smoke; a positive timeout overrides the action's default (minutes)."""
    if timeout_min < 0:
        raise ValueError("timeout_min must be nonnegative")
    options = {"timeout": 60 * timeout_min} if timeout_min else {}
    if action == "test":
        run_cpu_tests.with_options(**options).remote()
    elif action == "smoke":
        run_h200_job.with_options(secrets=[_hf_secret()], **options).remote(config, run_name)
    else:
        raise ValueError("action must be test or smoke")
