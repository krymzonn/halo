"""Publish completed HF Jobs artifacts and restore unmerged checkpoints to local scratch."""

import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from competition.broadsheet.scripts.cpu_inkling2_baseline import MODEL as MODEL

REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
DATA_REVISION = "7b3246af0a664875d3d31f0cb4f6da5e3252d17e"
SEALED = {
    "dev": ("dev.jsonl", "9c6320f78e44f42b991e8971afe4550f469cf91f317e3c89488b511383ba3c86"),
    "heldout": ("heldout.jsonl", "a53685291fc1c94c106dea94d47384b00421ac43409cced7203f1d355c03084e"),
    "retention": ("retention_eval.jsonl", "d5df1209ac4d29e2bf4e8520f876cce582c3967f27c57626b41a749f221581c5"),
    "grpo": ("grpo.jsonl", "a9ece140450b2f6c47322a9a591ec4a0e86b8e491e0fd8bfcfebe2c221e22f32"),
}


def job_metadata():
    return {
        "code_sha": os.getenv("CODE_SHA"),
        "archive_sha": os.getenv("ARCHIVE_SHA"),
        "job_id": os.getenv("HF_JOB_ID") or os.getenv("JOB_ID"),
        "flavor": os.getenv("HF_JOB_FLAVOR"),
        "image": os.getenv("HF_JOB_IMAGE"),
        "image_digest": "sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5",
    }


def safe_name(value):
    if not value or value in {".", ".."} or Path(value).name != value:
        raise ValueError(f"Expected a single name, got {value!r}")
    return value


def run_dir(args):
    return args.store_dir / "runs" / safe_name(args.run)


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fingerprint(path):
    return {"sha256": file_sha256(path), "bytes": path.stat().st_size}


def verified_manifest(directory, manifest="manifest.json"):
    record = json.loads((directory / safe_name(manifest)).read_bytes())
    for name, expected in record["files"].items():
        if _fingerprint(directory / safe_name(name)) != expected:
            raise ValueError(f"Artifact does not match its manifest: {directory / name}")
    return record


def publish_files(directory, files, metadata, *, manifest="manifest.json"):
    """Commit a single writer's closed files. Readers require the checksum manifest written last."""
    marker = directory / safe_name(manifest)
    if marker.exists():
        raise FileExistsError(marker)
    if not files or manifest in files:
        raise ValueError("A publication needs payload files distinct from its manifest")
    record = {"metadata": metadata, "files": {safe_name(name): _fingerprint(path) for name, path in files.items()}}
    receipt = json.dumps(record, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"
    directory.mkdir(parents=True, exist_ok=True)
    for name, path in files.items():
        shutil.copyfile(path, directory / name)
    # HF buckets need not support atomic directory rename. The marker commits the payload as a group.
    marker.write_text(receipt, encoding="utf-8")


def checkpoint_source(args, spec):
    path = Path(spec)
    if path.exists():
        if path.is_file() and path.name == "checkpoint.tar" and not (path.parent / "manifest.json").is_file():
            relative = path.resolve().relative_to(args.store_dir.resolve(), walk_up=True)
            if len(relative.parts) >= 5 and relative.parts[0] == "runs" and relative.parts[2] in {"sft", "offline"}:
                raise ValueError(f"Checkpoint publication is incomplete: {path.parent}")
        return path.resolve()
    name = safe_name(str(spec))
    candidates = [run_dir(args) / phase / name for phase in ("sft", "offline")]
    matches = [path for path in candidates if (path / "manifest.json").is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one completed SFT or offline checkpoint for {name!r}, found {len(matches)}")
    return matches[0]


def materialize_checkpoint(source, destination):
    """Verify managed bundles and stage exactly one checkpoint in a fresh local directory."""
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        scratch = Path(tmp)
        root = scratch / "unpacked"
        if source.is_dir() and (source / "adapter_config.json").is_file():
            shutil.copytree(source, root)
        else:
            bundle = source if source.is_dir() else source.parent
            archive = source
            marker = bundle / "manifest.json"
            expected = None
            if marker.exists() or source.is_dir():
                record = json.loads(marker.read_bytes())
                names = [safe_name(k) for k in record["files"] if k.endswith((".tar", ".tar.gz", ".tgz"))]
                if len(names) != 1 or (source.is_file() and source.name != names[0]):
                    raise ValueError(f"Expected one checkpoint archive in {marker}")
                archive = bundle / names[0]
                expected = record["files"][archive.name]
            local = scratch / "checkpoint.tar"
            shutil.copyfile(archive, local)
            if expected is not None and _fingerprint(local) != expected:
                raise ValueError(f"Checkpoint does not match its manifest: {archive}")
            root.mkdir()
            with tarfile.open(local) as tar:
                for member in tar:
                    if not (member.isfile() or member.isdir()):
                        raise ValueError(f"Unexpected checkpoint archive member: {member.name!r}")
                    tar.extract(member, root, filter="data")
        configs = list(root.rglob("adapter_config.json"))
        if len(configs) != 1:
            raise ValueError(f"Expected one unmerged checkpoint in {source}")
        configs[0].parent.rename(destination)
    return destination
