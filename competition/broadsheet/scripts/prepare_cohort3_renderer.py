"""Fetch the Cohort-3 renderer or check it offline by grading a saved timeline."""

import argparse
import ctypes
import io
import json
import os
import platform
import shutil
import tarfile
import time
import tomllib
import zipfile
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy
import PIL

from competition.broadsheet.scripts import score_cohort3_sheets as scorer
from competition.broadsheet.scripts.broadsheet.worker import InfraError
from competition.broadsheet.scripts.hf_artifacts import file_sha256
from competition.broadsheet.scripts.renderer_runtime import LOADER, LOCK, verify_files

CHECKOUT = LOCK.parents[3]
SAMPLE = LOCK.with_name("renderer_sample.jsonl")
SAMPLE_ID = "wp-x-trapolis-100"
COMPLETION_SHA256 = "ebb8bc35dbc32f6a37acc1221390cfbafb11e59d79784d9f69e6c8f08dff4166"
PDF_SHA256 = "4d584a8763c1db991c2f359a728d6d6e08f93d33767d14f8ea46952158336496"
SVG_SHA256 = "c7dd00fef74bded061163ddcbb0b867ff3c3bf146774af4327d9ba50ea150d91"


def verify_host():
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise InfraError("Use the x86_64 Linux Halo 1.3.0 image")
    versions = {"numpy": numpy.__version__, "pillow": PIL.__version__}
    packages = tomllib.loads((CHECKOUT / "uv.lock").read_text(encoding="utf-8"))["package"]
    pins = {p["name"]: p["version"] for p in packages if p["name"] in versions}
    if versions != pins:
        raise InfraError(f"Use the Halo 1.3.0 Python packages: expected {pins}, found {versions}")


def download(source, directory):
    url = source["url"]
    path = directory / source["sha256"]
    for attempt in range(3):
        try:
            with urlopen(url, timeout=90) as response, path.open("wb") as output:
                if not response.geturl().startswith("https://"):
                    raise InfraError(f"Expected HTTPS for {url}")
                shutil.copyfileobj(response, output)
        except (OSError, IncompleteRead) as error:
            if attempt == 2:
                raise InfraError(f"Unable to download {url}: {error}") from error
            time.sleep(2**attempt)
            continue
        if path.stat().st_size != source["bytes"] or file_sha256(path) != source["sha256"]:
            raise InfraError(f"Archive size or checksum mismatch: {url}")
        return path


def _decompress_zstd(path):
    # Debian and Ubuntu ship libzstd with dpkg. Python 3.12 lacks a zstd codec.
    zstd = ctypes.CDLL("libzstd.so.1")
    zstd.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    zstd.ZSTD_decompress.restype = ctypes.c_size_t
    data = path.read_bytes()
    buffer = ctypes.create_string_buffer(128 << 20)
    size = zstd.ZSTD_decompress(buffer, len(buffer), data, len(data))
    if size > len(buffer):
        raise InfraError("Failed to decode pinned Arch package")
    return io.BytesIO(memoryview(buffer)[:size])


def _debian_data(path):
    # The locked .debs are ar containers. Read only the xz payload, never maintainer scripts.
    with path.open("rb") as stream:
        if stream.read(8) == b"!<arch>\n":
            while header := stream.read(60):
                size = int(header[48:58])
                if header[:16].strip() == b"data.tar.xz":
                    return io.BytesIO(stream.read(size))
                stream.seek(size + size % 2, os.SEEK_CUR)
    raise InfraError("Expected a Debian data.tar.xz member")


def unpack(source, path, stage):
    members = source["members"]
    url = source["url"]
    if url.endswith(".zip"):
        with zipfile.ZipFile(path) as archive:
            for name, member in members.items():
                (stage / name).write_bytes(archive.read(member))
    elif url.endswith((".deb", ".zst")):
        data = _debian_data(path) if url.endswith(".deb") else _decompress_zstd(path)
        with tarfile.open(fileobj=data) as archive:
            for name, member in members.items():
                entry = archive.getmember(member)
                if not entry.isfile():
                    raise InfraError(f"Expected a regular file: {member}")
                with archive.extractfile(entry) as stream, (stage / name).open("xb") as output:
                    shutil.copyfileobj(stream, output)
    else:
        (name,) = members
        shutil.copyfile(path, stage / name)


def prepare(root):
    targets = ("fonts", "DejaVuSansMono.ttf", "renderer")
    if not root.exists():
        root.mkdir(parents=True)
        root.chmod(0o755)
    for name in targets:
        if (root / name).exists() or (root / name).is_symlink():
            raise FileExistsError(f"{root / name} already exists; use --check or prepare a fresh directory")
    lock = json.loads(LOCK.read_bytes())
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        for folder in ("fonts", "renderer", "renderer/bin", "renderer/lib", "renderer/notices"):
            (stage / folder).mkdir()
            (stage / folder).chmod(0o755)
        with ThreadPoolExecutor(max_workers=4) as pool:
            paths = [pool.submit(download, source, stage) for source in lock["sources"]]
            for source, path in zip(lock["sources"], paths, strict=True):
                unpack(source, path.result(), stage)
        verify_files(stage)
        for name in lock["sha256"]:
            path = stage / name
            path.chmod(0o755 if name.startswith("renderer/bin/") or path.name == LOADER else 0o644)
        for name in targets:
            (stage / name).rename(root / name)


def verify_sample(artifacts):
    report = json.loads((artifacts / "report.json").read_bytes())
    metrics = report["metrics"]
    geometry = {"pages": 1, "portrait_a4": True}
    if not (
        report["completion_sha256"] == COMPLETION_SHA256
        and report["finish_reason"] == "eos"
        and all(metrics[key] for key in ("valid_render", "strict_pass", "clean_one_page"))
        and metrics["strict_geometry"] == metrics["assessment_geometry"] == geometry
        and metrics["warnings"] == {"strict": 0, "assess": 0, "metadata": 0}
        and not metrics["policy_findings"]
        and not metrics["failure_modes"]
        and len(report["layout"]["pages"]) == 1
        and (artifacts / "page-1.png").stat().st_size > 0
        and file_sha256(artifacts / "figure.svg") == SVG_SHA256
        and file_sha256(artifacts / "strict.pdf") == file_sha256(artifacts / "sheet.pdf") == PDF_SHA256
    ):
        raise InfraError(f"Saved timeline grade, plot or PDF differs; inspect {artifacts}")


def replay(root, out, *, allow_root):
    verify_files(root)
    with scorer.pinned_renderer(root / "fonts", root / "DejaVuSansMono.ttf", allow_root=allow_root) as renderer:
        worker, _, tools = renderer
        if tools.get("renderer_lock_sha256") != file_sha256(LOCK):
            raise InfraError("The scorer did not use the pinned private renderer")
        summary = scorer.score_sheets(SAMPLE, {SAMPLE_ID: {"band": "short"}}, out, renderer=renderer)
        verify_sample(out / "001")
        summary.update(
            sample=SAMPLE_ID,
            pdf_sha256=PDF_SHA256,
            figure_sha256=SVG_SHA256,
            uid=worker.credentials.get("user", os.geteuid()),
            numpy=numpy.__version__,
            pillow=PIL.__version__,
        )
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("/data"))
    parser.add_argument(
        "--check", action="store_true", help="check an existing renderer offline using the current PATH"
    )
    parser.add_argument("--out-dir", type=Path, help="retain sample artifacts in this new external directory")
    parser.add_argument("--allow-root", action="store_true", help="only inside an isolated container")
    args = parser.parse_args(argv)
    root = args.data_dir.resolve()
    if root.is_relative_to(CHECKOUT) or (args.out_dir and args.out_dir.resolve().is_relative_to(CHECKOUT)):
        parser.error("Choose data and output directories outside the checkout")
    if args.out_dir and args.out_dir.exists():
        parser.error("--out-dir must be a new directory")
    started = time.monotonic()
    try:
        verify_host()
        if not args.check:
            prepare(root)
            os.environ["PATH"] = f"{root / 'renderer/bin'}:{os.environ['PATH']}"
        with TemporaryDirectory() as temporary:
            result = replay(root, args.out_dir or Path(temporary) / "sample", allow_root=args.allow_root)
        result["wall_seconds"] = round(time.monotonic() - started, 3)
        print(json.dumps(result, sort_keys=True))  # noqa: T201 -- CLI receipt
    except (InfraError, OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
