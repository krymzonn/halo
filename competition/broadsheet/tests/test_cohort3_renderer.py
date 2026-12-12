"""Check the renderer release against the frozen scorer and a real timeline."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest

from competition.broadsheet.generation import assessment
from competition.broadsheet.scripts import prepare_cohort3_renderer as prepare
from competition.broadsheet.scripts import renderer_runtime as runtime
from competition.broadsheet.scripts import score_cohort3_sheets as scorer
from competition.broadsheet.scripts.broadsheet.worker import InfraError


def test_sources_cover_frozen_assets_and_notices():
    lock = json.loads(runtime.LOCK.read_bytes())
    files = lock["sha256"]
    destinations = []
    for source in lock["sources"]:
        url = urlsplit(source["url"])
        assert url.scheme == "https" and not url.username and not url.query
        assert url.hostname in {
            "snapshot.debian.org",
            "archive.archlinux.org",
            "github.com",
            "raw.githubusercontent.com",
        }
        assert len(bytes.fromhex(source["sha256"])) == 32 and source["bytes"] > 0
        destinations.extend(source["members"])
    assert sorted(destinations) == sorted(files)
    assert all(not Path(name).is_absolute() and ".." not in Path(name).parts for name in files)
    assert files["renderer/bin/typst"] == scorer.TYPST_SHA256
    assert files["DejaVuSansMono.ttf"] == scorer.MONO_SHA256
    fonts = sorted(name for name in files if name.startswith("fonts/"))
    assert len(fonts) == 41
    packed = b"".join(Path(name).name.encode() + b"\0" + bytes.fromhex(files[name]) for name in fonts)
    assert hashlib.sha256(packed).hexdigest() == scorer.FONTS_SHA256
    assert {
        "ttf-go-nerd.txt",
        "nerd-fonts-LICENSE",
        "nerd-fonts-license-audit.md",
        "ttf-ibm-plex.txt",
        "Iosevka-LICENSE.md",
        "ttf-dejavu.txt",
        "typst-LICENSE",
        "typst-NOTICE",
        "poppler-utils.copyright",
        "libc6.copyright",
    } <= {Path(name).name for name in files if name.startswith("renderer/notices/")}


def test_reject_changed_download_before_unpacking(tmp_path, monkeypatch):
    response = tmp_path / "response"
    response.write_bytes(b"altered")
    stream = response.open("rb")
    stream.geturl = lambda: "https://example.org/package"
    monkeypatch.setattr(prepare, "urlopen", Mock(return_value=stream))
    source = {"url": stream.geturl(), "sha256": hashlib.sha256(b"correct").hexdigest(), "bytes": 7}
    with pytest.raises(InfraError, match="checksum mismatch"):
        prepare.download(source, tmp_path)


def test_existing_inputs_survive_setup_refusal(tmp_path):
    inputs = tmp_path / "fonts"
    inputs.mkdir()
    existing = inputs / "original.ttf"
    existing.write_bytes(b"original")
    with pytest.raises(FileExistsError, match="already exists"):
        prepare.prepare(tmp_path)
    assert existing.read_bytes() == b"original"
    assert not (tmp_path / "renderer").exists()


def test_reject_changed_or_extra_loader_inputs(tmp_path, monkeypatch):
    name = "renderer/lib/libm.so.6"
    lib = tmp_path / name
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b"pinned")
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"sha256": {name: hashlib.sha256(b"pinned").hexdigest()}}))
    monkeypatch.setattr(runtime, "LOCK", lock)
    runtime.verify_files(tmp_path, runtime_only=True)
    lib.write_bytes(b"substituted")
    with pytest.raises(InfraError, match="checksum mismatch"):
        runtime.verify_files(tmp_path, runtime_only=True)
    lib.write_bytes(b"pinned")
    (lib.parent / "glibc-hwcaps").mkdir()
    with pytest.raises(InfraError, match="Unexpected or missing files"):
        runtime.verify_files(tmp_path, runtime_only=True)


def test_replay_prepared_renderer_offline(tmp_path, monkeypatch):
    typst = shutil.which("typst")
    if not typst or Path(typst).parent.parent.name != "renderer":
        pytest.skip("prepare the renderer and prepend its renderer/bin to PATH")
    monkeypatch.setattr(prepare, "urlopen", pytest.fail)
    root = Path(typst).resolve().parents[2]
    summary = prepare.replay(root, tmp_path / "sample", allow_root=os.geteuid() == 0)
    assert summary["clean"] == summary["valid"] == summary["strict"] == summary["total"] == 1
    assert summary["toolchain"]["renderer_lock_sha256"] == hashlib.sha256(runtime.LOCK.read_bytes()).hexdigest()
    # The authoring pass measures ink density with an additional grayscale raster.
    with scorer.pinned_renderer(root / "fonts", root / "DejaVuSansMono.ttf", allow_root=os.geteuid() == 0) as renderer:
        completion = json.loads(prepare.SAMPLE.read_bytes())["completion"]
        grade = assessment.assess(renderer, tmp_path / "author", completion, cohort3=True)
    assert grade["fill"] == {"left_pct": 51.7, "right_pct": 48.3, "combined_pct": 50.0}
