"""Container opt-in preserves seccomp and all available Landlock restrictions."""

import errno
import sys
from unittest.mock import Mock

import pytest

from competition.broadsheet.scripts.broadsheet import worker


@pytest.fixture
def container(monkeypatch):
    monkeypatch.delenv("BROADSHEET_ALLOW_CONTAINER_ROOT", raising=False)
    monkeypatch.setattr(worker.os, "geteuid", lambda: 0)
    monkeypatch.setattr(worker, "_is_rootless_userns", lambda: False)
    monkeypatch.setattr(worker.shutil, "which", lambda name: sys.executable)


@pytest.mark.usefixtures("container")
@pytest.mark.parametrize("abi", [0, 1, 2, 3, 6])
def test_root_requires_opt_in_and_retains_available_abi(abi, tmp_path, monkeypatch):
    monkeypatch.setattr(
        worker, "_syscall", Mock(return_value=abi) if abi else Mock(side_effect=OSError(errno.EPERM, "blocked"))
    )
    with pytest.raises(worker.InfraError, match="non-root"):
        worker.Worker(tmp_path)
    renderer = worker.Worker(tmp_path, allow_root=True)
    assert renderer.abi == abi
    if abi < 3:
        assert renderer.credentials == {"user": 65534, "group": 65534, "extra_groups": []}
    else:
        assert renderer.credentials == {}


@pytest.mark.usefixtures("container")
def test_fallback_blocks_sockets_and_limits_output(tmp_path, monkeypatch):
    monkeypatch.setattr(worker.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(worker, "_syscall", Mock(side_effect=OSError(errno.ENOSYS, "blocked")))
    strict = tmp_path / "strict"
    strict.mkdir()
    with pytest.raises(worker.InfraError, match="Landlock"):
        worker.Worker(strict)
    renderer = worker.Worker(tmp_path, allow_root=True)
    work = tmp_path / "probe"
    work.mkdir()
    script = """
import errno, os, resource, socket
assert os.getcwd() == os.environ['HOME'] == os.environ['TMPDIR']
assert resource.getrlimit(resource.RLIMIT_FSIZE)[1] <= 12 << 20
try:
    socket.socket()
except OSError as exc:
    assert exc.errno == errno.EPERM
else:
    raise AssertionError("network allowed")
"""
    result = renderer.run("typst", ["-I", "-c", script], work)
    assert result.returncode == 0, result.stderr
