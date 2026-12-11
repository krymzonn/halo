"""Checksums and atomic output for the Cohort-3 data builders."""

import fcntl
import os
from contextlib import contextmanager
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

CHECKOUT = Path(__file__).resolve().parents[3]


def digest(value):
    return sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def file_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_sha256(path, expected):
    """Require a pinned local input and return its verified path."""
    if not path.is_file():
        raise FileNotFoundError(f"Supply the pinned input at {path}")
    if file_sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}; supply the pinned input ({expected})")
    return path


@contextmanager
def directory_lock(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def publish_dataset(directory, files):
    """Publish closed files in order. The final file is the checksum receipt."""
    if directory.resolve().is_relative_to(CHECKOUT):
        raise ValueError("Use a data output directory outside the submitted checkout")
    directory.mkdir(parents=True, exist_ok=True)
    with directory_lock(directory):
        for name, data in files.items():
            path = directory / name
            if path.is_symlink() or (path.exists() and path.read_bytes() != data):
                raise FileExistsError(f"Refusing to replace {path}; use a fresh output directory")
        for name, data in files.items():
            path = directory / name
            if path.exists():
                continue
            with NamedTemporaryFile(dir=directory, delete=False) as stream:
                scratch = Path(stream.name)
                try:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                    os.replace(scratch, path)
                finally:
                    scratch.unlink(missing_ok=True)
