"""Run the pinned renderer with its own ELF loader inside the sheet sandbox."""

import json
from pathlib import Path

from competition.broadsheet.scripts.assess_tersheet import TersheetWorker
from competition.broadsheet.scripts.broadsheet.worker import InfraError
from competition.broadsheet.scripts.hf_artifacts import file_sha256

LOCK = Path(__file__).resolve().parents[1] / "configs/renderer_lock.json"
LOADER = "ld-linux-x86-64.so.2"
READ_FILE = 1 << 2
EXECUTE = 1


def verify_files(root, *, runtime_only=False):
    """Require regular, hash-matching files and closed font, program and library directories."""
    files = json.loads(LOCK.read_bytes())["sha256"]
    if (root / "renderer").is_symlink():
        raise InfraError("Expected a regular renderer directory")
    if runtime_only:
        files = {name: digest for name, digest in files.items() if name.startswith(("renderer/bin/", "renderer/lib/"))}
    for directory in {Path(name).parent for name in files} - {Path(".")}:
        path = root / directory
        names = {Path(name).name for name in files if Path(name).parent == directory}
        if path.is_symlink() or not path.is_dir() or {p.name for p in path.iterdir()} != names:
            raise InfraError(f"Unexpected or missing files in {path}; prepare a fresh renderer")
    for name, digest in files.items():
        path = root / name
        if path.is_symlink() or not path.is_file() or file_sha256(path) != digest:
            raise InfraError(f"Renderer checksum mismatch: {path}; prepare a fresh renderer")


class Cohort3Renderer(TersheetWorker):
    """Select the private runtime next to a prepared font pack; preserve native tool use elsewhere."""

    def preflight(self, font_dirs):
        if not font_dirs:
            return super().preflight(font_dirs)
        root = Path(font_dirs[0]).parent.resolve()
        runtime = root / "renderer"
        if not runtime.exists() and not runtime.is_symlink():
            return super().preflight(font_dirs)
        verify_files(root, runtime_only=True)
        if any(path != runtime / "bin" / name for name, path in self.bins.items()):
            raise InfraError(f"Prepend {runtime / 'bin'} to PATH for all four renderer programs")
        libs = runtime / "lib"
        if any(char in str(libs) for char in ":;$"):
            raise InfraError("Use a renderer path without loader separators or expansion tokens (: ; $)")
        self.bins[LOADER] = libs / LOADER
        # Grant only the verified files. The loader needs execve; shared objects need read.
        self.read_paths.extend((p, READ_FILE | (EXECUTE if p.name == LOADER else 0)) for p in libs.iterdir())
        result = super().preflight(font_dirs)
        result["renderer_lock_sha256"] = file_sha256(LOCK)
        return result

    def run(self, name, args, cwd, *, candidate=False):
        if LOADER in self.bins:
            args = ["--inhibit-cache", "--library-path", str(self.bins[LOADER].parent), str(self.bins[name]), *args]
            name = LOADER
        return super().run(name, args, cwd, candidate=candidate)
