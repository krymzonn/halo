"""Pinned preamble, hermetic local CLI worker, and PDF/PNG extraction."""

from __future__ import annotations

import ctypes as ct
import errno
import json
import logging
import os
import platform
import re
import resource
import shutil
import signal
import subprocess
import tempfile
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image

from .syntax import GradeReject

PREAMBLE_SHA256 = "5a0400024c23138439aae708230091acc9cc1bbe97298f086e5b5dc82670d1e5"
TYPST_VERSION = "0.15.1"
MARGIN = 8.5 * 72 / 25.4
A4_WIDTH, A4_HEIGHT = 210 * 72 / 25.4, 297 * 72 / 25.4
PPI = 150
OUTPUT_LIMIT = 12 << 20


class InfraError(RuntimeError):
    """Abort grading rather than turn a broken runner into a model penalty."""


def checked_preamble() -> str:
    data = Path(__file__).with_name("preamble-v0.5.3.typ").read_bytes()
    if sha256(data).hexdigest() != PREAMBLE_SHA256:
        raise InfraError("v0.5.3 preamble digest mismatch")
    return data.decode()


def assemble(preamble: str, title: str, body: str) -> str:
    # Preserve technical tokens (MoEs, A4, v0.5); uppercase ordinary words.
    title = re.sub(
        r"\b[\w.]+\b",
        lambda m: m[0] if (any(c.isdigit() for c in m[0]) or any(c.isupper() for c in m[0][1:])) else m[0].upper(),
        title,
    )
    return (
        preamble.replace('"DOCUMENT TITLE"', json.dumps(title, ensure_ascii=False), 1).replace(
            '#let brand-mode   = "footer"', '#let brand-mode   = "none"', 1
        )
        + "\n"
        + body
        + "\n"
    )


_LIBC = ct.CDLL(None, use_errno=True)
_LIBC.syscall.restype = ct.c_long
_LL_CREATE, _LL_ADD, _LL_RESTRICT = 444, 445, 446
_READ = (1 << 2) | (1 << 3)
_EXEC = 1
_SCRATCH = _READ | sum(1 << n for n in (1, 4, 5, 7, 8, 14))


class _Rule(ct.Structure):
    _pack_ = 1
    _fields_ = [("allow", ct.c_uint64), ("parent_fd", ct.c_int32)]


class _Filter(ct.Structure):
    _fields_ = [("code", ct.c_uint16), ("jt", ct.c_uint8), ("jf", ct.c_uint8), ("k", ct.c_uint32)]


class _Program(ct.Structure):
    _fields_ = [("length", ct.c_uint16), ("filter", ct.POINTER(_Filter))]


def _syscall(n, *args):
    rc = _LIBC.syscall(ct.c_long(n), *args)
    if rc < 0:
        code = ct.get_errno()
        raise OSError(code, os.strerror(code))
    return rc


def _prctl(option, arg):
    if _LIBC.prctl(option, arg, 0, 0, 0) != 0:
        code = ct.get_errno()
        raise OSError(code, os.strerror(code))


def _network_filter():
    # No socket creation, connection, or io_uring even if the host allows it.
    match platform.machine():
        case "x86_64":
            arch, blocked = 0xC000003E, (41, 42, 53, 425)
        case "aarch64":
            arch, blocked = 0xC00000B7, (198, 203, 199, 425)
        case machine:
            raise InfraError(f"no Linux sandbox profile for {machine}")
    ld, eq, ge, ret = 0x20, 0x15, 0x35, 0x06
    denied, allow, kill = 0x00050001, 0x7FFF0000, 0x80000000
    instructions = [
        (ld, 0, 0, 4),
        (eq, 1, 0, arch),
        (ret, 0, 0, kill),
        (ld, 0, 0, 0),
        (ge, 0, 1, 0x40000000),
        (ret, 0, 0, kill),
    ]
    for n in blocked:
        instructions.extend([(eq, 0, 1, n), (ret, 0, 0, denied)])
    instructions.append((ret, 0, 0, allow))
    array = (_Filter * len(instructions))(*(_Filter(*t) for t in instructions))
    return _Program(len(array), array)


def _landlock(abi, paths):
    handled = (1 << (15 if abi >= 3 else 14 if abi >= 2 else 13)) - 1
    attrs = ct.c_uint64(handled)
    ruleset = _syscall(_LL_CREATE, ct.byref(attrs), ct.sizeof(attrs), 0)
    try:
        for path, permissions in paths:
            is_dir = path.is_dir()
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = _Rule(permissions & handled & (handled if is_dir else ~(1 << 3)), fd)
                _syscall(_LL_ADD, ruleset, 1, ct.byref(rule), 0)
            finally:
                os.close(fd)
        _syscall(_LL_RESTRICT, ruleset, 0)
    finally:
        os.close(ruleset)


def _restrict(abi, paths, network):
    _prctl(38, 1)  # PR_SET_NO_NEW_PRIVS
    if abi:
        _landlock(abi, paths)
    if _LIBC.prctl(22, 2, ct.byref(network), 0, 0) != 0:  # PR_SET_SECCOMP
        code = ct.get_errno()
        raise OSError(code, os.strerror(code))
    for limit, soft, hard in (
        (resource.RLIMIT_CORE, 0, 0),
        (resource.RLIMIT_CPU, 8, 9),
        (resource.RLIMIT_FSIZE, OUTPUT_LIMIT, OUTPUT_LIMIT),
        (resource.RLIMIT_AS, 2 << 30, 2 << 30),
        (resource.RLIMIT_NOFILE, 80, 80),
    ):
        ceiling = resource.getrlimit(limit)[1]
        if ceiling != resource.RLIM_INFINITY:
            soft, hard = min(soft, ceiling), min(hard, ceiling)
        resource.setrlimit(limit, (soft, hard))


def _font_list(override, *, additional_families=()):
    home = Path.home()
    xdg = Path(os.environ.get("XDG_DATA_HOME", str(home / ".local/share")))
    roots = (
        [Path(x).expanduser() for x in override]
        if override
        else [
            Path(__file__).with_name("fonts"),
            xdg / "fonts",
            home / ".fonts",
            Path("/usr/local/share/fonts"),
            Path("/usr/share/fonts"),
        ]
    )
    found = {}
    pattern = re.compile(
        r"^(?:libertinusserif|ibmplex(?:sans(?:condensed|cond)?|mono)|gomono(?:nerdfontmono)?)"
        r"(?:-(?:variablefont|regular|italic|bold|bolditalic|text|textitalic|medium|mediumitalic|"
        r"semibold|semibolditalic|light|lightitalic)|\[|$)",
        re.I,
    )
    for root in roots:
        if not root.is_dir():
            if override:
                raise InfraError(f"font directory not found: {root}")
            continue
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() in {".ttf", ".otf", ".ttc", ".otc"} and path.is_file():
                name = path.stem.replace(" ", "")
                if override or pattern.match(name) or name.lower().startswith(additional_families):
                    found.setdefault(path.name, path)
    return found


def diagnostic_warnings(stderr: bytes) -> int:
    return len(re.findall(rb"(?im)(?:^|\s)warning(?:\[[^]\r\n]+\])?:\s", stderr))


def check_compiler(rc: int, stderr: bytes) -> None:
    # Never surface arbitrary completion text in diagnostics or replay hashes.
    count = diagnostic_warnings(stderr)
    if rc:
        raise GradeReject("compiler_error", f"Typst exit {rc}; warnings={count}")
    if count:
        raise GradeReject("compiler_warning", f"Typst warnings={count}")
    if re.search(rb"(?im)(?:^|\s)error(?:\[[^]\r\n]+\])?:\s", stderr):
        raise GradeReject("compiler_error", "Typst reported an error")


@dataclass(frozen=True)
class Span:
    text: str
    font: str
    size: float
    page: int
    left: float
    top: float
    right: float
    bottom: float


@dataclass
class Render:
    pages: list[Image.Image]
    spans: list[Span]
    text: str
    pdf_sha256: str


def extract_spans(data: bytes, count: int) -> list[Span]:
    try:
        root = ET.fromstring(data)
        pages = root.findall("page")
        if len(pages) != count:
            raise InfraError("Poppler page count disagreement")
        out = []
        fonts = {}
        for i, page in enumerate(pages):
            # Poppler caps requested zoom (currently 3); don't divide by CLI zoom.
            scale = round(float(page.attrib["width"]) / A4_WIDTH, 2)
            if scale <= 0:
                raise InfraError("Poppler reported invalid page geometry")
            for node in page.findall("fontspec"):
                family = re.sub(r"^[A-Z]{6}\+", "", node.attrib["family"])
                fonts[node.attrib["id"]] = family, int(node.attrib["size"]) / scale
            for node in page.findall("text"):
                family, size = fonts[node.attrib["font"]]
                x, y, w, h = (float(node.attrib[k]) / scale for k in ("left", "top", "width", "height"))
                fkey = family.lower().replace(" ", "")
                # Fontspec sizes are whole zoomed points. These two embedded
                # families have stable XML line-box/size ratios; the more
                # precise height distinguishes 7.60pt tint from 7.80pt lists.
                em = h / 1.14 if "libertinusserif" in fkey else h if "ibmplexsans" in fkey else size
                if abs(size - em) <= 0.55 / scale:
                    size = em
                text = "".join(node.itertext())
                if text.strip() and w > 0 and h > 0:
                    out.append(Span(text, family, size, i, x, y, x + w, y + h))
        return out
    except (ET.ParseError, ValueError, KeyError) as exc:
        raise InfraError("invalid Poppler XML") from exc


def _is_rootless_userns() -> bool:
    """Return True when UID 0 maps to an unprivileged host UID (e.g. rootless Podman)."""
    try:
        for line in Path("/proc/self/uid_map").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 3 and int(parts[0]) == 0:
                return int(parts[1]) != 0
    except OSError:
        pass
    return False


class Worker:
    """One serial worker; use process (not thread) parallelism if batching."""

    tool_names = ("typst", "pdfinfo", "pdftotext", "pdftohtml")

    def __init__(self, stage: Path, *, allow_root=False):
        if platform.system() != "Linux":
            raise InfraError("grading requires Linux Landlock and seccomp")
        root = os.geteuid() == 0 and not _is_rootless_userns()
        if root and not allow_root and os.environ.get("BROADSHEET_ALLOW_CONTAINER_ROOT") != "1":
            raise InfraError("run as a non-root user or pass --allow-root inside an isolated container")
        self.stage = stage
        self.fonts = stage / "fonts"
        self.fonts.mkdir()
        self.network = _network_filter()
        try:
            self.abi = _syscall(_LL_CREATE, 0, 0, 1)
        except OSError as exc:
            if not allow_root or exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EPERM, errno.EACCES):
                raise InfraError("Landlock unavailable; not rendering without isolation") from exc
            self.abi = 0
        self.credentials = {}
        if self.abi < 3:
            if not allow_root:
                raise InfraError("Landlock ABI >=3 required")
            logging.getLogger(__name__).warning(
                "Landlock ABI %d: relying on container filesystem isolation, private workdirs and seccomp", self.abi
            )
            if root:
                # Only the renderer children run as nobody; never expose the controller's home/cache.
                self.credentials = {"user": 65534, "group": 65534, "extra_groups": []}
                stage.chmod(0o711)
                self.fonts.chmod(0o755)
        self.bins = {}
        for name in self.tool_names:
            path = shutil.which(name)
            if not path:
                raise InfraError(f"missing tool: {name}")
            self.bins[name] = Path(path).resolve()
        # Read-only runtime support, not the repo, HOME, model caches, or /etc.
        libpaths = {
            Path(x).resolve()
            for x in ("/lib", "/lib64", "/usr/lib", "/usr/lib64", "/usr/local/lib")
            if Path(x).is_dir()
        }
        self.read_paths = [(p, _READ | _EXEC) for p in sorted(libpaths)]
        self.read_paths += [(p, _READ | _EXEC) for p in self.bins.values()]
        self.read_paths += [
            (p, _READ)
            for p in (
                self.fonts,
                Path("/etc/ld.so.cache"),
                Path("/usr/share/poppler"),
            )
            if p.exists()
        ]

    def run(self, name: str, args: list[str], cwd: Path, *, candidate=False) -> subprocess.CompletedProcess:
        if self.credentials:
            if cwd.parent != self.stage or cwd.is_symlink():
                raise InfraError("expected a private renderer work directory")
            for path in cwd.iterdir():
                if path.is_file() and not path.is_symlink() and path.stat().st_uid == 0:
                    path.chmod(0o644)
            os.chown(cwd, self.credentials["user"], self.credentials["group"])
        paths = [*self.read_paths, (cwd, _SCRATCH)]
        env = {
            "LC_ALL": "C.UTF-8",
            "HOME": str(cwd),
            "TMPDIR": str(cwd),
            "SOURCE_DATE_EPOCH": "0",
            "TZ": "UTC",
            "RAYON_NUM_THREADS": "1",
        }
        argv = [self.bins[name], *args]
        try:
            # Regular anonymous files, not PIPEs: kernel file limits also
            # bound diagnostics/XML output before the controller reads them.
            with (
                tempfile.TemporaryFile(dir=cwd) as stdout,
                tempfile.TemporaryFile(dir=cwd) as stderr,
                subprocess.Popen(
                    argv,
                    cwd=cwd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                    start_new_session=True,
                    preexec_fn=lambda: _restrict(self.abi, paths, self.network),
                    **self.credentials,
                ) as process,
            ):
                try:
                    rc = process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    raise
                if any(file.tell() >= OUTPUT_LIMIT for file in (stdout, stderr)):
                    if candidate:
                        raise GradeReject("resource_limit", f"{name} emitted too much output")
                    raise InfraError(f"{name} exceeded the preflight output limit")
                stdout.seek(0)
                stderr.seek(0)
                cp = subprocess.CompletedProcess(argv, rc, stdout.read(), stderr.read())
        except subprocess.TimeoutExpired as exc:
            if candidate:
                raise GradeReject("timeout", f"{name} timed out") from exc
            raise InfraError(f"{name} preflight timed out") from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise InfraError(f"could not start isolated {name}: {exc}") from exc
        if cp.returncode in {-signal.SIGXCPU, -signal.SIGXFSZ, -signal.SIGKILL}:
            if candidate:
                raise GradeReject("resource_limit", f"{name} resource limit")
            raise InfraError(f"{name} hit a resource limit during preflight")
        if b"error while loading shared libraries:" in cp.stderr:
            raise InfraError(f"{name} dependency unavailable inside sandbox")
        if cp.returncode == -signal.SIGSYS:
            raise InfraError(f"{name} incompatible with sandbox architecture")
        return cp

    @property
    def font_args(self):
        return ["--ignore-system-fonts", "--font-path", str(self.fonts)]

    def typst_version(self):
        probe = self.stage / "probe"
        probe.mkdir(exist_ok=True)
        cp = self.run("typst", ["--version"], probe)
        if cp.returncode:
            raise InfraError("cannot identify Typst version")
        return cp.stdout.decode().strip()

    def stage_fonts(self, override, *, additional_families=()):
        files = _font_list(override, additional_families=additional_families)
        font_hash = sha256()
        for filename, source in files.items():
            if source.stat().st_size > 50 << 20:
                raise InfraError(f"font file too large: {filename}")
            data = source.read_bytes()
            (self.fonts / filename).write_bytes(data)
            if self.credentials:
                (self.fonts / filename).chmod(0o644)
            font_hash.update(filename.encode() + b"\0" + sha256(data).digest())
        return font_hash.hexdigest()

    def preflight(self, override):
        font_digest = self.stage_fonts(override)
        version = self.typst_version()
        if not re.match(rf"^typst {re.escape(TYPST_VERSION)}\b", version):
            raise InfraError(f"expected Typst {TYPST_VERSION}, got {version or 'no version'}")
        work = self.stage / "probe"
        cp = self.run("typst", ["fonts", *self.font_args], work)
        names = set(cp.stdout.decode().splitlines())
        required = {"Libertinus Serif", "IBM Plex Sans", "IBM Plex Mono"}
        if cp.returncode or required - names:
            raise InfraError(f"missing required Typst fonts: {', '.join(sorted(required - names))}")
        versions = {}
        for tool in ("pdfinfo", "pdftotext", "pdftohtml"):
            cp = self.run(tool, ["-v"], work)
            match = re.search(rb"\bversion ([0-9]+(?:\.[0-9]+)+)", cp.stderr + cp.stdout)
            if cp.returncode or not match:
                raise InfraError(f"cannot identify {tool} version")
            versions[tool] = match[1].decode()
        self.toolchain = {
            "typst": version,
            **versions,
            "pillow": Image.__version__,
            "external_fonts_sha256": font_digest,
        }

    def render(self, text: str, figures) -> Render:
        with tempfile.TemporaryDirectory(dir=self.stage, prefix="render-") as directory:
            work = Path(directory)
            (work / "sheet.typ").write_text(text, encoding="utf-8")
            for name, figure in figures.items():
                (work / (name + ".svg")).write_text(figure.svg, encoding="utf-8")
            compile_args = [
                "compile",
                "--root",
                str(work),
                *self.font_args,
                "--jobs",
                "1",
                "--diagnostic-format",
                "short",
            ]
            cp = self.run("typst", [*compile_args, "sheet.typ", "sheet.pdf"], work, candidate=True)
            check_compiler(cp.returncode, cp.stderr)
            pdf = work / "sheet.pdf"
            if not pdf.is_file():
                raise GradeReject("pdf", "Typst produced no PDF")
            cp = self.run("pdfinfo", ["-f", "1", "-l", "3", pdf.name], work, candidate=True)
            info = cp.stdout.decode(errors="replace")
            page_match = re.search(r"^Pages:\s+(\d+)", info, re.M)
            if cp.returncode or not page_match:
                raise GradeReject("pdf", "unreadable PDF")
            n = int(page_match[1])
            if not 1 <= n <= 2:
                raise GradeReject("page_count", f"{n} pages")
            dimensions = re.findall(r"^Page(?:\s+\d+)?\s+size:\s+([\d.]+) x ([\d.]+) pts", info, re.M)
            if len(dimensions) != n or any(
                abs(float(w) - A4_WIDTH) > 0.25 or abs(float(h) - A4_HEIGHT) > 0.25 for w, h in dimensions
            ):
                raise GradeReject("pdf", "expected portrait A4 on every page")
            cp = self.run("pdftotext", ["-layout", "-enc", "UTF-8", pdf.name, "-"], work, candidate=True)
            if cp.returncode:
                raise GradeReject("pdf", "cannot extract PDF text")
            body_text = cp.stdout.decode(errors="replace")
            if not any(char.isalnum() for char in body_text):
                raise GradeReject("empty_body", "PDF text extraction is empty")
            cp = self.run(
                "pdftohtml",
                ["-xml", "-i", "-fontfullname", "-zoom", "10", "-noroundcoord", "-nomerge", "-stdout", pdf.name],
                work,
                candidate=True,
            )
            if cp.returncode:
                raise GradeReject("pdf", "cannot extract PDF geometry")
            spans = extract_spans(cp.stdout, n)
            # Use Typst's native raster backend on the identical, inert source.
            cp = self.run(
                "typst",
                [*compile_args, "--format", "png", "--ppi", str(PPI), "sheet.typ", "page-{p}.png"],
                work,
                candidate=True,
            )
            check_compiler(cp.returncode, cp.stderr)
            files = sorted(work.glob("page-*.png"))
            if len(files) != n:
                raise InfraError("Typst PDF/PNG pagination disagreement")
            images = []
            for file in files:
                with Image.open(file) as png:
                    if abs(png.width - A4_WIDTH * PPI / 72) > 2 or abs(png.height - A4_HEIGHT * PPI / 72) > 2:
                        raise InfraError("Typst PNG page geometry disagreement")
                    images.append(png.convert("L"))
            return Render(images, spans, body_text, sha256(pdf.read_bytes()).hexdigest())


@contextmanager
def make_worker(override=None):
    with tempfile.TemporaryDirectory(prefix="broadsheet-") as directory:
        worker = Worker(Path(directory))
        worker.preflight(override)
        yield worker
