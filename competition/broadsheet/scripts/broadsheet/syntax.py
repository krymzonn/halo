"""Parse the broadsheet interchange formats and emit only the supported Typst DSL."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field, replace
from decimal import Decimal


class GradeReject(Exception):
    def __init__(self, code: str, detail: str = ""):
        self.code = {
            "kos_syntax": "kos_grammar", "kos_reference": "kos_grammar",
            "typst_syntax": "typst_grammar", "unresolved_asset": "asset",
        }.get(code, code)
        self.detail = detail
        super().__init__(f"{self.code}: {detail}" if detail else self.code)


@dataclass
class Unit:
    text: str
    section: str = ""
    kind: str = "paragraph"
    depth: int = 0
    parent: tuple[str, ...] = ()
    group: str = ""
    rail: int = -1
    page: int = 0
    row: str = ""
    header: str = ""
    role: str = ""
    branch: bool = False
    leaf: bool = True
    row_index: int = -1
    col: int = -1
    columns: int = 0
    marker: str = ""
    rel: str = ""
    priority: str = ""
    tag: str = ""
    ref: str = ""
    raw_only: bool = False
    literals: tuple[str, ...] = ()
    placement: str = ""
    comparison: str = ""
    comparison_col: int = -1
    style: str = ""


@dataclass
class KosSheet:
    title: str
    meta: str
    plots: dict[str, dict]
    units: list[Unit]
    refs: set[str]
    sheet: dict[str, str]
    anchors: set[str]
    geometry_refs: set[str]

    @property
    def source(self) -> str:
        return self.sheet.get("source", "")


@dataclass
class Figure:
    ref: str
    caption: str
    section: str
    page: int
    rail: int
    group: str
    placement: str = ""


@dataclass
class TypstSheet:
    body: str
    units: list[Unit]
    figures: list[Figure]
    splits: list[tuple[float, float]]
    literals: tuple[str, ...] = ()


_ENVELOPE = re.compile(
    r"\A\s*````kos\n"
    r"(?P<kos>(?:(?!^`{4,})[^\n]*\n)*)````\n"
    r"\s*```typst\n"
    r"(?P<typ>(?:(?!^`{3,})[^\n]*\n)*)```\s*\Z",
    re.MULTILINE,
)
_ID = r"[A-Za-z][A-Za-z0-9_-]{0,31}"
_REF = re.compile(rf"(!?)\[\[#\^({_ID})\]\]")
_KOS_RAW = re.compile(r"(?<!`)(`{1,4})(?!`)([^`\n]+)\1(?!`)")
_KOS_QUOTED = re.compile(r'"[^"\n]*"')
_SPACE_RUN = re.compile(r" {2,}")
_SUFFIX_START = re.compile(r"[a-z][a-z_-]*:|\^")
_BULLET = re.compile(r"([*+\-!=\[\]?]) +(\S.*)")
_REQUIRED = {"meta", "mode", "preset", "brand", "policy", "geometry", "shrink", "cut_order", "restore"}
_ROLE = {"+": "pro", "-": "con", "!": "key", "=": "aside", "[": "example", "]": "exception", "?": "optional"}
_SUFFIXES = {
    "rel": re.compile(r"xor|ortho|vs|seq"),
    "prio": re.compile(r"p[012]"),
    "style": re.compile(r"runin"),
    "tag": re.compile(r"[\w][\w./+-]{0,31}|\"[^\"\n]{1,48}\""),
}


def _valid_chars(text: str) -> bool:
    return all(
        char in "\n\t" or unicodedata.category(char) not in {"Cc", "Cf", "Cs", "Zl", "Zp"}
        for char in text
    )


def parse_envelope(raw: str | bytes) -> tuple[str, str]:
    if not isinstance(raw, (str, bytes)) or len(raw) > 100_000:
        raise GradeReject("envelope", "expected a bounded UTF-8 completion")
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise GradeReject("envelope", "invalid UTF-8") from error
    raw = raw.replace("\r\n", "\n")
    if not _valid_chars(raw):
        raise GradeReject("envelope", "unexpected control character")
    match = _ENVELOPE.fullmatch(raw)
    if match is None:
        raise GradeReject("envelope", "expected four-backtick kos and three-backtick typst blocks")
    return match["kos"], match["typ"]


def _meaningful(text: str) -> bool:
    return any(char.isalnum() for char in text)


def _words(text: str) -> str:
    return " ".join(text.split())


def _kos_plain(text: str) -> str:
    return _words(_KOS_RAW.sub(r"\2", text))


def _kos_literals(text: str) -> tuple[str, ...]:
    return tuple(match[2] for match in _KOS_RAW.finditer(text))


def _unquote(text: str) -> str:
    match = _KOS_RAW.fullmatch(text)
    if match:
        return match[2]
    if text.startswith('"') and text.endswith('"'):
        return text[1:-1]
    return text


def _indent(line: str, number: int) -> tuple[int, str]:
    length = len(line) - len(line.lstrip(" "))
    if length % 2 or line[length:].startswith("\t"):
        raise GradeReject("kos_syntax", f"line {number}: expected two-space indentation")
    return length // 2, line[length:]


def _suffixes(text: str, anchors: set[str], number: int) -> tuple[str, dict[str, str], str]:
    # Inline raw can quote suffix text; only unquoted double-space segments are controls.
    protected = iter(sorted(
        [*_KOS_RAW.finditer(text), *_KOS_QUOTED.finditer(text)], key=lambda match: match.start()
    ))
    literal = next(protected, None)
    cuts = []
    for space in _SPACE_RUN.finditer(text):
        while literal is not None and literal.end() <= space.start():
            literal = next(protected, None)
        if literal is not None and literal.start() <= space.start():
            continue
        if _SUFFIX_START.match(text, space.end()):
            cuts.append(space.start())
    if not cuts:
        return text, {}, ""
    parts = [text[start:end].strip() for start, end in zip(cuts, cuts[1:] + [len(text)])]
    tags = {}
    anchor = ""
    for part in parts:
        if re.fullmatch(rf"\^{_ID}", part):
            if anchor or part[1:] in anchors:
                raise GradeReject("kos_reference", f"line {number}: duplicate note anchor")
            anchor = part[1:]
            anchors.add(anchor)
            continue
        key, _, value = part.partition(":")
        if key not in _SUFFIXES or key in tags or not _SUFFIXES[key].fullmatch(value.strip()):
            raise GradeReject("kos_syntax", f"line {number}: invalid suffix {part!r}")
        tags[key] = _unquote(value.strip())
    return text[:cuts[0]].strip(), tags, anchor


def _kos_refs(text: str, number: int) -> list[tuple[bool, str]]:
    refs = [(bool(match[1]), match[2]) for match in _REF.finditer(text)]
    if "[[#" in _REF.sub("", text):
        raise GradeReject("kos_reference", f"line {number}: malformed local reference")
    return refs


def _json_record(text: str, plot_id: str) -> dict:
    def unique(pairs: list[tuple[str, object]]) -> dict:
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError("duplicate plot key")
            out[key] = value
        return out

    def invalid_constant(value: str):
        raise ValueError(f"invalid JSON number {value}")

    if len(text) > 12_000:
        raise GradeReject("kos_syntax", f"plot {plot_id}: record too large")
    try:
        value = json.loads(text, object_pairs_hook=unique, parse_constant=invalid_constant)
    except (ValueError, RecursionError) as error:
        raise GradeReject("kos_syntax", f"plot {plot_id}: invalid JSON record") from error
    if not isinstance(value, dict) or value.get("kind") not in ("flow", "curve", "regime"):
        raise GradeReject("kos_syntax", f"plot {plot_id}: expected a declarative plot object")
    return value


def _parse_sheet(lines: list[str], offset: int, mode: str) -> tuple[dict[str, str], dict[str, dict]]:
    sheet = {}
    plots = {}
    active = ""
    level = 0
    index = 0
    while index < len(lines):
        number = offset + index
        line = lines[index].rstrip()
        index += 1
        if not line:
            continue
        if plot := re.fullmatch(rf"```plot \^({_ID})", line):
            plot_id = plot[1]
            if plot_id in plots or len(plots) == 2:
                raise GradeReject("kos_reference", "duplicate plot ID or more than two plots")
            end = index
            while end < len(lines) and lines[end] != "```":
                end += 1
            if end == len(lines):
                raise GradeReject("kos_syntax", f"line {number}: unterminated plot record")
            plots[plot_id] = _json_record("\n".join(lines[index:end]), plot_id)
            index = end + 1
            active = ""
            continue
        depth, body = _indent(line, number)
        if depth:
            child = _BULLET.fullmatch(body)
            if (
                active not in {"policy", "geometry", "shrink", "cut_order", "restore", "source"}
                or child is None or depth > level + 1 or depth > 5
            ):
                raise GradeReject("kos_syntax", f"line {number}: unexpected appendix indentation")
            sheet[active] += "\n" + child[2]
            level = depth
            continue
        key_value = re.fullmatch(r"\* ([a-z_]+):\s*(.*)", body)
        if not key_value:
            raise GradeReject("kos_syntax", f"line {number}: expected keyed Sheet bullet")
        active = "source" if key_value[1] == "provenance" else key_value[1]
        if active not in _REQUIRED | {"source"} or active in sheet:
            raise GradeReject("kos_syntax", f"line {number}: duplicate or unknown Sheet key")
        sheet[active] = _unquote(key_value[2])
        level = 0
    missing = sorted(key for key in _REQUIRED if not sheet.get(key, "").strip())
    if missing:
        raise GradeReject("kos_syntax", "missing Sheet values: " + ", ".join(missing))
    if sheet["mode"] != mode or sheet["preset"] != "dcp7055" or sheet["brand"] != "none":
        raise GradeReject("kos_syntax", "Sheet mode, preset or brand conflicts with the task")
    return sheet, plots


def _table_cells(line: str, boundaries: list[int], number: int) -> list[str]:
    if "|" in line and line.strip().startswith("|"):
        raise GradeReject("kos_syntax", f"line {number}: pipe tables are not supported")
    cells = re.split(r" {2,}", line.strip())
    if len(cells) != len(boundaries) and all(
        0 < start < len(line) and line[start - 1] == " " for start in boundaries[1:]
    ):
        # A full-width cell may leave only one space before the next track.
        cells = [line[start:end].strip() for start, end in zip(boundaries, boundaries[1:] + [len(line)])]
    if len(cells) != len(boundaries) or not all(cells):
        raise GradeReject("kos_syntax", f"line {number}: incomplete or unaligned simple table row")
    return cells


def parse_kos(kos: str, mode: str) -> KosSheet:
    if mode not in {"handbook", "briefing"}:
        raise ValueError(f"unknown task mode {mode!r}")
    if len(kos) > 65_000 or not _valid_chars(kos):
        raise GradeReject("kos_syntax", "invalid or oversized KOS notes")
    lines = kos.strip("\n").split("\n")
    try:
        appendix = lines.index("## Sheet")
    except ValueError as error:
        raise GradeReject("kos_syntax", "missing ## Sheet appendix") from error
    if lines[0] != "# kospec-sheet v0.1.4" or len(lines) < 5:
        raise GradeReject("kos_syntax", "expected kospec-sheet v0.1.4 declaration")
    index = 1
    declaration = []
    while index < appendix and not lines[index].startswith("# "):
        if lines[index].strip():
            if not re.fullmatch(r"  [=*] .+", lines[index]):
                raise GradeReject("kos_syntax", "invalid kospec-sheet declaration")
            declaration.append(lines[index])
        index += 1
    declaration_text = "\n".join(declaration)
    if (
        index == appendix or not declaration
        or not re.match(r"  = extends kospecore \+ kospec-mixing(?:$|\s)", declaration[0])
        or not all(term in declaration_text for term in ("suffixes", "![[#^", "## Sheet"))
    ):
        raise GradeReject("kos_syntax", "incomplete kospec-sheet declaration")
    title = lines[index][2:].strip()
    if not _meaningful(title) or len(title) > 44:
        raise GradeReject("kos_syntax", "expected a title of at most 44 characters")
    index += 1
    sheet, plots = _parse_sheet(lines[appendix + 1:], appendix + 2, mode)
    anchors: set[str] = set()
    plot_refs: set[str] = set()
    ordinary_refs: set[str] = set()
    units = []
    siblings: dict[tuple[int, ...], list[int]] = {}
    ancestry: list[int] = []
    plots_in_notes = []
    section = ""
    section_line = 0
    last_note: int | None = None

    def record_refs(text: str, number: int, parent: tuple[str, ...], depth: int) -> str:
        unquoted = _KOS_RAW.sub(lambda raw: " " * len(raw[0]), text)
        for transclusion, ref in _kos_refs(unquoted, number):
            if transclusion:
                if ref in plot_refs:
                    raise GradeReject("kos_reference", f"line {number}: duplicate plot reference {ref}")
                plots_in_notes.append((ref, section, parent, depth, len(units)))
                plot_refs.add(ref)
            else:
                ordinary_refs.add(ref)
        pieces = []
        start = 0
        for match in _REF.finditer(unquoted):
            pieces.append(text[start:match.start()])
            start = match.end()
        pieces.append(text[start:])
        return "".join(pieces).strip()

    while index < appendix:
        number = index + 1
        line = lines[index].rstrip()
        index += 1
        if not line:
            continue
        level, body = _indent(line, number)
        if level == 0 and body.startswith("## "):
            heading, tags, _ = _suffixes(body[3:], anchors, number)
            section = _kos_plain(heading)
            if not _meaningful(section) or section == "Sheet":
                raise GradeReject("kos_syntax", f"line {number}: invalid section")
            section_line = number
            units.append(Unit(section, section, "heading", group=f"section:{number}", tag=tags.get("tag", "")))
            ancestry.clear()
            last_note = None
            continue
        if not section:
            raise GradeReject("kos_syntax", f"line {number}: content must be inside a section")
        if level == 0 and index < appendix and re.fullmatch(r" *-{2,}(?: {2,}-{2,})+ *", lines[index]):
            boundaries = [match.start() for match in re.finditer(r"-{2,}", lines[index])]
            columns = len(boundaries)
            if columns > 8:
                raise GradeReject("kos_syntax", f"line {number}: too many table columns")
            headers = _table_cells(body, boundaries, number)
            group = f"table:{number}"
            index += 1
            row_index = 0
            while index < appendix and lines[index].strip() and not lines[index].startswith("## "):
                if _BULLET.fullmatch(lines[index]):
                    break
                cells = _table_cells(lines[index], boundaries, index + 1)
                row_index += 1
                row = _kos_plain(cells[0])
                for col, cell in enumerate(cells):
                    visible = record_refs(cell, index + 1, (), 0)
                    units.append(Unit(
                        _kos_plain(visible), section, "table", group=group, row=row,
                        header=_kos_plain(headers[col]), role="table", row_index=row_index,
                        col=col, columns=columns, literals=_kos_literals(visible),
                    ))
                index += 1
            if row_index == 0:
                raise GradeReject("kos_syntax", f"line {number}: table has no data rows")
            ancestry.clear()
            last_note = None
            continue
        if bullet := _BULLET.fullmatch(body):
            if level > len(ancestry) or level >= 6 or (bullet[1] == "[" and level == 0):
                raise GradeReject("kos_syntax", f"line {number}: invalid list depth or orphan example")
            del ancestry[level:]
            parent = tuple(units[item].text for item in ancestry)
            fragment, tags, anchor = _suffixes(bullet[2], anchors, number)
            visible = record_refs(fragment, number, parent, level + 1)
            if not _meaningful(_kos_plain(visible)):
                if not any(transclusion for transclusion, _ in _kos_refs(fragment, number)):
                    raise GradeReject("kos_syntax", f"line {number}: empty note")
                last_note = None
                continue
            last_note = len(units)
            sibling_key = (section_line, *ancestry)
            group = "list:" + ".".join(map(str, sibling_key))
            siblings.setdefault(sibling_key, []).append(last_note)
            role = _ROLE.get(bullet[1], "")
            role = {"xor": "comparison", "vs": "comparison", "ortho": "exception", "seq": "sequence"}.get(
                tags.get("rel", ""), role
            )
            units.append(Unit(
                _kos_plain(visible), section, "runin" if "style" in tags else "list",
                level + 1, parent, group, role=role, marker=bullet[1],
                rel=tags.get("rel", ""), priority=tags.get("prio", ""),
                tag=tags.get("tag", ""), ref=anchor, literals=_kos_literals(visible),
                style=tags.get("style", ""),
            ))
            if ancestry:
                units[ancestry[-1]].leaf = False
            ancestry.append(last_note)
            continue
        if _REF.fullmatch(body) and body.startswith("!"):
            if level > len(ancestry) or level > 5:
                raise GradeReject("kos_syntax", f"line {number}: invalid plot note depth")
            del ancestry[level:]
            record_refs(body, number, tuple(units[item].text for item in ancestry), level)
            last_note = None
            continue
        if last_note is not None and level == units[last_note].depth and not body.startswith(("#", "|", "```")):
            visible = record_refs(body, number, units[last_note].parent, level)
            units[last_note].text = _words(units[last_note].text + " " + _kos_plain(visible))
            units[last_note].literals += _kos_literals(visible)
            continue
        raise GradeReject("kos_syntax", f"line {number}: expected a note, simple table or plot reference")

    if not any(unit.kind in {"table", "list", "runin"} for unit in units):
        raise GradeReject("kos_syntax", "no section with a content-bearing note or table")
    for children in siblings.values():
        branch = sum(units[child].marker not in {"[", "]"} for child in children) >= 2
        for child in children:
            units[child].branch = branch and units[child].marker not in {"[", "]"}
    for key in ("geometry", "shrink", "restore"):
        refs = _kos_refs(sheet[key], appendix + 1)
        if key == "geometry" and len({ref for _, ref in refs}) != len(refs):
            raise GradeReject("kos_reference", "duplicate geometry reference")
        ordinary_refs.update(ref for _, ref in refs)
    if plot_refs != set(plots) or anchors & set(plots) or ordinary_refs - (anchors | set(plots)):
        raise GradeReject("kos_reference", "unresolved, uncited or colliding plot/geometry reference")
    for ref, section, parent, depth, at in reversed(plots_in_notes):
        record = plots[ref]
        labels = [("figure", "")]
        if isinstance(record.get("caption"), str):
            labels.append(("caption", record["caption"]))
        if record["kind"] == "flow" and isinstance(record.get("nodes"), list):
            labels.extend(("figure", label) for label in record["nodes"] if isinstance(label, str))
        units[at:at] = [
            Unit(label, section, kind, depth, parent, ref, role="figure", ref=ref)
            for kind, label in labels if not label or _meaningful(label)
        ]
    return KosSheet(
        title, _kos_plain(sheet["meta"]), plots, units, plot_refs, sheet, anchors,
        {ref for _, ref in _kos_refs(sheet["geometry"], appendix + 1)},
    )


@dataclass
class _Inline:
    text: str
    kind: str = "text"
    children: list[_Inline] = field(default_factory=list)
    source: str = ""


@dataclass
class _Call:
    name: str
    content: list[list[_Block]]
    options: dict = field(default_factory=dict)


@dataclass
class _Line:
    indent: int
    parts: list[_Inline | _Call]
    marker: str = ""


@dataclass
class _Block:
    kind: str
    parts: list[_Inline | _Call] = field(default_factory=list)
    children: list[_Block] = field(default_factory=list)
    marker: str = ""
    call: _Call | None = None


_CALLS = {
    "masthead": (("title", "content"), {}),
    "twocol": (("content", "content"), {"split": "split"}),
    "threecol": (("content", "content", "content"), {}),
    "sec": (("content",), {"tag": "tag"}),
    "runin": (("content", "content"), {}),
    "ex": (("content",), {}),
    "supp": (("content",), {}),
    "note": (("content",), {}),
    "tint": (("content",), {}),
    "ltable": (None, {"columns": "columns", "size": "size", "zebra": "zebra"}),
    "fig": (("image",), {"caption": "content"}),
    "pagebreak": ((), {}),
}
_DEFAULT_SPLIT = Decimal("0.57"), Decimal("0.43")
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_LIST_MARK = re.compile(r"([-+]|[1-9][0-9]{0,2}\.) +(?=\S)")
_MARKUP_HEADING = re.compile(r"=+ +")
_LABEL = re.compile(r"<[A-Za-z0-9_-]+>")
_CITATION = re.compile(r"@[A-Za-z0-9_-]+")
_COMMENT_EDGE = re.compile(r"/\*|\*/")
_PIPE_DIVIDER = re.compile(r"^\s*\|?\s*:?(?:-{2,}|[–—]):?(?:\s*\|\s*:?(?:-{2,}|[–—]):?)+\s*\|?\s*$")
_MATH_NAME = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:\.[A-Za-z][A-Za-z0-9]*)*")
_MATH_NUM = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_MATH_SYMBOLS = set(
    """alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau
    upsilon phi chi psi omega Alpha Beta Gamma Delta Epsilon Zeta Eta Theta Iota Kappa Lambda Mu Nu Xi
    Omicron Pi Rho Sigma Tau Upsilon Phi Chi Psi Omega ell hbar infinity infty nabla partial times dot
    ast div plus.minus minus.plus eq eq.not equiv approx sim asymp lt lt.eq gt gt.eq le ge neq in in.not
    subset subset.eq supset supset.eq union inter emptyset RR NN ZZ QQ CC arrow.r arrow.l arrow.l.r
    arrow.r.double arrow.l.double arrow.l.r.double arrow.r.long arrow.l.long arrow.r.bar integral
    sum product lim log ln exp sin cos tan min max argmod oo upright dif degree floor.l floor.r
    ceil.l ceil.r ang perp parallel therefore because""".split()
)
_MATH_FUNCTIONS = set(
    "abs norm frac sqrt root floor ceil round vec hat tilde bar dot ddot bold upright italic cal bb op".split()
)
_MATH_TEXT = {
    "arrow.r": "→", "arrow.l": "←", "arrow.l.r": "↔", "arrow.r.double": "⇒",
    "arrow.l.double": "⇐", "arrow.l.r.double": "⇔", "arrow.r.long": "→", "arrow.l.long": "←",
    "times": "×", "dot": "·", "plus.minus": "±", "minus.plus": "∓",
    "lt.eq": "≤", "gt.eq": "≥", "le": "≤", "ge": "≥", "neq": "≠",
    "eq.not": "≠", "approx": "≈", "equiv": "≡", "lt": "<", "gt": ">", "eq": "=",
    "in": "∈", "in.not": "∉", "ell": "ℓ", "hbar": "ℏ", "infinity": "∞", "oo": "∞",
    "nabla": "∇", "partial": "∂", "ast": "∗", "div": "÷", "sim": "∼", "asymp": "≍",
    "subset": "⊂", "subset.eq": "⊆", "supset": "⊃", "supset.eq": "⊇",
    "union": "∪", "inter": "∩", "emptyset": "∅", "RR": "ℝ", "NN": "ℕ", "ZZ": "ℤ",
    "QQ": "ℚ", "CC": "ℂ", "sum": "∑", "product": "∏", "integral": "∫",
    "degree": "°", "perp": "⟂", "parallel": "∥",
}
_GREEK = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega"
_MATH_TEXT.update(zip(_GREEK.split(), "αβγδεζηθικλμνξοπρστυφχψω"))
_MATH_TEXT.update(zip(_GREEK.title().split(), "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"))
_ESCAPED_TEXT = frozenset(r'''\#[]<>@$*_`/:-+~="'!{()} ;&^|.'''.replace(" ", ""))
_SHORTHAND = {"---": "—", "--": "–", "...": "…", "~": "\u00a0"}


def _match_literal(text: str) -> str:
    for written, displayed in _SHORTHAND.items():
        text = text.replace(displayed, written if written != "~" else " ")
    return _words(text)


def _text_typst(text: str) -> str:
    # Unicode escape tokens are decoded as text by Typst without lexing their
    # values as markup. In particular, decoded '#', '[' and '\' cannot run code.
    return "".join(
        rf"\u{{{ord(char):x}}}" if char in _ESCAPED_TEXT or char.isspace() and char != " " else char
        for char in text
    )


def _string_typst(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


class _TypstParser:
    def __init__(self, text: str):
        if len(text) > 65_000 or not _valid_chars(text):
            raise GradeReject("typst_syntax", "invalid or oversized Typst body")
        self.text = text
        self.pos = 0

    def fail(self, detail: str):
        line = self.text.count("\n", 0, self.pos) + 1
        raise GradeReject("typst_syntax", f"line {line}: {detail}")

    def peek(self) -> str:
        return self.text[self.pos:self.pos + 1]

    def at(self, text: str) -> bool:
        return self.text.startswith(text, self.pos)

    def take(self, text: str) -> bool:
        if self.at(text):
            self.pos += len(text)
            return True
        return False

    def require(self, text: str):
        if not self.take(text):
            self.fail(f"expected {text!r}")

    def match(self, pattern: re.Pattern) -> str:
        match = pattern.match(self.text, self.pos)
        if match is None:
            return ""
        self.pos = match.end()
        return match[0]

    def comment(self) -> bool:
        if self.take("//"):
            end = self.text.find("\n", self.pos)
            self.pos = len(self.text) if end < 0 else end
            return True
        if not self.take("/*"):
            return False
        level = 1
        while level:
            match = _COMMENT_EDGE.search(self.text, self.pos)
            if match is None:
                self.fail("unclosed comment")
            self.pos = match.end()
            level += 1 if match[0] == "/*" else -1
            if level > 32:
                self.fail("comment nesting limit exceeded")
        return True

    def space(self):
        while self.peek():
            if self.peek() in " \t\n":
                self.pos += 1
            elif not self.comment():
                break

    def escaped(self, string: bool = False) -> str:
        self.require("\\")
        if self.take("u{"):
            hex_value = self.match(re.compile(r"[0-9A-Fa-f]{1,6}"))
            self.require("}")
            if not hex_value or int(hex_value, 16) > 0x10FFFF:
                self.fail("invalid Unicode escape")
            char = chr(int(hex_value, 16))
        else:
            char = self.peek()
            if not char or char.isspace() or (string and char not in ('"', "\\")):
                self.fail("unsupported escape")
            self.pos += 1
        if char in "\n\t" or not _valid_chars(char):
            self.fail("escape decodes to a control character")
        return char

    def quoted(self) -> str:
        self.require('"')
        result = []
        while (char := self.peek()) and char != '"':
            if char in "\n\t":
                self.fail("single-line string literal required")
            if char == "\\":
                result.append(self.escaped(string=True))
            else:
                result.append(char)
                self.pos += 1
        self.require('"')
        return "".join(result)

    def raw(self) -> _Inline:
        fence = self.match(re.compile(r"`+"))
        if len(fence) > 4:
            self.fail("inline raw delimiter too long")
        start = self.pos
        while (char := self.peek()) and char != "\n":
            if char == "`":
                closing = self.match(re.compile(r"`+"))
                if closing == fence:
                    body = self.text[start:self.pos - len(fence)]
                    if body.strip():
                        return _Inline(body, "raw")
                    self.fail("empty inline raw")
            else:
                self.pos += 1
        self.fail("unclosed or multiline raw")

    def math(self) -> _Inline:
        self.require("$")
        source = []
        visible = []
        groups = []
        closes = {")": "(", "]": "[", "}": "{"}
        while (char := self.peek()) and char != "$":
            if len(source) > 256 or char in "\n\t#`;":
                self.fail("unsupported or oversized inline math")
            if char == '"':
                value = self.quoted()
                source.append(_string_typst(value))
                visible.append(value)
                continue
            if char == "\\":
                value = self.escaped()
                if value not in "/{}[]()_%$":
                    self.fail("unsupported math escape")
                source.append("\\" + value)
                visible.append(value)
                continue
            if name := self.match(_MATH_NAME):
                function = name in _MATH_FUNCTIONS and self.at("(")
                if len(name) != 1 and name not in _MATH_SYMBOLS and not function:
                    self.fail(f"unsupported math name {name!r}")
                if self.at("(") and len(name) > 1 and not function:
                    self.fail(f"unsupported math function {name!r}")
                source.append(name)
                visible.append(_MATH_TEXT.get(name, name))
                continue
            if number := self.match(_MATH_NUM):
                source.append(number)
                visible.append(number)
                continue
            if char in "([{":
                groups.append(char)
                if len(groups) > 12:
                    self.fail("math nesting limit exceeded")
            elif char in closes:
                if not groups or groups.pop() != closes[char]:
                    self.fail("unbalanced math grouping")
            elif char not in " +-*/=<>!|:.,_^~%&'" and not (
                char.isalpha() or unicodedata.category(char) in {"Sm", "Nd"}
            ):
                self.fail(f"unsupported math token {char!r}")
            if self.at("//") or self.at("/*"):
                self.fail("comments are not supported in math")
            source.append(char)
            visible.append(char)
            self.pos += 1
        self.require("$")
        math = "".join(source).strip()
        if not math or groups or len(math) > 1024:
            self.fail("empty, unbalanced or oversized inline math")
        return _Inline(_words("".join(visible)), "math", source=math)

    def inline(self, depth: int, stop: str = "", restricted: bool = False) -> list[_Inline | _Call]:
        if depth > 16:
            self.fail("markup nesting limit exceeded")
        parts = []
        text = []

        def flush():
            if text:
                parts.append(_Inline("".join(text)))
                text.clear()

        while (char := self.peek()) and char != "\n" and char != stop:
            if char == "]":
                if stop and stop != "]":
                    self.fail("unclosed inline markup")
                break
            if self.at("https://") or self.at("http://"):
                text.append(self.match(re.compile(r"https?://[^\s\[\]<>]+")))
            elif self.comment():
                continue
            elif char == "\\":
                text.append(self.escaped())
            elif char == "#":
                if restricted:
                    self.fail("calls are not allowed inside inline emphasis or brackets")
                flush()
                parts.append(self.call(depth + 1))
            elif char == "`":
                flush()
                parts.append(self.raw())
            elif char == "$":
                flush()
                parts.append(self.math())
            elif char == "[":
                # Balanced literal bracket pairs are common in technical prose.
                self.pos += 1
                text.append("[")
                flush()
                parts.extend(self.inline(depth + 1, "]", restricted=True))
                self.require("]")
                text.append("]")
            elif char in "*_" and self.emphasis_opens(char):
                flush()
                self.pos += 1
                children = self.inline(depth + 1, char, restricted=True)
                self.require(char)
                if not _parts_text(children)[0].strip():
                    self.fail("empty emphasis")
                parts.append(_Inline("", "bold" if char == "*" else "emph", children))
            elif char == "<" and _LABEL.match(self.text, self.pos):
                self.fail("labels are not allowed")
            elif char == "@" and _CITATION.match(self.text, self.pos):
                self.fail("references are not allowed")
            else:
                shorthand = next((token for token in _SHORTHAND if self.at(token)), "")
                if shorthand:
                    text.append(_SHORTHAND[shorthand])
                    self.pos += len(shorthand)
                else:
                    text.append(" " if char == "\t" else char)
                    self.pos += 1
        flush()
        return parts

    def emphasis_opens(self, char: str) -> bool:
        prev = self.text[self.pos - 1:self.pos]
        after = self.text[self.pos + 1:self.pos + 2]
        if after == char or after.isspace():
            if char == "*" and (after == "*" or not prev.isalnum()):
                self.fail("expected single-delimiter inline emphasis")
            return False
        return bool(after) and not prev.isalnum()

    def content(self, depth: int) -> list[_Block]:
        self.require("[")
        result = self.blocks(depth, close=True)
        self.require("]")
        return result

    def blocks(self, depth: int = 0, close: bool = False) -> list[_Block]:
        if depth > 16:
            self.fail("content nesting limit exceeded")
        lines = []
        while self.peek() and not self.at("]"):
            indent = len(self.match(re.compile(r" *")))
            if self.at("\t"):
                self.fail("tabs cannot indent native lists")
            if _MARKUP_HEADING.match(self.text, self.pos):
                self.fail("use #sec for section headings")
            marker = self.match(_LIST_MARK).strip()
            parts = self.inline(depth)
            lines.append(_Line(indent, parts, marker))
            if not self.take("\n"):
                break
        if not close and self.peek():
            self.fail("unexpected closing bracket")
        return _structure(lines, self)

    def scalar(self, kind: str, depth: int):
        self.space()
        if kind == "content":
            return self.content(depth + 1)
        if kind == "title":
            self.require("doc-title")
            return "doc-title"
        if kind == "tag":
            value = self.quoted()
            if not value.strip() or len(value) > 48:
                self.fail("tag must be a short cue")
            return value
        if kind == "columns":
            number = self.match(re.compile(r"[2-8]"))
            if not number:
                self.fail("table columns must be an integer from 2 to 8")
            return int(number)
        if kind == "size":
            if self.take("7.8pt"):
                return "7.8pt"
            self.require("auto")
            return "auto"
        if kind == "zebra":
            if self.take("false"):
                return "false"
            self.require("auto")
            return "auto"
        if kind == "split":
            self.require("(")
            values = []
            for part in range(2):
                self.space()
                ratio = self.match(re.compile(r"[0-9]{1,2}(?:\.[0-9]{1,2})?%"))
                if not ratio:
                    self.fail("split entries must be literal percentages")
                values.append(Decimal(ratio[:-1]) / 100)
                self.space()
                if part == 0:
                    self.require(",")
            self.space()
            if self.take(","):
                self.space()
            self.require(")")
            if sum(values) != 1 or not Decimal("0.45") <= values[0] <= Decimal("0.60"):
                self.fail("split must sum to 100% with 45–60% on the left")
            return tuple(values)
        if kind == "image":
            self.require("image")
            self.space()
            self.require("(")
            self.space()
            path = self.quoted()
            if not re.fullmatch(rf"{_ID}\.svg", path):
                raise GradeReject("unresolved_asset", "expected a declared plot ID followed by .svg")
            self.space()
            self.require(",")
            self.space()
            self.require("width")
            self.space()
            self.require(":")
            self.space()
            self.require("100%")
            self.space()
            if self.take(","):
                self.space()
            self.require(")")
            return path[:-4]
        raise AssertionError(kind)

    def call(self, depth: int) -> _Call:
        self.require("#")
        name = self.match(_NAME)
        if name not in _CALLS:
            self.fail(f"call #{name or '?'} is outside the broadsheet grammar")
        positional, allowed = _CALLS[name]
        args = []
        options = {}
        if self.take("("):
            self.space()
            while not self.take(")"):
                start = self.pos
                key = self.match(_NAME)
                self.space()
                if key and self.take(":"):
                    if key not in allowed or key in options:
                        self.fail(f"unexpected or repeated #{name} argument {key!r}")
                    options[key] = self.scalar(allowed[key], depth)
                else:
                    self.pos = start
                    kind = self.positional(name, positional, len(args))
                    args.append(self.scalar(kind, depth))
                self.space()
                if self.take(")"):
                    break
                self.require(",")
                self.space()
        elif not self.at("[") or positional == ():
            self.fail(f"expected argument list for #{name}")
        while self.at("["):
            if self.positional(name, positional, len(args)) != "content":
                self.fail(f"unexpected content argument for #{name}")
            args.append(self.content(depth + 1))
        if positional is not None and len(args) != len(positional):
            self.fail(f"wrong number of arguments for #{name}")
        if name == "masthead":
            return _Call(name, [args[1]])
        if name == "fig":
            return _Call(name, [options["caption"]] if "caption" in options else [], {"ref": args[0]})
        return _Call(name, args, options)

    def positional(self, name: str, signature: tuple[str, ...] | None, index: int) -> str:
        if signature is None and index < 128:
            return "content"
        if signature is not None and index < len(signature):
            return signature[index]
        self.fail(f"too many positional arguments for #{name}")


def _parts_text(parts: list[_Inline | _Call]) -> tuple[str, tuple[str, ...], bool]:
    text = []
    literals = []
    has_prose = False
    for part in parts:
        if isinstance(part, _Call):
            if part.name != "runin":
                continue
            values = [_parts_text(_inline_parts(blocks, "run-in", empty=True)) for blocks in part.content]
            text.append(" — ".join(value[0] for value in values))
            literals.extend(literal for value in values for literal in value[1])
            has_prose |= any(not value[2] and _meaningful(value[0]) for value in values)
        elif part.children:
            value, children_literals, raw_only = _parts_text(part.children)
            text.append(value)
            literals.extend(children_literals)
            has_prose |= not raw_only and _meaningful(value)
        else:
            text.append(part.text)
            if part.kind == "raw":
                literals.append(part.text)
            else:
                has_prose |= _meaningful(part.text)
    value = "".join(text)
    return value, tuple(literals), bool(literals) and not has_prose


def _inline_parts(blocks: list[_Block], owner: str, *, empty: bool = False) -> list[_Inline | _Call]:
    if not blocks and empty:
        return []
    if (
        len(blocks) != 1 or blocks[0].kind != "paragraph"
        or any(isinstance(part, _Call) for part in blocks[0].parts)
    ):
        raise GradeReject("typst_syntax", f"#{owner} requires inline content")
    return blocks[0].parts


def _structure(lines: list[_Line], parser: _TypstParser) -> list[_Block]:
    """Derive list ancestry from native marker columns and continuation indentation."""
    root: list[_Block] = []
    stack: list[tuple[int, _Block]] = []
    previous: _Block | None = None
    for line in lines:
        plain, _, _ = _parts_text(line.parts)
        calls = [part for part in line.parts if isinstance(part, _Call) and part.name != "runin"]
        if not plain.strip() and not line.marker and not calls:
            previous = None
            continue
        while stack and line.indent < stack[-1][0]:
            stack.pop()
        target = stack[-1][1].children if stack else root
        if len(calls) > 1 or calls and (plain.strip() or line.marker):
            parser.fail("block calls must occupy their own line")
        if calls:
            target.append(_Block("call", call=calls[0]))
            previous = None
        elif line.marker:
            if len(stack) >= 6 or not plain.strip():
                parser.fail("empty list item or native list depth greater than six")
            item = _Block("list", line.parts, marker=line.marker)
            target.append(item)
            stack.append((line.indent + len(line.marker) + 1, item))
            previous = item
        elif "|" in plain and _PIPE_DIVIDER.fullmatch(plain):
            # Keep fake table syntax printable and independently scoreable.
            target.append(_Block("paragraph", [_Inline(plain.replace("–", "--").replace("—", "---"))]))
            previous = None
        elif plain.count("|") >= 2 and (plain.strip().startswith("|") or plain.strip().endswith("|")):
            target.append(_Block("paragraph", line.parts))
            previous = None
        elif previous is not None and (
            (previous.kind == "list" and stack and previous is stack[-1][1])
            or (previous.kind == "paragraph" and target and previous is target[-1])
        ):
            previous.parts.extend([_Inline(" "), *line.parts])
        else:
            previous = _Block("paragraph", line.parts)
            target.append(previous)
    return root


def _inline_typst(parts: list[_Inline | _Call]) -> str:
    result = []
    for part in parts:
        if isinstance(part, _Call):
            result.append(_emit_call(part, 0))
        elif part.kind == "raw":
            result.append(f"#raw({_string_typst(part.text)})")
        elif part.kind == "math":
            result.append(f"${part.source}$")
        elif part.kind in {"bold", "emph"}:
            name = "strong" if part.kind == "bold" else "emph"
            result.append(f"#{name}[{_inline_typst(part.children)}]")
        else:
            result.append(_text_typst(part.text))
    return "".join(result).strip(" ")


def _emit_content(blocks: list[_Block], indent: int) -> str:
    if not blocks:
        return "[]"
    if len(blocks) == 1 and blocks[0].kind == "paragraph":
        return f"[{_inline_typst(blocks[0].parts)}]"
    return "[\n" + _emit_blocks(blocks, indent + 2) + "\n" + " " * indent + "]"


def _emit_call(call: _Call, indent: int) -> str:
    name = call.name
    args = [_emit_content(blocks, indent) for blocks in call.content]
    options = call.options
    if name == "masthead":
        args.insert(0, "doc-title")
    if name == "fig":
        path = _string_typst(options["ref"] + ".svg")
        args = [f"caption: {value}" for value in args]
        args.insert(0, f"image({path}, width: 100%)")
    if "tag" in options:
        args.insert(0, "tag: " + _string_typst(options["tag"]))
    if "split" in options:
        pair = ", ".join(f"{value * 100:f}%" for value in options["split"])
        args.insert(0, f"split: ({pair})")
    for option in ("columns", "size", "zebra"):
        if option in options:
            args.insert(0, f"{option}: {options[option]}")
    return f"#{name}({', '.join(args)})"


def _emit_blocks(blocks: list[_Block], indent: int = 0) -> str:
    output = []
    prefix = " " * indent
    previous = ""
    for block in blocks:
        if previous == "paragraph" and block.kind == "paragraph":
            output.append("")
        if block.kind == "call":
            output.append(prefix + _emit_call(block.call, indent))
        elif block.kind == "list":
            output.append(prefix + block.marker + " " + _inline_typst(block.parts))
            if block.children:
                output.append(_emit_blocks(block.children, indent + len(block.marker) + 1))
        else:
            output.append(prefix + _inline_typst(block.parts))
        previous = block.kind
    return "\n".join(output)


@dataclass
class _Scope:
    page: int = 0
    rail: int = -1
    width: Decimal = Decimal(1)
    section: str = ""
    parent: tuple[str, ...] = ()
    depth: int = 0
    group: str = ""
    role: str = ""
    placement: str = ""
    comparison: str = ""
    comparison_col: int = -1


class _TypstSheetBuilder:
    def __init__(self, kos: KosSheet):
        self.kos = kos
        self.units: list[Unit] = []
        self.figures: list[Figure] = []
        self.splits: list[tuple[float, float]] = []
        self.literals: list[str] = []
        self.groups = 0
        self.nested_comparisons: set[int] = set()
        self.note_count = 0

    @staticmethod
    def fail(detail: str):
        raise GradeReject("typst_syntax", detail)

    def group(self, kind: str) -> str:
        self.groups += 1
        return f"{kind}:{self.groups}"

    def unit(self, parts: list[_Inline | _Call], scope: _Scope, kind: str, **fields) -> Unit:
        text, literals, raw_only = _parts_text(parts)
        self.literals.append(text)
        standalone_raw = raw_only and kind not in {"heading", "note", "masthead", "table_header"}
        unit = Unit(
            _words(text), scope.section, "raw" if standalone_raw else kind,
            scope.depth, scope.parent, scope.group, scope.rail, scope.page,
            role=scope.role, raw_only=raw_only, literals=literals, placement=scope.placement,
            comparison=scope.comparison, comparison_col=scope.comparison_col, **fields,
        )
        self.units.append(unit)
        return unit

    def inline(self, blocks: list[_Block], owner: str, *, empty: bool = False) -> list[_Inline | _Call]:
        parts = _inline_parts(blocks, owner, empty=empty)
        if not empty and not _meaningful(_parts_text(parts)[0]):
            self.fail(f"#{owner} requires content-bearing inline text")
        return parts

    def build(self, blocks: list[_Block]) -> TypstSheet:
        if not blocks or blocks[0].call is None or blocks[0].call.name != "masthead":
            self.fail("the first body node must be #masthead")
        masthead = self.inline(blocks[0].call.content[0], "masthead")
        meta = _parts_text(masthead)[0]
        if _match_literal(meta) != _match_literal(self.kos.meta):
            self.fail("masthead metadata must match the KOS Sheet")
        self.unit(masthead, _Scope(placement="chrome"), "masthead")

        pages: list[list[_Block]] = [[]]
        for block in blocks[1:]:
            if block.call and block.call.name == "pagebreak":
                if len(pages) == 2 or not pages[-1]:
                    self.fail("at most one pagebreak between nonempty pages")
                pages.append([])
            else:
                pages[-1].append(block)
        header_scope = _Scope()
        for page, page_blocks in enumerate(pages):
            primaries = [
                index for index, block in enumerate(page_blocks)
                if block.call and block.call.name == "twocol"
            ]
            if len(primaries) != 1:
                self.fail("each page requires exactly one top-level #twocol")
            index = primaries[0]
            before = page_blocks[:index]
            after = page_blocks[index + 1:]
            if self.band(before) and self.band(after):
                self.fail("only one spanning band per page is permitted")
            header_scope = replace(header_scope, page=page, placement="top", section="")
            self.walk(before, header_scope)
            primary = page_blocks[index].call
            split = primary.options.get("split", _DEFAULT_SPLIT)
            self.splits.append(tuple(map(float, split)))
            for rail, (content, width) in enumerate(zip(primary.content, split)):
                self.walk(content, replace(header_scope, rail=rail, width=width, placement="rail"))
            self.walk(after, replace(header_scope, placement="bottom"))
        return TypstSheet(
            _emit_blocks(blocks) + "\n", self.units, self.figures,
            self.splits, tuple(self.literals),
        )

    def band(self, blocks: list[_Block]) -> bool:
        count = 0
        previous_list = False
        for block in blocks:
            if block.call and block.call.name == "note":
                continue
            is_list = block.kind == "list"
            count += not (previous_list and is_list) and not (block.call and block.call.name == "sec")
            previous_list = is_list
        if count > 1:
            self.fail("a spanning band may contain one content block and its heading")
        return any(not block.call or block.call.name != "note" for block in blocks)

    def walk(self, blocks: list[_Block], scope: _Scope):
        index = 0
        while index < len(blocks):
            block = blocks[index]
            index += 1
            if block.kind == "list":
                end = index
                is_unordered = block.marker == "-"
                while end < len(blocks) and blocks[end].kind == "list" and (
                    (blocks[end].marker == "-") == is_unordered
                ):
                    end += 1
                self.list_items(blocks[index - 1:end], scope)
                index = end
            elif block.kind == "paragraph":
                self.paragraph(block.parts, scope)
            else:
                self.macro(block.call, scope)

    def paragraph(self, parts: list[_Inline | _Call], scope: _Scope):
        runins = [part for part in parts if isinstance(part, _Call)]
        for runin in runins:
            for content in runin.content:
                self.inline(content, "runin")
        self.unit(parts, scope, "runin" if runins else "paragraph")

    def list_items(self, items: list[_Block], scope: _Scope):
        if scope.depth >= 6:
            self.fail("total native list depth exceeds six")
        group = self.group("list")
        readings = [_parts_text(block.parts) for block in items]
        meaningful = [_meaningful(text) and not raw_only for text, _, raw_only in readings]
        siblings = sum(meaningful) >= 2 and scope.role not in {"example", "supp", "tint"}
        item_scope = replace(scope, group=group, depth=scope.depth + 1)
        for item, substantial in zip(items, meaningful):
            for part in item.parts:
                if isinstance(part, _Call):
                    for content in part.content:
                        self.inline(content, "runin")
            # Supplementary and exception wrappers do not create ordinary
            # sibling branches, but their actual list ancestry is retained.
            has_children = any(
                block.kind == "list" or block.call and block.call.name in {"ex", "supp"}
                for block in item.children
            )
            unit = self.unit(
                item.parts, item_scope, "list", branch=siblings and substantial,
                marker="[" if scope.role == "example" else item.marker, leaf=not has_children,
            )
            self.walk(item.children, replace(item_scope, parent=(*scope.parent, unit.text)))

    def macro(self, call: _Call, scope: _Scope):
        name = call.name
        if name in {"masthead", "pagebreak"}:
            self.fail(f"#{name} is only allowed in the document outline")
        elif name == "sec":
            if scope.depth:
                self.fail("#sec cannot be inside a list item")
            parts = self.inline(call.content[0], name)
            scope.section = _words(_parts_text(parts)[0])
            self.unit(parts, scope, "heading", tag=call.options.get("tag", ""))
        elif name in {"twocol", "threecol"}:
            self.comparison(call, scope)
        elif name == "ltable":
            self.table(call, scope)
        elif name == "fig":
            self.figure(call, scope)
        elif name == "note":
            parts = self.inline(call.content[0], name)
            note = _match_literal(_parts_text(parts)[0]).casefold()
            provenance = _match_literal(_kos_plain(self.kos.source)).casefold()
            if self.note_count or not provenance or (provenance not in note and note not in provenance):
                self.fail("#note requires matching KOS source provenance and may occur only once")
            self.note_count += 1
            self.unit(parts, replace(scope, rail=-1, role="provenance"), "note")
        else:
            self.wrapper(call, scope)

    def wrapper(self, call: _Call, scope: _Scope):
        contents = call.content[0]
        name = call.name
        role = "example" if name == "ex" else name
        if not contents:
            self.fail(f"#{name} cannot be empty")
        if name == "ex" and (not scope.depth or any(block.kind != "list" for block in contents)):
            self.fail("#ex requires an indented native list under its parent")
        if scope.role == role:
            self.fail(f"#{name} cannot be nested within itself")
        if name == "runin":
            self.fail("expected an inline run-in")
        self.walk(contents, replace(scope, role=role))

    def comparison(self, call: _Call, scope: _Scope):
        if scope.depth or scope.role or scope.comparison:
            self.fail("comparison bands cannot nest inside lists, callouts or other comparisons")
        if scope.rail >= 0:
            if scope.page in self.nested_comparisons:
                self.fail("at most one nested comparison band per page")
            self.nested_comparisons.add(scope.page)
        name = call.name
        group = self.group(name)
        widths = call.options.get("split", _DEFAULT_SPLIT) if name == "twocol" else (Decimal(1) / 3,) * 3
        for column, (blocks, width) in enumerate(zip(call.content, widths)):
            self.walk(blocks, replace(
                scope, group=group, width=scope.width * width, role="comparison",
                comparison=group, comparison_col=column,
            ))

    def table(self, call: _Call, scope: _Scope):
        columns = call.options.get("columns")
        if not columns or len(call.content) < columns * 2 or len(call.content) % columns:
            self.fail("#ltable requires a column count, header and complete data rows")
        cells = [_inline_parts(content, "ltable") for content in call.content]
        texts = [_words(_parts_text(parts)[0]) for parts in cells]
        if scope.width < Decimal("0.46") and columns > 2:
            compact = sum(
                all(len(text) <= 14 and len(text.split()) <= 2 for text in texts[col::columns])
                for col in range(columns)
            )
            if columns != 3 or compact < 2:
                self.fail("narrow #ltable permits three columns only with two compact tracks")
        group = self.group("table")
        cell_scope = replace(scope, group=group, role="table")
        for index, parts in enumerate(cells):
            row_index, col = divmod(index, columns)
            self.unit(
                parts, cell_scope, "table_header" if not row_index else "table",
                row=texts[row_index * columns] if row_index else "", header=texts[col],
                row_index=row_index, col=col, columns=columns,
            )

    def figure(self, call: _Call, scope: _Scope):
        ref = call.options["ref"]
        if ref not in self.kos.plots:
            raise GradeReject("unresolved_asset", f"missing declared plot {ref!r}")
        if any(figure.ref == ref for figure in self.figures):
            raise GradeReject("unresolved_asset", f"duplicate figure reference {ref!r}")
        if not call.content:
            self.fail("#fig requires a caption")
        parts = self.inline(call.content[0], "fig")
        caption = self.unit(parts, replace(scope, group=ref, role="figure"), "caption", ref=ref).text
        self.figures.append(Figure(ref, caption, scope.section, scope.page, scope.rail, ref, scope.placement))


def parse_typst(typ: str, kos_obj: KosSheet) -> TypstSheet:
    parser = _TypstParser(typ)
    blocks = parser.blocks()
    return _TypstSheetBuilder(kos_obj).build(blocks)
