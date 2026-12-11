"""Advisory checks for the submitted Tersheet envelope and Typst source."""

import json
import re
from bisect import bisect_right
from dataclasses import dataclass

from competition.broadsheet.scripts.broadsheet.syntax import GradeReject
from competition.broadsheet.scripts.render_tersheet_figure import render_record


@dataclass(frozen=True)
class Finding:
    code: str
    detail: str
    line: int | None = None


_FENCE = re.compile(r"[ \t]{0,3}(`{3,})[ \t]*([-\w]*)[ \t]*")


def _fences(text):
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        opening = _FENCE.fullmatch(lines[i])
        if opening is None:
            i += 1
            continue
        fence, kind = opening.groups()
        end = i + 1
        while end < len(lines) and lines[end].strip() != fence:
            end += 1
        yield kind, "\n".join(lines[i + 1 : end]), i, end
        i = end + 1


def split_response(text):
    """Find the two blocks; return an extractable Typst body even with extra prose."""
    text = text.replace("\r\n", "\n")
    lines = text.split("\n")
    blocks = list(_fences(text))
    kinds = [block[0] for block in blocks]
    covered = set()
    for _, _, start, end in blocks:
        covered.update(range(start, end + 1))
    findings = []
    if (
        kinds != ["kos", "typst"]
        or any(end == len(lines) for _, _, _, end in blocks)
        or any(line.strip() for i, line in enumerate(lines) if i not in covered)
    ):
        findings.append(Finding("envelope", "expected only one fenced kos block followed by one typst block"))
    kos = next((body for kind, body, _, _ in blocks if kind == "kos"), "")
    typst = next((body for kind, body, _, _ in blocks if kind == "typst"), None)
    return kos, typst, findings


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate plot key")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"invalid plot number {value}")


def render_declared_figure(kos, *, fonts=None):
    plots = [fence for fence in _fences(kos) if fence[0] == "plot"]
    if not plots:
        return None, []
    if len(plots) != 1:
        return None, [Finding("plot_count", "declare at most one plot")]
    _, plot, start, end = plots[0]
    if end > kos.count("\n") or len(plot) > 12_000:
        return None, [Finding("plot_json", "unclosed or oversized plot block", start + 1)]
    try:
        record = json.loads(plot, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    except (ValueError, RecursionError):
        return None, [Finding("plot_json", "expected a valid JSON record with unique keys", start + 1)]
    try:
        return render_record(record, fonts=fonts), []
    except GradeReject as error:
        return None, [Finding("plot_schema", error.detail, start + 1)]


_IDENT = re.compile(r"(?:[^\W\d]|_)[\w-]*")
_BACKTICKS = re.compile(r"`+")
_COMMENT = re.compile(r"/\*|\*/")
_STRING = re.compile(r'"(?:[^"\\]|\\.)*(?:"|$)', re.S)
_ESCAPE = re.compile(r"\\(?:u\{[0-9a-fA-F]{1,6}\}|.)", re.S)
_URL = re.compile(r"https?://[^\s\[\]<>`]+")
_STATEMENTS = {"set", "show", "let", "import", "include", "if", "for", "while", "return"}
_STYLE_CALLS = {
    "text",
    "page",
    "pagebreak",
    "par",
    "list",
    "enum",
    "terms",
    "heading",
    "columns",
    "table",
    "grid",
    "pad",
    "h",
    "v",
    "block",
    "box",
    "stack",
    "align",
    "move",
    "place",
    "rotate",
    "scale",
    "skew",
    "repeat",
    "hide",
    "rect",
    "square",
    "circle",
    "ellipse",
    "polygon",
    "line",
    "path",
    "curve",
}
_ASSET_CALLS = {
    "image",
    "read",
    "csv",
    "json",
    "toml",
    "yaml",
    "xml",
    "bibliography",
    "cbor",
    "plugin",
    "raw.theme",
    "pdf.attach",
}
_TEMPLATE_API = {"sheet", "sec", "details", "ledger", "note", "fig"}


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str
    offset: int
    depth: int


class _CodeTokens:
    """Recognize code islands in markup, contents in code, and literal boundaries.

    Typst alone decides whether the source is syntactically valid. Keep syntax
    errors and unsupported constructs from turning into linter exceptions.
    """

    def __init__(self, text):
        self.text = text
        self.i = 0
        self.tokens = []

    def emit(self, kind, value, depth):
        self.tokens.append(_Token(kind, value, self.i, depth))

    def skip_comment(self):
        if self.text.startswith("//", self.i):
            end = self.text.find("\n", self.i)
            self.i = len(self.text) if end < 0 else end
            return True
        if not self.text.startswith("/*", self.i):
            return False
        level = 1
        self.i += 2
        for match in _COMMENT.finditer(self.text, self.i):
            level += 1 if match[0] == "/*" else -1
            if not level:
                self.i = match.end()
                return True
        self.i = len(self.text)
        return True

    def skip_raw(self):
        opening = _BACKTICKS.match(self.text, self.i)
        for closing in _BACKTICKS.finditer(self.text, opening.end()):
            if closing[0] == opening[0]:
                self.i = closing.end()
                return
        self.i = len(self.text)

    def markup(self, depth=0, closing=""):
        while self.i < len(self.text):
            char = self.text[self.i]
            if char == closing:
                return
            if char == "#" and depth < 80:
                self.emit("symbol", char, depth)
                self.i += 1
                self.expression(depth)
            elif char == "[" and closing == "]" and depth < 80:
                self.i += 1
                self.markup(depth + 1, "]")
                if self.text[self.i : self.i + 1] == "]":
                    self.i += 1
            elif char == "$" and depth < 80:
                self.i += 1
                self.math(depth + 1)
            elif url := _URL.match(self.text, self.i):
                self.i = url.end()
            elif self.skip_comment():
                continue
            elif char == "`":
                self.skip_raw()
            elif escape := _ESCAPE.match(self.text, self.i):
                self.i = escape.end()
            else:
                self.i += 1

    def math(self, depth):
        while self.i < len(self.text):
            char = self.text[self.i]
            if char == "$":
                self.i += 1
                return
            if char == "#":
                self.emit("symbol", char, depth)
                self.i += 1
                self.expression(depth)
            elif self.skip_comment():
                continue
            elif char == '"':
                self.i = _STRING.match(self.text, self.i).end()
            elif escape := _ESCAPE.match(self.text, self.i):
                self.i = escape.end()
            elif self.text.startswith(("std.", "text("), self.i):
                self.expression(depth)
            elif name := _IDENT.match(self.text, self.i):
                self.i = name.end()
            else:
                self.i += 1

    def expression(self, depth):
        # After #, ordinary expressions end at the first non-postfix token.
        # Markup statements (#let, #show, ...) consume the remainder of the
        # statement; nested code groups may span lines.
        while (first := _IDENT.match(self.text, self.i)) and first[0] == "context":
            self.code_token(depth)
            while self.i < len(self.text):
                if self.text[self.i].isspace():
                    self.i += 1
                elif not self.skip_comment():
                    break
        if first and first[0] in _STATEMENTS:
            while self.i < len(self.text) and self.text[self.i] not in "\n;]$":
                self.code_token(depth)
            if self.text[self.i : self.i + 1] == ";":
                self.i += 1
            return
        if not first and self.text[self.i : self.i + 1] not in ('"', "(", "[", "{"):
            return
        self.code_token(depth)
        while self.i < len(self.text):
            if self.skip_comment():
                continue
            char = self.text[self.i]
            if char in "([":
                self.code_token(depth)
            elif char == "." and _IDENT.match(self.text, self.i + 1):
                self.code_token(depth)
                self.code_token(depth)
            else:
                break

    def code_token(self, depth):
        char = self.text[self.i]
        if char.isspace():
            self.i += 1
        elif self.skip_comment():
            return
        elif char == "`":
            self.emit("literal", "", depth)
            self.skip_raw()
        elif char == '"':
            match = _STRING.match(self.text, self.i)
            self.emit("string", match[0], depth)
            self.i = match.end()
        elif name := _IDENT.match(self.text, self.i):
            self.emit("name", name[0], depth)
            self.i = name.end()
        elif char == "$":
            self.i += 1
            self.math(depth + 1)
        else:
            self.emit("symbol", char, depth)
            self.i += 1
            if char in "([{" and depth < 80:
                close = {"(": ")", "[": "]", "{": "}"}[char]
                if char == "[":
                    self.markup(depth + 1, close)
                else:
                    while self.i < len(self.text) and self.text[self.i] != close:
                        self.code_token(depth + 1)
                if self.text[self.i : self.i + 1] == close:
                    self.emit("symbol", close, depth)
                    self.i += 1


def _only_trivia(text):
    scanner = _CodeTokens(text)
    while scanner.i < len(text):
        if text[scanner.i].isspace() or text[scanner.i] == ";":
            scanner.i += 1
        elif not scanner.skip_comment():
            return False
    return True


def _styled_call(call, tokens, values, start):
    if call.split(".")[0] not in _STYLE_CALLS or values[start : start + 1] not in (["("], ["["]):
        return False
    if call == "text":
        # A literal text wrapper does not override styling.
        if values[start] == "[":
            return False
        if (
            start + 1 < len(tokens)
            and tokens[start + 1].kind == "string"
            and (values[start + 2 : start + 3] == [")"] or values[start + 2 : start + 4] == [",", ")"])
        ):
            return False
    return True


def lint_typst(typst, has_figure):
    scanner = _CodeTokens(typst)
    scanner.markup()
    tokens = scanner.tokens
    values = [token.value for token in tokens]
    findings = []
    import_at = show_at = None
    figures = []
    for i, token in enumerate(tokens):
        if token.kind != "name" or values[i - 1 : i] == ["."]:
            continue
        name = token.value
        top_rule = token.depth == 0 and i > 0 and values[i - 1] == "#"
        if name == "import":
            if top_rule and import_at is None and values[i + 1 : i + 4] == ['"tersheet.typ"', ":", "*"]:
                import_at = i
            else:
                findings.append(("external_asset", "only the repo template import is allowed", token))
        elif name == "show":
            if top_rule and show_at is None and values[i + 1 : i + 6] == [":", "sheet", ".", "with", "("]:
                show_at = i
            else:
                findings.append(("style_override", "extra show rule", token))
        elif name == "set":
            findings.append(("style_override", "set rule", token))
        elif name == "let" and values[i + 1 : i + 2] and values[i + 1] in _TEMPLATE_API:
            findings.append(("style_override", f"redefinition of template helper {values[i + 1]}", token))
        elif name == "include":
            findings.append(("external_asset", "include is outside the Tersheet API", token))
        elif values[i - 1 : i] in (["set"], ["show"]):
            continue  # The containing rule already has a finding.
        else:
            end = i + 1
            while values[end : end + 1] == ["."] and end + 1 < len(tokens) and tokens[end + 1].kind == "name":
                end += 2
            call = ".".join(values[i:end:2]).removeprefix("std.")
            if (call in _ASSET_CALLS or call.split(".")[0] in _ASSET_CALLS) and values[end : end + 1] == ["("]:
                findings.append(("external_asset", f"use a declared plot via fig instead of {call}", token))
            elif _styled_call(call, tokens, values, end):
                findings.append(("style_override", f"direct {call} layout/styling", token))
            elif call == "fig" and values[end : end + 1] == ["("]:
                figures.append(token)
                if values[end + 1 : end + 2] != ['"figure.svg"'] or values[end + 2 : end + 3] not in ([","], [")"]):
                    findings.append(("plot_reference", 'fig must use the literal "figure.svg"', token))
                elif not has_figure:
                    findings.append(("plot_reference", "figure.svg has no valid declared plot", token))
    if import_at != 1 or not _only_trivia(typst[: tokens[0].offset]):
        findings.append(("template_import", 'start with #import "tersheet.typ": *', None))
    if (
        show_at is None
        or import_at is None
        or show_at != import_at + 5
        or not _only_trivia(typst[tokens[import_at + 3].offset + 1 : tokens[show_at - 1].offset])
    ):
        findings.append(("sheet_show", "follow the import with #show: sheet.with(...)", None))
    if has_figure and not figures:
        findings.append(("plot_reference", "declared plot is not referenced via fig", None))
    if len(figures) > 1:
        findings.append(("plot_reference", "use the declared plot once", figures[1]))
    line_ends = [match.start() for match in re.finditer("\n", typst)]
    return [
        Finding(code, detail, bisect_right(line_ends, token.offset) + 1 if token else None)
        for code, detail, token in findings
    ]
