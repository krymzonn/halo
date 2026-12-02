"""Deterministic source evidence, content transfer and editorial structure."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal, InvalidOperation
from statistics import mean
import re
import unicodedata

from .syntax import GradeReject, Unit, _MATH_TEXT


class ItemError(ValueError):
    """The source has no evidence that the deterministic grader can use."""


_TRANSLATE = str.maketrans({
    "−": "-", "‐": "-", "‑": "-", "‒": "–", "—": "–", "≤": "<=", "≥": ">=",
    "≠": "!=", "→": " -> ", "⇒": " -> ", "×": "*", "·": "*", "÷": "/",
    "\u00ad": "", "\u200b": "", "\u202f": "\u00a0", "\u2009": "\u00a0",
})
_WORD = re.compile(r"[^\W\d_][\w]*(?:[-'][^\W\d_][\w]*)*", re.UNICODE)
_STOP = set("""
    a an and are as at be been being both by can did do does during each either for from
    had has have if in into is it its may of on only or our per s so than that the their
    them then there these they this those to under use used uses using was we were when
    where which while will with would you your respectively about approximately observed
    result results measured measurement value values source reported
""".split())
_QUANTITY_GLUE = {"caption", "require", "requires", "required", "equal", "equals",
                  "start", "begin", "set", "reach", "yield", "amount", "total", "response"}
_SCOPE_GLUE = {"mode", "condition", "case", "operating", "configuration", "scenario"}
_ALIASES = {
    "latencies": "latency", "delays": "latency", "delay": "latency",
    "limits": "limit", "limiting": "limit", "thresholds": "threshold",
    "pipelines": "pipeline", "paths": "path", "throughput": "throughput",
    "errors": "error", "losses": "loss", "passes": "pass",
}
_NO = re.compile(r"\b(?:not|never|no|without|cannot|can't|doesn't|don't|isn't|neither|fails? to)\b", re.I)
_MODAL = {
    "proposal": re.compile(r"\b(?:propos\w*|recommend\w*|suggest\w*|plans? to|planned|would)\b", re.I),
    "optional": re.compile(r"\b(?:may|might|could|optionally|optional|can)\b", re.I),
    "required": re.compile(r"\b(?:must|required?|mandatory|shall|needs? to)\b", re.I),
    "restricted": re.compile(r"\b(?:only|solely|except|unless)\b", re.I),
}
_CONDITION = re.compile(
    r"\b(in case of|only if|provided that|relative to|compared (?:with|to)|"
    r"as opposed to|versus|vs\.?|against|when|unless|while|under|during|if|in|with|at|per)\s+(.+)", re.I
)
_UNITS = {
    "%": "%", "percent": "%", "per cent": "%", "pct": "%",
    "pp": "pp", "percentage point": "pp", "percentage points": "pp",
    "seconds": "s", "second": "s", "sec": "s", "milliseconds": "ms",
    "millisecond": "ms", "microseconds": "µs", "microsecond": "µs", "us": "µs",
    "minutes": "min", "minute": "min", "hours": "h", "hour": "h",
    "watts": "W", "watt": "W", "volts": "V", "volt": "V",
    "deg c": "°C", "degrees c": "°C", "celsius": "°C", "° c": "°C",
    "deg f": "°F", "degrees f": "°F", "fahrenheit": "°F", "° f": "°F",
    "degrees": "°", "degree": "°", "ohm": "Ω", "ohms": "Ω", "µm": "µm",
    "/s": "/s", "x": "x", "×": "x", "*": "x",
}
_SYMBOL_UNITS = """
    % ‰ ° °C °F K pp dB dBm ppm bpw bps kbps Mbps Gbps Hz kHz MHz GHz THz
    ns µs ms s min h kB KB MB GB TB KiB MiB GiB TiB B mm cm km m µm nm
    kg mg µg g mV kV V µA mA A mW kW MW W Wh kWh MJ J kJ Pa kPa MPa GPa bar
    atm rpm dpi PPI ppi mol mmol µmol L mL kΩ MΩ Ω N kN F pF nF µF C Ah mAh
    s^-1 m/s mm/s km/h m/s^2 m^2 mm^2 m^3 kg/m^3 g/cm^3 W/m^2 V/m A/m µmol/L L/min mL/min
    tokens/s samples/s requests/s req/s frames/s ops/s x
""".split()
_UNIT_RE = re.compile(
    r"\s*(" + "|".join(
        re.escape(unit) for unit in sorted(set(_SYMBOL_UNITS) | set(_UNITS), key=lambda x: (-len(x), x))
        if unit not in {"×", "*"}
    ) + r")(?![\w/])"
)
_NUM = r"[+\-]?(?:(?:\d{1,3}(?:[,\xa0]\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+\-]?\d+)?"
_VALUE = re.compile(rf"(?<![\w.\-])(?:[+-][ \t]+)?{_NUM}(?!\d)")
_DATE = re.compile(r"(?<![\w-])(?:19|20)\d{2}-\d{2}-\d{2}(?![\w-])")
_RANGE = re.compile(rf"\s*(?:–|-|\bto\b|\band\b)\s*({_NUM})(?![\d.]|,\d)", re.I)
_COMPARATORS = (
    ("<=", r"<=|=<|at most|no more than|not (?:above|over|greater than|exceeding)|up to|"
           r"(?:maximum|max|cap|ceiling)(?: (?:of|at|is|is set to))?\s*[:=]?"),
    (">=", r">=|=>|at least|no less than|not (?:below|under|less than)|"
           r"(?:minimum|min|floor)(?: (?:of|at|is|is set to))?\s*[:=]?"),
    ("<", r"<|less than|fewer than|below|under"),
    (">", r">|greater than|more than|above|over|exceeds?"),
    ("!=", r"!=|not equal to"),
    ("~", r"~|≈|about|approximately|roughly|around"),
    ("range", r"between|from"),
    ("=", r"=|exactly"),
)
_COMPARATOR_RE = re.compile(
    r"(?:" + "|".join(f"(?P<c{i}>{expr})" for i, (_, expr) in enumerate(_COMPARATORS))
    + r")\s*$", re.I
)
_MARKER = re.compile(r"^(?:[-*+]\s+|(?:\(?\d{1,3}[.)]|[IVXLCDM]{1,8}[.)])\s+)")
_STRUCTURAL = re.compile(
    r"\b(?:fig(?:ure)?|table|section|chapter|appendix|page|step|stage|example|"
    r"phase|level|part|equation|eq)\.?\s*$", re.I
)
_REFERENCES = re.compile(r"^(?:references|bibliography|works cited|further reading)$", re.I)
_EXCLUDED = {"heading", "masthead", "footer", "header", "tag", "colophon", "provenance",
             "note", "raw", "code", "chrome", "label", "table_header", "figure"}
_RELATIONS = {
    "increase": r"increas\w*|ris(?:e|es|ing)|rais\w*|grow\w*|boost\w*|improv\w*|higher",
    "decrease": r"decreas\w*|declin\w*|reduc\w*|lower\w*|fall\w*|drop\w*|cut\w*",
    "prevent": r"prevent\w*|avoid\w*|block\w*|prohibit\w*|inhibit\w*|disable\w*|stops?",
    "enable": r"enabl\w*|allow\w*|permit\w*|unlock\w*|support\w*",
    "cause": r"caus\w*|trigger\w*|produc\w*|leads? to|results? in|driv\w*",
    "depend": r"depends? on|rel(?:ies|y) on|require\w*|need\w*",
    "follow": r"follows?|succeeds?|occurs? after",
    "precede": r"precedes?|before",
    "path": r"feeds? into|routes? to|passes? to|sends? to|flows? (?:into|to)|->",
    "compare": r"versus|vs\.?|outperform\w*|prefer\w*|whereas|unlike",
    "exclude": r"exclud\w*|omit\w*|lack\w*|without",
    "include": r"includ\w*|contain\w*|consists? of|compris\w*|has|have",
    "purpose": r"designed for|intended for|used? for|propos\w*(?=\s+for)",
    "deploy": r"deploy\w*|install\w*|use[ds]?|activat\w*|run[ns]?|appl(?:ies|y|ied)",
    "action": r"filter\w*|reject\w*|isolat\w*|compar\w*|calibrat\w*|trips?|"
              r"hold\w*|clamp\w*|releas\w*|restor\w*|record\w*|select\w*|"
              r"validat\w*|check\w*|recover\w*|protect\w*|keep\w*|retain\w*|"
              r"convert\w*|store\w*|separat\w*|split\w*|estimat\w*|remov\w*|"
              r"measur\w*|detect\w*|monitor\w*|maintain\w*|track\w*|"
              r"aggregat\w*|collect\w*|compress\w*|reset\w*|sample\w*|"
              r"nam(?:e|es|ing)|identif\w*|locat\w*|describ\w*|enumerat\w*|"
              r"break\w*|mark\w*|group\w*|authoriz\w*|transfer\w*|qualif\w*|"
              r"clear\w*|report\w*|meter\w*|carr(?:ies|y)|chang\w*|fragment\w*|"
              r"rotat\w*|reshap\w*|replac\w*|emit\w*|read\w*|assembl\w*|"
              r"accommodat\w*|drain\w*|recirculat\w*|actuat\w*|"
              r"constrain\w*|match\w*|govern\w*|rang\w*|persist\w*|write\w*|"
              r"save[ds]?|rout(?:e|es|ing)|seat\w*|center\w*|shield\w*|"
              r"log(?:s|ged|ging)?|confirm\w*|verif\w*|stabiliz\w*|signal\w*|"
              r"choose[sn]?|switch\w*|determin\w*|reflect\w*|show\w*|"
              r"record\w*|captur\w*|accelerat\w*|slow\w*|establish\w*",
    "attribute": r"is|are|remain\w*|behav\w*|becom\w*|works?",
}
_RELATION_RE = re.compile(
    r"|".join(rf"(?P<r{i}>\b(?:{pattern})\b{'|->' if name == 'path' else ''})"
             for i, (name, pattern) in enumerate(_RELATIONS.items())), re.I
)
_RELATION_NAMES = tuple(_RELATIONS)
_CAVEAT = re.compile(
    r"\b(?:caveat|exception|independent(?:ly)? of|regardless of|does not apply|"
    r"not valid|must not|unless|only (?:if|when|under|in)|do not|never)\b", re.I
)
_INDEPENDENT = re.compile(
    r"\b(?:caveat|exception|independent(?:ly)? of|regardless of|does not apply|not applicable)\b", re.I
)
_CONTRAST = re.compile(
    r"\b(?:versus|vs\.?|whereas|in contrast|on the other hand|either\b.+\bor|"
    r"alternatives|trade-?off|outperform\w*|compared (?:to|with))\b", re.I
)
_CURVE = re.compile(
    r"\b(?:curves?|crossovers?|breakpoints?|regime boundaries|phase boundaries|"
    r"piecewise|sweep|regimes?|saturat\w*)\b", re.I
)
_FLOW = re.compile(
    r"\b(?:pipeline|flow path|signal path|data path|multi-hop|sequence)\b", re.I
)
_TABLE_DIVIDER = re.compile(r"^\s*\|?\s*:?-{2,}:?(?:\s*(?:\|\s*|\s+):?-{2,}:?)+\s*\|?\s*$")
_POINTS = re.compile(rf"\(\s*{_NUM}\s*,\s*{_NUM}\s*\)(?:\s*,\s*\(\s*{_NUM}\s*,\s*{_NUM}\s*\))+")
_LEAK = re.compile(
    r"(?<![\w-])(?:rel|prio|tag)[ \t]*:[ \t]*[\w-]*|"
    r"(?<![\w-])style\s*:\s*runin\b|!?\[\[\s*#\^[^\]\n]+\]\]|"
    r"\bOrthogonal\s*:", re.I
)
_BOILERPLATE = re.compile(
    r"(?:overview|summary|placeholder|more details|details here|not applicable|"
    r"hello world|lorem ipsum(?: .*)?|to be determined|tbd|todo|test|foo|bar|baz)"
)


@dataclass(frozen=True)
class _Passage:
    unit: Unit
    index: int
    offset: int = -1


@dataclass(frozen=True)
class _Claim:
    passage: _Passage
    text: str
    offset: int
    category: str
    relation: str
    left: tuple[str, ...]
    right: tuple[str, ...] = ()
    condition: tuple[str, ...] = ()
    polarity: bool = False
    modality: tuple[str, ...] = ()
    comparator: str = ""
    value: tuple[str, ...] = ()
    measure: str = ""
    rank: int = 0


@dataclass(frozen=True)
class _PreparedSource:
    source: str
    passages: list[_Passage]
    aliases: dict[str, str]
    claims: list[_Claim]


def _normal(text):
    # Normalize subscript digits and typography without lowercasing scientific units.
    return unicodedata.normalize("NFKC", text.translate(_TRANSLATE).replace("\u00a0", "\uf000")) \
        .translate(_TRANSLATE).replace("\uf000", "\u00a0").replace("μ", "µ")


def _plain(text):
    text = _normal(text).replace(r"\/", "/").replace("\\<", "<").replace("\\>", ">")
    text = re.sub(r"\[([^\]]+)]\((?:https?://|#)[^)]*\)", r"\1", text)
    text = re.sub(r"(?<![\w*])\*+([^\s*](?:[^*\n]*?[^\s*])?)\*+(?![\w*])", r"\1", text)
    return text.strip()


def _stem(word, aliases):
    word = word.casefold()
    if word in aliases:
        return aliases[word]
    if word in _ALIASES:
        return _ALIASES[word]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _terms(text, aliases, *, keep_markers=False):
    text = _TYPST_STYLE.sub(r"\1", _latex_math(text))
    for phrase, acronym in aliases.items():
        text = re.sub(r"\b" + r"\s+".join(map(re.escape, phrase.split())) + r"\b", acronym, text, flags=re.I)
    terms = []
    for match in _WORD.finditer(text):
        for word in match.group().split("-"):
            folded = word.casefold()
            if folded in _STOP and not (keep_markers and word.isupper()):
                continue
            terms.append(_stem(word, aliases))
    return tuple(dict.fromkeys(terms))


def _aliases(source):
    aliases = {}
    pattern = r"((?:[A-Za-z][A-Za-z-]+\s+){1,5}[A-Za-z][A-Za-z-]+)\s+\(([A-Z][A-Z0-9-]{1,12})\)"
    for match in re.finditer(pattern, source):
        words, acronym = match.groups()
        expanded = words.split()
        for length in range(2, len(expanded) + 1):
            if "".join(word[0] for word in expanded[-length:]).upper() == acronym:
                aliases[" ".join(expanded[-length:]).casefold()] = acronym.casefold()
                break
    return aliases


def _clean_source(text):
    text = re.sub(r"\b(?:edited )?excerpt\b.*?\((?:19|20)\d{2}-\d\d-\d\d\)", "", text, flags=re.I)
    text = re.sub(r"\[(?:\d+(?:\s*[,–-]\s*\d+)*)\]|\[\^\w+\]", "", text)
    text = re.sub(r"\([A-Za-z][^()]{0,55},\s*(?:19|20)\d{2}[a-z]?\)", "", text)
    return re.sub(r"https?://\S+|\bdoi:\s*\S+", "", text, flags=re.I)


def _split_row(line, pipe):
    if pipe:
        return [cell.strip() for cell in line.strip().strip("|").split("|")]
    return re.split(r"\s{2,}", line.strip())


def _source_passages(source):
    rows = source.splitlines(keepends=True)
    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + len(row))
    passages = []
    section = ""
    parents = []
    fenced = False
    index = 0
    while index < len(rows):
        raw = rows[index].rstrip("\r\n")
        text = raw.strip()
        offset = offsets[index] + len(raw) - len(raw.lstrip())
        index += 1
        if text.startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if not text or (fenced and not re.search(r"(?<![<>!=])=(?!=)", text)):
            continue
        heading = re.match(r"^#{1,6}\s+(.+)$", text)
        if heading or (text.endswith(":") and len(text.split()) <= 7 and not _VALUE.search(text)):
            section = _plain(heading[1] if heading else text[:-1])
            parents = []
            continue
        if _REFERENCES.fullmatch(section):
            continue
        if index < len(rows) and _TABLE_DIVIDER.fullmatch(rows[index].strip()):
            pipe = "|" in text
            header = _split_row(text, pipe)
            group = f"source-table-{offset}"
            index += 1
            while index < len(rows):
                record = rows[index].strip()
                cells = _split_row(record, pipe)
                if len(cells) != len(header) or not all(cells):
                    break
                for column, cell in enumerate(cells[1:], 1):
                    unit = Unit(text=_clean_source(cell), section=section, kind="table",
                                row=_plain(cells[0]), header=_plain(header[column]), group=group)
                    cell_offset = rows[index].find(cell, rows[index].find(cells[column - 1]) + len(cells[column - 1]))
                    passages.append(_Passage(unit, len(passages), offsets[index] + max(0, cell_offset)))
                index += 1
            continue
        marker = _MARKER.match(text)
        depth = 0
        kind = "paragraph"
        if marker:
            text = text[marker.end():]
            offset += marker.end()
            depth = len(raw) - len(raw.lstrip())
            while parents and parents[-1][0] >= depth:
                parents.pop()
            kind = "list"
        else:
            parents = []
        if re.fullmatch(r"[-–=_*|:\s]+", text):
            continue
        unit = Unit(text=_clean_source(text), section=section, kind=kind,
                    depth=len(parents) + 1 if marker else 0,
                    parent=tuple(parent for _, parent in parents))
        passages.append(_Passage(unit, len(passages), offset))
        if marker:
            parents.append((depth, unit.text))
    return passages


def _clauses(text):
    """Separate claims at prose boundaries; preserve decimals and abbreviations."""
    start = 0
    for boundary in re.finditer(r"(?<!\\);|\n|(?<!\b[A-Z])(?<!\bvs)(?<!\be\.g)(?<!\bi\.e)\.(?=\s+[A-Za-z])|"
                                r",(?=\s+(?:(?:and|but|whereas)\s+|[A-Za-z]_\w+\s*=|[A-Za-z]\s*=))",
                                text):
        raw_clause = text[start:boundary.start()]
        clause = raw_clause.strip(" ,")
        if clause:
            yield start + len(raw_clause) - len(raw_clause.lstrip(" ,")), clause
        start = boundary.end()
    clause = text[start:].strip(" ,")
    if clause:
        yield start, clause


def _modality(text):
    return tuple(name for name, pattern in _MODAL.items() if pattern.search(text))


def _condition(text, aliases):
    first = _CONDITION.search(text)
    if not first:
        return ()
    marker, scope = first.groups()
    scope = re.split(r"[,;]|[.!?]$", scope, maxsplit=1)[0]
    words = list(_terms(scope, aliases, keep_markers=True))
    for match in _VALUE.finditer(scope):
        measure, _ = _measure(scope, match.end())
        words.append(f"{_decimal(match[0])}{measure}")
    if _NO.search(scope):
        words.append("negative-scope")
    terms = tuple(dict.fromkeys(words))
    if not terms or len(terms) > 10:
        return ()
    if marker.lower() in {"relative to", "compared to", "compared with", "as opposed to",
                           "vs", "vs.", "versus", "against"}:
        return ("baseline", *terms)
    if marker.lower() == "unless":
        return ("unless", *terms)
    if marker.lower() == "per":
        return ("per", *terms)
    return terms


def _measure(text, start):
    match = _UNIT_RE.match(text, start)
    if not match:
        return "", start
    unit = match[1]
    if unit == "A" and re.match(r"\s+[a-z]\w+", text[match.end():]):
        return "", start
    return _UNITS.get(unit, unit), match.end()


def _header_measure(header):
    bare = header.strip()
    if bare in _UNITS or bare in _SYMBOL_UNITS:
        return _UNITS.get(bare, bare)
    for token in re.findall(r"\(([^()]+)\)|\[([^][]+)]", bare):
        unit = next(value for value in token if value)
        if unit in _UNITS or unit in _SYMBOL_UNITS:
            return _UNITS.get(unit, unit)
    return ""


def _decimal(raw):
    try:
        number = Decimal(re.sub(r"[,\s]", "", raw))
    except InvalidOperation:
        return None
    # Fixed-point formatting avoids Decimal context rounding and exponent blowups.
    if abs(number.adjusted()) > 512:
        return str(number)
    fixed = format(number, "f")
    return fixed.rstrip("0").rstrip(".") if "." in fixed and number else (fixed if number else "0")


_MATH_NAMES = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "Delta": "Δ",
    "epsilon": "ε", "theta": "θ", "lambda": "λ", "mu": "µ", "pi": "π",
    "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "omega": "ω",
    "times": "*", "dot": "*", "cdot": "*", "div": "/", "le": "<=", "leq": "<=",
    "ge": ">=", "geq": ">=", "neq": "!=",
}
_LATEX_NAMES = {
    **_MATH_TEXT, **_MATH_NAMES,
    "int": "∫", "prod": "∏", "infty": "∞", "imath": "ı", "jmath": "ȷ",
    "mp": "∓", "pm": "±", "cdots": "⋯", "ldots": "…", "dots": "…", "ldotp": ".",
    "prime": "'", "circ": "°", "rightarrow": "→", "longrightarrow": "→", "Rightarrow": "⇒",
    **{name: name for name in "sin cos tan log ln exp lim min max".split()},
    **dict.fromkeys(("left", "right", "big", "Big", "bigg", "Bigg"), ""),
    **dict.fromkeys(("displaystyle", "textstyle", "scriptstyle", "scriptscriptstyle",
                     "quad", "qquad", ",", ";", ":", "!", " "), " "),
    "%": "%", "{": "{", "}": "}", "_": "_",
}
_LATEX_COMMAND = re.compile(r"\\([A-Za-z]+|[,;:! %{}_])")
_LATEX_LAYOUT = re.compile(
    r"\\(?:begin|end)\s*\{[A-Za-z]+\*?\}|"
    r"\\\\(?:\[\s*[+-]?\d+(?:\.\d+)?[A-Za-z]+\s*])?|&(?=\s*=)"
)
_LATEX_ARG = r"\s*\{([^{}]*)}"
_LATEX_FRAC = re.compile(rf"\\[dt]?frac{_LATEX_ARG}{_LATEX_ARG}")
_LATEX_WRAPPER = re.compile(rf"\\(sqrt|vec|hat|mathbf|mathrm|text|operatorname|boxed){_LATEX_ARG}")
_LATEX_ACCENT = re.compile(r"\\(vec|hat)\s+([^\W\d_])(?![^\W\d_])")
_LATEX_SCRIPT = re.compile(r"([_^])\s*\{\s*([^{}]+?)\s*}")
_TYPST_FRAC_ARG = r"((?:[^(),]|\([^()]*\))+)"
_TYPST_FRAC = re.compile(rf"\bfrac\({_TYPST_FRAC_ARG},{_TYPST_FRAC_ARG}\)")
_TYPST_STYLE = re.compile(r'\b(?:upright|italic|bold)\(\s*"?([^")]+)"?\s*\)')
_MATH_TOKENS = re.compile(r"(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+\-]?\d+)?|[^\W\d_]+|"
                          r"<=|>=|!=|[+\-*/^_=<>(),∑∏∫∂∇√|…⋯]")
_MATH_OPERATORS = re.compile(r"[∑∏∫∂∇√]|\b(?:sqrt|hat|vec)\(|\b(?:sin|cos|tan|ln|log|exp)(?=[\s(^])")
# A sum's index can contain an equality; don't admit unscoped equation chains.
_MATH_RHS = re.compile(r"(?:[\w\s.+\-*/^(),∑∏∫∂∇√|…⋯]|_\([\w\s.+\-*/]+=[\w\s.+\-*/]+\))+")
_EQUATION = re.compile(
    r"(?<![\w])(?P<left>[^\W\d_]\w{0,14}(?:\([\w, ]{1,18}\)(?:_\w{1,14})?)?)"
    r"\s*(?P<op>=(?!=))\s*(?P<right>[^;:$\n]+)", re.UNICODE
)


def _fraction(match):
    def operand(value):
        value = value.strip()
        if re.fullmatch(r"[\w.]+|(?:sqrt|hat|vec)\([^()]*\)", value):
            return value
        return f"({value})"

    return f" {operand(match[1])}/{operand(match[2])} "


def _latex_math(text):
    """Normalize common MathJax macros without treating prose as math."""
    if "\\" not in text:
        return text
    text = _LATEX_LAYOUT.sub(lambda match: ";" if match[0].startswith(r"\\") else " ", text)
    text = _LATEX_COMMAND.sub(lambda match: _LATEX_NAMES.get(match[1], match[0]), text)
    text = _LATEX_ACCENT.sub(r"\1(\2)", text)
    # Rewrite innermost arguments first; keep the same nesting bound as Typst math.
    for _ in range(12):
        previous = text
        text = _LATEX_FRAC.sub(_fraction, text)
        text = _LATEX_WRAPPER.sub(
            lambda match: (f"{match[1]}({match[2].strip()})"
                           if match[1] in {"sqrt", "vec", "hat"} else match[2].strip()), text
        )
        text = _LATEX_SCRIPT.sub(
            lambda match: (match[1] + match[2] if match[2].isalnum()
                           else f"{match[1]}({match[2]})"), text
        )
        if text == previous:
            break
    return text


def _math_text(text):
    text = _normal(_latex_math(text)).strip().replace(r"\/", "/").replace("\\<", "<").replace("\\>", ">")
    text = _TYPST_FRAC.sub(_fraction, text)
    text = _TYPST_STYLE.sub(r"\1", text)
    return re.sub(r"\b([A-Za-z]+)\b", lambda match: _MATH_NAMES.get(match[1], match[0]), text)


def _equations(text):
    for match in _EQUATION.finditer(text):
        left = match["left"]
        right = match["right"]
        # Stop at an explanatory clause, leaving units and prose outside the formula.
        right = re.split(r",\s+(?=[A-Za-z])|\s+(?=[A-Za-z]{2,}\s+[A-Za-z]{2,})|"
                         r"\.(?=\s|$)|`", right, maxsplit=1)[0].strip()
        if not right:
            continue
        special_operator = _MATH_OPERATORS.search(right)
        operator = special_operator or re.search(r"(?<![eE])[+\-*/^]", right[1:])
        symbolic = bool(re.fullmatch(r"[^\W\d_](?:_[A-Za-z0-9]+)?", right))
        if not operator and not symbolic and not re.fullmatch(_NUM, right):
            continue
        if not operator and not symbolic and not re.fullmatch(r"[^\W\d_](?:_[A-Za-z0-9]+)?", left):
            continue
        if not _MATH_RHS.fullmatch(right):
            continue
        if not special_operator and re.search(r"[A-Za-z0-9]\s+[A-Za-z0-9]", right):
            continue
        tokens = _MATH_TOKENS.findall(f"{left}={right}")
        value = tuple(_decimal(token) if re.fullmatch(_NUM, token) else token for token in tokens)
        # Parentheses around a single atom are Typst/LaTeX notation, not grouping.
        compact = " ".join(value)
        compact = re.sub(r"\( ([\w.]+(?: _ [\w.]+)?) \)", r"\1", compact)
        yield match.start(), match.start("right") + len(right), tuple(compact.split()), left


def _value_matches(text):
    for match in _VALUE.finditer(text):
        start, end = match.span()
        unit, unit_end = _measure(text, end)
        if not unit and text[end:end + 1] == "*" and not text[end + 1:end + 2].isdigit():
            unit, unit_end = "x", end + 1
        range_match = _RANGE.match(text, unit_end)
        if not unit and end < len(text) and (text[end].isalnum() or text[end] in "._"):
            continue
        if range_match and range_match[0].lstrip().startswith("and"):
            if not re.search(r"\bbetween\s*$", text[:start], re.I):
                range_match = None
        if range_match and range_match[1].startswith("+") and "-" in range_match[0]:
            range_match = None
        if range_match:
            second_unit, second_end = _measure(text, range_match.end())
            next_character = text[range_match.end():range_match.end() + 1]
            if (unit and second_unit and unit != second_unit
                    or (not second_unit and (next_character.isalnum() or next_character == "_"))):
                range_match = None
            else:
                yield start, second_end, (match[0], range_match[1]), unit or second_unit
        if not range_match:
            yield start, unit_end, (match[0],), unit


def _binding(unit, terms, aliases):
    row = _terms(_plain(unit.row), aliases, keep_markers=True)
    header = _terms(_plain(unit.header), aliases, keep_markers=True)
    return tuple(dict.fromkeys((*row, *header, *terms)))


def _quantitative(passage, clause, offset, aliases, previous=()):
    text = _math_text(clause)
    if _POINTS.search(text):
        return
    front = re.match(r"^\s*(?:at|when|if|under|during|in)\b[^,]+,", text, re.I)
    initial_condition = _condition(front[0].rstrip(","), aliases) if front else ()
    equations = list(_equations(text))
    for start, end, value, symbol in equations:
        prefix = text[:start].rsplit(",", 1)[-1]
        suffix = text[end:]
        yield _Claim(
            passage, clause, offset + start, "equation", "equation",
            (symbol,), condition=_condition(suffix, aliases) or initial_condition or _condition(prefix, aliases),
            polarity=bool(_NO.search(prefix)), modality=_modality(prefix),
            value=value, rank=1,
        )
    values = []
    dates = list(_DATE.finditer(text))
    for match in dates:
        prefix = text[:match.start()]
        if not re.search(r"\b(?:effective|since|until|as of|before|after|through|"
                         r"introduc\w*|adopt\w*|publish\w*|valid\w*|start\w*|ends?)\b", prefix, re.I):
            continue
        try:
            normalized_date = date.fromisoformat(match[0]).isoformat()
        except ValueError:
            continue
        relation = _terms(prefix, aliases, keep_markers=True)[-8:]
        yield _Claim(passage, clause, offset, "number", "quantity", _binding(passage.unit, relation, aliases),
                     condition=_condition(text[match.end():], aliases), comparator="=",
                     value=(normalized_date,), measure="date", rank=3)
    for candidate in _value_matches(text):
        start, end, _, _ = candidate
        if front and start < front.end():
            continue
        if any(start < match.end() and end > match.start() for match in dates):
            continue
        if values and start < values[-1][1]:
            continue
        if any(start < upper and end > lower for lower, upper, _, _ in equations):
            continue
        if values and re.match(r"^\s*(?:,\s*)?(?:under|during|when|if|unless|at|in|"
                               r"relative to|compared (?:with|to)|against)\s*$",
                               text[values[-1][1]:start], re.I):
            # The second number qualifies the first: e.g. 6 ms under 80% load.
            continue
        values.append(candidate)
    edge = front.end() if front else 0
    for index, (start, end, raw, stated_unit) in enumerate(values):
        prefix = text[edge:start]
        edge = end
        suffix = text[end:values[index + 1][0] if index + 1 < len(values) else len(text)]
        # A value immediately following a structural label is not a quantity.
        if _STRUCTURAL.search(prefix) and not stated_unit:
            continue
        if re.search(r"\b(?:version|revision|release|edition|ref(?:erence)?|citation)\s*$", prefix, re.I):
            continue
        comparator_match = _COMPARATOR_RE.search(prefix)
        if comparator_match and comparator_match.start() > 0:
            if prefix[comparator_match.start()].isalpha() and prefix[comparator_match.start() - 1].isalnum():
                comparator_match = None
        comparator = _COMPARATORS[int(comparator_match.lastgroup[1:])][0] if comparator_match else "="
        context = prefix[:comparator_match.start()] if comparator_match else prefix
        if comparator == "=":
            limit = re.search(r"\b(max(?:imum)?|min(?:imum)?|upper limit|lower limit)\b(?=\s+\w)", context, re.I)
            if limit:
                comparator = ">=" if limit[0].lower().startswith(("min", "lower")) else "<="
                context = context[:limit.start()] + context[limit.end():]
        condition = _condition(suffix, aliases) or initial_condition
        if not condition and comparator_match and re.search(
            r"\b(?:mode|condition|scenario|case|workload|load|profile)\s*$", context, re.I
        ):
            scope = _CONDITION.search(context)
            if scope:
                condition = _condition(scope[0], aliases)
                context = context[:scope.start()]
        tail = _CONDITION.split(suffix, maxsplit=1)[0].split(",", 1)[0]
        relation_words = _terms(context, aliases, keep_markers=True)[-8:]
        local = relation_words or previous
        unit_measure = stated_unit or _header_measure(passage.unit.header)
        next_words = _terms(tail, aliases, keep_markers=True)[:3]
        if index + 1 < len(values):
            next_words = ()
        if not unit_measure and not passage.unit.row and not local and not next_words and passage.offset >= 0:
            continue
        if not unit_measure and len(raw) == 1 and re.fullmatch(r"(?:19|20)\d{2}", raw[0]):
            if not re.search(r"\b(?:since|until|by|through|before|after|from|in|dated|effective|"
                             r"introduced|published|adopted|as of)\s*$", prefix, re.I):
                continue
            unit_measure = "year"
        if not unit_measure and next_words and re.match(r"^\s*[^\W\d_]", tail):
            unit_measure = "count:" + next_words[-1]
        left = _binding(passage.unit, local, aliases)
        if not left and not next_words and passage.offset >= 0:
            continue
        if len(raw) == 2 and comparator in {"=", "range"}:
            comparator = "range"
        elif comparator == "range":
            comparator = "="
        value = tuple(_decimal(number) for number in raw)
        if None in value:
            continue
        ranking = 0 if comparator in {"<", ">", "<=", ">=", "!=", "range"} else 2 if re.search(
            r"\b(?:gain|loss|versus|vs\.?|improv\w*|increas\w*|decreas\w*|reduc\w*)\b", context, re.I
        ) else 3
        yield _Claim(
            passage, clause, offset + start, "number", "quantity", left, next_words, condition,
            bool(_NO.search(context)), _modality(context), comparator, value, unit_measure, ranking,
        )


def _qualitative(passage, clause, offset, aliases, previous=()):
    text = re.sub(r"^(?:independent )?(?:caveat|exception)\s*:\s*", "", _plain(clause), flags=re.I)
    if _POINTS.search(text):
        return
    unit = passage.unit
    if re.search(r"->", text):
        nodes = re.split(r"\s*->\s*", text)
        for start, end in zip(nodes, nodes[1:]):
            left = _terms(start, aliases, keep_markers=True)[-6:]
            right = _terms(end, aliases, keep_markers=True)[:6]
            if left and right:
                yield _Claim(passage, clause, offset, "fact", "path", left, right)
        return
    match = next((candidate for candidate in _RELATION_RE.finditer(text)
                  if not re.fullmatch(r"(?:a|an|the|no|this|each|that)\s+", text[:candidate.start()], re.I)
                  or not _RELATION_NAMES[int(candidate.lastgroup[1:])].startswith("action")), None)
    if match and _RELATION_NAMES[int(match.lastgroup[1:])] == "attribute":
        # E.g. “A is proposed to retain B” is a scoped action, not an
        # attribute of A called “proposed to retain B”.
        later = _RELATION_RE.search(text, match.end())
        if later and (later.start() - match.end() < 26):
            match = later
    row = _terms(_plain(unit.row), aliases, keep_markers=True)
    if match:
        relation = _RELATION_NAMES[int(match.lastgroup[1:])]
        before, after = text[:match.start()], text[match.end():]
        explicit_subject = bool(_terms(before, aliases))
        front = re.match(r"^\s*(?:when|if|under|during|in)\b[^,]+,\s*", before, re.I)
        scope = _condition(after, aliases)
        if front:
            scope = scope or _condition(front[0], aliases)
            before = before[front.end():]
        before = re.sub(r"^(?:a|an|the)\s+(?=\S)", "", before.strip(), count=1, flags=re.I)
        subject = _terms(before, aliases, keep_markers=True)
        subject = tuple(token for token in subject if not any(p.fullmatch(token) for p in _MODAL.values()))
        subject = tuple(token for token in subject if not _NO.fullmatch(token))
        after = _CONDITION.split(after, maxsplit=1)[0].strip(" ,:-")
        obj = _terms(after, aliases, keep_markers=True)
        if relation == "action":
            action = match[0].casefold()
            for suffix in ("ing", "ed", "es", "s", "e"):
                if action.endswith(suffix) and len(action) - len(suffix) >= 4:
                    action = action[:-len(suffix)]
                    break
            action = {"calibrat": "calibrat", "calibrate": "calibrat", "compar": "compar",
                      "convert": "convert", "releas": "releas", "stor": "stor"}.get(action, action)
            relation = f"action:{action}"
        if not subject:
            subject = row or previous or (
                _terms(unit.parent[-1], aliases, keep_markers=True)[-5:] if unit.parent else ()
            )
        if not subject and unit.section:
            subject = _terms(unit.section, aliases, keep_markers=True)[-5:]
        if subject and obj and subject != obj and not any(
            _measure(text, value.end())[0] for value in _VALUE.finditer(text)
        ):
            rank = 0 if _CAVEAT.search(clause) or _modality(text) else 1 if explicit_subject else 2
            yield _Claim(passage, clause, offset, "fact", relation, subject[-8:], obj[:10], scope,
                         bool(_NO.search(text)), _modality(text), rank=rank)
            return
    # A labeled cell or key/value statement provides an explicit association
    # without needing a verb. Bare topical keywords do not.
    label = re.match(r"^(.{1,70}?)(?::|\s+[–-]\s+)\s*(.+)$", text)
    if row and unit.header:
        subject = row
        obj = _terms(text, aliases, keep_markers=True)
        scope = _terms(unit.header, aliases)
    elif label:
        subject, obj = (_terms(side, aliases, keep_markers=True) for side in label.groups())
        scope = ()
    else:
        return
    if subject and obj and subject != obj and not any(_value_matches(text)):
        yield _Claim(passage, clause, offset, "fact", "attribute", subject, obj, scope,
                     bool(_NO.search(text)), _modality(text), rank=2)


def _claims(passages, aliases):
    claims = []
    for passage in passages:
        previous = ()
        text = _MARKER.sub("", _plain(passage.unit.text))
        for offset, clause in _clauses(text):
            start = passage.offset + offset if passage.offset >= 0 else -1
            quantities = list(_quantitative(passage, clause, start, aliases, previous))
            facts = list(_qualitative(passage, clause, start, aliases, previous))
            claims.extend(quantities)
            claims.extend(facts)
            previous = next((claim.left for claim in (*facts, *quantities) if claim.left), previous)
    return claims


def _fingerprint(claim):
    return (claim.category, claim.relation, claim.left, claim.right, claim.condition,
            claim.polarity, claim.modality, claim.comparator, claim.value, claim.measure)


def _unique_claims(claims):
    unique = {}
    for claim in claims:
        unique.setdefault(_fingerprint(claim), claim)
    return list(unique.values())


def prepare_source(source: str) -> _PreparedSource:
    """Validate the item and compile its evidence ledger independently of an answer."""
    aliases = _aliases(source)
    passages = _source_passages(source)
    claims = _unique_claims(_claims(passages, aliases))
    if not claims:
        raise ItemError("source has no unambiguous quantities, equations or relational facts")
    return _PreparedSource(source, passages, aliases, claims)


def _required(claims, limit):
    sections = defaultdict(list)
    for claim in sorted(claims, key=lambda claim: (claim.rank, claim.offset)):
        sections[claim.passage.unit.section].append(claim)
    chosen = []
    for index in range(max(map(len, sections.values()), default=0)):
        available = [records[index] for records in sections.values() if index < len(records)]
        chosen.extend(sorted(available, key=lambda claim: (claim.rank, claim.offset)))
        if len(chosen) >= limit:
            return chosen[:limit]
    return chosen


def _overlap(first, second):
    first, second = set(first), set(second)
    return len(first & second) / len(first | second) if first or second else 1.0


def _covers(first, second, *, fraction=0.6):
    if not first or not second:
        return not first and not second
    first, second = set(first), set(second)
    if first == second:
        return True
    return len(first & second) >= fraction * len(first) and len(first & second) >= fraction * len(second)


def _compatible(anchor, assertion, aliases):
    if (anchor.category, anchor.polarity, anchor.modality) != (
        assertion.category, assertion.polarity, assertion.modality
    ):
        return False
    source, answer = anchor.passage.unit, assertion.passage.unit
    if set(anchor.condition) - _SCOPE_GLUE != set(assertion.condition) - _SCOPE_GLUE:
        # A prose rendering may place a table's property in its subject
        # rather than in a separate column heading.
        field, inline = (anchor, assertion) if source.header else (assertion, anchor)
        header = _terms(field.passage.unit.header, aliases)
        if (anchor.category != "fact" or not header or field.condition != header or inline.condition
                or not set(header).issubset(inline.left)):
            return False
    if anchor.category == "equation":
        return anchor.value == assertion.value
    for first, second in ((source.row, answer.row), (source.header, answer.header)):
        if first and second and not _covers(_terms(first, aliases, keep_markers=True),
                                          _terms(second, aliases, keep_markers=True), fraction=0.5):
            return False
    left = set(anchor.left)
    right = set(assertion.left)
    if anchor.category == "number":
        if (anchor.comparator, anchor.value, anchor.measure) != (
            assertion.comparator, assertion.value, assertion.measure
        ):
            return False
        # Counts such as “8 channels” can move ahead of a field label. Both
        # sides still need a local topic, not merely a shared section title.
        left.update(anchor.right)
        right.update(assertion.right)
        left -= _QUANTITY_GLUE
        right -= _QUANTITY_GLUE
        if not left or not right:
            return False
        source_ids = {word for word in left if len(word) == 1 or any(c.isdigit() for c in word)}
        answer_ids = {word for word in right if len(word) == 1 or any(c.isdigit() for c in word)}
        if source_ids != answer_ids:
            return False
        if source.row:
            row = _terms(source.row, aliases, keep_markers=True)
            if row and not set(row).issubset(right) and not answer.row:
                return False
        if answer.row:
            row = _terms(answer.row, aliases, keep_markers=True)
            if row and not set(row).issubset(left) and not source.row:
                return False
        if left <= right:
            return True
        # A shortened quantity must retain the source's named topic. Moving
        # the value ahead of its field is fine; dropping the field's owner is not.
        first_topic = next((word for word in anchor.left if word not in _QUANTITY_GLUE), None)
        return right <= left and first_topic in right
    if not _covers(left, right, fraction=0.6) or not _covers(anchor.right, assertion.right, fraction=0.6):
        return False
    return anchor.relation == assertion.relation


def _maximum_matches(edges):
    """Match each left key to at most one right key, preferring earlier edges."""
    owners = {}
    for start, choices in enumerate(edges):
        frontier = [(start, iter(choices))]
        seen = set()
        path = {}
        while frontier:
            left, options = frontier[-1]
            right = next(options, None)
            if right is None:
                frontier.pop()
                continue
            if right in seen:
                continue
            seen.add(right)
            if right not in owners:
                while left in path:
                    owners[right] = left
                    left, right = path[left]
                owners[right] = left
                break
            previous = owners[right]
            path[previous] = (left, right)
            frontier.append((previous, iter(edges[previous])))
    return {left: right for right, left in owners.items()}


def _claim_matches(anchors, assertions, aliases):
    by_value = defaultdict(list)
    for index, claim in enumerate(assertions):
        by_value[(claim.category, claim.value)].append(index)
    edges = []
    for anchor in anchors:
        candidates = [index for index in by_value[(anchor.category, anchor.value)]
                      if _compatible(anchor, assertions[index], aliases)]
        candidates.sort(key=lambda index: _fingerprint(anchor) != _fingerprint(assertions[index]))
        edges.append(candidates)
    return _maximum_matches(edges)


def _claim_details(claim):
    return {
        "text": claim.text, "section": claim.passage.unit.section, "offset": claim.offset,
        "kind": claim.category, "relation": claim.relation, "subject": list(claim.left),
        "object": list(claim.right), "condition": list(claim.condition),
        "polarity": "negative" if claim.polarity else "positive", "modality": list(claim.modality),
        "comparator": claim.comparator, "value": list(claim.value), "unit": claim.measure,
    }


def _body(unit):
    return (unit.kind not in _EXCLUDED and not getattr(unit, "raw_only", False)
            and bool(_WORD.search(unit.text) or _VALUE.search(unit.text)))


def _visible_passages(units, visible):
    # The aligner provides spans only after checking readable glyphs, their
    # positions and raster support. A table's inherited labels also need an
    # independently visible match before they can bind its cells.
    passages = []
    keyed_units = defaultdict(list)
    for index, unit in enumerate(units):
        if not visible.get(index):
            continue
        key = (unit.page, unit.rail, unit.group)
        keyed_units[key].append(unit)
    for index, unit in enumerate(units):
        if not visible.get(index) or not _body(unit):
            continue
        if unit.kind == "table" and (unit.row or unit.header):
            siblings = keyed_units[(unit.page, unit.rail, unit.group)]
            rows = {_identity(sibling.text) for sibling in siblings
                    if (getattr(unit, "row_index", -1) == getattr(sibling, "row_index", -1)
                        and getattr(sibling, "col", -1) in {-1, 0})}
            headers = {_identity(sibling.text) for sibling in siblings if sibling.kind == "table_header"}
            # Row-level units that put labels in their own text are already
            # bound by alignment; native cells use their separately aligned labels.
            current = " " + _identity(unit.text) + " "
            row, header = _identity(unit.row), _identity(unit.header)
            unit = replace(unit,
                           row=unit.row if row in rows or f" {row} " in current else "",
                           header=unit.header if header in headers or f" {header} " in current else "")
        passages.append(_Passage(unit, index))
    return passages


def _identity(text):
    return re.sub(r"[^\w%<>=+/\-]+", " ", _plain(text).casefold()).strip()


def _leaves(passages):
    def key(unit):
        return unit.section, tuple(map(_identity, unit.parent))

    parents = {key(passage.unit) for passage in passages if passage.unit.kind == "list"}
    return [
        passage for passage in passages
        if (_body(passage.unit)
            and (passage.unit.kind != "list" or
                 (passage.unit.section, (*key(passage.unit)[1], _identity(passage.unit.text))) not in parents)
            and (passage.unit.kind != "table" or
                 _identity(passage.unit.text) not in {_identity(passage.unit.row), _identity(passage.unit.header)}))
    ]


def _transfer_signature(passage, aliases):
    unit = passage.unit
    words = set(_WORD.findall(_plain(unit.text).casefold()))
    quantities = {(claim.comparator, claim.value, claim.measure, claim.condition)
                  for claim in _claims([passage], aliases) if claim.category != "fact"}
    return words, quantities, bool(_NO.search(unit.text)), _modality(unit.text)


def _topic(text, other, aliases):
    first = _terms(_plain(text), aliases, keep_markers=True)
    second = _terms(_plain(other), aliases, keep_markers=True)
    return _covers(first, second, fraction=0.6)


def _x_match(kos, typ, kos_signature, typ_signature, aliases):
    first, second = kos.unit, typ.unit
    if not _topic(first.section, second.section, aliases):
        return False
    converted_labels = set()
    if bool(first.row or first.header) or bool(second.row or second.header):
        if first.kind == second.kind == "table":
            if not _topic(first.row, second.row, aliases) or not _topic(first.header, second.header, aliases):
                return False
        else:
            tabular, inline = (first, second) if first.kind == "table" else (second, first)
            labels = _terms(f"{tabular.row} {tabular.header}", aliases, keep_markers=True)
            context = _terms(" ".join((*inline.parent, inline.text)), aliases, keep_markers=True)
            if not labels or not set(labels).issubset(context):
                return False
            converted_labels.update(labels)
    elif len(first.parent) != len(second.parent) or any(
        not _topic(parent, other, aliases) for parent, other in zip(first.parent, second.parent)
    ):
        return False
    first_words, *first_semantics = kos_signature
    second_words, *second_semantics = typ_signature
    if first_semantics != second_semantics:
        return False
    if converted_labels:
        first_words = {word for word in first_words if _stem(word, aliases) not in converted_labels}
        second_words = {word for word in second_words if _stem(word, aliases) not in converted_labels}
    if _overlap(first_words, second_words) >= 0.8:
        return True
    # Equivalent arithmetic and units can change glyph spellings while
    # retaining the same typed claim and surrounding words.
    if first_semantics[0]:
        def normalized_words(unit):
            text = _math_text(unit.text)
            for start, end, *_ in reversed(list(_equations(text))):
                text = text[:start] + " equation " + text[end:]
            for start, end, *_ in reversed(list(_value_matches(text))):
                text = text[:start] + " quantity " + text[end:]
            return {word for word in _WORD.findall(text.casefold())
                    if _stem(word, aliases) not in converted_labels}
        return _overlap(normalized_words(first), normalized_words(second)) >= 0.8
    return False


def _transfer(kos, typ, aliases):
    unique = {}
    for passage in _leaves(kos):
        unit = passage.unit
        key = (_identity(unit.text), _identity(unit.section), tuple(map(_identity, unit.parent)),
               _identity(unit.row), _identity(unit.header))
        unique.setdefault(key, passage)
    kos = list(unique.values())
    typ = _leaves(typ)
    kos_signatures = [_transfer_signature(passage, aliases) for passage in kos]
    typ_signatures = [_transfer_signature(passage, aliases) for passage in typ]
    edges = []
    for passage, signature in zip(kos, kos_signatures):
        content = _identity(passage.unit.text)
        if not content or _BOILERPLATE.fullmatch(content):
            edges.append([])
        else:
            edges.append([
                index for index, (other, other_signature) in enumerate(zip(typ, typ_signatures))
                if _x_match(passage, other, signature, other_signature, aliases)
            ])
    matches = _maximum_matches(edges)
    return {
        "score": 2 * len(matches) / (len(kos) + len(typ)) if kos or typ else 0.0,
        "kos_count": len(kos), "visible_count": len(typ),
        "precision": len(matches) / len(typ) if typ else 0.0,
        "recall": len(matches) / len(kos) if kos else 0.0,
        "matches": [[kos[left].index, typ[right].index] for left, right in sorted(matches.items())],
    }


def _fidelity(source_claims, kos, typ, aliases):
    quantities = [claim for claim in source_claims if claim.category != "fact"]
    facts = [claim for claim in source_claims if claim.category == "fact"]
    required_numbers = _required(quantities, 8)
    required_facts = _required(facts, 6)
    required = required_numbers + required_facts
    kos_claims = _unique_claims(_claims(kos, aliases))
    typ_claims = _unique_claims(_claims(typ, aliases))
    left = _claim_matches(required, kos_claims, aliases)
    right = _claim_matches(required, typ_claims, aliases)
    survived = left.keys() & right.keys()
    numeric_hits = sum(index < len(required_numbers) for index in survived)
    fact_hits = len(survived) - numeric_hits
    numeric_recall = numeric_hits / len(required_numbers) if required_numbers else None
    fact_recall = fact_hits / len(required_facts) if required_facts else None
    by_value = defaultdict(list)
    for claim in quantities:
        by_value[(claim.category, claim.value)].append(claim)
    supported = set()
    unsupported = {}
    for claim in (*kos_claims, *typ_claims):
        if claim.category == "fact":
            continue
        candidates = by_value[(claim.category, claim.value)]
        anchor = next((candidate for candidate in candidates if _compatible(candidate, claim, aliases)), None)
        if anchor is not None:
            supported.add(_fingerprint(anchor))
        else:
            unsupported.setdefault(_fingerprint(claim), claim)
    precision = None
    if quantities or supported or unsupported:
        asserted = len(supported) + len(unsupported)
        precision = len(supported) / asserted if asserted else 0.0
    weighted = [(weight, value) for weight, value in (
        (0.55, numeric_recall), (0.25, precision), (0.20, fact_recall)
    ) if value is not None]
    grounded = _claim_matches(source_claims, typ_claims, aliases)
    details = {
        "score": sum(weight * value for weight, value in weighted) / sum(weight for weight, _ in weighted),
        "numeric_recall": numeric_recall, "quantitative_precision": precision, "fact_recall": fact_recall,
        "numeric_hits": numeric_hits, "fact_hits": fact_hits, "required_numbers": len(required_numbers),
        "required_facts": len(required_facts), "supported_quantities": len(supported),
        "unsupported_quantities": [_claim_details(claim) for claim in unsupported.values()],
        "visible_grounded": len(grounded),
        "anchors": [
            {
                **_claim_details(claim),
                "kos_unit": kos_claims[left[index]].passage.index if index in left else None,
                "typ_unit": typ_claims[right[index]].passage.index if index in right else None,
            }
            for index, claim in enumerate(required)
        ],
    }
    return details, {typ_claims[index].passage.index for index in grounded.values()}


def _grouped(passages, key):
    groups = defaultdict(list)
    for passage in passages:
        groups[key(passage.unit)].append(passage)
    return groups


def _words_grounded(unit, records, aliases):
    candidate = _terms(_plain(unit.text), aliases, keep_markers=True)
    if not candidate:
        return False
    for passage in records:
        for _, clause in _clauses(_plain(passage.unit.text)):
            evidence = _terms(clause, aliases, keep_markers=True)
            if (candidate == evidence or (len(candidate) >= 2 and _covers(candidate, evidence, fraction=0.75))
                    or (set(candidate) < set(evidence) and len(candidate) >= 3)):
                return True
    return False


def _branches(passages, minimum_depth=3):
    groups = _grouped(
        [passage for passage in _leaves(passages)
         if passage.unit.kind == "list" and passage.unit.depth >= minimum_depth
         and len(passage.unit.parent) >= minimum_depth - 1
         and passage.unit.role not in {"example", "supp", "tint", "exception", "caveat"}
         and getattr(passage.unit, "marker", "") not in {"[", "]"}],
        lambda unit: (unit.section, unit.parent, unit.page, unit.rail, unit.group),
    )
    return {key: records for key, records in groups.items()
            if len({_identity(record.unit.text) for record in records}) >= 2}


def _tier(spans, level):
    family, size = ("libertinusserif", 9.5) if level <= 2 else ("ibmplexsans", 7.8)
    words = Counter()
    for span in spans:
        font = re.sub(r"[^a-z]", "", span.font.casefold())
        if not _WORD.search(span.text):
            continue
        count = len(_WORD.findall(span.text))
        words[family in font and abs(span.size - size) <= 0.15] += count
    return words[True] > 0 and words[True] >= 0.6 * sum(words.values())


def _nesting(source, kos, typ, visible, transfer, aliases, grounded):
    source_branches = _branches(source, minimum_depth=2)
    branch_opportunity = bool(source_branches) or any(
        _plain(passage.unit.text).count("->") >= 3 or
        (_FLOW.search(passage.unit.text) and
         len(re.findall(r"\b(?:then|next|finally)\b", passage.unit.text, re.I)) >= 2)
        for passage in source
    )
    if not branch_opportunity:
        return None
    partner = {right: left for left, right in transfer["matches"]}
    kos_branches = _branches(kos)
    kos_branch_indices = {passage.index for group in kos_branches.values() for passage in group}
    source_by_section = _grouped(source, lambda unit: unit.section)
    outcomes = []
    credited = {}

    def path_matches(section, ancestry):
        return any(
            _topic(source_section, section, aliases) and len(source_path) <= len(ancestry)
            and all(_topic(left, right, aliases)
                    for left, right in zip(source_path, ancestry[-len(source_path):]))
            for source_section, source_path, *_ in source_branches
        )

    for (section, ancestry, page, rail, _), kids in _branches(typ).items():
        parents = []
        for level, text in enumerate(ancestry, 1):
            parent = next((passage for passage in typ
                           if passage.unit.kind == "list" and passage.unit.section == section
                           and passage.unit.page == page and passage.unit.rail == rail
                           and passage.unit.depth == level
                           and passage.unit.parent == ancestry[:level - 1]
                           and _identity(passage.unit.text) == _identity(text)), None)
            if parent is not None:
                parents.append(parent)
        if len(parents) != len(ancestry):
            continue
        records = [passage for topic, rows in source_by_section.items()
                   if _topic(topic, section, aliases) for passage in rows]
        if not records:
            records = source
        meaningful = [kid for kid in kids if partner.get(kid.index) in kos_branch_indices
                      and (kid.index in grounded or _words_grounded(kid.unit, records, aliases))]
        if len({_identity(kid.unit.text) for kid in meaningful}) < 2:
            continue
        if source_branches:
            mapped = path_matches(section, ancestry)
        else:
            mapped = all(_words_grounded(parent.unit, records, aliases) or parent.index in grounded
                         for parent in parents)
        scored = [*parents, *meaningful]
        valid = sum(_tier(visible[passage.index], passage.unit.depth) for passage in scored)
        score = valid / len(scored) if mapped else 0.0
        credited[frozenset(partner[kid.index] for kid in meaningful)] = score
        outcomes.append({
            "parents": [passage.index for passage in parents], "leaves": [kid.index for kid in meaningful],
            "score": score, "source_path_match": mapped,
        })
    mapped_branches = []
    for (section, ancestry, *_), kids in kos_branches.items():
        if source_branches and not path_matches(section, ancestry):
            continue
        indices = {kid.index for kid in kids}
        if not source_branches and not any(_words_grounded(kid.unit, source, aliases) for kid in kids):
            continue
        mapped_branches.append(max((score for group, score in credited.items() if group <= indices), default=0.0))
    return {"branches": outcomes, "mapped_kos_branches": len(mapped_branches),
            "score": mean(mapped_branches) if mapped_branches else 0.0}


def _opportunities(source):
    groups = _grouped(source, lambda unit: unit.section)
    opportunities = []
    for section, rows in groups.items():
        tables = _grouped([row for row in rows if row.unit.kind == "table"], lambda unit: unit.group)
        for cells in tables.values():
            if len({cell.unit.row for cell in cells}) >= 2:
                opportunities.append(("table", section, cells))
        text_rows = [row for row in rows if row.unit.kind != "table"]
        prose = " ".join(row.unit.text for row in text_rows)
        if not tables:
            labels = [row for row in text_rows if re.match(r"^[\w -]{1,48}:\s.+", row.unit.text)]
            if len(labels) >= 2 and re.search(r"\b(?:table|matrix|ledger|metrics|attributes|parameters|readings)\b",
                                              f"{section} {prose}", re.I):
                opportunities.append(("table", section, labels))
        contrasts = [row for row in text_rows if _CONTRAST.search(row.unit.text) and not _POINTS.search(row.unit.text)]
        if contrasts:
            opportunities.append(("contrast", section, contrasts))
        for row in text_rows:
            if _INDEPENDENT.search(row.unit.text):
                opportunities.append(("exception", section, [row]))
        shaped = any(_POINTS.search(row.unit.text) or _plain(row.unit.text).count("->") >= 2
                     for row in text_rows)
        sequence = bool(_FLOW.search(f"{section} {prose}")) and len(re.findall(
            r"\b(?:then|next|finally)\b", prose, re.I
        )) >= 2
        curve = bool(_CURVE.search(f"{section} {prose}")) and (
            sum(len(_VALUE.findall(row.unit.text)) for row in text_rows) >= 3
            or bool(re.search(r"\b(?:crossover|piecewise|regime boundar(?:y|ies))\b", prose, re.I))
        )
        if shaped or sequence or curve:
            opportunities.append(("figure", section, text_rows))
    return opportunities


def _visual_roles(source, kos, typ, all_typ, visible, transfer, aliases, grounded, figure_evidence):
    opportunities = _opportunities(source)
    if not opportunities:
        return None
    matched = {right for _, right in transfer["matches"]}
    matched_kos = {left for left, _ in transfer["matches"]}
    opportunities_found = []
    for role, section, records in opportunities:
        def related(unit):
            # Compare headings when available; a compact renamed section can
            # also establish its topic through the actual source-backed cells.
            return _topic(section, unit.section, aliases) or _words_grounded(unit, records, aliases)

        candidates = [passage for passage in typ if related(passage.unit)]
        hits = [passage for passage in candidates if passage.index in matched and (
            passage.index in grounded or _words_grounded(passage.unit, records, aliases)
        )]
        credited = []
        if role in {"table", "contrast"}:
            tables = _grouped(
                [passage for passage in hits if passage.unit.kind == "table" and passage.unit.row
                 and passage.unit.header and _identity(passage.unit.text) != _identity(passage.unit.row)],
                lambda unit: (unit.page, unit.rail, unit.group),
            )
            for cells in tables.values():
                if len({cell.unit.row for cell in cells}) >= 2:
                    credited.extend(cell.index for cell in cells)
        if role == "contrast" and not credited:
            groups = _grouped([passage for passage in hits if passage.unit.role in {"contrast", "comparison"}],
                              lambda unit: (unit.page, getattr(unit, "comparison", "") or unit.group))
            for options in groups.values():
                starts = [min(span.left for span in visible[option.index])
                          for option in options if all(hasattr(span, "left") for span in visible[option.index])]
                if len(starts) >= 2 and max(starts) - min(starts) >= 18:
                    credited.extend(option.index for option in options)
        if role == "exception":
            exceptions = [passage for passage in candidates if passage.unit.role in {"tint", "exception", "caveat"}
                          or passage.unit.kind == "tint"]
            for passage in exceptions:
                if passage.index not in matched:
                    continue
                simplified = [
                    _Passage(replace(record.unit, text=re.sub(
                        r"^(?:independent )?(?:caveat|exception)\s*:\s*", "",
                        record.unit.text, flags=re.I)), record.index, record.offset)
                    for record in records
                ]
                if _words_grounded(passage.unit, simplified, aliases) or passage.index in grounded:
                    credited.append(passage.index)
        if role == "figure":
            for index, unit in enumerate(all_typ):
                ref = getattr(unit, "ref", "")
                if (unit.kind not in {"caption", "figure"} or not ref or not figure_evidence.get(ref)
                        or not related(unit)):
                    continue
                kos_ref = any(getattr(passage.unit, "ref", "") == ref
                              and (passage.unit.kind == "figure" or passage.index in matched_kos)
                              for passage in kos)
                caption = unit.kind == "caption" and bool(visible.get(index)) and (
                    index in matched or _words_grounded(unit, records, aliases)
                )
                if kos_ref and (caption or unit.kind == "figure"):
                    credited.append(index)
        opportunities_found.append({"role": role, "section": section, "units": sorted(set(credited)),
                                    "score": float(bool(credited))})
    return {"opportunities": opportunities_found,
            "score": mean(row["score"] for row in opportunities_found)}


def _briefness(passages, aliases):
    def body_text(unit):
        return re.sub(r"\$[^$]+\$|`[^`]+`", "", unit.text)

    def words(unit):
        return len(_WORD.findall(body_text(unit)))

    def endings(unit):
        text = body_text(unit)
        text = re.sub(r"\b(?:e\.g|i\.e|etc|vs|fig|ref|mr|ms|dr)\.|\b(?:[A-Z]\.)+", "", text, flags=re.I)
        return len(re.findall(r"[.!?]+(?=\s|$)", text))

    def compliance(units, check):
        return sum(check(unit) for unit in units) / len(units) if units else None

    substantive = [p for p in passages if p.unit.kind != "table" and _body(p.unit)]
    equation_only = set()
    for passage in substantive:
        text = _math_text(passage.unit.text)
        for start, end, *_ in _equations(text):
            if not _terms(text[:start] + " " + text[end:], aliases):
                equation_only.add(passage.index)
    substantive = [p for p in substantive if p.index not in equation_only]
    low = [p.unit for p in substantive if p.unit.kind == "list" and 0 < p.unit.depth <= 2]
    leaves = [p.unit for p in _leaves(substantive) if p.unit.kind in {"list", "runin", "caption", "tint"}]
    return {
        "top_levels": compliance(low, lambda unit: words(unit) <= 15),
        "leaves": compliance(leaves, lambda unit: words(unit) <= 10 and endings(unit) <= 1),
        "nonwall": compliance([p.unit for p in substantive],
                              lambda unit: unit.kind != "paragraph" or words(unit) <= 35),
    }


def _briefness_score(kos, typ, aliases):
    first, second = _briefness(kos, aliases), _briefness(typ, aliases)
    applicable = [min(value for value in (first[key], second[key]) if value is not None)
                  for key in first if first[key] is not None or second[key] is not None]
    return {"kos": first, "visible": second, "score": mean(applicable)} if applicable else None


def _duplicate_fraction(passages, aliases):
    units = _leaves(passages)
    previous = []
    duplicates = []
    for passage in units:
        unit = passage.unit
        identity = _identity(unit.text)
        words, quantities, polarity, modality = _transfer_signature(passage, aliases)
        wording = (words, quantities, polarity, modality)
        duplicate = False
        for other, other_identity, other_wording in previous:
            if unit.kind == other.kind == "table" and (unit.row, unit.header) != (other.row, other.header):
                continue
            if identity == other_identity or (len(words) >= 4 and wording[1:] == other_wording[1:]
                                              and _overlap(words, other_wording[0]) >= 0.8):
                duplicate = True
                break
        if duplicate:
            duplicates.append(passage.index)
        else:
            previous.append((unit, identity, wording))
    return {"fraction": len(duplicates) / len(units) if units else 0.0, "units": duplicates}


def _leaks(source, typ, visible_text):
    notation = bool(re.search(r"\b(?:kospec(?:ore|-sheet)?|notation|markup|control syntax)\b", source, re.I))
    source_tokens = {_identity(match[0]) for match in _LEAK.finditer(source)}
    allowed = set()
    leaked = set()
    for unit in typ:
        literals = {_identity(match[0]) for literal in getattr(unit, "literals", ())
                    for match in _LEAK.finditer(literal)}
        for match in _LEAK.finditer(_plain(unit.text)):
            value = _identity(match[0])
            if notation and value in source_tokens and value in literals:
                allowed.add(value)
            else:
                leaked.add(value)
    for match in _LEAK.finditer(_plain(visible_text)):
        value = _identity(match[0])
        if value not in allowed:
            leaked.add(value)
    return sorted(leaked)


def _fake_pipes(source, units, visible_text):
    allowed = set()
    if re.search(r"\b(?:kospec(?:ore|-sheet)?|notation|markup|control syntax)\b", source, re.I):
        source = _normal(source)
        allowed = {_normal(literal).strip() for unit in units for literal in getattr(unit, "literals", ())
                   if "|" in literal and _normal(literal).strip() in source}

    def table_line(line):
        line = _normal(line).strip()
        if line in allowed:
            return False
        if "|" in line and _TABLE_DIVIDER.fullmatch(line):
            return True
        line = line.strip()
        return (line.count("|") >= 2 and (line.startswith("|") or line.endswith("|")
                or all(0 < len(cell.strip().split()) <= 6 for cell in line.split("|"))))

    lines = [_normal(line).strip() for line in visible_text.splitlines()]
    if any("|" in line and line not in allowed and _TABLE_DIVIDER.fullmatch(line) for line in lines):
        return True
    if any(sum(table_line(line) for line in unit.text.splitlines()) >= 2 for unit in units):
        return True
    if sum(table_line(unit.text) for unit in units if _body(unit)) >= 2:
        return True
    for first, second in zip(lines, lines[1:]):
        if table_line(first) and table_line(second):
            return True
    return False


def grade_content(
    source: str, kos_units: list[Unit], typ_units: list[Unit], visible: dict[int, list],
    visible_text: str, figure_evidence: dict[str, bool] | None = None,
    *, prepared: _PreparedSource | None = None,
) -> dict:
    """Score only parsed notes and Typst units backed by the PDF aligner."""
    evidence = prepared if prepared is not None else prepare_source(source)
    if evidence.source != source:
        raise ItemError("prepared evidence does not match the source")
    aliases, source_passages, source_claims = evidence.aliases, evidence.passages, evidence.claims
    kos = [_Passage(unit, index) for index, unit in enumerate(kos_units)
           if _body(unit)]
    typ = _visible_passages(typ_units, visible)
    if not typ:
        raise GradeReject("empty_body", "no visible substantive units")
    fidelity, grounded = _fidelity(source_claims, kos, typ, aliases)
    transfer = _transfer(kos, typ, aliases)
    nesting = _nesting(source_passages, kos, typ, visible, transfer, aliases, grounded)
    roles = _visual_roles(source_passages, kos + [
        _Passage(unit, index) for index, unit in enumerate(kos_units) if unit.kind == "figure"
    ], typ, typ_units, visible, transfer, aliases, grounded, figure_evidence or {})
    brevity = _briefness_score(kos, typ, aliases)
    structure = {"nesting": nesting, "visual_roles": roles, "brevity": brevity}
    applicable = [check["score"] for check in structure.values() if check is not None]
    structure["score"] = mean(applicable) if applicable else 0.0

    caps = {}
    required = fidelity["required_numbers"] + fidelity["required_facts"]
    if fidelity["visible_grounded"] < min(2, required):
        caps["stub"] = 0.20
    if not fidelity["numeric_hits"] + fidelity["fact_hits"]:
        caps["no_anchor_survival"] = 0.35
    duplicates = {"kos": _duplicate_fraction(kos, aliases), "visible": _duplicate_fraction(typ, aliases)}
    if max(check["fraction"] for check in duplicates.values()) > 0.25:
        caps["duplicate_content"] = 0.35
    leaks = _leaks(source, typ_units, visible_text)
    if leaks:
        caps["leaked_control"] = 0.50
    fake_pipes = _fake_pipes(source, typ_units, visible_text)
    if fake_pipes:
        caps["fake_pipe_table"] = 0.50
    details = {
        "fidelity": fidelity, "transfer": transfer, "structure": structure,
        "content_checks": {"duplicates": duplicates, "leaks": leaks, "fake_pipe_table": fake_pipes,
                           "source_claim_count": len(source_claims)},
    }
    return {"F": fidelity["score"], "X": transfer["score"], "S": structure["score"],
            "caps": caps, "details": details}
