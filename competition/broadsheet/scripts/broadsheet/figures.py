"""Strict data-only plot records and small deterministic monochrome SVGs."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
import math
import re
import unicodedata

from .syntax import GradeReject


def _require(ok: bool, detail: str) -> None:
    if not ok:
        raise GradeReject("asset", detail)


def _fields(obj, required, optional=()):
    _require(isinstance(obj, dict) and required <= obj.keys() <= required | set(optional),
             "unexpected plot fields")


def _label(value, limit=32):
    _require(isinstance(value, str) and 0 < len(value.strip()) <= limit
             and any(c.isalnum() for c in value)
             and not any(unicodedata.category(c).startswith("C") for c in value),
             "invalid plot label")
    return value.strip()


def _number(value):
    _require(type(value) in (int, float) and -1e12 <= value <= 1e12
             and math.isfinite(value), "out-of-range plot value")
    return value


def _arr(value, lo, hi):
    _require(isinstance(value, list) and lo <= len(value) <= hi, "invalid plot array length")
    return value


def _norm(s):
    return unicodedata.normalize("NFKC", s).casefold().replace("−", "-")


def _words(s):
    return re.findall(r"\w+", _norm(s))


def _contains(haystack, needle):
    return f" {' '.join(_words(needle))} " in f" {' '.join(_words(haystack))} "


_SCALAR = r"[+−-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
_NUM = re.compile(r"(?<![\w.])" + _SCALAR)
_PAIR = re.compile(rf"\(\s*({_SCALAR})\s*,\s*({_SCALAR})\s*\)")


def _numbers(s):
    return [float(x.replace("−", "-")) for x in _NUM.findall(s)]


def _number_pair(s, x, y):
    # Do not bridge adjacent tuple boundaries: (1, 2), (3, 4) is not (2, 3).
    pairs = _PAIR.findall(s)
    if pairs:
        return any((x, y) == tuple(float(v.replace("−", "-")) for v in pair) for pair in pairs)
    # One source table row, regime interval, or sentence with two fields.
    n = _numbers(s)
    return n == [x, y]


def _xy(x, y):
    return f"{x:.2f},{y:.2f}"


def _line(x0, y0, x1, y1, dash=""):
    stroke = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x0:.2f}" y1="{y0:.2f}" x2="{x1:.2f}" y2="{y1:.2f}"'
            f' stroke="black" stroke-width=".8"{stroke}/>')


def _text(x, y, text, anchor="start", size=8):
    return (f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" '
            f'font-family="IBM Plex Sans" font-size="{size}">{escape(text[:180])}</text>')


def _value(x):
    # repr is shortest round-trip for a finite binary float; no display rounding.
    return str(x).removesuffix(".0")


@dataclass(frozen=True)
class Figure:
    svg: str
    grounded: bool
    aspect: float  # height/width


def _svg(width, height, content, grounded):
    return Figure(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">{"".join(content)}</svg>\n',
        grounded, height / width,
    )


def _flow(record, source):
    _fields(record, {"kind", "nodes", "edges"}, {"caption"})
    nodes = [_label(n) for n in _arr(record["nodes"], 3, 8)]
    n = len(nodes)
    _require(len({_norm(label) for label in nodes}) == n, "duplicate flow node")
    edges = []
    for pair in _arr(record["edges"], n - 1, min(16, n * (n - 1))):
        a, b = _arr(pair, 2, 2)
        _require(type(a) is int and type(b) is int and 0 <= a < n and 0 <= b < n and a != b,
                 "invalid flow edge")
        edges.append((a, b))
    _require(len(set(edges)) == len(edges), "duplicate flow edge")
    reached = {0}
    for _ in nodes:
        for a, b in edges:
            if a in reached or b in reached:
                reached.update((a, b))
    _require(len(reached) == n, "disconnected flow")

    lines = source.splitlines()
    arrows = re.compile(r"\s*(?:->|→|⇒)\s*")
    edge_words = r"(?:feeds?|sends?|passes?|emits?|drives?|routes?|produces?|then|into)"

    def ordered(a, b):
        na, nb = " ".join(_words(nodes[a])), " ".join(_words(nodes[b]))
        pattern = re.compile(rf"\b{re.escape(na)}\b.{{0,70}}\b{edge_words}\b"
                             rf".{{0,70}}\b{re.escape(nb)}\b")
        for line in lines:
            segments = arrows.split(line)
            if any(_contains(one, nodes[a]) and _contains(two, nodes[b])
                   for one, two in zip(segments, segments[1:])):
                return True
            if len(segments) == 1 and pattern.search(" ".join(_words(line))):
                return True
        return False

    grounded = all(_contains(source, label) for label in nodes) and all(
        ordered(a, b) for a, b in edges)
    width, height = 285, 17 * n + 6
    content = []
    # A compact sequenced rail; nonadjacent/reverse arcs use separate lanes.
    ys = [10 + 17 * i for i in range(n)]
    for i, (a, b) in enumerate(edges):
        ya, yb = ys[a], ys[b]
        x = 8 + 3 * i
        direction = 1 if yb > ya else -1
        target = yb - 4 * direction
        content.extend((_line(62, ya, x, ya), _line(x, ya, x, target),
                        _line(x, target, 59, target),
                        f'<polygon points="{_xy(63, target)} {_xy(58, target-2.3)} '
                        f'{_xy(58, target+2.3)}" fill="black"/>'))
    for y, label in zip(ys, nodes):
        content.append(_text(67, y + 1, label, size=9))
    return _svg(width, height, content, grounded)


def _axes(record, top, bottom):
    x_name, y_name = _label(record["x_label"]), _label(record["y_label"])
    return x_name, y_name, [
        _line(49, top, 49, bottom), _line(49, bottom, 264, bottom),
        _text(157, bottom + 18, x_name, "middle"),
        _text(49, 10, y_name),
    ]


def _curve(record, source):
    _fields(record, {"kind", "x_label", "y_label", "series"}, {"caption"})
    series = []
    for entry in _arr(record["series"], 1, 3):
        _fields(entry, {"label", "points"})
        points = [tuple(map(_number, _arr(point, 2, 2))) for point in _arr(entry["points"], 2, 16)]
        _require(all(a[0] < b[0] for a, b in zip(points, points[1:])), "curve x must increase")
        series.append((_label(entry["label"]), points))
    _require(len({_norm(label) for label, _ in series}) == len(series), "duplicate curve label")
    x_name, y_name, content = _axes(record, 20, 88)
    all_points = [point for _, points in series for point in points]
    x0, x1 = min(x for x, _ in all_points), max(x for x, _ in all_points)
    y0, y1 = min(y for _, y in all_points), max(y for _, y in all_points)
    content.append(_text(49, 97, _value(x0), "start", 7))
    content.append(_text(264, 97, _value(x1), "end", 7))
    content.append(_text(45, 88, _value(y0), "end", 7))
    if y0 != y1:
        content.append(_text(45, 23, _value(y1), "end", 7))
    lines = [s for s in re.split(r"[;\n]", source) if s.strip()]
    grounded = _contains(source, x_name) and _contains(source, y_name)
    for idx, (label, points) in enumerate(series):
        dash = ("", "4 2", "1 2")[idx]
        coordinates = [
            (49 + 215 * (x - x0) / (x1 - x0),
             88 - 68 * (y - y0) / (y1 - y0) if y1 != y0 else 54)
            for x, y in points
        ]
        for (xa, ya), (xb, yb) in zip(coordinates, coordinates[1:]):
            content.append(_line(xa, ya, xb, yb, dash))
        for x, y in coordinates:
            content.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="1.3" fill="black"/>')
        line_y = 116 + 11 * idx
        content += [_line(49, line_y - 2, 62, line_y - 2, dash), _text(66, line_y, label)]
        if len(series) > 1:
            # An explicit series name on the row or its nearest textual lead.
            scoped = []
            current = False
            for line in lines:
                found = [key for key, _ in series if _contains(line, key)]
                if found:
                    current = found == [label]
                if current:
                    scoped.append(line)
        else:
            scoped = lines
        grounded &= _contains(source, label) and all(
            any(_number_pair(line, x, y) for line in scoped) for x, y in points)
    return _svg(285, 109 + 11 * len(series), content, grounded)


def _regime(record, source):
    _fields(record, {"kind", "x_label", "y_label", "bands"}, {"caption"})
    bands = []
    for entry in _arr(record["bands"], 2, 6):
        _fields(entry, {"label", "lo", "hi"})
        lo, hi = _number(entry["lo"]), _number(entry["hi"])
        _require(lo < hi, "empty regime interval")
        bands.append((_label(entry["label"]), lo, hi))
    _require(len({_norm(label) for label, _, _ in bands}) == len(bands), "duplicate regime label")
    bottom = 26 + 17 * len(bands)
    x_name, y_name, content = _axes(record, 16, bottom)
    x0, x1 = min(lo for _, lo, _ in bands), max(hi for _, _, hi in bands)
    grounded = _contains(source, x_name) and _contains(source, y_name)
    lines = re.split(r"[;\n]", source)
    for idx, (label, lo, hi) in enumerate(bands):
        xa, xb = (49 + 215 * (v - x0) / (x1 - x0) for v in (lo, hi))
        y = 26 + 17 * idx
        content += [_text(51, y - 3, label, size=7), _line(xa, y, xb, y),
                    _line(xa, y - 2, xa, y + 2), _line(xb, y - 2, xb, y + 2)]
        grounded &= any(_contains(line, label) and _number_pair(line, lo, hi) for line in lines)
    content += [_text(49, bottom + 8, _value(x0), "start", 7),
                _text(264, bottom + 8, _value(x1), "end", 7)]
    return _svg(285, bottom + 22, content, grounded)


def build_figures(records: dict, source: str) -> dict[str, Figure]:
    _require(len(records) <= 2, "too many figures")
    figures = {}
    for plot_id, record in records.items():
        _require(re.fullmatch(r"[a-zA-Z][\w-]{0,31}", plot_id, re.ASCII) is not None,
                 "invalid asset identifier")
        _require(isinstance(record, dict) and isinstance(record.get("kind"), str), "missing plot kind")
        if "caption" in record:
            _label(record["caption"], 180)
        build = {"flow": _flow, "curve": _curve, "regime": _regime}.get(record["kind"])
        _require(build is not None, "unsupported plot kind")
        figures[plot_id] = build(record, source)
    return figures
