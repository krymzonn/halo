"""Render one Tersheet figure record to a printable SVG (no model or network)."""

import argparse
import json
import re
import sys
from calendar import month_abbr, month_name
from html import escape
from pathlib import Path

from PIL import ImageFont

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from competition.broadsheet.scripts.broadsheet.figures import (  # noqa: E402
    _arr,
    _fields,
    _label,
    _number,
    _require,
    build_figures,
)
from competition.broadsheet.scripts.broadsheet.syntax import GradeReject  # noqa: E402


def label_lines(label, width, font):
    """Wrap to the actual Plex Sans advance at 9 pt, including unbroken names."""
    lines = []
    line = ""
    for word in label.split():
        candidate = f"{line} {word}" if line else word
        if font.getlength(candidate) <= width * 4:
            line = candidate
            continue
        if line:
            lines.append(line)
        line = ""
        for char in word:
            if line and font.getlength(line + char) > width * 4:
                lines.append(line)
                line = ""
            line += char
    return [*lines, line]


def display_timestamp(value):
    """Reorder unambiguous English calendar dates; never infer missing fields."""
    months = {name.lower(): month_abbr[i] for i in range(1, 13) for name in (month_name[i], month_abbr[i])}
    months["sept"] = "Sep"
    day = r"\d{1,2}(?:[–-]\d{1,2})?"
    month = r"[A-Za-z]+\.?"
    year = r"\d{4}"
    qualified = re.fullmatch(r"(early|mid|late|by|before|after|circa)\s+(\d{4}s?)", value, re.I)
    if qualified:
        return f"{qualified[2]} ({qualified[1].lower()})"
    clock = r"(?:\s+(?P<clock>\d{1,2}:\d{2}(?::\d{2})?))?"
    for date in (
        rf"(?:(?P<day>{day}) )?(?P<month>{month})(?: (?P<year>{year}))?",
        rf"(?P<month>{month}) (?P<day>{day}),? (?P<year>{year})",
    ):
        match = re.fullmatch(date + clock, value)
        if match and (mon := months.get(match["month"].lower().rstrip("."))):
            return " ".join(s for s in (match["year"], mon, match["day"], match["clock"]) if s)
    return value


def timeline_svg(record, fonts=None):
    _fields(record, {"kind", "events"}, {"caption"})
    events = []
    for event in _arr(record["events"], 2, 12):
        _fields(event, {"at", "label"})
        events.append((display_timestamp(_label(event["at"], 32)), _label(event["label"], 96)))

    # The v0.1.11 proof used a 77.4 mm column and 9 pt type. Leave room
    # for a wider monospace fallback when Iosevka Slab isn't installed.
    width = 219.4
    rail = min(117, max(49, 8 + max(len(at) for at, _ in events) * 5.5))
    label_x = rail + 10
    font, mono = fonts or (
        ImageFont.truetype("IBMPlexSans-Regular.ttf", 36),
        ImageFont.truetype("DejaVuSansMono.ttf", 36),
    )
    y = 12
    rows = []
    for at, label in events:
        lines = label_lines(label, width - label_x - 4, font)
        stamp = label_lines(at, rail - 7, mono)
        rows.append((y, stamp, lines))
        y += 20 + 11 * (max(len(lines), len(stamp)) - 1)
    height = y - 8
    caption = _label(record["caption"], 180) if "caption" in record else "Event timeline"
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="77.4mm" height="{height}pt" viewBox="0 0 {width} {height}">',
        f"<title>{escape(caption)}</title>",
        f'<path d="M{rail} 12 V{rows[-1][0]}" fill="none" stroke="black" stroke-width=".55"/>',
    ]
    for i, (y, at, lines) in enumerate(rows):
        fill = "black" if i in (0, len(rows) - 1) else "white"
        svg.append(f'<circle cx="{rail}" cy="{y}" r="2.3" fill="{fill}" stroke="black" stroke-width=".8"/>')
        for j, line in enumerate(at):
            svg.append(
                f'<text x="0" y="{y + 3 + 11 * j}" font-family="Iosevka Slab, monospace" font-size="9">{escape(line)}</text>'
            )
        for j, line in enumerate(lines):
            svg.append(
                f'<text x="{label_x}" y="{y + 3 + 11 * j}" font-family="IBM Plex Sans, sans-serif" '
                f'font-size="9">{escape(line)}</text>'
            )
    return "\n".join([*svg, "</svg>", ""])


def bar_svg(record, fonts=None):
    _fields(record, {"kind", "measure", "unit", "items"}, {"caption"})
    measure = _label(record["measure"], 64)
    unit = record["unit"] if record["unit"] == "%" else _label(record["unit"], 20)
    title = f"{measure} ({unit})"
    caption = _label(record["caption"], 180) if "caption" in record else title
    items = []
    for item in _arr(record["items"], 2, 8):
        _fields(item, {"label", "value"})
        items.append((_label(item["label"], 64), _number(item["value"])))
    _require(len({label.casefold() for label, _ in items}) == len(items), "duplicate bar label")
    items.sort(key=lambda item: item[1], reverse=True)

    # One linear scale, always including zero, also for signed comparisons.
    minimum = min(0, items[-1][1])
    maximum = max(0, items[0][1])
    span = maximum - minimum or 1
    width = 219.4
    plot_width = width - 4
    zero = 2 - minimum / span * plot_width
    font = fonts[0] if fonts else ImageFont.truetype("IBMPlexSans-Regular.ttf", 36)
    y = 10
    content = [f"<title>{escape(caption)}</title>"]
    for line in label_lines(title, plot_width, font):
        content.append(f'<text x="2" y="{y}">{escape(line)}</text>')
        y += 11
    for label, value in items:
        value_text = str(value).removesuffix(".0")
        label_width = plot_width - font.getlength(value_text) / 4 - 6
        y += 5
        content.append(f'<text x="{width - 2}" y="{y}" text-anchor="end">{value_text}</text>')
        for line in label_lines(label, label_width, font):
            content.append(f'<text x="2" y="{y}">{escape(line)}</text>')
            y += 11
        length = value / span * plot_width
        left = min(zero, zero + length)
        content.append(f'<rect x="{left:.3f}" y="{y - 8}" width="{abs(length):.3f}" height="5" fill="#333333"/>')
        content.append(f'<path d="M{zero:.3f} {y - 9}v7" stroke="black" stroke-width=".6"/>')
        y += 7
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="77.4mm" height="{y}pt" '
            f'viewBox="0 0 {width} {y}" font-family="IBM Plex Sans, sans-serif" font-size="9">',
            *content,
            "</svg>",
            "",
        ]
    )


def render_record(record, *, fonts=None):
    """Validate a data-only plot and render it; content grounding is separate."""
    _require(isinstance(record, dict) and isinstance(record.get("kind"), str), "missing plot kind")
    if record["kind"] == "timeline":
        return timeline_svg(record, fonts)
    if record["kind"] == "bar":
        return bar_svg(record, fonts)
    return build_figures({"diagram": record}, "")["diagram"].svg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="JSON object with kind timeline, bar, flow, curve or regime")
    parser.add_argument("output", type=Path, help="output SVG path")
    args = parser.parse_args()
    try:
        record = json.loads(args.record.read_text(encoding="utf-8"))
        args.output.write_text(render_record(record), encoding="utf-8")
    except (OSError, ValueError, GradeReject) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
