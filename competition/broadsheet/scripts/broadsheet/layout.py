"""PDF evidence alignment and 150 PPI printable-area metrics."""

from __future__ import annotations

from collections import defaultdict
import re
import unicodedata

from PIL import Image

from .worker import A4_HEIGHT, A4_WIDTH, MARGIN, Render, Span

_INK = [255 if x < 160 else 0 for x in range(256)]
_MARK = [255 if x < 252 else 0 for x in range(256)]
_CHROME = {"masthead", "meta", "title", "tag", "note", "provenance", "header", "raw", "table_header"}
_TOKENS = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+|[≤≥→×=<>+/\-%|]", re.UNICODE)
_SYMBOLS = str.maketrans({"−": "-", "–": "-", "—": "-", "‐": "-", "‑": "-",
                          "\u00ad": "", "\u200b": "", "⁄": "/"})
_RUNNING_HEADER = re.compile(r"\bPage\s+\d+\s*/\s*\d+\s*$", re.I)


def tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).casefold().translate(_SYMBOLS)
    text = re.sub(r"[<>]=|->|--+", lambda m: {
        "<=": "≤", ">=": "≥", "->": "→"
    }.get(m[0], "-"), text)
    return _TOKENS.findall(text)


def substantive(unit) -> bool:
    return unit.kind not in _CHROME | {"heading", "figure"} and any(
        char.isalnum() for char in unit.text
    )


def _inked(span: Span, black: Image.Image) -> bool:
    sx, sy = black.width / A4_WIDTH, black.height / A4_HEIGHT
    box = (max(0, int(span.left * sx)), max(0, int(span.top * sy)),
           min(black.width, int(span.right * sx + 1)), min(black.height, int(span.bottom * sy + 1)))
    if box[0] >= box[2] or box[1] >= box[3]:
        return False
    patch = black.crop(box)
    return patch.histogram()[255] >= 2


def _split_at(splits, page) -> float:
    raw = splits[min(page, len(splits) - 1)] if splits else 0.57
    if isinstance(raw, (tuple, list)):
        raw = raw[0]
    return MARGIN + (A4_WIDTH - 2 * MARGIN) * (raw / 100 if raw > 1 else raw)


def _plausible_sequence(spans: list[Span]) -> bool:
    for a, b in zip(spans, spans[1:]):
        gap = b.top - a.top
        if gap < -8 or gap > 17:
            return False
        if abs(gap) <= 5 and (b.left > a.right + 18 or b.left < a.left - 5):
            return False
    return True


def align_visible(render: Render, units, splits) -> dict[int, list[Span]]:
    """One-to-one textual mapping into visible XML tokens, with pane geometry.

    Preserve XML order (inline font changes and table cells), but do not let
    a string match combine physically distant PDF fragments.
    """
    masks = [img.point(_INK) for img in render.pages]
    pdftotext_tokens = [set(tokens(page)) for page in render.text.split("\f")]
    streams = defaultdict(list)
    for idx, span in enumerate(render.spans):
        tt = tokens(span.text)
        if not tt or not (4.8 <= span.size <= 16):
            continue
        text_page = pdftotext_tokens[min(span.page, len(pdftotext_tokens) - 1)]
        if not any(t in text_page and t[0].isalnum() for t in tt):
            # Signs and operators commonly have their own math font span.
            if any(t[0].isalnum() for t in tt):
                continue
        if not _inked(span, masks[span.page]):
            continue
        side = int(span.left >= _split_at(splits, span.page))
        for stream in ((span.page, side), (span.page, -1)):
            streams[stream].extend((word, idx, offset) for offset, word in enumerate(tt))
    positions = {}
    for key, words in streams.items():
        index = defaultdict(list)
        for pos, (word, _, _) in enumerate(words):
            index[word].append(pos)
        positions[key] = index
    used = set()
    aligned = {}

    def search(key, expected):
        words = streams.get(key, ())
        index = positions.get(key, {})
        first = expected[0]
        starts = list(index.get(first, ()))
        if len(first) > 5 and first.isalpha():
            starts.extend(pos for n in range(2, len(first) - 1)
                          for pos in index.get(first[:n], ()))
        for start in sorted(starts):
            if start + len(expected) > len(words):
                continue
            # Limit joining to up to two automatic line-end hyphenations.
            i, got, skipped = start, 0, 0
            while got < len(expected) and i < len(words):
                word, sid, off = words[i]
                if (sid, off) in used:
                    break
                target = expected[got]
                if word != target:
                    if (skipped < 2 and i + 2 < len(words) and target.isalpha()
                            and words[i + 1][0] == "-" and word + words[i + 2][0] == target
                            and words[i + 2][1] != sid
                            and all((s, o) not in used for _, s, o in words[i + 1:i + 3])):
                        i += 2
                        skipped += 1
                    else:
                        break
                i += 1
                got += 1
            if got != len(expected):
                continue
            run = words[start:i]
            spans = [render.spans[sid] for sid in dict.fromkeys(sid for _, sid, _ in run)]
            if _plausible_sequence(spans):
                used.update((sid, off) for _, sid, off in run)
                return spans
        return []

    # Reserve known decorations first; they can never stand in for body text.
    order = sorted(range(len(units)), key=lambda i: units[i].kind not in _CHROME | {"heading"})
    for i in order:
        unit = units[i]
        expected = tokens(unit.text)
        if not expected or not any(t[0].isalnum() for t in expected):
            continue
        page = max(0, min(unit.page, len(render.pages) - 1))
        rail = unit.rail if unit.rail in (0, 1) else -1
        pages = [page, *[p for p in range(len(render.pages)) if p != page]]
        if unit.kind in _CHROME:
            pages = [page]
        for p in pages:
            spans = search((p, rail), expected)
            if spans:
                aligned[i] = spans
                break
    return aligned


def raw_layout(img: Image.Image) -> dict[str, float]:
    """Same 8.5 mm crop, 52% split and thresholds as skill check_layout.py."""
    mx = int(img.width * (8.5 / 210))
    my = int(img.height * (8.5 / 297))
    crop = img.crop((mx, my, img.width - mx, img.height - my))
    mid = int(crop.width * 0.52)
    hist = crop.histogram()
    black = crop.point(_INK)
    def last(mask):
        box = mask.getbbox()
        return 100 * box[3] / crop.height if box else 0.0
    total = crop.width * crop.height
    return {
        "vertical_fill_pct": last(crop.point(_MARK)),
        "left_extent_pct": last(black.crop((0, 0, mid, crop.height))),
        "right_extent_pct": last(black.crop((mid, 0, crop.width, crop.height))),
        "black_ink_pct": 100.0 * sum(hist[:160]) / total,
        "shaded_area_pct": 100.0 * sum(hist[160:252]) / total,
    }


def _ramp(v):
    return min(1.0, max(0.0, v))


def score_pages(pages, mode):
    """Pure metric→score step; exact boundary cases need no rendering."""
    low, high = ((60., 85.) if len(pages) == 2 else
                 (65., 80.) if mode == "briefing" else (75., 92.))
    fills, balances = [], []
    caps = {}
    shades = []
    for p in pages:
        extent = p["effective_fill_pct"]
        fill = (1.0 if low <= extent <= high else
                _ramp((extent - (low - 20)) / 20) if extent < low
                else _ramp((96 - extent) / (96 - high)))
        fills.append(fill * p["occupied_bins"] / 10)
        left, right = p["effective_left_pct"], p["effective_right_pct"]
        balances.append(_ramp((25 - abs(left - right)) / 15) if min(left, right) > 0 else 0.)
        shades.append(float(p["shaded_area_pct"] < 30))
        if extent >= 96:
            caps["bottom_fill"] = 0.60
        if p["shaded_area_pct"] >= 30:
            caps["shade"] = 0.60
        if p["out_of_bounds"]:
            caps["out_of_bounds"] = 0.60
    extents = [p["effective_fill_pct"] for p in pages]
    economy = float(len(pages) == 1 or (sum(extents) > 115 and min(extents) >= 38))
    if len(pages) == 2 and extents[-1] < 38:
        caps["orphan_tail"] = 0.40
    terms = {"fill": min(fills), "balance": min(balances), "economy": economy, "shade": min(shades)}
    lscore = sum(terms[k] * w for k, w in (("fill", .40), ("balance", .25),
                                          ("economy", .20), ("shade", .15)))
    return lscore, terms, caps


def measure_layout(render, units, visible, splits, figures, mode):
    rectangles = [[] for _ in render.pages]
    for i, spans in visible.items():
        unit = units[i]
        if not substantive(unit):
            continue
        for span in spans:
            rectangles[span.page].append((span.left, span.top, span.right, span.bottom, unit.rail))
        # A trusted graph immediately above matched caption; SVG axis labels
        # by themselves aren't PDF evidence or a way to pad the rail.
        figure = figures.get(unit.group) if unit.kind == "caption" else None
        if figure and figure.grounded:
            first = spans[0]
            split = _split_at(splits, first.page)
            x0 = split + 2.6 * 72 / 25.4 if unit.rail == 1 else MARGIN
            x1 = (split - 2.6 * 72 / 25.4 if unit.rail == 0 else A4_WIDTH - MARGIN)
            bottom = first.top - 1.5
            top = max(MARGIN, bottom - (x1 - x0) * figure.aspect)
            if top < bottom:
                rectangles[first.page].append((x0, top, x1, bottom, unit.rail))
    h = A4_HEIGHT - MARGIN * 2
    def pct(y):
        return max(0., 100 * (y - MARGIN) / h)
    pages = []
    overflow = set()
    for span in render.spans:
        # The running header and first-page masthead are not body. Scan every
        # other PDF span for horizontal/bottom spill even if it did not align.
        if _RUNNING_HEADER.search(span.text) and span.bottom < MARGIN + 2:
            continue
        if span.page == 0 and span.top < MARGIN + 4 and span.size >= 13:
            continue
        if (span.left < MARGIN - 1 or span.right > A4_WIDTH - MARGIN + 1
                or span.bottom > A4_HEIGHT - MARGIN + 1):
            overflow.add(span.page)
    for number, (img, rects) in enumerate(zip(render.pages, rectangles, strict=True)):
        ext = max((y1 for _, _, _, y1, _ in rects), default=MARGIN)
        rails = [pct(max((y1 for _, _, _, y1, rail in rects if rail == side), default=MARGIN))
                 for side in (0, 1)]
        bins = sum(any(y1 > MARGIN + j * (ext - MARGIN) / 10
                       and y0 < MARGIN + (j + 1) * (ext - MARGIN) / 10
                       for _, y0, _, y1, _ in rects) for j in range(10)) if ext > MARGIN else 0
        out = number in overflow or any(
            x0 < MARGIN - 1 or y0 < MARGIN - 1 or x1 > A4_WIDTH - MARGIN + 1
            or y1 > A4_HEIGHT - MARGIN + 1 for x0, y0, x1, y1, _ in rects)
        pages.append({**raw_layout(img), "effective_fill_pct": pct(ext), "out_of_bounds": out,
                      "occupied_bins": bins, "effective_left_pct": rails[0], "effective_right_pct": rails[1]})
    return pages, score_pages(pages, mode)
