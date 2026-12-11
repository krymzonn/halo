"""Raster-based Tersheet measurements from the compiled PDF."""

import io
import re
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from competition.broadsheet.scripts.broadsheet.syntax import GradeReject
from competition.broadsheet.scripts.broadsheet.worker import A4_HEIGHT, A4_WIDTH

MAX_RASTER_PAGES = 12
PX_MM = 4
TOP_MM, BOTTOM_MM = 12, 285
HEIGHT = (BOTTOM_MM - TOP_MM) * PX_MM


def pdf_info(run, work, filename="sheet.pdf"):
    """Read every page's geometry; separately report why raster analysis should be skipped."""
    cp = run("pdfinfo", [filename], work, candidate=True)
    match = re.search(rb"^Pages:\s+(\d+)", cp.stdout, re.M)
    if cp.returncode or not match or int(match[1]) < 1:
        raise GradeReject("pdf", "unreadable PDF page count")
    count = int(match[1])
    geometry = {"pages": count, "portrait_a4": False}
    cp = run("pdfinfo", ["-f", "1", "-l", str(count), filename], work, candidate=True)
    sizes = re.findall(rb"^Page(?:\s+\d+)?\s+size:\s+([\d.]+) x ([\d.]+) pts", cp.stdout, re.M)
    rotations = re.findall(rb"^Page(?:\s+\d+)?\s+rot:\s+(-?\d+)", cp.stdout, re.M)
    if cp.returncode or len(sizes) != count or len(rotations) != count:
        return geometry, "unreadable_page_sizes"
    if any(abs(float(w) - A4_WIDTH) > 0.25 or abs(float(h) - A4_HEIGHT) > 0.25 for w, h in sizes):
        return geometry, "expected_portrait_a4"
    if any(rotation != b"0" for rotation in rotations):
        return geometry, "expected_portrait_a4"
    geometry["portrait_a4"] = True
    return geometry, "raster_page_limit" if count > MAX_RASTER_PAGES else None


def _bands(column):
    # A band counts if marks spread across at least 1 mm of horizontal
    # pixels. Its height, rather than dark pixel mass, includes light figures.
    return np.array(
        [column[start : start + PX_MM].any(axis=0).sum() >= PX_MM for start in range(0, len(column), PX_MM)],
        dtype=bool,
    )


def _body_height(column, page, start, end):
    top = HEIGHT if page < start[0] else start[1] if page == start[0] else 0
    bottom = 0 if page > end[0] else end[1] if page == end[0] else HEIGHT
    if bottom <= top:
        return 0
    # Keep the bands aligned with the full-page measurement when masking
    # headers and the bottom region.
    body = np.zeros_like(column)
    body[top:bottom] = column[top:bottom]
    return int(_bands(body).sum())


def _position(mark, count):
    if not isinstance(mark, dict):
        return None
    page, y = mark.get("page"), mark.get("y_mm")
    if type(page) is int and 1 <= page <= count and type(y) in (int, float) and 0 <= y <= 297:
        return page, max(0, min(HEIGHT, round((y - TOP_MM) * PX_MM)))
    return None


def _balance(left, right):
    return round(abs(left - right) / max(left, right), 4) if left or right else None


def measure_masthead(run, work, share, regions):
    """Count rendered text lines at the fork's 24/16 pt sizes above the left body."""
    left = regions.get("left")
    if _position(left, 1) is None:
        return {"status": "unavailable", "reason": "missing_first_page_body_boundary"}
    cp = run(
        "pdftohtml",
        ["-xml", "-i", "-zoom", "1", "-noroundcoord", "-f", "1", "-l", "1", "-stdout", "sheet.pdf"],
        work,
        candidate=True,
    )
    if cp.returncode:
        return {"status": "unavailable", "reason": "pdf_text_extraction"}
    page = ElementTree.fromstring(cp.stdout).find("page")
    if page is None:
        return {"status": "unavailable", "reason": "missing_pdf_text_page"}
    sizes = {f.get("id"): float(f.attrib["size"]) for f in page.findall("fontspec")}
    right_pt = (12 + 180 * share / 100) * 72 / 25.4
    bottom_pt = left["y_mm"] * 72 / 25.4
    result = {}
    for role, size in (("title", 24), ("subtitle", 16)):
        tops = sorted(
            float(t.attrib["top"])
            for t in page.findall("text")
            if sizes.get(t.get("font")) == size
            and float(t.attrib["left"]) < right_pt
            and float(t.attrib["top"]) < bottom_pt
            and "".join(t.itertext()).strip()
        )
        lines = []
        for y in tops:
            if not lines or y - lines[-1] > size / 3:
                lines.append(y)
        result[role] = {"lines": len(lines), "pass": len(lines) == 1}
    result["pass"] = result["title"]["pass"] and result["subtitle"]["pass"]
    return result


def measure_layout(run, work, artifacts, count, share, regions):
    """Count printable occupied height and spill; exclude the 6 mm divider gutter."""
    starts = [_position(regions.get(key), count) for key in ("left", "right")]
    end = _position(regions.get("bottom"), count) if "bottom" in regions else (count, HEIGHT)
    body_ok = end is not None and all(start is not None for start in starts)
    # A4 minus 12 mm side margins and a 6 mm central gutter.
    split = round(180 * PX_MM * share / 100)
    pages = []
    spill_mm = spill_extent_mm = 0
    body_mm = [0, 0]
    for page in range(1, count + 1):
        cp = run(
            "pdftoppm",
            ["-f", str(page), "-l", str(page), "-singlefile", "-r", "101.6", "-gray", "sheet.pdf"],
            work,
            candidate=True,
        )
        if cp.returncode:
            raise GradeReject("pdf_raster", f"unable to rasterize page {page}")
        try:
            with Image.open(io.BytesIO(cp.stdout)) as image:
                if image.mode != "L" or abs(image.width - 840) > 1 or abs(image.height - 1188) > 1:
                    raise GradeReject("pdf_raster", f"unexpected A4 raster for page {page}")
                image.save(artifacts / f"page-{page}.png")
                ink = np.asarray(image) < 224
        except OSError as error:
            raise GradeReject("pdf_raster", f"invalid raster for page {page}") from error
        content = ink[TOP_MM * PX_MM : BOTTOM_MM * PX_MM, 12 * PX_MM : 198 * PX_MM]
        columns = [content[:, :split], content[:, split + 6 * PX_MM :]]
        left, right = map(_bands, columns)
        column_mm = [int(left.sum()), int(right.sum())]
        occupied_rows = left | right
        page_occupied_mm = int(occupied_rows.sum())
        if page > 1:
            spill_mm += page_occupied_mm
            if page_occupied_mm:
                spill_extent_mm = (page - 2) * (BOTTOM_MM - TOP_MM) + int(np.flatnonzero(occupied_rows)[-1]) + 1
        page_body = None
        if body_ok:
            page_body = [_body_height(column, page, start, end) for column, start in zip(columns, starts, strict=True)]
            body_mm = [total + height for total, height in zip(body_mm, page_body, strict=True)]
        pages.append(
            {
                "page": page,
                "left_occupied_mm": column_mm[0],
                "right_occupied_mm": column_mm[1],
                "occupied_mm": page_occupied_mm,
                "left_body_mm": page_body[0] if page_body else None,
                "right_body_mm": page_body[1] if page_body else None,
                "body_imbalance": _balance(*page_body) if page_body else None,
            }
        )
    printable_mm = BOTTOM_MM - TOP_MM
    return {
        "left_share_pct": share,
        "pages": pages,
        "spill_occupied_mm": spill_mm,
        "spill_page_equivalents": round(spill_mm / printable_mm, 4),
        "spill_extent_mm": spill_extent_mm,
        "spill_extent_page_equivalents": round(spill_extent_mm / printable_mm, 4),
        "left_body_mm": body_mm[0] if body_ok else None,
        "right_body_mm": body_mm[1] if body_ok else None,
        "body_imbalance": _balance(*body_mm) if body_ok else None,
    }
