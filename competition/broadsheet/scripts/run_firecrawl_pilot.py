#!/usr/bin/env python3
"""Scrape a rights-cleared URL manifest, then extract and deduplicate source cuts."""

import argparse
import fcntl
import json
import re
import sys
import time
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from build_broadsheet_dataset import intake_item
from dataset_pipeline.common import canonical_json, read_jsonl, sha256, write_jsonl
from dataset_pipeline.dedup import FrozenIndex
from dataset_pipeline.partners import (
    FIRECRAWL_ENDPOINT,
    _firecrawl_markdown,
    _firecrawl_request,
    _firecrawl_rights,
    _no_echo,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/firecrawl"
BASELINES = (
    ROOT / "data/sol_synthetic/sol62_gold_270.jsonl",
    ROOT / "data/sol_synthetic/grpo_sources_240.jsonl",
    ROOT / "data/eval/general_retention_100.jsonl",
)
MIN_WORDS, MAX_WORDS = 500, 1300
MIN_REQUEST_INTERVAL = 7
MAX_RESPONSE_BYTES = 12 * 1024 * 1024
PARAGRAPH = re.compile(r"\S.*?(?=\r?\n[ \t]*\r?\n|\Z)", re.S)
FENCE = re.compile(r"(?m)^ {0,3}(`{3,}|~{3,})")
LINE = re.compile(r"(?m)^[^\r\n]+")
NAV_ENTRY = re.compile(r"^\s*(?:[-+*]\s+|\|)")
INLINE_LINK = r"\[([^\]\n]*)\]\((?:[^()\n]|\([^()\n]*\))*\)"
IMAGE = re.compile(r"!" + INLINE_LINK)
LINKED_IMAGE = re.compile(r"\[!" + INLINE_LINK + r"\]\([^()\n]*\)")
RENDER_CONTROL = re.compile(
    r"(?m)^(?:Copy|Copy to clipboard|Copy to Clipboard|(?:html|rust|python)Copy|"
    r"\[Click to enlarge\]\([^()\n]*\))[ \t]*$"
)
CHART_WIDGET = re.compile(
    r"(?ms)^#### [^\n]+\n\nChart with \d+ data series\.\n.*?^End of interactive chart\.[ \t]*$"
)
GLOSSARY_BREAK = re.compile(
    r"(?m)^(?![ \t]*(?:[#|>!\[`]|[-+*] |(?:\(\d+\.\d+\.\d+\)\s*)?\$\$))"
    r"([^\n]*[^\s.!?:;])\n\n([*_]*[A-Za-z][A-Za-z -]{0,55}[*_]*)\n\n[ \t]*(?=[a-z,.)’])"
)
BOILERPLATE = re.compile(
    r"(?im)^ *(?:#{1,6}\s+)?(?:skip to main content|table of contents|in this article|submit correction|"
    r"recommended articles|help improve MDN|browser compatibility|support center|"
    r"cookie (?:settings|preferences)|back to top|previous\s+next)\s*$"
    r"|^ *\| *\[prev\]|^ *- +## +also in\b|^ *<(?:script|nav|iframe)\b|!\[[^\]]*\]\(data:"
)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def load_key():
    """Read the .env assignment without running it as shell code."""
    path = ROOT / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            match = re.fullmatch(
                r"""\s*(?:export\s+)?FIRECRAWL_API_KEY\s*=\s*"""
                r"""(?:"([^"]*)"|'([^']*)'|([^#\s]+))\s*(?:#.*)?""",
                line,
            )
            if match and (key := next(value for value in match.groups() if value is not None)):
                return key
    raise ValueError("FIRECRAWL_API_KEY is missing from the repository .env")


def plan_manifest(path):
    plan, ids, urls = [], set(), set()
    for number, row in enumerate(read_jsonl(path), 1):
        try:
            request, cost = _firecrawl_request(row)
            url = request.get("url")
            if cost != 1 or not url or urlsplit(url).scheme != "https":
                raise ValueError("only one-credit HTTPS URL scrapes are allowed")
            if any((urlsplit(url).query, urlsplit(url).fragment)) or "response" in row:
                raise ValueError("expected a canonical URL and no embedded response")
            provenance = _firecrawl_rights(row, request)
            if not all(provenance.get(field) for field in ("title", "attribution", "license_url", "provider_terms_url")):
                raise ValueError("expected title, attribution, license evidence, and provider terms evidence")
            item_id = row.get("id")
            if not isinstance(item_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", item_id):
                raise ValueError("invalid manifest ID")
            if item_id in ids or url in urls:
                raise ValueError("duplicate manifest ID or URL")
            if row.get("mode") not in ("handbook", "briefing") or row.get("page_demand") not in ("1p", "2p"):
                raise ValueError("invalid mode or page demand")
            if row.get("shape") not in ("ledger", "contrast", "caveat", "process", "curve_regime"):
                raise ValueError("invalid shape")
            if type(row.get("quantitative")) is not bool or not isinstance(row.get("domain"), str) or not row["domain"]:
                raise ValueError("expected domain and quantitative flag")
            for field in ("start", "end"):
                if field in row and (not isinstance(row[field], str) or not row[field].strip()):
                    raise ValueError("excerpt anchors must be nonempty text")
            edits = row.get("markdown_edits", [])
            if not isinstance(edits, list) or not all(
                isinstance(edit, list) and len(edit) == 2 and all(isinstance(part, str) for part in edit) and edit[0]
                for edit in edits
            ):
                raise ValueError("Markdown edits must be pairs of original and replacement text")
        except ValueError as error:
            raise ValueError(f"manifest row {number}: {error}") from None
        # PDF parsing can bill per page even after a redirect. No additional formats,
        # browser actions, or enhanced features are requested.
        request.update(parsers=[], proxy="basic")
        ids.add(item_id)
        urls.add(url)
        plan.append((row, request))
    return plan


def scrape(payload, api_key):
    request = Request(
        FIRECRAWL_ENDPOINT,
        data=canonical_json(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with build_opener(NoRedirect()).open(request, timeout=75) as stream:
            body = stream.read(MAX_RESPONSE_BYTES + 1)
    except HTTPError as error:
        error.close()
        return {"error": f"Firecrawl HTTP {error.code}"}
    except (URLError, OSError, HTTPException):
        return {"error": "Firecrawl connection failed; billing unknown"}
    if len(body) > MAX_RESPONSE_BYTES:
        return {"error": "Firecrawl response exceeded the size limit"}
    try:
        response = json.loads(body)
        _no_echo(response, (api_key,))
    except ValueError:
        return {"error": "Firecrawl returned invalid or credential-bearing JSON"}
    if not isinstance(response, dict):
        return {"error": "Firecrawl returned a malformed response"}
    return {"response": response}


def load_cache(path):
    cache = {}
    for row in read_jsonl(path) if path.exists() else ():
        url = row.get("url")
        if not isinstance(url, str) or url in cache or not isinstance(row.get("request_sha256"), str):
            raise ValueError("invalid or duplicate cache entry")
        if type(row.get("attempted_at")) not in (int, float) or row["attempted_at"] < 0:
            raise ValueError("invalid cache attempt timestamp")
        if ("response" in row) == ("error" in row):
            raise ValueError("cache entry must contain a response or an error")
        if "response" in row and not isinstance(row["response"], dict):
            raise ValueError("cache response must be a JSON object")
        cache[url] = row
    return cache


def anchor_key(text):
    """Match a curated heading or paragraph prefix independently of link markup."""
    text = re.sub(INLINE_LINK, r"\1", text)
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def anchor_offset(markdown, anchor, start=0):
    key = anchor_key(anchor)
    for line in LINE.finditer(markdown, start):
        if NAV_ENTRY.match(line[0]):
            continue
        plain = anchor_key(line[0])
        if plain == key or plain.startswith(key + " "):
            return line.start()
    raise ValueError("curated excerpt anchor not found")


def clean_cut(text, row):
    for original, corrected in row.get("markdown_edits", ()):
        if original in text:
            text = text.replace(original, corrected)
    # Captions are text; embedded media can carry a separate license.
    text = IMAGE.sub("", LINKED_IMAGE.sub("", text))
    text = RENDER_CONTROL.sub("", CHART_WIDGET.sub("", text))
    if row.get("unwrap_glossary"):
        previous = None
        while text != previous:
            previous = text
            text = GLOSSARY_BREAK.sub(
                lambda m: f"{m[1]} {m[2]}" + (" " if text[m.end()].islower() else ""), text
            )
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def excerpt(markdown, row):
    """Select whole Markdown blocks, starting at a manifest-reviewed boundary."""
    start = anchor_offset(markdown, row["start"]) if "start" in row else 0
    end = anchor_offset(markdown, row["end"], start + 1) if "end" in row else len(markdown)
    start += len(markdown[start:end]) - len(markdown[start:end].lstrip())
    window = markdown[start:end].rstrip()
    if not window or "\x00" in window:
        raise ValueError("empty or malformed Markdown")
    if any(original not in window for original, _ in row.get("markdown_edits", ())):
        raise ValueError("publisher-verified Markdown correction did not match the scrape")
    fence = None
    last_good = None
    for block in PARAGRAPH.finditer(window):
        for mark in FENCE.finditer(block[0]):
            marker = mark[1]
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
        if BOILERPLATE.search(block[0]):
            break
        raw_cut = window[:block.end()].rstrip()
        text = clean_cut(raw_cut, row)
        words = len(text.split())
        if words > MAX_WORDS:
            break
        # A completed fenced example is also a valid end to an excerpt.
        closed_block = re.search(r"""(?:[.!?][)"'”’*_]*|(?:`{3,}|~{3,}))$""", text)
        if words >= MIN_WORDS and fence is None and closed_block:
            last_good = text, [start, start + len(raw_cut)]
    if last_good is None:
        raise ValueError("no clean 500–1300-word excerpt at the curated boundary")
    return last_good


def source_item(row, cached):
    if "error" in cached:
        raise ValueError(cached["error"])
    response = cached["response"]
    if response.get("success") is not True or not isinstance(response.get("data"), dict):
        raise ValueError("Firecrawl API did not return a successful v2 scrape")
    markdown, reported_url = _firecrawl_markdown(response, alexandria=False)
    metadata = response["data"].get("metadata", {})
    final_url = metadata.get("url") or reported_url
    if reported_url != row["url"] or final_url != row["url"]:
        raise ValueError("Firecrawl reported a URL outside the cleared manifest entry")
    if not isinstance(markdown, str) or not markdown.strip():
        raise ValueError("Firecrawl did not return Markdown")
    source, offsets = excerpt(markdown, row)
    provenance = {
        **row["provenance"],
        "partner": "firecrawl",
        "source_url": row["url"],
        "scraped_at": datetime.fromtimestamp(cached["attempted_at"], timezone.utc).isoformat(),
        "firecrawl_markdown_sha256": sha256(markdown),
        "firecrawl_cut_offsets": offsets,
    }
    # The raw slice stays in the cache. Pipeline offsets refer to the
    # distributable text after documented formatting cleanup.
    if source != markdown[slice(*offsets)]:
        provenance["firecrawl_markdown_edited"] = True
        provenance["excerpt_changes"] = (
            "Selected cut; removed embedded media and rendering controls where present. "
            "Restored publisher notation or repaired formatting where specified in the manifest."
        )
    item = intake_item({
        **{field: row[field] for field in ("id", "domain", "mode", "shape", "quantitative", "page_demand")},
        "kind": "real",
        "provenance": provenance,
        "source": source,
        "cut_offsets": [0, len(source)],
    })
    item.pop("prompt")
    item["word_count"] = len(item["source"].split())
    return item


def run(args):
    plan = plan_manifest(args.manifest)[:args.limit]
    if not plan:
        raise ValueError("no URLs selected")
    index = FrozenIndex.empty()
    for path in BASELINES:
        for row in read_jsonl(path):
            index.add(row)
    baseline_count = len(index.entries)

    paths = [path.resolve() for path in (args.manifest, args.cache, args.out, *BASELINES, ROOT / ".env")]
    if len(set(paths)) != len(paths):
        raise ValueError("manifest, cache, output, .env, and reference paths must be distinct")
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    lock_path = args.cache.with_name(args.cache.name + ".lock")
    if lock_path.resolve() in paths:
        raise ValueError("cache lock would overlap an input or output path")
    items, collisions, attempts, reported_credits, uncertain = [], 0, 0, 0, 0
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache = load_cache(args.cache)
        misses = sum(row["url"] not in cache for row, _ in plan)
        if misses > args.max_credits:
            raise ValueError(f"{misses} uncached URLs exceed the {args.max_credits}-credit cap; no calls sent")
        key = load_key() if misses else None
        if key:
            _no_echo(plan, (key,))
        last_request = max((entry["attempted_at"] for entry in cache.values()), default=0)
        for row, request in plan:
            url = row["url"]
            request_hash = sha256(canonical_json(request))
            if url not in cache:
                time.sleep(max(0, MIN_REQUEST_INTERVAL - (time.time() - last_request)))
                last_request = time.time()
                cached = {
                    "url": url, "request_sha256": request_hash, "attempted_at": last_request,
                    "error": "interrupted Firecrawl attempt; billing unknown",
                }
                cache[url] = cached
                write_jsonl(args.cache, cache.values())
                attempts += 1
                result = scrape(request, key)
                del cached["error"]
                cached.update(result)
                write_jsonl(args.cache, cache.values())
                response = result.get("response", {})
                data = response.get("data")
                metadata = data.get("metadata") if isinstance(data, dict) else None
                cost = metadata.get("creditsUsed") if isinstance(metadata, dict) else None
                if type(cost) is int and cost >= 0:
                    reported_credits += cost
                    if cost > 1:
                        raise ValueError("Firecrawl reported more than one credit for a Markdown scrape; stopping")
                else:
                    uncertain += 1
            try:
                cached = cache[url]
                if cached["request_sha256"] != request_hash:
                    raise ValueError("cached request does not match this scrape configuration")
                item = source_item(row, cached)
                if hit := index.collision(item):
                    collisions += 1
                    raise ValueError(f"dedup collision ({hit['reason']})")
            except ValueError as error:
                print(f"FAIL {row['id']}: {error}", file=sys.stderr, flush=True)
                continue
            index.add(item)
            items.append(item)
            print(f"OK {item['id']}: {item['word_count']} words", file=sys.stderr, flush=True)
        if items:
            write_jsonl(args.out, items)

    counts = [item["word_count"] for item in items]
    print(f"Credits spent: {'at most ' if uncertain else ''}{reported_credits + uncertain} "
          f"({attempts} new requests, {len(plan) - misses} cache hits; cap {args.max_credits})")
    print(f"URLs: {len(items)} succeeded, {len(plan) - len(items)} failed; "
          f"clean excerpts: {len(items)}; word range: {f'{min(counts)}–{max(counts)}' if counts else 'n/a'}")
    print("Domains: " + (", ".join(sorted({item["domain"] for item in items})) or "none"))
    print(f"Dedup collisions: {collisions} ({baseline_count} reference rows plus earlier pilot excerpts)")
    return 0 if len(items) == len(plan) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATA / "pilot_manifest.jsonl")
    parser.add_argument("--cache", type=Path, default=DATA / "logs/response_cache.jsonl")
    parser.add_argument("--out", type=Path, default=DATA / "real_sources_pilot.jsonl")
    parser.add_argument("--max-credits", type=int, default=80, help="maximum new credits (default: %(default)s)")
    parser.add_argument("--limit", type=int, help="process only the first N manifest URLs")
    args = parser.parse_args()
    if args.max_credits < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--max-credits must be nonnegative and --limit must be positive")
    try:
        return run(args)
    except (ValueError, OSError) as error:
        print(f"Pilot stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
