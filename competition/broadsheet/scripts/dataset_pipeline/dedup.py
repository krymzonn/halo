"""Exact, masked, and near-duplicate matching; connected source-family sealing."""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit, urlunsplit

from .common import SYSTEM, USER_BODY, canonical_json, prompt_for, sha256, write_json


PARTITIONS = ("sft", "grpo", "dev", "heldout")
INDEX_VERSION = "broadsheet-overlap-v1"
DEFAULT_WEIGHTS = (480, 256, 48, 144)
_DASHES = str.maketrans({char: "-" for char in "‐‑‒–—―−﹣－"})
_NAV = re.compile(
    r"^\s*(?:skip to (?:main )?content|table of contents|on this page|"
    r"(?:previous|next)\s+page|edit (?:on github|this page)|back to top)\s*[:.]*\s*$", re.I
)
_LINK = re.compile(r"!?\[([^\]\n]+)\]\((?:[^()\n]|\([^()\n]*\))*\)")
_TOKEN = re.compile(
    r"\d+(?:[,.]\d+)*(?:e[+-]?\d+)?|\.\d+(?:e[+-]?\d+)?|"
    r"[^\W\d_]+|<=|>=|!=|==|[^\s]", re.UNICODE
)
_NUMBER = re.compile(r"(?:\d+(?:[,.]\d+)*|\.\d+)(?:e[+-]?\d+)?\Z")
_DOI = re.compile(r"10\.\d{4,9}/[^\s?#<>\"']+", re.I)
_ARXIV = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z][a-z.-]*/\d{7})(?:v\d+)?", re.I)


def normalize(text):
    """Remove presentational markup, not math punctuation or numeric signs/units."""
    text = unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold())
    text = text.translate(_DASHES).replace("\u00ad", "").replace("\u200b", "")
    text = re.sub(r"<!--.*?-->|<nav\b[^>]*>.*?</nav\s*>", " ", text, flags=re.S)
    lines = []
    for line in text.splitlines():
        line = _LINK.sub(r"\1", line)
        if (_NAV.fullmatch(line) or re.fullmatch(r"\s*(?:`{3,}|~{3,})[\w+-]*\s*", line)
                or re.fullmatch(r"[\s|:-]+", line) and "|" in line):
            continue
        line = re.sub(r"^\s*(?:#{1,6}\s+|>\s+|[-*+]\s+(?=[^\d.\s]))", "", line)
        line = re.sub(r"</?(?:p|br|div|span|strong|em|ul|ol|li|table|tr|td|th|h[1-6])(?:\s[^>]*)?/?>", " ", line)
        line = re.sub(r"(?<!\w)(\*{1,2}|_{1,2})(?=\S)(.+?)(?<=\S)\1(?!\w)", r"\2", line)
        line = re.sub(r"`+([^`\n]+)`+", r"\1", line)
        lines.append(line)
    return " ".join(_TOKEN.findall("\n".join(lines)))


def mask_numbers(normalized):
    return " ".join("<num>" if _NUMBER.fullmatch(token) else token for token in normalized.split())


def _values(row, *keys):
    for obj in (row, row.get("provenance", {})):
        for key in keys:
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                yield val
            elif isinstance(val, (list, tuple, set)):
                yield from (v for v in val if isinstance(v, str) and v.strip())


def _canon(value):
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def _url(value):
    try:
        parsed = urlsplit(value)
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    # Don't conflate distinct documents whose ID is in the query.
    return urlunsplit(("https", parsed.netloc.lower(), parsed.path.rstrip("/"), parsed.query, ""))


def _external(value, *, explicit_arxiv=False):
    value = unquote(value).strip()
    low = value.casefold()
    doi = _DOI.search(value)
    if doi and (low.startswith(("doi:", "doi ", "https://doi.org/", "http://doi.org/",
                                "https://dx.doi.org/", "http://dx.doi.org/")) or doi.start() == 0):
        return "doi:" + doi[0].rstrip(".,;").casefold()
    parsed = _url(low)
    match = re.match(r"https://(?:www\.|export\.)?arxiv\.org/(?:abs|pdf|html|src|format)/([^?#]+)", parsed or "")
    if match or explicit_arxiv or low.startswith("arxiv:") or _ARXIV.fullmatch(low):
        work = match[1] if match else low.removeprefix("arxiv:").strip()
        if _ARXIV.fullmatch(work.removesuffix(".pdf")):
            return "arxiv:" + re.sub(r"v\d+$", "", work.removesuffix(".pdf"))
    return None


def lineage_keys(row):
    """Typed keys, including aliases to records not present in this shard."""
    keys = {f"source-id:{_canon(row['id'])}"} if row.get("id") else set()
    for value in _values(row, "doi", "arxiv", "arxiv_id"):
        external = _external(value, explicit_arxiv=True)
        if external:
            keys.add(external)
    groups = {
        "family": ("family", "source_family", "canonical_family", "family_id", "input_family_id"),
        "report": ("report_lineage", "report_family"),
        "docs": ("docs_family", "guide_family_id", "docs_product_family"),
        "transcript": ("transcript_series", "transcript_event", "series", "event"),
        "scenario-program": ("scenario_program", "program_family", "synthetic_program", "synthetic_family"),
        "scenario-template": ("template_family", "paraphrase_family", "scenario_family"),
    }
    for kind, fields in groups.items():
        for value in _values(row, *fields):
            canonical = _external(value) or _url(value) or _canon(value)
            keys.add(canonical if canonical.startswith(("doi:", "arxiv:")) else f"{kind}:{canonical}")
    guide = sorted({_canon(v) for v in _values(row, "guide_family", "major_guide_family")})
    for value in _values(row, "docs_repo", "repo"):
        base = (_url(value) or _canon(value)).removesuffix(".git").removeprefix("https://")
        base = re.sub(r"^git@([^:]+):", r"\1/", base)
        if re.fullmatch(r"[^/.]+/[^/]+", base):
            base = "github.com/" + base
        if base.startswith("github.com/"):
            base = base.casefold()
        keys.add(f"docs-base:{base}/{'/'.join(guide)}")
    for value in _values(row, "product", "docs_product"):
        keys.add(f"docs-product:{_canon(value)}/{'/'.join(guide)}")
    for value in _values(row, "url", "source_url", "source_id", "canonical_id", "parent",
                         "parent_id", "parent_ids", "parents", "source_parents", "aliases", "mirror_of"):
        external, url = _external(value), _url(value)
        if external:
            keys.add(external)
        if url:
            keys.add("url:" + url)
        elif not external:
            keys.add("source-id:" + _canon(value))
    for obj in (row, row.get("provenance", {})):
        for field in ("parents", "source_parents", "aliases"):
            values = obj.get(field, [])
            if isinstance(values, dict):
                values = [values]
            if isinstance(values, list):
                for value in values:
                    if isinstance(value, dict):
                        keys.update(lineage_keys(value))
    return sorted(keys)


def is_fresh_lineage(row):
    return any(key.partition(":")[2].startswith("judge-fresh/")
               for key in lineage_keys(row) if key.startswith(("scenario-", "family:")))


def _shingles(tokens):
    return frozenset(zip(*(tokens[i:] for i in range(5))))


@dataclass(frozen=True)
class Form:
    tokens: tuple
    digest: str
    shingles: frozenset
    windows: tuple

    @classmethod
    def build(cls, text):
        tokens = tuple(text.split())
        windows = tuple((start, _shingles(tokens[start:start + 128]))
                        for start in range(0, len(tokens) - 127, 64)) if len(tokens) > 128 else ()
        return cls(tokens, sha256(text), _shingles(tokens), windows)


@dataclass(frozen=True)
class Profile:
    label: str
    raw_sha256: str
    normal: Form
    masked: Form

    @classmethod
    def build(cls, label, text):
        clean = normalize(text)
        return cls.from_clean(label, sha256(text), clean) if clean else None

    @classmethod
    def from_clean(cls, label, raw_sha256, clean):
        return cls(label, raw_sha256, Form.build(clean), Form.build(mask_numbers(clean)))

    def forms(self):
        return (("text", self.normal), ("masked", self.masked))

    def as_dict(self):
        return {"label": self.label, "raw_sha256": self.raw_sha256,
                "sha256": self.normal.digest, "masked_sha256": self.masked.digest,
                "normalized": " ".join(self.normal.tokens)}


def _short_possible(a, b):
    return min(a, b) < 64 and 100 * abs(a - b) <= 15 * max(a, b)


def _edit_distance(a, b, limit):
    # Banded Levenshtein; no fuzzy substitution costs.
    inf = limit + 1
    prev = {j: j for j in range(min(len(b), limit) + 1)}
    for i, x in enumerate(a, 1):
        curr = {}
        for j in range(max(0, i - limit), min(len(b), i + limit) + 1):
            curr[j] = min(prev.get(j, inf) + 1, curr.get(j - 1, inf) + 1,
                          prev.get(j - 1, inf) + (x != b[j - 1]) if j else i)
        if not curr or min(curr.values()) > limit:
            return inf
        prev = curr
    return prev.get(len(b), inf)


def _similar(a, b):
    for (variant, x), (_, y) in zip(a.forms(), b.forms()):
        if x.digest == y.digest:
            return {"reason": "exact" if variant == "text" else "number_masked_exact", "variant": variant}
    for (variant, x), (_, y) in zip(a.forms(), b.forms()):
        if _short_possible(len(x.tokens), len(y.tokens)):
            max_len = max(len(x.tokens), len(y.tokens))
            distance = _edit_distance(x.tokens, y.tokens, 15 * max_len // 100)
            if 100 * distance <= 15 * max_len:
                return {"reason": "short_edit", "variant": variant, "distance": distance, "tokens": max_len}
        if len(x.shingles & y.shingles) < 32:
            continue
        for lpos, left in ((None, x.shingles), *x.windows):
            for rpos, right in ((None, y.shingles), *y.windows):
                shared = len(left & right)
                if shared < 32:
                    continue
                union, smaller = len(left) + len(right) - shared, min(len(left), len(right))
                jaccard, containment = 100 * shared >= 70 * union, 100 * shared >= 80 * smaller
                if jaccard or containment:
                    return {"reason": "shingle_jaccard" if jaccard else "shingle_containment",
                            "variant": variant, "shared": shared, "union": union, "smaller": smaller,
                            "window": lpos, "matched_window": rpos}
    return None


def _kos_text(text):
    text = re.sub(r"(?m)^\s*# kospec-sheet v[\d.]+.*$|^\s*=\s*extends kospecore.*$|"
                  r"^\s*\*\s*double-space suffixes;.*$", "", text)
    text = re.sub(r"(?m)^\s*\*\s*(?:mode|preset|brand|geometry|policy|shrink|cut_order|restore):.*$", "", text)
    return re.sub(r"\s{2,}(?:rel|prio|style|tag):\S+|!\[\[#\^[^\]]+\]\]", "", text)


def _typ_text(text):
    # Lexical projection for pre-render drafts, not a Typst evaluator. Supply
    # visible_typst/visible_units from the trusted renderer for the final audit.
    text = re.sub(r"(?m)^\s*//[^\n]*$|/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"\bimage\(\"[^\"\n]+\"(?:\s*,\s*width:\s*\d+%)?\)", " ", text)
    text = re.sub(r"#(?:masthead|twocol|threecol|ltable|sec|runin|ex|supp|note|tint|fig|pagebreak)"
                  r"(?=\(|\[)\(?", " ", text)
    text = re.sub(r"\b(?:size:\s*[\d.]+pt|columns:\s*\d+|zebra:\s*(?:false|true)|"
                  r"split:\s*\([\d.% ,]+\)|tag:\s*\"[^\"\n]*\"|doc-title\b)\s*,?", " ", text)
    text = re.sub(r"\]\s*\)+(?=\s|,|\]|$)", "]", text)
    text = re.sub(r"\]\s*,\s*(?=\[)|\bcaption:\s*(?=\[)|(?m:^ *\) *$)", " ", text)
    return text.translate(str.maketrans("[]", "  "))


def _message_text(value):
    if isinstance(value, str) and value.strip():
        yield value
    elif isinstance(value, list):
        for part in value:
            yield from _message_text(part)
    elif isinstance(value, dict):
        if "content" in value:
            yield from _message_text(value["content"])
        elif isinstance(value.get("text"), str):
            yield from _message_text(value["text"])
        if value.get("tool_calls"):
            yield canonical_json(value["tool_calls"])


def _artifact_text(label, text):
    if text.strip() == SYSTEM:
        return
    suffix = "\n\n" + USER_BODY
    if text.startswith("Mode: ") and text.endswith(suffix):
        original = text[:-len(suffix)].partition("\nSource: ")[2]
        try:
            source = json.loads(original)
        except ValueError:
            source = None
        if isinstance(source, str):
            yield "source", source
            return
    completion = re.fullmatch(r"\s*````kos\n(.*?)\n````\n\s*```typst\n(.*?)\n```\s*", text, re.S)
    if completion:
        yield "kos", _kos_text(completion[1])
        yield "typst", _typ_text(completion[2])
    else:
        yield label, {"kos": _kos_text, "typst": _typ_text}.get(label, lambda x: x)(text)


def _texts(row):
    for label in ("raw_source", "full_source", "source", "excerpt", "kos", "typst", "visible_typst",
                  "visible_units", "claim_signatures", "inputs", "outputs", "output",
                  "completion", "candidate_completion", "completions", "messages", "chosen", "rejected", "prompt"):
        if label == "prompt" and row.get(label) and row.get("source") and not row.get("general"):
            if row[label] == prompt_for(row.get("mode", "handbook"), row["source"]):
                continue
        if label == "claim_signatures" and isinstance(row.get(label), list):
            for signature in row[label]:
                if isinstance(signature, dict):
                    yield label, canonical_json(signature)
        for text in _message_text(row.get(label)):
            if label in ("raw_source", "full_source", "source", "excerpt"):
                yield label, text
            else:
                yield from _artifact_text(label, text)
    if row.get("tools"):
        yield "tools", canonical_json(row["tools"])


@dataclass
class Entry:
    id: str
    partition: str | None
    family: str | None
    lineage: tuple
    profiles: tuple

    @classmethod
    def build(cls, row):
        if not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError("index row requires an id")
        profiles, seen = [], set()
        for label, text in _texts(row):
            if (label, text) in seen:
                continue
            seen.add((label, text))
            profile = Profile.build(label, text)
            if profile:
                profiles.append(profile)
        if not profiles:
            raise ValueError(f"no indexable text for item {row['id']}")
        return cls(row["id"], row.get("partition"), row.get("family_id"), tuple(lineage_keys(row)), tuple(profiles))

    def as_dict(self):
        return {"id": self.id, "partition": self.partition, "family_id": self.family,
                "lineage": list(self.lineage), "profiles": [profile.as_dict() for profile in self.profiles]}


class FrozenIndex:
    """In-memory searchable index; deterministic, portable JSON snapshots.

    Posting lists only prune mathematically impossible pairs. Every candidate
    passes the exact comparisons, including complete pairwise window checks.
    """

    def __init__(self):
        self.entries = []
        self._lineage = defaultdict(set)
        self._digest = defaultdict(set)
        self._shingle = defaultdict(set)
        self._length = defaultdict(set)

    @classmethod
    def empty(cls):
        return cls()

    def _append(self, entry):
        pos = len(self.entries)
        self.entries.append(entry)
        for key in entry.lineage:
            self._lineage[key].add(pos)
        for profile in entry.profiles:
            for variant, form in profile.forms():
                self._digest[variant, form.digest].add(pos)
                for shingle in form.shingles:
                    self._shingle[variant, shingle].add(pos)
                if len(form.tokens) <= 74:
                    self._length[len(form.tokens)].add(pos)

    def add(self, row):
        self._append(Entry.build(row))

    def _candidates(self, entry):
        candidates = set()
        for key in entry.lineage:
            candidates.update(self._lineage.get(key, ()))
        for profile in entry.profiles:
            for variant, form in profile.forms():
                candidates.update(self._digest.get((variant, form.digest), ()))
                if len(form.shingles) >= 32:
                    overlaps = Counter(pos for shingle in form.shingles
                                       for pos in self._shingle.get((variant, shingle), ()))
                    # Counts may combine several profiles on the indexed side:
                    # a safe overestimate, never an acceptance decision.
                    candidates.update(pos for pos, shared in overlaps.items() if shared >= 32)
                if len(form.tokens) <= 74:
                    for size in range(1, 75):
                        if _short_possible(size, len(form.tokens)):
                            candidates.update(self._length.get(size, ()))
        return sorted(candidates)

    def _matches(self, entry, *, cross_only=False):
        for pos in self._candidates(entry):
            prior = self.entries[pos]
            if cross_only and entry.partition == prior.partition:
                continue
            context = {"matched_id": prior.id, "matched_partition": prior.partition, "matched_family": prior.family}
            shared = sorted(set(prior.lineage).intersection(entry.lineage))
            if shared:
                yield pos, {**context, "reason": "lineage", "keys": shared}
                continue
            hit = next(({**details, "label": a.label, "matched_label": b.label}
                        for a in entry.profiles for b in prior.profiles if (details := _similar(a, b))), None)
            if hit:
                yield pos, {**context, **hit}

    def collision(self, row, *, cross_only=False):
        return next((hit for _, hit in self._matches(Entry.build(row), cross_only=cross_only)), None)

    def save(self, path):
        payload = {"version": INDEX_VERSION, "entries": [entry.as_dict() for entry in self.entries]}
        write_json(path, {**payload, "sha256": sha256(canonical_json(payload))})

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("version") != INDEX_VERSION:
            raise ValueError("unsupported frozen index version")
        digest = payload.pop("sha256", None)
        if not isinstance(payload.get("entries"), list) or digest != sha256(canonical_json(payload)):
            raise ValueError("frozen index checksum mismatch")
        index = cls()
        for raw in payload["entries"]:
            try:
                profiles = tuple(Profile.from_clean(p["label"], p["raw_sha256"], p["normalized"])
                                 for p in raw["profiles"])
                entry = Entry(raw["id"], raw["partition"], raw["family_id"], tuple(raw["lineage"]), profiles)
                if not profiles or entry.as_dict() != raw:
                    raise ValueError("invalid entry")
                index._append(entry)
            except (TypeError, KeyError, ValueError, AttributeError):
                raise ValueError("invalid frozen index entry") from None
        return index


def split_families(rows, seed, weights=DEFAULT_WEIGHTS):
    """Return assigned rows, a full sealed index, and a reproducible merge audit."""
    if len(weights) != 4 or any(type(w) is not int or w < 0 for w in weights) or not sum(weights):
        raise ValueError("split weights need four nonnegative integers with positive sum")
    # Canonical order also makes merge edges, reports and sealed bytes replayable.
    unique, duplicates = {}, Counter()
    for row in rows:
        previous = unique.setdefault(row["id"], row)
        if previous is not row and previous != row:
            raise ValueError("conflicting item id; use unique ids with shared lineage for distinct cuts")
        duplicates[row["id"]] += 1
    ordered = [unique[item_id] for item_id in sorted(unique)]
    parent = list(range(len(ordered)))

    def root(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges = []
    building = FrozenIndex.empty()
    for i, row in enumerate(ordered):
        entry = Entry.build(row)
        for j, hit in building._matches(entry):
            if root(i) != root(j):
                parent[root(i)] = root(j)
                edges.append({"id": row["id"], **hit})
        building._append(entry)
    components = defaultdict(list)
    for i in range(len(ordered)):
        components[root(i)].append(i)

    def bucket(row):
        return row.get("kind", row.get("provenance", {}).get("kind", "real")), row.get("domain", "unknown")

    groups = []
    for members in components.values():
        candidates = Counter(bucket(ordered[pos]) for pos in members)
        stratum = min(candidates, key=lambda s: (-candidates[s], s))
        keys = sorted({k for pos in members for k in building.entries[pos].lineage})
        # Use canonical lineage rather than volatile cut ids when there is a
        # typed identifier; member ids are the fallback for unlabelled sources.
        canonical = [k for k in keys if not k.startswith("source-id:")] or keys
        family = sha256(canonical_json(canonical))
        locked = {ordered[pos]["_locked_partition"] for pos in members if "_locked_partition" in ordered[pos]}
        if len(locked) > 1:
            raise ValueError(f"family {family} connects incompatible locked partitions")
        if locked and any(ordered[pos].get("general") for pos in members) and not all(
                ordered[pos].get("general") for pos in members):
            raise ValueError(f"retention family {family} overlaps broadsheet data")
        groups.append((sha256(canonical_json([str(seed), family])), family, stratum, members,
                       next(iter(locked), None)))

    totals, local = Counter(), defaultdict(Counter)
    assignments, group_audit = {}, []
    options = [(p, w) for p, w in zip(PARTITIONS, weights) if w]
    denominator = sum(weights)
    # Locks counted first; interleave strata in stable hash order. Blend
    # local and global deficits so many sparse strata cannot all prefer SFT.
    # Whole components never move after sealing.
    for _, family, stratum, members, locked in sorted(groups, key=lambda g: (g[4] is None, g[0])):
        size = len(members)
        if locked:
            partition = locked
        else:
            counts = local[stratum]
            upcoming = sum(counts.values()) + size
            global_upcoming = sum(totals.values()) + size
            def rank(option):
                name, weight = option
                local_deficit = weight * upcoming - counts[name] * denominator
                global_deficit = weight * global_upcoming - totals[name] * denominator
                return local_deficit + global_deficit, local_deficit, sha256(canonical_json([str(seed), family, name]))

            partition = max(options, key=rank)[0]
        if partition in PARTITIONS and not all(ordered[pos].get("general") for pos in members):
            totals[partition] += size
            local[stratum][partition] += size
        for pos in members:
            assignments[pos] = (partition, family)
        group_audit.append({"family_id": family, "partition": partition, "stratum": list(stratum),
                            "members": [ordered[pos]["id"] for pos in members], "locked": bool(locked)})

    index, assigned = FrozenIndex.empty(), []
    for pos, row in enumerate(ordered):
        partition, family = assignments[pos]
        result = {k: v for k, v in row.items() if k != "_locked_partition"}
        if "family_id" in result:
            result["input_family_id"] = result["family_id"]
        assigned.append({**result, "partition": partition, "family_id": family})
        entry = building.entries[pos]
        index._append(Entry(entry.id, partition, family, entry.lineage, entry.profiles))
    return assigned, index, {"seed": str(seed), "weights": dict(zip(PARTITIONS, weights)),
                              "families": sorted(group_audit, key=lambda g: g["family_id"]),
                              "merge_edges": edges, "cross_split_matches": 0,
                              "duplicate_rows": {k: v - 1 for k, v in sorted(duplicates.items()) if v > 1}}
