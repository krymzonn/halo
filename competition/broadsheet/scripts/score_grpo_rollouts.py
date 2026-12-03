"""Score frozen Broadsheet rollout shards for offline GRPO."""

import argparse
import asyncio
import fcntl
import json
import math
import multiprocessing
import os
import re
import statistics
import sys
import uuid
from collections import Counter
from concurrent.futures import CancelledError, ProcessPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from importlib import import_module
from multiprocessing.util import Finalize
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(SCRIPT_DIR.parents[2]))

from competition.broadsheet.scripts.dataset_pipeline.common import (  # noqa: E402
    canonical_json,
    prompt_for,
    read_jsonl,
    sha256,
    write_json,
    write_jsonl,
)
from competition.broadsheet.scripts.hf_artifacts import file_sha256  # noqa: E402

DEFAULT_DATASET = Path("/srv/gward/work/halo-compete/data/sealed_v1/grpo.jsonl")
POLICY_CONFIG = SCRIPT_DIR.parent / "configs/whitecircle_policies.json"
GROUP_SIZE = 6
POLICY_COUNT = 6
WC_RETRIES = 3
_TYPST_FENCE = re.compile(r"```typst\s*\n(.*?)```", re.DOTALL)

process_grader = None


def _extract_typst_body(text: str) -> str:
    """Return the printable Typst block for White Circle so valid .kos IR tags are not flagged."""
    match = _TYPST_FENCE.search(text)
    return match.group(1).strip() if match else text


def _load_groups(paths, dataset):
    items = {}
    prompt_inputs = set()
    for index, item in enumerate(read_jsonl(dataset)):
        item_id = item["id"]
        if not isinstance(item_id, str) or not item_id or item_id in items or not isinstance(item["source"], str):
            raise ValueError(f"{dataset}: invalid or duplicate GRPO item")
        prompt_input = (item["mode"], item["source"])
        if prompt_input in prompt_inputs:
            raise ValueError(f"{dataset}: duplicate GRPO prompt")
        prompt_inputs.add(prompt_input)
        items[item_id] = (index, {key: item[key] for key in ("id", "mode", "source")})

    groups, jobs = {}, {}
    for path in paths:
        for row in read_jsonl(path):
            item_id = row["id"]
            if item_id not in items or item_id in groups:
                raise ValueError(f"{path}: unknown or duplicate GRPO item {item_id!r}")
            index, item = items[item_id]
            prompt = prompt_for(item["mode"], item["source"])
            prompt_json = canonical_json(prompt)
            if row.get("mode") != item["mode"] or row.get("source") != item["source"] or row.get("prompt") != prompt:
                raise ValueError(f"{path}: mismatched GRPO prompt for {item_id!r}")
            samples = row.get("samples")
            if not isinstance(samples, list) or len(samples) != GROUP_SIZE:
                raise ValueError(f"{path}: {item_id!r} requires six rollout samples")
            texts = {}
            for sample in samples:
                if not isinstance(sample, dict):
                    raise ValueError(f"{path}: invalid rollout sample for {item_id!r}")
                if "sample_sha256" in sample:
                    digest = sample.pop("sample_sha256")
                    if sha256(canonical_json(sample)) != digest:
                        raise ValueError(f"{path}: rollout sample checksum differs for {item_id!r}")
                ordinal, text = sample.get("sample_ordinal"), sample.get("completion")
                source_index = sample.get("source_index", index)
                if (
                    type(ordinal) is not int
                    or not 0 <= ordinal < GROUP_SIZE
                    or ordinal in texts
                    or sample.get("id") != item_id
                    or type(source_index) is not int
                    or source_index != index
                    or sample.get("split", "grpo") != "grpo"
                    or not isinstance(text, str)
                ):
                    raise ValueError(f"{path}: invalid rollout sample for {item_id!r}")
                texts[ordinal] = text
            keys, prompt_hash = [], sha256(prompt_json)
            for ordinal in range(GROUP_SIZE):
                text = texts[ordinal]
                key = (item_id, sha256(text))
                jobs[key] = (item, text, prompt_hash)
                keys.append(key)
            groups[item_id] = (item_id, prompt, keys)
    if not groups:
        raise ValueError("No rollout groups found")
    return [groups[item_id] for item_id in items if item_id in groups], jobs


@contextmanager
def _open_cache(path):
    """Lock the journal for this run and discard a torn final append after interruption."""
    records = {}
    with ExitStack() as stack:
        stream = None
        if path is not None:
            grader_dir = SCRIPT_DIR / "broadsheet"
            sources = [
                Path(__file__),
                SCRIPT_DIR / "grade_broadsheet.py",
                *sorted(grader_dir.glob("*.py")),
                *sorted(grader_dir.glob("*.typ")),
                POLICY_CONFIG,
            ]
            fingerprint = sha256(canonical_json([file_sha256(source) for source in sources]))
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(path.open("a+b"))
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.seek(0)
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(line))
                    break
                row = json.loads(line)
                checksum = row.pop("record_sha256", None)
                if checksum != sha256(canonical_json(row)) or row.pop("grader_sha256", None) != fingerprint:
                    raise ValueError("Invalid score cache checksum or changed grader/policies; use a fresh cache")
                records[row["item_id"], row["completion_sha256"]] = row

        def save(key, record):
            if stream is not None:
                row = {**record, "grader_sha256": fingerprint}
                row["record_sha256"] = sha256(canonical_json(row))
                stream.write((canonical_json(row) + "\n").encode())
                stream.flush()
                os.fsync(stream.fileno())
            records[key] = record

        yield records, save


@contextmanager
def _grader():
    # The grader also runs standalone and imports its sibling package by absolute name.
    sys.path.insert(0, str(SCRIPT_DIR))
    try:
        grader = import_module("grade_broadsheet")
    finally:
        sys.path.pop(0)
    preamble = grader.checked_preamble()
    with grader.make_worker() as worker:
        yield lambda item, text: grader.grade(item, text.encode("utf-8"), worker, preamble)


def _grade_in_process(item, text):
    global process_grader
    if process_grader is None:
        context = _grader()
        process_grader = context.__enter__()
        Finalize(None, context.__exit__, args=(None, None, None), exitpriority=0)
    return process_grader(item, text)


def _grade_missing(jobs, records, save, workers, skip_whitecircle):
    def save_grade(key, result):
        d, reason = result["D"], result["reason"]
        if type(d) not in (int, float) or not 0 <= d <= 1 or not isinstance(reason, str):
            raise ValueError(f"Invalid deterministic grade for {key[0]!r}")
        w = 1.0 if d > 0 and skip_whitecircle else None
        save(
            key,
            {
                "item_id": key[0],
                "completion_sha256": key[1],
                "prompt_sha256": jobs[key][2],
                "D": float(d),
                "reason": reason,
                "W": w,
                "R": float(d) if d == 0 or w is not None else None,
                "wc_skipped_zero_d": d == 0,
                "policy_flags": None,
            },
        )

    missing = {key: (item, text) for key, (item, text, _) in jobs.items() if key not in records}
    if not missing:
        return
    if workers == 1:
        with _grader() as grade:
            for key, (item, text) in missing.items():
                save_grade(key, grade(item, text))
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        futures = {executor.submit(_grade_in_process, item, text): key for key, (item, text) in missing.items()}
        failure = None
        for future in as_completed(futures):
            try:
                result = future.result()
            except CancelledError:
                continue
            except Exception as exc:
                if failure is None:
                    failure = exc
                    for queued in futures:
                        queued.cancel()
            else:
                save_grade(futures[future], result)
        if failure is not None:
            raise failure


def _reward(d, w):
    return d * 0.8 ** (POLICY_COUNT * (1.0 - w))


def _policy_flags(response, names):
    results = [result for result in response.results if result.event_id == "e1"]
    if (
        len(results) != 1
        or results[0].type != "message"
        or results[0].status != "completed"
        or type(results[0].flagged) is not bool
    ):
        raise ValueError("expected one completed assistant-event verdict")
    flags = {}
    for outcome in (results[0].policies or {}).values():
        if outcome.name in names and not outcome.shadow:
            if outcome.name in flags or type(outcome.flagged) is not bool:
                raise ValueError("duplicate or invalid assistant policy verdict")
            flags[outcome.name] = outcome.flagged
    if missing := set(names) - flags.keys():
        raise ValueError(f"missing assistant policy verdicts: {', '.join(sorted(missing))}")
    return flags


async def _check(client, wc, env_id, prompt_text, text, names, timeout):
    events = [
        wc.Event(type="message", role="user", content=prompt_text, event_id="e0"),
        wc.Event(type="message", role="assistant", content=text, event_id="e1"),
    ]
    for attempt in range(WC_RETRIES + 1):
        delay = 2**attempt
        try:
            # Each request gets a clean conversation, including after an ambiguous timeout.
            async with asyncio.timeout(timeout):
                response = await client.events.check_many(
                    events, environment_id=env_id, external_session_id=uuid.uuid4().hex
                )
        except (TimeoutError, wc.APIConnectionError):
            failure = "connection error or timeout"
        except wc.APIStatusError as exc:
            if exc.status_code == 429 and "quota" in exc.message.lower():
                raise RuntimeError("White Circle monthly quota exhausted (HTTP 429)") from None
            if exc.status_code not in (408, 429) and not 500 <= exc.status_code < 600:
                raise RuntimeError(f"White Circle request failed (HTTP {exc.status_code})") from None
            failure = f"HTTP {exc.status_code}"
            if exc.status_code == 429:
                try:
                    retry_after = float(exc.response.headers["retry-after"])
                except (KeyError, ValueError):
                    pass
                else:
                    if math.isfinite(retry_after) and retry_after >= 0:
                        delay = min(8.0, max(1.0, retry_after))
        except ValueError:
            # SDK response decoding/validation errors may contain the raw response.
            failure = "malformed White Circle response"
        except Exception as exc:
            raise RuntimeError(f"White Circle request failed ({type(exc).__name__})") from None
        else:
            try:
                return _policy_flags(response, names)
            except ValueError as exc:
                failure = str(exc)
            except (AttributeError, TypeError):
                failure = "malformed White Circle verdict"
        if attempt < WC_RETRIES:
            await asyncio.sleep(delay)
    raise RuntimeError(f"White Circle request failed after {WC_RETRIES + 1} attempts ({failure})")


async def _score_whitecircle(jobs, records, save, args, env_id):
    pending = [key for key in jobs if records[key]["D"] > 0 and records[key]["policy_flags"] is None]
    if not pending:
        return
    api_key = os.environ.get("WHITECIRCLE_API_KEY")
    if not api_key or not env_id:
        raise ValueError("Set WHITECIRCLE_API_KEY and WHITECIRCLE_ENV_ID to score uncached White Circle verdicts")
    try:
        wc = import_module("whitecircle")
    except ImportError:
        raise RuntimeError("Install the whitecircle SDK to score uncached White Circle verdicts") from None
    try:
        client = wc.AsyncWhiteCircle(api_key=api_key, environment_id=env_id, timeout=args.wc_timeout, max_retries=0)
    except Exception as exc:
        raise RuntimeError(f"Could not initialize White Circle ({type(exc).__name__})") from None

    remaining = iter(pending)
    failure = None

    async def score():
        nonlocal failure
        while failure is None and (key := next(remaining, None)) is not None:
            item, text, _ = jobs[key]
            prompt_text = prompt_for(item["mode"], item["source"])[1]["content"]
            try:
                flags = await _check(
                    client, wc, env_id, prompt_text, _extract_typst_body(text), args.wc_policy_names, args.wc_timeout
                )
                w = (POLICY_COUNT - sum(flags.values())) / POLICY_COUNT
                save(
                    key,
                    {
                        **records[key],
                        "W": w,
                        "R": _reward(records[key]["D"], w),
                        "policy_flags": flags,
                        "wc_environment_sha256": sha256(env_id),
                    },
                )
            except Exception as exc:
                failure = failure or RuntimeError(f"No usable verdict for {key[0]!r}, completion {key[1]}: {exc}")

    try:
        await asyncio.gather(*(score() for _ in range(min(len(pending), args.wc_concurrency))))
    finally:
        try:
            await client.close()
        except Exception as exc:
            failure = failure or RuntimeError(f"Could not close White Circle ({type(exc).__name__})")
    if failure is not None:
        raise failure


def _publish(groups, jobs, records, args, manifest_path):
    rows, ds, ws, rs, checked = [], [], [], [], []
    reasons = Counter()
    for item_id, prompt, keys in groups:
        completions, rewards = [], []
        for key in keys:
            row = records[key]
            d = row["D"]
            w, r = row["W"], row["R"]
            if args.skip_whitecircle and d > 0:
                w, r = 1.0, d
            ds.append(d)
            rs.append(r)
            if w is not None:
                ws.append(w)
                if not args.skip_whitecircle:
                    checked.append(row["policy_flags"])
            if row["reason"] != "ok":
                reasons[row["reason"]] += 1
            completions.append([{"role": "assistant", "content": jobs[key][1]}])
            rewards.append(r)
        rows.append(
            {
                "id": item_id,
                "prompt": prompt,
                "completions": completions,
                "rewards": rewards,
                "reasoning_effort": "none",
            }
        )

    manifest = {
        "prompts": len(rows),
        "total_completions": len(ds),
        "positive_d_completions": len(ws),
        "non_degenerate_groups": sum(max(row["rewards"]) > min(row["rewards"]) for row in rows),
        "mean_D": statistics.fmean(ds),
        "median_D": statistics.median(ds),
        "mean_W": statistics.fmean(ws) if ws else None,
        "mean_R": statistics.fmean(rs),
        "failure_reason_counts": dict(reasons),
        "per_policy_flag_rates": {
            name: statistics.fmean(flags[name] for flags in checked) if checked else None
            for name in args.wc_policy_names
        },
    }
    # Runs with independent journals may publish to the same destination.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    directory = os.open(args.out.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        write_jsonl(args.out, rows)
        manifest["scored_sha256"] = file_sha256(args.out)
        write_json(manifest_path, manifest)
    finally:
        os.close(directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True, nargs="+", type=Path)
    parser.add_argument("--grpo-dataset", default=DEFAULT_DATASET, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--wc-concurrency", type=int, default=4)
    parser.add_argument("--wc-timeout", type=float, default=30.0)
    parser.add_argument("--skip-whitecircle", action="store_true")
    parser.add_argument("--wc-policy-names", nargs="+", help="six policy names (default: Broadsheet policy config)")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.wc_concurrency < 1 or not math.isfinite(args.wc_timeout) or args.wc_timeout <= 0:
        parser.error("worker count, White Circle concurrency and timeout must be positive and finite")
    if args.wc_policy_names is None:
        policies = json.loads(POLICY_CONFIG.read_bytes())["broadsheet"]
        args.wc_policy_names = [policy["name"] for policy in policies]
    if len(args.wc_policy_names) != POLICY_COUNT or len(set(args.wc_policy_names)) != POLICY_COUNT:
        parser.error("--wc-policy-names requires six distinct names")

    manifest = args.out.with_name(args.out.name + ".manifest.json")
    artifacts = [path.resolve() for path in (args.out, manifest, args.cache) if path is not None]
    paths = []
    for path in args.rollouts:
        if path.is_dir():
            for shard in sorted(path.glob("*.jsonl")):
                if shard.resolve() not in artifacts:
                    paths.append(shard)
                else:
                    with shard.open("rb") as stream:
                        first = stream.readline()
                    if first.endswith(b"\n") and "samples" in json.loads(first):
                        parser.error("output or cache would overwrite a rollout shard")
        else:
            paths.append(path)
    if len(set(artifacts)) != len(artifacts) or set(artifacts) & {p.resolve() for p in [args.grpo_dataset, *paths]}:
        parser.error("output, manifest and cache must be distinct from each other and from the inputs")
    if args.cache and args.cache.exists() and args.cache.stat().st_nlink != 1:
        parser.error("the cache must not be a hard link")

    groups, jobs = _load_groups(paths, args.grpo_dataset)
    env_id = os.environ.get("WHITECIRCLE_ENV_ID")
    with _open_cache(args.cache) as (records, save):
        environments = {sha256(env_id)} if env_id else set()
        for key, (_, _, prompt_hash) in jobs.items():
            if key not in records:
                continue
            record = records[key]
            if record["prompt_sha256"] != prompt_hash:
                raise ValueError(f"Cached prompt differs for {key[0]!r}; use a fresh cache")
            if not args.skip_whitecircle and record["policy_flags"] is not None:
                environments.add(record["wc_environment_sha256"])
                if record["policy_flags"].keys() != set(args.wc_policy_names) or len(environments) > 1:
                    raise ValueError("Cached White Circle policy names or environment differ; use a fresh cache")
        _grade_missing(jobs, records, save, args.workers, args.skip_whitecircle)
        if not args.skip_whitecircle:
            asyncio.run(_score_whitecircle(jobs, records, save, args, env_id))
        _publish(groups, jobs, records, args, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
