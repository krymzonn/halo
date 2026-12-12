"""Replay OpenCode author turns and WC406 outline ratings from local event streams."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from competition.broadsheet.generation import assessment, sol
from competition.broadsheet.scripts import eval_cohort3_suite as suite
from competition.broadsheet.scripts import stage_cohort3_train as stage
from competition.broadsheet.scripts.eval_general_retention import unique_object
from competition.broadsheet.scripts.score_cohort3_sheets import pinned_renderer
from competition.broadsheet.scripts.stage_tersheet_pilot import file_sha, indexed, require, source_messages, text_sha
from competition.broadsheet.scripts.tersheet.lint import split_response

ASTRA = "openai/gpt-6.2-astra#high"
RATER = Path(__file__).with_name("rater.txt")
GUIDANCE = (
    "Aim to occupy roughly 75–90% of the printable two-column area "
    "on a fact-rich source. Text, tables and figures all count. Choose the clearest "
    "form for the relationship: keep a useful figure and its caption rather than "
    "repeating it in prose. If one column is sparse, add missing evidence or "
    "rebalance the columns. Do not enlarge graphics, add decorative marks or "
    "repeat claims to hit the target. Prefer whitespace to unsupported detail."
)
NUDGES = (
    "Consider a genuine source-grounded curve, regime, bar, flow or timeline if it improves density and clarity.",
    "Consider all five plot kinds. Prefer curve (numeric trend along an axis), regime (behavior across "
    "ranges or thresholds), or flow (causal, process, or dependency diagram) when the source's core "
    "relationship is numeric, threshold-based, or mechanistic, respectively. Bar (category comparison) "
    "and timeline (dated sequence) are also options. Use a plot only if it clarifies the source and "
    "improves density; never invent values.",
    "When the source has a numeric series, thresholds, or comparable quantities, favor a source-grounded "
    "curve (numeric trend along an axis), regime (behavior across ranges or thresholds), or bar "
    "(quantitative comparisons), respectively. Use flow only when a genuine multi-step process or "
    "dependency is clearer than a curve, regime, bar, or timeline (dated sequence). "
    "Use a plot only if it clarifies the source; never invent values.",
)


def feedback(grade, batch):
    failures = "; ".join(grade["strict_failures"]) or "none"
    fill = grade["fill"]
    measured = (
        f"{fill['combined_pct']:.1f}% (left {fill['left_pct']:.1f}%, right {fill['right_pct']:.1f}%)"
        if fill
        else "unavailable" + (f" ({grade['fill_error']})" if grade["fill_error"] else "")
    )
    left, right, imbalance = (grade[k] for k in ("left_body_mm", "right_body_mm", "body_imbalance"))
    balance = (
        f"{left} mm left / {right} mm right; imbalance {imbalance:.4f}" if imbalance is not None else "unavailable"
    )
    plot = grade["plot_kind"] or ("declared but invalid" if grade["plot_declared"] else "none")
    return (
        "Revise the previous sheet using the original Wikipedia source. Return both complete blocks.\n"
        f"Strict-check failures/findings: {failures}.\n"
        f"Page-1 fill: {measured}; target 75–90%. Body balance: {balance}; target imbalance ≤0.20.\n"
        f"Declarative plot: {plot}. {NUDGES[batch - 1]} {GUIDANCE}\n"
        "Keep every value strictly source-grounded, preserve rich telegraphic kospec bullets ! = [ ] ?, "
        "and keep title and subtitle to one printed line each."
    )


def stop_early(grade, batch):
    plot = grade["plot_declared"] if batch == 1 else grade["plot_kind"]
    return bool(
        grade["strict_pass"]
        and grade["fill"]
        and 70 <= grade["fill"]["combined_pct"] <= 94
        and grade["body_imbalance"] is not None
        and grade["body_imbalance"] <= 0.25
        and (grade["attempt"] >= 2 or plot)
    )


def best_attempt(grades, kinds):
    """Select in source order; kinds counts the earlier winners in this batch."""

    def rank(grade):
        imbalance = grade["body_imbalance"]
        fill = (grade["fill"] or {}).get("combined_pct")
        kind = grade["plot_kind"]
        return (
            grade["strict_pass"],
            fill is not None and 70 <= fill <= 92,
            -(imbalance if imbalance is not None else float("inf")),
            bool(kind),
            -kinds[kind],
            -abs(82.5 - fill) if fill is not None else -float("inf"),
            -grade["attempt"],
        )

    return max((g for g in grades if g["valid_render"]), key=rank, default=None)


def _pilot_reference(event):
    # Only classify saved events. No reference path in an event is opened.
    if event["type"] != "tool_use":
        return False
    tool = event["part"]["tool"]
    args = event["part"]["state"]["input"]
    if tool == "skill":
        return args == {"id": "kospec"}
    return tool == "read" and Path(args.get("path", "")).parts[-3:] in (
        ("kospec", "references", "kospec.md"),
        ("kospec", "references", "kospec-mixing.txt"),
    )


def invocation(key, turn, session=None):
    """Return the OpenCode argv and timeout for a provider callback, without launching a process."""
    model = turn["model"]
    common = ["opencode", "run"]
    if model == ASTRA:
        label = f"Astra gold40 B{turn['batch']}" if turn["batch"] >= 2 else "Astra gold30"
        options = ["--session", session] if session else ["--archived", "--title", f"{label}: {key}"]
        return [*common, "--format", "json", "--model", model, "--agent", turn["agent"], *options, turn["user"]], 900
    require(not session, "Sol and the rater require a fresh session")
    options = [*common, "--archived", "--format", "json", "--model", model]
    if turn["agent"]:
        options.extend(["--agent", turn["agent"]])
    if model == stage.RATING_MODEL:
        return [*options, "--title", f"Kospec rate: {key}", "--", turn["user"]], 300
    require(model in (sol.FAST, sol.SOL), "Unknown author")
    return [*options, "--title", f"Tersheet teacher: {key}", turn["user"]], 720


def response(events, model, *, pilot=False):
    sessions = {e["sessionID"] for e in events}
    finishes = [e["part"] for e in events if e["type"] == "step_finish"]
    require(
        len(sessions) == 1
        and all(sessions)
        and finishes
        and finishes[-1]["reason"] == "stop"
        and all(type(f.get("cost")) in (int, float) and f["cost"] == 0 for f in finishes),
        "Incomplete, mixed-session or metered generation",
    )
    for event in events:
        require(event["type"] != "error", "Author error")
        if event["type"].startswith("tool"):
            require(pilot and model == sol.SOL and _pilot_reference(event), "Unexpected author tool event")
    parts = [e["part"]["text"] for e in events if e["type"] == "text"]
    text = ("" if model == stage.RATING_MODEL else "\n").join(parts)
    require(text.strip(), "Empty author reply")
    return sessions.pop(), text.strip() if model in (sol.SOL, sol.FAST) else text


def rating(text):
    result = json.loads(text, object_pairs_hook=unique_object)
    require(
        isinstance(result, dict)
        and result.keys() == {"score", "reason"}
        and type(result["score"]) is int
        and 0 <= result["score"] <= 100
        and isinstance(result["reason"], str)
        and len(result["reason"].split()) == 10,
        "Expected integer score 0–100 and ten-word reason",
    )
    return result


def load_sheets(data):
    _, marker = stage.load_marker(data / stage.STAGE_REPORT)
    require(
        file_sha(suite.PROMPT) == marker["pins"]["prompt_sha256"]
        and file_sha(RATER) == marker["pins"]["kospec_agent_sha256"],
        "Prompt drift",
    )
    rows = indexed(stage.require_digest(data / "train.jsonl", marker["sha256"]["train.jsonl"]))
    contract = suite.PROMPT.read_text()
    sheets = {}
    for row in rows.values():
        provenance = row["provenance"]
        if provenance["stage_kind"] != "tersheet":
            continue
        meta, target = provenance["source"], provenance["accepted_target"]
        key = meta["id"]
        source = row["messages"][1]["content"].partition("\n\n")[2]
        completion = row["messages"][2]["content"]
        require(
            key == target["id"] == row["id"].partition("#")[0]
            and text_sha(source) == meta["source_sha256"]
            and text_sha(completion) == target["completion_sha256"]
            and row["messages"][:2] == source_messages(contract, meta["title"], source),
            f"{key}: broken SFT join",
        )
        if key in sheets:
            require(sheets[key]["messages"] == row["messages"], f"{key}: mismatched gold duplicates")
        sheets[row["id"]] = row
        sheets.setdefault(key, row)
    return sheets, marker


def outline_request(row):
    kos, _, findings = split_response(row["messages"][-1]["content"])
    require(kos.strip() and not findings, "Invalid response blocks")
    return {
        "model": stage.RATING_MODEL,
        "agent": "kospec-rater",
        "system": RATER.read_text().split("---\n", 2)[2],
        "user": kos,
        "kos_sha256": text_sha(kos),
    }


def rate(request, ask):
    sessions = set()
    for _ in range(3):
        session, text = response(ask(request), stage.RATING_MODEL)
        require(session not in sessions, "Reused rating session")
        sessions.add(session)
        try:
            return rating(text)
        except ValueError:
            continue
    raise ValueError("No valid rating in three turns")


def initial(row, original=None):
    meta, target = (row["provenance"][k] for k in ("source", "accepted_target"))
    model = target["teacher_model"]
    system, user = (m["content"] for m in row["messages"][:2])
    if model == ASTRA:
        return {
            "model": model,
            "agent": "tersheet-author",
            "system": system,
            "user": user,
            "batch": [name for name, _ in stage.BATCHES].index(target["origin"]) + 1,
        }
    require(model in (sol.SOL, sol.FAST), "Unknown teacher")
    pilot = target["origin"] == "pilot"
    if "pilot_source_sha256" in meta:
        require(original and text_sha(original) == meta["pilot_source_sha256"], "Supply original uncut pilot source")
        omit = {i for start, end in meta["omitted_lines_zero_based_inclusive"] for i in range(start, end + 1)}
        excerpt = "\n".join(line for i, line in enumerate(original.splitlines()) if i not in omit)
        require(
            text_sha(re.sub(r"\n{3,}", "\n\n", excerpt).rstrip() + "\n") == meta["source_sha256"], "Pilot cut differs"
        )
        user = source_messages(system, meta["title"], original)[1]["content"]
    text, budget = sol.instruction(
        meta["id"], model, pilot, meta.get("pilot_source_tokens", meta["mini_source_tokens"]), system, user
    )
    return {
        "model": model,
        "agent": None if pilot else "tersheet-writer",
        "system": None if pilot else sol.SYSTEM,
        "user": text,
        "budget": budget,
        "pilot": pilot,
    }


def author(key, request, ask, render, count_tokens, kinds):
    """Return the selected text before WC screening. ask receives a request and returns OpenCode events."""
    model = request["model"]
    sessions, grades, drafts = set(), [], []
    pilot = request.get("pilot")
    best = None
    for layout in (False, True):
        initial_text = request["user"]
        if layout:
            initial_text = sol.layout_request(key, initial_text, best[0], best[1]["fill"])
        user = initial_text
        for attempt in range(1, 1 + (3 if model == ASTRA or layout else 4)):
            session, draft = response(ask({**request, "user": user}), model, pilot=pilot)
            require(not sessions or (session in sessions) == (model == ASTRA), "Wrong author session continuity")
            sessions.add(session)
            folder, grade, report = render(draft)
            if model == ASTRA:
                grades.append({**grade, "attempt": attempt})
                drafts.append(draft)
                if stop_early(grades[-1], request["batch"]):
                    break
                user = feedback(grade, request["batch"])
                continue
            issues = sol.issues(draft, count_tokens(draft), request["budget"], report, folder, grade, pilot=pilot)
            underfilled = False
            if not issues:
                if not best or sol.print_fit(grade) >= sol.print_fit(best[1]):
                    best = draft, grade
                if not layout or grade["fill"]["combined_pct"] >= 73:
                    break
                underfilled = True
                issues.append(
                    f"Still underfilled: {grade['fill']}. Restore an additional source-backed section per short column."
                )
            user = sol.revise(initial_text, draft, issues, pilot=pilot, underfilled=underfilled)
        if model == ASTRA:
            winner = best_attempt(grades, kinds)
            if winner and winner["plot_kind"]:
                kinds[winner["plot_kind"]] += 1
            return drafts[winner["attempt"] - 1] if winner else None
        if (
            not best
            or not pilot
            or (best[1]["fill"]["combined_pct"] >= 73 and (key not in sol.VISUALS or best[1]["plot_kind"]))
        ):
            break
    return best[0] if best else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("id")
    parser.add_argument("--original-source", type=Path)
    parser.add_argument("--rate", action="store_true")
    parser.add_argument("--events", type=Path, nargs="+", help="One saved JSONL stream per turn, in order")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--font-dir", type=Path)
    parser.add_argument("--figure-mono-font", type=Path)
    parser.add_argument("--allow-root", action="store_true")
    args = parser.parse_args()
    sheets, marker = load_sheets(args.data)
    row = sheets[args.id]
    if args.rate:
        require(args.id in marker["wc406"]["selected_ranked_ids"], "Not a rated SFT selection")
        request = outline_request(row)
    else:
        request = initial(row, args.original_source.read_bytes().decode() if args.original_source else None)
    if not args.events:
        sys.stdout.write(json.dumps(request, ensure_ascii=False) + "\n")
        return
    streams = iter(args.events)

    def ask(turn):
        sys.stderr.write(f"Request SHA-256: {text_sha(turn['user'])}\n")
        path = next(streams, None)
        require(path, "Missing next turn")
        return list(map(json.loads, path.read_bytes().splitlines()))

    if args.rate:
        result = rate(request, ask)
        require(next(streams, None) is None, "Extra rating turns")
        sys.stdout.write(json.dumps({**result, "id": args.id, "kos_sha256": request["kos_sha256"]}) + "\n")
        return
    require(args.out and args.font_dir and args.figure_mono_font, "Author replay needs output and renderer paths")
    tokenizer = None
    if request["model"] != ASTRA:
        from tokenizers import Tokenizer  # noqa: PLC0415 -- only Sol replay counts Mini IDs

        require(
            args.tokenizer and file_sha(args.tokenizer) == marker["pins"]["snapshot_sha256"]["tokenizer.json"],
            "Supply pinned tokenizer.json",
        )
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
    args.out.mkdir(parents=True, exist_ok=False)
    with pinned_renderer(args.font_dir, args.figure_mono_font, allow_root=args.allow_root) as renderer:
        rendered = []

        def render(draft):
            folder = args.out / f"turn-{len(rendered) + 1}"
            grade = assessment.assess(renderer, folder, draft)
            rendered.append(grade)
            return folder, grade, json.loads((folder / "report.json").read_bytes())

        draft = author(
            args.id, request, ask, render, lambda s: len(tokenizer.encode(s, add_special_tokens=False).ids), Counter()
        )
        require(draft and next(streams, None) is None, "No selected draft or extra turns")
        if args.id == "wp-grounding-in-communication":
            draft = sol.correct_workspace(draft)
            require(render(draft)[1]["strict_pass"], "Pilot correction failed render")
        (args.out / "selected.txt").write_text(draft)
        require(draft == row["messages"][-1]["content"], "Selected draft differs from accepted SFT output")


if __name__ == "__main__":
    main()
