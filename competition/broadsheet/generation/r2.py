"""Construct the retained R2 contrasts and test whether a historical fault survives reflow."""

import json
import re
from fractions import Fraction
from textwrap import indent

from competition.broadsheet.generation.grounding import VERSION, plot_from
from competition.broadsheet.scripts.stage_tersheet_pilot import require, text_sha

ORIGINAL_SHA = "23276235aed620fd858382038e39aa2b5d31ef3566540cf49cec7914518afdc7"
FLOW_LABELS = {
    "wp-visual-basic-classic": ("VB5 or VB6 project", "Visual Basic 5 or Visual Basic 6 project"),
    "wp-cat-intelligence": ("Cat tries actions", "Cat tries actions inside the puzzle box"),
    "wp-db-class-e-10": ("Retired 140s", "Retired locomotives from DB Class 140"),
    "wp-austauschbauart": ("Om undercarriage", "Om-pattern undercarriage for interchangeable wagon designs"),
}
CURRENCY = {
    "wp-airport-line-perth": "$1.176 billion",
    "wp-history-of-the-long-island-rail-road": "$33,300",
    "wp-link-light-rail": "$6.7 billion",
    "wp-numerical-cognition": "$4.00",
}
REFERRALS = (
    "Sullivan 1999: skull traits",
    "Arbour & Currie 2015: horn",
    "Sullivan & Fowler: 4 referrals",
    "Burns & Sullivan: 3 referrals",
    "Only SMP VP-1957 retained",
)
WEIGHTS = {"A": 2, "B": 1.5, "C": 1.5, "D": 1}
# The original mix was 10 A, 8 B, 18 C and 1 D. Transfer did not renormalize it.
SCALE = Fraction(37, 60)


def replace_once(text, before, after):
    require(before and text.count(before) == 1 and before != after, "Missing or ambiguous edit anchor")
    return text.replace(before, after)


def inverse(key, text, edit):
    """Introduce the original fault into a verified reference, preserving all unrelated bytes."""
    notes, sep, typ = text.partition("```typst\n")
    require(sep, "Expected Typst block")
    if edit == "duplicate_one_whole_section":
        section = re.search(r"(?ms)^#sec\[Which neighbour.*?(?=\n\n#sec)", typ)
        require(section, "Missing Beta decay section")
        typ = replace_once(typ, "\n])\n#sec", "\n\n" + indent(section[0], "  ") + "\n])\n\n#sec")
    elif edit.startswith("escape_confirmed_currency_"):
        amount = CURRENCY[key]
        require(edit.endswith(amount), "Wrong currency amount")
        typ = replace_once(typ, "\\" + amount, amount)
    elif edit == "shorten_one_flow_node":
        short, long = FLOW_LABELS[key]
        require(len(short) <= 32 < len(long), "Expected overlong flow label")
        notes = replace_once(notes, json.dumps(short), json.dumps(long))
    elif edit == "close_outer_kos_fence":
        notes = re.sub(r"(?m)^````[ \t]*\n(?=\s*\Z)", "", notes, count=1)
    elif edit == "restore_single_line_title":
        typ = re.sub(r"(\btitle:\s*\[[^\]\n ]+) ", r"\1 #linebreak() ", typ, count=1)
    elif edit == "restore_numeric_curve_coordinate":
        notes = re.sub(r'("points"\s*:\s*\[\s*\[\s*)(-?\d+(?:\.\d+)?)(?=\s*,)', r'\1"\2"', notes, count=1)
    elif edit == "shorten_percent_unit":
        notes = re.sub(r'"unit"\s*:\s*"%"', '"unit":"percent on a zero-to-one-hundred scale"', notes, count=1)
    else:
        raise ValueError(f"Unknown R2 inverse: {edit}")
    require(notes + sep + typ != text, "Edit had no effect")
    return notes + sep + typ


def repair(key, rollout):
    if key == "wp-telepsychiatry":
        return replace_once(rollout, "\n#note[Source:", '\n#fig("figure.svg")\n\n#note[Source:')
    require(key == "wp-nodocephalosaurus", "Unknown inherited winner")
    plot = plot_from(rollout)
    require(plot["kind"] == "flow" and all(len(label) > 32 for label in plot["nodes"]), "Unexpected flow")
    for old, new in zip(plot["nodes"], REFERRALS, strict=True):
        rollout = replace_once(rollout, json.dumps(old), json.dumps(new))
    return replace_once(rollout, "  #sec[Where it fits]", '  #fig("figure.svg")\n\n  #sec[Where it fits]')


def survives(row, chosen, rejected):
    """Apply the Cohort-3 transfer test using render metrics for the two sides."""
    if not chosen["clean_one_page"] or not 0.85 <= row["lengths"]["completion_ratio"] <= 1.15:
        return False
    reason = row["reason"][0]
    if reason == "overflow_guard":
        return "multipage" in rejected["failure_modes"]
    if reason == "empty_or_note_only_left":
        return rejected["body_imbalance"] > 0.90
    if reason == "body_imbalance":
        return (
            rejected["strict_pass"]
            and rejected["body_imbalance"] > 0.30
            and rejected["body_imbalance"] - chosen["body_imbalance"] >= 0.15
        )
    if reason == "duplicated_cross_column_section":
        return row["rejected_text"].count("#sec[Which neighbour can the parent reach?]") == 2
    if reason == "verified_factual_claim":
        evidence = row["factual_evidence"]
        return (
            evidence["source_span"] in row["prompt_messages"][1]["content"]
            and evidence["chosen_printed_span"] in row["chosen_text"].partition("```typst")[2]
            and evidence["rejected_printed_span"] in row["rejected_text"].partition("```typst")[2]
            and evidence["rejected_W"] < 1
            and evidence["rejected_completion_sha256"] == text_sha(row["rejected_text"])
        )
    if reason == "raw_dollar":
        return "compiler_error" in rejected["failure_modes"]
    code = {
        "unclosed_four_backtick_kos": "envelope",
        "masthead": "masthead",
        "unreferenced_plot": "plot_reference",
        "plot_schema": "plot_schema",
    }[reason]
    return code in rejected["policy_findings"]


def construct(row, teacher, sample):
    key, receipt = row["id"], row["chosen_wc"]
    inherited = key in ("wp-nodocephalosaurus", "wp-telepsychiatry")
    if sample is None:
        chosen = teacher
        rejected = inverse(key, teacher, row["edit"])
    else:
        rejected = sample
        chosen = repair(key, sample) if inherited else teacher
        require(inherited or key == "wp-catskill-escarpment", "Unexpected earlier rollout")
    historical = row["r2_render"]
    layout = historical["chosen_layout"]
    heights = layout["left_body_mm"], layout["right_body_mm"]
    require(
        historical["chosen_strict_pass"]
        and min(heights) >= 40
        and abs(heights[0] - heights[1]) <= 0.20 * max(heights)
        and row["plot_kind"]["chosen"] == row["plot_kind"]["rejected"]
        and row["plot_kind"]["chosen"] == (plot_from(chosen) or {}).get("kind", "none"),
        f"{key}: invalid R2 reference",
    )
    require(
        receipt["W"] == 1
        and receipt["version"] == VERSION
        and receipt["finish_reason"] in ("reference", "stop", "eos")
        and receipt["inheritance"] == ("syntactic_or_layout_edit" if inherited else "exact")
        and receipt["completion_sha256"] == text_sha(rejected if inherited else chosen)
        and (inherited or receipt["pdf_sha256"] == historical["chosen_strict_pdf_sha256"]),
        f"{key}: WC receipt does not bind the correct parent",
    )
    relative = WEIGHTS[row["r2_bucket"]]
    return {
        "chosen_text": chosen,
        "rejected_text": rejected,
        "relative_weight": float(relative),
        "weight": float(Fraction(relative) * SCALE),
    }
