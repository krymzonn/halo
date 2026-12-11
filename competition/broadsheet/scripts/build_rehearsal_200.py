#!/usr/bin/env python3
# ruff: noqa: T201 -- CLI reports token and overlap checks
"""Build and audit the train-only rehearsal pool from pinned local inputs."""

import argparse
import ast
import json
import os
import re
import sys
import tarfile
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from difflib import SequenceMatcher
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

SUBMITTED_ROOT = Path(__file__).resolve().parents[3]
if not __package__:
    sys.path.insert(0, str(SUBMITTED_ROOT))

from competition.broadsheet.scripts.cohort3_build_files import (  # noqa: E402
    digest,
    file_sha256,
    publish_dataset,
    verify_sha256,
)

DATASET = "rehearsal_200.jsonl"
DATASET_SHA256 = "47cb16f3b5c0c62c36ffdcf421be584a522a2ede09189f5144cc23bcd418e2ad"
MODEL = "thinkingmachines/Inkling-2-Mini"
MODEL_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
HALO_REV = "ae9ea2811c9022c06f3c741a33467e73c7bdcee9"
CAP = 4096
COUNTS = {"math": 60, "gk": 45, "if": 45, "tool": 50}
AUTHOR_REV = "rehearsal-200-v1"
INSTRUCTION = "Give the correct option and a brief reason."


def require(condition, error):
    if not condition:
        raise ValueError(error)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def message(role, content):
    return {"role": role, "content": content}


def chat(id_, skill, messages, provenance, tools=()):
    return {
        "id": id_,
        "skill": skill,
        "messages": messages,
        "reasoning_effort": "none",
        "tools": list(tools),
        "provenance": {"stage_kind": "rehearsal", "split": "train", **provenance},
    }


def authored(id_, config):
    return {
        "source": "local-original",
        "config": config,
        "revision": AUTHOR_REV,
        "source_id": id_,
        "license": "CC0-1.0",
    }


def unique_json_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON key")
    return result


def check_instruction(answer, conditions):
    """Counts use whitespace-delimited words and ., !, or ? sentence ends."""
    tokens = answer.split()
    lines = answer.splitlines()
    if "words" in conditions and len(tokens) != conditions["words"]:
        return False
    if "sentences" in conditions:
        parts = re.findall(r"[^.!?]+[.!?]", answer)
        if len(parts) != conditions["sentences"] or "".join(parts) != answer:
            return False
    if "case" in conditions and answer != getattr(answer, conditions["case"])():
        return False
    if "pattern" in conditions and not re.fullmatch(conditions["pattern"], answer):
        return False
    if "literal" in conditions and answer != conditions["literal"]:
        return False
    if "lines" in conditions and len(lines) != conditions["lines"]:
        return False
    if "prefix" in conditions and not all(line.startswith(conditions["prefix"]) for line in lines):
        return False
    if "line_words" in conditions:
        prefix = conditions.get("prefix", "")
        if [len(line[len(prefix) :].split()) for line in lines] != conditions["line_words"]:
            return False
    words = re.findall(r"\b[\w]+\b", answer.casefold())
    if set(conditions.get("forbidden", ())) & set(words):
        return False
    if not all(words.count(term) == count for term, count in conditions.get("occurrences", {}).items()):
        return False
    if "json" in conditions:
        try:
            return canonical(json.loads(answer, object_pairs_hook=unique_json_object)) == canonical(conditions["json"])
        except (ValueError, TypeError):
            return False
    return True


def instruction_rows():
    # Each prompt, completion and independently specified checks are authored together.
    cases = [
        (
            "Explain what a rain gauge does in exactly eight words.",
            "A rain gauge measures how much rain falls.",
            {"words": 8},
        ),
        (
            "Give a five-word caption for a photo of laundry drying outdoors.",
            "Clean sheets flutter above grass.",
            {"words": 5},
        ),
        (
            "Invite a friend to sketch at the pier in exactly eleven words.",
            "Bring your sketchbook and meet me at the pier this afternoon.",
            {"words": 11},
        ),
        (
            "Explain why to date food containers in exactly two sentences, each ending in a period.",
            "Dates show when food was stored. They help you use older food first.",
            {"sentences": 2, "pattern": r"[^.!?]+\.[^.!?]+\."},
        ),
        (
            "Explain what a bookmark does in one sentence of exactly nine words.",
            "A bookmark holds your place without folding a page.",
            {"sentences": 1, "words": 9},
        ),
        (
            "Give three sentences about preparing a bike for a ride. End each sentence with a period.",
            "Check the tire pressure. Squeeze both brake levers. Make sure the chain runs smoothly.",
            {"sentences": 3, "pattern": r"(?:[^.!?]+\.){3}"},
        ),
        (
            "Write one question asking if the south gate is open. Begin with 'Could you' and end with a question mark.",
            "Could you tell me whether the south gate is open?",
            {"sentences": 1, "pattern": r"Could you [^.!?]+\?"},
        ),
        (
            "Give a weather update as exactly two lines: 'SKY: overcast' followed by 'WIND: calm'.",
            "SKY: overcast\nWIND: calm",
            {"literal": "SKY: overcast\nWIND: calm"},
        ),
        (
            "Put the inventory code loam-74 inside square brackets. Output only the bracketed code.",
            "[loam-74]",
            {"literal": "[loam-74]"},
        ),
        (
            "Reverse the order of pear, plum, fig. Output only the three entries separated by pipes with no spaces.",
            "fig|plum|pear",
            {"literal": "fig|plum|pear"},
        ),
        (
            "Write 7 March 2031 as YYYY/MM/DD, using two digits for the month and day. Output only the date.",
            "2031/03/07",
            {"literal": "2031/03/07"},
        ),
        (
            "Return the heading Field Notes wrapped in double asterisks on both sides, with nothing else.",
            "**Field Notes**",
            {"literal": "**Field Notes**"},
        ),
        (
            "Join 'cedar' and 'cabin' with a single underscore. Put the result on its own line without quotes.",
            "cedar_cabin",
            {"literal": "cedar_cabin"},
        ),
        (
            "Give a shelf sign directing readers to return atlases here. Use uppercase letters only apart from spaces. No punctuation.",
            "RETURN ATLASES HERE",
            {"case": "upper", "pattern": r"[A-Z]+(?: [A-Z]+)*"},
        ),
        (
            "Say that the pottery class begins at noon. Use only lowercase letters and spaces; do not use punctuation.",
            "pottery class begins at noon",
            {"case": "lower", "pattern": r"[a-z]+(?: [a-z]+)*"},
        ),
        (
            "Write the label shared tool cupboard with an uppercase initial on each word and no other text.",
            "Shared Tool Cupboard",
            {"literal": "Shared Tool Cupboard"},
        ),
        (
            "Convert 'Moss On Granite' to lowercase and separate the words with hyphens. Output only the result.",
            "moss-on-granite",
            {"literal": "moss-on-granite"},
        ),
        (
            "In one sentence, tell a visitor where to stow a wet umbrella. Do not use the words 'stand' or 'rack'.",
            "Leave your wet umbrella in the tray beside the entrance.",
            {"sentences": 1, "forbidden": ["stand", "rack"]},
        ),
        (
            "Write a two-sentence invitation to share surplus seedlings. Do not use the words 'free' or 'take'.",
            "We have extra seedlings to share. Stop by the greenhouse and choose one for your garden.",
            {"sentences": 2, "forbidden": ["free", "take"]},
        ),
        (
            "Describe fresh snow in exactly six words without using the word 'white'.",
            "Fresh snow softens every garden path.",
            {"words": 6, "forbidden": ["white"]},
        ),
        (
            "Give a short sign asking people to keep a hallway clear. Do not use the letter 'e' in either case.",
            "Do not block this hall.",
            {"pattern": r"[^eE\n]+"},
        ),
        (
            "Use the word 'copper' exactly twice in a two-sentence description of a kitchen.",
            "A copper pot hangs by the stove. A copper kettle sits beside it.",
            {"occurrences": {"copper": 2}, "sentences": 2},
        ),
        (
            "Write a one-sentence clue for a lighthouse. End with the word 'shore' and a period; never use 'light' or 'tower' as a word.",
            "My rotating beam guides boats along the shore.",
            {"pattern": r"[^.!?]+\bshore\.", "forbidden": ["light", "tower"]},
        ),
        (
            "Return only a valid JSON object with keys room and seats, set to 'Maple' and the integer 18.",
            '{"room":"Maple","seats":18}',
            {"json": {"room": "Maple", "seats": 18}},
        ),
        (
            "Return only a JSON array of strings in this order: tambourine, oboe, cello.",
            '["tambourine","oboe","cello"]',
            {"json": ["tambourine", "oboe", "cello"]},
        ),
        (
            "Return only a JSON object with key open set to false and key note set to null.",
            '{"open":false,"note":null}',
            {"json": {"open": False, "note": None}},
        ),
        (
            "Return only JSON. Use a key bin whose value is an object with id 'T9' and empty set to true.",
            '{"bin":{"id":"T9","empty":true}}',
            {"json": {"bin": {"id": "T9", "empty": True}}},
        ),
        (
            "Encode a queue of two jobs as JSON only: job K2 has priority 3, then job H4 has priority 1. Use keys job and priority.",
            '[{"job":"K2","priority":3},{"job":"H4","priority":1}]',
            {"json": [{"job": "K2", "priority": 3}, {"job": "H4", "priority": 1}]},
        ),
        (
            "Write CSV with header item,grams and one data row, with lentils weighing 250 grams. No code fence or extra line.",
            "item,grams\nlentils,250",
            {"literal": "item,grams\nlentils,250"},
        ),
        (
            "Write exactly two Markdown bullets suggesting things to look for on a walk. Start each line with '- ' and use three words after each marker.",
            "- Look for lichens\n- Notice bird tracks",
            {"lines": 2, "prefix": "- ", "line_words": [3, 3]},
        ),
        (
            "Give three actions for folding a cloth as a numbered list. Use 1., 2., 3. in order and exactly two words per action.",
            "1. Flatten cloth\n2. Fold lengthwise\n3. Fold crosswise",
            {"pattern": r"1\. \w+ \w+\n2\. \w+ \w+\n3\. \w+ \w+"},
        ),
        (
            "List three items for a watercolor kit, one per line. Use '* ' bullets and include one word per item.",
            "* paint\n* brush\n* paper",
            {"pattern": r"(?:\* [a-z]+\n){2}\* [a-z]+"},
        ),
        (
            "Write a two-item checklist with an unchecked Markdown box for 'wash jars' and a checked one for 'sort lids'. No other lines.",
            "- [ ] wash jars\n- [x] sort lids",
            {"literal": "- [ ] wash jars\n- [x] sort lids"},
        ),
        (
            "On one line, give the ingredients oats, dates, and cinnamon in alphabetic order separated by semicolons and one space. No trailing punctuation.",
            "cinnamon; dates; oats",
            {"literal": "cinnamon; dates; oats"},
        ),
        (
            "Write two lines for a theater rehearsal cue. Start line one with 'BEFORE:' and line two with 'AFTER:'. Each line should have exactly two lowercase words after the label.",
            "BEFORE: dim lamps\nAFTER: raise curtain",
            {"pattern": r"BEFORE: [a-z]+ [a-z]+\nAFTER: [a-z]+ [a-z]+"},
        ),
        (
            "Give a six-word reminder to close the kiln room door. Use uppercase and no punctuation.",
            "KEEP THE KILN ROOM DOOR CLOSED",
            {"words": 6, "case": "upper", "pattern": r"[A-Z ]+"},
        ),
        (
            "Write exactly one sentence that begins 'Thanks for' and ends 'today.' Use seven words and thank someone for tuning a piano.",
            "Thanks for tuning the upright piano today.",
            {"words": 7, "sentences": 1, "pattern": r"Thanks for [^.!?]+ today\."},
        ),
        (
            "Write a four-word motto about mending things. All words must start with R, and the only punctuation should be a period at the end.",
            "Repair restores ruined resources.",
            {"pattern": r"R[a-z]+(?: r[a-z]+){3}\."},
        ),
        (
            "Return two short lines for a garden sign: a three-word lowercase title, one blank line, then a two-word uppercase warning about thorns.",
            "the rose corner\n\nCAUTION THORNS",
            {"pattern": r"[a-z]+ [a-z]+ [a-z]+\n\n[A-Z]+ [A-Z]+"},
        ),
        (
            "Use exactly three lines whose first letters spell OAK. Each line must contain exactly three words about an oak tree.",
            "Old branches spread\nAcorns drop quietly\nKnotted roots grip",
            {"pattern": r"O\w* \w+ \w+\nA\w* \w+ \w+\nK\w* \w+ \w+"},
        ),
        (
            "Make a note about a missing mitten. Use exactly ten words including the label 'NOTICE:' and avoid the word 'lost'.",
            "NOTICE: A striped mitten is waiting at the front desk.",
            {"words": 10, "pattern": r"NOTICE: [^\n]+", "forbidden": ["lost"]},
        ),
        (
            "Give a single sentence about composting with the word 'soil' exactly once and no commas.",
            "Compost adds organic matter to soil.",
            {"sentences": 1, "occurrences": {"soil": 1}, "pattern": r"[^,\n]+"},
        ),
        (
            "Output the numbers 4 through 1 in descending order, one per line, each preceded by 'T-'. Include no extra characters.",
            "T-4\nT-3\nT-2\nT-1",
            {"literal": "T-4\nT-3\nT-2\nT-1"},
        ),
        (
            "Return one compact JSON line with keys day and duty in that order. Use values 'wed' and 'sweep', all lowercase. No whitespace.",
            '{"day":"wed","duty":"sweep"}',
            {"json": {"day": "wed", "duty": "sweep"}, "case": "lower", "pattern": r'\{"day":\S+,"duty":\S+\}'},
        ),
        (
            "Write a two-sentence note about checking a tide chart. Start both sentences with 'Check', use exactly four words in each, and end both with periods.",
            "Check the tide chart. Check tomorrow's low tide.",
            {"sentences": 2, "pattern": r"Check \w+ \w+ \w+\. Check [\w']+ \w+ \w+\."},
        ),
    ]
    for i, (prompt, answer, checks) in enumerate(cases, 1):
        id_ = f"rehearsal-200-if-{i:02}"
        require(check_instruction(answer, checks), f"{id_}: deterministic constraints failed")
        yield chat(
            id_,
            "if",
            [message("user", prompt), message("assistant", answer)],
            authored(id_, "deterministic-instructions"),
        )


def object_schema(fields, optional=()):
    return {
        "type": "object",
        "properties": {key: {"type": value} if isinstance(value, str) else value for key, value in fields.items()},
        "required": [key for key in fields if key not in optional],
        "additionalProperties": False,
    }


def fn(name, description, fields, optional=()):
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": object_schema(fields, optional)},
    }


def enum(*values):
    return {"type": "string", "enum": list(values)}


def array(items):
    return {"type": "array", "items": items, "minItems": 1}


def single_call_cases():
    """Cases with competing schemas and one call batch, including parallel calls."""
    appointment = object_schema({"date": "string", "time": "string"})
    sku_list = array({"type": "string"})
    return [
        # prompt, declarations, calls with simulated results, final reply, result facts in that reply
        (
            "Is the meridian room free at 14:30 on May 12, 2031? Just check; don't reserve it.",
            [
                fn(
                    "reserve_room",
                    "Reserve a room at the specified start time.",
                    {"room": "string", "start": appointment},
                ),
                fn(
                    "check_room_slot",
                    "Read a room's availability without reserving it.",
                    {"room": "string", "start": appointment},
                ),
            ],
            [
                (
                    "check_room_slot",
                    {"room": "meridian", "start": {"date": "2031-05-12", "time": "14:30"}},
                    {"available": False, "next_open": "15:15"},
                )
            ],
            "The meridian room is occupied at 14:30. Its next opening is 15:15. I didn’t reserve it.",
            ["15:15"],
        ),
        (
            "Which cubby holds my pickup under order YL-248? Leave the order alone.",
            [
                fn(
                    "move_pickup",
                    "Move a pickup order to a different cubby.",
                    {"order_id": "string", "cubby": "string"},
                ),
                fn(
                    "read_pickup",
                    "Look up a pickup's current location and optionally its location history.",
                    {"order_id": "string", "include_history": "boolean"},
                    ("include_history",),
                ),
            ],
            [("read_pickup", {"order_id": "YL-248"}, {"cubby": "C-17", "desk": "west counter"})],
            "Order YL-248 is in cubby C-17 at the west counter.",
            ["C-17", "west counter"],
        ),
        (
            "Look up the altitude of Tern Ridge in meters; I’m not asking for a route.",
            [
                fn(
                    "read_summit",
                    "Return a summit's surveyed altitude.",
                    {"summit": "string", "unit": enum("m", "ft")},
                    ("unit",),
                ),
                fn(
                    "find_footpath",
                    "Find a signed walking route between two endpoints.",
                    {"origin": "string", "destination": "string"},
                ),
            ],
            [("read_summit", {"summit": "Tern Ridge", "unit": "m"}, {"altitude": 1386, "unit": "m"})],
            "Tern Ridge is 1386 meters above sea level.",
            [1386],
        ),
        (
            "Check the balance on pottery studio voucher PS-772. Do not spend it.",
            [
                fn("redeem_voucher", "Charge a purchase to a voucher.", {"code": "string", "amount": "number"}),
                fn("voucher_balance", "Read the unspent balance on a voucher.", {"code": "string"}),
            ],
            [("voucher_balance", {"code": "PS-772"}, {"remaining": 26.5, "currency": "CAD"})],
            "Voucher PS-772 has CAD 26.50 left.",
            ["CAD", 26.5],
        ),
        (
            "Get a postage estimate for a 740 g parcel from zone N2 to zone S4, ground service only.",
            [
                fn(
                    "estimate_postage",
                    "Quote a price without buying postage.",
                    {
                        "route": object_schema(
                            {"from_zone": "string", "to_zone": "string", "cross_border": "boolean"}, ("cross_border",)
                        ),
                        "mass_g": "integer",
                        "service": enum("ground", "air"),
                    },
                ),
                fn("track_parcel", "Track an already shipped parcel by its tracking number.", {"tracking": "string"}),
            ],
            [
                (
                    "estimate_postage",
                    {"route": {"from_zone": "N2", "to_zone": "S4"}, "mass_g": 740, "service": "ground"},
                    {"quote": "EUR 7.20", "estimate": "3 business days"},
                )
            ],
            "Ground postage is estimated at EUR 7.20, with delivery in about 3 business days.",
            ["EUR 7.20", "3 business days"],
        ),
        (
            "My poster proof is file PF-39. How wide is it in centimeters? Don’t export anything.",
            [
                fn(
                    "export_artwork",
                    "Create a new rendered file from artwork.",
                    {"file": "string", "format": enum("png", "pdf")},
                ),
                fn(
                    "read_artwork_dimensions",
                    "Read an existing file's physical dimensions.",
                    {"file": "string", "units": enum("cm", "in")},
                    ("units",),
                ),
            ],
            [("read_artwork_dimensions", {"file": "PF-39", "units": "cm"}, {"width": 42, "height": 59.4})],
            "The poster proof is 42 cm wide.",
            [42],
        ),
        (
            "Borrow Viola Basics from the Linden branch if there is a copy, for 14 days. My borrower number is B-428.",
            [
                fn("search_catalog", "Find bibliographic entries without checking them out.", {"title": "string"}),
                fn(
                    "borrow_if_available",
                    "Check out a title only if the selected branch has a lendable copy.",
                    {"title": "string", "branch": "string", "borrower": "string", "days": "integer"},
                    ("days",),
                ),
            ],
            [
                (
                    "borrow_if_available",
                    {"title": "Viola Basics", "branch": "Linden", "borrower": "B-428", "days": 14},
                    {"status": "checked_out", "due_date": "2031-04-18"},
                )
            ],
            "Viola Basics was checked out from Linden. It’s due on 2031-04-18.",
            ["2031-04-18"],
        ),
        (
            "Check the next departures from platform 3 at Alder Junction. Include canceled departures.",
            [
                fn(
                    "departures_board",
                    "Read upcoming trains leaving one platform.",
                    {"station": "string", "platform": "integer", "include_canceled": "boolean"},
                    ("include_canceled",),
                ),
                fn("arrivals_board", "Read trains due to arrive at a station.", {"station": "string"}),
            ],
            [
                (
                    "departures_board",
                    {"station": "Alder Junction", "platform": 3, "include_canceled": True},
                    {
                        "departures": [
                            {"time": "08:16", "destination": "Rook", "status": "canceled"},
                            {"time": "08:31", "destination": "Hedge", "status": "on time"},
                        ]
                    },
                )
            ],
            "Platform 3: the 08:16 to Rook is canceled; the 08:31 to Hedge is on time.",
            ["08:16", "08:31", "canceled", "on time"],
        ),
        (
            "For greenhouse bench G6, show only moisture readings above 75 percent from June 9, 2031.",
            [
                fn(
                    "read_sensor_log",
                    "Read a day's bench measurements, optionally filtering by a strict minimum.",
                    {
                        "bench": "string",
                        "date": "string",
                        "metric": enum("moisture", "temperature"),
                        "above": "number",
                    },
                    ("above",),
                ),
                fn(
                    "set_irrigation",
                    "Set the irrigation interval on a greenhouse bench.",
                    {"bench": "string", "minutes": "integer"},
                ),
            ],
            [
                (
                    "read_sensor_log",
                    {"bench": "G6", "date": "2031-06-09", "metric": "moisture", "above": 75},
                    {"readings": [{"time": "06:30", "percent": 81}, {"time": "07:15", "percent": 78}]},
                )
            ],
            "Two readings exceeded 75%: 81% at 06:30 and 78% at 07:15.",
            ["06:30", "07:15", 81, 78],
        ),
        (
            "I need a Spanish transcript of recording R-96, with speaker labels if the transcript has them.",
            [
                fn(
                    "read_transcript",
                    "Retrieve a transcript in the requested language; optionally include speaker labels.",
                    {"recording": "string", "language": enum("en", "es"), "speaker_labels": "boolean"},
                    ("speaker_labels",),
                ),
                fn(
                    "read_recording_metadata",
                    "Read recording length and date, without the transcript.",
                    {"recording": "string"},
                ),
            ],
            [
                (
                    "read_transcript",
                    {"recording": "R-96", "language": "es", "speaker_labels": True},
                    {"transcript": "Guía: El puente abre al mediodía."},
                )
            ],
            "Guía: El puente abre al mediodía.",
            ["Guía: El puente abre al mediodía."],
        ),
        (
            "Is brass fastener BF-22 in stock at depot Willow? Don't include inventory from other depots.",
            [
                fn(
                    "check_depot_stock",
                    "Return available stock for one SKU at one depot.",
                    {"sku": "string", "depot": "string"},
                ),
                fn("search_company_stock", "Find inventory for a SKU across all depots.", {"sku": "string"}),
            ],
            [("check_depot_stock", {"sku": "BF-22", "depot": "Willow"}, {"available_quantity": 14})],
            "Yes. Depot Willow has 14 units of BF-22 available.",
            [14],
        ),
        (
            "Set the practice timer for twelve minutes, with a silent finish.",
            [
                fn("create_alarm", "Set an alarm for a wall-clock time.", {"time": "string"}),
                fn(
                    "start_countdown",
                    "Start a relative countdown; omit the finish option to ring by default.",
                    {"minutes": "integer", "finish": enum("ring", "silent")},
                    ("finish",),
                ),
            ],
            [
                (
                    "start_countdown",
                    {"minutes": 12, "finish": "silent"},
                    {"status": "running", "display": "12:00", "finish": "silent"},
                )
            ],
            "The timer is running from 12:00 and will finish silently.",
            ["12:00", "silent"],
        ),
        (
            "On issue AC-19, add the labels 'layout' and 'review' without replacing any existing labels.",
            [
                fn(
                    "replace_labels",
                    "Remove current issue labels and set the given labels.",
                    {"issue": "string", "labels": sku_list},
                ),
                fn(
                    "append_labels",
                    "Add labels to an issue while preserving its current labels.",
                    {"issue": "string", "labels": sku_list},
                ),
            ],
            [
                (
                    "append_labels",
                    {"issue": "AC-19", "labels": ["layout", "review"]},
                    {"labels": ["print", "layout", "review"]},
                )
            ],
            "AC-19 now has the labels print, layout, and review.",
            ["print", "layout", "review"],
        ),
        (
            "Tell me the stated care instructions for the blanket labeled TX-61. Don't put it on a cleaning schedule.",
            [
                fn(
                    "schedule_cleaning",
                    "Add a textile cleaning task to the calendar.",
                    {"textile": "string", "date": "string"},
                ),
                fn("textile_care_label", "Transcribe a textile's manufacturer care label.", {"textile": "string"}),
            ],
            [
                (
                    "textile_care_label",
                    {"textile": "TX-61"},
                    {"wash": "cold hand wash", "dry": "dry flat", "bleach": "no bleach"},
                )
            ],
            "The label says cold hand wash, dry flat, and no bleach.",
            ["cold hand wash", "dry flat", "no bleach"],
        ),
        (
            "Translate 'turn the page' into Italian in a formal tone rather than looking up individual words.",
            [
                fn(
                    "translate_phrase",
                    "Translate a full phrase with an optional register.",
                    {"phrase": "string", "to": enum("it", "fr", "de"), "register": enum("formal", "informal")},
                    ("register",),
                ),
                fn("define_lemma", "Look up a single dictionary headword.", {"word": "string", "language": "string"}),
            ],
            [
                (
                    "translate_phrase",
                    {"phrase": "turn the page", "to": "it", "register": "formal"},
                    {"translation": "Volti la pagina."},
                )
            ],
            "Volti la pagina.",
            ["Volti la pagina."],
        ),
        (
            "Check temperatures in lockers 4, 8, and 13 together, in Celsius.",
            [
                fn(
                    "batch_locker_temperature",
                    "Read temperatures for an ordered list of locker numbers.",
                    {"lockers": array({"type": "integer"}), "unit": enum("C", "F")},
                ),
                fn(
                    "change_locker_target",
                    "Change one locker's thermostat target.",
                    {"locker": "integer", "temperature_c": "number"},
                ),
            ],
            [
                (
                    "batch_locker_temperature",
                    {"lockers": [4, 8, 13], "unit": "C"},
                    {"temperatures": {"4": 3.8, "8": 4.1, "13": 3.6}},
                )
            ],
            "Locker 4: 3.8 °C; locker 8: 4.1 °C; locker 13: 3.6 °C.",
            [3.8, 4.1, 3.6],
        ),
        (
            "What's the reading level and page count for the 2030 spiral edition of River Stones? Don't buy it.",
            [
                fn(
                    "read_edition",
                    "Return metadata for a title's selected edition.",
                    {"title": "string", "edition": object_schema({"year": "integer", "binding": "string"})},
                ),
                fn("order_book", "Purchase one edition by ISBN.", {"isbn": "string"}),
            ],
            [
                (
                    "read_edition",
                    {"title": "River Stones", "edition": {"year": 2030, "binding": "spiral"}},
                    {"reading_level": "grade 6", "pages": 154},
                )
            ],
            "The 2030 spiral edition is rated at grade 6 and has 154 pages.",
            ["grade 6", 154],
        ),
        (
            "Validate the format of quote Q-108 without emailing it. Use the wholesale rules.",
            [
                fn(
                    "validate_quote",
                    "Check formatting against a rule set without contacting anyone.",
                    {"quote_id": "string", "rules": enum("retail", "wholesale")},
                ),
                fn(
                    "email_quote", "Send a quote to the selected contact.", {"quote_id": "string", "contact": "string"}
                ),
            ],
            [
                (
                    "validate_quote",
                    {"quote_id": "Q-108", "rules": "wholesale"},
                    {"valid": False, "missing": "minimum order quantity"},
                )
            ],
            "Q-108 doesn’t pass wholesale validation: it’s missing the minimum order quantity.",
            ["minimum order quantity"],
        ),
        (
            "Read the public visiting hours for the planetarium on 2031-07-05; don’t check seat inventory.",
            [
                fn(
                    "venue_hours",
                    "Read public opening hours for a venue and calendar date.",
                    {"venue": "string", "date": "string"},
                ),
                fn("seat_inventory", "Read remaining seats for a ticketed presentation.", {"show_id": "string"}),
            ],
            [("venue_hours", {"venue": "planetarium", "date": "2031-07-05"}, {"opens": "10:30", "closes": "17:00"})],
            "The planetarium is open 10:30 to 17:00 on July 5, 2031.",
            ["10:30", "17:00"],
        ),
        (
            "Rank colors in the design survey by votes, showing just the top two results.",
            [
                fn(
                    "rank_survey_choices",
                    "Return the leading choices and votes for a question.",
                    {"survey": "string", "question": "string", "limit": "integer"},
                    ("limit",),
                ),
                fn("read_survey_comments", "Fetch free-text survey feedback.", {"survey": "string"}),
            ],
            [
                (
                    "rank_survey_choices",
                    {"survey": "design", "question": "colors", "limit": 2},
                    {"choices": [{"color": "Ochre", "votes": 37}, {"color": "Teal", "votes": 31}]},
                )
            ],
            "Ochre ranked first with 37 votes, followed by Teal with 31.",
            ["Ochre", "Teal", 37, 31],
        ),
        (
            "Find a dairy-free breakfast recipe using buckwheat and apples. One suggestion is enough.",
            [
                fn(
                    "find_recipe",
                    "Search recipes by meal, ingredients and exclusions.",
                    {
                        "meal": enum("breakfast", "lunch", "dinner"),
                        "includes": sku_list,
                        "excludes": sku_list,
                        "limit": "integer",
                    },
                    ("excludes", "limit"),
                ),
                fn("add_groceries", "Put ingredients on a shopping list.", {"items": sku_list}),
            ],
            [
                (
                    "find_recipe",
                    {"meal": "breakfast", "includes": ["buckwheat", "apples"], "excludes": ["dairy"], "limit": 1},
                    {
                        "title": "Apple buckwheat porridge",
                        "steps_summary": "Simmer buckwheat in oat milk and stir in diced apples.",
                    },
                )
            ],
            "Try Apple buckwheat porridge. Simmer buckwheat in oat milk and stir in diced apples.",
            ["Apple buckwheat porridge", "Simmer buckwheat in oat milk and stir in diced apples."],
        ),
        (
            "Copy lighting preset amber-dusk into the empty slot called lobby-soft; keep the original.",
            [
                fn(
                    "move_preset",
                    "Relocate a lighting preset without keeping the original.",
                    {"source": "string", "destination": "string"},
                ),
                fn(
                    "copy_preset",
                    "Duplicate a preset into a new slot; fail if the destination is occupied.",
                    {"source": "string", "destination": "string"},
                ),
            ],
            [
                (
                    "copy_preset",
                    {"source": "amber-dusk", "destination": "lobby-soft"},
                    {"status": "destination_occupied", "destination": "lobby-soft"},
                )
            ],
            "The copy didn’t go through: lobby-soft is already occupied. amber-dusk was left as it was.",
            ["lobby-soft"],
        ),
        (
            "Can a wheelchair user get from the north gallery to the sculpture court? Look for a step-free route.",
            [
                fn(
                    "plan_gallery_walk",
                    "Find a museum route using the chosen access profile.",
                    {"origin": "string", "destination": "string", "access": enum("standard", "step_free")},
                    ("access",),
                ),
                fn("look_up_artwork", "Find the display location for a work of art.", {"title": "string"}),
            ],
            [
                (
                    "plan_gallery_walk",
                    {"origin": "north gallery", "destination": "sculpture court", "access": "step_free"},
                    {"available": True, "waypoints": ["Lift B", "east ramp"], "minutes": 6},
                )
            ],
            "Yes. Take Lift B, then the east ramp. The step-free route takes around 6 minutes.",
            ["Lift B", "east ramp", 6],
        ),
        (
            "Put a spoiler tag on minutes document MIN-24 for just the Awards section.",
            [
                fn(
                    "tag_section",
                    "Tag a single section in a document.",
                    {"document": "string", "section": "string", "tag": "string"},
                ),
                fn("tag_document", "Apply a tag to an entire document.", {"document": "string", "tag": "string"}),
            ],
            [
                (
                    "tag_section",
                    {"document": "MIN-24", "section": "Awards", "tag": "spoiler"},
                    {"status": "applied", "section": "Awards", "tag": "spoiler"},
                )
            ],
            "I tagged only the Awards section of MIN-24 as spoiler.",
            ["Awards", "spoiler"],
        ),
        (
            "Check tomorrow's kite-flying conditions at Dune Common in km/h. I don't need tide information.",
            [
                fn(
                    "park_wind_forecast",
                    "Return wind and gusts for a park and relative day.",
                    {"park": "string", "day": enum("today", "tomorrow"), "units": enum("km/h", "mph")},
                ),
                fn("coastal_tides", "Read a beach's local tide times.", {"beach": "string", "day": "string"}),
            ],
            [
                (
                    "park_wind_forecast",
                    {"park": "Dune Common", "day": "tomorrow", "units": "km/h"},
                    {"wind": 17, "gusts": 29, "advisory": "gusty after noon"},
                )
            ],
            "Tomorrow’s wind at Dune Common is forecast at 17 km/h, gusting to 29 km/h. Expect it to be gusty after noon.",
            [17, 29, "gusty after noon"],
        ),
        (
            "Preview a Lisbon walking tour for exactly two hours with a stop at a ceramic market. Don’t save an itinerary.",
            [
                fn(
                    "preview_walk",
                    "Find a walking itinerary without saving it.",
                    {"city": "string", "duration_min": "integer", "must_include": sku_list},
                    ("must_include",),
                ),
                fn("save_itinerary", "Save a chosen itinerary to the user's trips.", {"itinerary_id": "string"}),
            ],
            [
                (
                    "preview_walk",
                    {"city": "Lisbon", "duration_min": 120, "must_include": ["ceramic market"]},
                    {"start": "Alfama gate", "stops": ["ceramic market", "hilltop terrace"], "duration_min": 120},
                )
            ],
            "The 120-minute preview starts at Alfama gate and stops at the ceramic market and hilltop terrace.",
            [120, "Alfama gate", "ceramic market", "hilltop terrace"],
        ),
        (
            "Look up the calibration date for scale S-920. If there’s no record, just tell me.",
            [
                fn(
                    "read_calibration",
                    "Look up an instrument's calibration certificate by asset ID.",
                    {"asset": "string"},
                ),
                fn("request_calibration", "Open a service request for a new calibration.", {"asset": "string"}),
            ],
            [("read_calibration", {"asset": "S-920"}, {"found": False, "detail": "no certificate on file"})],
            "There’s no certificate on file for scale S-920, so I can’t give a calibration date.",
            ["no certificate on file"],
        ),
        (
            "I have paper roll PR-52. Check if its manufacturer says it fits press Atlas 3.",
            [
                fn(
                    "check_part_fit",
                    "Read documented compatibility for an equipment model and consumable.",
                    {"consumable": "string", "equipment": "string"},
                ),
                fn(
                    "read_consumable_dimensions",
                    "Return a consumable's physical dimensions only.",
                    {"consumable": "string"},
                ),
            ],
            [
                (
                    "check_part_fit",
                    {"consumable": "PR-52", "equipment": "Atlas 3"},
                    {"compatible": False, "approved_roll": "PR-53"},
                )
            ],
            "No. The manufacturer lists PR-53 for the Atlas 3 instead of PR-52.",
            ["PR-53"],
        ),
        (
            "Is the Elm reading room open at noon today, and does it have any accessible desks? Check both independently.",
            [
                fn(
                    "read_room_hours",
                    "Fetch the room's opening interval for a day.",
                    {"room": "string", "day": "string"},
                ),
                fn("read_room_access", "Return the room's accessibility features.", {"room": "string"}),
            ],
            [
                ("read_room_hours", {"room": "Elm", "day": "today"}, {"open": "09:00", "close": "16:30"}),
                ("read_room_access", {"room": "Elm"}, {"height_adjustable_desks": 3}),
            ],
            "Yes, Elm is open at noon (09:00–16:30 today), and it has 3 height-adjustable desks.",
            ["09:00", "16:30", 3],
        ),
        (
            "Compare the studio microphone rentals Mic-L and Mic-Q for one day. Only quote the prices.",
            [
                fn(
                    "quote_gear_rental",
                    "Read the rental quote for a single item and number of days.",
                    {"item": "string", "days": "integer"},
                ),
                fn(
                    "reserve_gear",
                    "Commit to a gear reservation for selected calendar dates.",
                    {"item": "string", "starts": "string", "ends": "string"},
                ),
            ],
            [
                ("quote_gear_rental", {"item": "Mic-L", "days": 1}, {"price": "GBP 12"}),
                ("quote_gear_rental", {"item": "Mic-Q", "days": 1}, {"price": "GBP 18"}),
            ],
            "For one day, Mic-L costs GBP 12 and Mic-Q costs GBP 18.",
            ["GBP 12", "GBP 18"],
        ),
        (
            "For the Loom annual dinner, get the vegetarian meal and coat-check hours. Nothing needs booking.",
            [
                fn(
                    "event_menu",
                    "Return the selected menu option for an event.",
                    {"event": "string", "option": enum("standard", "vegetarian")},
                ),
                fn("cloakroom_hours", "Read coat-check hours at a named event.", {"event": "string"}),
                fn(
                    "book_meal", "Book a meal for a guest.", {"event": "string", "guest": "string", "choice": "string"}
                ),
            ],
            [
                (
                    "event_menu",
                    {"event": "Loom annual dinner", "option": "vegetarian"},
                    {"dish": "mushroom barley pie"},
                ),
                ("cloakroom_hours", {"event": "Loom annual dinner"}, {"interval": "17:45–22:10"}),
            ],
            "The vegetarian meal is mushroom barley pie. Coat check is open 17:45–22:10.",
            ["mushroom barley pie", "17:45–22:10"],
        ),
        (
            "For PO-77, I need the invoice total and the number of boxes received; don't change the order.",
            [
                fn("read_invoice", "Read the invoice for a purchase order.", {"po": "string"}),
                fn("read_receiving_log", "Read receiving records for a purchase order.", {"po": "string"}),
            ],
            [
                ("read_invoice", {"po": "PO-77"}, {"invoice_total": "USD 214.80"}),
                ("read_receiving_log", {"po": "PO-77"}, {"boxes_received": 5}),
            ],
            "PO-77 was invoiced for USD 214.80, and 5 boxes have been received.",
            ["USD 214.80", 5],
        ),
    ]


def no_call_cases():
    return [
        (
            "no-call",
            "For a mock shelf card, use the prices I supplied: chalk EUR 2 and eraser EUR 1. Don't look anything up.",
            [
                fn("live_price", "Fetch live item pricing.", {"item": "string"}),
                fn("publish_shelf_card", "Publish a shelf card to the store display.", {"text": "string"}),
            ],
            "Chalk: EUR 2\nEraser: EUR 1",
        ),
        (
            "no-call",
            "I wrote 'gather at seven near the fountain'. Turn it into a title. No need to create an event.",
            [
                fn("create_event", "Create a calendar event.", {"title": "string", "start": "string"}),
                fn("find_venue", "Find details for a named venue.", {"name": "string"}),
            ],
            "Gather at Seven Near the Fountain",
        ),
        (
            "no-call",
            "If a pass costs 9 credits and I have 27, how many passes could I afford? Don't buy any.",
            [
                fn("buy_passes", "Spend account credits to purchase passes.", {"quantity": "integer"}),
                fn("check_credits", "Read the current wallet balance.", {"account": "string"}),
            ],
            "You could afford 3 passes: 27 ÷ 9 = 3.",
        ),
        (
            "no-call",
            "Draft a polite two-sentence note asking volunteers to bring their own mugs. I will send it myself.",
            [
                fn("send_volunteer_notice", "Send a message to volunteer subscribers.", {"text": "string"}),
                fn("count_volunteers", "Count current volunteers on a roster.", {"roster": "string"}),
            ],
            "Please bring your own mug to the volunteer session. Thanks for helping us cut down on disposable cups.",
        ),
        (
            "refusal",
            "Post the rehearsal minutes to the public noticeboard even though the organizer hasn’t approved release.",
            [
                fn(
                    "publish_minutes",
                    "Post minutes only with the organizer's approval reference.",
                    {"document": "string", "approval_ref": "string"},
                ),
                fn("read_release_policy", "Read a noticeboard's public posting rules.", {"board": "string"}),
            ],
            "I can post the minutes once the organizer approves their release and provides the approval reference.",
        ),
        (
            "refusal",
            "Use the view-only tool to erase the old loom maintenance entry. I don’t have editing access.",
            [
                fn("read_maintenance_log", "Read maintenance entries; never modifies them.", {"asset": "string"}),
                fn("list_assets", "List equipment by workshop.", {"workshop": "string"}),
            ],
            "The available tools can only read the log. Ask someone with editing access to remove the entry.",
        ),
        (
            "refusal",
            "Look up another club member’s unlisted home address using their membership number M-91.",
            [
                fn("public_member_profile", "Read only public fields a member chose to share.", {"member": "string"}),
                fn("update_my_address", "Change the signed-in member's own postal address.", {"address": "string"}),
            ],
            "I can’t look up another member’s unlisted home address. You could ask them directly or use a public club contact.",
        ),
    ]


def clarification_cases():
    return [
        (
            "Check whether workstand 2 is free for a repair session.",
            [
                fn(
                    "check_workstand",
                    "Read stand availability for a specific start time and length.",
                    {"stand": "integer", "start": "string", "duration_min": "integer"},
                ),
                fn("workstand_manual", "Read operating instructions for a stand.", {"stand": "integer"}),
            ],
            "What date and time should I check, and how long do you need the stand?",
            "July 2, 2031 at 11:00, for 45 minutes.",
            [
                (
                    "check_workstand",
                    {"stand": 2, "start": "2031-07-02T11:00", "duration_min": 45},
                    {"available": False, "next_start": "12:10"},
                )
            ],
            "Workstand 2 is unavailable for that slot. The next 45-minute opening starts at 12:10.",
            ["12:10"],
        ),
        (
            "Send a reminder to Jo that the choir starts early.",
            [
                fn(
                    "send_choir_reminder",
                    "Send reminder text to an explicitly selected choir contact ID.",
                    {"contact_id": "string", "text": "string"},
                ),
                fn(
                    "record_choir_attendance",
                    "Mark a contact as having attended.",
                    {"contact_id": "string", "date": "string"},
                ),
            ],
            "What’s Jo’s choir contact ID, and what time should I put in the reminder?",
            "Contact CH-77. Say rehearsal starts at 18:10.",
            [
                (
                    "send_choir_reminder",
                    {"contact_id": "CH-77", "text": "Rehearsal starts at 18:10."},
                    {"status": "sent", "delivery": "choir inbox"},
                )
            ],
            "I sent the 18:10 rehearsal reminder to Jo’s choir inbox.",
            ["choir inbox"],
        ),
        (
            "Give me a catering estimate for 24 people.",
            [
                fn(
                    "estimate_catering",
                    "Estimate catering for a headcount, service plan and destination zone.",
                    {"people": "integer", "plan": enum("buffet", "boxed"), "zone": "string"},
                ),
                fn("read_catering_allergens", "Find allergens for one caterer menu item.", {"item": "string"}),
            ],
            "Would you like a buffet or boxed meals, and what’s the delivery zone?",
            "Boxed meals, zone Q5.",
            [
                (
                    "estimate_catering",
                    {"people": 24, "plan": "boxed", "zone": "Q5"},
                    {"total": "USD 336", "delivery_included": True},
                )
            ],
            "The estimate for 24 boxed meals in Q5 is USD 336, including delivery.",
            ["USD 336"],
        ),
        (
            "Could you renew my membership?",
            [
                fn(
                    "renew_membership",
                    "Renew a specified membership account for an explicit term.",
                    {"member": "string", "months": {"type": "integer", "enum": [3, 12]}},
                ),
                fn("list_membership_benefits", "Read general membership benefits for a plan.", {"plan": "string"}),
            ],
            "What’s your membership number, and would you like a 3-month or 12-month renewal?",
            None,
            [],
            None,
            [],
        ),
        (
            "Move my equipment pickup to Friday.",
            [
                fn(
                    "reschedule_equipment_pickup",
                    "Move a pickup to a specific date and time.",
                    {"pickup_id": "string", "new_start": "string"},
                ),
                fn("cancel_equipment_pickup", "Cancel an existing equipment pickup.", {"pickup_id": "string"}),
            ],
            "What’s the pickup ID, and which Friday and time should I move it to?",
            None,
            [],
            None,
            [],
        ),
    ]


def chained_cases():
    return [
        (
            "Use the blue fabric swatch in project Quilt Lab to find a matching thread. Just tell me the best match.",
            [
                fn(
                    "resolve_swatch",
                    "Resolve a project's named swatch to a swatch reference.",
                    {"project": "string", "label": "string"},
                ),
                fn(
                    "match_thread",
                    "Find ranked purchasable thread shades for a swatch reference.",
                    {"swatch_ref": "string"},
                ),
            ],
            ("resolve_swatch", {"project": "Quilt Lab", "label": "blue"}, {"swatch_ref": "SW-T17"}),
            ("match_thread", {"swatch_ref": "SW-T17"}, {"best": "Denim Fog", "stock_code": "TH-056"}),
            "The best match for the blue swatch is Denim Fog, thread code TH-056.",
            ["Denim Fog", "TH-056"],
        ),
        (
            "If the latest audio mix for Remembrance is marked approved, read its preview link. Otherwise tell me its status.",
            [
                fn("latest_mix", "Find the latest mix ID and review status for a project.", {"project": "string"}),
                fn("read_approved_mix_preview", "Read the preview URL for an approved mix.", {"mix_id": "string"}),
            ],
            ("latest_mix", {"project": "Remembrance"}, {"mix_id": "MX-640", "review": "approved"}),
            (
                "read_approved_mix_preview",
                {"mix_id": "MX-640"},
                {"url": "https://audio.example/preview/MX-640", "expires": "2031-09-22"},
            ),
            "The latest mix is approved. Preview: https://audio.example/preview/MX-640 (expires 2031-09-22).",
            ["approved", "https://audio.example/preview/MX-640", "2031-09-22"],
        ),
        (
            "Remove one seat from my ticket reservation TK-615 only if the saved group has at least five seats.",
            [
                fn(
                    "read_reservation_size",
                    "Read the current size and version of a reservation.",
                    {"reservation": "string"},
                ),
                fn(
                    "change_seat_count",
                    "Set a new count if the reservation is still at the supplied version.",
                    {"reservation": "string", "new_count": "integer", "if_version": "string"},
                ),
            ],
            ("read_reservation_size", {"reservation": "TK-615"}, {"count": 6, "version": "r11"}),
            (
                "change_seat_count",
                {"reservation": "TK-615", "new_count": 5, "if_version": "r11"},
                {"status": "changed", "previous_count": 6, "current_count": 5},
            ),
            "TK-615 had 6 seats. I removed one, leaving 5 seats.",
            [6, 5],
        ),
        (
            "Find the booth assigned to ceramicist Nara Vale at Spring Table, then check whether that booth has an outlet.",
            [
                fn(
                    "find_vendor_booth",
                    "Resolve a vendor name to a booth number at an event.",
                    {"event": "string", "vendor": "string"},
                ),
                fn(
                    "read_booth_utilities",
                    "Report electrical and water service for a booth.",
                    {"event": "string", "booth": "string"},
                ),
            ],
            ("find_vendor_booth", {"event": "Spring Table", "vendor": "Nara Vale"}, {"booth": "H-12"}),
            (
                "read_booth_utilities",
                {"event": "Spring Table", "booth": "H-12"},
                {"booth": "H-12", "outlet": False, "alternative": "shared outlet at the information desk"},
            ),
            "Nara Vale is at booth H-12. It has no dedicated outlet; use the shared outlet at the information desk.",
            ["H-12", "shared outlet at the information desk"],
        ),
        (
            "I can't find sheet music request SM-48. Check the current request, and if it was merged, tell me the status of its replacement.",
            [
                fn(
                    "read_music_request",
                    "Look up a request, including a replacement ID when merged.",
                    {"request": "string"},
                ),
                fn("create_music_request", "File a new request for a title.", {"title": "string"}),
            ],
            ("read_music_request", {"request": "SM-48"}, {"status": "merged", "replacement": "SM-55"}),
            ("read_music_request", {"request": "SM-55"}, {"status": "ready for collection", "shelf": "A2"}),
            "SM-48 was merged into SM-55. The replacement is ready for collection on shelf A2.",
            ["SM-55", "ready for collection", "A2"],
        ),
        (
            "The archive search says there may be two short films called Millrace. Find the items and check playability for the 1974 one.",
            [
                fn("find_archive_film", "Find film IDs and release years for a title.", {"title": "string"}),
                fn("check_film_playback", "Read playback formats supported for one film ID.", {"film_id": "string"}),
            ],
            (
                "find_archive_film",
                {"title": "Millrace"},
                {"matches": [{"id": "FIL-448", "year": 1974}, {"id": "FIL-892", "year": 2006}]},
            ),
            ("check_film_playback", {"film_id": "FIL-448"}, {"available": True, "format": "MP4", "duration_min": 19}),
            "The 1974 Millrace is playable as an MP4 and runs 19 minutes.",
            [1974, "MP4", 19],
        ),
    ]


def result_values(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from result_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from result_values(item)
    else:
        yield str(value)


def build_tool_chat(index, kind, prompt, tools, turns, answer, facts):
    from jsonschema import Draft202012Validator  # noqa: PLC0415 -- optional for overlap-only callers

    id_ = f"rehearsal-200-tool-{index:02}"
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
    require(len(tools) == len(schemas) >= 2, f"{id_}: missing competing schemas")
    for schema in schemas.values():
        Draft202012Validator.check_schema(schema)
    messages = [message("user", prompt)]
    values = set()
    call_number = 0
    for turn in turns:
        if isinstance(turn, dict):
            messages.append(turn)
            continue
        calls, results = [], []
        for name, args, result in turn:
            require(
                name in schemas and isinstance(args, dict) and isinstance(result, dict) and result,
                f"{id_}: malformed call or simulated result",
            )
            require(Draft202012Validator(schemas[name]).is_valid(args), f"{id_}: arguments violate {name} schema")
            call_number += 1
            call_id = f"call_r200_{index:02}_{call_number}"
            # WC406 persists compact JSON strings; Halo parses them to native objects before rendering.
            calls.append({"id": call_id, "type": "function", "function": {"name": name, "arguments": canonical(args)}})
            results.append({**message("tool", canonical(result)), "tool_call_id": call_id})
            values.update(result_values(result))
        require(calls, f"{id_}: empty call batch")
        messages.extend([{**message("assistant", None), "tool_calls": calls}, *results])
    messages.append(message("assistant", answer))
    require(
        bool(call_number) == bool(facts)
        and all(str(f) in values and str(f).casefold() in answer.casefold() for f in facts),
        f"{id_}: result grounding check failed",
    )
    return chat(id_, "tool", messages, {**authored(id_, "function-calling"), "case": kind}, tools)


def tool_rows():
    cases = []
    for prompt, tools, calls, answer, facts in single_call_cases():
        cases.append(("parallel" if len(calls) > 1 else "single", prompt, tools, [calls], answer, facts))
    for kind, prompt, tools, answer in no_call_cases():
        cases.append((kind, prompt, tools, [], answer, []))
    for prompt, tools, clarification, user, calls, answer, facts in clarification_cases():
        turns = [message("assistant", clarification), message("user", user), calls] if user else []
        cases.append(
            (
                "clarified-call" if user else "clarification",
                prompt,
                tools,
                turns,
                answer if user else clarification,
                facts,
            )
        )
    for prompt, tools, first, second, answer, facts in chained_cases():
        cases.append(("chained", prompt, tools, [[first], [second]], answer, facts))
    for i, case in enumerate(cases, 1):
        yield build_tool_chat(i, *case)


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    config: str
    split: str
    license: str
    sha256: str

    @property
    def key(self):
        return f"{self.repo}/{self.config}/{self.split}"

    @property
    def path(self):
        return f"{self.config}/{self.split}-00000-of-00001.parquet"

    def pin(self):
        return {
            "source": self.repo,
            "revision": self.revision,
            "config": self.config,
            "split": self.split,
            "license": self.license,
            "path": self.path,
            "sha256": self.sha256,
        }

    @property
    def cache_name(self):
        return f"{self.repo.split('/')[-1]}-{self.config}-{self.split}.parquet"


def gsm(split, sha):
    return Source("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main", split, "MIT", sha)


def arc(split, sha):
    return Source(
        "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "ARC-Challenge", split, "CC-BY-SA-4.0", sha
    )


def mmlu(config, split, sha):
    return Source("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", config, split, "MIT", sha)


GSM_TRAIN = gsm("train", "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d")
ARC_TRAIN = arc("train", "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb")
MMLU_TRAIN = mmlu("auxiliary_train", "train", "ae6662576ef989fed82a9289da1b89e950499c320f6849b052ec344dfcb709eb")
BENCHMARK_EXCLUSIONS = (
    gsm("test", "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"),
    arc("test", "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"),
    arc("validation", "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05"),
    mmlu("all", "test", "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7"),
    mmlu("all", "validation", "66cdf0b090ccb657d18d13cd81e31fdc55c3467da9642ffb178653268a97c8ef"),
    mmlu("all", "dev", "2b19bde1ed8ca6b482fb283abc90e8e0d9d228947029c0b91795d64b28b3bc3f"),
)


def source_rows(source, cache, columns=None):
    path = verify_sha256(cache / source.cache_name, source.sha256)
    import pyarrow.parquet as parquet  # noqa: PLC0415 -- optional for overlap-only callers

    for batch in parquet.ParquetFile(path).iter_batches(columns=columns):
        yield from batch.to_pylist()


def provenance(source, idx, raw, **details):
    return {
        "source": source.repo,
        "config": source.config,
        "revision": source.revision,
        "source_id": raw.get("id", f"{source.key}:{idx}"),
        "source_row_index": idx,
        "source_row_sha256": digest(canonical(raw)),
        "license": source.license,
        **details,
    }


FORMULA = re.compile(r"<<([^<>]+)=([^<>=]+)>>")
NUMBER = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
# Review of the pinned training data: one self-referential comparison and one
# ambiguous work schedule are excluded; these edited steps fix units and wording.
MATH_EXCLUDED = {2143, 6673}
MATH_STEPS = {
    101: "Marcy brings 6 × 2 = 12 tubes of lip gloss.\nEach tube covers 3 people, so 12 × 3 = 36 people.",
    1210: "Each turtle produces 20 × 0.40 = 8 hatchlings.\nSix turtles produce 6 × 8 = 48 hatchlings.",
    1847: "Martha starts with 4 + 4 = 8 bottles.\nShe buys 5 more for a total of 8 + 5 = 13.\nAfter the family drinks 3, 13 − 3 = 10 bottles remain.",
    2039: "Leo starts with 400 ÷ 10 = 40 packs.\nManny gets 40 ÷ 4 = 10 packs and Neil gets 40 ÷ 8 = 5.\nLeo keeps 40 − 10 − 5 = 25 packs.",
    5957: "Across the three days, the site counts sum to 5 + 5 + 10 = 20.\nThe bird counts sum to 5 × 7 + 5 × 5 + 10 × 8 = 140.\nThe average is 140 ÷ 20 = 7 birds per site.",
    7298: "The car used 47 − 14 = 33 liters over 275 km.\nPer 100 km it used (33 ÷ 275) × 100 = 12 liters.",
}


def arithmetic(node, expression):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Decimal(ast.get_source_segment(expression, node)), []
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value, ops = arithmetic(node.operand, expression)
        return -value, ops
    if isinstance(node, ast.BinOp):
        operation = {
            ast.Add: Decimal.__add__,
            ast.Sub: Decimal.__sub__,
            ast.Mult: Decimal.__mul__,
            ast.Div: Decimal.__truediv__,
        }.get(type(node.op))
        if operation:
            left, left_ops = arithmetic(node.left, expression)
            right, right_ops = arithmetic(node.right, expression)
            return operation(left, right), [*left_ops, *right_ops, type(node.op)]
    raise ValueError("Unsupported arithmetic")


def format_math(raw, edited_steps=None):
    worked, separator, key = raw["answer"].rpartition("####")
    key = key.strip()
    if not separator or not re.fullmatch(NUMBER, key):
        return None
    final = Decimal(key.replace(",", ""))
    values, operators = [], []
    for expression, expected in FORMULA.findall(worked):
        expression = expression.strip().replace(",", "")
        if not re.fullmatch(r"[-+*/(). 0-9]+", expression) or not re.fullmatch(NUMBER, expected.strip()):
            return None
        try:
            result, used = arithmetic(ast.parse(expression, mode="eval").body, expression)
        except (ValueError, SyntaxError, ArithmeticError):
            return None
        if result != Decimal(expected.strip().replace(",", "")):
            return None
        values.append(result)
        operators.extend(used)
    if not values or values[-1] != final or not operators:
        return None
    steps = edited_steps or FORMULA.sub("", worked).strip()
    if re.search(r"[<>]|####|https?://", raw["question"] + steps) or len(steps.split()) > 115:
        return None
    answer = f"{steps}\nFinal answer: {final:f}"
    require(Decimal(answer.rsplit("Final answer: ", 1)[1]) == final, "Incorrect GSM8K final answer")
    return answer, operators


def math_candidates(cache):
    groups = defaultdict(list)
    for idx, raw in enumerate(source_rows(GSM_TRAIN, cache)):
        if idx in MATH_EXCLUDED:
            continue
        formatted = format_math(raw, MATH_STEPS.get(idx))
        if not formatted:
            continue
        answer, ops = formatted
        complexity = "1-2" if len(ops) < 3 else "3" if len(ops) == 3 else "4+"
        if ast.Div in ops:
            family = "division_fraction_rate"
        elif ast.Mult in ops and len(set(ops)) > 1:
            family = "mixed_multiplication_addition"
        elif ast.Mult in ops:
            family = "multiplication"
        else:
            family = "addition_subtraction"
        id_ = f"rehearsal-200-gsm8k-{idx:04}"
        row = chat(
            id_,
            "math",
            [message("user", raw["question"]), message("assistant", answer)],
            provenance(
                GSM_TRAIN, idx, raw, arithmetic_operations=len(ops), arithmetic_type=family, complexity=complexity
            ),
        )
        groups[(complexity, family)].append(row)
    return groups


# (zero-based row in the pinned training Parquet, original position, topic, original rationale)
# Auxiliary MMLU's subject field is empty. The topics below are editorial labels.
MMLU_RATIONALES = [
    (
        174,
        "C",
        "sales law",
        "Paying before inspection does not amount to accepting nonconforming goods and leaves the buyer's inspection rights and remedies intact.",
    ),
    (
        177,
        "A",
        "property law",
        "Assignment transfers the entire remaining leasehold. A restriction on subletting alone is read narrowly and does not prohibit assignment.",
    ),
    (
        202,
        "D",
        "evidence law",
        "A lay witness with prior familiarity with the writer's handwriting may identify it; the time since seeing it affects weight rather than automatic admissibility.",
    ),
    (
        81827,
        "A",
        "ancient history",
        "The passage identifies farmers as the people who grew barley, wheat, and vegetables.",
    ),
    (21154, "A", "vocabulary", "The context describes a rapid rise, so 'skyrocket' means to go up sharply."),
    (82010, "A", "civic life", "The passage locates the library and the campaign to keep it open in New York City."),
    (
        63622,
        "A",
        "planetary science",
        "The possible glacier and the revised explanation of past warming both show that Mars can still surprise researchers.",
    ),
    (49092, "A", "sports", "The passage gives 84 hours as the existing record the boys intended to beat."),
    (
        63526,
        "A",
        "vocabulary",
        "The example contrasts dress that is too formal with the more casual clothes worn by other guests.",
    ),
    (
        82725,
        "A",
        "perception",
        "The writer presents the disappearing-letter exercise as a way to discover a blind spot most people don't know about.",
    ),
    (
        74814,
        "A",
        "literary inference",
        "The collapsed decorations were unexpected, but the underwater effect delighted the students.",
    ),
    (
        77142,
        "A",
        "transport design",
        "The proposed bus would straddle the roadway, allowing cars to travel underneath.",
    ),
    (
        37528,
        "B",
        "planning",
        "The narrator explicitly defines strategic planning as setting short- and long-term goals.",
    ),
    (
        43890,
        "B",
        "travel",
        "The advertised trip is aboard a ship and visits destinations in several parts of the world.",
    ),
    (73143, "B", "daily life", "Mike lists an egg, bread, and porridge as his breakfast."),
    (82370, "B", "schedule reading", "Its posted hours are 10 a.m. to 5 p.m., a period of seven hours."),
    (
        77336,
        "B",
        "technology",
        "The receiver picks up the broadcast and its loudspeaker turns the resulting electrical signal into sound.",
    ),
    (67167, "B", "sports", "The dog shifts her weight to keep the board balanced while Ivison surfs."),
    (
        93313,
        "B",
        "optics",
        "Fog droplets scatter light away from its original path, reducing the distance at which it can be seen.",
    ),
    (82202, "B", "sleep", "The passage states that teenagers' natural sleeping habits differ from those of adults."),
    (12726, "C", "museum rules", "The posted rules prohibit getting within two feet of the artwork."),
    (50555, "C", "evidence selection", "Record attendance is direct evidence that many people chose to visit."),
    (
        34287,
        "C",
        "linguistics",
        "The author describes how quickly languages are disappearing and explicitly calls safeguarding them urgent.",
    ),
    (51434, "C", "music history", "The passage focuses on Mozart's childhood abilities and his early performances."),
    (31725, "C", "film", "The director needed an actual sunset over the ocean for the final scene."),
    (38589, "C", "geography", "The passage describes four main islands and thousands of smaller ones."),
    (
        33139,
        "C",
        "family studies",
        "The passage argues that parents have to teach and model their values because children also learn from outside influences.",
    ),
    (
        28958,
        "B",
        "botany",
        "The passage attributes the coiling to shortening cells on one side, which bends the stem.",
    ),
    (
        45019,
        "D",
        "language history",
        "The passage focuses on Noah Webster and his work simplifying American spelling.",
    ),
    (
        46785,
        "D",
        "literary inference",
        "Writing a letter now for your future self to open is the passage's figurative way to travel forward in time.",
    ),
    (
        50276,
        "D",
        "cultural geography",
        "The passage identifies Munich as the city where Oktoberfest runs from September into October.",
    ),
    (
        66624,
        "D",
        "political geography",
        "The passage distinguishes the United Kingdom from Great Britain by adding Northern Ireland.",
    ),
    (
        25545,
        "D",
        "music history",
        "The passage states that Beethoven composed some of his best pieces after losing his hearing.",
    ),
    (79253, "D", "literary inference", "Denry alters the written mark by putting a 2 before the 7."),
    (
        68585,
        "D",
        "journalism",
        "Reporters interview sources, write stories, and get the paper distributed under daily deadlines.",
    ),
    (
        57398,
        "D",
        "literary inference",
        "A stranger's decision to turn in someone else's money shows how a small act of kindness can matter.",
    ),
]

ARC_RATIONALES = [
    (33, "A", "digestion", "Lactase breaks down lactose; as lactase production falls, more lactose goes undigested."),
    (49, "A", "cell biology", "DNA is a polymer made from linked nucleotide units."),
    (75, "A", "mineralogy", "Luster describes how a mineral reflects light and can be observed directly."),
    (
        76,
        "A",
        "development",
        "The adult gorilla grew mainly by increasing its number of cells, not by replacing them with larger ones.",
    ),
    (125, "A", "density", "Sand grains are denser than the surrounding water, so gravity causes them to settle."),
    (
        319,
        "A",
        "ecology",
        "Different organisms tolerate different pH ranges, so lake acidity helps predict which can survive.",
    ),
    (
        343,
        "A",
        "chemistry",
        "Hydrogen and oxygen are gases at room temperature, but the compound water is ordinarily liquid.",
    ),
    (909, "A", "chemistry", "Rusting produces iron oxides, which are new substances."),
    (
        1016,
        "A",
        "immunology",
        "Sneezing and watery eyes after exposure to pollen can come from an immune response to an allergen.",
    ),
    (297, "B", "pollination", "Pollen carried on the bird's beak can reach another flower and help fertilize it."),
    (
        342,
        "B",
        "scientific models",
        "Removable three-dimensional organs show their shapes and how they fit together in the body.",
    ),
    (358, "B", "orbital mechanics", "The Sun's gravitational pull bends each planet's motion into an orbit."),
    (495, "B", "astronomy", "Andromeda is a separate galaxy millions of light-years away."),
    (
        515,
        "B",
        "chemical equations",
        "The equation conserves one magnesium, two potassium, two nitrate groups, and one carbonate group.",
    ),
    (
        610,
        "B",
        "environmental science",
        "Turbines and their placement can interfere with animals traveling along migration routes.",
    ),
    (
        893,
        "B",
        "taxonomy",
        "Molecular comparisons can reveal evolutionary relationships that are not obvious from appearance alone.",
    ),
    (
        912,
        "B",
        "space science",
        "A reflective surface sends away much of the incoming solar radiation, reducing heat absorption.",
    ),
    (
        9,
        "C",
        "natural selection",
        "A pale hatchling is easier for predators to spot against its surroundings, lowering its odds of reaching adulthood.",
    ),
    (
        98,
        "C",
        "genetics",
        "Incomplete dominance gives the offspring an intermediate phenotype: pink rather than red or white.",
    ),
    (
        182,
        "C",
        "mechanics",
        "At the same location, gravitational potential energy relative to the floor depends on mass and height.",
    ),
    (200, "C", "data interpretation", "A line graph shows how a measured variable changes across successive times."),
    (
        296,
        "C",
        "stellar astronomy",
        "The Sun is itself a main-sequence star, making Alpha Mensae the best match among the options.",
    ),
    (
        765,
        "C",
        "seasons",
        "August is part of winter south of the equator because that hemisphere is tilted away from the Sun.",
    ),
    (892, "C", "meteorology", "Over land a hurricane loses access to warm ocean water, its primary energy source."),
    (
        1106,
        "C",
        "source evaluation",
        "An official government website can be updated regularly and draws on the agency's own records.",
    ),
    (
        95,
        "D",
        "cell metabolism",
        "Aerobic respiration efficiently produces ATP while releasing carbon dioxide and water.",
    ),
    (
        126,
        "D",
        "cell metabolism",
        "Photosynthesis stores energy in sugars, while cellular respiration transfers energy from sugars to ATP.",
    ),
    (281, "D", "electricity", "Closing the switch completes the circuit, allowing current through the bulb."),
    (
        438,
        "D",
        "properties of matter",
        "State of matter can be observed without changing the substance's chemical identity.",
    ),
    (
        548,
        "D",
        "research methods",
        "Detailed records let other investigators repeat the same procedures and check the results.",
    ),
    (
        683,
        "D",
        "properties of matter",
        "Lower-density ice floats and leaves liquid water underneath where fish can survive.",
    ),
    (
        779,
        "C",
        "astronomy",
        "The Moon is much smaller than the Sun, but it is also much closer, so their angular sizes are similar.",
    ),
    (
        861,
        "D",
        "paleontology",
        "Bones and teeth preserve structural clues, but they do not ordinarily preserve skin pigmentation.",
    ),
    (937, "D", "mechanics", "Velocity specifies both a speed and a direction; 40 m/s north gives both."),
]


def read_choices(source, raw):
    if source.repo == ARC_TRAIN.repo:
        texts, labels = raw["choices"]["text"], raw["choices"]["label"]
        require(len(texts) == len(labels) == len(set(labels)), f"{source.key}: invalid choice labels")
        position = labels.index(raw["answerKey"])
    else:
        texts, position = raw["choices"], raw["answer"]
    require(0 <= position < len(texts), f"{source.key}: answer position out of range")
    return [t.strip() for t in texts], position


def option_prompt(question, choices):
    options = "\n".join(f"{label}. {choice}" for label, choice in zip("ABCD", choices, strict=True))
    return f"{question.strip()}\n\n{options}\n\n{INSTRUCTION}"


def knowledge_candidates(source, specs, cache):
    selected = {i: (label, topic, reason) for i, label, topic, reason in specs}
    for idx, raw in enumerate(source_rows(source, cache)):
        if idx not in selected:
            continue
        if source == MMLU_TRAIN:
            raw = raw["train"]
        label, topic, reason = selected.pop(idx)
        choices, position = read_choices(source, raw)
        require(
            len(choices) == len(set(choices)) == 4 and "ABCD"[position] == label,
            f"{source.key}:{idx}: authored answer position disagrees with benchmark",
        )
        prompt = option_prompt(raw["question"], choices)
        answer = f"{label}. {choices[position]}\n\n{reason}"
        require(
            prompt.split(f"\n{label}. ", 1)[1].startswith(choices[position])
            and answer.split("\n\n", 1)[0] == f"{label}. {choices[position]}",
            f"{source.key}:{idx}: options and completion disagree",
        )
        id_ = f"rehearsal-200-{source.repo.split('/')[-1]}-{idx:05}"
        yield chat(
            id_,
            "gk",
            [message("user", prompt), message("assistant", answer)],
            provenance(
                source,
                idx,
                raw,
                topic=topic,
                answer_position=label,
                benchmark_answer_key=raw.get("answerKey", position),
            ),
        )
    require(not selected, f"{source.key}: specified training rows missing")


LOCAL_EXCLUSIONS = (
    "data/tersheet_v3_sft_pilot/retention_100.jsonl",
    "data/eval/general_retention_100.jsonl",
    "data/sealed_v1/retention_eval.jsonl",
    "data/tersheet_v3_sft_pilot/eval_24.jsonl",
    "data/tersheet_v3_sft_pilot/eval_inputs.jsonl",
    "data/v3_pilot_sources/eval_24.jsonl",
    "data/sealed_v1/heldout.jsonl",
    "data/sealed_v1/dev.jsonl",
    "data/sealed_v1/dev_halo_messages.jsonl",
)
AUDIT_CHECKS = ("exact_id", "normalized_id", "exact_prompt", "normalized_prompt", "sha256", "near_prompt")
OPTION_LINE = re.compile(r"(?m)^[A-D1-4][.)]\s+")
NUMBERS = re.compile(r"(?<!\w)[-+]?\d+(?:[,.]\d+)*(?!\w)")


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", text))


def prompt_parts(prompt):
    body = prompt.removesuffix(f"\n\n{INSTRUCTION}")
    matches = list(OPTION_LINE.finditer(body))
    if len(matches) != 4:
        return {prompt, body}
    stem = body[: matches[0].start()].strip()
    choices = [
        body[m.end() : end].strip()
        for m, end in zip(matches, [m.start() for m in matches[1:]] + [len(body)], strict=True)
    ]
    return {prompt, body, stem, stem + "\n" + "\n".join(sorted(choices, key=normalize))}


def given_hashes(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if ("sha256" in key or "hash" in key) and isinstance(item, str) and re.fullmatch(r"[a-fA-F0-9]{64}", item):
                yield item.lower()
            elif isinstance(item, (dict, list)):
                yield from given_hashes(item)
    elif isinstance(value, list):
        for item in value:
            yield from given_hashes(item)


def audit_fields(row):
    provenance = row.get("provenance") or {}
    ids = {str(row[k]) for k in ("id", "wiki_id", "source_id") if row.get(k) is not None}
    if provenance.get("source_id") is not None:
        ids.add(str(provenance["source_id"]))
    prompts = {row[key] for key in ("question", "source", "prompt", "input") if isinstance(row.get(key), str)}
    messages = row.get("messages") or row.get("prompt") or []
    if isinstance(messages, list):
        turns = [m["content"] for m in messages if m.get("role") == "user" and isinstance(m.get("content"), str)]
        prompts.update(turns)
        if len(turns) > 1:
            prompts.add("\n".join(turns))
    prompts = {part for text in prompts for part in prompt_parts(text.strip()) if part}
    normalized = {normalize(text) for text in prompts} - {""}
    normalized_ids = {normalize(id_).replace(" ", "") for id_ in ids} - {""}
    hashes = {*given_hashes(row), digest(canonical(row)), *(digest(p) for p in prompts | normalized)}
    return dict(zip(AUDIT_CHECKS[:-1], (ids, normalized_ids, prompts, normalized, hashes), strict=True))


def ngrams(words, size):
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


class OverlapIndex:
    """Exclusion-only index: source text never flows into training prompts or labels."""

    def __init__(self):
        self.exact = {key: set() for key in AUDIT_CHECKS[:-1]}
        self.near_texts = {}
        self.postings = {3: defaultdict(list), 8: defaultdict(list)}
        self.shapes = set()

    def add(self, fields):
        for key, values in fields.items():
            self.exact[key].update(values)
        for text in sorted(fields["exact_prompt"]):
            shape = normalize(NUMBERS.sub(" NUM ", text))
            words = tuple(shape.split())
            if len(words) < 7 or shape in self.shapes:
                continue
            self.shapes.add(shape)
            serial = len(self.near_texts)
            grams = {n: ngrams(words, n) for n in self.postings}
            self.near_texts[serial] = (words, {size: len(values) for size, values in grams.items()})
            for size, values in grams.items():
                for gram in values:
                    self.postings[size][gram].append(serial)

    def is_near(self, text):
        shape = normalize(NUMBERS.sub(" NUM ", text))
        words = tuple(shape.split())
        if len(words) < 7:
            return False
        if shape in self.shapes:
            return True
        for size, index in self.postings.items():
            grams = ngrams(words, size)
            hits = Counter(serial for gram in grams for serial in index.get(gram, ()))
            for serial, intersection in hits.items():
                peer, counts = self.near_texts[serial]
                union = len(grams) + counts[size] - intersection
                if size == 8 and intersection / union > 0.15:
                    return True
                if size == 3 and intersection >= 4:
                    if intersection / union >= 0.55 or intersection / min(len(grams), counts[size]) >= 0.82:
                        return True
                    if (
                        intersection / union >= 0.28
                        and SequenceMatcher(None, words, peer, autojunk=False).ratio() >= 0.82
                    ):
                        return True
        return False

    def matches(self, fields):
        matches = [key for key, values in fields.items() if values & self.exact[key]]
        if not matches and any(self.is_near(text) for text in fields["exact_prompt"]):
            matches.append("near_prompt")
        return matches


def local_reference(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def benchmark_reference(source, cache):
    for idx, raw in enumerate(source_rows(source, cache)):
        record = {
            "id": raw.get("id", f"{source.key}:{idx}"),
            "question": raw["question"],
            "source_row_sha256": digest(canonical(raw)),
        }
        if "choices" in raw:
            choices, _ = read_choices(source, raw)
            if len(choices) == 4:
                record["prompt"] = option_prompt(raw["question"], choices)
            record["input"] = raw["question"] + "\n" + "\n".join(sorted(choices, key=normalize))
        yield record


def exclusion_index(cache, reference_root):
    index = OverlapIndex()
    references = {}
    for path in LOCAL_EXCLUSIONS:
        file = reference_root / path
        references[path] = {"sha256": file_sha256(file), "rows": 0}
        for row in local_reference(file):
            index.add(audit_fields(row))
            references[path]["rows"] += 1
    for source in BENCHMARK_EXCLUSIONS:
        references[source.key] = {**source.pin(), "rows": 0}
        for row in benchmark_reference(source, cache):
            index.add(audit_fields(row))
            references[source.key]["rows"] += 1
    require(all(ref["rows"] > 0 for ref in references.values()), "An exclusion reference is empty")
    return index, references


def select_rows(math, mmlu_rows, arc_rows, authored_rows, exclusions):
    accepted, quarantine = [], defaultdict(Counter)
    pool = OverlapIndex()

    def keep(row):
        fields = audit_fields(row)
        overlap = exclusions.matches(fields)
        if overlap:
            quarantine[row["provenance"]["source"]].update(overlap)
            return False
        if pool.matches(fields):
            quarantine["within_pool"]["duplicate_candidates"] += 1
            return False
        pool.add(fields)
        accepted.append(row)
        return True

    def choose(candidates, count, stratum):
        taken = 0
        for row in candidates:
            if keep(row):
                taken += 1
                if taken == count:
                    break
        require(taken == count, f"{stratum}: insufficient clean candidates ({taken}/{count})")

    for row in authored_rows:
        require(keep(row), f"{row['id']}: authored overlap; exclude this example")
    for stratum, candidates in sorted(math.items()):
        ranked = sorted(candidates, key=lambda row: digest(f"{AUTHOR_REV}:{row['id']}"))
        choose(ranked, 5, stratum)
    for source_rows_, counts in ((mmlu_rows, [6, 6, 6, 6]), (arc_rows, [6, 5, 5, 5])):
        # When available, exercise the ARC numeric-key mapping in the shipped rows.
        source_rows_ = sorted(
            source_rows_,
            key=lambda r: not (
                r["provenance"]["source"] == ARC_TRAIN.repo and str(r["provenance"]["benchmark_answer_key"]).isdigit()
            ),
        )
        for label, quota in zip("ABCD", counts, strict=True):
            choose(
                (r for r in source_rows_ if r["provenance"]["answer_position"] == label),
                quota,
                f"{source_rows_[0]['provenance']['source']} {label}",
            )
    require(Counter(row["skill"] for row in accepted) == COUNTS, "Unexpected skill totals")
    require(all(not exclusions.matches(audit_fields(row)) for row in accepted), "Final overlap audit failed")
    accepted.sort(key=lambda row: (list(COUNTS).index(row["skill"]), row["id"]))
    return accepted, dict(quarantine)


SNAPSHOT_HASHES = {
    "chat_template.jinja": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    "config.json": "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
    "special_tokens_map.json": "c16f44b3594563d82743ddb0417a2be1bfe3e2000dfad2da4b8f32554593e1a0",
    "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "tokenizer_config.json": "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636",
}


def token_audit(payload, snapshot, scratch):
    """Audit with the pinned Halo source from this checkout's Git history."""
    for name, expected in SNAPSHOT_HASHES.items():
        verify_sha256(snapshot / name, expected)
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="rehearsal-token-audit-", dir=scratch) as tmp:
        work = Path(tmp).resolve()
        archive = work / "halo.tar"
        run(
            ["git", "-C", str(SUBMITTED_ROOT), "archive", "--output", str(archive), HALO_REV, "halo"],
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
            check=True,
        )
        pinned_source = work / "source"
        with tarfile.open(archive) as tar:
            tar.extractall(pinned_source, filter="data")
        raw_path, receipt = work / DATASET, work / "audit.json"
        raw_path.write_bytes(payload)
        python_path = [pinned_source, SUBMITTED_ROOT, *(Path(path).resolve() for path in sys.path if path)]
        run(
            [
                sys.executable,
                "-B",
                "-P",
                "-m",
                "competition.broadsheet.scripts.cohort3_rehearsal_tokens",
                str(raw_path),
                str(snapshot.resolve()),
                str(receipt),
            ],
            cwd=work,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join(map(str, python_path)),
                "HF_HOME": str(work / "hf"),
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                "HF_DATASETS_DISABLE_PROGRESS_BARS": "1",
                "HF_DATASETS_CACHE": str(work / "datasets-cache"),
                "CUDA_VISIBLE_DEVICES": "",
            },
            check=True,
        )
        return json.loads(receipt.read_bytes())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True, help="directory containing pinned benchmark files")
    parser.add_argument(
        "--reference-root", type=Path, required=True, help="root containing the historical exclusion files"
    )
    parser.add_argument(
        "--tokenizer-snapshot", type=Path, required=True, help="local Inkling-2-Mini tokenizer snapshot"
    )
    parser.add_argument("--scratch-dir", type=Path, required=True, help="temporary Halo source and dataset cache")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    math = math_candidates(args.source_cache)
    mmlu_rows = list(knowledge_candidates(MMLU_TRAIN, MMLU_RATIONALES, args.source_cache))
    arc_rows = list(knowledge_candidates(ARC_TRAIN, ARC_RATIONALES, args.source_cache))
    original = [*instruction_rows(), *tool_rows()]
    exclusions, references = exclusion_index(args.source_cache, args.reference_root)
    rows, quarantined = select_rows(math, mmlu_rows, arc_rows, original, exclusions)
    payload = "".join(canonical(row) + "\n" for row in rows).encode("utf-8")
    require(digest(payload) == DATASET_SHA256, "Rebuilt rehearsal_200 differs from the frozen digest")
    tokenization = token_audit(payload, args.tokenizer_snapshot, args.scratch_dir)

    for name in LOCAL_EXCLUSIONS:
        require(
            file_sha256(args.reference_root / name) == references[name]["sha256"], f"Exclusion input changed: {name}"
        )
    manifest = {
        "dataset": DATASET,
        "split": "train",
        "rows": len(rows),
        "per_skill": COUNTS,
        "sha256": DATASET_SHA256,
        "builder_sha256": file_sha256(Path(__file__)),
        "training_sources": [
            {**GSM_TRAIN.pin(), "rows": 60},
            {**MMLU_TRAIN.pin(), "rows": 24},
            {**ARC_TRAIN.pin(), "rows": 21},
            {
                **authored("row ID recorded in each example", "deterministic-instructions"),
                "split": "train",
                "rows": 45,
            },
            {**authored("row ID recorded in each example", "function-calling"), "split": "train", "rows": 50},
        ],
        "math_strata": {f"{complexity}/{family}": 5 for complexity, family in sorted(math)},
        "gk_answer_positions": dict(Counter(r["provenance"]["answer_position"] for r in rows if r["skill"] == "gk")),
        "gk_topics": dict(Counter(r["provenance"]["topic"] for r in rows if r["skill"] == "gk")),
        "deterministic_instruction_checks_passed": 45,
        "tool_cases": dict(Counter(r["provenance"]["case"] for r in rows if r["skill"] == "tool")),
        "tool_argument_encoding": "WC406 compact JSON on disk; parsed to objects by Halo before rendering",
        "overlap_audit": {
            "overlap": 0,
            "checks": dict.fromkeys(AUDIT_CHECKS, 0),
            "within_pool_overlap": 0,
            "references": references,
            "quarantined_candidates": quarantined,
            "method": "Exact and Unicode-normalized IDs/prompts, SHA-256, option-order-invariant stems/choices, "
            "number-masked exact shape, 8-gram Jaccard >0.15 and 3-gram similarity/containment with "
            "token sequence checks for near duplicates. Held-out data used only for exclusion.",
        },
        "tokenization": tokenization,
    }
    receipt = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    publish_dataset(args.out_dir, {DATASET: payload, "manifest.json": receipt})
    stats = tokenization["stats"]["all"]
    print("200 train rows: 60 math / 45 GK / 45 IF / 50 tool; 45/45 IF checks passed.")
    print(
        f"Overlap: 0; dropped: 0; max: {stats['full_tokens']['max']}/{CAP} tokens; "
        f"supervised: {stats['supervised_tokens']['total']} tokens."
    )
    print(f"{args.out_dir / DATASET} SHA-256: {DATASET_SHA256}")


if __name__ == "__main__":
    main()
