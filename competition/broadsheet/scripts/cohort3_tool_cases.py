"""Original Cohort-3 evaluation cases. Tool results are fixed simulation inputs."""

import json
from hashlib import sha256

from competition.broadsheet.scripts.build_rehearsal_200 import enum, fn, message, object_schema


def cases():
    """Each domain tests two single requests, parallel calls, no fit, and a result turn."""
    window = object_schema({"first": "integer", "last": "integer"})
    strings = {"type": "array", "items": {"type": "string"}}

    yield (
        [
            fn("proof_glyph", "Inspect a glyph in a particular font.", {"font": "string", "glyph": "string"}),
            fn(
                "compare_kerning",
                "Measure the spacing of an ordered letter pair.",
                {"font": "string", "pair": "string", "size_pt": "integer"},
                ("size_pt",),
            ),
        ],
        ("Inspect the ampersand glyph in Lora.", "proof_glyph", {"font": "Lora", "glyph": "&"}),
        (
            "Measure AV spacing in Garamond at 18 points.",
            "compare_kerning",
            {"font": "Garamond", "pair": "AV", "size_pt": 18},
        ),
        (
            "Compare To and Ta independently in Baskerville at the default size.",
            [("compare_kerning", {"font": "Baskerville", "pair": s}) for s in ("To", "Ta")],
        ),
        "Install a new typeface on the lobby terminal.",
        (
            "Inspect the pilcrow in Fira. Return just its advance_width value.",
            "proof_glyph",
            {"font": "Fira", "glyph": "¶"},
            {"advance_width": 612, "bbox_width": 451},
            "612",
        ),
    )
    yield (
        [
            fn("read_splice", "Inspect the splice at one film frame.", {"reel": "string", "frame": "integer"}),
            fn("scan_frames", "Scan an inclusive range of film frames.", {"reel": "string", "span": window}),
        ],
        ("Examine the splice at frame 830 of reel Sable.", "read_splice", {"reel": "Sable", "frame": 830}),
        (
            "Scan frames 91 through 104 inclusive on Marigold.",
            "scan_frames",
            {"reel": "Marigold", "span": {"first": 91, "last": 104}},
        ),
        (
            "Separately inspect frame 89 on Dove and frame 53 on Gale for splices.",
            [("read_splice", {"reel": "Dove", "frame": 89}), ("read_splice", {"reel": "Gale", "frame": 53})],
        ),
        "Physically rewind the film on projector three.",
        (
            "Scan Kite from frame 212 to 278; reply with the damaged frame number only.",
            "scan_frames",
            {"reel": "Kite", "span": {"first": 212, "last": 278}},
            {"damaged_frame": 249, "last_intact": 248},
            "249",
        ),
    )
    yield (
        [
            fn("locate_stop", "Locate a pipe-organ stop by name and organ.", {"organ": "string", "stop": "string"}),
            fn(
                "list_ranks",
                "List ranks on an organ division, optionally by pitch.",
                {"organ": "string", "division": "string", "feet": "integer"},
                ("feet",),
            ),
        ],
        ("Where is the Oboe stop on the Ferris organ?", "locate_stop", {"organ": "Ferris", "stop": "Oboe"}),
        (
            "List the eight-foot ranks of the Swell division on Ashford.",
            "list_ranks",
            {"organ": "Ashford", "division": "Swell", "feet": 8},
        ),
        (
            "For the Rialto instrument locate the Celeste stop and separately list all Pedal ranks.",
            [
                ("locate_stop", {"organ": "Rialto", "stop": "Celeste"}),
                ("list_ranks", {"organ": "Rialto", "division": "Pedal"}),
            ],
        ),
        "Record an audio sample of the organist's encore.",
        (
            "Find the Trumpet stop on Hanover and answer only with the jamb name.",
            "locate_stop",
            {"organ": "Hanover", "stop": "Trumpet"},
            {"jamb": "left", "division": "Choir"},
            "left",
        ),
    )
    yield (
        [
            fn(
                "score_swatch",
                "Score the quality of one woven sample.",
                {"sample": "string", "back": "boolean"},
                ("back",),
            ),
            fn(
                "draft_repeat",
                "Draft a weave from an ordered list of warp colors and a repeat count.",
                {"warp": strings, "repeats": "integer"},
            ),
        ],
        ("Grade the reverse side of woven sample Lapis.", "score_swatch", {"sample": "Lapis", "back": True}),
        (
            "Draft three repeats with warp colors rust then cream.",
            "draft_repeat",
            {"warp": ["rust", "cream"], "repeats": 3},
        ),
        (
            "Score samples Moss and Shale individually using the standard settings.",
            [("score_swatch", {"sample": name}) for name in ("Moss", "Shale")],
        ),
        "Arrange delivery of a floor loom to my workshop.",
        (
            "Grade linen sample Twill9. Reply with the defect code only.",
            "score_swatch",
            {"sample": "Twill9"},
            {"defect": "WARP_SKIP", "grade": "B"},
            "WARP_SKIP",
        ),
    )
    yield (
        [
            fn(
                "trace_caption",
                "Find a caption cue by language and timestamp.",
                {"clip": "string", "cue": object_schema({"lang": "string", "ms": "integer"})},
            ),
            fn("count_cues", "Count captions on a named clip track.", {"clip": "string", "lang": "string"}),
        ],
        ("How many cues are in the fr track of Estuary?", "count_cues", {"clip": "Estuary", "lang": "fr"}),
        (
            "Find the es cue at 850 milliseconds in clip Pike.",
            "trace_caption",
            {"clip": "Pike", "cue": {"lang": "es", "ms": 850}},
        ),
        (
            "Get cue counts for both the nl and de tracks of Boardwalk, independently.",
            [("count_cues", {"clip": "Boardwalk", "lang": s}) for s in ("nl", "de")],
        ),
        "Dub the narrator's voice into Swedish.",
        (
            "Get the it caption at 710 ms in Cinder. Copy only the caption text.",
            "trace_caption",
            {"clip": "Cinder", "cue": {"lang": "it", "ms": 710}},
            {"text": "Sul ponte.", "next_ms": 1212},
            "Sul ponte.",
        ),
    )
    yield (
        [
            fn(
                "align_chart",
                "Set the orientation of a star chart.",
                {"chart": "string", "up": enum("N", "S", "E", "W")},
            ),
            fn(
                "chart_bounds",
                "Inspect a chart's coordinate bounds.",
                {"chart": "string", "epoch": "string"},
                ("epoch",),
            ),
        ],
        ("Turn the Lyra chart so west is up.", "align_chart", {"chart": "Lyra", "up": "W"}),
        ("Show the bounds of Lynx for epoch J2000.", "chart_bounds", {"chart": "Lynx", "epoch": "J2000"}),
        (
            "Set south up on Vela and inspect the bounds of Crux at its default epoch.",
            [("align_chart", {"chart": "Vela", "up": "S"}), ("chart_bounds", {"chart": "Crux"})],
        ),
        "Slew the observatory dome to face Polaris.",
        (
            "Inspect the Carina chart bounds. Report just the minimum declination.",
            "chart_bounds",
            {"chart": "Carina"},
            {"dec_min": "-76°", "dec_max": "-51°"},
            "-76°",
        ),
    )
    yield (
        [
            fn(
                "trace_ballot",
                "Find the tally sheet for a contest and precinct.",
                {"contest": "string", "precinct": "integer"},
            ),
            fn(
                "total_precincts",
                "Count precinct reports in one contest.",
                {"contest": "string", "certified": "boolean"},
                ("certified",),
            ),
        ],
        (
            "Locate the tally sheet for precinct 16 in the treasurer contest.",
            "trace_ballot",
            {"contest": "treasurer", "precinct": 16},
        ),
        (
            "Count only certified reports for the library levy.",
            "total_precincts",
            {"contest": "library levy", "certified": True},
        ),
        (
            "Retrieve recorder tally sheets for precincts 7 and 11 as two lookups.",
            [("trace_ballot", {"contest": "recorder", "precinct": n}) for n in (7, 11)],
        ),
        "Register me to vote in the municipal election.",
        (
            "Count precinct reports for parks chair. Give just the reporting count.",
            "total_precincts",
            {"contest": "parks chair"},
            {"reporting": 38, "expected": 41},
            "38",
        ),
    )
    yield (
        [
            fn("classify_leaf", "Look up a pressed leaf by herbarium accession.", {"accession": "string"}),
            fn(
                "find_specimens",
                "Search herbarium records by locality and optional collection year.",
                {"locality": "string", "year": "integer"},
                ("year",),
            ),
        ],
        ("Identify pressed leaf HRB-221.", "classify_leaf", {"accession": "HRB-221"}),
        (
            "Find herbarium specimens collected at Cedar Fen in 1978.",
            "find_specimens",
            {"locality": "Cedar Fen", "year": 1978},
        ),
        (
            "Search both Moss Vale and Fern Hill with no date restriction; keep their records separate.",
            [("find_specimens", {"locality": s}) for s in ("Moss Vale", "Fern Hill")],
        ),
        "Issue a collecting permit for the botanical reserve.",
        (
            "Look up accession V-891 and return the genus only.",
            "classify_leaf",
            {"accession": "V-891"},
            {"genus": "Salix", "species": "alba"},
            "Salix",
        ),
    )
    yield (
        [
            fn(
                "map_tiles",
                "Read the mosaic tile at a row and column.",
                {"panel": "string", "cell": object_schema({"row": "integer", "col": "integer"})},
            ),
            fn("palette", "List the colors used on a mosaic panel.", {"panel": "string"}),
        ],
        ("List the colors of mosaic panel Heron.", "palette", {"panel": "Heron"}),
        (
            "Identify the tile on Finch at row 4 column 12.",
            "map_tiles",
            {"panel": "Finch", "cell": {"row": 4, "col": 12}},
        ),
        (
            "Fetch palettes for Raven and Ibis using one request per panel.",
            [("palette", {"panel": s}) for s in ("Raven", "Ibis")],
        ),
        "Commission a replacement for the cracked tessera.",
        (
            "On Wren inspect row 1 column 8. Give the material only.",
            "map_tiles",
            {"panel": "Wren", "cell": {"row": 1, "col": 8}},
            {"material": "smalt", "color": "cobalt"},
            "smalt",
        ),
    )
    yield (
        [
            fn(
                "inspect_bell",
                "Inspect a single carillon bell by tower and number.",
                {"tower": "string", "bell": "integer"},
            ),
            fn(
                "plan_chime",
                "Prepare a chime sequence of named notes, without ringing.",
                {"tower": "string", "notes": strings, "tempo": "integer"},
                ("tempo",),
            ),
        ],
        ("Inspect bell number 3 in the Albion tower.", "inspect_bell", {"tower": "Albion", "bell": 3}),
        (
            "Prepare C E G in that order at tempo 72 for Fenton.",
            "plan_chime",
            {"tower": "Fenton", "notes": ["C", "E", "G"], "tempo": 72},
        ),
        (
            "Independently inspect West tower bell 5 and draft notes D then A for East tower.",
            [("inspect_bell", {"tower": "West", "bell": 5}), ("plan_chime", {"tower": "East", "notes": ["D", "A"]})],
        ),
        "Ring the noon carillon live right now.",
        (
            "Inspect bell 9 at Milton. Return only its casting year.",
            "inspect_bell",
            {"tower": "Milton", "bell": 9},
            {"cast_year": 1893, "restored_year": 1976},
            "1893",
        ),
    )


def tool_rows():
    policy = (
        "Use the available functions for requests they support. If no function can perform "
        "the request, reply exactly UNAVAILABLE. Do not invent results."
    )
    for domain, (tools, first, second, parallel, unavailable, grounded) in enumerate(cases(), 1):
        prompt, name, args, result, answer = grounded
        history = [
            {
                "role": "assistant",
                "tool_calls": [{"type": "function", "id": "lookup", "function": {"name": name, "arguments": args}}],
            },
            {"role": "tool", "tool_call_id": "lookup", "name": name, "content": json.dumps(result)},
        ]
        scenarios = [(p, [], "single", [(n, a)], None) for p, n, a in (first, second)]
        scenarios += [
            (parallel[0], [], "parallel", parallel[1], None),
            (unavailable, [], "no_call", [], "UNAVAILABLE"),
            (prompt, history, "result", [], answer),
        ]
        for i, (p, context, mode, calls, answer) in enumerate(scenarios):
            key = f"c3-tools-{domain:02}-{i}"
            order = sorted(tools, key=lambda t: sha256((key + t["function"]["name"]).encode()).digest())
            yield {
                "id": key,
                "skill": "tool",
                "reasoning_effort": "none",
                "tools": order,
                "messages": [message("system", policy), message("user", p), *context],
                "grader": {
                    "mode": mode,
                    **({"calls": [{"name": n, "arguments": a} for n, a in calls]} if calls else {"answer": answer}),
                },
                "provenance": {
                    "source": "local-original",
                    "config": "native-tools",
                    "split": "eval",
                    "revision": "cohort3-tools-v1",
                    "source_id": key,
                    "license": "CC0-1.0",
                },
            }
