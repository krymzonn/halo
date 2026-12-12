"""Editorial decisions on the completed v5 long batch and matched structural controls."""

import re

from competition.broadsheet.generation.r2 import replace_once
from competition.broadsheet.scripts.stage_tersheet_pilot import require

LONG_REASONS = {
    "wp-history-of-geology": "masthead",
    "wp-topoxte": "stela_dimensions_absent_from_excerpt",
    "wp-kolmogorov-complexity": "incorrect_nonexistence_claim_in_uncomputability_proof",
    "wp-arithmetic": "typst_unknown_variable_bq",
    "wp-mills-observatory": "duplicate_section_title_and_transfer_proposal_misdated_as_departure",
    "wp-future-circular-collider": "FCC_hh_outline_misassigns_electron_beam_and_prints_caret_exponents",
    "wp-taup-railway-proposals": "invalid_plot_json_missing_figure_svg",
    "wp-stuttgart-stadtbahn": "unrelated_US_Canada_grid_masthead",
}
EMPTY_HEADINGS = {
    "wp-trams-in-lviv": ("Electricity extends the network", "Why some routes disappeared"),
    "wp-yimbun-railway-tunnel": ("Why extend beyond Yimbun?", "Who carried the financial risk?"),
}
# Additions to the Mills Observatory adaptation (English Wikipedia contributors, CC BY-SA 4.0).
MILLS_NOTES = """* Balgay Hill addressed the practical limits of a public observatory.
  + Trees screen city lights while the site is within reach of Dundee visitors.
  - A gatekeeper supervised evening entry and exit when the gates were locked. Children needed an adult.
  [ Public winter sessions ran on Mondays, Wednesdays and Fridays; booked parties used Tuesdays and Thursdays.
  + By day visitors could look out from the balcony with two Ross turret telescopes.
* Why changing the telescope was contentious
  - The open tube of the Newtonian reflected street lights. Its mounting, however, suited the St Andrews pilot.
  - Removing the Newtonian closed the telescope room to visitors for three years. Small balcony instruments remained available.
  ] The assurance of a permanently mounted instrument for direct observation did not match the photographic pilot completed in 1950.
  + In February 1951 Bruce and Freundlich proposed moving it: street lighting hampered photography and the St Andrews workshops were near the proposed site.
  - The council initially refused; local amateurs objected to university interference with a public institution.
  + The approved arrangement was a mutual loan, at the university’s expense. The old Cooke, although less suited to photography, gave better public views.
* Amateur astronomy extended beyond the dome.
  [ Ford and the Dundee Astronomical Society organized the September 1975 BAA meeting at the university. Patrick Moore’s public lecture on Mars filled the hall.
  [ In June 1972 Moore presented Walter Goodacre’s original lunar observations to the observatory.
  + The Scottish Tourist Board grant supported central heating, balcony resurfacing and the conversion of the lecture room into an audiovisual theatre.
  ] Booked and casual visits continued through the work. Moore formally opened the improved facilities in June 1984.
"""
MILLS_BODY = """    #sec[From a society to a public audience]
    - The Dundee society and Ford organized the BAA’s September 1975 meeting at the university. Patrick Moore’s evening lecture on Mars filled the hall.
    - Three years earlier Moore had presented the observatory with Walter Goodacre’s original manuscript of lunar observations.

"""


def long_winner(key, teacher):
    if key == "wp-kolmogorov-complexity":
        start = teacher.index("#sec[What the decoder already knows]")
        end = teacher.index("#note[Source:", start)
        return teacher[:start] + teacher[end:], "abridged_sft_teacher"
    if key == "wp-mills-observatory":
        notes = replace_once(teacher, "```plot\n", MILLS_NOTES + "```plot\n")
        anchor = "    #sec[Beyond the dome]"
        return replace_once(notes, anchor, MILLS_BODY + anchor), "expanded_sft_teacher"
    return teacher, "sft_teacher"


def layout_reject(key, teacher):
    if key == "wp-zona-austral":
        (figure,) = re.findall(r'#fig\("figure\.svg".*', teacher)
        text = replace_once(teacher, figure, "")
        return replace_once(text, "\n])\n", f"\n], bottom: [\n{figure}\n])\n"), "full_width_bottom_figure"
    headings = [f"#sec[{title}]" for title in EMPTY_HEADINGS[key]]
    require(
        teacher.endswith("\n```") and all(h in teacher for h in headings), "Missing source heading or closing fence"
    )
    return teacher[:-4] + "\n\n" + "\n".join(headings) + "\n```", "trailing_empty_sections"


def factual_reject(teacher, edit):
    notes, sep, typ = teacher.partition("```typst\n")
    require(sep, "Missing printable block")
    return notes + sep + replace_once(typ, edit["before"], edit["after"])
