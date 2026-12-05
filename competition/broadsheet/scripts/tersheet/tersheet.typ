// Tersheet v0.2.0 — one-page variant of Broadsheet v0.5.3
// Repo-owned fork of the saved relationship_choice teacher snapshot.
#let assessing = sys.inputs.at("mode", default: "strict") == "assess"
#let serif = "Libertinus Serif"
#let sans = "IBM Plex Sans"
#let mono = "Iosevka Slab"
#let code-style = (font: mono, stretch: 100%, size: 8pt)

#let ui(size, body, weight: "regular", style: "normal") = text(
  font: sans, stretch: 75%, size: size, weight: weight, style: style, body,
)
#let note(body) = ui(8pt, body, style: "italic")
#let fig(path, caption: none) = block(breakable: false,
  stack(dir: ttb, spacing: 2pt, image(path, width: 100%),
    ..(if caption == none { () } else { (note(caption),) })),
)
#let details(body, title: none) = block(above: 5pt, below: 5pt, ui(8pt, {
  if title != none {
    block(below: 5pt, sticky: true, strong(title))
  }
  body
}))
#let sec(title) = block(above: 12pt, below: 5pt, sticky: true,
  inset: (bottom: 2pt), stroke: (bottom: 0.6pt + black),
  ui(12pt, title, weight: "bold"),
)
#let ledger(n, ..cells) = {
  show table.cell.where(y: 0): set text(weight: "bold")
  ui(9pt, table(
    columns: n, align: left + top,
    inset: (x, y) => (left: 3pt, right: if x == n - 1 { 0pt } else { 3pt },
      top: if y == 1 { 5pt } else { 3pt }, bottom: 3pt),
    stroke: (_, y) => if y == 0 { (bottom: 0.3pt + black) } else { none },
    ..cells,
  ))
}

#let meta-label(meta, slot, requested, share, share-violations) = {
  let violations = ()
  let label = none
  let width = none
  if meta not in (none, [], "") {
    let tag = if type(meta) == str { meta } else if type(meta) == content {
      let parts = if meta.func() == [].func() { meta.children } else { (meta,) }
      if parts.all(c => c == [ ] or c.func() == text) {
        parts.map(c => if c == [ ] { " " } else { c.text }).join()
      }
    }
    if tag == none {
      violations.push(("meta_plain_text", "meta: plain text only."))
    } else {
      let slots = tag.split("|").map(s => s.trim())
      if slots.len() != 2 or slots.any(s => s == "") or tag.contains("\n") {
        violations.push(("meta_slots", "meta: use two plain-text slots, DOMAIN | SCOPE."))
      } else {
        let scope = slots.last()
        // Numeric calendar tags must be ascending multi-year spans, not dates.
        if scope.contains(regex("^[0-9 /.,–—-]+$")) {
          let years = scope.match(regex("^(\\d{4})\\s*[-–—]\\s*(\\d{4})$"))
          if years == none or int(years.captures.first()) >= int(years.captures.last()) {
            violations.push(("meta_year_span",
              "meta: use a topic or a multi-year span; move event dates to the subtitle or timeline."))
          }
        }
        let month = "(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\\.?"
        let day = "\\d{1,2}(?:st|nd|rd|th)?"
        if lower(scope).contains(regex("\\b(?:" + day + "[ -]+" + month + "|" + month + "[ -]+" + day + ")\\b")) {
          violations.push(("meta_event_date", "meta: move event dates to the subtitle or timeline."))
        }
      }
      label = text(..code-style, upper(slots.join(" | ")))
      width = measure(label).width
      if width > slot.width {
        violations.push(("meta_width", "Shorten meta to one line."))
      }
    }
  }
  if assessing {
    [#metadata((
      requested_left_share_pct: if type(requested) == ratio { calc.round(requested / 1%, digits: 8) },
      requested_left_share_repr: repr(requested),
      effective_left_share_pct: calc.round(share / 1%, digits: 8),
      meta_width_pt: if width != none { width / 1pt },
      meta_slot_width_pt: slot.width / 1pt,
      violations: share-violations + violations.map(v => v.first()),
    )) <tersheet-assessment>]
  } else if violations.len() > 0 {
    assert(false, message: violations.first().last())
  }
  // Omit invalid labels to preserve the one-line header geometry.
  if label != none and violations.len() == 0 { align(end, label) }
}

#let layout-mark(region) = context {
  let pos = here().position()
  [#metadata((region: region, page: pos.page, y_mm: pos.y / 1mm)) <tersheet-region>]
}

#let sheet(title: none, subtitle: none, meta: [], right: none, bottom: none, left-share: 57%, body) = {
  assert(title != none and subtitle != none and right != none,
    message: "Supply title, subtitle and right column; document body fills the left.")
  let share-violations = ()
  let share = left-share
  if type(left-share) != ratio {
    share-violations.push("left_share_type")
    share = 57%
  } else if left-share < 50% or left-share > 64% {
    share-violations.push("left_share_range")
    share = if left-share < 50% { 50% } else { 64% }
  }
  if not assessing {
    assert(share-violations.len() == 0, message: "left-share must be 50%–64% of usable column width.")
  }
  set document(title: title)
  set page(paper: "a4", margin: 12mm)
  set text(font: serif, size: 10.5pt)
  set par(leading: 0.52em, spacing: 0.88em)
  set list(indent: 0pt, body-indent: 0.8mm, spacing: 0.66em,
    marker: ([•], [◦], [–]))
  show raw: set text(font: mono, stretch: 100%)
  // Typst raw defaults to 0.8em: 0.8 × 1.175 = 0.94 of the surrounding type.
  show raw.where(block: false): set text(size: 1.175em)
  show list: it => context {
    // Absolute input prevents compounding across nested normal lists.
    if text.size == 10.5pt {
      show raw.where(block: false): set text(size: 10.5pt * 80%)
      it
    } else { it }
  }
  show raw.where(block: true): set text(..code-style)
  show math.equation: set text(font: "New Computer Modern Math", size: 1em)
  // fr tracks divide the space remaining after the gutter, not the page.
  grid(columns: (share * 1fr, 3mm, 3mm, (100% - share) * 1fr),
    grid.vline(x: 2, start: 2, stroke: 0.15pt + black),
    pad(bottom: 4pt, ui(24pt, title, weight: "bold")),
    grid.cell(x: 3, y: 0, align: end + top,
      if assessing or meta not in (none, [], "") {
        layout(slot => meta-label(meta, slot, left-share, share, share-violations))
      }),
    grid.cell(x: 0, y: 1, pad(bottom: 14pt, ui(16pt, subtitle))),
    grid.cell(x: 3, y: 1, rowspan: 2, if assessing { layout-mark("right") + right } else { right }),
    grid.cell(x: 0, y: 2, if assessing { layout-mark("left") + body } else { body }),
  )
  if bottom != none {
    block(width: 100%, above: 12pt, below: 0pt, breakable: false,
      if assessing { layout-mark("bottom") + bottom } else { bottom })
  }
  if not assessing {
    context assert(counter(page).final().first() == 1, message: "Tersheet overflow: cut content, not type or margins.")
  }
}
