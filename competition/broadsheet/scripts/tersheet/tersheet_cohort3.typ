// Tersheet v0.2.0 — one-page variant of Broadsheet v0.5.3
// Cohort-3: balanced columns, authored bottom span, then a measured source footer.
#let assessing = sys.inputs.at("mode", default: "strict") == "assess"
#let serif = "Libertinus Serif"
#let sans = "IBM Plex Sans"
#let mono = "Iosevka Slab"
#let sheet-margin = 12mm
#let code-style = (font: mono, stretch: 100%, size: 8pt)

#let ui(size, body, weight: "regular", style: "normal") = text(
  font: sans, stretch: 75%, size: size, weight: weight, style: style, body,
)
#let note-style(body) = ui(8pt, body, style: "italic")
// Read the visible words solely for classification. Typeset the original
// content: emphases, links, punctuation and non-Latin names survive the move.
#let note-words(it) = {
  if type(it) == str { it }
  else if type(it) != content { "" }
  else if it == [ ] or it.func() in (parbreak, linebreak) { " " }
  else if it.has("text") and type(it.text) == str { it.text }
  else if it.has("children") { it.children.fold("", (s, c) => s + note-words(c)) }
  else if it.has("body") { note-words(it.body) }
  else if it.has("child") { note-words(it.child) }
  else { "" }
}
#let note(body) = {
  let words = lower(note-words(body)).trim()
  let credit = (
    words.contains(regex("^(sources?|attributions?|credits?)\\s*:"))
    or words.contains(regex("^(?:adapted|excerpted|reprinted) from\\b|^wikipedia contributors\\b"))
  )
  if credit { [#note-style(body)<tersheet-credit>] }
  else { [#note-style(body)<tersheet-aside>] }
}
#let fig(path, caption: none) = {
  // An explicitly supplied caption belongs to the figure, even when the
  // author uses a nested #note[Source: ...] for image attribution.
  let children = (image(path, width: 100%),)
  if caption != none {
    children.push({
      show <tersheet-credit>: it => note-style(it.child)
      block(above: 0pt, below: 0pt, note-style(caption))
    })
  }
  [#block(breakable: false, stack(dir: ttb, spacing: 2pt, ..children))<tersheet-figure>]
}

// Some callers write the caption as a separate paragraph after #fig. Bind
// only that pair; a figure followed by a section must remain free to break.
#let keep-captions(slot) = {
  if type(slot) != content or slot.func() != [].func() { return slot }
  let parts = slot.children
  let kept = ()
  let i = 0
  while i < parts.len() {
    let it = parts.at(i)
    if it.at("label", default: none) == <tersheet-figure> {
      let j = i + 1
      while j < parts.len() and (parts.at(j) == [ ] or parts.at(j).func() == parbreak) { j += 1 }
      if j < parts.len() and parts.at(j).at("label", default: none) == <tersheet-aside> {
        kept.push(block(breakable: false, stack(dir: ttb, spacing: 2pt, it, parts.at(j))))
        i = j + 1
        continue
      }
    }
    kept.push(it)
    i += 1
  }
  if kept.len() == parts.len() { slot } else { kept.join() }
}
#let details(body, title: none) = block(above: 5pt, below: 5pt, ui(8pt, {
  if title != none {
    block(below: 5pt, sticky: true, strong(title))
  }
  keep-captions(body)
}))
#let sec(title) = block(above: 12pt, below: 5pt, sticky: true,
  inset: (bottom: 2pt), stroke: (bottom: 0.6pt + black),
  ui(12pt, title, weight: "bold"),
)
#let ledger(n, ..cells) = {
  show table.cell.where(y: 0): set text(weight: "bold")
  // Repeat the heading if a plain rectangular ledger continues in column 2.
  // Preserve authored table controls (spans, rules, explicit headers, etc.).
  let entries = cells.pos()
  let controls = (table.cell, table.hline, table.vline, table.header, table.footer)
  if type(n) == int and n > 0 and entries.len() > n and cells.named().len() == 0 and (
    entries.all(c => type(c) != content or c.func() not in controls)
  ) {
    cells = arguments(table.header(..entries.slice(0, n)), ..entries.slice(n))
  }
  ui(9pt, table(
    columns: n, align: left + top,
    inset: (x, y) => (left: 3pt, right: if x == n - 1 { 0pt } else { 3pt },
      top: if y == 1 { 5pt } else { 3pt }, bottom: 3pt),
    stroke: (_, y) => if y == 0 { (bottom: 0.3pt + black) } else { none },
    ..cells,
  ))
}

#let meta-label(meta, slot, requested, share, share-violations, reflow: true) = {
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
      reflow: reflow,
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

#let layout-mark(region, offset: 0pt) = context {
  let pos = here().position()
  // Record the cut in the clear space above the text. A glyph's ascender
  // can paint just above its Typst box at the grader's 4 pixels/mm.
  [#metadata((region: region, page: pos.page, y_mm: (pos.y + offset) / 1mm)) <tersheet-region>]
}

#let flow-height(width, budget, stream, flow) = {
  // Typst clamps overfull columns to the probe height. Require positive slack.
  let fits(height) = measure(width: width, height: height, flow).height + 0.1pt < height
  let ideal = measure(width: (width - 6mm) / 2, stream).height / 2
  // Indivisible blocks can produce exact-fit plateaus. Seed the search near
  // half the natural height and retain only a height that actually measured fit.
  let offsets = (0.25pt, 1pt, 2pt, 4pt, 8pt, 16pt, 24pt, 32pt, 48pt, 64pt, 96pt)
  let high = none
  for candidate in offsets.map(offset => ideal + offset) + (budget,) {
    if candidate > 0.1pt and candidate <= budget and fits(candidate) {
      high = candidate
      break
    }
  }
  if high == none { return none }
  let low = 0pt
  while high - low > 0.5pt {
    let middle = (low + high) / 2
    if fits(middle) { high = middle } else { low = middle }
  }
  high
}

#let balanced-flow(masthead, stream, bottom, fallback) = layout(slot => {
  let head = block(width: 100%, above: 0pt, below: 0pt, masthead)
  let credits = query(<tersheet-footer-item>).map(it => note-style(it.value))
  let has-span = bottom != none and measure(width: slot.width, bottom).height > 0pt
  let band = if has-span {
    block(width: 100%, above: 0pt, below: 0pt, breakable: false,
      pad(top: 12pt, {
        if assessing { place(top + start, layout-mark("bottom", offset: -6pt)) }
        bottom
      }))
  } else { bottom }
  let footer = if credits.len() > 0 {
    block(width: 100%, above: 0pt, below: 0pt, breakable: false, pad(top: 5pt, {
      if assessing {
        place(top + start, {
          if not has-span { layout-mark("bottom", offset: -2.5pt) }
          layout-mark("footer", offset: -2.5pt)
        })
      }
      stack(dir: ttb, spacing: 2pt, ..credits)
    }))
  }
  let footer-height = measure(width: slot.width, footer).height
  let room = slot.height - measure(width: slot.width, band).height - footer-height
  let budget = room - measure(width: slot.width, head).height
  let flow = columns(2, gutter: 6mm, stream)
  let height = flow-height(slot.width, budget, stream, flow)
  // Rescue existing authored sheets when equal-width wrapping needs extra room.
  if height == none and (
    room > 0pt and measure(width: slot.width, height: room, fallback).height + 0.1pt < room
  ) {
    fallback
  } else {
    head
    if assessing {
      place(start, layout-mark("left", offset: -3pt) + layout-mark("right", offset: -3pt))
    }
    if height != none {
      block(width: 100%, height: height, above: 0pt, below: 0pt, breakable: false, {
        place(top + center, line(angle: 90deg, length: height, stroke: 0.15pt + black))
        flow
      })
    } else {
      // Keep natural columns breakable, but give them the same bottom
      // reservation on continuation pages. Consume that reserved space just
      // once, with the real span/footer after the last column fragment.
      let reserve = slot.height - room
      pad(bottom: reserve, flow)
      v(-reserve)
    }
  }
  band
  if footer != none {
    // Admit the real footer height in normal flow before positioning its ink.
    // A separate flexible spacer can be left on the preceding page; a
    // fractional stack can claim too much space below a tight authored grid.
    block(width: 100%, height: footer-height, above: 0pt, below: 0pt, breakable: false, context {
      let gap = page.height - sheet-margin - footer-height - here().position().y
      place(top + start, dy: calc.max(0pt, gap), footer)
    })
  }
})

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
  set page(paper: "a4", margin: sheet-margin)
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
  // Collect the rendered note occurrences (including notes in nested markup).
  // Their membership is independent of pagination and the chosen column widths.
  show <tersheet-credit>: it => [#metadata(it.child)<tersheet-footer-item>]
  let body = keep-captions(body)
  let right = keep-captions(right)
  let bottom = keep-captions(bottom)
  // left-share still sizes the masthead slots and retains pinned validation.
  // Native columns have equal widths, independent of the masthead split.
  let tracks = (share * 1fr, 3mm, 3mm, (100% - share) * 1fr)
  let title-cell = pad(bottom: 4pt, ui(24pt, title, weight: "bold"))
  let subtitle-cell = grid.cell(x: 0, y: 1, pad(bottom: 14pt, ui(16pt, subtitle)))
  let meta-cell(effective, reflow) = grid.cell(x: 3, y: 0, align: end + top,
    if assessing or meta not in (none, [], "") {
      layout(slot => meta-label(meta, slot, left-share, effective, share-violations, reflow: reflow))
    },
  )
  let head = grid(columns: tracks, title-cell, meta-cell(50%, true), subtitle-cell)
  let fallback = {
    grid(columns: tracks,
      grid.vline(x: 2, start: 2, stroke: 0.15pt + black),
      title-cell, meta-cell(share, false), subtitle-cell,
      grid.cell(x: 3, y: 1, rowspan: 2, if assessing { layout-mark("right", offset: -2pt) + right } else { right }),
      grid.cell(x: 0, y: 2, if assessing { layout-mark("left", offset: -3pt) + body } else { body }),
    )
  }
  balanced-flow(head, body + parbreak() + right, bottom, fallback)
  if not assessing {
    context assert(counter(page).final().first() == 1, message: "Tersheet overflow: cut content, not type or margins.")
  }
}
