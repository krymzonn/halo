// Condensed Broadsheet Notes - Spec v0.5.3 (Classical Print Scale: 9.5 / 7.8 / 6.0 pt)
// 1-line serif swap: "Libertinus Serif", "IBM Plex Serif", "Source Serif 4"
#let body-serif   = "Libertinus Serif"
#let ui-sans      = "IBM Plex Sans"
#let code-mono    = ("GoMono Nerd Font Mono", "IBM Plex Mono")
#let doc-title    = "DOCUMENT TITLE"

// Print preset: "dcp7055" (Brother DCP-7055 + brlaser), "screen" (PDF/generic), "unfilled" (pure black)
#let print-preset = "dcp7055"
#let tint-fill    = if print-preset == "dcp7055" { luma(195) } else if print-preset == "screen" { luma(236) } else { none }
#let zebra-fill   = if print-preset == "dcp7055" { luma(206) } else if print-preset == "screen" { luma(244) } else { none }

// Light brand chrome: "none" | "footer" (bottom-right collet) | "stamp" (footer + whitespace mark) | "header" (masthead seal)
#let brand-mode   = "footer"
#let brand-url    = "scalinghorizon.ch"

#set document(title: doc-title)

#let note(body) = text(font: ui-sans, stretch: 75%, size: 6.0pt, style: "italic", body)

// Procedural Scaling Horizon rectilinear H-monogram (14x14 grid; swap for image("sh-H.svg", height: size) if preferred)
#let sh-mark(size: 8.5pt, fill: black, baseline: 1.0pt) = {
  let u = size / 14
  box(width: size, height: size, baseline: baseline, {
    // Left outward-bracketed pillar + grounded plinth
    place(top + left, dx: 0pt, dy: 0pt, rect(width: 3.6 * u, height: 1.1 * u, fill: fill))
    place(top + left, dx: 1.8 * u, dy: 0pt, rect(width: 1.8 * u, height: 14 * u, fill: fill))
    place(top + left, dx: 0pt, dy: 12.4 * u, rect(width: 3.6 * u, height: 1.6 * u, fill: fill))
    // Right outward-bracketed pillar + grounded plinth
    place(top + left, dx: 10.4 * u, dy: 0pt, rect(width: 3.6 * u, height: 1.1 * u, fill: fill))
    place(top + left, dx: 10.4 * u, dy: 0pt, rect(width: 1.8 * u, height: 14 * u, fill: fill))
    place(top + left, dx: 10.4 * u, dy: 12.4 * u, rect(width: 3.6 * u, height: 1.6 * u, fill: fill))
    // Crossbar + central box-and-whisker core
    place(top + left, dx: 3.6 * u, dy: 6.5 * u, rect(width: 6.8 * u, height: 1.0 * u, fill: fill))
    place(top + left, dx: 5.0 * u, dy: 4.1 * u, rect(width: 4.0 * u, height: 5.8 * u, stroke: 1.0 * u + fill, fill: none))
    place(top + left, dx: 5.5 * u, dy: 1.5 * u, rect(width: 3.0 * u, height: 0.9 * u, fill: fill))
    place(top + left, dx: 6.55 * u, dy: 2.4 * u, rect(width: 0.9 * u, height: 1.2 * u, fill: fill))
    place(top + left, dx: 6.55 * u, dy: 10.4 * u, rect(width: 0.9 * u, height: 1.2 * u, fill: fill))
    place(top + left, dx: 5.5 * u, dy: 11.6 * u, rect(width: 3.0 * u, height: 0.9 * u, fill: fill))
  })
}

// Optional understated whitespace monogram (use in open column tail when brand-mode == "stamp")
#let brand-stamp(size: 14pt, fill: if tint-fill != none { tint-fill } else { black }) = align(right,
  block(above: 3pt, below: 0pt, sh-mark(size: size, fill: fill, baseline: 0pt)),
)

#set page(
  paper: "a4",
  margin: (x: 8.5mm, top: 8.5mm, bottom: if brand-mode in ("footer", "stamp") { 9.8mm } else { 8.5mm }),
  header-ascent: 28%,
  footer-descent: 14%,
  header: context if counter(page).get().first() > 1 {
    align(right, note[#doc-title --- Page #counter(page).display("1 / 1", both: true)])
  },
  footer: if brand-mode in ("footer", "stamp") {
    align(right, grid(
      columns: (auto, auto), column-gutter: 4.5pt, align: horizon,
      text(font: code-mono, stretch: 100%, size: 6.8pt, fill: black, brand-url),
      sh-mark(size: 6.8pt, fill: black, baseline: 0pt),
    ))
  } else { none },
)

#set text(
  font: body-serif, stretch: 100%, size: 9.5pt,
  fill: black, hyphenate: true,
)

// Gestalt rhythm: within-line leading (0.45em) < list item gap (0.58em) < paragraph gap (0.72em)
#set par(leading: 0.45em, spacing: 0.72em, justify: false)

// Typst raw applies 0.8em internally: inline 94%, code blocks 96% of local type
#show raw: set text(font: code-mono, stretch: 100%)
#show raw.where(block: false): set text(size: 1.175em)
#show raw.where(block: true): set text(size: 1.2em)
#show math.equation.where(block: false): set text(size: 0.88em, stretch: 100%)

// Tight procedural vector markers (4.4 x 4.6 pt box; toner-safe 0.38 pt stroke & 0.85 pt dense gap)
#let mbox(body) = box(
  width: 4.4pt, height: 4.6pt, baseline: 0.25pt,
  align(center + horizon, body),
)

#let bars(n) = mbox(stack(
  dir: ttb,
  spacing: if n <= 2 { 1.15pt } else { 0.85pt },
  ..range(n).map(_ => line(length: 4.2pt, stroke: 0.38pt + black)),
))

#let m-dot  = mbox(circle(radius: 1.40pt, fill: black))
#let m-ring = mbox(circle(radius: 1.40pt, stroke: 0.48pt + black))
#let m-sq   = mbox(rect(width: 2.55pt, height: 2.55pt, fill: black))
#let depth-markers = (m-dot, m-ring, bars(1), bars(2), bars(3), bars(4))

// Single-pass 2-tier list system + supplementary subclass (zero state, 1 layout pass)
// Tight step per level: ~2.40 mm (lvl 1-2) / ~2.25 mm (lvl 3+) via compact mbox + body-indent
// Normal: lvl 1-2 = 9.5pt serif (0.45em lead / 0.58em item); lvl 3+ = 7.8pt sans (0.36em / 0.48em)
// #supp : lvl 1-2 = 7.25pt sans (0.35em lead / 0.48em item); lvl 3+ = 6.0pt sans (0.32em / 0.44em)
#set list(
  tight: true, indent: 0pt, body-indent: 0.85mm,
  spacing: 0.58em, marker: depth-markers,
)

#show list: it => context {
  let s = text.size
  if s > 9.495pt {
    set text(size: 9.49pt)
    it
  } else if s > 9.485pt {
    set text(size: 9.48pt)
    it
  } else if s > 9.0pt {
    set text(font: ui-sans, stretch: 75%, size: 7.80pt)
    set par(leading: 0.36em, spacing: 0.56em)
    set list(body-indent: 0.70mm, spacing: 0.48em)
    it
  } else if s > 7.245pt and s < 7.26pt {
    set text(size: 7.24pt)
    set list(body-indent: 0.75mm, spacing: 0.48em)
    it
  } else if s > 7.235pt and s < 7.26pt {
    set text(size: 7.23pt)
    set list(body-indent: 0.75mm, spacing: 0.48em)
    it
  } else if s > 7.20pt and s < 7.26pt {
    set text(size: 6.00pt)
    set par(leading: 0.32em, spacing: 0.50em)
    set list(body-indent: 0.65mm, spacing: 0.44em)
    it
  } else {
    it
  }
}

#let ex(body) = {
  set list(marker: m-sq)
  body
}

#let supp(body) = block(above: 2.6pt, below: 2.2pt, {
  set text(font: ui-sans, stretch: 75%, size: 7.25pt)
  set par(leading: 0.35em, spacing: 0.55em)
  body
})

// Tight figure container: eliminates 6.8pt paragraph padding around plots & captions
#let fig(img, caption: none) = block(
  width: 100%, above: 2.0pt, below: 2.5pt,
  if caption == none {
    img
  } else {
    stack(dir: ttb, spacing: 1.5pt, img, note(caption))
  },
)

#let masthead(title, meta) = block(
  width: 100%, stroke: (bottom: 0.95pt + black),
  inset: (bottom: 2.4pt), below: 10pt,
)[
  #let show-seal = brand-mode == "header"
  #let meta-line = if show-seal [#meta #h(3pt)|#h(3pt) #brand-url] else { meta }
  #grid(
    columns: if show-seal { (auto, 1fr, auto) } else { (1fr, auto) },
    column-gutter: if show-seal { 2.4mm } else { 4mm },
    align: if show-seal { (left + bottom, left + bottom, right + bottom) } else { (left + bottom, right + bottom) },
    ..(if show-seal { (sh-mark(size: 12.5pt, fill: black, baseline: 0.5pt),) } else { () }),
    text(font: ui-sans, stretch: 75%, size: 14.5pt, weight: "bold", tracking: 0.2pt, title),
    text(font: code-mono, stretch: 100%, size: 9.5pt, meta-line),
  )
]

// Bottom stroke hugs the title block, never the flush-right tag
#let sec(title, tag: none) = block(
  above: 6.0pt, below: 3.0pt, sticky: true, width: 100%,
  {
    set par(leading: 0.55em)
    let heading = block(
      inset: (bottom: 1.6pt), stroke: (bottom: 0.6pt + black),
      text(font: ui-sans, stretch: 75%, size: 11.0pt, weight: "bold", tracking: 0.15pt, title),
    )
    if tag == none {
      heading
    } else {
      grid(
        columns: (1fr, auto), column-gutter: 2mm,
        align: (left + bottom, right + bottom),
        heading,
        pad(bottom: 1.6pt, text(font: code-mono, stretch: 100%, size: 10pt, tag)),
      )
    }
  },
)

#let runin(lead, body) = [*#lead.---* #body]

// Tint block at 7.60pt (safely outside #supp's 7.20-7.26pt window)
// In "unfilled" preset, switches automatically to a 1.4pt pure-black left accent bar
#let tint(body) = block(
  width: 100%,
  fill: tint-fill,
  stroke: if tint-fill == none { (left: 1.4pt + black) } else { none },
  inset: if tint-fill == none { (left: 4.5pt, right: 1.5pt, y: 2.0pt) } else { (x: 4.2pt, y: 3.4pt) },
  above: 4.2pt, below: 3.2pt,
  {
    set text(font: ui-sans, stretch: 75%, size: 7.60pt)
    set par(leading: 0.40em, spacing: 0.60em)
    set list(body-indent: 0.75mm, spacing: 0.48em)
    body
  },
)

// Adaptive open L-frame table:
// - zebra: auto enables alternating rows when data-cells > 9 and data-rows >= 4
//   (uses calibrated zebra-fill, or 0.18pt dashed black row rules in "unfilled" preset)
// - size: auto steps 7.8pt -> 8.6pt when space allows without wrap bloat; explicit size is natively breakable
#let ltable(columns: auto, vcol: 1, zebra: auto, size: auto, ..args) = {
  let ncols = if type(columns) == array { columns.len() } else if type(columns) == int { columns } else { 1 }
  // Legacy fr tracks must not stretch short tables to the slot edge
  let tracks = if type(columns) == array {
    columns.enumerate().map(((i, c)) => if i == ncols - 1 or type(c) == fraction { auto } else { c })
  } else { columns }
  let data-cells = calc.max(0, args.pos().len() - ncols)
  let use-zebra = if zebra == auto { ncols > 0 and data-cells > 9 and data-cells >= 4 * ncols } else { zebra }
  let build(sz) = {
    set text(font: ui-sans, stretch: 75%, size: sz, number-width: "tabular")
    set par(leading: 0.34em, spacing: 0.48em)
    show table.cell.where(y: 0): set text(weight: "bold")
    table(
      columns: tracks,
      inset: (x, _) => (left: 3.2pt, right: if x == ncols - 1 { 0pt } else { 3.2pt },
        y: if sz > 8pt { 2.85pt } else { 2.55pt }),
      align: left + top,
      fill: (_, y) => if use-zebra and zebra-fill != none and y > 0 and calc.rem(y, 2) == 0 { zebra-fill } else { none },
      stroke: (x, y) => (
        top: none, right: none,
        bottom: if y == 0 { 0.3pt + black } else if use-zebra and zebra-fill == none and y > 0 { (paint: black, thickness: 0.18pt, dash: (0.6pt, 1.6pt)) } else { none },
        left: if x == vcol { 0.2pt + black } else { none },
      ),
      ..args
    )
  }
  if size != auto {
    build(size)
  } else {
    layout(avail => {
      let t-sm = build(7.8pt)
      let t-lg = build(8.6pt)
      let m-sm = measure(width: avail.width, t-sm)
      let m-lg = measure(width: avail.width, t-lg)
      if m-lg.width <= avail.width + 0.5pt and m-lg.height <= avail.height and m-lg.height <= m-sm.height * 1.22 {
        t-lg
      } else {
        t-sm
      }
    })
  }
}

// Context-sensitive 2-column band with ultra-thin 0.2pt vertical hairline
#let twocol(split: (57%, 43%), left-body, right-body) = grid(
  columns: split,
  inset: (x, _) => if x == 0 { (right: 2.6mm) } else { (left: 2.6mm) },
  stroke: (x, _) => (
    top: none, bottom: none, right: none,
    left: if x == 1 { 0.2pt + black } else { none },
  ),
  left-body, right-body,
)

// Symmetric 3-column comparison band with ultra-thin 0.2pt hairlines (zero outer box)
#let threecol(a, b, c) = grid(
  columns: (1fr, 1fr, 1fr),
  inset: (x, _) => if x == 0 { (right: 2.2mm) } else if x == 1 { (x: 2.2mm) } else { (left: 2.2mm) },
  stroke: (x, _) => (
    top: none, bottom: none, right: none,
    left: if x > 0 { 0.2pt + black } else { none },
  ),
  a, b, c,
)
