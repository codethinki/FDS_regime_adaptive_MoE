// KIT corporate design for slides: a Typst port of the LaTeX beamer theme "kitwide"
// (v2.1, Erik Burger and Christian Hammer, KIT CD 2.0).  Positions and sizes are the
// ones of the LaTeX theme, in mm on its 170.7 mm x 96 mm page.
//
// Usage:
//   #import "layout.typ": *
//   #show: kit-slides.with(title: [...], authors: (...), date: [...])
//   == First slide        // every level-2 heading starts a new slide
//
// The KIT logo is not bundled: pass `logo: "kitlogo_en_rgb.pdf"` (a path next to this
// file) to show it on the title page and in the top-right corner of every slide.

// KIT colours with their tints (the theme's beamercolorthemekit).
#let kit-green = rgb(0%, 59%, 51%)
#let kit-green70 = rgb(30%, 71%, 65%)
#let kit-green50 = rgb(50%, 79%, 75%)
#let kit-green30 = rgb(69%, 87%, 85%)
#let kit-green15 = rgb(85%, 93%, 93%)
#let kit-blue = rgb(27%, 39%, 67%)
#let kit-blue70 = rgb(49%, 57%, 76%)
#let kit-blue50 = rgb(64%, 69%, 83%)
#let kit-blue30 = rgb(78%, 82%, 90%)
#let kit-blue15 = rgb(89%, 91%, 95%)
#let kit-yellow = cmyk(0%, 5%, 100%, 0%)
#let kit-yellow30 = cmyk(0%, 1.5%, 30%, 0%)
#let kit-orange = cmyk(0%, 45%, 100%, 0%)
#let kit-orange30 = cmyk(0%, 13.5%, 30%, 0%)
#let kit-red = cmyk(25%, 100%, 100%, 0%)
#let kit-red30 = cmyk(7.5%, 30%, 30%, 0%)
#let kit-grey = luma(85%) // black!15: the frame around every slide

#let _paper = (width: 170.7mm, height: 96mm)
#let _legal = (
  en: [KIT -- University of the State of Baden-Wuerttemberg and National Laboratory of the Helmholtz Association],
  de: [KIT -- Universität des Landes Baden-Württemberg und nationales Forschungszentrum in der Helmholtz-Gemeinschaft],
)

// The KIT point: a square with the top-right and bottom-left corners rounded.
#let kit-point = box(
  width: 0.5em,
  height: 0.5em,
  baseline: -0.05em,
  fill: kit-green,
  radius: (top-right: 0.17em, bottom-left: 0.17em),
)

// A beamer block: coloured title bar over a tinted body, top-right and bottom-left rounded.
#let kit-block(title, body, color: kit-green, tint: kit-green15) = block(
  width: 100%,
  breakable: false,
  stack(
    block(
      width: 100%,
      fill: color,
      inset: (x: 0.6em, y: 0.4em),
      radius: (top-right: 0.4em),
      text(fill: white, weight: "bold", title),
    ),
    block(
      width: 100%,
      fill: tint,
      inset: 0.6em,
      radius: (bottom-left: 0.4em),
      body,
    ),
  ),
)
#let kit-example(title, body) = kit-block(title, body, color: kit-blue, tint: kit-blue15)
#let kit-alert(title, body) = kit-block(title, body, color: kit-red, tint: kit-red30)

// White content area: 1 mm inside the paper, ending `bottom` above its lower edge,
// with the top-right and bottom-left corners rounded.
#let _canvas(bottom) = place(
  top + left,
  dx: 1mm,
  dy: 1mm,
  rect(
    width: _paper.width - 2mm,
    height: _paper.height - 1mm - bottom,
    fill: white,
    radius: (top-right: 2mm, bottom-left: 2mm),
  ),
)

#let _logo(logo, width) = if logo != none { image(logo, width: width) }

#let _title-page(title, subtitle, authors, date, institute, logo, institute-logo, title-image, lang) = {
  let at(x, y, body) = place(top + left, dx: x, dy: y, body)
  at(6mm, 5mm, _logo(logo, 23mm))
  if institute-logo != none { at(144mm, 4mm, image(institute-logo, width: 20mm)) }
  at(6mm, 19mm, block(width: 118mm, height: 17mm, align(horizon, text(size: 17pt, weight: "bold", title))))
  at(6mm, 36mm, text(size: 8pt, subtitle))
  at(6mm, 40mm, text(size: 8pt, authors.join(", ") + [ | ] + date))
  // grey bar with the institute
  at(1mm, 47mm, block(
    width: _paper.width - 2mm,
    height: 6mm,
    fill: luma(50%),
    inset: (left: 5mm),
    align(horizon, text(size: 5pt, fill: white, upper(institute))),
  ))
  // title image, its lower-left corner rounded like the frame
  at(1mm, 53.5mm, block(
    width: 168.7mm,
    height: 40mm,
    clip: true,
    radius: (bottom-left: 2mm),
    if title-image == none {
      rect(width: 100%, height: 100%, fill: gradient.linear(kit-green, kit-green70, kit-blue70, angle: 20deg))
    } else { image(title-image, width: 100%, height: 100%, fit: "cover") },
  ))
  at(137mm, 89mm, text(size: 8pt, weight: "bold", fill: white, link("https://www.kit.edu")[www.kit.edu]))
  place(bottom + left, dx: 6mm, dy: -1.5mm, text(size: 4pt, _legal.at(lang)))
}

/// Sets up the KIT slide layout and draws the title page.
///
/// - title, subtitle (content): Shown on the title page.
/// - authors (array): Names; joined with commas.
/// - date (content): Shown on the title page and in every footer.
/// - institute (content): Shown in the grey bar of the title page.
/// - logo (str, none): Path of the KIT logo, relative to this file.
/// - institute-logo (str, none): Path of an institute logo for the title page.
/// - title-image (str, none): Path of the title image; none draws a KIT-green panel.
/// - lang (str): "en" or "de", for the legal line.
/// - size (length): Body text size.
#let kit-slides(
  title: [],
  subtitle: [],
  authors: (),
  date: [],
  institute: [Karlsruhe Institute of Technology],
  logo: none,
  institute-logo: none,
  title-image: none,
  lang: "en",
  size: 10pt,
  body,
) = {
  set document(title: title, author: authors.map(a => if type(a) == str { a } else { "" }))
  set text(font: ("Helvetica", "Arial", "Liberation Sans"), size: size, lang: lang)
  set par(justify: false, leading: 0.55em, spacing: 0.9em)
  set list(marker: (kit-point, text(fill: kit-green, sym.dash.en)), spacing: 0.75em, indent: 0.2em)
  set enum(numbering: n => text(fill: kit-green, weight: "bold", str(n) + "."))
  set strong(delta: 300)

  set page(
    width: _paper.width,
    height: _paper.height,
    fill: kit-grey,
    margin: (left: 6mm, right: 6mm, top: 15.5mm, bottom: 7mm),
    // Everything of the theme is drawn at absolute positions behind the content.
    background: context {
      let n = here().page()
      _canvas(4mm)
      if n == 1 {
        _title-page(title, subtitle, authors, date, institute, logo, institute-logo, title-image, lang)
      } else {
        // frame logo (beamer draws it with the frame title, so not on the title page)
        place(top + left, dx: 150.6mm, dy: 4mm, _logo(logo, 14mm))
        // footer in the grey strip
        place(bottom + left, dx: 1mm + 1.3em, dy: -1.2mm, text(size: 4pt, _legal.at(lang)))
        place(bottom + right, dx: -6mm, dy: -1.1mm, text(size: 5pt, {
          date
          h(30pt)
          str(n) + "/" + str(counter(page).final().first())
        }))
      }
    },
  )

  // Every level-2 heading is a frame title and starts a new slide.
  show heading.where(level: 2): it => {
    pagebreak(weak: true)
    place(top + left, dy: -9.5mm, block(width: 130mm, text(size: 13pt, weight: "bold", it.body)))
  }
  // Level-1 headings are section titles on their own slide.
  show heading.where(level: 1): it => {
    pagebreak(weak: true)
    align(horizon, text(size: 17pt, weight: "bold", fill: kit-green, it.body))
  }

  box() // the title page itself; its content is drawn in the page background
  body
}
