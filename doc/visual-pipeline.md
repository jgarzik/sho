# Visual pipeline

The visual pipeline turns a styled DOM into pixels with sandboxed `shomado`
modules. Each stage is a separate WebAssembly module with its own memory, so a
hostile font or image cannot reach page state, and each also builds as a plain
Rust library for native tests and tools.

```text
dom ──┬── css ──┐
      └─────────┴── layout ── display list ── raster ── RGBA8 / PNG
           font ──────┴────────────────────────┘   │
          image ── RGBA8 ──────────────────────────┘
```

Only scalars cross module boundaries, as in the
[document engine](document-engine.md). Strings and buffers use the staging
exports from `sho-guest`, and errors use its negative `DomError` codes.

## Shared contracts

`wasm/gfx` (`sho-gfx`) holds everything two modules must agree on. It has no
dependencies and no exports of its own.

| Module | Contract |
|---|---|
| `display` | Display-list commands, writer, and validating reader |
| `outline` | Glyph outline segments packed in words |
| `glyph` | Shaped glyph packed in one word |
| `color`, `calc`, `geom` | Computed colors, lengths, and affine transforms |
| `inflate` | DEFLATE and zlib decoder with an output budget |
| `arena` | Generational handles |

The display list is the only interface between layout and rasterization. It has
no node or style references, so it can be stored, replayed, split into tiles,
or produced by something other than layout. Every number in it is finite: the
writer refuses a command that holds any other, and the reader rejects the list.

## Raster

`wasm/raster` renders a display list to straight-alpha RGBA8 and encodes PNG.
Rendering is a pure function of the list, the images and fonts it names, a
scale, and a device-pixel tile. Coverage uses absolute coordinates and every
paint is evaluated per pixel, so tiles rendered by independent instances are
byte-identical to one large render. An embedder can therefore render a page on
as many instances as it has cores.

| Export | Purpose |
|---|---|
| `raster_image(w, h)` | Create an image from staged RGBA8 |
| `raster_image_free(image)` | Release it |
| `raster_live_count()` | Live images |
| `raster_render(x, y, w, h, scale, background)` | Render the staged list; `scale` is in 1/1024ths |
| `raster_missing()` | Commands skipped for want of a font, glyph, or image |
| `raster_png()` | Replace the rendered frame with its PNG encoding |

The list stays staged between renders. One tile holds at most 2^25 pixels, and
a work budget rejects lists that would paint the same area without end.

## Image

`wasm/image` decodes PNG and APNG, JPEG, GIF, WebP, BMP, and ICO to
straight-alpha RGBA8. It imports nothing and holds one image at a time, so an
embedder can decode each untrusted image in a disposable instance, or several
images at once.

| Export | Purpose |
|---|---|
| `image_open(max_pixels)` | Read headers of the staged file; returns `format << 48 \| width << 24 \| height` |
| `image_next()` | Decode the next composited frame; returns its delay in ms plus one, or `0` at the end |
| `image_info(key)` | Size, frame count, play count, alpha, format |

`image_open` decodes no pixels, which is enough to lay out an `<img>`. The
format comes from the content, never from a declared type. Damaged pixel data
yields the part that decoded, and damaged headers are errors. ICC profiles and
gamma are ignored, 16-bit samples keep their high byte, and arithmetic-coded,
lossless, and 12-bit JPEG are unsupported.

## Font

`wasm/font` reads TrueType, OpenType/CFF, collections, WOFF, and WOFF2. It
maps characters to glyphs, shapes text, and extracts unhinted outlines. It
imports nothing. Every length it returns is in font units, so one shaping
result serves every size.

| Export | Purpose |
|---|---|
| `font_open(face)`, `font_free(font)`, `font_live_count()` | Font handles |
| `font_info(font, key)`, `font_name(font)` | Metrics, flags, and family name |
| `font_glyph(font, codepoint)` | Character lookup, `0` when missing |
| `font_shape(font, flags)` | Shape the staged text to `glyph` words |
| `font_shape_unsupported()` | Characters in that text needing shaping this module lacks |
| `font_outline(font, glyph)` | `outline` words of one glyph |

Shaping covers simple scripts: GSUB single, multiple, and ligature lookups, and
GPOS or `kern` pair kerning. Contextual lookups, mark attachment, bidi, and
joining scripts are not implemented; `font_shape_unsupported` reports text that
needs them instead of hiding it. TrueType instructions are ignored and variable
fonts use their default instance.

`wasm/font/fonts` holds Liberation Sans, Serif, and Mono Regular under the SIL
Open Font License. They are metric-compatible with Arial, Times New Roman, and
Courier New, so tests and tools lay out text the same way on every machine.

## Layout

`wasm/layout` turns the DOM and computed styles into geometry. It imports the
`dom`, `css`, and `font` modules read-only, so one update costs a style and a
shaping call per distinct run and no writes to page state.

| Export | Purpose |
|---|---|
| `layout_viewport(w, h)` | Viewport in CSS pixels |
| `layout_font(font, weight, italic)` | Offer a font under the staged family name |
| `layout_natural(node, image, w, h)` | Natural size and pixels of a replaced element |
| `layout_image(image, w, h)` | Pixels behind the staged stylesheet URL |
| `layout_missing_images()` | Stylesheet URLs still without an image |
| `layout_update(sheet, doc)` | Lay out if the DOM or an input changed |
| `layout_invalidate()` | Force the next update, as after a stylesheet change |
| `layout_rects(node, kind)` | Bounding, client, padding, or content rectangles |
| `layout_metrics(node)` | `offset*`, `client*`, and `scroll*` values |
| `layout_scroll(node, x, y)` | Scroll a box or, for `0`, the viewport |
| `layout_hit(x, y)` | Topmost element at a point |
| `layout_hits(x, y)` | All elements at a point, topmost first |
| `layout_control_value(node, clear)` | Live form-control text value override |
| `layout_control_checked(node, state)` | Live checkbox/radio checked override |
| `layout_page_size()` | Scrollable page size |
| `layout_paint()` | Display list for `raster` |

An update runs in four steps:

1. **Boxes** (`tree`). Elements, generated content, and anonymous boxes form a
   tree. Styles are interned by their computed values, so equal styles are
   parsed once.
2. **Fragments** (`engine`, `flow`, `inline`, `flex`, `grid`, `table`). Each
   box is laid out as a pure function of its style, children, and the
   constraints its parent passes in. Results are immutable and cached by those
   constraints, which keeps nested flex, grid, and table measurement from
   growing exponentially.
3. **Scene** (`scene`). Fragments get absolute positions, clips, and
   transforms. Scrolling and sticky positioning only repeat this step.
4. **Paint** (`paint`). The scene is written out in stacking order. Hit testing
   walks the same order backwards, so what is on top is what gets hit.

Lengths are 1/64 px integers that saturate instead of overflowing. Boxes nest
at most 128 elements deep, which bounds the stack, and a page has at most 2^19
boxes; content past either limit is left out.

`testdata/*.golden` hold rectangles, metrics, and hit-test results recorded
from Chromium by `goldens.py`. The tests allow a difference of 1/64 px in
rectangles and none elsewhere, except for the scroll size of one collapsed
table and one fieldset, where Chromium reports internal boxes.

These parts are missing: bidirectional reordering, multi-column layout,
subgrid, vertical writing modes, quirks mode, percentage heights inside table
cells, blurred text shadows, and the arrow of a `<select>`.

## Embedding

`websho` splits the visual pipeline across its renderer and host compositor:
the default-deny page domain links `dom`, `html`, `css`, `font`, `layout`, and
`js` (with a 1 MiB fiber stack), while `websho/src/compositor.rs` decodes each
untrusted image in a disposable `shomado_image` store and rasterizes display
lists to PNG inside a lazy per-page `shomado_font`+`shomado_raster` store.

`tests/common/visual.rs` is a standalone host driver shared by `tests/visual.rs`
and `examples/html_to_png.rs`. It keeps `dom`, `html`, `css`, `font`, `layout`,
and `raster` in one store and decodes every image in a store of its own:

1. Parse the HTML and the stylesheets, adopt `css_ua_sheet`, and set the
   viewport on both the sheet and `layout`.
2. Open fonts and offer each to `layout` under its family names.
3. Decode images, pass their pixels to `raster_image`, and their sizes to
   `layout_natural` or `layout_image`.
4. Call `layout_update`, then query geometry, or stage `layout_paint` output in
   `raster` and render it.

Layout recurses once per nested box. The default `InstanceConfig` stack of
256 KiB overflows, as a trap, on pages at the nesting limit; 1 MiB leaves room.
Rasterizing also needs memory for a frame, four bytes per pixel, plus one more
per nested `opacity` layer.

`tests/visual.rs` checks that the linked modules place boxes where Chromium
does, that tiles join seamlessly at any scale, and that pages, images, and
fonts built to cause trouble stay contained.
