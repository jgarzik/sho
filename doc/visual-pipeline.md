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
or produced by something other than layout.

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
