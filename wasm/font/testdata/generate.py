#!/usr/bin/env python3
"""Rebuild the synthetic test fonts (needs fonttools and brotli).

`mini.ttf` covers glyf (simple and composite), kern-feature pairs in both
formats, ligature, multiple, and single substitution, and variation sequences.
`mini.otf` is its CFF twin. The WOFF files wrap `mini.ttf`; `mini.woff2` uses
the glyf, loca, and hmtx transforms. `pair.woff2` is a two-face collection
sharing every table except `name`, with null transforms.
"""
import struct
from pathlib import Path

import brotli
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from fontTools.ttLib.woff2 import WOFF2FlavorData

HERE = Path(__file__).resolve().parent
ORDER = [".notdef", "space", "f", "i", "fi", "A", "V", "o", "acute", "oacute", "oe", "alt"]
WIDTHS = dict(zip(ORDER, [500, 250, 300, 250, 520, 700, 710, 550, 0, 550, 900, 640]))
CMAP = {0x20: "space", 0x66: "f", 0x69: "i", 0x41: "A", 0x56: "V", 0x6F: "o",
        0x301: "acute", 0xF3: "oacute", 0x153: "oe"}
FEATURES = """
languagesystem DFLT dflt;
languagesystem latn dflt;
feature ccmp { sub oe by o f; } ccmp;
feature liga { sub f i by fi; } liga;
feature kern { pos A V -80; pos [V o] [A] -40; pos f 15; } kern;
table GDEF { GlyphClassDef [space f i A V o oacute oe alt], [fi], [acute], ; } GDEF;
"""


def box(pen, x0, y0, x1, y1):
    pen.moveTo((x0, y0))
    pen.lineTo((x0, y1))
    pen.lineTo((x1, y1))
    pen.lineTo((x1, y0))
    pen.closePath()


def draw(name, pen, quadratic):
    if name == "space":
        return
    if name in ("o", "oacute"):
        pen.moveTo((50, 250))
        if quadratic:
            pen.qCurveTo((50, 500), (500, 500), (500, 250))
            pen.qCurveTo((500, 0), (50, 0), (50, 250))
        else:
            pen.curveTo((50, 500), (500, 500), (500, 250))
            pen.curveTo((500, 0), (50, 0), (50, 250))
        pen.closePath()
        return
    if name == "acute":
        box(pen, -300, 550, -200, 700)
        return
    box(pen, 40, 0, WIDTHS[name] - 40, 700)


def build(cff):
    fb = FontBuilder(1000, isTTF=not cff)
    fb.setupGlyphOrder(ORDER)
    fb.setupCharacterMap(CMAP, uvs=[(0x41, 0xFE00, "alt"), (0x56, 0xFE00, None)])
    if cff:
        strings = {}
        for n in ORDER:
            pen = T2CharStringPen(WIDTHS[n], None)
            draw(n, pen, False)
            strings[n] = pen.getCharString()
        fb.setupCFF("Mini", {"FullName": "Mini"}, strings, {})
    else:
        glyphs = {}
        for n in ORDER:
            pen = TTGlyphPen(glyphs)
            if n == "oacute":
                pen.addComponent("o", (1, 0, 0, 1, 0, 0))
                pen.addComponent("acute", (0.5, 0, 0, 0.5, 400, 300))
            else:
                draw(n, pen, True)
            glyphs[n] = pen.glyph()
        fb.setupGlyf(glyphs)
    if cff:
        lsb = {n: 0 for n in ORDER}
    else:
        lsb = {n: getattr(fb.font["glyf"][n], "xMin", 0) for n in ORDER}
    fb.setupHorizontalMetrics({n: (WIDTHS[n], lsb[n]) for n in ORDER})
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": "Mini", "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=750, sTypoDescender=-250, sTypoLineGap=90, sxHeight=500,
                sCapHeight=700, usWeightClass=400)
    fb.setupPost(underlinePosition=-100, underlineThickness=50)
    fb.addOpenTypeFeatures(FEATURES)
    fb.font["head"].created = fb.font["head"].modified = 0
    path = HERE / ("mini.otf" if cff else "mini.ttf")
    fb.font.recalcTimestamp = False
    fb.save(path)
    return path


def base128(v):
    out = [v & 127]
    while v := v >> 7:
        out.append(128 | (v & 127))
    return bytes(reversed(out))


def collection(ttf):
    font = TTFont(ttf)
    tables = [(t, font.getTableData(t)) for t in font.reader.keys()]
    font["name"].setName("Twin", 1, 3, 1, 0x409)
    tables.append(("name", font["name"].compile(font)))
    directory = b""
    for tag, data in tables:
        flags = 0xFF if tag in ("glyf", "loca") else 0x3F
        directory += bytes([flags]) + tag.encode().ljust(4) + base128(len(data))
    name = [i for i, (t, _) in enumerate(tables) if t == "name"]
    first = [i for i in range(len(tables)) if i != name[1]]
    second = [i for i in range(len(tables)) if i != name[0]]
    header = struct.pack(">IB", 0x00010000, 2)
    for face in (first, second):
        header += struct.pack(">BI", len(face), 0x00010000) + bytes(face)
    stream = brotli.compress(b"".join(d for _, d in tables))
    body = directory + header + stream
    out = struct.pack(">4s4sIHHIIHH5I", b"wOF2", b"ttcf", 48 + len(body), len(tables), 0,
                      0, len(stream), 1, 0, 0, 0, 0, 0, 0)
    (HERE / "pair.woff2").write_bytes(out + body)


def main():
    build(True)
    ttf = build(False)
    collection(ttf)
    for flavor in ("woff", "woff2"):
        font = TTFont(ttf, recalcTimestamp=False)
        font.flavor = flavor
        if flavor == "woff2":
            font.flavorData = WOFF2FlavorData(transformedTables={"glyf", "loca", "hmtx"})
        font.save(HERE / f"mini.{flavor}")


if __name__ == "__main__":
    main()
