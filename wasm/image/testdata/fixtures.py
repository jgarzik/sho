#!/usr/bin/env python3
"""Regenerate decoder fixtures and reference hashes with Pillow and libwebp.

Tests read only the checked-in files, so CI needs neither library. Each
`manifest` line is: file width height frames plays delays hash, where the hash
is FNV-1a 64 over every composited RGBA frame with transparent pixels zeroed.
"""
import ctypes
import glob
import io
import os
import struct
import zlib
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(1)
manifest = []


def scene(w, h, alpha=False):
    """Gradients, texture, noise, and a hard-edged box."""
    y, x = np.mgrid[0:h, 0:w].astype(float)
    a = np.stack(
        [128 + 127 * np.sin(x / 7 + y / 11), 128 + 127 * np.cos(x / 5 - y / 9),
         (x * 3 + y * 5) % 256, np.full((h, w), 255.0)], -1)
    a[..., :3] += rng.normal(0, 5, (h, w, 3))
    a[h // 4:h // 2, w // 4:w // 2] = [255, 0, 0, 90 if alpha else 255]
    if alpha:
        a[-h // 4:, :w // 3, 3] = 0
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
    return im if alpha else im.convert("RGB")


def fnv(frames):
    value = 0xCBF29CE484222325
    for im in frames:
        a = np.array(im.convert("RGBA"))
        a[a[..., 3] == 0] = 0
        for b in a.tobytes():
            value = (value ^ b) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def add(name, data, frames=None, delays=(0,), plays=1):
    if frames is None:
        im = Image.open(io.BytesIO(data))
        im.load()
        frames = [im.convert("RGB") if im.mode == "CMYK" else im]
    (HERE / name).write_bytes(data)
    w, h = frames[0].size
    manifest.append(f"{name} {w} {h} {len(frames)} {plays} "
                    f"{','.join(map(str, delays))} {fnv(frames)}")


def save(im, fmt, **options):
    out = io.BytesIO()
    im.save(out, fmt, **options)
    return out.getvalue()


# --- PNG: hand-written so every color type, depth, and filter is covered.
def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))


ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]


def scanlines(v, depth, interlace):
    out = b""
    for x0, y0, dx, dy in ADAM7 if interlace else [(0, 0, 1, 1)]:
        prev = None
        for n, row in enumerate(v[y0::dy, x0::dx]):
            bits = (row.reshape(-1, 1) >> np.arange(depth - 1, -1, -1)) & 1
            cur = np.packbits(bits.reshape(-1).astype(np.uint8)).astype(int)
            if len(cur) == 0:
                break
            up = prev if prev is not None else cur * 0
            bpp = max(1, v.shape[2] * depth // 8)
            left, diag = (np.concatenate([np.zeros(bpp, int), r])[:len(cur)] for r in (cur, up))
            pa, pb, pc = abs(up - diag), abs(left - diag), abs(left + up - 2 * diag)
            paeth = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, diag))
            kind = n % 5
            pred = [cur * 0, left, up, (left + up) // 2, paeth][kind]
            out += bytes([kind]) + ((cur - pred) % 256).astype(np.uint8).tobytes()
            prev = cur
    return out


def png(w, h, color, depth, interlace, idat, extra=b""):
    head = struct.pack(">IIBBBBB", w, h, depth, color, 0, 0, interlace)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + extra + idat + chunk(b"IEND", b"")


for color, channels, depths in [(0, 1, (1, 2, 4, 8, 16)), (2, 3, (8, 16)), (3, 1, (1, 2, 4, 8)),
                                (4, 2, (8, 16)), (6, 4, (8, 16))]:
    for depth in depths:
        interlace = int(depth in (2, 8))
        w, h, top = 19, 13, (1 << depth) - 1
        ramp = np.add.outer(np.arange(h) * 5, np.arange(w) * 3)[..., None] + np.arange(channels) * 40
        v = ramp * (257 if depth == 16 else 1) & top
        extra, a = b"", np.full((h, w), 255)
        if color == 3:
            pal = rng.integers(0, 256, (1 << depth, 4))
            extra = chunk(b"PLTE", pal[:, :3].astype(np.uint8).tobytes())
            extra += chunk(b"tRNS", pal[:, 3].astype(np.uint8).tobytes())
            rgba = pal[v[..., 0]]
        else:
            e = v >> 8 if depth == 16 else v * 255 // top
            if color in (0, 2):
                key = v[5, 7]
                extra = chunk(b"tRNS", struct.pack(f">{channels}H", *key))
                a = np.where((v == key).all(-1), 0, 255)
            else:
                a = e[..., -1]
            rgb = e[..., :3] if color in (2, 6) else np.repeat(e[..., :1], 3, -1)
            rgba = np.concatenate([rgb, a[..., None]], -1)
        z = zlib.compress(scanlines(v, depth, interlace), 9)
        idat = chunk(b"IDAT", z[:9]) + chunk(b"IDAT", z[9:])
        add(f"c{color}d{depth}.png", png(w, h, color, depth, interlace, idat, extra),
            [Image.fromarray(rgba.astype(np.uint8), "RGBA")])


# --- JPEG: Pillow for common files, a tiny encoder for unusual sampling.
photo = scene(45, 35)
for name, options in {
    "base444": dict(quality=90, subsampling=0), "base422": dict(quality=75, subsampling=1),
    "base420": dict(quality=60, subsampling=2, restart_marker_blocks=2),
    "prog420": dict(quality=80, subsampling=2, progressive=True),
    "prog444": dict(quality=30, subsampling=0, progressive=True, restart_marker_rows=1),
    "rgb": dict(quality=80, keep_rgb=True),
}.items():
    add(f"{name}.jpg", save(photo, "JPEG", **options))
add("tiny420.jpg", save(photo.crop((0, 0, 3, 3)), "JPEG", subsampling=2))
add("gray.jpg", save(photo.convert("L"), "JPEG"))
cmyk = save(photo.convert("CMYK"), "JPEG", quality=80)
add("cmyk.jpg", cmyk)
at = cmyk.index(b"Adobe") + 11
add("ycck.jpg", cmyk[:at] + b"\2" + cmyk[at + 1:])
for value in range(1, 9):
    exif = Image.Exif()
    exif[0x0112] = value
    data = save(photo.crop((0, 0, 11, 6)), "JPEG", exif=exif.tobytes())
    add(f"exif{value}.jpg", data, [ImageOps.exif_transpose(Image.open(io.BytesIO(data)))])

ZIGZAG = sorted(range(64), key=lambda i: (i // 8 + i % 8, i // 8 if (i // 8 + i % 8) % 2 else i % 8))
AC = [r << 4 | s for r in range(16) for s in range(1, 11)] + [0, 0xF0]
DCT = np.array([[np.cos((2 * x + 1) * u * np.pi / 16) * (0.125 ** 0.5 if u == 0 else 0.5)
                 for x in range(8)] for u in range(8)])


def jpeg(im, factors, interleaved, restart):
    """Baseline JPEG with flat Huffman tables and arbitrary sampling."""
    w, h = im.size
    hm, vm = (max(f[i] for f in factors) for i in (0, 1))
    seg = lambda m, b: b"\xff" + bytes([m]) + struct.pack(">H", len(b) + 2) + b
    n = len(factors)
    out = b"\xff\xd8" + seg(0xDB, b"\0" + b"\6" * 64) + seg(0xDD, struct.pack(">H", restart))
    out += seg(0xC4, b"\0" + bytes([0, 0, 0, 12] + [0] * 12) + bytes(range(12)))
    out += seg(0xC4, b"\x10" + bytes([0] * 7 + [162] + [0] * 8) + bytes(AC))
    out += seg(0xC0, struct.pack(">BHHB", 8, h, w, n)
               + b"".join(bytes([i, a << 4 | b, 0]) for i, (a, b) in enumerate(factors)))
    coefs = []
    for plane, (a, b) in zip(im.split(), factors):
        pw, ph = -(-w * a // hm), -(-h * b // vm)
        cols, rows = -(-w // (8 * hm)) * a, -(-h // (8 * vm)) * b
        px = np.pad(np.array(plane.resize((pw, ph))).astype(float) - 128,
                    ((0, rows * 8 - ph), (0, cols * 8 - pw)), "edge")
        blocks = px.reshape(rows, 8, cols, 8).swapaxes(1, 2)
        coefs.append(np.round(DCT @ blocks @ DCT.T / 6).astype(int).reshape(rows, cols, 64)[..., ZIGZAG])

    def magnitude(v):
        size = abs(int(v)).bit_length()
        return size, format(int(v) if v > 0 else int(v) + (1 << size) - 1, f"0{size}b") if size else ""

    for scan in [range(n)] if interleaved else [[i] for i in range(n)]:
        out += seg(0xDA, bytes([len(scan)]) + b"".join(bytes([i, 0]) for i in scan) + b"\0\x3f\0")
        if len(scan) == 1:
            a, b = factors[scan[0]]
            nx, ny = -(-(-(-w * a // hm)) // 8), -(-(-(-h * b // vm)) // 8)
            units = [[(scan[0], y, x)] for y in range(ny) for x in range(nx)]
        else:
            units = [[(i, y * factors[i][1] + v, x * factors[i][0] + u)
                      for i in scan for v in range(factors[i][1]) for u in range(factors[i][0])]
                     for y in range(-(-h // (8 * vm))) for x in range(-(-w // (8 * hm)))]
        for start in range(0, len(units), restart or len(units)):
            if start:
                out += bytes([0xFF, 0xD0 + (start // restart - 1) % 8])
            bits, pred = "", [0] * n
            for unit in units[start:start + (restart or len(units))]:
                for i, y, x in unit:
                    k = coefs[i][y, x]
                    size, extra = magnitude(k[0] - pred[i])
                    pred[i] = k[0]
                    bits += format(size, "04b") + extra
                    run = 0
                    last = max(np.nonzero(k)[0], default=0)
                    for v in k[1:last + 1]:
                        if v == 0:
                            run += 1
                            continue
                        bits += format(AC.index(0xF0), "08b") * (run // 16)
                        size, extra = magnitude(v)
                        bits += format(AC.index(run % 16 << 4 | size), "08b") + extra
                        run = 0
                    if last < 63:
                        bits += format(AC.index(0), "08b")
            bits += "1" * (-len(bits) % 8)
            out += int(bits, 2).to_bytes(len(bits) // 8, "big").replace(b"\xff", b"\xff\0")
    return out + b"\xff\xd9"


small = scene(37, 27).convert("YCbCr")
for name, factors, interleaved, restart in [
    ("440", [(1, 2), (1, 1), (1, 1)], True, 3), ("411", [(4, 1), (1, 1), (1, 1)], True, 0),
    ("split420", [(2, 2), (1, 1), (1, 1)], False, 4), ("mixed", [(2, 2), (2, 1), (1, 2)], True, 0),
]:
    add(f"{name}.jpg", jpeg(small, factors, interleaved, restart))


# --- WebP: libwebp through ctypes reaches encoder settings Pillow hides.
CONFIG = ("lossless quality method image_hint target_size target_psnr segments sns_strength "
          "filter_strength filter_sharpness filter_type autofilter alpha_compression "
          "alpha_filtering alpha_quality passes show_compressed preprocessing partitions "
          "partition_limit emulate_jpeg_size thread_level low_memory near_lossless exact "
          "use_delta_palette use_sharp_yuv qmin qmax").split()
WRITER = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t, ctypes.c_void_p)


class Config(ctypes.Structure):
    _fields_ = [(n, ctypes.c_float if n in ("quality", "target_psnr") else ctypes.c_int) for n in CONFIG]


class Picture(ctypes.Structure):
    _fields_ = [("use_argb", ctypes.c_int), ("csp", ctypes.c_int), ("w", ctypes.c_int), ("h", ctypes.c_int),
                ("yuv", ctypes.c_void_p * 3), ("strides", ctypes.c_int * 2), ("a", ctypes.c_void_p),
                ("a_stride", ctypes.c_int), ("pad1", ctypes.c_uint32 * 2), ("argb", ctypes.c_void_p),
                ("argb_stride", ctypes.c_int), ("pad2", ctypes.c_uint32 * 3), ("writer", WRITER),
                ("rest", ctypes.c_uint8 * 400)]


def webp(im, quality=75.0, **options):
    libs = Path(PIL.__file__).parent.parent / "pillow.libs"
    for dep in glob.glob(str(libs / "libsharpyuv*")):
        ctypes.CDLL(dep, ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(glob.glob(str(libs / "libwebp-*"))[0])
    config, pic, out = Config(), Picture(), []
    lib.WebPConfigInitInternal(ctypes.byref(config), 0, ctypes.c_float(quality), 0x20F)
    for key, value in options.items():
        setattr(config, key, value)
    lib.WebPPictureInitInternal(ctypes.byref(pic), 0x20F)
    (pic.w, pic.h), pic.use_argb = im.size, config.lossless
    lib.WebPPictureImportRGBA(ctypes.byref(pic), im.convert("RGBA").tobytes(), im.width * 4)
    writer = WRITER(lambda data, n, _: (out.append(ctypes.string_at(data, n)), 1)[1])
    pic.writer = writer
    assert lib.WebPEncode(ctypes.byref(config), ctypes.byref(pic))
    lib.WebPPictureFree(ctypes.byref(pic))
    return b"".join(out)


clear = scene(45, 35, alpha=True)
add("normal.webp", webp(photo, segments=4, filter_strength=60, filter_sharpness=3, partitions=2))
add("simple.webp", webp(photo, 20.0, filter_type=0, filter_strength=80))
add("subblock.webp", webp(photo, 98.0, method=6))
for i, name in enumerate(["none", "horizontal", "vertical", "gradient"]):
    # Rewrites the ALPH filter bits of an unfiltered raw plane.
    data = bytearray(webp(clear, 50.0, alpha_compression=0, alpha_filtering=0))
    data[data.index(b"ALPH") + 8] = i << 2
    add(f"alpha-{name}.webp", bytes(data))
add("alpha-packed.webp", webp(clear, 50.0, alpha_compression=1, alpha_filtering=2))
add("lossless.webp", webp(clear, 100.0, lossless=1, method=6, exact=1))
add("lossless-fast.webp", webp(photo, 0.0, lossless=1, method=0))
for colors in (2, 4, 16, 200):
    flat = photo.quantize(colors).convert("RGB")
    add(f"palette{colors}.webp", webp(flat, 100.0, lossless=1, method=6))


# --- Animations, composited here directly from the format specifications.
def composite(size, frames):
    """Frames are (x, y, image, dispose, blend) with binary alpha."""
    canvas, out = Image.new("RGBA", size), []
    for x, y, im, dispose, blend in frames:
        before = canvas.copy()
        canvas.paste(im, (x, y), im if blend else None)
        out.append(canvas.copy())
        if dispose == 1:
            canvas.paste((0, 0, 0, 0), (x, y, x + im.width, y + im.height))
        elif dispose == 2:
            canvas = before
    return out


def binary(im):
    return Image.composite(im, Image.new("RGBA", im.size), im.getchannel("A").point(lambda a: 255 * (a > 127)))


base = binary(scene(24, 18, alpha=True))
patch = binary(scene(9, 7, alpha=True))
moves = [(0, 0, base, 0, 0), (3, 2, patch, 1, 1), (10, 8, patch, 2, 1), (12, 1, patch, 0, 0), (0, 9, patch, 0, 1)]
body, seq = b"", 0
for i, (x, y, im, dispose, blend) in enumerate(moves):
    body += chunk(b"fcTL", struct.pack(">IIIIIHHBB", seq, *im.size, x, y, 1 + i, 0, dispose, blend))
    z = zlib.compress(scanlines(np.array(im).astype(int), 8, 0), 9)
    body += chunk(b"IDAT", z) if i == 0 else chunk(b"fdAT", struct.pack(">I", seq + 1) + z)
    seq += 1 if i == 0 else 2
add("anim.png", png(24, 18, 6, 8, 0, body, chunk(b"acTL", struct.pack(">II", len(moves), 3))),
    composite((24, 18), moves), [10, 20, 30, 40, 50], plays=3)

out, shown = b"GIF89a" + struct.pack("<HHBBB", 24, 18, 0, 0, 0), []
out += b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00"
for i, (x, y, im, dispose, _) in enumerate(moves):
    index = im.convert("RGB").quantize(31)
    a = np.array(index)
    a[np.array(im)[..., 3] == 0] = 31
    pal = (index.getpalette() + [0] * 96)[:93] + [0, 0, 0]
    index = Image.fromarray(a, "P")
    index.putpalette(pal)
    # Pillow honors the interlace request only for sides of 16 or more.
    one = save(index, "GIF", interlace=1, optimize=False)
    start = one.index(b"\x2c" + struct.pack("<HHHH", 0, 0, *im.size)) + 9
    lzw = one[start + 1 + (3 * (2 << (one[start] & 7)) if one[start] & 0x80 else 0):-1]
    out += b"\x21\xf9\x04" + struct.pack("<BHBB", (dispose + 1) << 2 | 1, i + 1, 31, 0)
    out += b"\x2c" + struct.pack("<HHHHB", x, y, *im.size, 0x84 | one[start] & 0x40) + bytes(pal) + lzw
    rgba = index.convert("RGBA")
    rgba.putalpha(im.getchannel("A"))
    shown.append((x, y, rgba, dispose, 1))
add("anim.gif", out + b";", composite((24, 18), shown), [10, 20, 30, 40, 50], plays=0)

frames = [scene(24, 18, alpha=True) for _ in range(4)]
for i, im in enumerate(frames[1:]):
    im.paste(frames[0].crop((0, 0, 24, 12)), (0, 0))
    im.paste(patch.resize((6, 5)), (i * 5, 3))
data = save(frames[0], "WEBP", save_all=True, append_images=frames[1:], duration=[70, 80, 90, 100],
            loop=2, quality=60, allow_mixed=True)
im, shown = Image.open(io.BytesIO(data)), []
for i in range(im.n_frames):
    im.seek(i)
    shown.append(im.copy())
add("anim.webp", data, shown, [70, 80, 90, 100], plays=2)
add("still.gif", save(photo.quantize(256), "GIF"))


# --- BMP and ICO.
def bmp(w, h, bits, compression, pixels, table=b"", header=40):
    if header == 12:
        info = struct.pack("<IHHHH", 12, w, h, 1, bits)
    else:
        info = struct.pack("<IiiHHIIiiII", 40, w, h, 1, bits, compression, len(pixels), 0, 0, 0, 0)
    offset = 14 + len(info) + len(table)
    return b"BM" + struct.pack("<IHHI", offset + len(pixels), 0, 0, offset) + info + table + pixels


raw = bytes(rng.integers(0, 256, 12 * 5, dtype=np.uint8))
for mode in ("1", "L", "RGB", "RGBA"):
    add(f"{mode.lower()}.bmp", save(clear.crop((5, 5, 18, 14)).convert(mode), "BMP"))
add("rgb555.bmp", bmp(5, 5, 16, 0, raw))
add("rgb565-topdown.bmp", bmp(5, -5, 16, 3, raw, struct.pack("<III", 0xF800, 0x7E0, 0x1F)))
add("os2.bmp", bmp(4, 5, 24, 0, raw, header=12))
gray = b"".join(bytes([i, i, i, 0]) for i in range(256))
# "aaa", then absolute "1,2,3"; end of line; delta (2, 0); "77"; end of bitmap.
rle = bytes([3, 97, 0, 3, 1, 2, 3, 0, 0, 0, 0, 2, 2, 0, 2, 77, 0, 1])
want = np.zeros((2, 6, 4), np.uint8)
want[1] = [[v, v, v, 255] for v in (97, 97, 97, 1, 2, 3)]
want[0, 2:4] = [77, 77, 77, 255]
add("rle8.bmp", bmp(6, 2, 8, 1, rle, gray), [Image.fromarray(want, "RGBA")])
table = b"".join(bytes([i * 17] * 3 + [0]) for i in range(16))
rle = bytes([5, 0x12, 0, 0, 0, 5, 0x34, 0x56, 0x70, 0, 0, 1])
want = np.array([[3, 4, 5, 6, 7], [1, 2, 1, 2, 1]], np.uint8)[..., None] * 17
want = np.concatenate([want.repeat(3, -1), np.full((2, 5, 1), 255, np.uint8)], -1)
add("rle4.bmp", bmp(5, 2, 4, 2, rle, table), [Image.fromarray(want, "RGBA")])
icon = scene(16, 16, alpha=True)
add("png.ico", save(icon, "ICO", sizes=[(16, 16)]))
add("bmp.ico", save(icon, "ICO", sizes=[(16, 16)], bitmap_format="bmp"))

(HERE / "manifest").write_text("\n".join(manifest) + "\n")
stale = {p.name for p in HERE.iterdir()} - {m.split()[0] for m in manifest} - {"manifest", "fixtures.py"}
for name in stale:
    os.remove(HERE / name)
print(f"{len(manifest)} fixtures")
