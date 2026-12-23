//! Host-side isolated visual compositor for `websho`.
//!
//! Keeps untrusted image decoding and software rasterization strictly outside
//! the page domain:
//! - Every untrusted image file decodes inside a fresh disposable
//!   `shoken::Store` running `shomado_image.wasm`, dropped immediately after
//!   extracting RGBA8 pixels.
//! - A dedicated lazy `shoken::Store` links `shomado_font.wasm` and
//!   `shomado_raster.wasm`, holding uploaded RGBA8 textures and rendering
//!   display lists emitted by the page domain to PNG bytes. Runs that do not
//!   query layout geometry or screenshots never instantiate this store.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use sha2::{Digest, Sha256};
use shoken::{Imports, InstanceConfig, InstanceId, Store, Val};

/// `raster_render` fixed-point unit for scale `1.0` (1/1024ths).
pub const SCALE_ONE: i32 = 1024;
/// Opaque white packed `Color` (`0xFFFF_FFFF`).
pub const BG_WHITE: i32 = -1;
/// Transparent packed `Color` (`0x0000_0000`).
pub const BG_TRANSPARENT: i32 = 0;

/// Largest decoded image accepted (16 megapixels).
const MAX_IMAGE_PIXELS: i64 = 1 << 24;
/// Maximum raw RGBA8 bytes pulled from a disposable `shomado_image` store (64 MiB).
const MAX_IMAGE_RGBA_BYTES: usize = (MAX_IMAGE_PIXELS as usize) * 4;
/// Maximum pixels per single `shomado_raster::raster_render` tile (matches `shomado_raster::MAX_PIXELS`).
const MAX_TILE_PIXELS: usize = 1 << 25;
/// Maximum total pixels for a strip-tiled full-page screenshot (64 megapixels).
const MAX_SCREENSHOT_PIXELS: usize = 1 << 26;
/// Maximum encoded PNG size pulled from `shomado_raster::raster_png` (64 MiB).
const MAX_PNG_BYTES: usize = 64 * 1024 * 1024;
/// Fuel cap for a single disposable image decode store (4B covers 16 MP decodes + pulls).
const IMAGE_DECODE_FUEL: u64 = 4_000_000_000;
/// Maximum cached decoded images per page.
const MAX_CACHED_IMAGES: usize = 512;
/// Maximum cached failed image URLs per page.
const MAX_FAILED_IMAGES: usize = 512;

fn url_digest(url: &str) -> [u8; 32] {
    Sha256::digest(url.as_bytes()).into()
}

/// Bundled SIL-OFL Liberation font descriptor shared by renderer and compositor.
struct BundledFont {
    weight: u16,
    italic: bool,
    families: &'static [&'static str],
    bytes: &'static [u8],
}

const BUNDLED_FONTS: &[BundledFont] = &[
    BundledFont {
        weight: 400,
        italic: false,
        families: &["liberation sans", "sans-serif", "arial"],
        bytes: include_bytes!("../../wasm/font/fonts/LiberationSans-Regular.ttf"),
    },
    BundledFont {
        weight: 400,
        italic: false,
        families: &["liberation serif", "serif", "times", "times new roman"],
        bytes: include_bytes!("../../wasm/font/fonts/LiberationSerif-Regular.ttf"),
    },
    BundledFont {
        weight: 400,
        italic: false,
        families: &["liberation mono", "monospace", "courier", "courier new"],
        bytes: include_bytes!("../../wasm/font/fonts/LiberationMono-Regular.ttf"),
    },
];

/// Encodes bundled font `index` into the `SVC_BROWSER_FONT` wire format:
/// `[weight: u16 le][italic: u8][family_count: u8]([len: u16 le][utf8])*[ttf_bytes...]`.
/// Returns `None` when `index` is past the end of the bundled font list.
pub fn encode_bundled_font(index: usize) -> Option<Vec<u8>> {
    let font = BUNDLED_FONTS.get(index)?;
    let mut out = Vec::with_capacity(64 + font.bytes.len());
    out.extend_from_slice(&font.weight.to_le_bytes());
    out.push(u8::from(font.italic));
    out.push(font.families.len() as u8);
    for family in font.families {
        out.extend_from_slice(&(family.len() as u16).to_le_bytes());
        out.extend_from_slice(family.as_bytes());
    }
    out.extend_from_slice(font.bytes);
    Some(out)
}

/// Decoded straight-alpha RGBA8 image produced by a disposable decode store.
#[derive(Clone, Debug)]
pub struct DecodedImage {
    pub width: i32,
    pub height: i32,
    pub rgba: Vec<u8>,
}

/// Cached compositor image handle and natural dimensions.
///
/// `handle == 0` indicates decoded dimensions were preserved for layout even
/// though raster texture upload hit the per-page pixel or cache budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageHandleInfo {
    pub handle: i64,
    pub width: i32,
    pub height: i32,
}

/// Latest serialized display list submitted by the page domain.
#[derive(Clone, Debug)]
pub struct PaintSnapshot {
    pub page_w: i32,
    pub page_h: i32,
    pub display_list: Vec<u8>,
}

struct RasterStore {
    store: Store,
    raster: InstanceId,
}

/// Isolated host compositor owning lazy `shomado_font` + `shomado_raster`
/// execution and per-page decoded image caches.
///
/// Cache keys are fixed 32-byte SHA-256 digests so arbitrarily large `data:`
/// URLs cannot amplify host heap memory.
#[derive(Default)]
pub struct Compositor {
    raster: Option<RasterStore>,
    images: BTreeMap<[u8; 32], ImageHandleInfo>,
    failed_urls: BTreeSet<[u8; 32]>,
}

impl Compositor {
    /// Drops the rasterizer store and all per-page cached images (called on navigation).
    pub fn reset(&mut self) {
        self.raster = None;
        self.images.clear();
        self.failed_urls.clear();
    }

    /// Looks up a previously decoded image URL without triggering I/O or decode.
    pub fn cached_image(&self, url: &str) -> Option<ImageHandleInfo> {
        self.images.get(&url_digest(url)).copied()
    }

    /// Returns `true` if `url` already failed to load or decode on this page.
    pub fn is_failed_image(&self, url: &str) -> bool {
        self.failed_urls.contains(&url_digest(url))
    }

    /// Marks `url` as failed on this page so layout queries do not re-fetch it.
    pub fn mark_failed_image(&mut self, url: &str) {
        if self.failed_urls.len() < MAX_FAILED_IMAGES {
            self.failed_urls.insert(url_digest(url));
        }
    }

    /// Decodes `raw_bytes` inside a disposable `shomado_image` store, uploads
    /// the resulting RGBA8 texture to the lazy `shomado_raster` store, and
    /// caches the handle under `url`.
    ///
    /// When raster texture memory or the cache entry cap is exhausted, returns
    /// the decoded `(width, height)` with `handle = 0` so layout preserves
    /// accurate geometry even when pixels cannot be uploaded.
    pub fn decode_and_cache_image(
        &mut self,
        url: &str,
        raw_bytes: &[u8],
    ) -> Result<ImageHandleInfo, String> {
        let key = url_digest(url);
        if let Some(&info) = self.images.get(&key) {
            return Ok(info);
        }
        let decoded = decode_image_isolated(raw_bytes)?;
        if self.images.len() >= MAX_CACHED_IMAGES {
            return Ok(ImageHandleInfo {
                handle: 0,
                width: decoded.width,
                height: decoded.height,
            });
        }
        let rs = self.ensure_raster()?;
        let handle =
            match stage_bytes(&mut rs.store, rs.raster, "raster", &decoded.rgba).and_then(|()| {
                call_i64(
                    &mut rs.store,
                    rs.raster,
                    "raster_image",
                    &[Val::I32(decoded.width), Val::I32(decoded.height)],
                )
            }) {
                Ok(h) if h > 0 => h,
                // Preserve decoded natural dimensions for layout when raster hits its byte/slot cap.
                Ok(_) | Err(_) => 0,
            };
        let info = ImageHandleInfo {
            handle,
            width: decoded.width,
            height: decoded.height,
        };
        self.images.insert(key, info);
        Ok(info)
    }

    /// Renders a display list region `(x, y, width, height)` in device pixels at
    /// `scale_fixed` (1/1024ths) over `background` and returns PNG bytes.
    ///
    /// Regions larger than `shomado_raster::MAX_PIXELS` (2^25) are rendered in
    /// horizontal strips while keeping the display list staged, up to
    /// [`MAX_SCREENSHOT_PIXELS`].
    #[allow(clippy::too_many_arguments)]
    pub fn render_png(
        &mut self,
        display_list: &[u8],
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        scale_fixed: i32,
        background: i32,
    ) -> Result<Vec<u8>, String> {
        self.render_png_with_tile_limit(
            display_list,
            x,
            y,
            width,
            height,
            scale_fixed,
            background,
            MAX_TILE_PIXELS,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_png_with_tile_limit(
        &mut self,
        display_list: &[u8],
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        scale_fixed: i32,
        background: i32,
        max_tile_pixels: usize,
    ) -> Result<Vec<u8>, String> {
        if width <= 0 || height <= 0 {
            return Err(format!(
                "invalid screenshot dimensions: {width}x{height} (must be positive)"
            ));
        }
        if scale_fixed <= 0 {
            return Err("invalid screenshot scale (must be positive)".to_owned());
        }
        let w_u = width as usize;
        let h_u = height as usize;
        let total_pixels = w_u
            .checked_mul(h_u)
            .ok_or_else(|| format!("screenshot dimensions {width}x{height} overflow"))?;
        if total_pixels > MAX_SCREENSHOT_PIXELS {
            return Err(format!(
                "screenshot dimensions {width}x{height} ({total_pixels} pixels) exceed maximum {MAX_SCREENSHOT_PIXELS} pixels"
            ));
        }

        let rs = self.ensure_raster()?;
        stage_bytes(&mut rs.store, rs.raster, "raster", display_list)?;

        if total_pixels <= max_tile_pixels {
            let expected_rgba = (total_pixels * 4) as i64;
            let frame_len = call_i64(
                &mut rs.store,
                rs.raster,
                "raster_render",
                &[
                    Val::I32(x),
                    Val::I32(y),
                    Val::I32(width),
                    Val::I32(height),
                    Val::I32(scale_fixed),
                    Val::I32(background),
                ],
            )?;
            if frame_len != expected_rgba {
                return Err(format!("raster_render failed (code {frame_len})"));
            }
            let png_len = call_i64(&mut rs.store, rs.raster, "raster_png", &[])?;
            if png_len <= 0 {
                return Err(format!("raster_png failed (code {png_len})"));
            }
            let read_len = call_i64(&mut rs.store, rs.raster, "raster_read_len", &[])?;
            if read_len != png_len {
                return Err(format!(
                    "raster_png length mismatch: reported {png_len}, staged {read_len}"
                ));
            }
            return pull_bytes(&mut rs.store, rs.raster, "raster", read_len, MAX_PNG_BYTES);
        }

        // Render in horizontal strips keeping the display list staged once.
        let strip_h = (max_tile_pixels / w_u).max(1).min(h_u);
        let rgba_bytes = total_pixels
            .checked_mul(4)
            .ok_or_else(|| "screenshot RGBA buffer overflow".to_owned())?;
        let mut stitched = Vec::with_capacity(rgba_bytes);
        let mut off_y = 0usize;
        while off_y < h_u {
            let cur_h = (h_u - off_y).min(strip_h);
            let cur_y = y
                .checked_add(i32::try_from(off_y).map_err(|_| "strip y overflow".to_owned())?)
                .ok_or_else(|| "strip y overflow".to_owned())?;
            let expected_strip = (w_u * cur_h * 4) as i64;
            let frame_len = call_i64(
                &mut rs.store,
                rs.raster,
                "raster_render",
                &[
                    Val::I32(x),
                    Val::I32(cur_y),
                    Val::I32(width),
                    Val::I32(cur_h as i32),
                    Val::I32(scale_fixed),
                    Val::I32(background),
                ],
            )?;
            if frame_len != expected_strip {
                return Err(format!("raster_render strip failed (code {frame_len})"));
            }
            let read_len = call_i64(&mut rs.store, rs.raster, "raster_read_len", &[])?;
            if read_len != expected_strip {
                return Err(format!(
                    "raster_render strip length mismatch: expected {expected_strip}, staged {read_len}"
                ));
            }
            let strip = pull_bytes(
                &mut rs.store,
                rs.raster,
                "raster",
                read_len,
                max_tile_pixels.saturating_mul(4),
            )?;
            stitched.extend_from_slice(&strip);
            off_y += cur_h;
        }
        encode_rgba_png(width as u32, height as u32, &stitched)
    }

    fn ensure_raster(&mut self) -> Result<&mut RasterStore, String> {
        if self.raster.is_none() {
            // `shomado_raster` enforces per-render `MAX_WORK`, `MAX_PIXELS`,
            // and `MAX_IMAGE_BYTES` limits, so the persistent compositor store
            // uses default unlimited fuel and never wedges across repeated
            // screenshots in one session.
            let cfg = InstanceConfig {
                max_memory_pages: 8192,
                stack_bytes: 1 << 20,
                ..InstanceConfig::default()
            };
            let mut store = Store::new(cfg);
            let font = store
                .instantiate(crate::font::compiled_module(), &Imports::new())
                .map_err(|e| format!("instantiate compositor font: {e:?}"))?;
            // Open bundled fonts in identical order to the page domain so
            // font handles in display lists match 1:1.
            for (idx, bf) in BUNDLED_FONTS.iter().enumerate() {
                stage_bytes(&mut store, font, "font", bf.bytes)?;
                let handle = call_i64(&mut store, font, "font_open", &[Val::I32(0)])?;
                let expected = (1i64 << 32) | (idx as i64);
                if handle != expected {
                    return Err(format!(
                        "compositor font_open handle mismatch: got {handle}, expected {expected}"
                    ));
                }
            }
            let mut imports = Imports::new();
            imports.add_instance("font", &store, font);
            let raster = store
                .instantiate(crate::raster::compiled_module(), &imports)
                .map_err(|e| format!("instantiate compositor raster: {e:?}"))?;
            self.raster = Some(RasterStore { store, raster });
        }
        Ok(self.raster.as_mut().expect("initialized above"))
    }
}

/// Decodes the first frame of an untrusted image file in a fresh disposable
/// `shoken::Store` running `shomado_image.wasm`.
pub fn decode_image_isolated(bytes: &[u8]) -> Result<DecodedImage, String> {
    decode_image_isolated_inner(bytes).map(|(img, _fuel)| img)
}

fn decode_image_isolated_inner(bytes: &[u8]) -> Result<(DecodedImage, u64), String> {
    if bytes.is_empty() {
        return Err("empty image payload".to_owned());
    }
    let cfg = InstanceConfig {
        max_memory_pages: 4096,
        stack_bytes: 512 * 1024,
        fuel_budget: IMAGE_DECODE_FUEL,
        ..InstanceConfig::default()
    };
    let mut store = Store::new(cfg);
    let inst = store
        .instantiate(crate::image::compiled_module(), &Imports::new())
        .map_err(|e| format!("instantiate image decoder: {e:?}"))?;
    stage_bytes(&mut store, inst, "image", bytes)?;
    let head = call_i64(
        &mut store,
        inst,
        "image_open",
        &[Val::I64(MAX_IMAGE_PIXELS)],
    )?;
    if head < 0 {
        return Err(format!("image_open failed (code {head})"));
    }
    let w = ((head >> 24) & 0xFF_FFFF) as i32;
    let h = (head & 0xFF_FFFF) as i32;
    if w <= 0 || h <= 0 {
        return Err(format!("image_open reported invalid dimensions {w}x{h}"));
    }
    let pixels = i64::from(w)
        .checked_mul(i64::from(h))
        .ok_or_else(|| "decoded image pixel count overflow".to_owned())?;
    if pixels > MAX_IMAGE_PIXELS {
        return Err(format!(
            "decoded image {w}x{h} ({pixels} pixels) exceeds host limit {MAX_IMAGE_PIXELS}"
        ));
    }
    let next = call_i64(&mut store, inst, "image_next", &[])?;
    if next <= 0 {
        return Err(format!("image_next failed (code {next})"));
    }
    let expected_bytes = pixels
        .checked_mul(4)
        .ok_or_else(|| "decoded image byte size overflow".to_owned())?;
    let read_len = call_i64(&mut store, inst, "image_read_len", &[])?;
    if read_len != expected_bytes {
        return Err(format!(
            "image_next output length mismatch: expected {expected_bytes}, staged {read_len}"
        ));
    }
    let rgba = pull_bytes(&mut store, inst, "image", read_len, MAX_IMAGE_RGBA_BYTES)?;
    let consumed = store.fuel_consumed();
    Ok((
        DecodedImage {
            width: w,
            height: h,
            rgba,
        },
        consumed,
    ))
}

fn call_i64(store: &mut Store, inst: InstanceId, func: &str, args: &[Val]) -> Result<i64, String> {
    let ret = store
        .call(inst, func, args)
        .map_err(|e| format!("{func} trapped: {e:?}"))?;
    match ret.as_slice() {
        [Val::I64(v)] => Ok(*v),
        other => Err(format!("{func}: unexpected return {other:?}")),
    }
}

fn stage_bytes(
    store: &mut Store,
    inst: InstanceId,
    prefix: &str,
    bytes: &[u8],
) -> Result<(), String> {
    let len = i32::try_from(bytes.len()).map_err(|_| format!("{prefix}: payload too large"))?;
    let reset = format!("{prefix}_stage_reset");
    let rc = call_i64(store, inst, &reset, &[Val::I32(len)])?;
    if rc < 0 {
        return Err(format!("{reset} failed (code {rc})"));
    }
    let push = format!("{prefix}_push_u64");
    for chunk in bytes.chunks(8) {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        let rc = call_i64(
            store,
            inst,
            &push,
            &[
                Val::I64(i64::from_le_bytes(word)),
                Val::I32(chunk.len() as i32),
            ],
        )?;
        if rc < 0 {
            return Err(format!("{push} failed (code {rc})"));
        }
    }
    Ok(())
}

fn pull_bytes(
    store: &mut Store,
    inst: InstanceId,
    prefix: &str,
    len: i64,
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    let n = usize::try_from(len).map_err(|_| format!("{prefix}: invalid output length {len}"))?;
    if n > max_bytes {
        return Err(format!(
            "{prefix}: output length {n} exceeds host limit {max_bytes}"
        ));
    }
    let pull = format!("{prefix}_pull_u64");
    let mut out = Vec::with_capacity(n.saturating_add(8));
    while out.len() < n {
        let word = call_i64(store, inst, &pull, &[Val::I32(out.len() as i32)])?;
        out.extend_from_slice(&word.to_le_bytes());
    }
    out.truncate(n);
    Ok(out)
}

/// Pure-Rust PNG encoder for stitched multi-strip RGBA8 screenshots.
fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let row_bytes = (width as usize)
        .checked_mul(4)
        .ok_or_else(|| "PNG row width overflow".to_owned())?;
    let expected = row_bytes
        .checked_mul(height as usize)
        .ok_or_else(|| "PNG buffer size overflow".to_owned())?;
    if rgba.len() != expected {
        return Err("PNG RGBA buffer size mismatch".to_owned());
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    for row in rgba.chunks_exact(row_bytes) {
        encoder
            .write_all(&[0u8])
            .and_then(|()| encoder.write_all(row))
            .map_err(|e| format!("PNG zlib compress failed: {e}"))?;
    }
    let idat = encoder
        .finish()
        .map_err(|e| format!("PNG zlib finish failed: {e}"))?;

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // 8-bit depth
    ihdr[9] = 6; // RGBA color type

    let mut out = Vec::with_capacity(64 + idat.len());
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    write_png_chunk(&mut out, *b"IHDR", &ihdr);
    write_png_chunk(&mut out, *b"IDAT", &idat);
    write_png_chunk(&mut out, *b"IEND", &[]);
    Ok(out)
}

fn write_png_chunk(out: &mut Vec<u8>, tag: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&tag);
    out.extend_from_slice(data);
    let crc = crc32_ieee(&tag, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32_ieee(tag: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(data.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::{
        BG_WHITE, Compositor, IMAGE_DECODE_FUEL, MAX_CACHED_IMAGES, SCALE_ONE,
        decode_image_isolated, decode_image_isolated_inner, encode_bundled_font,
    };

    #[test]
    fn bundled_font_encoding_covers_three_families_and_terminates() {
        for idx in 0..3 {
            let enc = encode_bundled_font(idx).expect("bundled font exists");
            assert!(enc.len() > 100_000, "font {idx} should include TTF data");
            let weight = u16::from_le_bytes([enc[0], enc[1]]);
            assert_eq!(weight, 400);
            assert_eq!(enc[2], 0);
            assert!(enc[3] >= 3);
        }
        assert!(encode_bundled_font(3).is_none());
    }

    #[test]
    fn compositor_renders_png_and_isolated_image_decoder_roundtrips_and_rejects_corrupt() {
        let mut comp = Compositor::default();
        // Empty display list renders solid white 4x3 PNG.
        let png = comp
            .render_png(&[], 0, 0, 4, 3, SCALE_ONE, BG_WHITE)
            .expect("render png");
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

        // Decode that PNG in a disposable isolated shomado_image store.
        let decoded = decode_image_isolated(&png).expect("decode valid png");
        assert_eq!((decoded.width, decoded.height), (4, 3));
        assert_eq!(decoded.rgba.len(), 4 * 3 * 4);
        assert!(
            decoded
                .rgba
                .as_chunks::<4>()
                .0
                .iter()
                .all(|&px| px == [255, 255, 255, 255])
        );

        // Cache hit returns identical handle without re-decoding.
        let h1 = comp
            .decode_and_cache_image("https://example.test/a.png", &png)
            .expect("cache image");
        let h2 = comp
            .decode_and_cache_image("https://example.test/a.png", b"ignored-on-hit")
            .expect("cache hit");
        assert_eq!(h1, h2);

        // Hostile / corrupt payloads fail cleanly in disposable stores.
        assert!(decode_image_isolated(b"").is_err());
        assert!(decode_image_isolated(b"not-an-image-at-all").is_err());
        assert!(decode_image_isolated(&png[..20]).is_err());
    }

    #[test]
    fn compositor_strip_tiling_matches_single_tile_and_rejects_excessive_pixels() {
        let mut comp = Compositor::default();
        let single = comp
            .render_png_with_tile_limit(&[], 0, 0, 32, 24, SCALE_ONE, BG_WHITE, 1024)
            .expect("single tile png");
        let tiled = comp
            .render_png_with_tile_limit(&[], 0, 0, 32, 24, SCALE_ONE, BG_WHITE, 128)
            .expect("strip-tiled png");
        let dec_single = decode_image_isolated(&single).expect("decode single");
        let dec_tiled = decode_image_isolated(&tiled).expect("decode tiled");
        assert_eq!((dec_tiled.width, dec_tiled.height), (32, 24));
        assert_eq!(dec_single.rgba, dec_tiled.rgba);

        let err = comp
            .render_png(&[], 0, 0, 16_384, 16_384, SCALE_ONE, BG_WHITE)
            .expect_err("oversized screenshot must error clearly");
        assert!(err.contains("exceed maximum"), "got: {err}");
    }

    #[test]
    fn compositor_cache_overflow_preserves_decoded_natural_dimensions_and_fuel_scales() {
        let mut comp = Compositor::default();
        // Verify a 512x512 (0.25 MP) PNG decodes well within the 4B fuel budget.
        let big_png = comp
            .render_png(&[], 0, 0, 512, 512, SCALE_ONE, BG_WHITE)
            .expect("render 512x512 png");
        let (dec_big, fuel) = decode_image_isolated_inner(&big_png).expect("decode 512x512");
        assert_eq!((dec_big.width, dec_big.height), (512, 512));
        assert!(
            fuel * 64 < IMAGE_DECODE_FUEL,
            "0.25 MP decode used {fuel} fuel; 16 MP projection exceeds {IMAGE_DECODE_FUEL}"
        );

        // Fill the cache to MAX_CACHED_IMAGES, then verify overflow preserves (w, h) with handle=0.
        let tiny_png = comp
            .render_png(&[], 0, 0, 7, 5, SCALE_ONE, BG_WHITE)
            .expect("render tiny png");
        for i in 0..MAX_CACHED_IMAGES {
            let info = comp
                .decode_and_cache_image(&format!("https://example.test/{i}.png"), &tiny_png)
                .expect("cache fill");
            assert!(info.handle > 0);
        }
        let overflow = comp
            .decode_and_cache_image("https://example.test/overflow.png", &tiny_png)
            .expect("overflow must still return natural dimensions");
        assert_eq!(overflow.handle, 0);
        assert_eq!((overflow.width, overflow.height), (7, 5));
    }
}
