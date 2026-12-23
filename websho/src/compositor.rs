//! Host-side isolated visual compositor for `websho`.
//!
//! Keeps untrusted image decoding and software rasterization strictly outside
//! the page domain:
//! - Every untrusted image file decodes inside a fresh disposable
//!   `shoken::Store` running `shomado_image.wasm`, dropped immediately after
//!   extracting RGBA8 pixels.
//! - A dedicated lazy `shoken::Store` links `shomado_font.wasm` and
//!   `shomado_raster.wasm`, holding uploaded RGBA8 textures and rendering
//!   display lists emitted by the page domain to PNG bytes. Non-visual runs
//!   (`--eval`, `--dump-dom`) never instantiate this store.

use std::collections::{BTreeMap, BTreeSet};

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
/// Fuel cap for a single disposable image decode store.
const IMAGE_DECODE_FUEL: u64 = 250_000_000;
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
    pub fn decode_and_cache_image(
        &mut self,
        url: &str,
        raw_bytes: &[u8],
    ) -> Result<ImageHandleInfo, String> {
        let key = url_digest(url);
        if let Some(&info) = self.images.get(&key) {
            return Ok(info);
        }
        if self.images.len() >= MAX_CACHED_IMAGES {
            return Err("per-page image cache limit exceeded".to_owned());
        }
        let decoded = decode_image_isolated(raw_bytes)?;
        let rs = self.ensure_raster()?;
        stage_bytes(&mut rs.store, rs.raster, "raster", &decoded.rgba)?;
        let handle = call_i64(
            &mut rs.store,
            rs.raster,
            "raster_image",
            &[Val::I32(decoded.width), Val::I32(decoded.height)],
        )?;
        if handle <= 0 {
            return Err(format!("raster_image failed (code {handle})"));
        }
        let info = ImageHandleInfo {
            handle,
            width: decoded.width,
            height: decoded.height,
        };
        self.images.insert(key, info);
        Ok(info)
    }

    /// Renders a display list tile `(x, y, width, height)` in device pixels at
    /// `scale_fixed` (1/1024ths) over `background` and returns PNG bytes.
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
        if width <= 0 || height <= 0 {
            return Err(format!(
                "invalid screenshot dimensions: {width}x{height} (must be positive)"
            ));
        }
        if scale_fixed <= 0 {
            return Err("invalid screenshot scale (must be positive)".to_owned());
        }
        let rs = self.ensure_raster()?;
        stage_bytes(&mut rs.store, rs.raster, "raster", display_list)?;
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
        if frame_len < 0 {
            return Err(format!("raster_render failed (code {frame_len})"));
        }
        let png_len = call_i64(&mut rs.store, rs.raster, "raster_png", &[])?;
        if png_len < 0 {
            return Err(format!("raster_png failed (code {png_len})"));
        }
        pull_bytes(&mut rs.store, rs.raster, "raster", png_len)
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
    let next = call_i64(&mut store, inst, "image_next", &[])?;
    if next <= 0 {
        return Err(format!("image_next failed (code {next})"));
    }
    let w = ((head >> 24) & 0xFF_FFFF) as i32;
    let h = (head & 0xFF_FFFF) as i32;
    let pixel_bytes = i64::from(w)
        .checked_mul(i64::from(h))
        .and_then(|p| p.checked_mul(4))
        .ok_or_else(|| "decoded image byte size overflow".to_owned())?;
    let rgba = pull_bytes(&mut store, inst, "image", pixel_bytes)?;
    Ok(DecodedImage {
        width: w,
        height: h,
        rgba,
    })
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
) -> Result<Vec<u8>, String> {
    let n = usize::try_from(len).map_err(|_| format!("{prefix}: invalid output length {len}"))?;
    let pull = format!("{prefix}_pull_u64");
    let mut out = Vec::with_capacity(n + 8);
    while out.len() < n {
        let word = call_i64(store, inst, &pull, &[Val::I32(out.len() as i32)])?;
        out.extend_from_slice(&word.to_le_bytes());
    }
    out.truncate(n);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{BG_WHITE, Compositor, SCALE_ONE, decode_image_isolated, encode_bundled_font};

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
}
