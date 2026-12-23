//! Direct bridge and native JS bindings for `shomado-font` and `shomado-layout`
//! plus host broker visual RPCs (`SVC_BROWSER_FONT`, `SVC_BROWSER_IMAGE`,
//! `SVC_BROWSER_PAINT`).
//!
//! Keeps page domains pixel-free: images return only `(image_id, width, height)`
//! metadata from host-side disposable decode stores, and screenshots submit the
//! compact serialized display list directly over `OP_IPC_CALL`.

use sho_abi::broker::{SVC_BROWSER_FONT, SVC_BROWSER_IMAGE, SVC_BROWSER_PAINT};

use crate::browser::bridge::{DocEngine, DomError, NodeId};
use crate::browser::state::{browser_state, browser_state_mut};
use crate::ext::HostFnCallback;
use crate::gc::PropertyAttrs;
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsThrow, JsValue};

/// Fixed-point denominator used by `shomado-layout` coordinates (1/64 CSS px).
#[cfg(target_arch = "wasm32")]
const LAYOUT_FIXED_ONE: f64 = 64.0;
/// Maximum fonts loaded from the host broker during page boot.
const MAX_BOOT_FONTS: u8 = 32;

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "font")]
unsafe extern "C" {
    fn font_stage_reset(cap: i32) -> i64;
    fn font_push_u64(word: i64, count: i32) -> i64;
    fn font_open(face_index: i32) -> i64;
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "layout")]
unsafe extern "C" {
    fn layout_stage_reset(cap: i32) -> i64;
    fn layout_push_u64(word: i64, count: i32) -> i64;
    fn layout_pull_u64(offset: i32) -> i64;
    fn layout_viewport(width: i32, height: i32) -> i64;
    fn layout_font(font: i64, weight: i32, italic: i32) -> i64;
    fn layout_natural(node: NodeId, image: i64, width: i32, height: i32) -> i64;
    fn layout_image(image: i64, width: i32, height: i32) -> i64;
    fn layout_missing_images() -> i64;
    fn layout_update(sheet: NodeId, doc: NodeId) -> i64;
    fn layout_invalidate() -> i64;
    fn layout_rects(node: NodeId, kind: i32) -> i64;
    fn layout_metrics(node: NodeId) -> i64;
    fn layout_scroll(node: NodeId, x: i32, y: i32) -> i64;
    fn layout_hit(x: i32, y: i32) -> i64;
    fn layout_hits(x: i32, y: i32) -> i64;
    fn layout_control_value(node: NodeId, clear: i32) -> i64;
    fn layout_control_checked(node: NodeId, state: i32) -> i64;
    fn layout_page_size() -> i64;
    fn layout_paint() -> i64;
}

#[cfg(target_arch = "wasm32")]
fn check_rc(rc: i64) -> Result<i64, DomError> {
    if rc < 0 {
        Err(DomError::from_i64(rc))
    } else {
        Ok(rc)
    }
}

#[cfg(target_arch = "wasm32")]
fn stage_font_bytes(bytes: &[u8]) -> Result<(), DomError> {
    let cap = i32::try_from(bytes.len()).map_err(|_| DomError::Limit)?;
    // SAFETY: `font_stage_reset` is a scalar `shomado-font` WASM import.
    check_rc(unsafe { font_stage_reset(cap) })?;
    for chunk in bytes.chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        let word = i64::from_le_bytes(buf);
        // SAFETY: `font_push_u64` is a scalar `shomado-font` staging import.
        check_rc(unsafe { font_push_u64(word, chunk.len() as i32) })?;
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn stage_layout_bytes(bytes: &[u8]) -> Result<(), DomError> {
    let cap = i32::try_from(bytes.len()).map_err(|_| DomError::Limit)?;
    // SAFETY: `layout_stage_reset` is a scalar `shomado-layout` WASM import.
    check_rc(unsafe { layout_stage_reset(cap) })?;
    for chunk in bytes.chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        let word = i64::from_le_bytes(buf);
        // SAFETY: `layout_push_u64` is a scalar `shomado-layout` staging import.
        check_rc(unsafe { layout_push_u64(word, chunk.len() as i32) })?;
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn pull_layout_bytes(len: i64) -> Result<Vec<u8>, DomError> {
    let n = usize::try_from(len).map_err(|_| DomError::Invalid)?;
    let mut out = Vec::with_capacity(n);
    let mut off = 0usize;
    while off < n {
        // SAFETY: `layout_pull_u64` is a scalar `shomado-layout` output import.
        let word = unsafe { layout_pull_u64(off as i32) };
        let take = (n - off).min(8);
        out.extend_from_slice(&word.to_le_bytes()[..take]);
        off += take;
    }
    Ok(out)
}

#[cfg(target_arch = "wasm32")]
fn pull_layout_words(count: i64) -> Result<Vec<i64>, DomError> {
    let n = usize::try_from(count).map_err(|_| DomError::Invalid)?;
    let mut out = Vec::with_capacity(n);
    for idx in 0..n {
        let off = i32::try_from(idx.saturating_mul(8)).map_err(|_| DomError::Limit)?;
        // SAFETY: `layout_pull_u64` is a scalar `shomado-layout` output import.
        out.push(unsafe { layout_pull_u64(off) });
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
struct NativeStyles<'a> {
    sheet: &'a mut shomado_css::Sheet,
    dom: &'a shomado_dom::Dom,
    set: &'a shomado_css::PropertySet,
}

#[cfg(not(target_arch = "wasm32"))]
impl shomado_layout::peers::Styles for NativeStyles<'_> {
    fn styles(&mut self, node: NodeId, pseudo: i32, out: &mut Vec<u8>) -> Result<bool, DomError> {
        let pseudo = match pseudo {
            0 => None,
            n => Some(shomado_css::Pseudo::from_i32(n).ok_or(DomError::Invalid)?),
        };
        match self.sheet.styles(self.dom, node, pseudo, self.set, out) {
            Err(DomError::Missing) if pseudo.is_some() => Ok(false),
            other => other.map(|()| true),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct NativeFonts<'a> {
    store: &'a shomado_font::FontStore,
}

#[cfg(not(target_arch = "wasm32"))]
impl shomado_layout::peers::Fonts for NativeFonts<'_> {
    fn info(&mut self, font: i64, key: shomado_layout::peers::FontKey) -> Result<i64, DomError> {
        let f = self.store.get(font).map_err(|_| DomError::Stale)?;
        let m = f.metrics();
        Ok(match key {
            shomado_layout::peers::FontKey::UnitsPerEm => i64::from(m.units_per_em),
            shomado_layout::peers::FontKey::Ascent => i64::from(m.ascent),
            shomado_layout::peers::FontKey::Descent => i64::from(m.descent),
            shomado_layout::peers::FontKey::LineGap => i64::from(m.line_gap),
            shomado_layout::peers::FontKey::XHeight => i64::from(m.x_height),
            shomado_layout::peers::FontKey::AverageWidth => i64::from(m.average_width),
            shomado_layout::peers::FontKey::MaxWidth => i64::from(m.max_width),
        })
    }

    fn shape(
        &mut self,
        font: i64,
        text: &str,
        flags: i32,
        out: &mut Vec<sho_gfx::glyph::Glyph>,
    ) -> Result<(), DomError> {
        let f = self.store.get(font).map_err(|_| DomError::Stale)?;
        let glyphs = f.shape(text, flags as u32).map_err(|_| DomError::Limit)?;
        out.extend(glyphs);
        Ok(())
    }
}

impl DocEngine {
    /// Opens face `face_index` of font file `bytes` in `shomado-font`.
    pub fn font_open(&mut self, bytes: &[u8], face_index: i32) -> Result<i64, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_font_bytes(bytes)?;
            // SAFETY: `font_open` is a scalar `shomado-font` WASM import.
            check_rc(unsafe { font_open(face_index) })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let idx = usize::try_from(face_index).map_err(|_| DomError::Invalid)?;
            self.fonts.open(bytes.to_vec(), idx).map_err(|e| match e {
                shomado_font::FontError::Stale => DomError::Stale,
                shomado_font::FontError::Limit => DomError::Limit,
                shomado_font::FontError::Missing => DomError::Missing,
                shomado_font::FontError::Malformed | shomado_font::FontError::Unsupported => {
                    DomError::Invalid
                }
            })
        }
    }

    /// Sets the layout viewport size in CSS pixels.
    pub fn layout_viewport(&mut self, width: i32, height: i32) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `layout_viewport` is a scalar `shomado-layout` WASM import.
            check_rc(unsafe { layout_viewport(width, height) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.layout.set_viewport(width, height);
            Ok(())
        }
    }

    /// Registers an opened font handle under `family` with `weight` and `italic`.
    pub fn layout_font(
        &mut self,
        family: &str,
        font: i64,
        weight: u16,
        italic: bool,
    ) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_layout_bytes(family.as_bytes())?;
            // SAFETY: `layout_font` is a scalar `shomado-layout` WASM import.
            check_rc(unsafe { layout_font(font, i32::from(weight), i32::from(italic)) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.layout.add_font(family, weight, italic, font);
            Ok(())
        }
    }

    /// Sets natural size and compositor image handle for replaced element `node`.
    pub fn layout_natural(
        &mut self,
        node: NodeId,
        image: i64,
        width: i32,
        height: i32,
    ) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `layout_natural` is a scalar `shomado-layout` WASM import.
            check_rc(unsafe { layout_natural(node, image, width, height) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let side = |v: i32| (v >= 0).then_some(f64::from(v));
            self.layout.set_natural(
                node,
                shomado_layout::Natural {
                    width: side(width),
                    height: side(height),
                    image,
                },
            );
            Ok(())
        }
    }

    /// Provides decoded image metadata behind stylesheet `url()`.
    pub fn layout_image(
        &mut self,
        url: &str,
        image: i64,
        width: i32,
        height: i32,
    ) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_layout_bytes(url.as_bytes())?;
            // SAFETY: `layout_image` is a scalar `shomado-layout` WASM import.
            check_rc(unsafe { layout_image(image, width, height) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let side = |v: i32| (v >= 0).then_some(f64::from(v));
            self.layout.set_image(
                url,
                shomado_layout::Natural {
                    width: side(width),
                    height: side(height),
                    image,
                },
            );
            Ok(())
        }
    }

    /// Returns stylesheet image URLs still lacking an image.
    pub fn layout_missing_images(&self) -> Result<Vec<String>, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `layout_missing_images` is a scalar `shomado-layout` WASM import.
            let len = check_rc(unsafe { layout_missing_images() })?;
            let bytes = pull_layout_bytes(len)?;
            let text = String::from_utf8(bytes).map_err(|_| DomError::Invalid)?;
            Ok(text
                .lines()
                .filter(|line| !line.is_empty())
                .map(str::to_owned)
                .collect())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(self
                .layout
                .missing_images()
                .into_iter()
                .map(str::to_owned)
                .collect())
        }
    }

    /// Updates layout for document `doc` using stylesheet `sheet`.
    pub fn layout_update(&mut self, sheet: NodeId, doc: NodeId) -> Result<bool, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `layout_update` is a scalar `shomado-layout` WASM import.
            Ok(check_rc(unsafe { layout_update(sheet, doc) })? != 0)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.css.refresh(sheet)?;
            if self.layout_sheet != sheet {
                self.layout_sheet = sheet;
                self.layout.invalidate();
            }
            if self.css_prop_set.is_none() {
                let set = shomado_css::PropertySet::parse(shomado_layout::PROPERTIES)?;
                self.css_prop_set = Some(set);
            }
            let set = self.css_prop_set.as_ref().expect("initialized above");
            let sheet_ref = self.css.sheets.get_mut(&sheet).ok_or(DomError::Stale)?;
            let mut styles = NativeStyles {
                sheet: sheet_ref,
                dom: &self.dom,
                set,
            };
            let mut fonts = NativeFonts { store: &self.fonts };
            self.layout.update(&self.dom, doc, &mut styles, &mut fonts)
        }
    }

    /// Marks the current layout invalid so the next `layout_update` recomputes.
    pub fn layout_invalidate(&mut self) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `layout_invalidate` is a scalar `shomado-layout` WASM import.
            check_rc(unsafe { layout_invalidate() })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.layout.invalidate();
            Ok(())
        }
    }

    /// Returns rectangles (`[x, y, w, h]` in CSS px) for `node`, or empty if unboxed.
    pub fn layout_rects(&self, node: NodeId, kind: i32) -> Result<Vec<[f64; 4]>, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `layout_rects` is a scalar `shomado-layout` WASM import.
            let rc = unsafe { layout_rects(node, kind) };
            if rc == DomError::Missing as i64 {
                return Ok(Vec::new());
            }
            let count = check_rc(rc)?;
            let words = pull_layout_words(count.checked_mul(4).ok_or(DomError::Limit)?)?;
            let mut out = Vec::with_capacity(count as usize);
            for chunk in words.as_chunks::<4>().0 {
                out.push([
                    chunk[0] as f64 / LAYOUT_FIXED_ONE,
                    chunk[1] as f64 / LAYOUT_FIXED_ONE,
                    chunk[2] as f64 / LAYOUT_FIXED_ONE,
                    chunk[3] as f64 / LAYOUT_FIXED_ONE,
                ]);
            }
            Ok(out)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let kind = shomado_layout::RectKind::from_i32(kind).ok_or(DomError::Invalid)?;
            match self.layout.rects(node, kind) {
                Ok(rects) => Ok(rects
                    .into_iter()
                    .map(|r| {
                        [
                            f64::from(r.x),
                            f64::from(r.y),
                            f64::from(r.w),
                            f64::from(r.h),
                        ]
                    })
                    .collect()),
                Err(DomError::Missing) => Ok(Vec::new()),
                Err(e) => Err(e),
            }
        }
    }

    /// Returns CSSOM View metrics of `node`, or `None` if `node` has no box.
    pub fn layout_metrics(&self, node: NodeId) -> Result<Option<[i64; 13]>, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `layout_metrics` is a scalar `shomado-layout` WASM import.
            let rc = unsafe { layout_metrics(node) };
            if rc == DomError::Missing as i64 {
                return Ok(None);
            }
            let count = check_rc(rc)?;
            if count != 13 {
                return Err(DomError::Invalid);
            }
            let words = pull_layout_words(13)?;
            let mut out = [0i64; 13];
            out.copy_from_slice(&words);
            Ok(Some(out))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            match self.layout.metrics(node) {
                Ok(m) => Ok(Some(m.words())),
                Err(DomError::Missing) => Ok(None),
                Err(e) => Err(e),
            }
        }
    }

    /// Scrolls `node` (or the viewport when `node == 0`) to `(x, y)` CSS pixels.
    pub fn layout_scroll(&mut self, node: NodeId, x: f64, y: f64) -> Result<bool, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            let fx = (x * LAYOUT_FIXED_ONE)
                .round()
                .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
            let fy = (y * LAYOUT_FIXED_ONE)
                .round()
                .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
            // SAFETY: `layout_scroll` is a scalar `shomado-layout` WASM import.
            Ok(check_rc(unsafe { layout_scroll(node, fx, fy) })? != 0)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(self.layout.scroll_to(node, x, y))
        }
    }

    /// Returns the topmost element at viewport `(x, y)` CSS pixels, or `0`.
    pub fn layout_hit(&self, x: f64, y: f64) -> Result<NodeId, DomError> {
        if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 {
            return Ok(0);
        }
        #[cfg(target_arch = "wasm32")]
        {
            let fx = (x * LAYOUT_FIXED_ONE)
                .floor()
                .clamp(0.0, f64::from(i32::MAX)) as i32;
            let fy = (y * LAYOUT_FIXED_ONE)
                .floor()
                .clamp(0.0, f64::from(i32::MAX)) as i32;
            // SAFETY: `layout_hit` is a scalar `shomado-layout` WASM import.
            check_rc(unsafe { layout_hit(fx, fy) })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(self.layout.hit(x, y))
        }
    }

    /// Returns all elements at viewport `(x, y)` CSS pixels, topmost first.
    pub fn layout_hits(&self, x: f64, y: f64) -> Result<Vec<NodeId>, DomError> {
        if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 {
            return Ok(Vec::new());
        }
        #[cfg(target_arch = "wasm32")]
        {
            let fx = (x * LAYOUT_FIXED_ONE)
                .floor()
                .clamp(0.0, f64::from(i32::MAX)) as i32;
            let fy = (y * LAYOUT_FIXED_ONE)
                .floor()
                .clamp(0.0, f64::from(i32::MAX)) as i32;
            // SAFETY: `layout_hits` is a scalar `shomado-layout` WASM import.
            let count = check_rc(unsafe { layout_hits(fx, fy) })?;
            pull_layout_words(count)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(self.layout.hits(x, y))
        }
    }

    /// Sets or clears a form control's live value override in layout.
    pub fn layout_control_value(
        &mut self,
        node: NodeId,
        value: Option<&str>,
    ) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            match value {
                Some(v) => {
                    stage_layout_bytes(v.as_bytes())?;
                    // SAFETY: `layout_control_value` is a scalar `shomado-layout` WASM import.
                    check_rc(unsafe { layout_control_value(node, 0) })?;
                }
                None => {
                    // SAFETY: `layout_control_value` is a scalar `shomado-layout` WASM import.
                    check_rc(unsafe { layout_control_value(node, 1) })?;
                }
            }
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.layout
                .set_control_value(node, value.map(str::to_owned));
            Ok(())
        }
    }

    /// Sets or clears a checkbox/radio control's live checkedness override.
    pub fn layout_control_checked(
        &mut self,
        node: NodeId,
        checked: Option<bool>,
    ) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            let state = match checked {
                None => -1,
                Some(false) => 0,
                Some(true) => 1,
            };
            // SAFETY: `layout_control_checked` is a scalar `shomado-layout` WASM import.
            check_rc(unsafe { layout_control_checked(node, state) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.layout.set_control_checked(node, checked);
            Ok(())
        }
    }

    /// Returns the scrollable page size `(width, height)` in whole CSS pixels.
    pub fn layout_page_size(&self) -> Result<(i32, i32), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `layout_page_size` is a scalar `shomado-layout` WASM import.
            let packed = check_rc(unsafe { layout_page_size() })?;
            Ok(((packed >> 32) as i32, (packed & 0xFFFF_FFFF) as i32))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (w, h) = self.layout.page_size();
            Ok((w.ceil() as i32, h.ceil() as i32))
        }
    }

    /// Paints the current laid-out scene into a serialized `sho_gfx::display` list.
    pub fn layout_paint(&self) -> Result<Vec<u8>, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `layout_paint` is a scalar `shomado-layout` WASM import.
            let len = check_rc(unsafe { layout_paint() })?;
            pull_layout_bytes(len)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.layout.paint()
        }
    }
}

// ---------------------------------------------------------------------------
// JS native bindings for CSS UA/viewport, layout, and host visual RPCs
// ---------------------------------------------------------------------------

fn throw_err(rt: &mut Runtime, msg: &str) -> JsThrow {
    let proto = rt.intrinsics.error_proto;
    rt.throw_error(proto, "Error", msg);
    JsThrow
}

fn throw_dom_err(rt: &mut Runtime, op: &str, err: DomError) -> JsThrow {
    throw_err(rt, &format!("{op}: {}", err.message()))
}

fn arg_str(rt: &mut Runtime, args: &[JsValue], idx: usize) -> JsResult<String> {
    rt.to_string_rust(args.get(idx).copied().unwrap_or(JsValue::UNDEFINED))
}

fn arg_f64(rt: &mut Runtime, args: &[JsValue], idx: usize) -> JsResult<f64> {
    let v = args.get(idx).copied().unwrap_or(JsValue::UNDEFINED);
    if v.is_undefined() || v.is_null() {
        return Ok(0.0);
    }
    rt.to_number(v)
}

fn arg_i64(rt: &mut Runtime, args: &[JsValue], idx: usize) -> JsResult<i64> {
    Ok(arg_f64(rt, args, idx)? as i64)
}

fn arg_i32(rt: &mut Runtime, args: &[JsValue], idx: usize) -> JsResult<i32> {
    Ok(arg_f64(rt, args, idx)? as i32)
}

fn require_state_mut(rt: &mut Runtime) -> JsResult<&mut crate::browser::state::BrowserState> {
    if browser_state(rt).is_none() {
        return Err(throw_err(rt, "browser host state not installed"));
    }
    Ok(browser_state_mut(rt).expect("checked above"))
}

fn require_state(rt: &mut Runtime) -> JsResult<&crate::browser::state::BrowserState> {
    if browser_state(rt).is_none() {
        return Err(throw_err(rt, "browser host state not installed"));
    }
    Ok(browser_state(rt).expect("checked above"))
}

fn register_fn(rt: &mut Runtime, obj: GcRef, name: &str, cb: HostFnCallback, arity: u32) {
    let id = rt.register_host_fn(cb);
    let f_ref = rt.alloc_host_fn(name, id, arity, false);
    let sym = rt.interner.intern(name);
    rt.define_own_data_property(
        obj,
        sym,
        JsValue::from_object(f_ref),
        PropertyAttrs::DATA_DEFAULT,
    );
}

fn b_css_ua_sheet(rt: &mut Runtime, _: JsValue, _: &[JsValue], _: bool) -> JsResult<JsValue> {
    let res = require_state_mut(rt)?.doc_engine.css_ua_sheet();
    match res {
        Ok(h) => Ok(JsValue::from_i64(h)),
        Err(e) => Err(throw_dom_err(rt, "cssUaSheet", e)),
    }
}

fn b_css_viewport(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let handle = arg_i64(rt, args, 0)?;
    let width = arg_i32(rt, args, 1)?.max(1) as u32;
    let height = arg_i32(rt, args, 2)?.max(1) as u32;
    let res = require_state_mut(rt)?
        .doc_engine
        .css_viewport(handle, width, height);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "cssViewport", e)),
    }
}

fn b_css_get_pseudo(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let handle = arg_i64(rt, args, 0)?;
    let node = arg_i64(rt, args, 1)?;
    let pseudo = arg_i32(rt, args, 2)?;
    let prop = arg_str(rt, args, 3)?;
    let res = require_state_mut(rt)?
        .doc_engine
        .css_get_pseudo(handle, node, pseudo, &prop);
    match res {
        Ok(val) => Ok(rt.alloc_string(val)),
        Err(e) => Err(throw_dom_err(rt, "cssGetPseudo", e)),
    }
}

fn b_layout_viewport(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let width = arg_i32(rt, args, 0)?;
    let height = arg_i32(rt, args, 1)?;
    let res = require_state_mut(rt)?
        .doc_engine
        .layout_viewport(width, height);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "layoutViewport", e)),
    }
}

fn b_layout_natural(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let image = arg_i64(rt, args, 1)?;
    let width = arg_i32(rt, args, 2)?;
    let height = arg_i32(rt, args, 3)?;
    let res = require_state_mut(rt)?
        .doc_engine
        .layout_natural(node, image, width, height);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "layoutNatural", e)),
    }
}

fn b_layout_image(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let url = arg_str(rt, args, 0)?;
    let image = arg_i64(rt, args, 1)?;
    let width = arg_i32(rt, args, 2)?;
    let height = arg_i32(rt, args, 3)?;
    let res = require_state_mut(rt)?
        .doc_engine
        .layout_image(&url, image, width, height);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "layoutImage", e)),
    }
}

fn b_layout_missing_images(
    rt: &mut Runtime,
    _: JsValue,
    _: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let urls = match require_state(rt)?.doc_engine.layout_missing_images() {
        Ok(u) => u,
        Err(e) => return Err(throw_dom_err(rt, "layoutMissingImages", e)),
    };
    let mut rt = rt.shadow_scope();
    let mut vals = Vec::with_capacity(urls.len());
    for url in urls {
        let s = rt.alloc_string(url);
        rt.root(s)?;
        vals.push(s);
    }
    Ok(rt.alloc_array(vals))
}

fn b_layout_update(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let sheet = arg_i64(rt, args, 0)?;
    let doc = arg_i64(rt, args, 1)?;
    let res = require_state_mut(rt)?.doc_engine.layout_update(sheet, doc);
    match res {
        Ok(changed) => Ok(JsValue::from_bool(changed)),
        Err(e) => Err(throw_dom_err(rt, "layoutUpdate", e)),
    }
}

fn b_layout_invalidate(rt: &mut Runtime, _: JsValue, _: &[JsValue], _: bool) -> JsResult<JsValue> {
    let res = require_state_mut(rt)?.doc_engine.layout_invalidate();
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "layoutInvalidate", e)),
    }
}

fn b_layout_rects(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let kind = arg_i32(rt, args, 1)?;
    let rects = match require_state(rt)?.doc_engine.layout_rects(node, kind) {
        Ok(r) => r,
        Err(e) => return Err(throw_dom_err(rt, "layoutRects", e)),
    };
    let mut vals = Vec::with_capacity(rects.len() * 4);
    for r in rects {
        vals.push(JsValue::from_number(r[0]));
        vals.push(JsValue::from_number(r[1]));
        vals.push(JsValue::from_number(r[2]));
        vals.push(JsValue::from_number(r[3]));
    }
    Ok(rt.alloc_array(vals))
}

fn b_layout_metrics(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let metrics = match require_state(rt)?.doc_engine.layout_metrics(node) {
        Ok(m) => m,
        Err(e) => return Err(throw_dom_err(rt, "layoutMetrics", e)),
    };
    match metrics {
        Some(words) => {
            let vals: Vec<JsValue> = words.into_iter().map(JsValue::from_i64).collect();
            Ok(rt.alloc_array(vals))
        }
        None => Ok(JsValue::NULL),
    }
}

fn b_layout_scroll(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let x = arg_f64(rt, args, 1)?;
    let y = arg_f64(rt, args, 2)?;
    let res = require_state_mut(rt)?.doc_engine.layout_scroll(node, x, y);
    match res {
        Ok(moved) => Ok(JsValue::from_bool(moved)),
        Err(e) => Err(throw_dom_err(rt, "layoutScroll", e)),
    }
}

fn b_layout_hit(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let x = arg_f64(rt, args, 0)?;
    let y = arg_f64(rt, args, 1)?;
    let res = require_state(rt)?.doc_engine.layout_hit(x, y);
    match res {
        Ok(node) => Ok(JsValue::from_i64(node)),
        Err(e) => Err(throw_dom_err(rt, "layoutHit", e)),
    }
}

fn b_layout_hits(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let x = arg_f64(rt, args, 0)?;
    let y = arg_f64(rt, args, 1)?;
    let nodes = match require_state(rt)?.doc_engine.layout_hits(x, y) {
        Ok(n) => n,
        Err(e) => return Err(throw_dom_err(rt, "layoutHits", e)),
    };
    let vals: Vec<JsValue> = nodes.into_iter().map(JsValue::from_i64).collect();
    Ok(rt.alloc_array(vals))
}

fn b_layout_control_value(
    rt: &mut Runtime,
    _: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let val_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let value = if val_arg.is_null() || val_arg.is_undefined() {
        None
    } else {
        Some(rt.to_string_rust(val_arg)?)
    };
    let res = require_state_mut(rt)?
        .doc_engine
        .layout_control_value(node, value.as_deref());
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "layoutControlValue", e)),
    }
}

fn b_layout_control_checked(
    rt: &mut Runtime,
    _: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let state = arg_i32(rt, args, 1)?;
    let checked = if state < 0 { None } else { Some(state != 0) };
    let res = require_state_mut(rt)?
        .doc_engine
        .layout_control_checked(node, checked);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "layoutControlChecked", e)),
    }
}

fn b_layout_page_size(rt: &mut Runtime, _: JsValue, _: &[JsValue], _: bool) -> JsResult<JsValue> {
    let (w, h) = match require_state(rt)?.doc_engine.layout_page_size() {
        Ok(s) => s,
        Err(e) => return Err(throw_dom_err(rt, "layoutPageSize", e)),
    };
    Ok(rt.alloc_array(vec![
        JsValue::from_i64(i64::from(w)),
        JsValue::from_i64(i64::from(h)),
    ]))
}

struct HostFontPayload<'a> {
    weight: u16,
    italic: bool,
    families: Vec<String>,
    ttf_bytes: &'a [u8],
}

/// Decodes a `SVC_BROWSER_FONT` reply:
/// `[weight: u16 le][italic: u8][family_count: u8]([len: u16 le][utf8])*[ttf_bytes...]`.
fn decode_host_font_payload(payload: &[u8]) -> Result<HostFontPayload<'_>, String> {
    if payload.len() < 4 {
        return Err("truncated host font payload".to_owned());
    }
    let weight = u16::from_le_bytes([payload[0], payload[1]]);
    let italic = payload[2] != 0;
    let count = usize::from(payload[3]);
    let mut off = 4usize;
    let mut families = Vec::with_capacity(count);
    for _ in 0..count {
        if off + 2 > payload.len() {
            return Err("truncated font family header".to_owned());
        }
        let len = usize::from(u16::from_le_bytes([payload[off], payload[off + 1]]));
        off += 2;
        if off + len > payload.len() {
            return Err("truncated font family name".to_owned());
        }
        let name = std::str::from_utf8(&payload[off..off + len])
            .map_err(|_| "invalid UTF-8 font family name")?;
        families.push(name.to_owned());
        off += len;
    }
    Ok(HostFontPayload {
        weight,
        italic,
        families,
        ttf_bytes: &payload[off..],
    })
}

fn b_host_boot_fonts(rt: &mut Runtime, _: JsValue, _: &[JsValue], _: bool) -> JsResult<JsValue> {
    let start_idx = {
        let st = require_state(rt)?;
        if st.boot.svc_call == 0 {
            return Ok(JsValue::from_i64(0));
        }
        st.booted_fonts
    };
    let mut loaded = i64::from(start_idx);
    for idx in start_idx..MAX_BOOT_FONTS {
        let payload = match require_state(rt)?.service_call(SVC_BROWSER_FONT, &[idx]) {
            Ok(bytes) => bytes,
            Err(msg) => return Err(throw_err(rt, &msg)),
        };
        if payload.is_empty() {
            break;
        }
        let font = decode_host_font_payload(&payload).map_err(|e| throw_err(rt, &e))?;
        let expected_handle = (1i64 << 32) | i64::from(idx);
        let font_res = {
            let st = require_state_mut(rt)?;
            let eng = &mut st.doc_engine;
            eng.font_open(font.ttf_bytes, 0).and_then(|handle| {
                if handle != expected_handle {
                    return Err(DomError::Invalid);
                }
                for family in &font.families {
                    eng.layout_font(family, handle, font.weight, font.italic)?;
                }
                st.booted_fonts = idx.saturating_add(1);
                Ok(())
            })
        };
        if let Err(e) = font_res {
            return Err(throw_dom_err(rt, "hostBootFonts", e));
        }
        loaded += 1;
    }
    Ok(JsValue::from_i64(loaded))
}

fn b_host_load_image(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let url = arg_str(rt, args, 0)?;
    let st = require_state(rt)?;
    if st.boot.svc_call == 0 {
        return Ok(JsValue::NULL);
    }
    let Ok(bytes) = st.service_call(SVC_BROWSER_IMAGE, url.as_bytes()) else {
        return Ok(JsValue::NULL);
    };
    if bytes.len() != 16 {
        return Ok(JsValue::NULL);
    }
    let id = i64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes"));
    let w = i32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes"));
    let h = i32::from_le_bytes(bytes[12..16].try_into().expect("4 bytes"));
    Ok(rt.alloc_array(vec![
        JsValue::from_i64(id),
        JsValue::from_i64(i64::from(w)),
        JsValue::from_i64(i64::from(h)),
    ]))
}

fn b_host_submit_paint(
    rt: &mut Runtime,
    _: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let page_w = arg_i32(rt, args, 0)?;
    let page_h = arg_i32(rt, args, 1)?;
    let list = match require_state(rt)?.doc_engine.layout_paint() {
        Ok(bytes) => bytes,
        Err(e) => return Err(throw_dom_err(rt, "layoutPaint", e)),
    };
    let st = require_state(rt)?;
    if st.boot.svc_call == 0 {
        return Ok(JsValue::from_i64(list.len() as i64));
    }
    let mut payload = Vec::with_capacity(8 + list.len());
    payload.extend_from_slice(&page_w.to_le_bytes());
    payload.extend_from_slice(&page_h.to_le_bytes());
    payload.extend_from_slice(&list);
    st.service_call(SVC_BROWSER_PAINT, &payload)
        .map_err(|msg| throw_err(rt, &msg))?;
    Ok(JsValue::from_i64(list.len() as i64))
}

/// Registers visual-pipeline and CSS UA/viewport native bindings on `obj`.
pub fn register_visual_bindings(rt: &mut Runtime, obj: GcRef) {
    register_fn(rt, obj, "cssUaSheet", b_css_ua_sheet, 0);
    register_fn(rt, obj, "cssViewport", b_css_viewport, 3);
    register_fn(rt, obj, "cssGetPseudo", b_css_get_pseudo, 4);
    register_fn(rt, obj, "layoutViewport", b_layout_viewport, 2);
    register_fn(rt, obj, "layoutNatural", b_layout_natural, 4);
    register_fn(rt, obj, "layoutImage", b_layout_image, 4);
    register_fn(rt, obj, "layoutMissingImages", b_layout_missing_images, 0);
    register_fn(rt, obj, "layoutUpdate", b_layout_update, 2);
    register_fn(rt, obj, "layoutInvalidate", b_layout_invalidate, 0);
    register_fn(rt, obj, "layoutRects", b_layout_rects, 2);
    register_fn(rt, obj, "layoutMetrics", b_layout_metrics, 1);
    register_fn(rt, obj, "layoutScroll", b_layout_scroll, 3);
    register_fn(rt, obj, "layoutHit", b_layout_hit, 2);
    register_fn(rt, obj, "layoutHits", b_layout_hits, 2);
    register_fn(rt, obj, "layoutControlValue", b_layout_control_value, 2);
    register_fn(rt, obj, "layoutControlChecked", b_layout_control_checked, 2);
    register_fn(rt, obj, "layoutPageSize", b_layout_page_size, 0);
    register_fn(rt, obj, "hostBootFonts", b_host_boot_fonts, 0);
    register_fn(rt, obj, "hostLoadImage", b_host_load_image, 1);
    register_fn(rt, obj, "hostSubmitPaint", b_host_submit_paint, 2);
}

#[cfg(test)]
mod tests {
    use crate::browser::bridge::{
        DocEngine, GetKey, css_origin, html_feed_flags, html_feed_status,
    };

    #[test]
    fn doc_engine_visual_layout_rects_metrics_scroll_hit_and_paint() {
        let mut eng = DocEngine::new();
        let doc = eng.html_begin("", 0).expect("html_begin");
        let html = b"<!doctype html><html><head><style>\
            body { margin: 0; }\
            #box { width: 120px; height: 60px; padding: 10px; border: 5px solid black; }\
            #tall { height: 1000px; }\
        </style></head><body><div id='box'></div><div id='tall'></div></body></html>";
        let st = eng
            .html_feed(doc, html, html_feed_flags::EOF)
            .expect("html_feed");
        assert_eq!(st, html_feed_status::DONE);
        eng.html_free(doc).expect("html_free");

        let ua = eng.css_ua_sheet().expect("css_ua_sheet");
        let author = eng
            .css_parse(
                "body { margin: 0; }\
                 #box { width: 120px; height: 60px; padding: 10px; border: 5px solid black; }\
                 #tall { height: 1000px; }",
            )
            .expect("css_parse");
        let master = eng.css_parse("").expect("master");
        eng.css_adopt(master, ua, css_origin::USER_AGENT)
            .expect("adopt ua");
        eng.css_adopt(master, author, css_origin::AUTHOR)
            .expect("adopt author");
        eng.css_viewport(master, 400, 300).expect("css_viewport");
        eng.layout_viewport(400, 300).expect("layout_viewport");

        assert!(eng.layout_update(master, doc).expect("first layout_update"));
        assert!(
            !eng.layout_update(master, doc)
                .expect("cached layout_update")
        );

        let html_el = eng.get(doc, GetKey::LastChild).expect("html");
        let body_el = eng.get(html_el, GetKey::LastChild).expect("body");
        let box_el = eng.get(body_el, GetKey::FirstChild).expect("box");

        let rects = eng.layout_rects(box_el, 0).expect("bounding rect");
        assert_eq!(rects.len(), 1);
        assert_eq!(rects[0], [0.0, 0.0, 150.0, 90.0]);

        let content_rects = eng.layout_rects(box_el, 3).expect("content rect");
        assert_eq!(content_rects[0], [15.0, 15.0, 120.0, 60.0]);

        let metrics = eng
            .layout_metrics(box_el)
            .expect("metrics")
            .expect("box has metrics");
        assert_eq!(metrics[3], 150); // offsetWidth
        assert_eq!(metrics[4], 90); // offsetHeight
        assert_eq!(metrics[5], 5); // clientLeft
        assert_eq!(metrics[6], 5); // clientTop
        assert_eq!(metrics[7], 140); // clientWidth
        assert_eq!(metrics[8], 80); // clientHeight

        assert_eq!(eng.layout_hit(10.0, 10.0).expect("hit box"), box_el);

        let (pw, ph) = eng.layout_page_size().expect("page size");
        assert_eq!(pw, 400);
        assert_eq!(ph, 1090);

        assert!(eng.layout_scroll(0, 0.0, 100.0).expect("scroll viewport"));
        let scrolled = eng.layout_rects(box_el, 0).expect("scrolled rect");
        assert_eq!(scrolled[0][1], -100.0);

        let display_list = eng.layout_paint().expect("layout_paint");
        assert!(!display_list.is_empty());
    }

    #[test]
    fn decode_host_font_payload_validates_headers_and_families() {
        use super::decode_host_font_payload;

        let mut raw = Vec::new();
        raw.extend_from_slice(&400u16.to_le_bytes());
        raw.push(0); // italic = false
        raw.push(2); // 2 families
        for fam in ["sans-serif", "arial"] {
            raw.extend_from_slice(&(fam.len() as u16).to_le_bytes());
            raw.extend_from_slice(fam.as_bytes());
        }
        raw.extend_from_slice(b"TTFDATA");

        let parsed = decode_host_font_payload(&raw).expect("decode valid");
        assert_eq!(parsed.weight, 400);
        assert!(!parsed.italic);
        assert_eq!(parsed.families, vec!["sans-serif", "arial"]);
        assert_eq!(parsed.ttf_bytes, b"TTFDATA");

        assert!(decode_host_font_payload(&[0, 1]).is_err());
        assert!(decode_host_font_payload(&[0, 1, 0, 1, 99, 0]).is_err());
    }
}
