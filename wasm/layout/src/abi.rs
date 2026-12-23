//! Core 1.0 scalar exports (`layout_*`) for `shomado_layout.wasm`.
//!
//! One instance lays out one document, like the peers it imports. Strings are
//! staged; lists come back as little-endian words in the output buffer.

use std::cell::RefCell;

use sho_gfx::display::MAX_BYTES;
use sho_guest::dom_client::{DomError, NodeId, PeerResult, WasmDom};
use sho_guest::staging::Staging;

use crate::peers::{WasmFonts, WasmStyles};
use crate::{Layout, Natural, RectKind};

/// Fixed-point denominator of coordinates passed as integers.
const ONE: f64 = 64.0;

#[derive(Default)]
struct Guest {
    layout: Layout,
    styles: Option<WasmStyles>,
    staging: Staging<1>,
}

thread_local! {
    static GUEST: RefCell<Guest> = RefCell::new(Guest::default());
}

fn run(detail: &'static str, f: impl FnOnce(&mut Guest) -> PeerResult<i64>) -> i64 {
    GUEST.with_borrow_mut(|g| match f(g) {
        Ok(v) => {
            g.staging.clear_error();
            v
        }
        Err(e) => g.staging.set_error(e, detail),
    })
}

sho_guest::define_staging_exports!(
    single_slot,
    guest = GUEST,
    field = staging,
    max_bytes = MAX_BYTES,
    stage_reset = layout_stage_reset,
    push_u64 = layout_push_u64,
    pull_u64 = layout_pull_u64,
    stage = layout_stage,
    byte = layout_byte,
    read_len = layout_read_len,
    last_error_len = layout_last_error_len,
    last_error_byte = layout_last_error_byte,
);

fn put_words(g: &mut Guest, words: impl IntoIterator<Item = i64>) -> i64 {
    g.staging.output.clear();
    for w in words {
        g.staging.output.extend_from_slice(&w.to_le_bytes());
    }
    (g.staging.output.len() / 8) as i64
}

fn natural(image: i64, width: i32, height: i32) -> Natural {
    let side = |v: i32| (v >= 0).then_some(f64::from(v));
    Natural {
        width: side(width),
        height: side(height),
        image,
    }
}

/// Sets the viewport in CSS pixels.
#[unsafe(no_mangle)]
pub extern "C" fn layout_viewport(width: i32, height: i32) -> i64 {
    run("layout_viewport failed", |g| {
        g.layout.set_viewport(width, height);
        Ok(0)
    })
}

/// Makes `font` available as the staged family name.
#[unsafe(no_mangle)]
pub extern "C" fn layout_font(font: i64, weight: i32, italic: i32) -> i64 {
    run("layout_font failed", |g| {
        let weight = u16::try_from(weight).map_err(|_| DomError::Invalid)?;
        let family = g.staging.staged_str(0)?;
        g.layout.add_font(family, weight, italic != 0, font);
        Ok(0)
    })
}

/// Sets the natural size of replaced element `node` and the image to paint, or
/// `0`. A negative side is unknown.
#[unsafe(no_mangle)]
pub extern "C" fn layout_natural(node: NodeId, image: i64, width: i32, height: i32) -> i64 {
    run("layout_natural failed", |g| {
        g.layout.set_natural(node, natural(image, width, height));
        Ok(0)
    })
}

/// Provides the image behind the staged stylesheet URL.
#[unsafe(no_mangle)]
pub extern "C" fn layout_image(image: i64, width: i32, height: i32) -> i64 {
    run("layout_image failed", |g| {
        let url = g.staging.staged_str(0)?;
        g.layout.set_image(url, natural(image, width, height));
        Ok(0)
    })
}

/// Writes the stylesheet image URLs still lacking an image, one per line, and
/// returns their byte length.
#[unsafe(no_mangle)]
pub extern "C" fn layout_missing_images() -> i64 {
    run("layout_missing_images failed", |g| {
        g.staging.output = g.layout.missing_images().join("\n").into_bytes();
        Ok(g.staging.read_len())
    })
}

/// Lays out document `doc` styled by CSS handle `sheet`. Returns `1` when it
/// had to recompute and `0` when the DOM and inputs were unchanged.
#[unsafe(no_mangle)]
pub extern "C" fn layout_update(sheet: i64, doc: NodeId) -> i64 {
    run("layout_update failed", |g| {
        let styles = match &mut g.styles {
            Some(s) => s,
            None => g.styles.insert(WasmStyles::new()?),
        };
        if styles.sheet != sheet {
            styles.sheet = sheet;
            g.layout.invalidate();
        }
        let changed = g.layout.update(&WasmDom, doc, styles, &mut WasmFonts)?;
        Ok(i64::from(changed))
    })
}

/// Forces the next update to run, as after a stylesheet change.
#[unsafe(no_mangle)]
pub extern "C" fn layout_invalidate() -> i64 {
    run("layout_invalidate failed", |g| {
        g.layout.invalidate();
        Ok(0)
    })
}

/// Writes rectangles of `node` as `x, y, width, height` in 1/64 pixels and
/// returns their count. `kind`: `0` bounding, `1` client rectangles, `2`
/// padding box, `3` content box.
#[unsafe(no_mangle)]
pub extern "C" fn layout_rects(node: NodeId, kind: i32) -> i64 {
    run("layout_rects failed", |g| {
        let kind = RectKind::from_i32(kind).ok_or(DomError::Invalid)?;
        let rects = g.layout.rects(node, kind)?;
        let fixed = |v: f32| (f64::from(v) * ONE).round() as i64;
        put_words(
            g,
            rects.iter().flat_map(|r| [r.x, r.y, r.w, r.h]).map(fixed),
        );
        Ok(rects.len() as i64)
    })
}

/// Writes the CSSOM View metrics of `node` and returns the word count: offset
/// parent; offset left, top, width, height; client left, top, width, height;
/// scroll left, top, width, height.
#[unsafe(no_mangle)]
pub extern "C" fn layout_metrics(node: NodeId) -> i64 {
    run("layout_metrics failed", |g| {
        let words = g.layout.metrics(node)?.words();
        Ok(put_words(g, words))
    })
}

/// Scrolls `node`, or the viewport for `0`, to an offset in 1/64 pixels.
/// Returns whether it moved.
#[unsafe(no_mangle)]
pub extern "C" fn layout_scroll(node: NodeId, x: i32, y: i32) -> i64 {
    run("layout_scroll failed", |g| {
        let moved = g
            .layout
            .scroll_to(node, f64::from(x) / ONE, f64::from(y) / ONE);
        Ok(i64::from(moved))
    })
}

/// Returns the topmost element at a viewport point in 1/64 pixels, or `0`.
#[unsafe(no_mangle)]
pub extern "C" fn layout_hit(x: i32, y: i32) -> i64 {
    run("layout_hit failed", |g| {
        Ok(g.layout.hit(f64::from(x) / ONE, f64::from(y) / ONE))
    })
}

/// Writes all elements at a viewport point in 1/64 pixels (topmost first) as
/// `NodeId` words and returns their count.
#[unsafe(no_mangle)]
pub extern "C" fn layout_hits(x: i32, y: i32) -> i64 {
    run("layout_hits failed", |g| {
        let nodes = g.layout.hits(f64::from(x) / ONE, f64::from(y) / ONE);
        Ok(put_words(g, nodes))
    })
}

/// Sets (`clear == 0`, staged UTF-8 value) or clears (`clear != 0`) the live
/// form-control text value override for `node`.
#[unsafe(no_mangle)]
pub extern "C" fn layout_control_value(node: NodeId, clear: i32) -> i64 {
    run("layout_control_value failed", |g| {
        let val = if clear != 0 {
            None
        } else {
            Some(g.staging.staged_str(0)?.to_owned())
        };
        g.layout.set_control_value(node, val);
        Ok(0)
    })
}

/// Sets (`state == 0` unchecked, `state == 1` checked) or clears (`state < 0`)
/// the live form-control checkedness override for `node`.
#[unsafe(no_mangle)]
pub extern "C" fn layout_control_checked(node: NodeId, state: i32) -> i64 {
    run("layout_control_checked failed", |g| {
        let checked = if state < 0 { None } else { Some(state != 0) };
        g.layout.set_control_checked(node, checked);
        Ok(0)
    })
}

/// Returns the page size in whole pixels as `width << 32 | height`.
#[unsafe(no_mangle)]
pub extern "C" fn layout_page_size() -> i64 {
    run("layout_page_size failed", |g| {
        let (w, h) = g.layout.page_size();
        Ok((w.ceil() as i64) << 32 | h.ceil() as i64)
    })
}

/// Writes the display list and returns its byte length.
#[unsafe(no_mangle)]
pub extern "C" fn layout_paint() -> i64 {
    run("layout_paint failed", |g| {
        g.staging.output = g.layout.paint()?;
        Ok(g.staging.read_len())
    })
}
