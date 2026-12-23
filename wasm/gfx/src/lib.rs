//! Shared wire contracts and primitives for the `shomado` visual pipeline
//! (`image`, `font`, `layout`, `raster`).
//!
//! Modules never share linear memory, so everything crossing a module boundary
//! is a sequence of little-endian 64-bit words produced and consumed by the
//! codecs in this crate. Each codec has exactly one encoder and one validating
//! decoder; decoders treat their input as hostile.
//!
//! - [`arena`]: bounded generational handles.
//! - [`calc`]: CSS dimensions and math functions.
//! - [`color`]: CSS color parsing and canonical serialization.
//! - [`display`]: display list (`layout` to `raster`).
//! - [`geom`]: rectangles and affine transforms.
//! - [`glyph`]: shaped glyph words (`font` to `layout`).
//! - [`inflate`]: bounded RFC 1950/1951 decompression (PNG, WOFF).
//! - [`outline`]: glyph outline words (`font` to `raster`).

pub mod arena;
pub mod calc;
pub mod color;
pub mod display;
pub mod geom;
pub mod glyph;
pub mod inflate;
pub mod outline;
