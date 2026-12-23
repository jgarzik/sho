//! Sandboxed pure-Rust image decoders (`shomado-image`).
//!
//! [`Decoder`] is a single-image session: [`Decoder::open`] parses headers only
//! (cheap enough for `<img>` sizing), and each [`Decoder::next_frame`] call
//! produces one fully composited straight-alpha RGBA8 canvas. The guest holds
//! no other state, so an embedder can run every untrusted image in a disposable
//! instance and drop it afterwards.
//!
//! Policy, matching browsers:
//! - Truncated or damaged pixel data yields the part that decoded; damaged
//!   headers are errors.
//! - 16-bit samples keep their high byte; color profiles and gamma are ignored.
//! - JPEG EXIF orientation is applied, so reported sizes are upright.

#[cfg(target_arch = "wasm32")]
mod abi;
mod bmp;
mod canvas;
mod exif;
mod gif;
mod ico;
mod jpeg;
mod jpeg_entropy;
mod jpeg_pixels;
mod png;
mod vp8;
mod vp8_dsp;
mod vp8_tables;
mod vp8l;
mod vp8l_transform;
mod webp;

/// Largest accepted encoded image.
pub const MAX_INPUT_BYTES: usize = 64 << 20;
/// Hard ceiling on canvas area, whatever the caller allows (512 MiB of RGBA).
pub const MAX_PIXELS: u64 = 1 << 27;
/// Most frames one session will produce.
pub const MAX_FRAMES: u32 = 16_384;
/// Most canvas pixels one session will composite across all frames.
pub const MAX_SESSION_PIXELS: u64 = 1 << 33;

/// Why an image could not be decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageError {
    /// Not a recognized image, or a feature no browser supports.
    Unsupported,
    /// Structurally invalid data with nothing worth showing.
    Corrupt,
    /// A pixel, frame, or memory budget was exceeded.
    Limit,
}

impl ImageError {
    /// Human-readable diagnostic.
    pub const fn message(self) -> &'static str {
        match self {
            Self::Unsupported => "unsupported image format or feature",
            Self::Corrupt => "corrupt image data",
            Self::Limit => "image exceeds decoding limits",
        }
    }
}

/// Longest side in pixels: the ABI packs dimensions into 24 bits, and row sizes
/// stay clear of 32-bit `usize` overflow.
const MAX_SIDE: u32 = (1 << 24) - 1;

/// Container format detected from content, never from a declared MIME type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Format {
    Png = 1,
    Jpeg = 2,
    Gif = 3,
    WebP = 4,
    Bmp = 5,
    Ico = 6,
}

/// Facts available from headers alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info {
    pub format: Format,
    pub width: u32,
    pub height: u32,
    /// Frames found while scanning the container.
    pub frames: u32,
    /// Times to play an animation; `0` repeats forever.
    pub plays: u32,
    /// False only when every pixel is guaranteed opaque.
    pub has_alpha: bool,
}

enum Codec {
    Png(Box<png::Png>),
    Jpeg(jpeg::Jpeg),
    Gif(gif::Gif),
    WebP(webp::WebP),
    Bmp(bmp::Bmp),
    Ico(ico::Ico),
}

/// One-image decoding session owning its encoded bytes.
pub struct Decoder {
    src: Vec<u8>,
    codec: Codec,
    info: Info,
    produced: u32,
}

impl Decoder {
    /// Parses headers and checks the canvas against `max_pixels`.
    pub fn open(src: Vec<u8>, max_pixels: u64) -> Result<Self, ImageError> {
        if src.len() > MAX_INPUT_BYTES {
            return Err(ImageError::Limit);
        }
        let (codec, info) = match src.as_slice() {
            [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n', ..] => {
                let (c, i) = png::Png::open(&src)?;
                (Codec::Png(Box::new(c)), i)
            }
            [0xFF, 0xD8, 0xFF, ..] => {
                let (c, i) = jpeg::Jpeg::open(&src)?;
                (Codec::Jpeg(c), i)
            }
            [b'G', b'I', b'F', b'8', b'7' | b'9', b'a', ..] => {
                let (c, i) = gif::Gif::open(&src)?;
                (Codec::Gif(c), i)
            }
            [
                b'R',
                b'I',
                b'F',
                b'F',
                _,
                _,
                _,
                _,
                b'W',
                b'E',
                b'B',
                b'P',
                ..,
            ] => {
                let (c, i) = webp::WebP::open(&src)?;
                (Codec::WebP(c), i)
            }
            [b'B', b'M', ..] => {
                let (c, i) = bmp::Bmp::open(&src)?;
                (Codec::Bmp(c), i)
            }
            [0, 0, 1 | 2, 0, ..] => {
                let (c, i) = ico::Ico::open(&src)?;
                (Codec::Ico(c), i)
            }
            _ => return Err(ImageError::Unsupported),
        };
        if info.width == 0 || info.height == 0 {
            return Err(ImageError::Corrupt);
        }
        let area = u64::from(info.width) * u64::from(info.height);
        if area > max_pixels.min(MAX_PIXELS) || info.width.max(info.height) > MAX_SIDE {
            return Err(ImageError::Limit);
        }
        Ok(Self {
            src,
            codec,
            info,
            produced: 0,
        })
    }

    pub const fn info(&self) -> &Info {
        &self.info
    }

    /// Replaces `out` with the next composited canvas and returns its display
    /// duration in milliseconds as stored in the file, or `None` after the last
    /// frame.
    pub fn next_frame(&mut self, out: &mut Vec<u8>) -> Result<Option<u32>, ImageError> {
        out.clear();
        let area = u64::from(self.info.width) * u64::from(self.info.height);
        let animated = self.info.frames > 1;
        if !animated && self.produced > 0 {
            return Ok(None);
        }
        if self.produced >= MAX_FRAMES || u64::from(self.produced) * area >= MAX_SESSION_PIXELS {
            return Err(ImageError::Limit);
        }
        let delay = match &mut self.codec {
            Codec::Png(c) => c.next_frame(&self.src, out),
            Codec::Jpeg(c) => c.decode(&self.src, out).map(Some),
            Codec::Gif(c) => c.next_frame(&self.src, out),
            Codec::WebP(c) => c.next_frame(&self.src, out),
            Codec::Bmp(c) => c.decode(&self.src, out).map(Some),
            Codec::Ico(c) => c.decode(&self.src, out).map(Some),
        }?;
        self.produced += u32::from(delay.is_some());
        Ok(delay)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
