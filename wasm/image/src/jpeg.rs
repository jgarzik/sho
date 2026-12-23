//! Baseline, extended, and progressive Huffman JPEG.

use crate::canvas::{alloc, rgba};
use crate::jpeg_entropy::{
    Band, Bits, Huffman, ZIGZAG, ac_first, ac_refine, dc_first, dc_refine, sequential,
};
use crate::jpeg_pixels::{Model, Plane, Upsample, convert, idct};
use crate::{Format, ImageError, Info, exif};

/// Scans beyond this are ignored, bounding the work a tiny file can request.
const MAX_SCANS: usize = 100;

pub struct Jpeg {
    orientation: u8,
}

struct Component {
    id: u8,
    h: usize,
    v: usize,
    quant_id: usize,
    /// Quantization table latched when the component is first scanned.
    quant: Option<[u16; 64]>,
    /// Blocks per row and column, padded to whole MCUs.
    cols: usize,
    rows: usize,
    plane: Plane,
    /// Progressive coefficients in natural order; empty for sequential.
    coefs: Vec<[i16; 64]>,
    pred: i32,
}

struct Frame {
    w: usize,
    h: usize,
    progressive: bool,
    h_max: usize,
    v_max: usize,
    comps: Vec<Component>,
}

#[derive(Default)]
struct Tables {
    quant: [Option<[u16; 64]>; 4],
    dc: [Option<Huffman>; 4],
    ac: [Option<Huffman>; 4],
    restart: usize,
}

/// Advances to the next marker and returns its code, leaving `pos` after it.
fn next_marker(src: &[u8], pos: &mut usize) -> Option<u8> {
    loop {
        *pos += src.get(*pos..)?.iter().position(|&b| b == 0xFF)?;
        while src.get(*pos) == Some(&0xFF) {
            *pos += 1;
        }
        let code = *src.get(*pos)?;
        *pos += 1;
        if !matches!(code, 0 | 0x01 | 0xD0..=0xD8) {
            return Some(code);
        }
    }
}

/// Takes the length-prefixed payload at `pos`, clipped to the file.
fn segment<'a>(src: &'a [u8], pos: &mut usize) -> &'a [u8] {
    let len = src.get(*pos..).and_then(|s| s.first_chunk::<2>());
    let len = len.map_or(2, |b| usize::from(u16::from_be_bytes(*b)).max(2));
    let start = (*pos + 2).min(src.len());
    let end = (*pos + len).min(src.len());
    *pos = end;
    &src[start.min(end)..end]
}

/// Validates a frame header and returns `(width, height)`.
fn frame_size(marker: u8, sof: &[u8]) -> Result<(usize, usize), ImageError> {
    if !matches!(marker, 0xC0..=0xC2) {
        return Err(ImageError::Unsupported);
    }
    let &[precision, h1, h0, w1, w0, n, ..] = sof else {
        return Err(ImageError::Corrupt);
    };
    if precision != 8 || !matches!(n, 1 | 3 | 4) {
        return Err(ImageError::Unsupported);
    }
    let w = usize::from(u16::from_be_bytes([w1, w0]));
    let h = usize::from(u16::from_be_bytes([h1, h0]));
    if w == 0 || h == 0 || sof.len() < 6 + 3 * usize::from(n) {
        return Err(ImageError::Corrupt);
    }
    Ok((w, h))
}

const fn is_frame_marker(code: u8) -> bool {
    matches!(code, 0xC0..=0xCF) && !matches!(code, 0xC4 | 0xC8 | 0xCC)
}

impl Jpeg {
    pub fn open(src: &[u8]) -> Result<(Self, Info), ImageError> {
        let mut pos = 2;
        let mut orientation = 1;
        while let Some(code) = next_marker(src, &mut pos) {
            let data = segment(src, &mut pos);
            if code == 0xE1 && orientation == 1 {
                orientation = exif::orientation(data);
            } else if is_frame_marker(code) {
                let (mut w, mut h) = frame_size(code, data)?;
                if orientation >= 5 {
                    (w, h) = (h, w);
                }
                let info = Info {
                    format: Format::Jpeg,
                    width: w as u32,
                    height: h as u32,
                    frames: 1,
                    plays: 1,
                    has_alpha: false,
                };
                return Ok((Self { orientation }, info));
            } else if matches!(code, 0xD9 | 0xDA) {
                break;
            }
        }
        Err(ImageError::Corrupt)
    }

    pub fn decode(&self, src: &[u8], out: &mut Vec<u8>) -> Result<u32, ImageError> {
        let mut pos = 2;
        let mut tables = Tables::default();
        let mut frame: Option<Frame> = None;
        let (mut jfif, mut adobe, mut scans) = (false, None, 0);
        while let Some(code) = next_marker(src, &mut pos) {
            if code == 0xD9 {
                break;
            }
            let data = segment(src, &mut pos);
            match code {
                0xE0 => jfif |= data.starts_with(b"JFIF\0"),
                0xEE if data.starts_with(b"Adobe") => adobe = data.get(11).copied(),
                0xDB => tables.define_quant(data),
                0xC4 => tables.define_huffman(data)?,
                0xDD => {
                    let n = data.first_chunk().map_or(0, |b| u16::from_be_bytes(*b));
                    tables.restart = usize::from(n);
                }
                0xDA => {
                    let f = frame.as_mut().ok_or(ImageError::Corrupt)?;
                    // A damaged later scan keeps the picture from earlier ones.
                    match scan(src, &mut pos, data, f, &tables) {
                        Err(e) if scans == 0 => return Err(e),
                        Err(_) => break,
                        Ok(()) => {}
                    }
                    scans += 1;
                    if scans == MAX_SCANS {
                        break;
                    }
                }
                _ if is_frame_marker(code) => {
                    if frame.is_some() {
                        break;
                    }
                    frame = Some(Frame::new(code, data)?);
                }
                _ => {}
            }
        }
        let mut frame = frame.filter(|_| scans > 0).ok_or(ImageError::Corrupt)?;
        frame.reconstruct();
        let model = frame.model(jfif, adobe);
        let px = frame.render(model)?;
        if self.orientation == 1 {
            *out = px;
        } else {
            *out = rgba(frame.w, frame.h)?;
            exif::apply(self.orientation, frame.w, frame.h, &px, out);
        }
        Ok(0)
    }
}

impl Tables {
    fn define_quant(&mut self, mut d: &[u8]) {
        while let Some((&pq_tq, rest)) = d.split_first() {
            let wide = pq_tq >> 4 != 0;
            let size = if wide { 128 } else { 64 };
            let Some((body, tail)) = rest.split_at_checked(size) else {
                return;
            };
            d = tail;
            let mut table = [0u16; 64];
            for (i, &at) in ZIGZAG[..64].iter().enumerate() {
                table[usize::from(at)] = if wide {
                    u16::from_be_bytes([body[2 * i], body[2 * i + 1]])
                } else {
                    u16::from(body[i])
                };
            }
            if let Some(slot) = self.quant.get_mut(usize::from(pq_tq & 15)) {
                *slot = Some(table);
            }
        }
    }

    fn define_huffman(&mut self, mut d: &[u8]) -> Result<(), ImageError> {
        while let Some((&tc_th, rest)) = d.split_first() {
            let (counts, rest) = rest.split_first_chunk::<16>().ok_or(ImageError::Corrupt)?;
            let n = counts.iter().map(|&c| usize::from(c)).sum();
            let (symbols, tail) = rest.split_at_checked(n).ok_or(ImageError::Corrupt)?;
            d = tail;
            let class = if tc_th >> 4 == 0 {
                &mut self.dc
            } else {
                &mut self.ac
            };
            *class
                .get_mut(usize::from(tc_th & 15))
                .ok_or(ImageError::Corrupt)? = Some(Huffman::new(counts, symbols)?);
        }
        Ok(())
    }
}

/// Decodes one scan into `f`, leaving `pos` at the following marker.
fn scan(
    src: &[u8],
    pos: &mut usize,
    sos: &[u8],
    f: &mut Frame,
    t: &Tables,
) -> Result<(), ImageError> {
    let bad = ImageError::Corrupt;
    let n = usize::from(*sos.first().ok_or(bad)?);
    let params = sos.get(1 + 2 * n..4 + 2 * n).ok_or(bad)?;
    let band = Band {
        start: usize::from(params[0]),
        end: usize::from(params[1]),
        high: u32::from(params[2] >> 4),
        low: u32::from(params[2] & 15),
    };
    let mut parts = Vec::with_capacity(4);
    for spec in sos[1..1 + 2 * n].as_chunks::<2>().0 {
        let ci = f.comps.iter().position(|c| c.id == spec[0]).ok_or(bad)?;
        if parts.iter().any(|p: &(usize, _, _)| p.0 == ci) {
            return Err(bad);
        }
        let dc = t.dc.get(usize::from(spec[1] >> 4)).and_then(Option::as_ref);
        let ac = t.ac.get(usize::from(spec[1] & 15)).and_then(Option::as_ref);
        let c = &mut f.comps[ci];
        c.pred = 0;
        if c.quant.is_none() {
            c.quant = t.quant[c.quant_id];
        }
        parts.push((ci, dc, ac));
    }
    let dc_scan = band.start == 0;
    if n == 0
        || (f.progressive
            && (band.start > band.end
                || band.end > 63
                || band.low > 13
                || (dc_scan && band.end != 0)
                || (!dc_scan && n != 1)))
    {
        return Err(bad);
    }
    let need_dc = !f.progressive || (dc_scan && band.high == 0);
    let need_ac = !f.progressive || !dc_scan;
    if parts
        .iter()
        .any(|p| (need_dc && p.1.is_none()) || (need_ac && p.2.is_none()))
    {
        return Err(bad);
    }

    let single = n == 1;
    let (mcus_x, mcus_y) = if single {
        // Non-interleaved scans cover only blocks containing real samples.
        let p = &f.comps[parts[0].0].plane;
        (p.w.div_ceil(8), p.h.div_ceil(8))
    } else {
        (f.w.div_ceil(8 * f.h_max), f.h.div_ceil(8 * f.v_max))
    };
    let mut bits = Bits::new(src, *pos);
    let mut eob = 0;
    'scan: for m in 0..mcus_x * mcus_y {
        if t.restart > 0 && m > 0 && m % t.restart == 0 {
            if !bits.restart() {
                break;
            }
            eob = 0;
            parts.iter().for_each(|p| f.comps[p.0].pred = 0);
        }
        if bits.exhausted {
            if t.restart == 0 {
                break 'scan;
            }
            continue;
        }
        let (mx, my) = (m % mcus_x, m / mcus_x);
        for &(ci, dc, ac) in &parts {
            let c = &mut f.comps[ci];
            let (bw, bh) = if single { (1, 1) } else { (c.h, c.v) };
            for by in my * bh..(my + 1) * bh {
                for bx in mx * bw..(mx + 1) * bw {
                    match (f.progressive, dc, ac) {
                        (false, Some(dc), Some(ac)) => {
                            let mut block = [0i16; 64];
                            let last = sequential(&mut bits, dc, ac, &mut c.pred, &mut block);
                            let quant = c.quant.as_ref().ok_or(bad)?;
                            let at = (by * c.plane.stride + bx) * 8;
                            idct(&block, quant, last, &mut c.plane.px, at, c.plane.stride);
                        }
                        (true, dc, ac) => {
                            let out = &mut c.coefs[by * c.cols + bx];
                            match (dc_scan, band.high == 0, dc, ac) {
                                (true, true, Some(dc), _) => {
                                    dc_first(&mut bits, dc, &mut c.pred, band.low, out);
                                }
                                (true, false, ..) => dc_refine(&mut bits, band.low, out),
                                (false, true, _, Some(ac)) => {
                                    ac_first(&mut bits, ac, &mut eob, band, out);
                                }
                                (false, false, _, Some(ac)) => {
                                    ac_refine(&mut bits, ac, &mut eob, band, out);
                                }
                                _ => return Err(bad),
                            }
                        }
                        _ => return Err(bad),
                    }
                }
            }
        }
    }
    *pos = bits.pos;
    Ok(())
}

impl Frame {
    fn new(marker: u8, sof: &[u8]) -> Result<Self, ImageError> {
        let (w, h) = frame_size(marker, sof)?;
        let progressive = marker == 0xC2;
        let specs = &sof[6..6 + 3 * usize::from(sof[5])];
        let specs = specs.as_chunks::<3>().0;
        let factors = |s: &[u8; 3]| (usize::from(s[1] >> 4), usize::from(s[1] & 15));
        if specs.iter().any(|s| {
            let (h, v) = factors(s);
            !(1..=4).contains(&h) || !(1..=4).contains(&v) || s[2] > 3
        }) {
            return Err(ImageError::Corrupt);
        }
        let h_max = specs.iter().map(|s| factors(s).0).max().unwrap_or(1);
        let v_max = specs.iter().map(|s| factors(s).1).max().unwrap_or(1);
        let mut comps = Vec::with_capacity(specs.len());
        for s in specs {
            let (ch, cv) = factors(s);
            let cols = w.div_ceil(8 * h_max) * ch;
            let rows = h.div_ceil(8 * v_max) * cv;
            comps.push(Component {
                id: s[0],
                h: ch,
                v: cv,
                quant_id: usize::from(s[2]),
                quant: None,
                cols,
                rows,
                plane: Plane {
                    // Undecoded areas render mid-gray, as in libjpeg.
                    px: alloc(cols * rows * 64, 128)?,
                    stride: cols * 8,
                    w: (w * ch).div_ceil(h_max),
                    h: (h * cv).div_ceil(v_max),
                },
                coefs: alloc(if progressive { cols * rows } else { 0 }, [0; 64])?,
                pred: 0,
            });
        }
        Ok(Self {
            w,
            h,
            progressive,
            h_max,
            v_max,
            comps,
        })
    }

    /// Transforms accumulated progressive coefficients into samples.
    fn reconstruct(&mut self) {
        for c in &mut self.comps {
            let coefs = core::mem::take(&mut c.coefs);
            let Some(quant) = &c.quant else { continue };
            debug_assert!(coefs.is_empty() || coefs.len() == c.cols * c.rows);
            for (i, block) in coefs.iter().enumerate() {
                let last = if block[1..].iter().all(|&v| v == 0) {
                    0
                } else {
                    63
                };
                let at = (i / c.cols * c.plane.stride + i % c.cols) * 8;
                idct(block, quant, last, &mut c.plane.px, at, c.plane.stride);
            }
        }
    }

    /// Infers the color model the way libjpeg does.
    fn model(&self, jfif: bool, adobe: Option<u8>) -> Model {
        let ids: Vec<u8> = self.comps.iter().map(|c| c.id).collect();
        match (ids.len(), adobe) {
            (1, _) => Model::Gray,
            (4, Some(2)) => Model::Ycck,
            (4, _) => Model::Cmyk,
            _ if jfif => Model::YCbCr,
            (_, Some(0)) => Model::Rgb,
            (_, None) if ids == *b"RGB" => Model::Rgb,
            _ => Model::YCbCr,
        }
    }

    fn render(&self, model: Model) -> Result<Vec<u8>, ImageError> {
        let how: Vec<Upsample> = self.comps.iter().map(|c| self.upsampling(c)).collect();
        let mut rows = vec![vec![0u8; self.w + 1]; self.comps.len()];
        let mut out = rgba(self.w, self.h)?;
        for (y, line) in out.chunks_exact_mut(self.w * 4).enumerate() {
            for ((c, how), row) in self.comps.iter().zip(&how).zip(&mut rows) {
                c.plane.upsample(*how, y, row);
            }
            convert(model, &rows, line);
        }
        Ok(out)
    }

    fn upsampling(&self, c: &Component) -> Upsample {
        let (x2, y2) = (c.h * 2 == self.h_max, c.v * 2 == self.v_max);
        let (x1, y1) = (c.h == self.h_max, c.v == self.v_max);
        // libjpeg skips the horizontal triangle filter on tiny planes.
        let smooth = c.plane.w > 2;
        match () {
            () if x1 && y1 => Upsample::None,
            () if x2 && y1 && smooth => Upsample::H2,
            () if x1 && y2 => Upsample::V2,
            () if x2 && y2 && smooth => Upsample::H2V2,
            () => Upsample::Nearest(self.h_max, c.h, self.v_max, c.v),
        }
    }
}
