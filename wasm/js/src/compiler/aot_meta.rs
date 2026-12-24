//! Compact zero-dependency binary codec for portable AOT [`CompiledProgram`]
//! metadata (function descriptors, constant pools, symbol/shape tables,
//! template sites, and `eval` environment tables).

use crate::bigint::JsBigInt;
use crate::js_string::JsString;

use super::{CompiledProgram, PendingFuncMeta};

const META_MAGIC: &[u8; 4] = b"SJSM";
const META_VERSION: u8 = 3;

/// Decoded metadata for an AOT-compiled [`CompiledProgram`] (everything except
/// the WebAssembly binary itself, which is already compiled to native ELF code).
pub struct DecodedProgramMeta {
    pub funcs: Vec<PendingFuncMeta>,
    pub num_exports: u32,
    pub const_strings: Vec<JsString>,
    pub const_syms: Vec<JsString>,
    pub const_shapes: Vec<Vec<u32>>,
    pub const_bigints: Vec<JsBigInt>,
    pub template_sites: Vec<(Vec<Option<JsString>>, Vec<JsString>)>,
    pub env_metas: Vec<Vec<(String, bool)>>,
    pub prop_ic_count: u32,
}

struct Enc {
    buf: Vec<u8>,
}

impl Enc {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(4096),
        }
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
    }

    fn js_str(&mut self, s: &JsString) {
        match s {
            JsString::Ascii(a) => {
                self.u8(0);
                self.str(a);
            }
            JsString::Utf16(u) => {
                self.u8(1);
                self.u32(u.len() as u32);
                for &cu in u {
                    self.u16(cu);
                }
            }
        }
    }
}

struct Dec<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Dec<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let out = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(out)
    }

    fn u8(&mut self) -> Option<u8> {
        Some(self.bytes(1)?[0])
    }

    fn u16(&mut self) -> Option<u16> {
        let b: [u8; 2] = self.bytes(2)?.try_into().ok()?;
        Some(u16::from_le_bytes(b))
    }

    fn u32(&mut self) -> Option<u32> {
        let b: [u8; 4] = self.bytes(4)?.try_into().ok()?;
        Some(u32::from_le_bytes(b))
    }

    fn str(&mut self) -> Option<String> {
        let len = self.u32()? as usize;
        let raw = self.bytes(len)?;
        std::str::from_utf8(raw).ok().map(str::to_owned)
    }

    fn js_str(&mut self) -> Option<JsString> {
        match self.u8()? {
            0 => {
                let s = self.str()?;
                if s.is_ascii() {
                    Some(JsString::Ascii(s))
                } else {
                    Some(JsString::from_rust(s))
                }
            }
            1 => {
                let len = self.u32()? as usize;
                let mut units = Vec::with_capacity(len.min(4096));
                for _ in 0..len {
                    units.push(self.u16()?);
                }
                Some(JsString::Utf16(units))
            }
            _ => None,
        }
    }
}

/// Serializes the companion runtime metadata of `prog` into a self-delimiting
/// little-endian byte buffer.
pub fn encode_program_meta(prog: &CompiledProgram) -> Vec<u8> {
    let mut enc = Enc::new();
    enc.buf.extend_from_slice(META_MAGIC);
    enc.u8(META_VERSION);
    let len_off = enc.buf.len();
    enc.u32(0); // patched with total byte length below

    enc.u32(prog.num_exports);
    enc.u32(prog.funcs.len() as u32);
    for f in &prog.funcs {
        enc.u32(f.arity);
        let flags = (u8::from(f.is_arrow))
            | (u8::from(f.is_constructor) << 1)
            | (u8::from(f.is_strict) << 2)
            | (u8::from(f.is_generator) << 3)
            | (u8::from(f.is_async) << 4)
            | (u8::from(f.has_direct_eval) << 5)
            | (u8::from(f.uses_new_target) << 6);
        enc.u8(flags);
        enc.u8(f.fast_arity);
        enc.u32(f.export_idx);
        enc.u32(f.fast_export_idx);
        enc.str(&f.name);
    }

    enc.u32(prog.const_strings.len() as u32);
    for s in &prog.const_strings {
        enc.js_str(s);
    }

    enc.u32(prog.const_syms.len() as u32);
    for s in &prog.const_syms {
        enc.js_str(s);
    }

    enc.u32(prog.const_shapes.len() as u32);
    for shape in &prog.const_shapes {
        enc.u32(shape.len() as u32);
        for &sym_idx in shape {
            enc.u32(sym_idx);
        }
    }

    enc.u32(prog.const_bigints.len() as u32);
    for bi in &prog.const_bigints {
        let (neg, limbs) = bi.to_parts();
        enc.u8(u8::from(neg));
        enc.u32(limbs.len() as u32);
        for &limb in limbs {
            enc.u32(limb);
        }
    }

    enc.u32(prog.template_sites.len() as u32);
    for (cooked, raw) in &prog.template_sites {
        enc.u32(cooked.len() as u32);
        for item in cooked {
            match item {
                None => enc.u8(0),
                Some(s) => {
                    enc.u8(1);
                    enc.js_str(s);
                }
            }
        }
        enc.u32(raw.len() as u32);
        for s in raw {
            enc.js_str(s);
        }
    }

    enc.u32(prog.env_metas.len() as u32);
    for entries in &prog.env_metas {
        enc.u32(entries.len() as u32);
        for (name, is_const) in entries {
            enc.str(name);
            enc.u8(u8::from(*is_const));
        }
    }

    enc.u32(prog.prop_ic_count);

    let total_len = enc.buf.len() as u32;
    enc.buf[len_off..len_off + 4].copy_from_slice(&total_len.to_le_bytes());
    enc.buf
}

/// Decodes metadata produced by [`encode_program_meta`]. Ignores any trailing
/// buffer slack beyond the header's recorded `total_len`.
pub fn decode_program_meta(buf: &[u8]) -> Option<DecodedProgramMeta> {
    if buf.len() < 9 || &buf[0..4] != META_MAGIC || buf[4] != META_VERSION {
        return None;
    }
    let total_len = u32::from_le_bytes(buf[5..9].try_into().ok()?) as usize;
    if total_len < 9 || total_len > buf.len() {
        return None;
    }
    let mut dec = Dec::new(&buf[9..total_len]);

    let num_exports = dec.u32()?;
    let func_count = dec.u32()? as usize;
    if func_count == 0 || num_exports < func_count as u32 {
        return None;
    }
    let mut funcs = Vec::with_capacity(func_count.min(4096));
    for _ in 0..func_count {
        let arity = dec.u32()?;
        let flags = dec.u8()?;
        let fast_arity = dec.u8()?;
        let export_idx = dec.u32()?;
        let fast_export_idx = dec.u32()?;
        let name = dec.str()?;
        let fast_valid = (fast_export_idx == u32::MAX && fast_arity == 0xFF)
            || (fast_export_idx != u32::MAX && fast_export_idx < num_exports && fast_arity <= 3);
        if export_idx >= num_exports || !fast_valid {
            return None;
        }
        funcs.push(PendingFuncMeta {
            arity,
            is_arrow: (flags & 1) != 0,
            is_constructor: (flags & 2) != 0,
            is_strict: (flags & 4) != 0,
            is_generator: (flags & 8) != 0,
            is_async: (flags & 16) != 0,
            has_direct_eval: (flags & 32) != 0,
            uses_new_target: (flags & 64) != 0,
            needs_outer_env: true,
            fast_arity,
            export_idx,
            fast_export_idx,
            lazy_idx: u32::MAX,
            name,
        });
    }

    let str_count = dec.u32()? as usize;
    let mut const_strings = Vec::with_capacity(str_count.min(4096));
    for _ in 0..str_count {
        const_strings.push(dec.js_str()?);
    }

    let sym_count = dec.u32()? as usize;
    let mut const_syms = Vec::with_capacity(sym_count.min(4096));
    for _ in 0..sym_count {
        const_syms.push(dec.js_str()?);
    }

    let shape_count = dec.u32()? as usize;
    let mut const_shapes = Vec::with_capacity(shape_count.min(4096));
    for _ in 0..shape_count {
        let klen = dec.u32()? as usize;
        let mut keys = Vec::with_capacity(klen.min(64));
        for _ in 0..klen {
            let sym_idx = dec.u32()?;
            if (sym_idx as usize) >= const_syms.len() {
                return None;
            }
            keys.push(sym_idx);
        }
        const_shapes.push(keys);
    }

    let bi_count = dec.u32()? as usize;
    let mut const_bigints = Vec::with_capacity(bi_count.min(1024));
    for _ in 0..bi_count {
        let neg = dec.u8()? != 0;
        let llen = dec.u32()? as usize;
        let mut limbs = Vec::with_capacity(llen.min(1024));
        for _ in 0..llen {
            limbs.push(dec.u32()?);
        }
        const_bigints.push(JsBigInt::from_parts(neg, limbs));
    }

    let ts_count = dec.u32()? as usize;
    let mut template_sites = Vec::with_capacity(ts_count.min(1024));
    for _ in 0..ts_count {
        let clen = dec.u32()? as usize;
        let mut cooked = Vec::with_capacity(clen.min(64));
        for _ in 0..clen {
            match dec.u8()? {
                0 => cooked.push(None),
                1 => cooked.push(Some(dec.js_str()?)),
                _ => return None,
            }
        }
        let rlen = dec.u32()? as usize;
        let mut raw = Vec::with_capacity(rlen.min(64));
        for _ in 0..rlen {
            raw.push(dec.js_str()?);
        }
        template_sites.push((cooked, raw));
    }

    let em_count = dec.u32()? as usize;
    let mut env_metas = Vec::with_capacity(em_count.min(1024));
    for _ in 0..em_count {
        let elen = dec.u32()? as usize;
        let mut entries = Vec::with_capacity(elen.min(64));
        for _ in 0..elen {
            let name = dec.str()?;
            let is_const = dec.u8()? != 0;
            entries.push((name, is_const));
        }
        env_metas.push(entries);
    }

    let prop_ic_count = dec.u32()?;

    if dec.pos != dec.data.len() {
        return None;
    }

    Some(DecodedProgramMeta {
        funcs,
        num_exports,
        const_strings,
        const_syms,
        const_shapes,
        const_bigints,
        template_sites,
        env_metas,
        prop_ic_count,
    })
}
