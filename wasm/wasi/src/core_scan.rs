//! Minimal Core WebAssembly import/export section scanner.
//!
//! Extracts ordered import `(module, name, kind)` entries and ordered export
//! `(name, kind)` entries from a validated Core `.wasm` binary so `shomado-wasi`
//! can construct positional `WASM_CTL_INSTANTIATE` requests without duplicating
//! a full Core 3.0 decoder.

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreImportEntry {
    pub module: String,
    pub name: String,
    pub kind: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreExportEntry {
    pub name: String,
    pub kind: u8,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CoreModuleMeta {
    pub imports: Vec<CoreImportEntry>,
    pub exports: Vec<CoreExportEntry>,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_u8(&mut self) -> Option<u8> {
        let &b = self.bytes.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn read_slice(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let s = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(s)
    }

    fn read_u32(&mut self) -> Option<u32> {
        let mut out = 0u32;
        let mut shift = 0u32;
        for i in 0..5 {
            let b = self.read_u8()?;
            if i == 4 && (b & 0xf0) != 0 {
                return None;
            }
            out |= u32::from(b & 0x7f) << shift;
            if (b & 0x80) == 0 {
                return Some(out);
            }
            shift += 7;
        }
        None
    }

    fn read_u64(&mut self) -> Option<u64> {
        let mut out = 0u64;
        let mut shift = 0u32;
        for i in 0..10 {
            let b = self.read_u8()?;
            if i == 9 && (b & 0xfe) != 0 {
                return None;
            }
            out |= u64::from(b & 0x7f) << shift;
            if (b & 0x80) == 0 {
                return Some(out);
            }
            shift += 7;
        }
        None
    }

    fn read_s33(&mut self) -> Option<i64> {
        let mut out = 0i64;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.read_u8()?;
            out |= i64::from(b & 0x7f) << shift;
            shift += 7;
            if (b & 0x80) == 0 {
                return Some(out);
            }
        }
        None
    }

    fn read_name(&mut self) -> Option<String> {
        let len = self.read_u32()? as usize;
        let bytes = self.read_slice(len)?;
        core::str::from_utf8(bytes).ok().map(str::to_owned)
    }

    fn skip_reftype(&mut self) -> Option<()> {
        let b = self.read_u8()?;
        if b == 0x63 || b == 0x64 {
            // (ref null? heaptype)
            let h = self.read_u8()?;
            if (h & 0x80) != 0 || h < 0x40 {
                // Multi-byte / concrete s33 heap type index; rewind 1 byte and read s33.
                self.pos -= 1;
                let _ = self.read_s33()?;
            }
        }
        Some(())
    }

    fn skip_limits(&mut self) -> Option<()> {
        let flags = self.read_u8()?;
        let is_64 = (flags & 0x04) != 0;
        let has_max = (flags & 0x01) != 0;
        if is_64 {
            let _ = self.read_u64()?;
            if has_max {
                let _ = self.read_u64()?;
            }
        } else {
            let _ = self.read_u32()?;
            if has_max {
                let _ = self.read_u32()?;
            }
        }
        Some(())
    }

    fn skip_valtype(&mut self) -> Option<()> {
        let b = self.read_u8()?;
        if b == 0x63 || b == 0x64 {
            self.pos -= 1;
            self.skip_reftype()?;
        }
        Some(())
    }
}

/// Scans sections 2 (Import) and 7 (Export) of a Core WebAssembly module.
pub fn scan_core_module(wasm: &[u8]) -> Option<CoreModuleMeta> {
    if wasm.len() < 8 || wasm[..8] != [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00] {
        return None;
    }
    let mut c = Cursor::new(&wasm[8..]);
    let mut meta = CoreModuleMeta::default();

    while c.pos < c.bytes.len() {
        let sec_id = c.read_u8()?;
        let sec_len = c.read_u32()? as usize;
        let payload = c.read_slice(sec_len)?;
        match sec_id {
            2 => {
                let mut sc = Cursor::new(payload);
                let count = sc.read_u32()? as usize;
                meta.imports
                    .reserve(count.min(sc.bytes.len().saturating_sub(sc.pos)).min(4096));
                for _ in 0..count {
                    let module = sc.read_name()?;
                    let name = sc.read_name()?;
                    let kind = sc.read_u8()?;
                    match kind {
                        0x00 => {
                            let _ = sc.read_u32()?;
                        }
                        0x01 => {
                            sc.skip_reftype()?;
                            sc.skip_limits()?;
                        }
                        0x02 => {
                            sc.skip_limits()?;
                        }
                        0x03 => {
                            sc.skip_valtype()?;
                            let _mut = sc.read_u8()?;
                        }
                        0x04 => {
                            let _attr = sc.read_u8()?;
                            let _tidx = sc.read_u32()?;
                        }
                        _ => return None,
                    }
                    meta.imports.push(CoreImportEntry { module, name, kind });
                }
            }
            7 => {
                let mut sc = Cursor::new(payload);
                let count = sc.read_u32()? as usize;
                meta.exports
                    .reserve(count.min(sc.bytes.len().saturating_sub(sc.pos)).min(4096));
                for _ in 0..count {
                    let name = sc.read_name()?;
                    let kind = sc.read_u8()?;
                    let _idx = sc.read_u32()?;
                    meta.exports.push(CoreExportEntry { name, kind });
                }
            }
            _ => {}
        }
    }
    Some(meta)
}
