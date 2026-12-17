//! WebAssembly JavaScript Interface (`WebAssembly` global API) backed natively
//! by `sho.ring_enter` (`OP_MODULE_COMPILE` / `OP_MODULE_INSTANTIATE` / `OP_MODULE_UNLOAD`).

use crate::gc::{ArrayBufferData, JsFunction, JsObject, NativeFn, ObjectKind, PropertyAttrs};
use crate::host::{
    HostModuleCallError, HostModuleVal, HostWasmExport, HostWasmImport, HostWasmImportKind,
    decode_host_module_val, encode_host_module_val, host_module_call, host_module_compile,
    host_module_unload, host_wasm_func_sig, host_wasm_global_get, host_wasm_global_new,
    host_wasm_global_set, host_wasm_instantiate, host_wasm_mem_grow, host_wasm_mem_new,
    host_wasm_mem_read, host_wasm_mem_size, host_wasm_mem_write, host_wasm_table_get,
    host_wasm_table_grow, host_wasm_table_new, host_wasm_table_set, host_wasm_table_size,
};
use crate::intern::{SYM_LENGTH, SYM_NAME, SYM_VALUE, SYM_WK_TO_STRING_TAG};
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsThrow, JsValue, to_int32};

/// Core WebAssembly value type (preserving unsupported types for accurate arity
/// and explicit runtime `TypeError` rejection instead of silent drops).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasmValType {
    I32,
    I64,
    F32,
    F64,
    ExternRef,
    FuncRef,
    Unsupported(u8),
}

/// Hard upper bound on `WebAssembly.Table` length (8 MiB of `JsValue` slots).
const MAX_WASM_TABLE_ELEMENTS: u32 = 1_000_000;

/// Decoded WebAssembly function signature `(params) -> (results)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasmFuncSig {
    pub params: Vec<WasmValType>,
    pub results: Vec<WasmValType>,
}

/// Export descriptor parsed from a WebAssembly binary's Export section (id=7).
#[derive(Clone, Debug)]
pub struct WasmExportInfo {
    pub name: String,
    pub kind: &'static str,
    pub index: u32,
    pub sig: Option<WasmFuncSig>,
    pub val_type: Option<WasmValType>,
    pub mutable: bool,
    pub maximum: Option<u32>,
}

/// Import descriptor parsed from a WebAssembly binary's Import section (id=2).
#[derive(Clone, Debug)]
pub struct WasmImportInfo {
    pub module: String,
    pub name: String,
    pub kind: &'static str,
    pub sig: Option<WasmFuncSig>,
    pub val_type: Option<WasmValType>,
}

/// Internal metadata for a compiled `WebAssembly.Module` object.
#[derive(Clone, Debug)]
pub struct WasmModuleData {
    pub mod_id: u32,
    pub exports: Vec<WasmExportInfo>,
    pub imports: Vec<WasmImportInfo>,
    pub custom_sections: Vec<(String, Vec<u8>)>,
}

/// Internal state of a `WebAssembly.Memory` object.
#[derive(Clone, Debug)]
pub struct WasmMemoryData {
    pub host_id: Option<u32>,
    pub buffer: GcRef,
    pub pages: u32,
    pub maximum: Option<u32>,
}

/// Internal state of a `WebAssembly.Table` object.
#[derive(Clone, Debug)]
pub struct WasmTableData {
    pub host_id: Option<u32>,
    pub element: WasmValType,
    pub elements: Vec<JsValue>,
    pub maximum: Option<u32>,
}

/// Internal state of a `WebAssembly.Global` object.
#[derive(Clone, Debug)]
pub struct WasmGlobalData {
    pub host_id: Option<u32>,
    pub val_type: WasmValType,
    pub mutable: bool,
    pub value: JsValue,
}

/// Installs the global `WebAssembly` namespace object and all constructors.
pub fn install_webassembly(rt: &mut Runtime) {
    let global = rt.global_obj;
    let obj_proto = rt.intrinsics.object_proto;
    let wasm_obj = rt.alloc_object_with_proto(Some(obj_proto));

    let tag = rt.alloc_string("WebAssembly");
    rt.define_own_data_property(
        wasm_obj,
        SYM_WK_TO_STRING_TAG,
        tag,
        PropertyAttrs::new(false, false, true),
    );

    // Static methods on `WebAssembly`
    for (name, func, arity) in [
        ("validate", NativeFn::WasmValidate, 1),
        ("compile", NativeFn::WasmCompile, 1),
        ("instantiate", NativeFn::WasmInstantiate, 1),
    ] {
        let f = rt.alloc_native_fn(name, func, arity, false);
        let sym = rt.interner.intern(name);
        rt.define_own_data_property(
            wasm_obj,
            sym,
            JsValue::from_object(f),
            PropertyAttrs::METHOD_DEFAULT,
        );
    }

    // Error subclasses: CompileError, LinkError, RuntimeError
    for (name, proto, ctor_fn) in [
        (
            "CompileError",
            rt.intrinsics.wasm_compile_error_proto,
            NativeFn::WasmCompileErrorCtor,
        ),
        (
            "LinkError",
            rt.intrinsics.wasm_link_error_proto,
            NativeFn::WasmLinkErrorCtor,
        ),
        (
            "RuntimeError",
            rt.intrinsics.wasm_runtime_error_proto,
            NativeFn::WasmRuntimeErrorCtor,
        ),
    ] {
        let ctor = rt.alloc_native_fn(name, ctor_fn, 1, true);
        let sym_proto = rt.interner.intern("prototype");
        let sym_ctor = rt.interner.intern("constructor");
        let sym_msg = rt.interner.intern("message");
        rt.define_own_data_property(
            ctor,
            sym_proto,
            JsValue::from_object(proto),
            PropertyAttrs::new(false, false, false),
        );
        rt.define_own_data_property(
            proto,
            sym_ctor,
            JsValue::from_object(ctor),
            PropertyAttrs::METHOD_DEFAULT,
        );
        let n_val = rt.alloc_string(name);
        rt.define_own_data_property(proto, SYM_NAME, n_val, PropertyAttrs::METHOD_DEFAULT);
        let empty = rt.alloc_string("");
        rt.define_own_data_property(proto, sym_msg, empty, PropertyAttrs::METHOD_DEFAULT);
        let sym_name = rt.interner.intern(name);
        rt.define_own_data_property(
            wasm_obj,
            sym_name,
            JsValue::from_object(ctor),
            PropertyAttrs::METHOD_DEFAULT,
        );
    }

    // `WebAssembly.Module`
    let mod_proto = rt.intrinsics.wasm_module_proto;
    let mod_ctor = rt.alloc_native_fn("Module", NativeFn::WasmModuleCtor, 1, true);
    link_proto(rt, mod_ctor, mod_proto, "WebAssembly.Module");
    for (name, func, arity) in [
        ("exports", NativeFn::WasmModuleExports, 1),
        ("imports", NativeFn::WasmModuleImports, 1),
        ("customSections", NativeFn::WasmModuleCustomSections, 2),
    ] {
        let f = rt.alloc_native_fn(name, func, arity, false);
        let sym = rt.interner.intern(name);
        rt.define_own_data_property(
            mod_ctor,
            sym,
            JsValue::from_object(f),
            PropertyAttrs::METHOD_DEFAULT,
        );
    }
    let sym_mod = rt.interner.intern("Module");
    rt.define_own_data_property(
        wasm_obj,
        sym_mod,
        JsValue::from_object(mod_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `WebAssembly.Instance`
    let inst_proto = rt.intrinsics.wasm_instance_proto;
    let inst_ctor = rt.alloc_native_fn("Instance", NativeFn::WasmInstanceCtor, 1, true);
    link_proto(rt, inst_ctor, inst_proto, "WebAssembly.Instance");
    let sym_inst = rt.interner.intern("Instance");
    rt.define_own_data_property(
        wasm_obj,
        sym_inst,
        JsValue::from_object(inst_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `WebAssembly.Memory`
    let mem_proto = rt.intrinsics.wasm_memory_proto;
    let mem_ctor = rt.alloc_native_fn("Memory", NativeFn::WasmMemoryCtor, 1, true);
    link_proto(rt, mem_ctor, mem_proto, "WebAssembly.Memory");
    let mem_buf_get =
        rt.alloc_native_fn("get buffer", NativeFn::WasmMemoryProtoGetBuffer, 0, false);
    let sym_buf = rt.interner.intern("buffer");
    rt.define_own_accessor_property(
        mem_proto,
        sym_buf,
        JsValue::from_object(mem_buf_get),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(true, true),
    );
    let mem_grow = rt.alloc_native_fn("grow", NativeFn::WasmMemoryProtoGrow, 1, false);
    let sym_grow = rt.interner.intern("grow");
    rt.define_own_data_property(
        mem_proto,
        sym_grow,
        JsValue::from_object(mem_grow),
        PropertyAttrs::METHOD_DEFAULT,
    );
    let sym_mem = rt.interner.intern("Memory");
    rt.define_own_data_property(
        wasm_obj,
        sym_mem,
        JsValue::from_object(mem_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `WebAssembly.Table`
    let tbl_proto = rt.intrinsics.wasm_table_proto;
    let tbl_ctor = rt.alloc_native_fn("Table", NativeFn::WasmTableCtor, 1, true);
    link_proto(rt, tbl_ctor, tbl_proto, "WebAssembly.Table");
    let tbl_len_get = rt.alloc_native_fn("get length", NativeFn::WasmTableProtoGetLength, 0, false);
    rt.define_own_accessor_property(
        tbl_proto,
        SYM_LENGTH,
        JsValue::from_object(tbl_len_get),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(true, true),
    );
    for (name, func, arity) in [
        ("get", NativeFn::WasmTableProtoGet, 1),
        ("set", NativeFn::WasmTableProtoSet, 1),
        ("grow", NativeFn::WasmTableProtoGrow, 1),
    ] {
        let f = rt.alloc_native_fn(name, func, arity, false);
        let sym = rt.interner.intern(name);
        rt.define_own_data_property(
            tbl_proto,
            sym,
            JsValue::from_object(f),
            PropertyAttrs::METHOD_DEFAULT,
        );
    }
    let sym_tbl = rt.interner.intern("Table");
    rt.define_own_data_property(
        wasm_obj,
        sym_tbl,
        JsValue::from_object(tbl_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `WebAssembly.Global`
    let glb_proto = rt.intrinsics.wasm_global_proto;
    let glb_ctor = rt.alloc_native_fn("Global", NativeFn::WasmGlobalCtor, 1, true);
    link_proto(rt, glb_ctor, glb_proto, "WebAssembly.Global");
    let glb_get = rt.alloc_native_fn("get value", NativeFn::WasmGlobalProtoGetValue, 0, false);
    let glb_set = rt.alloc_native_fn("set value", NativeFn::WasmGlobalProtoSetValue, 1, false);
    rt.define_own_accessor_property(
        glb_proto,
        SYM_VALUE,
        JsValue::from_object(glb_get),
        JsValue::from_object(glb_set),
        PropertyAttrs::accessor(true, true),
    );
    let glb_valof = rt.alloc_native_fn("valueOf", NativeFn::WasmGlobalProtoGetValue, 0, false);
    let sym_valof = rt.interner.intern("valueOf");
    rt.define_own_data_property(
        glb_proto,
        sym_valof,
        JsValue::from_object(glb_valof),
        PropertyAttrs::METHOD_DEFAULT,
    );
    let sym_glb = rt.interner.intern("Global");
    rt.define_own_data_property(
        wasm_obj,
        sym_glb,
        JsValue::from_object(glb_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    let sym_wasm = rt.interner.intern("WebAssembly");
    rt.define_own_data_property(
        global,
        sym_wasm,
        JsValue::from_object(wasm_obj),
        PropertyAttrs::METHOD_DEFAULT,
    );
}

fn link_proto(rt: &mut Runtime, ctor: GcRef, proto: GcRef, tag: &str) {
    let sym_proto = rt.interner.intern("prototype");
    let sym_ctor = rt.interner.intern("constructor");
    rt.define_own_data_property(
        ctor,
        sym_proto,
        JsValue::from_object(proto),
        PropertyAttrs::new(false, false, false),
    );
    rt.define_own_data_property(
        proto,
        sym_ctor,
        JsValue::from_object(ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );
    let tag_val = rt.alloc_string(tag);
    rt.define_own_data_property(
        proto,
        SYM_WK_TO_STRING_TAG,
        tag_val,
        PropertyAttrs::new(false, false, true),
    );
}

fn throw_wasm_error(rt: &mut Runtime, proto: GcRef, name: &str, msg: &str) -> JsThrow {
    let err_ref = rt.alloc_object_with_proto(Some(proto));
    let sym_name = rt.interner.intern(name);
    rt.heap.get_object_mut(err_ref).kind = ObjectKind::Error { name: sym_name };
    let sym_msg = rt.interner.intern("message");
    let msg_val = rt.alloc_string(msg.to_owned());
    rt.define_own_data_property(err_ref, sym_msg, msg_val, PropertyAttrs::METHOD_DEFAULT);
    rt.pending_exception = JsValue::from_object(err_ref);
    JsThrow
}

pub fn wasm_error_ctor(
    rt: &mut Runtime,
    proto: GcRef,
    name: &str,
    msg_arg: JsValue,
    options_arg: JsValue,
) -> JsResult<JsValue> {
    crate::es_modern::make_error_instance(rt, proto, name, msg_arg, options_arg)
}

/// Extracts raw bytes from an `ArrayBuffer`, `TypedArray`, or `DataView` (`BufferSource`).
fn extract_buffer_source(rt: &mut Runtime, val: JsValue) -> JsResult<Vec<u8>> {
    let Some(r) = val.as_object_ref() else {
        rt.throw_type_error("WebAssembly argument must be an ArrayBuffer or ArrayBufferView");
        return Err(JsThrow);
    };
    match &rt.heap.get_object(r).kind {
        ObjectKind::ArrayBuffer(ab) => {
            if ab.detached {
                rt.throw_type_error("ArrayBuffer is detached");
                return Err(JsThrow);
            }
            Ok(ab.data.clone())
        }
        ObjectKind::DataView(dv) => {
            let Some(len) = crate::typed_array::data_view_live_byte_len(&rt.heap, *dv) else {
                rt.throw_type_error("Buffer view is detached or out of bounds");
                return Err(JsThrow);
            };
            let (buf, off) = (dv.buffer, dv.byte_offset);
            let ObjectKind::ArrayBuffer(ab) = &rt.heap.get_object(buf).kind else {
                rt.throw_type_error("Invalid DataView buffer");
                return Err(JsThrow);
            };
            if ab.detached || off + len > ab.data.len() {
                rt.throw_type_error("Buffer view is detached or out of bounds");
                return Err(JsThrow);
            }
            Ok(ab.data[off..off + len].to_vec())
        }
        ObjectKind::TypedArray(ta) => {
            let Some(live_len) = crate::typed_array::typed_array_live_len(&rt.heap, *ta) else {
                rt.throw_type_error("Buffer view is detached or out of bounds");
                return Err(JsThrow);
            };
            let (buf, off, len) = (ta.buffer, ta.byte_offset, live_len * ta.kind.elem_size());
            let ObjectKind::ArrayBuffer(ab) = &rt.heap.get_object(buf).kind else {
                rt.throw_type_error("Invalid TypedArray buffer");
                return Err(JsThrow);
            };
            if ab.detached || off + len > ab.data.len() {
                rt.throw_type_error("Buffer view is detached or out of bounds");
                return Err(JsThrow);
            }
            Ok(ab.data[off..off + len].to_vec())
        }
        _ => {
            rt.throw_type_error("WebAssembly argument must be an ArrayBuffer or ArrayBufferView");
            Err(JsThrow)
        }
    }
}

// ---------------------------------------------------------------------------
// Lightweight pure-Rust WASM section metadata parser (Types, Imports, Funcs, Exports, Custom)
// ---------------------------------------------------------------------------

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
    fn read_u8(&mut self) -> Option<u8> {
        let b = *self.bytes.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }
    fn read_u32_leb(&mut self) -> Option<u32> {
        let mut res = 0u32;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.read_u8()?;
            res |= u32::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                return Some(res);
            }
            shift += 7;
        }
        None
    }
    fn read_bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let slice = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }
    fn read_str(&mut self) -> Option<String> {
        let len = self.read_u32_leb()? as usize;
        let bs = self.read_bytes(len)?;
        std::str::from_utf8(bs).ok().map(str::to_owned)
    }
}

fn decode_val_type(b: u8) -> WasmValType {
    match b {
        0x7F => WasmValType::I32,
        0x7E => WasmValType::I64,
        0x7D => WasmValType::F32,
        0x7C => WasmValType::F64,
        0x6F => WasmValType::ExternRef,
        0x70 => WasmValType::FuncRef,
        other => WasmValType::Unsupported(other),
    }
}

struct ParsedWasmMetadata {
    exports: Vec<WasmExportInfo>,
    imports: Vec<WasmImportInfo>,
    custom_sections: Vec<(String, Vec<u8>)>,
}

fn parse_wasm_metadata(bytes: &[u8]) -> ParsedWasmMetadata {
    let mut types: Vec<WasmFuncSig> = Vec::new();
    let mut func_type_indices: Vec<u32> = Vec::new();
    let mut table_types: Vec<(WasmValType, Option<u32>)> = Vec::new();
    let mut mem_maxes: Vec<Option<u32>> = Vec::new();
    let mut global_types: Vec<(WasmValType, bool)> = Vec::new();
    let mut imports: Vec<WasmImportInfo> = Vec::new();
    let mut exports: Vec<WasmExportInfo> = Vec::new();
    let mut custom_sections: Vec<(String, Vec<u8>)> = Vec::new();

    if bytes.len() < 8 || &bytes[..4] != b"\0asm" {
        return ParsedWasmMetadata {
            exports,
            imports,
            custom_sections,
        };
    }
    let mut cur = Cursor::new(&bytes[8..]);
    while let Some(sec_id) = cur.read_u8() {
        let Some(sec_len) = cur.read_u32_leb() else {
            break;
        };
        let Some(payload) = cur.read_bytes(sec_len as usize) else {
            break;
        };
        let mut sc = Cursor::new(payload);
        match sec_id {
            0 => {
                // Custom section
                if let Some(name) = sc.read_str() {
                    custom_sections.push((name, payload[sc.pos..].to_vec()));
                }
            }
            1 => {
                // Type section
                if let Some(n) = sc.read_u32_leb() {
                    for _ in 0..n {
                        if sc.read_u8() != Some(0x60) {
                            break;
                        }
                        let Some(np) = sc.read_u32_leb() else { break };
                        let mut params = Vec::with_capacity(np as usize);
                        for _ in 0..np {
                            if let Some(b) = sc.read_u8() {
                                params.push(decode_val_type(b));
                            }
                        }
                        let Some(nr) = sc.read_u32_leb() else { break };
                        let mut results = Vec::with_capacity(nr as usize);
                        for _ in 0..nr {
                            if let Some(b) = sc.read_u8() {
                                results.push(decode_val_type(b));
                            }
                        }
                        types.push(WasmFuncSig { params, results });
                    }
                }
            }
            2 => {
                // Import section
                if let Some(n) = sc.read_u32_leb() {
                    for _ in 0..n {
                        let Some(module) = sc.read_str() else { break };
                        let Some(name) = sc.read_str() else { break };
                        let Some(kind_b) = sc.read_u8() else { break };
                        let (kind, sig, val_type) = match kind_b {
                            0x00 => {
                                let sig = sc.read_u32_leb().and_then(|ti| {
                                    func_type_indices.push(ti);
                                    types.get(ti as usize).cloned()
                                });
                                ("function", sig, None)
                            }
                            0x01 => {
                                let elem = decode_val_type(sc.read_u8().unwrap_or(0x70));
                                let flags = sc.read_u8().unwrap_or(0);
                                let _ = sc.read_u32_leb();
                                let max = if (flags & 1) != 0 {
                                    sc.read_u32_leb()
                                } else {
                                    None
                                };
                                table_types.push((elem, max));
                                ("table", None, Some(elem))
                            }
                            0x02 => {
                                let flags = sc.read_u8().unwrap_or(0);
                                let _ = sc.read_u32_leb();
                                let max = if (flags & 1) != 0 {
                                    sc.read_u32_leb()
                                } else {
                                    None
                                };
                                mem_maxes.push(max);
                                ("memory", None, None)
                            }
                            0x03 => {
                                let vt = decode_val_type(sc.read_u8().unwrap_or(0x7F));
                                let mutable = sc.read_u8().unwrap_or(0) != 0;
                                global_types.push((vt, mutable));
                                ("global", None, Some(vt))
                            }
                            _ => break,
                        };
                        imports.push(WasmImportInfo {
                            module,
                            name,
                            kind,
                            sig,
                            val_type,
                        });
                    }
                }
            }
            3 => {
                // Function section
                if let Some(n) = sc.read_u32_leb() {
                    for _ in 0..n {
                        if let Some(ti) = sc.read_u32_leb() {
                            func_type_indices.push(ti);
                        }
                    }
                }
            }
            4 => {
                // Table section
                if let Some(n) = sc.read_u32_leb() {
                    for _ in 0..n {
                        let Some(elem_b) = sc.read_u8() else { break };
                        let elem = decode_val_type(elem_b);
                        let flags = sc.read_u8().unwrap_or(0);
                        let _ = sc.read_u32_leb();
                        let max = if (flags & 1) != 0 {
                            sc.read_u32_leb()
                        } else {
                            None
                        };
                        table_types.push((elem, max));
                    }
                }
            }
            5 => {
                // Memory section
                if let Some(n) = sc.read_u32_leb() {
                    for _ in 0..n {
                        let flags = sc.read_u8().unwrap_or(0);
                        let _ = sc.read_u32_leb();
                        let max = if (flags & 1) != 0 {
                            sc.read_u32_leb()
                        } else {
                            None
                        };
                        mem_maxes.push(max);
                    }
                }
            }
            6 => {
                // Global section (skip constant init expression until 0x0B `end`)
                if let Some(n) = sc.read_u32_leb() {
                    for _ in 0..n {
                        let Some(vt_b) = sc.read_u8() else { break };
                        let Some(mut_b) = sc.read_u8() else { break };
                        global_types.push((decode_val_type(vt_b), mut_b != 0));
                        while let Some(op) = sc.read_u8() {
                            match op {
                                0x0B => break,
                                0x41 | 0x42 | 0xD0 | 0xD2 | 0x23 => {
                                    // LEB immediate (signed/unsigned)
                                    for _ in 0..10 {
                                        let Some(b) = sc.read_u8() else { break };
                                        if (b & 0x80) == 0 {
                                            break;
                                        }
                                    }
                                }
                                0x43 => {
                                    let _ = sc.read_bytes(4);
                                }
                                0x44 => {
                                    let _ = sc.read_bytes(8);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            7 => {
                // Export section
                if let Some(n) = sc.read_u32_leb() {
                    for _ in 0..n {
                        let Some(name) = sc.read_str() else { break };
                        let Some(kind_b) = sc.read_u8() else { break };
                        let Some(index) = sc.read_u32_leb() else {
                            break;
                        };
                        let (kind, sig, val_type, mutable, maximum) = match kind_b {
                            0x00 => {
                                let sig = func_type_indices
                                    .get(index as usize)
                                    .and_then(|&ti| types.get(ti as usize))
                                    .cloned();
                                ("function", sig, None, false, None)
                            }
                            0x01 => {
                                let (vt, max) = table_types
                                    .get(index as usize)
                                    .copied()
                                    .unwrap_or((WasmValType::FuncRef, None));
                                ("table", None, Some(vt), false, max)
                            }
                            0x02 => {
                                let max = mem_maxes.get(index as usize).copied().flatten();
                                ("memory", None, None, false, max)
                            }
                            0x03 => {
                                let (vt, m) = global_types
                                    .get(index as usize)
                                    .copied()
                                    .unwrap_or((WasmValType::I32, false));
                                ("global", None, Some(vt), m, None)
                            }
                            _ => continue,
                        };
                        exports.push(WasmExportInfo {
                            name,
                            kind,
                            index,
                            sig,
                            val_type,
                            mutable,
                            maximum,
                        });
                    }
                }
            }
            _ => {}
        }
    }
    ParsedWasmMetadata {
        exports,
        imports,
        custom_sections,
    }
}

fn compile_wasm_module_obj(rt: &mut Runtime, bytes: &[u8]) -> JsResult<GcRef> {
    const RING_ELIMIT: i32 = -4;
    let mod_id = match host_module_compile(bytes) {
        Ok(id) => id,
        Err(RING_ELIMIT) => {
            // Reclaim unreachable `WebAssembly.Module` handles via GC (`OP_MODULE_UNLOAD`)
            // and retry once before surfacing `CompileError`.
            rt.gc_collect();
            match host_module_compile(bytes) {
                Ok(id) => id,
                Err(rc) => {
                    return Err(throw_wasm_error(
                        rt,
                        rt.intrinsics.wasm_compile_error_proto,
                        "CompileError",
                        &format!("WebAssembly module failed validation/compilation (status {rc})"),
                    ));
                }
            }
        }
        Err(rc) => {
            return Err(throw_wasm_error(
                rt,
                rt.intrinsics.wasm_compile_error_proto,
                "CompileError",
                &format!("WebAssembly module failed validation/compilation (status {rc})"),
            ));
        }
    };
    let meta = parse_wasm_metadata(bytes);
    let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.wasm_module_proto));
    obj.kind = ObjectKind::WasmModule(Box::new(WasmModuleData {
        mod_id,
        exports: meta.exports,
        imports: meta.imports,
        custom_sections: meta.custom_sections,
    }));
    Ok(rt.heap.alloc_object(obj))
}

thread_local! {
    static ACTIVE_WASM_RT: std::cell::Cell<*mut Runtime> =
        const { std::cell::Cell::new(std::ptr::null_mut()) };
}

struct ActiveWasmRtGuard {
    prev: *mut Runtime,
}

impl ActiveWasmRtGuard {
    fn enter(rt: &mut Runtime) -> Self {
        let prev = ACTIVE_WASM_RT.with(|c| c.replace(std::ptr::from_mut(rt)));
        Self { prev }
    }
}

impl Drop for ActiveWasmRtGuard {
    fn drop(&mut self) {
        ACTIVE_WASM_RT.with(|c| c.set(self.prev));
    }
}

fn val_type_to_wire_tag(vt: WasmValType) -> Option<u8> {
    match vt {
        WasmValType::I32 => Some(0),
        WasmValType::I64 => Some(1),
        WasmValType::F32 => Some(2),
        WasmValType::F64 => Some(3),
        WasmValType::ExternRef => Some(4),
        WasmValType::FuncRef => Some(5),
        WasmValType::Unsupported(_) => None,
    }
}

fn wire_tag_to_val_type(tag: u8) -> WasmValType {
    match tag {
        0 => WasmValType::I32,
        1 => WasmValType::I64,
        2 => WasmValType::F32,
        3 => WasmValType::F64,
        4 => WasmValType::ExternRef,
        5 => WasmValType::FuncRef,
        other => WasmValType::Unsupported(other),
    }
}

fn marshal_js_val_for_wasm(
    rt: &mut Runtime,
    vt: WasmValType,
    val: JsValue,
) -> JsResult<HostModuleVal> {
    match vt {
        WasmValType::I32 => Ok(HostModuleVal::I32(to_int32(rt.to_number(val)?))),
        WasmValType::I64 => {
            let bi = rt.to_bigint(val)?;
            Ok(HostModuleVal::I64(bi.to_i64_wrapping()))
        }
        WasmValType::F32 => Ok(HostModuleVal::F32(rt.to_number(val)? as f32)),
        WasmValType::F64 => Ok(HostModuleVal::F64(rt.to_number(val)?)),
        WasmValType::ExternRef => {
            if val.is_null() {
                Ok(HostModuleVal::ExternRef(None))
            } else {
                let id = rt.intern_wasm_externref(val)?;
                rt.wasm_externref_pins.push(id);
                Ok(HostModuleVal::ExternRef(Some(id)))
            }
        }
        WasmValType::FuncRef => {
            if val.is_null() {
                Ok(HostModuleVal::FuncRef(None))
            } else if let Some(r) = val.as_object_ref()
                && let ObjectKind::Function(JsFunction::WasmExportFn { table_slot, .. }) =
                    &rt.heap.get_object(r).kind
            {
                Ok(HostModuleVal::FuncRef(Some(*table_slot)))
            } else {
                rt.throw_type_error(
                    "WebAssembly funcref value must be null or an exported function",
                );
                Err(JsThrow)
            }
        }
        WasmValType::Unsupported(code) => {
            rt.throw_type_error(&format!("Unsupported WebAssembly value type 0x{code:02x}"));
            Err(JsThrow)
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn host_alloc_or_fallback(
    rt: &mut Runtime,
    res: Result<u32, i32>,
    err_msg: &str,
) -> JsResult<Option<u32>> {
    match res {
        Ok(id) => Ok(Some(id)),
        Err(_) => {
            rt.throw_range_error(err_msg);
            Err(JsThrow)
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn host_alloc_or_fallback(
    _rt: &mut Runtime,
    res: Result<u32, i32>,
    _err_msg: &str,
) -> JsResult<Option<u32>> {
    Ok(res.ok())
}

fn sync_single_memory_to_host(rt: &Runtime, mem_ref: GcRef) {
    let (host_id, buf_ref) = match &rt.heap.get_object(mem_ref).kind {
        ObjectKind::WasmMemory(m) => (m.host_id, m.buffer),
        _ => return,
    };
    let Some(hid) = host_id else { return };
    if let ObjectKind::ArrayBuffer(ab) = &rt.heap.get_object(buf_ref).kind
        && !ab.detached
        && !ab.data.is_empty()
    {
        let _ = host_wasm_mem_write(hid, 0, &ab.data);
    }
}

fn sync_single_memory_from_host(rt: &mut Runtime, mem_ref: GcRef) {
    let (host_id, old_buf, old_pages) = match &rt.heap.get_object(mem_ref).kind {
        ObjectKind::WasmMemory(m) => (m.host_id, m.buffer, m.pages),
        _ => return,
    };
    let Some(hid) = host_id else { return };
    let Ok(cur_pages) = host_wasm_mem_size(hid) else {
        return;
    };
    let byte_len = (cur_pages as usize).saturating_mul(65536);
    if cur_pages != old_pages {
        if let ObjectKind::ArrayBuffer(ab) = &mut rt.heap.get_object_mut(old_buf).kind {
            ab.detached = true;
            ab.data.clear();
        }
        let mut data = vec![0u8; byte_len];
        if byte_len > 0 {
            let _ = host_wasm_mem_read(hid, 0, &mut data);
        }
        let mut new_ab = JsObject::new_ordinary(Some(rt.intrinsics.array_buffer_proto));
        new_ab.kind = ObjectKind::ArrayBuffer(ArrayBufferData {
            data,
            max_byte_length: byte_len,
            resizable: false,
            detached: false,
        });
        let new_buf = rt.heap.alloc_object(new_ab);
        if let ObjectKind::WasmMemory(m) = &mut rt.heap.get_object_mut(mem_ref).kind {
            m.pages = cur_pages;
            m.buffer = new_buf;
        }
    } else if byte_len > 0 {
        let mut tmp = vec![0u8; byte_len];
        if host_wasm_mem_read(hid, 0, &mut tmp).is_ok()
            && let ObjectKind::ArrayBuffer(ab) = &mut rt.heap.get_object_mut(old_buf).kind
            && !ab.detached
            && ab.data.len() == byte_len
        {
            ab.data.copy_from_slice(&tmp);
        }
    }
}

fn sync_all_wasm_memories_to_host(rt: &Runtime) {
    for &mem_ref in rt.wasm_host_memories.values() {
        sync_single_memory_to_host(rt, mem_ref);
    }
}

fn sync_all_wasm_memories_from_host(rt: &mut Runtime) {
    let refs: Vec<GcRef> = rt.wasm_host_memories.values().copied().collect();
    for mem_ref in refs {
        sync_single_memory_from_host(rt, mem_ref);
    }
}

fn wrap_host_memory(rt: &mut Runtime, host_id: u32, maximum: Option<u32>) -> GcRef {
    if let Some(&existing) = rt.wasm_host_memories.get(&host_id) {
        sync_single_memory_from_host(rt, existing);
        return existing;
    }
    let pages = host_wasm_mem_size(host_id).unwrap_or(0);
    let byte_len = (pages as usize).saturating_mul(65536);
    let mut data = vec![0u8; byte_len];
    if byte_len > 0 {
        let _ = host_wasm_mem_read(host_id, 0, &mut data);
    }
    let mut ab = JsObject::new_ordinary(Some(rt.intrinsics.array_buffer_proto));
    ab.kind = ObjectKind::ArrayBuffer(ArrayBufferData {
        data,
        max_byte_length: byte_len,
        resizable: false,
        detached: false,
    });
    let buf_ref = rt.heap.alloc_object(ab);
    let mut mem = JsObject::new_ordinary(Some(rt.intrinsics.wasm_memory_proto));
    mem.kind = ObjectKind::WasmMemory(WasmMemoryData {
        host_id: Some(host_id),
        buffer: buf_ref,
        pages,
        maximum,
    });
    let mem_ref = rt.heap.alloc_object(mem);
    rt.wasm_host_memories.insert(host_id, mem_ref);
    mem_ref
}

fn wrap_host_table(
    rt: &mut Runtime,
    host_id: u32,
    element: WasmValType,
    maximum: Option<u32>,
) -> GcRef {
    if let Some(&existing) = rt.wasm_host_tables.get(&host_id) {
        return existing;
    }
    let mut tbl = JsObject::new_ordinary(Some(rt.intrinsics.wasm_table_proto));
    tbl.kind = ObjectKind::WasmTable(WasmTableData {
        host_id: Some(host_id),
        element,
        elements: Vec::new(),
        maximum,
    });
    let tbl_ref = rt.heap.alloc_object(tbl);
    rt.wasm_host_tables.insert(host_id, tbl_ref);
    tbl_ref
}

fn wrap_host_global(rt: &mut Runtime, host_id: u32, val_type: WasmValType, mutable: bool) -> GcRef {
    if let Some(&existing) = rt.wasm_host_globals.get(&host_id) {
        return existing;
    }
    let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.wasm_global_proto));
    obj.kind = ObjectKind::WasmGlobal(WasmGlobalData {
        host_id: Some(host_id),
        val_type,
        mutable,
        value: JsValue::UNDEFINED,
    });
    let g_ref = rt.heap.alloc_object(obj);
    rt.wasm_host_globals.insert(host_id, g_ref);
    g_ref
}

/// Re-entrant trampoline invoked by `sho-lib` when user WebAssembly calls a
/// JS function supplied via `WebAssembly.Instance(..., importObject)`.
pub fn invoke_js_import_trampoline(cb_id: u32, buf_ptr: u32, buf_len: u32) -> i32 {
    let rt_ptr = ACTIVE_WASM_RT.with(|c| c.get());
    if rt_ptr.is_null() || buf_ptr == 0 || buf_len < 8 {
        return -1;
    }
    // SAFETY: `ActiveWasmRtGuard` guarantees `rt_ptr` points to the exclusively
    // borrowed `Runtime` suspended inside the synchronous host call on this
    // single-threaded `wasm32` guest stack.
    let rt: &mut Runtime = unsafe { &mut *rt_ptr };
    let Some((cb_fn, sig)) = rt.wasm_import_callbacks.get(cb_id as usize).cloned() else {
        return -1;
    };
    let wire_in: Vec<u8> = unsafe {
        std::slice::from_raw_parts(buf_ptr as usize as *const u8, buf_len as usize).to_vec()
    };
    let argc = u32::from_le_bytes(wire_in[0..4].try_into().unwrap()) as usize;
    let retc = u32::from_le_bytes(wire_in[4..8].try_into().unwrap()) as usize;
    if 8 + argc.max(retc) * 16 > wire_in.len() {
        return -1;
    }

    // Pull host memory updates so the JS callback sees writes Wasm just made.
    sync_all_wasm_memories_from_host(rt);

    let saved = rt.shadow.sp();
    if rt.shadow.push(cb_fn).is_none() {
        return -1;
    }
    let mut js_args = Vec::with_capacity(argc);
    for i in 0..argc {
        let Some(hv) = decode_host_module_val(&wire_in[8 + i * 16..8 + (i + 1) * 16]) else {
            rt.shadow.pop_to(saved);
            return -1;
        };
        let jv = unmarshal_wasm_val(rt, hv);
        if rt.shadow.push(jv).is_none() {
            rt.shadow.pop_to(saved);
            return -1;
        }
        js_args.push(jv);
    }

    let call_res = rt.call_value(cb_fn, JsValue::UNDEFINED, &js_args);
    sync_all_wasm_memories_to_host(rt);

    let ret_val = match call_res {
        Ok(v) => v,
        Err(JsThrow) => {
            // Preserve `rt.pending_exception` (including `throw undefined;`) so
            // the outer `OP_MODULE_CALL` or `WASM_CTL_INSTANTIATE` surfaces it.
            rt.wasm_import_threw = true;
            rt.shadow.pop_to(saved);
            return -1;
        }
    };
    if rt.shadow.push(ret_val).is_none() {
        rt.shadow.pop_to(saved);
        return -1;
    }

    let saved_pins = rt.wasm_externref_pins.len();
    let encoded_rets: JsResult<Vec<HostModuleVal>> = match sig.results.len() {
        0 => Ok(Vec::new()),
        1 => marshal_js_val_for_wasm(rt, sig.results[0], ret_val).map(|v| vec![v]),
        n => {
            let (iter, next_fn) = match rt.get_iterator(ret_val) {
                Ok(pair) => pair,
                Err(JsThrow) => {
                    rt.wasm_import_threw = true;
                    rt.wasm_externref_pins.truncate(saved_pins);
                    rt.shadow.pop_to(saved);
                    return -1;
                }
            };
            if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                rt.wasm_import_threw = true;
                rt.wasm_externref_pins.truncate(saved_pins);
                rt.shadow.pop_to(saved);
                return -1;
            }
            let mut vals = Vec::with_capacity(n);
            let mut res = Ok(());
            for &rty in &sig.results {
                match rt.iterator_step(iter, next_fn) {
                    Ok(Some(item)) => {
                        let item_sp = rt.shadow.sp();
                        if rt.shadow.push(item).is_none() {
                            rt.throw_range_error("Maximum call stack size exceeded");
                            let _ = rt.iterator_close(iter, true);
                            res = Err(JsThrow);
                            break;
                        }
                        let mres = marshal_js_val_for_wasm(rt, rty, item);
                        rt.shadow.pop_to(item_sp);
                        match mres {
                            Ok(hv) => vals.push(hv),
                            Err(JsThrow) => {
                                let _ = rt.iterator_close(iter, true);
                                res = Err(JsThrow);
                                break;
                            }
                        }
                    }
                    Ok(None) => {
                        rt.throw_type_error(
                            "WebAssembly multi-value JS import returned too few values",
                        );
                        res = Err(JsThrow);
                        break;
                    }
                    Err(JsThrow) => {
                        res = Err(JsThrow);
                        break;
                    }
                }
            }
            res.map(|()| vals)
        }
    };
    rt.shadow.pop_to(saved);

    let Ok(host_rets) = encoded_rets else {
        rt.wasm_import_threw = true;
        rt.wasm_externref_pins.truncate(saved_pins);
        return -1;
    };
    // Note: in-flight returned `externref` pins remain pinned until the outer
    // `call_wasm_export_fn` / `instantiate_wasm_module_obj` truncates
    // `wasm_externref_pins` once the host returns control.
    // SAFETY: `buf_ptr..buf_ptr+buf_len` is our allocated scratch buffer.
    let wire_out =
        unsafe { std::slice::from_raw_parts_mut(buf_ptr as usize as *mut u8, buf_len as usize) };
    for (i, hv) in host_rets.into_iter().enumerate() {
        let enc = encode_host_module_val(hv);
        wire_out[8 + i * 16..8 + (i + 1) * 16].copy_from_slice(&enc);
    }
    0
}

fn instantiate_wasm_module_obj(
    rt: &mut Runtime,
    mod_ref: GcRef,
    import_obj: JsValue,
) -> JsResult<GcRef> {
    let (mod_id, imports_meta, exports_meta) = match &rt.heap.get_object(mod_ref).kind {
        ObjectKind::WasmModule(m) => (m.mod_id, m.imports.clone(), m.exports.clone()),
        _ => {
            rt.throw_type_error("WebAssembly.Instance requires a WebAssembly.Module");
            return Err(JsThrow);
        }
    };

    if !import_obj.is_undefined() && !import_obj.is_object() {
        rt.throw_type_error("WebAssembly.Instance importObject must be an object");
        return Err(JsThrow);
    }
    if !imports_meta.is_empty() && !import_obj.is_object() {
        rt.throw_type_error("WebAssembly.Instance requires an importObject for module imports");
        return Err(JsThrow);
    }

    let saved = rt.shadow.sp();
    if rt.shadow.push(JsValue::from_object(mod_ref)).is_none()
        || rt.shadow.push(import_obj).is_none()
    {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    let saved_cb_len = rt.wasm_import_callbacks.len();
    let saved_pins = rt.wasm_externref_pins.len();
    let mut host_imports = Vec::with_capacity(imports_meta.len());
    let link_res: JsResult<()> = (|| {
        for imp in &imports_meta {
            let mod_sym = rt.interner.intern(&imp.module);
            let mod_ns = rt.get_property_sym(import_obj, mod_sym)?;
            if !mod_ns.is_object() {
                return Err(throw_wasm_error(
                    rt,
                    rt.intrinsics.wasm_link_error_proto,
                    "LinkError",
                    &format!("Missing import module '{}'", imp.module),
                ));
            }
            let name_sym = rt.interner.intern(&imp.name);
            let val = rt.get_property_sym(mod_ns, name_sym)?;
            let kind = match imp.kind {
                "function" => {
                    if let Some(r) = val.as_object_ref()
                        && let ObjectKind::Function(JsFunction::WasmExportFn { table_slot, .. }) =
                            &rt.heap.get_object(r).kind
                    {
                        HostWasmImportKind::FuncSlot(*table_slot)
                    } else if rt.is_callable(val) {
                        let sig = imp.sig.clone().unwrap_or(WasmFuncSig {
                            params: Vec::new(),
                            results: Vec::new(),
                        });
                        let cb_id = rt.wasm_import_callbacks.len() as u32;
                        rt.wasm_import_callbacks.push((val, sig));
                        HostWasmImportKind::JsCallback(cb_id)
                    } else {
                        return Err(throw_wasm_error(
                            rt,
                            rt.intrinsics.wasm_link_error_proto,
                            "LinkError",
                            &format!("Import '{}.{}' must be a function", imp.module, imp.name),
                        ));
                    }
                }
                "memory" => {
                    let Some(hid) = val.as_object_ref().and_then(|r| {
                        if let ObjectKind::WasmMemory(m) = &rt.heap.get_object(r).kind {
                            m.host_id
                        } else {
                            None
                        }
                    }) else {
                        return Err(throw_wasm_error(
                            rt,
                            rt.intrinsics.wasm_link_error_proto,
                            "LinkError",
                            &format!(
                                "Import '{}.{}' must be a WebAssembly.Memory",
                                imp.module, imp.name
                            ),
                        ));
                    };
                    HostWasmImportKind::Memory(hid)
                }
                "table" => {
                    let Some(hid) = val.as_object_ref().and_then(|r| {
                        if let ObjectKind::WasmTable(t) = &rt.heap.get_object(r).kind {
                            t.host_id
                        } else {
                            None
                        }
                    }) else {
                        return Err(throw_wasm_error(
                            rt,
                            rt.intrinsics.wasm_link_error_proto,
                            "LinkError",
                            &format!(
                                "Import '{}.{}' must be a WebAssembly.Table",
                                imp.module, imp.name
                            ),
                        ));
                    };
                    HostWasmImportKind::Table(hid)
                }
                "global" => {
                    if let Some(hid) = val.as_object_ref().and_then(|r| {
                        if let ObjectKind::WasmGlobal(g) = &rt.heap.get_object(r).kind {
                            g.host_id
                        } else {
                            None
                        }
                    }) {
                        HostWasmImportKind::Global(hid)
                    } else if let Some(vt) = imp.val_type {
                        let hv = marshal_js_val_for_wasm(rt, vt, val)?;
                        let Some(tag) = val_type_to_wire_tag(vt) else {
                            return Err(throw_wasm_error(
                                rt,
                                rt.intrinsics.wasm_link_error_proto,
                                "LinkError",
                                "Unsupported global import type",
                            ));
                        };
                        let Ok(hid) = host_wasm_global_new(tag, false, hv) else {
                            return Err(throw_wasm_error(
                                rt,
                                rt.intrinsics.wasm_link_error_proto,
                                "LinkError",
                                "Failed to allocate imported WebAssembly.Global",
                            ));
                        };
                        HostWasmImportKind::Global(hid)
                    } else {
                        return Err(throw_wasm_error(
                            rt,
                            rt.intrinsics.wasm_link_error_proto,
                            "LinkError",
                            &format!(
                                "Import '{}.{}' must be a WebAssembly.Global",
                                imp.module, imp.name
                            ),
                        ));
                    }
                }
                _ => {
                    return Err(throw_wasm_error(
                        rt,
                        rt.intrinsics.wasm_link_error_proto,
                        "LinkError",
                        "Unsupported WebAssembly import kind",
                    ));
                }
            };
            host_imports.push(HostWasmImport {
                module: imp.module.clone(),
                name: imp.name.clone(),
                kind,
            });
        }
        Ok(())
    })();
    if let Err(e) = link_res {
        rt.wasm_import_callbacks.truncate(saved_cb_len);
        rt.wasm_externref_pins.truncate(saved_pins);
        rt.shadow.pop_to(saved);
        return Err(e);
    }

    sync_all_wasm_memories_to_host(rt);
    let prev_threw = std::mem::replace(&mut rt.wasm_import_threw, false);
    let inst_res = {
        let _guard = ActiveWasmRtGuard::enter(rt);
        host_wasm_instantiate(mod_id, &host_imports, exports_meta.len())
    };
    let import_threw = std::mem::replace(&mut rt.wasm_import_threw, prev_threw);
    rt.wasm_externref_pins.truncate(saved_pins);
    sync_all_wasm_memories_from_host(rt);

    let host_exports = match inst_res {
        Ok(exps) => exps,
        Err(HostModuleCallError::Trap(code)) => {
            rt.wasm_import_callbacks.truncate(saved_cb_len);
            rt.shadow.pop_to(saved);
            if import_threw {
                return Err(JsThrow);
            }
            return Err(throw_wasm_error(
                rt,
                rt.intrinsics.wasm_runtime_error_proto,
                "RuntimeError",
                &format!("WebAssembly start trapped (code {code})"),
            ));
        }
        Err(HostModuleCallError::Ring(rc)) => {
            rt.wasm_import_callbacks.truncate(saved_cb_len);
            rt.shadow.pop_to(saved);
            return Err(throw_wasm_error(
                rt,
                rt.intrinsics.wasm_link_error_proto,
                "LinkError",
                &format!("WebAssembly instantiation failed (status {rc})"),
            ));
        }
    };

    let exports_obj = rt.alloc_object_with_proto(None);
    if rt.shadow.push(JsValue::from_object(exports_obj)).is_none() {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    for (i, exp) in exports_meta.iter().enumerate() {
        let Some(&he) = host_exports.get(i) else {
            break;
        };
        let exported_val = match (exp.kind, he) {
            ("function", HostWasmExport::FuncSlot(table_slot)) => {
                let sig = exp.sig.clone().unwrap_or(WasmFuncSig {
                    params: Vec::new(),
                    results: Vec::new(),
                });
                let arity = sig.params.len() as f64;
                let name_val = rt.alloc_string(exp.name.clone());
                let fn_ref = rt.heap.alloc_object(JsObject::new_function(
                    Some(rt.intrinsics.function_proto),
                    JsFunction::WasmExportFn {
                        mod_ref: Some(mod_ref),
                        table_slot,
                        sig: Box::new(sig),
                    },
                ));
                rt.wasm_funcref_wrappers.insert(table_slot, fn_ref);
                rt.define_own_data_property(
                    fn_ref,
                    SYM_LENGTH,
                    JsValue::from_number(arity),
                    PropertyAttrs::new(false, false, true),
                );
                rt.define_own_data_property(
                    fn_ref,
                    SYM_NAME,
                    name_val,
                    PropertyAttrs::new(false, false, true),
                );
                JsValue::from_object(fn_ref)
            }
            ("memory", HostWasmExport::Memory(hid)) => {
                JsValue::from_object(wrap_host_memory(rt, hid, exp.maximum))
            }
            ("table", HostWasmExport::Table(hid)) => JsValue::from_object(wrap_host_table(
                rt,
                hid,
                exp.val_type.unwrap_or(WasmValType::FuncRef),
                exp.maximum,
            )),
            ("global", HostWasmExport::Global(hid)) => JsValue::from_object(wrap_host_global(
                rt,
                hid,
                exp.val_type.unwrap_or(WasmValType::I32),
                exp.mutable,
            )),
            _ => continue,
        };
        let sym = rt.interner.intern(&exp.name);
        rt.define_own_data_property(
            exports_obj,
            sym,
            exported_val,
            PropertyAttrs::new(false, true, false),
        );
    }
    rt.heap.get_object_mut(exports_obj).extensible = false;

    let inst_ref = rt.alloc_object_with_proto(Some(rt.intrinsics.wasm_instance_proto));
    rt.heap.get_object_mut(inst_ref).kind = ObjectKind::WasmInstance(mod_ref);
    let sym_exports = rt.interner.intern("exports");
    rt.define_own_data_property(
        inst_ref,
        sym_exports,
        JsValue::from_object(exports_obj),
        PropertyAttrs::new(false, true, false),
    );
    rt.shadow.pop_to(saved);
    Ok(inst_ref)
}

// ---------------------------------------------------------------------------
// Built-in entrypoints
// ---------------------------------------------------------------------------

pub fn wasm_validate(rt: &mut Runtime, bytes_val: JsValue) -> JsResult<JsValue> {
    const RING_ELIMIT: i32 = -4;
    let bytes = extract_buffer_source(rt, bytes_val)?;
    match host_module_compile(&bytes) {
        Ok(id) => {
            let _ = host_module_unload(id);
            Ok(JsValue::TRUE)
        }
        Err(RING_ELIMIT) => {
            rt.gc_collect();
            match host_module_compile(&bytes) {
                Ok(id) => {
                    let _ = host_module_unload(id);
                    Ok(JsValue::TRUE)
                }
                Err(_) => Ok(JsValue::FALSE),
            }
        }
        Err(_) => Ok(JsValue::FALSE),
    }
}

pub fn wasm_module_ctor(
    rt: &mut Runtime,
    is_construct: bool,
    bytes_val: JsValue,
) -> JsResult<JsValue> {
    if !is_construct {
        rt.throw_type_error("WebAssembly.Module must be invoked with 'new'");
        return Err(JsThrow);
    }
    let bytes = extract_buffer_source(rt, bytes_val)?;
    let r = compile_wasm_module_obj(rt, &bytes)?;
    Ok(JsValue::from_object(r))
}

pub fn wasm_compile(rt: &mut Runtime, bytes_val: JsValue) -> JsResult<JsValue> {
    let prom_ref = rt.alloc_promise(rt.intrinsics.promise_proto);
    let prom_val = JsValue::from_object(prom_ref);
    let saved = rt.shadow.sp();
    if rt.shadow.push(prom_val).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res =
        extract_buffer_source(rt, bytes_val).and_then(|bytes| compile_wasm_module_obj(rt, &bytes));
    match res {
        Ok(mod_ref) => rt.fulfill_promise(prom_ref, JsValue::from_object(mod_ref)),
        Err(JsThrow) => {
            let exc = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            rt.reject_promise(prom_ref, exc);
        }
    }
    rt.shadow.pop_to(saved);
    Ok(prom_val)
}

pub fn wasm_instance_ctor(
    rt: &mut Runtime,
    is_construct: bool,
    mod_val: JsValue,
    import_obj: JsValue,
) -> JsResult<JsValue> {
    if !is_construct {
        rt.throw_type_error("WebAssembly.Instance must be invoked with 'new'");
        return Err(JsThrow);
    }
    let Some(mod_ref) = mod_val.as_object_ref() else {
        rt.throw_type_error("WebAssembly.Instance requires a WebAssembly.Module");
        return Err(JsThrow);
    };
    let inst_ref = instantiate_wasm_module_obj(rt, mod_ref, import_obj)?;
    Ok(JsValue::from_object(inst_ref))
}

pub fn wasm_instantiate(
    rt: &mut Runtime,
    first_arg: JsValue,
    import_obj: JsValue,
) -> JsResult<JsValue> {
    let prom_ref = rt.alloc_promise(rt.intrinsics.promise_proto);
    let prom_val = JsValue::from_object(prom_ref);
    let saved = rt.shadow.sp();
    if rt.shadow.push(prom_val).is_none() || rt.shadow.push(import_obj).is_none() {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    let is_mod = first_arg
        .as_object_ref()
        .is_some_and(|r| matches!(rt.heap.get_object(r).kind, ObjectKind::WasmModule(_)));

    let res = if is_mod {
        let mod_ref = first_arg.as_object_ref().unwrap();
        instantiate_wasm_module_obj(rt, mod_ref, import_obj).map(JsValue::from_object)
    } else {
        extract_buffer_source(rt, first_arg).and_then(|bytes| {
            let mod_ref = compile_wasm_module_obj(rt, &bytes)?;
            if rt.shadow.push(JsValue::from_object(mod_ref)).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let inst_ref = instantiate_wasm_module_obj(rt, mod_ref, import_obj)?;
            if rt.shadow.push(JsValue::from_object(inst_ref)).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let pair = rt.alloc_ordinary_object();
            let pair_ref = pair.as_object_ref().unwrap();
            let sym_m = rt.interner.intern("module");
            let sym_i = rt.interner.intern("instance");
            rt.define_own_data_property(
                pair_ref,
                sym_m,
                JsValue::from_object(mod_ref),
                PropertyAttrs::DATA_DEFAULT,
            );
            rt.define_own_data_property(
                pair_ref,
                sym_i,
                JsValue::from_object(inst_ref),
                PropertyAttrs::DATA_DEFAULT,
            );
            Ok(pair)
        })
    };

    match res {
        Ok(v) => rt.fulfill_promise(prom_ref, v),
        Err(JsThrow) => {
            let exc = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            rt.reject_promise(prom_ref, exc);
        }
    }
    rt.shadow.pop_to(saved);
    Ok(prom_val)
}

pub fn wasm_module_exports(rt: &mut Runtime, mod_val: JsValue) -> JsResult<JsValue> {
    let exports = match mod_val.as_object_ref().map(|r| &rt.heap.get_object(r).kind) {
        Some(ObjectKind::WasmModule(m)) => m.exports.clone(),
        _ => {
            rt.throw_type_error("WebAssembly.Module.exports requires a WebAssembly.Module");
            return Err(JsThrow);
        }
    };
    let arr = rt.alloc_array(Vec::with_capacity(exports.len()));
    let arr_ref = arr.as_object_ref().unwrap();
    let saved = rt.shadow.sp();
    if rt.shadow.push(arr).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let sym_kind = rt.interner.intern("kind");
    for e in exports {
        let o = rt.alloc_ordinary_object();
        let oref = o.as_object_ref().unwrap();
        if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(arr_ref).kind {
            elems.push(o);
        }
        // Attach each string immediately so it is transitively rooted through `arr -> o`.
        let n = rt.alloc_string(e.name);
        rt.define_own_data_property(oref, SYM_NAME, n, PropertyAttrs::DATA_DEFAULT);
        let k = rt.alloc_string(e.kind);
        rt.define_own_data_property(oref, sym_kind, k, PropertyAttrs::DATA_DEFAULT);
    }
    rt.shadow.pop_to(saved);
    Ok(arr)
}

pub fn wasm_module_imports(rt: &mut Runtime, mod_val: JsValue) -> JsResult<JsValue> {
    let imports = match mod_val.as_object_ref().map(|r| &rt.heap.get_object(r).kind) {
        Some(ObjectKind::WasmModule(m)) => m.imports.clone(),
        _ => {
            rt.throw_type_error("WebAssembly.Module.imports requires a WebAssembly.Module");
            return Err(JsThrow);
        }
    };
    let arr = rt.alloc_array(Vec::with_capacity(imports.len()));
    let arr_ref = arr.as_object_ref().unwrap();
    let saved = rt.shadow.sp();
    if rt.shadow.push(arr).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let sym_mod = rt.interner.intern("module");
    let sym_kind = rt.interner.intern("kind");
    for imp in imports {
        let o = rt.alloc_ordinary_object();
        let oref = o.as_object_ref().unwrap();
        if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(arr_ref).kind {
            elems.push(o);
        }
        let m = rt.alloc_string(imp.module);
        rt.define_own_data_property(oref, sym_mod, m, PropertyAttrs::DATA_DEFAULT);
        let n = rt.alloc_string(imp.name);
        rt.define_own_data_property(oref, SYM_NAME, n, PropertyAttrs::DATA_DEFAULT);
        let k = rt.alloc_string(imp.kind);
        rt.define_own_data_property(oref, sym_kind, k, PropertyAttrs::DATA_DEFAULT);
    }
    rt.shadow.pop_to(saved);
    Ok(arr)
}

pub fn wasm_module_custom_sections(
    rt: &mut Runtime,
    mod_val: JsValue,
    name_val: JsValue,
) -> JsResult<JsValue> {
    let sections = match mod_val.as_object_ref().map(|r| &rt.heap.get_object(r).kind) {
        Some(ObjectKind::WasmModule(m)) => m.custom_sections.clone(),
        _ => {
            rt.throw_type_error("WebAssembly.Module.customSections requires a WebAssembly.Module");
            return Err(JsThrow);
        }
    };
    let target = rt.to_string_rust(name_val)?;
    let arr = rt.alloc_array(Vec::new());
    let arr_ref = arr.as_object_ref().unwrap();
    let saved = rt.shadow.sp();
    if rt.shadow.push(arr).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    for (name, data) in sections {
        if name == target {
            rt.maybe_gc();
            let mut ab_obj = JsObject::new_ordinary(Some(rt.intrinsics.array_buffer_proto));
            let max_byte_length = data.len();
            ab_obj.kind = ObjectKind::ArrayBuffer(ArrayBufferData {
                data,
                max_byte_length,
                resizable: false,
                detached: false,
            });
            let ab_ref = rt.heap.alloc_object(ab_obj);
            if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(arr_ref).kind {
                elems.push(JsValue::from_object(ab_ref));
            }
        }
    }
    rt.shadow.pop_to(saved);
    Ok(arr)
}

// ---------------------------------------------------------------------------
// WebAssembly.Memory, Table, Global
// ---------------------------------------------------------------------------

pub fn wasm_memory_ctor(rt: &mut Runtime, is_construct: bool, desc: JsValue) -> JsResult<JsValue> {
    if !is_construct {
        rt.throw_type_error("WebAssembly.Memory must be invoked with 'new'");
        return Err(JsThrow);
    }
    if !desc.is_object() {
        rt.throw_type_error("WebAssembly.Memory descriptor must be an object");
        return Err(JsThrow);
    }
    let sym_init = rt.interner.intern("initial");
    let sym_max = rt.interner.intern("maximum");
    let init_v = rt.get_property_sym(desc, sym_init)?;
    let init_n = rt.to_number(init_v)?;
    if !init_n.is_finite() || init_n < 0.0 || init_n > 65536.0 {
        rt.throw_range_error("Invalid WebAssembly.Memory initial size");
        return Err(JsThrow);
    }
    let pages = init_n as u32;
    let max_v = rt.get_property_sym(desc, sym_max)?;
    let maximum = if max_v.is_undefined() {
        None
    } else {
        let m = rt.to_number(max_v)?;
        if !m.is_finite() || m < 0.0 || m > 65536.0 || (m as u32) < pages {
            rt.throw_range_error("Invalid WebAssembly.Memory maximum size");
            return Err(JsThrow);
        }
        Some(m as u32)
    };
    let byte_len = (pages as usize).saturating_mul(65536);
    if byte_len > 64 * 1024 * 1024 {
        rt.throw_range_error("WebAssembly.Memory exceeds maximum allocation limit");
        return Err(JsThrow);
    }
    let host_id = host_alloc_or_fallback(
        rt,
        host_wasm_mem_new(pages, maximum),
        "Failed to allocate WebAssembly.Memory",
    )?;
    let mut ab = JsObject::new_ordinary(Some(rt.intrinsics.array_buffer_proto));
    ab.kind = ObjectKind::ArrayBuffer(ArrayBufferData {
        data: vec![0u8; byte_len],
        max_byte_length: byte_len,
        resizable: false,
        detached: false,
    });
    let buf_ref = rt.heap.alloc_object(ab);
    let mut mem = JsObject::new_ordinary(Some(rt.intrinsics.wasm_memory_proto));
    mem.kind = ObjectKind::WasmMemory(WasmMemoryData {
        host_id,
        buffer: buf_ref,
        pages,
        maximum,
    });
    let mem_ref = rt.heap.alloc_object(mem);
    if let Some(hid) = host_id {
        rt.wasm_host_memories.insert(hid, mem_ref);
    }
    Ok(JsValue::from_object(mem_ref))
}

pub fn wasm_memory_get_buffer(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    if let Some(r) = this_arg.as_object_ref()
        && matches!(rt.heap.get_object(r).kind, ObjectKind::WasmMemory(_))
    {
        sync_single_memory_from_host(rt, r);
        if let ObjectKind::WasmMemory(m) = &rt.heap.get_object(r).kind {
            return Ok(JsValue::from_object(m.buffer));
        }
    }
    rt.throw_type_error("WebAssembly.Memory.prototype.buffer called on incompatible receiver");
    Err(JsThrow)
}

pub fn wasm_memory_grow(
    rt: &mut Runtime,
    this_arg: JsValue,
    delta_val: JsValue,
) -> JsResult<JsValue> {
    let Some(r) = this_arg.as_object_ref() else {
        rt.throw_type_error("WebAssembly.Memory.prototype.grow called on incompatible receiver");
        return Err(JsThrow);
    };
    if !matches!(rt.heap.get_object(r).kind, ObjectKind::WasmMemory(_)) {
        rt.throw_type_error("WebAssembly.Memory.prototype.grow called on incompatible receiver");
        return Err(JsThrow);
    }
    let delta_n = rt.to_number(delta_val)?;
    if !delta_n.is_finite() || delta_n < 0.0 || delta_n > 65536.0 {
        rt.throw_range_error("Invalid WebAssembly.Memory.grow delta");
        return Err(JsThrow);
    }
    let delta = delta_n as u32;
    // Re-read after `to_number` in case `valueOf` recursively grew this memory.
    let (host_id, old_pages, max_pages, old_buf) = match &rt.heap.get_object(r).kind {
        ObjectKind::WasmMemory(m) => (m.host_id, m.pages, m.maximum, m.buffer),
        _ => unreachable!(),
    };
    let old_pages = if let Some(hid) = host_id {
        sync_single_memory_to_host(rt, r);
        match host_wasm_mem_grow(hid, delta) {
            Ok(prev) => prev,
            Err(_) => {
                rt.throw_range_error("WebAssembly.Memory.grow exceeds maximum pages");
                return Err(JsThrow);
            }
        }
    } else {
        let new_pages = old_pages.saturating_add(delta);
        if max_pages.is_some_and(|m| new_pages > m) || new_pages > 1024 {
            rt.throw_range_error("WebAssembly.Memory.grow exceeds maximum pages");
            return Err(JsThrow);
        }
        old_pages
    };
    let new_pages = old_pages.saturating_add(delta);
    let mut data = match &mut rt.heap.get_object_mut(old_buf).kind {
        ObjectKind::ArrayBuffer(ab) => {
            ab.detached = true;
            std::mem::take(&mut ab.data)
        }
        _ => Vec::new(),
    };
    data.resize((new_pages as usize) * 65536, 0);
    if let Some(hid) = host_id
        && !data.is_empty()
    {
        let _ = host_wasm_mem_read(hid, 0, &mut data);
    }
    let mut new_ab = JsObject::new_ordinary(Some(rt.intrinsics.array_buffer_proto));
    let max_byte_length = data.len();
    new_ab.kind = ObjectKind::ArrayBuffer(ArrayBufferData {
        data,
        max_byte_length,
        resizable: false,
        detached: false,
    });
    let new_buf = rt.heap.alloc_object(new_ab);
    if let ObjectKind::WasmMemory(m) = &mut rt.heap.get_object_mut(r).kind {
        m.pages = new_pages;
        m.buffer = new_buf;
    }
    Ok(JsValue::from_number(f64::from(old_pages)))
}

fn to_wasm_table_u32(rt: &mut Runtime, val: JsValue, msg: &str) -> JsResult<u32> {
    let n = rt.to_number(val)?;
    if !n.is_finite() {
        rt.throw_range_error(msg);
        return Err(JsThrow);
    }
    let t = n.trunc();
    if t < 0.0 || t > f64::from(u32::MAX) {
        rt.throw_range_error(msg);
        return Err(JsThrow);
    }
    Ok(t as u32)
}

fn is_wasm_export_fn(rt: &Runtime, val: JsValue) -> bool {
    val.as_object_ref().is_some_and(|r| {
        matches!(
            rt.heap.get_object(r).kind,
            ObjectKind::Function(JsFunction::WasmExportFn { .. })
        )
    })
}

fn coerce_wasm_ref_val(
    rt: &mut Runtime,
    vt: WasmValType,
    val: Option<JsValue>,
) -> JsResult<JsValue> {
    match (vt, val) {
        // Per WebAssembly JS Interface spec: DefaultValue(externref) is `ref.null extern` (`undefined`).
        (WasmValType::ExternRef, None) => Ok(JsValue::UNDEFINED),
        (WasmValType::ExternRef, Some(v)) => Ok(v),
        (WasmValType::FuncRef, None) => Ok(JsValue::NULL),
        (WasmValType::FuncRef, Some(v)) if v.is_null() => Ok(JsValue::NULL),
        (WasmValType::FuncRef, Some(v)) if is_wasm_export_fn(rt, v) => Ok(v),
        (WasmValType::FuncRef, Some(_)) => {
            rt.throw_type_error("WebAssembly funcref value must be null or an exported function");
            Err(JsThrow)
        }
        _ => unreachable!(),
    }
}

pub fn wasm_table_ctor(
    rt: &mut Runtime,
    is_construct: bool,
    desc: JsValue,
    init_elem: Option<JsValue>,
) -> JsResult<JsValue> {
    if !is_construct {
        rt.throw_type_error("WebAssembly.Table must be invoked with 'new'");
        return Err(JsThrow);
    }
    if !desc.is_object() {
        rt.throw_type_error("WebAssembly.Table descriptor must be an object");
        return Err(JsThrow);
    }
    let sym_elem = rt.interner.intern("element");
    let elem_v = rt.get_property_sym(desc, sym_elem)?;
    let elem_str = rt.to_string_rust(elem_v)?;
    let element = match elem_str.as_str() {
        "anyfunc" | "funcref" => WasmValType::FuncRef,
        "externref" => WasmValType::ExternRef,
        _ => {
            rt.throw_type_error(&format!(
                "Invalid WebAssembly.Table element type '{elem_str}'"
            ));
            return Err(JsThrow);
        }
    };
    let sym_init = rt.interner.intern("initial");
    let sym_max = rt.interner.intern("maximum");
    let init_v = rt.get_property_sym(desc, sym_init)?;
    let init = to_wasm_table_u32(rt, init_v, "Invalid WebAssembly.Table initial size")?;
    let max_v = rt.get_property_sym(desc, sym_max)?;
    let maximum = if max_v.is_undefined() {
        None
    } else {
        let m = to_wasm_table_u32(rt, max_v, "Invalid WebAssembly.Table maximum size")?;
        if m < init {
            rt.throw_range_error("WebAssembly.Table maximum < initial");
            return Err(JsThrow);
        }
        Some(m)
    };
    if init > MAX_WASM_TABLE_ELEMENTS {
        rt.throw_range_error("WebAssembly.Table initial size exceeds maximum limit");
        return Err(JsThrow);
    }
    let fill = coerce_wasm_ref_val(rt, element, init_elem)?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(fill).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let saved_pins = rt.wasm_externref_pins.len();
    let host_init = match marshal_js_val_for_wasm(rt, element, fill) {
        Ok(v) => v,
        Err(e) => {
            rt.wasm_externref_pins.truncate(saved_pins);
            rt.shadow.pop_to(saved);
            return Err(e);
        }
    };
    let elem_tag = val_type_to_wire_tag(element).unwrap_or(5);
    let host_id_res = host_wasm_table_new(elem_tag, init, maximum, host_init);
    rt.wasm_externref_pins.truncate(saved_pins);
    let host_id =
        match host_alloc_or_fallback(rt, host_id_res, "Failed to allocate WebAssembly.Table") {
            Ok(id) => id,
            Err(e) => {
                rt.shadow.pop_to(saved);
                return Err(e);
            }
        };
    let mut tbl = JsObject::new_ordinary(Some(rt.intrinsics.wasm_table_proto));
    tbl.kind = ObjectKind::WasmTable(WasmTableData {
        host_id,
        element,
        elements: if host_id.is_some() {
            Vec::new()
        } else {
            vec![fill; init as usize]
        },
        maximum,
    });
    let tbl_ref = rt.heap.alloc_object(tbl);
    rt.shadow.pop_to(saved);
    if let Some(hid) = host_id {
        rt.wasm_host_tables.insert(hid, tbl_ref);
    }
    Ok(JsValue::from_object(tbl_ref))
}

pub fn wasm_table_get_length(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    if let Some(r) = this_arg.as_object_ref()
        && let ObjectKind::WasmTable(t) = &rt.heap.get_object(r).kind
    {
        if let Some(hid) = t.host_id
            && let Ok(n) = host_wasm_table_size(hid)
        {
            return Ok(JsValue::from_number(f64::from(n)));
        }
        return Ok(JsValue::from_number(t.elements.len() as f64));
    }
    rt.throw_type_error("WebAssembly.Table.prototype.length called on incompatible receiver");
    Err(JsThrow)
}

pub fn wasm_table_get(rt: &mut Runtime, this_arg: JsValue, idx_val: JsValue) -> JsResult<JsValue> {
    let idx = to_wasm_table_u32(rt, idx_val, "WebAssembly.Table.get index out of bounds")?;
    if let Some(r) = this_arg.as_object_ref()
        && let ObjectKind::WasmTable(t) = &rt.heap.get_object(r).kind
    {
        if let Some(hid) = t.host_id {
            return match host_wasm_table_get(hid, idx) {
                Ok(hv) => Ok(unmarshal_wasm_val(rt, hv)),
                Err(_) => {
                    rt.throw_range_error("WebAssembly.Table.get index out of bounds");
                    Err(JsThrow)
                }
            };
        }
        return match t.elements.get(idx as usize) {
            Some(&v) => Ok(v),
            None => {
                rt.throw_range_error("WebAssembly.Table.get index out of bounds");
                Err(JsThrow)
            }
        };
    }
    rt.throw_type_error("WebAssembly.Table.prototype.get called on incompatible receiver");
    Err(JsThrow)
}

pub fn wasm_table_set(
    rt: &mut Runtime,
    this_arg: JsValue,
    idx_val: JsValue,
    val: Option<JsValue>,
) -> JsResult<JsValue> {
    let Some(r) = this_arg.as_object_ref() else {
        rt.throw_type_error("WebAssembly.Table.prototype.set called on incompatible receiver");
        return Err(JsThrow);
    };
    let (host_id, elem_ty) = match &rt.heap.get_object(r).kind {
        ObjectKind::WasmTable(t) => (t.host_id, t.element),
        _ => {
            rt.throw_type_error("WebAssembly.Table.prototype.set called on incompatible receiver");
            return Err(JsThrow);
        }
    };
    let idx = to_wasm_table_u32(rt, idx_val, "WebAssembly.Table.set index out of bounds")?;
    let coerced = coerce_wasm_ref_val(rt, elem_ty, val)?;
    if let Some(hid) = host_id {
        let saved_pins = rt.wasm_externref_pins.len();
        let hv = match marshal_js_val_for_wasm(rt, elem_ty, coerced) {
            Ok(v) => v,
            Err(e) => {
                rt.wasm_externref_pins.truncate(saved_pins);
                return Err(e);
            }
        };
        let set_res = host_wasm_table_set(hid, idx, hv);
        rt.wasm_externref_pins.truncate(saved_pins);
        if set_res.is_err() {
            rt.throw_range_error("WebAssembly.Table.set index out of bounds");
            return Err(JsThrow);
        }
        return Ok(JsValue::UNDEFINED);
    }
    if let ObjectKind::WasmTable(t) = &mut rt.heap.get_object_mut(r).kind {
        if (idx as usize) >= t.elements.len() {
            rt.throw_range_error("WebAssembly.Table.set index out of bounds");
            return Err(JsThrow);
        }
        t.elements[idx as usize] = coerced;
        return Ok(JsValue::UNDEFINED);
    }
    unreachable!()
}

pub fn wasm_table_grow(
    rt: &mut Runtime,
    this_arg: JsValue,
    delta_val: JsValue,
    init_val: Option<JsValue>,
) -> JsResult<JsValue> {
    let Some(r) = this_arg.as_object_ref() else {
        rt.throw_type_error("WebAssembly.Table.prototype.grow called on incompatible receiver");
        return Err(JsThrow);
    };
    let (host_id, elem_ty) = match &rt.heap.get_object(r).kind {
        ObjectKind::WasmTable(t) => (t.host_id, t.element),
        _ => {
            rt.throw_type_error("WebAssembly.Table.prototype.grow called on incompatible receiver");
            return Err(JsThrow);
        }
    };
    let delta = to_wasm_table_u32(rt, delta_val, "Invalid WebAssembly.Table.grow delta")?;
    let fill = coerce_wasm_ref_val(rt, elem_ty, init_val)?;
    if let Some(hid) = host_id {
        let saved_pins = rt.wasm_externref_pins.len();
        let hv = match marshal_js_val_for_wasm(rt, elem_ty, fill) {
            Ok(v) => v,
            Err(e) => {
                rt.wasm_externref_pins.truncate(saved_pins);
                return Err(e);
            }
        };
        let grow_res = host_wasm_table_grow(hid, delta, hv);
        rt.wasm_externref_pins.truncate(saved_pins);
        return match grow_res {
            Ok(old_len) => Ok(JsValue::from_number(f64::from(old_len))),
            Err(_) => {
                rt.throw_range_error("WebAssembly.Table.grow exceeds maximum");
                Err(JsThrow)
            }
        };
    }
    if let ObjectKind::WasmTable(t) = &mut rt.heap.get_object_mut(r).kind {
        let old_len = t.elements.len();
        let new_len = old_len.saturating_add(delta as usize);
        if t.maximum.is_some_and(|m| new_len > m as usize)
            || new_len > MAX_WASM_TABLE_ELEMENTS as usize
        {
            rt.throw_range_error("WebAssembly.Table.grow exceeds maximum");
            return Err(JsThrow);
        }
        t.elements.resize(new_len, fill);
        return Ok(JsValue::from_number(old_len as f64));
    }
    unreachable!()
}

fn coerce_wasm_global_val(
    rt: &mut Runtime,
    vt: WasmValType,
    val: Option<JsValue>,
) -> JsResult<JsValue> {
    match vt {
        WasmValType::I32 => {
            let n = match val {
                None => 0,
                Some(v) => to_int32(rt.to_number(v)?),
            };
            Ok(JsValue::from_number(f64::from(n)))
        }
        WasmValType::I64 => match val {
            None => Ok(rt.alloc_bigint(crate::bigint::JsBigInt::zero())),
            Some(v) => {
                let bi = rt.to_bigint(v)?;
                let v = match bi.as_int_n(64) {
                    Ok(v) => v,
                    Err(msg) => {
                        rt.throw_range_error(msg);
                        return Err(JsThrow);
                    }
                };
                Ok(rt.alloc_bigint(v))
            }
        },
        WasmValType::F32 => {
            let n = match val {
                None => 0.0,
                Some(v) => rt.to_number(v)? as f32 as f64,
            };
            Ok(JsValue::from_number(n))
        }
        WasmValType::F64 => {
            let n = match val {
                None => 0.0,
                Some(v) => rt.to_number(v)?,
            };
            Ok(JsValue::from_number(n))
        }
        WasmValType::ExternRef | WasmValType::FuncRef => coerce_wasm_ref_val(rt, vt, val),
        WasmValType::Unsupported(code) => {
            rt.throw_type_error(&format!("Unsupported WebAssembly value type 0x{code:02x}"));
            Err(JsThrow)
        }
    }
}

pub fn wasm_global_ctor(
    rt: &mut Runtime,
    is_construct: bool,
    desc: JsValue,
    init_val: Option<JsValue>,
) -> JsResult<JsValue> {
    if !is_construct {
        rt.throw_type_error("WebAssembly.Global must be invoked with 'new'");
        return Err(JsThrow);
    }
    if !desc.is_object() {
        rt.throw_type_error("WebAssembly.Global descriptor must be an object");
        return Err(JsThrow);
    }
    let ty_v = rt.get_property_sym(desc, SYM_VALUE)?;
    let ty_str = rt.to_string_rust(ty_v)?;
    let val_type = match ty_str.as_str() {
        "i32" => WasmValType::I32,
        "i64" => WasmValType::I64,
        "f32" => WasmValType::F32,
        "f64" => WasmValType::F64,
        "externref" => WasmValType::ExternRef,
        "anyfunc" | "funcref" => WasmValType::FuncRef,
        _ => {
            rt.throw_type_error(&format!("Invalid WebAssembly.Global value type '{ty_str}'"));
            return Err(JsThrow);
        }
    };
    let sym_mut = rt.interner.intern("mutable");
    let mut_v = rt.get_property_sym(desc, sym_mut)?;
    let mutable = rt.to_boolean(mut_v);
    let coerced = coerce_wasm_global_val(rt, val_type, init_val.filter(|v| !v.is_undefined()))?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(coerced).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let saved_pins = rt.wasm_externref_pins.len();
    let host_init = match marshal_js_val_for_wasm(rt, val_type, coerced) {
        Ok(v) => v,
        Err(e) => {
            rt.wasm_externref_pins.truncate(saved_pins);
            rt.shadow.pop_to(saved);
            return Err(e);
        }
    };
    let val_tag = val_type_to_wire_tag(val_type).unwrap_or(0);
    let host_id_res = host_wasm_global_new(val_tag, mutable, host_init);
    rt.wasm_externref_pins.truncate(saved_pins);
    let host_id =
        match host_alloc_or_fallback(rt, host_id_res, "Failed to allocate WebAssembly.Global") {
            Ok(id) => id,
            Err(e) => {
                rt.shadow.pop_to(saved);
                return Err(e);
            }
        };
    let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.wasm_global_proto));
    obj.kind = ObjectKind::WasmGlobal(WasmGlobalData {
        host_id,
        val_type,
        mutable,
        value: coerced,
    });
    let g_ref = rt.heap.alloc_object(obj);
    rt.shadow.pop_to(saved);
    if let Some(hid) = host_id {
        rt.wasm_host_globals.insert(hid, g_ref);
    }
    Ok(JsValue::from_object(g_ref))
}

pub fn wasm_global_get_value(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    if let Some(r) = this_arg.as_object_ref()
        && let ObjectKind::WasmGlobal(g) = &rt.heap.get_object(r).kind
    {
        if let Some(hid) = g.host_id
            && let Ok(hv) = host_wasm_global_get(hid)
        {
            return Ok(unmarshal_wasm_val(rt, hv));
        }
        return Ok(g.value);
    }
    rt.throw_type_error("WebAssembly.Global.prototype.value called on incompatible receiver");
    Err(JsThrow)
}

pub fn wasm_global_set_value(
    rt: &mut Runtime,
    this_arg: JsValue,
    val: JsValue,
) -> JsResult<JsValue> {
    let Some(r) = this_arg.as_object_ref() else {
        rt.throw_type_error("WebAssembly.Global.prototype.value called on incompatible receiver");
        return Err(JsThrow);
    };
    let (host_id, vt, mutable) = match &rt.heap.get_object(r).kind {
        ObjectKind::WasmGlobal(g) => (g.host_id, g.val_type, g.mutable),
        _ => {
            rt.throw_type_error(
                "WebAssembly.Global.prototype.value called on incompatible receiver",
            );
            return Err(JsThrow);
        }
    };
    if !mutable {
        rt.throw_type_error("Cannot modify immutable WebAssembly.Global");
        return Err(JsThrow);
    }
    let coerced = coerce_wasm_global_val(rt, vt, Some(val))?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(coerced).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    if let Some(hid) = host_id {
        let saved_pins = rt.wasm_externref_pins.len();
        let hv = match marshal_js_val_for_wasm(rt, vt, coerced) {
            Ok(v) => v,
            Err(e) => {
                rt.wasm_externref_pins.truncate(saved_pins);
                rt.shadow.pop_to(saved);
                return Err(e);
            }
        };
        let set_res = host_wasm_global_set(hid, hv);
        rt.wasm_externref_pins.truncate(saved_pins);
        if set_res.is_err() {
            rt.shadow.pop_to(saved);
            rt.throw_type_error("Failed to update WebAssembly.Global value");
            return Err(JsThrow);
        }
    }
    if let ObjectKind::WasmGlobal(g) = &mut rt.heap.get_object_mut(r).kind {
        g.value = coerced;
    }
    rt.shadow.pop_to(saved);
    Ok(JsValue::UNDEFINED)
}

// ---------------------------------------------------------------------------
// Native WASM exported function dispatch via `OP_MODULE_CALL`
// ---------------------------------------------------------------------------

fn synthesize_funcref_wrapper(rt: &mut Runtime, slot: u32) -> JsValue {
    if let Some(&existing) = rt.wasm_funcref_wrappers.get(&slot) {
        return JsValue::from_object(existing);
    }
    let Ok((param_tags, result_tags)) = host_wasm_func_sig(slot) else {
        return JsValue::NULL;
    };
    let sig = WasmFuncSig {
        params: param_tags.into_iter().map(wire_tag_to_val_type).collect(),
        results: result_tags.into_iter().map(wire_tag_to_val_type).collect(),
    };
    let arity = sig.params.len() as f64;
    let name_val = rt.alloc_string(slot.to_string());
    let fn_ref = rt.heap.alloc_object(JsObject::new_function(
        Some(rt.intrinsics.function_proto),
        JsFunction::WasmExportFn {
            mod_ref: None,
            table_slot: slot,
            sig: Box::new(sig),
        },
    ));
    rt.wasm_funcref_wrappers.insert(slot, fn_ref);
    rt.define_own_data_property(
        fn_ref,
        SYM_LENGTH,
        JsValue::from_number(arity),
        PropertyAttrs::new(false, false, true),
    );
    rt.define_own_data_property(
        fn_ref,
        SYM_NAME,
        name_val,
        PropertyAttrs::new(false, false, true),
    );
    JsValue::from_object(fn_ref)
}

fn unmarshal_wasm_val(rt: &mut Runtime, val: HostModuleVal) -> JsValue {
    match val {
        HostModuleVal::I32(v) => JsValue::from_number(f64::from(v)),
        HostModuleVal::I64(v) => rt.alloc_bigint(crate::bigint::JsBigInt::from_i64(v)),
        HostModuleVal::F32(v) => JsValue::from_number(f64::from(v)),
        HostModuleVal::F64(v) => JsValue::from_number(v),
        HostModuleVal::ExternRef(None) => JsValue::NULL,
        HostModuleVal::ExternRef(Some(handle)) => {
            rt.lookup_wasm_externref(handle).unwrap_or(JsValue::NULL)
        }
        HostModuleVal::FuncRef(None) => JsValue::NULL,
        HostModuleVal::FuncRef(Some(slot)) => synthesize_funcref_wrapper(rt, slot),
    }
}

/// Calls a dynamically instantiated WebAssembly exported function via
/// `OP_MODULE_CALL`, marshaling JS arguments & return values (including
/// `externref`, `funcref`, multi-value returns, shared memories, re-entrant
/// JS-function imports, and catchable traps) per the WebAssembly JS Interface.
pub fn call_wasm_export_fn(
    rt: &mut Runtime,
    table_slot: u32,
    sig: &WasmFuncSig,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if sig
        .params
        .iter()
        .chain(sig.results.iter())
        .any(|t| matches!(t, WasmValType::Unsupported(_)))
    {
        rt.throw_type_error("WebAssembly exported function uses unsupported value type");
        return Err(JsThrow);
    }
    let saved_pins = rt.wasm_externref_pins.len();
    let mut wasm_args = Vec::with_capacity(sig.params.len());
    for (i, &pt) in sig.params.iter().enumerate() {
        let a = args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
        match marshal_js_val_for_wasm(rt, pt, a) {
            Ok(hv) => wasm_args.push(hv),
            Err(e) => {
                rt.wasm_externref_pins.truncate(saved_pins);
                return Err(e);
            }
        }
    }

    sync_all_wasm_memories_to_host(rt);
    let prev_threw = std::mem::replace(&mut rt.wasm_import_threw, false);
    let call_res = {
        let _guard = ActiveWasmRtGuard::enter(rt);
        host_module_call(table_slot, &wasm_args, sig.results.len())
    };
    let import_threw = std::mem::replace(&mut rt.wasm_import_threw, prev_threw);
    rt.wasm_externref_pins.truncate(saved_pins);
    sync_all_wasm_memories_from_host(rt);

    let results = match call_res {
        Ok(r) => r,
        Err(HostModuleCallError::Trap(code)) => {
            if import_threw {
                return Err(JsThrow);
            }
            return Err(throw_wasm_error(
                rt,
                rt.intrinsics.wasm_runtime_error_proto,
                "RuntimeError",
                &format!("WebAssembly execution trapped (code {code})"),
            ));
        }
        Err(HostModuleCallError::Ring(status)) => {
            return Err(throw_wasm_error(
                rt,
                rt.intrinsics.wasm_runtime_error_proto,
                "RuntimeError",
                &format!("WebAssembly invocation failed (status {status})"),
            ));
        }
    };

    match results.len() {
        0 => Ok(JsValue::UNDEFINED),
        1 => Ok(unmarshal_wasm_val(rt, results[0])),
        n => {
            let arr = rt.alloc_array(Vec::with_capacity(n));
            let arr_ref = arr.as_object_ref().unwrap();
            let saved = rt.shadow.sp();
            if rt.shadow.push(arr).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            for v in results {
                let js_v = unmarshal_wasm_val(rt, v);
                if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(arr_ref).kind {
                    elems.push(js_v);
                }
            }
            rt.shadow.pop_to(saved);
            Ok(arr)
        }
    }
}
