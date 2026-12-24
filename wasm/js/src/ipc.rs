//! Guest IPC session loop (`eval_ipc`) and guest-linear-memory WASM import
//! trampolines (`__sho_wasm_*`) used when `shomado-js` runs as a `wasm32` module.

use crate::abi::{runtime_direct_eval_hook, runtime_eval_hook};
use crate::compiler::eval_script_source;
use crate::host::{host_ipc_recv, host_ipc_send};
use crate::runtime::Runtime;
use crate::value::{JsThrow, JsValue};

fn send_reply(out_handle: i32, tag: u8, body: &str) {
    let mut frame = Vec::with_capacity(2 + body.len());
    frame.extend_from_slice(&sho_abi::session::frame_header(tag));
    frame.extend_from_slice(body.as_bytes());
    let _ = host_ipc_send(out_handle, &frame);
}

fn send_reply_exit(out_handle: i32, code: i32, body: &str) {
    let mut frame = Vec::with_capacity(6 + body.len());
    frame.extend_from_slice(&sho_abi::session::exit_reply_header(code));
    frame.extend_from_slice(body.as_bytes());
    let _ = host_ipc_send(out_handle, &frame);
}

fn send_exception_or_exit(rt: &mut Runtime, out_handle: i32, drain_loop_on_error: bool) {
    if rt.is_exiting() {
        let code = rt.host_exit_code().unwrap_or(0);
        rt.pending_exception = JsValue::UNDEFINED;
        send_reply_exit(out_handle, code, "undefined");
        return;
    }
    let exc = rt.pending_exception;
    rt.pending_exception = JsValue::UNDEFINED;
    let saved_sp = rt.shadow.sp();
    let pushed = rt.try_root_push(exc).is_some();
    if drain_loop_on_error {
        let _ = rt.run_event_loop();
        rt.pending_exception = JsValue::UNDEFINED;
    }
    let msg = format!("Error: {}", rt.format_display(exc));
    if pushed {
        rt.shadow.pop_to(saved_sp);
    }
    send_reply(out_handle, sho_abi::session::REPLY_ERROR, &msg);
}

/// Framed IPC evaluation loop speaking [`sho_abi::session`]: receives UTF-8
/// scripts or framed control requests on `in_handle`, and sends structured
/// `Value` / `Error` / `Exit` replies on `out_handle`.
#[unsafe(no_mangle)]
pub extern "C" fn eval_ipc(in_handle: i32, out_handle: i32) -> i32 {
    use sho_abi::session::{REPLY_ERROR, REPLY_VALUE, SessionReq, decode_req};

    let mut rt = Box::new(Runtime::new());
    rt.eval_compiler = Some(runtime_eval_hook);
    rt.direct_eval_compiler = Some(runtime_direct_eval_hook);
    let mut buf = vec![0u8; 4096];

    loop {
        let n = host_ipc_recv(in_handle, &mut buf);
        if n < 0 {
            // Peer closed input channel cleanly -> shutdown domain.
            return 0;
        }
        let req = match decode_req(&buf[..n as usize]) {
            Ok(req) => req,
            Err(msg) => {
                send_reply(out_handle, REPLY_ERROR, &format!("Error: {msg}"));
                continue;
            }
        };

        match req {
            SessionReq::LazyForce | SessionReq::LazyDisable => {
                rt.lazy_parse_config = if matches!(req, SessionReq::LazyForce) {
                    crate::parser::LazyParseConfig::FORCE_ALL
                } else {
                    crate::parser::LazyParseConfig::DISABLED
                };
                send_reply(out_handle, REPLY_VALUE, "ok");
            }
            SessionReq::Reset { test262 } => {
                *rt = Runtime::new();
                rt.eval_compiler = Some(runtime_eval_hook);
                rt.direct_eval_compiler = Some(runtime_direct_eval_hook);
                if test262 {
                    crate::builtins::install_test262_host(&mut rt);
                }
                send_reply(out_handle, REPLY_VALUE, "ok");
            }
            SessionReq::Test262Host => {
                crate::builtins::install_test262_host(&mut rt);
                send_reply(out_handle, REPLY_VALUE, "ok");
            }
            SessionReq::NodeHost(payload) => match crate::node::boot_node_host(&mut rt, payload) {
                Ok(()) => send_reply(out_handle, REPLY_VALUE, "ok"),
                Err(JsThrow) if rt.is_exiting() => {
                    send_reply_exit(out_handle, rt.host_exit_code().unwrap_or(0), "")
                }
                Err(JsThrow) => send_exception_or_exit(&mut rt, out_handle, false),
            },
            SessionReq::BrowserHost(p) => {
                #[cfg(feature = "browser")]
                match crate::browser::boot_browser_host(&mut rt, p) {
                    Ok(()) => send_reply(out_handle, REPLY_VALUE, "ok"),
                    Err(JsThrow) => send_exception_or_exit(&mut rt, out_handle, false),
                }
                #[cfg(not(feature = "browser"))]
                {
                    let _ = p;
                    send_reply(out_handle, REPLY_ERROR, "Error: browser feature disabled");
                }
            }
            SessionReq::SetBase(raw) => {
                rt.script_base_spec = (!raw.trim().is_empty()).then(|| raw.trim().to_owned());
                send_reply(out_handle, REPLY_VALUE, "ok");
            }
            SessionReq::CheckSyntax {
                is_module,
                path,
                source,
            } => match crate::node::check_syntax_request(&mut rt, is_module, path, source) {
                Ok(()) => send_reply(out_handle, REPLY_VALUE, "ok"),
                Err(msg) => send_reply(out_handle, REPLY_ERROR, &msg),
            },
            SessionReq::RegisterModule { spec, source } => {
                let clean = rt.preprocess_source(source);
                rt.module_sources.insert(spec.to_owned(), clean.to_owned());
                send_reply(out_handle, REPLY_VALUE, "ok");
            }
            SessionReq::RunModule(entry_spec) => {
                match crate::modules::evaluate_module_entry(&mut rt, entry_spec.trim())
                    .and_then(|_| rt.run_event_loop())
                {
                    Ok(()) => match rt.host_exit_code() {
                        Some(code) => send_reply_exit(out_handle, code, "undefined"),
                        None => send_reply(out_handle, REPLY_VALUE, "undefined"),
                    },
                    Err(JsThrow) => send_exception_or_exit(&mut rt, out_handle, true),
                }
            }
            SessionReq::EvalScript(script) => {
                let exec_src = rt.preprocess_source(script);
                let eval_res = if let Some(run_entry) = rt.host_hooks.on_run_script_entry {
                    match run_entry(&mut rt, exec_src) {
                        Ok(Some(v)) => Ok(v),
                        Ok(None) => eval_script_source(&mut rt, exec_src, false),
                        Err(JsThrow) => Err(JsThrow),
                    }
                } else {
                    eval_script_source(&mut rt, exec_src, false)
                };
                match eval_res {
                    Ok(val) => {
                        let saved_sp = rt.shadow.sp();
                        let pushed = rt.try_root_push(val).is_some();
                        match rt.run_event_loop() {
                            Ok(()) => {
                                let formatted = rt.format_display(val);
                                if let Some(code) = rt.host_exit_code() {
                                    send_reply_exit(out_handle, code, &formatted);
                                } else {
                                    send_reply(out_handle, REPLY_VALUE, &formatted);
                                }
                            }
                            Err(JsThrow) => send_exception_or_exit(&mut rt, out_handle, false),
                        }
                        if pushed {
                            rt.shadow.pop_to(saved_sp);
                        }
                    }
                    Err(JsThrow) => send_exception_or_exit(&mut rt, out_handle, true),
                }
            }
        }
    }
}

/// Allocates a temporary byte buffer inside `wasm/js` linear memory for
/// re-entrant host -> JS `WebAssembly.Instance` import trampolines.
#[unsafe(no_mangle)]
pub extern "C" fn __sho_wasm_alloc(len: u32) -> u32 {
    let cap = (len as usize).max(1);
    let mut buf = Vec::<u8>::with_capacity(cap);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr as usize as u32
}

/// Frees a buffer previously returned by [`__sho_wasm_alloc`].
#[unsafe(no_mangle)]
pub extern "C" fn __sho_wasm_free(ptr: u32, len: u32) {
    if ptr == 0 {
        return;
    }
    let cap = (len as usize).max(1);
    // SAFETY: `ptr` and `cap` came directly from `__sho_wasm_alloc(len)`.
    unsafe {
        let _ = Vec::<u8>::from_raw_parts(ptr as usize as *mut u8, 0, cap);
    }
}

/// Re-entrant trampoline invoked by `shoken` when user WebAssembly calls an
/// imported JavaScript function from `WebAssembly.Instance(..., importObject)`.
#[unsafe(no_mangle)]
pub extern "C" fn __sho_wasm_js_import(cb_id: u32, buf_ptr: u32, buf_len: u32) -> i32 {
    if buf_ptr == 0 || buf_len < 8 {
        return -1;
    }
    // SAFETY: `shoken` invoked this JS import trampoline with `buf_ptr` and
    // `buf_len` pointing to an initialized buffer in guest linear memory.
    let wire_in: Vec<u8> = unsafe {
        std::slice::from_raw_parts(buf_ptr as usize as *const u8, buf_len as usize).to_vec()
    };
    let argc = u32::from_le_bytes(wire_in[0..4].try_into().unwrap()) as usize;
    let retc = u32::from_le_bytes(wire_in[4..8].try_into().unwrap()) as usize;
    if 8 + argc.max(retc) * 16 > wire_in.len() {
        return -1;
    }
    let mut raw_args = Vec::with_capacity(argc);
    for i in 0..argc {
        let Some(hv) = crate::host::decode_host_module_val(&wire_in[8 + i * 16..8 + (i + 1) * 16])
        else {
            return -1;
        };
        raw_args.push(hv);
    }
    let Some(host_rets) = crate::wasm_api::invoke_js_import_native(cb_id, &raw_args) else {
        return -1;
    };
    // SAFETY: `buf_ptr..buf_ptr+buf_len` is our allocated scratch buffer.
    let wire_out =
        unsafe { std::slice::from_raw_parts_mut(buf_ptr as usize as *mut u8, buf_len as usize) };
    for (i, hv) in host_rets.into_iter().enumerate() {
        wire_out[8 + i * 16..8 + (i + 1) * 16]
            .copy_from_slice(&crate::host::encode_host_module_val(hv));
    }
    0
}
