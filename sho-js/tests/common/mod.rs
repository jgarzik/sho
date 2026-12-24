//! Shared native in-process test harness for `sho-js` integration tests.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use sho_abi::session::{SessionReq, decode_req};
use sho_js::abi::{runtime_direct_eval_hook, runtime_eval_hook};
use sho_js::compiler::eval_script_source;
use sho_js::runtime::Runtime;
use sho_js::value::{JsThrow, JsValue};

/// Returns the workspace repository root directory.
pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("sho-js sits under workspace root")
        .to_path_buf()
}

/// Creates a fresh native `sho-js` [`Runtime`] with `eval` and direct-`eval`
/// compiler hooks installed.
pub fn new_native_runtime() -> Box<Runtime> {
    let mut rt = Box::new(Runtime::new());
    rt.eval_compiler = Some(runtime_eval_hook);
    rt.direct_eval_compiler = Some(runtime_direct_eval_hook);
    rt
}

fn format_exception(rt: &mut Runtime, drain_loop: bool) -> String {
    let exc = rt.pending_exception;
    rt.pending_exception = JsValue::UNDEFINED;
    let saved_sp = rt.shadow.sp();
    let pushed = rt.try_root_push(exc).is_some();
    if drain_loop {
        let _ = rt.run_event_loop();
        rt.pending_exception = JsValue::UNDEFINED;
    }
    let msg = format!("Error: {}", rt.format_display(exc));
    if pushed {
        rt.shadow.pop_to(saved_sp);
    }
    msg
}

/// Evaluates one raw framed or plain UTF-8 script request on `rt` and returns
/// the decoded display string (`"Error: ..."` on uncaught exception).
pub fn eval_frame_on_runtime(rt: &mut Runtime, frame: &[u8]) -> String {
    let req = match decode_req(frame) {
        Ok(r) => r,
        Err(msg) => return format!("Error: {msg}"),
    };
    match req {
        SessionReq::LazyForce => {
            rt.lazy_parse_config = sho_js::parser::LazyParseConfig::FORCE_ALL;
            "ok".to_owned()
        }
        SessionReq::LazyDisable => {
            rt.lazy_parse_config = sho_js::parser::LazyParseConfig::DISABLED;
            "ok".to_owned()
        }
        SessionReq::Reset { test262 } => {
            *rt = Runtime::new();
            rt.eval_compiler = Some(runtime_eval_hook);
            rt.direct_eval_compiler = Some(runtime_direct_eval_hook);
            if test262 {
                sho_js::builtins::install_test262_host(rt);
            }
            "ok".to_owned()
        }
        SessionReq::Test262Host => {
            sho_js::builtins::install_test262_host(rt);
            "ok".to_owned()
        }
        SessionReq::NodeHost(payload) => match sho_js::node::boot_node_host(rt, payload) {
            Ok(()) => "ok".to_owned(),
            Err(JsThrow) => format_exception(rt, false),
        },
        SessionReq::BrowserHost(payload) => {
            #[cfg(feature = "browser")]
            match sho_js::browser::boot_browser_host(rt, payload) {
                Ok(()) => "ok".to_owned(),
                Err(JsThrow) => format_exception(rt, false),
            }
            #[cfg(not(feature = "browser"))]
            {
                let _ = payload;
                "Error: browser feature disabled".to_owned()
            }
        }
        SessionReq::SetBase(raw) => {
            rt.script_base_spec = (!raw.trim().is_empty()).then(|| raw.trim().to_owned());
            "ok".to_owned()
        }
        SessionReq::CheckSyntax {
            is_module,
            path,
            source,
        } => match sho_js::node::check_syntax_request(rt, is_module, path, source) {
            Ok(()) => "ok".to_owned(),
            Err(msg) => msg,
        },
        SessionReq::RegisterModule { spec, source } => {
            let clean = rt.preprocess_source(source).to_owned();
            rt.module_sources.insert(spec.to_owned(), clean);
            "ok".to_owned()
        }
        SessionReq::RunModule(entry_spec) => {
            match sho_js::modules::evaluate_module_entry(rt, entry_spec.trim())
                .and_then(|_| rt.run_event_loop())
            {
                Ok(()) => "undefined".to_owned(),
                Err(JsThrow) => format_exception(rt, true),
            }
        }
        SessionReq::EvalScript(script) => {
            let exec_src = rt.preprocess_source(script);
            match eval_script_source(rt, exec_src, false) {
                Ok(val) => {
                    let saved_sp = rt.shadow.sp();
                    let pushed = rt.try_root_push(val).is_some();
                    let out = match rt.run_event_loop() {
                        Ok(()) => rt.format_display(val),
                        Err(JsThrow) => format_exception(rt, false),
                    };
                    if pushed {
                        rt.shadow.pop_to(saved_sp);
                    }
                    out
                }
                Err(JsThrow) => format_exception(rt, true),
            }
        }
    }
}

/// Encodes a framed `REQ_REGISTER_MODULE` request.
pub fn encode_register_module(spec: &str, source: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(6 + spec.len() + source.len());
    out.extend_from_slice(&sho_abi::session::frame_header(
        sho_abi::session::REQ_REGISTER_MODULE,
    ));
    out.extend_from_slice(&(spec.len() as u32).to_le_bytes());
    out.extend_from_slice(spec.as_bytes());
    out.extend_from_slice(source.as_bytes());
    out
}

/// Encodes a framed `REQ_RUN_MODULE` request.
pub fn encode_run_module(spec: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + spec.len());
    out.extend_from_slice(&sho_abi::session::frame_header(
        sho_abi::session::REQ_RUN_MODULE,
    ));
    out.extend_from_slice(spec.as_bytes());
    out
}

/// Encodes a framed `REQ_SET_BASE` request.
pub fn encode_set_base(spec: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + spec.len());
    out.extend_from_slice(&sho_abi::session::frame_header(
        sho_abi::session::REQ_SET_BASE,
    ));
    out.extend_from_slice(spec.as_bytes());
    out
}

/// Encodes a framed `REQ_BROWSER_HOST` boot configuration.
#[cfg(feature = "browser")]
pub fn encode_browser_host(pairs: &[(&str, &str)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&sho_abi::session::frame_header(
        sho_abi::session::REQ_BROWSER_HOST,
    ));
    for &(k, v) in pairs {
        out.extend_from_slice(&(k.len() as u32).to_le_bytes());
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        out.extend_from_slice(v.as_bytes());
    }
    out
}

fn enter_test_ring() -> sho_js::host::HostIoGuard {
    let ring = shoken::NativeRing::new(shoken::CapTable::new(), None).expect("init NativeRing");
    sho_js::host::enter_host_io(Box::new(ring))
}

/// Evaluates raw framed or script messages in a fresh native `sho-js` runtime.
pub fn eval_js_frames(frames: &[Vec<u8>]) -> Vec<String> {
    let _io = enter_test_ring();
    let mut rt = new_native_runtime();
    frames
        .iter()
        .map(|f| eval_frame_on_runtime(&mut rt, f))
        .collect()
}

/// Evaluates a sequential batch of JS scripts in a fresh native `sho-js` runtime.
pub fn eval_js_batch(scripts: &[&str]) -> Vec<String> {
    let _io = enter_test_ring();
    let mut rt = new_native_runtime();
    scripts
        .iter()
        .map(|s| eval_frame_on_runtime(&mut rt, s.as_bytes()))
        .collect()
}

/// Evaluates a single JS script in a fresh native `sho-js` runtime.
pub fn eval_js_one(script: &str) -> String {
    eval_js_batch(&[script]).into_iter().next().unwrap()
}

/// Evaluates a sequential batch of scripts inside a fresh native browser-enabled
/// `sho-js` runtime (`--features browser`).
#[cfg(feature = "browser")]
pub fn eval_browser_batch(boot_pairs: &[(&str, &str)], scripts: &[&str]) -> Vec<String> {
    let _io = enter_test_ring();
    let mut rt = new_native_runtime();
    let boot = encode_browser_host(boot_pairs);
    let boot_reply = eval_frame_on_runtime(&mut rt, &boot);
    assert_eq!(boot_reply, "ok", "browser host boot failed: {boot_reply}");
    scripts
        .iter()
        .map(|s| eval_frame_on_runtime(&mut rt, s.as_bytes()))
        .collect()
}
