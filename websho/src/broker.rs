//! Host-side `shoken::ServiceHandler` broker for `websho` browser domains.
//!
//! Mediates all guest-initiated network (`SVC_BROWSER_FETCH`), cookie
//! (`SVC_BROWSER_COOKIE`), origin storage (`SVC_BROWSER_STORAGE`), and console
//! (`SVC_BROWSER_CONSOLE`) requests so the WASM domain itself needs zero
//! ambient filesystem, process, environment, or raw-socket capabilities.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use sho_abi::broker::{
    SVC_BROWSER_CONSOLE, SVC_BROWSER_COOKIE, SVC_BROWSER_FETCH, SVC_BROWSER_STORAGE,
};
use shoken::ServiceHandler;

use crate::http_client::{FetchRequest, HttpClient};
use crate::json::{self, JsonVal};
use crate::storage::OriginStorage;

/// Optional streaming callback invoked for every guest `console.*` call.
pub type ConsoleSink = Arc<dyn Fn(&str, &str) + Send + Sync>;

/// Shared state backing a [`BrowserServiceBroker`].
pub struct BrowserBrokerState {
    pub http: HttpClient,
    pub storage: Mutex<OriginStorage>,
    pub console_logs: Mutex<Vec<(String, String)>>,
    pub console_sink: Mutex<Option<ConsoleSink>>,
}

impl BrowserBrokerState {
    pub fn new(http: HttpClient) -> Arc<Self> {
        Arc::new(Self {
            http,
            storage: Mutex::new(OriginStorage::default()),
            console_logs: Mutex::new(Vec::new()),
            console_sink: Mutex::new(None),
        })
    }

    pub fn set_console_sink(&self, sink: Option<ConsoleSink>) {
        *self.console_sink.lock().unwrap_or_else(|p| p.into_inner()) = sink;
    }

    pub fn console_logs(&self) -> Vec<(String, String)> {
        self.console_logs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    pub fn clear_console_logs(&self) {
        self.console_logs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
    }
}

/// `ServiceHandler` registered on the browser domain's `svc_call` capability.
pub struct BrowserServiceBroker {
    state: Arc<BrowserBrokerState>,
}

impl BrowserServiceBroker {
    pub fn new(state: Arc<BrowserBrokerState>) -> Self {
        Self { state }
    }

    fn dispatch(&self, op: u16, body: &[u8]) -> Result<Vec<u8>, String> {
        match op {
            SVC_BROWSER_FETCH => self.handle_fetch(body),
            SVC_BROWSER_COOKIE => self.handle_cookie(body),
            SVC_BROWSER_STORAGE => self.handle_storage(body),
            SVC_BROWSER_CONSOLE => self.handle_console(body),
            _ => Err(format!("unknown browser service opcode {op}")),
        }
    }

    fn handle_fetch(&self, body: &[u8]) -> Result<Vec<u8>, String> {
        let text = std::str::from_utf8(body).map_err(|_| "invalid UTF-8 fetch request")?;
        let val = json::parse(text)?;
        let method = val.get_str("method").unwrap_or("GET").to_owned();
        let url = val
            .get_str("url")
            .ok_or_else(|| "fetch request missing url".to_owned())?
            .to_owned();
        let mut headers = BTreeMap::new();
        if let Some(JsonVal::Obj(hdr_obj)) = val.get("headers") {
            for (k, v) in hdr_obj {
                if let Some(s) = v.as_str() {
                    headers.insert(k.clone(), s.to_owned());
                }
            }
        }
        let req_body = val.get_str("body").map(str::to_owned);
        let resp = match self.state.http.fetch(&FetchRequest {
            method,
            url,
            headers,
            body: req_body,
        }) {
            Ok(r) => {
                let mut out = String::from("{\"status\":");
                out.push_str(&r.status.to_string());
                out.push_str(",\"statusText\":");
                json::push_escaped(&mut out, &r.status_text);
                out.push_str(",\"url\":");
                json::push_escaped(&mut out, &r.url);
                out.push_str(",\"headers\":");
                out.push_str(&json::encode_string_map(&r.headers));
                out.push_str(",\"body\":");
                json::push_escaped(&mut out, &r.body);
                out.push('}');
                out
            }
            Err(err) => {
                let mut out = String::from("{\"status\":0,\"error\":");
                json::push_escaped(&mut out, &err);
                out.push('}');
                out
            }
        };
        Ok(resp.into_bytes())
    }

    fn handle_cookie(&self, body: &[u8]) -> Result<Vec<u8>, String> {
        let text = std::str::from_utf8(body).map_err(|_| "invalid UTF-8 cookie request")?;
        let val = json::parse(text)?;
        let op = val.get_str("op").unwrap_or("");
        let url = val.get_str("url").unwrap_or("");
        let mut jar = self
            .state
            .http
            .cookies
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        match op {
            "get" => Ok(jar.header_for(url, false).into_bytes()),
            "set" => {
                if let Some(raw) = val.get_str("value") {
                    jar.store(url, raw, false);
                }
                Ok(b"ok".to_vec())
            }
            _ => Err(format!("unknown cookie op: {op}")),
        }
    }

    fn handle_storage(&self, body: &[u8]) -> Result<Vec<u8>, String> {
        let text = std::str::from_utf8(body).map_err(|_| "invalid UTF-8 storage request")?;
        let val = json::parse(text)?;
        let op = val.get_str("op").unwrap_or("");
        let origin = val.get_str("origin").unwrap_or("null");
        let mut storage = self.state.storage.lock().unwrap_or_else(|p| p.into_inner());
        match op {
            "dump" => Ok(json::encode_string_map(&storage.dump(origin)).into_bytes()),
            "set" => {
                if let (Some(k), Some(v)) = (val.get_str("key"), val.get_str("value")) {
                    storage.set(origin, k.to_owned(), v.to_owned());
                }
                Ok(b"ok".to_vec())
            }
            "remove" => {
                if let Some(k) = val.get_str("key") {
                    storage.remove(origin, k);
                }
                Ok(b"ok".to_vec())
            }
            "clear" => {
                storage.clear(origin);
                Ok(b"ok".to_vec())
            }
            _ => Err(format!("unknown storage op: {op}")),
        }
    }

    fn handle_console(&self, body: &[u8]) -> Result<Vec<u8>, String> {
        let text = String::from_utf8_lossy(body);
        let (level, msg) = text.split_once('\n').unwrap_or(("log", text.as_ref()));
        {
            let mut logs = self
                .state
                .console_logs
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if logs.len() >= 4_096 {
                logs.remove(0);
            }
            logs.push((level.to_owned(), msg.to_owned()));
        }
        if let Some(sink) = self
            .state
            .console_sink
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
        {
            sink(level, msg);
        }
        Ok(b"ok".to_vec())
    }
}

impl ServiceHandler for BrowserServiceBroker {
    fn call(&mut self, req: &[u8], out: &mut Vec<u8>) {
        out.clear();
        if req.len() < 2 {
            out.push(1);
            out.extend_from_slice(b"truncated service request");
            return;
        }
        let op = u16::from_le_bytes([req[0], req[1]]);
        match self.dispatch(op, &req[2..]) {
            Ok(payload) => {
                out.push(0);
                out.extend_from_slice(&payload);
            }
            Err(err) => {
                out.push(1);
                out.extend_from_slice(err.as_bytes());
            }
        }
    }
}
