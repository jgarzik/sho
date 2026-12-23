//! Pure-Rust Protobuf v1 wire types matching `interfaces/websho/v1/browser.proto`.
//!
//! Uses `prost` derive macros directly with zero `prost-build` / C++ `protoc`
//! build-time dependency.

use prost::Message;

/// Client -> Server binary WebSocket frame (`websho.v1.BrowserRequest`).
#[derive(Clone, PartialEq, Message)]
pub struct BrowserRequest {
    #[prost(uint64, tag = "1")]
    pub id: u64,
    #[prost(
        oneof = "browser_request::Command",
        tags = "2, 3, 4, 5, 6, 7, 8, 9, 10, 11"
    )]
    pub command: Option<browser_request::Command>,
}

pub mod browser_request {
    use prost::Oneof;

    use super::{
        ClickReq, CloseReq, EvalReq, GetComputedStyleReq, GetCookiesReq, GetHtmlReq, GetStorageReq,
        NavigateReq, QuerySelectorReq, ScreenshotReq,
    };

    #[derive(Clone, PartialEq, Oneof)]
    pub enum Command {
        #[prost(message, tag = "2")]
        Navigate(NavigateReq),
        #[prost(message, tag = "3")]
        Eval(EvalReq),
        #[prost(message, tag = "4")]
        QuerySelector(QuerySelectorReq),
        #[prost(message, tag = "5")]
        GetHtml(GetHtmlReq),
        #[prost(message, tag = "6")]
        GetComputedStyle(GetComputedStyleReq),
        #[prost(message, tag = "7")]
        Click(ClickReq),
        #[prost(message, tag = "8")]
        GetCookies(GetCookiesReq),
        #[prost(message, tag = "9")]
        GetStorage(GetStorageReq),
        #[prost(message, tag = "10")]
        Close(CloseReq),
        #[prost(message, tag = "11")]
        Screenshot(ScreenshotReq),
    }
}

/// Server -> Client binary WebSocket frame (`websho.v1.BrowserEnvelope`).
#[derive(Clone, PartialEq, Message)]
pub struct BrowserEnvelope {
    #[prost(oneof = "browser_envelope::Kind", tags = "1, 2")]
    pub kind: Option<browser_envelope::Kind>,
}

pub mod browser_envelope {
    use prost::Oneof;

    use super::{BrowserEvent, BrowserResponse};

    #[derive(Clone, PartialEq, Oneof)]
    pub enum Kind {
        #[prost(message, tag = "1")]
        Response(BrowserResponse),
        #[prost(message, tag = "2")]
        Event(BrowserEvent),
    }
}

/// RPC response message (`websho.v1.BrowserResponse`).
#[derive(Clone, PartialEq, Message)]
pub struct BrowserResponse {
    #[prost(uint64, tag = "1")]
    pub id: u64,
    #[prost(string, tag = "2")]
    pub error: String,
    #[prost(
        oneof = "browser_response::Result",
        tags = "3, 4, 5, 6, 7, 8, 9, 10, 11, 12"
    )]
    pub result: Option<browser_response::Result>,
}

pub mod browser_response {
    use prost::Oneof;

    use super::{
        ClickResp, CloseResp, EvalResp, GetComputedStyleResp, GetCookiesResp, GetHtmlResp,
        GetStorageResp, NavigateResp, QuerySelectorResp, ScreenshotResp,
    };

    #[derive(Clone, PartialEq, Oneof)]
    pub enum Result {
        #[prost(message, tag = "3")]
        Navigate(NavigateResp),
        #[prost(message, tag = "4")]
        Eval(EvalResp),
        #[prost(message, tag = "5")]
        QuerySelector(QuerySelectorResp),
        #[prost(message, tag = "6")]
        GetHtml(GetHtmlResp),
        #[prost(message, tag = "7")]
        GetComputedStyle(GetComputedStyleResp),
        #[prost(message, tag = "8")]
        Click(ClickResp),
        #[prost(message, tag = "9")]
        GetCookies(GetCookiesResp),
        #[prost(message, tag = "10")]
        GetStorage(GetStorageResp),
        #[prost(message, tag = "11")]
        Close(CloseResp),
        #[prost(message, tag = "12")]
        Screenshot(ScreenshotResp),
    }
}

/// Asynchronous server-push event (`websho.v1.BrowserEvent`).
#[derive(Clone, PartialEq, Message)]
pub struct BrowserEvent {
    #[prost(oneof = "browser_event::Kind", tags = "1")]
    pub kind: Option<browser_event::Kind>,
}

pub mod browser_event {
    use prost::Oneof;

    use super::ConsoleEvent;

    #[derive(Clone, PartialEq, Oneof)]
    pub enum Kind {
        #[prost(message, tag = "1")]
        Console(ConsoleEvent),
    }
}

#[derive(Clone, PartialEq, Message)]
pub struct NavigateReq {
    #[prost(string, tag = "1")]
    pub url: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct NavigateResp {
    #[prost(string, tag = "1")]
    pub url: String,
    #[prost(string, tag = "2")]
    pub title: String,
    #[prost(uint32, tag = "3")]
    pub status: u32,
}

#[derive(Clone, PartialEq, Message)]
pub struct EvalReq {
    #[prost(string, tag = "1")]
    pub script: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct EvalResp {
    #[prost(string, tag = "1")]
    pub value: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct QuerySelectorReq {
    #[prost(string, tag = "1")]
    pub selector: String,
    #[prost(bool, tag = "2")]
    pub all: bool,
}

#[derive(Clone, PartialEq, Message)]
pub struct QuerySelectorResp {
    #[prost(string, tag = "1")]
    pub matches_json: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct GetHtmlReq {
    #[prost(string, tag = "1")]
    pub selector: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct GetHtmlResp {
    #[prost(string, tag = "1")]
    pub html: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct GetComputedStyleReq {
    #[prost(string, tag = "1")]
    pub selector: String,
    #[prost(string, tag = "2")]
    pub property: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct GetComputedStyleResp {
    #[prost(string, tag = "1")]
    pub value: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct ClickReq {
    #[prost(string, tag = "1")]
    pub selector: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct ClickResp {
    #[prost(bool, tag = "1")]
    pub clicked: bool,
}

#[derive(Clone, PartialEq, Message)]
pub struct GetCookiesReq {}

#[derive(Clone, PartialEq, Message)]
pub struct GetCookiesResp {
    #[prost(string, tag = "1")]
    pub cookies: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct GetStorageReq {}

#[derive(Clone, PartialEq, Message)]
pub struct GetStorageResp {
    #[prost(string, tag = "1")]
    pub storage_json: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct CloseReq {}

#[derive(Clone, PartialEq, Message)]
pub struct CloseResp {}

#[derive(Clone, PartialEq, Message)]
pub struct ScreenshotReq {
    #[prost(bool, tag = "1")]
    pub full_page: bool,
    #[prost(float, tag = "2")]
    pub scale: f32,
    #[prost(bool, tag = "3")]
    pub omit_background: bool,
    #[prost(string, tag = "4")]
    pub selector: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct ScreenshotResp {
    #[prost(bytes = "vec", tag = "1")]
    pub png: Vec<u8>,
    #[prost(uint32, tag = "2")]
    pub width: u32,
    #[prost(uint32, tag = "3")]
    pub height: u32,
}

#[derive(Clone, PartialEq, Message)]
pub struct ConsoleEvent {
    #[prost(string, tag = "1")]
    pub level: String,
    #[prost(string, tag = "2")]
    pub message: String,
}

#[cfg(test)]
mod tests {
    use prost::Message;

    use super::{
        BrowserEnvelope, BrowserEvent, BrowserRequest, BrowserResponse, ConsoleEvent, NavigateReq,
        NavigateResp, ScreenshotReq, ScreenshotResp, browser_envelope, browser_event,
        browser_request, browser_response,
    };

    #[test]
    fn protobuf_v1_request_response_and_event_round_trip() {
        let req = BrowserRequest {
            id: 7,
            command: Some(browser_request::Command::Navigate(NavigateReq {
                url: "https://example.test/home".to_owned(),
            })),
        };
        let bytes = req.encode_to_vec();
        let decoded = BrowserRequest::decode(bytes.as_slice()).expect("decode req");
        assert_eq!(decoded, req);

        let env = BrowserEnvelope {
            kind: Some(browser_envelope::Kind::Response(BrowserResponse {
                id: 7,
                error: String::new(),
                result: Some(browser_response::Result::Navigate(NavigateResp {
                    url: "https://example.test/home".to_owned(),
                    title: "Home".to_owned(),
                    status: 200,
                })),
            })),
        };
        let env_bytes = env.encode_to_vec();
        let dec_env = BrowserEnvelope::decode(env_bytes.as_slice()).expect("decode env");
        assert_eq!(dec_env, env);

        let ev = BrowserEnvelope {
            kind: Some(browser_envelope::Kind::Event(BrowserEvent {
                kind: Some(browser_event::Kind::Console(ConsoleEvent {
                    level: "log".to_owned(),
                    message: "ready".to_owned(),
                })),
            })),
        };
        let ev_bytes = ev.encode_to_vec();
        assert_eq!(
            BrowserEnvelope::decode(ev_bytes.as_slice()).expect("decode event"),
            ev
        );

        let shot_req = BrowserRequest {
            id: 8,
            command: Some(browser_request::Command::Screenshot(ScreenshotReq {
                full_page: true,
                scale: 2.0,
                omit_background: true,
                selector: "#hero".to_owned(),
            })),
        };
        assert_eq!(
            BrowserRequest::decode(shot_req.encode_to_vec().as_slice()).expect("decode shot req"),
            shot_req
        );

        let shot_env = BrowserEnvelope {
            kind: Some(browser_envelope::Kind::Response(BrowserResponse {
                id: 8,
                error: String::new(),
                result: Some(browser_response::Result::Screenshot(ScreenshotResp {
                    png: vec![0x89, b'P', b'N', b'G'],
                    width: 200,
                    height: 100,
                })),
            })),
        };
        assert_eq!(
            BrowserEnvelope::decode(shot_env.encode_to_vec().as_slice()).expect("decode shot env"),
            shot_env
        );
    }
}
