//! Renders a local HTML file to a PNG with the sandboxed visual pipeline.
//!
//! `cargo run --release --example html_to_png -- page.html page.png [width]`
//!
//! Stylesheets and images load from relative paths below the page's directory
//! and from base64 `data:` URLs. Scripts do not run and nothing is fetched.

#[path = "../tests/common/mod.rs"]
mod common;

use std::path::{Component, Path};
use std::process::ExitCode;
use std::time::Instant;

use common::visual::{Page, SCALE_ONE};

fn base64(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut bits, mut n) = (0_u32, 0);
    for c in s.bytes().filter(|c| !c.is_ascii_whitespace() && *c != b'=') {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        bits = bits << 6 | u32::from(v);
        n += 6;
        if n >= 8 {
            n -= 8;
            out.push((bits >> n) as u8);
        }
    }
    Some(out)
}

fn load(dir: &Path, url: &str) -> Option<Vec<u8>> {
    if let Some(data) = url.strip_prefix("data:") {
        return base64(data.split_once(";base64,")?.1);
    }
    let path = Path::new(url.split(['?', '#']).next()?);
    // The page may only name files below its own directory.
    let inside = |c: Component| matches!(c, Component::Normal(_) | Component::CurDir);
    if !path.components().all(inside) {
        return None;
    }
    std::fs::read(dir.join(path)).ok()
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(input), Some(output)) = (args.first(), args.get(1)) else {
        eprintln!("usage: html_to_png INPUT.html OUTPUT.png [WIDTH]");
        return ExitCode::FAILURE;
    };
    let width = args.get(2).and_then(|w| w.parse().ok()).unwrap_or(1024);
    let html = match std::fs::read(input) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(e) => {
            eprintln!("{input}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let dir = Path::new(input).parent().unwrap_or(Path::new("."));
    // Building and compiling the modules is not part of rendering.
    drop(Page::load("", 1, 1, &|_| None));

    let start = Instant::now();
    let mut page = Page::load(&html, width, 768, &|url| load(dir, url));
    let laid_out = start.elapsed();
    let png = page.png(SCALE_ONE);
    let (w, h) = page.page_size();
    eprintln!(
        "{w}x{h}: load and layout {laid_out:.1?}, paint and encode {:.1?}",
        start.elapsed() - laid_out
    );
    if let Err(e) = std::fs::write(output, png) {
        eprintln!("{output}: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
