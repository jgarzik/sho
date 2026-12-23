//! End-to-end tests of the visual pipeline: `wasm/{dom,html,css,font,layout,
//! raster,image}` linked in shared stores, from HTML text to PNG bytes.

mod common;

use Val::{I32, I64};
use common::visual::{Page, SCALE_ONE, call, config, decode_image, pull, stage};
use shoken::{Imports, Store, Val};

const STALE: i64 = -1;
const LIMIT: i64 = -3;
const MISSING: i64 = -4;
const INVALID: i64 = -5;

fn load(html: &str) -> Page {
    Page::load(html, 800, 600, &|_| None)
}

fn pixel(pixels: &[u8], width: i32, x: i32, y: i32) -> [u8; 4] {
    let at = (y * width + x) as usize * 4;
    pixels[at..at + 4].try_into().unwrap()
}

/// Bounding rectangle in 1/64 pixels.
fn bounds(page: &mut Page, node: i64) -> Vec<i64> {
    page.words("layout_rects", &[I64(node), I32(0)], 4)
}

#[test]
fn linked_modules_reproduce_chromium_geometry() {
    let dir = common::repo_root().join("wasm/layout/testdata");
    for name in ["article", "flex", "form", "grid", "table"] {
        let html = std::fs::read_to_string(dir.join(format!("{name}.html"))).unwrap();
        let golden = std::fs::read_to_string(dir.join(format!("{name}.golden"))).unwrap();
        let mut page = load(&html);
        let elements = page.elements();
        let body = elements.iter().position(|(_, n)| n == "body").unwrap();
        let mut checked = 0;
        for line in golden.lines().filter(|l| !l.starts_with("hit")) {
            let words: Vec<&str> = line.split(' ').collect();
            let want: Vec<i64> = words[2..6].iter().map(|w| w.parse().unwrap()).collect();
            let (node, tag) = &elements[body + words[0].parse::<usize>().unwrap()];
            assert_eq!(tag, words[1]);
            if want[2..] == [0, 0] {
                continue;
            }
            let got = bounds(&mut page, *node);
            let close = got.iter().zip(&want).all(|(g, w)| (g - w).abs() <= 1);
            assert!(close, "{name}: {line}: got {got:?}");
            checked += 1;
        }
        assert!(checked >= 10, "{name} compared only {checked} elements");
    }
}

#[test]
fn html_becomes_a_png_with_the_expected_pixels() {
    // The picture is itself a render, so this covers the image module too.
    let mut art = Page::load(
        "<style>html { background: #0000ff }</style>",
        20,
        10,
        &|_| None,
    );
    let picture = art.png(SCALE_ONE);
    let html = "<style>body { margin: 0 } div { height: 50px } #a { background: #ff0000 } \
                #b { background: url(bg.png) } #c { opacity: .5; background: #000 }</style>\
                <link rel=stylesheet href=more.css>\
                <div id=a></div><div id=b></div><img src=pic.png><div id=c></div>\
                <p style='font: 40px sans-serif; margin: 0'>████</p>";
    let mut page = Page::load(html, 200, 300, &|url| match url {
        "pic.png" | "bg.png" => Some(picture.clone()),
        "more.css" => Some(b"img { display: block; width: 100px; height: 30px }".to_vec()),
        _ => None,
    });
    let png = page.png(SCALE_ONE);
    assert_eq!(call(&mut page.store, page.raster, "raster_missing", &[]), 0);
    let (w, h, pixels) = decode_image(&png).expect("our own PNG decodes");
    assert_eq!((w, h), (200, 300));
    let at = |x, y| pixel(&pixels, w, x, y);
    assert_eq!(at(199, 49), [255, 0, 0, 255], "background color");
    assert_eq!(at(199, 99), [0, 0, 255, 255], "background image");
    assert_eq!(at(99, 129), [0, 0, 255, 255], "stretched <img>");
    assert_eq!(at(100, 129), [255; 4], "beside the <img>");
    let gray = at(50, 150);
    assert!((127..=128).contains(&gray[0]) && gray[3] == 255, "{gray:?}");
    let inked = (180..230).any(|y| (0..100).any(|x| at(x, y) == [0, 0, 0, 255]));
    assert!(inked, "text painted");
    assert_eq!(at(199, 299), [255; 4], "empty canvas");
}

#[test]
fn tiles_join_into_the_full_render_at_any_scale() {
    let html = "<style>body { background: linear-gradient(45deg, #fff, #48c) }</style>\
                <h1 style='transform: rotate(7deg)'>Tiles must join</h1>\
                <p style='border: 3px dotted; border-radius: 9px'>Some text across a seam";
    let mut page = Page::load(html, 160, 120, &|_| None);
    for scale in [SCALE_ONE, SCALE_ONE * 2, 1500] {
        page.paint();
        let whole = page.tile(0, 0, 160, 120, scale);
        for (x, y) in [(0, 0), (53, 0), (0, 47), (53, 47)] {
            let (w, h) = (if x == 0 { 53 } else { 107 }, if y == 0 { 47 } else { 73 });
            let tile = page.tile(x, y, w, h, scale);
            for row in 0..h {
                let from = ((y + row) * 160 + x) as usize * 4;
                let part = &tile[(row * w) as usize * 4..][..w as usize * 4];
                assert_eq!(part, &whole[from..from + part.len()], "scale {scale}");
            }
        }
    }
}

#[test]
fn geometry_follows_mutation_scrolling_and_resizing() {
    let mut page = load(
        "<style>body { margin: 0 } #s { height: 100px; overflow: auto } \
         #s div { height: 80px } @media (max-width: 500px) { #a { height: 10px !important } }\
         </style><div id=s><div id=a></div><div id=b></div></div>\
         <div style='height: 3000px'></div>",
    );
    let (s, a, b) = (page.by_id("s"), page.by_id("a"), page.by_id("b"));
    assert!(!page.update(), "nothing changed");
    assert_eq!(bounds(&mut page, b), [0, 80 * 64, 800 * 64, 80 * 64]);
    assert_eq!(page.layout("layout_hit", &[I32(64), I32(90 * 64)]), b);

    assert_eq!(
        page.layout("layout_scroll", &[I64(s), I32(0), I32(i32::MAX)]),
        1
    );
    page.update();
    assert_eq!(bounds(&mut page, b)[1], 20 * 64);
    let metrics = page.words("layout_metrics", &[I64(s)], 1);
    assert_eq!(
        metrics[2..5],
        [0, 800, 100],
        "offsetTop, offsetWidth, offsetHeight"
    );
    assert_eq!(
        metrics[10..],
        [60, 800, 160],
        "scrollTop, scrollWidth, scrollHeight"
    );

    page.stage_dom(0, "style");
    page.stage_dom(1, "height: 200px");
    let set = call(&mut page.store, page.dom, "dom_set_attr", &[I64(a), I32(0)]);
    assert!(set >= 0, "dom_set_attr returned {set}");
    assert!(page.update());
    assert_eq!(bounds(&mut page, a)[3], 200 * 64);

    page.set_viewport(400, 600);
    assert_eq!(bounds(&mut page, a)[2..], [400 * 64, 10 * 64]);
    assert_eq!(page.page_size(), (400, 3100));
}

#[test]
fn stale_and_foreign_handles_are_refused_across_modules() {
    let mut page = load("<p id=p>text</p>");
    let p = page.by_id("p");
    let layout = page.layout;
    let rects = |page: &mut Page, node, kind| {
        let args = [I64(node), I32(kind)];
        call(&mut page.store, layout, "layout_rects", &args)
    };
    assert_eq!(rects(&mut page, p, 0), 1);
    assert_eq!(rects(&mut page, p, 9), INVALID);
    assert_eq!(rects(&mut page, 0, 0), MISSING);
    assert_eq!(rects(&mut page, i64::MAX, 0), MISSING);
    let update = |page: &mut Page, sheet, doc| {
        call(
            &mut page.store,
            layout,
            "layout_update",
            &[I64(sheet), I64(doc)],
        )
    };
    let (sheet, doc) = (page.sheet, page.doc);
    assert_eq!(update(&mut page, sheet + 999, doc), STALE);
    assert!(update(&mut page, sheet, doc + 999) < 0);
    assert!(update(&mut page, sheet, doc) >= 0, "recovers from an error");
    assert_eq!(rects(&mut page, p, 0), 1);

    // A list naming a font and image that do not exist still renders.
    let list_len = page.layout("layout_paint", &[]);
    let list = pull(&mut page.store, layout, "layout", list_len);
    let mut other = load("");
    stage(
        &mut other.store,
        other.raster,
        "raster",
        &list[..list.len() - 1],
    );
    let args = [0, 0, 64, 64, SCALE_ONE, -1].map(I32);
    assert!(call(&mut other.store, other.raster, "raster_render", &args) < 0);
    let args = [0, 0, i32::MAX, i32::MAX, SCALE_ONE, -1].map(I32);
    stage(&mut page.store, page.raster, "raster", &list);
    assert_eq!(
        call(&mut page.store, page.raster, "raster_render", &args),
        LIMIT
    );
    assert_eq!(
        call(&mut page.store, page.raster, "raster_png", &[]),
        MISSING
    );
}

#[test]
fn hostile_pages_images_and_fonts_stay_contained() {
    for display in ["block", "inline-block", "flex", "grid", "table"] {
        let css = format!("<style>div {{ display: {display} }}</style>");
        let mut page = load(&(css + &"<div>x ".repeat(2000)));
        assert!(!page.png(SCALE_ONE).is_empty(), "{display}");
    }
    for bytes in [
        &b""[..],
        b"\x89PNG\r\n\x1a\n",
        b"GIF89a\xFF\xFF\xFF\xFF",
        &[0xFF; 99],
    ] {
        assert!(decode_image(bytes).is_none());
        let mut page = Page::load("<img src=x>", 80, 60, &|_| Some(bytes.to_vec()));
        assert!(!page.png(SCALE_ONE).is_empty());
    }
    let mut store = Store::new(config());
    let font = store
        .instantiate(common::font_module(), &Imports::new())
        .unwrap();
    for bytes in [
        &b""[..],
        b"\0\x01\0\0\xFF\xFF",
        b"wOF2junkjunkjunk",
        &[0; 200],
    ] {
        stage(&mut store, font, "font", bytes);
        assert!(call(&mut store, font, "font_open", &[I32(0)]) < 0);
    }
    assert_eq!(call(&mut store, font, "font_live_count", &[]), 0);
}
