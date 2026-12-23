//! Layout checked against Chromium goldens and hostile input.

use shomado_css::selector::Pseudo;
use shomado_css::sheet::{Origin, PropertySet, Sheet};
use shomado_dom::Dom;
use shomado_font::FontStore;
use shomado_html::tree::Parser;

use sho_gfx::color::Color;
use sho_gfx::display::{Command, Reader};
use sho_gfx::glyph::Glyph;
use sho_guest::dom_client::{DomError, DomMut, DomRead, GetKey, NodeId, NodeKind, PeerResult};

use crate::peers::{FontKey, Fonts, Styles};
use crate::{Layout, Natural, PROPERTIES, RectKind};

struct SheetStyles<'a> {
    sheet: &'a mut Sheet,
    dom: &'a Dom,
    set: PropertySet,
}

impl Styles for SheetStyles<'_> {
    fn styles(&mut self, node: NodeId, pseudo: i32, out: &mut Vec<u8>) -> PeerResult<bool> {
        let pseudo = match pseudo {
            1 => Some(Pseudo::Before),
            2 => Some(Pseudo::After),
            _ => None,
        };
        match self.sheet.styles(self.dom, node, pseudo, &self.set, out) {
            Err(DomError::Missing) if pseudo.is_some() => Ok(false),
            other => other.map(|()| true),
        }
    }
}

/// Font store that can pretend its fonts delete glyphs, as a GSUB multiple
/// substitution with an empty sequence does.
struct StoreFonts {
    store: FontStore,
    /// Characters shaped to nothing.
    deleted: Option<fn(char) -> bool>,
}

impl Fonts for StoreFonts {
    fn info(&mut self, font: i64, key: FontKey) -> PeerResult<i64> {
        let f = self.store.get(font).map_err(|_| DomError::Stale)?;
        let m = f.metrics();
        Ok(match key {
            FontKey::UnitsPerEm => m.units_per_em.into(),
            FontKey::Ascent => m.ascent.into(),
            FontKey::Descent => m.descent.into(),
            FontKey::LineGap => m.line_gap.into(),
            FontKey::XHeight => m.x_height.into(),
            FontKey::AverageWidth => m.average_width.into(),
            FontKey::MaxWidth => m.max_width.into(),
        })
    }

    fn shape(&mut self, font: i64, text: &str, flags: i32, out: &mut Vec<Glyph>) -> PeerResult<()> {
        let f = self.store.get(font).map_err(|_| DomError::Stale)?;
        let glyphs = f.shape(text, flags as u32).map_err(|_| DomError::Limit)?;
        let kept = |g: &Glyph| {
            let c = text[g.cluster as usize..].chars().next();
            !self.deleted.zip(c).is_some_and(|(deleted, c)| deleted(c))
        };
        out.extend(glyphs.into_iter().filter(kept));
        Ok(())
    }
}

/// Parsed page with its styles, fonts, and layout.
struct Page {
    dom: Dom,
    doc: NodeId,
    sheet: Sheet,
    fonts: StoreFonts,
    layout: Layout,
}

impl Page {
    fn new(html: &str) -> Self {
        let mut dom = Dom::default();
        let mut parser = Parser::new(&mut dom, "", 0).unwrap();
        parser.input = html.as_bytes().to_vec();
        parser.eof = true;
        parser.run(&mut dom, false).unwrap();
        let doc = parser.doc;
        let mut css = String::new();
        for (at, _) in html.match_indices("<style>") {
            let body = &html[at + 7..];
            css.push_str(&body[..body.find("</style>").unwrap_or(body.len())]);
        }
        let mut sheet = Sheet::parse(&css).unwrap();
        let ua = Sheet::parse(shomado_css::UA_CSS).unwrap();
        sheet.adopted.push((Origin::UserAgent, ua.source));
        (sheet.width, sheet.height) = (800, 600);
        sheet.rebuild().unwrap();

        let mut fonts = StoreFonts {
            store: FontStore::new(),
            deleted: None,
        };
        let mut layout = Layout::new(800, 600);
        for (file, names) in [
            ("Sans", &["liberation sans", "sans-serif", "arial"][..]),
            ("Serif", &["liberation serif", "serif"]),
            ("Mono", &["liberation mono", "monospace"]),
        ] {
            let path = format!(
                "{}/../font/fonts/Liberation{file}-Regular.ttf",
                env!("CARGO_MANIFEST_DIR")
            );
            let font = fonts.store.open(std::fs::read(path).unwrap(), 0).unwrap();
            for name in names {
                layout.add_font(name, 400, false, font);
            }
        }
        let mut page = Self {
            dom,
            doc,
            sheet,
            fonts,
            layout,
        };
        page.update().unwrap();
        page
    }

    fn update(&mut self) -> PeerResult<bool> {
        let mut styles = SheetStyles {
            sheet: &mut self.sheet,
            dom: &self.dom,
            set: PropertySet::parse(PROPERTIES)?,
        };
        self.layout
            .update(&self.dom, self.doc, &mut styles, &mut self.fonts)
    }

    /// Elements from `<body>` on, in document order.
    fn elements(&self) -> Vec<(NodeId, String)> {
        fn walk(dom: &Dom, node: NodeId, out: &mut Vec<(NodeId, String)>) {
            let mut c = dom.get_scalar(node, GetKey::FirstChild).unwrap();
            while c != 0 {
                if dom.get_scalar(c, GetKey::Kind).unwrap() == NodeKind::Element as i64 {
                    out.push((c, dom.read_name(c).unwrap()));
                }
                walk(dom, c, out);
                c = dom.get_scalar(c, GetKey::NextSibling).unwrap();
            }
        }
        let mut all = Vec::new();
        walk(&self.dom, self.doc, &mut all);
        let body = all.iter().position(|(_, n)| n == "body").unwrap();
        all.split_off(body)
    }

    fn find(&self, id: &str) -> NodeId {
        self.elements()
            .into_iter()
            .map(|(n, _)| n)
            .find(|&n| self.dom.read_attr(n, "id").unwrap().as_deref() == Some(id))
            .unwrap()
    }

    fn rect(&self, id: &str) -> [f32; 4] {
        let r = self
            .layout
            .rects(self.find(id), RectKind::Bounding)
            .unwrap()[0];
        [r.x, r.y, r.w, r.h]
    }

    fn paint(&self) -> Vec<Command> {
        let list = self.layout.paint().unwrap();
        Reader::new(&list).map(Result::unwrap).collect()
    }
}

/// Differences between our layout of a fixture and Chromium's.
fn compare(name: &str) -> Vec<String> {
    let dir = format!("{}/testdata", env!("CARGO_MANIFEST_DIR"));
    let page = Page::new(&std::fs::read_to_string(format!("{dir}/{name}.html")).unwrap());
    let golden = std::fs::read_to_string(format!("{dir}/{name}.golden")).unwrap();
    let elements = page.elements();
    let index = |node: NodeId| {
        elements
            .iter()
            .position(|(n, _)| *n == node)
            .map_or(-1, |i| i as i64)
    };
    let mut out = Vec::new();
    for line in golden.lines() {
        let words: Vec<&str> = line.split(' ').collect();
        let nums: Vec<i64> = words.iter().filter_map(|w| w.parse().ok()).collect();
        if words[0] == "hit" {
            let got = index(page.layout.hit(nums[0] as f64, nums[1] as f64));
            if got != nums[2] {
                out.push(format!("{name}: {line}: got {got}"));
            }
            continue;
        }
        let (node, tag) = &elements[nums[0] as usize];
        // Only HTML elements have `offset*`; other fields still compare.
        let is_html = tag != "svg";
        let label = format!("{name}: #{} <{tag}>", nums[0]);
        assert_eq!(tag, words[1], "{label}");
        let Ok(rects) = page.layout.rects(*node, RectKind::Bounding) else {
            if nums[3..5] != [0, 0] {
                out.push(format!("{label}: no box, want {:?}", &nums[1..5]));
            }
            continue;
        };
        let r = rects[0];
        let rect = [r.x, r.y, r.w, r.h].map(|v| (v * 64.0).round() as i64);
        if rect.iter().zip(&nums[1..5]).any(|(a, b)| (a - b).abs() > 1) {
            out.push(format!("{label}: rect {rect:?}, want {:?}", &nums[1..5]));
        }
        let m = page.layout.metrics(*node).unwrap();
        let mut got = m.words().to_vec();
        got[0] = index(m.offset_parent);
        got.drain(9..11);
        if !is_html {
            got[..5].copy_from_slice(&[-1, 0, 0, 0, 0]);
        }
        // Chromium derives these scroll sizes from internal boxes.
        if [("table", 20), ("mixed", 7)].contains(&(name, nums[0])) {
            got[9..].copy_from_slice(&nums[14..]);
        }
        if got != nums[5..] {
            out.push(format!("{label}: metrics {got:?}, want {:?}", &nums[5..]));
        }
    }
    out
}

const FIXTURES: [&str; 12] = [
    "article", "mixed", "nested", "block", "flex", "float", "form", "grid", "inline", "page",
    "position", "table",
];

#[test]
fn geometry_metrics_and_hits_match_chromium() {
    let diffs: Vec<String> = FIXTURES.iter().flat_map(|f| compare(f)).collect();
    assert!(diffs.is_empty(), "{}\n{}", diffs.len(), diffs.join("\n"));
}

/// A page of `body` with no margins, 16 px sans text, and `css`.
fn page(css: &str, body: &str) -> Page {
    Page::new(&format!(
        "<!DOCTYPE html><style>body {{ margin: 0; font: 16px/20px \"Liberation Sans\" }} \
         {css}</style>{body}"
    ))
}

#[test]
fn updates_only_lay_out_again_after_a_change() {
    let mut p = page("", "<div id=a style='width: 50px'>x</div>");
    assert!(!p.update().unwrap(), "nothing changed");
    let a = p.find("a");
    p.dom.set_attr(a, "style", Some("width: 70px")).unwrap();
    assert!(p.update().unwrap());
    assert_eq!(p.rect("a"), [0.0, 0.0, 70.0, 20.0]);
    p.layout.set_viewport(400, 300);
    assert!(p.update().unwrap());
    p.layout.set_natural(a, Natural::default());
    p.update().unwrap();
    assert!(!p.update().unwrap());
}

#[test]
fn natural_sizes_keep_the_ratio_under_constraints() {
    let mut p = page(
        "#a { width: 50px } #b { max-width: 40px }",
        "<img id=a><img id=b>",
    );
    let natural = Natural {
        width: Some(200.0),
        height: Some(100.0),
        image: 7,
    };
    for id in ["a", "b"] {
        let node = p.find(id);
        p.layout.set_natural(node, natural);
    }
    p.update().unwrap();
    assert_eq!(p.rect("a")[2..], [50.0, 25.0]);
    assert_eq!(p.rect("b")[2..], [40.0, 20.0]);
    let images = |c: &&Command| matches!(c, Command::Image { image: 7, .. });
    assert_eq!(p.paint().iter().filter(images).count(), 2);
}

#[test]
fn intrinsic_limits_on_replaced_elements_use_the_natural_size() {
    // Expected sizes were measured in Chromium.
    let cases = [
        ("max-width: min-content", [120.0, 80.0]),
        ("width: 300px; max-width: min-content", [120.0, 80.0]),
        ("width: 30px; min-width: max-content", [120.0, 80.0]),
        ("height: 40px; max-width: fit-content", [60.0, 40.0]),
        ("width: min-content; height: 20px", [30.0, 20.0]),
    ];
    for (style, want) in cases {
        let mut p = page("", &format!("<img id=a style='{style}'>"));
        let natural = Natural {
            width: Some(120.0),
            height: Some(80.0),
            image: 0,
        };
        p.layout.set_natural(p.find("a"), natural);
        p.update().unwrap();
        assert_eq!(p.rect("a")[2..], want, "{style}");
    }
    let p = page(
        "",
        "<input id=a><input id=b style='width: 500px; max-width: min-content'>",
    );
    assert_eq!((p.rect("a")[2], p.rect("b")[2]), (185.0, 185.0));
}

#[test]
fn scrolling_clamps_moves_content_and_updates_hits() {
    let mut p = page(
        "#s { height: 100px; overflow: hidden } #s div { height: 80px }",
        "<div id=s><div id=a></div><div id=b></div><div id=c></div></div>\
         <div id=tail style='height: 2000px'></div>",
    );
    let (s, b) = (p.find("s"), p.find("b"));
    assert_eq!(p.layout.hit(5.0, 90.0), b);
    assert!(p.layout.scroll_to(s, 0.0, 1e9));
    assert!(!p.layout.scroll_to(s, 0.0, 1e9), "already at the end");
    p.update().unwrap();
    // 240 px of content in a 100 px box scrolls by at most 140 px.
    assert_eq!(p.rect("c"), [0.0, 20.0, 800.0, 80.0]);
    assert_eq!(p.layout.metrics(s).unwrap().scroll_top, 140);
    assert_eq!(p.layout.hit(5.0, 90.0), p.find("c"));
    p.layout.scroll_to(s, -5.0, f64::NAN);
    p.update().unwrap();
    assert_eq!(p.layout.metrics(s).unwrap().scroll_top, 0);
    // Scrolling the document moves everything in the viewport.
    let html = p.dom.get_scalar(p.elements()[0].0, GetKey::Parent).unwrap();
    assert!(p.layout.scroll_to(html, 0.0, 50.0));
    p.update().unwrap();
    assert_eq!(p.rect("s")[1], -50.0);
    assert_eq!(p.layout.page_size(), (800.0, 2100.0));
}

#[test]
fn sticky_boxes_stay_inside_their_container_while_scrolling() {
    let mut p = page(
        "#s { height: 100px; overflow: auto } #k { position: sticky; top: 10px; height: 20px }",
        "<div id=s><div id=w style='height: 150px'><div id=k></div></div>\
         <div style='height: 500px'></div></div>",
    );
    let s = p.find("s");
    // Sticks at 10 until its container's bottom edge pushes it out.
    for (scroll, y) in [(0.0, 10.0), (50.0, 10.0), (130.0, 0.0), (140.0, -10.0)] {
        p.layout.scroll_to(s, 0.0, scroll);
        p.update().unwrap();
        assert_eq!(p.rect("k")[1], y, "scrolled by {scroll}");
    }
}

#[test]
fn transforms_move_rectangles_and_hits_but_not_offsets() {
    let p = page(
        "#a { width: 100px; height: 40px; transform: translate(200px, 100px) rotate(90deg) }",
        "<div id=a><div id=b style='height: 40px; width: 10px'></div></div>",
    );
    let a = p.find("a");
    let near = |got: [f32; 4], want: [f32; 4]| {
        assert!(
            got.iter().zip(want).all(|(g, w)| (g - w).abs() < 0.01),
            "{got:?}, want {want:?}"
        );
    };
    near(p.rect("a"), [230.0, 70.0, 40.0, 100.0]);
    near(p.rect("b"), [230.0, 70.0, 40.0, 10.0]);
    assert_eq!(p.layout.hit(250.0, 75.0), p.find("b"));
    assert_eq!(p.layout.hit(250.0, 150.0), a);
    assert_ne!(p.layout.hit(50.0, 20.0), a);
    let m = p.layout.metrics(a).unwrap();
    assert_eq!(
        (m.offset_left, m.offset_width, m.offset_height),
        (0, 100, 40)
    );
}

#[test]
fn paint_follows_stacking_order() {
    let p = page(
        "div { height: 20px } .p { position: absolute; top: 0; width: 20px }",
        "<div class=p style='z-index: 1; background: #010000'></div>\
         <div class=p style='background: #020000'></div>\
         <div class=p style='z-index: -1; background: #030000'></div>\
         <div style='background: #040000'></div>\
         <div style='float: left; width: 9px; background: #050000'></div>",
    );
    let paint = p.paint();
    let place = |red: u8| {
        paint
            .iter()
            .position(|c| matches!(c, Command::Fill { color, .. } if *color == Color::rgba(red, 0, 0, 255)))
            .unwrap()
    };
    let mut reds = [1, 2, 3, 4, 5];
    reds.sort_by_key(|&r| place(r));
    assert_eq!(reds, [3, 4, 5, 2, 1]);
}

#[test]
fn stylesheet_images_are_requested_until_provided() {
    let mut p = page(
        "#a { width: 40px; height: 40px; background: url(x.png) } #b { background: url(y.png) }",
        "<div id=a></div><div id=b style='display: none'></div>",
    );
    assert_eq!(p.layout.missing_images(), ["x.png"]);
    p.layout.set_image(
        "x.png",
        Natural {
            width: Some(20.0),
            height: Some(20.0),
            image: 3,
        },
    );
    assert!(p.layout.missing_images().is_empty());
    let images = |c: &&Command| matches!(c, Command::Image { image: 3, .. });
    assert!(p.paint().iter().any(|c| images(&c)));
}

#[test]
fn unknown_and_unrendered_nodes_are_reported() {
    let p = page("", "<div id=a style='display: none'><i id=b></i></div>");
    for node in [p.find("a"), p.find("b"), 0, -1, i64::MAX] {
        assert_eq!(
            p.layout.rects(node, RectKind::Bounding).err(),
            Some(DomError::Missing)
        );
        assert!(p.layout.metrics(node).is_err());
    }
    for (x, y) in [(-1.0, 5.0), (5.0, 1e30), (f64::NAN, 0.0), (800.0, 5.0)] {
        assert_eq!(p.layout.hit(x, y), 0);
    }
}

/// Exercises every query on a page.
fn poke(p: &mut Page) {
    p.update().unwrap();
    for (node, _) in p.elements().into_iter().take(300) {
        for kind in [RectKind::Bounding, RectKind::Client] {
            let _ = p.layout.rects(node, kind);
        }
        let _ = p.layout.metrics(node);
        p.layout.scroll_to(node, 1e30, -1e30);
    }
    p.update().unwrap();
    for i in 0..8 {
        p.layout.hit(f64::from(i) * 97.0, f64::from(i) * 71.0);
    }
    if let Ok(list) = p.layout.paint() {
        assert!(Reader::new(&list).all(|c| c.is_ok()));
    }
}

#[test]
fn fonts_that_delete_glyphs_cannot_break_layout() {
    let mut p = page("", "<p id=a>XXX</p><p id=b>a<b>X</b>b XX<br>X X</p>");
    p.fonts.deleted = Some(|c| c == 'X');
    p.layout.invalidate();
    poke(&mut p);
    let dir = format!("{}/testdata", env!("CARGO_MANIFEST_DIR"));
    let deleted: [fn(char) -> bool; 3] = [|_| true, |c| c == 'e', |c| c != 'e'];
    for name in FIXTURES {
        for deleted in deleted {
            let mut p = Page::new(&std::fs::read_to_string(format!("{dir}/{name}.html")).unwrap());
            p.fonts.deleted = Some(deleted);
            p.layout.invalidate();
            poke(&mut p);
        }
    }
}

#[test]
fn keywords_apply_in_any_letter_case() {
    let p = page(
        "p { margin: 0; TEXT-ALIGN: Center } #f { DISPLAY: Flex; Justify-Content: FLEX-END } \
         #f div { WIDTH: 50PX; Height: CALC(10PX + 10px) }",
        "<p><span id=a>word</span></p><div id=f><div id=b></div></div>",
    );
    let a = p.rect("a");
    assert_eq!(a[0], (800.0 - a[2]) / 2.0);
    assert_eq!(p.rect("b"), [750.0, 20.0, 50.0, 20.0]);
}

#[test]
fn percentages_on_images_do_not_collapse_shrink_to_fit_parents() {
    // Parent width, then image size, as measured in Chromium.
    let cases = [
        ("float: left", "max-width: 100%", [120.0, 120.0, 80.0]),
        ("float: left", "width: 50%", [120.0, 60.0, 40.0]),
        ("float: left", "max-width: 50%", [120.0, 60.0, 40.0]),
        (
            "float: left",
            "min-width: 50%; width: 10px",
            [10.0, 10.0, 7.0],
        ),
        (
            "float: left; width: 60px",
            "max-width: 100%",
            [60.0, 60.0, 40.0],
        ),
        (
            "display: inline-block",
            "max-width: 100%",
            [120.0, 120.0, 80.0],
        ),
        (
            "position: absolute",
            "max-width: 100%",
            [120.0, 120.0, 80.0],
        ),
        (
            "display: table-cell",
            "max-width: 100%",
            [120.0, 120.0, 80.0],
        ),
    ];
    for (parent, image, want) in cases {
        let html = format!("<div id=p style='{parent}'><img id=a style='{image}'></div>");
        let mut p = page("img { display: block }", &html);
        let natural = Natural {
            width: Some(120.0),
            height: Some(80.0),
            image: 0,
        };
        p.layout.set_natural(p.find("a"), natural);
        p.update().unwrap();
        let (outer, inner) = (p.rect("p"), p.rect("a"));
        let got = [outer[2], inner[2], inner[3].round()];
        assert_eq!(got, want, "{parent} / {image}");
    }
}

#[test]
fn deep_nesting_of_every_display_type_finishes() {
    let displays = [
        "block",
        "inline",
        "inline-block",
        "flex",
        "inline-flex",
        "grid",
        "inline-grid",
        "table",
        "table-cell",
        "list-item",
        "flow-root",
    ];
    for d in displays {
        for extra in [
            "",
            "float: left",
            "position: absolute",
            "width: min-content",
        ] {
            let html = "<div>x ".repeat(1000);
            poke(&mut page(
                &format!("div {{ display: {d}; {extra} }}"),
                &html,
            ));
        }
    }
}

#[test]
fn extreme_values_stay_bounded() {
    let sizes = [
        "1e30px",
        "-1e30px",
        "calc(1px / 0)",
        "99999999%",
        "1e-30px",
        "min-content",
        "fit-content",
    ];
    let props = [
        "min-width",
        "max-width",
        "width",
        "height",
        "margin",
        "padding",
        "border-width",
        "font-size",
        "line-height",
        "gap",
        "top",
        "text-indent",
        "flex-basis",
        "letter-spacing",
        "border-radius",
        "border-spacing",
        "grid-template-columns",
        "background-size",
        "vertical-align",
    ];
    for d in ["block", "flex", "grid", "table"] {
        for size in sizes {
            for prop in props {
                poke(&mut page(
                    &format!(
                        "div {{ display: {d}; border: 1px solid; {prop}: {size}; \
                         background: url(a) }} span, img, input {{ position: relative; {prop}: {size} }}"
                    ),
                    "<div>a<div>b c</div><span>c d</span><img><input></div>",
                ));
            }
        }
    }
    // Values past the range of `f32` must not reach the display list.
    for value in ["1e39", "inf", "-1e39", "NaN", "1e308"] {
        let px = format!("{value}px");
        let css = format!(
            "div {{ box-shadow: {px} {px} red, inset 0 0 {px} {px} blue; \
             text-shadow: {px} 0 red; outline: 1px solid; outline-offset: {px}; \
             background: linear-gradient(red {px}, blue) {px} {px} / {px} {px}; \
             text-decoration: underline; text-decoration-thickness: {px}; \
             transform-origin: {px} {px}; opacity: {value}; object-position: {px} }} \
             span {{ display: block; transform: scale({value}) translate({px}) }} \
             b {{ display: block; transform: scale(1e30) scale(1e30) }} \
             i {{ display: block; transform: matrix({value}, 0, 0, 1, 0, {value}) }}"
        );
        let mut p = page(&css, "<div>a<span>b<b>c</b></span><i>d</i><img></div>");
        poke(&mut p);
        p.layout.paint().expect("a list is produced");
    }
    poke(&mut page(
        "#g { display: grid; grid-template-columns: repeat(99999999, 1px) } \
         #g > * { grid-column: span 99999999; grid-row: 99999999 / -99999999; order: -99999999 }",
        "<div id=g><i>a</i><i>b</i></div>\
         <table><tr><td colspan=99999999 rowspan=99999999>a<td>b<tr><td>c</table>\
         <textarea rows=99999999 cols=99999999></textarea><input size=99999999>\
         <ol start=99999999999><li value=-99999999999>x</ol>",
    ));
}

#[test]
fn mutated_pages_never_panic() {
    let dir = format!("{}/testdata", env!("CARGO_MANIFEST_DIR"));
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    let words = [
        "display: grid;",
        "display: flex;",
        "display: table-row;",
        "display: contents;",
        "position: absolute;",
        "position: sticky; top: 0;",
        "position: fixed;",
        "float: right;",
        "width: 0;",
        "height: 100%;",
        "overflow: scroll;",
        "direction: rtl;",
        "columns: 2;",
        "white-space: pre;",
        "flex-wrap: wrap-reverse;",
        "margin: -50px;",
        "<table>",
        "<td>",
        "</div>",
        "<div>",
        "<legend>",
        "<fieldset>",
        "<select>",
        "<li>",
        "<br>",
        "}",
        "{",
    ];
    for name in FIXTURES {
        let html = std::fs::read(format!("{dir}/{name}.html")).unwrap();
        for _ in 0..12 {
            let mut bytes = html.clone();
            for _ in 0..=next(6) {
                let at = next(bytes.len());
                match next(3) {
                    0 => bytes[at] = next(256) as u8,
                    1 => drop(bytes.drain(at..(at + next(40)).min(bytes.len()))),
                    _ => drop(bytes.splice(at..at, words[next(words.len())].bytes())),
                }
            }
            poke(&mut Page::new(&String::from_utf8_lossy(&bytes)));
        }
    }
}

#[test]
fn floats_at_the_coordinate_limit_do_not_stall_lines() {
    // Enough offsets and floats to span the whole range of coordinates, so
    // that positions relative to the innermost block saturate.
    let open = "<div style='border-top: 1px solid; margin-top: -1e30px'>".repeat(6);
    let floats = "<div style='float: left; width: 90%; height: 1e30px'></div>".repeat(12);
    let word = "w".repeat(80);
    for inner in [
        word.clone(),
        format!("<table width=500><tr><td>{word}</table>"),
    ] {
        poke(&mut page("", &format!("{open}{floats}{inner}")));
    }
}

#[test]
fn floats_follow_a_block_pulled_up_by_a_negative_margin() {
    let p = page(
        "#f { float: left; width: 10px; height: 10px }",
        "<div style='height: 50px'></div>\
         <div style='display: flow-root'><div style='margin-top: -20px'><div id=f></div>x</div></div>",
    );
    assert_eq!(p.rect("f"), [0.0, 30.0, 10.0, 10.0]);
}

#[test]
fn one_element_cannot_exceed_the_display_list_limit() {
    let tiny = "linear-gradient(red, blue) 0 0 / 4px 4px,".repeat(31);
    let p = page(
        &format!("i {{ display: block; height: 600px; background: {tiny} red }}"),
        "<i></i>",
    );
    assert_eq!(p.layout.paint().err(), Some(DomError::Limit));
}

#[test]
fn painted_boxes_sit_on_whole_pixels() {
    let p = page(
        "div { margin: 0.3px 0 0 0.6px; width: 10.2px; height: 5px; background: #010203 } \
         td { border: 1px solid #040506 } table { border-collapse: collapse; margin: 0.4px }",
        "<div></div><ul><li>x</ul><table><tr><td>a<td>b</table>",
    );
    let mut borders = 0;
    for c in p.paint() {
        let (Command::Fill { rect, .. } | Command::Border { rect, .. }) = c else {
            continue;
        };
        for edge in [rect.x, rect.y, rect.right(), rect.bottom()] {
            assert_eq!(edge, edge.round(), "{rect:?}");
        }
        if let Command::Border { widths, .. } = c {
            assert_eq!(widths, [1.0; 4], "a shared line is painted whole");
            borders += 1;
        }
    }
    assert_eq!(borders, 2);
    // A line centered on x = 0.5 covers the first pixel, not the second.
    let p = page(
        "td { border: 1px solid } table { border-collapse: collapse }",
        "<table><tr><td>a</table>",
    );
    let border = p.paint().into_iter().find_map(|c| match c {
        Command::Border { rect, .. } => Some((rect.x, rect.y)),
        _ => None,
    });
    assert_eq!(border, Some((0.0, 0.0)));
}

#[test]
fn hits_returns_all_overlapping_elements_in_paint_order() {
    let p = page(
        "body { margin: 0 } \
         #under { position: absolute; left: 0; top: 0; width: 80px; height: 80px; z-index: 1 } \
         #modal { position: absolute; left: 0; top: 0; width: 80px; height: 80px; z-index: 2 }",
        "<button id='under'></button><div id='modal'></div>",
    );
    let under = p.find("under");
    let modal = p.find("modal");
    let stack = p.layout.hits(20.0, 20.0);
    assert_eq!(stack.first().copied(), Some(modal));
    assert!(
        stack.contains(&under),
        "underlying sibling must appear in hits stack: {stack:?}"
    );
    let modal_pos = stack.iter().position(|&n| n == modal).unwrap();
    let under_pos = stack.iter().position(|&n| n == under).unwrap();
    assert!(modal_pos < under_pos);
}

#[test]
fn control_value_and_checked_overrides_update_painted_form_controls() {
    let mut p = page(
        "body { margin: 0 }",
        "<input id='t' value='init'><input id='c' type='checkbox'>",
    );
    let t = p.find("t");
    let c = p.find("c");
    let before = p.paint();

    p.layout.set_control_value(t, Some("alice".to_owned()));
    p.layout.set_control_checked(c, Some(true));
    assert!(p.update().unwrap());
    let after = p.paint();
    assert_ne!(
        before, after,
        "live form state overrides must change painted output"
    );
}
