//! Sandboxed pure-Rust CSS selector, cascade, and computed-style engine (`shomado-css`).
//!
//! Compiles with zero Cargo dependencies on `wasm32-unknown-unknown`, importing
//! read-only DOM queries from `"dom"` via symmetric 64-bit word staging. On
//! native targets, callers pass `&shomado_dom::Dom` (`DomRead`) directly with zero
//! `thread_local!` state, enabling lock-free multi-threaded style resolution.

#[cfg(target_arch = "wasm32")]
mod abi;
pub mod dom_bridge;
mod hints;
mod media;
pub mod properties;
pub mod selector;
pub mod sheet;
mod shorthand;
mod value;

pub use selector::{Pseudo, Selector, Specificity};
pub use sheet::{Origin, PropertySet, RegisteredProperty, Sheet};

/// Default user-agent stylesheet: the HTML Standard rendering section with
/// Chromium's form-control styling. Adopt it at [`Origin::UserAgent`].
pub const UA_CSS: &str = include_str!("ua.css");

/// Finds the byte offset of the first top-level occurrence of any delimiter in
/// `ends` without splitting inside quoted strings, escapes, or `(...)`/`[...]`/`{...}`.
pub fn boundary(s: &str, ends: &[char]) -> Option<usize> {
    let mut stack = Vec::new();
    let mut quote: Option<char> = None;
    let mut escape = false;
    for (i, c) in s.char_indices() {
        if escape {
            escape = false;
            continue;
        }
        if c == '\\' {
            escape = true;
            continue;
        }
        if let Some(q) = quote {
            if c == q {
                quote = None;
            } else if matches!(c, '\n' | '\r' | '\x0C') {
                // Unescaped newline terminates a CSS bad-string token.
                quote = None;
                if stack.is_empty() && ends.contains(&c) {
                    return Some(i);
                }
            }
            continue;
        }
        if stack.is_empty() && ends.contains(&c) {
            return Some(i);
        }
        if stack.last() == Some(&c) {
            stack.pop();
            continue;
        }
        match c {
            '(' => stack.push(')'),
            '[' => stack.push(']'),
            '{' => stack.push('}'),
            '"' | '\'' => quote = Some(c),
            _ => {}
        }
    }
    None
}

/// Splits `s` on top-level occurrences of `delim`, trimming each segment.
pub(crate) fn split_top_level(s: &str, delim: char) -> impl Iterator<Item = &str> {
    let mut rest = Some(s);
    std::iter::from_fn(move || {
        let cur = rest.take()?;
        if let Some(idx) = boundary(cur, &[delim]) {
            rest = Some(&cur[idx + 1..]);
            Some(cur[..idx].trim())
        } else {
            Some(cur.trim())
        }
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use crate::dom_bridge::{Dom, DomError, Namespace, NodeKind, PeerResult};
    use crate::{PropertySet, Pseudo, Selector, Sheet, Specificity};

    #[test]
    fn selectors_and_specificity_tuple() -> PeerResult<()> {
        let mut dom = Dom::default();
        let h = dom.create(NodeKind::Element, Namespace::Html, "section")?;
        let a = dom.create(NodeKind::Element, Namespace::Html, "a")?;
        let b = dom.create(NodeKind::Element, Namespace::Html, "b")?;
        dom.insert(h, a, 0)?;
        dom.insert(h, b, 0)?;
        dom.attr(a, "class", Some("main link"))?;
        dom.attr(b, "id", Some("B"))?;

        assert!(Selector::parse("section:has(> a.link + b)")?.matches(&dom, h, h)?);
        assert!(
            Selector::parse(":is(section, p) > [CLASS~=MAIN i] ~ b:nth-child(2n):not(.bad)")?
                .matches(&dom, b, h)?
        );
        assert_eq!(
            Selector::parse(":where(#a):is(.a, #b) p")?.specificity,
            Specificity(1, 0, 1)
        );
        assert!(Selector::parse("div >").is_err());

        // >1024 classes must never overflow into the ID specificity column.
        let many_classes = ".c".repeat(1200);
        let many = Selector::parse(&many_classes)?;
        let id = Selector::parse("#only")?;
        assert!(many.specificity < id.specificity);

        // Forgiving `:is()` / `:where()` with empty or invalid arguments never fails parse.
        let empty_is = Selector::parse(":is(:bogus)")?;
        assert!(!empty_is.matches(&dom, a, 0)?);
        assert_eq!(empty_is.specificity, Specificity::ZERO);

        // Pseudo-elements parse cleanly with `(0, 0, 1)` specificity.
        let before = Selector::parse("a::before")?;
        assert_eq!(before.specificity, Specificity(0, 0, 2));
        assert!(!before.matches(&dom, a, 0)?);

        // `:enabled` / `:disabled` apply only to form controls; `:link` only to `a`/`area`.
        assert!(!Selector::parse(":enabled")?.matches(&dom, h, 0)?);
        let input = dom.create(NodeKind::Element, Namespace::Html, "input")?;
        dom.insert(h, input, 0)?;
        assert!(Selector::parse(":enabled")?.matches(&dom, input, 0)?);
        dom.attr(input, "disabled", Some(""))?;
        assert!(Selector::parse(":disabled")?.matches(&dom, input, 0)?);
        dom.attr(h, "href", Some("/x"))?;
        assert!(!Selector::parse(":link")?.matches(&dom, h, 0)?);
        dom.attr(a, "href", Some("/x"))?;
        assert!(Selector::parse(":link")?.matches(&dom, a, 0)?);
        Ok(())
    }

    #[test]
    fn cascade_shorthands_comments_rem_and_layers() -> PeerResult<()> {
        let mut dom = Dom::default();
        let doc = dom.create(NodeKind::Document, Namespace::None, "")?;
        let html = dom.create(NodeKind::Element, Namespace::Html, "html")?;
        let a = dom.create(NodeKind::Element, Namespace::Html, "a")?;
        dom.insert(doc, html, 0)?;
        dom.insert(html, a, 0)?;

        let mut sheet = Sheet::parse(
            "/*comment*/ html { font-size: 20px; --main: #0f0; } \
             html/**/a { color: var(--main, red); width: 2rem; \
                         border-color: rgb(1, 2, 3) red; \
                         margin: calc(10px + 5px) 2px; fake: 3; } \
             @media (min-width: 800px) { a { opacity: .75; } } \
             @layer low, high; \
             @layer high { a { opacity: 0.5; } } \
             @layer low { a { opacity: 0.25; } }",
        )?;
        assert_eq!(sheet.get(&dom, a, "color")?, "rgb(0, 255, 0)");
        // `2rem` uses `:root` (`html`) font-size = 20px -> 40px.
        assert_eq!(sheet.get(&dom, a, "width")?, "40px");
        assert_eq!(sheet.get(&dom, a, "border-top-color")?, "rgb(1, 2, 3)");
        assert_eq!(sheet.get(&dom, a, "border-right-color")?, "rgb(255, 0, 0)");
        assert_eq!(sheet.get(&dom, a, "margin-top")?, "15px");
        assert_eq!(sheet.get(&dom, a, "margin-left")?, "2px");
        // Unlayered `opacity: .75` beats layered rules.
        assert_eq!(sheet.get(&dom, a, "opacity")?, "0.75");
        assert_eq!(sheet.unsupported, 1);

        dom.attr(html, "style", Some("--main: blue;"))?;
        assert_eq!(sheet.get(&dom, a, "color")?, "rgb(0, 0, 255)");
        dom.attr(a, "style", Some("color: red"))?;
        sheet.edit(0, Some("a { color: green !important }"))?;
        assert_eq!(sheet.get(&dom, a, "color")?, "rgb(0, 128, 0)");
        sheet.edit(0, None)?;
        assert_eq!(sheet.get(&dom, a, "color")?, "rgb(255, 0, 0)");
        Ok(())
    }

    #[test]
    fn var_billion_laughs_dos_is_bounded() -> PeerResult<()> {
        let mut dom = Dom::default();
        let div = dom.create(NodeKind::Element, Namespace::Html, "div")?;
        // 16 levels of doubling = 65,536 naive expansions; step budget must cut it off cleanly.
        let mut css = String::from("div { --v0: x;");
        for i in 1..=16 {
            css.push_str(&format!(" --v{i}: var(--v{}) var(--v{});", i - 1, i - 1));
        }
        css.push_str(" font-family: var(--v16); }");
        let mut sheet = Sheet::parse(&css)?;
        // Resolution hits MAX_VAR_STEPS and falls back to initial (`serif`).
        assert_eq!(sheet.get(&dom, div, "font-family")?, "serif");
        Ok(())
    }

    #[test]
    fn has_selector_enforces_shared_budget_across_subtree() -> PeerResult<()> {
        let mut dom = Dom::default();
        let root = dom.create(NodeKind::Element, Namespace::Html, "div")?;
        for _ in 0..80 {
            let child = dom.create(NodeKind::Element, Namespace::Html, "span")?;
            dom.insert(root, child, 0)?;
        }
        // Deeply nested `:has()` triggers the shared 100,000-step budget cleanly.
        let sel = Selector::parse("div:has(span:has(span:has(b)))")?;
        let res = sel.matches(&dom, root, root);
        assert!(matches!(res, Ok(false) | Err(DomError::Limit)));
        Ok(())
    }

    #[test]
    fn registered_property_resolves_var_and_falls_back_to_prior_winner() -> PeerResult<()> {
        let mut dom = Dom::default();
        let div = dom.create(NodeKind::Element, Namespace::Html, "div")?;
        let mut sheet = Sheet::parse(
            "div { --raw: 24px; --sz: var(--raw); } \
             div { --sz: not-a-length; width: var(--sz); }",
        )?;
        sheet.register_property("--sz", "<length>", false, "10px")?;
        // Invalid higher-order `--sz: not-a-length` is ignored; prior valid `24px` stands!
        assert_eq!(sheet.get(&dom, div, "width")?, "24px");
        Ok(())
    }

    #[test]
    fn supports_validates_value_and_nan_opacity_rejected() -> PeerResult<()> {
        let mut dom = Dom::default();
        let div = dom.create(NodeKind::Element, Namespace::Html, "div")?;
        let mut sheet = Sheet::parse(
            "@supports (position: bogus) { div { color: red; } } \
             @supports (position: sticky) { div { background-color: blue; } } \
             div { opacity: NaN; }",
        )?;
        assert_eq!(sheet.get(&dom, div, "color")?, "rgb(0, 0, 0)");
        assert_eq!(sheet.get(&dom, div, "background-color")?, "rgb(0, 0, 255)");
        assert_eq!(sheet.get(&dom, div, "opacity")?, "1");
        Ok(())
    }

    #[test]
    fn cached_root_rem_custom_prop_inherit_and_var_fallback_ordering() -> PeerResult<()> {
        let mut dom = Dom::default();
        let doc = dom.create(NodeKind::Document, Namespace::None, "")?;
        let html = dom.create(NodeKind::Element, Namespace::Html, "html")?;
        let body = dom.create(NodeKind::Element, Namespace::Html, "body")?;
        let div = dom.create(NodeKind::Element, Namespace::Html, "div")?;
        dom.insert(doc, html, 0)?;
        dom.insert(html, body, 0)?;
        dom.insert(body, div, 0)?;

        let mut sheet = Sheet::parse(
            "body { font-size: 32px; --x: red; } \
             div { width: 2rem; --x: blue; --a: var(--b); --b: 24px; \
                   background-color: var(--missing, var(--missing, blue)); } \
             body > div { --x: inherit; color: var(--x); height: var(--a); }",
        )?;
        sheet.register_property("--a", "<length>", false, "10px")?;

        // Query `html` first so `:root` is cached with default (unspecified) `font-size`.
        assert_eq!(sheet.get(&dom, html, "font-size")?, "16px");
        // `2rem` must still use `:root`'s 16px (`32px`), NOT `body`'s 32px (`64px`).
        assert_eq!(sheet.get(&dom, div, "width")?, "32px");
        // `--x: inherit` restores `body`'s `red`, overriding lower-specificity `--x: blue`.
        assert_eq!(sheet.get(&dom, div, "color")?, "rgb(255, 0, 0)");
        // Repeated undefined `--missing` in fallback does not falsely trip cycle detection.
        assert_eq!(sheet.get(&dom, div, "background-color")?, "rgb(0, 0, 255)");
        // Registered `--a: var(--b)` resolves `--b: 24px` declared later on the same element.
        assert_eq!(sheet.get(&dom, div, "height")?, "24px");
        Ok(())
    }

    #[test]
    fn media_or_only_print_preorder_inherited_var_and_nested_layers() -> PeerResult<()> {
        let mut dom = Dom::default();
        let doc = dom.create(NodeKind::Document, Namespace::None, "")?;
        let html = dom.create(NodeKind::Element, Namespace::Html, "html")?;
        let body = dom.create(NodeKind::Element, Namespace::Html, "body")?;
        let a = dom.create(NodeKind::Element, Namespace::Html, "a")?;
        dom.insert(doc, html, 0)?;
        dom.insert(html, body, 0)?;
        dom.insert(body, a, 0)?;

        // 1. Comma-separated `@media` queries are ORed; `@media only print` does NOT apply on screen.
        let mut s1 = Sheet::parse(
            "@media (min-width: 600px), (max-width: 300px) { a { color: red; } } \
             @media only print { a { color: blue; } }",
        )?;
        assert_eq!(s1.get(&dom, a, "color")?, "rgb(255, 0, 0)");

        // 2. Pre-order source order: trailing sibling beats earlier nested at-rule.
        let mut s2 = Sheet::parse(
            "@media screen { @media (min-width: 0px) { a { color: red; } } a { color: blue; } }",
        )?;
        assert_eq!(s2.get(&dom, a, "color")?, "rgb(0, 0, 255)");

        // 3. Inherited custom property resolves `var()` on declaring element (`4px`, not `2px`).
        let mut s3 = Sheet::parse(
            "html { --base: 4px; --gap: var(--base); --pad: 4px 8px; color: green; } \
             body { --base: 2px; padding: var(--pad); margin-top: var(--gap); color: currentcolor; }",
        )?;
        assert_eq!(s3.get(&dom, body, "margin-top")?, "4px");
        assert_eq!(s3.get(&dom, body, "padding-top")?, "4px");
        assert_eq!(s3.get(&dom, body, "padding-left")?, "8px");
        // `color: currentcolor` resolves to parent's color, never literal `"currentcolor"`.
        assert_eq!(s3.get(&dom, body, "color")?, "rgb(0, 128, 0)");

        // 4. Hierarchical nested `@layer`: parent layer beats its own sub-layer, and `a.c` < `a` < `b`.
        let mut s4 =
            Sheet::parse("@layer base { a { color: red; } @layer reset { a { color: blue; } } }")?;
        assert_eq!(s4.get(&dom, a, "color")?, "rgb(255, 0, 0)");

        let mut s5 = Sheet::parse(
            "@layer a { a { color: red; } } \
             @layer b { a { color: green; } } \
             @layer a.c { a { color: blue; } }",
        )?;
        assert_eq!(s5.get(&dom, a, "color")?, "rgb(0, 128, 0)");
        Ok(())
    }

    #[test]
    fn functional_pseudos_memoized_descendants_and_bad_string_recovery() -> PeerResult<()> {
        let mut dom = Dom::default();
        let host = dom.create(NodeKind::Element, Namespace::Html, "div")?;
        dom.attr(host, "class", Some("dark"))?;
        assert!(Selector::parse(":host(.dark)")?.matches(&dom, host, host)?);
        assert!(!Selector::parse(":host(.light)")?.matches(&dom, host, host)?);
        assert!(Selector::parse(":hover(x)").is_err());
        assert!(Selector::parse(":nth-child(foo)").is_err());

        // `:nth-child(2n of .hi)` counts only matching `.hi` siblings.
        let mut items = Vec::new();
        for i in 0..4 {
            let li = dom.create(NodeKind::Element, Namespace::Html, "li")?;
            if i != 1 {
                dom.attr(li, "class", Some("hi"))?;
            }
            dom.insert(host, li, 0)?;
            items.push(li);
        }
        let nth_of = Selector::parse("li:nth-child(2n of .hi)")?;
        assert!(!nth_of.matches(&dom, items[0], 0)?); // 1st .hi
        assert!(!nth_of.matches(&dom, items[1], 0)?); // not .hi
        assert!(nth_of.matches(&dom, items[2], 0)?); // 2nd .hi -> matches 2n!
        assert!(!nth_of.matches(&dom, items[3], 0)?); // 3rd .hi

        // 27 nested divs with `.x div div div div span` finishes fast via memoization.
        let mut parent = host;
        for _ in 0..27 {
            let child = dom.create(NodeKind::Element, Namespace::Html, "div")?;
            dom.insert(parent, child, 0)?;
            parent = child;
        }
        let leaf = dom.create(NodeKind::Element, Namespace::Html, "span")?;
        dom.insert(parent, leaf, 0)?;
        assert!(!Selector::parse(".x div div div div span")?.matches(&dom, leaf, 0)?);

        // Unterminated CSS string terminates at newline (does not swallow next rule).
        let mut s = Sheet::parse("div { font-family: \"unterminated\n }\nspan { color: red; }")?;
        assert_eq!(s.get(&dom, leaf, "color")?, "rgb(255, 0, 0)");

        // CSS `\0` escape maps to U+FFFD, not NUL.
        dom.attr(leaf, "data-z", Some("\u{FFFD}"))?;
        assert!(Selector::parse(r#"[data-z="\0"]"#)?.matches(&dom, leaf, 0)?);
        Ok(())
    }

    fn element(dom: &mut Dom, parent: i64, tag: &str, attrs: &[(&str, &str)]) -> PeerResult<i64> {
        let node = dom.create(NodeKind::Element, Namespace::Html, tag)?;
        for (k, v) in attrs {
            dom.attr(node, k, Some(v))?;
        }
        if parent != 0 {
            dom.insert(parent, node, 0)?;
        }
        Ok(node)
    }

    #[test]
    fn invalid_declarations_keep_the_supported_fallback() -> PeerResult<()> {
        let mut dom = Dom::default();
        let div = element(&mut dom, 0, "div", &[("style", "color: red; color: bogus")])?;
        let mut s = Sheet::parse(
            "div { display: flex; display: -ms-grid; margin: 1px; margin: 1px bogus; \
                   --w: bogus; height: 5px; height: var(--w); \
                   --p: 1px 2px; padding: var(--p); }",
        )?;
        assert_eq!(s.unsupported, 2);
        assert_eq!(s.get(&dom, div, "color")?, "rgb(255, 0, 0)");
        assert_eq!(s.get(&dom, div, "display")?, "flex");
        assert_eq!(s.get(&dom, div, "margin-left")?, "1px");
        // Invalid only after substitution, so the declaration still won.
        assert_eq!(s.get(&dom, div, "height")?, "auto");
        assert_eq!(s.get(&dom, div, "padding-right")?, "2px");
        Ok(())
    }

    #[test]
    fn logical_properties_follow_direction() -> PeerResult<()> {
        let mut dom = Dom::default();
        let outer = element(&mut dom, 0, "div", &[("dir", "rtl")])?;
        let inner = element(&mut dom, outer, "p", &[])?;
        let mut s = Sheet::parse(
            "[dir=rtl] { direction: rtl } p { margin-inline-start: 7px; inline-size: 9px }",
        )?;
        assert_eq!(s.get(&dom, inner, "margin-right")?, "7px");
        assert_eq!(s.get(&dom, inner, "margin-left")?, "0px");
        assert_eq!(s.get(&dom, inner, "margin-inline-start")?, "7px");
        assert_eq!(s.get(&dom, inner, "width")?, "9px");
        Ok(())
    }

    #[test]
    fn ua_sheet_hints_and_monospace_sizes() -> PeerResult<()> {
        let mut dom = Dom::default();
        let body = element(&mut dom, 0, "body", &[("bgcolor", "ff6600")])?;
        let table = element(
            &mut dom,
            body,
            "table",
            &[("cellpadding", "4"), ("width", "85%")],
        )?;
        let tr = element(&mut dom, table, "tr", &[("valign", "top")])?;
        let td = element(&mut dom, tr, "td", &[])?;
        let pre = element(&mut dom, body, "pre", &[])?;
        let code = element(&mut dom, pre, "code", &[("style", "font-size: 2em")])?;
        let fixed = element(&mut dom, body, "div", &[("style", "font-size: 20px")])?;
        let kbd = element(&mut dom, fixed, "kbd", &[])?;

        let ua = Sheet::parse(crate::UA_CSS)?;
        assert_eq!(ua.unsupported, 0, "the UA sheet must be fully understood");
        let mut s = Sheet::parse("table { width: 50% }")?;
        s.adopted.push((crate::Origin::UserAgent, ua.source));
        s.rebuild()?;
        for (node, key, want) in [
            (body, "background-color", "rgb(255, 102, 0)"),
            (body, "margin-top", "8px"),
            (table, "width", "50%"),
            (td, "padding-left", "4px"),
            (td, "vertical-align", "top"),
            (pre, "font-size", "13px"),
            (code, "font-size", "26px"),
            // An absolute size anywhere above disables the 13px default.
            (kbd, "font-size", "20px"),
        ] {
            assert_eq!(s.get(&dom, node, key)?, want, "{key}");
        }
        Ok(())
    }

    #[test]
    fn bulk_styles_are_canonical_and_skip_initial_values() -> PeerResult<()> {
        let mut dom = Dom::default();
        let div = element(&mut dom, 0, "div", &[("title", "T\"")])?;
        let twin = element(&mut dom, 0, "div", &[])?;
        let mut s = Sheet::parse(
            "div { width: 5px; display: inline; border-left: solid red; border-top-width: 9px } \
             div::before { content: \"a\\62 \" attr(title); width: 1em } \
             div:after { color: blue }",
        )?;
        let set = PropertySet::parse(
            "width\ndisplay\nborder-left-width\nborder-left-style\nborder-top-width\ncontent\ncolor",
        )?;
        let mut read = |node, pseudo| -> PeerResult<Vec<(u8, String)>> {
            let mut out = Vec::new();
            s.styles(&dom, node, pseudo, &set, &mut out)?;
            let (mut rest, mut records) = (&out[..], Vec::new());
            while let [tag, a, b, tail @ ..] = rest {
                let n = u16::from_le_bytes([*a, *b]) as usize;
                records.push((*tag, String::from_utf8_lossy(&tail[..n]).into_owned()));
                rest = &tail[n..];
            }
            Ok(records)
        };
        let own = |v: &[(u8, &str)]| -> Vec<(u8, String)> {
            v.iter().map(|(t, s)| (*t, (*s).to_owned())).collect()
        };
        let div_style = read(div, None)?;
        assert_eq!(div_style, own(&[(3, "solid"), (2, "3px"), (0, "5px")]));
        assert_eq!(div_style, read(twin, None)?);
        assert_eq!(
            read(div, Some(Pseudo::Before))?,
            own(&[(5, "\"abT\\\"\""), (0, "16px")])
        );
        assert_eq!(
            read(div, Some(Pseudo::After))?,
            own(&[(6, "rgb(0, 0, 255)")])
        );
        assert_eq!(read(div, Some(Pseudo::Marker)), Err(DomError::Missing));
        assert!(PropertySet::parse("width\nbogus").is_err());
        Ok(())
    }

    #[test]
    fn repeated_attr_content_is_bounded() -> PeerResult<()> {
        let mut dom = Dom::default();
        let long = "x".repeat(500_000);
        let div = element(&mut dom, 0, "div", &[("title", &long)])?;
        let mut s = Sheet::parse(&format!(
            "div::before {{ content: {} }}",
            "attr(title) ".repeat(10_000)
        ))?;
        let mut out = Vec::new();
        let set = PropertySet::parse("content")?;
        s.styles(&dom, div, Some(Pseudo::Before), &set, &mut out)?;
        assert!((8_000..65_536).contains(&out.len()), "{}", out.len());
        Ok(())
    }

    #[test]
    fn pseudo_elements_are_valid_only_on_the_subject() {
        for ok in [
            "a::before",
            "a:AFTER",
            "::-webkit-scrollbar",
            "ul > li::marker",
        ] {
            assert!(Selector::parse(ok).is_ok(), "{ok}");
        }
        for bad in ["a::before b", ":not(::before)", "a::bogus", "a:before-x"] {
            assert!(Selector::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn list_selectors_index_under_each_alternative() -> PeerResult<()> {
        let keys = |s: &str| -> PeerResult<Vec<String>> {
            let mut out = Vec::new();
            Selector::parse(s)?.index_keys(&mut out);
            Ok(out)
        };
        assert_eq!(keys("div :is(h1, .x, #y)")?, ["h1", ".x", "#y"]);
        assert_eq!(keys(":is(h1, [z])")?, ["*"]);
        assert_eq!(keys(":link")?, ["a", "area"]);
        assert_eq!(keys("*.k")?, [".k"]);
        Ok(())
    }

    #[test]
    fn get_pseudo_returns_pseudo_element_styles_and_inherits() -> PeerResult<()> {
        let mut dom = Dom::default();
        let a = dom.create(NodeKind::Element, Namespace::Html, "a")?;
        let mut s = Sheet::parse(
            "a { color: rgb(1, 2, 3); } a::before { content: \"hi\"; color: rgb(9, 8, 7); }",
        )?;
        assert_eq!(s.get(&dom, a, "color")?, "rgb(1, 2, 3)");
        assert_eq!(
            s.get_pseudo(&dom, a, Pseudo::Before, "color")?,
            "rgb(9, 8, 7)"
        );
        assert_eq!(s.get_pseudo(&dom, a, Pseudo::Before, "content")?, "\"hi\"");
        // Unstyled `::after` inherits `color` from the originating element and has initial `content: normal`.
        assert_eq!(
            s.get_pseudo(&dom, a, Pseudo::After, "color")?,
            "rgb(1, 2, 3)"
        );
        assert_eq!(s.get_pseudo(&dom, a, Pseudo::After, "content")?, "normal");
        Ok(())
    }
}
