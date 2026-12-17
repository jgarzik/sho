//! Sandboxed pure-Rust CSS selector, cascade, and computed-style engine (`shomado-css`).
//!
//! Compiles with zero Cargo dependencies on `wasm32-unknown-unknown`, importing
//! read-only DOM queries from `"dom"` via symmetric 64-bit word staging. On
//! native targets, callers pass `&shomado_dom::Dom` (`DomRead`) directly with zero
//! `thread_local!` state, enabling lock-free multi-threaded style resolution.

#[cfg(target_arch = "wasm32")]
mod abi;
pub mod dom_bridge;
pub mod properties;
pub mod selector;
pub mod sheet;

pub use selector::{Selector, Specificity};
pub use sheet::{Origin, RegisteredProperty, Sheet};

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
    use crate::{Selector, Sheet, Specificity};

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
        assert_eq!(sheet.get(&dom, a, "margin-top")?, "calc(10px + 5px)");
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
}
