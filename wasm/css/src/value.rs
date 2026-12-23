//! Declaration validation and computed-value normalization.
//!
//! Validation runs when a declaration is parsed, so an unknown keyword never
//! shadows the supported fallback written before it.

use sho_gfx::calc::{Calc, Units, number, number_len};
use sho_gfx::color::Color;

use crate::boundary;
use crate::sheet::split_whitespace_top_level;
use crate::shorthand::{LINE_STYLES, is_color, is_css_wide};

const MATH: [&str; 5] = ["calc", "min", "max", "clamp", "-webkit-calc"];

/// Accepted keywords for properties whose grammar is a single keyword.
fn keywords(key: &str) -> Option<&'static [&'static str]> {
    Some(match key {
        "display" => &[
            "none",
            "contents",
            "block",
            "inline",
            "inline-block",
            "flow-root",
            "flex",
            "inline-flex",
            "grid",
            "inline-grid",
            "list-item",
            "table",
            "inline-table",
            "table-row",
            "table-cell",
            "table-row-group",
            "table-header-group",
            "table-footer-group",
            "table-column",
            "table-column-group",
            "table-caption",
            "-webkit-box",
            "-webkit-inline-box",
            "-webkit-flex",
            "-webkit-inline-flex",
        ],
        "position" => &[
            "static",
            "relative",
            "absolute",
            "fixed",
            "sticky",
            "-webkit-sticky",
        ],
        "float" => &["none", "left", "right", "inline-start", "inline-end"],
        "clear" => &[
            "none",
            "left",
            "right",
            "both",
            "inline-start",
            "inline-end",
        ],
        "box-sizing" => &["content-box", "border-box"],
        "visibility" => &["visible", "hidden", "collapse"],
        "overflow-x" | "overflow-y" => &["visible", "hidden", "clip", "scroll", "auto", "overlay"],
        "flex-direction" => &["row", "row-reverse", "column", "column-reverse"],
        "flex-wrap" => &["nowrap", "wrap", "wrap-reverse"],
        "direction" => &["ltr", "rtl"],
        "border-collapse" => &["separate", "collapse"],
        "table-layout" => &["auto", "fixed"],
        "caption-side" => &["top", "bottom"],
        "text-transform" => &["none", "uppercase", "lowercase", "capitalize", "full-width"],
        "white-space" => &[
            "normal",
            "pre",
            "nowrap",
            "pre-wrap",
            "pre-line",
            "break-spaces",
        ],
        "word-break" => &["normal", "break-all", "keep-all", "break-word"],
        "overflow-wrap" => &["normal", "break-word", "anywhere"],
        "object-fit" => &["fill", "contain", "cover", "none", "scale-down"],
        "isolation" => &["auto", "isolate"],
        "border-top-style"
        | "border-right-style"
        | "border-bottom-style"
        | "border-left-style"
        | "outline-style" => &LINE_STYLES,
        _ => return None,
    })
}

/// True for properties whose unitless zero is a length.
fn is_length_property(key: &str) -> bool {
    let k = key;
    matches!(
        k,
        "top"
            | "right"
            | "bottom"
            | "left"
            | "width"
            | "height"
            | "flex-basis"
            | "text-indent"
            | "letter-spacing"
            | "word-spacing"
            | "row-gap"
            | "column-gap"
            | "outline-offset"
            | "font-size"
    ) || k.starts_with("margin-")
        || k.starts_with("padding-")
        || k.starts_with("min-")
        || k.starts_with("max-")
        || is_line_width(k)
}

/// True for border and outline widths.
pub(crate) fn is_line_width(key: &str) -> bool {
    key.ends_with("-width") && (key.starts_with("border-") || key == "outline-width")
}

fn length(v: &str) -> Option<Calc> {
    Calc::parse(v, &Units::COMPUTED).filter(Calc::is_length)
}

/// True unless the parsed value is a plain negative length or percentage.
fn non_negative(c: &Calc) -> bool {
    !matches!(c, Calc::Length { px, pct } if *px < 0.0 && pct.is_none() || *px == 0.0 && pct.is_some_and(|p| p < 0.0))
}

fn is_font_size(v: &str) -> bool {
    absolute_font_size(v).is_some()
        || matches!(v, "smaller" | "larger")
        || length(v).is_some_and(|c| non_negative(&c))
}

/// Pixels for `<absolute-size>` keywords at the default 16px medium.
fn absolute_font_size(v: &str) -> Option<f64> {
    Some(match v {
        "xx-small" => 9.0,
        "x-small" => 10.0,
        "small" => 13.0,
        "medium" => 16.0,
        "large" => 18.0,
        "x-large" => 24.0,
        "xx-large" => 32.0,
        "xxx-large" => 48.0,
        _ => return None,
    })
}

/// Checks `value` against the grammar of longhand `key`. Properties without a
/// dedicated grammar accept anything, and their consumers ignore what they do
/// not understand.
pub(crate) fn is_valid(key: &str, value: &str) -> bool {
    if is_css_wide(value) || value.contains("var(") {
        return true;
    }
    let lower = value.trim().to_ascii_lowercase();
    let v = lower.as_str();
    if let Some(list) = keywords(key) {
        return list.contains(&v);
    }
    let plain_number = || match Calc::parse(v, &Units::COMPUTED) {
        Some(Calc::Number(n)) => Some(n),
        _ => None,
    };
    if key == "color" || key.ends_with("-color") {
        return is_color(v);
    }
    match key {
        "opacity" => matches!(
            Calc::parse(v, &Units::COMPUTED),
            Some(
                Calc::Number(_)
                    | Calc::Length {
                        px: 0.0,
                        pct: Some(_)
                    }
            )
        ),
        "flex-grow" | "flex-shrink" => plain_number().is_some_and(|n| n >= 0.0),
        "order" => v.parse::<i32>().is_ok(),
        "z-index" => v == "auto" || v.parse::<i32>().is_ok(),
        "font-size" => is_font_size(v),
        "font-weight" => {
            matches!(v, "normal" | "bold" | "bolder" | "lighter")
                || plain_number().is_some_and(|n| (1.0..=1000.0).contains(&n))
        }
        "line-height" => {
            v == "normal"
                || Calc::parse(v, &Units::COMPUTED)
                    .is_some_and(|c| non_negative(&c) && !matches!(c, Calc::Number(n) if n < 0.0))
        }
        "letter-spacing" | "word-spacing" => v == "normal" || length(v).is_some(),
        "row-gap" | "column-gap" => v == "normal" || length(v).is_some_and(|c| non_negative(&c)),
        "top" | "right" | "bottom" | "left" => v == "auto" || length(v).is_some(),
        "text-indent" => length(v).is_some(),
        "width" | "height" | "min-width" | "min-height" | "max-width" | "max-height"
        | "flex-basis" => {
            matches!(
                v,
                "max-content"
                    | "min-content"
                    | "fit-content"
                    | "stretch"
                    | "-webkit-fill-available"
                    | "-moz-fit-content"
            ) || v
                == if key.starts_with("max-") {
                    "none"
                } else {
                    "auto"
                }
                || key == "flex-basis" && v == "content"
                || length(v).is_some_and(|c| non_negative(&c))
        }
        _ if is_line_width(key) => {
            matches!(v, "thin" | "medium" | "thick")
                || length(v).is_some_and(|c| non_negative(&c) && !c.has_percent())
        }
        _ if key.starts_with("margin-") => v == "auto" || length(v).is_some(),
        _ if key.starts_with("padding-") => length(v).is_some_and(|c| non_negative(&c)),
        _ if key.ends_with("-radius") => {
            let parts = split_whitespace_top_level(v);
            (1..=2).contains(&parts.len())
                && parts
                    .iter()
                    .all(|p| length(p).is_some_and(|c| non_negative(&c)))
        }
        _ => true,
    }
}

/// Folds every length and math function inside `value` to pixels, leaving
/// strings, `url()`, identifiers, and unknown units untouched.
/// Properties whose identifiers are names chosen by the author.
fn keeps_case(key: &str) -> bool {
    key.starts_with("--")
        || matches!(
            key,
            "grid-area"
                | "grid-row-start"
                | "grid-row-end"
                | "grid-column-start"
                | "grid-column-end"
                | "animation-name"
                | "counter-reset"
                | "counter-increment"
                | "counter-set"
                | "container-name"
                | "view-transition-name"
                | "will-change"
        )
}

/// Rewrites absolute and font-relative lengths in `value` to pixels. With
/// `fold`, keywords, function names, and units also become lower case, which
/// CSS treats as the same; strings, URLs, and `[line names]` never change.
fn resolve_units(value: &str, units: &Units, fold: bool) -> String {
    let mut out = String::with_capacity(value.len());
    let mut rest = value;
    while let Some(c) = rest.chars().next() {
        let token_len = match c {
            '"' | '\'' => string_len(rest, c),
            '[' => rest.find(']').map_or(rest.len(), |end| end + 1),
            '#' => 1 + ident_len(&rest[1..]),
            _ if c.is_alphabetic() || c == '_' || c == '-' && number_len(rest) == 0 => {
                let n = ident_len(rest).max(c.len_utf8());
                let name = rest[..n].to_ascii_lowercase();
                let group = rest[n..]
                    .strip_prefix('(')
                    .and_then(|r| boundary(r, &[')']))
                    .map(|end| n + end + 2);
                match group {
                    Some(len) if name == "url" => {
                        out.push_str(&rest[..len]);
                        rest = &rest[len..];
                        continue;
                    }
                    Some(len) if MATH.contains(&name.as_str()) => {
                        match Calc::parse(&rest[..len], units) {
                            Some(v) => out.push_str(&v.to_css()),
                            None => out.push_str(&rest[..len]),
                        }
                        rest = &rest[len..];
                        continue;
                    }
                    _ => n,
                }
            }
            _ => {
                let n = number_len(rest);
                let unit = ident_len(&rest[n..]);
                let scale = units.px(&rest[n..n + unit].to_ascii_lowercase());
                if let (true, Some(k), Ok(v)) = (n > 0, scale, rest[..n].parse::<f64>()) {
                    out.push_str(&number(v * k));
                    out.push_str("px");
                    rest = &rest[n + unit..];
                    continue;
                }
                (n + if n > 0 { unit } else { 0 }).max(c.len_utf8())
            }
        };
        let token = &rest[..token_len];
        if fold && !matches!(c, '"' | '\'' | '[') {
            out.push_str(&token.to_ascii_lowercase());
        } else {
            out.push_str(token);
        }
        rest = &rest[token_len..];
    }
    out
}

fn ident_len(s: &str) -> usize {
    s.find(|c: char| !(c.is_alphanumeric() || matches!(c, '-' | '_') || !c.is_ascii()))
        .unwrap_or(s.len())
}

fn string_len(s: &str, quote: char) -> usize {
    let mut escape = false;
    for (i, c) in s.char_indices().skip(1) {
        if escape {
            escape = false;
        } else if c == '\\' {
            escape = true;
        } else if c == quote {
            return i + 1;
        }
    }
    s.len()
}

/// Computes `font-size` against the parent size. The flag is true when the
/// result no longer depends on the default font size.
pub(crate) fn font_size(value: &str, units: &Units) -> Option<(f64, bool)> {
    let v = value.trim().to_ascii_lowercase();
    if let Some(px) = absolute_font_size(&v) {
        return Some((px, false));
    }
    match v.as_str() {
        "smaller" => return Some((units.em / 1.2, false)),
        "larger" => return Some((units.em * 1.2, false)),
        _ => {}
    }
    let c = Calc::parse(&v, units).filter(Calc::is_length)?;
    let relative = c.has_percent() || v.contains("em") || v.contains("ex") || v.contains("ch");
    Some((c.resolve(units.em).max(0.0), !relative))
}

/// Computes the cascaded `value` of longhand `key` (other than `font-size`).
pub(crate) fn compute(key: &str, value: &str, units: &Units, parent_weight: f64) -> String {
    let v = value.trim();
    if key == "color" || key.ends_with("-color") {
        let lower = v.to_ascii_lowercase();
        // CSSOM keeps modern color spaces in their specified notation.
        let modern = ["lab(", "lch(", "oklab(", "oklch(", "color("];
        return match Color::parse(&lower) {
            Some(c) if !modern.iter().any(|m| lower.starts_with(m)) => c.to_css(),
            _ => lower,
        };
    }
    if keywords(key).is_some() {
        return match v.to_ascii_lowercase().as_str() {
            "-webkit-flex" => "flex".to_owned(),
            "-webkit-inline-flex" => "inline-flex".to_owned(),
            "-webkit-sticky" => "sticky".to_owned(),
            other => other.to_owned(),
        };
    }
    match key {
        "font-family" | "content" => return v.to_owned(),
        "font-weight" => {
            let w = match v.to_ascii_lowercase().as_str() {
                "normal" => 400.0,
                "bold" => 700.0,
                "bolder" if parent_weight < 350.0 => 400.0,
                "bolder" if parent_weight < 550.0 => 700.0,
                "bolder" => parent_weight.max(900.0),
                "lighter" if parent_weight < 550.0 => parent_weight.min(100.0),
                "lighter" if parent_weight < 750.0 => 400.0,
                "lighter" => 700.0,
                other => other.parse().unwrap_or(400.0),
            };
            return number(w);
        }
        "opacity" => {
            if let Some(c) = Calc::parse(v, units) {
                return number(c.resolve(1.0).clamp(0.0, 1.0));
            }
        }
        // A percentage line height computes against the element's own font.
        "line-height" => match Calc::parse(v, units) {
            Some(Calc::Number(n)) => return number(n),
            Some(c) => return format!("{}px", number(c.resolve(units.em))),
            None => {}
        },
        _ => {}
    }
    if is_line_width(key) {
        match v.to_ascii_lowercase().as_str() {
            "thin" => return "1px".to_owned(),
            "medium" => return "3px".to_owned(),
            "thick" => return "5px".to_owned(),
            _ => {}
        }
    }
    if is_length_property(key) && matches!(Calc::parse(v, units), Some(Calc::Number(0.0))) {
        return "0px".to_owned();
    }
    resolve_units(v, units, !keeps_case(key))
}

#[cfg(test)]
mod tests {
    use super::{compute, font_size, is_valid};
    use sho_gfx::calc::Units;

    const UNITS: Units = Units {
        em: 20.0,
        rem: 10.0,
        viewport: (1000.0, 500.0),
    };

    #[test]
    fn invalid_values_are_detected_per_property() {
        for (key, good, bad) in [
            ("display", "grid", "bogus"),
            ("width", "-webkit-fill-available", "-5px"),
            ("max-width", "none", "auto"),
            ("margin-left", "-5px", "none"),
            ("padding-left", "5%", "auto"),
            ("color", "oklch(50% 0.1 20)", "bluish"),
            ("opacity", "50%", "NaN"),
            ("flex-grow", "0.5", "-1"),
            ("z-index", "-3", "1.5"),
            ("border-top-width", "thin", "5%"),
            ("line-height", "1.2", "-1"),
            ("border-top-left-radius", "1px 2%", "1px 2px 3px"),
        ] {
            assert!(is_valid(key, good), "{key}: {good}");
            assert!(!is_valid(key, bad), "{key}: {bad}");
            assert!(is_valid(key, "inherit") && is_valid(key, "var(--x)"));
        }
    }

    #[test]
    fn computed_values_fold_units_everywhere() {
        for (key, value, want) in [
            ("margin-top", "0", "0px"),
            ("width", "calc(100% - 1EM)", "calc(100% - 20px)"),
            ("line-height", "150%", "30px"),
            ("line-height", "1.5", "1.5"),
            (
                "grid-template-columns",
                "minmax(1em, 1fr) [a1em] 2rem",
                "minmax(20px, 1fr) [a1em] 20px",
            ),
            (
                "transform",
                "translate(-50%, 1em) rotate(45deg)",
                "translate(-50%, 20px) rotate(45deg)",
            ),
            (
                "background-image",
                "url(1em.png), linear-gradient(#1e1 1em, red)",
                "url(1em.png), linear-gradient(#1e1 20px, red)",
            ),
            ("content", "\"1em\"", "\"1em\""),
            ("border-top-width", "thick", "5px"),
            ("font-weight", "bolder", "700"),
            ("box-shadow", "0 .1em 2px é", "0 2px 2px é"),
            ("color", "HSL(0 100% 50%)", "rgb(255, 0, 0)"),
            ("color", "oklch(0.5 0.1 20)", "oklch(0.5 0.1 20)"),
        ] {
            assert_eq!(compute(key, value, &UNITS, 400.0), want, "{key}: {value}");
        }
    }

    #[test]
    fn keywords_compute_to_lower_case_and_names_keep_theirs() {
        for (key, value, want) in [
            ("text-align", "CENTER", "center"),
            ("font-style", "Normal", "normal"),
            (
                "text-decoration-line",
                "UNDERLINE Overline",
                "underline overline",
            ),
            ("justify-content", "Space-Between", "space-between"),
            ("vertical-align", "MIDDLE", "middle"),
            ("list-style-type", "NONE", "none"),
            ("width", "MAX-CONTENT", "max-content"),
            ("width", "CALC(1PX + 1EM)", "21px"),
            ("border-top-width", "THIN", "1px"),
            (
                "transform",
                "ROTATE(90DEG) Scale(2)",
                "rotate(90deg) scale(2)",
            ),
            ("box-shadow", "1PX 2px #ABC INSET", "1px 2px #abc inset"),
            (
                "grid-template-columns",
                "[Main] 1FR REPEAT(2, [Side] AUTO)",
                "[Main] 1fr repeat(2, [Side] auto)",
            ),
            ("background-image", "URL(Pic.PNG)", "URL(Pic.PNG)"),
            (
                "background-image",
                "Linear-Gradient(To Right, RED, Blue)",
                "linear-gradient(to right, red, blue)",
            ),
            // Author-chosen names are case-sensitive.
            ("grid-row-start", "Main", "Main"),
            ("font-family", "Liberation Sans", "Liberation Sans"),
            ("content", "\"Ab\" Attr(Title)", "\"Ab\" Attr(Title)"),
            ("quotes", "\"A\" \"B\"", "\"A\" \"B\""),
        ] {
            assert_eq!(compute(key, value, &UNITS, 400.0), want, "{key}: {value}");
        }
    }

    #[test]
    fn font_sizes_track_dependence_on_the_default() {
        assert_eq!(font_size("large", &UNITS), Some((18.0, false)));
        assert_eq!(font_size("150%", &UNITS), Some((30.0, false)));
        assert_eq!(font_size("12px", &UNITS), Some((12.0, true)));
        assert_eq!(font_size("-1px", &UNITS), Some((0.0, true)));
        assert_eq!(font_size("bogus", &UNITS), None);
    }
}
