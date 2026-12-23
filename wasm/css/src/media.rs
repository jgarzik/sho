//! Evaluation of `@media`, `@container`, and `@supports` conditions.

use sho_gfx::calc::{Calc, Units};

use crate::boundary;
use crate::properties::lookup_property;
use crate::selector::Selector;
use crate::shorthand::{alias, expand, longhands};
use crate::split_top_level;
use crate::value::is_valid;

const MAX_DEPTH: u8 = 16;

/// Query container dimensions in CSS pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Env {
    pub width: f64,
    pub height: f64,
}

/// Evaluates a conditional at-rule header such as `@media (width > 40em)`.
pub(crate) fn applies(header: &str, viewport: Env, container: Env) -> bool {
    if let Some(cond) = header.strip_prefix("@supports") {
        return condition(cond, 0, &supports).unwrap_or(false);
    }
    if let Some(cond) = header.strip_prefix("@container") {
        // An optional container name precedes the query.
        let query = cond.find('(').map_or("", |i| &cond[i..]);
        let query = if cond.trim_start().starts_with("not") {
            cond
        } else {
            query
        };
        return condition(query, 0, &|f| feature(f, container)).unwrap_or(false);
    }
    header.strip_prefix("@media").is_some_and(|list| {
        list.trim().is_empty()
            || split_top_level(list, ',').any(|q| media_query(q, viewport).unwrap_or(false))
    })
}

/// Strips a leading keyword followed by a space or parenthesis.
fn keyword<'a>(s: &'a str, word: &str) -> Option<&'a str> {
    let head = s.get(..word.len())?;
    let tail = &s[word.len()..];
    (head.eq_ignore_ascii_case(word)
        && (tail.is_empty() || tail.starts_with(|c: char| c.is_ascii_whitespace() || c == '(')))
    .then(|| tail.trim_start())
}

/// Evaluates one media query, or returns `None` if it is malformed.
fn media_query(query: &str, env: Env) -> Option<bool> {
    let q = query.trim();
    let test = |f: &str| feature(f, env);
    let (negate, rest) = match keyword(q, "not") {
        Some(rest) if !rest.starts_with('(') => (true, rest),
        _ => (false, keyword(q, "only").unwrap_or(q)),
    };
    if rest.is_empty() {
        return None;
    }
    if rest.starts_with('(') || keyword(rest, "not").is_some() {
        return condition(rest, 0, &test);
    }
    let end = rest
        .find(|c: char| c.is_ascii_whitespace() || c == '(')
        .unwrap_or(rest.len());
    let kind = matches!(rest[..end].to_ascii_lowercase().as_str(), "screen" | "all");
    let tail = rest[end..].trim();
    let ok = if tail.is_empty() {
        kind
    } else {
        kind & condition(keyword(tail, "and")?, 0, &test)?
    };
    Some(ok != negate)
}

/// Evaluates `not`, `and`, and `or` over parenthesized groups, calling `leaf`
/// on the text of each innermost test.
fn condition(s: &str, depth: u8, leaf: &dyn Fn(&str) -> Option<bool>) -> Option<bool> {
    if depth > MAX_DEPTH {
        return None;
    }
    let s = s.trim();
    if let Some(rest) = keyword(s, "not") {
        let (v, tail) = group(rest, depth, leaf)?;
        return tail.is_empty().then_some(!v);
    }
    let (mut acc, mut tail) = group(s, depth, leaf)?;
    let mut op = None;
    while !tail.is_empty() {
        let (is_and, rest) = match keyword(tail, "and") {
            Some(rest) => (true, rest),
            None => (false, keyword(tail, "or")?),
        };
        // Mixing `and` with `or` at one level is a syntax error.
        if *op.get_or_insert(is_and) != is_and {
            return None;
        }
        let (v, next) = group(rest, depth, leaf)?;
        acc = if is_and { acc & v } else { acc | v };
        tail = next;
    }
    Some(acc)
}

fn group<'a>(
    s: &'a str,
    depth: u8,
    leaf: &dyn Fn(&str) -> Option<bool>,
) -> Option<(bool, &'a str)> {
    let open = s.find('(')?;
    let name = s[..open].trim();
    let inner = &s[open + 1..];
    let end = boundary(inner, &[')'])?;
    let (body, tail) = (inner[..end].trim(), inner[end + 1..].trim_start());
    if !name.is_empty() {
        // Functional tests such as `selector(...)` go to the leaf whole.
        return Some((leaf(&s[..open + end + 2]).unwrap_or(false), tail));
    }
    let nested = body.starts_with('(') || keyword(body, "not").is_some();
    let v = if nested {
        condition(body, depth + 1, leaf)?
    } else {
        leaf(body).unwrap_or(false)
    };
    Some((v, tail))
}

fn supports(test: &str) -> Option<bool> {
    if let Some(sel) = test.strip_prefix("selector(") {
        return Some(Selector::parse(sel.strip_suffix(')')?).is_ok());
    }
    let (key, value) = test.split_once(':')?;
    let key = key.trim().to_ascii_lowercase();
    let value = value.trim();
    if value.is_empty() {
        return Some(false);
    }
    if key.starts_with("--") {
        return Some(true);
    }
    let key = alias(&key);
    if longhands(key).is_some() {
        return Some(expand(key, value).is_some_and(|v| v.iter().all(|(k, v)| is_valid(k, v))));
    }
    Some(lookup_property(key).is_some() && is_valid(key, value))
}

fn px(s: &str) -> Option<f64> {
    // Relative units in queries use the initial font size.
    let c = Calc::parse(s, &Units::COMPUTED)?;
    (c.is_length() && !c.has_percent()).then(|| c.resolve(0.0))
}

fn ratio(s: &str) -> Option<f64> {
    let (a, b) = s.split_once('/').unwrap_or((s, "1"));
    Some(a.trim().parse::<f64>().ok()? / b.trim().parse::<f64>().ok()?)
}

fn resolution(s: &str) -> Option<f64> {
    let s = s.trim();
    let (num, k) = if let Some(n) = s.strip_suffix("dpi") {
        (n, 96.0)
    } else if let Some(n) = s.strip_suffix("dpcm") {
        (n, 96.0 / 2.54)
    } else {
        (s.strip_suffix("dppx").or_else(|| s.strip_suffix('x'))?, 1.0)
    };
    Some(num.parse::<f64>().ok()? / k)
}

/// Parses one operand of a range feature into its comparable value.
type Operand = fn(&str) -> Option<f64>;

/// Current value of a range feature, with the parser for its operands.
fn ranged(name: &str, env: Env) -> Option<(f64, Operand)> {
    Some(match name {
        "width" | "device-width" | "inline-size" => (env.width, px),
        "height" | "device-height" | "block-size" => (env.height, px),
        "aspect-ratio" | "device-aspect-ratio" => (env.width / env.height, ratio),
        "resolution" => (1.0, resolution),
        "-webkit-device-pixel-ratio" => (1.0, ratio),
        "color" => (8.0, ratio),
        "monochrome" | "color-index" | "grid" => (0.0, ratio),
        _ => return None,
    })
}

fn feature(test: &str, env: Env) -> Option<bool> {
    let test = test.trim().to_ascii_lowercase();
    if test.contains(['<', '>', '=']) {
        return range(&test, env);
    }
    let Some((name, value)) = test.split_once(':') else {
        // A bare feature is true when its value is not zero or `none`.
        return ranged(&test, env)
            .map(|(v, _)| v != 0.0)
            .or_else(|| discrete(&test, None));
    };
    let (name, value) = (name.trim(), value.trim());
    if name == "orientation" {
        let portrait = env.height >= env.width;
        return Some(value == if portrait { "portrait" } else { "landscape" });
    }
    let (base, order) = if let Some(n) = name.strip_prefix("min-") {
        (n.to_owned(), 1)
    } else if let Some(n) = name.strip_prefix("max-") {
        (n.to_owned(), -1)
    } else if let Some(n) = name.strip_prefix("-webkit-min-") {
        (format!("-webkit-{n}"), 1)
    } else {
        (name.to_owned(), 0)
    };
    match ranged(&base, env) {
        Some((have, parse)) => {
            let want = parse(value)?;
            Some(match order {
                1 => have >= want,
                -1 => have <= want,
                _ => (have - want).abs() < 1e-6,
            })
        }
        None => discrete(name, Some(value)),
    }
}

/// Discrete features as a headless desktop browser reports them.
fn discrete(name: &str, value: Option<&str>) -> Option<bool> {
    let have = match name {
        "hover" | "any-hover" => "hover",
        "pointer" | "any-pointer" => "fine",
        "prefers-color-scheme" => "light",
        "prefers-reduced-motion"
        | "prefers-contrast"
        | "prefers-reduced-transparency"
        | "prefers-reduced-data" => "no-preference",
        "scripting" => "enabled",
        "update" => "fast",
        "display-mode" => "browser",
        "color-gamut" => "srgb",
        "forced-colors" | "inverted-colors" => "none",
        "overflow-block" | "overflow-inline" => "scroll",
        _ => return None,
    };
    Some(match value {
        Some(v) => v == have,
        None => !matches!(have, "none" | "no-preference"),
    })
}

/// Evaluates range syntax: `width >= 40em` or `400px < width <= 50em`.
fn range(test: &str, env: Env) -> Option<bool> {
    let mut parts = Vec::new();
    let mut ops = Vec::new();
    let mut rest = test;
    while let Some(i) = rest.find(['<', '>', '=']) {
        let len = 1 + usize::from(rest[i + 1..].starts_with('='));
        parts.push(rest[..i].trim());
        ops.push(&rest[i..i + len]);
        rest = &rest[i + len..];
    }
    parts.push(rest.trim());
    if ops.len() > 2 {
        return None;
    }
    let at = parts.iter().position(|p| ranged(p, env).is_some())?;
    let (have, parse) = ranged(parts[at], env)?;
    let values: Vec<f64> = parts
        .iter()
        .enumerate()
        .map(|(i, p)| if i == at { Some(have) } else { parse(p) })
        .collect::<Option<_>>()?;
    Some(ops.iter().zip(values.windows(2)).all(|(op, v)| match *op {
        "<" => v[0] < v[1],
        "<=" => v[0] <= v[1],
        ">" => v[0] > v[1],
        ">=" => v[0] >= v[1],
        _ => (v[0] - v[1]).abs() < 1e-6,
    }))
}

#[cfg(test)]
mod tests {
    use super::{Env, applies};

    fn check(header: &str) -> bool {
        let env = Env {
            width: 1024.0,
            height: 768.0,
        };
        let container = Env {
            width: 300.0,
            height: 100.0,
        };
        applies(header, env, container)
    }

    #[test]
    fn conditions_follow_media_queries_level_4() {
        for (header, want) in [
            ("@media screen", true),
            ("@media print", false),
            ("@media not print", true),
            ("@media only screen and (min-width: 40em)", true),
            ("@media screen and (max-width: 1023px)", false),
            ("@media (width >= 1024px)", true),
            ("@media (400px < width < 1024px)", false),
            ("@media (min-width: 1px) and (orientation: portrait)", false),
            ("@media (min-width: 1px) or (bogus)", true),
            ("@media not (prefers-color-scheme: dark)", true),
            ("@media ((min-width: 1px) and (hover))", true),
            ("@media print, (min-height: 700px)", true),
            ("@media (min-aspect-ratio: 4/3)", true),
            ("@media (min-resolution: 2dppx)", false),
            ("@media (-webkit-min-device-pixel-ratio: 1.5)", false),
            ("@media (prefers-reduced-motion)", false),
            ("@media speech and (min-width: 1px)", false),
            (
                "@media (min-width: 1px) and (max-width: 2px) or (hover)",
                false,
            ),
            ("@container (max-width: 300px)", true),
            ("@container card (min-width: 301px)", false),
            ("@supports (display: grid) and (not (display: bogus))", true),
            ("@supports (margin: 1px 2px)", true),
            ("@supports (border: 1px bogus red)", false),
            ("@supports selector(a:has(b))", true),
            ("@supports (--x: 1)", true),
            ("@supports (unknown-prop: 1)", false),
        ] {
            assert_eq!(check(header), want, "{header}");
        }
    }

    #[test]
    fn malformed_and_deep_conditions_are_false() {
        for bad in [
            "@media (",
            "@media and",
            "@media (width >)",
            "@supports",
            "@media é(",
        ] {
            assert!(!check(bad), "{bad}");
        }
        let deep = format!("@media {}hover{}", "(".repeat(5000), ")".repeat(5000));
        assert!(!check(&deep));
    }
}
