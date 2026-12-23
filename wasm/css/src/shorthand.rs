//! Shorthand expansion, legacy aliases, and logical-to-physical mapping.

use sho_gfx::calc::{Calc, Units};
use sho_gfx::color::Color;

use crate::sheet::split_whitespace_top_level;
use crate::{boundary, split_top_level};

type Pairs = Vec<(&'static str, String)>;

pub(crate) const LINE_STYLES: [&str; 10] = [
    "none", "hidden", "solid", "dashed", "dotted", "double", "groove", "ridge", "inset", "outset",
];

pub(crate) fn is_css_wide(v: &str) -> bool {
    ["inherit", "initial", "unset", "revert", "revert-layer"]
        .iter()
        .any(|w| v.eq_ignore_ascii_case(w))
}

/// Maps vendor-prefixed and legacy names to the standard property.
pub(crate) fn alias(key: &str) -> &str {
    match key {
        "word-wrap" => "overflow-wrap",
        "grid-gap" => "gap",
        "grid-row-gap" => "row-gap",
        "grid-column-gap" => "column-gap",
        "-webkit-align-content"
        | "-webkit-align-items"
        | "-webkit-align-self"
        | "-webkit-appearance"
        | "-webkit-background-clip"
        | "-webkit-background-size"
        | "-webkit-border-radius"
        | "-webkit-box-shadow"
        | "-webkit-box-sizing"
        | "-webkit-filter"
        | "-webkit-flex"
        | "-webkit-flex-basis"
        | "-webkit-flex-direction"
        | "-webkit-flex-flow"
        | "-webkit-flex-grow"
        | "-webkit-flex-shrink"
        | "-webkit-flex-wrap"
        | "-webkit-justify-content"
        | "-webkit-order"
        | "-webkit-transform"
        | "-webkit-transform-origin"
        | "-webkit-user-select" => &key["-webkit-".len()..],
        _ => key,
    }
}

/// Flow-relative longhand, then its physical name in left-to-right and
/// right-to-left horizontal text.
const LOGICAL: [(&str, &str, &str); 34] = [
    ("margin-block-start", "margin-top", "margin-top"),
    ("margin-block-end", "margin-bottom", "margin-bottom"),
    ("margin-inline-start", "margin-left", "margin-right"),
    ("margin-inline-end", "margin-right", "margin-left"),
    ("padding-block-start", "padding-top", "padding-top"),
    ("padding-block-end", "padding-bottom", "padding-bottom"),
    ("padding-inline-start", "padding-left", "padding-right"),
    ("padding-inline-end", "padding-right", "padding-left"),
    ("inset-block-start", "top", "top"),
    ("inset-block-end", "bottom", "bottom"),
    ("inset-inline-start", "left", "right"),
    ("inset-inline-end", "right", "left"),
    (
        "border-block-start-width",
        "border-top-width",
        "border-top-width",
    ),
    (
        "border-block-end-width",
        "border-bottom-width",
        "border-bottom-width",
    ),
    (
        "border-inline-start-width",
        "border-left-width",
        "border-right-width",
    ),
    (
        "border-inline-end-width",
        "border-right-width",
        "border-left-width",
    ),
    (
        "border-block-start-style",
        "border-top-style",
        "border-top-style",
    ),
    (
        "border-block-end-style",
        "border-bottom-style",
        "border-bottom-style",
    ),
    (
        "border-inline-start-style",
        "border-left-style",
        "border-right-style",
    ),
    (
        "border-inline-end-style",
        "border-right-style",
        "border-left-style",
    ),
    (
        "border-block-start-color",
        "border-top-color",
        "border-top-color",
    ),
    (
        "border-block-end-color",
        "border-bottom-color",
        "border-bottom-color",
    ),
    (
        "border-inline-start-color",
        "border-left-color",
        "border-right-color",
    ),
    (
        "border-inline-end-color",
        "border-right-color",
        "border-left-color",
    ),
    (
        "border-start-start-radius",
        "border-top-left-radius",
        "border-top-right-radius",
    ),
    (
        "border-start-end-radius",
        "border-top-right-radius",
        "border-top-left-radius",
    ),
    (
        "border-end-start-radius",
        "border-bottom-left-radius",
        "border-bottom-right-radius",
    ),
    (
        "border-end-end-radius",
        "border-bottom-right-radius",
        "border-bottom-left-radius",
    ),
    ("inline-size", "width", "width"),
    ("block-size", "height", "height"),
    ("min-inline-size", "min-width", "min-width"),
    ("min-block-size", "min-height", "min-height"),
    ("max-inline-size", "max-width", "max-width"),
    ("max-block-size", "max-height", "max-height"),
];

/// Maps a flow-relative longhand to its physical property for horizontal
/// writing modes. Physical names pass through.
pub fn physical(key: &str, rtl: bool) -> &str {
    if !["block", "inline", "start", "end"]
        .iter()
        .any(|w| key.contains(w))
    {
        return key;
    }
    LOGICAL
        .iter()
        .find(|row| row.0 == key)
        .map_or(key, |row| if rtl { row.2 } else { row.1 })
}

macro_rules! sides {
    ($a:literal, $b:literal) => {
        &[
            concat!($a, "top", $b),
            concat!($a, "right", $b),
            concat!($a, "bottom", $b),
            concat!($a, "left", $b),
        ]
    };
}
macro_rules! line {
    ($a:literal) => {
        &[
            concat!($a, "-width"),
            concat!($a, "-style"),
            concat!($a, "-color"),
        ]
    };
}
macro_rules! pair {
    ($a:literal, $b:literal) => {
        &[concat!($a, "-start", $b), concat!($a, "-end", $b)]
    };
}

/// Longhands reset by `key`, or `None` when `key` is not a shorthand.
pub(crate) fn longhands(key: &str) -> Option<&'static [&'static str]> {
    Some(match key {
        "margin" => sides!("margin-", ""),
        "padding" => sides!("padding-", ""),
        "inset" => &["top", "right", "bottom", "left"],
        "border-width" => sides!("border-", "-width"),
        "border-style" => sides!("border-", "-style"),
        "border-color" => sides!("border-", "-color"),
        "margin-block" => pair!("margin-block", ""),
        "margin-inline" => pair!("margin-inline", ""),
        "padding-block" => pair!("padding-block", ""),
        "padding-inline" => pair!("padding-inline", ""),
        "inset-block" => pair!("inset-block", ""),
        "inset-inline" => pair!("inset-inline", ""),
        "border-block-width" => pair!("border-block", "-width"),
        "border-block-style" => pair!("border-block", "-style"),
        "border-block-color" => pair!("border-block", "-color"),
        "border-inline-width" => pair!("border-inline", "-width"),
        "border-inline-style" => pair!("border-inline", "-style"),
        "border-inline-color" => pair!("border-inline", "-color"),
        "border-top" => line!("border-top"),
        "border-right" => line!("border-right"),
        "border-bottom" => line!("border-bottom"),
        "border-left" => line!("border-left"),
        "border-block-start" => line!("border-block-start"),
        "border-block-end" => line!("border-block-end"),
        "border-inline-start" => line!("border-inline-start"),
        "border-inline-end" => line!("border-inline-end"),
        "outline" => line!("outline"),
        "border" => &[
            "border-top-width",
            "border-top-style",
            "border-top-color",
            "border-right-width",
            "border-right-style",
            "border-right-color",
            "border-bottom-width",
            "border-bottom-style",
            "border-bottom-color",
            "border-left-width",
            "border-left-style",
            "border-left-color",
        ],
        "border-block" => &[
            "border-block-start-width",
            "border-block-start-style",
            "border-block-start-color",
            "border-block-end-width",
            "border-block-end-style",
            "border-block-end-color",
        ],
        "border-inline" => &[
            "border-inline-start-width",
            "border-inline-start-style",
            "border-inline-start-color",
            "border-inline-end-width",
            "border-inline-end-style",
            "border-inline-end-color",
        ],
        "border-radius" => &[
            "border-top-left-radius",
            "border-top-right-radius",
            "border-bottom-right-radius",
            "border-bottom-left-radius",
        ],
        "flex" => &["flex-grow", "flex-shrink", "flex-basis"],
        "flex-flow" => &["flex-direction", "flex-wrap"],
        "gap" => &["row-gap", "column-gap"],
        "overflow" => &["overflow-x", "overflow-y"],
        "place-content" => &["align-content", "justify-content"],
        "place-items" => &["align-items", "justify-items"],
        "place-self" => &["align-self", "justify-self"],
        "grid-row" => &["grid-row-start", "grid-row-end"],
        "grid-column" => &["grid-column-start", "grid-column-end"],
        "grid-area" => &[
            "grid-row-start",
            "grid-column-start",
            "grid-row-end",
            "grid-column-end",
        ],
        "grid-template" => &[
            "grid-template-rows",
            "grid-template-columns",
            "grid-template-areas",
        ],
        "grid" => &[
            "grid-template-rows",
            "grid-template-columns",
            "grid-template-areas",
            "grid-auto-flow",
            "grid-auto-rows",
            "grid-auto-columns",
        ],
        "background" => &[
            "background-color",
            "background-image",
            "background-position",
            "background-size",
            "background-repeat",
            "background-attachment",
            "background-origin",
            "background-clip",
        ],
        "font" => &[
            "font-style",
            "font-variant",
            "font-weight",
            "font-stretch",
            "font-size",
            "line-height",
            "font-family",
        ],
        "list-style" => &["list-style-type", "list-style-position", "list-style-image"],
        "text-decoration" => &[
            "text-decoration-line",
            "text-decoration-style",
            "text-decoration-color",
            "text-decoration-thickness",
        ],
        _ => return None,
    })
}

fn is_length(t: &str) -> bool {
    Calc::parse(t, &Units::COMPUTED).is_some_and(|c| c.is_length())
}

fn is_number(t: &str) -> bool {
    matches!(Calc::parse(t, &Units::COMPUTED), Some(Calc::Number(_)))
}

pub(crate) fn is_color(t: &str) -> bool {
    t.eq_ignore_ascii_case("currentcolor") || Color::parse(t).is_some()
}

fn is_border_width(t: &str) -> bool {
    matches!(t, "thin" | "medium" | "thick") || is_length(t)
}

/// Splits on top-level `/`, returning `None` if there are more than `max` parts.
fn slashes(value: &str, max: usize) -> Option<Vec<&str>> {
    let parts: Vec<_> = split_top_level(value, '/').collect();
    (parts.len() <= max && parts.iter().all(|p| !p.is_empty())).then_some(parts)
}

/// Repeats one to four values around a box in top, right, bottom, left order.
fn around<'a>(parts: &[&'a str]) -> Option<[&'a str; 4]> {
    Some(match *parts {
        [a] => [a; 4],
        [a, b] => [a, b, a, b],
        [a, b, c] => [a, b, c, b],
        [a, b, c, d] => [a, b, c, d],
        _ => return None,
    })
}

/// Splits `width || style || color`, filling omitted parts with initial values.
fn line_parts(value: &str) -> Option<[String; 3]> {
    let (mut width, mut style, mut color) = (None, None, None);
    for t in split_whitespace_top_level(value) {
        let lower = t.to_ascii_lowercase();
        let slot = if style.is_none() && LINE_STYLES.contains(&lower.as_str()) {
            &mut style
        } else if width.is_none() && is_border_width(&lower) {
            &mut width
        } else if color.is_none() && is_color(&lower) {
            &mut color
        } else {
            return None;
        };
        *slot = Some(lower);
    }
    Some([
        width.unwrap_or_else(|| "medium".to_owned()),
        style.unwrap_or_else(|| "none".to_owned()),
        color.unwrap_or_else(|| "currentcolor".to_owned()),
    ])
}

fn flex(value: &str) -> Option<[String; 3]> {
    let lower = value.to_ascii_lowercase();
    let own = |a: &str, b: &str, c: &str| [a.to_owned(), b.to_owned(), c.to_owned()];
    match lower.as_str() {
        "none" => return Some(own("0", "0", "auto")),
        "auto" => return Some(own("1", "1", "auto")),
        _ => {}
    }
    let (mut grow, mut shrink, mut basis) = (None, None, None);
    for t in split_whitespace_top_level(&lower) {
        if is_number(t) && shrink.is_none() && !(grow.is_some() && basis.is_some()) {
            if grow.is_none() {
                grow = Some(t);
            } else {
                shrink = Some(t);
            }
        } else if basis.is_none() {
            basis = Some(t);
        } else {
            return None;
        }
    }
    // Omitting the basis means zero, not auto: `flex: 1` shares all space.
    Some(own(
        grow.unwrap_or("1"),
        shrink.unwrap_or("1"),
        basis.unwrap_or("0%"),
    ))
}

fn font(value: &str) -> Option<Pairs> {
    let (mut style, mut variant, mut weight, mut stretch) = ("normal", "normal", "400", "normal");
    let mut rest = value.trim();
    loop {
        let end = boundary(rest, &[' ', '\t', '\n', '/'])?;
        let token = &rest[..end];
        let lower = token.to_ascii_lowercase();
        match lower.as_str() {
            "normal" => {}
            "italic" | "oblique" => style = token,
            "small-caps" => variant = token,
            "bold" | "bolder" | "lighter" => weight = token,
            "condensed" | "expanded" | "semi-condensed" | "semi-expanded" => stretch = token,
            _ if is_number(token) => weight = token,
            _ => break,
        }
        rest = rest[end..].trim_start();
    }
    let end = boundary(rest, &[' ', '\t', '\n', '/'])?;
    let size = &rest[..end];
    rest = rest[end..].trim_start();
    let mut line_height = "normal";
    if let Some(after) = rest.strip_prefix('/') {
        let after = after.trim_start();
        let end = boundary(after, &[' ', '\t', '\n'])?;
        line_height = &after[..end];
        rest = after[end..].trim_start();
    }
    if rest.is_empty() {
        return None;
    }
    Some(vec![
        ("font-style", style.to_owned()),
        ("font-variant", variant.to_owned()),
        ("font-weight", weight.to_owned()),
        ("font-stretch", stretch.to_owned()),
        ("font-size", size.to_owned()),
        ("line-height", line_height.to_owned()),
        ("font-family", rest.to_owned()),
    ])
}

fn is_image(t: &str) -> bool {
    t.eq_ignore_ascii_case("none")
        || t.split_once('(').is_some_and(|(name, _)| {
            let name = name.to_ascii_lowercase();
            name == "url" || name.ends_with("gradient") || name.ends_with("image-set")
        })
}

fn background(value: &str) -> Option<Pairs> {
    const REPEAT: [&str; 6] = [
        "repeat",
        "no-repeat",
        "repeat-x",
        "repeat-y",
        "space",
        "round",
    ];
    const BOXES: [&str; 4] = ["border-box", "padding-box", "content-box", "text"];
    let mut color = "rgba(0, 0, 0, 0)".to_owned();
    // Image, position, size, repeat, attachment, origin, clip for each layer.
    let mut columns: [Vec<String>; 7] = Default::default();
    let layers: Vec<_> = split_top_level(value, ',').collect();
    for (i, layer) in layers.iter().enumerate() {
        let parts = slashes(layer, 2)?;
        let mut size = Vec::new();
        let mut tokens = split_whitespace_top_level(parts[0]);
        if let Some(after) = parts.get(1) {
            // Up to two size components follow the slash; the rest are normal.
            let mut tail = split_whitespace_top_level(after).into_iter().peekable();
            while let Some(t) = tail.next_if(|t| {
                size.len() < 2 && (matches!(*t, "auto" | "cover" | "contain") || is_length(t))
            }) {
                size.push(t);
            }
            if size.is_empty() {
                return None;
            }
            tokens.extend(tail);
        }
        let (mut image, mut attachment) = ("none", "scroll");
        let (mut position, mut repeat, mut boxes) = (Vec::new(), Vec::new(), Vec::new());
        for t in tokens {
            let lower = t.to_ascii_lowercase();
            let word = lower.as_str();
            if is_image(t) {
                image = t;
            } else if REPEAT.contains(&word) {
                repeat.push(t);
            } else if BOXES.contains(&word) {
                boxes.push(t);
            } else if matches!(word, "scroll" | "fixed" | "local") {
                attachment = t;
            } else if matches!(word, "left" | "right" | "top" | "bottom" | "center") || is_length(t)
            {
                position.push(t);
            } else if i + 1 == layers.len() && is_color(t) {
                t.clone_into(&mut color);
            } else {
                return None;
            }
        }
        let or = |v: &[&str], default: &str| {
            if v.is_empty() {
                default.to_owned()
            } else {
                v.join(" ")
            }
        };
        let row = [
            image.to_owned(),
            or(&position, "0% 0%"),
            or(&size, "auto"),
            or(&repeat, "repeat"),
            attachment.to_owned(),
            boxes.first().unwrap_or(&"padding-box").to_string(),
            boxes.last().unwrap_or(&"border-box").to_string(),
        ];
        for (column, v) in columns.iter_mut().zip(row) {
            column.push(v);
        }
    }
    let mut out = vec![("background-color", color)];
    let names = [
        "background-image",
        "background-position",
        "background-size",
        "background-repeat",
        "background-attachment",
        "background-origin",
        "background-clip",
    ];
    out.extend(names.into_iter().zip(columns.iter().map(|c| c.join(", "))));
    Some(out)
}

/// Splits `<line> [/ <line>]*`, deriving omitted ends as Grid 8.4 requires.
fn grid_lines(value: &str, n: usize) -> Option<Vec<String>> {
    let parts = slashes(value, n)?;
    let ident = |s: &str| {
        !s.eq_ignore_ascii_case("auto")
            && !s.contains(char::is_whitespace)
            && !s.starts_with(|c: char| c.is_ascii_digit() || matches!(c, '-' | '+'))
    };
    let mut out: Vec<String> = parts.iter().map(|s| (*s).to_owned()).collect();
    for i in out.len()..n {
        // A missing end copies the matching start when that start is a name.
        let from = if n == 4 && i >= 2 { i - 2 } else { 0 };
        let v = if ident(&out[from]) {
            out[from].clone()
        } else {
            "auto".to_owned()
        };
        out.push(v);
    }
    Some(out)
}

fn grid_template(value: &str) -> Option<[String; 3]> {
    if value.eq_ignore_ascii_case("none") {
        return Some(["none".to_owned(), "none".to_owned(), "none".to_owned()]);
    }
    let parts = slashes(value, 2)?;
    let columns = parts.get(1).copied().unwrap_or("none").to_owned();
    if !parts[0].contains(['"', '\'']) {
        return (parts.len() == 2).then(|| [parts[0].to_owned(), columns, "none".to_owned()]);
    }
    let (mut rows, mut areas) = (Vec::new(), Vec::new());
    let mut sized = true;
    for t in split_whitespace_top_level(parts[0]) {
        if t.starts_with(['"', '\'']) {
            if !sized {
                rows.push("auto");
            }
            areas.push(t);
            sized = false;
        } else {
            rows.push(t);
            sized |= !t.starts_with('[');
        }
    }
    if !sized {
        rows.push("auto");
    }
    Some([rows.join(" "), columns, areas.join(" ")])
}

fn grid(value: &str) -> Option<[String; 6]> {
    let parts = slashes(value, 2)?;
    let auto = |s: &str| {
        let mut dense = "";
        let mut found = false;
        let mut rest = Vec::new();
        for t in split_whitespace_top_level(s) {
            match t.to_ascii_lowercase().as_str() {
                "auto-flow" => found = true,
                "dense" => dense = " dense",
                _ => rest.push(t),
            }
        }
        let tracks = if rest.is_empty() {
            "auto".to_owned()
        } else {
            rest.join(" ")
        };
        found.then_some((dense, tracks))
    };
    let s = str::to_owned;
    if let [a, b] = parts[..] {
        if let Some((dense, tracks)) = auto(a) {
            let flow = format!("row{dense}");
            return Some([s("none"), s(b), s("none"), flow, tracks, s("auto")]);
        }
        if let Some((dense, tracks)) = auto(b) {
            let flow = format!("column{dense}");
            return Some([s(a), s("none"), s("none"), flow, s("auto"), tracks]);
        }
    }
    let [rows, columns, areas] = grid_template(value)?;
    Some([rows, columns, areas, s("row"), s("auto"), s("auto")])
}

fn text_decoration(value: &str) -> Option<Pairs> {
    let (mut line, mut style, mut color, mut thickness) =
        (Vec::new(), "solid", "currentcolor", "auto");
    for t in split_whitespace_top_level(value) {
        match t.to_ascii_lowercase().as_str() {
            "none" | "underline" | "overline" | "line-through" | "blink" => line.push(t),
            "solid" | "double" | "dotted" | "dashed" | "wavy" => style = t,
            "auto" | "from-font" => thickness = t,
            _ if is_color(t) => color = t,
            _ if is_length(t) => thickness = t,
            _ => return None,
        }
    }
    let line = if line.is_empty() {
        "none".to_owned()
    } else {
        line.join(" ")
    };
    Some(vec![
        ("text-decoration-line", line),
        ("text-decoration-style", style.to_owned()),
        ("text-decoration-color", color.to_owned()),
        ("text-decoration-thickness", thickness.to_owned()),
    ])
}

fn list_style(value: &str) -> Pairs {
    let (mut kind, mut position, mut image) = ("disc", "outside", "none");
    let mut nones = 0;
    for t in split_whitespace_top_level(value) {
        match t.to_ascii_lowercase().as_str() {
            "inside" | "outside" => position = t,
            "none" => nones += 1,
            _ if is_image(t) => image = t,
            _ => kind = t,
        }
    }
    if nones > 0 && kind == "disc" {
        kind = "none";
    }
    vec![
        ("list-style-type", kind.to_owned()),
        ("list-style-position", position.to_owned()),
        ("list-style-image", image.to_owned()),
    ]
}

/// Expands shorthand `key`, or returns `None` if the value is malformed. The
/// caller validates each longhand and handles unresolved `var()`.
pub(crate) fn expand(key: &str, value: &str) -> Option<Pairs> {
    let names = longhands(key)?;
    let value = value.trim();
    if is_css_wide(value) {
        return Some(names.iter().map(|n| (*n, value.to_owned())).collect());
    }
    let zip = |values: Vec<String>| -> Option<Pairs> {
        (values.len() == names.len()).then(|| names.iter().copied().zip(values).collect())
    };
    let tokens = split_whitespace_top_level(value);
    if tokens.is_empty() {
        return None;
    }
    let owned = |v: &[&str]| v.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    match key {
        "margin" | "padding" | "inset" | "border-width" | "border-style" | "border-color" => {
            zip(owned(&around(&tokens)?))
        }
        "border" | "border-block" | "border-inline" => {
            let parts = line_parts(value)?;
            zip((0..names.len()).map(|i| parts[i % 3].clone()).collect())
        }
        "border-radius" => {
            let axes = slashes(value, 2)?;
            let h = around(&split_whitespace_top_level(axes[0]))?;
            let v = match axes.get(1) {
                Some(s) => around(&split_whitespace_top_level(s))?,
                None => h,
            };
            zip((0..4)
                .map(|i| {
                    if h[i] == v[i] {
                        h[i].to_owned()
                    } else {
                        format!("{} {}", h[i], v[i])
                    }
                })
                .collect())
        }
        "flex" => zip(flex(value)?.into()),
        "flex-flow" => {
            let (mut direction, mut wrap) = ("row", "nowrap");
            for t in tokens {
                if t.to_ascii_lowercase().contains("wrap") {
                    wrap = t;
                } else {
                    direction = t;
                }
            }
            zip(owned(&[direction, wrap]))
        }
        "grid-row" | "grid-column" => zip(grid_lines(value, 2)?),
        "grid-area" => zip(grid_lines(value, 4)?),
        "grid-template" => zip(grid_template(value)?.into()),
        "grid" => zip(grid(value)?.into()),
        "background" => background(value),
        "font" => font(value),
        "list-style" => Some(list_style(value)),
        "text-decoration" => text_decoration(value),
        _ if names.len() == 3 => zip(line_parts(value)?.into()),
        _ => match tokens[..] {
            [a] => zip(owned(&[a, a])),
            [a, b] => zip(owned(&[a, b])),
            _ => None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::{LOGICAL, expand, longhands, physical};
    use crate::properties::lookup_property;

    fn get(key: &str, value: &str, longhand: &str) -> String {
        expand(key, value)
            .and_then(|v| v.into_iter().find(|p| p.0 == longhand))
            .map_or("invalid".to_owned(), |p| p.1)
    }

    #[test]
    fn every_longhand_is_a_known_property() {
        for key in [
            "margin",
            "border",
            "border-block",
            "border-inline",
            "outline",
            "border-radius",
            "flex",
            "flex-flow",
            "gap",
            "overflow",
            "place-content",
            "place-items",
            "place-self",
            "grid-area",
            "grid",
            "background",
            "font",
            "list-style",
            "text-decoration",
        ] {
            for name in longhands(key).unwrap() {
                assert!(lookup_property(name).is_some(), "{key}: {name}");
            }
        }
        for (logical, ltr, rtl) in LOGICAL {
            assert_eq!(
                (physical(logical, false), physical(logical, true)),
                (ltr, rtl)
            );
            assert_eq!(lookup_property(logical), lookup_property(ltr));
        }
    }

    #[test]
    fn shorthands_expand_and_reset_omitted_parts() {
        for (key, value, longhand, want) in [
            ("flex", "1", "flex-basis", "0%"),
            ("flex", "2 100px", "flex-basis", "100px"),
            ("flex", "0 0 auto", "flex-shrink", "0"),
            ("flex", "none", "flex-grow", "0"),
            ("border", "red solid", "border-left-width", "medium"),
            (
                "border-top",
                "2px dashed",
                "border-top-color",
                "currentcolor",
            ),
            (
                "border-radius",
                "1px 2px / 3px",
                "border-top-right-radius",
                "2px 3px",
            ),
            (
                "font",
                "italic bold 12px/1.5 \"A B\", serif",
                "font-family",
                "\"A B\", serif",
            ),
            (
                "font",
                "italic bold 12px/1.5 \"A B\", serif",
                "line-height",
                "1.5",
            ),
            ("font", "12px / 2 serif", "font-weight", "400"),
            ("grid-area", "main", "grid-column-end", "main"),
            ("grid-column", "1 / span 2", "grid-column-end", "span 2"),
            ("grid-row", "2", "grid-row-end", "auto"),
            (
                "grid-template",
                "\"a b\" 40px \"c d\" / 1fr 2fr",
                "grid-template-rows",
                "40px auto",
            ),
            (
                "grid",
                "auto-flow dense 10px / 1fr",
                "grid-auto-flow",
                "row dense",
            ),
            (
                "background",
                "url(a/b.png) center / cover no-repeat, #fff",
                "background-size",
                "cover, auto",
            ),
            (
                "background",
                "url(a/b.png) no-repeat, #fff",
                "background-color",
                "#fff",
            ),
            ("gap", "1px", "column-gap", "1px"),
            ("list-style", "none", "list-style-type", "none"),
            (
                "text-decoration",
                "underline red",
                "text-decoration-color",
                "red",
            ),
            ("margin", "inherit", "margin-left", "inherit"),
        ] {
            assert_eq!(get(key, value, longhand), want, "{key}: {value}");
        }
    }

    #[test]
    fn malformed_shorthands_are_rejected_whole() {
        for (key, value) in [
            ("margin", "1px 2px 3px 4px 5px"),
            ("border", "1px solid red blue"),
            ("font", "bold"),
            ("font", "12px"),
            ("background", "bogus"),
            ("grid-area", "a / b / c / d / e"),
            ("flex", "1 1 1px 1px"),
            ("gap", ""),
        ] {
            assert!(expand(key, value).is_none(), "{key}: {value}");
        }
    }
}
