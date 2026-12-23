//! Parsers for list-valued properties: backgrounds, shadows, and transforms.

use std::collections::HashMap;

use sho_gfx::calc::{Calc, Units, number_len};
use sho_gfx::color::Color;
use sho_gfx::geom::Affine;

use crate::unit::Au;

/// Most layers, shadows, or color stops kept from one declaration.
const MAX_ITEMS: usize = 32;

fn length(s: &str) -> Option<Calc> {
    Calc::parse(s, &Units::COMPUTED).filter(Calc::is_length)
}

/// Splits at top-level occurrences of `is_sep`, dropping empty pieces.
fn split(s: &str, is_sep: impl Fn(char) -> bool) -> Vec<&str> {
    let (mut out, mut depth, mut start) = (Vec::new(), 0usize, 0usize);
    let mut quote = None;
    for (i, c) in s.char_indices() {
        match (quote, c) {
            (Some(q), _) => {
                if c == q {
                    quote = None;
                }
            }
            (None, '"' | '\'') => quote = Some(c),
            (None, '(') => depth += 1,
            (None, ')') => depth = depth.saturating_sub(1),
            _ if depth == 0 && is_sep(c) => {
                out.push(s[start..i].trim());
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    out.push(s[start..].trim());
    out.retain(|p| !p.is_empty());
    out
}

/// Splits on top-level whitespace.
pub fn split_ws(s: &str) -> Vec<&str> {
    split(s, |c| c.is_ascii_whitespace())
}

/// Splits on top-level commas.
pub fn split_commas(s: &str) -> Vec<&str> {
    split(s, |c| c == ',')
}

/// Angle in radians.
fn angle(s: &str) -> Option<f64> {
    let n = number_len(s);
    let v: f64 = s[..n].parse().ok()?;
    Some(match &s[n..] {
        "deg" => v.to_radians(),
        "rad" => v,
        "grad" => (v * 0.9).to_radians(),
        "turn" => v * std::f64::consts::TAU,
        "" if v == 0.0 => 0.0,
        _ => return None,
    })
}

/// One transform function; percentages resolve against the border box.
#[derive(Clone, Debug, PartialEq)]
pub enum TransformOp {
    Translate(Calc, Calc),
    Matrix(Affine),
}

/// Parses a transform list. 3D functions keep their 2D effect.
pub fn parse_transform(s: &str) -> Vec<TransformOp> {
    let mut out = Vec::new();
    for f in split_ws(s).into_iter().take(MAX_ITEMS) {
        let Some((name, args)) = f.strip_suffix(')').and_then(|f| f.split_once('(')) else {
            return Vec::new();
        };
        let args = split_commas(args);
        let num = |i: usize| args.get(i).and_then(|a| a.parse::<f64>().ok());
        let len = |i: usize| args.get(i).and_then(|a| length(a));
        let ang = |i: usize| args.get(i).and_then(|a| angle(a));
        // A number too large for `f32` invalidates the function.
        let matrix = |m: [f64; 6]| {
            let m = m.map(|v| v as f32);
            (m.iter().all(|v| v.is_finite())).then_some(TransformOp::Matrix(Affine(m)))
        };
        let op = match name.to_ascii_lowercase().as_str() {
            "translate" | "translate3d" => {
                len(0).map(|x| TransformOp::Translate(x, len(1).unwrap_or(Calc::ZERO)))
            }
            "translatex" => len(0).map(|x| TransformOp::Translate(x, Calc::ZERO)),
            "translatey" => len(0).map(|y| TransformOp::Translate(Calc::ZERO, y)),
            "scale" | "scale3d" => {
                num(0).and_then(|x| matrix([x, 0.0, 0.0, num(1).unwrap_or(x), 0.0, 0.0]))
            }
            "scalex" => num(0).and_then(|x| matrix([x, 0.0, 0.0, 1.0, 0.0, 0.0])),
            "scaley" => num(0).and_then(|y| matrix([1.0, 0.0, 0.0, y, 0.0, 0.0])),
            "rotate" | "rotatez" => ang(0).and_then(|a| {
                let (s, c) = a.sin_cos();
                matrix([c, s, -s, c, 0.0, 0.0])
            }),
            "skew" => ang(0)
                .and_then(|x| matrix([1.0, ang(1).unwrap_or(0.0).tan(), x.tan(), 1.0, 0.0, 0.0])),
            "skewx" => ang(0).and_then(|x| matrix([1.0, 0.0, x.tan(), 1.0, 0.0, 0.0])),
            "skewy" => ang(0).and_then(|y| matrix([1.0, y.tan(), 0.0, 1.0, 0.0, 0.0])),
            "matrix" => (|| matrix([num(0)?, num(1)?, num(2)?, num(3)?, num(4)?, num(5)?]))(),
            "matrix3d" => (|| matrix([num(0)?, num(1)?, num(4)?, num(5)?, num(12)?, num(13)?]))(),
            "translatez" | "scalez" | "rotatex" | "rotatey" | "rotate3d" | "perspective" => {
                matrix(Affine::IDENTITY.0.map(f64::from))
            }
            _ => None,
        };
        // One invalid function invalidates the whole list.
        let Some(op) = op else { return Vec::new() };
        out.push(op);
    }
    out
}

/// Parses `<position>` into x and y offsets, resolving keywords.
pub fn parse_origin(s: &str) -> Option<[Calc; 2]> {
    let pct = |p: f64| Calc::Length {
        px: 0.0,
        pct: Some(p),
    };
    let mut axes = [None, None];
    let tokens = split_ws(s);
    let mut i = 0;
    while let Some(t) = tokens.get(i) {
        i += 1;
        let (axis, base) = match *t {
            "left" => (0, 0.0),
            "right" => (0, 100.0),
            "top" => (1, 0.0),
            "bottom" => (1, 100.0),
            "center" => (usize::from(axes[0].is_some()), 50.0),
            _ => {
                let axis = usize::from(axes[0].is_some());
                if axes[axis].is_none() {
                    axes[axis] = Some(length(t)?);
                }
                continue;
            }
        };
        // `right 10px`: an offset inward from the named edge.
        let offset = if tokens.len() > 2 {
            tokens.get(i).and_then(|t| length(t))
        } else {
            None
        };
        let value = match offset {
            Some(Calc::Length { px, pct: p }) if base != 50.0 => {
                i += 1;
                let k = if base == 0.0 { 1.0 } else { -1.0 };
                Calc::Length {
                    px: px * k,
                    pct: Some(base + p.unwrap_or(0.0) * k),
                }
            }
            _ => pct(base),
        };
        if axis == 0 && axes[0].is_some() {
            // `top left` order: the first token was vertical.
            axes[1] = axes[0].take();
        }
        axes[axis] = Some(value);
    }
    let [x, y] = axes;
    Some([x.unwrap_or(pct(50.0)), y.unwrap_or(pct(50.0))])
}

/// One `box-shadow` or `text-shadow` layer in pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Shadow {
    pub x: f32,
    pub y: f32,
    pub blur: f32,
    pub spread: f32,
    pub inset: bool,
    /// `None` means `currentcolor`.
    pub color: Option<Color>,
}

pub fn parse_shadows(s: &str) -> Vec<Shadow> {
    let mut out = Vec::new();
    for layer in split_commas(s).into_iter().take(MAX_ITEMS) {
        let (mut nums, mut inset, mut color) = (Vec::new(), false, None);
        for t in split_ws(layer) {
            if t == "inset" {
                inset = true;
            } else if let Some(c) = length(t) {
                // Through `Au` to bound what a page can ask for.
                nums.push(Au::from_px(c.resolve(0.0)).to_f32());
            } else {
                color = Color::parse(t);
            }
        }
        if let [x, y, rest @ ..] = &nums[..] {
            out.push(Shadow {
                x: *x,
                y: *y,
                blur: rest.first().map_or(0.0, |b| b.max(0.0)),
                spread: rest.get(1).copied().unwrap_or(0.0),
                inset,
                color,
            });
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Direction {
    /// Radians clockwise from up.
    Angle(f64),
    /// Toward a corner: signs of x (right) and y (down).
    Corner(f64, f64),
}

/// `linear-gradient()`; a stop without a position is spaced evenly.
#[derive(Clone, Debug, PartialEq)]
pub struct Gradient {
    pub direction: Direction,
    pub stops: Vec<(Option<Calc>, Color)>,
}

impl Gradient {
    fn parse(s: &str) -> Option<Self> {
        let args = s
            .strip_prefix("linear-gradient(")
            .or_else(|| s.strip_prefix("-webkit-linear-gradient("))?
            .strip_suffix(')')?;
        let mut parts = split_commas(args);
        let first = *parts.first()?;
        let mut direction = Direction::Angle(std::f64::consts::PI);
        if let Some(to) = first.strip_prefix("to ") {
            let has = |w: &str| f64::from(u8::from(to.contains(w)));
            let (x, y) = (has("right") - has("left"), has("bottom") - has("top"));
            direction = match (x, y) {
                (0.0, y) => Direction::Angle(if y < 0.0 { 0.0 } else { std::f64::consts::PI }),
                (x, 0.0) => Direction::Angle(x * std::f64::consts::FRAC_PI_2),
                _ => Direction::Corner(x, y),
            };
            parts.remove(0);
        } else if let Some(a) = angle(first) {
            direction = Direction::Angle(a);
            parts.remove(0);
        }
        let mut stops = Vec::new();
        for p in parts.into_iter().take(MAX_ITEMS) {
            let tokens = split_ws(p);
            // Color hints (a bare position) only shift the midpoint; ignore them.
            let Some(color) = tokens.iter().find_map(|t| Color::parse(t)) else {
                continue;
            };
            let positions: Vec<_> = tokens.iter().filter_map(|t| length(t)).collect();
            if positions.is_empty() {
                stops.push((None, color));
            }
            stops.extend(positions.into_iter().map(|c| (Some(c), color)));
        }
        if let [only] = &stops[..] {
            stops.push(only.clone());
        }
        (stops.len() >= 2).then_some(Self { direction, stops })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Image {
    Url(String),
    Linear(Gradient),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum BackgroundSize {
    #[default]
    Auto,
    Cover,
    Contain,
    Exact(Option<Calc>, Option<Calc>),
}

/// Which box a background is positioned in or clipped to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Area {
    Border,
    Padding,
    Content,
}

/// One background layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Background {
    pub image: Option<Image>,
    pub position: [Calc; 2],
    pub size: BackgroundSize,
    pub repeat: [bool; 2],
    pub origin: Area,
    pub clip: Area,
}

impl Background {
    /// Zips the comma lists of each `background-*` longhand into layers,
    /// topmost first. Returns nothing when no layer matters.
    pub fn parse_layers(props: &HashMap<&str, &str>) -> Vec<Self> {
        if props.is_empty() {
            return Vec::new();
        }
        let list = |name: &str| props.get(name).map_or(Vec::new(), |v| split_commas(v));
        let images = list("background-image");
        let [positions, sizes, repeats, origins, clips] = [
            "background-position",
            "background-size",
            "background-repeat",
            "background-origin",
            "background-clip",
        ]
        .map(list);
        // Shorter lists repeat, as CSS Backgrounds 3 section 2.11 requires.
        let pick = |v: &[&str], i: usize| v.get(i % v.len().max(1)).copied().map(str::to_owned);
        let area = |s: Option<String>, default| match s.as_deref() {
            Some("border-box") => Area::Border,
            Some("padding-box") => Area::Padding,
            Some("content-box") => Area::Content,
            _ => default,
        };
        (0..images.len().clamp(1, MAX_ITEMS))
            .map(|i| {
                let image = images.get(i).and_then(|s| {
                    if let Some(url) = s.strip_prefix("url(").and_then(|u| u.strip_suffix(')')) {
                        let url = url.trim().trim_matches(['"', '\'']);
                        return Some(Image::Url(url.to_owned()));
                    }
                    Gradient::parse(s).map(Image::Linear)
                });
                let repeat = pick(&repeats, i).unwrap_or_else(|| "repeat".to_owned());
                let axes = split_ws(&repeat);
                Self {
                    image,
                    position: pick(&positions, i)
                        .and_then(|s| parse_origin(&s))
                        .unwrap_or([Calc::ZERO, Calc::ZERO]),
                    size: match pick(&sizes, i).as_deref() {
                        None | Some("auto") => BackgroundSize::Auto,
                        Some("cover") => BackgroundSize::Cover,
                        Some("contain") => BackgroundSize::Contain,
                        Some(s) => {
                            let mut axes = split_ws(s).into_iter().map(length);
                            BackgroundSize::Exact(axes.next().flatten(), axes.next().flatten())
                        }
                    },
                    repeat: match axes[..] {
                        ["repeat-x"] => [true, false],
                        ["repeat-y"] => [false, true],
                        [one] => [one != "no-repeat"; 2],
                        [x, y, ..] => [x != "no-repeat", y != "no-repeat"],
                        [] => [true; 2],
                    },
                    origin: area(pick(&origins, i), Area::Padding),
                    clip: area(pick(&clips, i), Area::Border),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::{
        Background, BackgroundSize, Direction, Image, TransformOp, parse_origin, parse_shadows,
        parse_transform,
    };

    fn origin(s: &str) -> Option<(f64, f64)> {
        parse_origin(s).map(|[x, y]| (x.resolve(100.0), y.resolve(200.0)))
    }

    #[test]
    fn positions_accept_every_keyword_order() {
        for (s, want) in [
            ("50% 50%", (50.0, 100.0)),
            ("left", (0.0, 100.0)),
            ("top", (50.0, 0.0)),
            ("top right", (100.0, 0.0)),
            ("right top", (100.0, 0.0)),
            ("10px", (10.0, 100.0)),
            ("center bottom", (50.0, 200.0)),
            ("right 10px bottom 20px", (90.0, 180.0)),
        ] {
            assert_eq!(origin(s), Some(want), "{s}");
        }
        assert_eq!(origin("bogus"), None);
    }

    #[test]
    fn transforms_shadows_and_gradients_parse() {
        let ops = parse_transform("translate(-50%, 4px) rotate(90deg)");
        assert!(matches!(
            ops[..],
            [TransformOp::Translate(..), TransformOp::Matrix(_)]
        ));
        assert!(parse_transform("translate(1px) bogus(2)").is_empty());

        let shadows = parse_shadows("rgba(0, 0, 0, 0.5) 1px 2px 3px 4px, inset 0px 1px");
        assert_eq!(
            (shadows.len(), shadows[0].spread, shadows[1].inset),
            (2, 4.0, true)
        );

        let props = HashMap::from([
            (
                "background-image",
                "linear-gradient(to top left, red, blue 50% 60%), url(\"a,b.png\")",
            ),
            ("background-size", "cover"),
            ("background-repeat", "repeat-x, no-repeat"),
        ]);
        let layers = Background::parse_layers(&props);
        let Some(Image::Linear(g)) = &layers[0].image else {
            panic!("gradient expected");
        };
        assert_eq!(
            (g.direction, g.stops.len()),
            (Direction::Corner(-1.0, -1.0), 3)
        );
        assert_eq!(layers[1].image, Some(Image::Url("a,b.png".to_owned())));
        assert_eq!(layers[1].size, BackgroundSize::Cover);
        assert_eq!(
            (layers[0].repeat, layers[1].repeat),
            ([true, false], [false, false])
        );
    }
}
