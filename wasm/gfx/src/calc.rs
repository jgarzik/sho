//! CSS numeric values: dimensions, percentages, and math functions.
//!
//! `css` folds every absolute and font-relative unit to pixels at computed-value
//! time and serializes what is left; `layout` parses that text and resolves the
//! remaining percentages against a containing block.

use std::fmt::Write;

const MAX_DEPTH: u8 = 32;

/// Pixels per unit for each relative length unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Units {
    pub em: f64,
    pub rem: f64,
    /// Viewport width and height in pixels.
    pub viewport: (f64, f64),
}

impl Units {
    /// Context for text whose relative units were already resolved.
    pub const COMPUTED: Self = Self {
        em: 16.0,
        rem: 16.0,
        viewport: (0.0, 0.0),
    };

    /// Pixels per `unit`, or `None` for an unknown unit. `ch` and `ex` use the
    /// CSS-specified half-em fallback because no font is available here.
    pub fn px(&self, unit: &str) -> Option<f64> {
        let (vw, vh) = self.viewport;
        Some(match unit {
            "px" => 1.0,
            "em" => self.em,
            "rem" => self.rem,
            "ex" | "ch" => self.em * 0.5,
            "rch" | "rex" => self.rem * 0.5,
            "ic" | "cap" => self.em,
            "lh" => self.em * 1.2,
            "rlh" => self.rem * 1.2,
            "in" => 96.0,
            "cm" => 96.0 / 2.54,
            "mm" => 96.0 / 25.4,
            "q" => 96.0 / 101.6,
            "pt" => 96.0 / 72.0,
            "pc" => 16.0,
            "vw" | "svw" | "lvw" | "dvw" | "vi" | "cqw" | "cqi" => vw / 100.0,
            "vh" | "svh" | "lvh" | "dvh" | "vb" | "cqh" | "cqb" => vh / 100.0,
            "vmin" | "cqmin" => vw.min(vh) / 100.0,
            "vmax" | "cqmax" => vw.max(vh) / 100.0,
            _ => return None,
        })
    }
}

/// Numeric value with relative units already folded to pixels.
#[derive(Clone, Debug, PartialEq)]
pub enum Calc {
    Number(f64),
    /// `px` plus an optional percentage of a basis known only at layout time.
    Length {
        px: f64,
        pct: Option<f64>,
    },
    Min(Vec<Calc>),
    Max(Vec<Calc>),
    Sum(Vec<Calc>),
    Scale(f64, Box<Calc>),
}

impl Calc {
    pub const ZERO: Self = Self::px(0.0);

    /// An absolute length.
    pub const fn px(px: f64) -> Self {
        Self::Length { px, pct: None }
    }

    /// Parses a complete number, dimension, percentage, or math function.
    pub fn parse(s: &str, units: &Units) -> Option<Self> {
        let mut p = Parser {
            s: s.trim(),
            units,
            depth: 0,
        };
        let v = p.value()?;
        p.s.trim().is_empty().then_some(v)
    }

    /// True for any value that is, or resolves to, a length.
    pub fn is_length(&self) -> bool {
        match self {
            Self::Number(n) => *n == 0.0,
            Self::Length { .. } => true,
            Self::Min(v) | Self::Max(v) | Self::Sum(v) => v.iter().all(Self::is_length),
            Self::Scale(_, v) => v.is_length(),
        }
    }

    /// True when resolving needs a percentage basis.
    pub fn has_percent(&self) -> bool {
        match self {
            Self::Number(_) => false,
            Self::Length { pct, .. } => pct.is_some(),
            Self::Min(v) | Self::Max(v) | Self::Sum(v) => v.iter().any(Self::has_percent),
            Self::Scale(_, v) => v.has_percent(),
        }
    }

    /// Pixels (or the plain number) with percentages taken of `basis`.
    pub fn resolve(&self, basis: f64) -> f64 {
        match self {
            Self::Number(n) => *n,
            Self::Length { px, pct } => px + pct.map_or(0.0, |p| p * basis / 100.0),
            Self::Min(v) => v
                .iter()
                .map(|c| c.resolve(basis))
                .fold(f64::INFINITY, f64::min),
            Self::Max(v) => v
                .iter()
                .map(|c| c.resolve(basis))
                .fold(f64::NEG_INFINITY, f64::max),
            Self::Sum(v) => v.iter().map(|c| c.resolve(basis)).sum(),
            Self::Scale(k, v) => k * v.resolve(basis),
        }
    }

    fn scale(self, k: f64) -> Self {
        match self {
            Self::Number(n) => Self::Number(n * k),
            Self::Length { px, pct } => Self::Length {
                px: px * k,
                pct: pct.map(|p| p * k),
            },
            // Folding keeps `x * 2 * 2 ...` from nesting one level per factor.
            Self::Scale(j, v) => Self::Scale(j * k, v),
            other => Self::Scale(k, Box::new(other)),
        }
    }

    fn add(self, rhs: Self) -> Option<Self> {
        Some(match (self, rhs) {
            (Self::Number(a), Self::Number(b)) => Self::Number(a + b),
            (Self::Number(_), _) | (_, Self::Number(_)) => return None,
            (Self::Length { px, pct }, Self::Length { px: q, pct: r }) => Self::Length {
                px: px + q,
                pct: match (pct, r) {
                    (None, None) => None,
                    (a, b) => Some(a.unwrap_or(0.0) + b.unwrap_or(0.0)),
                },
            },
            (Self::Sum(mut v), b) => {
                v.push(b);
                Self::Sum(v)
            }
            (a, b) => Self::Sum(vec![a, b]),
        })
    }

    /// Folds `min()`/`max()` arguments when every comparison is already known.
    fn extremum(args: Vec<Self>, max: bool) -> Option<Self> {
        let numbers = args.iter().all(|a| matches!(a, Self::Number(_)));
        if !numbers && !args.iter().all(Self::is_length) {
            return None;
        }
        let known = args
            .iter()
            .all(|a| matches!(a, Self::Number(_) | Self::Length { pct: None, .. }));
        let node = if max {
            Self::Max(args)
        } else {
            Self::Min(args)
        };
        Some(match (known, numbers) {
            (true, true) => Self::Number(node.resolve(0.0)),
            (true, false) => Self::Length {
                px: node.resolve(0.0),
                pct: None,
            },
            _ => node,
        })
    }

    /// Serializes the way CSSOM does: `10px`, `50%`, `calc(50% - 10px)`, ...
    pub fn to_css(&self) -> String {
        match self {
            Self::Length { px, pct: Some(_) } if *px != 0.0 => {
                format!("calc({})", self.inner_css())
            }
            Self::Sum(_) | Self::Scale(..) => format!("calc({})", self.inner_css()),
            _ => self.inner_css(),
        }
    }

    fn inner_css(&self) -> String {
        let list = |name: &str, v: &[Self]| {
            let args: Vec<_> = v.iter().map(Self::inner_css).collect();
            format!("{name}({})", args.join(", "))
        };
        match self {
            Self::Number(n) => number(*n),
            Self::Length { px, pct: None } => format!("{}px", number(*px)),
            Self::Length { px, pct: Some(p) } if *px == 0.0 => format!("{}%", number(*p)),
            Self::Length { px, pct: Some(p) } => format!(
                "{}% {} {}px",
                number(*p),
                if *px < 0.0 { '-' } else { '+' },
                number(px.abs())
            ),
            Self::Min(v) => list("min", v),
            Self::Max(v) => list("max", v),
            Self::Sum(v) => {
                let mut s = String::new();
                for (i, c) in v.iter().enumerate() {
                    let _ = write!(s, "{}{}", if i > 0 { " + " } else { "" }, c.inner_css());
                }
                s
            }
            Self::Scale(k, v) => format!("{} * ({})", number(*k), v.inner_css()),
        }
    }
}

/// Formats with about six significant digits and no trailing zeros, keeping at
/// least two decimals so layout never loses a 1/64 pixel.
pub fn number(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return "0".to_owned();
    }
    let digits = (5 - v.abs().log10().floor() as i32).clamp(2, 6) as usize;
    let s = format!("{v:.digits$}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" {
        "0".to_owned()
    } else {
        s.to_owned()
    }
}

/// Byte length of the CSS number at the start of `s` (`0` if there is none).
pub fn number_len(s: &str) -> usize {
    let b = s.as_bytes();
    let digits = |mut i: usize| {
        while b.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        i
    };
    let sign = usize::from(matches!(b.first(), Some(b'+' | b'-')));
    let mut end = digits(sign);
    if b.get(end) == Some(&b'.') && b.get(end + 1).is_some_and(u8::is_ascii_digit) {
        end = digits(end + 1);
    }
    if end == sign {
        return 0;
    }
    if matches!(b.get(end), Some(b'e' | b'E')) {
        let exp = end + 1 + usize::from(matches!(b.get(end + 1), Some(b'+' | b'-')));
        let stop = digits(exp);
        if stop > exp {
            end = stop;
        }
    }
    end
}

struct Parser<'a> {
    s: &'a str,
    units: &'a Units,
    depth: u8,
}

impl Parser<'_> {
    /// Consumes `c` and any space before it; leaves the input alone otherwise,
    /// because `sum` needs to see the space before an operator.
    fn eat(&mut self, c: char) -> bool {
        match self.s.trim_start().strip_prefix(c) {
            Some(rest) => {
                self.s = rest;
                true
            }
            None => false,
        }
    }

    fn value(&mut self) -> Option<Calc> {
        self.s = self.s.trim_start();
        let n = number_len(self.s);
        if n > 0 {
            let v: f64 = self.s[..n].parse().ok()?;
            self.s = &self.s[n..];
            if !v.is_finite() {
                return None;
            }
            if let Some(rest) = self.s.strip_prefix('%') {
                self.s = rest;
                return Some(Calc::Length {
                    px: 0.0,
                    pct: Some(v),
                });
            }
            let unit = self.ident();
            if unit.is_empty() {
                return Some(Calc::Number(v));
            }
            let px = v * self.units.px(&unit)?;
            return px.is_finite().then_some(Calc::Length { px, pct: None });
        }
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return None;
        }
        let name = self.ident();
        let v = if self.s.starts_with('(') {
            self.s = &self.s[1..];
            self.function(&name)?
        } else {
            match name.as_str() {
                "pi" => Calc::Number(std::f64::consts::PI),
                "e" => Calc::Number(std::f64::consts::E),
                _ => return None,
            }
        };
        self.depth -= 1;
        Some(v)
    }

    fn ident(&mut self) -> String {
        let end = self
            .s
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-'))
            .unwrap_or(self.s.len());
        let (head, rest) = self.s.split_at(end);
        self.s = rest;
        head.to_ascii_lowercase()
    }

    fn function(&mut self, name: &str) -> Option<Calc> {
        let mut args = vec![self.sum()?];
        while self.eat(',') {
            args.push(self.sum()?);
        }
        if !self.eat(')') {
            return None;
        }
        match (name.trim_start_matches("-webkit-"), args.len()) {
            ("" | "calc", 1) => args.pop(),
            ("min", _) => Calc::extremum(args, false),
            ("max", _) => Calc::extremum(args, true),
            ("clamp", 3) => {
                let [lo, v, hi] = <[Calc; 3]>::try_from(args).ok()?;
                Calc::extremum(vec![lo, Calc::extremum(vec![v, hi], false)?], true)
            }
            ("abs", 1) => match args.pop()? {
                Calc::Number(n) => Some(Calc::Number(n.abs())),
                Calc::Length { px, pct: None } => Some(Calc::Length {
                    px: px.abs(),
                    pct: None,
                }),
                _ => None,
            },
            _ => None,
        }
    }

    fn sum(&mut self) -> Option<Calc> {
        let mut acc = self.product()?;
        loop {
            // `+` and `-` need whitespace on both sides.
            let t = self.s.trim_start();
            let sign = match t.as_bytes() {
                [b'+', c, ..] if c.is_ascii_whitespace() => 1.0,
                [b'-', c, ..] if c.is_ascii_whitespace() => -1.0,
                _ => return Some(acc),
            };
            if t.len() == self.s.len() {
                return None;
            }
            self.s = &t[1..];
            acc = acc.add(self.product()?.scale(sign))?;
        }
    }

    fn product(&mut self) -> Option<Calc> {
        let mut acc = self.value()?;
        loop {
            if self.eat('*') {
                acc = match (acc, self.value()?) {
                    (Calc::Number(k), v) | (v, Calc::Number(k)) => v.scale(k),
                    _ => return None,
                };
            } else if self.eat('/') {
                let Calc::Number(k) = self.value()? else {
                    return None;
                };
                if k == 0.0 {
                    return None;
                }
                acc = acc.scale(1.0 / k);
            } else {
                return Some(acc);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Calc, Units};

    const UNITS: Units = Units {
        em: 20.0,
        rem: 10.0,
        viewport: (1000.0, 500.0),
    };

    fn css(s: &str) -> String {
        Calc::parse(s, &UNITS).map_or("invalid".to_owned(), |c| c.to_css())
    }

    #[test]
    fn units_and_math_fold_to_canonical_text() {
        for (input, want) in [
            ("1.5em", "30px"),
            ("+.5rem", "5px"),
            ("1e1px", "10px"),
            ("10vw", "100px"),
            ("10vmin", "50px"),
            ("33.3333%", "33.3333%"),
            ("calc(10px + 5px)", "15px"),
            ("calc(100% - 2em)", "calc(100% - 40px)"),
            ("calc((1px + 2px) * 3 / 2)", "4.5px"),
            ("calc(2 * 3)", "6"),
            ("min(10px, 1em)", "10px"),
            ("min(50%, 1em)", "min(50%, 20px)"),
            ("clamp(1rem, 5vw, 3rem)", "30px"),
            ("clamp(1rem, 50%, 3rem)", "max(10px, min(50%, 30px))"),
            ("calc(1em * -1)", "-20px"),
        ] {
            assert_eq!(css(input), want, "{input}");
        }
    }

    #[test]
    fn percentages_resolve_through_nested_functions() {
        let at = |s: &str, basis| Calc::parse(s, &UNITS).unwrap().resolve(basis);
        assert_eq!(at("clamp(10px, 50%, 30px)", 100.0), 30.0);
        assert_eq!(at("calc(100% - min(20%, 10px))", 200.0), 190.0);
        assert_eq!(at("calc(2 * max(10%, 5px) + 1px)", 100.0), 21.0);
        // Serialized text parses back to the same function of the basis.
        let text = css("calc(2 * max(10%, 5px) + 1px)");
        assert_eq!(at(&text, 100.0), 21.0, "{text}");
    }

    #[test]
    fn malformed_or_deep_math_is_rejected() {
        for bad in [
            "",
            "px",
            "1zz",
            "calc(1px+2px)",
            "calc(1px * 2px)",
            "calc(1px / 0)",
            "calc(1 + 1px)",
            "calc(1px",
            "clamp(1px, 2px)",
            "1px 2px",
            "é",
            "calc(1px)é",
        ] {
            assert_eq!(css(bad), "invalid", "{bad:?}");
        }
        // A long product stays flat instead of recursing once per factor.
        let long = format!("calc(min(1%, 1px){})", " * 1".repeat(300_000));
        assert_eq!(css(&long), "calc(1 * (min(1%, 1px)))");
        let deep = "calc(".repeat(500) + "1px" + &")".repeat(500);
        assert_eq!(css(&deep), "invalid");
    }
}
