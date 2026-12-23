//! Presentational hints: legacy HTML attributes mapped to declarations that
//! rank below every author rule (HTML Standard section 15).

use sho_gfx::color::Color;

use crate::dom_bridge::{DomRead, GetKey, NodeId, NodeKind, PeerResult};
use crate::sheet::Decl;

/// HTML dimension attribute: `50`, `50px`, or `50%`.
fn dimension(raw: &str) -> Option<String> {
    let s = raw.trim();
    let end = s
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(s.len());
    let n: f64 = s[..end].parse().ok().filter(|n: &f64| n.is_finite())?;
    let unit = if s[end..].starts_with('%') { "%" } else { "px" };
    Some(format!("{n}{unit}"))
}

/// Legacy color: any CSS color, or hex digits without the `#`.
fn color(raw: &str) -> Option<String> {
    let s = raw.trim();
    Color::parse(s)
        .or_else(|| Color::parse(&format!("#{s}")))
        .map(Color::to_css)
}

/// Nearest ancestor `table`, looking through rows and sections only.
fn owner_table(dom: &impl DomRead, node: NodeId) -> PeerResult<Option<NodeId>> {
    let mut cur = node;
    for _ in 0..3 {
        cur = dom.get_scalar(cur, GetKey::Parent)?;
        if cur == 0 || dom.get_scalar(cur, GetKey::Kind)? != NodeKind::Element as i64 {
            break;
        }
        match dom.read_name(cur)?.to_ascii_lowercase().as_str() {
            "table" => return Ok(Some(cur)),
            "tr" | "tbody" | "thead" | "tfoot" => {}
            _ => break,
        }
    }
    Ok(None)
}

struct Hints<'a, D: DomRead> {
    dom: &'a D,
    node: NodeId,
    out: Vec<Decl>,
}

impl<D: DomRead> Hints<'_, D> {
    fn attr(&self, name: &str) -> PeerResult<Option<String>> {
        self.dom.read_attr(self.node, name)
    }

    fn set(&mut self, key: &str, value: &str) {
        self.out.push(Decl {
            key: key.to_owned(),
            value: value.to_owned(),
            important: false,
        });
    }

    fn sides(&mut self, prefix: &str, suffix: &str, value: &str) {
        for side in ["top", "right", "bottom", "left"] {
            self.set(&format!("{prefix}-{side}{suffix}"), value);
        }
    }

    /// Maps attribute `name` through `parse` onto each of `keys`.
    fn map(
        &mut self,
        name: &str,
        keys: &[&str],
        parse: fn(&str) -> Option<String>,
    ) -> PeerResult<()> {
        if let Some(v) = self.attr(name)?.as_deref().and_then(parse) {
            for key in keys {
                self.set(key, &v);
            }
        }
        Ok(())
    }

    fn text_align(&mut self) -> PeerResult<()> {
        if let Some(v) = self.attr("align")? {
            let v = v.trim().to_ascii_lowercase();
            // Unlike CSS `text-align`, the attribute also moves block children.
            match v.as_str() {
                "left" | "right" | "center" => self.set("text-align", &format!("-webkit-{v}")),
                "middle" => self.set("text-align", "-webkit-center"),
                "justify" => self.set("text-align", "justify"),
                _ => {}
            }
        }
        Ok(())
    }

    fn embedded(&mut self, tag: &str) -> PeerResult<()> {
        self.map("width", &["width"], dimension)?;
        self.map("height", &["height"], dimension)?;
        self.map("hspace", &["margin-left", "margin-right"], dimension)?;
        self.map("vspace", &["margin-top", "margin-bottom"], dimension)?;
        if let Some(v) = self.attr("align")? {
            match v.trim().to_ascii_lowercase().as_str() {
                side @ ("left" | "right") => self.set("float", side),
                "middle" | "center" | "absmiddle" => self.set("vertical-align", "middle"),
                "top" => self.set("vertical-align", "top"),
                _ => {}
            }
        }
        if tag == "iframe" {
            if self.attr("frameborder")?.is_some_and(|v| v.trim() == "0") {
                self.sides("border", "-width", "0px");
            }
        } else if let Some(v) = self.attr("border")?.as_deref().and_then(dimension) {
            self.sides("border", "-width", &v);
            self.sides("border", "-style", "solid");
        }
        Ok(())
    }

    fn table(&mut self) -> PeerResult<()> {
        self.map("width", &["width"], dimension)?;
        self.map("height", &["height"], dimension)?;
        self.map("cellspacing", &["border-spacing"], dimension)?;
        if let Some(raw) = self.attr("border")? {
            let v = dimension(&raw).unwrap_or_else(|| "1px".to_owned());
            if v != "0px" {
                self.sides("border", "-width", &v);
                self.sides("border", "-style", "outset");
            }
        }
        match self.attr("align")?.map(|v| v.trim().to_ascii_lowercase()) {
            Some(v) if v == "center" => {
                self.set("margin-left", "auto");
                self.set("margin-right", "auto");
            }
            Some(v) if v == "left" || v == "right" => self.set("float", &v),
            _ => {}
        }
        Ok(())
    }

    fn cell(&mut self) -> PeerResult<()> {
        let nonzero = |s: &str| dimension(s).filter(|v| !matches!(v.as_str(), "0px" | "0%"));
        self.map("width", &["width"], nonzero)?;
        self.map("height", &["height"], nonzero)?;
        if self.attr("nowrap")?.is_some() {
            self.set("white-space", "nowrap");
        }
        if let Some(table) = owner_table(self.dom, self.node)? {
            if let Some(v) = self
                .dom
                .read_attr(table, "cellpadding")?
                .as_deref()
                .and_then(dimension)
            {
                self.sides("padding", "", &v);
            }
            if let Some(v) = self.dom.read_attr(table, "border")?
                && dimension(&v).as_deref() != Some("0px")
            {
                self.sides("border", "-width", "1px");
                self.sides("border", "-style", "inset");
            }
        }
        Ok(())
    }
}

/// Collects the hints for `node`, whose lowercase tag name is `tag`.
pub(crate) fn collect(dom: &impl DomRead, node: NodeId, tag: &str) -> PeerResult<Vec<Decl>> {
    let mut h = Hints {
        dom,
        node,
        out: Vec::new(),
    };
    // Cells inherit hints from their table even without attributes.
    let cell = matches!(tag, "td" | "th");
    if !cell && dom.get_scalar(node, GetKey::AttrCount)? == 0 {
        return Ok(h.out);
    }
    match tag {
        "img" | "iframe" | "embed" | "object" | "video" | "input" => h.embedded(tag)?,
        "svg" | "canvas" => {
            h.map("width", &["width"], dimension)?;
            h.map("height", &["height"], dimension)?;
        }
        "table" => h.table()?,
        "td" | "th" => h.cell()?,
        "tr" => h.map("height", &["height"], dimension)?,
        "col" | "colgroup" => h.map("width", &["width"], dimension)?,
        "hr" => {
            h.map("width", &["width"], dimension)?;
            h.map("size", &["height"], dimension)?;
            h.map("color", &["color"], color)?;
            match h.attr("align")?.as_deref().map(str::trim) {
                Some("left") => h.set("margin-left", "0px"),
                Some("right") => h.set("margin-right", "0px"),
                _ => {}
            }
        }
        "body" => {
            h.map("text", &["color"], color)?;
            for (name, keys) in [
                ("marginwidth", ["margin-left", "margin-right"]),
                ("marginheight", ["margin-top", "margin-bottom"]),
                ("leftmargin", ["margin-left", "margin-right"]),
                ("topmargin", ["margin-top", "margin-bottom"]),
            ] {
                h.map(name, &keys, dimension)?;
            }
        }
        "font" => {
            h.map("color", &["color"], color)?;
            h.map("face", &["font-family"], |s| Some(s.trim().to_owned()))?;
            h.map("size", &["font-size"], |s| {
                let s = s.trim();
                let n: i32 = s.parse().ok()?;
                let n = if s.starts_with(['+', '-']) { 3 + n } else { n };
                let names = [
                    "x-small",
                    "small",
                    "medium",
                    "large",
                    "x-large",
                    "xx-large",
                    "xxx-large",
                ];
                Some(names[n.clamp(1, 7) as usize - 1].to_owned())
            })?;
        }
        "br" => h.map("clear", &["clear"], |s| {
            let v = s.trim().to_ascii_lowercase();
            Some(if v == "all" { "both".to_owned() } else { v })
        })?,
        "ol" | "ul" | "li" => h.map("type", &["list-style-type"], |s| {
            Some(
                match s.trim() {
                    "1" => "decimal",
                    "a" => "lower-alpha",
                    "A" => "upper-alpha",
                    "i" => "lower-roman",
                    "I" => "upper-roman",
                    other => return Some(other.to_ascii_lowercase()),
                }
                .to_owned(),
            )
        })?,
        _ => {}
    }
    if matches!(
        tag,
        "div"
            | "p"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "td"
            | "th"
            | "tr"
            | "tbody"
            | "thead"
            | "tfoot"
            | "caption"
    ) {
        h.text_align()?;
    }
    if matches!(
        tag,
        "body" | "table" | "td" | "th" | "tr" | "tbody" | "thead" | "tfoot"
    ) {
        h.map("bgcolor", &["background-color"], color)?;
        h.map("background", &["background-image"], |s| {
            let url = s.trim().replace(['\\', '"'], "");
            (!url.is_empty()).then(|| format!("url(\"{url}\")"))
        })?;
        h.map("valign", &["vertical-align"], |s| {
            let v = s.trim().to_ascii_lowercase();
            matches!(v.as_str(), "top" | "middle" | "bottom" | "baseline").then_some(v)
        })?;
    }
    h.out.retain(|d| crate::value::is_valid(&d.key, &d.value));
    Ok(h.out)
}
