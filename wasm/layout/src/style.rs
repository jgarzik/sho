//! Typed computed style, parsed once per distinct canonical style block.

use std::collections::HashMap;
use std::rc::Rc;

use sho_gfx::calc::{Calc, Units};
use sho_gfx::color::Color;
use sho_gfx::display::LineStyle;

use crate::grid::{Placement, Template};
use crate::unit::Au;
use crate::value::{
    Background, Shadow, TransformOp, parse_origin, parse_shadows, parse_transform, split_ws,
};

/// Longhands layout reads. Position is the record tag in `css_styles` output.
pub const PROPERTIES: &str = "\
align-content\nalign-items\nalign-self\naspect-ratio\nbackground-clip\nbackground-color\n\
background-image\nbackground-origin\nbackground-position\nbackground-repeat\nbackground-size\n\
border-bottom-color\nborder-bottom-left-radius\nborder-bottom-right-radius\nborder-bottom-style\n\
border-bottom-width\nborder-collapse\nborder-left-color\nborder-left-style\nborder-left-width\n\
border-right-color\nborder-right-style\nborder-right-width\nborder-spacing\nborder-top-color\n\
border-top-left-radius\nborder-top-right-radius\nborder-top-style\nborder-top-width\nbottom\n\
box-shadow\nbox-sizing\ncaption-side\nclear\ncolor\ncolumn-gap\ncontent\ndirection\ndisplay\n\
empty-cells\nfilter\nflex-basis\nflex-direction\nflex-grow\nflex-shrink\nflex-wrap\nfloat\n\
font-family\nfont-size\nfont-style\nfont-weight\ngrid-auto-columns\ngrid-auto-flow\n\
grid-auto-rows\ngrid-column-end\ngrid-column-start\ngrid-row-end\ngrid-row-start\n\
grid-template-areas\ngrid-template-columns\ngrid-template-rows\nheight\nisolation\n\
justify-content\njustify-items\njustify-self\nleft\nletter-spacing\nline-height\n\
list-style-position\nlist-style-type\nmargin-bottom\nmargin-left\nmargin-right\nmargin-top\n\
max-height\nmax-width\nmin-height\nmin-width\nobject-fit\nobject-position\nopacity\norder\n\
outline-color\noutline-offset\noutline-style\noutline-width\noverflow-wrap\noverflow-x\n\
overflow-y\npadding-bottom\npadding-left\npadding-right\npadding-top\npointer-events\nposition\n\
right\nrow-gap\ntab-size\ntable-layout\ntext-align\ntext-decoration-color\n\
text-decoration-line\ntext-decoration-style\ntext-decoration-thickness\ntext-indent\n\
text-overflow\ntext-shadow\ntext-transform\ntop\ntransform\ntransform-origin\ntranslate\n\
vertical-align\nvisibility\nwhite-space\nwidth\nword-break\nword-spacing\nz-index\n\
-webkit-line-clamp";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Display {
    None,
    Contents,
    Block,
    #[default]
    Inline,
    InlineBlock,
    FlowRoot,
    Flex,
    InlineFlex,
    Grid,
    InlineGrid,
    ListItem,
    Table,
    InlineTable,
    Row,
    RowGroup,
    HeaderGroup,
    FooterGroup,
    Cell,
    Column,
    ColumnGroup,
    Caption,
}

impl Display {
    fn parse(s: &str) -> Self {
        match s {
            "none" => Self::None,
            "contents" => Self::Contents,
            "block" | "-webkit-box" => Self::Block,
            "inline-block" | "-webkit-inline-box" => Self::InlineBlock,
            "flow-root" => Self::FlowRoot,
            "flex" => Self::Flex,
            "inline-flex" => Self::InlineFlex,
            "grid" => Self::Grid,
            "inline-grid" => Self::InlineGrid,
            "list-item" => Self::ListItem,
            "table" => Self::Table,
            "inline-table" => Self::InlineTable,
            "table-row" => Self::Row,
            "table-row-group" => Self::RowGroup,
            "table-header-group" => Self::HeaderGroup,
            "table-footer-group" => Self::FooterGroup,
            "table-cell" => Self::Cell,
            "table-column" => Self::Column,
            "table-column-group" => Self::ColumnGroup,
            "table-caption" => Self::Caption,
            _ => Self::Inline,
        }
    }

    /// Block-level equivalent, for floats, positioned boxes, and flex items.
    pub fn blockify(self) -> Self {
        match self {
            Self::Inline
            | Self::Row
            | Self::RowGroup
            | Self::HeaderGroup
            | Self::FooterGroup
            | Self::Cell
            | Self::Column
            | Self::ColumnGroup
            | Self::Caption => Self::Block,
            Self::InlineBlock => Self::FlowRoot,
            Self::InlineFlex => Self::Flex,
            Self::InlineGrid => Self::Grid,
            Self::InlineTable => Self::Table,
            other => other,
        }
    }

    /// Generates an inline-level box.
    pub fn is_inline_level(self) -> bool {
        matches!(
            self,
            Self::Inline
                | Self::InlineBlock
                | Self::InlineFlex
                | Self::InlineGrid
                | Self::InlineTable
        )
    }

    /// Participates in a table's internal structure.
    pub fn is_table_part(self) -> bool {
        matches!(
            self,
            Self::Row
                | Self::RowGroup
                | Self::HeaderGroup
                | Self::FooterGroup
                | Self::Cell
                | Self::Column
                | Self::ColumnGroup
                | Self::Caption
        )
    }

    pub fn is_row_group(self) -> bool {
        matches!(self, Self::RowGroup | Self::HeaderGroup | Self::FooterGroup)
    }
}

/// Defines a keyword enum with a parser; the first variant is the default and
/// also absorbs unknown keywords.
macro_rules! keywords {
    ($(#[$doc:meta])* $name:ident { $first:ident $(= $($ft:literal)|+)?, $($var:ident = $($text:literal)|+),* $(,)? }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub enum $name { #[default] $first, $($var),* }
        impl $name {
            fn parse(s: &str) -> Self {
                match s {
                    $($($text)|+ => Self::$var,)*
                    _ => Self::$first,
                }
            }
        }
    };
}

keywords!(Position { Static, Relative = "relative", Absolute = "absolute", Fixed = "fixed", Sticky = "sticky" });
keywords!(Float { None, Left = "left" | "inline-start", Right = "right" | "inline-end" });
keywords!(Clear { None, Left = "left" | "inline-start", Right = "right" | "inline-end", Both = "both" });
keywords!(Overflow { Visible, Hidden = "hidden", Clip = "clip", Scroll = "scroll", Auto = "auto" | "overlay" });
keywords!(TextAlign {
    Start, End = "end", Left = "left", Right = "right", Center = "center", Justify = "justify",
    BlockLeft = "-webkit-left", BlockRight = "-webkit-right", BlockCenter = "-webkit-center",
});
keywords!(TextTransform { None, Upper = "uppercase", Lower = "lowercase", Capitalize = "capitalize" });
keywords!(ObjectFit { Fill, Contain = "contain", Cover = "cover", None = "none", ScaleDown = "scale-down" });
keywords!(
    /// Alignment of a box or of content along one axis.
    Align {
        Normal, Auto = "auto", Stretch = "stretch", Center = "center" | "safe center" | "unsafe center",
        Start = "start" | "self-start" | "left", End = "end" | "self-end" | "right",
        FlexStart = "flex-start", FlexEnd = "flex-end",
        Baseline = "baseline" | "first baseline" | "last baseline",
        SpaceBetween = "space-between", SpaceAround = "space-around", SpaceEvenly = "space-evenly",
    }
);

/// `width`, `height`, and their limits.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Size {
    /// `auto`, or `none` for a maximum.
    #[default]
    Auto,
    Length(Calc),
    MinContent,
    MaxContent,
    FitContent,
    Stretch,
}

impl Size {
    fn parse(s: &str) -> Self {
        match s {
            "min-content" => Self::MinContent,
            "max-content" | "content" => Self::MaxContent,
            "fit-content" | "-moz-fit-content" => Self::FitContent,
            "stretch" | "-webkit-fill-available" => Self::Stretch,
            _ => length(s).map_or(Self::Auto, Self::Length),
        }
    }

    pub fn is_auto(&self) -> bool {
        *self == Self::Auto
    }

    /// Definite pixels against `basis`, or `None` for keywords and for
    /// percentages of an indefinite basis.
    pub fn resolve(&self, basis: Option<Au>) -> Option<Au> {
        match self {
            Self::Length(c) => resolve(c, basis),
            _ => None,
        }
    }

    pub fn has_percent(&self) -> bool {
        matches!(self, Self::Length(c) if c.has_percent())
    }
}

/// Resolves `c` against `basis`; `None` when it needs an indefinite percentage.
pub fn resolve(c: &Calc, basis: Option<Au>) -> Option<Au> {
    match basis {
        Some(b) => Some(Au::from_px(c.resolve(b.to_px()))),
        None => (!c.has_percent()).then(|| Au::from_px(c.resolve(0.0))),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum LineHeight {
    #[default]
    Normal,
    Number(f64),
    Px(Au),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum VerticalAlign {
    #[default]
    Baseline,
    Sub,
    Super,
    TextTop,
    TextBottom,
    Middle,
    Top,
    Bottom,
    Length(Calc),
}

/// Inherited properties, shared by reference with anonymous boxes.
#[derive(Clone, Debug, PartialEq)]
pub struct Text {
    pub color: Color,
    pub families: Vec<String>,
    pub size: f64,
    pub weight: u16,
    pub italic: bool,
    pub line_height: LineHeight,
    pub align: TextAlign,
    pub indent: Calc,
    pub letter_spacing: f64,
    pub word_spacing: f64,
    pub transform: TextTransform,
    pub rtl: bool,
    pub tab_size: f64,
    /// Collapse runs of spaces and tabs.
    pub collapse_spaces: bool,
    /// Treat newlines as forced breaks.
    pub keep_newlines: bool,
    /// Allow soft wrapping.
    pub wrap: bool,
    /// `break-spaces`: preserved trailing spaces take up room.
    pub break_spaces: bool,
    /// Break anywhere to avoid overflow (`overflow-wrap`).
    pub break_word: bool,
    /// `overflow-wrap: anywhere`: those breaks also shrink min-content.
    pub break_anywhere: bool,
    pub break_all: bool,
    pub keep_all: bool,
    pub visible: bool,
    pub list_type: String,
    pub list_inside: bool,
    pub collapse_borders: bool,
    pub border_spacing: (Au, Au),
    pub caption_bottom: bool,
    pub hide_empty_cells: bool,
    pub shadows: Vec<Shadow>,
    pub hit_testable: bool,
}

impl Default for Text {
    fn default() -> Self {
        Self {
            color: Color::BLACK,
            families: vec!["serif".to_owned()],
            size: 16.0,
            weight: 400,
            italic: false,
            line_height: LineHeight::Normal,
            align: TextAlign::Start,
            indent: Calc::ZERO,
            letter_spacing: 0.0,
            word_spacing: 0.0,
            transform: TextTransform::None,
            rtl: false,
            tab_size: 8.0,
            collapse_spaces: true,
            keep_newlines: false,
            wrap: true,
            break_spaces: false,
            break_word: false,
            break_anywhere: false,
            break_all: false,
            keep_all: false,
            visible: true,
            list_type: "disc".to_owned(),
            list_inside: false,
            collapse_borders: false,
            border_spacing: (Au::ZERO, Au::ZERO),
            caption_bottom: false,
            hide_empty_cells: false,
            shadows: Vec::new(),
            hit_testable: true,
        }
    }
}

/// Text decoration lines painted under or through an element's text.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Decoration {
    pub underline: bool,
    pub overline: bool,
    pub through: bool,
    pub color: Option<Color>,
    pub thickness: Option<f64>,
    pub dashed: bool,
}

/// Properties only a few elements set, boxed to keep [`Style`] small.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rare {
    pub columns: Template,
    pub rows: Template,
    pub areas: Vec<Vec<String>>,
    pub auto_columns: Template,
    pub auto_rows: Template,
    pub placement: [Placement; 4],
    pub flow_column: bool,
    pub flow_dense: bool,
    pub transform: Vec<TransformOp>,
    pub transform_origin: Option<[Calc; 2]>,
    pub shadows: Vec<Shadow>,
    pub backgrounds: Vec<Background>,
    pub outline: Option<(Au, LineStyle, Option<Color>)>,
    pub outline_offset: Au,
    pub object_position: Option<[Calc; 2]>,
    pub decoration: Decoration,
    pub content: Option<String>,
    pub line_clamp: Option<usize>,
    pub filtered: bool,
}

/// Complete computed style of one box.
#[derive(Clone, Debug, PartialEq)]
pub struct Style {
    pub text: Rc<Text>,
    pub rare: Rc<Rare>,
    pub display: Display,
    pub position: Position,
    pub float: Float,
    pub clear: Clear,
    pub border_box: bool,
    pub width: Size,
    pub height: Size,
    pub min: [Size; 2],
    pub max: [Size; 2],
    /// Width over height, and whether `auto` prefers the natural ratio.
    pub aspect: Option<f64>,
    /// Top, right, bottom, left; `None` is `auto`.
    pub margin: [Option<Calc>; 4],
    pub padding: [Calc; 4],
    pub inset: [Option<Calc>; 4],
    pub border: [Au; 4],
    pub border_style: [LineStyle; 4],
    pub border_color: [Option<Color>; 4],
    /// Top-left, top-right, bottom-right, bottom-left, each `[x, y]`.
    pub radius: Option<Box<[[Calc; 2]; 4]>>,
    pub background: Color,
    pub overflow: [Overflow; 2],
    pub opacity: f32,
    pub z_index: Option<i32>,
    pub isolate: bool,
    pub vertical_align: VerticalAlign,
    pub table_fixed: bool,
    pub object_fit: ObjectFit,
    pub ellipsis: bool,
    pub order: i32,
    pub grow: f64,
    pub shrink: f64,
    pub basis: Size,
    pub column: bool,
    pub reverse: bool,
    pub wrap: bool,
    pub wrap_reverse: bool,
    pub gap: [Calc; 2],
    pub align_items: Align,
    pub align_self: Align,
    pub align_content: Align,
    pub justify_items: Align,
    pub justify_self: Align,
    pub justify_content: Align,
}

impl Default for Style {
    fn default() -> Self {
        Self {
            text: Rc::default(),
            rare: Rc::default(),
            display: Display::Inline,
            position: Position::Static,
            float: Float::None,
            clear: Clear::None,
            border_box: false,
            width: Size::Auto,
            height: Size::Auto,
            min: [Size::Auto, Size::Auto],
            max: [Size::Auto, Size::Auto],
            aspect: None,
            margin: [const { Some(Calc::ZERO) }; 4],
            padding: [Calc::ZERO; 4],
            inset: [const { None }; 4],
            border: [Au::ZERO; 4],
            border_style: [LineStyle::None; 4],
            border_color: [None; 4],
            radius: None,
            background: Color::TRANSPARENT,
            overflow: [Overflow::Visible; 2],
            opacity: 1.0,
            z_index: None,
            isolate: false,
            vertical_align: VerticalAlign::Baseline,
            table_fixed: false,
            object_fit: ObjectFit::Fill,
            ellipsis: false,
            order: 0,
            grow: 0.0,
            shrink: 1.0,
            basis: Size::Auto,
            column: false,
            reverse: false,
            wrap: false,
            wrap_reverse: false,
            gap: [Calc::ZERO; 2],
            align_items: Align::Normal,
            align_self: Align::Auto,
            align_content: Align::Normal,
            justify_items: Align::Normal,
            justify_self: Align::Auto,
            justify_content: Align::Normal,
        }
    }
}

fn length(s: &str) -> Option<Calc> {
    Calc::parse(s, &Units::COMPUTED).filter(Calc::is_length)
}

fn px(s: &str) -> f64 {
    length(s).map_or(0.0, |c| c.resolve(0.0))
}

/// Line widths of at least one pixel floor to whole pixels; thinner visible
/// lines round up to one, so hairlines never vanish.
fn line_width(s: &str) -> Au {
    let v = px(s);
    if v >= 1.0 {
        Au::from_px(v.floor())
    } else if v > 0.0 {
        Au::px(1)
    } else {
        Au::ZERO
    }
}

fn line_style(s: &str) -> LineStyle {
    match s {
        "solid" => LineStyle::Solid,
        "dashed" => LineStyle::Dashed,
        "dotted" => LineStyle::Dotted,
        "double" => LineStyle::Double,
        "groove" => LineStyle::Groove,
        "ridge" => LineStyle::Ridge,
        "inset" => LineStyle::Inset,
        "outset" => LineStyle::Outset,
        _ => LineStyle::None,
    }
}

fn side(name: &str) -> usize {
    ["top", "right", "bottom", "left"]
        .iter()
        .position(|s| name.contains(s))
        .unwrap_or(0)
}

fn families(s: &str) -> Vec<String> {
    s.split(',')
        .map(|f| f.trim().trim_matches(['"', '\'']).to_ascii_lowercase())
        .filter(|f| !f.is_empty())
        .collect()
}

impl Style {
    /// Style of an anonymous box: inherits text properties and resets the rest.
    pub fn anonymous(parent: &Self, display: Display) -> Self {
        Self {
            text: Rc::clone(&parent.text),
            display,
            ..Self::default()
        }
    }

    pub fn is_out_of_flow(&self) -> bool {
        matches!(self.position, Position::Absolute | Position::Fixed)
    }

    pub fn is_floating(&self) -> bool {
        self.float != Float::None && !self.is_out_of_flow()
    }

    pub fn is_positioned(&self) -> bool {
        self.position != Position::Static
    }

    pub fn has_transform(&self) -> bool {
        !self.rare.transform.is_empty()
    }

    /// Contains absolutely positioned descendants.
    pub fn contains_absolute(&self) -> bool {
        self.is_positioned() || self.contains_fixed()
    }

    /// Contains fixed descendants as well.
    pub fn contains_fixed(&self) -> bool {
        self.has_transform() || self.rare.filtered
    }

    pub fn clips(&self) -> bool {
        self.overflow[0] != Overflow::Visible || self.overflow[1] != Overflow::Visible
    }

    /// Scroll container, which also establishes a formatting context.
    pub fn scrolls(&self) -> bool {
        self.overflow
            .iter()
            .any(|o| !matches!(o, Overflow::Visible | Overflow::Clip))
    }

    /// Parses `[tag][len][value]` records produced from [`PROPERTIES`].
    pub fn parse(mut records: &[u8], names: &[&str]) -> Self {
        let mut style = Self::default();
        let mut text = Text::default();
        let mut rare = Rare::default();
        let mut layers: HashMap<&str, &str> = HashMap::new();
        while let [tag, a, b, tail @ ..] = records {
            let len = usize::from(u16::from_le_bytes([*a, *b]));
            let Some((value, rest)) = tail.split_at_checked(len) else {
                break;
            };
            records = rest;
            let (Some(&name), Ok(v)) = (names.get(usize::from(*tag)), std::str::from_utf8(value))
            else {
                continue;
            };
            if name.starts_with("background-") && name != "background-color" {
                layers.insert(name, v);
            } else if !text.set(name, v) && !rare.set(name, v) {
                style.set(name, v);
            }
        }
        rare.backgrounds = Background::parse_layers(&layers);
        style.text = Rc::new(text);
        style.rare = Rc::new(rare);
        style
    }

    fn set(&mut self, name: &str, v: &str) {
        match name {
            "display" => self.display = Display::parse(v),
            "position" => self.position = Position::parse(v),
            "float" => self.float = Float::parse(v),
            "clear" => self.clear = Clear::parse(v),
            "box-sizing" => self.border_box = v == "border-box",
            "width" => self.width = Size::parse(v),
            "height" => self.height = Size::parse(v),
            "min-width" => self.min[0] = Size::parse(v),
            "min-height" => self.min[1] = Size::parse(v),
            "max-width" => self.max[0] = Size::parse(v),
            "max-height" => self.max[1] = Size::parse(v),
            "aspect-ratio" => {
                let mut parts = v
                    .split('/')
                    .map(|p| p.replace("auto", "").trim().parse::<f64>());
                let w = parts.next().and_then(Result::ok);
                let h = parts.next().map_or(Some(1.0), Result::ok);
                self.aspect = w
                    .zip(h)
                    .map(|(w, h)| w / h)
                    .filter(|r| r.is_finite() && *r > 0.0);
            }
            "top" | "right" | "bottom" | "left" => self.inset[side(name)] = length(v),
            "background-color" => {
                self.background = Color::parse(v).unwrap_or(Color::TRANSPARENT);
            }
            "overflow-x" => self.overflow[0] = Overflow::parse(v),
            "overflow-y" => self.overflow[1] = Overflow::parse(v),
            "opacity" => self.opacity = v.parse().unwrap_or(1.0),
            "z-index" => self.z_index = v.parse().ok(),
            "isolation" => self.isolate = v == "isolate",
            "vertical-align" => {
                self.vertical_align = match v {
                    "sub" => VerticalAlign::Sub,
                    "super" => VerticalAlign::Super,
                    "text-top" => VerticalAlign::TextTop,
                    "text-bottom" => VerticalAlign::TextBottom,
                    "middle" => VerticalAlign::Middle,
                    "top" => VerticalAlign::Top,
                    "bottom" => VerticalAlign::Bottom,
                    _ => length(v).map_or(VerticalAlign::Baseline, VerticalAlign::Length),
                }
            }
            "table-layout" => self.table_fixed = v == "fixed",
            "object-fit" => self.object_fit = ObjectFit::parse(v),
            "text-overflow" => self.ellipsis = v == "ellipsis",
            "order" => self.order = v.parse().unwrap_or(0),
            "flex-grow" => self.grow = v.parse().unwrap_or(0.0),
            "flex-shrink" => self.shrink = v.parse().unwrap_or(1.0),
            "flex-basis" => self.basis = Size::parse(v),
            "flex-direction" => {
                self.column = v.starts_with("column");
                self.reverse = v.ends_with("reverse");
            }
            "flex-wrap" => {
                self.wrap = v != "nowrap";
                self.wrap_reverse = v == "wrap-reverse";
            }
            "row-gap" => self.gap[1] = length(v).unwrap_or(Calc::ZERO),
            "column-gap" => self.gap[0] = length(v).unwrap_or(Calc::ZERO),
            "align-items" => self.align_items = Align::parse(v),
            "align-self" => self.align_self = Align::parse(v),
            "align-content" => self.align_content = Align::parse(v),
            "justify-items" => self.justify_items = Align::parse(v),
            "justify-self" => self.justify_self = Align::parse(v),
            "justify-content" => self.justify_content = Align::parse(v),
            _ if name.starts_with("margin-") => self.margin[side(name)] = length(v),
            _ if name.starts_with("padding-") => {
                self.padding[side(name)] = length(v).unwrap_or(Calc::ZERO);
            }
            _ if name.ends_with("-radius") => {
                let corner = ["top-left", "top-right", "bottom-right", "bottom-left"]
                    .iter()
                    .position(|c| name.contains(c))
                    .unwrap_or(0);
                let mut axes = split_ws(v).into_iter().map(length);
                let x = axes.next().flatten().unwrap_or(Calc::ZERO);
                let y = axes.next().flatten().unwrap_or_else(|| x.clone());
                let all = self
                    .radius
                    .get_or_insert_with(|| Box::new([const { [Calc::ZERO; 2] }; 4]));
                all[corner] = [x, y];
            }
            _ if name.starts_with("border-") && name.ends_with("-width") => {
                self.border[side(name)] = line_width(v);
            }
            _ if name.starts_with("border-") && name.ends_with("-style") => {
                self.border_style[side(name)] = line_style(v);
            }
            _ if name.starts_with("border-") && name.ends_with("-color") => {
                self.border_color[side(name)] = Color::parse(v);
            }
            _ => {}
        }
    }
}

impl Text {
    /// Applies an inherited property; returns false for any other name.
    fn set(&mut self, name: &str, v: &str) -> bool {
        match name {
            "color" => self.color = Color::parse(v).unwrap_or(Color::BLACK),
            "font-family" => self.families = families(v),
            // Beyond this, Chromium clamps too.
            "font-size" => self.size = px(v).clamp(0.0, 10_000.0),
            "font-weight" => self.weight = v.parse::<f64>().unwrap_or(400.0) as u16,
            "font-style" => self.italic = v != "normal",
            "line-height" => {
                self.line_height = match Calc::parse(v, &Units::COMPUTED) {
                    Some(Calc::Number(n)) => LineHeight::Number(n),
                    Some(c) => LineHeight::Px(Au::from_px(c.resolve(0.0))),
                    None => LineHeight::Normal,
                }
            }
            "text-align" => self.align = TextAlign::parse(v),
            "text-indent" => self.indent = length(v).unwrap_or(Calc::ZERO),
            "letter-spacing" => self.letter_spacing = px(v),
            "word-spacing" => self.word_spacing = px(v),
            "text-transform" => self.transform = TextTransform::parse(v),
            "direction" => self.rtl = v == "rtl",
            "tab-size" => self.tab_size = v.parse().unwrap_or(8.0),
            "white-space" => {
                self.collapse_spaces = matches!(v, "normal" | "nowrap" | "pre-line");
                self.keep_newlines = !matches!(v, "normal" | "nowrap");
                self.wrap = !matches!(v, "nowrap" | "pre");
                self.break_spaces = v == "break-spaces";
            }
            "overflow-wrap" => {
                self.break_word |= v != "normal";
                self.break_anywhere |= v == "anywhere";
            }
            "word-break" => {
                self.break_all = v == "break-all";
                self.keep_all = v == "keep-all";
                if v == "break-word" {
                    self.break_word = true;
                    self.break_anywhere = true;
                }
            }
            "visibility" => self.visible = v == "visible",
            "list-style-type" => v.clone_into(&mut self.list_type),
            "list-style-position" => self.list_inside = v == "inside",
            "border-collapse" => self.collapse_borders = v == "collapse",
            "border-spacing" => {
                let parts = split_ws(v);
                let h = parts.first().map_or(0.0, |s| px(s));
                let v = parts.get(1).map_or(h, |s| px(s));
                self.border_spacing = (Au::from_px(h), Au::from_px(v));
            }
            "caption-side" => self.caption_bottom = v == "bottom",
            "empty-cells" => self.hide_empty_cells = v == "hide",
            "text-shadow" => self.shadows = parse_shadows(v),
            "pointer-events" => self.hit_testable = v != "none",
            _ => return false,
        }
        true
    }
}

impl Rare {
    /// Applies a rarely used property; returns false for any other name.
    fn set(&mut self, name: &str, v: &str) -> bool {
        match name {
            "grid-template-columns" => self.columns = Template::parse(v),
            "grid-template-rows" => self.rows = Template::parse(v),
            "grid-auto-columns" => self.auto_columns = Template::parse(v),
            "grid-auto-rows" => self.auto_rows = Template::parse(v),
            "grid-template-areas" => {
                self.areas = v
                    .split(['"', '\''])
                    .skip(1)
                    .step_by(2)
                    .map(|row| row.split_ascii_whitespace().map(str::to_owned).collect())
                    .collect();
            }
            "grid-row-start" => self.placement[0] = Placement::parse(v),
            "grid-row-end" => self.placement[1] = Placement::parse(v),
            "grid-column-start" => self.placement[2] = Placement::parse(v),
            "grid-column-end" => self.placement[3] = Placement::parse(v),
            "grid-auto-flow" => {
                self.flow_column = v.contains("column");
                self.flow_dense = v.contains("dense");
            }
            "transform" => self.transform.extend(parse_transform(v)),
            // `translate` applies before `transform`.
            "translate" => {
                let mut axes = split_ws(v).into_iter().map(length);
                let x = axes.next().flatten().unwrap_or(Calc::ZERO);
                let y = axes.next().flatten().unwrap_or(Calc::ZERO);
                self.transform.insert(0, TransformOp::Translate(x, y));
            }
            "transform-origin" => self.transform_origin = parse_origin(v),
            "object-position" => self.object_position = parse_origin(v),
            "box-shadow" => self.shadows = parse_shadows(v),
            "outline-style" => {
                self.outline.get_or_insert_default().1 = if v == "auto" {
                    LineStyle::Solid
                } else {
                    line_style(v)
                };
            }
            "outline-width" => self.outline.get_or_insert_default().0 = line_width(v),
            "outline-color" => self.outline.get_or_insert_default().2 = Color::parse(v),
            "outline-offset" => self.outline_offset = Au::from_px(px(v)),
            "content" => {
                let inner = v.strip_prefix('"').and_then(|s| s.strip_suffix('"'));
                self.content = inner.map(|s| s.replace("\\\"", "\"").replace("\\\\", "\\"));
            }
            "text-decoration-line" => {
                self.decoration.underline = v.contains("underline");
                self.decoration.overline = v.contains("overline");
                self.decoration.through = v.contains("line-through");
            }
            "text-decoration-color" => self.decoration.color = Color::parse(v),
            "text-decoration-thickness" => self.decoration.thickness = length(v).map(|_| px(v)),
            "text-decoration-style" => {
                self.decoration.dashed = matches!(v, "dashed" | "dotted");
            }
            "-webkit-line-clamp" => self.line_clamp = v.parse().ok().filter(|n| *n > 0),
            "filter" => self.filtered = true,
            _ => return false,
        }
        true
    }
}
