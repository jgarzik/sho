//! Compile-time CSS property metadata table (initial value and inheritance).

/// Initial value and inheritance metadata for a standard CSS property.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PropertyMeta {
    pub initial: &'static str,
    pub inherited: bool,
}

impl PropertyMeta {
    const fn inherited(initial: &'static str) -> Self {
        Self {
            initial,
            inherited: true,
        }
    }

    const fn reset(initial: &'static str) -> Self {
        Self {
            initial,
            inherited: false,
        }
    }
}

/// Looks up a standard CSS longhand property by lowercase ASCII name in O(1)
/// compile-time match dispatch with zero runtime parsing.
#[inline]
pub fn lookup_property(key: &str) -> Option<PropertyMeta> {
    Some(match key {
        // Inherited properties
        "color" => PropertyMeta::inherited("rgb(0, 0, 0)"),
        "font-size" => PropertyMeta::inherited("16px"),
        "font-family" => PropertyMeta::inherited("serif"),
        "font-weight" => PropertyMeta::inherited("400"),
        "font-style" | "font-stretch" | "font-variant" | "line-height" | "letter-spacing"
        | "word-spacing" | "white-space" | "overflow-wrap" | "word-break" | "text-transform" => {
            PropertyMeta::inherited("normal")
        }
        "visibility" => PropertyMeta::inherited("visible"),
        "text-align" => PropertyMeta::inherited("start"),
        "text-indent" | "border-spacing" => PropertyMeta::inherited("0px"),
        "direction" => PropertyMeta::inherited("ltr"),
        "writing-mode" => PropertyMeta::inherited("horizontal-tb"),
        "cursor" | "pointer-events" | "user-select" => PropertyMeta::inherited("auto"),
        "list-style-type" => PropertyMeta::inherited("disc"),
        "list-style-position" => PropertyMeta::inherited("outside"),
        "border-collapse" => PropertyMeta::inherited("separate"),

        // Non-inherited properties
        "display" => PropertyMeta::reset("inline"),
        "position" => PropertyMeta::reset("static"),
        "box-sizing" => PropertyMeta::reset("content-box"),
        "overflow-x" | "overflow-y" => PropertyMeta::reset("visible"),
        "opacity" | "flex-shrink" => PropertyMeta::reset("1"),
        "order" | "flex-grow" => PropertyMeta::reset("0"),
        "top" | "right" | "bottom" | "left" | "width" | "height" | "min-width" | "min-height"
        | "z-index" | "flex-basis" | "align-self" | "justify-self" | "grid-column-start"
        | "grid-column-end" | "grid-row-start" | "grid-row-end" | "grid-auto-columns"
        | "grid-auto-rows" | "aspect-ratio" | "block-size" | "inline-size" | "min-block-size"
        | "min-inline-size" | "isolation" | "resize" | "table-layout" => {
            PropertyMeta::reset("auto")
        }
        "max-width"
        | "max-height"
        | "max-block-size"
        | "max-inline-size"
        | "float"
        | "clear"
        | "transform"
        | "grid-template-columns"
        | "grid-template-rows"
        | "grid-template-areas"
        | "background-image"
        | "box-shadow"
        | "text-decoration-line"
        | "filter"
        | "contain"
        | "container-name"
        | "border-top-style"
        | "border-bottom-style"
        | "border-left-style"
        | "border-right-style"
        | "outline-style" => PropertyMeta::reset("none"),
        "margin-top"
        | "margin-right"
        | "margin-bottom"
        | "margin-left"
        | "padding-top"
        | "padding-right"
        | "padding-bottom"
        | "padding-left"
        | "border-top-left-radius"
        | "border-top-right-radius"
        | "border-bottom-left-radius"
        | "border-bottom-right-radius" => PropertyMeta::reset("0px"),
        "border-top-width"
        | "border-bottom-width"
        | "border-left-width"
        | "border-right-width"
        | "outline-width" => PropertyMeta::reset("medium"),
        "border-top-color"
        | "border-bottom-color"
        | "border-left-color"
        | "border-right-color"
        | "outline-color"
        | "text-decoration-color" => PropertyMeta::reset("currentcolor"),
        "background-color" => PropertyMeta::reset("rgba(0, 0, 0, 0)"),
        "flex-direction" | "grid-auto-flow" => PropertyMeta::reset("row"),
        "flex-wrap" => PropertyMeta::reset("nowrap"),
        "align-items" | "align-content" | "justify-content" | "justify-items" | "column-gap"
        | "row-gap" | "container-type" | "mix-blend-mode" | "unicode-bidi" => {
            PropertyMeta::reset("normal")
        }
        "vertical-align" => PropertyMeta::reset("baseline"),
        "object-fit" => PropertyMeta::reset("fill"),
        "object-position" | "transform-origin" => PropertyMeta::reset("50% 50%"),
        _ => return None,
    })
}
