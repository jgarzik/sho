//! HTML5 tag classification, foreign-namespace case adjustment, shadow-host
//! validation, and WHATWG encoding label normalization.

use crate::dom_bridge::Namespace;
use crate::token::TokenizerMode;

/// Returns `true` for HTML block-level tags that implicitly close `<p>` and
/// participate in scoped end-tag matching.
#[inline]
pub(crate) fn is_block_tag(name: &str) -> bool {
    matches!(
        name,
        "address"
            | "article"
            | "aside"
            | "blockquote"
            | "center"
            | "details"
            | "dialog"
            | "dir"
            | "div"
            | "dl"
            | "fieldset"
            | "figcaption"
            | "figure"
            | "footer"
            | "header"
            | "hgroup"
            | "main"
            | "menu"
            | "nav"
            | "ol"
            | "p"
            | "search"
            | "section"
            | "summary"
            | "ul"
    )
}

/// Returns `true` for HTML formatting elements tracked in the active formatting list.
#[inline]
pub(crate) fn is_formatting_tag(name: &str) -> bool {
    matches!(
        name,
        "a" | "b"
            | "big"
            | "code"
            | "em"
            | "font"
            | "i"
            | "nobr"
            | "s"
            | "small"
            | "strike"
            | "strong"
            | "tt"
            | "u"
    )
}

/// Returns `true` for HTML heading elements `<h1>`–`<h6>`.
#[inline]
pub(crate) fn is_heading_tag(name: &str) -> bool {
    matches!(name, "h1" | "h2" | "h3" | "h4" | "h5" | "h6")
}

/// Returns `true` for WHATWG "special" HTML elements (excluding blocks and headings).
#[inline]
fn is_non_block_special_tag(name: &str) -> bool {
    matches!(
        name,
        "applet"
            | "area"
            | "base"
            | "basefont"
            | "bgsound"
            | "body"
            | "br"
            | "button"
            | "caption"
            | "col"
            | "colgroup"
            | "dd"
            | "dt"
            | "embed"
            | "form"
            | "frame"
            | "frameset"
            | "head"
            | "hr"
            | "html"
            | "iframe"
            | "img"
            | "input"
            | "keygen"
            | "li"
            | "link"
            | "listing"
            | "marquee"
            | "meta"
            | "noembed"
            | "noframes"
            | "noscript"
            | "object"
            | "param"
            | "plaintext"
            | "pre"
            | "script"
            | "select"
            | "source"
            | "style"
            | "table"
            | "tbody"
            | "td"
            | "template"
            | "textarea"
            | "tfoot"
            | "th"
            | "thead"
            | "title"
            | "tr"
            | "track"
            | "wbr"
            | "xmp"
    )
}

/// Returns `true` for any element in the WHATWG HTML "special" category.
#[inline]
pub(crate) fn is_special_tag(name: &str) -> bool {
    is_block_tag(name) || is_heading_tag(name) || is_non_block_special_tag(name)
}

/// Returns `true` for HTML void / self-closing elements popped immediately on start.
#[inline]
pub(crate) fn is_void_tag(name: &str) -> bool {
    matches!(
        name,
        "area"
            | "base"
            | "basefont"
            | "bgsound"
            | "br"
            | "col"
            | "embed"
            | "frame"
            | "hr"
            | "img"
            | "input"
            | "keygen"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

/// Returns `true` for table containers that trigger foster parenting.
#[inline]
pub(crate) fn is_foster_table_parent(name: &str) -> bool {
    matches!(name, "table" | "tbody" | "tfoot" | "thead" | "tr")
}

/// Returns `true` for table-structure elements (`caption`, `col`, `colgroup`,
/// `tbody`, `td`, `tfoot`, `th`, `thead`, `tr`).
#[inline]
pub(crate) fn is_table_structure_tag(name: &str) -> bool {
    matches!(
        name,
        "caption" | "col" | "colgroup" | "tbody" | "td" | "tfoot" | "th" | "thead" | "tr"
    )
}

/// Returns `true` for table section tags (`tbody`, `tfoot`, `thead`).
#[inline]
pub(crate) fn is_table_section_tag(name: &str) -> bool {
    matches!(name, "tbody" | "tfoot" | "thead")
}

/// Returns `true` for head metadata elements permitted inside `<head>`.
#[inline]
pub(crate) fn is_head_content_tag(name: &str) -> bool {
    matches!(
        name,
        "base"
            | "basefont"
            | "bgsound"
            | "link"
            | "meta"
            | "title"
            | "noscript"
            | "noframes"
            | "style"
            | "script"
            | "template"
    )
}

/// Returns `true` for scope-boundary elements used in `close_scoped`.
#[inline]
pub(crate) fn is_base_scope_barrier(name: &str) -> bool {
    matches!(
        name,
        "applet" | "caption" | "html" | "table" | "td" | "th" | "marquee" | "object" | "template"
    )
}

/// Returns `true` for foreign integration points that act as scope barriers.
#[inline]
pub(crate) fn is_foreign_integration_point(name: &str) -> bool {
    matches!(
        name,
        "mi" | "mo" | "mn" | "ms" | "mtext" | "annotation-xml" | "foreignObject" | "desc" | "title"
    )
}

/// Returns `true` for start tags that break out of foreign (SVG/MathML) content.
#[inline]
pub(crate) fn breaks_foreign_content(name: &str, attrs: &[(String, String)]) -> bool {
    if name == "font" {
        return attrs
            .iter()
            .any(|(k, _)| matches!(k.as_str(), "color" | "face" | "size"));
    }
    matches!(
        name,
        "b" | "big"
            | "blockquote"
            | "body"
            | "br"
            | "center"
            | "code"
            | "dd"
            | "div"
            | "dl"
            | "dt"
            | "em"
            | "embed"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "head"
            | "hr"
            | "i"
            | "img"
            | "li"
            | "listing"
            | "menu"
            | "meta"
            | "nobr"
            | "ol"
            | "p"
            | "pre"
            | "ruby"
            | "s"
            | "small"
            | "span"
            | "strong"
            | "strike"
            | "sub"
            | "sup"
            | "table"
            | "tt"
            | "u"
            | "ul"
            | "var"
    )
}

/// Returns `true` for HTML tags that clear `frameset_ok`.
#[inline]
pub(crate) fn clears_frameset_ok(name: &str, attrs: &[(String, String)]) -> bool {
    if name == "input" {
        return !attrs
            .iter()
            .any(|(k, v)| k == "type" && v.eq_ignore_ascii_case("hidden"));
    }
    matches!(
        name,
        "pre"
            | "listing"
            | "li"
            | "dd"
            | "dt"
            | "button"
            | "applet"
            | "marquee"
            | "object"
            | "table"
            | "area"
            | "br"
            | "embed"
            | "img"
            | "image"
            | "keygen"
            | "wbr"
            | "hr"
            | "textarea"
            | "xmp"
            | "iframe"
            | "select"
            | "template"
    )
}

/// Returns `true` if an HTML element with `name` and `ns` is permitted to host
/// a declarative shadow root per WHATWG DOM `attachShadow`.
#[inline]
pub(crate) fn is_valid_shadow_host(name: &str, ns: Namespace) -> bool {
    if ns != Namespace::Html {
        return false;
    }
    if matches!(
        name,
        "article"
            | "aside"
            | "blockquote"
            | "body"
            | "div"
            | "footer"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "header"
            | "main"
            | "nav"
            | "p"
            | "section"
            | "span"
    ) {
        return true;
    }
    // Valid autonomous custom element name: starts with ASCII lowercase letter,
    // contains `-`, and is not one of the reserved hyphenated names.
    name.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
        && name.contains('-')
        && !matches!(
            name,
            "annotation-xml"
                | "color-profile"
                | "font-face"
                | "font-face-src"
                | "font-face-uri"
                | "font-face-format"
                | "font-face-name"
                | "missing-glyph"
        )
}

/// Maps an HTML tag name to the tokenizer mode entered after its start tag.
#[inline]
pub(crate) fn raw_text_mode(name: &str, scripting: bool) -> TokenizerMode {
    match name {
        "title" | "textarea" => TokenizerMode::RcData,
        "script" => TokenizerMode::ScriptData,
        "style" | "xmp" | "iframe" | "noembed" | "noframes" => TokenizerMode::RawText,
        "noscript" if scripting => TokenizerMode::RawText,
        "plaintext" => TokenizerMode::PlainText,
        _ => TokenizerMode::Data,
    }
}

/// Adjusts lowercased SVG / MathML element and attribute names to their
/// canonical camelCase forms defined by the HTML5 foreign-content rules.
pub(crate) fn adjust_foreign_name(name: &str, ns: Namespace) -> String {
    let canonical = match ns {
        Namespace::MathMl if name.eq_ignore_ascii_case("definitionurl") => Some("definitionURL"),
        Namespace::Svg => svg_canonical_name(name),
        _ => None,
    };
    canonical.unwrap_or(name).to_owned()
}

fn svg_canonical_name(name: &str) -> Option<&'static str> {
    // Sorted lowercase -> canonical SVG tag and attribute casing map.
    const SVG_MAP: &[(&str, &str)] = &[
        ("altglyph", "altGlyph"),
        ("altglyphdef", "altGlyphDef"),
        ("altglyphitem", "altGlyphItem"),
        ("animatecolor", "animateColor"),
        ("animatemotion", "animateMotion"),
        ("animatetransform", "animateTransform"),
        ("attributename", "attributeName"),
        ("attributetype", "attributeType"),
        ("basefrequency", "baseFrequency"),
        ("baseprofile", "baseProfile"),
        ("calcmode", "calcMode"),
        ("clippath", "clipPath"),
        ("clippathunits", "clipPathUnits"),
        ("diffuseconstant", "diffuseConstant"),
        ("edgemode", "edgeMode"),
        ("feblend", "feBlend"),
        ("fecolormatrix", "feColorMatrix"),
        ("fecomponenttransfer", "feComponentTransfer"),
        ("fecomposite", "feComposite"),
        ("feconvolvematrix", "feConvolveMatrix"),
        ("fediffuselighting", "feDiffuseLighting"),
        ("fedisplacementmap", "feDisplacementMap"),
        ("fedistantlight", "feDistantLight"),
        ("fedropshadow", "feDropShadow"),
        ("feflood", "feFlood"),
        ("fefunca", "feFuncA"),
        ("fefuncb", "feFuncB"),
        ("fefuncg", "feFuncG"),
        ("fefuncr", "feFuncR"),
        ("fegaussianblur", "feGaussianBlur"),
        ("feimage", "feImage"),
        ("femerge", "feMerge"),
        ("femergenode", "feMergeNode"),
        ("femorphology", "feMorphology"),
        ("feoffset", "feOffset"),
        ("fepointlight", "fePointLight"),
        ("fespecularlighting", "feSpecularLighting"),
        ("fespotlight", "feSpotLight"),
        ("fetile", "feTile"),
        ("feturbulence", "feTurbulence"),
        ("filterunits", "filterUnits"),
        ("foreignobject", "foreignObject"),
        ("glyphref", "glyphRef"),
        ("gradienttransform", "gradientTransform"),
        ("gradientunits", "gradientUnits"),
        ("kernelmatrix", "kernelMatrix"),
        ("kernelunitlength", "kernelUnitLength"),
        ("keypoints", "keyPoints"),
        ("keysplines", "keySplines"),
        ("keytimes", "keyTimes"),
        ("lengthadjust", "lengthAdjust"),
        ("limitingconeangle", "limitingConeAngle"),
        ("lineargradient", "linearGradient"),
        ("markerheight", "markerHeight"),
        ("markerunits", "markerUnits"),
        ("markerwidth", "markerWidth"),
        ("maskcontentunits", "maskContentUnits"),
        ("maskunits", "maskUnits"),
        ("numoctaves", "numOctaves"),
        ("pathlength", "pathLength"),
        ("patterncontentunits", "patternContentUnits"),
        ("patterntransform", "patternTransform"),
        ("patternunits", "patternUnits"),
        ("pointsatx", "pointsAtX"),
        ("pointsaty", "pointsAtY"),
        ("pointsatz", "pointsAtZ"),
        ("preservealpha", "preserveAlpha"),
        ("preserveaspectratio", "preserveAspectRatio"),
        ("primitiveunits", "primitiveUnits"),
        ("radialgradient", "radialGradient"),
        ("refx", "refX"),
        ("refy", "refY"),
        ("repeatcount", "repeatCount"),
        ("repeatdur", "repeatDur"),
        ("requiredextensions", "requiredExtensions"),
        ("requiredfeatures", "requiredFeatures"),
        ("specularconstant", "specularConstant"),
        ("specularexponent", "specularExponent"),
        ("spreadmethod", "spreadMethod"),
        ("startoffset", "startOffset"),
        ("stddeviation", "stdDeviation"),
        ("stitchtiles", "stitchTiles"),
        ("surfacescale", "surfaceScale"),
        ("systemlanguage", "systemLanguage"),
        ("tablevalues", "tableValues"),
        ("targetx", "targetX"),
        ("targety", "targetY"),
        ("textlength", "textLength"),
        ("textpath", "textPath"),
        ("viewbox", "viewBox"),
        ("viewtarget", "viewTarget"),
        ("xchannelselector", "xChannelSelector"),
        ("ychannelselector", "yChannelSelector"),
        ("zoomandpan", "zoomAndPan"),
    ];
    let lower = name.to_ascii_lowercase();
    SVG_MAP
        .binary_search_by_key(&lower.as_str(), |&(k, _)| k)
        .ok()
        .map(|idx| SVG_MAP[idx].1)
}

/// Normalizes a `<meta charset>` encoding label per the WHATWG Encoding Standard.
/// Returns `None` if the label maps to UTF-8 (no transcode required) or is empty.
pub(crate) fn normalize_meta_encoding(raw_label: &str) -> Option<String> {
    let label = raw_label.trim().to_ascii_lowercase();
    if label.is_empty() {
        return None;
    }
    match label.as_str() {
        "utf-8" | "utf8" | "unicode-1-1-utf-8" | "utf-16" | "utf-16le" | "utf-16be" => None,
        "ansi_x3.4-1968" | "ascii" | "cp1252" | "cp819" | "csisolatin1" | "ibm819"
        | "iso-8859-1" | "iso-ir-100" | "iso8859-1" | "iso88591" | "iso_8859-1"
        | "iso_8859-1:1987" | "l1" | "latin1" | "us-ascii" | "windows-1252" | "x-cp1252" => {
            Some("windows-1252".to_owned())
        }
        _ => Some(label),
    }
}
