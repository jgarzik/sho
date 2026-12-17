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

/// Result of normalizing a `<meta charset>` encoding label per the WHATWG
/// Encoding Standard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MetaEncoding {
    /// Label resolves to UTF-8 (including UTF-16 aliases inside `<meta>`).
    Utf8,
    /// Label resolves to a supported legacy WHATWG encoding requiring transcode.
    Transcode(&'static str),
    /// Label is not a recognized WHATWG encoding label and must be ignored.
    Unknown,
}

/// Normalizes a `<meta charset>` encoding label per the WHATWG Encoding Standard.
pub(crate) fn normalize_meta_encoding(raw_label: &str) -> MetaEncoding {
    let label = raw_label.trim().to_ascii_lowercase();
    if label.is_empty() {
        return MetaEncoding::Unknown;
    }
    match label.as_str() {
        // UTF-8 and all UTF-16 labels in `<meta>` map to UTF-8 per HTML5 prescan.
        "utf-8" | "utf8" | "unicode-1-1-utf-8" | "unicode11utf8" | "unicode20utf8"
        | "x-unicode20utf8" | "utf-16" | "utf-16le" | "utf-16be" | "unicode" | "csunicode"
        | "iso-10646-ucs-2" | "ucs-2" | "unicodefeff" | "unicodefffe" => MetaEncoding::Utf8,

        "ansi_x3.4-1968" | "ascii" | "cp1252" | "cp819" | "csisolatin1" | "ibm819"
        | "iso-8859-1" | "iso-ir-100" | "iso8859-1" | "iso88591" | "iso_8859-1"
        | "iso_8859-1:1987" | "l1" | "latin1" | "us-ascii" | "windows-1252" | "x-cp1252" => {
            MetaEncoding::Transcode("windows-1252")
        }
        "ibm866" | "866" | "cp866" | "csibm866" => MetaEncoding::Transcode("ibm866"),
        "iso-8859-2" | "csisolatin2" | "iso-ir-101" | "iso8859-2" | "iso88592" | "iso_8859-2"
        | "iso_8859-2:1987" | "l2" | "latin2" => MetaEncoding::Transcode("iso-8859-2"),
        "iso-8859-3" | "csisolatin3" | "iso-ir-109" | "iso8859-3" | "iso88593" | "iso_8859-3"
        | "iso_8859-3:1987" | "l3" | "latin3" => MetaEncoding::Transcode("iso-8859-3"),
        "iso-8859-4" | "csisolatin4" | "iso-ir-110" | "iso8859-4" | "iso88594" | "iso_8859-4"
        | "iso_8859-4:1987" | "l4" | "latin4" => MetaEncoding::Transcode("iso-8859-4"),
        "iso-8859-5" | "csisolatincyrillic" | "cyrillic" | "iso-ir-144" | "iso8859-5"
        | "iso88595" | "iso_8859-5" | "iso_8859-5:1988" => MetaEncoding::Transcode("iso-8859-5"),
        "iso-8859-6" | "arabic" | "asmo-708" | "csiso88596e" | "csiso88596i"
        | "csisolatinarabic" | "ecma-114" | "iso-8859-6-e" | "iso-8859-6-i" | "iso-ir-127"
        | "iso8859-6" | "iso88596" | "iso_8859-6" | "iso_8859-6:1987" => {
            MetaEncoding::Transcode("iso-8859-6")
        }
        "iso-8859-7" | "csisolatingreek" | "ecma-118" | "elot_928" | "greek" | "greek8"
        | "iso-ir-126" | "iso8859-7" | "iso88597" | "iso_8859-7" | "iso_8859-7:1987"
        | "sun_eu_greek" => MetaEncoding::Transcode("iso-8859-7"),
        "iso-8859-8" | "csiso88598e" | "csisolatinhebrew" | "hebrew" | "iso-8859-8-e"
        | "iso-ir-138" | "iso8859-8" | "iso88598" | "iso_8859-8" | "iso_8859-8:1988" | "visual" => {
            MetaEncoding::Transcode("iso-8859-8")
        }
        "iso-8859-8-i" | "csiso88598i" | "logical" => MetaEncoding::Transcode("iso-8859-8-i"),
        "iso-8859-10" | "csisolatin6" | "iso-ir-157" | "iso8859-10" | "iso885910" | "l6"
        | "latin6" => MetaEncoding::Transcode("iso-8859-10"),
        "iso-8859-13" | "iso8859-13" | "iso885913" => MetaEncoding::Transcode("iso-8859-13"),
        "iso-8859-14" | "iso8859-14" | "iso885914" => MetaEncoding::Transcode("iso-8859-14"),
        "iso-8859-15" | "csisolatin9" | "iso8859-15" | "iso885915" | "iso_8859-15" | "l9" => {
            MetaEncoding::Transcode("iso-8859-15")
        }
        "iso-8859-16" => MetaEncoding::Transcode("iso-8859-16"),
        "koi8-r" | "cskoi8r" | "koi" | "koi8" | "koi8_r" => MetaEncoding::Transcode("koi8-r"),
        "koi8-u" | "koi8-ru" => MetaEncoding::Transcode("koi8-u"),
        "macintosh" | "csmacintosh" | "mac" | "x-mac-roman" => MetaEncoding::Transcode("macintosh"),
        "windows-874" | "dos-874" | "iso-8859-11" | "iso8859-11" | "iso885911" | "tis-620" => {
            MetaEncoding::Transcode("windows-874")
        }
        "windows-1250" | "cp1250" | "x-cp1250" => MetaEncoding::Transcode("windows-1250"),
        "windows-1251" | "cp1251" | "x-cp1251" => MetaEncoding::Transcode("windows-1251"),
        "windows-1253" | "cp1253" | "x-cp1253" => MetaEncoding::Transcode("windows-1253"),
        "windows-1254" | "cp1254" | "csisolatin5" | "iso-8859-9" | "iso-ir-148" | "iso8859-9"
        | "iso88599" | "iso_8859-9" | "iso_8859-9:1989" | "l5" | "latin5" | "x-cp1254" => {
            MetaEncoding::Transcode("windows-1254")
        }
        "windows-1255" | "cp1255" | "x-cp1255" => MetaEncoding::Transcode("windows-1255"),
        "windows-1256" | "cp1256" | "x-cp1256" => MetaEncoding::Transcode("windows-1256"),
        "windows-1257" | "cp1257" | "x-cp1257" => MetaEncoding::Transcode("windows-1257"),
        "windows-1258" | "cp1258" | "x-cp1258" => MetaEncoding::Transcode("windows-1258"),
        "x-mac-cyrillic" | "x-mac-ukrainian" => MetaEncoding::Transcode("x-mac-cyrillic"),
        "gbk" | "chinese" | "csgb2312" | "csiso58gb231280" | "gb2312" | "gb_2312"
        | "gb_2312-80" | "iso-ir-58" | "x-gbk" => MetaEncoding::Transcode("gbk"),
        "gb18030" => MetaEncoding::Transcode("gb18030"),
        "big5" | "big5-hkscs" | "cn-big5" | "csbig5" | "x-x-big5" => {
            MetaEncoding::Transcode("big5")
        }
        "euc-jp" | "cseucpkdfmtjapanese" | "x-euc-jp" => MetaEncoding::Transcode("euc-jp"),
        "iso-2022-jp" | "csiso2022jp" => MetaEncoding::Transcode("iso-2022-jp"),
        "shift_jis" | "csshiftjis" | "ms932" | "ms_kanji" | "shift-jis" | "sjis"
        | "windows-31j" | "x-sjis" => MetaEncoding::Transcode("shift_jis"),
        "euc-kr" | "cseuckr" | "csksc56011987" | "iso-ir-149" | "korean" | "ks_c_5601-1987"
        | "ks_c_5601-1989" | "ksc5601" | "ksc_5601" | "windows-949" => {
            MetaEncoding::Transcode("euc-kr")
        }
        "x-user-defined" => MetaEncoding::Transcode("x-user-defined"),
        _ => MetaEncoding::Unknown,
    }
}
