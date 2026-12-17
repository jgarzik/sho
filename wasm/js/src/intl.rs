//! Foundational ECMA-402 `Intl` internationalization built-ins in pure Rust
//! (zero external crates), supporting BCP 47 tag canonicalization, built-in
//! `en`/`en-US`/`und` locale data, and UTC / fixed `±HH:MM` offset time zones.
//! Unsupported non-UTC IANA time zones fail explicitly with `RangeError`.

use crate::builtins::{
    alloc_rooted_empty_array, define_data, define_method, define_to_string_tag, link_ctor_proto,
    push_array_elem,
};
use crate::date::decompose;
use crate::gc::{JsFunction, JsObject, NativeFn, ObjectKind, PropertyAttrs};
use crate::host::host_clock_now_ms;
use crate::intern::SYM_WK_ITERATOR;
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsThrow, JsValue, to_integer_or_infinity};

// ---------------------------------------------------------------------------
// Public NativeFn & ObjectKind Payloads
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntlFn {
    GetCanonicalLocales,
    SupportedValuesOf,

    LocaleCtor,
    LocaleToString,
    LocaleMaximize,
    LocaleMinimize,
    LocaleGetBaseName,
    LocaleGetLanguage,
    LocaleGetScript,
    LocaleGetRegion,
    LocaleGetCalendar,
    LocaleGetCollation,
    LocaleGetHourCycle,
    LocaleGetCaseFirst,
    LocaleGetNumeric,
    LocaleGetNumberingSystem,

    CollatorCtor,
    CollatorSupportedLocalesOf,
    CollatorGetCompare,
    CollatorCompareCall,
    CollatorResolvedOptions,

    NumberFormatCtor,
    NumberFormatSupportedLocalesOf,
    NumberFormatGetFormat,
    NumberFormatFormatCall,
    NumberFormatFormatToParts,
    NumberFormatFormatRange,
    NumberFormatResolvedOptions,

    DateTimeFormatCtor,
    DateTimeFormatSupportedLocalesOf,
    DateTimeFormatGetFormat,
    DateTimeFormatFormatCall,
    DateTimeFormatFormatToParts,
    DateTimeFormatFormatRange,
    DateTimeFormatResolvedOptions,

    PluralRulesCtor,
    PluralRulesSupportedLocalesOf,
    PluralRulesSelect,
    PluralRulesSelectRange,
    PluralRulesResolvedOptions,

    ListFormatCtor,
    ListFormatSupportedLocalesOf,
    ListFormatFormat,
    ListFormatFormatToParts,
    ListFormatResolvedOptions,

    RelativeTimeFormatCtor,
    RelativeTimeFormatSupportedLocalesOf,
    RelativeTimeFormatFormat,
    RelativeTimeFormatFormatToParts,
    RelativeTimeFormatResolvedOptions,

    SegmenterCtor,
    SegmenterSupportedLocalesOf,
    SegmenterSegment,
    SegmenterResolvedOptions,
    SegmentsContaining,
    SegmentsIterator,
    SegmentIteratorNext,

    StringLocaleCompare,
    NumberToLocaleString,
    BigIntToLocaleString,
    DateToLocaleString,
    DateToLocaleDateString,
    DateToLocaleTimeString,
}

#[derive(Clone, Debug)]
pub enum IntlObject {
    Locale(IntlLocaleData),
    Collator(IntlCollatorData),
    NumberFormat(IntlNumberFormatData),
    DateTimeFormat(IntlDateTimeFormatData),
    PluralRules(IntlPluralRulesData),
    ListFormat(IntlListFormatData),
    RelativeTimeFormat(IntlRelativeTimeFormatData),
    Segmenter(IntlSegmenterData),
    Segments {
        granularity: SegmentGranularity,
        input: String,
    },
    SegmentIterator {
        segments: Vec<(usize, String, bool)>,
        input: String,
        granularity: SegmentGranularity,
        cursor: usize,
    },
}

impl IntlObject {
    /// Returns any GC-managed cached bound function stored inside this `Intl` object.
    #[inline]
    pub fn bound_fn_ref(&self) -> Option<GcRef> {
        match self {
            Self::Collator(c) => c.bound_compare,
            Self::NumberFormat(n) => n.bound_format,
            Self::DateTimeFormat(d) => d.bound_format,
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct IntlLocaleData {
    pub language: String,
    pub script: Option<String>,
    pub region: Option<String>,
    pub variants: Vec<String>,
    pub calendar: Option<String>,
    pub collation: Option<String>,
    pub hour_cycle: Option<String>,
    pub case_first: Option<String>,
    pub numeric: bool,
    pub numbering_system: Option<String>,
    pub full_tag: String,
}

#[derive(Clone, Debug)]
pub struct IntlCollatorData {
    pub locale: String,
    pub usage: String,
    pub sensitivity: String,
    pub ignore_punctuation: bool,
    pub numeric: bool,
    pub case_first: String,
    pub collation: String,
    pub bound_compare: Option<GcRef>,
}

#[derive(Clone, Debug)]
pub struct IntlNumberFormatData {
    pub locale: String,
    pub numbering_system: String,
    pub style: String,
    pub currency: Option<String>,
    pub currency_display: String,
    pub unit: Option<String>,
    pub unit_display: String,
    pub use_grouping: String,
    pub min_int_digits: usize,
    pub min_frac_digits: Option<usize>,
    pub max_frac_digits: Option<usize>,
    pub min_sig_digits: Option<usize>,
    pub max_sig_digits: Option<usize>,
    pub notation: String,
    pub compact_display: String,
    pub sign_display: String,
    pub bound_format: Option<GcRef>,
}

#[derive(Clone, Debug)]
pub struct IntlDateTimeFormatData {
    pub locale: String,
    pub calendar: String,
    pub numbering_system: String,
    pub time_zone: String,
    pub tz_offset_minutes: i32,
    pub hour_cycle: Option<String>,
    pub hour12: Option<bool>,
    pub date_style: Option<String>,
    pub time_style: Option<String>,
    pub weekday: Option<String>,
    pub era: Option<String>,
    pub year: Option<String>,
    pub month: Option<String>,
    pub day: Option<String>,
    pub hour: Option<String>,
    pub minute: Option<String>,
    pub second: Option<String>,
    pub fractional_second_digits: Option<u8>,
    pub time_zone_name: Option<String>,
    pub bound_format: Option<GcRef>,
}

#[derive(Clone, Debug)]
pub struct IntlPluralRulesData {
    pub locale: String,
    pub plural_type: String,
    pub min_int_digits: usize,
    pub min_frac_digits: Option<usize>,
    pub max_frac_digits: Option<usize>,
    pub min_sig_digits: Option<usize>,
    pub max_sig_digits: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct IntlListFormatData {
    pub locale: String,
    pub list_type: String,
    pub style: String,
}

#[derive(Clone, Debug)]
pub struct IntlRelativeTimeFormatData {
    pub locale: String,
    pub numbering_system: String,
    pub style: String,
    pub numeric: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentGranularity {
    Grapheme,
    Word,
    Sentence,
}

impl SegmentGranularity {
    fn as_str(self) -> &'static str {
        match self {
            Self::Grapheme => "grapheme",
            Self::Word => "word",
            Self::Sentence => "sentence",
        }
    }
}

#[derive(Clone, Debug)]
pub struct IntlSegmenterData {
    pub locale: String,
    pub granularity: SegmentGranularity,
}

// ---------------------------------------------------------------------------
// Installation
// ---------------------------------------------------------------------------

fn define_getter(rt: &mut Runtime, obj: GcRef, name: &str, f: IntlFn) {
    let sym = rt.interner.intern(name);
    let getter = rt.alloc_native_fn(&format!("get {name}"), NativeFn::Intl(f), 0, false);
    rt.define_own_accessor_property(
        obj,
        sym,
        JsValue::from_object(getter),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(false, true),
    );
}

pub fn install_intl_builtins(rt: &mut Runtime, global: GcRef) {
    let intl_obj = rt.alloc_object_with_proto(Some(rt.intrinsics.object_proto));
    // Attach immediately so `intl_obj` is GC-rooted across subsequent bootstrap allocations.
    define_data(
        rt,
        global,
        "Intl",
        JsValue::from_object(intl_obj),
        PropertyAttrs::METHOD_DEFAULT,
    );
    define_method(
        rt,
        intl_obj,
        "getCanonicalLocales",
        NativeFn::Intl(IntlFn::GetCanonicalLocales),
        1,
    );
    define_method(
        rt,
        intl_obj,
        "supportedValuesOf",
        NativeFn::Intl(IntlFn::SupportedValuesOf),
        1,
    );
    define_to_string_tag(rt, intl_obj, "Intl");

    // 1. Intl.Locale
    let loc_proto = rt.intrinsics.intl_locale_proto;
    let loc_ctor = rt.alloc_native_fn("Locale", NativeFn::Intl(IntlFn::LocaleCtor), 1, true);
    link_ctor_proto(rt, loc_ctor, loc_proto);
    define_method(
        rt,
        loc_proto,
        "toString",
        NativeFn::Intl(IntlFn::LocaleToString),
        0,
    );
    define_method(
        rt,
        loc_proto,
        "maximize",
        NativeFn::Intl(IntlFn::LocaleMaximize),
        0,
    );
    define_method(
        rt,
        loc_proto,
        "minimize",
        NativeFn::Intl(IntlFn::LocaleMinimize),
        0,
    );
    for (name, f) in [
        ("baseName", IntlFn::LocaleGetBaseName),
        ("language", IntlFn::LocaleGetLanguage),
        ("script", IntlFn::LocaleGetScript),
        ("region", IntlFn::LocaleGetRegion),
        ("calendar", IntlFn::LocaleGetCalendar),
        ("collation", IntlFn::LocaleGetCollation),
        ("hourCycle", IntlFn::LocaleGetHourCycle),
        ("caseFirst", IntlFn::LocaleGetCaseFirst),
        ("numeric", IntlFn::LocaleGetNumeric),
        ("numberingSystem", IntlFn::LocaleGetNumberingSystem),
    ] {
        define_getter(rt, loc_proto, name, f);
    }
    define_to_string_tag(rt, loc_proto, "Intl.Locale");
    define_data(
        rt,
        intl_obj,
        "Locale",
        JsValue::from_object(loc_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 2. Intl.Collator
    let col_proto = rt.intrinsics.intl_collator_proto;
    let col_ctor = rt.alloc_native_fn("Collator", NativeFn::Intl(IntlFn::CollatorCtor), 0, true);
    link_ctor_proto(rt, col_ctor, col_proto);
    define_method(
        rt,
        col_ctor,
        "supportedLocalesOf",
        NativeFn::Intl(IntlFn::CollatorSupportedLocalesOf),
        1,
    );
    define_getter(rt, col_proto, "compare", IntlFn::CollatorGetCompare);
    define_method(
        rt,
        col_proto,
        "resolvedOptions",
        NativeFn::Intl(IntlFn::CollatorResolvedOptions),
        0,
    );
    define_to_string_tag(rt, col_proto, "Intl.Collator");
    define_data(
        rt,
        intl_obj,
        "Collator",
        JsValue::from_object(col_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 3. Intl.NumberFormat
    let nf_proto = rt.intrinsics.intl_number_format_proto;
    let nf_ctor = rt.alloc_native_fn(
        "NumberFormat",
        NativeFn::Intl(IntlFn::NumberFormatCtor),
        0,
        true,
    );
    link_ctor_proto(rt, nf_ctor, nf_proto);
    define_method(
        rt,
        nf_ctor,
        "supportedLocalesOf",
        NativeFn::Intl(IntlFn::NumberFormatSupportedLocalesOf),
        1,
    );
    define_getter(rt, nf_proto, "format", IntlFn::NumberFormatGetFormat);
    define_method(
        rt,
        nf_proto,
        "formatToParts",
        NativeFn::Intl(IntlFn::NumberFormatFormatToParts),
        1,
    );
    define_method(
        rt,
        nf_proto,
        "formatRange",
        NativeFn::Intl(IntlFn::NumberFormatFormatRange),
        2,
    );
    define_method(
        rt,
        nf_proto,
        "resolvedOptions",
        NativeFn::Intl(IntlFn::NumberFormatResolvedOptions),
        0,
    );
    define_to_string_tag(rt, nf_proto, "Intl.NumberFormat");
    define_data(
        rt,
        intl_obj,
        "NumberFormat",
        JsValue::from_object(nf_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 4. Intl.DateTimeFormat
    let dtf_proto = rt.intrinsics.intl_date_time_format_proto;
    let dtf_ctor = rt.alloc_native_fn(
        "DateTimeFormat",
        NativeFn::Intl(IntlFn::DateTimeFormatCtor),
        0,
        true,
    );
    link_ctor_proto(rt, dtf_ctor, dtf_proto);
    define_method(
        rt,
        dtf_ctor,
        "supportedLocalesOf",
        NativeFn::Intl(IntlFn::DateTimeFormatSupportedLocalesOf),
        1,
    );
    define_getter(rt, dtf_proto, "format", IntlFn::DateTimeFormatGetFormat);
    define_method(
        rt,
        dtf_proto,
        "formatToParts",
        NativeFn::Intl(IntlFn::DateTimeFormatFormatToParts),
        1,
    );
    define_method(
        rt,
        dtf_proto,
        "formatRange",
        NativeFn::Intl(IntlFn::DateTimeFormatFormatRange),
        2,
    );
    define_method(
        rt,
        dtf_proto,
        "resolvedOptions",
        NativeFn::Intl(IntlFn::DateTimeFormatResolvedOptions),
        0,
    );
    define_to_string_tag(rt, dtf_proto, "Intl.DateTimeFormat");
    define_data(
        rt,
        intl_obj,
        "DateTimeFormat",
        JsValue::from_object(dtf_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 5. Intl.PluralRules
    let pr_proto = rt.intrinsics.intl_plural_rules_proto;
    let pr_ctor = rt.alloc_native_fn(
        "PluralRules",
        NativeFn::Intl(IntlFn::PluralRulesCtor),
        0,
        true,
    );
    link_ctor_proto(rt, pr_ctor, pr_proto);
    define_method(
        rt,
        pr_ctor,
        "supportedLocalesOf",
        NativeFn::Intl(IntlFn::PluralRulesSupportedLocalesOf),
        1,
    );
    define_method(
        rt,
        pr_proto,
        "select",
        NativeFn::Intl(IntlFn::PluralRulesSelect),
        1,
    );
    define_method(
        rt,
        pr_proto,
        "selectRange",
        NativeFn::Intl(IntlFn::PluralRulesSelectRange),
        2,
    );
    define_method(
        rt,
        pr_proto,
        "resolvedOptions",
        NativeFn::Intl(IntlFn::PluralRulesResolvedOptions),
        0,
    );
    define_to_string_tag(rt, pr_proto, "Intl.PluralRules");
    define_data(
        rt,
        intl_obj,
        "PluralRules",
        JsValue::from_object(pr_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 6. Intl.ListFormat
    let lf_proto = rt.intrinsics.intl_list_format_proto;
    let lf_ctor = rt.alloc_native_fn(
        "ListFormat",
        NativeFn::Intl(IntlFn::ListFormatCtor),
        0,
        true,
    );
    link_ctor_proto(rt, lf_ctor, lf_proto);
    define_method(
        rt,
        lf_ctor,
        "supportedLocalesOf",
        NativeFn::Intl(IntlFn::ListFormatSupportedLocalesOf),
        1,
    );
    define_method(
        rt,
        lf_proto,
        "format",
        NativeFn::Intl(IntlFn::ListFormatFormat),
        1,
    );
    define_method(
        rt,
        lf_proto,
        "formatToParts",
        NativeFn::Intl(IntlFn::ListFormatFormatToParts),
        1,
    );
    define_method(
        rt,
        lf_proto,
        "resolvedOptions",
        NativeFn::Intl(IntlFn::ListFormatResolvedOptions),
        0,
    );
    define_to_string_tag(rt, lf_proto, "Intl.ListFormat");
    define_data(
        rt,
        intl_obj,
        "ListFormat",
        JsValue::from_object(lf_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 7. Intl.RelativeTimeFormat
    let rtf_proto = rt.intrinsics.intl_relative_time_format_proto;
    let rtf_ctor = rt.alloc_native_fn(
        "RelativeTimeFormat",
        NativeFn::Intl(IntlFn::RelativeTimeFormatCtor),
        0,
        true,
    );
    link_ctor_proto(rt, rtf_ctor, rtf_proto);
    define_method(
        rt,
        rtf_ctor,
        "supportedLocalesOf",
        NativeFn::Intl(IntlFn::RelativeTimeFormatSupportedLocalesOf),
        1,
    );
    define_method(
        rt,
        rtf_proto,
        "format",
        NativeFn::Intl(IntlFn::RelativeTimeFormatFormat),
        2,
    );
    define_method(
        rt,
        rtf_proto,
        "formatToParts",
        NativeFn::Intl(IntlFn::RelativeTimeFormatFormatToParts),
        2,
    );
    define_method(
        rt,
        rtf_proto,
        "resolvedOptions",
        NativeFn::Intl(IntlFn::RelativeTimeFormatResolvedOptions),
        0,
    );
    define_to_string_tag(rt, rtf_proto, "Intl.RelativeTimeFormat");
    define_data(
        rt,
        intl_obj,
        "RelativeTimeFormat",
        JsValue::from_object(rtf_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 8. Intl.Segmenter, %SegmentsPrototype%, %SegmentIteratorPrototype%
    let seg_proto = rt.intrinsics.intl_segmenter_proto;
    let seg_ctor = rt.alloc_native_fn("Segmenter", NativeFn::Intl(IntlFn::SegmenterCtor), 0, true);
    link_ctor_proto(rt, seg_ctor, seg_proto);
    define_method(
        rt,
        seg_ctor,
        "supportedLocalesOf",
        NativeFn::Intl(IntlFn::SegmenterSupportedLocalesOf),
        1,
    );
    define_method(
        rt,
        seg_proto,
        "segment",
        NativeFn::Intl(IntlFn::SegmenterSegment),
        1,
    );
    define_method(
        rt,
        seg_proto,
        "resolvedOptions",
        NativeFn::Intl(IntlFn::SegmenterResolvedOptions),
        0,
    );
    define_to_string_tag(rt, seg_proto, "Intl.Segmenter");
    define_data(
        rt,
        intl_obj,
        "Segmenter",
        JsValue::from_object(seg_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    let segs_proto = rt.intrinsics.intl_segments_proto;
    define_method(
        rt,
        segs_proto,
        "containing",
        NativeFn::Intl(IntlFn::SegmentsContaining),
        1,
    );
    let segs_iter_fn = rt.alloc_native_fn(
        "[Symbol.iterator]",
        NativeFn::Intl(IntlFn::SegmentsIterator),
        0,
        false,
    );
    rt.define_own_data_property(
        segs_proto,
        SYM_WK_ITERATOR,
        JsValue::from_object(segs_iter_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );

    let seg_iter_proto = rt.intrinsics.intl_segment_iterator_proto;
    define_method(
        rt,
        seg_iter_proto,
        "next",
        NativeFn::Intl(IntlFn::SegmentIteratorNext),
        0,
    );
    define_to_string_tag(rt, seg_iter_proto, "Segmenter String Iterator");

    // 9. Wire ECMA-402 String / Number / BigInt / Date toLocale* overrides
    let str_proto = rt.intrinsics.string_proto;
    define_method(
        rt,
        str_proto,
        "localeCompare",
        NativeFn::Intl(IntlFn::StringLocaleCompare),
        1,
    );
    let num_proto = rt.intrinsics.number_proto;
    define_method(
        rt,
        num_proto,
        "toLocaleString",
        NativeFn::Intl(IntlFn::NumberToLocaleString),
        0,
    );
    let bi_proto = rt.intrinsics.bigint_proto;
    define_method(
        rt,
        bi_proto,
        "toLocaleString",
        NativeFn::Intl(IntlFn::BigIntToLocaleString),
        0,
    );
    let date_proto = rt.intrinsics.date_proto;
    define_method(
        rt,
        date_proto,
        "toLocaleString",
        NativeFn::Intl(IntlFn::DateToLocaleString),
        0,
    );
    define_method(
        rt,
        date_proto,
        "toLocaleDateString",
        NativeFn::Intl(IntlFn::DateToLocaleDateString),
        0,
    );
    define_method(
        rt,
        date_proto,
        "toLocaleTimeString",
        NativeFn::Intl(IntlFn::DateToLocaleTimeString),
        0,
    );
}

// ---------------------------------------------------------------------------
// BCP 47 Parsing & Canonicalization
// ---------------------------------------------------------------------------

fn is_ascii_alpha(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphabetic())
}

fn is_ascii_alnum(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric())
}

fn is_variant_subtag(s: &str) -> bool {
    let bytes = s.as_bytes();
    (bytes.len() >= 5 && bytes.len() <= 8 && is_ascii_alnum(s))
        || (bytes.len() == 4 && bytes[0].is_ascii_digit() && is_ascii_alnum(s))
}

fn canonicalize_language(lang: &str) -> String {
    let lower = lang.to_ascii_lowercase();
    match lower.as_str() {
        "iw" => "he".to_owned(),
        "in" => "id".to_owned(),
        "ji" => "yi".to_owned(),
        "mo" => "ro".to_owned(),
        _ => lower,
    }
}

fn parse_bcp47(tag: &str) -> Result<IntlLocaleData, String> {
    if tag.is_empty() || tag.starts_with('-') || tag.ends_with('-') || tag.contains("--") {
        return Err(format!("Invalid language tag: {tag}"));
    }
    let parts: Vec<&str> = tag.split('-').collect();
    if parts.is_empty() {
        return Err(format!("Invalid language tag: {tag}"));
    }
    let lang_raw = parts[0];
    if !(is_ascii_alpha(lang_raw)
        && ((2..=3).contains(&lang_raw.len()) || (5..=8).contains(&lang_raw.len())))
    {
        return Err(format!("Invalid language subtag: {tag}"));
    }
    let language = canonicalize_language(lang_raw);
    let mut i = 1usize;

    // Optional 4-letter script subtag
    let mut script = None;
    if i < parts.len() && parts[i].len() == 4 && is_ascii_alpha(parts[i]) {
        let mut s = parts[i].to_ascii_lowercase();
        if let Some(first) = s.get_mut(0..1) {
            first.make_ascii_uppercase();
        }
        script = Some(s);
        i += 1;
    }

    // Optional region subtag (2 alpha or 3 digit)
    let mut region = None;
    if i < parts.len()
        && ((parts[i].len() == 2 && is_ascii_alpha(parts[i]))
            || (parts[i].len() == 3 && parts[i].bytes().all(|b| b.is_ascii_digit())))
    {
        region = Some(parts[i].to_ascii_uppercase());
        i += 1;
    }

    // Optional variant subtags (no duplicates)
    let mut variants: Vec<String> = Vec::new();
    while i < parts.len() && parts[i].len() > 1 && is_variant_subtag(parts[i]) {
        let v = parts[i].to_ascii_lowercase();
        if variants.contains(&v) {
            return Err(format!("Duplicate variant subtag in tag: {tag}"));
        }
        variants.push(v);
        i += 1;
    }
    variants.sort();

    // Optional extensions (`-u-...`, `-t-...`, `-x-...`, etc.)
    let mut seen_singletons: Vec<u8> = Vec::new();
    let mut u_attrs: Vec<String> = Vec::new();
    let mut u_kws: Vec<(String, String)> = Vec::new();
    let mut other_exts: Vec<(u8, Vec<String>)> = Vec::new();
    let mut private_use: Vec<String> = Vec::new();

    while i < parts.len() {
        let sub = parts[i];
        if sub.len() != 1 || !is_ascii_alnum(sub) {
            return Err(format!("Invalid subtag `{sub}` in language tag: {tag}"));
        }
        let singleton = sub.as_bytes()[0].to_ascii_lowercase();
        i += 1;
        if singleton == b'x' {
            let start = i;
            while i < parts.len() {
                if !((1..=8).contains(&parts[i].len()) && is_ascii_alnum(parts[i])) {
                    return Err(format!("Invalid private-use subtag in tag: {tag}"));
                }
                private_use.push(parts[i].to_ascii_lowercase());
                i += 1;
            }
            if i == start {
                return Err(format!("Empty private-use extension in tag: {tag}"));
            }
            break;
        }
        if seen_singletons.contains(&singleton) {
            return Err(format!("Duplicate extension singleton in tag: {tag}"));
        }
        seen_singletons.push(singleton);
        let start = i;
        while i < parts.len() && parts[i].len() > 1 {
            if !((2..=8).contains(&parts[i].len()) && is_ascii_alnum(parts[i])) {
                return Err(format!("Invalid extension subtag in tag: {tag}"));
            }
            i += 1;
        }
        if i == start {
            return Err(format!("Empty extension in tag: {tag}"));
        }
        let ext_parts = &parts[start..i];
        if singleton == b'u' {
            let mut j = 0usize;
            while j < ext_parts.len() && ext_parts[j].len() >= 3 {
                let a = ext_parts[j].to_ascii_lowercase();
                if !u_attrs.contains(&a) {
                    u_attrs.push(a);
                }
                j += 1;
            }
            while j < ext_parts.len() {
                if ext_parts[j].len() != 2 || !is_ascii_alnum(ext_parts[j]) {
                    return Err(format!("Invalid Unicode extension key in tag: {tag}"));
                }
                let key = ext_parts[j].to_ascii_lowercase();
                j += 1;
                let mut vals = Vec::new();
                while j < ext_parts.len() && ext_parts[j].len() >= 3 {
                    vals.push(ext_parts[j].to_ascii_lowercase());
                    j += 1;
                }
                let val_str = if vals.is_empty() || (vals.len() == 1 && vals[0] == "true") {
                    String::new()
                } else {
                    vals.join("-")
                };
                if !u_kws.iter().any(|(k, _)| k == &key) {
                    u_kws.push((key, val_str));
                }
            }
        } else {
            other_exts.push((
                singleton,
                ext_parts.iter().map(|s| s.to_ascii_lowercase()).collect(),
            ));
        }
    }

    u_attrs.sort();
    u_kws.sort_by(|a, b| a.0.cmp(&b.0));
    other_exts.sort_by_key(|(s, _)| *s);

    let mut calendar = None;
    let mut collation = None;
    let mut hour_cycle = None;
    let mut case_first = None;
    let mut numeric = false;
    let mut numbering_system = None;
    for (k, v) in &u_kws {
        match k.as_str() {
            "ca" if !v.is_empty() => calendar = Some(v.clone()),
            "co" if !v.is_empty() => collation = Some(v.clone()),
            "hc" if matches!(v.as_str(), "h11" | "h12" | "h23" | "h24") => {
                hour_cycle = Some(v.clone());
            }
            "kf" if matches!(v.as_str(), "upper" | "lower" | "false") => {
                case_first = Some(v.clone());
            }
            "kn" => numeric = v.is_empty() || v == "true",
            "nu" if !v.is_empty() => numbering_system = Some(v.clone()),
            _ => {}
        }
    }

    let mut data = IntlLocaleData {
        language,
        script,
        region,
        variants,
        calendar,
        collation,
        hour_cycle,
        case_first,
        numeric,
        numbering_system,
        full_tag: String::new(),
    };
    data.full_tag = format_bcp47_tag(&data, &u_attrs, &u_kws, &other_exts, &private_use);
    Ok(data)
}

fn format_bcp47_base(data: &IntlLocaleData) -> String {
    let mut out = data.language.clone();
    if let Some(s) = &data.script {
        out.push('-');
        out.push_str(s);
    }
    if let Some(r) = &data.region {
        out.push('-');
        out.push_str(r);
    }
    for v in &data.variants {
        out.push('-');
        out.push_str(v);
    }
    out
}

fn format_bcp47_tag(
    data: &IntlLocaleData,
    u_attrs: &[String],
    u_kws: &[(String, String)],
    other_exts: &[(u8, Vec<String>)],
    private_use: &[String],
) -> String {
    let mut out = format_bcp47_base(data);
    let mut all_exts: Vec<(u8, String)> = Vec::new();
    if !u_attrs.is_empty() || !u_kws.is_empty() {
        let mut u_parts: Vec<String> = u_attrs.to_vec();
        for (k, v) in u_kws {
            u_parts.push(k.clone());
            if !v.is_empty() {
                u_parts.push(v.clone());
            }
        }
        all_exts.push((b'u', u_parts.join("-")));
    }
    for (s, parts) in other_exts {
        all_exts.push((*s, parts.join("-")));
    }
    all_exts.sort_by_key(|(s, _)| *s);
    for (s, body) in all_exts {
        out.push('-');
        out.push(s as char);
        out.push('-');
        out.push_str(&body);
    }
    if !private_use.is_empty() {
        out.push_str("-x-");
        out.push_str(&private_use.join("-"));
    }
    out
}

fn rebuild_locale_tag(data: &mut IntlLocaleData) {
    let mut kws: Vec<(String, String)> = Vec::new();
    if let Some(v) = &data.calendar {
        kws.push(("ca".to_owned(), v.clone()));
    }
    if let Some(v) = &data.collation {
        kws.push(("co".to_owned(), v.clone()));
    }
    if let Some(v) = &data.hour_cycle {
        kws.push(("hc".to_owned(), v.clone()));
    }
    if let Some(v) = &data.case_first {
        kws.push(("kf".to_owned(), v.clone()));
    }
    if data.numeric {
        kws.push(("kn".to_owned(), String::new()));
    }
    if let Some(v) = &data.numbering_system {
        kws.push(("nu".to_owned(), v.clone()));
    }
    kws.sort_by(|a, b| a.0.cmp(&b.0));
    data.full_tag = format_bcp47_tag(data, &[], &kws, &[], &[]);
}

/// ECMA-402 `CanonicalizeLocaleList(locales)`.
fn canonicalize_locale_list(rt: &mut Runtime, locales: JsValue) -> JsResult<Vec<IntlLocaleData>> {
    if locales.is_undefined() {
        return Ok(Vec::new());
    }
    let mut raw_tags: Vec<String> = Vec::new();
    if locales.is_string() {
        raw_tags.push(rt.to_string_rust(locales)?);
    } else if let Some(r) = locales.as_object_ref()
        && let ObjectKind::Intl(box_obj) = &rt.heap.get_object(r).kind
        && let IntlObject::Locale(loc) = box_obj.as_ref()
    {
        return Ok(vec![loc.clone()]);
    } else {
        let obj = to_object_val(rt, locales)?;
        let saved = rt.shadow.sp();
        let res = (|| -> JsResult<()> {
            rt.root_push(obj)?;
            let len_val = rt.get_property_sym(obj, crate::intern::SYM_LENGTH)?;
            let len = to_integer_or_infinity(rt.to_number(len_val)?).clamp(0.0, 10_000.0) as usize;
            for k in 0..len {
                let key = JsValue::from_i32(k as i32);
                let k_present = if let Some(obj_ref) = obj.as_object_ref() {
                    let sym = rt.to_property_key(key)?;
                    crate::proxy::mop_has_property(rt, obj_ref, sym)?
                } else {
                    false
                };
                if k_present {
                    let elem = rt.get_property_val(obj, key)?;
                    if !elem.is_string() && !elem.is_object() {
                        rt.throw_type_error("Language tag must be a string or object");
                        return Err(JsThrow);
                    }
                    let tag = if let Some(er) = elem.as_object_ref()
                        && let ObjectKind::Intl(box_obj) = &rt.heap.get_object(er).kind
                        && let IntlObject::Locale(loc) = box_obj.as_ref()
                    {
                        loc.full_tag.clone()
                    } else {
                        rt.to_string_rust(elem)?
                    };
                    raw_tags.push(tag);
                }
            }
            Ok(())
        })();
        rt.shadow.pop_to(saved);
        res?;
    }

    let mut out: Vec<IntlLocaleData> = Vec::new();
    for tag in raw_tags {
        let parsed = match parse_bcp47(&tag) {
            Ok(p) => p,
            Err(msg) => {
                rt.throw_range_error(&msg);
                return Err(JsThrow);
            }
        };
        if !out
            .iter()
            .any(|existing| existing.full_tag == parsed.full_tag)
        {
            out.push(parsed);
        }
    }
    Ok(out)
}

fn resolve_locale(requested: &[IntlLocaleData]) -> (String, Option<&IntlLocaleData>) {
    for loc in requested {
        if loc.language == "en" {
            let resolved = match loc.region.as_deref() {
                Some("US") => "en-US".to_owned(),
                Some(r) => format!("en-{r}"),
                None => "en".to_owned(),
            };
            return (resolved, Some(loc));
        }
        if loc.language == "und" {
            return ("en-US".to_owned(), Some(loc));
        }
    }
    ("en-US".to_owned(), requested.first())
}

fn supported_locales_of(rt: &mut Runtime, locales: JsValue, options: JsValue) -> JsResult<JsValue> {
    if !options.is_undefined() {
        let opts = to_object_val(rt, options)?;
        let saved = rt.shadow.sp();
        let res = (|| -> JsResult<()> {
            rt.root_push(opts)?;
            if let Some(matcher) = get_string_opt(rt, opts, "localeMatcher")?
                && !matches!(matcher.as_str(), "lookup" | "best fit")
            {
                rt.throw_range_error(&format!("Invalid localeMatcher: {matcher}"));
                return Err(JsThrow);
            }
            Ok(())
        })();
        rt.shadow.pop_to(saved);
        res?;
    }
    let requested = canonicalize_locale_list(rt, locales)?;
    let (saved, arr_val, arr_ref) = alloc_rooted_empty_array(rt)?;
    for loc in requested {
        if loc.language == "en" || loc.language == "und" {
            let s = rt.alloc_string(loc.full_tag.as_str());
            push_array_elem(rt, arr_ref, s);
        }
    }
    rt.shadow.pop_to(saved);
    Ok(arr_val)
}

fn get_string_opt(rt: &mut Runtime, opts: JsValue, name: &str) -> JsResult<Option<String>> {
    if opts.is_undefined() {
        return Ok(None);
    }
    let sym = rt.interner.intern(name);
    let val = rt.get_property_sym(opts, sym)?;
    if val.is_undefined() {
        return Ok(None);
    }
    Ok(Some(rt.to_string_rust(val)?))
}

fn get_bool_opt(rt: &mut Runtime, opts: JsValue, name: &str) -> JsResult<Option<bool>> {
    if opts.is_undefined() {
        return Ok(None);
    }
    let sym = rt.interner.intern(name);
    let val = rt.get_property_sym(opts, sym)?;
    if val.is_undefined() {
        return Ok(None);
    }
    Ok(Some(rt.to_boolean(val)))
}

fn get_int_opt(
    rt: &mut Runtime,
    opts: JsValue,
    name: &str,
    min: usize,
    max: usize,
) -> JsResult<Option<usize>> {
    if opts.is_undefined() {
        return Ok(None);
    }
    let sym = rt.interner.intern(name);
    let val = rt.get_property_sym(opts, sym)?;
    if val.is_undefined() {
        return Ok(None);
    }
    let n = rt.to_number(val)?;
    if !n.is_finite() || n < min as f64 || n > max as f64 {
        rt.throw_range_error(&format!("Option `{name}` out of range ({min}..={max})"));
        return Err(JsThrow);
    }
    Ok(Some(n.floor() as usize))
}

fn parse_time_zone(tz: &str) -> Result<(String, i32), String> {
    if tz.eq_ignore_ascii_case("UTC")
        || tz.eq_ignore_ascii_case("Etc/UTC")
        || tz.eq_ignore_ascii_case("Etc/GMT")
        || tz.eq_ignore_ascii_case("GMT")
        || tz == "Z"
    {
        return Ok(("UTC".to_owned(), 0));
    }
    // Fixed UTC offset: `±HH:MM` or `±HHMM`
    let b = tz.as_bytes();
    if b.iter().all(u8::is_ascii)
        && ((b.len() == 6 && (b[0] == b'+' || b[0] == b'-') && b[3] == b':')
            || (b.len() == 5 && (b[0] == b'+' || b[0] == b'-')))
    {
        let sign = if b[0] == b'-' { -1 } else { 1 };
        let hh_str = &tz[1..3];
        let mm_str = if b.len() == 6 { &tz[4..6] } else { &tz[3..5] };
        if let (Ok(hh), Ok(mm)) = (hh_str.parse::<i32>(), mm_str.parse::<i32>())
            && (0..=23).contains(&hh)
            && (0..=59).contains(&mm)
        {
            let total = sign * (hh * 60 + mm);
            let canon = if total == 0 {
                "+00:00".to_owned()
            } else {
                format!("{}{:02}:{:02}", if sign < 0 { '-' } else { '+' }, hh, mm)
            };
            return Ok((canon, total));
        }
    }
    Err(format!(
        "Unsupported time zone `{tz}` (only UTC and fixed ±HH:MM offsets are supported)"
    ))
}

// ---------------------------------------------------------------------------
// Collator Implementation
// ---------------------------------------------------------------------------

fn validate_locale_matcher(rt: &mut Runtime, opts: JsValue) -> JsResult<()> {
    if opts.is_undefined() {
        return Ok(());
    }
    if let Some(matcher) = get_string_opt(rt, opts, "localeMatcher")?
        && !matches!(matcher.as_str(), "lookup" | "best fit")
    {
        rt.throw_range_error(&format!("Invalid localeMatcher: {matcher}"));
        return Err(JsThrow);
    }
    Ok(())
}

fn require_options_object(rt: &mut Runtime, options: JsValue) -> JsResult<JsValue> {
    if options.is_undefined() {
        Ok(JsValue::UNDEFINED)
    } else if options.is_object() {
        Ok(options)
    } else {
        rt.throw_type_error("Intl options argument must be an object");
        Err(JsThrow)
    }
}

fn build_collator(
    rt: &mut Runtime,
    locales: JsValue,
    options: JsValue,
) -> JsResult<IntlCollatorData> {
    let requested = canonicalize_locale_list(rt, locales)?;
    let (locale, matched) = resolve_locale(&requested);
    let opts = if options.is_undefined() {
        JsValue::UNDEFINED
    } else {
        to_object_val(rt, options)?
    };
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<IntlCollatorData> {
        if opts.is_object() {
            rt.root_push(opts)?;
        }
        validate_locale_matcher(rt, opts)?;
        let usage = match get_string_opt(rt, opts, "usage")? {
            None => "sort".to_owned(),
            Some(u) if u == "sort" || u == "search" => u,
            Some(u) => {
                rt.throw_range_error(&format!("Invalid Collator usage: {u}"));
                return Err(JsThrow);
            }
        };
        let sensitivity = match get_string_opt(rt, opts, "sensitivity")? {
            None => "variant".to_owned(),
            Some(s) if matches!(s.as_str(), "base" | "accent" | "case" | "variant") => s,
            Some(s) => {
                rt.throw_range_error(&format!("Invalid Collator sensitivity: {s}"));
                return Err(JsThrow);
            }
        };
        let ignore_punctuation = get_bool_opt(rt, opts, "ignorePunctuation")?.unwrap_or(false);
        let numeric = get_bool_opt(rt, opts, "numeric")?
            .unwrap_or_else(|| matched.is_some_and(|m| m.numeric));
        let case_first = match get_string_opt(rt, opts, "caseFirst")? {
            Some(cf) if matches!(cf.as_str(), "upper" | "lower" | "false") => cf,
            Some(cf) => {
                rt.throw_range_error(&format!("Invalid Collator caseFirst: {cf}"));
                return Err(JsThrow);
            }
            None => matched
                .and_then(|m| m.case_first.clone())
                .unwrap_or_else(|| "false".to_owned()),
        };
        let collation = get_string_opt(rt, opts, "collation")?
            .or_else(|| matched.and_then(|m| m.collation.clone()))
            .unwrap_or_else(|| "default".to_owned());

        Ok(IntlCollatorData {
            locale,
            usage,
            sensitivity,
            ignore_punctuation,
            numeric,
            case_first,
            collation,
            bound_compare: None,
        })
    })();
    rt.shadow.pop_to(saved);
    res
}

fn strip_ascii_punct(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_ascii_punctuation() && !c.is_whitespace())
        .collect()
}

/// Maps a Latin character (ASCII, Latin-1 Supplement, Latin Extended-A) to
/// `(base_lowercase, accent_weight, is_uppercase)` for multi-level UCA collation.
fn latin_collation_weights(ch: char) -> (char, u16, bool) {
    if ch.is_ascii_uppercase() {
        return (ch.to_ascii_lowercase(), 0, true);
    }
    if ch.is_ascii_lowercase() {
        return (ch, 0, false);
    }
    match ch {
        'À' => ('a', 2, true),
        'Á' => ('a', 1, true),
        'Â' => ('a', 3, true),
        'Ã' => ('a', 5, true),
        'Ä' => ('a', 4, true),
        'Å' => ('a', 6, true),
        'à' => ('a', 2, false),
        'á' => ('a', 1, false),
        'â' => ('a', 3, false),
        'ã' => ('a', 5, false),
        'ä' => ('a', 4, false),
        'å' => ('a', 6, false),
        'Ç' => ('c', 1, true),
        'ç' => ('c', 1, false),
        'È' => ('e', 2, true),
        'É' => ('e', 1, true),
        'Ê' => ('e', 3, true),
        'Ë' => ('e', 4, true),
        'è' => ('e', 2, false),
        'é' => ('e', 1, false),
        'ê' => ('e', 3, false),
        'ë' => ('e', 4, false),
        'Ì' => ('i', 2, true),
        'Í' => ('i', 1, true),
        'Î' => ('i', 3, true),
        'Ï' => ('i', 4, true),
        'ì' => ('i', 2, false),
        'í' => ('i', 1, false),
        'î' => ('i', 3, false),
        'ï' => ('i', 4, false),
        'Ñ' => ('n', 5, true),
        'ñ' => ('n', 5, false),
        'Ò' => ('o', 2, true),
        'Ó' => ('o', 1, true),
        'Ô' => ('o', 3, true),
        'Õ' => ('o', 5, true),
        'Ö' => ('o', 4, true),
        'Ø' => ('o', 7, true),
        'ò' => ('o', 2, false),
        'ó' => ('o', 1, false),
        'ô' => ('o', 3, false),
        'õ' => ('o', 5, false),
        'ö' => ('o', 4, false),
        'ø' => ('o', 7, false),
        'Ù' => ('u', 2, true),
        'Ú' => ('u', 1, true),
        'Û' => ('u', 3, true),
        'Ü' => ('u', 4, true),
        'ù' => ('u', 2, false),
        'ú' => ('u', 1, false),
        'û' => ('u', 3, false),
        'ü' => ('u', 4, false),
        'Ý' => ('y', 1, true),
        'ý' => ('y', 1, false),
        'ÿ' => ('y', 4, false),
        'Ÿ' => ('y', 4, true),
        'Ā' => ('a', 8, true),
        'ā' => ('a', 8, false),
        'Ă' => ('a', 9, true),
        'ă' => ('a', 9, false),
        'Ą' => ('a', 10, true),
        'ą' => ('a', 10, false),
        'Ć' => ('c', 2, true),
        'ć' => ('c', 2, false),
        'Č' => ('c', 3, true),
        'č' => ('c', 3, false),
        'Ď' => ('d', 1, true),
        'ď' => ('d', 1, false),
        'Ē' => ('e', 8, true),
        'ē' => ('e', 8, false),
        'Ě' => ('e', 9, true),
        'ě' => ('e', 9, false),
        'Ę' => ('e', 10, true),
        'ę' => ('e', 10, false),
        'Ł' => ('l', 1, true),
        'ł' => ('l', 1, false),
        'Ń' => ('n', 1, true),
        'ń' => ('n', 1, false),
        'Ň' => ('n', 2, true),
        'ň' => ('n', 2, false),
        'Ō' => ('o', 8, true),
        'ō' => ('o', 8, false),
        'Ő' => ('o', 9, true),
        'ő' => ('o', 9, false),
        'Ŕ' => ('r', 1, true),
        'ŕ' => ('r', 1, false),
        'Ř' => ('r', 2, true),
        'ř' => ('r', 2, false),
        'Ś' => ('s', 1, true),
        'ś' => ('s', 1, false),
        'Ş' => ('s', 2, true),
        'ş' => ('s', 2, false),
        'Š' => ('s', 3, true),
        'š' => ('s', 3, false),
        'Ť' => ('t', 1, true),
        'ť' => ('t', 1, false),
        'Ū' => ('u', 8, true),
        'ū' => ('u', 8, false),
        'Ů' => ('u', 9, true),
        'ů' => ('u', 9, false),
        'Ű' => ('u', 10, true),
        'ű' => ('u', 10, false),
        'Ź' => ('z', 1, true),
        'ź' => ('z', 1, false),
        'Ż' => ('z', 2, true),
        'ż' => ('z', 2, false),
        'Ž' => ('z', 3, true),
        'ž' => ('z', 3, false),
        _ => (ch, 0, ch.is_uppercase()),
    }
}

fn combining_diacritic_weight(ch: char) -> Option<u16> {
    let cp = ch as u32;
    if !(0x0300..=0x036F).contains(&cp) {
        return None;
    }
    Some(match cp {
        0x0301 => 1, // acute
        0x0300 => 2, // grave
        0x0302 => 3, // circumflex
        0x0308 => 4, // diaeresis
        0x0303 => 5, // tilde
        0x030A => 6, // ring above
        0x0327 => 1, // cedilla
        _ => (cp - 0x0300 + 20) as u16,
    })
}

enum CollationElem {
    Char {
        base: char,
        accent: u16,
        is_upper: bool,
        raw: char,
    },
    Number(String),
}

fn tokenize_collation(s: &str, numeric: bool) -> Vec<CollationElem> {
    let chars: Vec<char> = s.chars().collect();
    let mut elems = Vec::with_capacity(chars.len());
    let mut i = 0usize;
    while i < chars.len() {
        if numeric && chars[i].is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let digits: String = chars[start..i].iter().collect();
            let trimmed = digits.trim_start_matches('0');
            elems.push(CollationElem::Number(trimmed.to_owned()));
            continue;
        }
        let c = chars[i];
        i += 1;
        let (base, mut accent, is_upper) = latin_collation_weights(c);
        while i < chars.len()
            && let Some(dw) = combining_diacritic_weight(chars[i])
        {
            if accent == 0 {
                accent = dw;
            } else {
                accent = accent.saturating_mul(31).saturating_add(dw);
            }
            i += 1;
        }
        elems.push(CollationElem::Char {
            base,
            accent,
            is_upper,
            raw: c,
        });
    }
    elems
}

fn collate_strings(cfg: &IntlCollatorData, a: &str, b: &str) -> i32 {
    let a_owned;
    let b_owned;
    let (sa, sb) = if cfg.ignore_punctuation {
        a_owned = strip_ascii_punct(a);
        b_owned = strip_ascii_punct(b);
        (a_owned.as_str(), b_owned.as_str())
    } else {
        (a, b)
    };
    let ea = tokenize_collation(sa, cfg.numeric);
    let eb = tokenize_collation(sb, cfg.numeric);

    // Pass 1 (Primary): base letters and numeric runs across the whole string.
    let min_len = ea.len().min(eb.len());
    for i in 0..min_len {
        let ord = match (&ea[i], &eb[i]) {
            (CollationElem::Number(na), CollationElem::Number(nb)) => {
                na.len().cmp(&nb.len()).then_with(|| na.cmp(nb))
            }
            (CollationElem::Number(_), CollationElem::Char { base, .. }) => '0'.cmp(base),
            (CollationElem::Char { base, .. }, CollationElem::Number(_)) => base.cmp(&'0'),
            (CollationElem::Char { base: ba, .. }, CollationElem::Char { base: bb, .. }) => {
                ba.cmp(bb)
            }
        };
        if ord != std::cmp::Ordering::Equal {
            return if ord.is_lt() { -1 } else { 1 };
        }
    }
    if ea.len() != eb.len() {
        return if ea.len() < eb.len() { -1 } else { 1 };
    }
    if cfg.sensitivity == "base" {
        return 0;
    }

    // Pass 2 (Secondary): diacritics / accents across the whole string.
    if cfg.sensitivity == "accent" || cfg.sensitivity == "variant" {
        for i in 0..min_len {
            if let (CollationElem::Char { accent: aa, .. }, CollationElem::Char { accent: ab, .. }) =
                (&ea[i], &eb[i])
                && aa != ab
            {
                return if aa < ab { -1 } else { 1 };
            }
        }
        if cfg.sensitivity == "accent" {
            return 0;
        }
    }

    // Pass 3 (Tertiary): case differences across the whole string.
    if cfg.sensitivity == "case" || cfg.sensitivity == "variant" {
        for i in 0..min_len {
            if let (
                CollationElem::Char { is_upper: ua, .. },
                CollationElem::Char { is_upper: ub, .. },
            ) = (&ea[i], &eb[i])
                && ua != ub
            {
                if cfg.case_first == "upper" {
                    return if *ua { -1 } else { 1 };
                }
                // Default / "lower": lowercase before uppercase (UCA en-US default)
                return if *ua { 1 } else { -1 };
            }
        }
    }

    if cfg.sensitivity == "variant" {
        for i in 0..min_len {
            if let (CollationElem::Char { raw: ra, .. }, CollationElem::Char { raw: rb, .. }) =
                (&ea[i], &eb[i])
                && ra != rb
            {
                return if ra < rb { -1 } else { 1 };
            }
        }
    }
    0
}

// ---------------------------------------------------------------------------
// NumberFormat Implementation
// ---------------------------------------------------------------------------

fn build_number_format(
    rt: &mut Runtime,
    locales: JsValue,
    options: JsValue,
) -> JsResult<IntlNumberFormatData> {
    let requested = canonicalize_locale_list(rt, locales)?;
    let (locale, matched) = resolve_locale(&requested);
    let opts = if options.is_undefined() {
        JsValue::UNDEFINED
    } else {
        to_object_val(rt, options)?
    };
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<IntlNumberFormatData> {
        if opts.is_object() {
            rt.root_push(opts)?;
        }

        let style = match get_string_opt(rt, opts, "style")? {
            None => "decimal".to_owned(),
            Some(s) if matches!(s.as_str(), "decimal" | "percent" | "currency" | "unit") => s,
            Some(s) => {
                rt.throw_range_error(&format!("Invalid NumberFormat style: {s}"));
                return Err(JsThrow);
            }
        };
        let currency = get_string_opt(rt, opts, "currency")?.map(|c| c.to_ascii_uppercase());
        if style == "currency" {
            match &currency {
                Some(c) if c.len() == 3 && is_ascii_alpha(c) => {}
                Some(c) => {
                    rt.throw_range_error(&format!("Invalid currency code: {c}"));
                    return Err(JsThrow);
                }
                None => {
                    rt.throw_type_error("Currency code is required with currency style");
                    return Err(JsThrow);
                }
            }
        }
        let currency_display = match get_string_opt(rt, opts, "currencyDisplay")? {
            None => "symbol".to_owned(),
            Some(d) if matches!(d.as_str(), "symbol" | "narrowSymbol" | "code" | "name") => d,
            Some(d) => {
                rt.throw_range_error(&format!("Invalid currencyDisplay: {d}"));
                return Err(JsThrow);
            }
        };
        let unit = get_string_opt(rt, opts, "unit")?;
        if style == "unit" && unit.is_none() {
            rt.throw_type_error("Unit is required with unit style");
            return Err(JsThrow);
        }
        let unit_display = match get_string_opt(rt, opts, "unitDisplay")? {
            None => "short".to_owned(),
            Some(d) if matches!(d.as_str(), "short" | "narrow" | "long") => d,
            Some(d) => {
                rt.throw_range_error(&format!("Invalid unitDisplay: {d}"));
                return Err(JsThrow);
            }
        };

        let notation = match get_string_opt(rt, opts, "notation")? {
            None => "standard".to_owned(),
            Some(n)
                if matches!(
                    n.as_str(),
                    "standard" | "scientific" | "engineering" | "compact"
                ) =>
            {
                n
            }
            Some(n) => {
                rt.throw_range_error(&format!("Invalid notation: {n}"));
                return Err(JsThrow);
            }
        };
        let compact_display = match get_string_opt(rt, opts, "compactDisplay")? {
            None => "short".to_owned(),
            Some(d) if d == "short" || d == "long" => d,
            Some(d) => {
                rt.throw_range_error(&format!("Invalid compactDisplay: {d}"));
                return Err(JsThrow);
            }
        };
        let sign_display = match get_string_opt(rt, opts, "signDisplay")? {
            None => "auto".to_owned(),
            Some(s)
                if matches!(
                    s.as_str(),
                    "auto" | "never" | "always" | "exceptZero" | "negative"
                ) =>
            {
                s
            }
            Some(s) => {
                rt.throw_range_error(&format!("Invalid signDisplay: {s}"));
                return Err(JsThrow);
            }
        };
        let use_grouping = if opts.is_undefined() {
            "auto".to_owned()
        } else {
            let sym = rt.interner.intern("useGrouping");
            let v = rt.get_property_sym(opts, sym)?;
            if v.is_undefined() {
                "auto".to_owned()
            } else if let Some(b) = v.as_bool() {
                if b {
                    "always".to_owned()
                } else {
                    "false".to_owned()
                }
            } else {
                let s = rt.to_string_rust(v)?;
                match s.as_str() {
                    "auto" | "always" | "min2" | "false" => s,
                    "true" => "always".to_owned(),
                    _ => {
                        rt.throw_range_error(&format!("Invalid useGrouping: {s}"));
                        return Err(JsThrow);
                    }
                }
            }
        };

        let min_int_digits = get_int_opt(rt, opts, "minimumIntegerDigits", 1, 21)?.unwrap_or(1);
        let min_frac_opt = get_int_opt(rt, opts, "minimumFractionDigits", 0, 100)?;
        let max_frac_opt = get_int_opt(rt, opts, "maximumFractionDigits", 0, 100)?;
        let min_sig_opt = get_int_opt(rt, opts, "minimumSignificantDigits", 1, 21)?;
        let max_sig_opt = get_int_opt(rt, opts, "maximumSignificantDigits", 1, 21)?;

        let (min_frac_digits, max_frac_digits, min_sig_digits, max_sig_digits) = if min_sig_opt
            .is_some()
            || max_sig_opt.is_some()
        {
            let min_s = min_sig_opt.unwrap_or(1);
            let max_s = max_sig_opt.unwrap_or(21);
            if min_s > max_s {
                rt.throw_range_error("minimumSignificantDigits exceeds maximumSignificantDigits");
                return Err(JsThrow);
            }
            (None, None, Some(min_s), Some(max_s))
        } else {
            let (def_min, def_max) = match style.as_str() {
                "currency" => {
                    let d = currency_digits(currency.as_deref().unwrap_or("USD"));
                    (d, d)
                }
                "percent" => (0, 0),
                _ => (0, 3),
            };
            let min_f = min_frac_opt.unwrap_or(def_min);
            let max_f = max_frac_opt.unwrap_or_else(|| def_max.max(min_f));
            if min_f > max_f {
                rt.throw_range_error("minimumFractionDigits exceeds maximumFractionDigits");
                return Err(JsThrow);
            }
            (Some(min_f), Some(max_f), None, None)
        };

        let numbering_system = get_string_opt(rt, opts, "numberingSystem")?
            .or_else(|| matched.and_then(|m| m.numbering_system.clone()))
            .unwrap_or_else(|| "latn".to_owned());

        Ok(IntlNumberFormatData {
            locale,
            numbering_system,
            style,
            currency,
            currency_display,
            unit,
            unit_display,
            use_grouping,
            min_int_digits,
            min_frac_digits,
            max_frac_digits,
            min_sig_digits,
            max_sig_digits,
            notation,
            compact_display,
            sign_display,
            bound_format: None,
        })
    })();
    rt.shadow.pop_to(saved);
    res
}

fn currency_digits(code: &str) -> usize {
    match code {
        "JPY" | "KRW" | "VND" | "CLP" => 0,
        "BHD" | "IQD" | "JOD" | "KWD" | "LYD" | "OMR" | "TND" => 3,
        _ => 2,
    }
}

fn currency_symbol<'a>(code: &'a str, display: &str) -> &'a str {
    if display == "code" {
        return code;
    }
    if display == "name" {
        return match code {
            "USD" => "US dollars",
            "EUR" => "euros",
            "GBP" => "British pounds",
            "JPY" => "Japanese yen",
            _ => code,
        };
    }
    match code {
        "USD" => "$",
        "EUR" => "\u{20AC}",
        "GBP" => "\u{00A3}",
        "JPY" => "\u{00A5}",
        "CAD" if display == "narrowSymbol" => "$",
        "CAD" => "CA$",
        _ => code,
    }
}

#[derive(Clone, Debug)]
enum IntlNumeric {
    Float(f64),
    BigInt { neg: bool, abs_digits: String },
}

impl IntlNumeric {
    fn is_nan(&self) -> bool {
        matches!(self, Self::Float(v) if v.is_nan())
    }

    fn is_neg(&self) -> bool {
        match self {
            Self::Float(v) => v.is_sign_negative(),
            Self::BigInt { neg, .. } => *neg,
        }
    }

    fn is_zero(&self) -> bool {
        match self {
            Self::Float(v) => *v == 0.0,
            Self::BigInt { abs_digits, .. } => abs_digits == "0",
        }
    }

    fn is_singular_one(&self) -> bool {
        match self {
            Self::Float(v) => (v.abs() - 1.0).abs() < 1e-12,
            Self::BigInt { abs_digits, .. } => abs_digits == "1",
        }
    }
}

/// Converts a non-negative finite decimal string (e.g. `"2.5"`, `"0.0625"`, `"12345"`)
/// into normalized scientific digits `(sig, exp10)` where value = `sig[0].sig[1..] * 10^exp10`,
/// or `None` if zero.
fn decimal_str_to_sci(s: &str) -> Option<(Vec<u8>, i32)> {
    let (int_p, frac_p) = s.split_once('.').unwrap_or((s, ""));
    let mut digits = Vec::with_capacity(int_p.len() + frac_p.len());
    let mut exp10: i32 = 0;
    let mut started = false;
    for (i, b) in int_p.bytes().enumerate() {
        if !b.is_ascii_digit() {
            continue;
        }
        let d = b - b'0';
        if !started {
            if d == 0 {
                continue;
            }
            started = true;
            exp10 = (int_p.len() - i - 1) as i32;
        }
        digits.push(d);
    }
    for (i, b) in frac_p.bytes().enumerate() {
        if !b.is_ascii_digit() {
            continue;
        }
        let d = b - b'0';
        if !started {
            if d == 0 {
                continue;
            }
            started = true;
            exp10 = -((i + 1) as i32);
        }
        digits.push(d);
    }
    if !started {
        return None;
    }
    while digits.len() > 1 && *digits.last().unwrap() == 0 {
        digits.pop();
    }
    Some((digits, exp10))
}

/// Rounds `digits` to `keep` significant digits using ECMA-402 `halfExpand` (ties round away
/// from zero). Returns `true` if rounding carried out the top (e.g. `999 -> 1000`).
fn round_digits_half_expand(digits: &mut Vec<u8>, keep: usize) -> bool {
    if keep >= digits.len() {
        return false;
    }
    let round_up = digits[keep] >= 5;
    digits.truncate(keep);
    if !round_up {
        return false;
    }
    for d in digits.iter_mut().rev() {
        if *d < 9 {
            *d += 1;
            return false;
        }
        *d = 0;
    }
    digits.insert(0, 1);
    true
}

/// Splits normalized non-zero `(sig, exp10)` into `(int_str, frac_str)`.
fn sci_to_int_frac(sig: &[u8], exp10: i32) -> (String, String) {
    if exp10 >= 0 {
        let int_len = (exp10 + 1) as usize;
        let mut int_str = String::with_capacity(int_len);
        for i in 0..int_len {
            let d = sig.get(i).copied().unwrap_or(0);
            int_str.push((b'0' + d) as char);
        }
        let mut frac_str = String::new();
        if sig.len() > int_len {
            for &d in &sig[int_len..] {
                frac_str.push((b'0' + d) as char);
            }
        }
        (int_str, frac_str)
    } else {
        let leading_zeros = (-exp10 - 1) as usize;
        let mut frac_str = String::with_capacity(leading_zeros + sig.len());
        for _ in 0..leading_zeros {
            frac_str.push('0');
        }
        for &d in sig {
            frac_str.push((b'0' + d) as char);
        }
        ("0".to_owned(), frac_str)
    }
}

fn format_sci_digits(
    cfg: &IntlNumberFormatData,
    sci: Option<(Vec<u8>, i32)>,
) -> (String, String, bool) {
    if let (Some(min_sig), Some(max_sig)) = (cfg.min_sig_digits, cfg.max_sig_digits) {
        let Some((mut sig, mut exp10)) = sci else {
            let mut frac = String::new();
            for _ in 1..min_sig {
                frac.push('0');
            }
            return ("0".to_owned(), frac, false);
        };
        let carried = round_digits_half_expand(&mut sig, max_sig);
        if carried {
            sig.truncate(max_sig);
            exp10 += 1;
        }
        while sig.len() > min_sig && *sig.last().unwrap() == 0 {
            sig.pop();
        }
        while sig.len() < min_sig {
            sig.push(0);
        }
        let (int_str, frac_str) = sci_to_int_frac(&sig, exp10);
        return (int_str, frac_str, carried);
    }

    let min_f = cfg.min_frac_digits.unwrap_or(0);
    let max_f = cfg.max_frac_digits.unwrap_or(3).min(20);
    let (mut int_str, mut frac_str, carried) = match sci {
        None => ("0".to_owned(), String::new(), false),
        Some((mut sig, mut exp10)) => {
            let keep_i = exp10 + 1 + (max_f as i32);
            if keep_i < 0 {
                ("0".to_owned(), String::new(), false)
            } else if keep_i == 0 {
                if sig[0] >= 5 {
                    let (i_s, f_s) = sci_to_int_frac(&[1], -(max_f as i32));
                    (i_s, f_s, false)
                } else {
                    ("0".to_owned(), String::new(), false)
                }
            } else {
                let carried = round_digits_half_expand(&mut sig, keep_i as usize);
                if carried {
                    exp10 += 1;
                }
                let (i_s, f_s) = sci_to_int_frac(&sig, exp10);
                (i_s, f_s, carried)
            }
        }
    };
    while int_str.len() < cfg.min_int_digits {
        int_str.insert(0, '0');
    }
    while frac_str.len() > min_f && frac_str.ends_with('0') {
        frac_str.pop();
    }
    while frac_str.len() < min_f {
        frac_str.push('0');
    }
    (int_str, frac_str, carried)
}

fn format_number_parts(
    cfg: &IntlNumberFormatData,
    num: &IntlNumeric,
) -> Vec<(&'static str, String)> {
    let mut parts: Vec<(&'static str, String)> = Vec::new();
    if num.is_nan() {
        parts.push(("nan", "NaN".to_owned()));
        return parts;
    }
    let is_neg = num.is_neg();
    let is_zero = num.is_zero();

    // Sign prefix
    let show_minus = match cfg.sign_display.as_str() {
        "never" => false,
        "negative" => is_neg && !is_zero,
        "exceptZero" => is_neg && !is_zero,
        _ => is_neg,
    };
    let show_plus = match cfg.sign_display.as_str() {
        "always" => !is_neg,
        "exceptZero" => !is_neg && !is_zero,
        _ => false,
    };
    if show_minus {
        parts.push(("minusSign", "-".to_owned()));
    } else if show_plus {
        parts.push(("plusSign", "+".to_owned()));
    }

    if cfg.style == "currency"
        && cfg.currency_display != "name"
        && let Some(code) = &cfg.currency
    {
        parts.push((
            "currency",
            currency_symbol(code, &cfg.currency_display).to_owned(),
        ));
        if cfg.currency_display == "code" {
            parts.push(("literal", "\u{00A0}".to_owned()));
        }
    }

    let is_inf = match num {
        IntlNumeric::Float(v) => {
            let a = v.abs();
            a.is_infinite() || (cfg.style == "percent" && (a * 100.0).is_infinite())
        }
        IntlNumeric::BigInt { .. } => false,
    };
    if is_inf {
        parts.push(("infinity", "\u{221E}".to_owned()));
    } else {
        let mut sci = match num {
            IntlNumeric::Float(v) => {
                let abs_str = format!("{}", v.abs());
                decimal_str_to_sci(&abs_str)
            }
            IntlNumeric::BigInt { abs_digits, .. } => decimal_str_to_sci(abs_digits),
        };
        if cfg.style == "percent"
            && let Some((_, exp10)) = &mut sci
        {
            *exp10 += 2;
        }

        let mut compact_suffix: Option<&'static str> = None;
        let mut exp_val: Option<i32> = None;

        if cfg.notation == "compact"
            && let Some((_, exp10)) = &mut sci
            && *exp10 >= 3
        {
            if *exp10 >= 12 {
                *exp10 -= 12;
                compact_suffix = Some(if cfg.compact_display == "long" {
                    " trillion"
                } else {
                    "T"
                });
            } else if *exp10 >= 9 {
                *exp10 -= 9;
                compact_suffix = Some(if cfg.compact_display == "long" {
                    " billion"
                } else {
                    "B"
                });
            } else if *exp10 >= 6 {
                *exp10 -= 6;
                compact_suffix = Some(if cfg.compact_display == "long" {
                    " million"
                } else {
                    "M"
                });
            } else {
                *exp10 -= 3;
                compact_suffix = Some(if cfg.compact_display == "long" {
                    " thousand"
                } else {
                    "K"
                });
            }
        } else if cfg.notation == "scientific" || cfg.notation == "engineering" {
            if let Some((_, exp10)) = &mut sci {
                let e = if cfg.notation == "engineering" {
                    exp10.div_euclid(3) * 3
                } else {
                    *exp10
                };
                *exp10 -= e;
                exp_val = Some(e);
            } else {
                exp_val = Some(0);
            }
        }

        let (mut int_str, mut frac_str, carried) = format_sci_digits(cfg, sci);
        // If scientific notation carried `9.99 -> 10.0`, re-normalize exponent.
        if carried
            && cfg.notation == "scientific"
            && let Some(e) = &mut exp_val
            && int_str.len() > 1
        {
            *e += 1;
            let tail = int_str.split_off(1);
            if !frac_str.is_empty() || cfg.min_frac_digits.unwrap_or(0) > 0 {
                let mut combined = tail;
                combined.push_str(&frac_str);
                let min_f = cfg.min_frac_digits.unwrap_or(0);
                while combined.len() > min_f && combined.ends_with('0') {
                    combined.pop();
                }
                frac_str = combined;
            }
        }

        // Apply grouping (every 3 digits for en-US)
        let do_group = match cfg.use_grouping.as_str() {
            "false" => false,
            "min2" => int_str.len() >= 5,
            _ => int_str.len() >= 4,
        };
        if do_group && exp_val.is_none() {
            let len = int_str.len();
            let first_len = match len % 3 {
                0 => 3,
                r => r,
            };
            let mut pos = 0usize;
            parts.push(("integer", int_str[..first_len].to_owned()));
            pos += first_len;
            while pos < len {
                parts.push(("group", ",".to_owned()));
                parts.push(("integer", int_str[pos..pos + 3].to_owned()));
                pos += 3;
            }
        } else {
            parts.push(("integer", int_str));
        }

        if !frac_str.is_empty() {
            parts.push(("decimal", ".".to_owned()));
            parts.push(("fraction", frac_str));
        }
        if let Some(suf) = compact_suffix {
            if let Some(stripped) = suf.strip_prefix(' ') {
                parts.push(("literal", " ".to_owned()));
                parts.push(("compact", stripped.to_owned()));
            } else {
                parts.push(("compact", suf.to_owned()));
            }
        }
        if let Some(e) = exp_val {
            parts.push(("exponentSeparator", "E".to_owned()));
            if e < 0 {
                parts.push(("exponentMinusSign", "-".to_owned()));
                parts.push(("exponentInteger", (-e).to_string()));
            } else {
                parts.push(("exponentInteger", e.to_string()));
            }
        }
    }

    if cfg.style == "percent" {
        parts.push(("percentSign", "%".to_owned()));
    } else if cfg.style == "currency"
        && cfg.currency_display == "name"
        && let Some(code) = &cfg.currency
    {
        parts.push(("literal", " ".to_owned()));
        parts.push(("currency", currency_symbol(code, "name").to_owned()));
    } else if cfg.style == "unit"
        && let Some(u) = &cfg.unit
    {
        let label = format_unit_label(u, &cfg.unit_display, num.is_singular_one());
        if cfg.unit_display != "narrow" {
            parts.push(("literal", " ".to_owned()));
        }
        parts.push(("unit", label));
    }

    parts
}

fn format_unit_label(unit: &str, display: &str, singular: bool) -> String {
    match (unit, display) {
        ("kilometer", "short" | "narrow") => "km".to_owned(),
        ("kilometer", "long") => if singular { "kilometer" } else { "kilometers" }.to_owned(),
        ("meter", "short" | "narrow") => "m".to_owned(),
        ("meter", "long") => if singular { "meter" } else { "meters" }.to_owned(),
        ("kilogram", "short" | "narrow") => "kg".to_owned(),
        ("kilogram", "long") => if singular { "kilogram" } else { "kilograms" }.to_owned(),
        ("second", "short") => "sec".to_owned(),
        ("second", "narrow") => "s".to_owned(),
        ("second", "long") => if singular { "second" } else { "seconds" }.to_owned(),
        ("millisecond", "short" | "narrow") => "ms".to_owned(),
        ("millisecond", "long") => if singular {
            "millisecond"
        } else {
            "milliseconds"
        }
        .to_owned(),
        ("celsius", _) => "\u{00B0}C".to_owned(),
        ("fahrenheit", _) => "\u{00B0}F".to_owned(),
        ("percent", _) => "%".to_owned(),
        ("byte", "short" | "narrow") => "byte".to_owned(),
        ("byte", "long") => if singular { "byte" } else { "bytes" }.to_owned(),
        _ => unit.to_owned(),
    }
}

fn parts_to_string(parts: &[(&'static str, String)]) -> String {
    let mut out = String::new();
    for (_, v) in parts {
        out.push_str(v);
    }
    out
}

fn parts_to_js_array(rt: &mut Runtime, parts: &[(&'static str, String)]) -> JsResult<JsValue> {
    let (saved, arr_val, arr_ref) = alloc_rooted_empty_array(rt)?;
    let sym_type = rt.interner.intern("type");
    let sym_value = rt.interner.intern("value");
    let res = (|| -> JsResult<()> {
        for (ty, val) in parts {
            let item_saved = rt.shadow.sp();
            let obj = rt.alloc_ordinary_object();
            rt.root_push(obj)?;
            let obj_ref = obj.as_object_ref().unwrap();
            let tv = rt.alloc_string(*ty);
            rt.root_push(tv)?;
            let vv = rt.alloc_string(val.as_str());
            rt.define_own_data_property(obj_ref, sym_type, tv, PropertyAttrs::DATA_DEFAULT);
            rt.define_own_data_property(obj_ref, sym_value, vv, PropertyAttrs::DATA_DEFAULT);
            push_array_elem(rt, arr_ref, obj);
            rt.shadow.pop_to(item_saved);
        }
        Ok(())
    })();
    rt.shadow.pop_to(saved);
    res?;
    Ok(arr_val)
}

// ---------------------------------------------------------------------------
// DateTimeFormat Implementation
// ---------------------------------------------------------------------------

const FULL_WEEKDAYS: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];
const SHORT_WEEKDAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const NARROW_WEEKDAYS: [&str; 7] = ["S", "M", "T", "W", "T", "F", "S"];
const FULL_MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const SHORT_MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];
const NARROW_MONTHS: [&str; 12] = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"];

fn build_date_time_format(
    rt: &mut Runtime,
    locales: JsValue,
    options: JsValue,
    default_mode: u8, // 0 = date only, 1 = date+time, 2 = time only
) -> JsResult<IntlDateTimeFormatData> {
    let requested = canonicalize_locale_list(rt, locales)?;
    let (locale, matched) = resolve_locale(&requested);
    let opts = if options.is_undefined() {
        JsValue::UNDEFINED
    } else {
        to_object_val(rt, options)?
    };
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<IntlDateTimeFormatData> {
        if opts.is_object() {
            rt.root_push(opts)?;
        }

        let (time_zone, tz_offset_minutes) = match get_string_opt(rt, opts, "timeZone")? {
            None => ("UTC".to_owned(), 0),
            Some(tz) => match parse_time_zone(&tz) {
                Ok(pair) => pair,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            },
        };
        let calendar = get_string_opt(rt, opts, "calendar")?
            .or_else(|| matched.and_then(|m| m.calendar.clone()))
            .unwrap_or_else(|| "gregory".to_owned());
        let numbering_system = get_string_opt(rt, opts, "numberingSystem")?
            .or_else(|| matched.and_then(|m| m.numbering_system.clone()))
            .unwrap_or_else(|| "latn".to_owned());

        let date_style = get_string_opt(rt, opts, "dateStyle")?;
        let time_style = get_string_opt(rt, opts, "timeStyle")?;
        if let Some(ds) = &date_style
            && !matches!(ds.as_str(), "full" | "long" | "medium" | "short")
        {
            rt.throw_range_error(&format!("Invalid dateStyle: {ds}"));
            return Err(JsThrow);
        }
        if let Some(ts) = &time_style
            && !matches!(ts.as_str(), "full" | "long" | "medium" | "short")
        {
            rt.throw_range_error(&format!("Invalid timeStyle: {ts}"));
            return Err(JsThrow);
        }

        let mut weekday = get_string_opt(rt, opts, "weekday")?;
        let era = get_string_opt(rt, opts, "era")?;
        let mut year = get_string_opt(rt, opts, "year")?;
        let mut month = get_string_opt(rt, opts, "month")?;
        let mut day = get_string_opt(rt, opts, "day")?;
        let mut hour = get_string_opt(rt, opts, "hour")?;
        let mut minute = get_string_opt(rt, opts, "minute")?;
        let mut second = get_string_opt(rt, opts, "second")?;
        let fractional_second_digits =
            get_int_opt(rt, opts, "fractionalSecondDigits", 1, 3)?.map(|n| n as u8);
        let mut time_zone_name = get_string_opt(rt, opts, "timeZoneName")?;

        let has_component = weekday.is_some()
            || era.is_some()
            || year.is_some()
            || month.is_some()
            || day.is_some()
            || hour.is_some()
            || minute.is_some()
            || second.is_some()
            || fractional_second_digits.is_some()
            || time_zone_name.is_some();

        if (date_style.is_some() || time_style.is_some()) && has_component {
            rt.throw_type_error(
                "Cannot combine dateStyle/timeStyle with individual date/time component options",
            );
            return Err(JsThrow);
        }

        let hour12 = get_bool_opt(rt, opts, "hour12")?;
        let hour_cycle = get_string_opt(rt, opts, "hourCycle")?
            .or_else(|| matched.and_then(|m| m.hour_cycle.clone()));

        if let Some(ds) = &date_style {
            match ds.as_str() {
                "full" => {
                    weekday = Some("long".to_owned());
                    month = Some("long".to_owned());
                    day = Some("numeric".to_owned());
                    year = Some("numeric".to_owned());
                }
                "long" => {
                    month = Some("long".to_owned());
                    day = Some("numeric".to_owned());
                    year = Some("numeric".to_owned());
                }
                "medium" => {
                    month = Some("short".to_owned());
                    day = Some("numeric".to_owned());
                    year = Some("numeric".to_owned());
                }
                "short" => {
                    month = Some("numeric".to_owned());
                    day = Some("numeric".to_owned());
                    year = Some("2-digit".to_owned());
                }
                _ => {}
            }
        }
        if let Some(ts) = &time_style {
            hour = Some("numeric".to_owned());
            minute = Some("2-digit".to_owned());
            if ts != "short" {
                second = Some("2-digit".to_owned());
            }
            if ts == "long" || ts == "full" {
                time_zone_name = Some(if ts == "full" { "long" } else { "short" }.to_owned());
            }
        }

        if date_style.is_none() && time_style.is_none() && !has_component {
            if default_mode == 0 || default_mode == 1 {
                year = Some("numeric".to_owned());
                month = Some("numeric".to_owned());
                day = Some("numeric".to_owned());
            }
            if default_mode == 1 || default_mode == 2 {
                hour = Some("numeric".to_owned());
                minute = Some("2-digit".to_owned());
                second = Some("2-digit".to_owned());
            }
        }

        let resolved_hour12 = if hour.is_some() {
            Some(match (hour12, hour_cycle.as_deref()) {
                (Some(b), _) => b,
                (None, Some("h23" | "h24")) => false,
                _ => true,
            })
        } else {
            None
        };

        Ok(IntlDateTimeFormatData {
            locale,
            calendar,
            numbering_system,
            time_zone,
            tz_offset_minutes,
            hour_cycle,
            hour12: resolved_hour12,
            date_style,
            time_style,
            weekday,
            era,
            year,
            month,
            day,
            hour,
            minute,
            second,
            fractional_second_digits,
            time_zone_name,
            bound_format: None,
        })
    })();
    rt.shadow.pop_to(saved);
    res
}

fn format_date_parts(
    cfg: &IntlDateTimeFormatData,
    epoch_ms: f64,
) -> Result<Vec<(&'static str, String)>, &'static str> {
    if !epoch_ms.is_finite() || epoch_ms.abs() > 8.64e15 {
        return Err("Invalid time value");
    }
    let shifted = epoch_ms + f64::from(cfg.tz_offset_minutes) * 60_000.0;
    let (y, m0, dom, wd, h, min, sec, ms) = decompose(shifted);
    let m_idx = (m0 as usize).min(11);
    let wd_idx = (wd as usize).min(6);
    let mut parts: Vec<(&'static str, String)> = Vec::new();

    let has_date = cfg.weekday.is_some()
        || cfg.year.is_some()
        || cfg.month.is_some()
        || cfg.day.is_some()
        || cfg.era.is_some();
    let has_time = cfg.hour.is_some() || cfg.minute.is_some() || cfg.second.is_some();

    if let Some(w) = &cfg.weekday {
        let txt = match w.as_str() {
            "long" => FULL_WEEKDAYS[wd_idx],
            "narrow" => NARROW_WEEKDAYS[wd_idx],
            _ => SHORT_WEEKDAYS[wd_idx],
        };
        parts.push(("weekday", txt.to_owned()));
        if cfg.year.is_some() || cfg.month.is_some() || cfg.day.is_some() {
            parts.push(("literal", ", ".to_owned()));
        }
    }

    let word_month = matches!(cfg.month.as_deref(), Some("long" | "short" | "narrow"));

    if word_month {
        if let Some(m) = &cfg.month {
            let txt = match m.as_str() {
                "long" => FULL_MONTHS[m_idx],
                "narrow" => NARROW_MONTHS[m_idx],
                _ => SHORT_MONTHS[m_idx],
            };
            parts.push(("month", txt.to_owned()));
        }
        if let Some(d) = &cfg.day {
            parts.push(("literal", " ".to_owned()));
            let ds = if d == "2-digit" {
                format!("{dom:02}")
            } else {
                dom.to_string()
            };
            parts.push(("day", ds));
        }
        if let Some(yr) = &cfg.year {
            parts.push(("literal", ", ".to_owned()));
            let ys = if yr == "2-digit" {
                format!("{:02}", y.rem_euclid(100))
            } else {
                y.abs().to_string()
            };
            parts.push(("year", ys));
        }
    } else {
        let mut need_slash = false;
        if let Some(m) = &cfg.month {
            let ms_str = if m == "2-digit" {
                format!("{:02}", m0 + 1)
            } else {
                (m0 + 1).to_string()
            };
            parts.push(("month", ms_str));
            need_slash = true;
        }
        if let Some(d) = &cfg.day {
            if need_slash {
                parts.push(("literal", "/".to_owned()));
            }
            let ds = if d == "2-digit" {
                format!("{dom:02}")
            } else {
                dom.to_string()
            };
            parts.push(("day", ds));
            need_slash = true;
        }
        if let Some(yr) = &cfg.year {
            if need_slash {
                parts.push(("literal", "/".to_owned()));
            }
            let ys = if yr == "2-digit" {
                format!("{:02}", y.rem_euclid(100))
            } else {
                y.abs().to_string()
            };
            parts.push(("year", ys));
        }
    }

    if let Some(e) = &cfg.era {
        if !parts.is_empty() {
            parts.push(("literal", " ".to_owned()));
        }
        let txt = match (y <= 0, e.as_str()) {
            (true, "long") => "Before Christ",
            (false, "long") => "Anno Domini",
            (true, "narrow") => "B",
            (false, "narrow") => "A",
            (true, _) => "BC",
            (false, _) => "AD",
        };
        parts.push(("era", txt.to_owned()));
    }

    if has_date && has_time {
        parts.push(("literal", ", ".to_owned()));
    }

    let use_12h = cfg.hour12.unwrap_or(true);
    let mut need_colon = false;
    if let Some(hr) = &cfg.hour {
        let h_disp = if use_12h {
            let r = h % 12;
            if r == 0 { 12 } else { r }
        } else {
            h
        };
        let hs = if hr == "2-digit" {
            format!("{h_disp:02}")
        } else {
            h_disp.to_string()
        };
        parts.push(("hour", hs));
        need_colon = true;
    }
    if let Some(mn) = &cfg.minute {
        if need_colon {
            parts.push(("literal", ":".to_owned()));
        }
        let ms_str = if mn == "2-digit" || cfg.hour.is_some() {
            format!("{min:02}")
        } else {
            min.to_string()
        };
        parts.push(("minute", ms_str));
        need_colon = true;
    }
    if let Some(sc) = &cfg.second {
        if need_colon {
            parts.push(("literal", ":".to_owned()));
        }
        let ss = if sc == "2-digit" || cfg.minute.is_some() {
            format!("{sec:02}")
        } else {
            sec.to_string()
        };
        parts.push(("second", ss));
    }
    if let Some(fsd) = cfg.fractional_second_digits {
        parts.push(("literal", ".".to_owned()));
        let full = format!("{ms:03}");
        parts.push(("fractionalSecond", full[..usize::from(fsd)].to_owned()));
    }
    if cfg.hour.is_some() && use_12h {
        parts.push(("literal", " ".to_owned()));
        parts.push(("dayPeriod", if h < 12 { "AM" } else { "PM" }.to_owned()));
    }
    if let Some(tzn) = &cfg.time_zone_name {
        if !parts.is_empty() {
            parts.push(("literal", " ".to_owned()));
        }
        let label = if cfg.tz_offset_minutes == 0 {
            if tzn == "long" {
                "Coordinated Universal Time".to_owned()
            } else {
                "UTC".to_owned()
            }
        } else {
            format!("GMT{}", cfg.time_zone)
        };
        parts.push(("timeZoneName", label));
    }

    Ok(parts)
}

// ---------------------------------------------------------------------------
// PluralRules, ListFormat, RelativeTimeFormat, Segmenter
// ---------------------------------------------------------------------------

fn select_english_plural(plural_type: &str, val: f64, has_visible_fraction: bool) -> &'static str {
    if !val.is_finite() {
        return "other";
    }
    let abs = val.abs();
    if plural_type == "ordinal" {
        let n = abs.trunc() as u64;
        let mod10 = n % 10;
        let mod100 = n % 100;
        if mod10 == 1 && mod100 != 11 {
            "one"
        } else if mod10 == 2 && mod100 != 12 {
            "two"
        } else if mod10 == 3 && mod100 != 13 {
            "few"
        } else {
            "other"
        }
    } else if !has_visible_fraction && (abs - 1.0).abs() < f64::EPSILON {
        "one"
    } else {
        "other"
    }
}

fn format_list_parts(cfg: &IntlListFormatData, items: &[String]) -> Vec<(&'static str, String)> {
    let mut parts = Vec::new();
    match items.len() {
        0 => {}
        1 => parts.push(("element", items[0].clone())),
        2 => {
            let sep = match (cfg.list_type.as_str(), cfg.style.as_str()) {
                ("conjunction", "long") => " and ",
                ("conjunction", "short" | "narrow") => " & ",
                ("disjunction", _) => " or ",
                ("unit", "narrow") => " ",
                _ => ", ",
            };
            parts.push(("element", items[0].clone()));
            parts.push(("literal", sep.to_owned()));
            parts.push(("element", items[1].clone()));
        }
        n => {
            let mid_sep = if cfg.list_type == "unit" && cfg.style == "narrow" {
                " "
            } else {
                ", "
            };
            let end_sep = match (cfg.list_type.as_str(), cfg.style.as_str()) {
                ("conjunction", "long") => ", and ",
                ("conjunction", "short" | "narrow") => ", & ",
                ("disjunction", _) => ", or ",
                ("unit", "narrow") => " ",
                _ => ", ",
            };
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    parts.push((
                        "literal",
                        if i + 1 == n { end_sep } else { mid_sep }.to_owned(),
                    ));
                }
                parts.push(("element", item.clone()));
            }
        }
    }
    parts
}

fn canonical_rtf_unit(unit: &str) -> Option<&'static str> {
    match unit {
        "year" | "years" => Some("year"),
        "quarter" | "quarters" => Some("quarter"),
        "month" | "months" => Some("month"),
        "week" | "weeks" => Some("week"),
        "day" | "days" => Some("day"),
        "hour" | "hours" => Some("hour"),
        "minute" | "minutes" => Some("minute"),
        "second" | "seconds" => Some("second"),
        _ => None,
    }
}

fn format_relative_time_parts(
    cfg: &IntlRelativeTimeFormatData,
    val: f64,
    unit: &str,
) -> Vec<(String, String, Option<String>)> {
    let singular = (val.abs() - 1.0).abs() < f64::EPSILON;
    if cfg.numeric == "auto" {
        let special = match (unit, val as i64, val.fract() == 0.0) {
            ("day", -1, true) => Some("yesterday"),
            ("day", 0, true) => Some("today"),
            ("day", 1, true) => Some("tomorrow"),
            ("second", 0, true) => Some("now"),
            ("week", -1, true) => Some("last week"),
            ("week", 0, true) => Some("this week"),
            ("week", 1, true) => Some("next week"),
            ("month", -1, true) => Some("last month"),
            ("month", 0, true) => Some("this month"),
            ("month", 1, true) => Some("next month"),
            ("year", -1, true) => Some("last year"),
            ("year", 0, true) => Some("this year"),
            ("year", 1, true) => Some("next year"),
            _ => None,
        };
        if let Some(txt) = special {
            return vec![("literal".to_owned(), txt.to_owned(), None)];
        }
    }

    let unit_label = match (unit, cfg.style.as_str(), singular) {
        ("year", "long", true) => "year",
        ("year", "long", false) => "years",
        ("year", _, _) => "yr.",
        ("quarter", "long", true) => "quarter",
        ("quarter", "long", false) => "quarters",
        ("quarter", _, _) => "qtr.",
        ("month", "long", true) => "month",
        ("month", "long", false) => "months",
        ("month", _, _) => "mo.",
        ("week", "long", true) => "week",
        ("week", "long", false) => "weeks",
        ("week", _, _) => "wk.",
        ("day", "long", true) => "day",
        ("day", "long", false) => "days",
        ("day", _, _) => "day",
        ("hour", "long", true) => "hour",
        ("hour", "long", false) => "hours",
        ("hour", _, _) => "hr.",
        ("minute", "long", true) => "minute",
        ("minute", "long", false) => "minutes",
        ("minute", _, _) => "min.",
        ("second", "long", true) => "second",
        ("second", "long", false) => "seconds",
        ("second", _, _) => "sec.",
        _ => unit,
    };

    let num_str = if val.abs().fract() == 0.0 {
        format!("{}", val.abs() as i64)
    } else {
        format!("{}", val.abs())
    };
    let is_past = val < 0.0 || (val == 0.0 && val.is_sign_negative());
    let mut out = Vec::new();
    if is_past {
        out.push(("integer".to_owned(), num_str, Some(unit.to_owned())));
        out.push(("literal".to_owned(), format!(" {unit_label} ago"), None));
    } else {
        out.push(("literal".to_owned(), "in ".to_owned(), None));
        out.push(("integer".to_owned(), num_str, Some(unit.to_owned())));
        out.push(("literal".to_owned(), format!(" {unit_label}"), None));
    }
    out
}

fn is_combining_mark(ch: char) -> bool {
    let cp = ch as u32;
    (0x0300..=0x036F).contains(&cp)
        || (0x1AB0..=0x1AFF).contains(&cp)
        || (0x1DC0..=0x1DFF).contains(&cp)
        || (0x20D0..=0x20FF).contains(&cp)
        || (0xFE00..=0xFE0F).contains(&cp)
        || (0xFE20..=0xFE2F).contains(&cp)
        || cp == 0x200D
}

fn compute_segments(granularity: SegmentGranularity, input: &str) -> Vec<(usize, String, bool)> {
    let mut out = Vec::new();
    if input.is_empty() {
        return out;
    }
    match granularity {
        SegmentGranularity::Grapheme => {
            let chars: Vec<char> = input.chars().collect();
            let mut i = 0usize;
            let mut u16_pos = 0usize;
            while i < chars.len() {
                let start_u16 = u16_pos;
                let mut seg = String::new();
                let c = chars[i];
                seg.push(c);
                u16_pos += c.len_utf16();
                i += 1;
                if c == '\r' && i < chars.len() && chars[i] == '\n' {
                    seg.push('\n');
                    u16_pos += 1;
                    i += 1;
                } else {
                    while i < chars.len() && is_combining_mark(chars[i]) {
                        let m = chars[i];
                        seg.push(m);
                        u16_pos += m.len_utf16();
                        i += 1;
                        if m == '\u{200D}' && i < chars.len() {
                            let next = chars[i];
                            seg.push(next);
                            u16_pos += next.len_utf16();
                            i += 1;
                        }
                    }
                }
                out.push((start_u16, seg, false));
            }
        }
        SegmentGranularity::Word => {
            let chars: Vec<char> = input.chars().collect();
            let mut i = 0usize;
            let mut u16_pos = 0usize;
            while i < chars.len() {
                let start_u16 = u16_pos;
                let c = chars[i];
                if c.is_alphanumeric() || c == '_' {
                    let mut seg = String::new();
                    while i < chars.len()
                        && (chars[i].is_alphanumeric()
                            || chars[i] == '_'
                            || (chars[i] == '\''
                                && i + 1 < chars.len()
                                && chars[i + 1].is_alphabetic()))
                    {
                        seg.push(chars[i]);
                        u16_pos += chars[i].len_utf16();
                        i += 1;
                    }
                    out.push((start_u16, seg, true));
                } else if c.is_whitespace() {
                    let mut seg = String::new();
                    while i < chars.len() && chars[i].is_whitespace() {
                        seg.push(chars[i]);
                        u16_pos += chars[i].len_utf16();
                        i += 1;
                    }
                    out.push((start_u16, seg, false));
                } else {
                    let mut seg = String::new();
                    seg.push(c);
                    u16_pos += c.len_utf16();
                    i += 1;
                    out.push((start_u16, seg, false));
                }
            }
        }
        SegmentGranularity::Sentence => {
            let chars: Vec<char> = input.chars().collect();
            let mut i = 0usize;
            let mut u16_pos = 0usize;
            while i < chars.len() {
                let start_u16 = u16_pos;
                let mut seg = String::new();
                while i < chars.len() {
                    let c = chars[i];
                    seg.push(c);
                    u16_pos += c.len_utf16();
                    i += 1;
                    if matches!(c, '.' | '!' | '?') {
                        while i < chars.len() && chars[i].is_whitespace() {
                            seg.push(chars[i]);
                            u16_pos += chars[i].len_utf16();
                            i += 1;
                        }
                        break;
                    }
                }
                out.push((start_u16, seg, false));
            }
        }
    }
    out
}

fn make_segment_data_obj(
    rt: &mut Runtime,
    granularity: SegmentGranularity,
    segment: &str,
    index: usize,
    input: &str,
    is_word_like: bool,
) -> JsResult<JsValue> {
    let saved = rt.shadow.sp();
    let obj = rt.alloc_ordinary_object();
    let res = (|| -> JsResult<JsValue> {
        rt.root_push(obj)?;
        let r = obj.as_object_ref().unwrap();
        let s_seg = rt.interner.intern("segment");
        let s_idx = rt.interner.intern("index");
        let s_inp = rt.interner.intern("input");
        let v_seg = rt.alloc_string(segment);
        rt.root_push(v_seg)?;
        let v_inp = rt.alloc_string(input);
        rt.define_own_data_property(r, s_seg, v_seg, PropertyAttrs::DATA_DEFAULT);
        rt.define_own_data_property(
            r,
            s_idx,
            JsValue::from_number(index as f64),
            PropertyAttrs::DATA_DEFAULT,
        );
        rt.define_own_data_property(r, s_inp, v_inp, PropertyAttrs::DATA_DEFAULT);
        if granularity == SegmentGranularity::Word {
            let s_wl = rt.interner.intern("isWordLike");
            rt.define_own_data_property(
                r,
                s_wl,
                JsValue::from_bool(is_word_like),
                PropertyAttrs::DATA_DEFAULT,
            );
        }
        Ok(obj)
    })();
    rt.shadow.pop_to(saved);
    res
}

// ---------------------------------------------------------------------------
// Native Dispatch
// ---------------------------------------------------------------------------

pub fn call_intl_native(
    rt: &mut Runtime,
    func: IntlFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    match func {
        IntlFn::GetCanonicalLocales
        | IntlFn::SupportedValuesOf
        | IntlFn::LocaleCtor
        | IntlFn::LocaleToString
        | IntlFn::LocaleMaximize
        | IntlFn::LocaleMinimize
        | IntlFn::LocaleGetBaseName
        | IntlFn::LocaleGetLanguage
        | IntlFn::LocaleGetScript
        | IntlFn::LocaleGetRegion
        | IntlFn::LocaleGetCalendar
        | IntlFn::LocaleGetCollation
        | IntlFn::LocaleGetHourCycle
        | IntlFn::LocaleGetCaseFirst
        | IntlFn::LocaleGetNumeric
        | IntlFn::LocaleGetNumberingSystem => {
            call_intl_locale(rt, func, this_arg, args, is_construct)
        }
        IntlFn::CollatorCtor
        | IntlFn::CollatorSupportedLocalesOf
        | IntlFn::CollatorGetCompare
        | IntlFn::CollatorCompareCall
        | IntlFn::CollatorResolvedOptions
        | IntlFn::NumberFormatCtor
        | IntlFn::NumberFormatSupportedLocalesOf
        | IntlFn::NumberFormatGetFormat
        | IntlFn::NumberFormatFormatCall
        | IntlFn::NumberFormatFormatToParts
        | IntlFn::NumberFormatFormatRange
        | IntlFn::NumberFormatResolvedOptions => {
            call_intl_collator_and_number(rt, func, this_arg, args, is_construct)
        }
        IntlFn::DateTimeFormatCtor
        | IntlFn::DateTimeFormatSupportedLocalesOf
        | IntlFn::DateTimeFormatGetFormat
        | IntlFn::DateTimeFormatFormatCall
        | IntlFn::DateTimeFormatFormatToParts
        | IntlFn::DateTimeFormatFormatRange
        | IntlFn::DateTimeFormatResolvedOptions => {
            call_intl_datetime(rt, func, this_arg, args, is_construct)
        }
        IntlFn::PluralRulesCtor
        | IntlFn::PluralRulesSupportedLocalesOf
        | IntlFn::PluralRulesSelect
        | IntlFn::PluralRulesSelectRange
        | IntlFn::PluralRulesResolvedOptions
        | IntlFn::ListFormatCtor
        | IntlFn::ListFormatSupportedLocalesOf
        | IntlFn::ListFormatFormat
        | IntlFn::ListFormatFormatToParts
        | IntlFn::ListFormatResolvedOptions
        | IntlFn::RelativeTimeFormatCtor
        | IntlFn::RelativeTimeFormatSupportedLocalesOf
        | IntlFn::RelativeTimeFormatFormat
        | IntlFn::RelativeTimeFormatFormatToParts
        | IntlFn::RelativeTimeFormatResolvedOptions => {
            call_intl_plural_list_relative(rt, func, this_arg, args, is_construct)
        }
        IntlFn::SegmenterCtor
        | IntlFn::SegmenterSupportedLocalesOf
        | IntlFn::SegmenterSegment
        | IntlFn::SegmenterResolvedOptions
        | IntlFn::SegmentsContaining
        | IntlFn::SegmentsIterator
        | IntlFn::SegmentIteratorNext
        | IntlFn::StringLocaleCompare
        | IntlFn::NumberToLocaleString
        | IntlFn::BigIntToLocaleString
        | IntlFn::DateToLocaleString
        | IntlFn::DateToLocaleDateString
        | IntlFn::DateToLocaleTimeString => {
            call_intl_segmenter_and_proto(rt, func, this_arg, args, is_construct)
        }
    }
}

fn call_intl_locale(
    rt: &mut Runtime,
    func: IntlFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        IntlFn::GetCanonicalLocales => {
            let list = canonicalize_locale_list(rt, arg(0))?;
            let (saved, arr_val, arr_ref) = alloc_rooted_empty_array(rt)?;
            for loc in list {
                let s = rt.alloc_string(loc.full_tag.as_str());
                push_array_elem(rt, arr_ref, s);
            }
            rt.shadow.pop_to(saved);
            Ok(arr_val)
        }
        IntlFn::SupportedValuesOf => {
            let key = rt.to_string_rust(arg(0))?;
            let values: &[&str] = match key.as_str() {
                "calendar" => &["gregory", "iso8601"],
                "collation" => &["default", "search"],
                "currency" => &["CAD", "EUR", "GBP", "JPY", "USD"],
                "numberingSystem" => &["latn"],
                "timeZone" => &["UTC"],
                "unit" => &[
                    "byte",
                    "celsius",
                    "fahrenheit",
                    "kilogram",
                    "kilometer",
                    "meter",
                    "millisecond",
                    "percent",
                    "second",
                ],
                _ => {
                    rt.throw_range_error(&format!(
                        "Invalid key `{key}` for Intl.supportedValuesOf"
                    ));
                    return Err(JsThrow);
                }
            };
            let (saved, arr_val, arr_ref) = alloc_rooted_empty_array(rt)?;
            for v in values {
                let s = rt.alloc_string(*v);
                push_array_elem(rt, arr_ref, s);
            }
            rt.shadow.pop_to(saved);
            Ok(arr_val)
        }

        // ---- Intl.Locale ----
        IntlFn::LocaleCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Intl.Locale requires 'new'");
                return Err(JsThrow);
            }
            let tag_arg = arg(0);
            let mut data = if let Some(r) = tag_arg.as_object_ref()
                && let ObjectKind::Intl(b) = &rt.heap.get_object(r).kind
                && let IntlObject::Locale(loc) = b.as_ref()
            {
                loc.clone()
            } else if tag_arg.is_string() || tag_arg.is_object() {
                let tag_s = rt.to_string_rust(tag_arg)?;
                match parse_bcp47(&tag_s) {
                    Ok(p) => p,
                    Err(msg) => {
                        rt.throw_range_error(&msg);
                        return Err(JsThrow);
                    }
                }
            } else {
                rt.throw_type_error("Intl.Locale first argument must be a string or Locale");
                return Err(JsThrow);
            };
            if !arg(1).is_undefined() {
                let opts = to_object_val(rt, arg(1))?;
                let saved = rt.shadow.sp();
                let res = (|| -> JsResult<()> {
                    rt.root_push(opts)?;
                    if let Some(lang) = get_string_opt(rt, opts, "language")? {
                        if !(is_ascii_alpha(&lang) && (2..=8).contains(&lang.len())) {
                            rt.throw_range_error(&format!("Invalid language option: {lang}"));
                            return Err(JsThrow);
                        }
                        data.language = canonicalize_language(&lang);
                    }
                    if let Some(sc) = get_string_opt(rt, opts, "script")? {
                        if !(sc.len() == 4 && is_ascii_alpha(&sc)) {
                            rt.throw_range_error(&format!("Invalid script option: {sc}"));
                            return Err(JsThrow);
                        }
                        let mut s = sc.to_ascii_lowercase();
                        if let Some(first) = s.get_mut(0..1) {
                            first.make_ascii_uppercase();
                        }
                        data.script = Some(s);
                    }
                    if let Some(reg) = get_string_opt(rt, opts, "region")? {
                        if !((reg.len() == 2 && is_ascii_alpha(&reg))
                            || (reg.len() == 3 && reg.bytes().all(|b| b.is_ascii_digit())))
                        {
                            rt.throw_range_error(&format!("Invalid region option: {reg}"));
                            return Err(JsThrow);
                        }
                        data.region = Some(reg.to_ascii_uppercase());
                    }
                    if let Some(ca) = get_string_opt(rt, opts, "calendar")? {
                        if !(is_ascii_alnum(&ca) && (3..=8).contains(&ca.len())) {
                            rt.throw_range_error(&format!("Invalid calendar option: {ca}"));
                            return Err(JsThrow);
                        }
                        data.calendar = Some(ca.to_ascii_lowercase());
                    }
                    if let Some(co) = get_string_opt(rt, opts, "collation")? {
                        if !(is_ascii_alnum(&co) && (3..=8).contains(&co.len())) {
                            rt.throw_range_error(&format!("Invalid collation option: {co}"));
                            return Err(JsThrow);
                        }
                        data.collation = Some(co.to_ascii_lowercase());
                    }
                    if let Some(hc) = get_string_opt(rt, opts, "hourCycle")? {
                        if !matches!(hc.as_str(), "h11" | "h12" | "h23" | "h24") {
                            rt.throw_range_error(&format!("Invalid hourCycle: {hc}"));
                            return Err(JsThrow);
                        }
                        data.hour_cycle = Some(hc);
                    }
                    if let Some(kf) = get_string_opt(rt, opts, "caseFirst")? {
                        if !matches!(kf.as_str(), "upper" | "lower" | "false") {
                            rt.throw_range_error(&format!("Invalid caseFirst: {kf}"));
                            return Err(JsThrow);
                        }
                        data.case_first = Some(kf);
                    }
                    if let Some(kn) = get_bool_opt(rt, opts, "numeric")? {
                        data.numeric = kn;
                    }
                    if let Some(nu) = get_string_opt(rt, opts, "numberingSystem")? {
                        if !(is_ascii_alnum(&nu) && (3..=8).contains(&nu.len())) {
                            rt.throw_range_error(&format!("Invalid numberingSystem option: {nu}"));
                            return Err(JsThrow);
                        }
                        data.numbering_system = Some(nu.to_ascii_lowercase());
                    }
                    rebuild_locale_tag(&mut data);
                    Ok(())
                })();
                rt.shadow.pop_to(saved);
                res?;
            }
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.intl_locale_proto));
            obj.kind = ObjectKind::Intl(Box::new(IntlObject::Locale(data)));
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        IntlFn::LocaleToString => {
            let loc = require_locale(rt, this_arg)?;
            Ok(rt.alloc_string(loc.full_tag))
        }
        IntlFn::LocaleMaximize => {
            let mut loc = require_locale(rt, this_arg)?;
            if loc.language == "en" {
                if loc.script.is_none() {
                    loc.script = Some("Latn".to_owned());
                }
                if loc.region.is_none() {
                    loc.region = Some("US".to_owned());
                }
            }
            rebuild_locale_tag(&mut loc);
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.intl_locale_proto));
            obj.kind = ObjectKind::Intl(Box::new(IntlObject::Locale(loc)));
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        IntlFn::LocaleMinimize => {
            let mut loc = require_locale(rt, this_arg)?;
            if loc.language == "en" {
                if loc.script.as_deref() == Some("Latn") {
                    loc.script = None;
                }
                if loc.region.as_deref() == Some("US") {
                    loc.region = None;
                }
            }
            rebuild_locale_tag(&mut loc);
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.intl_locale_proto));
            obj.kind = ObjectKind::Intl(Box::new(IntlObject::Locale(loc)));
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        IntlFn::LocaleGetBaseName => {
            let loc = require_locale(rt, this_arg)?;
            Ok(rt.alloc_string(format_bcp47_base(&loc)))
        }
        IntlFn::LocaleGetLanguage => {
            let loc = require_locale(rt, this_arg)?;
            Ok(rt.alloc_string(loc.language))
        }
        IntlFn::LocaleGetScript => {
            let loc = require_locale(rt, this_arg)?;
            Ok(loc
                .script
                .as_deref()
                .map_or(JsValue::UNDEFINED, |s| rt.alloc_string(s)))
        }
        IntlFn::LocaleGetRegion => {
            let loc = require_locale(rt, this_arg)?;
            Ok(loc
                .region
                .as_deref()
                .map_or(JsValue::UNDEFINED, |s| rt.alloc_string(s)))
        }
        IntlFn::LocaleGetCalendar => {
            let loc = require_locale(rt, this_arg)?;
            Ok(loc
                .calendar
                .as_deref()
                .map_or(JsValue::UNDEFINED, |s| rt.alloc_string(s)))
        }
        IntlFn::LocaleGetCollation => {
            let loc = require_locale(rt, this_arg)?;
            Ok(loc
                .collation
                .as_deref()
                .map_or(JsValue::UNDEFINED, |s| rt.alloc_string(s)))
        }
        IntlFn::LocaleGetHourCycle => {
            let loc = require_locale(rt, this_arg)?;
            Ok(loc
                .hour_cycle
                .as_deref()
                .map_or(JsValue::UNDEFINED, |s| rt.alloc_string(s)))
        }
        IntlFn::LocaleGetCaseFirst => {
            let loc = require_locale(rt, this_arg)?;
            Ok(loc
                .case_first
                .as_deref()
                .map_or(JsValue::UNDEFINED, |s| rt.alloc_string(s)))
        }
        IntlFn::LocaleGetNumeric => {
            let loc = require_locale(rt, this_arg)?;
            Ok(JsValue::from_bool(loc.numeric))
        }
        IntlFn::LocaleGetNumberingSystem => {
            let loc = require_locale(rt, this_arg)?;
            Ok(loc
                .numbering_system
                .as_deref()
                .map_or(JsValue::UNDEFINED, |s| rt.alloc_string(s)))
        }

        _ => unreachable!("unexpected IntlFn in call_intl_locale"),
    }
}

fn call_intl_collator_and_number(
    rt: &mut Runtime,
    func: IntlFn,
    this_arg: JsValue,
    args: &[JsValue],
    _is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        IntlFn::CollatorCtor => {
            let data = build_collator(rt, arg(0), arg(1))?;
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.intl_collator_proto));
            obj.kind = ObjectKind::Intl(Box::new(IntlObject::Collator(data)));
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        IntlFn::CollatorSupportedLocalesOf => supported_locales_of(rt, arg(0), arg(1)),
        IntlFn::CollatorGetCompare => {
            let col_ref = require_collator_ref(rt, this_arg)?;
            if let ObjectKind::Intl(b) = &rt.heap.get_object(col_ref).kind
                && let IntlObject::Collator(c) = b.as_ref()
                && let Some(bf) = c.bound_compare
            {
                return Ok(JsValue::from_object(bf));
            }
            let target = rt.alloc_native_fn(
                "compare",
                NativeFn::Intl(IntlFn::CollatorCompareCall),
                2,
                false,
            );
            let bound = alloc_bound_intl_fn(rt, target, JsValue::from_object(col_ref), 2);
            if let ObjectKind::Intl(b) = &mut rt.heap.get_object_mut(col_ref).kind
                && let IntlObject::Collator(c) = b.as_mut()
            {
                c.bound_compare = Some(bound);
            }
            Ok(JsValue::from_object(bound))
        }
        IntlFn::CollatorCompareCall => {
            let col_ref = require_collator_ref(rt, this_arg)?;
            let a = rt.to_string_rust(arg(0))?;
            let b = rt.to_string_rust(arg(1))?;
            let ObjectKind::Intl(bx) = &rt.heap.get_object(col_ref).kind else {
                unreachable!()
            };
            let IntlObject::Collator(cfg) = bx.as_ref() else {
                unreachable!()
            };
            Ok(JsValue::from_i32(collate_strings(cfg, &a, &b)))
        }
        IntlFn::CollatorResolvedOptions => {
            let col_ref = require_collator_ref(rt, this_arg)?;
            let cfg = match &rt.heap.get_object(col_ref).kind {
                ObjectKind::Intl(bx) => match bx.as_ref() {
                    IntlObject::Collator(c) => c.clone(),
                    _ => unreachable!(),
                },
                _ => unreachable!(),
            };
            let obj = rt.alloc_ordinary_object();
            let saved = rt.shadow.sp();
            rt.root_push(obj)?;
            let r = obj.as_object_ref().unwrap();
            set_str_prop(rt, r, "locale", &cfg.locale);
            set_str_prop(rt, r, "usage", &cfg.usage);
            set_str_prop(rt, r, "sensitivity", &cfg.sensitivity);
            set_bool_prop(rt, r, "ignorePunctuation", cfg.ignore_punctuation);
            set_str_prop(rt, r, "collation", &cfg.collation);
            set_bool_prop(rt, r, "numeric", cfg.numeric);
            set_str_prop(rt, r, "caseFirst", &cfg.case_first);
            rt.shadow.pop_to(saved);
            Ok(obj)
        }

        // ---- Intl.NumberFormat ----
        IntlFn::NumberFormatCtor => {
            let data = build_number_format(rt, arg(0), arg(1))?;
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.intl_number_format_proto));
            obj.kind = ObjectKind::Intl(Box::new(IntlObject::NumberFormat(data)));
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        IntlFn::NumberFormatSupportedLocalesOf => supported_locales_of(rt, arg(0), arg(1)),
        IntlFn::NumberFormatGetFormat => {
            let nf_ref = require_number_format_ref(rt, this_arg)?;
            if let ObjectKind::Intl(b) = &rt.heap.get_object(nf_ref).kind
                && let IntlObject::NumberFormat(nf) = b.as_ref()
                && let Some(bf) = nf.bound_format
            {
                return Ok(JsValue::from_object(bf));
            }
            let target = rt.alloc_native_fn(
                "format",
                NativeFn::Intl(IntlFn::NumberFormatFormatCall),
                1,
                false,
            );
            let bound = alloc_bound_intl_fn(rt, target, JsValue::from_object(nf_ref), 1);
            if let ObjectKind::Intl(b) = &mut rt.heap.get_object_mut(nf_ref).kind
                && let IntlObject::NumberFormat(nf) = b.as_mut()
            {
                nf.bound_format = Some(bound);
            }
            Ok(JsValue::from_object(bound))
        }
        IntlFn::NumberFormatFormatCall => {
            let nf_ref = require_number_format_ref(rt, this_arg)?;
            let num = to_intl_numeric(rt, arg(0))?;
            let cfg = clone_number_format(rt, nf_ref);
            let parts = format_number_parts(&cfg, &num);
            Ok(rt.alloc_string(parts_to_string(&parts)))
        }
        IntlFn::NumberFormatFormatToParts => {
            let nf_ref = require_number_format_ref(rt, this_arg)?;
            let num = to_intl_numeric(rt, arg(0))?;
            let cfg = clone_number_format(rt, nf_ref);
            let parts = format_number_parts(&cfg, &num);
            parts_to_js_array(rt, &parts)
        }
        IntlFn::NumberFormatFormatRange => {
            let nf_ref = require_number_format_ref(rt, this_arg)?;
            if arg(0).is_undefined() || arg(1).is_undefined() {
                rt.throw_type_error(
                    "Intl.NumberFormat.prototype.formatRange requires two arguments",
                );
                return Err(JsThrow);
            }
            let a = to_intl_numeric(rt, arg(0))?;
            let b = to_intl_numeric(rt, arg(1))?;
            if a.is_nan() || b.is_nan() {
                rt.throw_range_error("Invalid number range");
                return Err(JsThrow);
            }
            let cfg = clone_number_format(rt, nf_ref);
            let sa = parts_to_string(&format_number_parts(&cfg, &a));
            let sb = parts_to_string(&format_number_parts(&cfg, &b));
            if sa == sb {
                Ok(rt.alloc_string(format!("~{sa}")))
            } else {
                Ok(rt.alloc_string(format!("{sa} \u{2013} {sb}")))
            }
        }
        IntlFn::NumberFormatResolvedOptions => {
            let nf_ref = require_number_format_ref(rt, this_arg)?;
            let cfg = clone_number_format(rt, nf_ref);
            let obj = rt.alloc_ordinary_object();
            let saved = rt.shadow.sp();
            rt.root_push(obj)?;
            let r = obj.as_object_ref().unwrap();
            set_str_prop(rt, r, "locale", &cfg.locale);
            set_str_prop(rt, r, "numberingSystem", &cfg.numbering_system);
            set_str_prop(rt, r, "style", &cfg.style);
            if let Some(c) = &cfg.currency {
                set_str_prop(rt, r, "currency", c);
                set_str_prop(rt, r, "currencyDisplay", &cfg.currency_display);
            }
            if let Some(u) = &cfg.unit {
                set_str_prop(rt, r, "unit", u);
                set_str_prop(rt, r, "unitDisplay", &cfg.unit_display);
            }
            set_num_prop(rt, r, "minimumIntegerDigits", cfg.min_int_digits as f64);
            if let Some(v) = cfg.min_frac_digits {
                set_num_prop(rt, r, "minimumFractionDigits", v as f64);
            }
            if let Some(v) = cfg.max_frac_digits {
                set_num_prop(rt, r, "maximumFractionDigits", v as f64);
            }
            if let Some(v) = cfg.min_sig_digits {
                set_num_prop(rt, r, "minimumSignificantDigits", v as f64);
            }
            if let Some(v) = cfg.max_sig_digits {
                set_num_prop(rt, r, "maximumSignificantDigits", v as f64);
            }
            if cfg.use_grouping == "false" {
                set_bool_prop(rt, r, "useGrouping", false);
            } else {
                set_str_prop(rt, r, "useGrouping", &cfg.use_grouping);
            }
            set_str_prop(rt, r, "notation", &cfg.notation);
            if cfg.notation == "compact" {
                set_str_prop(rt, r, "compactDisplay", &cfg.compact_display);
            }
            set_str_prop(rt, r, "signDisplay", &cfg.sign_display);
            rt.shadow.pop_to(saved);
            Ok(obj)
        }

        _ => unreachable!("unexpected IntlFn in call_intl_collator_and_number"),
    }
}

fn call_intl_datetime(
    rt: &mut Runtime,
    func: IntlFn,
    this_arg: JsValue,
    args: &[JsValue],
    _is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        IntlFn::DateTimeFormatCtor => {
            let data = build_date_time_format(rt, arg(0), arg(1), 0)?;
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.intl_date_time_format_proto));
            obj.kind = ObjectKind::Intl(Box::new(IntlObject::DateTimeFormat(data)));
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        IntlFn::DateTimeFormatSupportedLocalesOf => supported_locales_of(rt, arg(0), arg(1)),
        IntlFn::DateTimeFormatGetFormat => {
            let dtf_ref = require_dtf_ref(rt, this_arg)?;
            if let ObjectKind::Intl(b) = &rt.heap.get_object(dtf_ref).kind
                && let IntlObject::DateTimeFormat(d) = b.as_ref()
                && let Some(bf) = d.bound_format
            {
                return Ok(JsValue::from_object(bf));
            }
            let target = rt.alloc_native_fn(
                "format",
                NativeFn::Intl(IntlFn::DateTimeFormatFormatCall),
                1,
                false,
            );
            let bound = alloc_bound_intl_fn(rt, target, JsValue::from_object(dtf_ref), 1);
            if let ObjectKind::Intl(b) = &mut rt.heap.get_object_mut(dtf_ref).kind
                && let IntlObject::DateTimeFormat(d) = b.as_mut()
            {
                d.bound_format = Some(bound);
            }
            Ok(JsValue::from_object(bound))
        }
        IntlFn::DateTimeFormatFormatCall => {
            let dtf_ref = require_dtf_ref(rt, this_arg)?;
            let ms = if arg(0).is_undefined() {
                host_clock_now_ms() as f64
            } else {
                rt.to_number(arg(0))?
            };
            let cfg = clone_dtf(rt, dtf_ref);
            let parts = match format_date_parts(&cfg, ms) {
                Ok(p) => p,
                Err(msg) => {
                    rt.throw_range_error(msg);
                    return Err(JsThrow);
                }
            };
            Ok(rt.alloc_string(parts_to_string(&parts)))
        }
        IntlFn::DateTimeFormatFormatToParts => {
            let dtf_ref = require_dtf_ref(rt, this_arg)?;
            let ms = if arg(0).is_undefined() {
                host_clock_now_ms() as f64
            } else {
                rt.to_number(arg(0))?
            };
            let cfg = clone_dtf(rt, dtf_ref);
            let parts = match format_date_parts(&cfg, ms) {
                Ok(p) => p,
                Err(msg) => {
                    rt.throw_range_error(msg);
                    return Err(JsThrow);
                }
            };
            parts_to_js_array(rt, &parts)
        }
        IntlFn::DateTimeFormatFormatRange => {
            let dtf_ref = require_dtf_ref(rt, this_arg)?;
            if arg(0).is_undefined() || arg(1).is_undefined() {
                rt.throw_type_error(
                    "Intl.DateTimeFormat.prototype.formatRange requires two arguments",
                );
                return Err(JsThrow);
            }
            let a = rt.to_number(arg(0))?;
            let b = rt.to_number(arg(1))?;
            let cfg = clone_dtf(rt, dtf_ref);
            let sa = match format_date_parts(&cfg, a) {
                Ok(p) => parts_to_string(&p),
                Err(msg) => {
                    rt.throw_range_error(msg);
                    return Err(JsThrow);
                }
            };
            let sb = match format_date_parts(&cfg, b) {
                Ok(p) => parts_to_string(&p),
                Err(msg) => {
                    rt.throw_range_error(msg);
                    return Err(JsThrow);
                }
            };
            if sa == sb {
                Ok(rt.alloc_string(sa))
            } else {
                Ok(rt.alloc_string(format!("{sa} \u{2013} {sb}")))
            }
        }
        IntlFn::DateTimeFormatResolvedOptions => {
            let dtf_ref = require_dtf_ref(rt, this_arg)?;
            let cfg = clone_dtf(rt, dtf_ref);
            let obj = rt.alloc_ordinary_object();
            let saved = rt.shadow.sp();
            rt.root_push(obj)?;
            let r = obj.as_object_ref().unwrap();
            set_str_prop(rt, r, "locale", &cfg.locale);
            set_str_prop(rt, r, "calendar", &cfg.calendar);
            set_str_prop(rt, r, "numberingSystem", &cfg.numbering_system);
            set_str_prop(rt, r, "timeZone", &cfg.time_zone);
            if let Some(hc) = &cfg.hour_cycle {
                set_str_prop(rt, r, "hourCycle", hc);
            }
            if let Some(h12) = cfg.hour12 {
                set_bool_prop(rt, r, "hour12", h12);
            }
            if let Some(v) = &cfg.date_style {
                set_str_prop(rt, r, "dateStyle", v);
            }
            if let Some(v) = &cfg.time_style {
                set_str_prop(rt, r, "timeStyle", v);
            }
            if cfg.date_style.is_none() && cfg.time_style.is_none() {
                for (k, opt) in [
                    ("weekday", &cfg.weekday),
                    ("era", &cfg.era),
                    ("year", &cfg.year),
                    ("month", &cfg.month),
                    ("day", &cfg.day),
                    ("hour", &cfg.hour),
                    ("minute", &cfg.minute),
                    ("second", &cfg.second),
                    ("timeZoneName", &cfg.time_zone_name),
                ] {
                    if let Some(v) = opt {
                        set_str_prop(rt, r, k, v);
                    }
                }
                if let Some(fsd) = cfg.fractional_second_digits {
                    set_num_prop(rt, r, "fractionalSecondDigits", f64::from(fsd));
                }
            }
            rt.shadow.pop_to(saved);
            Ok(obj)
        }

        _ => unreachable!("unexpected IntlFn in call_intl_datetime"),
    }
}

fn call_intl_plural_list_relative(
    rt: &mut Runtime,
    func: IntlFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        IntlFn::PluralRulesCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Intl.PluralRules requires 'new'");
                return Err(JsThrow);
            }
            let requested = canonicalize_locale_list(rt, arg(0))?;
            let (locale, _) = resolve_locale(&requested);
            let opts = require_options_object(rt, arg(1))?;
            validate_locale_matcher(rt, opts)?;
            let plural_type = match get_string_opt(rt, opts, "type")? {
                None => "cardinal".to_owned(),
                Some(t) if t == "cardinal" || t == "ordinal" => t,
                Some(t) => {
                    rt.throw_range_error(&format!("Invalid PluralRules type: {t}"));
                    return Err(JsThrow);
                }
            };
            let min_int_digits = get_int_opt(rt, opts, "minimumIntegerDigits", 1, 21)?.unwrap_or(1);
            let min_frac_opt = get_int_opt(rt, opts, "minimumFractionDigits", 0, 100)?;
            let max_frac_opt = get_int_opt(rt, opts, "maximumFractionDigits", 0, 100)?;
            let min_sig_opt = get_int_opt(rt, opts, "minimumSignificantDigits", 1, 21)?;
            let max_sig_opt = get_int_opt(rt, opts, "maximumSignificantDigits", 1, 21)?;
            let (min_frac_digits, max_frac_digits, min_sig_digits, max_sig_digits) =
                if min_sig_opt.is_some() || max_sig_opt.is_some() {
                    let min_s = min_sig_opt.unwrap_or(1);
                    let max_s = max_sig_opt.unwrap_or(21);
                    if min_s > max_s {
                        rt.throw_range_error(
                            "minimumSignificantDigits exceeds maximumSignificantDigits",
                        );
                        return Err(JsThrow);
                    }
                    (None, None, Some(min_s), Some(max_s))
                } else {
                    let min_f = min_frac_opt.unwrap_or(0);
                    let max_f = max_frac_opt.unwrap_or_else(|| 3usize.max(min_f));
                    if min_f > max_f {
                        rt.throw_range_error("minimumFractionDigits exceeds maximumFractionDigits");
                        return Err(JsThrow);
                    }
                    (Some(min_f), Some(max_f), None, None)
                };
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.intl_plural_rules_proto));
            obj.kind = ObjectKind::Intl(Box::new(IntlObject::PluralRules(IntlPluralRulesData {
                locale,
                plural_type,
                min_int_digits,
                min_frac_digits,
                max_frac_digits,
                min_sig_digits,
                max_sig_digits,
            })));
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        IntlFn::PluralRulesSupportedLocalesOf => supported_locales_of(rt, arg(0), arg(1)),
        IntlFn::PluralRulesSelect => {
            let cfg = require_plural_rules(rt, this_arg)?;
            let n = rt.to_number(arg(0))?;
            let has_frac =
                cfg.min_frac_digits.unwrap_or(0) > 0 || (n.is_finite() && n.fract() != 0.0);
            Ok(rt.alloc_string(select_english_plural(&cfg.plural_type, n, has_frac)))
        }
        IntlFn::PluralRulesSelectRange => {
            let cfg = require_plural_rules(rt, this_arg)?;
            if arg(0).is_undefined() || arg(1).is_undefined() {
                rt.throw_type_error(
                    "Intl.PluralRules.prototype.selectRange requires two arguments",
                );
                return Err(JsThrow);
            }
            let a = rt.to_number(arg(0))?;
            let b = rt.to_number(arg(1))?;
            if a.is_nan() || b.is_nan() {
                rt.throw_range_error("Invalid PluralRules range");
                return Err(JsThrow);
            }
            let has_frac = cfg.min_frac_digits.unwrap_or(0) > 0 || b.fract() != 0.0;
            Ok(rt.alloc_string(select_english_plural(&cfg.plural_type, b, has_frac)))
        }
        IntlFn::PluralRulesResolvedOptions => {
            let cfg = require_plural_rules(rt, this_arg)?;
            let obj = rt.alloc_ordinary_object();
            let outer_saved = rt.shadow.sp();
            let res = (|| -> JsResult<JsValue> {
                rt.root_push(obj)?;
                let r = obj.as_object_ref().unwrap();
                set_str_prop(rt, r, "locale", &cfg.locale);
                set_str_prop(rt, r, "type", &cfg.plural_type);
                set_num_prop(rt, r, "minimumIntegerDigits", cfg.min_int_digits as f64);
                if let Some(v) = cfg.min_frac_digits {
                    set_num_prop(rt, r, "minimumFractionDigits", v as f64);
                }
                if let Some(v) = cfg.max_frac_digits {
                    set_num_prop(rt, r, "maximumFractionDigits", v as f64);
                }
                if let Some(v) = cfg.min_sig_digits {
                    set_num_prop(rt, r, "minimumSignificantDigits", v as f64);
                }
                if let Some(v) = cfg.max_sig_digits {
                    set_num_prop(rt, r, "maximumSignificantDigits", v as f64);
                }
                set_str_prop(rt, r, "notation", "standard");
                let (saved, cats_val, cats_ref) = alloc_rooted_empty_array(rt)?;
                let cats: &[&str] = if cfg.plural_type == "ordinal" {
                    &["one", "two", "few", "other"]
                } else {
                    &["one", "other"]
                };
                for c in cats {
                    let s = rt.alloc_string(*c);
                    push_array_elem(rt, cats_ref, s);
                }
                let sym_pc = rt.interner.intern("pluralCategories");
                rt.define_own_data_property(r, sym_pc, cats_val, PropertyAttrs::DATA_DEFAULT);
                rt.shadow.pop_to(saved);
                Ok(obj)
            })();
            rt.shadow.pop_to(outer_saved);
            res
        }

        // ---- Intl.ListFormat ----
        IntlFn::ListFormatCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Intl.ListFormat requires 'new'");
                return Err(JsThrow);
            }
            let requested = canonicalize_locale_list(rt, arg(0))?;
            let (locale, _) = resolve_locale(&requested);
            let opts = require_options_object(rt, arg(1))?;
            validate_locale_matcher(rt, opts)?;
            let list_type = match get_string_opt(rt, opts, "type")? {
                None => "conjunction".to_owned(),
                Some(t) if matches!(t.as_str(), "conjunction" | "disjunction" | "unit") => t,
                Some(t) => {
                    rt.throw_range_error(&format!("Invalid ListFormat type: {t}"));
                    return Err(JsThrow);
                }
            };
            let style = match get_string_opt(rt, opts, "style")? {
                None => "long".to_owned(),
                Some(s) if matches!(s.as_str(), "long" | "short" | "narrow") => s,
                Some(s) => {
                    rt.throw_range_error(&format!("Invalid ListFormat style: {s}"));
                    return Err(JsThrow);
                }
            };
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.intl_list_format_proto));
            obj.kind = ObjectKind::Intl(Box::new(IntlObject::ListFormat(IntlListFormatData {
                locale,
                list_type,
                style,
            })));
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        IntlFn::ListFormatSupportedLocalesOf => supported_locales_of(rt, arg(0), arg(1)),
        IntlFn::ListFormatFormat => {
            let cfg = require_list_format(rt, this_arg)?;
            let items = collect_string_iterable(rt, arg(0))?;
            let parts = format_list_parts(&cfg, &items);
            Ok(rt.alloc_string(parts_to_string(&parts)))
        }
        IntlFn::ListFormatFormatToParts => {
            let cfg = require_list_format(rt, this_arg)?;
            let items = collect_string_iterable(rt, arg(0))?;
            let parts = format_list_parts(&cfg, &items);
            parts_to_js_array(rt, &parts)
        }
        IntlFn::ListFormatResolvedOptions => {
            let cfg = require_list_format(rt, this_arg)?;
            let obj = rt.alloc_ordinary_object();
            let saved = rt.shadow.sp();
            rt.root_push(obj)?;
            let r = obj.as_object_ref().unwrap();
            set_str_prop(rt, r, "locale", &cfg.locale);
            set_str_prop(rt, r, "type", &cfg.list_type);
            set_str_prop(rt, r, "style", &cfg.style);
            rt.shadow.pop_to(saved);
            Ok(obj)
        }

        // ---- Intl.RelativeTimeFormat ----
        IntlFn::RelativeTimeFormatCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Intl.RelativeTimeFormat requires 'new'");
                return Err(JsThrow);
            }
            let requested = canonicalize_locale_list(rt, arg(0))?;
            let (locale, matched) = resolve_locale(&requested);
            let opts = require_options_object(rt, arg(1))?;
            validate_locale_matcher(rt, opts)?;
            let style = match get_string_opt(rt, opts, "style")? {
                None => "long".to_owned(),
                Some(s) if matches!(s.as_str(), "long" | "short" | "narrow") => s,
                Some(s) => {
                    rt.throw_range_error(&format!("Invalid RelativeTimeFormat style: {s}"));
                    return Err(JsThrow);
                }
            };
            let numeric = match get_string_opt(rt, opts, "numeric")? {
                None => "always".to_owned(),
                Some(n) if n == "always" || n == "auto" => n,
                Some(n) => {
                    rt.throw_range_error(&format!("Invalid RelativeTimeFormat numeric: {n}"));
                    return Err(JsThrow);
                }
            };
            let numbering_system = get_string_opt(rt, opts, "numberingSystem")?
                .or_else(|| matched.and_then(|m| m.numbering_system.clone()))
                .unwrap_or_else(|| "latn".to_owned());
            let mut obj =
                JsObject::new_ordinary(Some(rt.intrinsics.intl_relative_time_format_proto));
            obj.kind = ObjectKind::Intl(Box::new(IntlObject::RelativeTimeFormat(
                IntlRelativeTimeFormatData {
                    locale,
                    numbering_system,
                    style,
                    numeric,
                },
            )));
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        IntlFn::RelativeTimeFormatSupportedLocalesOf => supported_locales_of(rt, arg(0), arg(1)),
        IntlFn::RelativeTimeFormatFormat => {
            let cfg = require_rtf(rt, this_arg)?;
            let val = rt.to_number(arg(0))?;
            if !val.is_finite() {
                rt.throw_range_error("Value need to be finite number for Intl.RelativeTimeFormat");
                return Err(JsThrow);
            }
            let unit_raw = rt.to_string_rust(arg(1))?;
            let Some(unit) = canonical_rtf_unit(&unit_raw) else {
                rt.throw_range_error(&format!("Invalid unit `{unit_raw}` for RelativeTimeFormat"));
                return Err(JsThrow);
            };
            let parts = format_relative_time_parts(&cfg, val, unit);
            let mut out = String::new();
            for (_, v, _) in parts {
                out.push_str(&v);
            }
            Ok(rt.alloc_string(out))
        }
        IntlFn::RelativeTimeFormatFormatToParts => {
            let cfg = require_rtf(rt, this_arg)?;
            let val = rt.to_number(arg(0))?;
            if !val.is_finite() {
                rt.throw_range_error("Value need to be finite number for Intl.RelativeTimeFormat");
                return Err(JsThrow);
            }
            let unit_raw = rt.to_string_rust(arg(1))?;
            let Some(unit) = canonical_rtf_unit(&unit_raw) else {
                rt.throw_range_error(&format!("Invalid unit `{unit_raw}` for RelativeTimeFormat"));
                return Err(JsThrow);
            };
            let parts = format_relative_time_parts(&cfg, val, unit);
            let (saved, arr_val, arr_ref) = alloc_rooted_empty_array(rt)?;
            let res = (|| -> JsResult<()> {
                for (ty, v, u_opt) in parts {
                    let item_saved = rt.shadow.sp();
                    let obj = rt.alloc_ordinary_object();
                    rt.root_push(obj)?;
                    let r = obj.as_object_ref().unwrap();
                    set_str_prop(rt, r, "type", &ty);
                    set_str_prop(rt, r, "value", &v);
                    if let Some(u) = u_opt {
                        set_str_prop(rt, r, "unit", &u);
                    }
                    push_array_elem(rt, arr_ref, obj);
                    rt.shadow.pop_to(item_saved);
                }
                Ok(())
            })();
            rt.shadow.pop_to(saved);
            res?;
            Ok(arr_val)
        }
        IntlFn::RelativeTimeFormatResolvedOptions => {
            let cfg = require_rtf(rt, this_arg)?;
            let obj = rt.alloc_ordinary_object();
            let saved = rt.shadow.sp();
            rt.root_push(obj)?;
            let r = obj.as_object_ref().unwrap();
            set_str_prop(rt, r, "locale", &cfg.locale);
            set_str_prop(rt, r, "style", &cfg.style);
            set_str_prop(rt, r, "numeric", &cfg.numeric);
            set_str_prop(rt, r, "numberingSystem", &cfg.numbering_system);
            rt.shadow.pop_to(saved);
            Ok(obj)
        }

        _ => unreachable!("unexpected IntlFn in call_intl_plural_list_relative"),
    }
}

fn call_intl_segmenter_and_proto(
    rt: &mut Runtime,
    func: IntlFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        IntlFn::SegmenterCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Intl.Segmenter requires 'new'");
                return Err(JsThrow);
            }
            let requested = canonicalize_locale_list(rt, arg(0))?;
            let (locale, _) = resolve_locale(&requested);
            let opts = require_options_object(rt, arg(1))?;
            validate_locale_matcher(rt, opts)?;
            let granularity = match get_string_opt(rt, opts, "granularity")? {
                None => SegmentGranularity::Grapheme,
                Some(g) if g == "grapheme" => SegmentGranularity::Grapheme,
                Some(g) if g == "word" => SegmentGranularity::Word,
                Some(g) if g == "sentence" => SegmentGranularity::Sentence,
                Some(g) => {
                    rt.throw_range_error(&format!("Invalid Segmenter granularity: {g}"));
                    return Err(JsThrow);
                }
            };
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.intl_segmenter_proto));
            obj.kind = ObjectKind::Intl(Box::new(IntlObject::Segmenter(IntlSegmenterData {
                locale,
                granularity,
            })));
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        IntlFn::SegmenterSupportedLocalesOf => supported_locales_of(rt, arg(0), arg(1)),
        IntlFn::SegmenterSegment => {
            let cfg = require_segmenter(rt, this_arg)?;
            let input = rt.to_string_rust(arg(0))?;
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.intl_segments_proto));
            obj.kind = ObjectKind::Intl(Box::new(IntlObject::Segments {
                granularity: cfg.granularity,
                input,
            }));
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        IntlFn::SegmenterResolvedOptions => {
            let cfg = require_segmenter(rt, this_arg)?;
            let obj = rt.alloc_ordinary_object();
            let saved = rt.shadow.sp();
            rt.root_push(obj)?;
            let r = obj.as_object_ref().unwrap();
            set_str_prop(rt, r, "locale", &cfg.locale);
            set_str_prop(rt, r, "granularity", cfg.granularity.as_str());
            rt.shadow.pop_to(saved);
            Ok(obj)
        }
        IntlFn::SegmentsContaining => {
            let (granularity, input) = require_segments(rt, this_arg)?;
            let idx = to_integer_or_infinity(rt.to_number(arg(0))?);
            let total_u16: usize = input.chars().map(char::len_utf16).sum();
            if idx < 0.0 || idx >= total_u16 as f64 {
                return Ok(JsValue::UNDEFINED);
            }
            let target = idx as usize;
            let segs = compute_segments(granularity, &input);
            for (start, text, is_wl) in segs {
                let end = start + text.chars().map(char::len_utf16).sum::<usize>();
                if target >= start && target < end {
                    return make_segment_data_obj(rt, granularity, &text, start, &input, is_wl);
                }
            }
            Ok(JsValue::UNDEFINED)
        }
        IntlFn::SegmentsIterator => {
            let (granularity, input) = require_segments(rt, this_arg)?;
            let segments = compute_segments(granularity, &input);
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.intl_segment_iterator_proto));
            obj.kind = ObjectKind::Intl(Box::new(IntlObject::SegmentIterator {
                segments,
                input,
                granularity,
                cursor: 0,
            }));
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        IntlFn::SegmentIteratorNext => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("SegmentIterator.next called on incompatible receiver");
                return Err(JsThrow);
            };
            let next_entry = if let ObjectKind::Intl(b) = &mut rt.heap.get_object_mut(r).kind
                && let IntlObject::SegmentIterator {
                    segments,
                    input,
                    granularity,
                    cursor,
                } = b.as_mut()
            {
                if *cursor < segments.len() {
                    let (idx, seg, wl) = segments[*cursor].clone();
                    *cursor += 1;
                    Some((*granularity, seg, idx, input.clone(), wl))
                } else {
                    None
                }
            } else {
                rt.throw_type_error("SegmentIterator.next called on incompatible receiver");
                return Err(JsThrow);
            };
            match next_entry {
                Some((gran, seg, idx, inp, wl)) => {
                    let val = make_segment_data_obj(rt, gran, &seg, idx, &inp, wl)?;
                    let saved = rt.shadow.sp();
                    rt.root_push(val)?;
                    let iter_res = rt.alloc_iter_result(val, false);
                    rt.shadow.pop_to(saved);
                    iter_res
                }
                None => rt.alloc_iter_result(JsValue::UNDEFINED, true),
            }
        }

        // ---- String / Number / BigInt / Date toLocale* Delegation ----
        IntlFn::StringLocaleCompare => {
            if this_arg.is_nullish() {
                rt.throw_type_error("String.prototype.localeCompare called on null or undefined");
                return Err(JsThrow);
            }
            let a = rt.to_string_rust(this_arg)?;
            let b = rt.to_string_rust(arg(0))?;
            let cfg = build_collator(rt, arg(1), arg(2))?;
            Ok(JsValue::from_i32(collate_strings(&cfg, &a, &b)))
        }
        IntlFn::NumberToLocaleString => {
            let num = if let Some(n) = this_arg.as_number() {
                n
            } else if let Some(r) = this_arg.as_object_ref()
                && let ObjectKind::BoxedPrimitive(v) = rt.heap.get_object(r).kind
                && let Some(n) = v.as_number()
            {
                n
            } else {
                rt.throw_type_error(
                    "Number.prototype.toLocaleString requires that 'this' be a Number",
                );
                return Err(JsThrow);
            };
            let cfg = build_number_format(rt, arg(0), arg(1))?;
            let parts = format_number_parts(&cfg, &IntlNumeric::Float(num));
            Ok(rt.alloc_string(parts_to_string(&parts)))
        }
        IntlFn::BigIntToLocaleString => {
            let num = if this_arg.is_bigint() {
                to_intl_numeric(rt, this_arg)?
            } else if let Some(r) = this_arg.as_object_ref()
                && let ObjectKind::BoxedPrimitive(v) = rt.heap.get_object(r).kind
                && v.is_bigint()
            {
                to_intl_numeric(rt, v)?
            } else {
                rt.throw_type_error(
                    "BigInt.prototype.toLocaleString requires that 'this' be a BigInt",
                );
                return Err(JsThrow);
            };
            let cfg = build_number_format(rt, arg(0), arg(1))?;
            let parts = format_number_parts(&cfg, &num);
            Ok(rt.alloc_string(parts_to_string(&parts)))
        }
        IntlFn::DateToLocaleString
        | IntlFn::DateToLocaleDateString
        | IntlFn::DateToLocaleTimeString => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("this is not a Date object");
                return Err(JsThrow);
            };
            let ObjectKind::Date(ms) = rt.heap.get_object(r).kind else {
                rt.throw_type_error("this is not a Date object");
                return Err(JsThrow);
            };
            if ms.is_nan() {
                return Ok(rt.alloc_string("Invalid Date"));
            }
            let mode = match func {
                IntlFn::DateToLocaleDateString => 0,
                IntlFn::DateToLocaleString => 1,
                _ => 2,
            };
            let cfg = build_date_time_format(rt, arg(0), arg(1), mode)?;
            let parts = match format_date_parts(&cfg, ms) {
                Ok(p) => p,
                Err(_) => return Ok(rt.alloc_string("Invalid Date")),
            };
            Ok(rt.alloc_string(parts_to_string(&parts)))
        }
        _ => unreachable!("unexpected IntlFn in call_intl_segmenter_and_proto"),
    }
}

// ---------------------------------------------------------------------------
// Internal Receiver & Helper Utilities
// ---------------------------------------------------------------------------

fn to_object_val(rt: &mut Runtime, v: JsValue) -> JsResult<JsValue> {
    if v.is_nullish() {
        rt.throw_type_error("Cannot convert undefined or null to object");
        return Err(JsThrow);
    }
    if v.is_object() {
        return Ok(v);
    }
    let proto = if v.is_string() {
        rt.intrinsics.string_proto
    } else if v.is_number() {
        rt.intrinsics.number_proto
    } else if v.is_bool() {
        rt.intrinsics.boolean_proto
    } else if v.is_symbol() {
        rt.intrinsics.symbol_proto
    } else if v.is_bigint() {
        rt.intrinsics.bigint_proto
    } else {
        rt.intrinsics.object_proto
    };
    let mut obj = JsObject::new_ordinary(Some(proto));
    obj.kind = ObjectKind::BoxedPrimitive(v);
    Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
}

fn alloc_bound_intl_fn(rt: &mut Runtime, target: GcRef, bound_this: JsValue, arity: u32) -> GcRef {
    let f = rt.heap.alloc_object(JsObject::new_function(
        Some(rt.intrinsics.function_proto),
        JsFunction::Bound(Box::new(crate::gc::BoundFnData {
            target,
            bound_this,
            bound_args: Vec::new(),
        })),
    ));
    let sym_len = crate::intern::SYM_LENGTH;
    rt.define_own_data_property(
        f,
        sym_len,
        JsValue::from_i32(arity as i32),
        PropertyAttrs::new(false, false, true),
    );
    f
}

fn to_intl_numeric(rt: &mut Runtime, v: JsValue) -> JsResult<IntlNumeric> {
    if v.is_bigint() {
        let s = rt.to_string_rust(v)?;
        let (neg, abs) = if let Some(rest) = s.strip_prefix('-') {
            (true, rest.to_owned())
        } else {
            (false, s)
        };
        return Ok(IntlNumeric::BigInt {
            neg,
            abs_digits: abs,
        });
    }
    Ok(IntlNumeric::Float(rt.to_number(v)?))
}

fn collect_string_iterable(rt: &mut Runtime, iterable: JsValue) -> JsResult<Vec<String>> {
    if iterable.is_undefined() {
        return Ok(Vec::new());
    }
    let (iter, next_fn) = rt.get_iterator(iterable)?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let mut out = Vec::new();
    let res = (|| -> JsResult<()> {
        while let Some(v) = rt.iterator_step(iter, next_fn)? {
            if !v.is_string() {
                rt.throw_type_error("Intl.ListFormat elements must be strings");
                return Err(JsThrow);
            }
            out.push(rt.to_string_rust(v)?);
        }
        Ok(())
    })();
    rt.shadow.pop_to(saved);
    res?;
    Ok(out)
}

fn set_str_prop(rt: &mut Runtime, obj: GcRef, key: &str, val: &str) {
    let sym = rt.interner.intern(key);
    let v = rt.alloc_string(val);
    rt.define_own_data_property(obj, sym, v, PropertyAttrs::DATA_DEFAULT);
}

fn set_bool_prop(rt: &mut Runtime, obj: GcRef, key: &str, val: bool) {
    let sym = rt.interner.intern(key);
    rt.define_own_data_property(
        obj,
        sym,
        JsValue::from_bool(val),
        PropertyAttrs::DATA_DEFAULT,
    );
}

fn set_num_prop(rt: &mut Runtime, obj: GcRef, key: &str, val: f64) {
    let sym = rt.interner.intern(key);
    rt.define_own_data_property(
        obj,
        sym,
        JsValue::from_number(val),
        PropertyAttrs::DATA_DEFAULT,
    );
}

fn require_locale(rt: &mut Runtime, v: JsValue) -> JsResult<IntlLocaleData> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Intl(b) = &rt.heap.get_object(r).kind
        && let IntlObject::Locale(loc) = b.as_ref()
    {
        return Ok(loc.clone());
    }
    rt.throw_type_error("Method called on incompatible Intl.Locale receiver");
    Err(JsThrow)
}

fn require_collator_ref(rt: &mut Runtime, v: JsValue) -> JsResult<GcRef> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Intl(b) = &rt.heap.get_object(r).kind
        && matches!(b.as_ref(), IntlObject::Collator(_))
    {
        return Ok(r);
    }
    rt.throw_type_error("Method called on incompatible Intl.Collator receiver");
    Err(JsThrow)
}

fn require_number_format_ref(rt: &mut Runtime, v: JsValue) -> JsResult<GcRef> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Intl(b) = &rt.heap.get_object(r).kind
        && matches!(b.as_ref(), IntlObject::NumberFormat(_))
    {
        return Ok(r);
    }
    rt.throw_type_error("Method called on incompatible Intl.NumberFormat receiver");
    Err(JsThrow)
}

fn clone_number_format(rt: &Runtime, r: GcRef) -> IntlNumberFormatData {
    match &rt.heap.get_object(r).kind {
        ObjectKind::Intl(b) => match b.as_ref() {
            IntlObject::NumberFormat(nf) => nf.clone(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    }
}

fn require_dtf_ref(rt: &mut Runtime, v: JsValue) -> JsResult<GcRef> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Intl(b) = &rt.heap.get_object(r).kind
        && matches!(b.as_ref(), IntlObject::DateTimeFormat(_))
    {
        return Ok(r);
    }
    rt.throw_type_error("Method called on incompatible Intl.DateTimeFormat receiver");
    Err(JsThrow)
}

fn clone_dtf(rt: &Runtime, r: GcRef) -> IntlDateTimeFormatData {
    match &rt.heap.get_object(r).kind {
        ObjectKind::Intl(b) => match b.as_ref() {
            IntlObject::DateTimeFormat(d) => d.clone(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    }
}

fn require_plural_rules(rt: &mut Runtime, v: JsValue) -> JsResult<IntlPluralRulesData> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Intl(b) = &rt.heap.get_object(r).kind
        && let IntlObject::PluralRules(p) = b.as_ref()
    {
        return Ok(p.clone());
    }
    rt.throw_type_error("Method called on incompatible Intl.PluralRules receiver");
    Err(JsThrow)
}

fn require_list_format(rt: &mut Runtime, v: JsValue) -> JsResult<IntlListFormatData> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Intl(b) = &rt.heap.get_object(r).kind
        && let IntlObject::ListFormat(l) = b.as_ref()
    {
        return Ok(l.clone());
    }
    rt.throw_type_error("Method called on incompatible Intl.ListFormat receiver");
    Err(JsThrow)
}

fn require_rtf(rt: &mut Runtime, v: JsValue) -> JsResult<IntlRelativeTimeFormatData> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Intl(b) = &rt.heap.get_object(r).kind
        && let IntlObject::RelativeTimeFormat(f) = b.as_ref()
    {
        return Ok(f.clone());
    }
    rt.throw_type_error("Method called on incompatible Intl.RelativeTimeFormat receiver");
    Err(JsThrow)
}

fn require_segmenter(rt: &mut Runtime, v: JsValue) -> JsResult<IntlSegmenterData> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Intl(b) = &rt.heap.get_object(r).kind
        && let IntlObject::Segmenter(s) = b.as_ref()
    {
        return Ok(s.clone());
    }
    rt.throw_type_error("Method called on incompatible Intl.Segmenter receiver");
    Err(JsThrow)
}

fn require_segments(rt: &mut Runtime, v: JsValue) -> JsResult<(SegmentGranularity, String)> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Intl(b) = &rt.heap.get_object(r).kind
        && let IntlObject::Segments { granularity, input } = b.as_ref()
    {
        return Ok((*granularity, input.clone()));
    }
    rt.throw_type_error("Method called on incompatible Segments receiver");
    Err(JsThrow)
}
