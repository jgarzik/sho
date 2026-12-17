//! Foundational ES2026 `Temporal` built-ins in pure Rust (zero external
//! crates), implementing ISO-8601 proleptic Gregorian calendar math, RFC 9557
//! parsing/serialization, UTC and fixed `±HH:MM` offset time zones, and
//! `Date.prototype.toTemporalInstant()`. Non-ISO calendars and non-UTC IANA
//! time zones fail explicitly with `RangeError`.

use crate::bigint::JsBigInt;
use crate::builtins::{define_data, define_method, define_to_string_tag, link_ctor_proto};
use crate::gc::{JsObject, NativeFn, ObjectKind, PropertyAttrs};
use crate::host::host_clock_now_ms;
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsThrow, JsValue, to_integer_or_infinity};

const NS_PER_US: i128 = 1_000;
const NS_PER_MS: i128 = 1_000_000;
const NS_PER_SEC: i128 = 1_000_000_000;
const NS_PER_MIN: i128 = 60 * NS_PER_SEC;
const NS_PER_HOUR: i128 = 3_600 * NS_PER_SEC;
const NS_PER_DAY: i128 = 86_400 * NS_PER_SEC;
const MAX_EPOCH_NS: i128 = 8_640_000_000_000_000_000_000; // ±8.64e21 ns

// ---------------------------------------------------------------------------
// Public NativeFn & ObjectKind Payloads
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemporalFn {
    NowTimeZoneId,
    NowInstant,
    NowZonedDateTimeISO,
    NowPlainDateTimeISO,
    NowPlainDateISO,
    NowPlainTimeISO,

    InstantCtor,
    InstantFrom,
    InstantFromEpochMs,
    InstantFromEpochNs,
    InstantCompare,
    InstantEpochMs,
    InstantEpochNs,
    InstantAdd,
    InstantSubtract,
    InstantUntil,
    InstantSince,
    InstantRound,
    InstantEquals,
    InstantToString,
    InstantToZonedDateTimeISO,

    DurationCtor,
    DurationFrom,
    DurationCompare,
    DurationGetField(u8),
    DurationSign,
    DurationBlank,
    DurationNegated,
    DurationAbs,
    DurationWith,
    DurationAdd,
    DurationSubtract,
    DurationRound,
    DurationTotal,
    DurationToString,

    PlainDateCtor,
    PlainDateFrom,
    PlainDateCompare,
    PlainDateGet(u8),
    PlainDateWith,
    PlainDateAdd,
    PlainDateSubtract,
    PlainDateUntil,
    PlainDateSince,
    PlainDateEquals,
    PlainDateToPlainDateTime,
    PlainDateToPlainYearMonth,
    PlainDateToPlainMonthDay,
    PlainDateToZonedDateTime,
    PlainDateToString,

    PlainTimeCtor,
    PlainTimeFrom,
    PlainTimeCompare,
    PlainTimeGet(u8),
    PlainTimeWith,
    PlainTimeAdd,
    PlainTimeSubtract,
    PlainTimeUntil,
    PlainTimeSince,
    PlainTimeRound,
    PlainTimeEquals,
    PlainTimeToString,

    PlainDateTimeCtor,
    PlainDateTimeFrom,
    PlainDateTimeCompare,
    PlainDateTimeGet(u8),
    PlainDateTimeWith,
    PlainDateTimeWithPlainTime,
    PlainDateTimeAdd,
    PlainDateTimeSubtract,
    PlainDateTimeUntil,
    PlainDateTimeSince,
    PlainDateTimeRound,
    PlainDateTimeEquals,
    PlainDateTimeToPlainDate,
    PlainDateTimeToPlainTime,
    PlainDateTimeToZonedDateTime,
    PlainDateTimeToString,

    PlainYearMonthCtor,
    PlainYearMonthFrom,
    PlainYearMonthCompare,
    PlainYearMonthGet(u8),
    PlainYearMonthWith,
    PlainYearMonthAdd,
    PlainYearMonthSubtract,
    PlainYearMonthUntil,
    PlainYearMonthSince,
    PlainYearMonthEquals,
    PlainYearMonthToPlainDate,
    PlainYearMonthToString,

    PlainMonthDayCtor,
    PlainMonthDayFrom,
    PlainMonthDayGet(u8),
    PlainMonthDayWith,
    PlainMonthDayEquals,
    PlainMonthDayToPlainDate,
    PlainMonthDayToString,

    ZonedDateTimeCtor,
    ZonedDateTimeFrom,
    ZonedDateTimeCompare,
    ZonedDateTimeGet(u8),
    ZonedDateTimeWith,
    ZonedDateTimeWithPlainTime,
    ZonedDateTimeWithTimeZone,
    ZonedDateTimeAdd,
    ZonedDateTimeSubtract,
    ZonedDateTimeUntil,
    ZonedDateTimeSince,
    ZonedDateTimeRound,
    ZonedDateTimeStartOfDay,
    ZonedDateTimeEquals,
    ZonedDateTimeToInstant,
    ZonedDateTimeToPlainDate,
    ZonedDateTimeToPlainTime,
    ZonedDateTimeToPlainDateTime,
    ZonedDateTimeToString,

    ValueOfForbidden,
    DateToTemporalInstant,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PlainDateData {
    pub year: i32,
    pub month: u8,
    pub day: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct PlainTimeData {
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub ms: u16,
    pub us: u16,
    pub ns: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DurationData {
    pub years: i64,
    pub months: i64,
    pub weeks: i64,
    pub days: i64,
    pub hours: i64,
    pub minutes: i64,
    pub seconds: i64,
    pub milliseconds: i64,
    pub microseconds: i64,
    pub nanoseconds: i64,
}

#[derive(Clone, Debug)]
pub enum TemporalObject {
    Instant(i128),
    Duration(DurationData),
    PlainDate(PlainDateData),
    PlainTime(PlainTimeData),
    PlainDateTime(PlainDateData, PlainTimeData),
    PlainYearMonth {
        year: i32,
        month: u8,
        ref_day: u8,
    },
    PlainMonthDay {
        month: u8,
        day: u8,
        ref_year: i32,
    },
    ZonedDateTime {
        epoch_ns: i128,
        tz_id: String,
        offset_ns: i64,
    },
}

// ---------------------------------------------------------------------------
// Installation
// ---------------------------------------------------------------------------

fn define_getter(rt: &mut Runtime, obj: GcRef, name: &str, f: TemporalFn) {
    let sym = rt.interner.intern(name);
    let getter = rt.alloc_native_fn(&format!("get {name}"), NativeFn::Temporal(f), 0, false);
    rt.define_own_accessor_property(
        obj,
        sym,
        JsValue::from_object(getter),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(false, true),
    );
}

fn install_common_str_methods(rt: &mut Runtime, proto: GcRef, to_str: TemporalFn) {
    define_method(rt, proto, "toString", NativeFn::Temporal(to_str), 0);
    define_method(rt, proto, "toJSON", NativeFn::Temporal(to_str), 0);
    define_method(rt, proto, "toLocaleString", NativeFn::Temporal(to_str), 0);
    define_method(
        rt,
        proto,
        "valueOf",
        NativeFn::Temporal(TemporalFn::ValueOfForbidden),
        0,
    );
}

pub fn install_temporal_builtins(rt: &mut Runtime, global: GcRef) {
    let temporal = rt.alloc_object_with_proto(Some(rt.intrinsics.object_proto));
    // Attach immediately so `temporal` is GC-rooted across subsequent bootstrap allocations.
    define_data(
        rt,
        global,
        "Temporal",
        JsValue::from_object(temporal),
        PropertyAttrs::METHOD_DEFAULT,
    );
    define_to_string_tag(rt, temporal, "Temporal");

    // 1. Temporal.Now
    let now_obj = rt.alloc_object_with_proto(Some(rt.intrinsics.object_proto));
    define_data(
        rt,
        temporal,
        "Now",
        JsValue::from_object(now_obj),
        PropertyAttrs::METHOD_DEFAULT,
    );
    for (name, f, arity) in [
        ("timeZoneId", TemporalFn::NowTimeZoneId, 0),
        ("instant", TemporalFn::NowInstant, 0),
        ("zonedDateTimeISO", TemporalFn::NowZonedDateTimeISO, 0),
        ("plainDateTimeISO", TemporalFn::NowPlainDateTimeISO, 0),
        ("plainDateISO", TemporalFn::NowPlainDateISO, 0),
        ("plainTimeISO", TemporalFn::NowPlainTimeISO, 0),
    ] {
        define_method(rt, now_obj, name, NativeFn::Temporal(f), arity);
    }
    define_to_string_tag(rt, now_obj, "Temporal.Now");

    // 2. Temporal.Instant
    let inst_proto = rt.intrinsics.temporal_instant_proto;
    let inst_ctor = rt.alloc_native_fn(
        "Instant",
        NativeFn::Temporal(TemporalFn::InstantCtor),
        1,
        true,
    );
    link_ctor_proto(rt, inst_ctor, inst_proto);
    for (name, f, arity) in [
        ("from", TemporalFn::InstantFrom, 1),
        ("fromEpochMilliseconds", TemporalFn::InstantFromEpochMs, 1),
        ("fromEpochNanoseconds", TemporalFn::InstantFromEpochNs, 1),
        ("compare", TemporalFn::InstantCompare, 2),
    ] {
        define_method(rt, inst_ctor, name, NativeFn::Temporal(f), arity);
    }
    define_getter(
        rt,
        inst_proto,
        "epochMilliseconds",
        TemporalFn::InstantEpochMs,
    );
    define_getter(
        rt,
        inst_proto,
        "epochNanoseconds",
        TemporalFn::InstantEpochNs,
    );
    for (name, f, arity) in [
        ("add", TemporalFn::InstantAdd, 1),
        ("subtract", TemporalFn::InstantSubtract, 1),
        ("until", TemporalFn::InstantUntil, 1),
        ("since", TemporalFn::InstantSince, 1),
        ("round", TemporalFn::InstantRound, 1),
        ("equals", TemporalFn::InstantEquals, 1),
        (
            "toZonedDateTimeISO",
            TemporalFn::InstantToZonedDateTimeISO,
            1,
        ),
    ] {
        define_method(rt, inst_proto, name, NativeFn::Temporal(f), arity);
    }
    install_common_str_methods(rt, inst_proto, TemporalFn::InstantToString);
    define_to_string_tag(rt, inst_proto, "Temporal.Instant");
    define_data(
        rt,
        temporal,
        "Instant",
        JsValue::from_object(inst_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 3. Temporal.Duration
    let dur_proto = rt.intrinsics.temporal_duration_proto;
    let dur_ctor = rt.alloc_native_fn(
        "Duration",
        NativeFn::Temporal(TemporalFn::DurationCtor),
        0,
        true,
    );
    link_ctor_proto(rt, dur_ctor, dur_proto);
    define_method(
        rt,
        dur_ctor,
        "from",
        NativeFn::Temporal(TemporalFn::DurationFrom),
        1,
    );
    define_method(
        rt,
        dur_ctor,
        "compare",
        NativeFn::Temporal(TemporalFn::DurationCompare),
        2,
    );
    for (idx, name) in [
        "years",
        "months",
        "weeks",
        "days",
        "hours",
        "minutes",
        "seconds",
        "milliseconds",
        "microseconds",
        "nanoseconds",
    ]
    .iter()
    .enumerate()
    {
        define_getter(rt, dur_proto, name, TemporalFn::DurationGetField(idx as u8));
    }
    define_getter(rt, dur_proto, "sign", TemporalFn::DurationSign);
    define_getter(rt, dur_proto, "blank", TemporalFn::DurationBlank);
    for (name, f, arity) in [
        ("negated", TemporalFn::DurationNegated, 0),
        ("abs", TemporalFn::DurationAbs, 0),
        ("with", TemporalFn::DurationWith, 1),
        ("add", TemporalFn::DurationAdd, 1),
        ("subtract", TemporalFn::DurationSubtract, 1),
        ("round", TemporalFn::DurationRound, 1),
        ("total", TemporalFn::DurationTotal, 1),
    ] {
        define_method(rt, dur_proto, name, NativeFn::Temporal(f), arity);
    }
    install_common_str_methods(rt, dur_proto, TemporalFn::DurationToString);
    define_to_string_tag(rt, dur_proto, "Temporal.Duration");
    define_data(
        rt,
        temporal,
        "Duration",
        JsValue::from_object(dur_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 4. Temporal.PlainDate
    let pd_proto = rt.intrinsics.temporal_plain_date_proto;
    let pd_ctor = rt.alloc_native_fn(
        "PlainDate",
        NativeFn::Temporal(TemporalFn::PlainDateCtor),
        3,
        true,
    );
    link_ctor_proto(rt, pd_ctor, pd_proto);
    define_method(
        rt,
        pd_ctor,
        "from",
        NativeFn::Temporal(TemporalFn::PlainDateFrom),
        1,
    );
    define_method(
        rt,
        pd_ctor,
        "compare",
        NativeFn::Temporal(TemporalFn::PlainDateCompare),
        2,
    );
    for (idx, name) in [
        "calendarId",
        "year",
        "month",
        "monthCode",
        "day",
        "dayOfWeek",
        "dayOfYear",
        "weekOfYear",
        "yearOfWeek",
        "daysInWeek",
        "daysInMonth",
        "daysInYear",
        "monthsInYear",
        "inLeapYear",
    ]
    .iter()
    .enumerate()
    {
        define_getter(rt, pd_proto, name, TemporalFn::PlainDateGet(idx as u8));
    }
    for (name, f, arity) in [
        ("with", TemporalFn::PlainDateWith, 1),
        ("add", TemporalFn::PlainDateAdd, 1),
        ("subtract", TemporalFn::PlainDateSubtract, 1),
        ("until", TemporalFn::PlainDateUntil, 1),
        ("since", TemporalFn::PlainDateSince, 1),
        ("equals", TemporalFn::PlainDateEquals, 1),
        ("toPlainDateTime", TemporalFn::PlainDateToPlainDateTime, 0),
        ("toPlainYearMonth", TemporalFn::PlainDateToPlainYearMonth, 0),
        ("toPlainMonthDay", TemporalFn::PlainDateToPlainMonthDay, 0),
        ("toZonedDateTime", TemporalFn::PlainDateToZonedDateTime, 1),
    ] {
        define_method(rt, pd_proto, name, NativeFn::Temporal(f), arity);
    }
    install_common_str_methods(rt, pd_proto, TemporalFn::PlainDateToString);
    define_to_string_tag(rt, pd_proto, "Temporal.PlainDate");
    define_data(
        rt,
        temporal,
        "PlainDate",
        JsValue::from_object(pd_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 5. Temporal.PlainTime
    let pt_proto = rt.intrinsics.temporal_plain_time_proto;
    let pt_ctor = rt.alloc_native_fn(
        "PlainTime",
        NativeFn::Temporal(TemporalFn::PlainTimeCtor),
        0,
        true,
    );
    link_ctor_proto(rt, pt_ctor, pt_proto);
    define_method(
        rt,
        pt_ctor,
        "from",
        NativeFn::Temporal(TemporalFn::PlainTimeFrom),
        1,
    );
    define_method(
        rt,
        pt_ctor,
        "compare",
        NativeFn::Temporal(TemporalFn::PlainTimeCompare),
        2,
    );
    for (idx, name) in [
        "hour",
        "minute",
        "second",
        "millisecond",
        "microsecond",
        "nanosecond",
    ]
    .iter()
    .enumerate()
    {
        define_getter(rt, pt_proto, name, TemporalFn::PlainTimeGet(idx as u8));
    }
    for (name, f, arity) in [
        ("with", TemporalFn::PlainTimeWith, 1),
        ("add", TemporalFn::PlainTimeAdd, 1),
        ("subtract", TemporalFn::PlainTimeSubtract, 1),
        ("until", TemporalFn::PlainTimeUntil, 1),
        ("since", TemporalFn::PlainTimeSince, 1),
        ("round", TemporalFn::PlainTimeRound, 1),
        ("equals", TemporalFn::PlainTimeEquals, 1),
    ] {
        define_method(rt, pt_proto, name, NativeFn::Temporal(f), arity);
    }
    install_common_str_methods(rt, pt_proto, TemporalFn::PlainTimeToString);
    define_to_string_tag(rt, pt_proto, "Temporal.PlainTime");
    define_data(
        rt,
        temporal,
        "PlainTime",
        JsValue::from_object(pt_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 6. Temporal.PlainDateTime
    let pdt_proto = rt.intrinsics.temporal_plain_date_time_proto;
    let pdt_ctor = rt.alloc_native_fn(
        "PlainDateTime",
        NativeFn::Temporal(TemporalFn::PlainDateTimeCtor),
        3,
        true,
    );
    link_ctor_proto(rt, pdt_ctor, pdt_proto);
    define_method(
        rt,
        pdt_ctor,
        "from",
        NativeFn::Temporal(TemporalFn::PlainDateTimeFrom),
        1,
    );
    define_method(
        rt,
        pdt_ctor,
        "compare",
        NativeFn::Temporal(TemporalFn::PlainDateTimeCompare),
        2,
    );
    for (idx, name) in [
        "calendarId",
        "year",
        "month",
        "monthCode",
        "day",
        "dayOfWeek",
        "dayOfYear",
        "weekOfYear",
        "yearOfWeek",
        "daysInWeek",
        "daysInMonth",
        "daysInYear",
        "monthsInYear",
        "inLeapYear",
        "hour",
        "minute",
        "second",
        "millisecond",
        "microsecond",
        "nanosecond",
    ]
    .iter()
    .enumerate()
    {
        define_getter(rt, pdt_proto, name, TemporalFn::PlainDateTimeGet(idx as u8));
    }
    for (name, f, arity) in [
        ("with", TemporalFn::PlainDateTimeWith, 1),
        ("withPlainTime", TemporalFn::PlainDateTimeWithPlainTime, 0),
        ("add", TemporalFn::PlainDateTimeAdd, 1),
        ("subtract", TemporalFn::PlainDateTimeSubtract, 1),
        ("until", TemporalFn::PlainDateTimeUntil, 1),
        ("since", TemporalFn::PlainDateTimeSince, 1),
        ("round", TemporalFn::PlainDateTimeRound, 1),
        ("equals", TemporalFn::PlainDateTimeEquals, 1),
        ("toPlainDate", TemporalFn::PlainDateTimeToPlainDate, 0),
        ("toPlainTime", TemporalFn::PlainDateTimeToPlainTime, 0),
        (
            "toZonedDateTime",
            TemporalFn::PlainDateTimeToZonedDateTime,
            1,
        ),
    ] {
        define_method(rt, pdt_proto, name, NativeFn::Temporal(f), arity);
    }
    install_common_str_methods(rt, pdt_proto, TemporalFn::PlainDateTimeToString);
    define_to_string_tag(rt, pdt_proto, "Temporal.PlainDateTime");
    define_data(
        rt,
        temporal,
        "PlainDateTime",
        JsValue::from_object(pdt_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 7. Temporal.PlainYearMonth
    let ym_proto = rt.intrinsics.temporal_plain_year_month_proto;
    let ym_ctor = rt.alloc_native_fn(
        "PlainYearMonth",
        NativeFn::Temporal(TemporalFn::PlainYearMonthCtor),
        2,
        true,
    );
    link_ctor_proto(rt, ym_ctor, ym_proto);
    define_method(
        rt,
        ym_ctor,
        "from",
        NativeFn::Temporal(TemporalFn::PlainYearMonthFrom),
        1,
    );
    define_method(
        rt,
        ym_ctor,
        "compare",
        NativeFn::Temporal(TemporalFn::PlainYearMonthCompare),
        2,
    );
    for (idx, name) in [
        "calendarId",
        "year",
        "month",
        "monthCode",
        "daysInMonth",
        "daysInYear",
        "monthsInYear",
        "inLeapYear",
    ]
    .iter()
    .enumerate()
    {
        define_getter(rt, ym_proto, name, TemporalFn::PlainYearMonthGet(idx as u8));
    }
    for (name, f, arity) in [
        ("with", TemporalFn::PlainYearMonthWith, 1),
        ("add", TemporalFn::PlainYearMonthAdd, 1),
        ("subtract", TemporalFn::PlainYearMonthSubtract, 1),
        ("until", TemporalFn::PlainYearMonthUntil, 1),
        ("since", TemporalFn::PlainYearMonthSince, 1),
        ("equals", TemporalFn::PlainYearMonthEquals, 1),
        ("toPlainDate", TemporalFn::PlainYearMonthToPlainDate, 1),
    ] {
        define_method(rt, ym_proto, name, NativeFn::Temporal(f), arity);
    }
    install_common_str_methods(rt, ym_proto, TemporalFn::PlainYearMonthToString);
    define_to_string_tag(rt, ym_proto, "Temporal.PlainYearMonth");
    define_data(
        rt,
        temporal,
        "PlainYearMonth",
        JsValue::from_object(ym_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 8. Temporal.PlainMonthDay
    let md_proto = rt.intrinsics.temporal_plain_month_day_proto;
    let md_ctor = rt.alloc_native_fn(
        "PlainMonthDay",
        NativeFn::Temporal(TemporalFn::PlainMonthDayCtor),
        2,
        true,
    );
    link_ctor_proto(rt, md_ctor, md_proto);
    define_method(
        rt,
        md_ctor,
        "from",
        NativeFn::Temporal(TemporalFn::PlainMonthDayFrom),
        1,
    );
    for (idx, name) in ["calendarId", "monthCode", "day"].iter().enumerate() {
        define_getter(rt, md_proto, name, TemporalFn::PlainMonthDayGet(idx as u8));
    }
    for (name, f, arity) in [
        ("with", TemporalFn::PlainMonthDayWith, 1),
        ("equals", TemporalFn::PlainMonthDayEquals, 1),
        ("toPlainDate", TemporalFn::PlainMonthDayToPlainDate, 1),
    ] {
        define_method(rt, md_proto, name, NativeFn::Temporal(f), arity);
    }
    install_common_str_methods(rt, md_proto, TemporalFn::PlainMonthDayToString);
    define_to_string_tag(rt, md_proto, "Temporal.PlainMonthDay");
    define_data(
        rt,
        temporal,
        "PlainMonthDay",
        JsValue::from_object(md_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 9. Temporal.ZonedDateTime
    let zdt_proto = rt.intrinsics.temporal_zoned_date_time_proto;
    let zdt_ctor = rt.alloc_native_fn(
        "ZonedDateTime",
        NativeFn::Temporal(TemporalFn::ZonedDateTimeCtor),
        2,
        true,
    );
    link_ctor_proto(rt, zdt_ctor, zdt_proto);
    define_method(
        rt,
        zdt_ctor,
        "from",
        NativeFn::Temporal(TemporalFn::ZonedDateTimeFrom),
        1,
    );
    define_method(
        rt,
        zdt_ctor,
        "compare",
        NativeFn::Temporal(TemporalFn::ZonedDateTimeCompare),
        2,
    );
    for (idx, name) in [
        "calendarId",
        "timeZoneId",
        "epochMilliseconds",
        "epochNanoseconds",
        "offset",
        "offsetNanoseconds",
        "hoursInDay",
        "year",
        "month",
        "monthCode",
        "day",
        "dayOfWeek",
        "dayOfYear",
        "weekOfYear",
        "yearOfWeek",
        "daysInWeek",
        "daysInMonth",
        "daysInYear",
        "monthsInYear",
        "inLeapYear",
        "hour",
        "minute",
        "second",
        "millisecond",
        "microsecond",
        "nanosecond",
    ]
    .iter()
    .enumerate()
    {
        define_getter(rt, zdt_proto, name, TemporalFn::ZonedDateTimeGet(idx as u8));
    }
    for (name, f, arity) in [
        ("with", TemporalFn::ZonedDateTimeWith, 1),
        ("withPlainTime", TemporalFn::ZonedDateTimeWithPlainTime, 0),
        ("withTimeZone", TemporalFn::ZonedDateTimeWithTimeZone, 1),
        ("add", TemporalFn::ZonedDateTimeAdd, 1),
        ("subtract", TemporalFn::ZonedDateTimeSubtract, 1),
        ("until", TemporalFn::ZonedDateTimeUntil, 1),
        ("since", TemporalFn::ZonedDateTimeSince, 1),
        ("round", TemporalFn::ZonedDateTimeRound, 1),
        ("startOfDay", TemporalFn::ZonedDateTimeStartOfDay, 0),
        ("equals", TemporalFn::ZonedDateTimeEquals, 1),
        ("toInstant", TemporalFn::ZonedDateTimeToInstant, 0),
        ("toPlainDate", TemporalFn::ZonedDateTimeToPlainDate, 0),
        ("toPlainTime", TemporalFn::ZonedDateTimeToPlainTime, 0),
        (
            "toPlainDateTime",
            TemporalFn::ZonedDateTimeToPlainDateTime,
            0,
        ),
    ] {
        define_method(rt, zdt_proto, name, NativeFn::Temporal(f), arity);
    }
    install_common_str_methods(rt, zdt_proto, TemporalFn::ZonedDateTimeToString);
    define_to_string_tag(rt, zdt_proto, "Temporal.ZonedDateTime");
    define_data(
        rt,
        temporal,
        "ZonedDateTime",
        JsValue::from_object(zdt_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // Date.prototype.toTemporalInstant()
    define_method(
        rt,
        rt.intrinsics.date_proto,
        "toTemporalInstant",
        NativeFn::Temporal(TemporalFn::DateToTemporalInstant),
        0,
    );
}

// ---------------------------------------------------------------------------
// ISO-8601 Calendar & Time Math
// ---------------------------------------------------------------------------

#[inline]
fn is_leap_year(y: i32) -> bool {
    let y = i64::from(y);
    (y % 4 == 0) && ((y % 100 != 0) || (y % 400 == 0))
}

#[inline]
fn days_in_month(y: i32, m: u8) -> u8 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

#[inline]
fn days_in_year(y: i32) -> u16 {
    if is_leap_year(y) { 366 } else { 365 }
}

/// Civil days since 1970-01-01 (Howard Hinnant's exact proleptic Gregorian algorithm).
fn epoch_days_from_date(d: PlainDateData) -> i64 {
    let y = i64::from(d.year) - i64::from(d.month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = i64::from(d.month);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + i64::from(d.day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn date_from_epoch_days(z: i64) -> PlainDateData {
    let z = z.saturating_add(719_468);
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    let year = y + i64::from(month <= 2);
    PlainDateData {
        year: year as i32,
        month: month as u8,
        day: day as u8,
    }
}

fn date_from_epoch_days_checked(z: i64) -> Result<PlainDateData, String> {
    if !(-100_000_001..=100_000_000).contains(&z) {
        return Err("Temporal date out of representable range".to_owned());
    }
    let d = date_from_epoch_days(z);
    validate_date(
        i64::from(d.year),
        i64::from(d.month),
        i64::from(d.day),
        false,
    )
}

fn epoch_ns_to_datetime_checked(epoch_ns: i128) -> Result<(PlainDateData, PlainTimeData), String> {
    if epoch_ns.abs() > MAX_EPOCH_NS + NS_PER_DAY {
        return Err("Temporal date-time out of representable range".to_owned());
    }
    let days = epoch_ns.div_euclid(NS_PER_DAY);
    let days_i64 = i64::try_from(days)
        .map_err(|_| "Temporal date-time out of representable range".to_owned())?;
    let d = date_from_epoch_days_checked(days_i64)?;
    let rem = epoch_ns.rem_euclid(NS_PER_DAY);
    Ok((d, time_from_ns(rem)))
}

fn day_of_week(d: PlainDateData) -> u8 {
    // 1970-01-01 was Thursday (4); ISO weekday: 1=Mon..7=Sun
    ((epoch_days_from_date(d) + 3).rem_euclid(7) + 1) as u8
}

fn day_of_year(d: PlainDateData) -> u16 {
    let jan1 = epoch_days_from_date(PlainDateData {
        year: d.year,
        month: 1,
        day: 1,
    });
    (epoch_days_from_date(d) - jan1 + 1) as u16
}

fn iso_week_of_year(d: PlainDateData) -> (u8, i32) {
    let doy = i32::from(day_of_year(d));
    let dow = i32::from(day_of_week(d));
    let w = (doy - dow + 10) / 7;
    if w < 1 {
        let prev_dec31 = PlainDateData {
            year: d.year - 1,
            month: 12,
            day: 31,
        };
        let (pw, _) = iso_week_of_year(prev_dec31);
        (pw, d.year - 1)
    } else if w == 53 {
        let dec31 = PlainDateData {
            year: d.year,
            month: 12,
            day: 31,
        };
        let dec31_dow = day_of_week(dec31);
        if dec31_dow < 4 {
            (1, d.year + 1)
        } else {
            (53, d.year)
        }
    } else {
        (w as u8, d.year)
    }
}

fn time_to_ns(t: PlainTimeData) -> i128 {
    i128::from(t.hour) * NS_PER_HOUR
        + i128::from(t.minute) * NS_PER_MIN
        + i128::from(t.second) * NS_PER_SEC
        + i128::from(t.ms) * NS_PER_MS
        + i128::from(t.us) * NS_PER_US
        + i128::from(t.ns)
}

fn time_from_ns(ns_in_day: i128) -> PlainTimeData {
    let mut rem = ns_in_day.rem_euclid(NS_PER_DAY);
    let hour = (rem / NS_PER_HOUR) as u8;
    rem %= NS_PER_HOUR;
    let minute = (rem / NS_PER_MIN) as u8;
    rem %= NS_PER_MIN;
    let second = (rem / NS_PER_SEC) as u8;
    rem %= NS_PER_SEC;
    let ms = (rem / NS_PER_MS) as u16;
    rem %= NS_PER_MS;
    let us = (rem / NS_PER_US) as u16;
    let ns = (rem % NS_PER_US) as u16;
    PlainTimeData {
        hour,
        minute,
        second,
        ms,
        us,
        ns,
    }
}

fn datetime_to_epoch_ns(d: PlainDateData, t: PlainTimeData) -> i128 {
    i128::from(epoch_days_from_date(d)) * NS_PER_DAY + time_to_ns(t)
}

fn epoch_ns_to_datetime(epoch_ns: i128) -> (PlainDateData, PlainTimeData) {
    let days = epoch_ns.div_euclid(NS_PER_DAY) as i64;
    let rem = epoch_ns.rem_euclid(NS_PER_DAY);
    (date_from_epoch_days(days), time_from_ns(rem))
}

fn validate_date(
    year: i64,
    month: i64,
    day: i64,
    constrain: bool,
) -> Result<PlainDateData, String> {
    if !(-271_821..=275_760).contains(&year) {
        return Err(format!("Temporal year out of range: {year}"));
    }
    let y = year as i32;
    let m = if constrain {
        if month < 1 {
            return Err("Month must be >= 1".to_owned());
        }
        month.min(12) as u8
    } else {
        if !(1..=12).contains(&month) {
            return Err(format!("Month out of range: {month}"));
        }
        month as u8
    };
    let max_d = i64::from(days_in_month(y, m));
    let d = if constrain {
        if day < 1 {
            return Err("Day must be >= 1".to_owned());
        }
        day.min(max_d) as u8
    } else {
        if !(1..=max_d).contains(&day) {
            return Err(format!("Day {day} out of range for {y}-{m:02}"));
        }
        day as u8
    };
    Ok(PlainDateData {
        year: y,
        month: m,
        day: d,
    })
}

fn validate_time(
    hour: i64,
    minute: i64,
    second: i64,
    ms: i64,
    us: i64,
    ns: i64,
    constrain: bool,
) -> Result<PlainTimeData, String> {
    let clamp = |v: i64, max: i64, name: &str| -> Result<i64, String> {
        if v < 0 {
            return Err(format!("{name} must be >= 0"));
        }
        if v > max {
            if constrain {
                Ok(max)
            } else {
                Err(format!("{name} out of range: {v}"))
            }
        } else {
            Ok(v)
        }
    };
    Ok(PlainTimeData {
        hour: clamp(hour, 23, "hour")? as u8,
        minute: clamp(minute, 59, "minute")? as u8,
        second: clamp(second, 59, "second")? as u8,
        ms: clamp(ms, 999, "millisecond")? as u16,
        us: clamp(us, 999, "microsecond")? as u16,
        ns: clamp(ns, 999, "nanosecond")? as u16,
    })
}

fn check_calendar(cal: &str) -> Result<(), String> {
    if cal.eq_ignore_ascii_case("iso8601") {
        Ok(())
    } else {
        Err(format!(
            "Unsupported Temporal calendar `{cal}` (only `iso8601` is supported)"
        ))
    }
}

fn parse_temporal_tz(tz: &str) -> Result<(String, i64), String> {
    if tz.eq_ignore_ascii_case("UTC")
        || tz.eq_ignore_ascii_case("Etc/UTC")
        || tz.eq_ignore_ascii_case("Etc/GMT")
        || tz.eq_ignore_ascii_case("GMT")
    {
        return Ok(("UTC".to_owned(), 0));
    }
    // Time zone identifiers only allow ±HH:MM (minute-precision offsets), never sub-minute seconds.
    let b = tz.as_bytes();
    let is_minute_offset = (b.len() == 6 && (b[0] == b'+' || b[0] == b'-') && b[3] == b':')
        || (b.len() == 5 && (b[0] == b'+' || b[0] == b'-'))
        || (b.len() == 3 && (b[0] == b'+' || b[0] == b'-'));
    if is_minute_offset && let Ok((canon, offset_ns)) = parse_utc_offset(tz) {
        return Ok((canon, offset_ns));
    }
    Err(format!(
        "Unsupported Temporal time zone `{tz}` (only UTC and fixed ±HH:MM offsets are supported)"
    ))
}

fn parse_utc_offset(s: &str) -> Result<(String, i64), String> {
    let b = s.as_bytes();
    if !s.is_ascii() || b.len() < 3 || (b[0] != b'+' && b[0] != b'-') {
        return Err(format!("Invalid UTC offset: {s}"));
    }
    let sign: i64 = if b[0] == b'-' { -1 } else { 1 };
    let rest = &s[1..];
    let (hh, mm, ss): (i64, i64, i64) = if rest.len() == 2 {
        (
            rest.parse().map_err(|_| format!("Invalid offset: {s}"))?,
            0,
            0,
        )
    } else if rest.len() == 4 && rest.bytes().all(|c| c.is_ascii_digit()) {
        (
            rest[0..2]
                .parse()
                .map_err(|_| format!("Invalid offset: {s}"))?,
            rest[2..4]
                .parse()
                .map_err(|_| format!("Invalid offset: {s}"))?,
            0,
        )
    } else if rest.len() == 5 && rest.as_bytes()[2] == b':' {
        (
            rest[0..2]
                .parse()
                .map_err(|_| format!("Invalid offset: {s}"))?,
            rest[3..5]
                .parse()
                .map_err(|_| format!("Invalid offset: {s}"))?,
            0,
        )
    } else if rest.len() == 8 && rest.as_bytes()[2] == b':' && rest.as_bytes()[5] == b':' {
        (
            rest[0..2]
                .parse()
                .map_err(|_| format!("Invalid offset: {s}"))?,
            rest[3..5]
                .parse()
                .map_err(|_| format!("Invalid offset: {s}"))?,
            rest[6..8]
                .parse()
                .map_err(|_| format!("Invalid offset: {s}"))?,
        )
    } else {
        return Err(format!("Invalid UTC offset: {s}"));
    };
    if !(0..=23).contains(&hh) || !(0..=59).contains(&mm) || !(0..=59).contains(&ss) {
        return Err(format!("UTC offset out of range: {s}"));
    }
    let total_ns = sign * (hh * 3600 + mm * 60 + ss) * (NS_PER_SEC as i64);
    let canon = format_offset_ns(total_ns);
    Ok((canon, total_ns))
}

fn format_offset_ns(offset_ns: i64) -> String {
    let sign = if offset_ns < 0 { '-' } else { '+' };
    let abs_sec = offset_ns.unsigned_abs() / 1_000_000_000;
    let hh = abs_sec / 3600;
    let mm = (abs_sec % 3600) / 60;
    let ss = abs_sec % 60;
    if ss == 0 {
        format!("{sign}{hh:02}:{mm:02}")
    } else {
        format!("{sign}{hh:02}:{mm:02}:{ss:02}")
    }
}

fn format_year(y: i32) -> String {
    if (0..=9999).contains(&y) {
        format!("{y:04}")
    } else if y < 0 {
        format!("-{:06}", y.unsigned_abs())
    } else {
        format!("+{y:06}")
    }
}

fn format_plain_date(d: PlainDateData) -> String {
    format!("{}-{:02}-{:02}", format_year(d.year), d.month, d.day)
}

fn format_plain_time(t: PlainTimeData) -> String {
    let sub_ns = u32::from(t.ms) * 1_000_000 + u32::from(t.us) * 1_000 + u32::from(t.ns);
    if sub_ns == 0 {
        format!("{:02}:{:02}:{:02}", t.hour, t.minute, t.second)
    } else {
        let frac = format!("{sub_ns:09}");
        let trimmed = frac.trim_end_matches('0');
        format!("{:02}:{:02}:{:02}.{trimmed}", t.hour, t.minute, t.second)
    }
}

fn format_instant(epoch_ns: i128, offset_ns: i64, use_z: bool) -> String {
    let (d, t) = epoch_ns_to_datetime(epoch_ns + i128::from(offset_ns));
    let suffix = if use_z && offset_ns == 0 {
        "Z".to_owned()
    } else {
        format_offset_ns(offset_ns)
    };
    format!("{}T{}{suffix}", format_plain_date(d), format_plain_time(t))
}

fn format_duration(d: DurationData) -> String {
    let neg = d.sign() < 0;
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    out.push('P');
    if d.years != 0 {
        out.push_str(&format!("{}Y", d.years.unsigned_abs()));
    }
    if d.months != 0 {
        out.push_str(&format!("{}M", d.months.unsigned_abs()));
    }
    if d.weeks != 0 {
        out.push_str(&format!("{}W", d.weeks.unsigned_abs()));
    }
    if d.days != 0 {
        out.push_str(&format!("{}D", d.days.unsigned_abs()));
    }
    let has_time = d.hours != 0
        || d.minutes != 0
        || d.seconds != 0
        || d.milliseconds != 0
        || d.microseconds != 0
        || d.nanoseconds != 0;
    if has_time {
        out.push('T');
        if d.hours != 0 {
            out.push_str(&format!("{}H", d.hours.unsigned_abs()));
        }
        if d.minutes != 0 {
            out.push_str(&format!("{}M", d.minutes.unsigned_abs()));
        }
        let sub_ns = d.seconds.unsigned_abs() as u128 * 1_000_000_000
            + d.milliseconds.unsigned_abs() as u128 * 1_000_000
            + d.microseconds.unsigned_abs() as u128 * 1_000
            + d.nanoseconds.unsigned_abs() as u128;
        if sub_ns != 0 {
            let whole = sub_ns / 1_000_000_000;
            let frac = sub_ns % 1_000_000_000;
            if frac == 0 {
                out.push_str(&format!("{whole}S"));
            } else {
                let f = format!("{frac:09}");
                out.push_str(&format!("{whole}.{}S", f.trim_end_matches('0')));
            }
        }
    } else if out.ends_with('P') {
        out.push_str("T0S");
    }
    out
}

impl DurationData {
    fn fields(&self) -> [i64; 10] {
        [
            self.years,
            self.months,
            self.weeks,
            self.days,
            self.hours,
            self.minutes,
            self.seconds,
            self.milliseconds,
            self.microseconds,
            self.nanoseconds,
        ]
    }

    fn sign(&self) -> i32 {
        for f in self.fields() {
            if f > 0 {
                return 1;
            }
            if f < 0 {
                return -1;
            }
        }
        0
    }

    fn validate(self) -> Result<Self, String> {
        let mut sign = 0i32;
        for f in self.fields() {
            let s = f.signum() as i32;
            if s != 0 {
                if sign != 0 && sign != s {
                    return Err("Temporal.Duration fields must not have mixed signs".to_owned());
                }
                sign = s;
            }
        }
        Ok(self)
    }

    fn negated(self) -> Self {
        Self {
            years: self.years.saturating_neg(),
            months: self.months.saturating_neg(),
            weeks: self.weeks.saturating_neg(),
            days: self.days.saturating_neg(),
            hours: self.hours.saturating_neg(),
            minutes: self.minutes.saturating_neg(),
            seconds: self.seconds.saturating_neg(),
            milliseconds: self.milliseconds.saturating_neg(),
            microseconds: self.microseconds.saturating_neg(),
            nanoseconds: self.nanoseconds.saturating_neg(),
        }
    }

    fn abs(self) -> Self {
        Self {
            years: self.years.saturating_abs(),
            months: self.months.saturating_abs(),
            weeks: self.weeks.saturating_abs(),
            days: self.days.saturating_abs(),
            hours: self.hours.saturating_abs(),
            minutes: self.minutes.saturating_abs(),
            seconds: self.seconds.saturating_abs(),
            milliseconds: self.milliseconds.saturating_abs(),
            microseconds: self.microseconds.saturating_abs(),
            nanoseconds: self.nanoseconds.saturating_abs(),
        }
    }

    fn has_calendar_units(self) -> bool {
        self.years != 0 || self.months != 0 || self.weeks != 0
    }

    fn total_time_ns(self) -> i128 {
        i128::from(self.days) * NS_PER_DAY
            + i128::from(self.hours) * NS_PER_HOUR
            + i128::from(self.minutes) * NS_PER_MIN
            + i128::from(self.seconds) * NS_PER_SEC
            + i128::from(self.milliseconds) * NS_PER_MS
            + i128::from(self.microseconds) * NS_PER_US
            + i128::from(self.nanoseconds)
    }

    fn time_only_ns(self) -> i128 {
        i128::from(self.hours) * NS_PER_HOUR
            + i128::from(self.minutes) * NS_PER_MIN
            + i128::from(self.seconds) * NS_PER_SEC
            + i128::from(self.milliseconds) * NS_PER_MS
            + i128::from(self.microseconds) * NS_PER_US
            + i128::from(self.nanoseconds)
    }

    fn largest_time_unit(self) -> &'static str {
        if self.days != 0 {
            "day"
        } else if self.hours != 0 {
            "hour"
        } else if self.minutes != 0 {
            "minute"
        } else if self.seconds != 0 {
            "second"
        } else if self.milliseconds != 0 {
            "millisecond"
        } else if self.microseconds != 0 {
            "microsecond"
        } else {
            "nanosecond"
        }
    }
}

fn time_unit_rank(unit: &str) -> Option<u8> {
    match unit {
        "day" | "days" => Some(6),
        "hour" | "hours" => Some(5),
        "minute" | "minutes" => Some(4),
        "second" | "seconds" => Some(3),
        "millisecond" | "milliseconds" => Some(2),
        "microsecond" | "microseconds" => Some(1),
        "nanosecond" | "nanoseconds" => Some(0),
        _ => None,
    }
}

fn time_unit_name_from_rank(rank: u8) -> &'static str {
    match rank {
        6 => "day",
        5 => "hour",
        4 => "minute",
        3 => "second",
        2 => "millisecond",
        1 => "microsecond",
        _ => "nanosecond",
    }
}

fn duration_from_ns(ns: i128, largest_unit: &str) -> Result<DurationData, String> {
    let neg = ns < 0;
    let mut rem = ns.unsigned_abs();
    let mut out = DurationData::default();
    let sign = |v: u128| -> i64 {
        let clamped = v.min(i64::MAX as u128) as i64;
        if neg { -clamped } else { clamped }
    };
    match largest_unit {
        "day" | "days" => {
            out.days = sign(rem / (NS_PER_DAY as u128));
            rem %= NS_PER_DAY as u128;
            out.hours = sign(rem / (NS_PER_HOUR as u128));
            rem %= NS_PER_HOUR as u128;
            out.minutes = sign(rem / (NS_PER_MIN as u128));
            rem %= NS_PER_MIN as u128;
            out.seconds = sign(rem / (NS_PER_SEC as u128));
            rem %= NS_PER_SEC as u128;
            out.milliseconds = sign(rem / (NS_PER_MS as u128));
            rem %= NS_PER_MS as u128;
            out.microseconds = sign(rem / (NS_PER_US as u128));
            out.nanoseconds = sign(rem % (NS_PER_US as u128));
        }
        "hour" | "hours" => {
            out.hours = sign(rem / (NS_PER_HOUR as u128));
            rem %= NS_PER_HOUR as u128;
            out.minutes = sign(rem / (NS_PER_MIN as u128));
            rem %= NS_PER_MIN as u128;
            out.seconds = sign(rem / (NS_PER_SEC as u128));
            rem %= NS_PER_SEC as u128;
            out.milliseconds = sign(rem / (NS_PER_MS as u128));
            rem %= NS_PER_MS as u128;
            out.microseconds = sign(rem / (NS_PER_US as u128));
            out.nanoseconds = sign(rem % (NS_PER_US as u128));
        }
        "minute" | "minutes" => {
            out.minutes = sign(rem / (NS_PER_MIN as u128));
            rem %= NS_PER_MIN as u128;
            out.seconds = sign(rem / (NS_PER_SEC as u128));
            rem %= NS_PER_SEC as u128;
            out.milliseconds = sign(rem / (NS_PER_MS as u128));
            rem %= NS_PER_MS as u128;
            out.microseconds = sign(rem / (NS_PER_US as u128));
            out.nanoseconds = sign(rem % (NS_PER_US as u128));
        }
        "second" | "seconds" => {
            out.seconds = sign(rem / (NS_PER_SEC as u128));
            rem %= NS_PER_SEC as u128;
            out.milliseconds = sign(rem / (NS_PER_MS as u128));
            rem %= NS_PER_MS as u128;
            out.microseconds = sign(rem / (NS_PER_US as u128));
            out.nanoseconds = sign(rem % (NS_PER_US as u128));
        }
        "millisecond" | "milliseconds" => {
            out.milliseconds = sign(rem / (NS_PER_MS as u128));
            rem %= NS_PER_MS as u128;
            out.microseconds = sign(rem / (NS_PER_US as u128));
            out.nanoseconds = sign(rem % (NS_PER_US as u128));
        }
        "microsecond" | "microseconds" => {
            out.microseconds = sign(rem / (NS_PER_US as u128));
            out.nanoseconds = sign(rem % (NS_PER_US as u128));
        }
        "nanosecond" | "nanoseconds" => {
            out.nanoseconds = sign(rem);
        }
        _ => {
            return Err(format!("Unsupported Temporal largestUnit: {largest_unit}"));
        }
    }
    Ok(out)
}

fn diff_plain_dates(
    a: PlainDateData,
    b: PlainDateData,
    largest: &str,
) -> Result<DurationData, String> {
    let diff_days = epoch_days_from_date(b) - epoch_days_from_date(a);
    match largest {
        "auto" | "day" | "days" => Ok(DurationData {
            days: diff_days,
            ..DurationData::default()
        }),
        "week" | "weeks" => Ok(DurationData {
            weeks: diff_days / 7,
            days: diff_days % 7,
            ..DurationData::default()
        }),
        "month" | "months" | "year" | "years" => {
            if a == b {
                return Ok(DurationData::default());
            }
            let forward = b > a;
            let mut months = (i64::from(b.year) - i64::from(a.year)) * 12
                + (i64::from(b.month) - i64::from(a.month));
            let advance = |m_delta: i64| -> Result<PlainDateData, String> {
                let total = i64::from(a.year) * 12 + i64::from(a.month - 1) + m_delta;
                validate_date(
                    total.div_euclid(12),
                    total.rem_euclid(12) + 1,
                    i64::from(a.day),
                    true,
                )
            };
            let mut mid = advance(months)?;
            if forward && mid > b {
                months -= 1;
                mid = advance(months)?;
            } else if !forward && mid < b {
                months += 1;
                mid = advance(months)?;
            }
            let rem_days = epoch_days_from_date(b) - epoch_days_from_date(mid);
            if largest == "year" || largest == "years" {
                Ok(DurationData {
                    years: months / 12,
                    months: months % 12,
                    days: rem_days,
                    ..DurationData::default()
                })
            } else {
                Ok(DurationData {
                    months,
                    days: rem_days,
                    ..DurationData::default()
                })
            }
        }
        _ => Err(format!(
            "Unsupported Temporal PlainDate largestUnit: {largest}"
        )),
    }
}

fn add_date_duration(
    d: PlainDateData,
    dur: DurationData,
    constrain: bool,
) -> Result<PlainDateData, String> {
    let base_months = i64::from(d.year) * 12 + i64::from(d.month - 1);
    let year_months = dur
        .years
        .checked_mul(12)
        .ok_or_else(|| "Temporal date arithmetic overflow".to_owned())?;
    let total_months = base_months
        .checked_add(year_months)
        .and_then(|v| v.checked_add(dur.months))
        .ok_or_else(|| "Temporal date arithmetic overflow".to_owned())?;
    let new_y = total_months.div_euclid(12);
    let new_m = total_months.rem_euclid(12) + 1;
    let intermediate = validate_date(new_y, new_m, i64::from(d.day), constrain)?;
    let week_days = dur
        .weeks
        .checked_mul(7)
        .ok_or_else(|| "Temporal date arithmetic overflow".to_owned())?;
    let balanced_time_days = i64::try_from(dur.time_only_ns() / NS_PER_DAY)
        .map_err(|_| "Temporal date arithmetic overflow".to_owned())?;
    let extra_days = week_days
        .checked_add(dur.days)
        .and_then(|v| v.checked_add(balanced_time_days))
        .ok_or_else(|| "Temporal date arithmetic overflow".to_owned())?;
    let final_days = epoch_days_from_date(intermediate)
        .checked_add(extra_days)
        .ok_or_else(|| "Temporal date arithmetic overflow".to_owned())?;
    date_from_epoch_days_checked(final_days)
}

fn unit_ns(unit: &str) -> Option<i128> {
    match unit {
        "day" | "days" => Some(NS_PER_DAY),
        "hour" | "hours" => Some(NS_PER_HOUR),
        "minute" | "minutes" => Some(NS_PER_MIN),
        "second" | "seconds" => Some(NS_PER_SEC),
        "millisecond" | "milliseconds" => Some(NS_PER_MS),
        "microsecond" | "microseconds" => Some(NS_PER_US),
        "nanosecond" | "nanoseconds" => Some(1),
        _ => None,
    }
}

fn round_i128(val: i128, inc: i128, mode: &str) -> i128 {
    if inc <= 1 {
        return val;
    }
    let q = val.div_euclid(inc);
    let r = val.rem_euclid(inc);
    if r == 0 {
        return val;
    }
    let twice_r = r * 2;
    let up = match mode {
        "ceil" => true,
        "floor" => false,
        "trunc" => val < 0,
        "expand" => val >= 0,
        "halfFloor" => twice_r > inc,
        "halfCeil" => twice_r >= inc,
        "halfTrunc" => {
            if val >= 0 {
                twice_r > inc
            } else {
                twice_r >= inc
            }
        }
        "halfEven" => {
            if twice_r > inc {
                true
            } else if twice_r < inc {
                false
            } else {
                q.rem_euclid(2) != 0
            }
        }
        _ => {
            // halfExpand (Temporal default)
            if val >= 0 {
                twice_r >= inc
            } else {
                twice_r > inc
            }
        }
    };
    if up { (q + 1) * inc } else { q * inc }
}

// ---------------------------------------------------------------------------
// RFC 9557 / ISO-8601 Parsers
// ---------------------------------------------------------------------------

struct ParsedIso {
    date: Option<PlainDateData>,
    time: Option<PlainTimeData>,
    offset_ns: Option<i64>,
    has_z: bool,
    tz_annotation: Option<String>,
    calendar_annotation: Option<String>,
    calendar_critical: bool,
}

fn parse_iso_string(raw: &str) -> Result<ParsedIso, String> {
    if raw.is_empty() {
        return Err("Empty Temporal ISO string".to_owned());
    }
    // Split bracketed annotations `[...]` at the end
    let mut main = raw;
    let mut tz_annotation: Option<String> = None;
    let mut calendar_annotation: Option<String> = None;
    let mut calendar_critical = false;
    let mut annotations: Vec<&str> = Vec::new();
    while main.ends_with(']') {
        let Some(open) = main.rfind('[') else {
            return Err(format!("Malformed bracket annotation in `{raw}`"));
        };
        annotations.push(&main[open + 1..main.len() - 1]);
        main = &main[..open];
    }
    annotations.reverse();
    for (idx, ann) in annotations.iter().enumerate() {
        let is_critical = ann.starts_with('!');
        let trimmed = ann.strip_prefix('!').unwrap_or(ann);
        if let Some((k, v)) = trimmed.split_once('=') {
            if k.is_empty()
                || !k.as_bytes()[0].is_ascii_lowercase()
                || !k
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
            {
                return Err(format!("Invalid RFC 9557 annotation key `{k}`"));
            }
            if v.is_empty() {
                return Err(format!("Empty RFC 9557 annotation value for `{k}`"));
            }
            if k == "u-ca" {
                if calendar_annotation.is_some() && is_critical {
                    return Err("Duplicate critical calendar annotation".to_owned());
                }
                if calendar_annotation.is_none() {
                    calendar_annotation = Some(v.to_owned());
                    calendar_critical = is_critical;
                }
            } else if is_critical {
                return Err(format!("Unknown critical annotation `[!{k}={v}]`"));
            }
        } else if idx == 0 {
            tz_annotation = Some(trimmed.to_owned());
        } else {
            return Err(format!("Invalid Temporal annotation `[{ann}]`"));
        }
    }

    // Time-only string (e.g. `14:30:00` or `T14:30:00`)
    if let Some(t_body) = main.strip_prefix('T').or_else(|| main.strip_prefix('t')) {
        let (t, off, has_z) = parse_iso_time_and_offset(t_body)?;
        return Ok(ParsedIso {
            date: None,
            time: Some(t),
            offset_ns: off,
            has_z,
            tz_annotation,
            calendar_annotation,
            calendar_critical,
        });
    }
    if main.len() >= 5 && main.as_bytes()[2] == b':' {
        let (t, off, has_z) = parse_iso_time_and_offset(main)?;
        return Ok(ParsedIso {
            date: None,
            time: Some(t),
            offset_ns: off,
            has_z,
            tz_annotation,
            calendar_annotation,
            calendar_critical,
        });
    }

    // MonthDay `--MM-DD` or `MM-DD`
    if let Some(md) = main.strip_prefix("--") {
        let (m, d) = parse_mm_dd(md)?;
        return Ok(ParsedIso {
            date: Some(validate_date(1972, m, d, false)?),
            time: None,
            offset_ns: None,
            has_z: false,
            tz_annotation,
            calendar_annotation,
            calendar_critical,
        });
    }
    if main.len() == 5 && main.as_bytes()[2] == b'-' {
        let (m, d) = parse_mm_dd(main)?;
        return Ok(ParsedIso {
            date: Some(validate_date(1972, m, d, false)?),
            time: None,
            offset_ns: None,
            has_z: false,
            tz_annotation,
            calendar_annotation,
            calendar_critical,
        });
    }

    // Split date and optional time at `T`, `t`, or ` `
    let (date_part, time_part) = if let Some(pos) = main.find(['T', 't', ' ']) {
        (&main[..pos], Some(&main[pos + 1..]))
    } else {
        (main, None)
    };
    let date = parse_iso_date(date_part)?;
    let (time, offset_ns, has_z) = if let Some(tp) = time_part {
        let (t, off, z) = parse_iso_time_and_offset(tp)?;
        (Some(t), off, z)
    } else {
        (None, None, false)
    };
    Ok(ParsedIso {
        date: Some(date),
        time,
        offset_ns,
        has_z,
        tz_annotation,
        calendar_annotation,
        calendar_critical,
    })
}

fn parse_mm_dd(s: &str) -> Result<(i64, i64), String> {
    if !s.is_ascii() || s.len() != 5 || s.as_bytes()[2] != b'-' {
        return Err(format!("Invalid ISO month-day: {s}"));
    }
    let m: i64 = s[0..2].parse().map_err(|_| format!("Invalid month: {s}"))?;
    let d: i64 = s[3..5].parse().map_err(|_| format!("Invalid day: {s}"))?;
    Ok((m, d))
}

fn parse_iso_date(s: &str) -> Result<PlainDateData, String> {
    let (sign, rest) = if let Some(r) = s.strip_prefix('+') {
        (1i64, r)
    } else if let Some(r) = s.strip_prefix('-') {
        (-1i64, r)
    } else {
        (1i64, s)
    };
    let parts: Vec<&str> = rest.split('-').collect();
    let (y_str, m_str, d_str) = match parts.as_slice() {
        [y, m, d] => (*y, *m, *d),
        [y, m] => (*y, *m, "01"),
        _ => return Err(format!("Invalid ISO date: {s}")),
    };
    if s.starts_with(['+', '-']) && y_str.len() != 6 {
        return Err(format!("Extended ISO year must have 6 digits: {s}"));
    }
    if !s.starts_with(['+', '-']) && y_str.len() != 4 {
        return Err(format!("ISO year must have 4 digits: {s}"));
    }
    if m_str.len() != 2 || d_str.len() != 2 {
        return Err(format!("Invalid ISO date: {s}"));
    }
    let y: i64 = y_str.parse().map_err(|_| format!("Invalid year: {s}"))?;
    if sign < 0 && y == 0 {
        return Err("Negative zero year `-000000` is invalid".to_owned());
    }
    let m: i64 = m_str.parse().map_err(|_| format!("Invalid month: {s}"))?;
    let d: i64 = d_str.parse().map_err(|_| format!("Invalid day: {s}"))?;
    validate_date(sign * y, m, d, false)
}

fn parse_iso_time_and_offset(s: &str) -> Result<(PlainTimeData, Option<i64>, bool), String> {
    let (time_str, offset_ns, has_z) = if let Some(t) = s.strip_suffix(['Z', 'z']) {
        (t, Some(0i64), true)
    } else if let Some(pos) = s.rfind(['+', '-']) {
        let (_, off) = parse_utc_offset(&s[pos..])?;
        (&s[..pos], Some(off), false)
    } else {
        (s, None, false)
    };

    let (hms, frac_opt) = if let Some(pos) = time_str.find(['.', ',']) {
        (&time_str[..pos], Some(&time_str[pos + 1..]))
    } else {
        (time_str, None)
    };
    let parts: Vec<&str> = hms.split(':').collect();
    let (h, m, sec): (i64, i64, i64) = match parts.as_slice() {
        [hh] if hh.len() == 2 => (hh.parse().map_err(|_| format!("Invalid hour: {s}"))?, 0, 0),
        [hh, mm] => (
            hh.parse().map_err(|_| format!("Invalid hour: {s}"))?,
            mm.parse().map_err(|_| format!("Invalid minute: {s}"))?,
            0,
        ),
        [hh, mm, ss] => (
            hh.parse().map_err(|_| format!("Invalid hour: {s}"))?,
            mm.parse().map_err(|_| format!("Invalid minute: {s}"))?,
            ss.parse().map_err(|_| format!("Invalid second: {s}"))?,
        ),
        _ => return Err(format!("Invalid ISO time: {s}")),
    };
    let sec_clamped = if sec == 60 { 59 } else { sec };
    let mut sub_ns = 0u32;
    if let Some(frac) = frac_opt {
        if frac.is_empty() || frac.len() > 9 || !frac.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("Invalid fractional seconds: {s}"));
        }
        let mut padded = frac.to_owned();
        while padded.len() < 9 {
            padded.push('0');
        }
        sub_ns = padded.parse().unwrap_or(0);
    }
    let ms = (sub_ns / 1_000_000) as i64;
    let us = ((sub_ns / 1_000) % 1_000) as i64;
    let ns = (sub_ns % 1_000) as i64;
    let t = validate_time(h, m, sec_clamped, ms, us, ns, false)?;
    Ok((t, offset_ns, has_z))
}

fn parse_iso_duration(s: &str) -> Result<DurationData, String> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return Err("Empty ISO duration".to_owned());
    }
    let mut pos = 0usize;
    let sign: i64 = if bytes[0] == b'-' {
        pos = 1;
        -1
    } else if bytes[0] == b'+' {
        pos = 1;
        1
    } else {
        1
    };
    if pos >= bytes.len() || !matches!(bytes[pos], b'P' | b'p') {
        return Err(format!("Invalid ISO duration: {s}"));
    }
    pos += 1;
    let mut d = DurationData::default();
    let mut in_time = false;
    let mut any_unit = false;
    let mut any_time_unit = false;
    let mut last_rank: u8 = 0;
    let mut seen_frac = false;
    while pos < bytes.len() {
        if matches!(bytes[pos], b'T' | b't') {
            if in_time {
                return Err(format!("Duplicate `T` in ISO duration: {s}"));
            }
            in_time = true;
            pos += 1;
            continue;
        }
        if seen_frac {
            return Err(format!(
                "Fractional component must be the final unit in ISO duration: {s}"
            ));
        }
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos == start {
            return Err(format!("Invalid ISO duration: {s}"));
        }
        let whole: i64 = s[start..pos]
            .parse()
            .map_err(|_| format!("Duration component overflow: {s}"))?;
        let mut frac_ns: i64 = 0;
        let mut has_frac = false;
        if pos < bytes.len() && matches!(bytes[pos], b'.' | b',') {
            has_frac = true;
            seen_frac = true;
            pos += 1;
            let fstart = pos;
            while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            let fstr = &s[fstart..pos];
            if fstr.is_empty() || fstr.len() > 9 {
                return Err(format!("Invalid fractional duration: {s}"));
            }
            let mut padded = fstr.to_owned();
            while padded.len() < 9 {
                padded.push('0');
            }
            frac_ns = padded.parse().unwrap_or(0);
        }
        if pos >= bytes.len() {
            return Err(format!("Missing unit designator in ISO duration: {s}"));
        }
        let unit = bytes[pos].to_ascii_uppercase();
        pos += 1;
        any_unit = true;
        if !in_time {
            if has_frac {
                return Err("Fractional date units are not allowed in ISO duration".to_owned());
            }
            let rank = match unit {
                b'Y' => 1,
                b'M' => 2,
                b'W' => 3,
                b'D' => 4,
                _ => return Err(format!("Invalid date unit `{}` in duration", unit as char)),
            };
            if rank <= last_rank {
                return Err(format!(
                    "Duplicate or out-of-order unit in ISO duration: {s}"
                ));
            }
            last_rank = rank;
            match unit {
                b'Y' => d.years = sign * whole,
                b'M' => d.months = sign * whole,
                b'W' => d.weeks = sign * whole,
                b'D' => d.days = sign * whole,
                _ => unreachable!(),
            }
        } else {
            any_time_unit = true;
            let rank = match unit {
                b'H' => 5,
                b'M' => 6,
                b'S' => 7,
                _ => return Err(format!("Invalid time unit `{}` in duration", unit as char)),
            };
            if rank <= last_rank {
                return Err(format!(
                    "Duplicate or out-of-order unit in ISO duration: {s}"
                ));
            }
            last_rank = rank;
            match unit {
                b'H' => {
                    d.hours = sign * whole;
                    if has_frac {
                        // `frac_ns` is in units of 10^-9 hours; * 3600 yields exact nanoseconds.
                        let mut rem = i128::from(frac_ns) * 3_600;
                        d.minutes = sign * (rem / NS_PER_MIN) as i64;
                        rem %= NS_PER_MIN;
                        d.seconds = sign * (rem / NS_PER_SEC) as i64;
                        rem %= NS_PER_SEC;
                        d.milliseconds = sign * (rem / NS_PER_MS) as i64;
                        rem %= NS_PER_MS;
                        d.microseconds = sign * (rem / NS_PER_US) as i64;
                        d.nanoseconds = sign * (rem % NS_PER_US) as i64;
                    }
                }
                b'M' => {
                    d.minutes = sign * whole;
                    if has_frac {
                        // `frac_ns` is in units of 10^-9 minutes; * 60 yields exact nanoseconds.
                        let mut rem = i128::from(frac_ns) * 60;
                        d.seconds = sign * (rem / NS_PER_SEC) as i64;
                        rem %= NS_PER_SEC;
                        d.milliseconds = sign * (rem / NS_PER_MS) as i64;
                        rem %= NS_PER_MS;
                        d.microseconds = sign * (rem / NS_PER_US) as i64;
                        d.nanoseconds = sign * (rem % NS_PER_US) as i64;
                    }
                }
                b'S' => {
                    d.seconds = sign * whole;
                    if has_frac {
                        d.milliseconds = sign * (frac_ns / 1_000_000);
                        d.microseconds = sign * ((frac_ns / 1_000) % 1_000);
                        d.nanoseconds = sign * (frac_ns % 1_000);
                    }
                }
                _ => unreachable!(),
            }
        }
    }
    if !any_unit || (in_time && !any_time_unit) {
        return Err(format!("Invalid ISO duration: {s}"));
    }
    d.validate()
}

// ---------------------------------------------------------------------------
// Object Allocation & Property Helpers
// ---------------------------------------------------------------------------

fn alloc_temporal(rt: &mut Runtime, proto: GcRef, payload: TemporalObject) -> JsValue {
    let mut obj = JsObject::new_ordinary(Some(proto));
    obj.kind = ObjectKind::Temporal(Box::new(payload));
    JsValue::from_object(rt.heap.alloc_object(obj))
}

fn check_epoch_ns(rt: &mut Runtime, ns: i128) -> JsResult<i128> {
    if ns.abs() > MAX_EPOCH_NS {
        rt.throw_range_error("Temporal epochNanoseconds out of range");
        return Err(JsThrow);
    }
    Ok(ns)
}

fn checked_round_step(rt: &mut Runtime, u_ns: i128, inc: i128) -> JsResult<i128> {
    if inc < 1 {
        rt.throw_range_error("roundingIncrement must be >= 1");
        return Err(JsThrow);
    }
    match u_ns.checked_mul(inc) {
        Some(step) if step > 0 => Ok(step),
        _ => {
            rt.throw_range_error("roundingIncrement overflow");
            Err(JsThrow)
        }
    }
}

fn to_finite_int(rt: &mut Runtime, v: JsValue, name: &str) -> JsResult<i64> {
    let n = rt.to_number(v)?;
    if !n.is_finite() || n.abs() > 1e18 {
        rt.throw_range_error(&format!("Temporal field `{name}` must be a finite integer"));
        return Err(JsThrow);
    }
    Ok(to_integer_or_infinity(n) as i64)
}

fn to_int_opt(rt: &mut Runtime, obj: JsValue, name: &str) -> JsResult<Option<i64>> {
    let sym = rt.interner.intern(name);
    let v = rt.get_property_sym(obj, sym)?;
    if v.is_undefined() {
        return Ok(None);
    }
    Ok(Some(to_finite_int(rt, v, name)?))
}

fn to_str_opt(rt: &mut Runtime, obj: JsValue, name: &str) -> JsResult<Option<String>> {
    if obj.is_undefined() {
        return Ok(None);
    }
    let sym = rt.interner.intern(name);
    let v = rt.get_property_sym(obj, sym)?;
    if v.is_undefined() {
        return Ok(None);
    }
    Ok(Some(rt.to_string_rust(v)?))
}

fn get_overflow_constrain(rt: &mut Runtime, opts: JsValue) -> JsResult<bool> {
    if opts.is_undefined() {
        return Ok(true);
    }
    if !opts.is_object() {
        rt.throw_type_error("Temporal options must be an object");
        return Err(JsThrow);
    }
    match to_str_opt(rt, opts, "overflow")?.as_deref() {
        None | Some("constrain") => Ok(true),
        Some("reject") => Ok(false),
        Some(other) => {
            rt.throw_range_error(&format!("Invalid Temporal overflow option: {other}"));
            Err(JsThrow)
        }
    }
}

fn get_round_opts(rt: &mut Runtime, arg: JsValue) -> JsResult<(String, i128, String)> {
    if arg.is_string() {
        let u = rt.to_string_rust(arg)?;
        return Ok((u, 1, "halfExpand".to_owned()));
    }
    if !arg.is_object() {
        rt.throw_type_error("round() requires a unit string or options object");
        return Err(JsThrow);
    }
    let Some(unit) = to_str_opt(rt, arg, "smallestUnit")? else {
        rt.throw_range_error("round() requires smallestUnit");
        return Err(JsThrow);
    };
    let inc = to_int_opt(rt, arg, "roundingIncrement")?.unwrap_or(1);
    if inc < 1 {
        rt.throw_range_error("roundingIncrement must be >= 1");
        return Err(JsThrow);
    }
    let mode = to_str_opt(rt, arg, "roundingMode")?.unwrap_or_else(|| "halfExpand".to_owned());
    Ok((unit, i128::from(inc), mode))
}

fn to_instant(rt: &mut Runtime, v: JsValue) -> JsResult<i128> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Temporal(b) = &rt.heap.get_object(r).kind
    {
        match b.as_ref() {
            TemporalObject::Instant(ns) => return Ok(*ns),
            TemporalObject::ZonedDateTime { epoch_ns, .. } => return Ok(*epoch_ns),
            _ => {}
        }
    }
    let s = rt.to_string_rust(v)?;
    let parsed = match parse_iso_string(&s) {
        Ok(p) => p,
        Err(msg) => {
            rt.throw_range_error(&msg);
            return Err(JsThrow);
        }
    };
    let (Some(d), Some(t), Some(off)) = (parsed.date, parsed.time, parsed.offset_ns) else {
        rt.throw_range_error(&format!(
            "Temporal.Instant string requires date, time, and offset: {s}"
        ));
        return Err(JsThrow);
    };
    let ns = datetime_to_epoch_ns(d, t) - i128::from(off);
    if ns.abs() > MAX_EPOCH_NS {
        rt.throw_range_error("Temporal.Instant out of range");
        return Err(JsThrow);
    }
    Ok(ns)
}

fn to_duration(rt: &mut Runtime, v: JsValue) -> JsResult<DurationData> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Temporal(b) = &rt.heap.get_object(r).kind
        && let TemporalObject::Duration(d) = b.as_ref()
    {
        return Ok(*d);
    }
    if v.is_string() {
        let s = rt.to_string_rust(v)?;
        return match parse_iso_duration(&s) {
            Ok(d) => Ok(d),
            Err(msg) => {
                rt.throw_range_error(&msg);
                Err(JsThrow)
            }
        };
    }
    if !v.is_object() {
        rt.throw_type_error("Temporal.Duration.from expects a Duration, string, or property bag");
        return Err(JsThrow);
    }
    let mut any = false;
    let mut get = |name: &str| -> JsResult<i64> {
        if let Some(n) = to_int_opt(rt, v, name)? {
            any = true;
            Ok(n)
        } else {
            Ok(0)
        }
    };
    let d = DurationData {
        years: get("years")?,
        months: get("months")?,
        weeks: get("weeks")?,
        days: get("days")?,
        hours: get("hours")?,
        minutes: get("minutes")?,
        seconds: get("seconds")?,
        milliseconds: get("milliseconds")?,
        microseconds: get("microseconds")?,
        nanoseconds: get("nanoseconds")?,
    };
    if !any {
        rt.throw_type_error("Temporal.Duration bag must have at least one duration field");
        return Err(JsThrow);
    }
    match d.validate() {
        Ok(valid) => Ok(valid),
        Err(msg) => {
            rt.throw_range_error(&msg);
            Err(JsThrow)
        }
    }
}

fn to_plain_date(rt: &mut Runtime, v: JsValue, opts: JsValue) -> JsResult<PlainDateData> {
    let constrain = get_overflow_constrain(rt, opts)?;
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Temporal(b) = &rt.heap.get_object(r).kind
    {
        match b.as_ref() {
            TemporalObject::PlainDate(d) => return Ok(*d),
            TemporalObject::PlainDateTime(d, _) => return Ok(*d),
            TemporalObject::ZonedDateTime {
                epoch_ns,
                offset_ns,
                ..
            } => return Ok(epoch_ns_to_datetime(*epoch_ns + i128::from(*offset_ns)).0),
            _ => {}
        }
    }
    if v.is_string() {
        let s = rt.to_string_rust(v)?;
        let parsed = match parse_iso_string(&s) {
            Ok(p) => p,
            Err(msg) => {
                rt.throw_range_error(&msg);
                return Err(JsThrow);
            }
        };
        if parsed.has_z {
            rt.throw_range_error("Temporal.PlainDate cannot be parsed from a UTC `Z` string");
            return Err(JsThrow);
        }
        if let Some(cal) = &parsed.calendar_annotation
            && let Err(msg) = check_calendar(cal)
        {
            rt.throw_range_error(&msg);
            return Err(JsThrow);
        }
        if let Some(d) = parsed.date {
            return Ok(d);
        }
        rt.throw_range_error(&format!("Invalid PlainDate string: {s}"));
        return Err(JsThrow);
    }
    if !v.is_object() {
        rt.throw_type_error("PlainDate.from expects a date object, string, or property bag");
        return Err(JsThrow);
    }
    if let Some(cal) = to_str_opt(rt, v, "calendar")?
        && let Err(msg) = check_calendar(&cal)
    {
        rt.throw_range_error(&msg);
        return Err(JsThrow);
    }
    let Some(year) = to_int_opt(rt, v, "year")? else {
        rt.throw_type_error("PlainDate bag requires `year`");
        return Err(JsThrow);
    };
    let month = if let Some(m) = to_int_opt(rt, v, "month")? {
        m
    } else if let Some(mc) = to_str_opt(rt, v, "monthCode")? {
        parse_month_code(rt, &mc)?
    } else {
        rt.throw_type_error("PlainDate bag requires `month` or `monthCode`");
        return Err(JsThrow);
    };
    let Some(day) = to_int_opt(rt, v, "day")? else {
        rt.throw_type_error("PlainDate bag requires `day`");
        return Err(JsThrow);
    };
    match validate_date(year, month, day, constrain) {
        Ok(d) => Ok(d),
        Err(msg) => {
            rt.throw_range_error(&msg);
            Err(JsThrow)
        }
    }
}

fn parse_month_code(rt: &mut Runtime, mc: &str) -> JsResult<i64> {
    if let Some(rest) = mc.strip_prefix('M')
        && rest.len() == 2
        && let Ok(m) = rest.parse::<i64>()
        && (1..=12).contains(&m)
    {
        return Ok(m);
    }
    rt.throw_range_error(&format!("Invalid ISO monthCode: {mc}"));
    Err(JsThrow)
}

fn to_plain_time(rt: &mut Runtime, v: JsValue, opts: JsValue) -> JsResult<PlainTimeData> {
    let constrain = get_overflow_constrain(rt, opts)?;
    if v.is_undefined() {
        return Ok(PlainTimeData::default());
    }
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Temporal(b) = &rt.heap.get_object(r).kind
    {
        match b.as_ref() {
            TemporalObject::PlainTime(t) => return Ok(*t),
            TemporalObject::PlainDateTime(_, t) => return Ok(*t),
            TemporalObject::ZonedDateTime {
                epoch_ns,
                offset_ns,
                ..
            } => return Ok(epoch_ns_to_datetime(*epoch_ns + i128::from(*offset_ns)).1),
            _ => {}
        }
    }
    if v.is_string() {
        let s = rt.to_string_rust(v)?;
        let parsed = match parse_iso_string(&s) {
            Ok(p) => p,
            Err(msg) => {
                rt.throw_range_error(&msg);
                return Err(JsThrow);
            }
        };
        if parsed.has_z {
            rt.throw_range_error("Temporal.PlainTime cannot be parsed from a UTC `Z` string");
            return Err(JsThrow);
        }
        if let Some(cal) = &parsed.calendar_annotation
            && parsed.calendar_critical
            && let Err(msg) = check_calendar(cal)
        {
            rt.throw_range_error(&msg);
            return Err(JsThrow);
        }
        if let Some(t) = parsed.time {
            return Ok(t);
        }
        rt.throw_range_error(&format!("Invalid PlainTime string: {s}"));
        return Err(JsThrow);
    }
    if !v.is_object() {
        rt.throw_type_error("PlainTime.from expects a time object, string, or property bag");
        return Err(JsThrow);
    }
    let h = to_int_opt(rt, v, "hour")?.unwrap_or(0);
    let m = to_int_opt(rt, v, "minute")?.unwrap_or(0);
    let s = to_int_opt(rt, v, "second")?.unwrap_or(0);
    let ms = to_int_opt(rt, v, "millisecond")?.unwrap_or(0);
    let us = to_int_opt(rt, v, "microsecond")?.unwrap_or(0);
    let ns = to_int_opt(rt, v, "nanosecond")?.unwrap_or(0);
    match validate_time(h, m, s, ms, us, ns, constrain) {
        Ok(t) => Ok(t),
        Err(msg) => {
            rt.throw_range_error(&msg);
            Err(JsThrow)
        }
    }
}

fn to_plain_date_time(
    rt: &mut Runtime,
    v: JsValue,
    opts: JsValue,
) -> JsResult<(PlainDateData, PlainTimeData)> {
    let constrain = get_overflow_constrain(rt, opts)?;
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Temporal(b) = &rt.heap.get_object(r).kind
    {
        match b.as_ref() {
            TemporalObject::PlainDateTime(d, t) => return Ok((*d, *t)),
            TemporalObject::PlainDate(d) => return Ok((*d, PlainTimeData::default())),
            TemporalObject::ZonedDateTime {
                epoch_ns,
                offset_ns,
                ..
            } => return Ok(epoch_ns_to_datetime(*epoch_ns + i128::from(*offset_ns))),
            _ => {}
        }
    }
    if v.is_string() {
        let s = rt.to_string_rust(v)?;
        let parsed = match parse_iso_string(&s) {
            Ok(p) => p,
            Err(msg) => {
                rt.throw_range_error(&msg);
                return Err(JsThrow);
            }
        };
        if parsed.has_z {
            rt.throw_range_error("Temporal.PlainDateTime cannot be parsed from a UTC `Z` string");
            return Err(JsThrow);
        }
        if let Some(cal) = &parsed.calendar_annotation
            && let Err(msg) = check_calendar(cal)
        {
            rt.throw_range_error(&msg);
            return Err(JsThrow);
        }
        if let Some(d) = parsed.date {
            return Ok((d, parsed.time.unwrap_or_default()));
        }
        rt.throw_range_error(&format!("Invalid PlainDateTime string: {s}"));
        return Err(JsThrow);
    }
    let d = to_plain_date(rt, v, opts)?;
    let h = to_int_opt(rt, v, "hour")?.unwrap_or(0);
    let m = to_int_opt(rt, v, "minute")?.unwrap_or(0);
    let s = to_int_opt(rt, v, "second")?.unwrap_or(0);
    let ms = to_int_opt(rt, v, "millisecond")?.unwrap_or(0);
    let us = to_int_opt(rt, v, "microsecond")?.unwrap_or(0);
    let ns = to_int_opt(rt, v, "nanosecond")?.unwrap_or(0);
    let t = match validate_time(h, m, s, ms, us, ns, constrain) {
        Ok(t) => t,
        Err(msg) => {
            rt.throw_range_error(&msg);
            return Err(JsThrow);
        }
    };
    Ok((d, t))
}

fn to_zoned_date_time(
    rt: &mut Runtime,
    v: JsValue,
    opts: JsValue,
) -> JsResult<(i128, String, i64)> {
    let constrain = get_overflow_constrain(rt, opts)?;
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Temporal(b) = &rt.heap.get_object(r).kind
        && let TemporalObject::ZonedDateTime {
            epoch_ns,
            tz_id,
            offset_ns,
        } = b.as_ref()
    {
        return Ok((*epoch_ns, tz_id.clone(), *offset_ns));
    }
    if v.is_string() {
        let s = rt.to_string_rust(v)?;
        let parsed = match parse_iso_string(&s) {
            Ok(p) => p,
            Err(msg) => {
                rt.throw_range_error(&msg);
                return Err(JsThrow);
            }
        };
        if let Some(cal) = &parsed.calendar_annotation
            && let Err(msg) = check_calendar(cal)
        {
            rt.throw_range_error(&msg);
            return Err(JsThrow);
        }
        let Some(tz_str) = parsed.tz_annotation else {
            rt.throw_range_error("ZonedDateTime string requires bracketed [timeZone]");
            return Err(JsThrow);
        };
        let (tz_id, tz_off) = match parse_temporal_tz(&tz_str) {
            Ok(p) => p,
            Err(msg) => {
                rt.throw_range_error(&msg);
                return Err(JsThrow);
            }
        };
        let Some(d) = parsed.date else {
            rt.throw_range_error(&format!("Invalid ZonedDateTime string: {s}"));
            return Err(JsThrow);
        };
        let t = parsed.time.unwrap_or_default();
        if let Some(off) = parsed.offset_ns
            && !parsed.has_z
            && off != tz_off
        {
            rt.throw_range_error("ZonedDateTime explicit offset does not match time zone");
            return Err(JsThrow);
        }
        let eff_off = parsed.offset_ns.unwrap_or(tz_off);
        let epoch_ns = check_epoch_ns(rt, datetime_to_epoch_ns(d, t) - i128::from(eff_off))?;
        return Ok((epoch_ns, tz_id, tz_off));
    }
    if !v.is_object() {
        rt.throw_type_error("ZonedDateTime.from expects a ZonedDateTime, string, or property bag");
        return Err(JsThrow);
    }
    let Some(tz_raw) = to_str_opt(rt, v, "timeZone")? else {
        rt.throw_type_error("ZonedDateTime property bag requires `timeZone`");
        return Err(JsThrow);
    };
    let (tz_id, offset_ns) = match parse_temporal_tz(&tz_raw) {
        Ok(p) => p,
        Err(msg) => {
            rt.throw_range_error(&msg);
            return Err(JsThrow);
        }
    };
    let (d, t) = to_plain_date_time(rt, v, if constrain { JsValue::UNDEFINED } else { opts })?;
    let epoch_ns = check_epoch_ns(rt, datetime_to_epoch_ns(d, t) - i128::from(offset_ns))?;
    Ok((epoch_ns, tz_id, offset_ns))
}

fn date_getter_val(rt: &mut Runtime, d: PlainDateData, idx: u8) -> JsValue {
    match idx {
        0 => rt.alloc_string("iso8601"),
        1 => JsValue::from_i32(d.year),
        2 => JsValue::from_i32(i32::from(d.month)),
        3 => rt.alloc_string(format!("M{:02}", d.month)),
        4 => JsValue::from_i32(i32::from(d.day)),
        5 => JsValue::from_i32(i32::from(day_of_week(d))),
        6 => JsValue::from_i32(i32::from(day_of_year(d))),
        7 => JsValue::from_i32(i32::from(iso_week_of_year(d).0)),
        8 => JsValue::from_i32(iso_week_of_year(d).1),
        9 => JsValue::from_i32(7),
        10 => JsValue::from_i32(i32::from(days_in_month(d.year, d.month))),
        11 => JsValue::from_i32(i32::from(days_in_year(d.year))),
        12 => JsValue::from_i32(12),
        13 => JsValue::from_bool(is_leap_year(d.year)),
        _ => JsValue::UNDEFINED,
    }
}

fn time_getter_val(t: PlainTimeData, idx: u8) -> JsValue {
    match idx {
        0 => JsValue::from_i32(i32::from(t.hour)),
        1 => JsValue::from_i32(i32::from(t.minute)),
        2 => JsValue::from_i32(i32::from(t.second)),
        3 => JsValue::from_i32(i32::from(t.ms)),
        4 => JsValue::from_i32(i32::from(t.us)),
        5 => JsValue::from_i32(i32::from(t.ns)),
        _ => JsValue::UNDEFINED,
    }
}

fn bigint_from_i128(rt: &mut Runtime, v: i128) -> JsValue {
    rt.alloc_bigint(JsBigInt::from_i128(v))
}

fn i128_from_bigint_val(rt: &mut Runtime, v: JsValue) -> JsResult<i128> {
    let bi = rt.to_bigint(v)?;
    let s = bi.to_radix_string(10);
    match s.parse::<i128>() {
        Ok(n) => Ok(n),
        Err(_) => {
            rt.throw_range_error("Epoch nanoseconds out of range");
            Err(JsThrow)
        }
    }
}

// ---------------------------------------------------------------------------
// Native Dispatch
// ---------------------------------------------------------------------------

pub fn call_temporal_native(
    rt: &mut Runtime,
    func: TemporalFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    match func {
        TemporalFn::ValueOfForbidden
        | TemporalFn::DateToTemporalInstant
        | TemporalFn::NowTimeZoneId
        | TemporalFn::NowInstant
        | TemporalFn::NowZonedDateTimeISO
        | TemporalFn::NowPlainDateTimeISO
        | TemporalFn::NowPlainDateISO
        | TemporalFn::NowPlainTimeISO
        | TemporalFn::InstantCtor
        | TemporalFn::InstantFrom
        | TemporalFn::InstantFromEpochMs
        | TemporalFn::InstantFromEpochNs
        | TemporalFn::InstantCompare
        | TemporalFn::InstantEpochMs
        | TemporalFn::InstantEpochNs
        | TemporalFn::InstantAdd
        | TemporalFn::InstantSubtract
        | TemporalFn::InstantUntil
        | TemporalFn::InstantSince
        | TemporalFn::InstantRound
        | TemporalFn::InstantEquals
        | TemporalFn::InstantToString
        | TemporalFn::InstantToZonedDateTimeISO => {
            call_temporal_now_and_instant(rt, func, this_arg, args, is_construct)
        }
        TemporalFn::DurationCtor
        | TemporalFn::DurationFrom
        | TemporalFn::DurationCompare
        | TemporalFn::DurationGetField(_)
        | TemporalFn::DurationSign
        | TemporalFn::DurationBlank
        | TemporalFn::DurationNegated
        | TemporalFn::DurationAbs
        | TemporalFn::DurationWith
        | TemporalFn::DurationAdd
        | TemporalFn::DurationSubtract
        | TemporalFn::DurationRound
        | TemporalFn::DurationTotal
        | TemporalFn::DurationToString => {
            call_temporal_duration(rt, func, this_arg, args, is_construct)
        }
        TemporalFn::PlainDateCtor
        | TemporalFn::PlainDateFrom
        | TemporalFn::PlainDateCompare
        | TemporalFn::PlainDateGet(_)
        | TemporalFn::PlainDateWith
        | TemporalFn::PlainDateAdd
        | TemporalFn::PlainDateSubtract
        | TemporalFn::PlainDateUntil
        | TemporalFn::PlainDateSince
        | TemporalFn::PlainDateEquals
        | TemporalFn::PlainDateToPlainDateTime
        | TemporalFn::PlainDateToPlainYearMonth
        | TemporalFn::PlainDateToPlainMonthDay
        | TemporalFn::PlainDateToZonedDateTime
        | TemporalFn::PlainDateToString => {
            call_temporal_plain_date(rt, func, this_arg, args, is_construct)
        }
        TemporalFn::PlainTimeCtor
        | TemporalFn::PlainTimeFrom
        | TemporalFn::PlainTimeCompare
        | TemporalFn::PlainTimeGet(_)
        | TemporalFn::PlainTimeWith
        | TemporalFn::PlainTimeAdd
        | TemporalFn::PlainTimeSubtract
        | TemporalFn::PlainTimeUntil
        | TemporalFn::PlainTimeSince
        | TemporalFn::PlainTimeRound
        | TemporalFn::PlainTimeEquals
        | TemporalFn::PlainTimeToString => {
            call_temporal_plain_time(rt, func, this_arg, args, is_construct)
        }
        TemporalFn::PlainDateTimeCtor
        | TemporalFn::PlainDateTimeFrom
        | TemporalFn::PlainDateTimeCompare
        | TemporalFn::PlainDateTimeGet(_)
        | TemporalFn::PlainDateTimeWith
        | TemporalFn::PlainDateTimeWithPlainTime
        | TemporalFn::PlainDateTimeAdd
        | TemporalFn::PlainDateTimeSubtract
        | TemporalFn::PlainDateTimeUntil
        | TemporalFn::PlainDateTimeSince
        | TemporalFn::PlainDateTimeRound
        | TemporalFn::PlainDateTimeEquals
        | TemporalFn::PlainDateTimeToPlainDate
        | TemporalFn::PlainDateTimeToPlainTime
        | TemporalFn::PlainDateTimeToZonedDateTime
        | TemporalFn::PlainDateTimeToString => {
            call_temporal_plain_date_time(rt, func, this_arg, args, is_construct)
        }
        TemporalFn::PlainYearMonthCtor
        | TemporalFn::PlainYearMonthFrom
        | TemporalFn::PlainYearMonthCompare
        | TemporalFn::PlainYearMonthGet(_)
        | TemporalFn::PlainYearMonthWith
        | TemporalFn::PlainYearMonthAdd
        | TemporalFn::PlainYearMonthSubtract
        | TemporalFn::PlainYearMonthUntil
        | TemporalFn::PlainYearMonthSince
        | TemporalFn::PlainYearMonthEquals
        | TemporalFn::PlainYearMonthToPlainDate
        | TemporalFn::PlainYearMonthToString
        | TemporalFn::PlainMonthDayCtor
        | TemporalFn::PlainMonthDayFrom
        | TemporalFn::PlainMonthDayGet(_)
        | TemporalFn::PlainMonthDayWith
        | TemporalFn::PlainMonthDayEquals
        | TemporalFn::PlainMonthDayToPlainDate
        | TemporalFn::PlainMonthDayToString => {
            call_temporal_year_month_day(rt, func, this_arg, args, is_construct)
        }
        TemporalFn::ZonedDateTimeCtor
        | TemporalFn::ZonedDateTimeFrom
        | TemporalFn::ZonedDateTimeCompare
        | TemporalFn::ZonedDateTimeGet(_)
        | TemporalFn::ZonedDateTimeWith
        | TemporalFn::ZonedDateTimeWithPlainTime
        | TemporalFn::ZonedDateTimeWithTimeZone
        | TemporalFn::ZonedDateTimeAdd
        | TemporalFn::ZonedDateTimeSubtract
        | TemporalFn::ZonedDateTimeUntil
        | TemporalFn::ZonedDateTimeSince
        | TemporalFn::ZonedDateTimeRound
        | TemporalFn::ZonedDateTimeStartOfDay
        | TemporalFn::ZonedDateTimeEquals
        | TemporalFn::ZonedDateTimeToInstant
        | TemporalFn::ZonedDateTimeToPlainDate
        | TemporalFn::ZonedDateTimeToPlainTime
        | TemporalFn::ZonedDateTimeToPlainDateTime
        | TemporalFn::ZonedDateTimeToString => {
            call_temporal_zoned_date_time(rt, func, this_arg, args, is_construct)
        }
    }
}

fn call_temporal_now_and_instant(
    rt: &mut Runtime,
    func: TemporalFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        TemporalFn::ValueOfForbidden => {
            rt.throw_type_error(
                "Temporal objects cannot be converted to primitive numbers via valueOf()",
            );
            Err(JsThrow)
        }
        TemporalFn::DateToTemporalInstant => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("Date.prototype.toTemporalInstant requires a Date receiver");
                return Err(JsThrow);
            };
            let ObjectKind::Date(ms) = rt.heap.get_object(r).kind else {
                rt.throw_type_error("Date.prototype.toTemporalInstant requires a Date receiver");
                return Err(JsThrow);
            };
            if !ms.is_finite() || ms.abs() > 8.64e15 {
                rt.throw_range_error("Invalid Date cannot be converted to Temporal.Instant");
                return Err(JsThrow);
            }
            let ns = check_epoch_ns(rt, (ms.trunc() as i128) * NS_PER_MS)?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_instant_proto,
                TemporalObject::Instant(ns),
            ))
        }

        // ---- Temporal.Now ----
        TemporalFn::NowTimeZoneId => Ok(rt.alloc_string("UTC")),
        TemporalFn::NowInstant => {
            let ns = i128::from(host_clock_now_ms()) * NS_PER_MS;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_instant_proto,
                TemporalObject::Instant(ns),
            ))
        }
        TemporalFn::NowZonedDateTimeISO => {
            let (tz_id, offset_ns) = if arg(0).is_undefined() {
                ("UTC".to_owned(), 0)
            } else {
                let s = rt.to_string_rust(arg(0))?;
                match parse_temporal_tz(&s) {
                    Ok(p) => p,
                    Err(msg) => {
                        rt.throw_range_error(&msg);
                        return Err(JsThrow);
                    }
                }
            };
            let epoch_ns = i128::from(host_clock_now_ms()) * NS_PER_MS;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_zoned_date_time_proto,
                TemporalObject::ZonedDateTime {
                    epoch_ns,
                    tz_id,
                    offset_ns,
                },
            ))
        }
        TemporalFn::NowPlainDateTimeISO => {
            let off = if arg(0).is_undefined() {
                0i64
            } else {
                let s = rt.to_string_rust(arg(0))?;
                match parse_temporal_tz(&s) {
                    Ok((_, o)) => o,
                    Err(msg) => {
                        rt.throw_range_error(&msg);
                        return Err(JsThrow);
                    }
                }
            };
            let (d, t) =
                epoch_ns_to_datetime(i128::from(host_clock_now_ms()) * NS_PER_MS + i128::from(off));
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_time_proto,
                TemporalObject::PlainDateTime(d, t),
            ))
        }
        TemporalFn::NowPlainDateISO => {
            let off = if arg(0).is_undefined() {
                0i64
            } else {
                let s = rt.to_string_rust(arg(0))?;
                match parse_temporal_tz(&s) {
                    Ok((_, o)) => o,
                    Err(msg) => {
                        rt.throw_range_error(&msg);
                        return Err(JsThrow);
                    }
                }
            };
            let (d, _) =
                epoch_ns_to_datetime(i128::from(host_clock_now_ms()) * NS_PER_MS + i128::from(off));
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_proto,
                TemporalObject::PlainDate(d),
            ))
        }
        TemporalFn::NowPlainTimeISO => {
            let off = if arg(0).is_undefined() {
                0i64
            } else {
                let s = rt.to_string_rust(arg(0))?;
                match parse_temporal_tz(&s) {
                    Ok((_, o)) => o,
                    Err(msg) => {
                        rt.throw_range_error(&msg);
                        return Err(JsThrow);
                    }
                }
            };
            let (_, t) =
                epoch_ns_to_datetime(i128::from(host_clock_now_ms()) * NS_PER_MS + i128::from(off));
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_time_proto,
                TemporalObject::PlainTime(t),
            ))
        }

        // ---- Temporal.Instant ----
        TemporalFn::InstantCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Temporal.Instant requires 'new'");
                return Err(JsThrow);
            }
            let ns = i128_from_bigint_val(rt, arg(0))?;
            if ns.abs() > MAX_EPOCH_NS {
                rt.throw_range_error("Temporal.Instant epochNanoseconds out of range");
                return Err(JsThrow);
            }
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_instant_proto,
                TemporalObject::Instant(ns),
            ))
        }
        TemporalFn::InstantFrom => {
            let ns = to_instant(rt, arg(0))?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_instant_proto,
                TemporalObject::Instant(ns),
            ))
        }
        TemporalFn::InstantFromEpochMs => {
            let ms = rt.to_number(arg(0))?;
            if !ms.is_finite() || ms.fract() != 0.0 || ms.abs() > 8.64e15 {
                rt.throw_range_error("epochMilliseconds must be a finite in-range integer");
                return Err(JsThrow);
            }
            let ns = check_epoch_ns(rt, (ms as i128) * NS_PER_MS)?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_instant_proto,
                TemporalObject::Instant(ns),
            ))
        }
        TemporalFn::InstantFromEpochNs => {
            let ns = i128_from_bigint_val(rt, arg(0))?;
            if ns.abs() > MAX_EPOCH_NS {
                rt.throw_range_error("Temporal.Instant out of range");
                return Err(JsThrow);
            }
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_instant_proto,
                TemporalObject::Instant(ns),
            ))
        }
        TemporalFn::InstantCompare => {
            let a = to_instant(rt, arg(0))?;
            let b = to_instant(rt, arg(1))?;
            Ok(JsValue::from_i32(match a.cmp(&b) {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }))
        }
        TemporalFn::InstantEpochMs => {
            let ns = require_instant(rt, this_arg)?;
            Ok(JsValue::from_number(ns.div_euclid(NS_PER_MS) as f64))
        }
        TemporalFn::InstantEpochNs => {
            let ns = require_instant(rt, this_arg)?;
            Ok(bigint_from_i128(rt, ns))
        }
        TemporalFn::InstantAdd | TemporalFn::InstantSubtract => {
            let ns = require_instant(rt, this_arg)?;
            let dur = to_duration(rt, arg(0))?;
            if dur.years != 0 || dur.months != 0 || dur.weeks != 0 || dur.days != 0 {
                rt.throw_range_error(
                    "Temporal.Instant add/subtract does not allow years, months, weeks, or days",
                );
                return Err(JsThrow);
            }
            let delta = dur.total_time_ns();
            let res = if func == TemporalFn::InstantAdd {
                ns + delta
            } else {
                ns - delta
            };
            if res.abs() > MAX_EPOCH_NS {
                rt.throw_range_error("Temporal.Instant result out of range");
                return Err(JsThrow);
            }
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_instant_proto,
                TemporalObject::Instant(res),
            ))
        }
        TemporalFn::InstantUntil | TemporalFn::InstantSince => {
            let a = require_instant(rt, this_arg)?;
            let b = to_instant(rt, arg(0))?;
            let largest_raw =
                to_str_opt(rt, arg(1), "largestUnit")?.unwrap_or_else(|| "second".to_owned());
            let largest = if largest_raw == "auto" {
                "second"
            } else {
                largest_raw.as_str()
            };
            if matches!(largest, "day" | "days") {
                rt.throw_range_error("Temporal.Instant until/since does not allow `day` unit");
                return Err(JsThrow);
            }
            let diff = if func == TemporalFn::InstantUntil {
                b - a
            } else {
                a - b
            };
            let dur = match duration_from_ns(diff, largest) {
                Ok(d) => d,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_duration_proto,
                TemporalObject::Duration(dur),
            ))
        }
        TemporalFn::InstantRound => {
            let ns = require_instant(rt, this_arg)?;
            let (unit, inc, mode) = get_round_opts(rt, arg(0))?;
            let Some(u_ns) = unit_ns(&unit) else {
                rt.throw_range_error(&format!("Invalid round unit for Instant: {unit}"));
                return Err(JsThrow);
            };
            let step = checked_round_step(rt, u_ns, inc)?;
            let rounded = check_epoch_ns(rt, round_i128(ns, step, &mode))?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_instant_proto,
                TemporalObject::Instant(rounded),
            ))
        }
        TemporalFn::InstantEquals => {
            let a = require_instant(rt, this_arg)?;
            let b = to_instant(rt, arg(0))?;
            Ok(JsValue::from_bool(a == b))
        }
        TemporalFn::InstantToString => {
            let ns = require_instant(rt, this_arg)?;
            let (off, use_z) = if let Some(tz_s) = to_str_opt(rt, arg(0), "timeZone")? {
                match parse_temporal_tz(&tz_s) {
                    Ok((_, o)) => (o, false),
                    Err(msg) => {
                        rt.throw_range_error(&msg);
                        return Err(JsThrow);
                    }
                }
            } else {
                (0, true)
            };
            Ok(rt.alloc_string(format_instant(ns, off, use_z)))
        }
        TemporalFn::InstantToZonedDateTimeISO => {
            let epoch_ns = require_instant(rt, this_arg)?;
            let tz_s = rt.to_string_rust(arg(0))?;
            let (tz_id, offset_ns) = match parse_temporal_tz(&tz_s) {
                Ok(p) => p,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_zoned_date_time_proto,
                TemporalObject::ZonedDateTime {
                    epoch_ns,
                    tz_id,
                    offset_ns,
                },
            ))
        }

        _ => unreachable!("unexpected TemporalFn in call_temporal_now_and_instant"),
    }
}

fn call_temporal_duration(
    rt: &mut Runtime,
    func: TemporalFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        TemporalFn::DurationCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Temporal.Duration requires 'new'");
                return Err(JsThrow);
            }
            let mut vals = [0i64; 10];
            for (i, slot) in vals.iter_mut().enumerate() {
                let v = arg(i);
                if !v.is_undefined() {
                    let n = rt.to_number(v)?;
                    if !n.is_finite() || n.fract() != 0.0 || n.abs() > 1e18 {
                        rt.throw_range_error("Temporal.Duration arguments must be finite integers");
                        return Err(JsThrow);
                    }
                    *slot = n as i64;
                }
            }
            let d = DurationData {
                years: vals[0],
                months: vals[1],
                weeks: vals[2],
                days: vals[3],
                hours: vals[4],
                minutes: vals[5],
                seconds: vals[6],
                milliseconds: vals[7],
                microseconds: vals[8],
                nanoseconds: vals[9],
            };
            let valid = match d.validate() {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_duration_proto,
                TemporalObject::Duration(valid),
            ))
        }
        TemporalFn::DurationFrom => {
            let d = to_duration(rt, arg(0))?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_duration_proto,
                TemporalObject::Duration(d),
            ))
        }
        TemporalFn::DurationCompare => {
            let a = to_duration(rt, arg(0))?;
            let b = to_duration(rt, arg(1))?;
            if a.has_calendar_units() || b.has_calendar_units() {
                rt.throw_range_error(
                    "Temporal.Duration.compare requires relativeTo for years, months, or weeks",
                );
                return Err(JsThrow);
            }
            let na = a.total_time_ns();
            let nb = b.total_time_ns();
            Ok(JsValue::from_i32(match na.cmp(&nb) {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }))
        }
        TemporalFn::DurationGetField(idx) => {
            let d = require_duration(rt, this_arg)?;
            Ok(JsValue::from_number(d.fields()[usize::from(idx)] as f64))
        }
        TemporalFn::DurationSign => {
            let d = require_duration(rt, this_arg)?;
            Ok(JsValue::from_i32(d.sign()))
        }
        TemporalFn::DurationBlank => {
            let d = require_duration(rt, this_arg)?;
            Ok(JsValue::from_bool(d.sign() == 0))
        }
        TemporalFn::DurationNegated => {
            let d = require_duration(rt, this_arg)?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_duration_proto,
                TemporalObject::Duration(d.negated()),
            ))
        }
        TemporalFn::DurationAbs => {
            let d = require_duration(rt, this_arg)?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_duration_proto,
                TemporalObject::Duration(d.abs()),
            ))
        }
        TemporalFn::DurationWith => {
            let mut d = require_duration(rt, this_arg)?;
            let bag = arg(0);
            if !bag.is_object() {
                rt.throw_type_error("Duration.prototype.with requires an object");
                return Err(JsThrow);
            }
            if let Some(v) = to_int_opt(rt, bag, "years")? {
                d.years = v;
            }
            if let Some(v) = to_int_opt(rt, bag, "months")? {
                d.months = v;
            }
            if let Some(v) = to_int_opt(rt, bag, "weeks")? {
                d.weeks = v;
            }
            if let Some(v) = to_int_opt(rt, bag, "days")? {
                d.days = v;
            }
            if let Some(v) = to_int_opt(rt, bag, "hours")? {
                d.hours = v;
            }
            if let Some(v) = to_int_opt(rt, bag, "minutes")? {
                d.minutes = v;
            }
            if let Some(v) = to_int_opt(rt, bag, "seconds")? {
                d.seconds = v;
            }
            if let Some(v) = to_int_opt(rt, bag, "milliseconds")? {
                d.milliseconds = v;
            }
            if let Some(v) = to_int_opt(rt, bag, "microseconds")? {
                d.microseconds = v;
            }
            if let Some(v) = to_int_opt(rt, bag, "nanoseconds")? {
                d.nanoseconds = v;
            }
            let valid = match d.validate() {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_duration_proto,
                TemporalObject::Duration(valid),
            ))
        }
        TemporalFn::DurationAdd | TemporalFn::DurationSubtract => {
            let a = require_duration(rt, this_arg)?;
            let b = to_duration(rt, arg(0))?;
            if a.years != 0
                || a.months != 0
                || a.weeks != 0
                || b.years != 0
                || b.months != 0
                || b.weeks != 0
            {
                rt.throw_range_error(
                    "Duration add/subtract requires relativeTo for calendar units",
                );
                return Err(JsThrow);
            }
            let total = if func == TemporalFn::DurationAdd {
                a.total_time_ns() + b.total_time_ns()
            } else {
                a.total_time_ns() - b.total_time_ns()
            };
            let largest = if a.days != 0 || b.days != 0 {
                "day"
            } else if a.hours != 0 || b.hours != 0 {
                "hour"
            } else if a.minutes != 0 || b.minutes != 0 {
                "minute"
            } else {
                "second"
            };
            let dur = match duration_from_ns(total, largest) {
                Ok(d) => d,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_duration_proto,
                TemporalObject::Duration(dur),
            ))
        }
        TemporalFn::DurationRound => {
            let d = require_duration(rt, this_arg)?;
            if d.has_calendar_units() {
                rt.throw_range_error(
                    "Temporal.Duration.prototype.round requires relativeTo for years, months, or weeks",
                );
                return Err(JsThrow);
            }
            let opts = arg(0);
            let (smallest, largest_opt, inc, mode) = if opts.is_string() {
                let s = rt.to_string_rust(opts)?;
                (s, None, 1i128, "halfExpand".to_owned())
            } else if opts.is_object() {
                let sm = to_str_opt(rt, opts, "smallestUnit")?
                    .unwrap_or_else(|| "nanosecond".to_owned());
                let lg = to_str_opt(rt, opts, "largestUnit")?;
                let inc = i128::from(to_int_opt(rt, opts, "roundingIncrement")?.unwrap_or(1));
                let mode = to_str_opt(rt, opts, "roundingMode")?
                    .unwrap_or_else(|| "halfExpand".to_owned());
                (sm, lg, inc, mode)
            } else {
                rt.throw_type_error("Duration.prototype.round requires options");
                return Err(JsThrow);
            };
            let Some(u_ns) = unit_ns(&smallest) else {
                rt.throw_range_error(&format!("Invalid round unit: {smallest}"));
                return Err(JsThrow);
            };
            let sm_rank = time_unit_rank(&smallest).unwrap();
            let default_rank = time_unit_rank(d.largest_time_unit()).unwrap().max(sm_rank);
            let largest_name: String = match largest_opt.as_deref() {
                None | Some("auto") => time_unit_name_from_rank(default_rank).to_owned(),
                Some(lg) => {
                    let Some(lg_rank) = time_unit_rank(lg) else {
                        rt.throw_range_error(&format!("Unsupported Duration largestUnit: {lg}"));
                        return Err(JsThrow);
                    };
                    if lg_rank < sm_rank {
                        rt.throw_range_error("largestUnit cannot be smaller than smallestUnit");
                        return Err(JsThrow);
                    }
                    lg.to_owned()
                }
            };
            let step = checked_round_step(rt, u_ns, inc)?;
            let rounded = round_i128(d.total_time_ns(), step, &mode);
            let dur = match duration_from_ns(rounded, &largest_name) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_duration_proto,
                TemporalObject::Duration(dur),
            ))
        }
        TemporalFn::DurationTotal => {
            let d = require_duration(rt, this_arg)?;
            if d.has_calendar_units() {
                rt.throw_range_error(
                    "Temporal.Duration.prototype.total requires relativeTo for years, months, or weeks",
                );
                return Err(JsThrow);
            }
            let unit = if arg(0).is_string() {
                rt.to_string_rust(arg(0))?
            } else if arg(0).is_object() {
                let Some(u) = to_str_opt(rt, arg(0), "unit")? else {
                    rt.throw_range_error("Duration.prototype.total requires `unit`");
                    return Err(JsThrow);
                };
                u
            } else {
                rt.throw_type_error("Duration.prototype.total requires a unit");
                return Err(JsThrow);
            };
            let Some(u_ns) = unit_ns(&unit) else {
                rt.throw_range_error(&format!("Unsupported unit `{unit}` for Duration.total"));
                return Err(JsThrow);
            };
            Ok(JsValue::from_number(
                (d.total_time_ns() as f64) / (u_ns as f64),
            ))
        }
        TemporalFn::DurationToString => {
            let d = require_duration(rt, this_arg)?;
            Ok(rt.alloc_string(format_duration(d)))
        }

        _ => unreachable!("unexpected TemporalFn in call_temporal_duration"),
    }
}

fn call_temporal_plain_date(
    rt: &mut Runtime,
    func: TemporalFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        TemporalFn::PlainDateCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Temporal.PlainDate requires 'new'");
                return Err(JsThrow);
            }
            let y = to_finite_int(rt, arg(0), "year")?;
            let m = to_finite_int(rt, arg(1), "month")?;
            let d = to_finite_int(rt, arg(2), "day")?;
            if !arg(3).is_undefined() {
                if !arg(3).is_string() {
                    rt.throw_type_error("Temporal calendar identifier must be a string");
                    return Err(JsThrow);
                }
                let cal = rt.to_string_rust(arg(3))?;
                if let Err(msg) = check_calendar(&cal) {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            }
            let pd = match validate_date(y, m, d, false) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_proto,
                TemporalObject::PlainDate(pd),
            ))
        }
        TemporalFn::PlainDateFrom => {
            let pd = to_plain_date(rt, arg(0), arg(1))?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_proto,
                TemporalObject::PlainDate(pd),
            ))
        }
        TemporalFn::PlainDateCompare => {
            let a = to_plain_date(rt, arg(0), JsValue::UNDEFINED)?;
            let b = to_plain_date(rt, arg(1), JsValue::UNDEFINED)?;
            Ok(JsValue::from_i32(match a.cmp(&b) {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }))
        }
        TemporalFn::PlainDateGet(idx) => {
            let d = require_plain_date(rt, this_arg)?;
            Ok(date_getter_val(rt, d, idx))
        }
        TemporalFn::PlainDateWith => {
            let d = require_plain_date(rt, this_arg)?;
            let bag = arg(0);
            if !bag.is_object() {
                rt.throw_type_error("PlainDate.prototype.with requires an object");
                return Err(JsThrow);
            }
            let constrain = get_overflow_constrain(rt, arg(1))?;
            let y = to_int_opt(rt, bag, "year")?.unwrap_or(i64::from(d.year));
            let m = if let Some(m) = to_int_opt(rt, bag, "month")? {
                m
            } else if let Some(mc) = to_str_opt(rt, bag, "monthCode")? {
                parse_month_code(rt, &mc)?
            } else {
                i64::from(d.month)
            };
            let day = to_int_opt(rt, bag, "day")?.unwrap_or(i64::from(d.day));
            let next = match validate_date(y, m, day, constrain) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_proto,
                TemporalObject::PlainDate(next),
            ))
        }
        TemporalFn::PlainDateAdd | TemporalFn::PlainDateSubtract => {
            let d = require_plain_date(rt, this_arg)?;
            let mut dur = to_duration(rt, arg(0))?;
            if func == TemporalFn::PlainDateSubtract {
                dur = dur.negated();
            }
            let constrain = get_overflow_constrain(rt, arg(1))?;
            let next = match add_date_duration(d, dur, constrain) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_proto,
                TemporalObject::PlainDate(next),
            ))
        }
        TemporalFn::PlainDateUntil | TemporalFn::PlainDateSince => {
            let a = require_plain_date(rt, this_arg)?;
            let b = to_plain_date(rt, arg(0), JsValue::UNDEFINED)?;
            let largest =
                to_str_opt(rt, arg(1), "largestUnit")?.unwrap_or_else(|| "day".to_owned());
            let (start, end) = if func == TemporalFn::PlainDateUntil {
                (a, b)
            } else {
                (b, a)
            };
            let dur = match diff_plain_dates(start, end, &largest) {
                Ok(d) => d,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_duration_proto,
                TemporalObject::Duration(dur),
            ))
        }
        TemporalFn::PlainDateEquals => {
            let a = require_plain_date(rt, this_arg)?;
            let b = to_plain_date(rt, arg(0), JsValue::UNDEFINED)?;
            Ok(JsValue::from_bool(a == b))
        }
        TemporalFn::PlainDateToPlainDateTime => {
            let d = require_plain_date(rt, this_arg)?;
            let t = to_plain_time(rt, arg(0), JsValue::UNDEFINED)?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_time_proto,
                TemporalObject::PlainDateTime(d, t),
            ))
        }
        TemporalFn::PlainDateToPlainYearMonth => {
            let d = require_plain_date(rt, this_arg)?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_year_month_proto,
                TemporalObject::PlainYearMonth {
                    year: d.year,
                    month: d.month,
                    ref_day: 1,
                },
            ))
        }
        TemporalFn::PlainDateToPlainMonthDay => {
            let d = require_plain_date(rt, this_arg)?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_month_day_proto,
                TemporalObject::PlainMonthDay {
                    month: d.month,
                    day: d.day,
                    ref_year: 1972,
                },
            ))
        }
        TemporalFn::PlainDateToZonedDateTime => {
            let d = require_plain_date(rt, this_arg)?;
            let (tz_str, time) = if arg(0).is_string() {
                (rt.to_string_rust(arg(0))?, PlainTimeData::default())
            } else if arg(0).is_object() {
                let Some(tz) = to_str_opt(rt, arg(0), "timeZone")? else {
                    rt.throw_type_error("toZonedDateTime requires `timeZone`");
                    return Err(JsThrow);
                };
                let sym_pt = rt.interner.intern("plainTime");
                let pt_val = rt.get_property_sym(arg(0), sym_pt)?;
                let t = to_plain_time(rt, pt_val, JsValue::UNDEFINED)?;
                (tz, t)
            } else {
                rt.throw_type_error("toZonedDateTime requires timeZone");
                return Err(JsThrow);
            };
            let (tz_id, offset_ns) = match parse_temporal_tz(&tz_str) {
                Ok(p) => p,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            let epoch_ns =
                check_epoch_ns(rt, datetime_to_epoch_ns(d, time) - i128::from(offset_ns))?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_zoned_date_time_proto,
                TemporalObject::ZonedDateTime {
                    epoch_ns,
                    tz_id,
                    offset_ns,
                },
            ))
        }
        TemporalFn::PlainDateToString => {
            let d = require_plain_date(rt, this_arg)?;
            Ok(rt.alloc_string(format_plain_date(d)))
        }

        _ => unreachable!("unexpected TemporalFn in call_temporal_plain_date"),
    }
}

fn call_temporal_plain_time(
    rt: &mut Runtime,
    func: TemporalFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        TemporalFn::PlainTimeCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Temporal.PlainTime requires 'new'");
                return Err(JsThrow);
            }
            let get_i = |rt: &mut Runtime, v: JsValue, name: &str| -> JsResult<i64> {
                if v.is_undefined() {
                    Ok(0)
                } else {
                    to_finite_int(rt, v, name)
                }
            };
            let h = get_i(rt, arg(0), "hour")?;
            let m = get_i(rt, arg(1), "minute")?;
            let s = get_i(rt, arg(2), "second")?;
            let ms = get_i(rt, arg(3), "millisecond")?;
            let us = get_i(rt, arg(4), "microsecond")?;
            let ns = get_i(rt, arg(5), "nanosecond")?;
            let t = match validate_time(h, m, s, ms, us, ns, false) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_time_proto,
                TemporalObject::PlainTime(t),
            ))
        }
        TemporalFn::PlainTimeFrom => {
            let t = to_plain_time(rt, arg(0), arg(1))?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_time_proto,
                TemporalObject::PlainTime(t),
            ))
        }
        TemporalFn::PlainTimeCompare => {
            let a = to_plain_time(rt, arg(0), JsValue::UNDEFINED)?;
            let b = to_plain_time(rt, arg(1), JsValue::UNDEFINED)?;
            Ok(JsValue::from_i32(match a.cmp(&b) {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }))
        }
        TemporalFn::PlainTimeGet(idx) => {
            let t = require_plain_time(rt, this_arg)?;
            Ok(time_getter_val(t, idx))
        }
        TemporalFn::PlainTimeWith => {
            let t = require_plain_time(rt, this_arg)?;
            let bag = arg(0);
            if !bag.is_object() {
                rt.throw_type_error("PlainTime.prototype.with requires an object");
                return Err(JsThrow);
            }
            let constrain = get_overflow_constrain(rt, arg(1))?;
            let h = to_int_opt(rt, bag, "hour")?.unwrap_or(i64::from(t.hour));
            let m = to_int_opt(rt, bag, "minute")?.unwrap_or(i64::from(t.minute));
            let s = to_int_opt(rt, bag, "second")?.unwrap_or(i64::from(t.second));
            let ms = to_int_opt(rt, bag, "millisecond")?.unwrap_or(i64::from(t.ms));
            let us = to_int_opt(rt, bag, "microsecond")?.unwrap_or(i64::from(t.us));
            let ns = to_int_opt(rt, bag, "nanosecond")?.unwrap_or(i64::from(t.ns));
            let next = match validate_time(h, m, s, ms, us, ns, constrain) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_time_proto,
                TemporalObject::PlainTime(next),
            ))
        }
        TemporalFn::PlainTimeAdd | TemporalFn::PlainTimeSubtract => {
            let t = require_plain_time(rt, this_arg)?;
            let dur = to_duration(rt, arg(0))?;
            let delta = dur.total_time_ns();
            let ns = if func == TemporalFn::PlainTimeAdd {
                time_to_ns(t) + delta
            } else {
                time_to_ns(t) - delta
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_time_proto,
                TemporalObject::PlainTime(time_from_ns(ns)),
            ))
        }
        TemporalFn::PlainTimeUntil | TemporalFn::PlainTimeSince => {
            let a = require_plain_time(rt, this_arg)?;
            let b = to_plain_time(rt, arg(0), JsValue::UNDEFINED)?;
            let largest_raw =
                to_str_opt(rt, arg(1), "largestUnit")?.unwrap_or_else(|| "hour".to_owned());
            let largest = if largest_raw == "auto" {
                "hour"
            } else {
                largest_raw.as_str()
            };
            if matches!(largest, "day" | "days") {
                rt.throw_range_error("Temporal.PlainTime until/since does not allow `day` unit");
                return Err(JsThrow);
            }
            let diff = if func == TemporalFn::PlainTimeUntil {
                time_to_ns(b) - time_to_ns(a)
            } else {
                time_to_ns(a) - time_to_ns(b)
            };
            let dur = match duration_from_ns(diff, largest) {
                Ok(d) => d,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_duration_proto,
                TemporalObject::Duration(dur),
            ))
        }
        TemporalFn::PlainTimeRound => {
            let t = require_plain_time(rt, this_arg)?;
            let (unit, inc, mode) = get_round_opts(rt, arg(0))?;
            let Some(u_ns) = unit_ns(&unit) else {
                rt.throw_range_error(&format!("Invalid round unit for PlainTime: {unit}"));
                return Err(JsThrow);
            };
            let step = checked_round_step(rt, u_ns, inc)?;
            let rounded = round_i128(time_to_ns(t), step, &mode);
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_time_proto,
                TemporalObject::PlainTime(time_from_ns(rounded)),
            ))
        }
        TemporalFn::PlainTimeEquals => {
            let a = require_plain_time(rt, this_arg)?;
            let b = to_plain_time(rt, arg(0), JsValue::UNDEFINED)?;
            Ok(JsValue::from_bool(a == b))
        }
        TemporalFn::PlainTimeToString => {
            let t = require_plain_time(rt, this_arg)?;
            Ok(rt.alloc_string(format_plain_time(t)))
        }

        _ => unreachable!("unexpected TemporalFn in call_temporal_plain_time"),
    }
}

fn call_temporal_plain_date_time(
    rt: &mut Runtime,
    func: TemporalFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        TemporalFn::PlainDateTimeCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Temporal.PlainDateTime requires 'new'");
                return Err(JsThrow);
            }
            let get_i = |rt: &mut Runtime, v: JsValue, name: &str| -> JsResult<i64> {
                if v.is_undefined() {
                    Ok(0)
                } else {
                    to_finite_int(rt, v, name)
                }
            };
            let y = to_finite_int(rt, arg(0), "year")?;
            let mo = to_finite_int(rt, arg(1), "month")?;
            let dy = to_finite_int(rt, arg(2), "day")?;
            let h = get_i(rt, arg(3), "hour")?;
            let mi = get_i(rt, arg(4), "minute")?;
            let s = get_i(rt, arg(5), "second")?;
            let ms = get_i(rt, arg(6), "millisecond")?;
            let us = get_i(rt, arg(7), "microsecond")?;
            let ns = get_i(rt, arg(8), "nanosecond")?;
            if !arg(9).is_undefined() {
                let cal = rt.to_string_rust(arg(9))?;
                if let Err(msg) = check_calendar(&cal) {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            }
            let d = match validate_date(y, mo, dy, false) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            let t = match validate_time(h, mi, s, ms, us, ns, false) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_time_proto,
                TemporalObject::PlainDateTime(d, t),
            ))
        }
        TemporalFn::PlainDateTimeFrom => {
            let (d, t) = to_plain_date_time(rt, arg(0), arg(1))?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_time_proto,
                TemporalObject::PlainDateTime(d, t),
            ))
        }
        TemporalFn::PlainDateTimeCompare => {
            let a = to_plain_date_time(rt, arg(0), JsValue::UNDEFINED)?;
            let b = to_plain_date_time(rt, arg(1), JsValue::UNDEFINED)?;
            Ok(JsValue::from_i32(match a.cmp(&b) {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }))
        }
        TemporalFn::PlainDateTimeGet(idx) => {
            let (d, t) = require_plain_date_time(rt, this_arg)?;
            if idx < 14 {
                Ok(date_getter_val(rt, d, idx))
            } else {
                Ok(time_getter_val(t, idx - 14))
            }
        }
        TemporalFn::PlainDateTimeWith => {
            let (d, t) = require_plain_date_time(rt, this_arg)?;
            let bag = arg(0);
            if !bag.is_object() {
                rt.throw_type_error("PlainDateTime.prototype.with requires an object");
                return Err(JsThrow);
            }
            let constrain = get_overflow_constrain(rt, arg(1))?;
            let y = to_int_opt(rt, bag, "year")?.unwrap_or(i64::from(d.year));
            let mo = to_int_opt(rt, bag, "month")?.unwrap_or(i64::from(d.month));
            let dy = to_int_opt(rt, bag, "day")?.unwrap_or(i64::from(d.day));
            let h = to_int_opt(rt, bag, "hour")?.unwrap_or(i64::from(t.hour));
            let mi = to_int_opt(rt, bag, "minute")?.unwrap_or(i64::from(t.minute));
            let s = to_int_opt(rt, bag, "second")?.unwrap_or(i64::from(t.second));
            let ms = to_int_opt(rt, bag, "millisecond")?.unwrap_or(i64::from(t.ms));
            let us = to_int_opt(rt, bag, "microsecond")?.unwrap_or(i64::from(t.us));
            let ns = to_int_opt(rt, bag, "nanosecond")?.unwrap_or(i64::from(t.ns));
            let nd = match validate_date(y, mo, dy, constrain) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            let nt = match validate_time(h, mi, s, ms, us, ns, constrain) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_time_proto,
                TemporalObject::PlainDateTime(nd, nt),
            ))
        }
        TemporalFn::PlainDateTimeWithPlainTime => {
            let (d, _) = require_plain_date_time(rt, this_arg)?;
            let nt = to_plain_time(rt, arg(0), JsValue::UNDEFINED)?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_time_proto,
                TemporalObject::PlainDateTime(d, nt),
            ))
        }
        TemporalFn::PlainDateTimeAdd | TemporalFn::PlainDateTimeSubtract => {
            let (d, t) = require_plain_date_time(rt, this_arg)?;
            let mut dur = to_duration(rt, arg(0))?;
            if func == TemporalFn::PlainDateTimeSubtract {
                dur = dur.negated();
            }
            let constrain = get_overflow_constrain(rt, arg(1))?;
            let date_dur = DurationData {
                years: dur.years,
                months: dur.months,
                weeks: dur.weeks,
                days: dur.days,
                ..DurationData::default()
            };
            let time_only = DurationData {
                hours: dur.hours,
                minutes: dur.minutes,
                seconds: dur.seconds,
                milliseconds: dur.milliseconds,
                microseconds: dur.microseconds,
                nanoseconds: dur.nanoseconds,
                ..DurationData::default()
            };
            let d1 = match add_date_duration(d, date_dur, constrain) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            let Some(total_ns) = datetime_to_epoch_ns(d1, t).checked_add(time_only.total_time_ns())
            else {
                rt.throw_range_error("Temporal.PlainDateTime arithmetic overflow");
                return Err(JsThrow);
            };
            let (nd, nt) = match epoch_ns_to_datetime_checked(total_ns) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_time_proto,
                TemporalObject::PlainDateTime(nd, nt),
            ))
        }
        TemporalFn::PlainDateTimeUntil | TemporalFn::PlainDateTimeSince => {
            let a = require_plain_date_time(rt, this_arg)?;
            let b = to_plain_date_time(rt, arg(0), JsValue::UNDEFINED)?;
            let largest_raw =
                to_str_opt(rt, arg(1), "largestUnit")?.unwrap_or_else(|| "day".to_owned());
            let largest = if largest_raw == "auto" {
                "day"
            } else {
                largest_raw.as_str()
            };
            let diff = if func == TemporalFn::PlainDateTimeUntil {
                datetime_to_epoch_ns(b.0, b.1) - datetime_to_epoch_ns(a.0, a.1)
            } else {
                datetime_to_epoch_ns(a.0, a.1) - datetime_to_epoch_ns(b.0, b.1)
            };
            let dur = match duration_from_ns(diff, largest) {
                Ok(d) => d,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_duration_proto,
                TemporalObject::Duration(dur),
            ))
        }
        TemporalFn::PlainDateTimeRound => {
            let (d, t) = require_plain_date_time(rt, this_arg)?;
            let (unit, inc, mode) = get_round_opts(rt, arg(0))?;
            let Some(u_ns) = unit_ns(&unit) else {
                rt.throw_range_error(&format!("Invalid round unit for PlainDateTime: {unit}"));
                return Err(JsThrow);
            };
            let step = checked_round_step(rt, u_ns, inc)?;
            let rounded = round_i128(datetime_to_epoch_ns(d, t), step, &mode);
            let (nd, nt) = match epoch_ns_to_datetime_checked(rounded) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_time_proto,
                TemporalObject::PlainDateTime(nd, nt),
            ))
        }
        TemporalFn::PlainDateTimeEquals => {
            let a = require_plain_date_time(rt, this_arg)?;
            let b = to_plain_date_time(rt, arg(0), JsValue::UNDEFINED)?;
            Ok(JsValue::from_bool(a == b))
        }
        TemporalFn::PlainDateTimeToPlainDate => {
            let (d, _) = require_plain_date_time(rt, this_arg)?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_proto,
                TemporalObject::PlainDate(d),
            ))
        }
        TemporalFn::PlainDateTimeToPlainTime => {
            let (_, t) = require_plain_date_time(rt, this_arg)?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_time_proto,
                TemporalObject::PlainTime(t),
            ))
        }
        TemporalFn::PlainDateTimeToZonedDateTime => {
            let (d, t) = require_plain_date_time(rt, this_arg)?;
            let tz_s = rt.to_string_rust(arg(0))?;
            let (tz_id, offset_ns) = match parse_temporal_tz(&tz_s) {
                Ok(p) => p,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            let epoch_ns = check_epoch_ns(rt, datetime_to_epoch_ns(d, t) - i128::from(offset_ns))?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_zoned_date_time_proto,
                TemporalObject::ZonedDateTime {
                    epoch_ns,
                    tz_id,
                    offset_ns,
                },
            ))
        }
        TemporalFn::PlainDateTimeToString => {
            let (d, t) = require_plain_date_time(rt, this_arg)?;
            Ok(rt.alloc_string(format!("{}T{}", format_plain_date(d), format_plain_time(t))))
        }

        _ => unreachable!("unexpected TemporalFn in call_temporal_plain_date_time"),
    }
}

fn call_temporal_year_month_day(
    rt: &mut Runtime,
    func: TemporalFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        TemporalFn::PlainYearMonthCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Temporal.PlainYearMonth requires 'new'");
                return Err(JsThrow);
            }
            let y = to_finite_int(rt, arg(0), "year")?;
            let m = to_finite_int(rt, arg(1), "month")?;
            if !arg(2).is_undefined() {
                if !arg(2).is_string() {
                    rt.throw_type_error("Temporal calendar identifier must be a string");
                    return Err(JsThrow);
                }
                let cal = rt.to_string_rust(arg(2))?;
                if let Err(msg) = check_calendar(&cal) {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            }
            let ref_day = if arg(3).is_undefined() {
                1
            } else {
                to_finite_int(rt, arg(3), "referenceISODay")?
            };
            let d = match validate_date(y, m, ref_day, false) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_year_month_proto,
                TemporalObject::PlainYearMonth {
                    year: d.year,
                    month: d.month,
                    ref_day: d.day,
                },
            ))
        }
        TemporalFn::PlainYearMonthFrom => {
            let (y, m, rd) = to_year_month(rt, arg(0), arg(1))?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_year_month_proto,
                TemporalObject::PlainYearMonth {
                    year: y,
                    month: m,
                    ref_day: rd,
                },
            ))
        }
        TemporalFn::PlainYearMonthCompare => {
            let a = to_year_month(rt, arg(0), JsValue::UNDEFINED)?;
            let b = to_year_month(rt, arg(1), JsValue::UNDEFINED)?;
            Ok(JsValue::from_i32(match (a.0, a.1).cmp(&(b.0, b.1)) {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }))
        }
        TemporalFn::PlainYearMonthGet(idx) => {
            let (y, m, _) = require_year_month(rt, this_arg)?;
            Ok(match idx {
                0 => rt.alloc_string("iso8601"),
                1 => JsValue::from_i32(y),
                2 => JsValue::from_i32(i32::from(m)),
                3 => rt.alloc_string(format!("M{m:02}")),
                4 => JsValue::from_i32(i32::from(days_in_month(y, m))),
                5 => JsValue::from_i32(i32::from(days_in_year(y))),
                6 => JsValue::from_i32(12),
                7 => JsValue::from_bool(is_leap_year(y)),
                _ => JsValue::UNDEFINED,
            })
        }
        TemporalFn::PlainYearMonthWith => {
            let (y0, m0, rd) = require_year_month(rt, this_arg)?;
            let bag = arg(0);
            if !bag.is_object() {
                rt.throw_type_error("PlainYearMonth.prototype.with requires an object");
                return Err(JsThrow);
            }
            let constrain = get_overflow_constrain(rt, arg(1))?;
            let y = to_int_opt(rt, bag, "year")?.unwrap_or(i64::from(y0));
            let m = to_int_opt(rt, bag, "month")?.unwrap_or(i64::from(m0));
            let d = match validate_date(y, m, i64::from(rd), constrain) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_year_month_proto,
                TemporalObject::PlainYearMonth {
                    year: d.year,
                    month: d.month,
                    ref_day: rd,
                },
            ))
        }
        TemporalFn::PlainYearMonthAdd | TemporalFn::PlainYearMonthSubtract => {
            let (y, m, rd) = require_year_month(rt, this_arg)?;
            let mut dur = to_duration(rt, arg(0))?;
            if func == TemporalFn::PlainYearMonthSubtract {
                dur = dur.negated();
            }
            let Some(delta) = dur
                .years
                .checked_mul(12)
                .and_then(|v| v.checked_add(dur.months))
            else {
                rt.throw_range_error("Temporal.PlainYearMonth arithmetic overflow");
                return Err(JsThrow);
            };
            let Some(total) = (i64::from(y) * 12 + i64::from(m - 1)).checked_add(delta) else {
                rt.throw_range_error("Temporal.PlainYearMonth arithmetic overflow");
                return Err(JsThrow);
            };
            let ny = total.div_euclid(12);
            let nm = total.rem_euclid(12) + 1;
            let d = match validate_date(ny, nm, 1, false) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_year_month_proto,
                TemporalObject::PlainYearMonth {
                    year: d.year,
                    month: d.month,
                    ref_day: rd,
                },
            ))
        }
        TemporalFn::PlainYearMonthUntil | TemporalFn::PlainYearMonthSince => {
            let a = require_year_month(rt, this_arg)?;
            let b = to_year_month(rt, arg(0), JsValue::UNDEFINED)?;
            let largest =
                to_str_opt(rt, arg(1), "largestUnit")?.unwrap_or_else(|| "year".to_owned());
            let ma = i64::from(a.0) * 12 + i64::from(a.1 - 1);
            let mb = i64::from(b.0) * 12 + i64::from(b.1 - 1);
            let diff = if func == TemporalFn::PlainYearMonthUntil {
                mb - ma
            } else {
                ma - mb
            };
            let dur = match largest.as_str() {
                "auto" | "year" | "years" => DurationData {
                    years: diff / 12,
                    months: diff % 12,
                    ..DurationData::default()
                },
                "month" | "months" => DurationData {
                    months: diff,
                    ..DurationData::default()
                },
                _ => {
                    rt.throw_range_error(&format!(
                        "Unsupported Temporal PlainYearMonth largestUnit: {largest}"
                    ));
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_duration_proto,
                TemporalObject::Duration(dur),
            ))
        }
        TemporalFn::PlainYearMonthEquals => {
            let a = require_year_month(rt, this_arg)?;
            let b = to_year_month(rt, arg(0), JsValue::UNDEFINED)?;
            Ok(JsValue::from_bool(a.0 == b.0 && a.1 == b.1))
        }
        TemporalFn::PlainYearMonthToPlainDate => {
            let (y, m, _) = require_year_month(rt, this_arg)?;
            let bag = arg(0);
            if !bag.is_object() {
                rt.throw_type_error("PlainYearMonth.prototype.toPlainDate requires { day }");
                return Err(JsThrow);
            }
            let Some(day) = to_int_opt(rt, bag, "day")? else {
                rt.throw_type_error("PlainYearMonth.prototype.toPlainDate requires `day`");
                return Err(JsThrow);
            };
            let pd = match validate_date(i64::from(y), i64::from(m), day, true) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_proto,
                TemporalObject::PlainDate(pd),
            ))
        }
        TemporalFn::PlainYearMonthToString => {
            let (y, m, _) = require_year_month(rt, this_arg)?;
            Ok(rt.alloc_string(format!("{}-{m:02}", format_year(y))))
        }

        // ---- Temporal.PlainMonthDay ----
        TemporalFn::PlainMonthDayCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Temporal.PlainMonthDay requires 'new'");
                return Err(JsThrow);
            }
            let m = to_finite_int(rt, arg(0), "month")?;
            let d = to_finite_int(rt, arg(1), "day")?;
            if !arg(2).is_undefined() {
                if !arg(2).is_string() {
                    rt.throw_type_error("Temporal calendar identifier must be a string");
                    return Err(JsThrow);
                }
                let cal = rt.to_string_rust(arg(2))?;
                if let Err(msg) = check_calendar(&cal) {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            }
            let ref_year = if arg(3).is_undefined() {
                1972
            } else {
                to_finite_int(rt, arg(3), "referenceISOYear")?
            };
            let pd = match validate_date(ref_year, m, d, false) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_month_day_proto,
                TemporalObject::PlainMonthDay {
                    month: pd.month,
                    day: pd.day,
                    ref_year: pd.year,
                },
            ))
        }
        TemporalFn::PlainMonthDayFrom => {
            let (m, d, ry) = to_month_day(rt, arg(0), arg(1))?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_month_day_proto,
                TemporalObject::PlainMonthDay {
                    month: m,
                    day: d,
                    ref_year: ry,
                },
            ))
        }
        TemporalFn::PlainMonthDayGet(idx) => {
            let (m, d, _) = require_month_day(rt, this_arg)?;
            Ok(match idx {
                0 => rt.alloc_string("iso8601"),
                1 => rt.alloc_string(format!("M{m:02}")),
                2 => JsValue::from_i32(i32::from(d)),
                _ => JsValue::UNDEFINED,
            })
        }
        TemporalFn::PlainMonthDayWith => {
            let (m0, d0, ry) = require_month_day(rt, this_arg)?;
            let bag = arg(0);
            if !bag.is_object() {
                rt.throw_type_error("PlainMonthDay.prototype.with requires an object");
                return Err(JsThrow);
            }
            let constrain = get_overflow_constrain(rt, arg(1))?;
            let m = if let Some(m) = to_int_opt(rt, bag, "month")? {
                m
            } else if let Some(mc) = to_str_opt(rt, bag, "monthCode")? {
                parse_month_code(rt, &mc)?
            } else {
                i64::from(m0)
            };
            let day = to_int_opt(rt, bag, "day")?.unwrap_or(i64::from(d0));
            let pd = match validate_date(i64::from(ry), m, day, constrain) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_month_day_proto,
                TemporalObject::PlainMonthDay {
                    month: pd.month,
                    day: pd.day,
                    ref_year: ry,
                },
            ))
        }
        TemporalFn::PlainMonthDayEquals => {
            let a = require_month_day(rt, this_arg)?;
            let b = to_month_day(rt, arg(0), JsValue::UNDEFINED)?;
            Ok(JsValue::from_bool(a.0 == b.0 && a.1 == b.1))
        }
        TemporalFn::PlainMonthDayToPlainDate => {
            let (m, d, _) = require_month_day(rt, this_arg)?;
            let bag = arg(0);
            if !bag.is_object() {
                rt.throw_type_error("PlainMonthDay.prototype.toPlainDate requires { year }");
                return Err(JsThrow);
            }
            let Some(year) = to_int_opt(rt, bag, "year")? else {
                rt.throw_type_error("PlainMonthDay.prototype.toPlainDate requires `year`");
                return Err(JsThrow);
            };
            let pd = match validate_date(year, i64::from(m), i64::from(d), true) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_proto,
                TemporalObject::PlainDate(pd),
            ))
        }
        TemporalFn::PlainMonthDayToString => {
            let (m, d, _) = require_month_day(rt, this_arg)?;
            Ok(rt.alloc_string(format!("{m:02}-{d:02}")))
        }

        _ => unreachable!("unexpected TemporalFn in call_temporal_year_month_day"),
    }
}

fn call_temporal_zoned_date_time(
    rt: &mut Runtime,
    func: TemporalFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        TemporalFn::ZonedDateTimeCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Temporal.ZonedDateTime requires 'new'");
                return Err(JsThrow);
            }
            let epoch_ns = i128_from_bigint_val(rt, arg(0))?;
            if epoch_ns.abs() > MAX_EPOCH_NS {
                rt.throw_range_error("ZonedDateTime epochNanoseconds out of range");
                return Err(JsThrow);
            }
            let tz_s = rt.to_string_rust(arg(1))?;
            let (tz_id, offset_ns) = match parse_temporal_tz(&tz_s) {
                Ok(p) => p,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            if !arg(2).is_undefined() {
                if !arg(2).is_string() {
                    rt.throw_type_error("Temporal calendar identifier must be a string");
                    return Err(JsThrow);
                }
                let cal = rt.to_string_rust(arg(2))?;
                if let Err(msg) = check_calendar(&cal) {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            }
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_zoned_date_time_proto,
                TemporalObject::ZonedDateTime {
                    epoch_ns,
                    tz_id,
                    offset_ns,
                },
            ))
        }
        TemporalFn::ZonedDateTimeFrom => {
            let (epoch_ns, tz_id, offset_ns) = to_zoned_date_time(rt, arg(0), arg(1))?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_zoned_date_time_proto,
                TemporalObject::ZonedDateTime {
                    epoch_ns,
                    tz_id,
                    offset_ns,
                },
            ))
        }
        TemporalFn::ZonedDateTimeCompare => {
            let a = to_zoned_date_time(rt, arg(0), JsValue::UNDEFINED)?;
            let b = to_zoned_date_time(rt, arg(1), JsValue::UNDEFINED)?;
            Ok(JsValue::from_i32(match a.0.cmp(&b.0) {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }))
        }
        TemporalFn::ZonedDateTimeGet(idx) => {
            let (epoch_ns, tz_id, offset_ns) = require_zdt(rt, this_arg)?;
            let (d, t) = epoch_ns_to_datetime(epoch_ns + i128::from(offset_ns));
            Ok(match idx {
                0 => rt.alloc_string("iso8601"),
                1 => rt.alloc_string(tz_id),
                2 => JsValue::from_number(epoch_ns.div_euclid(NS_PER_MS) as f64),
                3 => bigint_from_i128(rt, epoch_ns),
                4 => rt.alloc_string(format_offset_ns(offset_ns)),
                5 => JsValue::from_number(offset_ns as f64),
                6 => JsValue::from_i32(24),
                7..=19 => date_getter_val(rt, d, idx - 6),
                20..=25 => time_getter_val(t, idx - 20),
                _ => JsValue::UNDEFINED,
            })
        }
        TemporalFn::ZonedDateTimeWith => {
            let (epoch_ns, tz_id, offset_ns) = require_zdt(rt, this_arg)?;
            let (d, t) = epoch_ns_to_datetime(epoch_ns + i128::from(offset_ns));
            let bag = arg(0);
            if !bag.is_object() {
                rt.throw_type_error("ZonedDateTime.prototype.with requires an object");
                return Err(JsThrow);
            }
            let constrain = get_overflow_constrain(rt, arg(1))?;
            let y = to_int_opt(rt, bag, "year")?.unwrap_or(i64::from(d.year));
            let mo = to_int_opt(rt, bag, "month")?.unwrap_or(i64::from(d.month));
            let dy = to_int_opt(rt, bag, "day")?.unwrap_or(i64::from(d.day));
            let h = to_int_opt(rt, bag, "hour")?.unwrap_or(i64::from(t.hour));
            let mi = to_int_opt(rt, bag, "minute")?.unwrap_or(i64::from(t.minute));
            let s = to_int_opt(rt, bag, "second")?.unwrap_or(i64::from(t.second));
            let ms = to_int_opt(rt, bag, "millisecond")?.unwrap_or(i64::from(t.ms));
            let us = to_int_opt(rt, bag, "microsecond")?.unwrap_or(i64::from(t.us));
            let ns = to_int_opt(rt, bag, "nanosecond")?.unwrap_or(i64::from(t.ns));
            let nd = match validate_date(y, mo, dy, constrain) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            let nt = match validate_time(h, mi, s, ms, us, ns, constrain) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            let next_epoch =
                check_epoch_ns(rt, datetime_to_epoch_ns(nd, nt) - i128::from(offset_ns))?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_zoned_date_time_proto,
                TemporalObject::ZonedDateTime {
                    epoch_ns: next_epoch,
                    tz_id,
                    offset_ns,
                },
            ))
        }
        TemporalFn::ZonedDateTimeWithPlainTime => {
            let (epoch_ns, tz_id, offset_ns) = require_zdt(rt, this_arg)?;
            let (d, _) = epoch_ns_to_datetime(epoch_ns + i128::from(offset_ns));
            let nt = to_plain_time(rt, arg(0), JsValue::UNDEFINED)?;
            let next_epoch =
                check_epoch_ns(rt, datetime_to_epoch_ns(d, nt) - i128::from(offset_ns))?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_zoned_date_time_proto,
                TemporalObject::ZonedDateTime {
                    epoch_ns: next_epoch,
                    tz_id,
                    offset_ns,
                },
            ))
        }
        TemporalFn::ZonedDateTimeWithTimeZone => {
            let (epoch_ns, _, _) = require_zdt(rt, this_arg)?;
            let tz_s = rt.to_string_rust(arg(0))?;
            let (tz_id, offset_ns) = match parse_temporal_tz(&tz_s) {
                Ok(p) => p,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_zoned_date_time_proto,
                TemporalObject::ZonedDateTime {
                    epoch_ns,
                    tz_id,
                    offset_ns,
                },
            ))
        }
        TemporalFn::ZonedDateTimeAdd | TemporalFn::ZonedDateTimeSubtract => {
            let (epoch_ns, tz_id, offset_ns) = require_zdt(rt, this_arg)?;
            let mut dur = to_duration(rt, arg(0))?;
            if func == TemporalFn::ZonedDateTimeSubtract {
                dur = dur.negated();
            }
            let constrain = get_overflow_constrain(rt, arg(1))?;
            let (d, t) = epoch_ns_to_datetime(epoch_ns + i128::from(offset_ns));
            let date_dur = DurationData {
                years: dur.years,
                months: dur.months,
                weeks: dur.weeks,
                days: dur.days,
                ..DurationData::default()
            };
            let time_only = DurationData {
                hours: dur.hours,
                minutes: dur.minutes,
                seconds: dur.seconds,
                milliseconds: dur.milliseconds,
                microseconds: dur.microseconds,
                nanoseconds: dur.nanoseconds,
                ..DurationData::default()
            };
            let d1 = match add_date_duration(d, date_dur, constrain) {
                Ok(v) => v,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            let Some(raw_epoch) = (datetime_to_epoch_ns(d1, t) - i128::from(offset_ns))
                .checked_add(time_only.total_time_ns())
            else {
                rt.throw_range_error("Temporal.ZonedDateTime arithmetic overflow");
                return Err(JsThrow);
            };
            let next_epoch = check_epoch_ns(rt, raw_epoch)?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_zoned_date_time_proto,
                TemporalObject::ZonedDateTime {
                    epoch_ns: next_epoch,
                    tz_id,
                    offset_ns,
                },
            ))
        }
        TemporalFn::ZonedDateTimeUntil | TemporalFn::ZonedDateTimeSince => {
            let a = require_zdt(rt, this_arg)?;
            let b = to_zoned_date_time(rt, arg(0), JsValue::UNDEFINED)?;
            let largest_raw =
                to_str_opt(rt, arg(1), "largestUnit")?.unwrap_or_else(|| "hour".to_owned());
            let largest = if largest_raw == "auto" {
                "hour"
            } else {
                largest_raw.as_str()
            };
            let diff = if func == TemporalFn::ZonedDateTimeUntil {
                b.0 - a.0
            } else {
                a.0 - b.0
            };
            let dur = match duration_from_ns(diff, largest) {
                Ok(d) => d,
                Err(msg) => {
                    rt.throw_range_error(&msg);
                    return Err(JsThrow);
                }
            };
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_duration_proto,
                TemporalObject::Duration(dur),
            ))
        }
        TemporalFn::ZonedDateTimeRound => {
            let (epoch_ns, tz_id, offset_ns) = require_zdt(rt, this_arg)?;
            let (unit, inc, mode) = get_round_opts(rt, arg(0))?;
            let Some(u_ns) = unit_ns(&unit) else {
                rt.throw_range_error(&format!("Invalid round unit for ZonedDateTime: {unit}"));
                return Err(JsThrow);
            };
            let step = checked_round_step(rt, u_ns, inc)?;
            let local_ns = epoch_ns + i128::from(offset_ns);
            let rounded = check_epoch_ns(
                rt,
                round_i128(local_ns, step, &mode) - i128::from(offset_ns),
            )?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_zoned_date_time_proto,
                TemporalObject::ZonedDateTime {
                    epoch_ns: rounded,
                    tz_id,
                    offset_ns,
                },
            ))
        }
        TemporalFn::ZonedDateTimeStartOfDay => {
            let (epoch_ns, tz_id, offset_ns) = require_zdt(rt, this_arg)?;
            let (d, _) = epoch_ns_to_datetime(epoch_ns + i128::from(offset_ns));
            let sod = check_epoch_ns(
                rt,
                datetime_to_epoch_ns(d, PlainTimeData::default()) - i128::from(offset_ns),
            )?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_zoned_date_time_proto,
                TemporalObject::ZonedDateTime {
                    epoch_ns: sod,
                    tz_id,
                    offset_ns,
                },
            ))
        }
        TemporalFn::ZonedDateTimeEquals => {
            let a = require_zdt(rt, this_arg)?;
            let b = to_zoned_date_time(rt, arg(0), JsValue::UNDEFINED)?;
            Ok(JsValue::from_bool(a.0 == b.0 && a.1 == b.1))
        }
        TemporalFn::ZonedDateTimeToInstant => {
            let (epoch_ns, _, _) = require_zdt(rt, this_arg)?;
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_instant_proto,
                TemporalObject::Instant(epoch_ns),
            ))
        }
        TemporalFn::ZonedDateTimeToPlainDate => {
            let (epoch_ns, _, offset_ns) = require_zdt(rt, this_arg)?;
            let (d, _) = epoch_ns_to_datetime(epoch_ns + i128::from(offset_ns));
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_proto,
                TemporalObject::PlainDate(d),
            ))
        }
        TemporalFn::ZonedDateTimeToPlainTime => {
            let (epoch_ns, _, offset_ns) = require_zdt(rt, this_arg)?;
            let (_, t) = epoch_ns_to_datetime(epoch_ns + i128::from(offset_ns));
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_time_proto,
                TemporalObject::PlainTime(t),
            ))
        }
        TemporalFn::ZonedDateTimeToPlainDateTime => {
            let (epoch_ns, _, offset_ns) = require_zdt(rt, this_arg)?;
            let (d, t) = epoch_ns_to_datetime(epoch_ns + i128::from(offset_ns));
            Ok(alloc_temporal(
                rt,
                rt.intrinsics.temporal_plain_date_time_proto,
                TemporalObject::PlainDateTime(d, t),
            ))
        }
        TemporalFn::ZonedDateTimeToString => {
            let (epoch_ns, tz_id, offset_ns) = require_zdt(rt, this_arg)?;
            let base = format_instant(epoch_ns, offset_ns, false);
            Ok(rt.alloc_string(format!("{base}[{tz_id}]")))
        }
        _ => unreachable!("unexpected TemporalFn in call_temporal_zoned_date_time"),
    }
}

// ---------------------------------------------------------------------------
// Receiver & Conversion Helpers
// ---------------------------------------------------------------------------

fn to_year_month(rt: &mut Runtime, v: JsValue, opts: JsValue) -> JsResult<(i32, u8, u8)> {
    let constrain = get_overflow_constrain(rt, opts)?;
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Temporal(b) = &rt.heap.get_object(r).kind
        && let TemporalObject::PlainYearMonth {
            year,
            month,
            ref_day,
        } = b.as_ref()
    {
        return Ok((*year, *month, *ref_day));
    }
    if v.is_string() {
        let s = rt.to_string_rust(v)?;
        let parsed = match parse_iso_string(&s) {
            Ok(p) => p,
            Err(msg) => {
                rt.throw_range_error(&msg);
                return Err(JsThrow);
            }
        };
        if parsed.has_z {
            rt.throw_range_error("Temporal.PlainYearMonth cannot be parsed from a UTC `Z` string");
            return Err(JsThrow);
        }
        if let Some(cal) = &parsed.calendar_annotation
            && let Err(msg) = check_calendar(cal)
        {
            rt.throw_range_error(&msg);
            return Err(JsThrow);
        }
        if let Some(d) = parsed.date {
            return Ok((d.year, d.month, d.day));
        }
        rt.throw_range_error(&format!("Invalid PlainYearMonth string: {s}"));
        return Err(JsThrow);
    }
    if !v.is_object() {
        rt.throw_type_error("PlainYearMonth.from expects a YearMonth, string, or property bag");
        return Err(JsThrow);
    }
    let Some(y) = to_int_opt(rt, v, "year")? else {
        rt.throw_type_error("PlainYearMonth bag requires `year`");
        return Err(JsThrow);
    };
    let m = if let Some(m) = to_int_opt(rt, v, "month")? {
        m
    } else if let Some(mc) = to_str_opt(rt, v, "monthCode")? {
        parse_month_code(rt, &mc)?
    } else {
        rt.throw_type_error("PlainYearMonth bag requires `month` or `monthCode`");
        return Err(JsThrow);
    };
    let pd = match validate_date(y, m, 1, constrain) {
        Ok(d) => d,
        Err(msg) => {
            rt.throw_range_error(&msg);
            return Err(JsThrow);
        }
    };
    Ok((pd.year, pd.month, 1))
}

fn to_month_day(rt: &mut Runtime, v: JsValue, opts: JsValue) -> JsResult<(u8, u8, i32)> {
    let constrain = get_overflow_constrain(rt, opts)?;
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Temporal(b) = &rt.heap.get_object(r).kind
        && let TemporalObject::PlainMonthDay {
            month,
            day,
            ref_year,
        } = b.as_ref()
    {
        return Ok((*month, *day, *ref_year));
    }
    if v.is_string() {
        let s = rt.to_string_rust(v)?;
        let parsed = match parse_iso_string(&s) {
            Ok(p) => p,
            Err(msg) => {
                rt.throw_range_error(&msg);
                return Err(JsThrow);
            }
        };
        if parsed.has_z {
            rt.throw_range_error("Temporal.PlainMonthDay cannot be parsed from a UTC `Z` string");
            return Err(JsThrow);
        }
        if let Some(cal) = &parsed.calendar_annotation
            && let Err(msg) = check_calendar(cal)
        {
            rt.throw_range_error(&msg);
            return Err(JsThrow);
        }
        if let Some(d) = parsed.date {
            return Ok((d.month, d.day, 1972));
        }
        rt.throw_range_error(&format!("Invalid PlainMonthDay string: {s}"));
        return Err(JsThrow);
    }
    if !v.is_object() {
        rt.throw_type_error("PlainMonthDay.from expects a MonthDay, string, or property bag");
        return Err(JsThrow);
    }
    let m = if let Some(m) = to_int_opt(rt, v, "month")? {
        m
    } else if let Some(mc) = to_str_opt(rt, v, "monthCode")? {
        parse_month_code(rt, &mc)?
    } else {
        rt.throw_type_error("PlainMonthDay bag requires `month` or `monthCode`");
        return Err(JsThrow);
    };
    let Some(day) = to_int_opt(rt, v, "day")? else {
        rt.throw_type_error("PlainMonthDay bag requires `day`");
        return Err(JsThrow);
    };
    let pd = match validate_date(1972, m, day, constrain) {
        Ok(d) => d,
        Err(msg) => {
            rt.throw_range_error(&msg);
            return Err(JsThrow);
        }
    };
    Ok((pd.month, pd.day, 1972))
}

fn require_instant(rt: &mut Runtime, v: JsValue) -> JsResult<i128> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Temporal(b) = &rt.heap.get_object(r).kind
        && let TemporalObject::Instant(ns) = b.as_ref()
    {
        return Ok(*ns);
    }
    rt.throw_type_error("Method called on incompatible Temporal.Instant receiver");
    Err(JsThrow)
}

fn require_duration(rt: &mut Runtime, v: JsValue) -> JsResult<DurationData> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Temporal(b) = &rt.heap.get_object(r).kind
        && let TemporalObject::Duration(d) = b.as_ref()
    {
        return Ok(*d);
    }
    rt.throw_type_error("Method called on incompatible Temporal.Duration receiver");
    Err(JsThrow)
}

fn require_plain_date(rt: &mut Runtime, v: JsValue) -> JsResult<PlainDateData> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Temporal(b) = &rt.heap.get_object(r).kind
        && let TemporalObject::PlainDate(d) = b.as_ref()
    {
        return Ok(*d);
    }
    rt.throw_type_error("Method called on incompatible Temporal.PlainDate receiver");
    Err(JsThrow)
}

fn require_plain_time(rt: &mut Runtime, v: JsValue) -> JsResult<PlainTimeData> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Temporal(b) = &rt.heap.get_object(r).kind
        && let TemporalObject::PlainTime(t) = b.as_ref()
    {
        return Ok(*t);
    }
    rt.throw_type_error("Method called on incompatible Temporal.PlainTime receiver");
    Err(JsThrow)
}

fn require_plain_date_time(
    rt: &mut Runtime,
    v: JsValue,
) -> JsResult<(PlainDateData, PlainTimeData)> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Temporal(b) = &rt.heap.get_object(r).kind
        && let TemporalObject::PlainDateTime(d, t) = b.as_ref()
    {
        return Ok((*d, *t));
    }
    rt.throw_type_error("Method called on incompatible Temporal.PlainDateTime receiver");
    Err(JsThrow)
}

fn require_year_month(rt: &mut Runtime, v: JsValue) -> JsResult<(i32, u8, u8)> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Temporal(b) = &rt.heap.get_object(r).kind
        && let TemporalObject::PlainYearMonth {
            year,
            month,
            ref_day,
        } = b.as_ref()
    {
        return Ok((*year, *month, *ref_day));
    }
    rt.throw_type_error("Method called on incompatible Temporal.PlainYearMonth receiver");
    Err(JsThrow)
}

fn require_month_day(rt: &mut Runtime, v: JsValue) -> JsResult<(u8, u8, i32)> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Temporal(b) = &rt.heap.get_object(r).kind
        && let TemporalObject::PlainMonthDay {
            month,
            day,
            ref_year,
        } = b.as_ref()
    {
        return Ok((*month, *day, *ref_year));
    }
    rt.throw_type_error("Method called on incompatible Temporal.PlainMonthDay receiver");
    Err(JsThrow)
}

fn require_zdt(rt: &mut Runtime, v: JsValue) -> JsResult<(i128, String, i64)> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::Temporal(b) = &rt.heap.get_object(r).kind
        && let TemporalObject::ZonedDateTime {
            epoch_ns,
            tz_id,
            offset_ns,
        } = b.as_ref()
    {
        return Ok((*epoch_ns, tz_id.clone(), *offset_ns));
    }
    rt.throw_type_error("Method called on incompatible Temporal.ZonedDateTime receiver");
    Err(JsThrow)
}
