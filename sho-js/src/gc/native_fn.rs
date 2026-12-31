//! Built-in native function identifiers and declarative metadata shared
//! between realm installation and native dispatch.

use crate::gc::object::TypedArrayKind;

/// Canonical ECMAScript metadata for a built-in native function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuiltinMeta {
    pub name: &'static str,
    pub arity: u32,
    pub is_constructor: bool,
}

/// Domain-scoped built-in function enum with compile-time metadata and
/// exhaustive conversion into [`NativeFn`].
pub trait BuiltinFn: Copy + Into<NativeFn> {
    fn meta(self) -> BuiltinMeta;
}

macro_rules! define_builtin_enum {
    (
        $(#[$meta:meta])*
        pub enum $name:ident => NativeFn::$outer:ident {
            $( $variant:ident => ($js_name:expr, $arity:expr, $is_ctor:expr) ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum $name {
            $( $variant ),*
        }

        impl $name {
            pub const ALL: &'static [Self] = &[ $( Self::$variant ),* ];

            #[inline]
            pub const fn meta(self) -> BuiltinMeta {
                match self {
                    $(
                        Self::$variant => BuiltinMeta {
                            name: $js_name,
                            arity: $arity,
                            is_constructor: $is_ctor,
                        }
                    ),*
                }
            }
        }

        impl From<$name> for NativeFn {
            #[inline]
            fn from(value: $name) -> Self {
                NativeFn::$outer(value)
            }
        }

        impl BuiltinFn for $name {
            #[inline]
            fn meta(self) -> BuiltinMeta {
                Self::meta(self)
            }
        }
    };
}

/// Domain-scoped built-in native function identifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NativeFn {
    Object(ObjectFn),
    Array(ArrayFn),
    String(StringFn),
    NumberMath(NumberMathFn),
    Collection(CollectionFn),
    WeakRef(WeakRefFn),
    Iterator(IteratorFn),
    FunctionSymbol(FunctionSymbolFn),
    Promise(PromiseFn),
    ShadowRealm(ShadowRealmFn),
    Wasm(WasmFn),
    TypedArray(TypedArrayFn),
    TypedArrayCtor(TypedArrayKind),
    Date(DateFn),
    ProxyReflect(ProxyReflectFn),
    RegExp(RegExpFn),
    Intl(crate::intl::IntlFn),
    Temporal(crate::temporal::TemporalFn),
}

define_builtin_enum! {
    /// `Object`, `JSON`, and `Error` built-in functions.
    pub enum ObjectFn => NativeFn::Object {
        ObjectCtor => ("Object", 1, true),
        Create => ("create", 2, false),
        DefineProperty => ("defineProperty", 3, false),
        DefineProperties => ("defineProperties", 2, false),
        GetOwnPropertyDescriptor => ("getOwnPropertyDescriptor", 2, false),
        GetOwnPropertyNames => ("getOwnPropertyNames", 1, false),
        GetOwnPropertySymbols => ("getOwnPropertySymbols", 1, false),
        GetPrototypeOf => ("getPrototypeOf", 1, false),
        SetPrototypeOf => ("setPrototypeOf", 2, false),
        Keys => ("keys", 1, false),
        Values => ("values", 1, false),
        Entries => ("entries", 1, false),
        FromEntries => ("fromEntries", 1, false),
        Assign => ("assign", 2, false),
        Freeze => ("freeze", 1, false),
        IsFrozen => ("isFrozen", 1, false),
        Seal => ("seal", 1, false),
        IsSealed => ("isSealed", 1, false),
        PreventExtensions => ("preventExtensions", 1, false),
        IsExtensible => ("isExtensible", 1, false),
        HasOwn => ("hasOwn", 2, false),
        Is => ("is", 2, false),
        GroupBy => ("groupBy", 2, false),
        ProtoHasOwnProperty => ("hasOwnProperty", 1, false),
        ProtoIsPrototypeOf => ("isPrototypeOf", 1, false),
        ProtoPropertyIsEnumerable => ("propertyIsEnumerable", 1, false),
        ProtoToString => ("toString", 0, false),
        ProtoToLocaleString => ("toLocaleString", 0, false),
        ProtoValueOf => ("valueOf", 0, false),
        ProtoDefineGetter => ("__defineGetter__", 2, false),
        ProtoDefineSetter => ("__defineSetter__", 2, false),
        ProtoLookupGetter => ("__lookupGetter__", 1, false),
        ProtoLookupSetter => ("__lookupSetter__", 1, false),
        JsonStringify => ("stringify", 3, false),
        JsonParse => ("parse", 2, false),
        ErrorCtor => ("Error", 1, true),
        TypeErrorCtor => ("TypeError", 1, true),
        ReferenceErrorCtor => ("ReferenceError", 1, true),
        SyntaxErrorCtor => ("SyntaxError", 1, true),
        RangeErrorCtor => ("RangeError", 1, true),
        UriErrorCtor => ("URIError", 1, true),
        EvalErrorCtor => ("EvalError", 1, true),
        AggregateErrorCtor => ("AggregateError", 2, true),
        ErrorIsError => ("isError", 1, false),
        ErrorProtoToString => ("toString", 0, false),
    }
}

define_builtin_enum! {
    /// `Array` constructor, prototype, and `%ArrayIteratorPrototype%` functions.
    pub enum ArrayFn => NativeFn::Array {
        Ctor => ("Array", 1, true),
        IsArray => ("isArray", 1, false),
        From => ("from", 1, false),
        Of => ("of", 0, false),
        ProtoPush => ("push", 1, false),
        ProtoPop => ("pop", 0, false),
        ProtoShift => ("shift", 0, false),
        ProtoUnshift => ("unshift", 1, false),
        ProtoSlice => ("slice", 2, false),
        ProtoSplice => ("splice", 2, false),
        ProtoConcat => ("concat", 1, false),
        ProtoJoin => ("join", 1, false),
        ProtoIndexOf => ("indexOf", 1, false),
        ProtoLastIndexOf => ("lastIndexOf", 1, false),
        ProtoIncludes => ("includes", 1, false),
        ProtoReverse => ("reverse", 0, false),
        ProtoSort => ("sort", 1, false),
        ProtoMap => ("map", 1, false),
        ProtoFilter => ("filter", 1, false),
        ProtoReduce => ("reduce", 1, false),
        ProtoReduceRight => ("reduceRight", 1, false),
        ProtoForEach => ("forEach", 1, false),
        ProtoFind => ("find", 1, false),
        ProtoFindIndex => ("findIndex", 1, false),
        ProtoFindLast => ("findLast", 1, false),
        ProtoFindLastIndex => ("findLastIndex", 1, false),
        ProtoSome => ("some", 1, false),
        ProtoEvery => ("every", 1, false),
        ProtoFlat => ("flat", 0, false),
        ProtoFlatMap => ("flatMap", 1, false),
        ProtoFill => ("fill", 1, false),
        ProtoCopyWithin => ("copyWithin", 2, false),
        ProtoAt => ("at", 1, false),
        ProtoToReversed => ("toReversed", 0, false),
        ProtoToSorted => ("toSorted", 1, false),
        ProtoToSpliced => ("toSpliced", 2, false),
        ProtoWith => ("with", 2, false),
        ProtoKeys => ("keys", 0, false),
        ProtoValues => ("values", 0, false),
        ProtoEntries => ("entries", 0, false),
        ProtoToString => ("toString", 0, false),
        ProtoToLocaleString => ("toLocaleString", 0, false),
        IterProtoNext => ("next", 0, false),
    }
}

define_builtin_enum! {
    /// `String`, `%StringIteratorPrototype%`, and global URI functions.
    pub enum StringFn => NativeFn::String {
        Ctor => ("String", 1, true),
        FromCharCode => ("fromCharCode", 1, false),
        FromCodePoint => ("fromCodePoint", 1, false),
        Raw => ("raw", 1, false),
        ProtoCharAt => ("charAt", 1, false),
        ProtoCharCodeAt => ("charCodeAt", 1, false),
        ProtoCodePointAt => ("codePointAt", 1, false),
        ProtoConcat => ("concat", 1, false),
        ProtoSlice => ("slice", 2, false),
        ProtoSubstr => ("substr", 2, false),
        ProtoSubstring => ("substring", 2, false),
        ProtoIndexOf => ("indexOf", 1, false),
        ProtoLastIndexOf => ("lastIndexOf", 1, false),
        ProtoIncludes => ("includes", 1, false),
        ProtoStartsWith => ("startsWith", 1, false),
        ProtoEndsWith => ("endsWith", 1, false),
        ProtoMatch => ("match", 1, false),
        ProtoMatchAll => ("matchAll", 1, false),
        ProtoSearch => ("search", 1, false),
        ProtoSplit => ("split", 2, false),
        ProtoNormalize => ("normalize", 0, false),
        ProtoTrim => ("trim", 0, false),
        ProtoTrimStart => ("trimStart", 0, false),
        ProtoTrimEnd => ("trimEnd", 0, false),
        ProtoToUpperCase => ("toUpperCase", 0, false),
        ProtoToLowerCase => ("toLowerCase", 0, false),
        ProtoRepeat => ("repeat", 1, false),
        ProtoReplace => ("replace", 2, false),
        ProtoReplaceAll => ("replaceAll", 2, false),
        ProtoPadStart => ("padStart", 1, false),
        ProtoPadEnd => ("padEnd", 1, false),
        ProtoAt => ("at", 1, false),
        ProtoIsWellFormed => ("isWellFormed", 0, false),
        ProtoToWellFormed => ("toWellFormed", 0, false),
        ProtoToString => ("toString", 0, false),
        ProtoIterator => ("[Symbol.iterator]", 0, false),
        IterProtoNext => ("next", 0, false),
        Escape => ("escape", 1, false),
        Unescape => ("unescape", 1, false),
        EncodeURI => ("encodeURI", 1, false),
        EncodeURIComponent => ("encodeURIComponent", 1, false),
        DecodeURI => ("decodeURI", 1, false),
        DecodeURIComponent => ("decodeURIComponent", 1, false),
    }
}

define_builtin_enum! {
    /// Global numeric functions, `Number`, `BigInt`, `Boolean`, and `Math`.
    pub enum NumberMathFn => NativeFn::NumberMath {
        ParseInt => ("parseInt", 2, false),
        ParseFloat => ("parseFloat", 1, false),
        IsNaN => ("isNaN", 1, false),
        IsFinite => ("isFinite", 1, false),
        NumberCtor => ("Number", 1, true),
        NumberIsNaN => ("isNaN", 1, false),
        NumberIsFinite => ("isFinite", 1, false),
        NumberIsInteger => ("isInteger", 1, false),
        NumberIsSafeInteger => ("isSafeInteger", 1, false),
        NumberProtoToFixed => ("toFixed", 1, false),
        NumberProtoToExponential => ("toExponential", 1, false),
        NumberProtoToPrecision => ("toPrecision", 1, false),
        NumberProtoToString => ("toString", 1, false),
        NumberProtoValueOf => ("valueOf", 0, false),
        BigIntCtor => ("BigInt", 1, true),
        BigIntAsIntN => ("asIntN", 2, false),
        BigIntAsUintN => ("asUintN", 2, false),
        BigIntProtoToString => ("toString", 0, false),
        BigIntProtoValueOf => ("valueOf", 0, false),
        BooleanCtor => ("Boolean", 1, true),
        BooleanProtoToString => ("toString", 0, false),
        BooleanProtoValueOf => ("valueOf", 0, false),
        MathAbs => ("abs", 1, false),
        MathAcos => ("acos", 1, false),
        MathAcosh => ("acosh", 1, false),
        MathAsin => ("asin", 1, false),
        MathAsinh => ("asinh", 1, false),
        MathAtan => ("atan", 1, false),
        MathAtan2 => ("atan2", 2, false),
        MathAtanh => ("atanh", 1, false),
        MathCbrt => ("cbrt", 1, false),
        MathCeil => ("ceil", 1, false),
        MathClz32 => ("clz32", 1, false),
        MathCos => ("cos", 1, false),
        MathCosh => ("cosh", 1, false),
        MathExp => ("exp", 1, false),
        MathExpm1 => ("expm1", 1, false),
        MathF16round => ("f16round", 1, false),
        MathFloor => ("floor", 1, false),
        MathFround => ("fround", 1, false),
        MathHypot => ("hypot", 2, false),
        MathImul => ("imul", 2, false),
        MathLog => ("log", 1, false),
        MathLog1p => ("log1p", 1, false),
        MathLog10 => ("log10", 1, false),
        MathLog2 => ("log2", 1, false),
        MathMax => ("max", 2, false),
        MathMin => ("min", 2, false),
        MathPow => ("pow", 2, false),
        MathRandom => ("random", 0, false),
        MathRound => ("round", 1, false),
        MathSign => ("sign", 1, false),
        MathSin => ("sin", 1, false),
        MathSinh => ("sinh", 1, false),
        MathSqrt => ("sqrt", 1, false),
        MathTan => ("tan", 1, false),
        MathTanh => ("tanh", 1, false),
        MathTrunc => ("trunc", 1, false),
    }
}

define_builtin_enum! {
    /// `Map`, `Set`, and their iterator prototypes.
    pub enum CollectionFn => NativeFn::Collection {
        MapCtor => ("Map", 0, true),
        MapGroupBy => ("groupBy", 2, false),
        MapProtoGet => ("get", 1, false),
        MapProtoSet => ("set", 2, false),
        MapProtoHas => ("has", 1, false),
        MapProtoDelete => ("delete", 1, false),
        MapProtoClear => ("clear", 0, false),
        MapProtoForEach => ("forEach", 1, false),
        MapProtoKeys => ("keys", 0, false),
        MapProtoValues => ("values", 0, false),
        MapProtoEntries => ("entries", 0, false),
        MapProtoGetSize => ("get size", 0, false),
        MapIterProtoNext => ("next", 0, false),
        SetCtor => ("Set", 0, true),
        SetProtoAdd => ("add", 1, false),
        SetProtoHas => ("has", 1, false),
        SetProtoDelete => ("delete", 1, false),
        SetProtoClear => ("clear", 0, false),
        SetProtoForEach => ("forEach", 1, false),
        SetProtoValues => ("values", 0, false),
        SetProtoEntries => ("entries", 0, false),
        SetProtoUnion => ("union", 1, false),
        SetProtoIntersection => ("intersection", 1, false),
        SetProtoDifference => ("difference", 1, false),
        SetProtoSymmetricDifference => ("symmetricDifference", 1, false),
        SetProtoIsSubsetOf => ("isSubsetOf", 1, false),
        SetProtoIsSupersetOf => ("isSupersetOf", 1, false),
        SetProtoIsDisjointFrom => ("isDisjointFrom", 1, false),
        SetProtoGetSize => ("get size", 0, false),
        SetIterProtoNext => ("next", 0, false),
    }
}

define_builtin_enum! {
    /// `WeakMap`, `WeakSet`, `WeakRef`, and `FinalizationRegistry`.
    pub enum WeakRefFn => NativeFn::WeakRef {
        WeakMapCtor => ("WeakMap", 0, true),
        WeakMapProtoGet => ("get", 1, false),
        WeakMapProtoSet => ("set", 2, false),
        WeakMapProtoHas => ("has", 1, false),
        WeakMapProtoDelete => ("delete", 1, false),
        WeakSetCtor => ("WeakSet", 0, true),
        WeakSetProtoAdd => ("add", 1, false),
        WeakSetProtoHas => ("has", 1, false),
        WeakSetProtoDelete => ("delete", 1, false),
        WeakRefCtor => ("WeakRef", 1, true),
        WeakRefProtoDeref => ("deref", 0, false),
        FinalizationRegistryCtor => ("FinalizationRegistry", 1, true),
        FinalizationRegistryProtoRegister => ("register", 2, false),
        FinalizationRegistryProtoUnregister => ("unregister", 1, false),
    }
}

define_builtin_enum! {
    /// `Iterator`, `%IteratorHelperPrototype%`, `%WrapForValidIteratorPrototype%`,
    /// and `%AsyncIteratorPrototype%`.
    pub enum IteratorFn => NativeFn::Iterator {
        Ctor => ("Iterator", 0, true),
        From => ("from", 1, false),
        ProtoConstructorGet => ("get constructor", 0, false),
        ProtoConstructorSet => ("set constructor", 1, false),
        ProtoToStringTagGet => ("get [Symbol.toStringTag]", 0, false),
        ProtoToStringTagSet => ("set [Symbol.toStringTag]", 1, false),
        ProtoIterator => ("[Symbol.iterator]", 0, false),
        ProtoMap => ("map", 1, false),
        ProtoFilter => ("filter", 1, false),
        ProtoTake => ("take", 1, false),
        ProtoDrop => ("drop", 1, false),
        ProtoFlatMap => ("flatMap", 1, false),
        ProtoReduce => ("reduce", 1, false),
        ProtoToArray => ("toArray", 0, false),
        ProtoForEach => ("forEach", 1, false),
        ProtoSome => ("some", 1, false),
        ProtoEvery => ("every", 1, false),
        ProtoFind => ("find", 1, false),
        HelperProtoNext => ("next", 0, false),
        HelperProtoReturn => ("return", 0, false),
        WrapForValidIterProtoNext => ("next", 0, false),
        WrapForValidIterProtoReturn => ("return", 0, false),
        AsyncIteratorProtoAsyncIterator => ("[Symbol.asyncIterator]", 0, false),
    }
}

define_builtin_enum! {
    /// `Function`, generators, async functions, `Symbol`, host globals, and `$262` hooks.
    pub enum FunctionSymbolFn => NativeFn::FunctionSymbol {
        Eval => ("eval", 1, false),
        FunctionCtor => ("Function", 1, true),
        GeneratorFunctionCtor => ("GeneratorFunction", 1, true),
        AsyncFunctionCtor => ("AsyncFunction", 1, true),
        AsyncGeneratorFunctionCtor => ("AsyncGeneratorFunction", 1, true),
        ConsoleLog => ("log", 0, false),
        IpcSend => ("send", 2, false),
        IpcRecv => ("recv", 1, false),
        SetTimeout => ("setTimeout", 1, false),
        SetInterval => ("setInterval", 1, false),
        ClearTimeout => ("clearTimeout", 1, false),
        ClearInterval => ("clearInterval", 1, false),
        QueueMicrotask => ("queueMicrotask", 1, false),
        FunctionProtoCall => ("call", 1, false),
        FunctionProtoApply => ("apply", 2, false),
        FunctionProtoBind => ("bind", 1, false),
        FunctionProtoToString => ("toString", 0, false),
        FunctionProtoHasInstance => ("[Symbol.hasInstance]", 1, false),
        GeneratorProtoNext => ("next", 1, false),
        GeneratorProtoReturn => ("return", 1, false),
        GeneratorProtoThrow => ("throw", 1, false),
        AsyncGeneratorProtoNext => ("next", 1, false),
        AsyncGeneratorProtoReturn => ("return", 1, false),
        AsyncGeneratorProtoThrow => ("throw", 1, false),
        AsyncFromSyncIteratorProtoNext => ("next", 1, false),
        AsyncFromSyncIteratorProtoReturn => ("return", 1, false),
        AsyncFromSyncIteratorProtoThrow => ("throw", 1, false),
        Test262EvalScript => ("evalScript", 1, false),
        Test262DetachArrayBuffer => ("detachArrayBuffer", 1, false),
        Test262Gc => ("gc", 0, false),
        ThrowTypeError => ("", 0, false),
        FunctionProtoNoop => ("", 0, false),
        SymbolCtor => ("Symbol", 0, true),
        SymbolFor => ("for", 1, false),
        SymbolKeyFor => ("keyFor", 1, false),
        SymbolProtoToString => ("toString", 0, false),
        SymbolProtoValueOf => ("valueOf", 0, false),
        SymbolProtoToPrimitive => ("[Symbol.toPrimitive]", 1, false),
        SymbolProtoDescription => ("get description", 0, false),
    }
}

define_builtin_enum! {
    /// `Promise` constructor, combinators, and prototype methods.
    pub enum PromiseFn => NativeFn::Promise {
        Ctor => ("Promise", 1, true),
        Resolve => ("resolve", 1, false),
        Reject => ("reject", 1, false),
        Species => ("get [Symbol.species]", 0, false),
        All => ("all", 1, false),
        AllSettled => ("allSettled", 1, false),
        Any => ("any", 1, false),
        Race => ("race", 1, false),
        WithResolvers => ("withResolvers", 0, false),
        Try => ("try", 1, false),
        ProtoThen => ("then", 2, false),
        ProtoCatch => ("catch", 1, false),
        ProtoFinally => ("finally", 1, false),
    }
}

define_builtin_enum! {
    /// TC39 `ShadowRealm` constructor and prototype methods.
    pub enum ShadowRealmFn => NativeFn::ShadowRealm {
        Ctor => ("ShadowRealm", 0, true),
        ProtoEvaluate => ("evaluate", 1, false),
        ProtoImportValue => ("importValue", 2, false),
    }
}

define_builtin_enum! {
    /// WebAssembly JS API constructors, methods, and accessors.
    pub enum WasmFn => NativeFn::Wasm {
        Validate => ("validate", 1, false),
        Compile => ("compile", 1, false),
        Instantiate => ("instantiate", 1, false),
        CompileErrorCtor => ("CompileError", 1, true),
        LinkErrorCtor => ("LinkError", 1, true),
        RuntimeErrorCtor => ("RuntimeError", 1, true),
        ModuleCtor => ("Module", 1, true),
        ModuleExports => ("exports", 1, false),
        ModuleImports => ("imports", 1, false),
        ModuleCustomSections => ("customSections", 2, false),
        InstanceCtor => ("Instance", 1, true),
        MemoryCtor => ("Memory", 1, true),
        MemoryProtoGetBuffer => ("get buffer", 0, false),
        MemoryProtoGrow => ("grow", 1, false),
        TableCtor => ("Table", 1, true),
        TableProtoGetLength => ("get length", 0, false),
        TableProtoGet => ("get", 1, false),
        TableProtoSet => ("set", 1, false),
        TableProtoGrow => ("grow", 1, false),
        GlobalCtor => ("Global", 1, true),
        GlobalProtoGetValue => ("get value", 0, false),
        GlobalProtoSetValue => ("set value", 1, false),
    }
}

define_builtin_enum! {
    /// `ArrayBuffer`, `SharedArrayBuffer`, `Atomics`, `DataView`, and `%TypedArray%`.
    pub enum TypedArrayFn => NativeFn::TypedArray {
        ArrayBufferCtor => ("ArrayBuffer", 1, true),
        ArrayBufferIsView => ("isView", 1, false),
        ArrayBufferSpecies => ("get [Symbol.species]", 0, false),
        ArrayBufferProtoByteLength => ("get byteLength", 0, false),
        ArrayBufferProtoMaxByteLength => ("get maxByteLength", 0, false),
        ArrayBufferProtoResizable => ("get resizable", 0, false),
        ArrayBufferProtoDetached => ("get detached", 0, false),
        ArrayBufferProtoResize => ("resize", 1, false),
        ArrayBufferProtoTransfer => ("transfer", 0, false),
        ArrayBufferProtoTransferToFixedLength => ("transferToFixedLength", 0, false),
        ArrayBufferProtoSlice => ("slice", 2, false),
        SharedArrayBufferCtor => ("SharedArrayBuffer", 1, true),
        SharedArrayBufferProtoByteLength => ("get byteLength", 0, false),
        SharedArrayBufferProtoMaxByteLength => ("get maxByteLength", 0, false),
        SharedArrayBufferProtoGrowable => ("get growable", 0, false),
        SharedArrayBufferProtoGrow => ("grow", 1, false),
        SharedArrayBufferProtoSlice => ("slice", 2, false),
        AtomicsLoad => ("load", 2, false),
        AtomicsStore => ("store", 3, false),
        AtomicsAdd => ("add", 3, false),
        AtomicsSub => ("sub", 3, false),
        AtomicsAnd => ("and", 3, false),
        AtomicsOr => ("or", 3, false),
        AtomicsXor => ("xor", 3, false),
        AtomicsExchange => ("exchange", 3, false),
        AtomicsCompareExchange => ("compareExchange", 4, false),
        AtomicsIsLockFree => ("isLockFree", 1, false),
        AtomicsPause => ("pause", 0, false),
        AtomicsWait => ("wait", 4, false),
        AtomicsWaitAsync => ("waitAsync", 4, false),
        AtomicsNotify => ("notify", 3, false),
        DataViewCtor => ("DataView", 1, true),
        DataViewProtoBuffer => ("get buffer", 0, false),
        DataViewProtoByteLength => ("get byteLength", 0, false),
        DataViewProtoByteOffset => ("get byteOffset", 0, false),
        DataViewGetInt8 => ("getInt8", 1, false),
        DataViewGetUint8 => ("getUint8", 1, false),
        DataViewGetInt16 => ("getInt16", 1, false),
        DataViewGetUint16 => ("getUint16", 1, false),
        DataViewGetInt32 => ("getInt32", 1, false),
        DataViewGetUint32 => ("getUint32", 1, false),
        DataViewGetFloat16 => ("getFloat16", 1, false),
        DataViewGetFloat32 => ("getFloat32", 1, false),
        DataViewGetFloat64 => ("getFloat64", 1, false),
        DataViewGetBigInt64 => ("getBigInt64", 1, false),
        DataViewGetBigUint64 => ("getBigUint64", 1, false),
        DataViewSetInt8 => ("setInt8", 2, false),
        DataViewSetUint8 => ("setUint8", 2, false),
        DataViewSetInt16 => ("setInt16", 2, false),
        DataViewSetUint16 => ("setUint16", 2, false),
        DataViewSetInt32 => ("setInt32", 2, false),
        DataViewSetUint32 => ("setUint32", 2, false),
        DataViewSetFloat16 => ("setFloat16", 2, false),
        DataViewSetFloat32 => ("setFloat32", 2, false),
        DataViewSetFloat64 => ("setFloat64", 2, false),
        DataViewSetBigInt64 => ("setBigInt64", 2, false),
        DataViewSetBigUint64 => ("setBigUint64", 2, false),
        BaseCtor => ("TypedArray", 0, true),
        From => ("from", 1, false),
        Of => ("of", 0, false),
        ProtoBuffer => ("get buffer", 0, false),
        ProtoByteLength => ("get byteLength", 0, false),
        ProtoByteOffset => ("get byteOffset", 0, false),
        ProtoLength => ("get length", 0, false),
        ProtoToStringTag => ("get [Symbol.toStringTag]", 0, false),
        ProtoSet => ("set", 1, false),
        ProtoSubarray => ("subarray", 2, false),
        ProtoSlice => ("slice", 2, false),
        ProtoFill => ("fill", 1, false),
        ProtoCopyWithin => ("copyWithin", 2, false),
        ProtoMap => ("map", 1, false),
        ProtoFilter => ("filter", 1, false),
        ProtoForEach => ("forEach", 1, false),
        ProtoReduce => ("reduce", 1, false),
        ProtoReduceRight => ("reduceRight", 1, false),
        ProtoFind => ("find", 1, false),
        ProtoFindIndex => ("findIndex", 1, false),
        ProtoFindLast => ("findLast", 1, false),
        ProtoFindLastIndex => ("findLastIndex", 1, false),
        ProtoEvery => ("every", 1, false),
        ProtoSome => ("some", 1, false),
        ProtoIncludes => ("includes", 1, false),
        ProtoIndexOf => ("indexOf", 1, false),
        ProtoLastIndexOf => ("lastIndexOf", 1, false),
        ProtoJoin => ("join", 1, false),
        ProtoReverse => ("reverse", 0, false),
        ProtoToReversed => ("toReversed", 0, false),
        ProtoSort => ("sort", 1, false),
        ProtoToSorted => ("toSorted", 1, false),
        ProtoWith => ("with", 2, false),
        ProtoAt => ("at", 1, false),
        ProtoKeys => ("keys", 0, false),
        ProtoValues => ("values", 0, false),
        ProtoEntries => ("entries", 0, false),
    }
}

define_builtin_enum! {
    /// `Date` constructor and prototype methods.
    pub enum DateFn => NativeFn::Date {
        Ctor => ("Date", 7, true),
        Now => ("now", 0, false),
        Parse => ("parse", 1, false),
        Utc => ("UTC", 7, false),
        ProtoGetTime => ("getTime", 0, false),
        ProtoGetTimezoneOffset => ("getTimezoneOffset", 0, false),
        ProtoGetFullYear => ("getFullYear", 0, false),
        ProtoGetYear => ("getYear", 0, false),
        ProtoGetMonth => ("getMonth", 0, false),
        ProtoGetDate => ("getDate", 0, false),
        ProtoGetDay => ("getDay", 0, false),
        ProtoGetHours => ("getHours", 0, false),
        ProtoGetMinutes => ("getMinutes", 0, false),
        ProtoGetSeconds => ("getSeconds", 0, false),
        ProtoGetMilliseconds => ("getMilliseconds", 0, false),
        ProtoSetTime => ("setTime", 1, false),
        ProtoSetFullYear => ("setFullYear", 3, false),
        ProtoSetMonth => ("setMonth", 2, false),
        ProtoSetDate => ("setDate", 1, false),
        ProtoSetHours => ("setHours", 4, false),
        ProtoSetMinutes => ("setMinutes", 3, false),
        ProtoSetSeconds => ("setSeconds", 2, false),
        ProtoSetMilliseconds => ("setMilliseconds", 1, false),
        ProtoToISOString => ("toISOString", 0, false),
        ProtoToUTCString => ("toUTCString", 0, false),
        ProtoToString => ("toString", 0, false),
        ProtoToDateString => ("toDateString", 0, false),
        ProtoToTimeString => ("toTimeString", 0, false),
        ProtoToJSON => ("toJSON", 1, false),
        ProtoToPrimitive => ("[Symbol.toPrimitive]", 1, false),
    }
}

define_builtin_enum! {
    /// `Proxy` constructor and `Reflect` namespace methods.
    pub enum ProxyReflectFn => NativeFn::ProxyReflect {
        ProxyCtor => ("Proxy", 2, true),
        ProxyRevocable => ("revocable", 2, false),
        ReflectApply => ("apply", 3, false),
        ReflectConstruct => ("construct", 2, false),
        ReflectDefineProperty => ("defineProperty", 3, false),
        ReflectDeleteProperty => ("deleteProperty", 2, false),
        ReflectGet => ("get", 2, false),
        ReflectGetOwnPropertyDescriptor => ("getOwnPropertyDescriptor", 2, false),
        ReflectGetPrototypeOf => ("getPrototypeOf", 1, false),
        ReflectHas => ("has", 2, false),
        ReflectIsExtensible => ("isExtensible", 1, false),
        ReflectOwnKeys => ("ownKeys", 1, false),
        ReflectPreventExtensions => ("preventExtensions", 1, false),
        ReflectSet => ("set", 3, false),
        ReflectSetPrototypeOf => ("setPrototypeOf", 2, false),
    }
}

define_builtin_enum! {
    /// `RegExp` constructor, prototype methods/accessors, and `%RegExpStringIteratorPrototype%`.
    pub enum RegExpFn => NativeFn::RegExp {
        Ctor => ("RegExp", 2, true),
        Escape => ("escape", 1, false),
        Species => ("get [Symbol.species]", 0, false),
        ProtoExec => ("exec", 1, false),
        ProtoTest => ("test", 1, false),
        ProtoToString => ("toString", 0, false),
        ProtoSource => ("get source", 0, false),
        ProtoFlags => ("get flags", 0, false),
        ProtoHasIndices => ("get hasIndices", 0, false),
        ProtoGlobal => ("get global", 0, false),
        ProtoIgnoreCase => ("get ignoreCase", 0, false),
        ProtoMultiline => ("get multiline", 0, false),
        ProtoDotAll => ("get dotAll", 0, false),
        ProtoUnicode => ("get unicode", 0, false),
        ProtoUnicodeSets => ("get unicodeSets", 0, false),
        ProtoSticky => ("get sticky", 0, false),
        ProtoMatch => ("[Symbol.match]", 1, false),
        ProtoMatchAll => ("[Symbol.matchAll]", 1, false),
        ProtoReplace => ("[Symbol.replace]", 2, false),
        ProtoSearch => ("[Symbol.search]", 1, false),
        ProtoSplit => ("[Symbol.split]", 2, false),
        StringIterProtoNext => ("next", 0, false),
    }
}
