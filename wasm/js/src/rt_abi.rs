//! Compile-time verified JS runtime ABI table (`js_rt_*`).
//!
//! Single source of truth binding every compiler-emitted `env::js_rt_*`
//! import descriptor directly to the `pub extern "C" fn` signature in
//! `crate::abi`. Any arity, type, or symbol drift fails at compile time.

use crate::wasm_emit::{FuncSig, WasmType};

/// Shared unary operator tags between `compiler` and `abi.rs`.
pub const UNOP_NEG: u32 = 0;
pub const UNOP_POS: u32 = 1;
pub const UNOP_NOT: u32 = 2;
pub const UNOP_BIT_NOT: u32 = 3;
pub const UNOP_TYPEOF: u32 = 4;
pub const UNOP_VOID: u32 = 5;

/// Shared intrinsic unary `Math.*` operator tags between `compiler` and `abi.rs`.
pub const MATH_UNOP_SQRT: u32 = 0;
pub const MATH_UNOP_ABS: u32 = 1;
pub const MATH_UNOP_FLOOR: u32 = 2;
pub const MATH_UNOP_CEIL: u32 = 3;
pub const MATH_UNOP_TRUNC: u32 = 4;
pub const MATH_UNOP_CLZ32: u32 = 5;
pub const MATH_UNOP_FROUND: u32 = 6;

/// Shared intrinsic binary `Math.*` operator tags between `compiler` and `abi.rs`.
pub const MATH_BINOP_IMUL: u32 = 0;
pub const MATH_BINOP_MIN: u32 = 1;
pub const MATH_BINOP_MAX: u32 = 2;

/// Shared binary operator tags between `compiler` and `abi.rs`.
pub const BINOP_ADD: u32 = 0;
pub const BINOP_SUB: u32 = 1;
pub const BINOP_MUL: u32 = 2;
pub const BINOP_DIV: u32 = 3;
pub const BINOP_MOD: u32 = 4;
pub const BINOP_POW: u32 = 5;
pub const BINOP_EQ: u32 = 6;
pub const BINOP_NEQ: u32 = 7;
pub const BINOP_STRICT_EQ: u32 = 8;
pub const BINOP_STRICT_NEQ: u32 = 9;
pub const BINOP_LT: u32 = 10;
pub const BINOP_LE: u32 = 11;
pub const BINOP_GT: u32 = 12;
pub const BINOP_GE: u32 = 13;
pub const BINOP_BIT_AND: u32 = 14;
pub const BINOP_BIT_OR: u32 = 15;
pub const BINOP_BIT_XOR: u32 = 16;
pub const BINOP_SHL: u32 = 17;
pub const BINOP_SHR: u32 = 18;
pub const BINOP_USHR: u32 = 19;
pub const BINOP_IN: u32 = 20;
pub const BINOP_INSTANCEOF: u32 = 21;

macro_rules! rust_ty_to_wasm {
    (u32) => {
        WasmType::I32
    };
    (i32) => {
        WasmType::I32
    };
    (u64) => {
        WasmType::I64
    };
    (i64) => {
        WasmType::I64
    };
    (f32) => {
        WasmType::F32
    };
    (f64) => {
        WasmType::F64
    };
}

macro_rules! define_rt_abi {
    ($( $Variant:ident => $sym:ident ( $( $pty:ident ),* $(,)? ) $( -> $rty:ident )? ; )*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum RtFn {
            $( $Variant, )*
        }

        impl RtFn {
            pub const ALL: &'static [RtFn] = &[ $( Self::$Variant, )* ];

            #[inline]
            pub const fn name(self) -> &'static str {
                match self {
                    $( Self::$Variant => stringify!($sym), )*
                }
            }

            #[inline]
            pub const fn params(self) -> &'static [WasmType] {
                match self {
                    $( Self::$Variant => &[ $( rust_ty_to_wasm!($pty) ),* ], )*
                }
            }

            #[inline]
            pub const fn results(self) -> &'static [WasmType] {
                match self {
                    $( Self::$Variant => &[ $( rust_ty_to_wasm!($rty) )? ], )*
                }
            }

            pub fn func_sig(self) -> FuncSig {
                FuncSig {
                    params: self.params().to_vec(),
                    results: self.results().to_vec(),
                }
            }
        }

        // Compile-time signature parity checks against `crate::abi::js_rt_*`.
        const _RT_ABI_PARITY: () = {
            $(
                let _: extern "C" fn( $( $pty ),* ) $( -> $rty )? = crate::abi::$sym;
            )*
        };
    };
}

define_rt_abi! {
    StackOverflow => js_rt_stack_overflow(u32);
    GcBarrierObj => js_rt_gc_barrier_obj(u32, u32);
    GcBarrierEnv => js_rt_gc_barrier_env(u32, u32);
    EnvSetMeta => js_rt_env_set_meta(u32, u32, u32, u32, u32);
    EnvAddVar => js_rt_env_add_var(u32, u32, u32);
    EnvOrGlobalTypeof => js_rt_env_or_global_typeof(u32, u32, u32, u32) -> i32;
    EnvOrGlobalGet => js_rt_env_or_global_get(u32, u32, u32, u32) -> i32;
    EnvOrGlobalSet => js_rt_env_or_global_set(u32, u32, u32, u32, u32) -> i32;
    GetNewTarget => js_rt_get_new_target(u32, u32);
    GetTemplateObj => js_rt_get_template_obj(u32, u32, u32, u32);
    DirectEval => js_rt_direct_eval(u32, u32, u32, u32, u32, u32, u32) -> i32;
    ModuleImportGet => js_rt_module_import_get(u32, u32, u32, u32) -> i32;
    ModuleNsGet => js_rt_module_ns_get(u32, u32, u32, u32);
    ModuleMeta => js_rt_module_meta(u32, u32, u32);
    DynamicImport => js_rt_dynamic_import(u32, u32, u32, u32) -> i32;
    EnvNew => js_rt_env_new(u32, u32, u32, u32) -> u32;
    EnvClone => js_rt_env_clone(u32, u32, u32) -> u32;
    EnvInit => js_rt_env_init(u32, u32, u32, u32);
    EnvGet => js_rt_env_get(u32, u32, u32, u32, u32) -> i32;
    EnvSet => js_rt_env_set(u32, u32, u64, u32, u32) -> i32;
    MakeClosure => js_rt_make_closure(u32, u32, u32, u32, u32);
    ConstStr => js_rt_const_str(u32, u32, u32, u32);
    ScriptSym => js_rt_script_sym(u32, u32, u32) -> u32;
    ScriptShape => js_rt_script_shape(u32, u32, u32) -> u32;
    ConstBigint => js_rt_const_bigint(u32, u32, u32, u32);
    NewRegexp => js_rt_new_regexp(u32, u32, u32, u32, u32) -> i32;
    GlobalLexDecl => js_rt_global_lex_decl(u32, u32, u32) -> i32;
    GlobalLexInit => js_rt_global_lex_init(u32, u32, u32, u32);
    GlobalVarDecl => js_rt_global_var_decl(u32, u32);
    GlobalVarSet => js_rt_global_var_set(u32, u32, u32) -> i32;
    GlobalGet => js_rt_global_get(u32, u32, u32) -> i32;
    GlobalTypeof => js_rt_global_typeof(u32, u32, u32) -> i32;
    GlobalSet => js_rt_global_set(u32, u32, u32, u32) -> i32;
    ToBool => js_rt_to_bool(u32, u32) -> i32;
    IncDec => js_rt_inc_dec(u32, u32, u32, i32) -> i32;
    ConcatStr => js_rt_concat_str(u32, u32, u32, u32) -> i32;
    Unary => js_rt_unary(u32, u32, u32, u32) -> i32;
    Binop => js_rt_binop(u32, u32, u32, u32, u32) -> i32;
    NewObject => js_rt_new_object(u32, u32);
    NewObjectShape => js_rt_new_object_shape(u32, u32, u32, u32, u32);
    DefinePropSym => js_rt_define_prop_sym(u32, u32, u32, u32);
    NewArray => js_rt_new_array(u32, u32);
    ArrayPush => js_rt_array_push(u32, u32, u32);
    ArrayPushHole => js_rt_array_push_hole(u32, u32);
    MapGetFast => js_rt_map_get_fast(u32, u32, u64) -> u64;
    MapSetFast => js_rt_map_set_fast(u32, u32, u64, u64);
    MapHasFast => js_rt_map_has_fast(u32, u32, u64) -> i32;
    MapDeleteFast => js_rt_map_delete_fast(u32, u32, u64) -> i32;
    SetAddFast => js_rt_set_add_fast(u32, u32, u64);
    SetHasFast => js_rt_set_has_fast(u32, u32, u64) -> i32;
    SetDeleteFast => js_rt_set_delete_fast(u32, u32, u64) -> i32;
    PromiseThenFast => js_rt_promise_then_fast(u32, u32, u64, u64) -> u64;
    ArrayPushIntrinsic => js_rt_array_push_intrinsic(u32, u32, u32, u32) -> i32;
    StrCharCodeAt => js_rt_str_char_code_at(u32, u32, u32, u32) -> i32;
    StrSlice => js_rt_str_slice(u32, u32, u32, u32, u32) -> i32;
    StrIndexOf => js_rt_str_index_of(u32, u32, u32, u32) -> i32;
    ArraySpread => js_rt_array_spread(u32, u32, u32) -> i32;
    ObjectSpread => js_rt_object_spread(u32, u32, u32) -> i32;
    DefineAccessor => js_rt_define_accessor(u32, u32, u32, u32, u32) -> i32;
    GetPropIc => js_rt_get_prop_ic(u32, u64, u32, u32, u32) -> i32;
    SetPropIc => js_rt_set_prop_ic(u32, u64, u32, u64, u32) -> i32;
    GetProp => js_rt_get_prop(u32, u32, u32, u32) -> i32;
    SetProp => js_rt_set_prop(u32, u32, u32, u32, u32) -> i32;
    MathUnary => js_rt_math_unary(u32, u32, u32, u32) -> i32;
    MathBinary => js_rt_math_binary(u32, u32, u32, u32, u32) -> i32;
    GetElem => js_rt_get_elem(u32, u32, u32, u32) -> i32;
    SetElem => js_rt_set_elem(u32, u32, u32, u32, u32) -> i32;
    DeleteElem => js_rt_delete_elem(u32, u32, u32, u32, u32) -> i32;
    SetupClass => js_rt_setup_class(u32, u32, u32, u32) -> i32;
    GetSuperProp => js_rt_get_super_prop(u32, u32, u32, u32, u32) -> i32;
    GetSuperPropStatic => js_rt_get_super_prop_static(u32, u32, u32, u32, u32) -> i32;
    AllocPrivateBrand => js_rt_alloc_private_brand(u32, u32);
    NewPrivateName => js_rt_new_private_name(u32, u32, u32, u32, u32, u32);
    SetPrivateElemFn => js_rt_set_private_elem_fn(u32, u32, u32, u32);
    PrivateBrandAdd => js_rt_private_brand_add(u32, u32, u32) -> i32;
    PrivateFieldAdd => js_rt_private_field_add(u32, u32, u32, u32) -> i32;
    PrivateGet => js_rt_private_get(u32, u32, u32, u32) -> i32;
    PrivateSet => js_rt_private_set(u32, u32, u32, u32) -> i32;
    PrivateHas => js_rt_private_has(u32, u32, u32, u32) -> i32;
    DefineDataProp => js_rt_define_data_prop(u32, u32, u32, u32) -> i32;
    InitFieldsShape => js_rt_init_fields_shape(u32, u32, u32, u32, u32) -> i32;
    DefineClassMethod => js_rt_define_class_method(u32, u32, u32, u32) -> i32;
    ToPropKeyVal => js_rt_to_prop_key_val(u32, u32, u32) -> i32;
    ForInKeys => js_rt_for_in_keys(u32, u32, u32) -> i32;
    IterOpen => js_rt_iter_open(u32, u32, u32, u32) -> i32;
    IterStep => js_rt_iter_step(u32, u32, u32, u32) -> i32;
    IterDrain => js_rt_iter_drain(u32, u32, u32, u32) -> i32;
    IterClose => js_rt_iter_close(u32, u32, u32) -> i32;
    GenEnter => js_rt_gen_enter(u32, u32, u32, u32) -> u64;
    GenGetThis => js_rt_gen_get_this(u32, u32, u32);
    GenYield => js_rt_gen_yield(u32, u32, u32, u32, u32, u32, u32, u32);
    GenResumeInfo => js_rt_gen_resume_info(u32, u32, u32) -> i32;
    GenComplete => js_rt_gen_complete(u32, u32, u32);
    EnvSaveSlot => js_rt_env_save_slot(u32, u32, u32);
    EnvLoadSlot => js_rt_env_load_slot(u32, u32) -> u32;
    GenDelegateStep => js_rt_gen_delegate_step(u32, u32, u32, u32, u32, u32) -> i32;
    AsyncIterOpen => js_rt_async_iter_open(u32, u32, u32, u32) -> i32;
    AsyncIterCallNext => js_rt_async_iter_call_next(u32, u32, u32, u32) -> i32;
    IterUnpack => js_rt_iter_unpack(u32, u32, u32, u32) -> i32;
    AsyncIterCloseStart => js_rt_async_iter_close_start(u32, u32, u32) -> i32;
    CheckIsObject => js_rt_check_is_object(u32, u32) -> i32;
    ThrowNoIterThrow => js_rt_throw_no_iter_throw(u32);
    AsyncDelegateCall => js_rt_async_delegate_call(u32, u32, u32, u32, u32, u32) -> i32;
    ArrayLen => js_rt_array_len(u32, u32) -> i32;
    ArrayGetUnchecked => js_rt_array_get_unchecked(u32, u32, u32, u32);
    ObjectRest => js_rt_object_rest(u32, u32, u32, u32) -> i32;
    Call => js_rt_call(u32, u64, u32, u32, u32) -> i32;
    CallSpread => js_rt_call_spread(u32, u32, u32, u32, u32) -> i32;
    SuperCall => js_rt_super_call(u32, u64, u32, u32, u32) -> i32;
    SuperCallSpread => js_rt_super_call_spread(u32, u32, u32, u32, u32) -> i32;
    Construct => js_rt_construct(u32, u32, u32, u32, u32) -> i32;
    ConstructSpread => js_rt_construct_spread(u32, u32, u32, u32) -> i32;
    ArgsRest => js_rt_args_rest(u32, u32, u32, u32, u32);
    MakeArguments => js_rt_make_arguments(u32, u32, u32, u32);
    RequireObjectCoercible => js_rt_require_object_coercible(u32, u32) -> i32;
    SetFnName => js_rt_set_fn_name(u32, u32, u32);
    ToPropertyKey => js_rt_to_property_key(u32, u32) -> i32;
    SetFnNameVal => js_rt_set_fn_name_val(u32, u32, u32) -> i32;
    Throw => js_rt_throw(u32, u32) -> i32;
    ThrowTdz => js_rt_throw_tdz(u32, u32) -> i32;
    ThrowConst => js_rt_throw_const(u32) -> i32;
    TakeException => js_rt_take_exception(u32, u32);
    RestoreException => js_rt_restore_exception(u32, u32);
    IsExiting => js_rt_is_exiting(u32) -> i32;
}

#[cfg(test)]
mod tests {
    use super::RtFn;

    #[test]
    fn rt_abi_names_are_unique_and_prefixed() {
        let mut seen = std::collections::HashSet::new();
        for &f in RtFn::ALL {
            assert!(f.name().starts_with("js_rt_"));
            assert!(seen.insert(f.name()), "duplicate rt abi name {}", f.name());
        }
        assert_eq!(RtFn::ALL.len(), 124);
    }
}
