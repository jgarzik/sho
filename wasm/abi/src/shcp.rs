//! `SHCP` v3 Component Model execution-plan binary tags.
//!
//! Shared between the native encoder (`shoken::component`) and the guest
//! decoder (`shomado-wasi::plan`) so wire tags cannot drift.

pub const PLAN_MAGIC: [u8; 4] = *b"SHCP";
pub const PLAN_VERSION: u32 = 3;
pub const MAX_PLAN_NESTING_DEPTH: usize = 32;

// Ordered execution item tags.
pub const ITEM_CORE_MODULE: u8 = 1;
pub const ITEM_CORE_INSTANCE: u8 = 2;
pub const ITEM_CORE_TYPE: u8 = 3;
pub const ITEM_NESTED_COMPONENT: u8 = 4;
pub const ITEM_INSTANCE: u8 = 5;
pub const ITEM_ALIAS: u8 = 6;
pub const ITEM_TYPE: u8 = 7;
pub const ITEM_CANON: u8 = 8;
pub const ITEM_START: u8 = 9;
pub const ITEM_IMPORT: u8 = 10;
pub const ITEM_EXPORT: u8 = 11;

// Core instance forms.
pub const CORE_INST_INSTANTIATE: u8 = 0;
pub const CORE_INST_FROM_EXPORTS: u8 = 1;

// Component instance forms.
pub const INST_INSTANTIATE: u8 = 0;
pub const INST_FROM_EXPORTS: u8 = 1;

// Alias target forms.
pub const ALIAS_EXPORT: u8 = 0;
pub const ALIAS_CORE_EXPORT: u8 = 1;
pub const ALIAS_OUTER: u8 = 2;

// Sort tags.
pub const SORT_CORE: u8 = 0;
pub const SORT_FUNC: u8 = 1;
pub const SORT_VALUE: u8 = 2;
pub const SORT_TYPE: u8 = 3;
pub const SORT_COMPONENT: u8 = 4;
pub const SORT_INSTANCE: u8 = 5;

// ValType tags.
pub const VALTYPE_PRIM: u8 = 0;
pub const VALTYPE_DEFINED: u8 = 1;

// ExternDesc tags.
pub const EXT_CORE_MODULE: u8 = 0;
pub const EXT_FUNC: u8 = 1;
pub const EXT_VALUE: u8 = 2;
pub const EXT_TYPE: u8 = 3;
pub const EXT_COMPONENT: u8 = 4;
pub const EXT_INSTANCE: u8 = 5;

pub const VALUE_BOUND_EQ: u8 = 0;
pub const VALUE_BOUND_TYPE: u8 = 1;

pub const TYPE_BOUND_EQ: u8 = 0;
pub const TYPE_BOUND_SUB_RESOURCE: u8 = 1;

// Canonical option tags.
pub const OPT_UTF8: u8 = 0;
pub const OPT_UTF16: u8 = 1;
pub const OPT_LATIN1_UTF16: u8 = 2;
pub const OPT_MEMORY: u8 = 3;
pub const OPT_REALLOC: u8 = 4;
pub const OPT_POST_RETURN: u8 = 5;
pub const OPT_ASYNC: u8 = 6;
pub const OPT_CALLBACK: u8 = 7;

// Canonical builtin tags.
pub const CANON_LIFT: u8 = 0;
pub const CANON_LOWER: u8 = 1;
pub const CANON_RESOURCE_NEW: u8 = 2;
pub const CANON_RESOURCE_DROP: u8 = 3;
pub const CANON_RESOURCE_REP: u8 = 4;
pub const CANON_TASK_CANCEL: u8 = 5;
pub const CANON_SUBTASK_CANCEL: u8 = 6;
pub const CANON_TASK_RETURN: u8 = 7;
pub const CANON_CONTEXT_GET: u8 = 8;
pub const CANON_CONTEXT_SET: u8 = 9;
pub const CANON_THREAD_YIELD: u8 = 10;
pub const CANON_SUBTASK_DROP: u8 = 11;
pub const CANON_STREAM_NEW: u8 = 12;
pub const CANON_STREAM_READ: u8 = 13;
pub const CANON_STREAM_WRITE: u8 = 14;
pub const CANON_STREAM_CANCEL_READ: u8 = 15;
pub const CANON_STREAM_CANCEL_WRITE: u8 = 16;
pub const CANON_STREAM_DROP_READABLE: u8 = 17;
pub const CANON_STREAM_DROP_WRITABLE: u8 = 18;
pub const CANON_FUTURE_NEW: u8 = 19;
pub const CANON_FUTURE_READ: u8 = 20;
pub const CANON_FUTURE_WRITE: u8 = 21;
pub const CANON_FUTURE_CANCEL_READ: u8 = 22;
pub const CANON_FUTURE_CANCEL_WRITE: u8 = 23;
pub const CANON_FUTURE_DROP_READABLE: u8 = 24;
pub const CANON_FUTURE_DROP_WRITABLE: u8 = 25;
pub const CANON_ERROR_CONTEXT_NEW: u8 = 26;
pub const CANON_ERROR_CONTEXT_DEBUG_MESSAGE: u8 = 27;
pub const CANON_ERROR_CONTEXT_DROP: u8 = 28;
pub const CANON_WAITABLE_SET_NEW: u8 = 29;
pub const CANON_WAITABLE_SET_WAIT: u8 = 30;
pub const CANON_WAITABLE_SET_POLL: u8 = 31;
pub const CANON_WAITABLE_SET_DROP: u8 = 32;
pub const CANON_WAITABLE_JOIN: u8 = 33;
pub const CANON_BACKPRESSURE_INC: u8 = 34;
pub const CANON_BACKPRESSURE_DEC: u8 = 35;

// ComponentType tags.
pub const TYPE_DEFINED: u8 = 0;
pub const TYPE_FUNC: u8 = 1;
pub const TYPE_RESOURCE: u8 = 2;
pub const TYPE_INSTANCE: u8 = 3;
pub const TYPE_COMPONENT: u8 = 4;

// DefinedType tags.
pub const DEF_PRIMITIVE: u8 = 0;
pub const DEF_RECORD: u8 = 1;
pub const DEF_VARIANT: u8 = 2;
pub const DEF_LIST: u8 = 3;
pub const DEF_TUPLE: u8 = 4;
pub const DEF_FLAGS: u8 = 5;
pub const DEF_ENUM: u8 = 6;
pub const DEF_OPTION: u8 = 7;
pub const DEF_RESULT: u8 = 8;
pub const DEF_OWN: u8 = 9;
pub const DEF_BORROW: u8 = 10;
pub const DEF_FUTURE: u8 = 11;
pub const DEF_STREAM: u8 = 12;

// InstanceDecl tags.
pub const DECL_CORE_TYPE: u8 = 0;
pub const DECL_TYPE: u8 = 1;
pub const DECL_ALIAS: u8 = 2;
pub const DECL_EXPORT: u8 = 3;
