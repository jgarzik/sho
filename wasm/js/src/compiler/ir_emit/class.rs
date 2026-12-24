//! Class expression and declaration lowering (Phase A/B/C static/instance
//! fields, private names/brands, computed keys, and static initialization blocks).

use crate::ast::{
    ArrayElem, AssignTarget, CallArg, ClassElem, ClassElemKind, ClassNode, ExportDefaultKind, Expr,
    ForEachLeft, ForInit, FuncNode, MemberProp, ObjProp, Pattern, PropKey, Stmt, UnaryOp,
};
use crate::error::CompileResult;
use crate::fxhash::FxHashSet as HashSet;
use crate::value::{JsValue, TAG_OBJECT, V_BOOL_FALSE, V_BOOL_TRUE, V_NULL, V_UNDEFINED};

use super::super::capture::{collect_captures_in_expr, expr_has_direct_eval};
use super::super::{
    ABRUPT_NORMAL, ABRUPT_THROW, CtrlTarget, EnvVarInfo, FuncCompileFlags, FuncCompiler,
    ModuleCompiler, P_ENV, P_FAST_THIS, P_RT, PendingFuncMeta, SymRef,
};

/// Compile-time pure constant value for a public instance class field.
#[derive(Clone, Copy, Debug)]
pub(in super::super) enum PureFieldVal {
    ConstBits(u64),
    ConstStr(u32),
}

/// Static-key, pure-constant public instance field eligible for pre-built shape
/// initialization directly in a base class constructor prologue.
#[derive(Clone, Debug)]
pub(in super::super) struct PureClassField {
    pub key: String,
    pub val: PureFieldVal,
    pub is_index: bool,
}

const MAX_PURE_INLINE_FIELDS: usize = 32;

fn try_eval_pure_field_init(
    mc: &mut ModuleCompiler<'_>,
    init: Option<&Expr>,
) -> Option<PureFieldVal> {
    match init {
        None => Some(PureFieldVal::ConstBits(V_UNDEFINED)),
        Some(Expr::Null) => Some(PureFieldVal::ConstBits(V_NULL)),
        Some(Expr::Bool(b)) => Some(PureFieldVal::ConstBits(if *b {
            V_BOOL_TRUE
        } else {
            V_BOOL_FALSE
        })),
        Some(Expr::Number(n)) => Some(PureFieldVal::ConstBits(JsValue::from_number(*n).to_bits())),
        Some(Expr::Unary(UnaryOp::Neg, inner)) => {
            if let Expr::Number(n) = inner.as_ref() {
                Some(PureFieldVal::ConstBits(JsValue::from_number(-*n).to_bits()))
            } else {
                None
            }
        }
        Some(Expr::Unary(UnaryOp::Pos, inner)) => {
            if let Expr::Number(n) = inner.as_ref() {
                Some(PureFieldVal::ConstBits(JsValue::from_number(*n).to_bits()))
            } else {
                None
            }
        }
        Some(Expr::Str(s)) => Some(PureFieldVal::ConstStr(mc.intern_js_str_const(s))),
        _ => None,
    }
}

fn try_collect_pure_inline_fields(
    mc: &mut ModuleCompiler<'_>,
    elems: &[ClassElem],
) -> Option<Vec<PureClassField>> {
    let mut out = Vec::new();
    let mut seen = HashSet::default();
    for el in elems {
        let ClassElem::Field {
            key,
            init,
            is_static: false,
            is_private,
        } = el
        else {
            continue;
        };
        if *is_private {
            return None;
        }
        let name = match key {
            PropKey::Ident(s) | PropKey::Str(crate::js_string::JsString::Ascii(s)) => s.clone(),
            _ => return None,
        };
        if !seen.insert(name.clone()) || out.len() >= MAX_PURE_INLINE_FIELDS {
            return None;
        }
        let val = try_eval_pure_field_init(mc, init.as_ref())?;
        let is_index = crate::value::parse_array_index_str(&name).is_some();
        out.push(PureClassField {
            key: name,
            val,
            is_index,
        });
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Returns true if a function body or parameter list directly reads `new.target`
/// or `super`, or contains a nested arrow function (which inherits `new.target`
/// lexically) that may do so. Non-arrow nested functions establish their own
/// `new.target` and are not descended into.
pub(in super::super) fn func_uses_new_target(
    params: &[Pattern],
    rest: Option<&Pattern>,
    body: &[Stmt],
) -> bool {
    params.iter().any(pattern_uses_new_target)
        || rest.is_some_and(pattern_uses_new_target)
        || body.iter().any(stmt_uses_new_target)
}

fn target_uses_new_target(target: &AssignTarget) -> bool {
    match target {
        AssignTarget::Ident(_) => false,
        AssignTarget::Member { obj, prop } => {
            expr_uses_new_target(obj)
                || matches!(prop, MemberProp::Computed(e) if expr_uses_new_target(e))
        }
        AssignTarget::Pattern(p) => pattern_uses_new_target(p),
    }
}

fn pattern_uses_new_target(pat: &Pattern) -> bool {
    match pat {
        Pattern::Ident(_) => false,
        Pattern::Member { obj, prop } => {
            expr_uses_new_target(obj)
                || matches!(prop, MemberProp::Computed(e) if expr_uses_new_target(e))
        }
        Pattern::Default { pat, default } => {
            pattern_uses_new_target(pat) || expr_uses_new_target(default)
        }
        Pattern::Array { elems, rest } => {
            elems.iter().flatten().any(pattern_uses_new_target)
                || rest.as_deref().is_some_and(pattern_uses_new_target)
        }
        Pattern::Object { props, rest } => {
            props.iter().any(|(k, p)| {
                matches!(k, PropKey::Computed(e) if expr_uses_new_target(e))
                    || pattern_uses_new_target(p)
            }) || rest.as_deref().is_some_and(pattern_uses_new_target)
        }
    }
}

fn stmt_uses_new_target(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::FuncDecl(_) => false,
        Stmt::Expr(e) | Stmt::Throw(e) => expr_uses_new_target(e),
        Stmt::Return(e) => e.as_ref().is_some_and(expr_uses_new_target),
        Stmt::Block(ss) => ss.iter().any(stmt_uses_new_target),
        Stmt::VarDecl { decls, .. } => decls.iter().any(|d| {
            pattern_uses_new_target(&d.pat) || d.init.as_ref().is_some_and(expr_uses_new_target)
        }),
        Stmt::If { test, cons, alt } => {
            expr_uses_new_target(test)
                || stmt_uses_new_target(cons)
                || alt.as_deref().is_some_and(stmt_uses_new_target)
        }
        Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
            expr_uses_new_target(test) || stmt_uses_new_target(body)
        }
        Stmt::For {
            init,
            test,
            update,
            body,
        } => {
            let init_hit = match init.as_deref() {
                Some(ForInit::Var(_, ds)) => ds.iter().any(|d| {
                    pattern_uses_new_target(&d.pat)
                        || d.init.as_ref().is_some_and(expr_uses_new_target)
                }),
                Some(ForInit::Expr(e)) => expr_uses_new_target(e),
                None => false,
            };
            init_hit
                || test.as_deref().is_some_and(expr_uses_new_target)
                || update.as_deref().is_some_and(expr_uses_new_target)
                || stmt_uses_new_target(body)
        }
        Stmt::ForIn { left, right, body }
        | Stmt::ForOf {
            left, right, body, ..
        } => {
            let l_hit = match left {
                ForEachLeft::Var(_, p) => pattern_uses_new_target(p),
                ForEachLeft::Target(t) => target_uses_new_target(t),
            };
            l_hit || expr_uses_new_target(right) || stmt_uses_new_target(body)
        }
        Stmt::Switch { disc, cases } => {
            expr_uses_new_target(disc)
                || cases.iter().any(|c| {
                    c.test.as_ref().is_some_and(expr_uses_new_target)
                        || c.body.iter().any(stmt_uses_new_target)
                })
        }
        Stmt::Labeled { body, .. } => stmt_uses_new_target(body),
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            body.iter().any(stmt_uses_new_target)
                || catch.as_ref().is_some_and(|(p, b)| {
                    p.as_ref().is_some_and(pattern_uses_new_target)
                        || b.iter().any(stmt_uses_new_target)
                })
                || finally
                    .as_deref()
                    .is_some_and(|f| f.iter().any(stmt_uses_new_target))
        }
        Stmt::ClassDecl(c) => class_uses_new_target(c),
        Stmt::ImportDecl { .. } | Stmt::ExportAll { .. } => false,
        Stmt::ExportNamed { decl, .. } => decl.as_deref().is_some_and(stmt_uses_new_target),
        Stmt::ExportDefault(k) => match k.as_ref() {
            ExportDefaultKind::Func(_) => false,
            ExportDefaultKind::Class(c) => class_uses_new_target(c),
            ExportDefaultKind::Expr(e) => expr_uses_new_target(e),
        },
    }
}

fn class_uses_new_target(c: &ClassNode) -> bool {
    c.super_class.as_deref().is_some_and(expr_uses_new_target)
        || c.elems.iter().any(|el| match el {
            ClassElem::Method { key, .. } | ClassElem::Field { key, .. } => {
                matches!(key, PropKey::Computed(e) if expr_uses_new_target(e))
            }
            ClassElem::StaticBlock(_) => false,
        })
}

fn expr_uses_new_target(mut expr: &Expr) -> bool {
    loop {
        match expr {
            Expr::NewTarget | Expr::SuperCall(_) | Expr::SuperMember(_) => return true,
            Expr::Null
            | Expr::Bool(_)
            | Expr::Number(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::RegExp { .. }
            | Expr::Ident(_)
            | Expr::This
            | Expr::ImportMeta
            | Expr::Function(_) => return false,
            Expr::Class(c) => return class_uses_new_target(c),
            Expr::Arrow(f) => {
                if f.lazy.is_some() {
                    return true;
                }
                return func_uses_new_target(&f.params, f.rest.as_deref(), &f.body);
            }
            Expr::Unary(_, arg)
            | Expr::Await(arg)
            | Expr::DynamicImport(arg)
            | Expr::PrivateIn { rhs: arg, .. } => expr = arg,
            Expr::Yield { arg, .. } => match arg {
                Some(a) => expr = a,
                None => return false,
            },
            Expr::Binary(_, left, right) | Expr::Logical(_, left, right) => {
                if expr_uses_new_target(right) {
                    return true;
                }
                expr = left;
            }
            Expr::Assign { left, right, .. } => {
                if target_uses_new_target(left) {
                    return true;
                }
                expr = right;
            }
            Expr::Update { target, .. } => return target_uses_new_target(target),
            Expr::Conditional { test, cons, alt } => {
                if expr_uses_new_target(test) || expr_uses_new_target(cons) {
                    return true;
                }
                expr = alt;
            }
            Expr::Sequence(es) => return es.iter().any(expr_uses_new_target),
            Expr::Member { obj, prop, .. } => {
                if matches!(prop, MemberProp::Computed(e) if expr_uses_new_target(e)) {
                    return true;
                }
                expr = obj;
            }
            Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
                if args.iter().any(|a| match a {
                    CallArg::Expr(e) | CallArg::Spread(e) => expr_uses_new_target(e),
                }) {
                    return true;
                }
                expr = callee;
            }
            Expr::Array(elems) => {
                return elems.iter().any(|el| match el {
                    ArrayElem::Expr(e) | ArrayElem::Spread(e) => expr_uses_new_target(e),
                    ArrayElem::Hole => false,
                });
            }
            Expr::Object(props) => {
                return props.iter().any(|p| match p {
                    ObjProp::Prop(k, v) => {
                        matches!(k, PropKey::Computed(e) if expr_uses_new_target(e))
                            || expr_uses_new_target(v)
                    }
                    ObjProp::Method(k, _) | ObjProp::Getter(k, _) | ObjProp::Setter(k, _) => {
                        matches!(k, PropKey::Computed(e) if expr_uses_new_target(e))
                    }
                    ObjProp::Spread(e) | ObjProp::CoverInit(_, e) => expr_uses_new_target(e),
                });
            }
            Expr::Template { exprs, .. } => return exprs.iter().any(expr_uses_new_target),
            Expr::TaggedTemplate { tag, exprs, .. } => {
                if exprs.iter().any(expr_uses_new_target) {
                    return true;
                }
                expr = tag;
            }
        }
    }
}

impl<'a> ModuleCompiler<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn compile_instance_init_function(
        &mut self,
        has_instance_brand: bool,
        instance_fields: &[(Option<usize>, &PropKey, Option<&Expr>, bool)],
        outer_envs: &[Vec<EnvVarInfo>],
    ) -> CompileResult<u32> {
        let export_idx = self.wasm.export_count();
        let fn_idx = self.reserve_func(PendingFuncMeta {
            arity: 0,
            is_arrow: false,
            is_constructor: false,
            is_strict: true,
            is_generator: false,
            is_async: false,
            has_direct_eval: false,
            uses_new_target: false,
            needs_outer_env: true,
            fast_arity: 0xFF,
            export_idx,
            fast_export_idx: u32::MAX,
            lazy_idx: u32::MAX,
            name: String::new(),
        });
        let slot_idx = self
            .wasm
            .reserve_defined_func(format!("f{fn_idx}"), self.js_fn_type);

        let mut captured_names = HashSet::default();
        let mut arrow_uses_this = false;
        for &(_, _, init, _) in instance_fields {
            if let Some(expr) = init {
                collect_captures_in_expr(expr, false, &mut captured_names, &mut arrow_uses_this);
            }
        }
        if arrow_uses_this {
            captured_names.insert("$this".to_owned());
        }
        let has_direct_eval = instance_fields
            .iter()
            .any(|&(_, _, init, _)| init.is_some_and(expr_has_direct_eval));
        let uses_new_target = instance_fields
            .iter()
            .any(|&(_, _, init, _)| init.is_some_and(expr_uses_new_target));
        self.funcs[fn_idx as usize].has_direct_eval = has_direct_eval;
        self.funcs[fn_idx as usize].uses_new_target = uses_new_target;

        let mut fc = FuncCompiler::new(
            self,
            fn_idx,
            FuncCompileFlags {
                is_strict: true,
                has_direct_eval,
                ..FuncCompileFlags::default()
            },
            captured_names,
            outer_envs.to_vec(),
        );
        fc.ret_tmp_slot = fc.alloc_slot();
        fc.body.local_get(P_ENV);
        fc.body.local_set(fc.l_cur_env);
        fc.body.i32_const(ABRUPT_NORMAL);
        fc.body.local_set(fc.l_abrupt);
        fc.body.block_void();
        fc.wasm_depth += 1;
        fc.targets.push(CtrlTarget::FuncExit {
            wasm_depth: fc.wasm_depth,
        });

        let mut env_vars = Vec::new();
        if arrow_uses_this {
            env_vars.push(("$this".to_owned(), false));
        }
        fc.push_scope_ex(env_vars, has_direct_eval, true);
        if arrow_uses_this {
            let tmp = fc.alloc_slot();
            fc.emit_copy_this_to_rel(tmp);
            fc.emit_var_init("$this", tmp)?;
        }

        let this_slot = fc.alloc_slot();
        fc.emit_copy_this_to_rel(this_slot);

        if has_instance_brand {
            let brand_slot = fc.alloc_slot();
            fc.emit_var_get("\0brand", brand_slot)?;
            let f_brand = fc.mc.import_rt(crate::rt_abi::RtFn::PrivateBrandAdd);
            fc.body.local_get(P_RT);
            fc.emit_abs_slot(this_slot);
            fc.emit_abs_slot(brand_slot);
            fc.body.call(f_brand);
            fc.emit_check_throw();
        }

        let key_slot = fc.alloc_slot();
        let val_slot = fc.alloc_slot();
        for &(fkey_idx, key, init, is_private) in instance_fields {
            if let Some(expr) = init {
                fc.compile_expr(expr, val_slot)?;
            } else {
                fc.emit_store_undefined(val_slot);
            }
            if is_private {
                if let PropKey::Private(pname) = key {
                    let pvar = format!("\0priv:{pname}");
                    fc.emit_var_get(&pvar, key_slot)?;
                    let f_add = fc.mc.import_rt(crate::rt_abi::RtFn::PrivateFieldAdd);
                    fc.body.local_get(P_RT);
                    fc.emit_abs_slot(this_slot);
                    fc.emit_abs_slot(key_slot);
                    fc.emit_abs_slot(val_slot);
                    fc.body.call(f_add);
                    fc.emit_check_throw();
                }
            } else {
                if let Some(idx) = fkey_idx {
                    let fvar = format!("\0fkey_{idx}");
                    fc.emit_var_get(&fvar, key_slot)?;
                } else {
                    fc.compile_prop_key_to_slot(key, key_slot)?;
                }
                let f_def = fc.mc.import_rt(crate::rt_abi::RtFn::DefineDataProp);
                fc.body.local_get(P_RT);
                fc.emit_abs_slot(this_slot);
                fc.emit_abs_slot(key_slot);
                fc.emit_abs_slot(val_slot);
                fc.body.call(f_def);
                fc.emit_check_throw();
            }
        }

        fc.emit_store_undefined(fc.ret_tmp_slot);
        fc.pop_scope();
        fc.body.end();
        fc.wasm_depth -= 1;
        fc.targets.pop();
        fc.emit_copy_rel_to_ret(fc.ret_tmp_slot);
        fc.body.local_get(P_RT);
        fc.body.local_get(fc.l_frame_base);
        fc.body.i32_store(2, 0);
        fc.body.local_get(fc.l_abrupt);
        fc.body.i32_const(ABRUPT_THROW);
        fc.body.i32_eq();
        let body = fc.finish()?;
        self.wasm.set_defined_func_body(slot_idx, body);
        Ok(fn_idx)
    }
}

impl<'a, 'b> FuncCompiler<'a, 'b> {
    pub(in super::super) fn compile_class(
        &mut self,
        class: &ClassNode,
        dst: u32,
    ) -> CompileResult<()> {
        let sup_slot = self.alloc_slot();
        let has_super = class.super_class.is_some();
        if let Some(sup) = &class.super_class {
            self.compile_expr(sup, sup_slot)?;
        } else {
            self.emit_store_undefined(sup_slot);
        }

        // Collect all class-scoped lexical bindings:
        // - `$super` (if derived)
        // - class inner binding (if named)
        // - `\0init_fields` (instance field/brand initializer closure or undefined)
        // - `\0brand` (unique instance private brand id, if class has instance private methods/accessors)
        // - `\0priv:#name` for every declared private element
        // - `\0fkey_k` for every computed public field key (evaluated once in source order)
        let mut has_instance_brand = false;
        let mut has_instance_fields = false;
        let mut priv_specs: Vec<(String, bool, u32)> = Vec::new(); // (name, is_static, kind_tag: 0=Field, 1=Method, 2=Accessor)
        let mut computed_field_indices: Vec<Option<usize>> = Vec::with_capacity(class.elems.len());
        let mut next_fkey = 0usize;

        for el in &class.elems {
            match el {
                ClassElem::Method {
                    key,
                    kind,
                    is_static,
                    is_private,
                    ..
                } => {
                    computed_field_indices.push(None);
                    if *is_private && let PropKey::Private(pname) = key {
                        if !*is_static {
                            has_instance_brand = true;
                        }
                        if !priv_specs.iter().any(|(n, _, _)| n == pname) {
                            let kind_tag = if *kind == ClassElemKind::Method { 1 } else { 2 };
                            priv_specs.push((pname.clone(), *is_static, kind_tag));
                        }
                    }
                }
                ClassElem::Field {
                    key,
                    is_static,
                    is_private,
                    ..
                } => {
                    if !*is_static {
                        has_instance_fields = true;
                    }
                    if *is_private {
                        computed_field_indices.push(None);
                        if let PropKey::Private(pname) = key
                            && !priv_specs.iter().any(|(n, _, _)| n == pname)
                        {
                            priv_specs.push((pname.clone(), *is_static, 0));
                        }
                    } else if matches!(key, PropKey::Computed(_)) {
                        computed_field_indices.push(Some(next_fkey));
                        next_fkey += 1;
                    } else {
                        computed_field_indices.push(None);
                    }
                }
                ClassElem::StaticBlock(_) => {
                    computed_field_indices.push(None);
                }
            }
        }

        let pure_inline_fields = if !has_super && !has_instance_brand && has_instance_fields {
            try_collect_pure_inline_fields(self.mc, &class.elems)
        } else {
            None
        };
        let needs_instance_init =
            has_instance_brand || (has_instance_fields && pure_inline_fields.is_none());

        let mut scope_vars: Vec<(String, bool)> = Vec::new();
        if has_super {
            scope_vars.push(("$super".to_owned(), true));
        }
        if let Some(name) = &class.name {
            scope_vars.push((name.clone(), true));
        }
        if needs_instance_init || has_super {
            scope_vars.push(("\0init_fields".to_owned(), false));
        }
        if has_instance_brand {
            scope_vars.push(("\0brand".to_owned(), false));
        }
        for (pname, _, _) in &priv_specs {
            scope_vars.push((format!("\0priv:{pname}"), false));
        }
        for idx in 0..next_fkey {
            scope_vars.push((format!("\0fkey_{idx}"), false));
        }
        self.push_scope(scope_vars);

        if has_super {
            self.emit_var_init("$super", sup_slot)?;
        }
        if needs_instance_init || has_super {
            let undef_slot = self.alloc_slot();
            self.emit_store_undefined(undef_slot);
            self.emit_var_init("\0init_fields", undef_slot)?;
        }

        let brand_slot = self.alloc_slot();
        if has_instance_brand {
            let f_brand = self.mc.import_rt(crate::rt_abi::RtFn::AllocPrivateBrand);
            self.body.local_get(P_RT);
            self.emit_abs_slot(brand_slot);
            self.body.call(f_brand);
            self.emit_var_init("\0brand", brand_slot)?;
        } else {
            self.emit_store_number(brand_slot, 0.0);
        }

        let default_ctor;
        let ctor_node = if let Some(c) = &class.constructor {
            c
        } else {
            default_ctor = FuncNode {
                name: class.name.clone(),
                params: Vec::new(),
                rest: if has_super {
                    Some(Box::new(Pattern::Ident("$args".to_owned())))
                } else {
                    None
                },
                body: if has_super {
                    vec![Stmt::Expr(Expr::SuperCall(vec![CallArg::Spread(
                        Expr::Ident("$args".to_owned()),
                    )]))]
                } else {
                    Vec::new()
                },
                lazy: None,
                source_span: None,
                is_arrow: false,
                is_strict: true,
                is_method: false,
                is_generator: false,
                is_async: false,
            };
            &default_ctor
        };
        let env_snap = self.all_envs_snapshot();
        let direct_snap = self.all_direct_fns_snapshot();
        let allow_fast_reg = !has_super
            && match &pure_inline_fields {
                None => true,
                Some(fs) => {
                    fs.len() <= crate::gc::INLINE_PROP_SLOTS
                        && self.mc.rt.is_some()
                        && fs
                            .iter()
                            .all(|f| !f.is_index && matches!(f.val, PureFieldVal::ConstBits(_)))
                }
            };
        let ctor_idx = self.mc.compile_nested_function_with_fields(
            ctor_node,
            &env_snap,
            &direct_snap,
            true,
            false,
            false,
            !has_super && needs_instance_init,
            !allow_fast_reg,
            None,
            pure_inline_fields.as_deref(),
        )?;
        let f_mk = self.mc.import_rt(crate::rt_abi::RtFn::MakeClosure);
        self.body.local_get(P_RT);
        self.body.i32_const(self.mc.script_id as i32);
        self.body.i32_const(ctor_idx as i32);
        self.emit_closure_env_for(ctor_idx);
        self.emit_abs_slot(dst);
        self.body.call(f_mk);

        let f_setup = self.mc.import_rt(crate::rt_abi::RtFn::SetupClass);
        self.body.local_get(P_RT);
        self.emit_abs_slot(dst);
        self.emit_abs_slot(sup_slot);
        self.body.i32_const(i32::from(has_super));
        self.body.call(f_setup);
        self.emit_check_throw();

        // Allocate PrivateName records for all declared private elements.
        let priv_tmp = self.alloc_slot();
        if !priv_specs.is_empty() {
            let f_pn = self.mc.import_rt(crate::rt_abi::RtFn::NewPrivateName);
            for (pname, is_static, kind_tag) in &priv_specs {
                self.body.local_get(P_RT);
                self.emit_abs_slot(brand_slot);
                self.body.i32_const(i32::from(*is_static));
                self.body.i32_const(*kind_tag as i32);
                self.emit_abs_slot(dst);
                self.emit_abs_slot(priv_tmp);
                self.body.call(f_pn);
                self.emit_var_init(&format!("\0priv:{pname}"), priv_tmp)?;
            }
        }

        let proto_slot = self.alloc_slot();
        let sym_proto = self.mc.intern_sym("prototype");
        let f_get_prop = self.mc.import_rt(crate::rt_abi::RtFn::GetProp);
        self.body.local_get(P_RT);
        self.emit_abs_slot(dst);
        self.emit_sym_ref(sym_proto);
        self.emit_abs_slot(proto_slot);
        self.body.call(f_get_prop);
        self.emit_check_throw();

        // Phase A: In source order, evaluate computed property keys (for methods & fields)
        // and install methods/accessors (public & private).
        let key_slot = self.alloc_slot();
        let fn_slot = self.alloc_slot();
        let mut instance_fields: Vec<(Option<usize>, &PropKey, Option<&Expr>, bool)> = Vec::new();
        for (el_idx, el) in class.elems.iter().enumerate() {
            match el {
                ClassElem::Method {
                    key,
                    func,
                    kind,
                    is_static,
                    is_private,
                } => {
                    if !*is_private {
                        self.compile_prop_key_to_slot(key, key_slot)?;
                    }
                    let env_snap = self.all_envs_snapshot();
                    let child = self.mc.compile_nested_function_ex(
                        func, &env_snap, false, false, *is_static, false,
                    )?;
                    self.body.local_get(P_RT);
                    self.body.i32_const(self.mc.script_id as i32);
                    self.body.i32_const(child as i32);
                    self.emit_closure_env_for(child);
                    self.emit_abs_slot(fn_slot);
                    self.body.call(f_mk);

                    if *is_private {
                        if let PropKey::Private(pname) = key {
                            self.emit_var_get(&format!("\0priv:{pname}"), key_slot)?;
                            let role_tag: i32 = match kind {
                                ClassElemKind::Method => 0,
                                ClassElemKind::Getter => 1,
                                ClassElemKind::Setter => 2,
                            };
                            let f_set_priv =
                                self.mc.import_rt(crate::rt_abi::RtFn::SetPrivateElemFn);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(key_slot);
                            self.emit_abs_slot(fn_slot);
                            self.body.i32_const(role_tag);
                            self.body.call(f_set_priv);
                        }
                    } else {
                        let target_slot = if *is_static { dst } else { proto_slot };
                        match kind {
                            ClassElemKind::Method => {
                                let f_def =
                                    self.mc.import_rt(crate::rt_abi::RtFn::DefineClassMethod);
                                self.body.local_get(P_RT);
                                self.emit_abs_slot(target_slot);
                                self.emit_abs_slot(key_slot);
                                self.emit_abs_slot(fn_slot);
                                self.body.call(f_def);
                                self.emit_check_throw();
                            }
                            ClassElemKind::Getter | ClassElemKind::Setter => {
                                let f_acc = self.mc.import_rt(crate::rt_abi::RtFn::DefineAccessor);
                                self.body.local_get(P_RT);
                                self.emit_abs_slot(target_slot);
                                self.emit_abs_slot(key_slot);
                                self.emit_abs_slot(fn_slot);
                                self.body
                                    .i32_const(i32::from(*kind == ClassElemKind::Getter));
                                self.body.call(f_acc);
                                self.emit_check_throw();
                            }
                        }
                    }
                }
                ClassElem::Field {
                    key,
                    init,
                    is_static,
                    is_private,
                } => {
                    let fkey_idx = computed_field_indices[el_idx];
                    if let Some(idx) = fkey_idx
                        && let PropKey::Computed(key_expr) = key
                    {
                        self.compile_expr(key_expr, key_slot)?;
                        let f_pk = self.mc.import_rt(crate::rt_abi::RtFn::ToPropKeyVal);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(key_slot);
                        self.emit_abs_slot(key_slot);
                        self.body.call(f_pk);
                        self.emit_check_throw();
                        self.emit_var_init(&format!("\0fkey_{idx}"), key_slot)?;
                    }
                    if !*is_static {
                        instance_fields.push((fkey_idx, key, init.as_ref(), *is_private));
                    }
                }
                ClassElem::StaticBlock(_) => {}
            }
        }

        // Initialize the inner class name binding AFTER computed keys have been evaluated
        // so `[C]` in computed class element keys observes TDZ per ECMA-262 15.7.14.
        if let Some(name) = &class.name {
            self.emit_var_init(name, dst)?;
        }

        // Phase B: Compile instance field/brand initializer closure if needed.
        if needs_instance_init {
            let env_snap = self.all_envs_snapshot();
            let init_idx = self.mc.compile_instance_init_function(
                has_instance_brand,
                &instance_fields,
                &env_snap,
            )?;
            let init_slot = self.alloc_slot();
            self.body.local_get(P_RT);
            self.body.i32_const(self.mc.script_id as i32);
            self.body.i32_const(init_idx as i32);
            self.emit_closure_env_for(init_idx);
            self.emit_abs_slot(init_slot);
            self.body.call(f_mk);
            self.emit_var_set("\0init_fields", init_slot)?;
        }

        // Phase C: Execute static fields and `static { ... }` blocks in exact source order
        // with `this === C` and `new.target === undefined`.
        let val_slot = self.alloc_slot();
        let dummy_args = self.alloc_slot();
        for (el_idx, el) in class.elems.iter().enumerate() {
            match el {
                ClassElem::Field {
                    key,
                    init,
                    is_static: true,
                    is_private,
                } => {
                    if let Some(init_expr) = init {
                        let thunk = FuncNode {
                            name: None,
                            params: Vec::new(),
                            rest: None,
                            body: vec![Stmt::Return(Some(init_expr.clone()))],
                            lazy: None,
                            source_span: None,
                            is_arrow: false,
                            is_strict: true,
                            is_method: true,
                            is_generator: false,
                            is_async: false,
                        };
                        let env_snap = self.all_envs_snapshot();
                        let thunk_idx = self.mc.compile_nested_function_ex(
                            &thunk, &env_snap, false, false, true, false,
                        )?;
                        self.body.local_get(P_RT);
                        self.body.i32_const(self.mc.script_id as i32);
                        self.body.i32_const(thunk_idx as i32);
                        self.emit_closure_env_for(thunk_idx);
                        self.emit_abs_slot(fn_slot);
                        self.body.call(f_mk);

                        self.emit_call_helper(
                            crate::rt_abi::RtFn::Call,
                            fn_slot,
                            dst,
                            dummy_args,
                            0,
                            val_slot,
                        );
                        self.emit_check_throw();
                    } else {
                        self.emit_store_undefined(val_slot);
                    }
                    if *is_private {
                        if let PropKey::Private(pname) = key {
                            self.emit_var_get(&format!("\0priv:{pname}"), key_slot)?;
                            let f_add = self.mc.import_rt(crate::rt_abi::RtFn::PrivateFieldAdd);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.emit_abs_slot(key_slot);
                            self.emit_abs_slot(val_slot);
                            self.body.call(f_add);
                            self.emit_check_throw();
                        }
                    } else {
                        if let Some(idx) = computed_field_indices[el_idx] {
                            self.emit_var_get(&format!("\0fkey_{idx}"), key_slot)?;
                        } else {
                            self.compile_prop_key_to_slot(key, key_slot)?;
                        }
                        let f_def = self.mc.import_rt(crate::rt_abi::RtFn::DefineDataProp);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(dst);
                        self.emit_abs_slot(key_slot);
                        self.emit_abs_slot(val_slot);
                        self.body.call(f_def);
                        self.emit_check_throw();
                    }
                }
                ClassElem::StaticBlock(stmts) => {
                    let thunk = FuncNode {
                        name: None,
                        params: Vec::new(),
                        rest: None,
                        body: stmts.clone(),
                        lazy: None,
                        source_span: None,
                        is_arrow: false,
                        is_strict: true,
                        is_method: true,
                        is_generator: false,
                        is_async: false,
                    };
                    let env_snap = self.all_envs_snapshot();
                    let thunk_idx = self
                        .mc
                        .compile_nested_function_ex(&thunk, &env_snap, false, false, true, false)?;
                    self.body.local_get(P_RT);
                    self.body.i32_const(self.mc.script_id as i32);
                    self.body.i32_const(thunk_idx as i32);
                    self.emit_closure_env_for(thunk_idx);
                    self.emit_abs_slot(fn_slot);
                    self.body.call(f_mk);

                    self.emit_call_helper(
                        crate::rt_abi::RtFn::Call,
                        fn_slot,
                        dst,
                        dummy_args,
                        0,
                        val_slot,
                    );
                    self.emit_check_throw();
                }
                _ => {}
            }
        }

        self.pop_scope();
        Ok(())
    }

    /// Emits pre-built shape initialization for pure-constant public instance
    /// fields directly inside a base class constructor prologue.
    ///
    /// For `<= 4` primitive-constant non-index fields in direct mode, stamps
    /// `obj.shape`, `obj.slots.len`, and `obj.slots.inline[0..N]` directly in
    /// WASM registers with zero host calls (falling back to `InitFieldsShape`
    /// only if `this` is non-empty, non-ordinary, or non-extensible).
    pub(in super::super) fn emit_inline_pure_class_fields(&mut self, fields: &[PureClassField]) {
        let keys: Vec<SymRef> = fields.iter().map(|f| self.mc.intern_sym(&f.key)).collect();
        let shape_expr: Result<u32, u32> = if let Some(rt) = self.mc.rt.as_mut() {
            let shape_id = crate::slab_alloc::with_scratch_paused(|| {
                let mut sid = crate::gc::ShapeTable::EMPTY;
                for &s in &keys {
                    let id = match s {
                        SymRef::Direct(id) => id,
                        SymRef::Portable(_) => unreachable!(),
                    };
                    sid = rt
                        .shapes
                        .transition_add(
                            sid,
                            crate::value::SymId(id),
                            crate::gc::PropertyAttrs::DATA_DEFAULT,
                        )
                        .0;
                }
                sid
            });
            Err(shape_id.0)
        } else {
            let sym_idxs: Vec<u32> = keys
                .iter()
                .map(|&s| match s {
                    SymRef::Portable(idx) => idx,
                    SymRef::Direct(_) => unreachable!(),
                })
                .collect();
            let shape_idx = self.mc.const_shapes.len() as u32;
            self.mc.const_shapes.push(sym_idxs);
            Ok(shape_idx)
        };

        let all_const_bits = fields
            .iter()
            .all(|f| !f.is_index && matches!(f.val, PureFieldVal::ConstBits(_)));
        if let Err(shape_id) = shape_expr
            && fields.len() <= crate::gc::INLINE_PROP_SLOTS
            && all_const_bits
            && !self.is_suspendable()
        {
            // Guard: shape == EMPTY && kind_tag == 0 && flags == WRITABLE && heap_ptr == 0.
            // Wrap in `$done` so both guard misses share one cold `InitFieldsShape` fallback
            // without duplicating ShadowStack temp allocations in `lazy_frame` constructors.
            self.body.block_void(); // $done
            self.wasm_depth += 1;

            // Load `this_val` into `self.l_tmp_i64_a`.
            if self.is_fast_reg {
                self.body.local_get(P_FAST_THIS);
            } else {
                self.body.local_get(self.l_sbase);
                self.emit_p_this();
                self.body.i32_const(3);
                self.body.i32_shl();
                self.body.i32_add();
                self.body.i64_load(3, 0);
            }
            self.body.local_tee(self.l_tmp_i64_a);
            self.body.i64_const(32);
            self.body.i64_shr_u();
            self.body.i32_wrap_i64();
            self.body.i32_const(TAG_OBJECT as i32);
            self.body.i32_eq();
            self.body.if_void();
            self.wasm_depth += 1;

            // l_tmp_i32_a = objects_ptr + ((this_val as i32) << OBJ_SLOT_SHIFT)
            self.body.local_get(P_RT);
            self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
            self.body.local_get(self.l_tmp_i64_a);
            self.body.i32_wrap_i64();
            self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
            self.body.i32_shl();
            self.body.i32_add();
            self.body.local_tee(self.l_tmp_i32_a);

            self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
            self.body.i32_const(crate::gc::ShapeTable::EMPTY.0 as i32);
            self.body.i32_eq();
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
            self.body.i32_eqz();
            self.body.i32_and();
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::OBJ_OFF_FLAGS_U32);
            self.body
                .i32_const(crate::gc::OBJ_FLAGS_WRITABLE_ARRAY as i32);
            self.body.i32_eq();
            self.body.i32_and();
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
            self.body.i32_eqz();
            self.body.i32_and();
            self.body.if_void();
            self.wasm_depth += 1;

            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_const(shape_id as i32);
            self.body.i32_store(2, crate::gc::OBJ_OFF_SHAPE);
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_const(fields.len() as i32);
            self.body.i32_store(2, crate::gc::OBJ_OFF_SLOTS_LEN);
            for (i, f) in fields.iter().enumerate() {
                let PureFieldVal::ConstBits(bits) = f.val else {
                    unreachable!();
                };
                self.body.local_get(self.l_tmp_i32_a);
                self.body.i64_const(bits as i64);
                self.body
                    .i64_store(3, crate::gc::OBJ_OFF_SLOTS_INLINE + (i as u32) * 8);
            }
            self.body.br(2); // exit `$done`

            self.body.end();
            self.wasm_depth -= 1;
            self.body.end();
            self.wasm_depth -= 1;

            self.emit_init_fields_shape_call(fields, Err(shape_id));

            self.body.end(); // $done
            self.wasm_depth -= 1;
            return;
        }

        self.emit_init_fields_shape_call(fields, shape_expr);
    }

    fn emit_init_fields_shape_call(
        &mut self,
        fields: &[PureClassField],
        shape_expr: Result<u32, u32>,
    ) {
        let mark = self.save_temps();
        let this_slot = self.alloc_slot();
        if self.is_fast_reg {
            self.body.local_get(self.l_faddr);
            self.body.local_get(P_FAST_THIS);
            self.body.i64_store(3, this_slot * 8);
        } else {
            self.emit_copy_this_to_rel(this_slot);
        }
        let vals_base = self.alloc_temp_block(fields.len() as u32);
        for (i, f) in fields.iter().enumerate() {
            let slot = vals_base + i as u32;
            match f.val {
                PureFieldVal::ConstBits(bits) => {
                    self.body.local_get(self.l_faddr);
                    self.body.i64_const(bits as i64);
                    self.body.i64_store(3, slot * 8);
                }
                PureFieldVal::ConstStr(idx) => {
                    let f_str = self.mc.import_rt(crate::rt_abi::RtFn::ConstStr);
                    self.body.local_get(P_RT);
                    self.body.i32_const(self.mc.script_id as i32);
                    self.body.i32_const(idx as i32);
                    self.emit_abs_slot(slot);
                    self.body.call(f_str);
                }
            }
        }
        let f_init = self.mc.import_rt(crate::rt_abi::RtFn::InitFieldsShape);
        self.body.local_get(P_RT);
        self.emit_abs_slot(this_slot);
        match shape_expr {
            Err(shape_id) => self.body.i32_const(shape_id as i32),
            Ok(shape_idx) => {
                let f_sh = self.mc.import_rt(crate::rt_abi::RtFn::ScriptShape);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(shape_idx as i32);
                self.body.call(f_sh);
            }
        }
        self.emit_abs_slot(vals_base);
        self.body.i32_const(fields.len() as i32);
        self.body.call(f_init);
        self.emit_check_throw();
        self.restore_temps(mark);
    }
}
