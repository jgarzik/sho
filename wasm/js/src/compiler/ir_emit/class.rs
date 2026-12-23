//! Class expression and declaration lowering (Phase A/B/C static/instance
//! fields, private names/brands, computed keys, and static initialization blocks).

use crate::ast::{
    ArrayElem, AssignTarget, CallArg, ClassElem, ClassElemKind, ClassNode, ExportDefaultKind, Expr,
    ForEachLeft, ForInit, FuncNode, MemberProp, ObjProp, Pattern, PropKey, Stmt,
};
use crate::error::CompileResult;
use crate::fxhash::FxHashSet as HashSet;

use super::super::capture::{collect_captures_in_expr, expr_has_direct_eval};
use super::super::{
    ABRUPT_NORMAL, ABRUPT_THROW, CtrlTarget, EnvVarInfo, FuncCompileFlags, FuncCompiler,
    ModuleCompiler, P_ENV, P_RT, PendingFuncMeta,
};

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
                if expr_uses_new_target(left) {
                    return true;
                }
                expr = right;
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

        let needs_instance_init = has_instance_brand || has_instance_fields;

        let mut scope_vars: Vec<(String, bool)> = Vec::new();
        if has_super {
            scope_vars.push(("$super".to_owned(), true));
        }
        if let Some(name) = &class.name {
            scope_vars.push((name.clone(), true));
        }
        scope_vars.push(("\0init_fields".to_owned(), false));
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
        let undef_slot = self.alloc_slot();
        self.emit_store_undefined(undef_slot);
        self.emit_var_init("\0init_fields", undef_slot)?;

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
        let ctor_idx = self.mc.compile_nested_function_full(
            ctor_node,
            &env_snap,
            &direct_snap,
            true,
            false,
            false,
            !has_super && needs_instance_init,
            has_super,
            None,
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
}
