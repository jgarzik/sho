//! Class expression and declaration lowering (Phase A/B/C static/instance
//! fields, private names/brands, computed keys, and static initialization blocks).

use crate::ast::{
    CallArg, ClassElem, ClassElemKind, ClassNode, Expr, FuncNode, Pattern, PropKey, Stmt,
};
use crate::error::CompileResult;

use super::super::{FuncCompiler, P_RT};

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
            true,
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
