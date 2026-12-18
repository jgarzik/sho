use super::*;

impl Store {
    /// without executing the module's `start` function yet.
    pub(crate) fn instantiate_unstarted(
        &mut self,
        compiled: Arc<CompiledModule>,
        imports: &Imports,
    ) -> Result<InstanceId, LinkError> {
        install_signal_handler().map_err(LinkError::Memory)?;

        // Register this module's iso-recursive type groups in the store's
        // canonical `TypeRegistry` so Phase 1 linking enforces exact Core 3.0
        // cross-module structural equivalence and subtyping.
        let store_type_ids: Vec<CanonicalTypeId> = match compiled.backing() {
            CompiledBacking::Dynamic(d) => {
                let rec_groups = d.validated.module().ensure_rec_groups();
                self.types
                    .register_rec_groups(&rec_groups)
                    .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?
            }
            CompiledBacking::Static(s) => {
                let mut ids = Vec::with_capacity(s.types.len());
                for st in s.types {
                    let ft = FuncType {
                        params: st.params.to_vec(),
                        results: st.results.to_vec(),
                    };
                    let cid = self
                        .types
                        .register_func_type(&ft)
                        .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
                    ids.push(cid);
                }
                ids
            }
        };

        // Phase 1: Validate & resolve all imports BEFORE mutating the store.
        enum PendingFuncImport {
            Existing(u32),
            NewHost(FuncType, CanonicalTypeId, CanonFuncType, HostCallback),
        }

        let mut pending_funcs: Vec<PendingFuncImport> = Vec::new();
        let mut imported_mems: Vec<u32> = Vec::new();
        let mut imported_tables: Vec<u32> = Vec::new();
        let mut imported_globals: Vec<u32> = Vec::new();
        let mut imported_tags: Vec<u32> = Vec::new();

        match compiled.backing() {
            CompiledBacking::Dynamic(d) => {
                let module = d.validated.module();
                for (imp_idx, imp) in module.imports.iter().enumerate() {
                    let Some(entry) = imports.get_entry_at(imp_idx, &imp.module, &imp.name) else {
                        return Err(LinkError::MissingImport {
                            module: imp.module.clone(),
                            name: imp.name.clone(),
                        });
                    };
                    match imp.desc {
                        ImportDesc::Func(ty_idx) => {
                            let expected_cid = store_type_ids[ty_idx as usize];
                            match entry {
                                ImportEntry::HostFunc(got_ty, cb) => {
                                    let Ok(got_cft) =
                                        self.types.resolve_standalone_func_type(got_ty)
                                    else {
                                        return Err(LinkError::ImportTypeMismatch {
                                            module: imp.module.clone(),
                                            name: imp.name.clone(),
                                        });
                                    };
                                    let expected_ft =
                                        self.types.get(expected_cid).and_then(|e| e.as_func());
                                    if expected_ft != Some(&got_cft) {
                                        return Err(LinkError::ImportTypeMismatch {
                                            module: imp.module.clone(),
                                            name: imp.name.clone(),
                                        });
                                    }
                                    // Adopt the import's canonical type ID so host functions
                                    // satisfy open `(sub (func ...))` declarations, `call_ref`,
                                    // and `call_indirect` seamlessly.
                                    pending_funcs.push(PendingFuncImport::NewHost(
                                        got_ty.clone(),
                                        expected_cid,
                                        got_cft,
                                        Arc::clone(cb),
                                    ));
                                }
                                ImportEntry::Extern(ExternVal::Func(h)) => {
                                    if h.store_id != self.id {
                                        return Err(LinkError::ImportTypeMismatch {
                                            module: imp.module.clone(),
                                            name: imp.name.clone(),
                                        });
                                    }
                                    let Some(f) = self.funcs.get(h.id as usize) else {
                                        return Err(LinkError::ImportTypeMismatch {
                                            module: imp.module.clone(),
                                            name: imp.name.clone(),
                                        });
                                    };
                                    let ok =
                                        self.types.is_subtype_id(f.canon_type_id, expected_cid)
                                            || (f.is_standalone_host
                                                && self.types.is_standalone_structural_match(
                                                    &f.canon_ty,
                                                    expected_cid,
                                                ));
                                    if !ok {
                                        return Err(LinkError::ImportTypeMismatch {
                                            module: imp.module.clone(),
                                            name: imp.name.clone(),
                                        });
                                    }
                                    pending_funcs.push(PendingFuncImport::Existing(h.id));
                                }
                                _ => {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                            }
                        }
                        ImportDesc::Memory(expected_mt) => match entry {
                            ImportEntry::Extern(ExternVal::Memory(h)) => {
                                if h.store_id != self.id {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                                let Some(m) = self.memories.get(h.id as usize) else {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                };
                                if !limits_match(
                                    m.is_64,
                                    m.mem.pages(),
                                    m.declared_max,
                                    expected_mt.limits,
                                ) {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                                imported_mems.push(h.id);
                            }
                            _ => {
                                return Err(LinkError::ImportTypeMismatch {
                                    module: imp.module.clone(),
                                    name: imp.name.clone(),
                                });
                            }
                        },
                        ImportDesc::Table(expected_tt) => match entry {
                            ImportEntry::Extern(ExternVal::Table(h)) => {
                                if h.store_id != self.id {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                                let Some(t) = self.tables.get(h.id as usize) else {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                };
                                let expected_crt = self
                                    .types
                                    .resolve_ref_type(expected_tt.elem_type, &store_type_ids)
                                    .expect("validated table import elem type");
                                if t.canon_elem_type != expected_crt
                                    || !limits_match(
                                        t.is_64,
                                        t.elems.len() as u64,
                                        t.max,
                                        expected_tt.limits,
                                    )
                                {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                                imported_tables.push(h.id);
                            }
                            _ => {
                                return Err(LinkError::ImportTypeMismatch {
                                    module: imp.module.clone(),
                                    name: imp.name.clone(),
                                });
                            }
                        },
                        ImportDesc::Global(expected_gt) => match entry {
                            ImportEntry::Extern(ExternVal::Global(h)) => {
                                if h.store_id != self.id {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                                let Some(g) = self.globals.get(h.id as usize) else {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                };
                                let expected_cvt = self
                                    .types
                                    .resolve_val_type(expected_gt.val_type, &store_type_ids)
                                    .expect("validated global import val type");
                                let type_ok = if expected_gt.mutable {
                                    g.ty.mutable && g.canon_val_type == expected_cvt
                                } else {
                                    !g.ty.mutable
                                        && self.types.is_subtype_val(g.canon_val_type, expected_cvt)
                                };
                                if !type_ok {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                                imported_globals.push(h.id);
                            }
                            _ => {
                                return Err(LinkError::ImportTypeMismatch {
                                    module: imp.module.clone(),
                                    name: imp.name.clone(),
                                });
                            }
                        },
                        ImportDesc::Tag(expected_tag) => match entry {
                            ImportEntry::Extern(ExternVal::Tag(h)) => {
                                if h.store_id != self.id {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                                let Some(t) = self.tags.get(h.id as usize) else {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                };
                                let expected_cid = store_type_ids[expected_tag.type_idx as usize];
                                let ok = t.canon_type_id == expected_cid
                                    || (t.is_standalone_host && {
                                        let host_ft = CanonFuncType {
                                            params: t.canon_params.clone(),
                                            results: Box::new([]),
                                        };
                                        self.types
                                            .is_standalone_structural_match(&host_ft, expected_cid)
                                    });
                                if !ok {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                                imported_tags.push(h.id);
                            }
                            _ => {
                                return Err(LinkError::ImportTypeMismatch {
                                    module: imp.module.clone(),
                                    name: imp.name.clone(),
                                });
                            }
                        },
                    }
                }
            }
            CompiledBacking::Static(s) => {
                for (imp_idx, imp) in s.imports.iter().enumerate() {
                    let Some(entry) = imports.get_entry_at(imp_idx, imp.module, imp.name) else {
                        return Err(LinkError::MissingImport {
                            module: imp.module.to_owned(),
                            name: imp.name.to_owned(),
                        });
                    };
                    match imp.desc {
                        crate::aot::StaticImportDesc::Func(type_idx) => {
                            let expected_cid = store_type_ids[type_idx as usize];
                            match entry {
                                ImportEntry::HostFunc(got_ty, cb) => {
                                    let Ok(got_cft) =
                                        self.types.resolve_standalone_func_type(got_ty)
                                    else {
                                        return Err(LinkError::ImportTypeMismatch {
                                            module: imp.module.to_owned(),
                                            name: imp.name.to_owned(),
                                        });
                                    };
                                    if self.types.get(expected_cid).and_then(|e| e.as_func())
                                        != Some(&got_cft)
                                    {
                                        return Err(LinkError::ImportTypeMismatch {
                                            module: imp.module.to_owned(),
                                            name: imp.name.to_owned(),
                                        });
                                    }
                                    pending_funcs.push(PendingFuncImport::NewHost(
                                        got_ty.clone(),
                                        expected_cid,
                                        got_cft,
                                        Arc::clone(cb),
                                    ));
                                }
                                ImportEntry::Extern(ExternVal::Func(h)) => {
                                    if h.store_id != self.id {
                                        return Err(LinkError::ImportTypeMismatch {
                                            module: imp.module.to_owned(),
                                            name: imp.name.to_owned(),
                                        });
                                    }
                                    let Some(f) = self.funcs.get(h.id as usize) else {
                                        return Err(LinkError::ImportTypeMismatch {
                                            module: imp.module.to_owned(),
                                            name: imp.name.to_owned(),
                                        });
                                    };
                                    let ok =
                                        self.types.is_subtype_id(f.canon_type_id, expected_cid)
                                            || (f.is_standalone_host
                                                && self.types.is_standalone_structural_match(
                                                    &f.canon_ty,
                                                    expected_cid,
                                                ));
                                    if !ok {
                                        return Err(LinkError::ImportTypeMismatch {
                                            module: imp.module.to_owned(),
                                            name: imp.name.to_owned(),
                                        });
                                    }
                                    pending_funcs.push(PendingFuncImport::Existing(h.id));
                                }
                                _ => {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.to_owned(),
                                        name: imp.name.to_owned(),
                                    });
                                }
                            }
                        }
                        crate::aot::StaticImportDesc::Memory(expected_mt) => match entry {
                            ImportEntry::Extern(ExternVal::Memory(h)) => {
                                if h.store_id != self.id {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.to_owned(),
                                        name: imp.name.to_owned(),
                                    });
                                }
                                let Some(m) = self.memories.get(h.id as usize) else {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.to_owned(),
                                        name: imp.name.to_owned(),
                                    });
                                };
                                if !limits_match(
                                    m.is_64,
                                    m.mem.pages(),
                                    m.declared_max,
                                    expected_mt.limits,
                                ) {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.to_owned(),
                                        name: imp.name.to_owned(),
                                    });
                                }
                                imported_mems.push(h.id);
                            }
                            _ => {
                                return Err(LinkError::ImportTypeMismatch {
                                    module: imp.module.to_owned(),
                                    name: imp.name.to_owned(),
                                });
                            }
                        },
                        crate::aot::StaticImportDesc::Table(expected_tt) => match entry {
                            ImportEntry::Extern(ExternVal::Table(h)) => {
                                if h.store_id != self.id {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.to_owned(),
                                        name: imp.name.to_owned(),
                                    });
                                }
                                let Some(t) = self.tables.get(h.id as usize) else {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.to_owned(),
                                        name: imp.name.to_owned(),
                                    });
                                };
                                let expected_crt = self
                                    .types
                                    .resolve_ref_type(expected_tt.elem_type, &store_type_ids)
                                    .expect("validated static table import elem type");
                                if t.canon_elem_type != expected_crt
                                    || !limits_match(
                                        t.is_64,
                                        t.elems.len() as u64,
                                        t.max,
                                        expected_tt.limits,
                                    )
                                {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.to_owned(),
                                        name: imp.name.to_owned(),
                                    });
                                }
                                imported_tables.push(h.id);
                            }
                            _ => {
                                return Err(LinkError::ImportTypeMismatch {
                                    module: imp.module.to_owned(),
                                    name: imp.name.to_owned(),
                                });
                            }
                        },
                    }
                }
            }
        }

        // Phase 2: Pre-check memory and table aggregate limits and perform ALL
        // fallible allocations (memories + table buffers) BEFORE mutating `self`
        // so Phase 3 is completely infallible.
        let mut local_table_mins: Vec<usize> = Vec::new();
        let (local_mem_types, local_table_count, local_table_min_sum) = match compiled.backing() {
            CompiledBacking::Dynamic(d) => {
                let m = d.validated.module();
                let mut sum: u32 = 0;
                local_table_mins.reserve_exact(m.tables.len());
                for td in &m.tables {
                    let min = u32::try_from(td.ty.limits.min)
                        .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
                    sum = sum
                        .checked_add(min)
                        .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
                    local_table_mins.push(min as usize);
                }
                (m.memories.as_slice(), m.tables.len(), sum)
            }
            CompiledBacking::Static(s) => {
                let mut sum: u32 = 0;
                local_table_mins.reserve_exact(s.tables.len());
                for td in s.tables {
                    let min = u32::try_from(td.ty.limits.min)
                        .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
                    sum = sum
                        .checked_add(min)
                        .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
                    local_table_mins.push(min as usize);
                }
                (s.memories, s.tables.len(), sum)
            }
        };

        if imported_mems.len() + local_mem_types.len() > self.max_memories_per_instance {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let mut new_total_mem_pages = self.total_memory_pages;
        for mt in local_mem_types {
            let min = u32::try_from(mt.limits.min)
                .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
            new_total_mem_pages = new_total_mem_pages
                .checked_add(min)
                .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
            if new_total_mem_pages > self.max_memory_pages {
                return Err(LinkError::Memory(MemoryError::LimitExceeded));
            }
        }
        let new_total_tab_elems = self
            .total_table_elements
            .checked_add(local_table_min_sum)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if new_total_tab_elems > self.max_table_elements {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }

        let mut new_table_bufs: Vec<Vec<RawVal>> = Vec::with_capacity(local_table_count);
        for min_len in local_table_mins {
            let mut elems = Vec::new();
            elems
                .try_reserve_exact(min_len)
                .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
            new_table_bufs.push(elems);
        }

        let mut new_memories: Vec<Box<MemoryEntity>> = Vec::with_capacity(local_mem_types.len());
        for mt in local_mem_types {
            let mem = LinearMemory::new_with_mode(
                mt.limits.is_64,
                mt.limits.min,
                mt.limits.max,
                self.max_memory_pages,
            )
            .map_err(LinkError::Memory)?;
            let view = MemoryView {
                base: mem.base_ptr(),
                byte_len: mem.byte_len(),
            };
            new_memories.push(Box::new(MemoryEntity {
                view,
                mem,
                is_64: mt.limits.is_64,
                declared_max: mt.limits.max,
            }));
        }

        // Phase 2b (fallible): Pre-evaluate all dynamic constant expressions
        // (globals, tables, elem segments, active elem/data offsets) BEFORE
        // mutating `self.funcs`/`self.memories`/`self.globals`/`self.tables`
        // or allocating `VmCtx`, so `GcQuotaExceeded` leaves `Store` untouched
        // with zero dangling `vmctx_ptr`s.
        let num_imported_funcs = pending_funcs.len();
        let total_module_funcs = compiled.func_ptrs().len();
        let mut predicted_func_addrs: Vec<u32> = Vec::with_capacity(total_module_funcs);
        {
            let mut next_func_addr = self.funcs.len() as u32;
            for pending in &pending_funcs {
                match pending {
                    PendingFuncImport::Existing(addr) => predicted_func_addrs.push(*addr),
                    PendingFuncImport::NewHost(..) => {
                        predicted_func_addrs.push(next_func_addr);
                        next_func_addr += 1;
                    }
                }
            }
            for _ in num_imported_funcs..total_module_funcs {
                predicted_func_addrs.push(next_func_addr);
                next_func_addr += 1;
            }
        }

        struct PreparedDynamicInits {
            global_vals: Vec<ValSlot>,
            table_inits: Vec<RawVal>,
            elem_segments: Vec<Option<Cow<'static, [RawVal]>>>,
            active_elems: Vec<(usize, u64, Vec<RawVal>)>,
            data_segments: Vec<Option<Cow<'static, [u8]>>>,
            active_data: Vec<(usize, u64, Cow<'static, [u8]>)>,
        }

        let temp_root_base = self.active_temp_roots.len();
        let prepared_dynamic: Option<PreparedDynamicInits> = match compiled.backing() {
            CompiledBacking::Dynamic(d) => {
                let module = d.validated.module();
                let mut init_global_vals: Vec<ValSlot> =
                    Vec::with_capacity(imported_globals.len() + module.globals.len());
                for &addr in &imported_globals {
                    init_global_vals.push(self.globals[addr as usize].val);
                }

                let mut predicted_table_ids: Vec<u32> =
                    Vec::with_capacity(imported_tables.len() + local_table_count);
                predicted_table_ids.extend_from_slice(&imported_tables);
                let base_table_addr = self.tables.len() as u32;
                for i in 0..local_table_count {
                    predicted_table_ids.push(base_table_addr + i as u32);
                }

                let mut predicted_memory_ids: Vec<u32> =
                    Vec::with_capacity(imported_mems.len() + new_memories.len());
                predicted_memory_ids.extend_from_slice(&imported_mems);
                let base_mem_addr = self.memories.len() as u32;
                for i in 0..new_memories.len() {
                    predicted_memory_ids.push(base_mem_addr + i as u32);
                }

                let eval_res = (|| -> Result<PreparedDynamicInits, LinkError> {
                    let mut global_vals = Vec::with_capacity(module.globals.len());
                    for g in &module.globals {
                        let val = self.eval_const_expr_with_gc_retry(
                            &g.init,
                            &init_global_vals,
                            &predicted_func_addrs,
                            &store_type_ids,
                        )?;
                        self.active_temp_roots.push(val.as_raw());
                        init_global_vals.push(val);
                        global_vals.push(val);
                    }

                    let mut table_inits = Vec::with_capacity(module.tables.len());
                    for td in &module.tables {
                        let init_val = match &td.init {
                            Some(expr) => {
                                let raw = self
                                    .eval_const_expr_with_gc_retry(
                                        expr,
                                        &init_global_vals[..imported_globals.len()],
                                        &predicted_func_addrs,
                                        &store_type_ids,
                                    )?
                                    .as_raw();
                                self.active_temp_roots.push(raw);
                                raw
                            }
                            None => RawVal::NULL_REF,
                        };
                        table_inits.push(init_val);
                    }

                    let mut elem_segments = Vec::with_capacity(module.elements.len());
                    let mut active_elems = Vec::new();
                    for seg in &module.elements {
                        let values: Vec<RawVal> = match &seg.items {
                            ElemItems::FuncIndices(idxs) => idxs
                                .iter()
                                .map(|&i| RawVal(u64::from(predicted_func_addrs[i as usize])))
                                .collect(),
                            ElemItems::Exprs(exprs) => {
                                let mut vals = Vec::with_capacity(exprs.len());
                                for e in exprs {
                                    let raw = self
                                        .eval_const_expr_with_gc_retry(
                                            e,
                                            &init_global_vals,
                                            &predicted_func_addrs,
                                            &store_type_ids,
                                        )?
                                        .as_raw();
                                    self.active_temp_roots.push(raw);
                                    vals.push(raw);
                                }
                                vals
                            }
                        };
                        match &seg.mode {
                            ElemMode::Active { table_idx, offset } => {
                                let t_idx = *table_idx as usize;
                                let t_addr = predicted_table_ids[t_idx] as usize;
                                let raw_off = self
                                    .eval_const_expr_with_gc_retry(
                                        offset,
                                        &init_global_vals,
                                        &predicted_func_addrs,
                                        &store_type_ids,
                                    )?
                                    .as_u64();
                                let is_64 = if t_idx < imported_tables.len() {
                                    self.tables[t_addr].is_64
                                } else {
                                    module.tables[t_idx - imported_tables.len()].ty.limits.is_64
                                };
                                let off = if is_64 {
                                    raw_off
                                } else {
                                    u64::from(raw_off as u32)
                                };
                                active_elems.push((t_addr, off, values));
                                elem_segments.push(None);
                            }
                            ElemMode::Passive => elem_segments.push(Some(Cow::Owned(values))),
                            ElemMode::Declarative => elem_segments.push(None),
                        }
                    }

                    let mut data_segments = Vec::with_capacity(module.data.len());
                    let mut active_data = Vec::new();
                    for seg in &module.data {
                        match &seg.mode {
                            DataMode::Active { mem_idx, offset } => {
                                let m_idx = *mem_idx as usize;
                                let m_addr = predicted_memory_ids[m_idx] as usize;
                                let raw_off = self
                                    .eval_const_expr_with_gc_retry(
                                        offset,
                                        &init_global_vals,
                                        &predicted_func_addrs,
                                        &store_type_ids,
                                    )?
                                    .as_u64();
                                let is_64 = if m_idx < imported_mems.len() {
                                    self.memories[m_addr].is_64
                                } else {
                                    new_memories[m_idx - imported_mems.len()].is_64
                                };
                                let off = if is_64 {
                                    raw_off
                                } else {
                                    u64::from(raw_off as u32)
                                };
                                active_data.push((m_addr, off, Cow::Owned(seg.data.clone())));
                                data_segments.push(None);
                            }
                            DataMode::Passive => {
                                data_segments.push(Some(Cow::Owned(seg.data.clone())));
                            }
                        }
                    }

                    Ok(PreparedDynamicInits {
                        global_vals,
                        table_inits,
                        elem_segments,
                        active_elems,
                        data_segments,
                        active_data,
                    })
                })();
                match eval_res {
                    Ok(p) => Some(p),
                    Err(e) => {
                        self.active_temp_roots.truncate(temp_root_base);
                        return Err(e);
                    }
                }
            }
            CompiledBacking::Static(_) => None,
        };

        // Phase 3 (infallible): Commit imports, memories, functions, globals,
        // tables, and `VmCtx`. Zero `?` may appear below until `self.instances.push`.
        let instance_id = self.instances.len() as u32;
        let mut func_addrs: Vec<u32> = Vec::with_capacity(total_module_funcs);
        let mut import_targets: Vec<ResolvedFunc> = Vec::with_capacity(num_imported_funcs);

        for pending in pending_funcs {
            let addr = match pending {
                PendingFuncImport::Existing(addr) => addr,
                PendingFuncImport::NewHost(ty, cid, cft, callback) => self
                    .push_func_entity_with_canon(ty, cid, cft, false, FuncKind::Host { callback }),
            };
            func_addrs.push(addr);
            let target = match &self.funcs[addr as usize].kind {
                FuncKind::Wasm {
                    entry_ptr,
                    clif_entry_ptr,
                    vmctx,
                    mem0_base,
                } => ResolvedFunc {
                    entry_ptr: *entry_ptr,
                    vmctx: *vmctx,
                    mem0_base: *mem0_base,
                    func_addr: u64::from(addr),
                    clif_entry_ptr: *clif_entry_ptr,
                },
                FuncKind::Host { .. } => ResolvedFunc {
                    entry_ptr: ptr::null(),
                    vmctx: ptr::null_mut(),
                    mem0_base: ptr::null_mut(),
                    func_addr: u64::from(addr),
                    clif_entry_ptr: ptr::null(),
                },
            };
            import_targets.push(target);
        }

        // Commit local memories and build per-instance `memory_ids` + `memory_ptrs`.
        let mut memory_ids: Vec<u32> = Vec::with_capacity(imported_mems.len() + new_memories.len());
        memory_ids.extend_from_slice(&imported_mems);
        for entity in new_memories {
            let slab_start = entity.mem.base_ptr() as u64;
            let slab_end = slab_start.saturating_add(entity.mem.slab_len() as u64);
            let addr = self.memories.len() as u32;
            self.memories.push(entity);
            self.mem_slabs.push(MemSlab {
                start: slab_start,
                end: slab_end,
            });
            memory_ids.push(addr);
        }
        self.total_memory_pages = new_total_mem_pages;

        let mut memory_ptrs: Vec<*mut MemoryView> = Vec::with_capacity(memory_ids.len());
        for &addr in &memory_ids {
            let view_ptr: *mut MemoryView = &raw mut self.memories[addr as usize].view;
            memory_ptrs.push(view_ptr);
        }
        let mem0_base = memory_ids.first().map_or(ptr::null_mut(), |&addr| {
            self.memories[addr as usize].view.base
        });

        // Allocate VmCtx box now so local FuncEntities can record its stable pointer.
        let mut vmctx = Box::new(VmCtx {
            store_rt: &raw mut *self.store_rt,
            helpers: &raw const RUNTIME_HELPERS,
            memories: ptr::null(),
            globals: ptr::null(),
            func_addrs: ptr::null(),
            import_targets: ptr::null(),
            mem0_base,
            instance_id,
            tables: ptr::null(),
            type_ids: ptr::null(),
        });
        let vmctx_ptr: *mut VmCtx = &raw mut *vmctx;

        // Register all locally defined functions in `self.funcs`.
        let func_ptrs = compiled.func_ptrs();
        let clif_deltas = compiled.clif_deltas();
        for (local_idx, &entry_ptr) in func_ptrs.iter().enumerate().skip(num_imported_funcs) {
            let mod_type_idx = match compiled.backing() {
                CompiledBacking::Dynamic(d) => d.validated.func_types()[local_idx],
                CompiledBacking::Static(s) => s.func_types[local_idx],
            };
            let cid = store_type_ids[mod_type_idx as usize];
            let canon_ty = self
                .types
                .get(cid)
                .and_then(|e| e.as_func())
                .expect("validated local func type")
                .clone();
            let (params, results) = compiled
                .func_type_slices(local_idx as u32)
                .expect("validated local func type");
            let clif_delta = clif_deltas.get(local_idx).copied().unwrap_or(0);
            let clif_entry_ptr = if clif_delta == 0 {
                ptr::null()
            } else {
                entry_ptr.wrapping_offset(clif_delta as isize)
            };
            let addr = self.push_func_entity_with_canon(
                FuncType {
                    params: params.to_vec(),
                    results: results.to_vec(),
                },
                cid,
                canon_ty,
                false,
                FuncKind::Wasm {
                    entry_ptr,
                    clif_entry_ptr,
                    vmctx: vmctx_ptr,
                    mem0_base,
                },
            );
            func_addrs.push(addr);
        }

        // Register this module's code arena in `self.code_ranges` (deduped).
        let traps = compiled.traps();
        let code_range = CodeRange {
            start: compiled.arena().base() as u64,
            end: compiled.arena().end() as u64,
            trap_table: if traps.is_empty() {
                ptr::null()
            } else {
                traps.as_ptr()
            },
            trap_count: traps.len(),
            fuel_in_r13: u8::from(compiled.fuel_in_r13()),
            _pad: [0; 7],
        };
        if !self.code_ranges.contains(&code_range) {
            self.code_ranges.push(code_range);
        }

        // Commit pre-evaluated globals, allocate local tables, and attach segments.
        debug_assert_eq!(func_addrs, predicted_func_addrs);
        let mut global_ids: Vec<u32> = Vec::with_capacity(imported_globals.len() + 8);
        global_ids.extend_from_slice(&imported_globals);

        let mut table_ids: Vec<u32> = Vec::with_capacity(imported_tables.len() + local_table_count);
        table_ids.extend_from_slice(&imported_tables);
        let mut tag_ids: Vec<u32> = Vec::with_capacity(imported_tags.len() + 4);
        tag_ids.extend_from_slice(&imported_tags);

        let mut active_elems_to_apply: Vec<(usize, u64, Vec<RawVal>)> = Vec::new();
        let mut active_data_to_apply: Vec<(usize, u64, Cow<'static, [u8]>)> = Vec::new();
        let elem_segments: Vec<Option<Cow<'static, [RawVal]>>>;
        let data_segments: Vec<Option<Cow<'static, [u8]>>>;
        let max_params: usize;
        let max_results: usize;

        let mut new_table_bufs = new_table_bufs.into_iter();
        match compiled.backing() {
            CompiledBacking::Dynamic(d) => {
                let module = d.validated.module();
                let prepared = prepared_dynamic.expect("prepared dynamic inits");

                for (g, val) in module.globals.iter().zip(prepared.global_vals) {
                    let canon_val_type = self
                        .types
                        .resolve_val_type(g.ty.val_type, &store_type_ids)
                        .expect("validated global val type");
                    let addr = self.globals.len() as u32;
                    self.globals.push(Box::new(GlobalEntity {
                        val,
                        ty: g.ty,
                        canon_val_type,
                    }));
                    global_ids.push(addr);
                }

                type TagParamPair = (Arc<[ValType]>, Box<[CanonValType]>);
                let mut shared_tag_params: HashMap<u32, TagParamPair> = HashMap::new();
                for tt in &module.tags {
                    let (params, canon_params) = shared_tag_params
                        .entry(tt.type_idx)
                        .or_insert_with(|| {
                            let cid = store_type_ids[tt.type_idx as usize];
                            let cparams = self
                                .types
                                .get(cid)
                                .and_then(|e| e.as_func())
                                .expect("validated tag is func")
                                .params
                                .clone();
                            let vparams = Arc::from(
                                module
                                    .func_type(tt.type_idx)
                                    .expect("validated tag is func")
                                    .params
                                    .clone()
                                    .into_boxed_slice(),
                            );
                            (vparams, cparams)
                        })
                        .clone();
                    let canon_type_id = store_type_ids[tt.type_idx as usize];
                    let addr = self.tags.len() as u32;
                    self.tags.push(TagEntity {
                        canon_type_id,
                        is_standalone_host: false,
                        params,
                        canon_params,
                    });
                    tag_ids.push(addr);
                }

                for (td, init_val) in module.tables.iter().zip(prepared.table_inits) {
                    let canon_elem_type = self
                        .types
                        .resolve_ref_type(td.ty.elem_type, &store_type_ids)
                        .expect("validated table elem type");
                    let len = td.ty.limits.min as usize;
                    let mut elems = new_table_bufs
                        .next()
                        .expect("pre-allocated local table buffer");
                    elems.resize(len, init_val);
                    let addr = self.tables.len() as u32;
                    self.tables.push(Table::new(
                        td.ty.elem_type,
                        canon_elem_type,
                        td.ty.limits.is_64,
                        td.ty.limits.max,
                        elems,
                    ));
                    table_ids.push(addr);
                }
                self.total_table_elements = new_total_tab_elems;

                active_elems_to_apply = prepared.active_elems;
                elem_segments = prepared.elem_segments;
                active_data_to_apply = prepared.active_data;
                data_segments = prepared.data_segments;
                // All pre-evaluated GC objects are now rooted in globals/tables/elem_segments.
                self.active_temp_roots.truncate(temp_root_base);

                let max_struct_fields = module
                    .types
                    .iter()
                    .filter_map(|t| t.as_struct().map(|st| st.fields.len()))
                    .max()
                    .unwrap_or(0);
                let max_array_fixed = module
                    .codes
                    .iter()
                    .enumerate()
                    .flat_map(|(local_i, b)| {
                        let max_s = d.validated.func_layouts()[local_i].max_stack();
                        b.body.iter().filter_map(move |i| match *i {
                            Instr::Gc(GcInstr::ArrayNewFixed { len, .. }) => {
                                Some((len as usize).min(max_s))
                            }
                            _ => None,
                        })
                    })
                    .max()
                    .unwrap_or(0);
                max_params = module
                    .types
                    .iter()
                    .filter_map(|t| t.as_func().map(|ft| ft.params.len()))
                    .max()
                    .unwrap_or(0)
                    .max(max_struct_fields)
                    .max(max_array_fixed)
                    .max(6);
                max_results = module
                    .types
                    .iter()
                    .filter_map(|t| t.as_func().map(|ft| ft.results.len()))
                    .max()
                    .unwrap_or(0)
                    .max(4);
            }
            CompiledBacking::Static(s) => {
                let is_identity_funcs = func_addrs.iter().enumerate().all(|(i, &a)| a == i as u32);
                let remap_funcref = |raw: RawVal| -> RawVal {
                    if raw.is_null_ref() || is_identity_funcs {
                        raw
                    } else {
                        RawVal(u64::from(func_addrs[raw.as_u64() as usize]))
                    }
                };

                for g in s.globals {
                    let val = if g.val_type == ValType::FUNCREF {
                        ValSlot::from_raw(remap_funcref(g.init.as_raw()))
                    } else {
                        g.init
                    };
                    let canon_val_type = self
                        .types
                        .resolve_val_type(g.val_type, &store_type_ids)
                        .expect("static global val type");
                    let addr = self.globals.len() as u32;
                    self.globals.push(Box::new(GlobalEntity {
                        val,
                        ty: GlobalType {
                            val_type: g.val_type,
                            mutable: g.mutable,
                        },
                        canon_val_type,
                    }));
                    global_ids.push(addr);
                }

                type TagParamPair = (Arc<[ValType]>, Box<[CanonValType]>);
                let mut shared_tag_params: HashMap<u32, TagParamPair> = HashMap::new();
                for &ty_idx in s.tags {
                    let (params, canon_params) = shared_tag_params
                        .entry(ty_idx)
                        .or_insert_with(|| {
                            let cid = store_type_ids[ty_idx as usize];
                            let cparams = self
                                .types
                                .get(cid)
                                .and_then(|e| e.as_func())
                                .expect("static tag is func")
                                .params
                                .clone();
                            (Arc::from(s.types[ty_idx as usize].params), cparams)
                        })
                        .clone();
                    let canon_type_id = store_type_ids[ty_idx as usize];
                    let addr = self.tags.len() as u32;
                    self.tags.push(TagEntity {
                        canon_type_id,
                        is_standalone_host: false,
                        params,
                        canon_params,
                    });
                    tag_ids.push(addr);
                }

                for td in s.tables {
                    let init_val = if td.ty.elem_type == RefType::FUNCREF {
                        remap_funcref(td.init)
                    } else {
                        td.init
                    };
                    let canon_elem_type = self
                        .types
                        .resolve_ref_type(td.ty.elem_type, &store_type_ids)
                        .expect("static table elem type");
                    let len = td.ty.limits.min as usize;
                    let mut elems = new_table_bufs
                        .next()
                        .expect("pre-allocated local table buffer");
                    elems.resize(len, init_val);
                    let addr = self.tables.len() as u32;
                    self.tables.push(Table::new(
                        td.ty.elem_type,
                        canon_elem_type,
                        td.ty.limits.is_64,
                        td.ty.limits.max,
                        elems,
                    ));
                    table_ids.push(addr);
                }
                self.total_table_elements = new_total_tab_elems;

                for seg in s.active_elems {
                    let t_addr = table_ids[seg.table_idx as usize] as usize;
                    let is_func = self.tables[t_addr].elem_type == RefType::FUNCREF;
                    let values: Vec<RawVal> = if is_func && !is_identity_funcs {
                        seg.values.iter().map(|&v| remap_funcref(v)).collect()
                    } else {
                        seg.values.to_vec()
                    };
                    active_elems_to_apply.push((t_addr, seg.offset, values));
                }
                elem_segments = s
                    .passive_elems
                    .iter()
                    .map(|opt| {
                        opt.map(|vals| {
                            if is_identity_funcs {
                                Cow::Borrowed(vals)
                            } else {
                                Cow::Owned(vals.iter().map(|&v| remap_funcref(v)).collect())
                            }
                        })
                    })
                    .collect();

                for seg in s.active_data {
                    let m_addr = memory_ids[seg.mem_idx as usize] as usize;
                    active_data_to_apply.push((
                        m_addr,
                        seg.offset,
                        Cow::Borrowed(s.data_slice(seg.range)),
                    ));
                }
                data_segments = s
                    .passive_data
                    .iter()
                    .map(|opt| opt.map(|r| Cow::Borrowed(s.data_slice(r))))
                    .collect();

                max_params = s.max_params;
                max_results = s.max_results;
            }
        }

        if self.call_args.len() < max_params {
            self.call_args.resize(max_params, ValSlot::ZERO);
        }
        if self.call_rets.len() < max_results {
            self.call_rets.resize(max_results, ValSlot::ZERO);
        }

        let mut global_ptrs: Vec<*mut ValSlot> = Vec::with_capacity(global_ids.len());
        for &addr in &global_ids {
            let val_ptr: *mut ValSlot = &raw mut self.globals[addr as usize].val;
            global_ptrs.push(val_ptr);
        }

        let mut table_ptrs: Vec<*const TableView> = Vec::with_capacity(table_ids.len());
        for &addr in &table_ids {
            let view_ptr: *const TableView = &raw const *self.tables[addr as usize].view;
            table_ptrs.push(view_ptr);
        }

        let type_ids: Box<[u32]> = store_type_ids.iter().map(|cid| cid.as_u32()).collect();

        let memory_ptrs = memory_ptrs.into_boxed_slice();
        let global_ptrs = global_ptrs.into_boxed_slice();
        let table_ptrs = table_ptrs.into_boxed_slice();
        let func_addrs = func_addrs.into_boxed_slice();
        let import_targets = import_targets.into_boxed_slice();

        vmctx.memories = memory_ptrs.as_ptr();
        vmctx.globals = global_ptrs.as_ptr();
        vmctx.tables = table_ptrs.as_ptr();
        vmctx.type_ids = type_ids.as_ptr();
        vmctx.func_addrs = func_addrs.as_ptr();
        vmctx.import_targets = import_targets.as_ptr();

        self.instances.push(InstanceState {
            compiled,
            memory_ids: memory_ids.into_boxed_slice(),
            _memory_ptrs: memory_ptrs,
            table_ids: table_ids.into_boxed_slice(),
            _table_ptrs: table_ptrs,
            store_type_ids: type_ids,
            global_ids: global_ids.into_boxed_slice(),
            _global_ptrs: global_ptrs,
            tag_ids: tag_ids.into_boxed_slice(),
            func_addrs,
            _import_targets: import_targets,
            data_segments,
            elem_segments,
            ctx: vmctx,
            start_executed: false,
        });

        // Synchronize cached raw pointers immediately after Phase 3 commit so an
        // OOB trap in Phase 4/5 never leaves dangling `store_rt`/`trap_frame` pointers.
        self.sync_runtime_pointers();

        // Phase 4: Apply active element segments in spec order.
        for (t_addr, off, values) in active_elems_to_apply {
            apply_active_elem(&mut self.tables[t_addr], off, &values)?;
        }

        // Phase 5: Apply active data segments in spec order.
        for (m_addr, off, data) in active_data_to_apply {
            apply_active_data(&mut self.memories[m_addr].mem, off, &data)?;
        }

        Ok(InstanceId {
            store_id: self.id,
            id: instance_id,
        })
    }

    pub(super) fn eval_const_expr_with_gc_retry(
        &mut self,
        instrs: &[Instr],
        globals: &[ValSlot],
        func_addrs: &[u32],
        store_type_ids: &[CanonicalTypeId],
    ) -> Result<ValSlot, LinkError> {
        match eval_const_expr_gc(
            instrs,
            globals,
            func_addrs,
            store_type_ids,
            &self.types,
            &mut self.gc,
        ) {
            Ok(v) => Ok(v),
            Err(LinkError::GcQuotaExceeded) => {
                self.collect_gc();
                eval_const_expr_gc(
                    instrs,
                    globals,
                    func_addrs,
                    store_type_ids,
                    &self.types,
                    &mut self.gc,
                )
            }
            Err(e) => Err(e),
        }
    }
}

#[inline]
pub(super) fn limits_match(
    actual_is_64: bool,
    actual_min: u64,
    actual_max: Option<u64>,
    expected: Limits,
) -> bool {
    if actual_is_64 != expected.is_64 || actual_min < expected.min {
        return false;
    }
    match (actual_max, expected.max) {
        (_, None) => true,
        (Some(a), Some(e)) => a <= e,
        (None, Some(_)) => false,
    }
}

pub(super) fn apply_active_elem(
    tab: &mut Table,
    off: u64,
    values: &[RawVal],
) -> Result<(), LinkError> {
    let off = usize::try_from(off).map_err(|_| LinkError::Trap(Trap::UndefinedElement))?;
    let end = off
        .checked_add(values.len())
        .ok_or(LinkError::Trap(Trap::UndefinedElement))?;
    if end > tab.elems.len() {
        return Err(LinkError::Trap(Trap::UndefinedElement));
    }
    tab.elems[off..end].copy_from_slice(values);
    Ok(())
}

pub(super) fn apply_active_data(
    mem: &mut LinearMemory,
    off: u64,
    data: &[u8],
) -> Result<(), LinkError> {
    let off = usize::try_from(off).map_err(|_| LinkError::Trap(Trap::MemoryOutOfBounds))?;
    let end = off
        .checked_add(data.len())
        .ok_or(LinkError::Trap(Trap::MemoryOutOfBounds))?;
    if end > mem.byte_len() {
        return Err(LinkError::Trap(Trap::MemoryOutOfBounds));
    }
    mem.as_mut_slice()[off..end].copy_from_slice(data);
    Ok(())
}

/// Validates Core 3.0 limits invariants for standalone host-allocated memories.
pub(super) fn validate_memory_limits(limits: Limits) -> Result<(), LinkError> {
    let max_pages = if limits.is_64 {
        MAX_MEM64_PAGES
    } else {
        u64::from(MAX_MEM32_PAGES)
    };
    if limits.min > max_pages {
        return Err(LinkError::Memory(MemoryError::LimitExceeded));
    }
    if let Some(max) = limits.max
        && (max < limits.min || max > max_pages)
    {
        return Err(LinkError::Memory(MemoryError::LimitExceeded));
    }
    Ok(())
}

/// Validates Core 3.0 limits invariants for standalone host-allocated tables.
pub(super) fn validate_table_limits(limits: Limits) -> Result<(), LinkError> {
    let max_elems = if limits.is_64 {
        u64::MAX
    } else {
        u64::from(u32::MAX)
    };
    if limits.min > max_elems {
        return Err(LinkError::Memory(MemoryError::LimitExceeded));
    }
    if let Some(max) = limits.max
        && (max < limits.min || max > max_elems)
    {
        return Err(LinkError::Memory(MemoryError::LimitExceeded));
    }
    Ok(())
}

/// Default initial ABI slot for a canonical storage type (`0` for numeric/v128/packed,
/// `RawVal::NULL_REF` for nullable references).
#[inline]
pub(super) fn default_slot_for_storage(storage: CanonStorageType) -> ValSlot {
    match storage {
        CanonStorageType::Val(CanonValType::Ref(_)) => ValSlot::from_raw(RawVal::NULL_REF),
        _ => ValSlot::ZERO,
    }
}

#[inline]
pub(super) fn pop_u32(stack: &mut Vec<ValSlot>) -> u32 {
    stack.pop().expect("validated const expr stack").lo as u32
}

#[inline]
pub(super) fn pop_u64(stack: &mut Vec<ValSlot>) -> u64 {
    stack.pop().expect("validated const expr stack").lo
}

pub(super) fn eval_const_expr_inner(
    instrs: &[Instr],
    globals: &[ValSlot],
    func_addrs: &[u32],
    mut gc_ctx: Option<(&[CanonicalTypeId], &TypeRegistry, &mut GcHeap)>,
) -> Result<ValSlot, LinkError> {
    let mut stack: Vec<ValSlot> = Vec::new();
    for instr in instrs {
        match *instr {
            Instr::I32Const(v) => stack.push(ValSlot::new(u64::from(v as u32), 0)),
            Instr::I64Const(v) => stack.push(ValSlot::new(v as u64, 0)),
            Instr::F32Const(v) => stack.push(ValSlot::new(u64::from(v.to_bits()), 0)),
            Instr::F64Const(v) => stack.push(ValSlot::new(v.to_bits(), 0)),
            Instr::Simd(SimdInstr::V128Const(v)) => stack.push(ValSlot::from_u128(v)),
            Instr::RefNull(_) => stack.push(ValSlot::from_raw(RawVal::NULL_REF)),
            Instr::RefFunc(idx) => stack.push(ValSlot::new(u64::from(func_addrs[idx as usize]), 0)),
            Instr::GlobalGet(idx) => stack.push(globals[idx as usize]),
            Instr::I32Add => {
                let b = pop_u32(&mut stack);
                let a = pop_u32(&mut stack);
                stack.push(ValSlot::new(u64::from(a.wrapping_add(b)), 0));
            }
            Instr::I32Sub => {
                let b = pop_u32(&mut stack);
                let a = pop_u32(&mut stack);
                stack.push(ValSlot::new(u64::from(a.wrapping_sub(b)), 0));
            }
            Instr::I32Mul => {
                let b = pop_u32(&mut stack);
                let a = pop_u32(&mut stack);
                stack.push(ValSlot::new(u64::from(a.wrapping_mul(b)), 0));
            }
            Instr::I64Add => {
                let b = pop_u64(&mut stack);
                let a = pop_u64(&mut stack);
                stack.push(ValSlot::new(a.wrapping_add(b), 0));
            }
            Instr::I64Sub => {
                let b = pop_u64(&mut stack);
                let a = pop_u64(&mut stack);
                stack.push(ValSlot::new(a.wrapping_sub(b), 0));
            }
            Instr::I64Mul => {
                let b = pop_u64(&mut stack);
                let a = pop_u64(&mut stack);
                stack.push(ValSlot::new(a.wrapping_mul(b), 0));
            }
            Instr::Gc(GcInstr::RefI31) => {
                let v = pop_u32(&mut stack) as i32;
                stack.push(ValSlot::from_raw(encode_i31(v)));
            }
            Instr::Gc(GcInstr::StructNew(type_idx)) => {
                let (store_type_ids, types, gc) =
                    gc_ctx.as_mut().expect("GC const expr requires GC heap");
                let cid = store_type_ids[type_idx as usize];
                let st = types
                    .get(cid)
                    .and_then(|e| e.as_struct())
                    .expect("validated struct type");
                let n = st.fields.len();
                gc.check_quota(GcHeap::struct_bytes(n))
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                let start = stack.len() - n;
                let fields: Box<[ValSlot]> = stack.drain(start..).collect();
                let raw = gc
                    .alloc_struct(cid, fields)
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                stack.push(ValSlot::from_raw(raw));
            }
            Instr::Gc(GcInstr::StructNewDefault(type_idx)) => {
                let (store_type_ids, types, gc) =
                    gc_ctx.as_mut().expect("GC const expr requires GC heap");
                let cid = store_type_ids[type_idx as usize];
                let st = types
                    .get(cid)
                    .and_then(|e| e.as_struct())
                    .expect("validated struct type");
                gc.check_quota(GcHeap::struct_bytes(st.fields.len()))
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                let fields: Box<[ValSlot]> = st
                    .fields
                    .iter()
                    .map(|f| default_slot_for_storage(f.storage))
                    .collect();
                let raw = gc
                    .alloc_struct(cid, fields)
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                stack.push(ValSlot::from_raw(raw));
            }
            Instr::Gc(GcInstr::ArrayNew(type_idx)) => {
                let (store_type_ids, types, gc) =
                    gc_ctx.as_mut().expect("GC const expr requires GC heap");
                let cid = store_type_ids[type_idx as usize];
                let at = types
                    .get(cid)
                    .and_then(|e| e.as_array())
                    .expect("validated array type");
                let len = pop_u32(&mut stack) as usize;
                let init = stack.pop().expect("validated const expr stack");
                gc.check_quota(GcHeap::array_bytes(at.element.storage, len))
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                let trace_refs = storage_may_hold_gc_ref(types, at.element.storage);
                let data = GcArrayData::new_filled(at.element.storage, len, init, trace_refs)
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                let raw = gc
                    .alloc_array(cid, data)
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                stack.push(ValSlot::from_raw(raw));
            }
            Instr::Gc(GcInstr::ArrayNewDefault(type_idx)) => {
                let (store_type_ids, types, gc) =
                    gc_ctx.as_mut().expect("GC const expr requires GC heap");
                let cid = store_type_ids[type_idx as usize];
                let at = types
                    .get(cid)
                    .and_then(|e| e.as_array())
                    .expect("validated array type");
                let len = pop_u32(&mut stack) as usize;
                gc.check_quota(GcHeap::array_bytes(at.element.storage, len))
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                let init = default_slot_for_storage(at.element.storage);
                let trace_refs = storage_may_hold_gc_ref(types, at.element.storage);
                let data = GcArrayData::new_filled(at.element.storage, len, init, trace_refs)
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                let raw = gc
                    .alloc_array(cid, data)
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                stack.push(ValSlot::from_raw(raw));
            }
            Instr::Gc(GcInstr::ArrayNewFixed { type_idx, len }) => {
                let (store_type_ids, types, gc) =
                    gc_ctx.as_mut().expect("GC const expr requires GC heap");
                let cid = store_type_ids[type_idx as usize];
                let at = types
                    .get(cid)
                    .and_then(|e| e.as_array())
                    .expect("validated array type");
                let n = len as usize;
                gc.check_quota(GcHeap::array_bytes(at.element.storage, n))
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                let start = stack.len() - n;
                let trace_refs = storage_may_hold_gc_ref(types, at.element.storage);
                let mut data =
                    GcArrayData::new_filled(at.element.storage, n, ValSlot::ZERO, trace_refs)
                        .map_err(|_| LinkError::GcQuotaExceeded)?;
                for (i, slot) in stack.drain(start..).enumerate() {
                    data.set_slot(i, slot);
                }
                let raw = gc
                    .alloc_array(cid, data)
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                stack.push(ValSlot::from_raw(raw));
            }
            Instr::Gc(GcInstr::AnyConvertExtern | GcInstr::ExternConvertAny) => {
                // Tagged single-word representation is lossless across any <-> extern.
            }
            Instr::End => break,
            _ => unreachable!("validated const expr"),
        }
    }
    Ok(stack.pop().unwrap_or(ValSlot::ZERO))
}

/// Evaluates a validated Core 3.0 constant expression (including WasmGC
/// `ref.i31`, `struct.new*`, `array.new*`, `any.convert_extern`,
/// `extern.convert_any`) into a 16-byte [`ValSlot`].
pub(super) fn eval_const_expr_gc(
    instrs: &[Instr],
    globals: &[ValSlot],
    func_addrs: &[u32],
    store_type_ids: &[CanonicalTypeId],
    types: &TypeRegistry,
    gc: &mut GcHeap,
) -> Result<ValSlot, LinkError> {
    eval_const_expr_inner(
        instrs,
        globals,
        func_addrs,
        Some((store_type_ids, types, gc)),
    )
}

/// Evaluates a compile-time constant expression without GC heap allocation
/// (used by build-time AOT folding in [`crate::aot`]).
pub(crate) fn eval_const_expr_slot(
    instrs: &[Instr],
    globals: &[ValSlot],
    func_addrs: &[u32],
) -> ValSlot {
    eval_const_expr_inner(instrs, globals, func_addrs, None)
        .expect("non-GC const expr cannot fail quota")
}
