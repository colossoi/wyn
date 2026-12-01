//! Incrementally build the physical execution plan, including graph feedback.
use super::*;
use crate::binding_layout::extract_storage_binding;
use crate::egglog::analysis::Liveness;
use crate::egglog::bindings::Bindings;
use crate::egglog::cost::{CollectiveWork, CostModel};
use crate::egglog::dataflow::ir::Code;
use crate::egglog::graph::{CollectiveInput, Graph};
use crate::egglog::{host, planning, representation, timing, InterfacesPrepared, Program};
use crate::host::ScalarExpr;
use crate::ssa::layout::{storage_elem_stride, storage_value_type};
use crate::tlc::DefMeta;
use crate::types::{self, TypeExt, TypeName};
use crate::StableMap;
use egglog_engine::sort::Z;
use egglog_engine::{RawValues, Write};

#[derive(Default)]
pub(in crate::egglog) struct Planner {
    plan: ExecutionPlan,
}

impl Planner {
    pub(in crate::egglog) fn build(
        program: &mut Program<'_, InterfacesPrepared>,
        live: &Liveness,
        speculate: LookupSet<Value>,
    ) -> Result<ExecutionPlan> {
        let _timing = timing::span("physical execution planning");
        planning::validate_execution(Query(&program.graph))?;
        let selection = timing::span("Rust dispatch selection");
        let mut planner = Self::default();
        let states = prepare_reducer_states(&mut program.graph)?;
        planner.plan_dispatches(Query(&program.graph), &states)?;
        drop(states);
        drop(selection);
        {
            let _policies = timing::span("egglog dispatch policies");
            planner.plan_dispatch_policies(&mut program.graph)?;
        }
        let _readout = timing::span("Rust execution plan readout");
        let query = Query(&program.graph);
        planner.apply_workgroup_widths(query)?;
        planner.plan_kernels(query)?;
        planner.plan_storage_shapes(query)?;
        planner.plan_states(query)?;
        planner.plan_collectives(query, program.costs)?;
        planner.read_scheduling_facts(query, speculate)?;
        planner.plan_regions(program, live)?;
        Ok(planner.into_inner())
    }

    pub(in crate::egglog) fn into_inner(self) -> ExecutionPlan {
        self.plan
    }

    fn plan_dispatch_policies(&self, graph: &mut Graph) -> Result<()> {
        graph.update(|mut sink| {
            for &operation in self.plan.dispatches.keys() {
                sink.add("SelectedDispatch", operation)?;
            }
            Ok(())
        })?;
        graph.parse_and_run_program(
            None,
            "(run-schedule (saturate execution-features) (saturate execution-atomics))",
        )?;
        planning::work::solve(graph)?;
        self.plan_workgroup_storage(graph)?;
        graph.parse_and_run_program(
            None,
            "(run-schedule (saturate execution-policy) (saturate execution-select))",
        )?;
        Ok(())
    }

    fn plan_workgroup_storage(&self, graph: &mut Graph) -> Result<()> {
        let mut workgroup_bytes = LookupMap::<_, i64>::default();
        Query(graph).for_each("WorkgroupStorageRequest", |row| {
            let bytes = i64::try_from(&*graph.value_to_base::<Z>(row[3])).unwrap_or(i64::MAX);
            let total = workgroup_bytes.entry(row[0]).or_default();
            *total = total.saturating_add(bytes);
            Ok(())
        })?;
        if !workgroup_bytes.is_empty() {
            graph.update(|mut sink| {
                for (operation, bytes) in workgroup_bytes {
                    sink.set("WorkgroupStorageBytes", operation, bytes)?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn apply_workgroup_widths(&mut self, query: Query<'_>) -> Result<()> {
        query.for_function("WorkgroupMapWidth", |keys, width| {
            let dispatch = self
                .plan
                .dispatches
                .get_mut(&keys[0])
                .ok_or_else(|| error("workgroup scan has no dispatch"))?;
            dispatch.width = u32::try_from(query.value_to_base::<i64>(width))
                .ok()
                .and_then(NonZeroU32::new)
                .ok_or_else(|| error("invalid workgroup map width"))?;
            dispatch.local_size = (dispatch.width.get(), 1, 1);
            Ok(())
        })?;
        Ok(())
    }

    fn plan_collectives(&mut self, query: Query<'_>, costs: CostModel) -> Result<()> {
        for (&operation, dispatch) in &self.plan.dispatches {
            if let Some(collective) =
                collective(query, operation, *dispatch, costs, &self.plan.reducer_states)?
            {
                self.plan.collectives.insert(operation, collective);
            }
        }
        Ok(())
    }

    fn read_scheduling_facts(&mut self, query: Query<'_>, speculate: LookupSet<Value>) -> Result<()> {
        let mut reuse = LookupMap::<_, Vec<_>>::new();
        query.for_each("CanReuse", |row| {
            reuse.entry(row[0]).or_default().push(row[1]);
            Ok(())
        })?;
        self.plan.reuse = reuse
            .into_iter()
            .map(|(output, candidates)| (output, StorageReuse::Candidates(candidates)))
            .collect();
        self.plan.atomic_arrays = relation_keys(query, "AtomicAccumulatorArray", 2)?;
        for relation in ["OperationRead", "OperationWrite", "OperationTrap"] {
            query.for_each(relation, |row| {
                self.plan.observable.insert(row[0]);
                Ok(())
            })?;
        }
        self.plan.speculation = speculate;
        for (table, names) in [
            ("OperationUse", &mut self.plan.inputs),
            ("RegionCapture", &mut self.plan.captures),
        ] {
            query.for_each(table, |row| {
                if let Some(name) = query.value_name(row[1])? {
                    names.entry(row[0]).or_default().push(name);
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn plan_kernels(&mut self, query: Query<'_>) -> Result<()> {
        for (&operation, dispatch) in &self.plan.dispatches {
            if dispatch.groups.is_none() {
                self.plan.launches.insert(
                    operation,
                    Launch::read(query, operation, query.column_scan(operation)?)?,
                );
            }
        }
        query.for_function("WorkgroupMap", |keys, flag| {
            if query.value_to_base::<bool>(flag) {
                self.plan.workgroups.entry(keys[0]).or_default().per_map_element = true;
            }
            Ok(())
        })?;
        for (table, flag) in [
            (
                "WorkgroupCollective",
                (|plan: &mut Workgroup| &mut plan.collective) as fn(&mut Workgroup) -> &mut bool,
            ),
            ("WorkgroupLoopMap", |plan| &mut plan.barrier_after_publish),
            ("WorkgroupLoop", |plan| &mut plan.uniform_loop),
            ("WorkgroupAccumulator", |plan| &mut plan.accumulator),
        ] {
            query.for_each(table, |row| {
                *flag(self.plan.workgroups.entry(row[0]).or_default()) = true;
                Ok(())
            })?;
        }
        query.for_function("WorkgroupScan", |keys, width| {
            let width = checked_u32(query, width, "invalid workgroup scan size")?;
            self.plan.workgroups.entry(keys[0]).or_default().scan_size = Some(width);
            Ok(())
        })?;
        query.for_function("WorkgroupMapSuffix", |keys, suffix| {
            self.plan.workgroups.entry(keys[0]).or_default().map_suffix = Some(suffix);
            Ok(())
        })
    }

    pub(in crate::egglog) fn plan_dispatches(
        &mut self,
        query: Query<'_>,
        states: &LookupMap<Value, Vec<ReducerState>>,
    ) -> Result<()> {
        for (function, _) in query.entries() {
            self.plan_region_dispatches(query, query.function_root(function)?, states)?;
        }
        Ok(())
    }

    fn plan_region_dispatches(
        &mut self,
        query: Query<'_>,
        region: Value,
        states: &LookupMap<Value, Vec<ReducerState>>,
    ) -> Result<()> {
        for operation in query.operations(region)? {
            if let Some(dispatch) = Dispatch::plan(
                query,
                operation,
                states.get(&operation).map_or(&[], Vec::as_slice),
            )? {
                self.plan.dispatches.insert(operation, dispatch);
                continue;
            }
            // Nested execution is explicit; callbacks and reducer regions stay local.
            for child in control_regions(query, operation)? {
                self.plan_region_dispatches(query, child, states)?;
            }
        }
        Ok(())
    }

    fn plan_regions(&mut self, program: &Program<'_, InterfacesPrepared>, live: &Liveness) -> Result<()> {
        let query = Query(&program.graph);
        let generated =
            query.value_to_base::<bool>(query.required("GeneratedDispatches", RawValues(Vec::new()))?);
        let mut outer_sources = LookupMap::<_, Vec<_>>::default();
        query.for_each("OuterShapeSource", |row| {
            outer_sources.entry(row[0]).or_default().push(row[1]);
            Ok(())
        })?;
        let mut memory_effects = LookupSet::default();
        for table in ["OperationRead", "OperationWrite"] {
            query.for_each(table, |row| {
                memory_effects.insert(row[0]);
                Ok(())
            })?;
        }
        let planning = RegionPlanning {
            query,
            live,
            outer_sources: &outer_sources,
            memory_effects: &memory_effects,
        };
        let roots = query.entries();
        let declarations = program
            .source
            .defs
            .iter()
            .filter_map(|definition| match &definition.meta {
                DefMeta::EntryPoint(entry) => Some((definition.name, entry)),
                _ => None,
            })
            .collect::<LookupMap<_, _>>();
        for (function, order) in roots {
            let root = query.function_root(function)?;
            let Some(&entry) = declarations.get(program.symbols.resolve(order)) else {
                return Err(error("entry source metadata missing"));
            };
            let declarations = &entry.declaration.params;
            let mut input_backings = LookupMap::new();
            let mut host_values = Bindings::default();
            for (i, parameter) in query.parameters(root).into_iter().enumerate() {
                if let Some((name, ty)) = representation::runtime_binding(query, parameter)? {
                    if !declarations.get(i).is_some_and(|param| param.device_produced) {
                        host_values.insert(name, ScalarExpr::Local(format!("parameter_{i}")));
                    }
                    if ty.is_array() {
                        self.plan.host_shapes.insert(name);
                        if let Some(element) = ty.elem_type() {
                            let binding = entry
                                .data
                                .param_bindings
                                .get(i)
                                .and_then(Option::as_ref)
                                .map(|binding| binding.first_buffer().0)
                                .or_else(|| declarations.get(i).and_then(extract_storage_binding));
                            if let Some(binding) = binding {
                                input_backings.insert(name, (binding, storage_value_type(element)));
                            }
                        }
                    }
                }
            }
            let invocation = query
                .lookup("InvocationEntry", function)?
                .is_some_and(|value| query.value_to_base::<bool>(value));
            self.plan_region(
                planning,
                function,
                root,
                true,
                generated && !invocation,
                host_values,
            )?;
            self.assign_input_backings(query, root, &input_backings)?;
        }
        Ok(())
    }

    fn assign_input_backings(
        &mut self,
        query: Query<'_>,
        root: Value,
        inputs: &LookupMap<Value, (BindingRef, Type)>,
    ) -> Result<()> {
        if self.plan.reuse.is_empty() || inputs.is_empty() {
            return Ok(());
        }
        let backings: LookupSet<_> = inputs.values().map(|(binding, _)| *binding).collect();
        if backings.len() != inputs.len() {
            return Ok(());
        }
        let mut claimed = LookupSet::new();
        for step in self.plan.regions.get(&root).into_iter().flatten() {
            let operation = step.operation;
            let dense_dispatch = matches!(step.kind, StepKind::Dispatch { epilogue: None, .. })
                && !self.plan.collectives.contains_key(&operation);
            if !dense_dispatch && query.code(operation)? != Code::Copy {
                continue;
            }
            for output in query.outputs(operation) {
                let Some(output_name) = query.value_name(output)? else {
                    continue;
                };
                let Some(choice) = self.plan.reuse.get_mut(&output_name) else {
                    continue;
                };
                let StorageReuse::Candidates(candidates) = choice else {
                    continue;
                };
                if !candidates.iter().all(|input| inputs.contains_key(input)) {
                    continue;
                }
                let Some((_, ty)) = representation::runtime_binding(query, output)? else {
                    continue;
                };
                let Some(element) = ty.elem_type().map(storage_value_type) else {
                    continue;
                };
                let backing = candidates.iter().find_map(|&name| {
                    let (binding, input_element) = inputs.get(&name)?;
                    (&element == input_element && claimed.insert(*binding)).then_some(StorageReuse::Input {
                        name,
                        binding: *binding,
                    })
                });
                *choice = backing.unwrap_or(StorageReuse::Fresh);
            }
        }
        Ok(())
    }

    fn plan_region(
        &mut self,
        planning: RegionPlanning<'_>,
        function: Value,
        region: Value,
        terminal: bool,
        generated: bool,
        mut host_values: Bindings<Value, ScalarExpr>,
    ) -> Result<()> {
        let query = planning.query;
        let operations = query.region_order(region)?.to_vec();
        let mut steps = Vec::new();
        let mut ordered = false;
        let mut host_ordered = Vec::new();
        let mut i = 0;
        while i < operations.len() {
            let operation = operations[i];
            let code = query.code(operation)?;
            let pattern = query.outputs(operation);
            let mut boundary = query.contains("RequiresSnapshot", operation)?;
            let mut scalar_loop = None;
            let kind = if self.plan.dispatches.contains_key(&operation) {
                let dispatch = self.plan.dispatch(operation)?;
                boundary |=
                    ordered || !self.launch_evaluates(query, operation, &host_values, &host_ordered)?;
                let epilogue_index = if generated
                    && dispatch.groups.is_none()
                    && query.lookup("ColumnScan", operation)?.is_none()
                {
                    operations
                        .iter()
                        .enumerate()
                        .skip(i + 1)
                        .map(|(index, &next)| {
                            query.contains("ScanEpilogue", (operation, next)).and_then(|yes| {
                                if !yes {
                                    return Ok(None);
                                }
                                let ready =
                                    self.plan.collectives.get(&operation).is_some_and(|plan| plan.scan)
                                        || !query.contains(
                                            "EpilogueRequiresCompletedProducer",
                                            (operation, next),
                                        )?;
                                Ok((ready && !query.flag("WorkgroupMap", next)?).then_some(index))
                            })
                        })
                        .collect::<Result<Vec<_>>>()?
                        .into_iter()
                        .flatten()
                        .next()
                } else {
                    None
                };
                let epilogue = if let Some(end) = epilogue_index {
                    let packed = query.has_collective_inputs(operation, CollectiveInput::Predicate);
                    let domain = query.operation_domain(operation)?;
                    Some(Epilogue {
                        operation: operations[end],
                        preparation: operations[i + 1..end].to_vec(),
                        cooperative: !packed,
                        capacity: query.domain_extent(domain, 0_i64)?,
                    })
                } else {
                    None
                };
                let end = epilogue_index.unwrap_or(i);
                let last = terminal
                    && operations[end + 1..].iter().try_fold(true, |safe, &next| {
                        Ok::<_, OptimizeError>(
                            safe && !self.plan.dispatches.contains_key(&next)
                                && query
                                    .lookup("PureOperation", next)?
                                    .is_some_and(|value| query.value_to_base::<bool>(value)),
                        )
                    })?;
                i = end;
                ordered = false;
                host_ordered.clear();
                StepKind::Dispatch {
                    terminal: last,
                    epilogue,
                }
            } else if matches!(code, Code::Branch | Code::CountedLoop | Code::WhileLoop) {
                let children = control_regions(query, operation)?;
                let interface = if matches!(code, Code::Branch) {
                    pattern.clone()
                } else {
                    query.parameters(query.control_region(operation, 0_i64)?)
                };
                let buffer_result = generated
                    && interface.iter().try_fold(false, |any, &binding| {
                        Ok::<_, OptimizeError>(
                            any || representation::runtime_binding(query, binding)?
                                .is_some_and(|(_, ty)| contains_array_descriptor(&ty)),
                        )
                    })?;
                let host_effect = children.iter().try_fold(false, |any, &child| {
                    Ok::<_, OptimizeError>(any || query.contains("DispatchInRegion", child)?)
                })?;
                let fixed_state = buffer_result
                    && !matches!(code, Code::Branch)
                    && query
                        .lookup("LoopStateBytes", (operation, query.output_count(operation)))?
                        .is_some();
                if !matches!(code, Code::Branch)
                    && generated
                    && !pattern.is_empty()
                    && pattern.iter().try_fold(true, |all, &binding| {
                        Ok::<_, OptimizeError>(
                            all && representation::runtime_binding(query, binding)?
                                .is_some_and(|(_, ty)| host::scalar_type(&ty).is_some()),
                        )
                    })?
                {
                    scalar_loop = host::cpu_loop(query, function, &host_values, operation)?;
                }
                if scalar_loop.is_some() {
                    StepKind::ScalarLoop
                } else if host_effect || (buffer_result && !fixed_state) {
                    for child in children {
                        let values = host_values
                            .iter()
                            .map(|(&name, value)| (name, value.clone()))
                            .collect::<StableMap<_, _>>()
                            .into();
                        self.plan_region(planning, function, child, false, generated, values)?;
                    }
                    ordered = false;
                    host_ordered.clear();
                    if matches!(code, Code::Branch) {
                        StepKind::Branch
                    } else {
                        StepKind::Loop
                    }
                } else {
                    StepKind::Shader
                }
            } else if matches!(code, Code::WithAcc) {
                let child = query.control_region(operation, 0_i64)?;
                boundary |= query.contains("AtomicInitialization", operation)?;
                let values = host_values
                    .iter()
                    .map(|(&name, value)| (name, value.clone()))
                    .collect::<StableMap<_, _>>()
                    .into();
                self.plan_region(
                    planning,
                    function,
                    child,
                    terminal && i + 1 == operations.len(),
                    generated,
                    values,
                )?;
                StepKind::Accumulator
            } else {
                StepKind::Shader
            };
            if boundary {
                ordered = false;
                host_ordered.clear();
            }
            if matches!(kind, StepKind::Shader | StepKind::ScalarLoop) {
                if let Some(value) = scalar_loop {
                    for (slot, &binding) in pattern.iter().enumerate() {
                        if let Some(name) = query.value_name(binding)? {
                            host_values.insert(
                                name,
                                ScalarExpr::Field {
                                    tuple: Box::new(value.clone()),
                                    index: slot,
                                },
                            );
                        }
                    }
                } else {
                    host::remember(query, function, &mut host_values, operation)?;
                    if matches!(code, Code::Length { axis: 0 }) {
                        let source = query.name(query.input(operation, 0_i64)?)?;
                        if self.plan.host_shapes.contains(&source) {
                            let name = query.name(query.output(operation, 0_i64)?)?;
                            let length = query
                                .lookup("LogicalOuterCount", source)?
                                .map(|count| host::scalar_index(query, &host_values, count))
                                .transpose()?
                                .flatten()
                                .unwrap_or_else(|| ScalarExpr::Local(format!("length_{source:?}")));
                            host_values.insert(name, length);
                        }
                    }
                }
                if !query.contains("IndexOperation", operation)? {
                    if planning.memory_effects.contains(&operation) {
                        ordered = true;
                    } else if query.contains("OperationTrap", operation)? {
                        let value = if let [binding] = pattern.as_slice() {
                            query
                                .value_name(*binding)?
                                .and_then(|name| host_values.get(&name))
                                .filter(|value| host::cpu_available(value))
                        } else {
                            None
                        };
                        if let Some(value) = value {
                            host_ordered.push(value.clone());
                        } else {
                            ordered = true;
                        }
                    }
                }
            }
            if matches!(kind, StepKind::Branch) {
                for (slot, &binding) in pattern.iter().enumerate() {
                    let mut known = true;
                    for child in control_regions(query, operation)? {
                        let result = query.name(query.yield_value(child, slot as i64)?)?;
                        known &= self.plan.host_shapes.contains(&result);
                    }
                    if known {
                        self.plan.host_shapes.insert(query.name(binding)?);
                    }
                }
            }
            for &binding in &pattern {
                if let Some((name, ty)) = representation::runtime_binding(query, binding)? {
                    if ty.is_array() {
                        let known = if let Some(count) = query.lookup("LogicalOuterCount", name)? {
                            host::scalar_index(query, &host_values, count)?.is_some()
                        } else {
                            false
                        };
                        let inherited = planning.outer_sources.get(&name).is_some_and(|sources| {
                            sources.iter().any(|source| self.plan.host_shapes.contains(source))
                        });
                        if known || inherited || host_values.contains_key(&name) {
                            self.plan.host_shapes.insert(name);
                        }
                    }
                }
            }
            let live = if boundary
                || matches!(
                    kind,
                    StepKind::Dispatch { .. } | StepKind::Branch | StepKind::Loop | StepKind::Accumulator
                ) {
                planning.live.after(region, i)
            } else {
                LookupSet::default()
            };
            let mut cpu_captures = Vec::new();
            if let StepKind::Dispatch { epilogue, .. } = &kind {
                let mut lanes = vec![query.control_region(operation, 0_i64)?];
                if let Some(epilogue) = epilogue {
                    lanes.push(query.control_region(epilogue.operation, 0_i64)?);
                }
                for lane in lanes {
                    for &name in self.plan.captures(lane) {
                        if let Some(value) = host_values.get(&name) {
                            if host::cpu_available(value)
                                && matches!(value, ScalarExpr::Apply { op, .. } if !op.starts_with("to-"))
                            {
                                cpu_captures.push(name);
                            }
                        }
                    }
                }
            }
            steps.push(Step {
                operation,
                boundary,
                live,
                cpu_captures,
                kind,
            });
            i += 1;
        }
        self.plan.regions.insert(region, steps);
        Ok(())
    }

    fn launch_evaluates(
        &self,
        query: Query<'_>,
        operation: Value,
        values: &Bindings<Value, ScalarExpr>,
        ordered: &[ScalarExpr],
    ) -> Result<bool> {
        if ordered.is_empty() {
            return Ok(true);
        }
        let dispatch = self.plan.dispatch(operation)?;
        if dispatch.grid.is_some() || dispatch.groups.is_some() {
            return Ok(false);
        }
        for clause in 0..query.result_count(operation) {
            if !is_constructor(query, "Collected", query.result_kind(operation, clause)?)? {
                return Ok(false);
            }
        }
        let domain = query.operation_domain(operation)?;
        let mut sizes = Vec::new();
        for slot in 0..query.domain_rank(domain)? {
            if let Some(size) = host::scalar_index(query, values, query.domain_extent(domain, slot)?)? {
                sizes.push(size);
            }
        }
        Ok(ordered.iter().all(|value| sizes.iter().any(|size| host::evaluates(size, value))))
    }

    fn plan_states(&mut self, query: Query<'_>) -> Result<()> {
        query.for_each("ReducerState", |row| {
            let operation = row[0];
            if query.lookup("ColumnScan", operation)?.is_some() {
                return Ok(());
            }
            let clause = query.value_to_base::<i64>(row[1]);
            let slot = usize::try_from(query.value_to_base::<i64>(row[2]))
                .map_err(|_| error("negative reducer state slot"))?;
            let Some((_, ty)) = representation::runtime_binding(query, row[5])? else {
                return Err(error("reducer state has no runtime type"));
            };
            let ty = representation::reducer_state_type(query, row[3], slot, row[4], ty)?;
            if ty.is_array() && !matches!(ty.array_size(), Some(Type::Constructed(TypeName::Size(_), _))) {
                return Err(error(
                    "array-valued collective has no proven fixed reducer state shape",
                ));
            }
            self.plan.reducer_states.insert((operation, clause, slot), ty);
            Ok(())
        })?;
        Ok(())
    }

    fn plan_storage_shapes(&mut self, query: Query<'_>) -> Result<()> {
        let mut shapes = StorageShapes::default();
        query.for_each("FlatCollection", |row| {
            shapes.flat.insert(
                row[0],
                FlatCollection {
                    lanes: checked_u32(query, row[1], "invalid flat collection lanes")?,
                    items: checked_u32(query, row[2], "invalid flat collection items")?,
                    size: checked_u32(query, row[3], "invalid flat collection size")?,
                },
            );
            Ok(())
        })?;
        query.for_each("FixedLoopState", |row| {
            shapes.fixed_loop.insert((row[0], query.value_to_base::<i64>(row[1])));
            Ok(())
        })?;
        query.for_each("ProductComponent", |row| {
            shapes
                .components
                .entry((row[0], row[1]))
                .and_modify(|value| {
                    if *value != Some(row[2]) {
                        *value = None;
                    }
                })
                .or_insert(Some(row[2]));
            Ok(())
        })?;
        self.plan.storage = shapes;
        Ok(())
    }
}

impl Dispatch {
    fn plan(query: Query<'_>, operation: Value, states: &[ReducerState]) -> Result<Option<Self>> {
        let Some(selected) = query.lookup("OperationExecution", operation)? else {
            return Ok(None);
        };
        let Some(grid) = query.enode("DeviceKernel", selected)? else {
            return Ok(None);
        };
        let width = if let Some(selected_width) = query.lookup("OperationWidth", operation)? {
            u32::try_from(query.value_to_base::<i64>(selected_width)).ok().and_then(NonZeroU32::new)
        } else {
            NonZeroU32::new(width(query, operation, selected, states)?)
        };
        let Some(width) = width else {
            return Err(error("invalid workgroup size"));
        };
        let (groups, local_size, grid) = if is_constructor(query, "AutomaticGrid", grid[0])? {
            let domain = query.operation_domain(operation)?;
            if query.domain_rank(domain)? == 0 {
                return Err(error("automatic dispatch requires an iteration axis"));
            }
            (None, (width.get(), 1, 1), None)
        } else {
            let fields = query.fields("Grid3D", grid[0])?;
            let groups = triple(query, fields[0])?;
            let local = triple(query, fields[1])?;
            let [x, y, z] = local.map(|index| constant(query, index));
            let (Some(x), Some(y), Some(z)) = (x?, y?, z?) else {
                return Err(error("local dimensions must be constant"));
            };
            if x.checked_mul(y).and_then(|n| n.checked_mul(z)) != Some(width.get()) {
                return Err(error("invalid workgroup size"));
            }
            let [gx, gy, gz] = groups.map(|index| constant(query, index));
            let grid = match (gx?, gy?, gz?) {
                (Some(x), Some(y), Some(z)) => Some((x, y, z)),
                _ => None,
            };
            if grid.is_some_and(|(x, y, z)| [x, y, z].into_iter().any(|n| n == 0 || n > 65_535)) {
                return Err(error("dispatch grid axis must be in 1..=65535"));
            }
            (Some(groups), (x, y, z), grid)
        };
        Ok(Some(Self {
            groups,
            local_size,
            width,
            grid,
        }))
    }
}

/// Select a portable workgroup width from the final reducer-state layout.
fn width(query: Query<'_>, operation: Value, selected: Value, states: &[ReducerState]) -> Result<u32> {
    let Some(grid) = query.enode("DeviceKernel", selected)? else {
        return Ok(1);
    };
    if let Some(grid) = query.enode("Grid3D", grid[0])? {
        let [x, y, z] = triple(query, grid[1])?.map(|index| constant(query, index));
        let (Some(x), Some(y), Some(z)) = (x?, y?, z?) else {
            return Err(error("local dimensions must be constant"));
        };
        let Some(width) = x.checked_mul(y).and_then(|n| n.checked_mul(z)).filter(|&n| n > 0) else {
            return Err(error("invalid workgroup size"));
        };
        return Ok(width);
    }
    let domain = query.operation_domain(operation)?;
    let rank = query.domain_rank(domain)?;
    if rank == 0 {
        return Err(error("automatic dispatch requires an iteration axis"));
    }
    let mut indexed_updates = false;
    for kind in query.parallel_results(operation)?.kinds.into_iter().flatten() {
        indexed_updates |= is_constructor(query, "Contributed", kind)?;
    }
    let state_bytes = reducer_state_bytes(query, states)?;
    // Target 8 KiB of shared state, retaining at least one subgroup.
    let mut width = if indexed_updates {
        64
    } else if state_bytes > 0 {
        [256, 128, 64, 32]
            .into_iter()
            .find(|width| state_bytes.saturating_mul(u64::from(*width)) <= 8192)
            .unwrap_or(32)
    } else {
        128
    };
    if rank > 1
        && state_bytes > 0
        && query.value_to_base::<bool>(query.required("SubgroupsEnabled", RawValues(Vec::new()))?)
    {
        let extent = query.domain_extent(domain, rank - 1)?;
        if let Some(size) = optional_i64(query, "StaticIndex", extent)? {
            if let Ok(size) = u32::try_from(size.max(0)) {
                if let Some(size) = size.checked_next_power_of_two() {
                    width = width.min(size.max(32));
                }
            }
        }
    }
    Ok(width)
}

pub(in crate::egglog) struct ReducerState {
    slot: Value,
    reducer: Value,
    neutral: Value,
    parameter: Value,
}

pub(in crate::egglog) fn prepare_reducer_states(
    graph: &mut Graph,
) -> Result<LookupMap<Value, Vec<ReducerState>>> {
    graph.parse_and_run_program(None, "(run-schedule (saturate reducer-state))")?;
    index_reducer_states(Query(graph))
}

fn index_reducer_states(query: Query<'_>) -> Result<LookupMap<Value, Vec<ReducerState>>> {
    let mut states = LookupMap::<_, Vec<_>>::new();
    query.for_each("ReducerState", |row| {
        states.entry(row[0]).or_default().push(ReducerState {
            slot: row[2],
            reducer: row[3],
            neutral: row[4],
            parameter: row[5],
        });
        Ok(())
    })?;
    Ok(states)
}

fn reducer_state_bytes(query: Query<'_>, states: &[ReducerState]) -> Result<u64> {
    let mut state_bytes = 0u64;
    for state in states {
        let Some((_, ty)) = representation::runtime_binding(query, state.parameter)? else {
            return Err(error("collective state has no runtime type"));
        };
        let slot = usize::try_from(query.value_to_base::<i64>(state.slot))
            .map_err(|_| error("negative reducer state slot"))?;
        let ty = representation::reducer_state_type(query, state.reducer, slot, state.neutral, ty)?;
        state_bytes = state_bytes.saturating_add(u64::from(
            storage_elem_stride(&storage_value_type(&ty)).unwrap_or(256),
        ));
    }
    Ok(state_bytes)
}

fn triple(query: Query<'_>, vector: Value) -> Result<[Value; 3]> {
    query.vector(vector)?.try_into().map_err(|_| error("dispatch requires three dimensions"))
}

fn relation_keys(query: Query<'_>, relation: &str, column: usize) -> Result<LookupSet<Value>> {
    let mut values = LookupSet::new();
    query.for_each(relation, |row| {
        values.insert(row[column]);
        Ok(())
    })?;
    Ok(values)
}

fn constant(query: Query<'_>, index: Value) -> Result<Option<u32>> {
    let value = if let Some(fields) = query.enode("IndexConstant", index)? {
        Some(fields[0])
    } else {
        query.lookup("StaticIndex", index)?
    };
    let Some(value) = value else {
        return Ok(None);
    };
    let value = checked_u32(query, value, "negative or oversized grid dimension")?;
    Ok(Some(value))
}

fn collective(
    query: Query<'_>,
    operation: Value,
    dispatch: Dispatch,
    costs: CostModel,
    states: &LookupMap<(Value, i64, usize), Type>,
) -> Result<Option<Collective>> {
    let domain = query.operation_domain(operation)?;
    let axes = representation::domain_axes(query, domain)?;

    if axes.len() != 1 || dispatch.groups.is_some() {
        return Ok(None);
    }
    let axis = axes[0];
    if optional_i64(query, "StaticIndex", axis.extent)?
        .is_some_and(|n| n <= i64::from(dispatch.width.get()))
    {
        return Ok(None);
    }
    let compact = query.flag("KernelCanCompact", operation)?
        && query.flag("KernelCompact", (operation, false))?
        && query.flag("ReadOnlyRegion", query.control_region(operation, 0_i64)?)?;
    if !compact && !query.contains("CanChunkCollective", operation)? {
        return Ok(None);
    }
    let mut work = CollectiveWork {
        map_ops: region_work(query, query.control_region(operation, 0_i64)?)?,
        scan: compact || query.flag("ChunkScan", operation)?,
        ..Default::default()
    };
    for (_, reducer) in query.reducers(operation) {
        work.combine_ops = work.combine_ops.saturating_add(region_work(query, reducer)?);
    }
    let mut states = states.iter().filter(|((owner, _, _), _)| *owner == operation).collect::<Vec<_>>();
    states.sort_by_key(|((_, clause, slot), _)| (*clause, *slot));
    let mut types = Vec::new();
    for (_, ty) in states {
        let ty = storage_value_type(ty);
        let Some(bytes) = storage_elem_stride(&ty) else {
            return Ok(None);
        };
        work.state_bytes = work.state_bytes.saturating_add(u64::from(bytes));
        types.push(ty);
    }
    if compact {
        work.map_ops = work.map_ops.saturating_mul(2);
        for clause in 0..query.result_count(operation) {
            if is_constructor(query, "Compacted", query.result_kind(operation, clause)?)? {
                types.push(Type::Constructed(TypeName::UInt(32), vec![]));
                work.state_bytes += 4;
                work.combine_ops += 1;
            }
        }
    }
    if types.is_empty() {
        return Ok(None);
    }
    // Estimate contribution traffic at the reducer-state stride. Unknown
    // extents use the residency cap, clamped by the actual host extent.
    work.input_bytes = work.state_bytes;
    work.output_bytes = if work.scan { work.state_bytes } else { 0 };
    // TODO: Compare single-group and three-stage compaction costs, including
    // launches, replay, barriers, and payload traffic; this only selects group count.
    let selected_groups = if let Some(count) = optional_i64(query, "StaticIndex", axis.extent)? {
        work.elements = count.max(0) as u64;
        Some(costs.select(work, dispatch.width.get(), 256).map_err(error)?)
    } else {
        None
    };

    Ok(Some(Collective {
        extent: axis.extent,
        types,
        group_limit: selected_groups.unwrap_or(costs.resident_workgroups.min(256)),
        carry_width: selected_groups
            .map(|groups| groups.next_power_of_two().max(32).min(dispatch.width.get()))
            .unwrap_or(dispatch.width.get()),
        scan: work.scan,
        compact,
    }))
}

fn region_work(query: Query<'_>, region: Value) -> Result<u64> {
    Ok(query
        .lookup("RegionWork", region)?
        .and_then(|work| u64::try_from(&*query.value_to_base::<Z>(work)).ok())
        .unwrap_or(65))
}

#[derive(Clone, Copy)]
struct RegionPlanning<'a> {
    query: Query<'a>,
    live: &'a Liveness,
    outer_sources: &'a LookupMap<Value, Vec<Value>>,
    memory_effects: &'a LookupSet<Value>,
}

fn contains_array_descriptor(ty: &Type) -> bool {
    (ty.is_array()
        && !(ty.array_variant().is_some_and(types::is_array_variant_composite)
            && matches!(ty.array_size(), Some(Type::Constructed(TypeName::Size(_), _)))))
        || matches!(ty, Type::Constructed(_, fields) if fields.iter().any(contains_array_descriptor))
}

impl Launch {
    fn read(query: Query<'_>, operation: Value, columns: Option<ColumnScan>) -> Result<Self> {
        let extents = if let Some(columns) = columns {
            vec![columns.width]
        } else {
            let rank = crate::egglog::analysis::count(query, "LaunchRank", operation)?;
            if rank < 0 {
                return Err(error("negative launch rank"));
            }
            let domain = query.operation_domain(operation)?;
            (0..rank).map(|slot| query.domain_extent(domain, slot)).collect::<Result<_>>()?
        };
        let mut grouping = [LaunchGrouping::Single; 2];
        let mut minimum = [[0; 2]; 2];
        for atomic in [false, true] {
            let value = query.required("SelectedLaunchGrouping", (operation, atomic))?;
            let (kind, _) =
                query.application(value, &["SingleGroup", "ElementGroups", "WorkgroupGroups"])?;
            grouping[usize::from(atomic)] = match kind {
                _ if columns.is_some() => LaunchGrouping::PerWorkgroup,
                "SingleGroup" => LaunchGrouping::Single,
                "ElementGroups" => LaunchGrouping::PerElement,
                "WorkgroupGroups" => LaunchGrouping::PerWorkgroup,
                _ => unreachable!(),
            };
            for empty in [false, true] {
                let value = query.required("LaunchMinimum", (operation, atomic, empty))?;
                minimum[usize::from(atomic)][usize::from(empty)] = query.value_to_base::<i64>(value);
            }
        }
        Ok(Self {
            extents,
            grouping,
            minimum,
        })
    }
}

#[cfg(test)]
#[path = "planner_tests.rs"]
mod tests;
