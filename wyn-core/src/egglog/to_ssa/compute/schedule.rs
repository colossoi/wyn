//! Emit the selected statement order. Child regions inherit operand bindings
//! and return only their explicit merge operands.
use super::*;
mod kernel;
use crate::egglog::{
    extract::{Body, Instruction},
    region::Event,
};
use crate::host::{
    BufferSource, DispatchBranch, DispatchLoopControl, InitialContents, LoopCarry, ScalarMerge,
};

#[derive(Clone)]
struct Buffer {
    array: TermId,
    scalar: bool,
    storage: StorageBindingDecl,
    length: ScalarExpr,
    inner: Vec<ScalarExpr>,
}

impl Buffer {
    fn bind(
        &self,
        src: &Decode,
        phase: &mut FuncBuilder,
        bindings: &BindingAllocator,
        scope: &mut ScalarScope,
    ) -> Result<ValueRef, OptimizeError> {
        let dim = bindings.dimension(phase, self.length.clone())?;
        let mut axes = vec![dim];
        for n in &self.inner {
            axes.push(bindings.dimension(phase, n.clone())?);
        }
        let shape = Shape::from_axes(axes)?;
        let cells = shape.cells(phase)?;
        let data = phase.storage_view(
            bindings.declare(self.storage.clone()),
            &self.storage.elem_ty,
            cells,
        )?;
        if self.scalar {
            return Ok(phase.read_element(data, ValueRef::u32(0), &self.storage.elem_ty)?);
        }
        let binding = src.value_binding(self.array)?;
        scope.arrays.insert(data, binding.layout.allocate(src, phase, data, shape)?);
        Ok(data)
    }

    fn source(&self) -> BufferSource {
        BufferSource::Binding(self.storage.binding.into())
    }
}

// Mutable state shared by every operation in one selected host schedule.
struct Stages<'a> {
    phases: Vec<ComputePhase>,
    branches: Vec<DispatchBranch>,
    loops: Vec<crate::host::DispatchLoop>,
    next: &'a mut u32,
    ids: &'a mut wyn_base::IdSource<EntryId>,
}
#[derive(Clone, Default)]
struct Scope {
    values: LookupMap<TermId, Vec<Buffer>>,
    indices: Vec<(crate::SymbolId, StorageBindingDecl)>,
    scalars: LookupMap<TermId, (ScalarExpr, ScalarType)>,
}
impl Scope {
    fn install(&mut self, plan: &Body, output: Buffer, ty: &Type) -> Result<(), OptimizeError> {
        if plan.reads.contains(&output.array) {
            let ty = extent::scalar(ty)?;
            self.scalars.insert(
                output.array,
                (
                    ScalarExpr::Read {
                        source: output.storage.binding.into(),
                        offset: 0,
                        ty,
                    },
                    ty,
                ),
            );
        }
        self.values.insert(output.array, vec![output]);
        Ok(())
    }
    fn allocate(
        &self,
        lowering: &TraversalLowering,
        bindings: &BindingAllocator,
        plan: &Body,
        value: TermId,
        ty: &Type,
    ) -> Result<Buffer, OptimizeError> {
        let src = lowering.src;
        let Some(&block) = plan.blocks.get(&value) else {
            return Err(invalid("port allocation"));
        };
        let ("Device", capacity) = src.allocation(block)? else {
            return Err(invalid("device block"));
        };
        let ("CapacityProduct", [dims]) = src.app(capacity)? else {
            return Err(invalid("port dimensions"));
        };
        let axes =
            src.vector(*dims)?.iter().map(|&x| self.count(lowering, x)).collect::<Result<Vec<_>, _>>()?;
        let Some((length, tail)) = axes.split_first() else {
            return Err(invalid("port shape"));
        };
        let cells = product(length.clone(), tail.iter().cloned());
        let storage =
            bindings.reserve_buffer(cells, rectangular_axes(ty).1, InitialContents::Uninitialized)?;
        Ok(Buffer {
            array: value,
            storage,
            scalar: !ty.is_array(),
            length: length.clone(),
            inner: tail.to_vec(),
        })
    }
    fn bind(
        &self,
        lowering: &TraversalLowering,
        b: &mut FuncBuilder,
        bindings: &BindingAllocator,
        scope: &mut ScalarScope,
        roots: &[TermId],
        events: &[Event],
        plan: &Body,
    ) -> Result<(), OptimizeError> {
        let src = lowering.src;
        for (index, counter) in &self.indices {
            let table =
                b.storage_view(bindings.declare(counter.clone()), &types::i32(), ValueRef::u32(1))?;
            scope.locals.insert(*index, b.read_element(table, ValueRef::u32(0), &types::i32())?);
        }
        let mut captures = std::collections::BTreeSet::new();
        for event in events {
            let site = event_number(src.dag, event.id)?;
            captures.extend(plan.captures.get(&site).into_iter().flatten().copied());
        }
        let install = |scope: &mut ScalarScope, term, value| -> Result<(), OptimizeError> {
            scope.bind(term, value);
            if let ("Result", [event, slot]) = src.app(term)? {
                scope.results.insert((event_number(src.dag, *event)?, src.usize(*slot)?), value);
            }
            Ok(())
        };
        for term in captures {
            install(
                scope,
                term,
                bindings.upload_scalar(b, self.scalar(lowering, term)?)?,
            )?;
        }
        if self.values.is_empty() {
            return Ok(());
        }
        super::super::inputs::visit_operands(src, roots, |term| {
            if scope.lookup(term).is_some() {
                return Ok(true);
            }
            let Some(ports) = self.values.get(&term) else {
                return Ok(false);
            };
            let fields =
                ports.iter().map(|v| v.bind(src, b, bindings, scope)).collect::<Result<Vec<_>, _>>()?;
            install(scope, term, b.pack(fields)?)?;
            Ok(true)
        })
    }
    fn expression(
        &self,
        events: &[crate::egglog::region::Event],
        lowering: &TraversalLowering,
        id: TermId,
    ) -> Result<(ScalarExpr, ScalarType), OptimizeError> {
        host_scalar::scoped(lowering, events, id, &|term| {
            if let Ok(("AxisLength", [array, _])) = lowering.src.app(term) {
                let [value] = self.values.get(array)?.as_slice() else {
                    return None;
                };
                return Some((
                    host_scalar::apply("to-i32", ScalarType::U32, vec![value.length.clone()]),
                    ScalarType::I32,
                ));
            }
            self.scalars.get(&term).cloned()
        })
    }
    fn scalar(
        &self,
        lowering: &TraversalLowering,
        id: TermId,
    ) -> Result<(ScalarExpr, ScalarType), OptimizeError> {
        self.expression(&[], lowering, id)
    }
    fn count(&self, lowering: &TraversalLowering, id: TermId) -> Result<ScalarExpr, OptimizeError> {
        if let ("AxisLength", [array, _]) = lowering.src.app(id)? {
            if let Some([value]) = self.values.get(array).map(Vec::as_slice) {
                return Ok(value.length.clone());
            }
        }
        extent::nonnegative_count(self.scalar(lowering, id)?)
    }
}

fn buffer(values: &LookupMap<TermId, Vec<Buffer>>, term: TermId) -> Result<&Buffer, OptimizeError> {
    match values.get(&term).map(Vec::as_slice) {
        Some([buffer]) => Ok(buffer),
        _ => Err(invalid("scheduled array operand")),
    }
}

pub(super) fn lower(
    lowering: &TraversalLowering,
    region: TermId,
    name: &str,
    owner: &str,
    input_axes: &[(TermId, Vec<ScalarExpr>)],
    targets: &[Target<'_>],
    ids: &mut wyn_base::IdSource<EntryId>,
    module: &mut ModulePublisher,
    next: &mut u32,
) -> Result<(), OptimizeError> {
    let src = lowering.src;
    let mut stages = Stages {
        phases: vec![],
        loops: vec![],
        branches: vec![],
        next,
        ids,
    };
    let mut env = Scope::default();
    let TraversalLowering { params, inputs, .. } = *lowering;
    let mut checks = Vec::new();
    for &n in src.physical.range_extents.get(&region).into_iter().flatten() {
        let (v, ty) = extent::value(src, params, inputs, n)?;
        match v {
            ScalarExpr::I32(k) if k < 0 => {
                return Err(OptimizeError::Output("negative array length".into()))
            }
            ScalarExpr::I32(_) | ScalarExpr::U32(_) => (),
            _ => checks.push((n, host_scalar::apply("checked-size", ty, vec![v]))),
        }
    }
    let entry = lower_region(
        lowering,
        region,
        name,
        owner,
        input_axes,
        &mut stages,
        &mut env,
        targets,
        &mut checks,
    )?;
    let Some((first, _, _)) = stages.phases.first_mut() else {
        return Err(invalid("empty execution schedule"));
    };
    first.checks.extend(checks.into_iter().map(|(_, check)| check));
    let mut joins = Vec::new();
    if !entry {
        let returned = src.schedule(region)?.result;
        let mut outputs = Vec::new();
        for (i, target) in targets.iter().enumerate() {
            let value = src.physical.field(returned, i, targets.len())?;
            let port = buffer(&env.values, value)?;
            joins.push((target.binding()?.into(), port.source()));
            let axes = std::iter::once(port.length.clone()).chain(port.inner.iter().cloned()).collect();
            outputs.push(shaped_output(target, axes, None, InitialContents::Uninitialized)?);
        }
        stages.phases.last_mut().ok_or_else(|| invalid("result stage"))?.1.outputs = outputs;
    }
    Ok(module.add_dispatch_schedule(stages.phases, stages.loops, stages.branches, joins)?)
}

fn lower_region(
    lowering: &TraversalLowering,
    region: TermId,
    name: &str,
    owner: &str,
    input_axes: &[(TermId, Vec<ScalarExpr>)],
    stages: &mut Stages,
    env: &mut Scope,
    targets: &[Target<'_>],
    checks: &mut Vec<(TermId, ScalarExpr)>,
) -> Result<bool, OptimizeError> {
    let TraversalLowering { src, inputs, params } = *lowering;
    let plan = &src.schedule(region)?.host;
    let boundary = |suffix: &str, groups| {
        StageExecution::SingleInvocation.stage(
            &format!("{name}_{suffix}"),
            owner,
            StageExecution::groups_x(groups),
        )
    };
    for (events, instruction) in &plan.code {
        if matches!(instruction, Instruction::Kernel { .. } | Instruction::Entry) {
            kernel::emit(
                lowering,
                region,
                events,
                instruction,
                targets,
                name,
                owner,
                input_axes,
                stages,
                env,
                checks,
            )?;
            if matches!(instruction, Instruction::Entry) {
                return Ok(true);
            }
            continue;
        }
        let [event] = events.as_slice() else {
            return Err(invalid("host statement"));
        };
        let site = event_number(src.dag, event.id)?;
        let (result, trips, state, fields) = match instruction {
            Instruction::Scalar(v) => {
                let value = env.expression(events, lowering, *v)?;
                env.scalars.insert(*v, value);
                continue;
            }
            Instruction::Branch {
                test,
                yes,
                no,
                result,
            } => {
                let ("Choose", [a, b]) = src.app(event.op)? else {
                    return Err(invalid("branch"));
                };
                let condition = env.scalar(lowering, *test)?.0;
                let mut arm = |body, value| {
                    let start = stages.phases.len();
                    let mut local = env.clone();
                    lower_region(
                        lowering,
                        body,
                        name,
                        owner,
                        input_axes,
                        stages,
                        &mut local,
                        &[],
                        checks,
                    )?;
                    Ok::<_, OptimizeError>((
                        start..stages.phases.len(),
                        buffer(&local.values, value)?.clone(),
                    ))
                };
                let (yes, left) = arm(*a, *yes)?;
                let (no, right) = arm(*b, *no)?;
                let dimensions = Default::default();
                let bindings = BindingAllocator::new(name, stages.next, &dimensions, None);
                let storage = bindings.reserve_buffer(
                    ScalarExpr::U32(1),
                    &left.storage.elem_ty,
                    InitialContents::Uninitialized,
                )?;
                stages.phases[yes.start].1.storage_bindings.push(storage.clone());
                let select = |x, y| {
                    if x == y {
                        x
                    } else {
                        ScalarExpr::If {
                            condition: Box::new(condition.clone()),
                            yes: Box::new(x),
                            no: Box::new(y),
                        }
                    }
                };
                let port = Buffer {
                    array: *result,
                    storage,
                    scalar: left.scalar,
                    length: select(left.length, right.length),
                    inner: left.inner.into_iter().zip(right.inner).map(|(x, y)| select(x, y)).collect(),
                };
                stages.branches.push(DispatchBranch {
                    pipeline: 0,
                    yes,
                    no,
                    condition,
                    outputs: vec![[
                        port.storage.binding.into(),
                        left.storage.binding.into(),
                        right.storage.binding.into(),
                    ]],
                });
                env.install(plan, port, &src.result_fields(event.types)?[0])?;
                continue;
            }
            Instruction::Loop {
                result,
                condition,
                state,
                fields,
            } => (result, condition, state, fields),
            _ => return Err(invalid("control instruction")),
        };
        let (kind, [_, index, body]) = src.app(event.op)? else {
            return Err(invalid("loop"));
        };
        let start = stages.phases.len();
        let mut child = env.clone();
        let mut setup = StageBuilder::new(inputs);
        let fields = src.vector(*fields)?;
        let mut roots = Vec::new();
        for &field in fields {
            if let ("Merge", [_, seed, _]) = src.app(field)? {
                if plan.blocks.contains_key(seed) && !env.values.contains_key(seed) {
                    roots.push(*seed);
                }
            }
        }
        let setup_stage = boundary(&format!("setup_{site}"), u32::from(!roots.is_empty()));
        let dimensions = Default::default();
        let bindings = BindingAllocator::new(&setup_stage.entry_point, stages.next, &dimensions, None);
        let scope = setup.bind(lowering, &roots, input_axes, &bindings)?;
        let completion = boundary(&format!("end_{site}"), 0);
        let shape_name = format!("state-{site}");
        let mut seeds = Vec::new();
        let mut arrays = Vec::new();
        let mut updates = Vec::new();
        let mut state_fields = Vec::new();
        let mut declarations = Vec::new();
        let mut final_values = Vec::new();
        for (slot, &field) in fields.iter().enumerate() {
            let out = src.physical.field(*result, slot, fields.len())?;
            let ("Merge", [param, seed, back]) = src.app(field)? else {
                return Err(invalid("loop merge"));
            };
            let length = ScalarExpr::Field {
                tuple: Box::new(ScalarExpr::Local(shape_name.clone())),
                index: slot,
            };
            if let Some(&(ty, init, step)) = plan.merges.get(&(site, *param)) {
                let ty = src.ty(ty)?;
                let scalar = extent::scalar(&ty)?;
                seeds.push(env.scalar(lowering, init)?.0);
                updates.push((slot, step));
                child.scalars.insert(*param, (length.clone(), scalar));
                env.scalars.insert(out, (length.clone(), scalar));
                if plan.blocks.contains_key(&out) {
                    let port = env.allocate(lowering, &bindings, plan, out, &ty)?;
                    declarations.push(port.storage.clone());
                    final_values.push(crate::host::ScalarTask {
                        stage: completion.entry_point.clone(),
                        destination: port.storage.binding.into(),
                        offset: 0,
                        ty: scalar,
                        value: length,
                        replaces_dispatch: false,
                    });
                    env.values.insert(out, vec![port]);
                }
                continue;
            }
            let (initial, element, seed_length, inner) = match (src.app(*seed)?, plan.blocks.get(seed)) {
                (("Param", [symbol, _]), Some(&block)) if !env.values.contains_key(seed) => {
                    let ("Device", capacity) = src.allocation(block)? else {
                        return Err(invalid("input transfer"));
                    };
                    let ("I32", [n]) = src.app(capacity)? else {
                        return Err(invalid("packed extent"));
                    };
                    let n = src.u32(*n)?;
                    let sym = src.symbol(*symbol)?;
                    let (_, ty) = params
                        .iter()
                        .find(|(id, _)| *id == sym)
                        .ok_or_else(|| invalid("seed parameter"))?;
                    let elem = rectangular_axes(ty).1;
                    let storage = bindings.reserve_buffer(
                        ScalarExpr::U32(n),
                        elem,
                        InitialContents::Uninitialized,
                    )?;
                    let b = &mut setup.shader;
                    let src_value = scope.value(src, *seed, b)?;
                    let dst = b.storage_view(bindings.declare(storage.clone()), elem, ValueRef::u32(n))?;
                    b.serial_range::<OptimizeError>(ValueRef::u32(n), |b, j| {
                        let value = b.read_item(src_value, j, elem)?;
                        let place = b.element_place(dst, j)?;
                        Ok(b.store(place, value)?)
                    })?;
                    (storage.binding, elem, ScalarExpr::U32(n), vec![])
                }
                (("Param", [symbol, _]), None) if !env.values.contains_key(seed) => {
                    let sym = src.symbol(*symbol)?;
                    let i = params
                        .iter()
                        .position(|(id, _)| *id == sym)
                        .ok_or_else(|| invalid("entry parameter"))?;
                    (
                        inputs[i].storage_binding().ok_or_else(|| invalid("loop seed binding"))?,
                        rectangular_axes(&params[i].1).1,
                        input_axes[i].1[0].clone(),
                        input_axes[i].1[1..].to_vec(),
                    )
                }
                _ => {
                    let value = buffer(&env.values, *seed)?;
                    (
                        value.storage.binding,
                        &value.storage.elem_ty,
                        value.length.clone(),
                        value.inner.clone(),
                    )
                }
            };
            let storage =
                bindings.reserve_buffer(ScalarExpr::U32(1), element, InitialContents::Uninitialized)?;

            bindings.declare(storage.clone());
            let port = Buffer {
                array: *param,
                storage,
                length,
                inner,
                scalar: false,
            };
            state_fields.push(port.clone());
            child.values.insert(*param, vec![port]);
            arrays.push((slot, *param, initial, *back, out));
            seeds.push(seed_length);
        }
        if state_fields.len() == fields.len() {
            child.values.insert(*state, state_fields);
        }
        let control = match kind {
            "ForRange" => {
                let counter =
                    bindings.reserve_buffer(ScalarExpr::U32(1), &types::i32(), InitialContents::Zeroed)?;
                child.indices.push((src.binder(*index)?.0, counter.clone()));
                DispatchLoopControl::Counted {
                    count: env.count(lowering, *trips)?,
                    index: counter.binding.into(),
                }
            }
            "WhileLoop" => DispatchLoopControl::While {
                initial_condition: None,
                condition: child.scalar(lowering, *trips)?.0,
                maximum: None,
            },
            _ => return Err(invalid("loop control")),
        };
        let setup_resources = bindings.finish();
        stages.phases.push(setup.finish(setup_stage, stages.ids.next_id(), vec![], setup_resources)?);
        lower_region(
            lowering,
            *body,
            name,
            owner,
            input_axes,
            stages,
            &mut child,
            &[],
            checks,
        )?;
        let mut next = seeds.clone();
        let mut carried = Vec::new();
        for &(slot, step) in &updates {
            next[slot] = child.scalar(lowering, step)?.0;
        }
        for (slot, p, initial, back, out) in arrays {
            let mut current = buffer(&child.values, p)?.clone();
            let value = buffer(&child.values, back)?;
            next[slot] = value.length.clone();
            carried.push(LoopCarry {
                binding: current.storage.binding.into(),
                initial: BufferSource::Binding(initial.into()),
                next: value.source(),
            });
            current.array = out;
            env.values.insert(out, vec![current]);
        }
        if fields.len() > 1 && updates.is_empty() {
            let ports = (0..fields.len())
                .map(|slot| {
                    Ok(buffer(&env.values, src.physical.field(*result, slot, fields.len())?)?.clone())
                })
                .collect::<Result<Vec<_>, OptimizeError>>()?;
            env.values.insert(*result, ports);
        }
        stages.loops.push(crate::host::DispatchLoop {
            pipeline: 0,
            setup: start,
            body: (start + 1..stages.phases.len()).collect(),
            completion: stages.phases.len(),
            test: vec![],
            control,
            carried,
            scalar_state: Some(ScalarMerge {
                name: shape_name,
                initial: ScalarExpr::Tuple(seeds),
                next: ScalarExpr::Tuple(next),
            }),
        });
        stages.phases.push(StageBuilder::new(inputs).finish(
            completion,
            stages.ids.next_id(),
            vec![],
            (declarations, final_values),
        )?);
    }
    Ok(false)
}
