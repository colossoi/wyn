//! Lower selected dispatches on either side of a loop backedge. A carried
//! array has two operands: its buffer handle and its logical extent.
use super::*;
use crate::host::{BufferSource, DispatchLoopControl, InitialContents, LoopCarry, ScalarMerge};

#[derive(Clone)]
struct Buffer {
    array: TermId,
    storage: StorageBindingDecl,
    length: ScalarExpr,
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
        let data = phase.storage_view(
            bindings.declare(self.storage.clone()),
            &self.storage.elem_ty,
            dim.device,
        )?;
        let binding = src.value_binding(self.array)?;
        scope.arrays.insert(
            data,
            binding.layout.allocate(src, phase, data, Shape::new(dim, vec![]))?,
        );
        Ok(data)
    }

    fn source(&self) -> BufferSource {
        BufferSource::Binding(self.storage.binding.into())
    }
}

// Mutable state shared by every operation in one selected host schedule.
struct Stages<'a> {
    values: LookupMap<TermId, Vec<Buffer>>,
    phases: Vec<ComputePhase>,
    next: &'a mut u32,
    ids: &'a mut wyn_base::IdSource<EntryId>,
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
    plans: &LookupMap<i64, TermId>,
    name: &str,
    owner: &str,
    input_axes: &[(TermId, Vec<ScalarExpr>)],
    targets: &[Target<'_>],
    ids: &mut wyn_base::IdSource<EntryId>,
    module: &mut ModulePublisher,
    next: &mut u32,
) -> Result<(), OptimizeError> {
    let TraversalLowering { src, inputs, params } = *lowering;
    let boundary = |suffix: &str| {
        StageExecution::SingleInvocation.stage(
            &format!("{name}_{suffix}"),
            owner,
            StageExecution::groups_x(0),
        )
    };
    let mut stages = Stages {
        values: Default::default(),
        phases: vec![],
        next,
        ids,
    };
    let mut loops = Vec::new();
    let dispatch = |stages: &mut Stages,
                    rid,
                    event: &crate::egglog::region::Event,
                    index: Option<(crate::SymbolId, &StorageBindingDecl)>| {
        let n = event_number(src.dag, event.id)?;
        let dispatch =
            src.physical.repeat_dispatches.get(&(rid, n)).ok_or_else(|| invalid("planned dispatch"))?;
        let execution = dispatch.execution;
        let StageExecution::GridStride { width: axis, .. } = execution else {
            return Err(invalid("linear dispatch"));
        };
        let ("AxisLength", [input, _]) = src.app(axis)? else {
            return Err(invalid("dispatch axis"));
        };
        let width = buffer(&stages.values, *input)?.length.clone();
        let shader = format!("{name}_stage_{}", stages.phases.len());
        let stage = execution.stage(&shader, owner, execution.grid(|_| Ok(width.clone()))?);
        let dimensions = Default::default();
        let bindings = BindingAllocator::new(&shader, stages.next, &dimensions, None);
        let mut phase = StageBuilder::new(inputs);
        let mut scope = phase.bind(lowering, &[event.op, event.args], input_axes, &bindings)?;
        let b = &mut phase.shader;
        if let Some((index, counter)) = index {
            let table =
                b.storage_view(bindings.declare(counter.clone()), &types::i32(), ValueRef::u32(1))?;
            scope.locals.insert(index, b.read_element(table, ValueRef::u32(0), &types::i32())?);
        }
        super::super::inputs::visit_operands(src, &[event.op, event.args], |term| {
            let Some(buffers) = stages.values.get(&term) else {
                return Ok(false);
            };
            let fields = buffers
                .iter()
                .map(|buffer| buffer.bind(lowering.src, b, &bindings, &mut scope))
                .collect::<Result<Vec<_>, _>>()?;
            scope.bind(term, b.pack(fields)?);
            Ok(true)
        })?;
        let [ty] = src.vector(event.types)? else {
            return Err(invalid("dispatch output type"));
        };
        let ty = src.ty(*ty)?;
        let storage = bindings.reserve_buffer(
            width.clone(),
            rectangular_axes(&ty).1,
            InitialContents::Uninitialized,
        )?;
        let target = Target {
            ty,
            destination: Destination::Buffer(bindings.declare(storage.clone())),
            output: None,
        };
        lowering.emit(*event, &scope, b, &[target], &bindings, Some(execution), None)?;
        stages.values.insert(
            dispatch.result,
            vec![Buffer {
                array: dispatch.result,
                storage,
                length: width,
            }],
        );
        stages.phases.push(phase.finish(stage, stages.ids.next_id(), vec![], bindings.finish())?);
        Ok::<_, OptimizeError>(())
    };
    for event in &src.schedule(region)?.events {
        let site = event_number(src.dag, event.id)?;
        let Some(&plan) = plans.get(&site) else {
            dispatch(&mut stages, region, event, None)?;
            continue;
        };
        let ("CountedRepeat", [result, trips, index, state, body, fields]) = src.app(plan)? else {
            return Err(invalid("counted host repeat"));
        };
        let start = stages.phases.len();
        let setup_stage = boundary(&format!("setup_{site}"));
        let dimensions = Default::default();
        let bindings = BindingAllocator::new(&setup_stage.entry_point, stages.next, &dimensions, None);
        let counter =
            bindings.reserve_buffer(ScalarExpr::U32(1), &types::i32(), InitialContents::Zeroed)?;
        let shape_name = format!("loop-shape-{site}");
        let mut seeds = Vec::new();
        let mut fields_in_order = Vec::new();
        let mut state_fields = Vec::new();
        let fields = src.vector(*fields)?;
        for (slot, &field) in fields.iter().enumerate() {
            let out = src.physical.field(*result, slot, fields.len())?;
            let ("Merge", [param, seed, back]) = src.app(field)? else {
                return Err(invalid("carried buffer"));
            };
            let (initial, element, seed_length) = match src.app(*seed)? {
                ("Param", [symbol, _]) => {
                    let sym = src.symbol(*symbol)?;
                    let i = params
                        .iter()
                        .position(|(id, _)| *id == sym)
                        .ok_or_else(|| invalid("entry parameter"))?;
                    (
                        inputs[i].storage_binding().ok_or_else(|| invalid("loop seed binding"))?,
                        rectangular_axes(&params[i].1).1,
                        input_axes[i].1[0].clone(),
                    )
                }
                _ => {
                    let value = buffer(&stages.values, *seed)?;
                    (
                        value.storage.binding,
                        &value.storage.elem_ty,
                        value.length.clone(),
                    )
                }
            };
            let storage =
                bindings.reserve_buffer(ScalarExpr::U32(1), element, InitialContents::Uninitialized)?;
            let length = ScalarExpr::Field {
                tuple: Box::new(ScalarExpr::Local(shape_name.clone())),
                index: seeds.len(),
            };
            bindings.declare(storage.clone());
            let buffer = Buffer {
                array: *param,
                storage,
                length,
            };
            state_fields.push(buffer.clone());
            stages.values.insert(*param, vec![buffer]);
            fields_in_order.push((*param, initial, *back, out));
            seeds.push(seed_length);
        }
        let declarations = bindings.finish();
        stages.phases.push(StageBuilder::new(inputs).finish(
            setup_stage,
            stages.ids.next_id(),
            vec![],
            declarations,
        )?);
        stages.values.insert(*state, state_fields.clone());
        let index = Some((src.binder(*index)?.0, &counter));
        for event in &src.schedule(*body)?.events {
            dispatch(&mut stages, *body, event, index)?;
        }
        let mut next_lengths = Vec::new();
        let mut carried = Vec::new();
        for &(param, initial, back, out) in &fields_in_order {
            let current = buffer(&stages.values, param)?.clone();
            let next = buffer(&stages.values, back)?;
            next_lengths.push(next.length.clone());
            carried.push(LoopCarry {
                binding: current.storage.binding.into(),
                initial: BufferSource::Binding(initial.into()),
                next: next.source(),
            });
            stages.values.insert(out, vec![current]);
        }
        stages.values.insert(*result, state_fields);
        loops.push(crate::host::DispatchLoop {
            pipeline: 0,
            setup: start,
            body: (start + 1..stages.phases.len()).collect(),
            completion: stages.phases.len(),
            test: vec![],
            control: DispatchLoopControl::Counted {
                count: extent::count(src, params, inputs, *trips)?,
                index: counter.binding.into(),
            },
            carried,
            scalar_state: Some(ScalarMerge {
                name: shape_name,
                initial: ScalarExpr::Tuple(seeds),
                next: ScalarExpr::Tuple(next_lengths),
            }),
        });
        stages.phases.push(StageBuilder::new(inputs).finish(
            boundary(&format!("end_{site}")),
            stages.ids.next_id(),
            vec![],
            Default::default(),
        )?);
    }
    let returned = src.schedule(region)?.result;
    let mut outputs = Vec::new();
    let mut joins = Vec::new();
    for (i, target) in targets.iter().enumerate() {
        let value = src.physical.field(returned, i, targets.len())?;
        let buffer = buffer(&stages.values, value)?;
        joins.push((target.binding()?.into(), buffer.source()));
        outputs.push(shaped_output(
            src,
            target,
            vec![buffer.length.clone()],
            None,
            InitialContents::Uninitialized,
        )?);
    }
    stages.phases.last_mut().ok_or_else(|| invalid("empty dispatch schedule"))?.1.outputs = outputs;
    Ok(module.add_dispatch_schedule(stages.phases, loops, joins)?)
}
