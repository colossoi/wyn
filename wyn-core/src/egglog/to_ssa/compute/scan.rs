//! Bind the three dispatches of an egglog-selected parallel prefix.
use super::super::graphics::bind_inputs;
use super::super::values::{
    ArrayPlace, callback_body, lower_bound_dispatch_members, lower_pure_value, scan_binary, workgroup_geometry,
};
use super::accumulators::{self, Continuation};
use super::dispatch::{ArrayTransfer, Length};
use super::memory::{Arrays, view};
use super::producer::Transfer;
use super::region::{Bindings, finish};
use super::reduction::{ReductionMap, grid_dispatch};
use crate::egglog::OptimizeError;
use crate::egglog::collections::collection_element;
use crate::egglog::destinations::Traversal;
use crate::egglog::extract::{Decode, invalid};
use crate::host::{DispatchSize, ModuleInterface, ScalarExpr, ScalarSource, ScalarTask, ScalarType};
use crate::interface::publish::EntryPoint;
use crate::op::BinaryOperator;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{BindingRef, EntryId, LookupMap, LookupSet, ResourceAccess, SymbolId};
use egglog_engine::TermId;
use wyn_base::IdSource;

#[derive(Clone, Copy)]
pub(in crate::egglog) enum Phase {
    Chunks {
        width: u32,
        output: ValueRef,
        carries: ValueRef,
    },
    Carries {
        width: u32,
        values: ValueRef,
    },
    Apply {
        width: u32,
        output: ValueRef,
        carries: ValueRef,
    },
}

pub(in crate::egglog) struct Map {
    pub event: TermId,
    pub callback: TermId,
    pub captures: Vec<TermId>,
    pub element: Type,
    pub output: Option<ValueRef>,
}

pub(super) struct Plan {
    pub input: Option<BindingRef>,
    pub accesses: LookupMap<BindingRef, ResourceAccess>,
    pub stages: Vec<(EntryPoint, DispatchSize)>,
    pub dispatch: DispatchSize,
}

pub(super) enum DomainLength {
    Fixed(u32),
    Uploaded(BindingRef),
}

impl DomainLength {
    pub(super) fn new(
        arrays: &mut Arrays, module: &mut ModuleInterface, stage: String, count: ScalarExpr,
    ) -> Result<Self, OptimizeError> {
        if let ScalarExpr::U32(n) = count {
            return Ok(Self::Fixed(n));
        }
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let binding = arrays.scratch_binding(&uint, ScalarExpr::U32(1))?;
        module.scalar_tasks.push(ScalarTask {
            stage,
            destination: ScalarSource::Binding { set: binding.set, binding: binding.binding },
            offset: 0,
            ty: ScalarType::U32,
            value: count,
            replaces_dispatch: false,
        });
        Ok(Self::Uploaded(binding))
    }

    pub(super) fn read(&self, builder: &mut FuncBuilder) -> Result<ValueRef, OptimizeError> {
        match *self {
            Self::Fixed(n) => Ok(literal(n)),
            Self::Uploaded(binding) => {
                let uint = Type::Constructed(TypeName::UInt(32), vec![]);
                let extent = view(builder, binding, &uint, literal(1))?;
                ArrayPlace::Value(extent).read(builder, literal(0), &uint)
            }
        }
    }
}

pub(super) fn prepare(
    src: &Decode<'_>,
    name: &str,
    region: TermId,
    params: &[(SymbolId, Type)],
    apply: &mut FuncBuilder,
    arrays: &mut Arrays,
    module: &mut ModuleInterface,
    ids: &mut IdSource<EntryId>,
    width: u32,
    carry_width: u32, roles: TermId,
    length_source: Length,
    bindings: &Bindings,
    destination: Option<BindingRef>,
) -> Result<Plan, OptimizeError> {
    let schedule = src.schedule(region)?;
    let ("BoundScan", [roles, inputs, extent, grid]) = src.app(roles)? else { return Err(invalid("bound scan")); };
    let scope = bindings.host_actuals(src, arrays, *inputs)?;
    let ("ScanValues", [scan_id, producers, maps, totals, writer]) = src.app(*roles)? else {
        return Err(invalid("scan roles"));
    };
    let (producers, maps, totals) = (src.set(*producers)?, src.set(*maps)?, src.set(*totals)?);
    let mut total = None;
    let mut phase_members = Vec::new();
    let mut scan = None;
    let mut epilogue = None;
    let mut producer = None;
    for &event in &schedule.events {
        if totals.contains(&event.id) {
            total = Some(event.id);
            continue;
        }
        if maps.contains(&event.id) || producers.contains(&event.id) {
            let callback = match src.app(event.op)? {
                ("CapturedMap", [callback]) => *callback,
                ("Map", [callbacks]) => {
                    let [callback] = src.vector(*callbacks)? else {
                        return Err(invalid("scan map callback"));
                    };
                    *callback
                }
                _ => return Err(invalid("scan map operation")),
            };
            let [domain, captures @ ..] = src.vector(event.args)? else {
                return Err(invalid("scan map arguments"));
            };
            if producers.contains(&event.id) {
                producer = Some((event.id, *domain, callback, captures));
                continue;
            }
            let [ty] = src.vector(event.types)? else {
                return Err(invalid("scan map type"));
            };
            let element = collection_element(types::strip_existentials(&src.ty(*ty)?))
                .ok_or_else(|| invalid("scan map element"))?;
            epilogue = Some(Map {
                event: event.id,
                callback,
                captures: captures.to_vec(),
                element,
                output: None,
            });
        } else {
            if event.id == *scan_id {
                scan = Some(event);
            } else if !src.event_has_plan(event.id, "StagedScanPrivateSeed")? {
                return Err(invalid("chunk scan region"));
            }
            phase_members.push(event);
        }
    }
    let event = scan.ok_or_else(|| invalid("chunk scan event"))?;
    let writer = *writer;
    let output = match destination {
        Some(binding) => binding,
        None => *arrays.outputs.get(&writer).ok_or_else(|| invalid("staged scan destination"))?,
    };
    let (operation, args) = (event.op, event.args);
    let (("Scan", [_]), [_, source]) = (src.app(operation)?, src.vector(args)?) else {
        return Err(invalid("chunk scan operands"));
    };
    let domain = if let Some((producer, domain, ..)) = producer {
        if !matches!(src.app(*source)?, ("Result", [site, _]) if *site == producer) {
            return Err(invalid("scan producer result"));
        }
        domain
    } else {
        *source
    };
    let mut actual_source = None;
    for &input in src.vector(*inputs)? {
        if let ("ArrayDispatchInput", [value, dest, elem, _]) = src.app(input)? {
            if *value == domain {
                actual_source = Some((arrays.dispatch_binding(*dest)?, src.ty(*elem)?));
                break;
            }
        }
    }
    let input = match (actual_source, src.app(domain)?) {
        (Some(source), _) => Some(source),
        (None, ("Param", [symbol, _])) => {
            let symbol = src.symbol(*symbol)?;
            let entry = arrays.parameters.get(&symbol).and_then(|&index| arrays.inputs.get(index))
                .ok_or_else(|| invalid("scan input parameter"))?;
            let binding = entry.storage_binding().ok_or_else(|| invalid("scan input binding"))?;
            let element = entry.ty.elem_type().ok_or_else(|| invalid("scan element"))?;
            Some((binding, element.clone()))
        }
        (None, ("RangeValue", _)) => None,
        _ => return Err(invalid("staged scan input")),
    };
    let [scan_type] = src.vector(event.types)? else {
        return Err(invalid("scan type"));
    };
    let scan_element = collection_element(types::strip_existentials(&src.ty(*scan_type)?))
        .ok_or_else(|| invalid("scan output element"))?;
    let scan_element = &scan_element;
    let read = |term| arrays.extent_in_scope(src, term, &scope)?.ok_or_else(|| invalid("planned scan extent"));
    let (count, groups) = (read(*extent)?, read(*grid)?);
    let transfer = ArrayTransfer::allocate(arrays, scan_element, groups.clone(), length_source)?;
    let carries = transfer.binding();
    let dispatch = grid_dispatch(arrays.grid, count.clone(), groups);
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let chunk_name = format!("{name}_chunks");
    let length_plan = DomainLength::new(arrays, module, chunk_name.clone(), count)?;
    let metadata = match length_plan { DomainLength::Uploaded(binding) => Some(binding), DomainLength::Fixed(_) => None };
    let length = |builder: &mut FuncBuilder| length_plan.read(builder);
    arrays.scan_map = epilogue;
    arrays.skipped_reduction_map = producer.map(|(event, ..)| event);
    let mut stages = Vec::with_capacity(2);
    for (chunks, stage_name, width) in [(true, chunk_name.clone(), width), (false, format!("{name}_carries"), carry_width)] {
        let mut builder = FuncBuilder::new(
            arrays.inputs.iter().map(|i| i.ty.clone()).collect(),
            types::unit(),
        );
        builder.track_buffer_accesses();
        let (mut locals, mut accesses) = bind_inputs(src, &mut builder, &arrays.inputs, params, region)?;
        let phase_dispatch = arrays.in_shader(|arrays| {
            let bound = bindings.actuals(src, *inputs, &mut builder, arrays, &mut locals, &mut scope.clone())?;
            let scratch = if chunks {
                let scratch_count = workgroup_geometry(&mut builder, arrays.grid)?.1;
                transfer.output(&mut builder, scratch_count)?
            } else {
                transfer.input(&mut builder)?
            };
            let phase_dispatch = if chunks {
                let count = length(&mut builder)?;
                arrays.fold_input = Some(match &input {
                    Some((binding, element)) => view(&mut builder, *binding, element, count)?,
                    None => lower_pure_value(src, &mut builder, locals.clone(), domain)?,
                });
                if let Some((_, _, callback, captures)) = producer {
                    let (params, body) = callback_body(src, callback)?;
                    if params.len() != 1 + captures.len() {
                        return Err(invalid("scan producer capture arity"));
                    }
                    let captures = captures
                        .iter()
                        .map(|&capture| match bound.get(&capture) {
                            Some(&value) => Ok(value),
                            None => lower_pure_value(src, &mut builder, locals.clone(), capture),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    arrays.reduction_map = Some(ReductionMap {
                        params,
                        body,
                        captures,
                    });
                }
                arrays.scan_phase = Some(Phase::Chunks {
                    width,
                    output: view(&mut builder, output, scan_element, count)?,
                    carries: scratch,
                });
                accesses.insert(output, ResourceAccess::Write);
                accesses.insert(carries, ResourceAccess::Write);
                if let Some(binding) = metadata {
                    accesses.insert(binding, ResourceAccess::Read);
                }
                dispatch.clone()
            } else {
                arrays.reduction_map = None;
                arrays.fold_input = Some(scratch);
                arrays.scan_phase = Some(Phase::Carries {
                    width,
                    values: scratch,
                });
                if let Some((binding, _)) = &input {
                    accesses.remove(binding);
                }
                accesses.insert(carries, ResourceAccess::ReadWrite);
                DispatchSize::Fixed {
                    x: 1,
                    y: 1,
                    z: 1,
                    explicit: true,
                }
            };
            lower_bound_dispatch_members(src, &mut builder, locals, arrays, &phase_members, &[], Traversal::SerialRange, bound)?;
            Ok::<_, OptimizeError>(phase_dispatch)
        })?;
        let entry = finish(stage_name, ids.next_id(), width, builder, accesses, arrays)?;
        stages.push((entry, phase_dispatch));
    }
    let len = length(apply)?;
    let result = view(apply, output, scan_element, len)?;
    if destination.is_some() {
        let fixed = match length_plan { DomainLength::Fixed(n) => Some(n), DomainLength::Uploaded(_) => None };
        let published = ArrayTransfer::with_extent(output, scan_element, metadata, fixed);
        arrays.transfers.insert(writer, Transfer::Array(published));
    }
    let scratch = transfer.input(apply)?;
    if let Some(total) = total {
        // Every chunk publishes its identity on empty input. The grid has at least
        // one workgroup, so its final inclusive carry is also the empty fold.
        let groups = workgroup_geometry(apply, arrays.grid)?.1;
        let last = scan_binary(apply, BinaryOperator::Subtract, groups, literal(1), &uint)?;
        let value = ArrayPlace::Value(scratch).read(apply, last, scan_element)?;
        arrays.prefix_results.insert(total, Some(value));
    }
    arrays.fold_input = Some(result);
    arrays.scan_phase = Some(Phase::Apply {
        width,
        output: result,
        carries: scratch,
    });
    let mapped = if let Some(epilogue) = &mut arrays.scan_map {
        let binding =
            *arrays.outputs.get(&epilogue.event).ok_or_else(|| invalid("scan map destination"))?;
        let dest = view(apply, binding, &epilogue.element, len)?;
        epilogue.output = Some(dest);
        Some(binding)
    } else {
        None
    };
    let mut accesses = LookupMap::default();
    accesses.insert(output, ResourceAccess::ReadWrite);
    if let Some(binding) = mapped {
        accesses.entry(binding).and_modify(|a| *a = a.merge(ResourceAccess::Write))
            .or_insert(ResourceAccess::Write);
    }
    accesses.insert(carries, ResourceAccess::Read);
    if let Some(binding) = metadata {
        accesses.insert(binding, ResourceAccess::Read);
    }
    Ok(Plan {
        input: input.map(|(binding, _)| binding),
        accesses,
        stages,
        dispatch,
    })
}

pub(super) fn region(
    src: &Decode<'_>, step: TermId, name: &str, params: &[(SymbolId, Type)], arrays: &mut Arrays,
    bindings: &mut Bindings, module: &mut ModuleInterface, ids: &mut IdSource<EntryId>, carry_width: u32, roles: TermId,
    prefix: &mut Vec<(EntryPoint, DispatchSize)>, consumer: &mut FuncBuilder,
    output: impl FnOnce(usize) -> Option<BindingRef>,
) -> Result<(), OptimizeError> {
    let ("RegionDispatch", [region, writer, inputs, allocation, extent, launch, groups]) = src.app(step)? else {
        return Err(invalid("scheduled scan region"));
    };
    let ("Launch1D", [_, width_term, traversal]) = src.app(*launch)? else { return Err(invalid("scan launch")); };
    let scope = bindings.host_actuals(src, arrays, *inputs)?;
    if matches!(src.app(*traversal)?, ("AccumulateLanes", _)) {
        let (_, target, element, _) = bindings.allocate(src, arrays, *allocation, &scope, output)?;
        let c = Continuation { bindings, scope: &scope, actuals: *inputs, length: *extent, groups: *groups,
                               writer: *writer, output: target, element };
        let width = src.u32(*width_term)?;
        let (_, [id, _]) = src.app(*writer)? else { return Err(invalid("accumulator writer")); };
        let name = format!("{name}_stream_{}", src.event_number(*id)?);
        let mut b = FuncBuilder::new(arrays.inputs.iter().map(|i| i.ty.clone()).collect(), types::unit());
        b.track_buffer_accesses();
        let plan = arrays.in_shader(|a| accumulators::prepare(src, &name, *region, params, *traversal, width,
            carry_width, &mut b, a, module, ids, |_| None, &mut LookupMap::default(), &mut LookupSet::default(), Some(&c)))?;
        prefix.extend(plan.stages);
        prefix.push((finish(format!("{name}_apply"), ids.next_id(), width, b, LookupMap::default(), arrays)?, plan.dispatch));
        return Ok(());
    }
    let (("EventProducer", [writer]), ("Launch1D", [_, width, traversal])) = (src.app(*writer)?, src.app(*launch)?) else {
        return Err(invalid("scan destination producer"));
    };
    if !matches!(src.app(*traversal)?, ("StagedScan", [])) { return Err(invalid("scan traversal")); }
    let width = src.u32(*width)?;
    let (_, output, _, _) = bindings.allocate(src, arrays, *allocation, &scope, output)?;
    let name = format!("{name}_scan_{}", src.event_number(*writer)?);
    let mut builder = FuncBuilder::new(arrays.inputs.iter().map(|i| i.ty.clone()).collect(), types::unit());
    builder.track_buffer_accesses();
    let (mut locals, mut accesses) = bind_inputs(src, &mut builder, &arrays.inputs, params, *region)?;
    let entry_grid = arrays.grid.take();
    let schedule = src.schedule(*region)?;
    let plan = arrays.in_shader(|arrays| {
        let bound = bindings.actuals(src, *inputs, &mut builder, arrays, &mut locals, &mut scope.clone())?;
        let plan = prepare(src, &name, *region, params, &mut builder, arrays, module, ids, width,
            carry_width, roles, Length::BufferCapacity, bindings, Some(output))?;
        lower_bound_dispatch_members(src, &mut builder, locals, arrays, &schedule.events, &[], Traversal::SerialRange, bound)?;
        Ok::<_, OptimizeError>(plan)
    });
    arrays.grid = entry_grid;
    let plan = plan?;
    arrays.fold_input = None;
    arrays.scan_phase = None;
    arrays.skipped_reduction_map = None;
    if let Some(input) = plan.input { accesses.remove(&input); }
    accesses.extend(plan.accesses);
    prefix.extend(plan.stages);
    let entry = finish(format!("{name}_apply"), ids.next_id(), width, builder, accesses, arrays)?;
    prefix.push((entry, plan.dispatch));
    for e in &schedule.events { arrays.prefix_results.insert(e.id, None); }
    let export = arrays.transfers.get(writer).ok_or_else(|| invalid("completed scan export"))?;
    let view = export.read(consumer, &mut arrays.flat_layouts)?;
    arrays.prefix_results.insert(*writer, Some(view));
    Ok(())
}

fn literal(n: u32) -> ValueRef {
    ValueRef::Const(ConstantValue::U32(n))
}
