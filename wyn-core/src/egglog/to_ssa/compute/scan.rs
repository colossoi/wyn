//! Bind the three dispatches of an egglog-selected parallel prefix.
use super::super::graphics::bind_inputs;
use super::super::values::{
    ArrayPlace, Destination, callback_body, lower_pure_value, lower_region_with_arrays, workgroup_geometry,
};
use super::dispatch::{ArrayTransfer, Length, Step};
use super::memory::{Arrays, view};
use super::reduction::{ReductionMap, collective_grid_count, grid_dispatch};
use crate::ast::Span;
use crate::egglog::OptimizeError;
use crate::egglog::collections::collection_element;
use crate::egglog::extract::{Decode, invalid};
use crate::flow::ExecutionModel;
use crate::host::{DispatchSize, ModuleInterface, ScalarExpr, ScalarSource, ScalarTask, ScalarType};
use crate::interface::publish::EntryPoint;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{BindingRef, EntryId, LookupMap, ResourceAccess, SymbolId};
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
    steps: &[Step],
    length_source: Length,
) -> Result<Plan, OptimizeError> {
    let map_number = src.fused_scan_map(name)?;
    let producer_number = src.fused_scan_producer(name)?;
    let mut scan = None;
    let mut epilogue = None;
    let mut producer = None;
    for event in src.schedule(region)?.events {
        let number = Some(src.event_number(event.id)?);
        if number == map_number || number == producer_number {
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
            if number == producer_number {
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
        } else if !src.event_has_plan(event.id, "StagedScanPrivateSeed")? && scan.replace(event).is_some() {
            return Err(invalid("chunk scan region"));
        }
    }
    let event = scan.ok_or_else(|| invalid("chunk scan event"))?;
    let output = *arrays.outputs.get(&event.id).ok_or_else(|| invalid("staged scan destination"))?;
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
    let input = match src.app(domain)? {
        ("Param", [symbol, _]) => {
            let symbol = src.symbol(*symbol)?;
            let entry = arrays.parameters.get(&symbol).and_then(|&index| arrays.inputs.get(index))
                .ok_or_else(|| invalid("scan input parameter"))?;
            let binding = entry.storage_binding().ok_or_else(|| invalid("scan input binding"))?;
            let element = entry.ty.elem_type().ok_or_else(|| invalid("scan element"))?;
            Some((binding, element.clone()))
        }
        ("RangeValue", _) => None,
        _ => return Err(invalid("staged scan input")),
    };
    let [scan_type] = src.vector(event.types)? else {
        return Err(invalid("scan type"));
    };
    let scan_element = collection_element(types::strip_existentials(&src.ty(*scan_type)?))
        .ok_or_else(|| invalid("scan output element"))?;
    let scan_element = &scan_element;
    let extent = src.planned_length(domain).ok_or_else(|| invalid("staged scan extent"))?;
    let count = arrays.planned_extent(src, extent)?.ok_or_else(|| invalid("host scan extent"))?;
    let groups = collective_grid_count(src, name, arrays.grid, &count, width)?;
    let transfer = ArrayTransfer::allocate(arrays, scan_element, groups.clone(), length_source)?;
    let carries = transfer.binding();
    let dispatch = grid_dispatch(arrays.grid, count.clone(), groups);
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let chunk_name = format!("{name}_chunks");
    let metadata = if matches!(count, ScalarExpr::U32(_)) {
        None
    } else {
        let binding = arrays.scratch_binding(&uint, ScalarExpr::U32(1))?;
        module.scalar_tasks.push(ScalarTask {
            stage: chunk_name.clone(),
            destination: ScalarSource::Binding {
                set: binding.set,
                binding: binding.binding,
            },
            offset: 0,
            ty: ScalarType::U32,
            value: count.clone(),
            replaces_dispatch: false,
        });
        Some(binding)
    };
    let length = |builder: &mut FuncBuilder| -> Result<ValueRef, OptimizeError> {
        match metadata {
            None => match count {
                ScalarExpr::U32(n) => Ok(literal(n)),
                _ => Err(invalid("fixed scan count")),
            },
            Some(binding) => {
                let extent = view(builder, binding, &uint, literal(1))?;
                ArrayPlace::Value(extent).read(builder, literal(0), &uint)
            }
        }
    };
    arrays.scan_map = epilogue;
    arrays.skipped_reduction_map = producer.map(|(event, ..)| event);
    let mut stages = Vec::with_capacity(steps.len());
    for step in steps {
        let (chunks, stage_name, width) = match *step {
            Step::ScanChunks(width) => (true, chunk_name.clone(), width),
            Step::ScanCarries(width) => (false, format!("{name}_carries"), width),
            Step::Compact { .. } | Step::Produce { .. } | Step::Continue { .. } | Step::Fold(_)
            | Step::Region(_) | Step::Repeat(_) | Step::CopyBuffer(_)
            | Step::SelectBuffer(_) | Step::PublishBuffer(_) | Step::Body(_) => {
                return Err(invalid("scan dispatch step"))
            }
        };
        let mut builder = FuncBuilder::new(
            arrays.inputs.iter().map(|i| i.ty.clone()).collect(),
            types::unit(),
        );
        let (locals, mut accesses) = bind_inputs(src, &mut builder, &arrays.inputs, params, region)?;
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
                    .map(|&capture| lower_pure_value(src, &mut builder, locals.clone(), capture))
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
        lower_region_with_arrays(
            src,
            region,
            &mut builder,
            locals,
            Destination::Virtual,
            None,
            arrays,
        )?;
        builder.terminate(Terminator::Return(None))?;
        let entry = EntryPoint {
            id: ids.next_id(),
            name: stage_name,
            execution_model: ExecutionModel::Compute {
                local_size: (width, 1, 1),
            },
            body: builder.finish()?,
            parameter_inputs: (0..arrays.inputs.len()).map(|i| vec![i]).collect(),
            inputs: arrays.inputs.clone(),
            outputs: vec![],
            storage_bindings: arrays.scratch.clone(),
            stage_descriptor_storage_accesses: accesses.clone(),
            pipeline_storage_accesses: accesses,
            span: Span::generated(),
        };
        stages.push((entry, phase_dispatch));
    }
    let len = length(apply)?;
    let result = view(apply, output, scan_element, len)?;
    let scratch = transfer.input(apply)?;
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
        accesses.insert(binding, ResourceAccess::Write);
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

fn literal(n: u32) -> ValueRef {
    ValueRef::Const(ConstantValue::U32(n))
}
