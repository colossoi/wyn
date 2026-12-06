use super::super::graphics::bind_inputs;
use super::super::values::{
    ArrayPlace, Destination, grid_stride, lower_pure_value, lower_region_with_arrays, store,
};
use super::memory::{Arrays, ExtentBindings, view};
use super::reduction::{grid_dispatch, physical_length};
use super::scalar::{convert, planned_extent_value};
use crate::ast::Span;
use crate::egglog::OptimizeError;
use crate::egglog::destinations::Traversal;
use crate::egglog::extract::{Decode, invalid};
use crate::flow::ExecutionModel;
use crate::host::{BufferJoin, BufferSource, DispatchSize, ScalarSource, ScalarType};
use crate::interface::publish::EntryPoint;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, Terminator, ValueRef};
use crate::types::{self, Type, TypeName};
use crate::{BindingRef, EntryId, LookupMap, ResourceAccess, SymbolId};
use egglog_engine::TermId;

#[derive(Default)]
pub(super) struct Bindings {
    buffers: LookupMap<TermId, BindingRef>,
    producers: LookupMap<TermId, usize>,
    capacities: LookupMap<BindingRef, TermId>,
}

impl Bindings {
    pub(super) fn allocate(
        &mut self,
        src: &Decode<'_>,
        arrays: &mut Arrays,
        allocation: TermId,
        output: impl FnOnce(usize) -> Option<BindingRef>,
    ) -> Result<(TermId, BindingRef, Type, TermId), OptimizeError> {
        let ("DispatchBuffer", [destination, element, capacity]) = src.app(allocation)? else {
            return Err(invalid("dispatch buffer allocation"));
        };
        let element = src.ty(*element)?;
        if let Some(&binding) = self.buffers.get(destination) {
            return Ok((*destination, binding, element, *capacity));
        }
        let binding = match src.app(*destination)? {
            ("OutputParameter", [slot]) => {
                output(src.usize(*slot)?).ok_or_else(|| invalid("dispatch output destination"))?
            }
            ("DispatchTemporary", [_, _]) => {
                let capacity = arrays
                    .planned_extent(src, *capacity)?
                    .ok_or_else(|| invalid("dispatch buffer capacity"))?;
                arrays.scratch_binding(&element, capacity)?
            }
            _ => return Err(invalid("dispatch destination")),
        };
        self.buffers.insert(*destination, binding);
        Ok((*destination, binding, element, *capacity))
    }

    pub(super) fn capacity(&self, binding: BindingRef) -> Option<TermId> {
        self.capacities.get(&binding).copied()
    }

    pub(super) fn buffer(&self, destination: TermId) -> Result<BindingRef, OptimizeError> {
        self.buffers.get(&destination).copied().ok_or_else(|| invalid("allocated dispatch destination"))
    }

    pub(super) fn region(
        &mut self,
        src: &Decode<'_>,
        step: TermId,
        name: &str,
        params: &[(SymbolId, Type)],
        arrays: &mut Arrays,
        entry_id: EntryId,
        stage: usize,
        output: impl FnOnce(usize) -> Option<BindingRef>,
    ) -> Result<(EntryPoint, DispatchSize), OptimizeError> {
        let ("RegionDispatch", [region, writer, inputs, allocation, domain, launch, groups]) =
            src.app(step)?
        else {
            return Err(invalid("region dispatch"));
        };
        let (width, dispatch) = grid_launch(src, arrays, *domain, *launch, *groups)?;
        let (destination, binding, element, capacity) = self.allocate(src, arrays, *allocation, output)?;
        self.capacities.insert(binding, capacity);
        let entry = emit_arm(
            src,
            *region,
            *writer,
            *inputs,
            self,
            format!("{name}_region_{stage}"),
            params,
            arrays,
            entry_id,
            width,
            binding,
            &element,
            *domain,
        )?;
        self.producers.insert(destination, stage);
        Ok((entry, dispatch))
    }

    pub(super) fn copy(
        &mut self,
        src: &Decode<'_>,
        step: TermId,
        locals: &LookupMap<SymbolId, ValueRef>,
        builder: &mut FuncBuilder,
        arrays: &mut Arrays,
        output: impl FnOnce(usize) -> Option<BindingRef>,
    ) -> Result<(u32, DispatchSize), OptimizeError> {
        let ("CopyBuffer", [source, allocation, extent, launch, groups]) = src.app(step)? else {
            return Err(invalid("dispatch buffer copy"));
        };
        let (width, dispatch) = grid_launch(src, arrays, *extent, *launch, *groups)?;
        let (_, target, element, capacity) = self.allocate(src, arrays, *allocation, output)?;
        self.capacities.insert(target, capacity);
        let len = emit_extent(src, arrays, builder, locals, *extent)?;
        let source = ArrayPlace::Value(view(builder, self.buffer(*source)?, &element, len)?);
        let target = ArrayPlace::Value(view(builder, target, &element, len)?);
        grid_stride(builder, len, None, width, |builder, index| {
            let value = source.read(builder, index, &element)?;
            let place = target.at(builder, index, &element)?;
            store(builder, place, value)
        })?;
        Ok((width, dispatch))
    }

    pub(super) fn publish(
        &self,
        src: &Decode<'_>,
        step: TermId,
        locals: &LookupMap<SymbolId, ValueRef>,
        builder: &mut FuncBuilder,
        arrays: &mut Arrays,
    ) -> Result<(), OptimizeError> {
        let ("PublishBuffer", [event, destination, element, extent]) = src.app(step)? else {
            return Err(invalid("publish dispatch buffer"));
        };
        let binding = self.buffer(*destination)?;
        let len = emit_extent(src, arrays, builder, locals, *extent)?;
        arrays.prefix_results.insert(*event, Some(view(builder, binding, &src.ty(*element)?, len)?));
        Ok(())
    }

    pub(super) fn join(
        &mut self,
        src: &Decode<'_>,
        step: TermId,
        locals: &LookupMap<SymbolId, ValueRef>,
        builder: &mut FuncBuilder,
        arrays: &mut Arrays,
        pipeline: usize,
        output: impl FnOnce(usize) -> Option<BindingRef>,
    ) -> Result<(BindingRef, BufferJoin), OptimizeError> {
        let ("SelectBuffer", [event, allocation, tag, yes, no, after, extent]) = src.app(step)? else {
            return Err(invalid("select buffer"));
        };
        let stage = *self.producers.get(after).ok_or_else(|| invalid("buffer join predecessor"))?;
        let source = |b: BindingRef| ScalarSource::Binding {
            set: b.set,
            binding: b.binding,
        };
        let get = |dest: &TermId| {
            self.buffers.get(dest).copied().map(source).ok_or_else(|| invalid("buffer join source"))
        };
        let cases = vec![(0, get(yes)?), (1, get(no)?)];
        let tag = planned_extent_value(src, arrays, &ExtentBindings::default(), *tag)?
            .ok_or_else(|| invalid("buffer join tag"))?;
        let (_, binding, element, _) = self.allocate(src, arrays, *allocation, output)?;
        let len = emit_extent(src, arrays, builder, locals, *extent)?;
        arrays.prefix_results.insert(*event, Some(view(builder, binding, &element, len)?));
        Ok((
            binding,
            BufferJoin {
                pipeline,
                stage,
                binding: source(binding),
                source: BufferSource::Select {
                    tag: convert(tag, ScalarType::I32)?,
                    cases,
                },
            },
        ))
    }
}

fn grid_launch(
    src: &Decode<'_>,
    arrays: &Arrays,
    domain: TermId,
    launch: TermId,
    groups: TermId,
) -> Result<(u32, DispatchSize), OptimizeError> {
    let ("Launch1D", [_, width, mode]) = src.app(launch)? else {
        return Err(invalid("grid launch"));
    };
    if !matches!(src.app(*mode)?, ("GridStride", [])) {
        return Err(invalid("grid stride traversal"));
    }
    let width = src.u32(*width)?;
    let count = arrays.planned_extent(src, domain)?.ok_or_else(|| invalid("dispatch domain"))?;
    let groups = arrays.planned_extent(src, groups)?.ok_or_else(|| invalid("dispatch groups"))?;
    Ok((width, grid_dispatch(None, count, groups)))
}

fn emit_extent(
    src: &Decode<'_>,
    arrays: &Arrays,
    builder: &mut FuncBuilder,
    locals: &LookupMap<SymbolId, ValueRef>,
    extent: TermId,
) -> Result<ValueRef, OptimizeError> {
    match src.app(extent)? {
        ("FixedExtent", [n]) => Ok(ValueRef::Const(ConstantValue::U32(src.u32(*n)?))),
        ("InputExtent", [symbol]) => {
            let symbol = src.symbol(*symbol)?;
            let binding = arrays
                .parameters
                .get(&symbol)
                .and_then(|&i| arrays.inputs[i].storage_binding())
                .ok_or_else(|| invalid("dispatch extent input binding"))?;
            physical_length(builder, binding)
        }
        ("SelectedExtent", [condition, yes, no]) => {
            let test = lower_pure_value(src, builder, locals.clone(), *condition)?;
            let yes = emit_extent(src, arrays, builder, locals, *yes)?;
            let no = emit_extent(src, arrays, builder, locals, *no)?;
            Ok(builder
                .push_inst(
                    InstKind::select(no, yes, test),
                    Type::Constructed(TypeName::UInt(32), vec![]),
                )?
                .into())
        }
        _ => Err(invalid("shader dispatch extent")),
    }
}

fn emit_arm(
    src: &Decode<'_>,
    region: TermId,
    writer: TermId,
    inputs: TermId,
    bindings: &Bindings,
    name: String,
    params: &[(SymbolId, Type)],
    arrays: &mut Arrays,
    entry_id: EntryId,
    width: u32,
    binding: BindingRef,
    element: &Type,
    extent: TermId,
) -> Result<EntryPoint, OptimizeError> {
    let mut builder = FuncBuilder::new(
        arrays.inputs.iter().map(|input| input.ty.clone()).collect(),
        types::unit(),
    );
    builder.track_buffer_accesses();
    let (mut locals, accesses) = bind_inputs(src, &mut builder, &arrays.inputs, params, region)?;
    for &input in src.vector(inputs)? {
        let (symbol, value) = match src.app(input)? {
            ("ArrayDispatchInput", [symbol, destination, element, extent]) => {
                let len = emit_extent(src, arrays, &mut builder, &locals, *extent)?;
                (
                    *symbol,
                    view(
                        &mut builder,
                        bindings.buffer(*destination)?,
                        &src.ty(*element)?,
                        len,
                    )?,
                )
            }
            ("ScalarDispatchInput", [symbol, destination, element]) => {
                let element = src.ty(*element)?;
                let value = view(
                    &mut builder,
                    bindings.buffer(*destination)?,
                    &element,
                    ValueRef::Const(ConstantValue::U32(1)),
                )?;
                let value = ArrayPlace::Value(value).read(
                    &mut builder,
                    ValueRef::Const(ConstantValue::U32(0)),
                    &element,
                )?;
                (*symbol, value)
            }
            _ => return Err(invalid("region dispatch input")),
        };
        locals.insert(src.symbol(symbol)?, value);
    }
    let length = emit_extent(src, arrays, &mut builder, &locals, extent)?;
    let dest = view(&mut builder, binding, element, length)?;
    let previous = arrays.dispatch_output.replace((writer, dest));
    let lowered = lower_region_with_arrays(
        src,
        region,
        &mut builder,
        locals,
        Destination::Buffer(dest),
        Some(Traversal::GridStride(width)),
        arrays,
    );
    arrays.dispatch_output = previous;
    lowered?;
    finish(name, entry_id, width, builder, accesses, arrays)
}

pub(super) fn finish(
    name: String,
    entry_id: EntryId,
    width: u32,
    mut builder: FuncBuilder,
    mut accesses: LookupMap<BindingRef, ResourceAccess>,
    arrays: &Arrays,
) -> Result<EntryPoint, OptimizeError> {
    builder.terminate(Terminator::Return(None))?;
    for (binding, access) in builder.take_buffer_accesses() {
        accesses.entry(binding).and_modify(|prior| *prior = prior.merge(access)).or_insert(access);
    }
    Ok(EntryPoint {
        id: entry_id,
        name,
        execution_model: ExecutionModel::Compute {
            local_size: (width, 1, 1),
        },
        body: builder.finish()?,
        parameter_inputs: (0..arrays.inputs.len()).map(|index| vec![index]).collect(),
        inputs: arrays.inputs.clone(),
        outputs: vec![],
        storage_bindings: arrays.scratch.clone(),
        stage_descriptor_storage_accesses: accesses.clone(),
        pipeline_storage_accesses: accesses,
        span: Span::generated(),
    })
}
