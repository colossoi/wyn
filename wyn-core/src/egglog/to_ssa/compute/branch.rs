use super::super::graphics::bind_inputs;
use super::super::values::{lower_pure_value, lower_region_with_arrays, Destination};
use super::memory::{view, Arrays, ExtentBindings};
use super::reduction::{grid_dispatch, physical_length};
use super::scalar::{convert, planned_extent_value};
use crate::ast::Span;
use crate::egglog::destinations::Traversal;
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::flow::ExecutionModel;
use crate::host::{BufferJoin, BufferSource, DispatchSize, ScalarSource, ScalarType};
use crate::interface::publish::EntryPoint;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, Terminator, ValueRef};
use crate::types::{self, Type, TypeName};
use crate::{BindingRef, EntryId, LookupMap, SymbolId};
use egglog_engine::TermId;

#[derive(Default)]
pub(super) struct Bindings {
    buffers: LookupMap<TermId, BindingRef>,
    producers: LookupMap<TermId, usize>,
    capacities: LookupMap<BindingRef, TermId>,
}

impl Bindings {
    fn allocate(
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
        let ("RegionDispatch", [region, writer, allocation, domain, launch, groups]) = src.app(step)?
        else {
            return Err(invalid("region dispatch"));
        };
        let ("Launch1D", [_, width, mode]) = src.app(*launch)? else {
            return Err(invalid("region launch"));
        };
        if !matches!(src.app(*mode)?, ("GridStride", [])) {
            return Err(invalid("region dispatch traversal"));
        }
        let width = src.u32(*width)?;
        let (destination, binding, element, capacity) = self.allocate(src, arrays, *allocation, output)?;
        self.capacities.insert(binding, capacity);
        let count = arrays.planned_extent(src, *domain)?.ok_or_else(|| invalid("dispatch domain"))?;
        let groups = arrays.planned_extent(src, *groups)?.ok_or_else(|| invalid("dispatch groups"))?;
        let entry = emit_arm(
            src,
            *region,
            *writer,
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
        Ok((entry, grid_dispatch(None, count, groups)))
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
        let binding = *self.buffers.get(destination).ok_or_else(|| invalid("published destination"))?;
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
    let (locals, mut accesses) = bind_inputs(src, &mut builder, &arrays.inputs, params, region)?;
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
