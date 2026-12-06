//! Lower repeat plans to the host loop ABI.
use super::branch::{Bindings, finish};
use super::memory::Arrays;
use crate::egglog::OptimizeError;
use crate::egglog::extract::{Decode, invalid};
use crate::host::{
    BufferSource, DispatchLoop, DispatchLoopControl, DispatchSize, LoopCarry, ModuleInterface, ScalarSource,
};
use crate::interface::publish::EntryPoint;
use crate::ssa::builder::FuncBuilder;
use crate::types::{self, Type};
use crate::{BindingRef, EntryId, LookupMap, SymbolId};
use egglog_engine::TermId;
use wyn_base::IdSource;

pub(super) fn emit(
    src: &Decode<'_>,
    plan: TermId,
    name: &str,
    params: &[(SymbolId, Type)],
    arrays: &mut Arrays,
    bindings: &mut Bindings,
    module: &mut ModuleInterface,
    ids: &mut IdSource<EntryId>,
    stages: &mut Vec<(EntryPoint, DispatchSize)>,
) -> Result<TermId, OptimizeError> {
    let ("Repeat", [control, setup, carries, body, completion]) = src.app(plan)? else {
        return Err(invalid("repeat dispatch plan"));
    };
    let ("CountedControl", [limit, index]) = src.app(*control)? else {
        return Err(invalid("repeat control"));
    };
    let (_, index, _, _) = bindings.allocate(src, arrays, *index, |_| None)?;
    let count = arrays.planned_extent(src, *limit)?.ok_or_else(|| invalid("repeat count"))?;
    let carries = src
        .vector(*carries)?
        .iter()
        .map(|&carry| {
            let ("BufferCarry", [current, initial, next]) = src.app(carry)? else {
                return Err(invalid("repeat buffer carry"));
            };
            let (_, binding, _, _) = bindings.allocate(src, arrays, *current, |_| None)?;
            Ok((binding, *initial, *next))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let start = stages.len();
    stages.push(emit_setup(src, *setup, name, arrays, ids.next_id())?);
    for &step in src.vector(*body)? {
        stages.push(bindings.region(
            src,
            step,
            name,
            params,
            arrays,
            ids.next_id(),
            stages.len(),
            |_| None,
        )?);
    }
    let carried = carries
        .into_iter()
        .map(|(binding, initial, next)| {
            Ok(LoopCarry {
                binding: scalar_binding(binding),
                initial: buffer_source(src, arrays, bindings, initial)?,
                next: buffer_source(src, arrays, bindings, next)?,
            })
        })
        .collect::<Result<_, OptimizeError>>()?;
    module.dispatch_loops.push(DispatchLoop {
        pipeline: module.pipelines.len(),
        setup: start,
        body: (start + 1..stages.len()).collect(),
        test: vec![],
        completion: stages.len(),
        control: DispatchLoopControl::Counted {
            count,
            index: scalar_binding(index),
        },
        carried,
    });
    Ok(*completion)
}

fn emit_setup(
    src: &Decode<'_>,
    step: TermId,
    name: &str,
    arrays: &Arrays,
    id: EntryId,
) -> Result<(EntryPoint, DispatchSize), OptimizeError> {
    let ("EmptyDispatch", [launch]) = src.app(step)? else {
        return Err(invalid("repeat setup dispatch"));
    };
    let ("Launch1D", [groups, width, mode]) = src.app(*launch)? else {
        return Err(invalid("repeat setup launch"));
    };
    if !matches!(src.app(*mode)?, ("SerialRange", [])) {
        return Err(invalid("repeat setup traversal"));
    }
    let builder = FuncBuilder::new(
        arrays.inputs.iter().map(|input| input.ty.clone()).collect(),
        types::unit(),
    );
    let entry = finish(
        format!("{name}_loop_setup"),
        id,
        src.u32(*width)?,
        builder,
        LookupMap::default(),
        arrays,
    )?;
    Ok((
        entry,
        DispatchSize::Fixed {
            x: src.u32(*groups)?,
            y: 1,
            z: 1,
            explicit: true,
        },
    ))
}

fn buffer_source(
    src: &Decode<'_>,
    arrays: &Arrays,
    bindings: &Bindings,
    source: TermId,
) -> Result<BufferSource, OptimizeError> {
    let binding = match src.app(source)? {
        ("InputBinding", [symbol]) => arrays
            .parameters
            .get(&src.symbol(*symbol)?)
            .and_then(|&i| arrays.inputs[i].storage_binding())
            .ok_or_else(|| invalid("repeat input binding"))?,
        ("DestinationBinding", [destination]) => bindings.buffer(*destination)?,
        _ => return Err(invalid("repeat carry source")),
    };
    Ok(BufferSource::Binding(scalar_binding(binding)))
}

fn scalar_binding(binding: BindingRef) -> ScalarSource {
    ScalarSource::Binding {
        set: binding.set,
        binding: binding.binding,
    }
}
