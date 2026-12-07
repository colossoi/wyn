//! Lower repeat plans to the host loop ABI.
use super::dispatch::{self, Step};
use super::memory::Arrays;
use super::region::{finish, Bindings};
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::host::{
    BufferSource, DispatchLoop, DispatchLoopControl, DispatchSize, LoopCarry, ModuleInterface, ScalarExpr,
    ScalarSource, ScalarType,
};
use crate::interface::publish::EntryPoint;
use crate::ssa::builder::FuncBuilder;
use crate::types;
use crate::{BindingRef, EntryId, LookupMap};
use egglog_engine::TermId;

// These two continuations record physical stage boundaries around ordinary decoded steps.
// Nested controls re-enter the same dispatcher as the enclosing region.
pub(super) fn begin(
    src: &Decode<'_>,
    plan: TermId,
    arrays: &mut Arrays,
    bindings: &mut Bindings,
    setup_stage: usize,
    steps: &mut Vec<Step>,
) -> Result<(), OptimizeError> {
    let ("Repeat", [control, setup, carries, test, _, _]) = src.app(plan)? else {
        return Err(invalid("repeat dispatch plan"));
    };
    let (allocation, scope) = match src.app(*control)? {
        ("CountedControl", [inputs, _, counter]) => {
            (*counter, bindings.host_actuals(src, arrays, *inputs)?)
        }
        ("WhileControl", [counter]) => (*counter, Default::default()),
        _ => return Err(invalid("repeat control")),
    };
    bindings.allocate(src, arrays, allocation, &scope, |_| None)?;
    for &carry in src.vector(*carries)? {
        let ("BufferCarry", [current, _, _]) = src.app(carry)? else {
            return Err(invalid("repeat carry"));
        };
        bindings.allocate(src, arrays, *current, &scope, |_| None)?;
    }
    steps.push(Step::StartBody(plan, setup_stage));
    push_steps(src, steps, *test)?;
    steps.push(dispatch::decode_step(src, *setup)?);
    Ok(())
}

pub(super) fn start_body(
    src: &Decode<'_>,
    plan: TermId,
    setup: usize,
    body_start: usize,
    steps: &mut Vec<Step>,
) -> Result<(), OptimizeError> {
    let ("Repeat", [_, _, _, _, body, _]) = src.app(plan)? else {
        return Err(invalid("repeat dispatch plan"));
    };
    steps.push(Step::FinishRepeat(plan, setup, body_start));
    push_steps(src, steps, *body)
}

pub(super) fn finish_body(
    src: &Decode<'_>,
    plan: TermId,
    setup: usize,
    body_start: usize,
    end: usize,
    arrays: &Arrays,
    bindings: &Bindings,
    module: &mut ModuleInterface,
    steps: &mut Vec<Step>,
) -> Result<(), OptimizeError> {
    let ("Repeat", [control, _, carries, _, _, completion]) = src.app(plan)? else {
        return Err(invalid("repeat dispatch plan"));
    };
    let binding = |allocation| {
        let ("DispatchBuffer", [destination, _, _]) = src.app(allocation)? else {
            return Err(invalid("repeat allocation"));
        };
        Ok::<_, OptimizeError>(scalar_binding(arrays.dispatch_binding(*destination)?))
    };
    let control = match src.app(*control)? {
        ("CountedControl", [inputs, limit, counter]) => {
            let scope = bindings.host_actuals(src, arrays, *inputs)?;
            let count =
                arrays.extent_in_scope(src, *limit, &scope)?.ok_or_else(|| invalid("repeat count"))?;
            DispatchLoopControl::Counted {
                count,
                index: binding(*counter)?,
            }
        }
        ("WhileControl", [predicate]) => DispatchLoopControl::While {
            initial_condition: None,
            maximum: None,
            condition: ScalarExpr::Read {
                source: binding(*predicate)?,
                offset: 0,
                ty: ScalarType::Bool,
            },
        },
        _ => return Err(invalid("repeat control")),
    };
    let carried = src
        .vector(*carries)?
        .iter()
        .map(|&carry| {
            let ("BufferCarry", [current, initial, next]) = src.app(carry)? else {
                return Err(invalid("repeat buffer carry"));
            };
            Ok(LoopCarry {
                binding: binding(*current)?,
                initial: buffer_source(src, arrays, *initial)?,
                next: buffer_source(src, arrays, *next)?,
            })
        })
        .collect::<Result<_, OptimizeError>>()?;
    module.dispatch_loops.push(DispatchLoop {
        pipeline: module.pipelines.len(),
        setup,
        test: (setup + 1..body_start).collect(),
        body: (body_start..end).collect(),
        completion: end,
        control,
        carried,
    });
    push_steps(src, steps, *completion)
}

fn push_steps(src: &Decode<'_>, stack: &mut Vec<Step>, steps: TermId) -> Result<(), OptimizeError> {
    for &step in src.vector(steps)?.iter().rev() {
        stack.push(dispatch::decode_step(src, step)?);
    }
    Ok(())
}

pub(super) fn emit_setup(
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

fn buffer_source(src: &Decode<'_>, arrays: &Arrays, source: TermId) -> Result<BufferSource, OptimizeError> {
    let binding = match src.app(source)? {
        ("InputBinding", [symbol]) => arrays
            .parameters
            .get(&src.symbol(*symbol)?)
            .and_then(|&i| arrays.inputs[i].storage_binding())
            .ok_or_else(|| invalid("repeat input binding"))?,
        ("DestinationBinding", [destination]) => arrays.dispatch_binding(*destination)?,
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
