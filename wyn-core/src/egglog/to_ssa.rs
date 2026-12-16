//! Emit SSA and publish shader and host interfaces from the prepared program.
use super::extract::{invalid, Callable, Decode};
use super::{HostPrepared, OptimizeError, Program};
use crate::ast::Span;
use crate::interface::publish::ModulePublisher;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::context::BackendGlobal;
use crate::ssa::stage::Elaborated;
use crate::ssa::types::{Function, Terminator};
use crate::CodegenTarget;
use crate::{types, LookupMap};
use wyn_base::IdSource;

mod compute;
mod graphics;
mod inputs;
mod values;
#[cfg(test)]
pub(super) use values::ScalarScope;

pub fn to_ssa(program: Program<HostPrepared>, target: CodegenTarget) -> Result<Elaborated, OptimizeError> {
    let HostPrepared(extracted) = program.stage;
    drop(program.graph);
    if extracted.entries.is_empty() {
        return Err(invalid("program entry"));
    }
    let src = Decode {
        callables: &Default::default(),
        dag: &extracted.dag,
        types: program.types.arena(),
        spans: &extracted.spans,
        definitions: &extracted.definitions,
        physical: &extracted.physical,
    };
    let mut callables = LookupMap::default();
    let mut functions = Vec::new();
    let mut function_ids = IdSource::new();
    let mut declarations = extracted.functions;
    declarations.sort_unstable_by_key(|(sym, _)| *sym);
    for (sym, label) in declarations {
        let Some(&definition) = src.definitions.get(&sym) else {
            return Err(invalid("callable definition"));
        };
        let (signature, name, linkage_name) = match (src.app(src.pure_result(definition)?)?, label) {
            (("Lambda", [ty, _, _]), Some(name)) => (*ty, name, None),
            (("Extern", [ty, n]), None) => {
                let name = src.text(*n)?.to_owned();
                (*ty, name.clone(), Some(name))
            }
            _ => return Err(invalid("callable signature")),
        };
        let (params, result) = types::extract_function_signature(&src.ty(signature)?);
        let id = function_ids.next_id();
        let mut b = FuncBuilder::new(params.clone(), result.clone());
        // Outlining selects only closed, event-free helpers.
        if linkage_name.is_some() {
            b.terminate(Terminator::Unreachable)?;
        } else {
            let (binders, body) = src.function_body(definition)?;
            if binders.len() != params.len() {
                return Err(invalid("helper arity"));
            }
            let mut scope = values::ScalarScope::default();
            for (i, (arg, _)) in binders.into_iter().enumerate() {
                scope.locals.insert(arg, b.get_param(i).into());
            }
            let value = scope.region(&src, body, &mut b)?;
            b.terminate(Terminator::Return(Some(value)))?;
        }
        functions.push(Function {
            id,
            name,
            linkage_name,
            body: b.finish()?,
            span: Span::generated(),
        });
        callables.insert(sym, Callable { id, params, result });
    }
    let src = Decode {
        callables: &callables,
        ..src
    };
    let mut module = ModulePublisher::default();
    let mut ids = IdSource::new();
    let mut graphics = Vec::new();
    let mut next = program.first_scratch_binding;
    for entry in extracted.entries {
        let ("EntryDef", [name, body]) = src.app(entry)? else {
            return Err(invalid("entry definition"));
        };
        let name = src.text(*name)?;
        match src.app(*body)? {
            ("EmptyBody", []) => {
                graphics::publish(std::mem::take(&mut graphics), &mut module)?;
                compute::empty(&src, *body, name, ids.next_id(), &mut module)?;
            }
            ("KernelBody", [owner, inputs, _, expr]) => {
                graphics::publish(std::mem::take(&mut graphics), &mut module)?;
                compute::lower(
                    &src,
                    name,
                    src.text(*owner)?,
                    &program.metadata.outputs,
                    *inputs,
                    *src.physical
                        .compute_outputs
                        .get(name)
                        .ok_or_else(|| invalid("entry result storage"))?,
                    *expr,
                    &mut ids,
                    &mut module,
                    &mut next,
                )?;
            }
            (stage @ ("VertexBody" | "FragmentBody"), [interface, expr]) => {
                graphics.push(graphics::lower(
                    &src,
                    &program.metadata,
                    name,
                    stage,
                    *interface,
                    *expr,
                    ids.next_id(),
                )?);
            }
            _ => return Err(OptimizeError::Unsupported("entry body during Screma migration")),
        }
    }
    graphics::publish(graphics, &mut module)?;
    let (entries, pipeline) = module.finish()?;
    Ok(Elaborated::from_parts(
        functions,
        entries,
        BackendGlobal { pipeline, target },
    ))
}
