//! Extract the selected entry regions and publish their shader and host interfaces.
use super::extract::{extract_program, invalid, Decode};
use super::{HostPrepared, OptimizeError, Program};
use crate::interface::publish::ModulePublisher;
use crate::ssa::context::BackendGlobal;
use crate::ssa::stage::Elaborated;
use crate::CodegenTarget;
use wyn_base::{timing, IdSource};

mod compute;
mod graphics;
mod inputs;
mod values;
#[cfg(test)]
pub(super) use values::ScalarScope;

pub fn to_ssa(
    mut program: Program<HostPrepared>,
    target: CodegenTarget,
) -> Result<Elaborated, OptimizeError> {
    let extracted = timing::time("egglog / extract entries", || extract_program(&mut program.graph))?;
    if extracted.entries.is_empty() {
        return Err(invalid("program entry"));
    }
    let src = Decode {
        dag: &extracted.dag,
        types: &program.types,
        graph: &program.graph,
        spans: &extracted.spans,
        definitions: &extracted.definitions,
        physical: &extracted.physical,
    };
    let mut module = ModulePublisher::default();
    let mut ids = IdSource::new();
    let mut graphics = Vec::new();
    let mut next = 0;
    program.graph.function_entries("FirstScratchBinding", |row| {
        next = program.graph.value_to_base::<i64>(row.output)
    })?;
    let mut next = u32::try_from(next).map_err(|_| invalid("first scratch binding"))?;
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
            ("KernelBody", [owner, inputs, outputs, expr]) => {
                graphics::publish(std::mem::take(&mut graphics), &mut module)?;
                compute::lower(
                    &src,
                    name,
                    src.text(*owner)?,
                    *inputs,
                    *outputs,
                    *expr,
                    ids.next_id(),
                    &mut module,
                    &mut next,
                )?;
            }
            (stage @ ("VertexBody" | "FragmentBody"), [interface, expr]) => {
                graphics.push(graphics::lower(
                    &src,
                    &program.draws,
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
        vec![],
        entries,
        BackendGlobal { pipeline, target },
    ))
}
