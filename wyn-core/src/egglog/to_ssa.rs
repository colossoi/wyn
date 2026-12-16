//! Emit SSA and publish shader and host interfaces from the prepared program.
use super::extract::{invalid, Decode};
use super::{HostPrepared, OptimizeError, Program};
use crate::interface::publish::ModulePublisher;
use crate::ssa::context::BackendGlobal;
use crate::ssa::stage::Elaborated;
use crate::CodegenTarget;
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
        dag: &extracted.dag,
        types: program.types.arena(),
        spans: &extracted.spans,
        definitions: &extracted.definitions,
        physical: &extracted.physical,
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
        vec![],
        entries,
        BackendGlobal { pipeline, target },
    ))
}
