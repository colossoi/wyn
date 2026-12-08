//! Extract the selected entry regions and publish their shader and host interfaces.
use super::extract::{extract_program, invalid, Decode};
use super::{HostPrepared, OptimizeError, Program};
use crate::host::{Binding, BufferUsage, FrameGraph, ModuleInterface, Pipeline};
use crate::ssa::context::BackendGlobal;
use crate::ssa::stage::Elaborated;
use crate::{BindingRef, CodegenTarget, LookupMap};
use wyn_base::{timing, IdSource};

mod compute;
mod graphics;
mod values;
#[cfg(test)]
pub(super) use values::lower_region;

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
    let mut pipeline = ModuleInterface::default();
    let mut entries = Vec::new();
    let mut ids = IdSource::new();
    let mut graphics = Vec::new();
    let mut lengths = LookupMap::default();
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
                graphics::publish(std::mem::take(&mut graphics), &mut pipeline, &mut entries)?;
                entries.push(compute::empty(&src, name, ids.next_id(), &mut pipeline)?);
            }
            ("KernelBody", [owner, inputs, outputs, expr]) => {
                graphics::publish(std::mem::take(&mut graphics), &mut pipeline, &mut entries)?;
                entries.push(compute::lower(
                    &src,
                    name,
                    src.text(*owner)?,
                    *inputs,
                    *outputs,
                    *expr,
                    ids.next_id(),
                    &mut pipeline,
                    &mut next,
                    &mut lengths,
                )?);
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
    graphics::publish(graphics, &mut pipeline, &mut entries)?;
    graphics::publish_draw_lengths(&mut pipeline, &lengths);
    connect_stage_buffers(&mut pipeline)?;
    Ok(Elaborated::from_parts(
        vec![],
        entries,
        BackendGlobal { pipeline, target },
    ))
}

fn connect_stage_buffers(pipeline: &mut ModuleInterface) -> Result<(), OptimizeError> {
    let mut producers = LookupMap::default();
    for stage in &mut pipeline.pipelines {
        let (owner, bindings) = match stage {
            Pipeline::Compute(p) => (p.stages[0].owner.as_str(), &mut p.bindings),
            Pipeline::Graphics(p) => (p.stages[0].owner.as_str(), &mut p.bindings),
        };
        for binding in bindings {
            if let Binding::StorageBuffer {
                set,
                binding,
                name,
                resource,
                usage,
                ..
            } = binding
            {
                let key = (owner.to_owned(), BindingRef::new(*set, *binding));
                match usage {
                    BufferUsage::Output => {
                        let producer = resource.clone().unwrap_or_else(|| name.clone());
                        producers.insert(key, producer);
                    }
                    BufferUsage::Input => {
                        if let Some(producer) = producers.get(&key) {
                            *resource = Some(producer.clone());
                            *usage = BufferUsage::Intermediate;
                        }
                    }
                    _ => (),
                }
            }
        }
    }
    let mut stage_edges = Vec::new();
    for (pipeline_index, entry) in pipeline.pipelines.iter().enumerate() {
        if let Pipeline::Compute(compute) = entry {
            for (stage_index, stage) in compute.stages.iter().enumerate() {
                stage_edges.extend(
                    stage.dependencies.iter().map(|&before| (before, (pipeline_index, stage_index))),
                );
            }
        }
    }
    let mut frame_graph = FrameGraph::from_selected_pipelines(&pipeline.pipelines, &stage_edges)
        .map_err(OptimizeError::Output)?;
    // Concrete aliases are known here, including reads between writes to a render target.
    let mut writers = LookupMap::<(&str, usize), usize>::default();
    let mut readers = LookupMap::<(&str, usize), Vec<usize>>::default();
    for index in 0..frame_graph.passes.len() {
        let pass = &frame_graph.passes[index];
        let owner = match &pipeline.pipelines[pass.pipeline_index] {
            Pipeline::Compute(compute) => compute.stages[pass.stage_index].owner.as_str(),
            Pipeline::Graphics(graphics) => {
                graphics.stages.first().ok_or_else(|| invalid("draw stage"))?.owner.as_str()
            }
        };
        let mut before = Vec::new();
        for access in &pass.reads {
            let key = (owner, access.resource);
            if let Some(&writer) = writers.get(&key) {
                before.push(writer);
            }
            readers.entry(key).or_default().push(index);
        }
        for access in &pass.writes {
            let key = (owner, access.resource);
            if let Some(writer) = writers.insert(key, index).filter(|&writer| writer != index) {
                before.push(writer);
            }
            before.extend(
                readers.remove(&key).unwrap_or_default().into_iter().filter(|&reader| reader != index),
            );
        }
        let dependencies = &mut frame_graph.passes[index].depends_on;
        dependencies.extend(before);
        dependencies.sort_unstable();
        dependencies.dedup();
    }
    pipeline.frame_graph = frame_graph;
    Ok(())
}
