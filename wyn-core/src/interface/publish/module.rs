//! Publish complete physical pipelines together with their shader entries.
use super::{
    append_fragment_outputs, append_vertex_inputs, pipeline_bindings, reconcile_storage_binding_access,
    BindingInterface, DescriptorError, DescriptorLayout, EntryInput, EntryOutput, EntryPoint,
};
use crate::host::{
    Access, Binding, BufferUsage, ComputePipeline, DispatchLoop, Expr, FrameGraph, GraphicsInvocation,
    GraphicsPipeline, GraphicsStage, ModuleInterface, Pipeline, ShaderStage, SourceResultBinding,
};
use crate::ssa::types::EntryPoint as ShaderEntry;
use crate::{BindingRef, LookupMap, ResourceAccess};
use std::num::NonZeroU32;

#[derive(Default)]
pub(crate) struct ModulePublisher {
    module: ModuleInterface,
    entries: Vec<ShaderEntry>,
    lengths: LookupMap<BindingRef, (usize, Expr)>,
}

impl ModulePublisher {
    pub(crate) fn add_dispatch_schedule(
        &mut self,
        phases: Vec<super::ComputePhase>,
        mut loops: Vec<DispatchLoop>,
        mut branches: Vec<crate::host::DispatchBranch>,
        outputs: Vec<(crate::host::ScalarSource, crate::host::BufferSource)>,
    ) -> Result<(), DescriptorError> {
        let pipeline = self.module.pipelines.len();
        let last = phases.len() - 1;
        for region in &mut loops {
            region.pipeline = pipeline;
        }
        self.add_compute_phases(phases)?;
        self.module.buffer_joins.extend(outputs.into_iter().map(|(binding, source)| {
            crate::host::BufferJoin {
                pipeline,
                stage: last,
                binding,
                source,
            }
        }));
        self.module.dispatch_loops.extend(loops);
        for branch in &mut branches {
            branch.pipeline = pipeline;
        }
        self.module.dispatch_branches.extend(branches);
        Ok(())
    }

    pub(crate) fn add_compute_phases(
        &mut self,
        mut phases: Vec<super::ComputePhase>,
    ) -> Result<(), DescriptorError> {
        let ((last, final_entry, _), earlier) =
            phases.split_last_mut().ok_or_else(|| DescriptorError("empty compute pipeline".into()))?;
        for (_, entry, _) in earlier {
            entry.outputs.extend(
                final_entry
                    .outputs
                    .iter()
                    .filter(|out| {
                        out.storage_binding().is_some_and(|binding| {
                            entry.stage_descriptor_storage_accesses.contains_key(&binding)
                        })
                    })
                    .cloned(),
            );
        }
        let owner = last.owner.clone();
        let entries = phases.iter().rev().map(|(_, entry, _)| entry.into()).collect::<Vec<_>>();
        let mut bindings = pipeline_bindings(&entries, &owner)?;
        let index = self.module.pipelines.len();
        for (ordinal, (stage, entry, _)) in phases.iter_mut().enumerate() {
            if ordinal > 0 {
                stage.dependencies.push((index, ordinal - 1));
            }
            for (i, binding) in bindings.iter().enumerate() {
                if let Some((set, slot)) = binding.slot() {
                    if let Some(access) =
                        entry.stage_descriptor_storage_accesses.get(&BindingRef::new(set, slot))
                    {
                        stage.uses.record(
                            i,
                            match access {
                                ResourceAccess::Read => Access::ReadOnly,
                                ResourceAccess::Write => Access::WriteOnly,
                                ResourceAccess::ReadWrite => Access::ReadWrite,
                            },
                        );
                    }
                } else {
                    stage.uses.record(i, Access::ReadOnly);
                }
            }
        }
        reconcile_storage_binding_access(&mut bindings, phases.iter().map(|(stage, _, _)| &stage.uses));
        let (stage, entry, _) = phases.last_mut().unwrap();
        self.publish_results(index, &owner, &mut entry.outputs);
        let (x, y, z) = stage.workgroup_size;
        let mut stages = Vec::with_capacity(phases.len());
        for (stage, mut entry, tasks) in phases {
            stages.push(stage);
            entry.pipeline_storage_accesses.clone_from(&entry.stage_descriptor_storage_accesses);
            self.module.scalar_tasks.extend(tasks);
            self.entries.push(entry.into_shader());
        }
        self.module.pipelines.push(Pipeline::Compute(ComputePipeline {
            stages,
            bindings,
            default_total_threads: NonZeroU32::new(x * y * z),
        }));
        Ok(())
    }

    pub(crate) fn add_host_views(
        &mut self,
        owner: &str,
        inputs: &[EntryInput],
        mut outputs: Vec<EntryOutput>,
    ) -> Result<(), DescriptorError> {
        let interface = BindingInterface {
            name: owner,
            inputs,
            outputs: &outputs,
            storage_bindings: &[],
        };
        let bindings = pipeline_bindings(&[interface], owner)?;
        let index = self.module.pipelines.len();
        let fields: Vec<_> = inputs.iter().filter(|i| i.push_constant().is_some()).map(|i| &i.ty).collect();
        if let Some(layout) = crate::ssa::layout::std430_struct_layout(&fields) {
            self.module.host_parameter_layouts.insert(index, (layout.size, layout.member_offsets));
        }
        self.publish_results(index, owner, &mut outputs);
        self.module.pipelines.push(Pipeline::Compute(ComputePipeline {
            stages: vec![],
            bindings,
            default_total_threads: None,
        }));
        Ok(())
    }

    fn publish_results(&mut self, index: usize, owner: &str, outputs: &mut [EntryOutput]) {
        for output in outputs {
            let Some(binding) = output.storage_binding() else {
                continue;
            };
            if let Some(length) = output.host.elements.take() {
                self.lengths.insert(binding, (index, length));
            }
            if let Some(result) = output.host.result.take() {
                for crate::interface::SourceResult {
                    index: ordinal,
                    name,
                    kind,
                } in result.aliases
                {
                    self.module.source_results.push(SourceResultBinding {
                        entry: owner.into(),
                        name,
                        kind,
                        result: ordinal,
                        layout: result.layout.clone(),
                        element_axes: result.element_axes,
                        shape: result.shape.clone(),
                        pipeline_index: index,
                        set: binding.set,
                        binding: binding.binding,
                    });
                }
            }
        }
    }

    pub(crate) fn add_draw(
        &mut self,
        owner: String,
        operation: u32,
        invocation: GraphicsInvocation,
        mut vertex: EntryPoint,
        mut fragment: EntryPoint,
    ) -> Result<(), DescriptorError> {
        let bindings = pipeline_bindings(&[(&vertex).into(), (&fragment).into()], &owner)?;
        let mut accesses = vertex.stage_descriptor_storage_accesses.clone();
        for (&binding, &access) in &fragment.stage_descriptor_storage_accesses {
            accesses.entry(binding).and_modify(|old| *old = old.merge(access)).or_insert(access);
        }
        vertex.pipeline_storage_accesses = accesses.clone();
        fragment.pipeline_storage_accesses = accesses;
        let mut graphics = GraphicsPipeline {
            source_operation: Some(operation),
            invocation,
            stages: vec![],
            bindings,
            vertex_inputs: vec![],
            fragment_outputs: vec![],
        };
        append_vertex_inputs(&mut graphics.vertex_inputs, &vertex);
        append_fragment_outputs(&mut graphics.fragment_outputs, &fragment);
        for (entry, kind) in [(vertex, ShaderStage::Vertex), (fragment, ShaderStage::Fragment)] {
            let mut stage = GraphicsStage {
                entry_point: entry.name.clone(),
                owner: owner.clone(),
                stage: kind,
                uses: Default::default(),
            };
            for (i, binding) in graphics.bindings.iter().enumerate() {
                if let Some((set, slot)) = binding.slot() {
                    if entry.stage_descriptor_storage_accesses.contains_key(&BindingRef::new(set, slot))
                        || !matches!(binding, Binding::StorageBuffer { .. })
                    {
                        stage.uses.record(i, Access::ReadOnly);
                    }
                }
            }
            graphics.stages.push(stage);
            self.entries.push(entry.into_shader());
        }
        reconcile_storage_binding_access(&mut graphics.bindings, graphics.stages.iter().map(|s| &s.uses));
        self.module.pipelines.push(Pipeline::Graphics(graphics));
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<(Vec<ShaderEntry>, ModuleInterface), DescriptorError> {
        DescriptorLayout::from_pipeline(&self.module)?;
        for pipeline in &mut self.module.pipelines {
            let Pipeline::Graphics(graphics) = pipeline else {
                continue;
            };
            if let Some(buffer) = graphics.invocation.draw.counted_buffer_mut() {
                if let Some(length) = self.lengths.get(&BindingRef::new(buffer.set, buffer.binding)) {
                    buffer.elements = Some(length.clone());
                }
            }
        }
        connect_stage_buffers(&mut self.module)?;
        Ok((self.entries, self.module))
    }
}

fn connect_stage_buffers(pipeline: &mut ModuleInterface) -> Result<(), DescriptorError> {
    let mut producers = LookupMap::default();
    for stage in &mut pipeline.pipelines {
        let (owner, bindings) = match stage {
            Pipeline::Compute(p) if p.stages.is_empty() => continue,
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
    let mut frame_graph =
        FrameGraph::from_selected_results(&pipeline.pipelines, &pipeline.source_results, &stage_edges)
            .map_err(DescriptorError)?;
    // Concrete aliases are known here, including reads between writes to a render target.
    let mut writers = LookupMap::<(&str, usize), usize>::default();
    let mut readers = LookupMap::<(&str, usize), Vec<usize>>::default();
    for index in 0..frame_graph.passes.len() {
        let pass = &frame_graph.passes[index];
        let owner = match &pipeline.pipelines[pass.pipeline_index] {
            Pipeline::Compute(compute) => compute.stages[pass.stage_index].owner.as_str(),
            Pipeline::Graphics(graphics) => graphics
                .stages
                .first()
                .ok_or_else(|| DescriptorError("expected draw stage".into()))?
                .owner
                .as_str(),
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
