use std::collections::BTreeSet;
use std::fmt::Write;

mod device_loop;

use device_loop::{DeviceLoop, DeviceLoops};

use crate::{
    Access, Allocation, Binding, BlendMode, BufferLen, BufferSource, CullMode, DepthTest, DrawCall, Entry,
    Expr, FillMode, FrameResourceKind, FrontFace, HostError, IndexFormat, Operation, Pipeline,
    PrimitiveTopology, Program, ResourceId, ResultLayout, ResultScalar, ResultShape, SamplerBindingType,
    ScalarSource, Scissor, ShaderFormat, ShaderStage, StorageImageFormat, TextureSampleType,
    TextureViewDimension, UniformMember, VertexFormat, Viewport,
};

pub(crate) fn symbol(name: &str) -> String {
    let mut out = String::from("source-");
    for byte in name.bytes() {
        if byte.is_ascii_alphanumeric() && !byte.is_ascii_uppercase() {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("-{:02x}-", byte));
        }
    }
    out
}

fn string(value: &str) -> String {
    format!("\"{}\"", value.replace('\\', "\\\\").replace('"', "\\\""))
}
fn resource(id: ResourceId) -> String {
    format!("resource-{}", id.0)
}
fn access(value: &Access) -> &'static str {
    match value {
        Access::ReadOnly => ":read",
        Access::WriteOnly => ":write",
        Access::ReadWrite => ":read-write",
    }
}
pub(crate) fn format_name(format: StorageImageFormat) -> &'static str {
    match format {
        StorageImageFormat::Rgba8Unorm => "rgba8unorm",
        StorageImageFormat::Rgba16Float => "rgba16float",
        StorageImageFormat::Rgba32Float => "rgba32float",
        StorageImageFormat::R32Float => "r32float",
    }
}
fn dimension(d: &TextureViewDimension) -> &'static str {
    match d {
        TextureViewDimension::D1 => ":d1",
        TextureViewDimension::D2 => ":d2",
        TextureViewDimension::D2Array => ":d2-array",
        TextureViewDimension::Cube => ":cube",
        TextureViewDimension::CubeArray => ":cube-array",
        TextureViewDimension::D3 => ":d3",
    }
}
fn sampler(k: &SamplerBindingType) -> &'static str {
    match k {
        SamplerBindingType::Filtering => ":filtering",
        SamplerBindingType::NonFiltering => ":non-filtering",
        SamplerBindingType::Comparison => ":comparison",
    }
}
pub(crate) fn comparison(d: DepthTest) -> &'static str {
    match d {
        DepthTest::Disabled => "disabled",
        DepthTest::Never => "never",
        DepthTest::Less => "less",
        DepthTest::LessEqual => "less-equal",
        DepthTest::Equal => "equal",
        DepthTest::GreaterEqual => "greater-equal",
        DepthTest::Greater => "greater",
        DepthTest::Always => "always",
    }
}
fn vertex_type(v: &VertexFormat) -> String {
    let (scalar, count) = match v {
        VertexFormat::Float32 => ("f32", 1),
        VertexFormat::Float32x2 => ("f32", 2),
        VertexFormat::Float32x3 => ("f32", 3),
        VertexFormat::Float32x4 => ("f32", 4),
        VertexFormat::Sint32 => ("i32", 1),
        VertexFormat::Sint32x2 => ("i32", 2),
        VertexFormat::Sint32x3 => ("i32", 3),
        VertexFormat::Sint32x4 => ("i32", 4),
        VertexFormat::Uint32 => ("u32", 1),
        VertexFormat::Uint32x2 => ("u32", 2),
        VertexFormat::Uint32x3 => ("u32", 3),
        VertexFormat::Uint32x4 => ("u32", 4),
    };
    if count == 1 {
        format!(":{scalar}")
    } else {
        format!("(:vector :{scalar} {count})")
    }
}

impl Expr {
    pub fn to_whl(&self) -> Result<String, HostError> {
        Ok(match self {
            Self::Scalar(value) => format!(
                "(i64 {})",
                crate::scalar_emit::whl_scalar(value, &crate::ScalarSource::resource)?
            ),
            Self::BufferLength { source, stride } => format!(
                "(floor (i64 (gpu-buffer-size {})) {stride})",
                resource(source.resource()?)
            ),
            Self::Integer(n) => format!("(i64 {n})"),
            Self::Input(n) => format!("(i64 {n})"),
            Self::BufferSize(r) => format!("(i64 (gpu-buffer-size {}))", resource(*r)),
            Self::ReadScalar {
                resource: r,
                offset,
                signed,
            } => format!(
                "(i64 (gpu-read-scalar {} {offset} '{}))",
                resource(*r),
                if *signed { "i32" } else { "u32" }
            ),
            Self::TextureDimension { source, axis } => format!(
                "(i64 (gpu-texture-dimension {} 0 '{}))",
                resource(source.resource()?),
                match axis {
                    0 => "width",
                    1 => "height",
                    _ => "depth-or-layers",
                }
            ),
            Self::Add(a, b) => format!("(+ {} {})", a.to_whl()?, b.to_whl()?),
            Self::Subtract(a, b) => format!("(- {} {})", a.to_whl()?, b.to_whl()?),
            Self::Multiply(a, b) => format!("(* {} {})", a.to_whl()?, b.to_whl()?),
            Self::Floor(a, b) => format!("(floor {} {})", a.to_whl()?, b.to_whl()?),
            Self::Ceiling(a, b) => format!("(ceiling {} {})", a.to_whl()?, b.to_whl()?),
            Self::Min(a, b) => format!("(min {} {})", a.to_whl()?, b.to_whl()?),
            Self::Max(a, b) => format!("(max {} {})", a.to_whl()?, b.to_whl()?),
        })
    }
}

impl Program {
    /// Render a host artifact referencing a sibling shader module.
    pub fn to_whl(&self, module_path: &str, format: ShaderFormat) -> Result<String, HostError> {
        let mut out = String::from("(define-host-program :version 1)\n");
        writeln!(
            out,
            "(define-gpu-module 'shaders :format :{} :path {})\n",
            match format {
                ShaderFormat::Spirv => "spirv",
                ShaderFormat::Wgsl => "wgsl",
            },
            string(module_path)
        )?;
        for (p, pipeline) in self.interface.pipelines.iter().enumerate() {
            match pipeline {
                Pipeline::Compute(c) => {
                    for (s, stage) in c.stages.iter().enumerate() {
                        writeln!(out,"(define-gpu-kernel 'kernel-{p}-{s}\n  :module 'shaders :entry {}\n  :workgroup-size '({} {} {})",string(&stage.entry_point),stage.workgroup_size.0,stage.workgroup_size.1,stage.workgroup_size.2)?;
                        self.write_parameters(&mut out, p, Some(s), format)?;
                        writeln!(out, ")\n")?;
                    }
                }
                Pipeline::Graphics(g) => {
                    writeln!(out, "(define-gpu-graphics 'graphics-{p}")?;
                    for (kind, label) in [
                        (ShaderStage::Vertex, "vertex"),
                        (ShaderStage::Fragment, "fragment"),
                    ] {
                        match g.stages.iter().find(|s| s.stage == kind) {
                            Some(stage) => {
                                writeln!(out, "  :{label} '(shaders {})", string(&stage.entry_point))?
                            }
                            None => writeln!(out, "  :{label} nil")?,
                        }
                    }
                    self.write_parameters(&mut out, p, None, format)?;
                    write!(out, "\n  :vertex-inputs '(")?;
                    for a in &g.vertex_inputs {
                        write!(
                            out,
                            "({} {} {} {} 0 :vertex)",
                            a.slot,
                            symbol(&a.name),
                            vertex_type(&a.format),
                            a.format.byte_size()
                        )?;
                    }
                    write!(out, ")\n  :color-outputs '(")?;
                    for a in &g.fragment_outputs {
                        write!(out, "({} :caller)", a.location)?;
                    }
                    let r = g.invocation.raster_state;
                    let f = g.invocation.fragment_state;
                    writeln!(
                        out,
                        ")\n  :depth-format {} :samples 1",
                        if f.depth_test == DepthTest::Disabled { "nil" } else { ":depth32float" }
                    )?;
                    writeln!(
                        out,
                        "  :topology :{} :front-face :{} :cull :{} :fill :{}",
                        match g.invocation.topology {
                            PrimitiveTopology::TriangleList => "triangle-list",
                            PrimitiveTopology::TriangleStrip => "triangle-strip",
                            PrimitiveTopology::LineList => "line-list",
                            PrimitiveTopology::LineStrip => "line-strip",
                            PrimitiveTopology::PointList => "point-list",
                        },
                        match r.front_face {
                            FrontFace::Clockwise => "clockwise",
                            FrontFace::CounterClockwise => "counter-clockwise",
                        },
                        match r.cull {
                            CullMode::None => "none",
                            CullMode::Front => "front",
                            CullMode::Back => "back",
                        },
                        match r.fill {
                            FillMode::Fill => "fill",
                            FillMode::Line => "line",
                            FillMode::Point => "point",
                        }
                    )?;
                    writeln!(
                        out,
                        "  :depth-test :{} :depth-write {} :blend :{} :color-write {})\n",
                        comparison(f.depth_test),
                        if f.depth_write { "t" } else { "nil" },
                        match f.blend {
                            BlendMode::Replace => "replace",
                            BlendMode::SourceOver => "source-over",
                            BlendMode::Add => "add",
                        },
                        if f.color_write { "t" } else { "nil" }
                    )?;
                }
            }
        }
        for entry in &self.entries {
            let loops = self.device_loops(entry)?;
            for plan in loops.values() {
                plan.write_kernels(&mut out)?;
            }
            self.write_entry(&mut out, entry, &loops)?;
        }
        Ok(out)
    }

    pub fn parameter_indices(&self, p: usize, stage: Option<usize>) -> Vec<usize> {
        match (&self.interface.pipelines[p], stage) {
            (Pipeline::Compute(c), Some(s)) => {
                let uses = &c.stages[s].uses;
                let mut indices = uses.reads.iter().chain(&uses.writes).copied().collect::<Vec<_>>();
                indices.sort_unstable();
                indices.dedup();
                indices
            }
            _ => (0..self.bindings(p).len()).collect(),
        }
    }

    fn write_parameters(
        &self,
        out: &mut String,
        p: usize,
        stage: Option<usize>,
        format: ShaderFormat,
    ) -> Result<(), HostError> {
        let indices = self.parameter_indices(p, stage);
        write!(out, "  :parameters '(")?;
        for &b in &indices {
            let binding = self.shader_binding(p, stage, b, format)?;
            write!(out, "\n    (argument-{b} {})", self.binding_description(&binding))?;
        }
        write!(out, ")\n  :abi '(")?;
        for &b in &indices {
            let binding = &self.bindings(p)[b];
            match binding {
                Binding::PushConstant { offset, size, .. } => {
                    write!(out, "\n    (argument-{b} :push-constant {offset} {size})")?
                }
                _ => {
                    let Some((set, slot)) = binding.slot() else {
                        return Err(HostError::Invalid("resource binding has no location".into()));
                    };
                    let kind = match binding {
                        Binding::StorageBuffer { .. } => "storage",
                        Binding::Uniform { .. } => "uniform",
                        Binding::Texture { .. } => "sampled-texture",
                        Binding::StorageTexture { .. } => "storage-texture",
                        Binding::Sampler { .. } => "sampler",
                        Binding::PushConstant { .. } => unreachable!(),
                    };
                    write!(out, "\n    (argument-{b} :{kind} {set} {slot})")?;
                }
            }
        }
        write!(out, ")")?;
        Ok(())
    }

    fn binding_description(&self, b: &Binding) -> String {
        match b {
            Binding::StorageBuffer {
                access: a,
                members,
                length,
                ..
            } => {
                if members.is_empty() {
                    match length {
                        Some(BufferLen::Fixed { bytes }) => {
                            format!(":buffer {} :element :u8 :stride 1 :min-bytes {bytes}", access(a))
                        }
                        _ => format!(":buffer {} :element :u8 :stride 1", access(a)),
                    }
                } else {
                    let size = match length {
                        Some(BufferLen::Fixed { bytes }) => *bytes,
                        _ => members
                            .iter()
                            .map(|m| u64::from(m.offset) + u64::from(m.size))
                            .max()
                            .unwrap_or(0),
                    };
                    format!(":buffer {} :layout {}", access(a), layout(size, members))
                }
            }
            Binding::Uniform { size, members, .. } => {
                format!(":buffer :read :layout {}", layout((*size).into(), members))
            }
            Binding::PushConstant { size, .. } => format!(":host-buffer :read :min-bytes {size}"),
            Binding::Texture {
                sample_type,
                view_dimension,
                multisampled,
                ..
            } => format!(
                ":texture :read :dimension {} :format :caller :samples {} :sample-type {}",
                dimension(view_dimension),
                if *multisampled { ":multisampled" } else { "1" },
                match sample_type {
                    TextureSampleType::Float { filterable: true } => ":filterable-float",
                    TextureSampleType::Float { filterable: false } => ":float",
                    TextureSampleType::Sint => ":sint",
                    TextureSampleType::Uint => ":uint",
                    TextureSampleType::Depth => ":depth",
                }
            ),
            Binding::StorageTexture {
                format, access: a, ..
            } => format!(
                ":texture {} :dimension :d2 :format :{} :samples 1",
                access(a),
                format_name(*format)
            ),
            Binding::Sampler { binding_type, .. } => format!(":sampler :kind {}", sampler(binding_type)),
        }
    }

    fn resource_description(&self, id: ResourceId, logical_array: bool) -> String {
        if self.depth_targets.values().any(|&depth| depth == id) {
            return ":texture :read-write :dimension :d2 :format :depth32float :samples 1".into();
        }
        match self.resource_binding(id) {
            Some(b) => {
                // Returned views use their live range; kernel bindings retain allocation bounds.
                let mut description = match b {
                    Binding::StorageBuffer { access: a, .. } if logical_array => {
                        format!(":buffer {} :element :u8 :stride 1", access(a))
                    }
                    _ => self.binding_description(b),
                };
                let passes = &self.interface.frame_graph.passes;
                let readable = passes.iter().any(|p| p.reads.iter().any(|r| r.resource == id.0));
                let writable = passes.iter().any(|p| p.writes.iter().any(|r| r.resource == id.0));
                if writable {
                    description = description.replacen(":read ", ":read-write ", 1);
                }
                if readable {
                    description = description.replacen(":write ", ":read-write ", 1);
                }
                description
            }
            None => match self.interface.frame_graph.resources[id.0].kind {
                FrameResourceKind::Texture | FrameResourceKind::StorageTexture => {
                    ":texture :read-write :dimension :d2 :format :caller :samples 1".into()
                }
                FrameResourceKind::Sampler => ":sampler :kind :filtering".into(),
                FrameResourceKind::StorageBuffer
                | FrameResourceKind::Uniform
                | FrameResourceKind::PushConstant => ":buffer :read :element :u8 :stride 1".into(),
            },
        }
    }

    fn write_allocation(
        &self,
        out: &mut String,
        entry: &Entry,
        allocation: &Allocation,
    ) -> Result<(), HostError> {
        let target = resource(allocation.resource());
        writeln!(out, "    (if {target} (gpu-free {target}))")?;
        match allocation {
            Allocation::Buffer {
                resource: r,
                bytes,
                initial_contents,
            } => {
                let bytes = bytes.to_whl()?;
                let mut carried = BTreeSet::new();
                self.loop_resources(&entry.operations, &mut carried)?;
                let call = match initial_contents {
                    crate::InitialContents::Zeroed => format!("(gpu-alloc {bytes})"),
                    crate::InitialContents::Uninitialized
                        if !entry.results.contains(r) && !carried.contains(r) =>
                    {
                        format!("(gpu-scratch '{} {bytes})", resource(*r))
                    }
                    crate::InitialContents::Uninitialized => {
                        format!("(gpu-alloc-uninitialized {bytes})")
                    }
                };
                writeln!(out, "    (setq {} {call})", resource(*r))?
            }
            Allocation::Texture {
                resource: r,
                width,
                height,
            } => {
                let Some(Binding::StorageTexture { format, .. }) = self.texture_binding(*r) else {
                    return Err(HostError::Invalid("allocated texture has no format".into()));
                };
                writeln!(out,"    (setq {} (gpu-alloc-texture :dimension :d2 :size (list {} {} 1) :format :{} :mip-levels 1 :samples 1 :usage '(:storage :sampled :render-target :copy)))",resource(*r),width.to_whl()?,height.to_whl()?,format_name(*format))?;
            }
        }
        Ok(())
    }

    fn write_views(&self, out: &mut String, p: usize) -> Result<(), HostError> {
        for (b, binding) in self.bindings(p).iter().enumerate() {
            let usage = match binding {
                Binding::Texture { .. } => Some("sampled"),
                Binding::StorageTexture { .. } => Some("storage"),
                _ => None,
            };
            if let Some(usage) = usage {
                let id = self.binding_resource(p, b)?;
                let view_dimension = match binding {
                    Binding::Texture { view_dimension, .. } => dimension(view_dimension),
                    _ => ":d2",
                };
                let layers = match binding {
                    Binding::Texture {
                        view_dimension: TextureViewDimension::D2Array | TextureViewDimension::CubeArray,
                        ..
                    } => format!("(gpu-texture-dimension {} 0 'depth-or-layers)", resource(id)),
                    Binding::Texture {
                        view_dimension: TextureViewDimension::Cube,
                        ..
                    } => "6".into(),
                    _ => "1".into(),
                };
                let mips = if usage == "sampled" {
                    format!("(gpu-texture-mip-levels {})", resource(id))
                } else {
                    "1".into()
                };
                writeln!(out,"    (view-{p}-{b} (gpu-texture-view {} :usage :{usage} :dimension {view_dimension} :mip 0 :mip-count {mips} :layer 0 :layer-count {layers}))",resource(id))?;
            }
        }
        if let Pipeline::Graphics(g) = &self.interface.pipelines[p] {
            if g.invocation.fragment_state.depth_test != DepthTest::Disabled {
                let id = self.depth_target(p)?;
                writeln!(out,"    (depth-view-{p} (gpu-texture-view {} :usage :render-target :dimension :d2 :mip 0 :mip-count 1 :layer 0 :layer-count 1))",resource(id))?;
            }
            for target in &g.fragment_outputs {
                let id = self.target_resource(&target.name)?;
                writeln!(out,"    (target-{p}-{} (gpu-texture-view {} :usage :render-target :dimension :d2 :mip 0 :mip-count 1 :layer 0 :layer-count 1))",target.location,resource(id))?;
            }
        }
        Ok(())
    }

    fn write_buffer_bindings<'a>(
        &self,
        out: &mut String,
        entry: &Entry,
        pipeline: usize,
        bindings: impl Iterator<Item = (&'a ScalarSource, &'a BufferSource)>,
    ) -> Result<(), HostError> {
        let mut assignments = Vec::new();
        for (i, (current, next)) in bindings.enumerate() {
            let target = self.scalar_resource(pipeline, current)?;
            if matches!(next, BufferSource::Binding(source) if self.scalar_resource(pipeline, source)? == target)
            {
                continue;
            }
            let value = match next {
                BufferSource::Binding(binding) => resource(self.scalar_resource(pipeline, binding)?),
                BufferSource::Select { tag, cases } => {
                    let mut value =
                        format!("(let ((memory-tag {})) (cond", self.whl_scalar(pipeline, tag)?);
                    for (key, source) in cases {
                        write!(
                            value,
                            " ((= memory-tag (i32 {key})) {})",
                            resource(self.scalar_resource(pipeline, source)?)
                        )?;
                    }
                    value.push_str(" (t (error \"invalid memory tag\"))))");
                    value
                }
            };
            assignments.push((i, target, value));
        }
        if assignments.is_empty() {
            return Ok(());
        }
        writeln!(out, "      (let (")?;
        for (i, _, value) in &assignments {
            // A carry must survive release or reallocation of its source slot.
            writeln!(
                out,
                "        (carried-{i} (let ((incoming {value})) (gpu-buffer-view incoming (gpu-buffer-size incoming))))"
            )?;
        }
        writeln!(out, "      )")?;
        for (i, target, _) in assignments {
            let current = resource(target);
            if !entry.inputs.contains(&target) {
                writeln!(out, "        (if {current} (gpu-free {current}))")?;
            }
            writeln!(out, "        (setq {current} carried-{i})")?;
        }
        writeln!(out, "      )")?;
        Ok(())
    }

    fn write_operations(
        &self,
        out: &mut String,
        entry: &Entry,
        operations: &[Operation],
        loops: &DeviceLoops,
        guard: Option<&DeviceLoop>,
    ) -> Result<(), HostError> {
        for op in operations {
            let pipeline = match op {
                Operation::Dispatch { pipeline, .. }
                | Operation::DispatchIndirect { pipeline, .. }
                | Operation::Draw { pipeline, .. } => Some(*pipeline),
                _ => None,
            };
            if let Some(pipeline) = pipeline {
                writeln!(out, "    (let* (")?;
                self.write_views(out, pipeline)?;
                writeln!(out, "    )")?;
            }
            match op {
                Operation::Bind { name, value, .. } => writeln!(
                    out,
                    "    (setq {name} {})",
                    crate::scalar_emit::whl_scalar(value, &ScalarSource::resource)?
                )?,
                Operation::Allocate(allocation) => self.write_allocation(out, entry, allocation)?,
                Operation::JoinBuffer {
                    pipeline,
                    target,
                    source,
                } => {
                    self.write_buffer_bindings(
                        out,
                        entry,
                        *pipeline,
                        std::iter::once((&ScalarSource::Resource(*target), source)),
                    )?;
                }
                Operation::Choose {
                    pipeline,
                    condition,
                    yes,
                    no,
                    ..
                } => {
                    writeln!(out, "    (if {} (progn", self.whl_scalar(*pipeline, condition)?)?;
                    self.write_operations(out, entry, yes, loops, guard)?;
                    writeln!(out, "    ) (progn")?;
                    self.write_operations(out, entry, no, loops, guard)?;
                    writeln!(out, "    ))")?;
                }
                Operation::Loop {
                    pipeline,
                    region,
                    test,
                    body,
                } => {
                    if let Some(plan) = loops.get(region) {
                        self.write_device_loop(out, entry, *pipeline, body, loops, plan, guard)?;
                        continue;
                    }
                    let repeated = &self.interface.dispatch_loops[*region];
                    self.write_buffer_bindings(
                        out,
                        entry,
                        *pipeline,
                        repeated.carried.iter().map(|carry| (&carry.binding, &carry.initial)),
                    )?;
                    match &repeated.control {
                        crate::DispatchLoopControl::Counted { count, index } => {
                            let index = resource(self.scalar_resource(*pipeline, index)?);
                            writeln!(
                                out,
                                "    (dotimes (iteration {})",
                                self.whl_scalar(*pipeline, count)?
                            )?;
                            writeln!(out, "      (gpu-write-scalar {index} 0 'i32 (i32 iteration))")?;
                        }
                        crate::DispatchLoopControl::While {
                            initial_condition,
                            condition,
                            ..
                        } => {
                            let condition = self.whl_scalar(*pipeline, condition)?;
                            let (bindings, condition) = if let Some(initial) = initial_condition {
                                let initial = if *initial { "t" } else { "nil" };
                                (
                                    "(first-dispatch-iteration t nil)",
                                    format!("(if first-dispatch-iteration {initial} {condition})"),
                                )
                            } else {
                                ("", condition)
                            };
                            writeln!(out, "    (do ({bindings}) ((not (progn")?;
                            self.write_operations(out, entry, test, loops, guard)?;
                            writeln!(out, "      {condition})) nil)")?;
                        }
                    }
                    self.write_operations(out, entry, body, loops, guard)?;
                    self.write_buffer_bindings(
                        out,
                        entry,
                        *pipeline,
                        repeated.carried.iter().map(|carry| (&carry.binding, &carry.next)),
                    )?;
                    writeln!(out, "    )")?;
                }
                Operation::Scalar {
                    pipeline,
                    task,
                    value,
                } => {
                    let mut task = self.interface.scalar_tasks[*task].clone();
                    task.value = value.clone();
                    writeln!(out, "    {}", self.whl_scalar_task(*pipeline, &task)?)?;
                }
                Operation::Dispatch {
                    pipeline: p,
                    stage: s,
                    groups,
                } => {
                    let launch = match guard {
                        Some(guard) => guard.direct(groups)?,
                        None => format!(
                            ":groups (list {} {} {})",
                            groups[0].to_whl()?,
                            groups[1].to_whl()?,
                            groups[2].to_whl()?
                        ),
                    };
                    writeln!(
                        out,
                        "    (gpu-dispatch 'kernel-{p}-{s} {launch} :args (list {}))",
                        self.arguments(*p, Some(*s))?
                    )?;
                }
                Operation::DispatchIndirect {
                    pipeline: p,
                    stage: s,
                    arguments,
                    offset,
                } => {
                    let bindings = self.arguments(*p, Some(*s))?;
                    if let Some(guard) = guard {
                        guard.write_indirect(out, *arguments, *p, *s, &bindings)?;
                    } else {
                        writeln!(out, "    (gpu-dispatch 'kernel-{p}-{s}\n      :indirect (list {} (i64 {offset}))\n      :args (list {bindings}))", resource(*arguments))?;
                    }
                }
                Operation::Draw { pipeline, count } => self.write_draw(out, *pipeline, count.as_ref())?,
            }
            if pipeline.is_some() {
                writeln!(out, "    )")?;
            }
        }
        Ok(())
    }

    fn write_entry(&self, out: &mut String, entry: &Entry, loops: &DeviceLoops) -> Result<(), HostError> {
        let name = symbol(&entry.name);
        writeln!(
            out,
            "(define-host-entry '{name}\n  :function 'host-{name}\n  :source-name {}\n  :parameters '(",
            string(&entry.name)
        )?;
        for &id in &entry.inputs {
            let host =
                entry.host_inputs.get(&id).map(|bytes| format!(" :host-bytes {bytes}")).unwrap_or_default();
            let shape = entry
                .input_shapes
                .get(&id)
                .map(|(dims, stride)| {
                    let axes = dims
                        .iter()
                        .map(|n| n.map_or_else(|| "nil".into(), |n| n.to_string()))
                        .collect::<Vec<_>>()
                        .join(" ");
                    format!(" :array-shape ({stride} {axes})")
                })
                .unwrap_or_default();
            writeln!(
                out,
                "    ({} {} :source-name {}{host}{shape})",
                resource(id),
                self.resource_description(id, false),
                string(&self.interface.frame_graph.resources[id.0].name)
            )?;
        }
        for scalar in &entry.scalar_inputs {
            writeln!(out, "    ({scalar} :u32)")?;
        }
        write!(out, "  )\n  :results '(")?;
        let mut source_results = entry.source_results.iter().collect::<Vec<_>>();
        source_results.sort_by_key(|r| r.result);
        for (i, &id) in entry.results.iter().enumerate() {
            let source_result = source_results.get(i);
            let source_name = source_result
                .map(|r| r.name.as_str())
                .unwrap_or(&self.interface.frame_graph.resources[id.0].name);
            write!(
                out,
                "\n    ({} {} :source-name {} :ownership {}",
                symbol(source_name),
                if source_result.is_some_and(|r| !r.shape.offsets().is_empty()) {
                    ":segmented-buffer :write".into()
                } else {
                    self.resource_description(id, source_result.is_some_and(|r| !r.shape.is_static()))
                },
                string(source_name),
                if entry.inputs.contains(&id) { ":borrowed" } else { ":owned" }
            )?;
            if let Some(result) = source_result {
                if !result.shape.is_static() {
                    if let ResultLayout::Array { length, stride, .. } = result.layout {
                        let stride = u64::from(stride);
                        let minimum_bytes = length.map(|length| u64::from(length) * stride).or_else(|| {
                            // A caller-sized result can still have a known live view size.
                            let ResultShape::Rectangular(_) = &result.shape else {
                                return None;
                            };
                            result.extents_over_element().iter().try_fold(stride, |bytes, dimension| {
                                let Expr::Integer(size) = dimension else {
                                    return None;
                                };
                                bytes.checked_mul(u64::try_from(*size).ok()?)
                            })
                        });
                        if let Some(bytes) = minimum_bytes {
                            write!(out, " :min-bytes {bytes}")?;
                        }
                    }
                }
                write!(out, " :value-layout {}", result.layout.to_whl())?;
                if !result.shape.offsets().is_empty() {
                    write!(out, " :segmented-rank {}", result.shape.offsets().len() + 1)?;
                }
            }
            // A shaped result may create a shorter view with a distinct handle.
            if entry.inputs.contains(&id) && source_result.is_none_or(|r| r.shape.is_static()) {
                write!(out, " :alias {}", resource(id))?;
            }
            write!(out, ")")?;
        }
        writeln!(
            out,
            "))\n\n(defun host-{name} ({})",
            entry
                .inputs
                .iter()
                .map(|r| resource(*r))
                .chain(entry.scalar_inputs.iter().cloned())
                .collect::<Vec<_>>()
                .join(" ")
        )?;
        writeln!(out, "  (let* (")?;
        for id in entry.input_shapes.keys() {
            let r = resource(*id);
            writeln!(out, "    (shape-{} (nth 1 {r}))", id.0)?;
            writeln!(out, "    ({r} (nth 0 {r}))")?;
        }
        for id in entry.owned_resources() {
            writeln!(out, "    ({} nil)", resource(id))?;
        }
        for name in entry.scalar_bindings() {
            writeln!(out, "    ({name} nil)")?;
        }
        writeln!(out, "  )")?;
        self.write_operations(out, entry, &entry.operations, loops, None)?;
        writeln!(out, "    (let* (")?;
        let mut results = Vec::new();
        for (i, &id) in entry.results.iter().enumerate() {
            let value = if let Some(result) = source_results.get(i).filter(|r| !r.shape.is_static()) {
                let ResultLayout::Array { stride, .. } = &result.layout else {
                    return Err(HostError::Invalid(format!(
                        "shaped result {}.{} must be an array, got {:?}",
                        result.entry, result.result, result.layout
                    )));
                };
                let bytes = result
                    .extents_over_element()
                    .iter()
                    .cloned()
                    .fold(Expr::Integer(i64::from(*stride)), Expr::multiply);
                writeln!(out, "      (result-bytes-{i} (u64 {}))", bytes.to_whl()?)?;
                format!("(if (= result-bytes-{i} (gpu-buffer-size {0})) {0} (gpu-buffer-view {0} result-bytes-{i}))", resource(id))
            } else {
                resource(id)
            };
            let value = if let Some(result) = source_results.get(i) {
                let offsets = result
                    .shape
                    .offsets()
                    .iter()
                    .map(|s| s.resource().map(resource))
                    .collect::<Result<Vec<_>, _>>()?;
                if offsets.is_empty() {
                    value
                } else {
                    format!("(list {} {value})", offsets.join(" "))
                }
            } else {
                value
            };
            let name = format!("result-{i}");
            writeln!(out, "      ({name} {value})")?;
            results.push(name);
        }
        writeln!(out, "    )")?;
        for id in entry.owned_resources() {
            if source_results
                .iter()
                .any(|r| r.shape.offsets().iter().any(|s| s.resource().is_ok_and(|r| r == id)))
            {
                continue;
            }
            if !entry.results.iter().enumerate().any(|(i, result)| {
                *result == id && source_results.get(i).is_none_or(|r| r.shape.is_static())
            }) {
                let mut views: Vec<_> = entry
                    .results
                    .iter()
                    .enumerate()
                    .filter(|(_, result)| **result == id)
                    .map(|(i, _)| format!("(/= result-bytes-{i} (gpu-buffer-size {}))", resource(id)))
                    .collect();
                views.insert(0, resource(id));
                writeln!(
                    out,
                    "    (if (and {}) (gpu-free {}))",
                    views.join(" "),
                    resource(id)
                )?;
            }
        }
        writeln!(
            out,
            "    {})))\n",
            match results.as_slice() {
                [] => "nil".into(),
                [one] => one.clone(),
                _ => format!("(list {})", results.join(" ")),
            }
        )?;
        Ok(())
    }

    pub fn texture_binding(&self, id: ResourceId) -> Option<&Binding> {
        self.interface.frame_graph.resources[id.0].bindings.iter().find_map(|r| {
            let b = &self.bindings(r.pipeline_index)[r.binding_index];
            matches!(b, Binding::StorageTexture { .. }).then_some(b)
        })
    }

    pub fn target_resource(&self, name: &str) -> Result<ResourceId, HostError> {
        let Some(id) = self.interface.frame_graph.resources.iter().position(|r| {
            r.name == name
                && matches!(
                    r.kind,
                    FrameResourceKind::Texture | FrameResourceKind::StorageTexture
                )
        }) else {
            return Err(HostError::Invalid(format!("missing texture {name}")));
        };
        Ok(ResourceId(id))
    }

    fn arguments(&self, p: usize, s: Option<usize>) -> Result<String, HostError> {
        self.parameter_indices(p, s)
            .into_iter()
            .map(|b| match self.bindings(p)[b] {
                Binding::Texture { .. } | Binding::StorageTexture { .. } => Ok(format!("view-{p}-{b}")),
                _ => Ok(resource(self.binding_resource(p, b)?)),
            })
            .collect::<Result<Vec<_>, HostError>>()
            .map(|a| a.join(" "))
    }

    fn write_draw(&self, out: &mut String, p: usize, count: Option<&Expr>) -> Result<(), HostError> {
        let Pipeline::Graphics(g) = &self.interface.pipelines[p] else {
            return Err(HostError::Invalid("draw references compute".into()));
        };
        writeln!(
            out,
            "    (gpu-draw 'graphics-{p}\n      :args (list {})",
            self.arguments(p, None)?
        )?;
        write!(out, "      :vertices (list")?;
        for a in &g.vertex_inputs {
            let Some(id) = self.interface.frame_graph.resources.iter().position(|r| r.name == a.name)
            else {
                return Err(HostError::Invalid(format!("missing vertex attribute {}", a.name)));
            };
            write!(out, " {}", resource(ResourceId(id)))?;
        }
        write!(out, ")\n      :colors (list")?;
        for target in &g.fragment_outputs {
            write!(
                out,
                " (list {} target-{p}-{} :load :store nil)",
                target.location, target.location
            )?;
        }
        writeln!(out, ")")?;
        if g.invocation.fragment_state.depth_test == DepthTest::Disabled {
            writeln!(out, "      :depth nil")?;
        } else {
            writeln!(out, "      :depth (list depth-view-{p} :load :store nil)")?;
        }
        let r = g.invocation.raster_state;
        match r.viewport {
            Viewport::Target => writeln!(out, "      :viewport :target")?,
            Viewport::Custom {
                origin,
                extent,
                depth,
            } => writeln!(
                out,
                "      :viewport '({:?} {:?} {:?} {:?} {:?} {:?})",
                origin[0], origin[1], extent[0], extent[1], depth[0], depth[1]
            )?,
        }
        match r.scissor {
            Scissor::Target => writeln!(out, "      :scissor :target")?,
            Scissor::Custom { origin, extent } => writeln!(
                out,
                "      :scissor '({} {} {} {})",
                origin[0], origin[1], extent[0], extent[1]
            )?,
        }
        write!(out, "      :draw (list ")?;
        let index_name = |f: &IndexFormat| match f {
            IndexFormat::Uint16 => ":u16",
            IndexFormat::Uint32 => ":u32",
        };
        let count = || count.ok_or_else(|| HostError::Invalid("missing draw count".into()))?.to_whl();
        match &g.invocation.draw {
            DrawCall::Direct {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => write!(
                out,
                ":direct {vertex_count} {instance_count} {first_vertex} {first_instance}"
            )?,
            DrawCall::Indexed {
                indices,
                index_format,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
                ..
            } => {
                let id = self.draw_resource(p, indices)?;
                write!(
                    out,
                    ":indexed {} {} {} {instance_count} {first_index} {vertex_offset} {first_instance}",
                    resource(id),
                    index_name(index_format),
                    count()?
                )?;
            }
            DrawCall::Indirect { commands, offset, .. } => {
                let id = self.draw_resource(p, commands)?;
                write!(out, ":indirect {} {offset} {} 16", resource(id), count()?)?;
            }
            DrawCall::IndexedIndirect {
                indices,
                index_format,
                commands,
                offset,
                ..
            } => {
                let id = self.draw_resource(p, commands)?;
                write!(
                    out,
                    ":indexed-indirect {} {} {} {offset} {} 20",
                    resource(self.draw_resource(p, indices)?),
                    index_name(index_format),
                    resource(id),
                    count()?
                )?;
            }
        }
        writeln!(out, "))")?;
        Ok(())
    }
}

impl ResultLayout {
    pub fn to_whl(&self) -> String {
        match self {
            Self::Scalar(scalar) => match scalar {
                ResultScalar::I8 => ":i8",
                ResultScalar::I16 => ":i16",
                ResultScalar::I32 => ":i32",
                ResultScalar::I64 => ":i64",
                ResultScalar::U8 => ":u8",
                ResultScalar::U16 => ":u16",
                ResultScalar::U32 => ":u32",
                ResultScalar::U64 => ":u64",
                ResultScalar::F32 => ":f32",
                ResultScalar::F64 => ":f64",
                ResultScalar::Bool => ":bool",
            }
            .into(),
            Self::Sequence {
                element,
                count,
                stride,
            } => format!(
                "(:sequence :count {count} :stride {stride} :element {})",
                element.to_whl()
            ),
            Self::Array {
                element,
                stride,
                length,
            } => format!(
                "(:array :length {} :stride {stride} :range :caller :element {})",
                length.map(|n| n.to_string()).unwrap_or_else(|| ":dynamic".into()),
                element.to_whl()
            ),
            Self::BufferSlice { element, stride } => {
                format!("(:buffer-slice :stride {stride} :element {})", element.to_whl())
            }
            Self::Record { fields, size } | Self::Tuple { fields, size } => format!(
                "({} :size {size} :fields ({}))",
                if matches!(self, Self::Record { .. }) { ":record" } else { ":tuple" },
                fields
                    .iter()
                    .map(|f| format!(
                        "({} :offset {} :layout {})",
                        string(&f.name),
                        f.offset,
                        f.layout.to_whl()
                    ))
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
            Self::Unsupported(description) => format!("(:unsupported {})", string(description)),
        }
    }
}

fn layout(size: u64, members: &[UniformMember]) -> String {
    format!(
        "(:size {size} :alignment 4 :fields ({}))",
        members
            .iter()
            .map(|m| format!("({} (:bytes {}) {})", symbol(&m.name), m.size, m.offset))
            .collect::<Vec<_>>()
            .join(" ")
    )
}
