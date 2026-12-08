use wgpu::naga::{self, AddressSpace, ArraySize, TypeInner};
use wgpu::{BindGroupLayout, ErrorFilter, MapMode, PollType, PrimitiveTopology, TextureFormat};
mod bindings;
mod commands;
mod draw;
mod profile;
#[cfg(test)]
#[path = "gpu/tests.rs"]
mod tests;

use crate::{Backend, Error, Options, Parameter, Program, Result, Value};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::mpsc;
use wgpu::{
    BindGroup, Buffer, BufferDescriptor, BufferUsages, CommandEncoder, ComputePassDescriptor,
    ComputePipeline, Device, Queue, RenderPipeline, Sampler, ShaderModule, ShaderModuleDescriptor,
    ShaderSource, Texture, TextureView,
};

#[derive(Clone)]
enum Resource {
    Buffer(Buffer, u64, bool),
    /// One CPU-owned parameter value and its uploaded shader representation.
    ParameterBuffer {
        buffer: Buffer,
        bytes: Vec<u8>,
    },
    HostBuffer(Vec<u8>),
    Texture(Texture),
    View {
        view: TextureView,
        texture: u64,
        width: u32,
        height: u32,
    },
    Sampler(Sampler),
}

enum ComputeGrid {
    Direct([u32; 3]),
    Indirect {
        arguments: Buffer,
        offset: u64,
    },
}

struct ComputeCommand {
    pipeline: ComputePipeline,
    bindings: Vec<BindGroup>,
    pushes: Vec<(u32, Vec<u8>)>,
    grid: ComputeGrid,
}

pub struct WgpuBackend {
    pub device: Device,
    pub queue: Queue,
    modules: BTreeMap<String, ShaderModule>,
    computes: BTreeMap<String, (ComputePipeline, Vec<BindGroupLayout>)>,
    renders: BTreeMap<String, (RenderPipeline, Vec<BindGroupLayout>)>,
    resources: BTreeMap<u64, Resource>,
    imported: BTreeSet<u64>,
    borrowed: BTreeSet<u64>,
    checkpoint: u64,
    next: u64,
    commands: RefCell<Option<wgpu::CommandEncoder>>,
    compute_commands: RefCell<Vec<ComputeCommand>>,
    batching: bool,
    buffer_pool: Vec<Buffer>,
    pool_bytes: u64,
    scratch_buffers: BTreeMap<String, Buffer>,
    empty_storage_bytes: u64,
    profile: RefCell<profile::Profile>,
    pub dispatch_overrides: BTreeMap<String, [u32; 3]>,
    pub vertex_count: Option<u32>,
    pub topology: Option<PrimitiveTopology>,
    pub index_buffer: Option<Value>,
}

fn gpu_error(error: impl std::fmt::Display) -> Error {
    Error::Gpu(error.to_string())
}

fn empty_storage_requirement(module: &naga::Module) -> u64 {
    module
        .global_variables
        .iter()
        .filter_map(|(_, variable)| {
            if !matches!(variable.space, AddressSpace::Storage { .. }) {
                return None;
            }
            let storage = &module.types[variable.ty].inner;
            let tail = match storage {
                TypeInner::Struct { members, .. } => &module.types[members.last()?.ty].inner,
                ty => ty,
            };
            if matches!(
                tail,
                TypeInner::Array {
                    size: ArraySize::Dynamic,
                    ..
                }
            ) {
                storage.try_size(module.to_ctx()).map(u64::from)
            } else {
                None
            }
        })
        .max()
        .unwrap_or(0)
}

impl WgpuBackend {
    pub fn new(device: Device, queue: Queue, program: &Program, base: &Path) -> Result<Self> {
        let mut sources = BTreeMap::new();
        for (name, module) in &program.modules {
            if let Some(path) = module.options.optional(":path") {
                sources.insert(name.clone(), fs::read(base.join(path.text()?))?);
            }
        }
        Self::with_sources(device, queue, program, &sources)
    }

    pub fn with_sources(
        device: Device,
        queue: Queue,
        program: &Program,
        sources: &BTreeMap<String, Vec<u8>>,
    ) -> Result<Self> {
        let mut modules = BTreeMap::new();
        let mut empty_storage_bytes = 4;
        for (name, declaration) in &program.modules {
            let _trace = profile::Span::new("shader", name);
            let bytes = if let Some(source) = declaration.options.optional(":source") {
                source.text()?.as_bytes()
            } else {
                let Some(bytes) = sources.get(name) else {
                    return Err(gpu_error(format!("missing shader module {name}")));
                };
                bytes.as_slice()
            };
            let ir = match declaration.options.text(":format")? {
                ":wgsl" => {
                    let source = std::str::from_utf8(bytes).map_err(gpu_error)?;
                    naga::front::wgsl::parse_str(source)
                        .map_err(|error| gpu_error(error.emit_to_string(source)))?
                }
                ":spirv" => {
                    if bytes.len() % 4 != 0 {
                        return Err(gpu_error("SPIR-V length is not a multiple of four"));
                    }
                    naga::front::spv::parse_u8_slice(
                        bytes,
                        &naga::front::spv::Options {
                            // Match wgpu's native SPIR-V input convention.
                            adjust_coordinate_space: false,
                            strict_capabilities: true,
                            block_ctx_dump_prefix: None,
                        },
                    )
                    .map_err(gpu_error)?
                }
                other => return Err(gpu_error(format!("unsupported shader format {other}"))),
            };
            empty_storage_bytes = empty_storage_bytes.max(empty_storage_requirement(&ir));
            device.push_error_scope(ErrorFilter::Validation);
            let module = device.create_shader_module(ShaderModuleDescriptor {
                label: Some(name),
                source: ShaderSource::Naga(Cow::Owned(ir)),
            });
            if let Some(error) = pollster::block_on(device.pop_error_scope()) {
                return Err(gpu_error(error));
            }
            modules.insert(name.clone(), module);
        }
        Ok(Self {
            device,
            queue,
            modules,
            computes: BTreeMap::new(),
            renders: BTreeMap::new(),
            resources: BTreeMap::new(),
            imported: BTreeSet::new(),
            borrowed: BTreeSet::new(),
            checkpoint: 0,
            next: 0,
            commands: RefCell::new(None),
            compute_commands: RefCell::new(Vec::new()),
            batching: false,
            buffer_pool: Vec::new(),
            pool_bytes: 0,
            scratch_buffers: BTreeMap::new(),
            empty_storage_bytes,
            profile: RefCell::new(profile::Profile::new()),
            dispatch_overrides: BTreeMap::new(),
            vertex_count: None,
            topology: None,
            index_buffer: None,
        })
    }

    fn insert(&mut self, resource: Resource, imported: bool) -> Value {
        self.next += 1;
        self.resources.insert(self.next, resource);
        if imported {
            self.imported.insert(self.next);
        }
        Value::Resource(self.next)
    }

    pub fn import_buffer(&mut self, buffer: Buffer, bytes: u64) -> Result<Value> {
        if bytes > buffer.size() {
            return Err(gpu_error("logical buffer size exceeds allocation"));
        }
        for resource in self.resources.values_mut() {
            if let Resource::Buffer(other, _, owned) = resource {
                if *other == buffer {
                    *owned = false;
                }
            }
        }
        Ok(self.insert(Resource::Buffer(buffer, bytes, false), true))
    }
    pub fn import_texture(&mut self, texture: Texture) -> Value {
        self.insert(Resource::Texture(texture), true)
    }
    pub fn import_sampler(&mut self, sampler: Sampler) -> Value {
        self.insert(Resource::Sampler(sampler), true)
    }
    pub fn import_host_buffer(&mut self, bytes: Vec<u8>) -> Value {
        self.insert(Resource::HostBuffer(bytes), true)
    }

    /// Upload CPU-owned parameters while retaining their value for host
    /// expressions. Subsequent updates must use `write_buffer`; GPU writes to
    /// these resources are rejected when binding a shader.
    pub fn upload_parameter_buffer(&mut self, bytes: Vec<u8>) -> Result<Value> {
        let value = self.allocate_buffer(bytes.len() as u64)?;
        let buffer = self.buffer(&value)?.clone();
        let mut padded = bytes.clone();
        padded.resize(bytes.len().div_ceil(4) * 4, 0);
        if !padded.is_empty() {
            self.upload(&buffer, 0, &padded);
        }
        self.resources.insert(value.handle()?, Resource::ParameterBuffer { buffer, bytes });
        self.imported.insert(value.handle()?);
        Ok(value)
    }

    /// Read a CPU parameter value without consulting the device or falling
    /// back to GPU readback. A device-only buffer does not satisfy this contract.
    pub fn parameter_bytes(&self, value: &Value) -> Result<&[u8]> {
        match self.resource(value)? {
            Resource::HostBuffer(bytes) | Resource::ParameterBuffer { bytes, .. } => Ok(bytes),
            _ => Err(gpu_error("CPU parameter bytes are unavailable for this resource")),
        }
    }

    fn update_parameter_bytes(&mut self, value: &Value, offset: u64, bytes: &[u8]) -> Result<()> {
        if let Some(Resource::ParameterBuffer { bytes: storage, .. }) =
            self.resources.get_mut(&value.handle()?)
        {
            storage[offset as usize..offset as usize + bytes.len()].copy_from_slice(bytes);
        }
        Ok(())
    }

    fn resource(&self, value: &Value) -> Result<&Resource> {
        let id = value.handle()?;
        let Some(resource) = self.resources.get(&id) else {
            return Err(gpu_error(format!("invalid or freed resource {id}")));
        };
        if let Resource::View { texture, .. } = resource {
            if !self.resources.contains_key(texture) {
                return Err(gpu_error("view references a freed texture"));
            }
        }
        Ok(resource)
    }
    pub fn buffer(&self, value: &Value) -> Result<&Buffer> {
        match self.resource(value)? {
            Resource::Buffer(buffer, _, _) | Resource::ParameterBuffer { buffer, .. } => Ok(buffer),
            _ => Err(gpu_error("expected a device buffer")),
        }
    }
    pub fn texture(&self, value: &Value) -> Result<&Texture> {
        match self.resource(value)? {
            Resource::Texture(texture) => Ok(texture),
            Resource::View { texture, .. } => self.texture(&Value::Resource(*texture)),
            _ => Err(gpu_error("expected a texture")),
        }
    }
    pub fn buffer_size(&self, value: &Value) -> Result<u64> {
        match self.resource(value)? {
            Resource::Buffer(_, size, _) => Ok(*size),
            Resource::HostBuffer(bytes) => Ok(bytes.len() as u64),
            Resource::ParameterBuffer { bytes, .. } => Ok(bytes.len() as u64),
            _ => Err(gpu_error("expected a buffer")),
        }
    }
    pub fn write_buffer(&mut self, value: &Value, offset: u64, bytes: &[u8]) -> Result<()> {
        let end =
            offset.checked_add(bytes.len() as u64).ok_or_else(|| gpu_error("buffer range overflow"))?;
        if end > self.buffer_size(value)? {
            return Err(gpu_error("write exceeds logical buffer size"));
        }
        if bytes.is_empty() {
            return Ok(());
        }
        if matches!(
            self.resource(value)?,
            Resource::Buffer(..) | Resource::ParameterBuffer { .. }
        ) && (offset % 4 != 0 || bytes.len() % 4 != 0)
        {
            let start = offset / 4 * 4;
            let Some(aligned_end) = end.checked_add(3).map(|end| end / 4 * 4) else {
                return Err(gpu_error("write range overflow"));
            };
            if aligned_end > self.buffer(value)?.size() {
                return Err(gpu_error("unaligned write exceeds physical buffer capacity"));
            }
            let preserved_end = aligned_end.min(self.buffer_size(value)?);
            let mut data = match self.resource(value)? {
                Resource::ParameterBuffer { bytes, .. } => {
                    bytes[start as usize..preserved_end as usize].to_vec()
                }
                _ => self.read_buffer(value, start, preserved_end - start)?,
            };
            data.resize(usize::try_from(aligned_end - start).map_err(gpu_error)?, 0);
            data[(offset - start) as usize..(end - start) as usize].copy_from_slice(bytes);
            self.upload(self.buffer(value)?, start, &data);
            self.update_parameter_bytes(value, offset, bytes)?;
            return Ok(());
        }
        if let Some(Resource::HostBuffer(storage)) = self.resources.get_mut(&value.handle()?) {
            storage[offset as usize..end as usize].copy_from_slice(bytes);
        } else {
            self.upload(self.buffer(value)?, offset, bytes);
        }
        self.update_parameter_bytes(value, offset, bytes)?;
        Ok(())
    }
    pub fn read_buffer(&self, value: &Value, offset: u64, bytes: u64) -> Result<Vec<u8>> {
        let end = offset.checked_add(bytes).ok_or_else(|| gpu_error("buffer range overflow"))?;
        if end > self.buffer_size(value)? {
            return Err(gpu_error("read exceeds logical buffer size"));
        }
        if let Resource::HostBuffer(storage) = self.resource(value)? {
            return Ok(storage[offset as usize..end as usize].to_vec());
        }
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let start = offset / 4 * 4;
        let copy_end = end.checked_add(3).ok_or_else(|| gpu_error("read range overflow"))? / 4 * 4;
        let buffer = self.buffer(value)?;
        if !buffer.usage().contains(BufferUsages::COPY_SRC) || copy_end > buffer.size() {
            return Err(gpu_error("buffer does not support the aligned readback range"));
        }
        let staging = self.device.create_buffer(&BufferDescriptor {
            label: Some("WHL readback"),
            size: copy_end - start,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.take_encoder();
        encoder.copy_buffer_to_buffer(buffer, start, &staging, 0, copy_end - start);
        self.submit(encoder);
        let slice = staging.slice(..);
        let (send, receive) = mpsc::sync_channel(1);
        slice.map_async(MapMode::Read, move |result| {
            if send.send(result).is_err() { /* The caller has already returned a device polling error. */ }
        });
        let _wait = profile::Span::new("readback-wait", "buffer");
        self.device.poll(PollType::wait_indefinitely()).map_err(gpu_error)?;
        receive.recv().map_err(gpu_error)?.map_err(gpu_error)?;
        let mapped = slice.get_mapped_range();
        let result = mapped[(offset - start) as usize..(end - start) as usize].to_vec();
        drop(mapped);
        staging.unmap();
        Ok(result)
    }

    pub fn allocate_buffer(&mut self, bytes: u64) -> Result<Value> {
        self.allocate_buffer_with_contents(bytes, true)
    }

    fn allocate_uninitialized_buffer(&mut self, bytes: u64) -> Result<Value> {
        self.allocate_buffer_with_contents(bytes, false)
    }

    fn physical_buffer_size(&self, bytes: u64) -> Result<u64> {
        // Storage bindings need room for one shader element even for empty logical arrays.
        let capacity = if bytes == 0 { self.empty_storage_bytes } else { bytes.max(4) };
        let physical =
            capacity.checked_add(3).ok_or_else(|| gpu_error("allocation size overflow"))? / 4 * 4;
        if physical > self.device.limits().max_buffer_size {
            return Err(gpu_error("buffer exceeds device limit"));
        }
        Ok(physical)
    }

    fn allocate_buffer_with_contents(&mut self, bytes: u64, zeroed: bool) -> Result<Value> {
        let physical = self.physical_buffer_size(bytes)?;
        let buffer =
            if let Some(index) = self.buffer_pool.iter().position(|buffer| buffer.size() == physical) {
                let buffer = self.buffer_pool.swap_remove(index);
                self.pool_bytes -= buffer.size();
                if zeroed {
                    // Record the clear after all earlier uses, even when recycling within a batch.
                    let mut encoder = self.take_encoder();
                    encoder.clear_buffer(&buffer, 0, None);
                    self.record(encoder);
                }
                buffer
            } else {
                self.device.create_buffer(&BufferDescriptor {
                    label: Some("WHL buffer"),
                    size: physical,
                    usage: BufferUsages::STORAGE
                        | BufferUsages::UNIFORM
                        | BufferUsages::COPY_SRC
                        | BufferUsages::COPY_DST
                        | BufferUsages::VERTEX
                        | BufferUsages::INDEX
                        | BufferUsages::INDIRECT,
                    mapped_at_creation: false,
                })
            };
        Ok(self.insert(Resource::Buffer(buffer, bytes, true), false))
    }

    fn scratch_buffer(&mut self, slot: &str, bytes: u64) -> Result<Value> {
        let physical = self.physical_buffer_size(bytes)?;
        let buffer = if let Some(buffer) = self.scratch_buffers.get(slot).filter(|b| b.size() == physical) {
            buffer.clone()
        } else {
            let buffer = self.device.create_buffer(&BufferDescriptor {
                label: Some("WHL scratch buffer"),
                size: physical,
                usage: BufferUsages::STORAGE
                    | BufferUsages::UNIFORM
                    | BufferUsages::COPY_SRC
                    | BufferUsages::COPY_DST
                    | BufferUsages::VERTEX
                    | BufferUsages::INDEX
                    | BufferUsages::INDIRECT,
                mapped_at_creation: false,
            });
            self.scratch_buffers.insert(slot.to_owned(), buffer.clone());
            buffer
        };
        Ok(self.insert(Resource::Buffer(buffer, bytes, false), false))
    }

    // Transfers, clears, and draws must follow every deferred dispatch.
    fn take_encoder(&self) -> CommandEncoder {
        let mut encoder = self
            .commands
            .borrow_mut()
            .take()
            .unwrap_or_else(|| self.device.create_command_encoder(&Default::default()));
        self.encode_compute_commands(&mut encoder);
        encoder
    }

    fn encode_compute_commands(&self, encoder: &mut CommandEncoder) {
        let commands = std::mem::take(&mut *self.compute_commands.borrow_mut());
        if commands.is_empty() {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("WHL compute batch"),
            timestamp_writes: None,
        });
        for command in &commands {
            pass.set_pipeline(&command.pipeline);
            for (set, group) in command.bindings.iter().enumerate() {
                pass.set_bind_group(set as u32, group, &[]);
            }
            for (offset, bytes) in &command.pushes {
                pass.set_push_constants(*offset, bytes);
            }
            match &command.grid {
                ComputeGrid::Direct([x, y, z]) => pass.dispatch_workgroups(*x, *y, *z),
                ComputeGrid::Indirect { arguments, offset } => {
                    pass.dispatch_workgroups_indirect(arguments, *offset);
                }
            }
        }
    }

    fn record(&self, encoder: wgpu::CommandEncoder) {
        if self.batching {
            *self.commands.borrow_mut() = Some(encoder);
        } else {
            self.submit(encoder);
        }
    }

    /// Submit everything preceding an external consumer or a CPU readback.
    pub fn flush(&self) {
        if self.commands.borrow().is_some() || !self.compute_commands.borrow().is_empty() {
            let encoder = self.take_encoder();
            self.submit(encoder);
        }
    }

    fn submit(&self, mut encoder: wgpu::CommandEncoder) {
        self.profile.borrow_mut().resolve(&self.device, &mut encoder);
        self.queue.submit(Some(encoder.finish()));
    }

    fn timestamp_pass(&self, name: &str) -> Option<profile::Pass> {
        if self.profile.borrow().full() {
            self.flush();
        }
        self.profile.borrow_mut().pass(&self.device, name)
    }

    /// Drain optional diagnostic timestamps after a completed frame. Profiling
    /// is opt-in and is never part of the normal simulation execution path.
    pub fn profile_frame(&self, frame: u32) -> Result<()> {
        self.flush();
        self.profile.borrow_mut().collect(&self.device, self.queue.get_timestamp_period(), frame)
    }

    fn upload(&self, destination: &Buffer, offset: u64, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        if !self.batching {
            self.queue.write_buffer(destination, offset, bytes);
            return;
        }
        // Queue writes all precede the next submission. A staging copy instead
        // preserves uploads between loop iterations in a single command buffer.
        let staging = self.device.create_buffer(&BufferDescriptor {
            label: Some("WHL upload"),
            size: bytes.len() as u64,
            usage: BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        staging.slice(..).get_mapped_range_mut().copy_from_slice(bytes);
        staging.unmap();
        let mut encoder = self.take_encoder();
        encoder.copy_buffer_to_buffer(&staging, 0, destination, offset, bytes.len() as u64);
        self.record(encoder);
    }

    fn release(&mut self, id: u64) {
        let Some(Resource::Buffer(buffer, _, owned)) = self.resources.remove(&id) else {
            return;
        };
        if !owned
            || self.resources.values().any(|resource| match resource {
                Resource::Buffer(other, ..) | Resource::ParameterBuffer { buffer: other, .. } => {
                    *other == buffer
                }
                _ => false,
            })
        {
            return;
        }
        let limit = self.device.limits().max_buffer_size.min(256 * 1024 * 1024);
        if buffer.size() <= limit.saturating_sub(self.pool_bytes) {
            self.pool_bytes += buffer.size();
            self.buffer_pool.push(buffer);
        }
    }

    fn roots(&self, values: &[Value]) -> BTreeSet<u64> {
        let mut ids = BTreeSet::new();
        fn add(value: &Value, ids: &mut BTreeSet<u64>) {
            match value {
                Value::Resource(id) => {
                    ids.insert(*id);
                }
                Value::List(values) => {
                    for value in values {
                        add(value, ids);
                    }
                }
                _ => {}
            }
        }
        for value in values {
            add(value, &mut ids);
        }
        for id in ids.clone() {
            if let Some(Resource::View { texture, .. }) = self.resources.get(&id) {
                ids.insert(*texture);
            }
        }
        ids
    }

    pub fn retain_resources(&mut self, values: &[Value]) {
        let ids = self.roots(values);
        let retired: Vec<_> = self.resources.keys().filter(|id| !ids.contains(id)).copied().collect();
        for id in retired {
            self.release(id);
        }
        self.imported.retain(|id| ids.contains(id));
    }
}

impl Backend for WgpuBackend {
    fn validate_parameter(&self, parameter: &Parameter, value: &Value) -> Result<()> {
        let value = if let Some((buffer, bytes)) = parameter.shaped_buffer(value)? {
            if self.buffer_size(buffer)? < bytes {
                return Err(gpu_error(format!(
                    "{} shape exceeds its buffer capacity",
                    parameter.name
                )));
            }
            buffer
        } else {
            value
        };
        match parameter.kind.as_str() {
            ":buffer" => {
                self.buffer(value)?;
            }
            ":host-buffer" => {
                if !matches!(self.resource(value)?, Resource::HostBuffer(_)) {
                    return Err(gpu_error("expected a host byte span"));
                }
            }
            ":texture" | ":texture-view" => {
                let texture = self.texture(value)?;
                let format = parameter.options.text(":format")?;
                if format != ":caller" && texture.format() != texture_format(format)? {
                    return Err(gpu_error(format!(
                        "{} has the wrong texture format",
                        parameter.name
                    )));
                }
                let samples = parameter.options.get(":samples")?;
                let valid = if samples == &Value::Symbol(":multisampled".into()) {
                    texture.sample_count() > 1
                } else {
                    texture.sample_count() == samples.u32()?
                };
                if !valid {
                    return Err(gpu_error("texture sample count mismatch"));
                }
            }
            ":sampler" => {
                if !matches!(self.resource(value)?, Resource::Sampler(_)) {
                    return Err(gpu_error("expected a sampler"));
                }
            }
            _ => {}
        }
        if let Some(minimum) = parameter.minimum_bytes()? {
            if self.buffer_size(value)? < minimum {
                return Err(gpu_error(format!(
                    "{} requires at least {minimum} bytes",
                    parameter.name
                )));
            }
        }
        if let Some(minimum) = parameter.host_bytes()? {
            if (self.parameter_bytes(value)?.len() as u64) < minimum {
                return Err(gpu_error(format!(
                    "{} requires at least {minimum} CPU bytes",
                    parameter.name
                )));
            }
        }
        Ok(())
    }
    fn begin(&mut self, arguments: &[Value]) -> Result<()> {
        if self.batching {
            return Err(gpu_error("nested GPU entry invocation"));
        }
        self.checkpoint = self.next;
        self.borrowed = self.roots(arguments);
        for id in &self.borrowed {
            self.resource(&Value::Resource(*id))?;
        }
        self.batching = true;
        Ok(())
    }
    fn finish(&mut self, result: &Result<Value>) -> Result<()> {
        let retained = match result {
            Ok(value) => self.roots(std::slice::from_ref(value)),
            Err(_) => BTreeSet::new(),
        };
        // Returned buffers may be cloned by callers outside this resource table.
        // Only invocation-private temporaries are eligible for recycling.
        let escaped: Vec<_> = retained
            .iter()
            .filter_map(|id| match self.resources.get(id) {
                Some(Resource::Buffer(buffer, ..)) => Some(buffer.clone()),
                _ => None,
            })
            .collect();
        for resource in self.resources.values_mut() {
            if let Resource::Buffer(buffer, _, owned) = resource {
                if escaped.contains(buffer) {
                    *owned = false;
                }
            }
        }
        if result.is_ok() {
            self.flush();
        } else {
            self.commands.borrow_mut().take();
            self.compute_commands.borrow_mut().clear();
            self.profile.borrow_mut().discard_unsubmitted();
        }
        self.batching = false;
        let retired: Vec<_> = self
            .resources
            .keys()
            .filter(|id| **id > self.checkpoint && !retained.contains(id))
            .copied()
            .collect();
        for id in retired {
            self.release(id);
        }
        self.borrowed.clear();
        Ok(())
    }
    fn call(&mut self, program: &Program, operation: &str, arguments: &[Value]) -> Result<Value> {
        if operation == "host-read-scalar" {
            return self.execute(program, operation, arguments);
        }
        self.device.push_error_scope(ErrorFilter::Validation);
        let result = self.execute(program, operation, arguments);
        let validation = pollster::block_on(self.device.pop_error_scope());
        if let Some(error) = validation {
            return Err(gpu_error(format!("{operation}: {error}")));
        }
        result
    }
}

fn options<'a>(args: &'a [Value], count: usize, allowed: &[&str]) -> Result<Options> {
    if args.len() < count {
        return Err(gpu_error("not enough GPU arguments"));
    }
    Options::parse(&args[count..], allowed)
}

fn texture_format(name: &str) -> Result<TextureFormat> {
    Ok(match name {
        ":rgba8unorm" => TextureFormat::Rgba8Unorm,
        ":rgba16float" => TextureFormat::Rgba16Float,
        ":rgba32float" => TextureFormat::Rgba32Float,
        ":r32float" => TextureFormat::R32Float,
        ":depth32float" => TextureFormat::Depth32Float,
        _ => return Err(gpu_error(format!("unsupported texture format {name}"))),
    })
}
