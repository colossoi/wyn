use crate::rust_context::{compute_name, render_name, RustContext};
use crate::rust_results;
use proc_macro2::{Group, Ident, TokenStream, TokenTree};
use quote::{format_ident, quote};
use std::collections::{BTreeMap, BTreeSet};
use syn::visit::{self, Visit};
use syn::{
    parse2, parse_file, parse_str, Block, ExprPath, File, Item, Macro, PatIdent, Path, UseTree, Visibility,
};
use wyn_base::timing;

use crate::{
    Allocation, Binding, BlendMode, BufferSource, BufferUsage, CullMode, DepthTest, DrawCall, Entry, Expr,
    FillMode, FrameResourceKind, FrontFace, HostError, IndexFormat, Operation, Pipeline, PrimitiveTopology,
    Program, ResourceId, ResultKind, ScalarSource, Scissor, ShaderFormat, ShaderStage, StorageImageFormat,
    TextureViewDimension, VertexFormat, Viewport,
};

pub(crate) fn resource(id: ResourceId) -> Ident {
    format_ident!("resource_{}", id.0)
}
pub(crate) fn host_parameter(id: ResourceId) -> Ident {
    format_ident!("resource_{}_host", id.0)
}
fn scalar(name: &str) -> Ident {
    format_ident!("{}", name.replace('-', "_"))
}
pub(crate) fn texture_format(format: StorageImageFormat) -> TokenStream {
    let variant = match format {
        StorageImageFormat::Rgba8Unorm => quote!(Rgba8Unorm),
        StorageImageFormat::Rgba16Float => quote!(Rgba16Float),
        StorageImageFormat::Rgba32Float => quote!(Rgba32Float),
        StorageImageFormat::R32Float => quote!(R32Float),
    };
    quote!(TextureFormat::#variant)
}

impl Program {
    /// Generate a Rust module using WGPU 27 and fixed-width size arithmetic.
    pub fn to_rust_wgpu(&self, module_path: &str, format: ShaderFormat) -> Result<String, HostError> {
        let dependency = match format {
            ShaderFormat::Wgsl => "Generated Wyn host code. Dependency: wgpu 27.",
            ShaderFormat::Spirv => "Generated Wyn host code. Dependency: wgpu 27 with the spirv feature.",
        };
        let support_time = timing::span("rust host / parse support");
        let support = parse_file(include_str!("rust_support.rs"))?;
        let arithmetic = parse_file(include_str!("arithmetic.rs"))?;
        let result_types = parse_file(include_str!("results.rs"))?;
        let result_types = result_types.items;
        let output_types = parse_file(include_str!("rust_output.rs"))?;
        drop(support_time);
        let functions_time = timing::span("rust host / generate functions");
        let mut context = RustContext::default();
        let functions = self
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| self.rust_entry(i, e, format, &mut context))
            .collect::<Result<Vec<_>, _>>()?;
        let context = context.emit(module_path, format);
        drop(functions_time);
        let references_time = timing::span("rust host / collect references");
        let mut used = BTreeSet::new();
        ReferencedNames(&mut used).visit_file(&parse2(context.clone())?);
        drop(references_time);
        let names_time = timing::span("rust host / input names");
        let functions = functions
            .into_iter()
            .zip(&self.entries)
            .map(|(tokens, entry)| self.rust_input_names(entry, tokens, &mut used))
            .collect::<Result<Vec<_>, _>>()?;
        let function_tokens = quote!(#(#functions)*);
        drop(names_time);
        let syntax_time = timing::span("rust host / assemble syntax");
        let resource_names = self
            .interface
            .frame_graph
            .resources
            .iter()
            .enumerate()
            .map(|(id, r)| {
                let name = &r.name;
                quote!((#id,#name))
            })
            .collect::<Vec<_>>();
        let mut buffer_fields = vec![];
        for (id, r) in self.interface.frame_graph.resources.iter().enumerate() {
            for b in &r.bindings {
                let members = match &self.bindings(b.pipeline_index)[b.binding_index] {
                    Binding::Uniform { members, .. } | Binding::StorageBuffer { members, .. } => members,
                    _ => continue,
                };
                for member in members {
                    let name = &member.name;
                    let offset = member.offset;
                    let size = member.size;
                    buffer_fields.push(quote!((#id,#name,#offset,#size)));
                }
            }
        }
        let mut syntax: File = parse2(quote! {
            #![doc = #dependency]
            mod support {#support pub mod arithmetic {#arithmetic}}
            pub mod output {#output_types #(#result_types)*}
            use output::{OutputDescriptor,OutputValue,OutputResource,BufferRange,ResultKind,ResultLayout,ResultScalar,ResultField};
            pub use support::{HostError, ParameterBuffer};
            use support::{ceiling, dimension, floor, size};
            use std::borrow::Cow;
            use std::collections::{BTreeMap, HashMap};
            use wgpu::{
                BindGroupDescriptor, BindGroupEntry, BindingResource, BlendComponent, BlendFactor,
                BlendOperation, BlendState, Buffer, BufferDescriptor, BufferUsages, ColorTargetState,
                ColorWrites, CommandEncoder, CompareFunction, ComputePassDescriptor, ComputePipelineDescriptor,
                DepthStencilState, Device, Extent3d, Face, FragmentState, FrontFace, IndexFormat,
                LoadOp, MultisampleState, Operations, PolygonMode, PrimitiveState, PrimitiveTopology,
                Queue, RenderPassColorAttachment, RenderPassDepthStencilAttachment,
                RenderPassDescriptor, RenderPipelineDescriptor, Sampler, ShaderModuleDescriptor,
                ShaderSource, StoreOp, Texture, TextureDescriptor, TextureDimension, TextureFormat,
                TextureUsages, TextureViewDescriptor, TextureViewDimension, VertexAttribute,
                VertexBufferLayout, VertexFormat, VertexState, VertexStepMode,
                BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType, BufferBindingType,
                PipelineLayoutDescriptor, SamplerBindingType, ShaderStages, StorageTextureAccess,
                TextureSampleType, Features, PushConstantRange,
                ShaderModule, ComputePipeline, RenderPipeline,
            };
            pub const RESOURCE_NAMES:&[(usize,&str)]=&[#(#resource_names),*];
            pub const BUFFER_FIELDS:&[(usize,&str,u32,u32)]=&[#(#buffer_fields),*];
            #context
            #function_tokens
        })?;
        drop(syntax_time);
        let trim_time = timing::span("rust host / trim support");
        for item in &mut syntax.items {
            if let Item::Mod(module) = item {
                if module.ident == "support" {
                    if let Some((_, items)) = &mut module.content {
                        retain_helpers(items, &used);
                    }
                }
            }
        }
        syntax.items.retain_mut(|item| match item {
            Item::Use(import) => retain_import(&mut import.tree, &used),
            _ => true,
        });
        drop(trim_time);
        Ok(timing::time("rust host / format", || {
            prettyplease::unparse(&syntax)
        }))
    }

    fn rust_input_names(
        &self,
        entry: &Entry,
        tokens: TokenStream,
        used: &mut BTreeSet<String>,
    ) -> Result<TokenStream, HostError> {
        let syntax: File = parse2(tokens.clone())?;
        ReferencedNames(used).visit_file(&syntax);
        let mut names = InputNames::default();
        names.visit_file(&syntax);
        names.used.extend(["RESOURCE_NAMES".into(), "BUFFER_FIELDS".into()]);
        names.used.extend((0..self.entries.len()).map(|i| format!("ENTRY_{i}")));
        let pipelines: BTreeSet<_> = entry.operations.iter().filter_map(Operation::pipeline).collect();
        let mut replacements = BTreeMap::new();
        for &id in &entry.inputs {
            let frame_resource = &self.interface.frame_graph.resources[id.0];
            let binding =
                frame_resource.bindings.iter().find(|binding| pipelines.contains(&binding.pipeline_index));
            let mut source =
                binding.map(|binding| binding.name.clone()).unwrap_or_else(|| frame_resource.name.clone());
            // Caller-provided storage can back a result or an intermediate
            // whose capacity cannot be computed by the host. Name it from its
            // role in this entry, independently of the producer's shader name.
            let compiler_storage = frame_resource.bindings.iter().any(|binding| {
                pipelines.contains(&binding.pipeline_index)
                    && matches!(
                        self.bindings(binding.pipeline_index)[binding.binding_index],
                        Binding::StorageBuffer {
                            usage: BufferUsage::Output | BufferUsage::Intermediate,
                            ..
                        }
                    )
            });
            if compiler_storage {
                let result = self
                    .interface
                    .source_results
                    .iter()
                    .filter(|result| {
                        result.entry == entry.name
                            && frame_resource.bindings.iter().any(|binding| {
                                binding.pipeline_index == result.pipeline_index
                                    && binding.set == Some(result.set)
                                    && binding.binding == Some(result.binding)
                            })
                    })
                    .min_by_key(|result| result.result);
                source = match result {
                    Some(result) => match result.kind {
                        ResultKind::Value => "result".into(),
                        ResultKind::RecordField => format!("result_{}", result.name),
                        ResultKind::TupleField => format!("result_field_{}", result.result),
                    },
                    None => format!("scratch_{}", id.0),
                };
            }
            let base = rust_results::name(&source.replace('-', "_"));
            let mut candidate = base.clone();
            let mut suffix = 2;
            let name = loop {
                if !names.used.contains(&candidate) {
                    if let Ok(ident) = parse_str::<Ident>(&candidate)
                        .or_else(|_| parse_str::<Ident>(&format!("r#{candidate}")))
                    {
                        names.used.insert(candidate);
                        break ident;
                    }
                }
                candidate = format!("{base}_{suffix}");
                suffix += 1;
            };
            replacements.insert(resource(id).to_string(), name);
        }
        Ok(rename_identifiers(tokens, &replacements))
    }

    pub(crate) fn rust_expr(&self, expr: &Expr, entry: &Entry) -> Result<TokenStream, HostError> {
        Ok(match expr {
            Expr::Scalar(value) => {
                let value = crate::scalar_emit::rust_scalar(value, &|source| {
                    let id = source.resource()?;
                    Ok((
                        id,
                        matches!(self.resource_binding(id), Some(Binding::PushConstant { .. })),
                    ))
                })?;
                quote!(i64::from(#value))
            }
            Expr::BufferLength { source, stride } => {
                let bytes = self.rust_expr(&Expr::BufferSize(source.resource()?), entry)?;
                let stride = i64::from(*stride);
                quote!(floor(#bytes, #stride)?)
            }
            Expr::Integer(n) => quote!(#n),
            Expr::Input(name) => {
                let id = scalar(name);
                quote!(i64::from(#id))
            }
            Expr::BufferSize(r) => {
                let id = resource(*r);
                if entry.inputs.contains(r) {
                    quote!(support::arithmetic::signed_size(#id.size())?)
                } else {
                    let bytes = format_ident!("resource_{}_bytes", r.0);
                    quote!(support::arithmetic::signed_size(#bytes)?)
                }
            }
            Expr::ReadScalar {
                resource: r,
                offset,
                signed,
            } => {
                let id = resource(*r);
                let ty = if *signed { quote!(i32) } else { quote!(u32) };
                if matches!(self.resource_binding(*r), Some(Binding::PushConstant { .. })) {
                    quote!(i64::from(#ty::from_le_bytes(support::scalar_bytes(#id,#offset)?)))
                } else {
                    let read = if *signed { quote!(read_i32) } else { quote!(read_u32) };
                    quote!(i64::from(support::#read(device,queue,encoder,&#id,#offset)?))
                }
            }
            Expr::TextureDimension { source, axis } => {
                let id = resource(source.resource()?);
                match axis {
                    0 => quote!(i64::from(#id.width())),
                    1 => quote!(i64::from(#id.height())),
                    _ => quote!(i64::from(#id.depth_or_array_layers())),
                }
            }
            Expr::Add(a, b) => {
                let a = self.rust_expr(a, entry)?;
                let b = self.rust_expr(b, entry)?;
                quote!(support::arithmetic::add(#a,#b)?)
            }
            Expr::Subtract(a, b) => {
                let a = self.rust_expr(a, entry)?;
                let b = self.rust_expr(b, entry)?;
                quote!(support::arithmetic::subtract(#a,#b)?)
            }
            Expr::Multiply(a, b) => {
                let a = self.rust_expr(a, entry)?;
                let b = self.rust_expr(b, entry)?;
                quote!(support::arithmetic::multiply(#a,#b)?)
            }
            Expr::Floor(a, b) => {
                let a = self.rust_expr(a, entry)?;
                let b = self.rust_expr(b, entry)?;
                quote!(floor(#a,#b)?)
            }
            Expr::Ceiling(a, b) => {
                let a = self.rust_expr(a, entry)?;
                let b = self.rust_expr(b, entry)?;
                quote!(ceiling(#a,#b)?)
            }
            Expr::Min(a, b) => {
                let a = self.rust_expr(a, entry)?;
                let b = self.rust_expr(b, entry)?;
                quote!((#a).min(#b))
            }
            Expr::Max(a, b) => {
                let a = self.rust_expr(a, entry)?;
                let b = self.rust_expr(b, entry)?;
                quote!((#a).max(#b))
            }
        })
    }

    fn rust_entry(
        &self,
        index: usize,
        entry: &Entry,
        format: ShaderFormat,
        context: &mut RustContext,
    ) -> Result<TokenStream, HostError> {
        let name = format_ident!("host_{}", rust_results::name(&entry.name));
        let encode_name = format_ident!("encode_{}", rust_results::name(&entry.name));
        let source_name = &entry.name;
        let mut params = vec![];
        let mut arguments = vec![];
        let mut input_checks = vec![];
        let pipelines: BTreeSet<_> = entry.operations.iter().filter_map(Operation::pipeline).collect();
        for &r in &entry.inputs {
            let id = resource(r);
            let ty = match self.interface.frame_graph.resources[r.0].kind {
                FrameResourceKind::StorageBuffer | FrameResourceKind::Uniform => {
                    if let Some((dims, stride)) = entry.input_shapes.get(&r) {
                        let rank = dims.len();
                        let shape = format_ident!("shape_{}", r.0);
                        let constraints = dims
                            .iter()
                            .enumerate()
                            .filter_map(|(i, n)| n.map(|n| quote!(#shape[#i] != #n)));
                        input_checks.push(quote! {
                            let (#id, #shape) = #id;
                            if false #(|| #constraints)* {
                                return Err(HostError::Invalid("input shape disagrees with its declared type".into()));
                            }
                            support::check_array_size(#id, &#shape, #stride)?;
                        });
                        quote!((&Buffer, [u32; #rank]))
                    } else if entry.host_inputs.contains_key(&r) {
                        let bytes = host_parameter(r);
                        input_checks.push(quote! { let (#bytes, #id) = #id.upload(device, encoder); });
                        quote!(&ParameterBuffer)
                    } else {
                        quote!(&Buffer)
                    }
                }
                FrameResourceKind::PushConstant => quote!(&[u8]),
                FrameResourceKind::Texture | FrameResourceKind::StorageTexture => quote!(&Texture),
                FrameResourceKind::Sampler => quote!(&Sampler),
            };
            params.push(quote!(#id:#ty));
            arguments.push(quote!(#id));
            let resource = &self.interface.frame_graph.resources[r.0];
            let mut expected = BTreeSet::new();
            let mut uniform_bytes = 0u64;
            for binding in &resource.bindings {
                if !pipelines.contains(&binding.pipeline_index) {
                    continue;
                }
                if let Binding::StorageBuffer {
                    usage: BufferUsage::Input,
                    length: Some(crate::BufferLen::Fixed { bytes }),
                    ..
                } = &self.bindings(binding.pipeline_index)[binding.binding_index]
                {
                    expected.insert(*bytes);
                }
                if let Binding::Uniform { size, .. } =
                    &self.bindings(binding.pipeline_index)[binding.binding_index]
                {
                    uniform_bytes = uniform_bytes.max(u64::from(*size));
                }
            }
            if expected.len() > 1 {
                return Err(HostError::Invalid(format!(
                    "conflicting fixed sizes for input {}",
                    resource.name
                )));
            }
            if let Some(bytes) = expected.first() {
                let label = &resource.name;
                input_checks.push(quote! {
                    if #id.size() != #bytes {
                        return Err(HostError::Invalid(format!(
                            "input {} requires exactly {} bytes, got {}", #label, #bytes, #id.size()
                        )));
                    }
                });
            }
            if entry.host_inputs.contains_key(&r) && uniform_bytes > 0 {
                let label = &resource.name;
                input_checks.push(quote! {
                    if #id.size() < #uniform_bytes {
                        return Err(HostError::Invalid(format!(
                            "parameter {} requires at least {} shader bytes, got {}", #label, #uniform_bytes, #id.size()
                        )));
                    }
                });
            }
        }
        for name in &entry.scalar_inputs {
            let name = scalar(name);
            params.push(quote!(#name:u32));
            arguments.push(quote!(#name));
        }
        for (&id, &minimum) in &entry.host_inputs {
            let bytes =
                if self.interface.frame_graph.resources[id.0].kind == FrameResourceKind::PushConstant {
                    resource(id)
                } else {
                    host_parameter(id)
                };
            let label = &self.interface.frame_graph.resources[id.0].name;
            input_checks.push(quote! {
                if (#bytes.len() as u64) < #minimum {
                    return Err(HostError::Invalid(format!(
                        "CPU parameter {} requires at least {} bytes, got {}", #label, #minimum, #bytes.len()
                    )));
                }
            });
        }
        let mut code = input_checks;
        code.push(self.rust_operations(&entry.operations, entry, format, context)?);
        let results = self.rust_results(entry)?;
        let entry_id = format_ident!("ENTRY_{}", index);
        let mut used = BTreeSet::new();
        ReferencedNames(&mut used).visit_block(&parse2::<Block>(quote!({#(#code)* #results}))?);
        let device = used.contains("device").then(|| quote!(let device = &context.device.clone();));
        context.device |= device.is_some();
        let context_param =
            if device.is_some() || used.contains("context") { quote!(context) } else { quote!(_context) };
        // A recording API must never submit the caller's encoder behind its
        // back. Entries with genuine GPU readbacks retain the submitting API,
        // batching everything between readbacks into one command buffer.
        if used.contains("queue") {
            Ok(quote! {
                pub const #entry_id:&str=#source_name;
                /// Parameter buffers capture and upload their CPU values for this invocation.
                pub fn #name(#context_param:&mut HostContext,queue:&Queue,#(#params),*)->Result<OutputDescriptor,HostError>{
                    #device
                    let mut commands=device.create_command_encoder(&Default::default());
                    let encoder=&mut commands;
                    #(#code)*
                    let output=#results;
                    queue.submit(Some(commands.finish()));
                    Ok(output)
                }
            })
        } else {
            context.device = true;
            Ok(quote! {
                pub const #entry_id:&str=#source_name;
                /// Record and submit this entry. Reuse the context across calls.
                /// Parameter buffers capture and upload their CPU values for this invocation.
                pub fn #name(context:&mut HostContext,queue:&Queue,#(#params),*)->Result<OutputDescriptor,HostError>{
                    let mut encoder=context.device.create_command_encoder(&Default::default());
                    let output=#encode_name(context,&mut encoder,#(#arguments),*)?;
                    queue.submit(Some(encoder.finish()));
                    Ok(output)
                }
                /// Record this entry without submitting or waiting for the GPU.
                /// Submit recorded calls in order, including calls sharing a context.
                /// On error, discard the encoder; it may contain partial commands.
                /// Parameter uploads are recorded here, preserving each invocation's values.
                pub fn #encode_name(#context_param:&mut HostContext,encoder:&mut CommandEncoder,#(#params),*)->Result<OutputDescriptor,HostError>{
                    #device
                    #(#code)*
                    Ok(#results)
                }
            })
        }
    }

    fn rust_allocation(
        &self,
        a: &Allocation,
        entry: &Entry,
        context: &mut RustContext,
    ) -> Result<TokenStream, HostError> {
        let mut carried = BTreeSet::new();
        self.loop_resources(&entry.operations, &mut carried)?;
        let mut code = Vec::new();
        let mut scratch = Vec::new();

        match a {
            Allocation::Buffer {
                resource: r,
                bytes,
                initial_contents,
            } => {
                let id = resource(*r);
                let bytes = self.rust_expr(bytes, entry)?;
                let length = format_ident!("resource_{}_bytes", r.0);
                let label = &self.interface.frame_graph.resources[r.0].name;
                // Any carried buffer can become the result after rebinding.
                // A cached handle must not let a later call overwrite it.
                let allocate = if self.result_resource(entry, *r) || carried.contains(r) {
                    quote!(device.create_buffer(&descriptor))
                } else {
                    context.scratch = true;
                    let slot = r.0;
                    if *initial_contents == crate::InitialContents::Zeroed {
                        scratch.push(quote! {
                            if let Some(cached_buffer) = context.scratch.get(&#slot) {
                                encoder.clear_buffer(cached_buffer, 0, None);
                            }
                        });
                    }
                    quote!(support::scratch_buffer(device, &mut context.scratch, #slot, &descriptor))
                };
                let mutable = carried.contains(r).then(|| quote!(mut));
                code.push(quote!{
                        let #length=size(#bytes)?;
                        if #length>device.limits().max_buffer_size {return Err(HostError::Invalid(format!("buffer {} exceeds device limit",#label)));}
                        let #mutable #id={ let descriptor=BufferDescriptor{
                            label:Some(#label),size:#length.max(4),mapped_at_creation:false,
                            usage:BufferUsages::STORAGE|BufferUsages::COPY_SRC|BufferUsages::COPY_DST|BufferUsages::VERTEX|BufferUsages::INDEX|BufferUsages::INDIRECT,
                        }; #allocate };
                    });
            }
            Allocation::Texture {
                resource: r,
                width,
                height,
            } => {
                let id = resource(*r);
                let width = self.rust_expr(width, entry)?;
                let height = self.rust_expr(height, entry)?;
                let Some(Binding::StorageTexture { format, .. }) = self.texture_binding(*r) else {
                    return Err(HostError::Invalid("texture allocation without format".into()));
                };
                let format = texture_format(*format);
                let label = &self.interface.frame_graph.resources[r.0].name;
                code.push(quote!{let #id=device.create_texture(&TextureDescriptor{
                        label:Some(#label),size:Extent3d{width:dimension(#width)?,height:dimension(#height)?,depth_or_array_layers:1},
                        mip_level_count:1,sample_count:1,dimension:TextureDimension::D2,format:#format,
                        usage:TextureUsages::STORAGE_BINDING|TextureUsages::TEXTURE_BINDING|TextureUsages::RENDER_ATTACHMENT|TextureUsages::COPY_SRC|TextureUsages::COPY_DST,
                        view_formats:&[],
                    });});
            }
        }
        Ok(quote!(#(#scratch)* #(#code)*))
    }

    fn rust_loop_bindings<'a>(
        &self,
        pipeline: usize,
        bindings: impl Iterator<Item = (&'a ScalarSource, &'a BufferSource)>,
    ) -> Result<TokenStream, HostError> {
        let mut selections = Vec::new();
        let mut assignments = Vec::new();
        for (i, (current, next)) in bindings.enumerate() {
            let current = resource(self.scalar_resource(pipeline, current)?);
            let selected = format_ident!("carried_{i}");
            let value = self.rust_buffer_source(pipeline, next)?;
            selections.push(quote!(let #selected = #value;));
            assignments.push(quote!(#current = #selected;));
        }
        Ok(quote!({ #(#selections)* #(#assignments)* }))
    }

    fn rust_buffer_source(&self, pipeline: usize, source: &BufferSource) -> Result<TokenStream, HostError> {
        Ok(match source {
            BufferSource::Binding(binding) => {
                let source = resource(self.scalar_resource(pipeline, binding)?);
                quote!(#source.clone())
            }
            BufferSource::Select { tag, cases } => {
                let tag = self.rust_scalar(pipeline, tag)?;
                let cases = cases
                    .iter()
                    .map(|(key, source)| {
                        let source = resource(self.scalar_resource(pipeline, source)?);
                        Ok(quote!(#key => #source.clone()))
                    })
                    .collect::<Result<Vec<_>, HostError>>()?;
                quote!(match #tag { #(#cases,)* _ => return Err(HostError::Invalid("invalid memory tag".into())) })
            }
        })
    }

    fn rust_operations(
        &self,
        operations: &[Operation],
        entry: &Entry,
        format: ShaderFormat,
        context: &mut RustContext,
    ) -> Result<TokenStream, HostError> {
        let mut code = vec![];
        for operation in operations {
            code.push(match operation {
                Operation::Bind { name, value, mode } => {
                    let name = format_ident!("{}", name.replace('-', "_"));
                    let value = crate::scalar_emit::rust_scalar(value, &|source| Ok((source.resource()?, false)))?;
                    let declaration = match mode {
                        crate::program::BindMode::Let => quote!(let),
                        crate::program::BindMode::Initialize => quote!(let mut),
                        crate::program::BindMode::Assign => quote!(),
                    };
                    quote!(#declaration #name = #value;)
                }
                Operation::Allocate(allocation) => self.rust_allocation(allocation, entry, context)?,
                Operation::JoinBuffer { pipeline, target, source } => {
                    let bytes = format_ident!("resource_{}_bytes", target.0);
                    let target = resource(*target);
                    let value = self.rust_buffer_source(*pipeline, source)?;
                    quote! {
                        let #target = #value;
                        let #bytes = #target.size();
                    }
                }
                Operation::Choose { pipeline, condition, yes, no, outputs } => {
                    let condition = self.rust_scalar(*pipeline, condition)?;
                    let yes = self.rust_operations(yes, entry, format, context)?;
                    let no = self.rust_operations(no, entry, format, context)?;
                    let names = outputs.iter().map(|id| resource(*id)).collect::<Vec<_>>();
                    let bytes = outputs.iter().map(|id| format_ident!("resource_{}_bytes",id.0));
                    let tuple = quote!((#(#names,)*));
                    quote! {
                        let #tuple = if #condition { #yes #tuple } else { #no #tuple };
                        #(let #bytes = #names.size();)*
                    }
                }
                Operation::Loop { pipeline, region, test, body } => {
                    let repeated = &self.interface.dispatch_loops[*region];
                    let test = self.rust_operations(test, entry, format, context)?;
                    let body = self.rust_operations(body, entry, format, context)?;
                    let initial = self.rust_loop_bindings(*pipeline, repeated.carried.iter().map(|carry| (&carry.binding, &carry.initial)))?;
                    let next = self.rust_loop_bindings(*pipeline, repeated.carried.iter().map(|carry| (&carry.binding, &carry.next)))?;
                    match &repeated.control {
                        crate::DispatchLoopControl::Counted { count, index } => {
                            let count = self.rust_scalar(*pipeline, count)?;
                            let index = resource(self.scalar_resource(*pipeline, index)?);
                            quote!({
                                #initial
                                let iterations = #count;
                                for iteration in 0..iterations {
                                    support::write_buffer(device, encoder, &#index, 0, &(iteration as i32).to_le_bytes());
                                    #body
                                    #next
                                }
                            })
                        }
                        crate::DispatchLoopControl::While { initial_condition, condition, .. } => {
                            let condition = self.rust_scalar(*pipeline, condition)?;
                            let (setup, condition) = if let Some(value) = initial_condition {
                                (
                                    quote!(let mut first_dispatch_iteration = true;),
                                    quote!(if ::std::mem::take(&mut first_dispatch_iteration) {
                                        #value
                                    } else {
                                        #condition
                                    }),
                                )
                            } else {
                                (quote!(), condition)
                            };
                            quote!({
                                #initial
                                #setup
                                loop {
                                    #test
                                    if !(#condition) { break; }
                                    #body
                                    #next
                                }
                            })
                        }
                    }
                }
                Operation::Scalar { pipeline, task, value } => {
                    let mut task = self.interface.scalar_tasks[*task].clone();
                    task.value = value.clone();
                    self.rust_scalar_task(*pipeline, &task)?
                }
                Operation::Dispatch { pipeline, stage, groups } => {
                    let (create, run) = self.rust_dispatch(*pipeline, *stage, groups, entry, format)?;
                    context.compute.insert((*pipeline, *stage), create);
                    run
                }
                Operation::DispatchIndirect {
                    pipeline,
                    stage,
                    arguments,
                    offset,
                } => {
                    let (create, run) = self.rust_dispatch_indirect(
                        *pipeline,
                        *stage,
                        *arguments,
                        *offset,
                        format,
                    )?;
                    context.compute.insert((*pipeline, *stage), create);
                    run
                }
                Operation::Draw { pipeline, count } => {
                    let (count, create, run) = self.rust_draw(*pipeline, count.as_ref(), entry, format)?;
                    context.graphics.insert(*pipeline, (count, create));
                    run
                }
            });
        }
        Ok(quote!(#(#code)*))
    }

    fn rust_bindings(
        &self,
        p: usize,
        s: Option<usize>,
    ) -> Result<(TokenStream, Vec<TokenStream>), HostError> {
        let mut groups = BTreeMap::<u32, Vec<TokenStream>>::new();
        let mut views = vec![];
        let mut sets = vec![];
        for b in self.parameter_indices(p, s) {
            let binding = &self.bindings(p)[b];
            let id = resource(self.binding_resource(p, b)?);
            if let Binding::PushConstant { offset, size, .. } = binding {
                let stages = s.is_none().then(|| quote!(ShaderStages::VERTEX | ShaderStages::FRAGMENT,));
                sets.push(quote!(pass.set_push_constants(#stages #offset, support::push_constant_bytes(#id, #size)?);));
                continue;
            }
            let Some((set, slot)) = binding.slot() else {
                return Err(HostError::Invalid(
                    "rust-wgpu shader has an unlowered push constant".into(),
                ));
            };
            let value = match binding {
                Binding::StorageBuffer { .. } | Binding::Uniform { .. } => quote!(
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &#id,
                        offset: 0,
                        size: wgpu::BufferSize::new(#id.size()),
                    })
                ),
                Binding::Texture { view_dimension, .. } => {
                    let name = format_ident!("view_{}", b);
                    let d = match view_dimension {
                        TextureViewDimension::D1 => quote!(D1),
                        TextureViewDimension::D2 => quote!(D2),
                        TextureViewDimension::D2Array => quote!(D2Array),
                        TextureViewDimension::Cube => quote!(Cube),
                        TextureViewDimension::CubeArray => quote!(CubeArray),
                        TextureViewDimension::D3 => quote!(D3),
                    };
                    views.push(quote!(let #name=#id.create_view(&TextureViewDescriptor{dimension:Some(TextureViewDimension::#d),..Default::default()});));
                    quote!(BindingResource::TextureView(&#name))
                }
                Binding::StorageTexture { .. } => {
                    let name = format_ident!("view_{}", b);
                    views.push(quote!(let #name=#id.create_view(&Default::default());));
                    quote!(BindingResource::TextureView(&#name))
                }
                Binding::Sampler { .. } => quote!(BindingResource::Sampler(&#id)),
                Binding::PushConstant { .. } => {
                    return Err(HostError::Invalid("rust-wgpu cannot bind push constants".into()))
                }
            };
            groups.entry(set).or_default().push(quote!(BindGroupEntry{binding:#slot,resource:#value}));
        }
        let mut binds = vec![];
        let count = groups.keys().next_back().map_or(0, |set| set + 1);
        for set in 0..count {
            let entries = groups.get(&set).map(Vec::as_slice).unwrap_or(&[]);
            let name = format_ident!("group_{}", set);
            binds.push(quote!(let #name=device.create_bind_group(&BindGroupDescriptor{label:None,layout:&pipeline.get_bind_group_layout(#set),entries:&[#(#entries),*]});));
            sets.push(quote!(pass.set_bind_group(#set,&#name,&[]);));
        }
        Ok((quote!(#(#views)* #(#binds)*), sets))
    }

    fn rust_dispatch(
        &self,
        p: usize,
        s: usize,
        groups: &[Expr; 3],
        entry: &Entry,
        format: ShaderFormat,
    ) -> Result<(TokenStream, TokenStream), HostError> {
        let Pipeline::Compute(c) = &self.interface.pipelines[p] else {
            return Err(HostError::Invalid("dispatch without compute declaration".into()));
        };
        let name = &c.stages[s].entry_point;
        let cached = compute_name(p, s);
        let layout = self.rust_layout(p, Some(s), format)?;
        let (bindings, sets) = self.rust_bindings(p, Some(s))?;
        let dims = groups
            .iter()
            .map(|e| {
                let e = self.rust_expr(e, entry)?;
                Ok(quote!(dimension(#e)?))
            })
            .collect::<Result<Vec<_>, HostError>>()?;
        let create = quote! {
            #layout
            let pipeline=device.create_compute_pipeline(&ComputePipelineDescriptor{
                label:Some(#name),layout:Some(&layout),module:&shader,entry_point:Some(#name),compilation_options:Default::default(),cache:None,
            });
        };
        let run = quote! {{
            let groups=[#(#dims),*];
            if groups.iter().any(|&group_count|group_count>device.limits().max_compute_workgroups_per_dimension){return Err(HostError::Invalid("dispatch exceeds device limits".into()));}
            if groups.iter().all(|&group_count| group_count > 0) {
                let pipeline = &context.#cached;
                #bindings
                let mut pass=encoder.begin_compute_pass(&ComputePassDescriptor{label:Some(#name),timestamp_writes:None});
                pass.set_pipeline(&pipeline);#(#sets)*
                pass.dispatch_workgroups(groups[0],groups[1],groups[2]);
            }
        }};
        Ok((create, run))
    }

    fn rust_dispatch_indirect(
        &self,
        p: usize,
        s: usize,
        arguments: ResourceId,
        offset: u64,
        format: ShaderFormat,
    ) -> Result<(TokenStream, TokenStream), HostError> {
        let Pipeline::Compute(c) = &self.interface.pipelines[p] else {
            return Err(HostError::Invalid("dispatch without compute declaration".into()));
        };
        let name = &c.stages[s].entry_point;
        let cached = compute_name(p, s);
        let layout = self.rust_layout(p, Some(s), format)?;
        let (bindings, sets) = self.rust_bindings(p, Some(s))?;
        let arguments = resource(arguments);
        let create = quote! {
            #layout
            let pipeline=device.create_compute_pipeline(&ComputePipelineDescriptor{
                label:Some(#name),layout:Some(&layout),module:&shader,entry_point:Some(#name),compilation_options:Default::default(),cache:None,
            });
        };
        let run = quote! {{
            let pipeline = &context.#cached;
            #bindings
            let mut pass=encoder.begin_compute_pass(&ComputePassDescriptor{label:Some(#name),timestamp_writes:None});
            pass.set_pipeline(&pipeline);#(#sets)*
            pass.dispatch_workgroups_indirect(&#arguments,#offset);
        }};
        Ok((create, run))
    }
}

/// Emit only support items reachable from this program's host functions.
fn retain_helpers(items: &mut Vec<Item>, roots: &BTreeSet<String>) {
    fn name(item: &Item) -> Option<&Ident> {
        match item {
            Item::Fn(item) => Some(&item.sig.ident),
            Item::Struct(item) => Some(&item.ident),
            Item::Enum(item) => Some(&item.ident),
            Item::Impl(item) => match item.self_ty.as_ref() {
                syn::Type::Path(ty) => ty.path.segments.last().map(|segment| &segment.ident),
                _ => None,
            },
            _ => None,
        }
    }
    fn dependencies(items: &[Item], used: &mut BTreeSet<String>) {
        for item in items {
            if let Item::Mod(item) = item {
                if let Some((_, items)) = &item.content {
                    dependencies(items, used);
                }
            }
            if name(item).is_some_and(|name| used.contains(&name.to_string())) {
                ReferencedNames(used).visit_item(item);
            }
        }
    }
    fn trim(items: &mut Vec<Item>, used: &BTreeSet<String>) {
        items.retain_mut(|item| match item {
            Item::Mod(item) => {
                if let Some((_, items)) = &mut item.content {
                    trim(items, used);
                    items.iter().any(|item| !matches!(item, Item::Use(_)))
                } else {
                    true
                }
            }
            _ => name(item).is_none_or(|name| used.contains(&name.to_string())),
        });
        let mut references = BTreeSet::new();
        for item in items.iter().filter(|item| !matches!(item, Item::Use(_))) {
            ReferencedNames(&mut references).visit_item(item);
        }
        // Public reexports can be referenced by the enclosing generated module.
        items.retain_mut(|item| match item {
            Item::Use(import) => {
                if matches!(import.vis, Visibility::Public(_)) {
                    retain_import(&mut import.tree, used)
                } else {
                    retain_import(&mut import.tree, &references)
                }
            }
            _ => true,
        });
    }
    let mut used = roots.clone();
    loop {
        let count = used.len();
        dependencies(items, &mut used);
        if used.len() == count {
            break;
        }
    }
    trim(items, &used);
}

impl Program {
    fn rust_draw(
        &self,
        p: usize,
        count: Option<&Expr>,
        entry: &Entry,
        format: ShaderFormat,
    ) -> Result<(usize, TokenStream, TokenStream), HostError> {
        let Pipeline::Graphics(g) = &self.interface.pipelines[p] else {
            return Err(HostError::Invalid("draw without graphics declaration".into()));
        };
        let Some(vertex) = g.stages.iter().find(|s| s.stage == ShaderStage::Vertex) else {
            return Err(HostError::Invalid(
                "graphics pipeline without vertex shader".into(),
            ));
        };
        let vertex_name = &vertex.entry_point;
        let fragment = g.stages.iter().find(|s| s.stage == ShaderStage::Fragment);
        let layout = self.rust_layout(p, None, format)?;
        let (bindings, sets) = self.rust_bindings(p, None)?;
        let mut views = vec![];
        let mut targets = vec![];
        let mut colors = vec![];
        let mut formats = vec![];
        let color_count = g.fragment_outputs.iter().map(|o| o.location as usize + 1).max().unwrap_or(0);
        targets.resize(color_count, quote!(None));
        colors.resize(color_count, quote!(None));
        formats.resize(color_count, quote!(TextureFormat::Rgba8Unorm));
        let fragment_state = g.invocation.fragment_state;
        let blend = match fragment_state.blend {
            BlendMode::Replace => quote!(None),
            BlendMode::SourceOver => quote!(Some(BlendState::ALPHA_BLENDING)),
            BlendMode::Add => quote!(Some(BlendState {
                color: BlendComponent {
                    src_factor: BlendFactor::One,
                    dst_factor: BlendFactor::One,
                    operation: BlendOperation::Add
                },
                alpha: BlendComponent {
                    src_factor: BlendFactor::One,
                    dst_factor: BlendFactor::One,
                    operation: BlendOperation::Add
                }
            })),
        };
        let write_mask = if fragment_state.color_write {
            quote!(ColorWrites::ALL)
        } else {
            quote!(ColorWrites::empty())
        };
        let mut target_size = None;
        let mut sample_count = None;
        for output in &g.fragment_outputs {
            let id = resource(self.target_resource(&output.name)?);
            let view = format_ident!("target_{}", output.location);
            target_size = Some(quote!((#id.width(),#id.height())));
            sample_count = Some(quote!(#id.sample_count()));
            views.push(quote!(let #view=#id.create_view(&Default::default());));
            let location = output.location as usize;
            formats[location] = quote!(#id.format());
            targets[location] = quote!(Some(ColorTargetState{format:formats[#location],blend:#blend,write_mask:#write_mask}));
            colors[output.location as usize] = quote!(Some(RenderPassColorAttachment{view:&#view,resolve_target:None,depth_slice:None,ops:Operations{load:LoadOp::Load,store:StoreOp::Store}}));
        }
        let (depth_stencil, depth_attachment, depth_format) = if fragment_state.depth_test
            != DepthTest::Disabled
        {
            let id = resource(self.depth_target(p)?);
            if target_size.is_none() {
                target_size = Some(quote!((#id.width(),#id.height())));
                sample_count = Some(quote!(#id.sample_count()));
            }
            let depth_compare = match fragment_state.depth_test {
                DepthTest::Never => quote!(Never),
                DepthTest::Less => quote!(Less),
                DepthTest::LessEqual => quote!(LessEqual),
                DepthTest::Equal => quote!(Equal),
                DepthTest::GreaterEqual => quote!(GreaterEqual),
                DepthTest::Greater => quote!(Greater),
                DepthTest::Always => quote!(Always),
                DepthTest::Disabled => return Err(HostError::Invalid("disabled depth state".into())),
            };
            let write = fragment_state.depth_write;
            views.push(quote!(let depth_view=#id.create_view(&Default::default());));
            (
                quote!(Some(DepthStencilState{format:depth_format,depth_write_enabled:#write,depth_compare:CompareFunction::#depth_compare,stencil:Default::default(),bias:Default::default()})),
                quote!(Some(RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store
                    }),
                    stencil_ops: None
                })),
                quote!(Some(#id.format())),
            )
        } else {
            (quote!(None), quote!(None), quote!(None))
        };
        let Some(target_size) = target_size else {
            return Err(HostError::Invalid("draw has no attachments".into()));
        };
        let Some(sample_count) = sample_count else {
            return Err(HostError::Invalid("draw has no attachment sample count".into()));
        };
        let mut attributes = vec![];
        let mut vertex_buffers = vec![];
        let mut vertices = vec![];
        for (index, a) in g.vertex_inputs.iter().enumerate() {
            let name = format_ident!("attributes_{}", index);
            let location = a.slot;
            let stride = u64::from(a.format.byte_size());
            let variant = match a.format {
                VertexFormat::Float32 => quote!(Float32),
                VertexFormat::Float32x2 => quote!(Float32x2),
                VertexFormat::Float32x3 => quote!(Float32x3),
                VertexFormat::Float32x4 => quote!(Float32x4),
                VertexFormat::Sint32 => quote!(Sint32),
                VertexFormat::Sint32x2 => quote!(Sint32x2),
                VertexFormat::Sint32x3 => quote!(Sint32x3),
                VertexFormat::Sint32x4 => quote!(Sint32x4),
                VertexFormat::Uint32 => quote!(Uint32),
                VertexFormat::Uint32x2 => quote!(Uint32x2),
                VertexFormat::Uint32x3 => quote!(Uint32x3),
                VertexFormat::Uint32x4 => quote!(Uint32x4),
            };
            attributes.push(quote!(let #name=[VertexAttribute{format:VertexFormat::#variant,offset:0,shader_location:#location}];));
            vertex_buffers.push(quote!(VertexBufferLayout{array_stride:#stride,step_mode:VertexStepMode::Vertex,attributes:&#name}));
            let Some(id) = self.interface.frame_graph.resources.iter().position(|r| r.name == a.name)
            else {
                return Err(HostError::Invalid(format!("missing vertex buffer {}", a.name)));
            };
            let id = resource(ResourceId(id));
            let index = index as u32;
            vertices.push(quote!(pass.set_vertex_buffer(#index,#id.slice(..));));
        }
        let fragment = match fragment {
            Some(fragment) => {
                let name = &fragment.entry_point;
                quote!(Some(FragmentState{module:&shader,entry_point:Some(#name),compilation_options:Default::default(),targets:&[#(#targets),*]}))
            }
            None => quote!(None),
        };
        let topology = match g.invocation.topology {
            PrimitiveTopology::TriangleList => quote!(TriangleList),
            PrimitiveTopology::TriangleStrip => quote!(TriangleStrip),
            PrimitiveTopology::LineList => quote!(LineList),
            PrimitiveTopology::LineStrip => quote!(LineStrip),
            PrimitiveTopology::PointList => quote!(PointList),
        };
        let r = g.invocation.raster_state;
        let front = match r.front_face {
            FrontFace::Clockwise => quote!(Cw),
            FrontFace::CounterClockwise => quote!(Ccw),
        };
        let cull = match r.cull {
            CullMode::None => quote!(None),
            CullMode::Front => quote!(Some(Face::Front)),
            CullMode::Back => quote!(Some(Face::Back)),
        };
        let fill = match r.fill {
            FillMode::Fill => quote!(Fill),
            FillMode::Line => quote!(Line),
            FillMode::Point => quote!(Point),
        };
        let viewport = match r.viewport {
            Viewport::Target => quote!(),
            Viewport::Custom {
                origin,
                extent,
                depth,
            } => {
                let [x, y] = origin;
                let [w, h] = extent;
                let [lo, hi] = depth;
                quote!(pass.set_viewport(#x,#y,#w,#h,#lo,#hi);)
            }
        };
        let scissor = match r.scissor {
            Scissor::Target => quote!(),
            Scissor::Custom { origin, extent } => {
                let [x, y] = origin;
                let [w, h] = extent;
                quote! {
                    let (width,height)=#target_size;
                    let left=i64::from(#x).clamp(0,i64::from(width));
                    let top=i64::from(#y).clamp(0,i64::from(height));
                    let right=(i64::from(#x)+i64::from(#w)).clamp(left,i64::from(width));
                    let bottom=(i64::from(#y)+i64::from(#h)).clamp(top,i64::from(height));
                    pass.set_scissor_rect(left as u32,top as u32,(right-left) as u32,(bottom-top) as u32);
                }
            }
        };
        let draw = self.rust_draw_call(p, &g.invocation.draw, count, entry)?;
        let cached = render_name(p);
        let require_depth = (fragment_state.depth_test != DepthTest::Disabled).then(|| {
            quote! {
                let Some(depth_format) = depth_format else {
                    return Err(HostError::Invalid("missing depth attachment format".into()));
                };
            }
        });
        let create = quote! {
            #require_depth
            #(#attributes)* #layout
            let pipeline=device.create_render_pipeline(&RenderPipelineDescriptor{
                label:Some(#vertex_name),layout:Some(&layout),
                vertex:VertexState{module:&shader,entry_point:Some(#vertex_name),compilation_options:Default::default(),buffers:&[#(#vertex_buffers),*]},
                fragment:#fragment,
                primitive:PrimitiveState{topology:PrimitiveTopology::#topology,strip_index_format:None,front_face:FrontFace::#front,cull_mode:#cull,polygon_mode:PolygonMode::#fill,unclipped_depth:false,conservative:false},
                depth_stencil:#depth_stencil,multisample:MultisampleState{count:samples,..Default::default()},multiview:None,cache:None,
            });
        };
        let run = quote! {{
            #(#views)*
            let pipeline=context.#cached([#(#formats),*],#depth_format,#sample_count)?;
            #bindings
            {
                let mut pass=encoder.begin_render_pass(&RenderPassDescriptor{
                    label:Some(#vertex_name),color_attachments:&[#(#colors),*],depth_stencil_attachment:#depth_attachment,
                    timestamp_writes:None,occlusion_query_set:None,
                });
                pass.set_pipeline(&pipeline);#(#sets)* #(#vertices)* #viewport #scissor #draw
            }
        }};
        Ok((color_count, create, run))
    }

    fn rust_draw_call(
        &self,
        p: usize,
        draw: &DrawCall,
        count: Option<&Expr>,
        entry: &Entry,
    ) -> Result<TokenStream, HostError> {
        let count = || -> Result<TokenStream, HostError> {
            let expr = count.ok_or_else(|| HostError::Invalid("missing draw count".into()))?;
            let expr = self.rust_expr(expr, entry)?;
            Ok(quote!(dimension(#expr)?))
        };
        let index = |f: &IndexFormat| match f {
            IndexFormat::Uint16 => quote!(IndexFormat::Uint16),
            IndexFormat::Uint32 => quote!(IndexFormat::Uint32),
        };
        Ok(match draw {
            DrawCall::Direct {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => quote! {
                pass.draw(#first_vertex..support::draw_end(#first_vertex,#vertex_count)?,#first_instance..support::draw_end(#first_instance,#instance_count)?);
            },
            DrawCall::Indexed {
                indices,
                index_format,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
                ..
            } => {
                let r = self.draw_resource(p, indices)?;
                let n = count()?;
                let id = resource(r);
                let format = index(index_format);
                quote! {pass.set_index_buffer(#id.slice(..),#format);pass.draw_indexed(#first_index..support::draw_end(#first_index,#n)?,#vertex_offset,#first_instance..support::draw_end(#first_instance,#instance_count)?);}
            }
            DrawCall::Indirect { commands, offset, .. } => {
                let r = self.draw_resource(p, commands)?;
                let n = count()?;
                let id = resource(r);
                quote!(pass.multi_draw_indirect(&#id,#offset,#n);)
            }
            DrawCall::IndexedIndirect {
                indices,
                index_format,
                commands,
                offset,
                ..
            } => {
                let r = self.draw_resource(p, commands)?;
                let n = count()?;
                let id = resource(r);
                let indices = resource(self.draw_resource(p, indices)?);
                let format = index(index_format);
                quote!(pass.set_index_buffer(#indices.slice(..),#format);pass.multi_draw_indexed_indirect(&#id,#offset,#n);)
            }
        })
    }
}

#[derive(Default)]
struct InputNames {
    used: BTreeSet<String>,
}

impl<'ast> Visit<'ast> for InputNames {
    fn visit_pat_ident(&mut self, pattern: &'ast PatIdent) {
        self.used.insert(pattern.ident.to_string());
        visit::visit_pat_ident(self, pattern);
    }

    fn visit_expr_path(&mut self, expression: &'ast ExprPath) {
        if let Some(segment) = expression.path.segments.first() {
            self.used.insert(segment.ident.to_string());
        }
        visit::visit_expr_path(self, expression);
    }
}

fn rename_identifiers(tokens: TokenStream, replacements: &BTreeMap<String, Ident>) -> TokenStream {
    tokens
        .into_iter()
        .map(|token| match token {
            TokenTree::Ident(id) => {
                TokenTree::Ident(replacements.get(&id.to_string()).cloned().unwrap_or(id))
            }
            TokenTree::Group(group) => {
                let mut renamed = Group::new(
                    group.delimiter(),
                    rename_identifiers(group.stream(), replacements),
                );
                renamed.set_span(group.span());
                TokenTree::Group(renamed)
            }
            TokenTree::Punct(_) | TokenTree::Literal(_) => token,
        })
        .collect()
}

/// Struct field names and method names do not refer to imported helpers.
struct ReferencedNames<'a>(&'a mut BTreeSet<String>);

impl<'ast> Visit<'ast> for ReferencedNames<'_> {
    fn visit_path(&mut self, path: &'ast Path) {
        self.0.extend(path.segments.iter().map(|segment| segment.ident.to_string()));
        visit::visit_path(self, path);
    }

    fn visit_macro(&mut self, node: &'ast Macro) {
        collect_identifiers(node.tokens.clone(), self.0);
        visit::visit_macro(self, node);
    }
}

fn collect_identifiers(tokens: TokenStream, used: &mut BTreeSet<String>) {
    for token in tokens {
        match token {
            TokenTree::Ident(id) => {
                used.insert(id.to_string());
            }
            TokenTree::Group(group) => collect_identifiers(group.stream(), used),
            TokenTree::Punct(_) | TokenTree::Literal(_) => {}
        }
    }
}

fn retain_import(tree: &mut UseTree, used: &BTreeSet<String>) -> bool {
    match tree {
        UseTree::Name(name) => used.contains(&name.ident.to_string()),
        UseTree::Rename(name) => used.contains(&name.rename.to_string()),
        UseTree::Path(path) => retain_import(&mut path.tree, used),
        UseTree::Group(group) => {
            group.items = std::mem::take(&mut group.items)
                .into_iter()
                .filter_map(|mut item| retain_import(&mut item, used).then_some(item))
                .collect();
            !group.items.is_empty()
        }
        UseTree::Glob(_) => true,
    }
}
