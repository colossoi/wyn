//! Typed host programs with WHL and Rust/WGPU emitters.

pub mod arithmetic;
pub mod interface;
mod program;
mod results;
mod rust_context;
mod rust_layout;
mod rust_results;
mod rust_wgpu;
mod scalar;
mod scalar_emit;
mod whl;

pub use interface::{
    Access, BackingRef, Binding, BlendMode, BufferJoin, BufferLen, BufferSource, BufferUsage,
    ComputePipeline, ComputeStage, CullMode, DepthTest, DispatchBranch, DispatchLoop, DispatchLoopControl,
    DispatchSize, DrawBufferRef, DrawCall, DrawCount, FillMode, FragmentOutput, FragmentState, FrameAccess,
    FrameBindingRef, FrameGraph, FramePass, FramePassKind, FrameResource, FrameResourceExtent,
    FrameResourceKind, FrontFace, GraphicsInvocation, GraphicsPipeline, GraphicsStage, IndexFormat,
    InitialContents, LoopCarry, ModuleInterface, Pipeline, PrimitiveTopology, RasterState, ResultShape,
    SamplerBindingType, ScalarMerge, Scissor, ShaderStage, SourceResultBinding, StageBindingUses,
    StorageImageFormat, StorageTextureSize, TextureSampleType, TextureViewDimension, UniformMember,
    VertexAttribute, VertexFormat, Viewport,
};
pub use program::{
    Allocation, BindMode, Entry, Expr, HostError, Operation, Program, ResourceId, ShaderFormat,
};
pub use results::{ResultField, ResultKind, ResultLayout, ResultScalar};
pub use scalar::{ScalarExpr, ScalarSource, ScalarTask, ScalarType};
