//! The mid-end owns the egglog graph from TLC import through SSA extraction.
use crate::host::{DrawCall, DrawCount, GraphicsInvocation};
use crate::interface::DrawBufferOperand;
use crate::ssa::builder::BuilderError;
use crate::types::TypeName;
use crate::{LookupMap, PipelineTopologyPolicy, SymbolId};
use egglog_engine::EGraph;
use std::marker::PhantomData;
use wyn_base::timing;

mod collections;
pub mod cost;
mod extract;
mod from_tlc;
mod loop_benchmark;
mod optimization;
mod region;
mod to_ssa;

pub use from_tlc::{from_tlc, TlcTerm};
pub use to_ssa::to_ssa;

const FUNDAMENTAL_TYPES: &[(TypeName, &str)] = &[
    (TypeName::Bool, "TyBool"),
    (TypeName::Int(8), "TyI8"),
    (TypeName::Int(16), "TyI16"),
    (TypeName::Int(32), "TyI32"),
    (TypeName::Int(64), "TyI64"),
    (TypeName::UInt(8), "TyU8"),
    (TypeName::UInt(16), "TyU16"),
    (TypeName::UInt(32), "TyU32"),
    (TypeName::UInt(64), "TyU64"),
    (TypeName::Float(16), "TyF16"),
    (TypeName::Float(32), "TyF32"),
    (TypeName::Float(64), "TyF64"),
    (TypeName::Unit, "TyUnit"),
];

#[derive(Debug, thiserror::Error)]
pub enum OptimizeError {
    #[error("egglog optimization: {0}")]
    Engine(#[from] egglog_engine::Error),
    #[error("SSA lowering: {0}")]
    Ssa(#[from] BuilderError),
    #[error("unsupported in the egglog mid-end: {0}")]
    Unsupported(&'static str),
    #[error("egglog output: {0}")]
    Output(String),
}

#[derive(Default)]
struct GraphicsDraws {
    invocations: Vec<GraphicsInvocation<DrawBufferOperand>>,
    producers: LookupMap<SymbolId, String>,
}

/// The counted buffer is the command buffer for both kinds of indirect draw.
fn counted_draw_buffer<B>(draw: &mut DrawCall<B>) -> Option<&mut B> {
    match draw {
        DrawCall::Indexed {
            indices,
            index_count: DrawCount::BufferLength,
            ..
        } => Some(indices),
        DrawCall::Indirect {
            commands,
            draw_count: DrawCount::BufferLength,
            ..
        }
        | DrawCall::IndexedIndirect {
            commands,
            draw_count: DrawCount::BufferLength,
            ..
        } => Some(commands),
        _ => None,
    }
}

pub struct Program<Stage> {
    graph: EGraph,
    draws: GraphicsDraws,
    types: wyn_base::IdArena<u32, crate::types::Type>,
    stage: PhantomData<Stage>,
}

impl<Stage> Program<Stage> {
    fn advance<Next>(self) -> Program<Next> {
        Program {
            graph: self.graph,
            draws: self.draws,
            types: self.types,
            stage: PhantomData,
        }
    }
}

pub struct Imported;
pub struct Fused;
pub struct Optimized;
pub struct Placed;
pub struct Scheduled;
pub struct InterfacesPrepared;
pub struct HostPrepared;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarOptimization {
    Basic,
    Full,
}

pub fn fuse(mut program: Program<Imported>) -> Result<Program<Fused>, OptimizeError> {
    program.graph.parse_and_run_program(None, include_str!("loop_dependencies.egg"))?;
    program.graph.parse_and_run_program(None, include_str!("row_shapes.egg"))?;
    program.graph.parse_and_run_program(None, include_str!("array_shapes.egg"))?;
    if program.graph.get_size("UnequalRowExtents") != 0 || program.graph.get_size("VaryingRows") != 0 {
        return Err(OptimizeError::Output(
            "array rows must have the same shape".into(),
        ));
    }
    program.graph.parse_and_run_program(None, include_str!("dense_fusion.egg"))?;
    Ok(program.advance())
}

pub fn optimize(program: Program<Fused>) -> Result<Program<Optimized>, OptimizeError> {
    optimize_with_policy(program, ScalarOptimization::Full)
}

pub fn optimize_with_policy(
    mut program: Program<Fused>,
    policy: ScalarOptimization,
) -> Result<Program<Optimized>, OptimizeError> {
    timing::time("egglog / scalar folding", || {
        program.graph.parse_and_run_program(None, "(run-schedule (saturate scalar-folding))")
    })?;
    timing::time("egglog / optimization loop", || optimization::run(&mut program))?;
    if policy == ScalarOptimization::Basic {
        program.graph.parse_and_run_program(
            Some("scalar helper outlining".into()),
            include_str!("scalar_outline.egg"),
        )?;
    }
    // Finish expression rewrites before placement commits use-sensitive plans.
    timing::time("egglog / texture read demand", || {
        program.graph.parse_and_run_program(
            Some("texture read demand".into()),
            include_str!("texture_reads.egg"),
        )
    })?;
    timing::time("egglog / refresh dependency facts", || {
        program.graph.parse_and_run_program(None, "(run-schedule (saturate loop-dependencies))")
    })?;
    timing::time("egglog / active event operands", || {
        program.graph.parse_and_run_program(
            Some("active dependencies".into()),
            include_str!("active_dependencies.egg"),
        )
    })?;
    Ok(program.advance())
}

pub fn place(
    program: Program<Optimized>,
    topology: PipelineTopologyPolicy,
) -> Result<Program<Placed>, OptimizeError> {
    place_with_cost_model(program, topology, cost::CostModel::default())
}

pub fn place_with_cost_model(
    mut program: Program<Optimized>,
    topology: PipelineTopologyPolicy,
    costs: cost::CostModel,
) -> Result<Program<Placed>, OptimizeError> {
    costs.validate().map_err(|message| OptimizeError::Output(message.into()))?;
    if topology == PipelineTopologyPolicy::AllowGenerated {
        program.graph.parse_and_run_program(None, "(GeneratedStages)")?;
    }
    Ok(program.advance())
}

pub fn schedule(program: Program<Placed>) -> Result<Program<Scheduled>, OptimizeError> {
    schedule_with_cost_model(program, false, cost::CostModel::default())
}

pub fn schedule_with_cost_model(
    mut program: Program<Placed>,
    _subgroups: bool,
    costs: cost::CostModel,
) -> Result<Program<Scheduled>, OptimizeError> {
    costs.validate().map_err(|message| OptimizeError::Output(message.into()))?;
    program.graph.parse_and_run_program(None, "(run-schedule (saturate select-iteration))")?;
    program.graph.parse_and_run_program(None, include_str!("publication_plan.egg"))?;
    Ok(program.advance())
}

pub fn prepare_interfaces(
    program: Program<Scheduled>,
) -> Result<Program<InterfacesPrepared>, OptimizeError> {
    Ok(program.advance())
}

pub fn prepare_host(
    mut program: Program<InterfacesPrepared>,
) -> Result<Program<HostPrepared>, OptimizeError> {
    program.graph.parse_and_run_program(None, "(run-schedule (saturate physical-planning))")?;
    program.graph.parse_and_run_program(None, include_str!("partial_reuse.egg"))?;
    Ok(program.advance())
}

pub fn with_timings<T>(verbose: bool, f: impl FnOnce() -> T) -> T {
    wyn_base::timing::with_enabled(verbose, || {
        let _span = wyn_base::timing::Span::new("egglog");
        f()
    })
}

#[cfg(test)]
#[path = "schema_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "execution_groups_tests.rs"]
mod execution_groups_tests;
