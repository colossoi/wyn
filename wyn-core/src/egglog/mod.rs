//! The mid-end owns the egglog graph from TLC import through SSA extraction.
use crate::ssa::builder::BuilderError;
use crate::types::TypeName;
use crate::PipelineTopologyPolicy;
use egglog_engine::EGraph;
use std::marker::PhantomData;
use wyn_base::timing;

pub mod cost;
mod destinations;
mod extract;
mod from_tlc;
mod graphics;
mod loop_benchmark;
mod region;
mod to_ssa;
mod values;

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

pub struct Program<Stage> {
    graph: EGraph,
    types: wyn_base::IdArena<u32, crate::types::Type>,
    stage: PhantomData<Stage>,
}

impl<Stage> Program<Stage> {
    fn advance<Next>(self) -> Program<Next> {
        Program {
            graph: self.graph,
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

pub fn fuse(program: Program<Imported>) -> Result<Program<Fused>, OptimizeError> {
    Ok(program.advance())
}

pub fn optimize(program: Program<Fused>) -> Result<Program<Optimized>, OptimizeError> {
    optimize_with_policy(program, ScalarOptimization::Full)
}

pub fn optimize_with_policy(
    mut program: Program<Fused>,
    _policy: ScalarOptimization,
) -> Result<Program<Optimized>, OptimizeError> {
    timing::time("egglog / scalar folding", || {
        program.graph.parse_and_run_program(None, "(run-schedule (saturate scalar-folding))")
    })?;
    if let Ok(stages) = std::env::var("WYN_EGGLOG_STAGE") {
        if std::env::var_os("WYN_EGGLOG_LOCAL_EARLY").is_none() {
            loop_benchmark::run(&mut program.graph, &stages)?;
        }
        if std::env::var_os("WYN_EGGLOG_PROFILE").is_some() {
            loop_benchmark::snapshot(&program.graph, "optimized")?;
        }
    }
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
    _topology: PipelineTopologyPolicy,
    costs: cost::CostModel,
) -> Result<Program<Placed>, OptimizeError> {
    costs.validate().map_err(|message| OptimizeError::Output(message.into()))?;
    timing::time("egglog / destinations", || {
        destinations::assign(&mut program.graph)
    })?;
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
    timing::time("egglog / execution geometry", || {
        program.graph.parse_and_run_program(None, "(run-schedule execution-geometry)")
    })?;
    Ok(program.advance())
}

pub fn prepare_interfaces(
    program: Program<Scheduled>,
) -> Result<Program<InterfacesPrepared>, OptimizeError> {
    Ok(program.advance())
}

pub fn prepare_host(program: Program<InterfacesPrepared>) -> Result<Program<HostPrepared>, OptimizeError> {
    Ok(program.advance())
}

pub fn with_timings<T>(verbose: bool, f: impl FnOnce() -> T) -> T {
    wyn_base::timing::with_enabled(verbose, || {
        let _span = wyn_base::timing::Span::new("egglog");
        f()
    })
}

#[cfg(test)]
#[test]
fn standalone_constant_folding() {
    use egglog_engine::CommandOutput;
    let mut graph = EGraph::default();
    let program = concat!(
        include_str!("schema.egg"),
        "\n",
        include_str!("tests/constant_folding.egg")
    );
    let output = graph.parse_and_run_program(None, program).unwrap();
    let Some(CommandOutput::ExtractBest(dag, _, term)) = output.last() else {
        panic!("expected an extracted entry");
    };
    assert_eq!(dag.to_string(*term), "(I32 5)");
}
