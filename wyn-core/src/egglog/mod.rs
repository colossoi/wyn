//! The mid-end owns the egglog graph from TLC import through physical planning.
use crate::gpumem::{EntryMetadata, Module, SourceOutput};
use crate::types::TypeName;
use egglog_engine::EGraph;

pub mod cost;
mod emit;
mod extract;
mod from_tlc;
mod interface;
mod loop_benchmark;
mod migration;
mod optimization;
mod phases;
pub use phases::*;
mod fusion;
mod region;

pub use from_tlc::{from_tlc, TlcTerm};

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
    #[error(transparent)]
    Plan(#[from] crate::gpumem::PlanError),
    #[error("unsupported in the egglog mid-end: {0}")]
    Unsupported(&'static str),
    #[error("egglog output: {0}")]
    Output(String),
}

pub struct Program<Stage> {
    graph: EGraph,
    metadata: EntryMetadata,
    first_scratch_binding: u32,
    types: wyn_base::Interner<u32, crate::types::Type>,
    stage: Stage,
}

impl<Stage> Program<Stage> {
    fn advance<Next>(self, next: impl FnOnce(Stage) -> Next) -> Program<Next> {
        Program {
            graph: self.graph,
            metadata: self.metadata,
            types: self.types,
            first_scratch_binding: self.first_scratch_binding,
            stage: next(self.stage),
        }
    }
}

pub struct Imported;
pub struct Fused;
pub struct Optimized;
pub struct Placed;
/// The extracted computation, event order, and launch are fixed for each selected compute region.
pub struct Scheduled(extract::Extracted);
pub struct InterfacesPrepared(extract::Extracted);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarOptimization {
    Basic,
    Full,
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
