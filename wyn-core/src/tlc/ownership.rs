//! TLC ownership validation, analysis, and ownership-driven rewriting.

mod analysis;
mod apply;
mod validate;

pub use apply::{apply_ownership, OwnershipApplied};
pub use validate::{check, validate_ownership, OwnershipValidated};

use super::{var_term_builtin_id, ArrayExpr, Payload, SoacOp, Term, TermKind};
use crate::{builtins::catalog, SymbolTable};

impl<C: Payload, S: Payload> Term<C, S> {
    /// The result owns its outer storage. Its elements can still refer to other arrays.
    pub(super) fn allocates_fresh_outer(&self, symbols: &SymbolTable) -> bool {
        match &self.kind {
            TermKind::Copy(_) | TermKind::ArrayExpr(ArrayExpr::Literal(_) | ArrayExpr::Range { .. }) => {
                true
            }
            TermKind::Soac(SoacOp::Map { .. } | SoacOp::Scan { .. } | SoacOp::Filter { .. }) => true,
            TermKind::App { func, .. } => {
                var_term_builtin_id(func, symbols) == Some(catalog().known().array_with)
            }
            _ => false,
        }
    }
}

#[cfg(test)]
use super::VarRef;
#[cfg(test)]
use analysis::{analyze, build, AnalysisState, Origin, OwnerId};

#[cfg(test)]
#[path = "ownership_tests.rs"]
mod ownership_tests;

#[cfg(test)]
#[path = "ownership_facts_tests.rs"]
mod ownership_facts_tests;
