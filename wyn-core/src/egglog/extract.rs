//! Read typed values and binders from the minimum-cost term DAG.
use super::{OptimizeError, FUNDAMENTAL_TYPES};
use crate::types::Type;
use crate::SymbolId;
use egglog_engine::{ast::Literal, EGraph, Term, TermDag, TermId};

pub(super) fn invalid(expected: &str) -> OptimizeError {
    OptimizeError::Output(format!("expected {expected} in extracted egglog term"))
}

pub(super) struct Decode<'a>(
    pub &'a TermDag,
    pub &'a wyn_base::IdArena<u32, Type>,
    pub &'a EGraph,
);

impl Decode<'_> {
    pub(super) fn ty(&self, id: TermId) -> Result<Type, OptimizeError> {
        match self.app(id)? {
            ("TypeRef", [slot]) => {
                let Some(ty) = self.1.get(self.u32(*slot)?) else {
                    return Err(invalid("interned TLC type"));
                };
                Ok(ty.clone())
            }
            (head, []) => {
                let Some((name, _)) = FUNDAMENTAL_TYPES.iter().find(|(_, n)| *n == head) else {
                    return Err(invalid("fundamental type"));
                };
                Ok(Type::Constructed(name.clone(), Vec::new()))
            }
            _ => Err(invalid("type constructor")),
        }
    }

    pub(super) fn app(&self, id: TermId) -> Result<(&str, &[TermId]), OptimizeError> {
        match self.0.get(id) {
            Term::App(head, args) => Ok((head, args)),
            _ => Err(invalid("constructor")),
        }
    }
    pub(super) fn vector(&self, id: TermId) -> Result<&[TermId], OptimizeError> {
        match self.app(id)? {
            ("vec-of", fields) | ("vec-empty", fields @ []) => Ok(fields),
            _ => Err(invalid("vector")),
        }
    }
    pub(super) fn text(&self, id: TermId) -> Result<&str, OptimizeError> {
        match self.0.get(id) {
            Term::Lit(Literal::String(s)) => Ok(s),
            _ => Err(invalid("string")),
        }
    }
    pub(super) fn number(&self, id: TermId) -> Result<i64, OptimizeError> {
        match self.0.get(id) {
            Term::Lit(Literal::Int(n)) => Ok(*n),
            _ => Err(invalid("integer")),
        }
    }
    pub(super) fn u32(&self, id: TermId) -> Result<u32, OptimizeError> {
        self.number(id)?.try_into().map_err(|_| invalid("u32"))
    }
    pub(super) fn usize(&self, id: TermId) -> Result<usize, OptimizeError> {
        self.number(id)?.try_into().map_err(|_| invalid("usize"))
    }
    pub(super) fn symbol(&self, id: TermId) -> Result<SymbolId, OptimizeError> {
        let ("Sym", [n]) = self.app(id)? else {
            return Err(invalid("symbol"));
        };
        Ok(SymbolId(self.u32(*n)?))
    }
}
