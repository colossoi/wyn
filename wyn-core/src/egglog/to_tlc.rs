//! Decode a native body at the import boundary. A TLC occurrence gets a fresh ID on reconstruction.
use super::{from_tlc::TlcTerm, OptimizeError, Program};
use crate::op::{BinaryOperator, UnaryOperator};
use crate::{ast, builtins, tlc, SymbolId};
use egglog_engine::{ast::Literal, Read, Term, TermDag, TermId};

impl<Stage> Program<Stage> {
    /// Recover an expression, including binder identities and result types.
    /// Reconstructed nodes have generated source spans. Pending operators return an explicit error.
    pub fn tlc_body(&self, name: SymbolId, ids: &mut tlc::TermIdSource) -> Result<TlcTerm, OptimizeError> {
        let value = self
            .graph
            .read(|r| {
                let Some(symbol) = r.eclass_of("Sym", i64::from(name.0))? else {
                    return Ok(None);
                };
                r.lookup("DefinitionBody", symbol)
            })?
            .ok_or_else(|| OptimizeError::Output(format!("missing TLC body for {name}")))?;
        let sort = self.graph.get_sort_by_name("Expr").ok_or_else(|| invalid("Expr sort"))?;
        let (dag, root, _) = self.graph.extract_value(sort, value)?;
        Decode(&dag, &self.types).term(root, ids)
    }
}

pub(super) fn invalid(expected: &str) -> OptimizeError {
    OptimizeError::Output(format!("expected {expected} in extracted TLC"))
}

pub(super) struct Decode<'a>(
    pub &'a TermDag,
    pub &'a wyn_base::IdArena<u32, crate::types::Type>,
);

impl Decode<'_> {
    pub(super) fn ty(&self, id: TermId) -> Result<&crate::types::Type, OptimizeError> {
        let ("TypeRef", [slot]) = self.app(id)? else {
            return Err(invalid("type reference"));
        };
        self.1.get(self.u32(*slot)?).ok_or_else(|| invalid("interned TLC type"))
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
    fn number(&self, id: TermId) -> Result<i64, OptimizeError> {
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
    fn terms(&self, id: TermId, ids: &mut tlc::TermIdSource) -> Result<Vec<TlcTerm>, OptimizeError> {
        self.vector(id)?.iter().map(|v| self.term(*v, ids)).collect()
    }

    pub(super) fn term(&self, id: TermId, ids: &mut tlc::TermIdSource) -> Result<TlcTerm, OptimizeError> {
        let ("Typed", [ty, expr]) = self.app(id)? else {
            return Err(invalid("typed expression"));
        };
        use tlc::TermKind::*;
        let kind = match self.app(*expr)? {
            ("Var", [id]) => Var(tlc::VarRef::Symbol(self.symbol(*id)?)),
            ("Builtin", [id, overload]) => {
                let def =
                    builtins::catalog().defs().get(self.usize(*id)?).ok_or_else(|| invalid("builtin"))?;
                let overload_idx = self.usize(*overload)?;
                def.overloads().get(overload_idx).ok_or_else(|| invalid("builtin overload"))?;
                Var(tlc::VarRef::Builtin {
                    id: def.id,
                    overload_idx,
                })
            }
            ("BinOp", [op]) => {
                let ("Binary", [op]) = self.app(*op)? else {
                    return Err(invalid("binary operator"));
                };
                BinOp(ast::BinaryOp {
                    op: BinaryOperator::try_from(self.text(*op)?)
                        .map_err(|_| invalid("binary operator"))?,
                })
            }
            ("UnOp", [op]) => {
                let ("Unary", [op]) = self.app(*op)? else {
                    return Err(invalid("unary operator"));
                };
                UnOp(ast::UnaryOp {
                    op: UnaryOperator::try_from(self.text(*op)?).map_err(|_| invalid("unary operator"))?,
                })
            }
            ("IntLit", [s]) => IntLit(self.text(*s)?.into()),
            ("FloatBits", [n]) => FloatLit(f32::from_bits(self.u32(*n)?)),
            ("BoolLit", [b]) => {
                let Term::Lit(Literal::Bool(value)) = self.0.get(*b) else {
                    return Err(invalid("bool"));
                };
                BoolLit(*value)
            }
            ("UnitLit", []) => UnitLit,
            ("App", [func, args]) => App {
                func: self.term(*func, ids)?.into(),
                args: self.terms(*args, ids)?,
            },
            ("Let", [name, name_ty, rhs, body]) => Let {
                name: self.symbol(*name)?,
                name_ty: self.ty(*name_ty)?.clone(),
                rhs: self.term(*rhs, ids)?.into(),
                body: self.term(*body, ids)?.into(),
            },
            ("If", [cond, yes, no]) => If {
                cond: self.term(*cond, ids)?.into(),
                then_branch: self.term(*yes, ids)?.into(),
                else_branch: self.term(*no, ids)?.into(),
            },
            ("Tuple", [fields]) => Tuple(self.terms(*fields, ids)?),
            ("VecLit", [fields]) => VecLit(self.terms(*fields, ids)?),
            ("TupleProj", [tuple, idx]) => TupleProj {
                tuple: self.term(*tuple, ids)?.into(),
                idx: self.usize(*idx)?,
            },
            ("Lambda", [params, ret, body]) => {
                let params = self
                    .vector(*params)?
                    .iter()
                    .map(|p| {
                        let ("Bind", [sym, ty]) = self.app(*p)? else {
                            return Err(invalid("binder"));
                        };
                        Ok((self.symbol(*sym)?, self.ty(*ty)?.clone()))
                    })
                    .collect::<Result<_, OptimizeError>>()?;
                Lambda(tlc::Lambda {
                    params,
                    ret_ty: self.ty(*ret)?.clone(),
                    body: self.term(*body, ids)?.into(),
                })
            }
            ("Closure", [code, n, captures]) => Closure(tlc::data::ExplicitClosure {
                code: self.symbol(*code)?,
                param_count: self.usize(*n)?,
                captures: self.terms(*captures, ids)?,
            }),
            ("Coerce", [inner, target]) => Coerce {
                inner: self.term(*inner, ids)?.into(),
                target_ty: self.ty(*target)?.clone(),
            },
            ("Index", [array, index]) => Index {
                array: self.term(*array, ids)?.into(),
                index: self.term(*index, ids)?.into(),
            },
            ("Extern", [s]) => Extern(self.text(*s)?.into()),
            ("Pending", [kind, _]) => {
                return Err(OptimizeError::Output(format!(
                    "TLC round trip pending for {}",
                    self.text(*kind)?
                )))
            }
            _ => return Err(invalid("TLC expression")),
        };
        Ok(TlcTerm::fresh(
            ids,
            self.ty(*ty)?.clone(),
            ast::Span::generated(),
            kind,
        ))
    }
}
