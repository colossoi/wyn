//! Normalize strict expressions into bindings within each independently evaluated body.
use super::*;
use crate::tlc::{Body, LoopKind, SoacOp, Statement};
use crate::{LookupMap, SymbolId};

type BindingsInScope = LookupMap<SymbolId, Term>;

impl SoaTransformer<'_, '_> {
    pub(super) fn function_body(&mut self, term: Term) -> Term {
        self.function(term, &mut BindingsInScope::new())
    }

    fn function(&mut self, mut term: Term, env: &mut BindingsInScope) -> Term {
        if let TermKind::Lambda(mut lam) = term.kind {
            lam.body = Box::new(self.function(*lam.body, env));
            term.kind = TermKind::Lambda(lam);
            return term;
        }
        self.region(term, env)
    }

    fn region(&mut self, term: Term, env: &mut BindingsInScope) -> Term {
        let (ty, span) = (term.ty.clone(), term.span);
        let mut statements = Vec::new();
        let mut result = self.value(term, env, &mut statements);
        // Returning a tuple parameter exposes the same result slots as constructing the tuple here.
        if matches!(&result.ty, Type::Constructed(TypeName::Tuple(_), fields) if fields.len() > 1)
            && !matches!(result.kind, TermKind::Tuple(_))
        {
            result = self.bind_operation(result, &mut statements);
        }
        let results = match result.kind {
            TermKind::Tuple(parts) => parts,
            _ => vec![result],
        };
        self.term(ty, span, TermKind::Body(Body { statements, results }))
    }

    fn value(&mut self, term: Term, env: &mut BindingsInScope, out: &mut Vec<Statement>) -> Term {
        match term.kind {
            TermKind::Let { name, rhs, body, .. } => {
                let value = self.value(*rhs, env, out);
                let old = env.insert(name, value);
                let body = self.value(*body, env, out);
                if let Some(old) = old {
                    env.insert(name, old);
                } else {
                    env.remove(&name);
                }
                return body;
            }
            TermKind::Var(VarRef::Symbol(sym)) if env.contains_key(&sym) => {
                let mut value = clone_term_with_fresh_ids(&env[&sym], self.term_ids);
                value.ty = term.ty;
                return value;
            }
            TermKind::Lambda(_) => {
                let lam = self.function(term, env);
                return self.bind_operation(lam, out);
            }
            TermKind::TupleProj { tuple, idx } => {
                let tuple = self.value(*tuple, env, out);
                if let TermKind::Tuple(parts) = tuple.kind {
                    return parts.into_iter().nth(idx).expect("typed tuple projection");
                }
                let op = self.term(
                    term.ty,
                    term.span,
                    TermKind::TupleProj {
                        tuple: Box::new(tuple),
                        idx,
                    },
                );
                return self.bind_operation(op, out);
            }
            _ => {}
        }
        // Only strict operands may contribute statements to the current body.
        let mut nested = Vec::new();
        match &term.kind {
            TermKind::If {
                then_branch,
                else_branch,
                ..
            } => nested.extend([then_branch.id, else_branch.id]),
            TermKind::Loop {
                body,
                kind,
                init_bindings,
                ..
            } => {
                nested.push(body.id);
                nested.extend(init_bindings.iter().map(|(_, _, v)| v.id));
                if let LoopKind::While { cond } = kind {
                    nested.push(cond.id);
                }
            }
            TermKind::Soac(op) => match op {
                SoacOp::Map { lam, .. }
                | SoacOp::Scatter { lam, .. }
                | SoacOp::FlatMap { lam, .. }
                | SoacOp::BucketScatter { lam, .. } => nested.push(lam.lam.body.id),
                SoacOp::Scan { op, .. } | SoacOp::Reduce { op, .. } | SoacOp::ReduceByIndex { op, .. } => {
                    nested.push(op.lam.body.id)
                }
                SoacOp::Filter { pred, .. } => nested.push(pred.lam.body.id),
                SoacOp::ScatterRanges { lam, emit, .. } => {
                    nested.extend([lam.lam.body.id, emit.lam.body.id])
                }
            },
            _ => {}
        }
        let id = term.id;
        let op = term.map_children(id, &mut |child| {
            if nested.contains(&child.id) {
                self.region(child, env)
            } else {
                self.value(child, env, out)
            }
        });
        match &op.kind {
            TermKind::Var(_)
            | TermKind::BinOp(_)
            | TermKind::UnOp(_)
            | TermKind::Extern(_)
            | TermKind::IntLit(_)
            | TermKind::FloatLit(_)
            | TermKind::UnitLit
            | TermKind::BoolLit(_)
            | TermKind::Tuple(_) => return op,
            _ => {}
        }
        self.bind_results(op, out)
    }

    fn bind_results(&mut self, mut op: Term, out: &mut Vec<Statement>) -> Term {
        let TermKind::Soac(SoacOp::Map { lam, inputs }) = &mut op.kind else {
            return self.bind_operation(op, out);
        };
        let TermKind::Body(callback) = &mut lam.lam.body.kind else {
            unreachable!("normalized map callback")
        };
        let types = match &op.ty {
            Type::Constructed(TypeName::Tuple(_), fields) if fields.len() == callback.results.len() => {
                fields.as_slice()
            }
            ty => std::slice::from_ref(ty),
        };
        if types.len() != callback.results.len() {
            return self.bind_operation(op, out);
        }
        let sources: Vec<_> = callback
            .results
            .iter()
            .zip(types)
            .map(|(result, ty)| {
                let TermKind::Var(VarRef::Symbol(name)) = result.kind else {
                    return None;
                };
                let i = lam.lam.params.iter().position(|(param, _)| *param == name)?;
                let input = inputs.get(i)?;
                (ty.is_array() && input.array_type().elem_type() == ty.elem_type()).then_some(input)
            })
            .collect();
        let copied = sources.iter().flatten().count();
        // Dropping the final map would also drop any strict callback evaluations.
        if copied == 0
            || copied == sources.len()
                && (!callback.statements.is_empty()
                    || inputs.len() > 1 && inputs.iter().any(|v| !matches!(v, ArrayExpr::Var(..))))
        {
            return self.bind_operation(op, out);
        }

        let span = op.span;
        let mut kept_types = Vec::new();
        let mut lifted = Vec::new();
        for (source, ty) in sources.into_iter().zip(types) {
            lifted.push(if let Some(input) = source {
                let value = self.array_value(input, &input.array_type(), span);
                let copy = self.term(ty.clone(), span, TermKind::Copy(Box::new(value)));
                Some(self.bind_operation(copy, out))
            } else {
                kept_types.push(ty.clone());
                None
            });
        }
        let mut residual = Vec::new();
        if !kept_types.is_empty() {
            let mut keep = lifted.iter().map(Option::is_none);
            callback.results.retain(|_| keep.next().unwrap());
            lam.lam.ret_ty = result_type(&callback.results);
            lam.lam.body.ty = lam.lam.ret_ty.clone();
            let several = kept_types.len() > 1;
            op.ty = if several { crate::types::tuple(kept_types) } else { kept_types.pop().unwrap() };
            let value = self.bind_operation(op, out);
            residual = match value.kind {
                TermKind::Tuple(fields) if several => fields,
                _ => vec![value],
            };
        }
        let mut residual = residual.into_iter();
        let values = lifted.into_iter().map(|v| v.unwrap_or_else(|| residual.next().unwrap())).collect();
        self.pack(values, span)
    }

    fn pack(&mut self, mut values: Vec<Term>, span: Span) -> Term {
        if values.len() == 1 {
            values.pop().unwrap()
        } else {
            self.tuple(values, span)
        }
    }

    fn bind_operation(&mut self, operation: Term, out: &mut Vec<Statement>) -> Term {
        let types = match &operation.ty {
            Type::Constructed(TypeName::Tuple(_), fields) if fields.len() > 1 => fields.as_slice(),
            ty => std::slice::from_ref(ty),
        };
        let span = operation.span;
        let outputs: Vec<_> =
            types.iter().map(|ty| (self.symbols.alloc("_result".into()), ty.clone())).collect();
        let vars: Vec<_> = outputs
            .iter()
            .map(|(v, ty)| self.term(ty.clone(), span, TermKind::Var(VarRef::Symbol(*v))))
            .collect();
        out.push(Statement { outputs, operation });
        self.pack(vars, span)
    }
}

fn result_type(values: &[Term]) -> Type<TypeName> {
    match values {
        [one] => one.ty.clone(),
        fields => crate::types::tuple(fields.iter().map(|v| v.ty.clone()).collect()),
    }
}
