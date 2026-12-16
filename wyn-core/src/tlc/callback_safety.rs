//! Evaluation guarantees for fully applied callbacks in TLC.
use super::data::{ExplicitCapturesPayload, ExplicitClosurePayload};
use super::stage::OwnershipApplied;
use super::{extract_lambda_params_ref, ArrayExpr, Payload, SoacOp, Term, TermKind, VarRef};
use crate::builtins::by_id;
use crate::{LookupMap, SymbolId};

#[cfg(test)]
type TypedTerm = Term<ExplicitClosurePayload, ExplicitCapturesPayload>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CallbackSafety {
    Total,
    /// Keep the operation under the same predicate as its original evaluation.
    Guarded,
    Unknown,
}

#[derive(Default)]
pub(crate) struct SafetyAnalysis<
    'a,
    C: Payload = ExplicitClosurePayload,
    S: Payload = ExplicitCapturesPayload,
> {
    definitions: LookupMap<SymbolId, &'a Term<C, S>>,
    summaries: LookupMap<SymbolId, CallbackSafety>,
}

impl<'a> SafetyAnalysis<'a> {
    pub(crate) fn new(program: &'a OwnershipApplied) -> Self {
        Self {
            definitions: program.defs.iter().map(|d| (d.name, &d.body)).collect(),
            summaries: LookupMap::default(),
        }
    }
}

impl<C: Payload, S: Payload> SafetyAnalysis<'_, C, S> {
    pub(crate) fn callback(&mut self, term: &Term<C, S>) -> CallbackSafety {
        use CallbackSafety::*;
        match &term.kind {
            TermKind::Var(VarRef::Symbol(id)) => {
                if let Some(&known) = self.summaries.get(id) {
                    return known;
                }
                let Some(&definition) = self.definitions.get(id) else {
                    return Unknown;
                };
                // A recursive path has no termination proof.
                self.summaries.insert(*id, Unknown);
                let summary = self.callback(definition);
                self.summaries.insert(*id, summary);
                summary
            }
            TermKind::BinOp(op) => {
                if op.op.is_speculatable() {
                    Total
                } else {
                    Guarded
                }
            }
            TermKind::UnOp(_) => Total,
            TermKind::Lambda(_) => {
                let (body, params) = extract_lambda_params_ref(term);
                let bound = |id| params.iter().any(|(sym, _)| *sym == id);
                if self.total_value(body, &bound) {
                    return Total;
                }
                let body = match &body.kind {
                    TermKind::Body(b) => b.sole_expression().unwrap_or(body),
                    _ => body,
                };
                if let TermKind::App { func, args } = &body.kind {
                    if matches!(&func.kind, TermKind::BinOp(op) if !op.op.is_speculatable())
                        && args.len() == 2
                        && args.iter().all(|a| self.total_value(a, &bound))
                    {
                        return Guarded;
                    }
                }
                Unknown
            }
            _ => Unknown,
        }
    }

    /// Removing an unused statement need not make its work safe to move
    /// into another lane. In particular, nested array work stays out of fusion.
    pub(crate) fn discardable(&mut self, term: &Term<C, S>) -> bool {
        match &term.kind {
            TermKind::Body(body) => {
                body.statements.iter().all(|s| self.discardable(&s.operation))
                    && body.results.iter().all(|v| self.discardable(v))
            }
            TermKind::If {
                cond,
                then_branch,
                else_branch,
            } => [cond, then_branch, else_branch].iter().all(|v| self.discardable(v)),
            TermKind::Copy(value) => self.discardable(value),
            // An unused pure arithmetic result can disappear.
            // This grants no permission to speculate a live operation.
            TermKind::App { func, args } if matches!(func.kind, TermKind::BinOp(_) | TermKind::UnOp(_)) => {
                args.iter().all(|arg| self.discardable(arg))
            }
            // Normalization binds strict range computations before the map.
            TermKind::Soac(SoacOp::Map { lam, inputs, .. }) => {
                inputs.iter().all(|a| match a {
                    ArrayExpr::Var(..) => true,
                    ArrayExpr::Range { start, len, step } => {
                        self.discardable(start)
                            && self.discardable(len)
                            && step.as_deref().is_none_or(|v| self.discardable(v))
                    }
                    _ => false,
                }) && self.discardable(&lam.lam.body)
            }
            TermKind::App { func, args } if matches!(func.kind,TermKind::Var(VarRef::Builtin{id,..}) if id==crate::builtins::catalog().known().length) =>
            {
                matches!(args.as_slice(), [v] if matches!(v.kind, TermKind::Var(_)))
            }
            _ => self.total_value(term, &|_| true),
        }
    }

    pub(crate) fn total_value(&mut self, term: &Term<C, S>, bound: &dyn Fn(SymbolId) -> bool) -> bool {
        match &term.kind {
            TermKind::Body(body) => {
                let mut locals = crate::LookupSet::new();
                for stmt in &body.statements {
                    if !self.total_value(&stmt.operation, &|v| locals.contains(&v) || bound(v)) {
                        return false;
                    }
                    locals.extend(stmt.outputs.iter().map(|(s, _)| *s));
                }
                body.results.iter().all(|r| self.total_value(r, &|v| locals.contains(&v) || bound(v)))
            }
            TermKind::Var(VarRef::Symbol(id)) => bound(*id),
            TermKind::IntLit(_) | TermKind::FloatLit(_) | TermKind::BoolLit(_) | TermKind::UnitLit => true,
            TermKind::Tuple(fields)
            | TermKind::VecLit(fields)
            | TermKind::ArrayExpr(super::ArrayExpr::Literal(fields)) => {
                fields.iter().all(|v| self.total_value(v, bound))
            }
            TermKind::TupleProj { tuple, .. } => self.total_value(tuple, bound),
            TermKind::Let { name, rhs, body, .. } => {
                self.total_value(rhs, bound) && self.total_value(body, &|id| id == *name || bound(id))
            }
            TermKind::If {
                cond,
                then_branch,
                else_branch,
            } => [cond, then_branch, else_branch].iter().all(|v| self.total_value(v, bound)),
            TermKind::App { func, args } => {
                let safe = match &func.kind {
                    TermKind::Var(VarRef::Builtin { id, overload_idx }) => {
                        by_id(*id).is_speculatable(*overload_idx)
                    }
                    TermKind::BinOp(op)
                        if matches!(op.op.speculation(), crate::op::Speculation::PositiveDivisor) =>
                    {
                        matches!(args.as_slice(), [_, divisor] if matches!(&divisor.kind,
                            TermKind::IntLit(n) if n.parse::<i32>().is_ok_and(|n| n > 0)))
                    }
                    _ => self.callback(func) == CallbackSafety::Total,
                };
                safe && args.iter().all(|v| self.total_value(v, bound))
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{BinaryOp, Span};
    use crate::op::BinaryOperator;
    use crate::tlc::{Lambda, TermIdSource};
    use crate::types;

    #[test]
    fn callback_summaries_follow_typed_operands_and_stop_at_recursion() {
        let mut ids = TermIdSource::new();
        let int = types::i32();
        let unary = types::function(int.clone(), int.clone());
        let x = SymbolId(1);
        let helper = SymbolId(2);
        let mut node = |ty, kind| TypedTerm::fresh(&mut ids, ty, Span::generated(), kind);
        let arg = node(int.clone(), TermKind::Var(VarRef::Symbol(x)));
        let reference = node(unary.clone(), TermKind::Var(VarRef::Symbol(helper)));
        let div = node(
            types::function(int.clone(), unary.clone()),
            TermKind::BinOp(BinaryOp {
                op: BinaryOperator::Divide,
            }),
        );
        let quotient = node(
            int.clone(),
            TermKind::App {
                func: Box::new(div),
                args: vec![arg.clone(), arg.clone()],
            },
        );
        let call = node(
            int.clone(),
            TermKind::App {
                func: Box::new(reference.clone()),
                args: vec![arg.clone()],
            },
        );
        let pair = node(
            types::tuple(vec![int.clone(), int.clone()]),
            TermKind::Tuple(vec![arg.clone(), arg.clone()]),
        );
        let mixed = node(
            pair.ty.clone(),
            TermKind::Tuple(vec![arg.clone(), quotient.clone()]),
        );
        let mut lambda = |body: TypedTerm| {
            let ret_ty = body.ty.clone();
            node(
                types::function(int.clone(), ret_ty.clone()),
                TermKind::Lambda(Lambda {
                    params: vec![(x, int.clone())],
                    body: Box::new(body),
                    ret_ty,
                }),
            )
        };
        let mut safety = SafetyAnalysis::default();
        assert_eq!(safety.callback(&lambda(pair)), CallbackSafety::Total);
        assert_eq!(safety.callback(&lambda(mixed)), CallbackSafety::Unknown);
        assert_eq!(safety.callback(&lambda(quotient)), CallbackSafety::Guarded);
        let identity = lambda(arg);
        let caller = lambda(call);
        safety.definitions.insert(helper, &identity);
        assert_eq!(safety.callback(&caller), CallbackSafety::Total);
        let mut recursive = SafetyAnalysis::default();
        recursive.definitions.insert(helper, &caller);
        assert_eq!(recursive.callback(&reference), CallbackSafety::Unknown);
    }
}
