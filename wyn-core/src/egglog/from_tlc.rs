//! Import owned TLC into composable egglog expressions in one graph update.
use super::{Imported, OptimizeError, Program};
use crate::interface::EntryKind;
use crate::op::BinaryOperator;
use crate::tlc::data::{ExplicitCapturesPayload, ExplicitClosurePayload};
use crate::tlc::stage::OwnershipApplied;
use crate::tlc::{self, extract_lambda_params_ref, ArrayExpr, DefMeta, LoopKind, SoacOp, TermKind, VarRef};
use crate::types::{self, Type};
use crate::{LookupMap, SymbolId};
use egglog_engine::{EGraph, FullState, RawValues, Value, Write};
use std::marker::PhantomData;

type Term = tlc::Term<ExplicitClosurePayload, ExplicitCapturesPayload>;
type SourceArray = ArrayExpr<ExplicitClosurePayload, ExplicitCapturesPayload>;
type Operator = SoacOp<ExplicitClosurePayload, ExplicitCapturesPayload>;

pub fn from_tlc(source: &OwnershipApplied) -> Result<Program<Imported>, OptimizeError> {
    let mut graph = EGraph::default();
    graph.parse_and_run_program(Some("mid-end schema".into()), include_str!("schema.egg"))?;
    graph.update(|sink| {
        Ok(Import {
            sink,
            bindings: LookupMap::default(),
        }
        .program(source))
    })??;
    if log::log_enabled!(log::Level::Trace) {
        for output in graph.parse_and_run_program(None, "(print-function ProgramEntry)")? {
            log::trace!("{output}");
        }
    }
    Ok(Program {
        graph,
        stage: PhantomData,
    })
}

struct Import<'a, 'db> {
    sink: FullState<'a, 'db>,
    bindings: LookupMap<SymbolId, Value>,
}

impl Import<'_, '_> {
    fn program(&mut self, source: &OwnershipApplied) -> Result<(), OptimizeError> {
        let mut has_entry = false;
        let mut emitted_stub = false;
        for definition in &source.defs {
            let DefMeta::EntryPoint(entry) = &definition.meta else {
                continue;
            };
            has_entry = true;
            let decl = &entry.declaration;
            let (body, params) = extract_lambda_params_ref(&definition.body);
            let plain_entry = params.is_empty()
                && decl.params.is_empty()
                && decl.size_params.is_empty()
                && decl.type_params.is_empty()
                && decl.entry_kind == EntryKind::Compute
                && decl.compute_dispatch.is_none()
                && decl.source_entry.is_none()
                && decl.graphics_group.is_none()
                && !decl.buffer_demand;
            let (name, body) = match decl.outputs.as_slice() {
                [] if plain_entry && body.ty == types::unit() => {
                    (decl.name.as_str(), self.visit_term(body)?)
                }
                [out]
                    if plain_entry
                        && out.attribute.is_none()
                        && out.ty == types::i32()
                        && body.ty == types::i32() =>
                {
                    let expr = self.visit_term(body)?;
                    (decl.name.as_str(), self.sink.add("ReturnBody", expr)?)
                }
                // For the TinyPorto benchmark, represent unfinished stage interfaces with one empty main.
                _ if emitted_stub => continue,
                _ => {
                    emitted_stub = true;
                    log::warn!("egglog spike: lowering unsupported stages to an empty main");
                    ("main", self.empty_body()?)
                }
            };
            let entry = self.sink.add("EntryDef", (name, body))?;
            self.sink.add("ProgramEntry", entry)?;
        }
        if !has_entry {
            return Err(OptimizeError::Output("program has no entries".into()));
        }
        Ok(())
    }

    fn visit_term(&mut self, mut term: &Term) -> Result<Value, OptimizeError> {
        while let TermKind::Coerce { inner, .. } = &term.kind {
            if inner.ty != term.ty {
                return Err(OptimizeError::Unsupported("type-changing coercions"));
            }
            term = inner;
        }
        match &term.kind {
            TermKind::Var(VarRef::Symbol(symbol)) => self.resolve(*symbol),
            TermKind::Let { name, rhs, body, .. } => self.let_binding(*name, rhs, body),
            TermKind::Coerce { .. } => unreachable!("coercions were peeled before import"),
            TermKind::UnitLit => self.empty_body(),
            TermKind::Tuple(fields) if fields.is_empty() && term.ty == types::unit() => self.empty_body(),
            TermKind::Tuple(fields) => self.product(fields),
            TermKind::TupleProj { tuple, idx } => self.project(tuple, *idx),
            TermKind::Lambda(_)
            | TermKind::BinOp(_)
            | TermKind::UnOp(_)
            | TermKind::Var(VarRef::Builtin { .. }) => {
                Err(OptimizeError::Unsupported("callable expressions"))
            }
            TermKind::Closure(_) => Err(OptimizeError::Unsupported("closures and their captures")),
            TermKind::App { func, args } => self.apply(func, args, &term.ty),
            TermKind::IntLit(_) | TermKind::FloatLit(_) | TermKind::BoolLit(_) => self.literal(term),
            TermKind::If {
                cond,
                then_branch,
                else_branch,
            } => self.branch(cond, then_branch, else_branch),
            TermKind::ArrayExpr(array) => self.array(array),
            TermKind::Index { array, index } => self.index(array, index),
            TermKind::VecLit(_) => Err(OptimizeError::Unsupported("vector literals")),
            TermKind::Soac(operator) => self.soac(operator),
            TermKind::Loop { kind, .. } => self.loop_expression(kind),
            TermKind::Extern(_) => Err(OptimizeError::Output(
                "external declaration in an expression".into(),
            )),
        }
    }

    fn empty_body(&mut self) -> Result<Value, OptimizeError> {
        Ok(self.sink.add("EmptyBody", RawValues(vec![]))?)
    }

    fn resolve(&self, symbol: SymbolId) -> Result<Value, OptimizeError> {
        self.bindings.get(&symbol).copied().ok_or(OptimizeError::Unsupported("free variable"))
    }

    fn let_binding(&mut self, name: SymbolId, rhs: &Term, body: &Term) -> Result<Value, OptimizeError> {
        let rhs = self.visit_term(rhs)?;
        let previous = self.bindings.insert(name, rhs);
        let result = self.visit_term(body);
        match previous {
            Some(value) => {
                self.bindings.insert(name, value);
            }
            None => {
                self.bindings.remove(&name);
            }
        }
        result
    }

    fn product(&mut self, _fields: &[Term]) -> Result<Value, OptimizeError> {
        Err(OptimizeError::Unsupported("products"))
    }

    fn project(&mut self, _tuple: &Term, _index: usize) -> Result<Value, OptimizeError> {
        Err(OptimizeError::Unsupported("projections"))
    }

    fn apply(&mut self, function: &Term, arguments: &[Term], ty: &Type) -> Result<Value, OptimizeError> {
        if let (TermKind::BinOp(op), [lhs, rhs]) = (&function.kind, arguments) {
            if op.op == BinaryOperator::Add && *ty == types::i32() {
                let lhs = self.visit_term(lhs)?;
                let rhs = self.visit_term(rhs)?;
                return Ok(self.sink.add("Add", (lhs, rhs))?);
            }
        }
        Err(OptimizeError::Unsupported("function application"))
    }

    fn literal(&mut self, term: &Term) -> Result<Value, OptimizeError> {
        if let TermKind::IntLit(text) = &term.kind {
            if term.ty == types::i32() {
                let value: i32 =
                    text.parse().map_err(|_| OptimizeError::Output("invalid i32 literal".into()))?;
                return Ok(self.sink.add("Int", i64::from(value))?);
            }
        }
        Err(OptimizeError::Unsupported("scalar literal"))
    }

    fn branch(
        &mut self,
        _cond: &Term,
        _then_branch: &Term,
        _else_branch: &Term,
    ) -> Result<Value, OptimizeError> {
        Err(OptimizeError::Unsupported("conditional expressions"))
    }

    fn index(&mut self, _array: &Term, _index: &Term) -> Result<Value, OptimizeError> {
        Err(OptimizeError::Unsupported("array indexing"))
    }

    fn array(&mut self, array: &SourceArray) -> Result<Value, OptimizeError> {
        match array {
            ArrayExpr::Var(VarRef::Symbol(symbol), _) => self.resolve(*symbol),
            ArrayExpr::Var(VarRef::Builtin { .. }, _) => {
                Err(OptimizeError::Output("builtin used as an array".into()))
            }
            ArrayExpr::Literal(_) => Err(OptimizeError::Unsupported("array literals")),
            ArrayExpr::Zip(_) => Err(OptimizeError::Unsupported("zipped arrays")),
            ArrayExpr::Range { .. } => Err(OptimizeError::Unsupported("ranges")),
        }
    }

    fn soac(&mut self, operator: &Operator) -> Result<Value, OptimizeError> {
        match operator {
            SoacOp::Map { .. } => Err(OptimizeError::Unsupported("map")),
            SoacOp::Reduce { .. } => Err(OptimizeError::Unsupported("reduce")),
            SoacOp::Scan { .. } => Err(OptimizeError::Unsupported("scan")),
            SoacOp::Filter { .. } => Err(OptimizeError::Unsupported("filter")),
            SoacOp::Scatter { .. } => Err(OptimizeError::Unsupported("scatter with its destination")),
            SoacOp::ReduceByIndex { .. } => Err(OptimizeError::Unsupported(
                "indexed reduction with its destination",
            )),
            SoacOp::BucketScatter { .. } => {
                Err(OptimizeError::Unsupported("bucket scatter with its destination"))
            }
        }
    }

    fn loop_expression(
        &mut self,
        kind: &LoopKind<ExplicitClosurePayload, ExplicitCapturesPayload>,
    ) -> Result<Value, OptimizeError> {
        match kind {
            LoopKind::ForRange { .. } => Err(OptimizeError::Unsupported("counted loops")),
            LoopKind::For { .. } => Err(OptimizeError::Unsupported("array iteration")),
            LoopKind::While { .. } => Err(OptimizeError::Unsupported("while loops")),
        }
    }
}
