//! Import owned TLC into composable egglog expressions in one graph update.
use super::{Imported, OptimizeError, Program};
use crate::interface::EntryKind;
use crate::op::BinaryOperator;
use crate::tlc::data::{ExplicitCapturesPayload, ExplicitClosurePayload};
use crate::tlc::stage::OwnershipApplied;
use crate::tlc::{self, extract_lambda_params_ref, ArrayExpr, DefMeta, LoopKind, SoacOp, TermKind, VarRef};
use crate::types::{self, Type, TypeName};
use crate::{LookupMap, SymbolId};
use egglog_engine::{EGraph, FullState, RawValues, Value, Write};
use std::collections::BTreeMap;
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
            defaults: LookupMap::default(),
            stubs: BTreeMap::new(),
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
    // Temporary benchmark cache. Drop it when native imports replace typed placeholders.
    defaults: LookupMap<Type, Value>,
    // Temporary benchmark counts. Drop them when import and entry lowering no longer need stubs.
    stubs: BTreeMap<&'static str, usize>,
}

impl Import<'_, '_> {
    fn program(&mut self, source: &OwnershipApplied) -> Result<(), OptimizeError> {
        let mut has_entry = false;
        for definition in &source.defs {
            let (body, params) = extract_lambda_params_ref(&definition.body);
            let expr = self.visit_term(body)?;
            let DefMeta::EntryPoint(entry) = &definition.meta else {
                let name = crate::symbol_name_or_bug(&source.symbols, definition.name);
                self.sink.add("FunctionBody", (name, expr))?;
                continue;
            };
            has_entry = true;
            let decl = &entry.declaration;
            let compute = decl.entry_kind == EntryKind::Compute
                && decl.compute_dispatch.is_none()
                && decl.source_entry.is_none()
                && decl.graphics_group.is_none()
                && !decl.buffer_demand;
            // Temporary benchmark ABI. Parameters use typed defaults until SSA input lowering exists.
            if !params.is_empty() || !decl.params.is_empty() {
                *self.stubs.entry("entry parameters").or_default() += 1;
            }
            let body = match decl.outputs.as_slice() {
                [] if compute && body.ty == types::unit() => {
                    self.sink.add("EmptyBody", RawValues(vec![]))?
                }
                [out]
                    if compute
                        && out.attribute.is_none()
                        && out.ty == types::i32()
                        && body.ty == types::i32() =>
                {
                    self.sink.add("ReturnBody", expr)?
                }
                _ => {
                    *self.stubs.entry("entry interfaces").or_default() += 1;
                    self.sink.add("StubBody", expr)?
                }
            };
            let entry = self.sink.add("EntryDef", (decl.name.as_str(), body))?;
            self.sink.add("ProgramEntry", entry)?;
        }
        if !self.stubs.is_empty() {
            log::warn!("egglog benchmark stubs (TLC occurrences): {:?}", self.stubs);
        }
        if !has_entry {
            return Err(OptimizeError::Output("program has no entries".into()));
        }
        Ok(())
    }

    fn visit_term(&mut self, mut term: &Term) -> Result<Value, OptimizeError> {
        while let TermKind::Coerce { inner, .. } = &term.kind {
            if inner.ty != term.ty {
                return self.placeholder(term, "type-changing coercions");
            }
            term = inner;
        }
        let imported = match &term.kind {
            TermKind::Var(VarRef::Symbol(symbol)) => self.resolve(*symbol),
            TermKind::Let { name, rhs, body, .. } => self.let_binding(*name, rhs, body),
            TermKind::Coerce { .. } => unreachable!("coercions were peeled before import"),
            TermKind::UnitLit => self.typed_default(&term.ty),
            TermKind::Tuple(fields) if fields.is_empty() && term.ty == types::unit() => {
                self.typed_default(&term.ty)
            }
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
            TermKind::Extern(_) => Err(OptimizeError::Unsupported("external declarations")),
        };
        match imported {
            Err(OptimizeError::Unsupported(kind)) => self.placeholder(term, kind),
            other => other,
        }
    }

    fn placeholder(&mut self, term: &Term, kind: &'static str) -> Result<Value, OptimizeError> {
        *self.stubs.entry(kind).or_default() += 1;
        // Native expressions inside an unsupported operation still participate in saturation.
        let mut result = Ok(());
        term.for_each_child(&mut |child| {
            if result.is_ok() {
                result = self.visit_term(child).map(|_| ());
            }
        });
        result?;
        self.typed_default(&term.ty)
    }

    fn typed_default(&mut self, ty: &Type) -> Result<Value, OptimizeError> {
        if let Some(value) = self.defaults.get(ty) {
            return Ok(*value);
        }
        let value = match ty {
            Type::Constructed(TypeName::Int(32), _) => self.sink.add("Int", 0_i64)?,
            Type::Constructed(TypeName::Int(_) | TypeName::UInt(_) | TypeName::Float(_), _) => {
                self.sink.add("Zero", ty.to_string().as_str())?
            }
            Type::Constructed(TypeName::Bool, _) => self.sink.add("False", RawValues(vec![]))?,
            _ => self.sink.add("Hole", ty.to_string().as_str())?,
        };
        self.defaults.insert(ty.clone(), value);
        Ok(value)
    }

    fn resolve(&self, symbol: SymbolId) -> Result<Value, OptimizeError> {
        self.bindings.get(&symbol).copied().ok_or(OptimizeError::Unsupported("unlowered symbol references"))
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
