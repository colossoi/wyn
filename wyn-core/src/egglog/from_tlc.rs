//! Import TLC bodies as typed recursive expressions. Only binders have identities in the schema.
use super::{Imported, OptimizeError, Program};
use crate::interface::EntryKind;
use crate::tlc::data::{ExplicitCapturesPayload, ExplicitClosurePayload};
use crate::tlc::stage::OwnershipApplied;
use crate::tlc::{self, extract_lambda_params_ref, DefMeta, TermKind, VarRef};
use crate::types::{self, Type};
use crate::SymbolId;
use egglog_engine::sort::VecContainer;
use egglog_engine::{Core, EGraph, FullState, RawValues, Value, Write};
use std::marker::PhantomData;

pub type TlcTerm = tlc::Term<ExplicitClosurePayload, ExplicitCapturesPayload>;

pub fn from_tlc(source: &OwnershipApplied) -> Result<Program<Imported>, OptimizeError> {
    let mut graph = EGraph::default();
    graph.parse_and_run_program(Some("TLC schema".into()), include_str!("schema.egg"))?;
    let mut types = wyn_base::Interner::new();
    graph.update(|sink| {
        Ok(Import {
            sink,
            types: &mut types,
        }
        .program(source))
    })??;
    Ok(Program {
        graph,
        types: types.into_arena(),
        stage: PhantomData,
    })
}

struct Import<'a, 'db, 't> {
    sink: FullState<'a, 'db>,
    types: &'t mut wyn_base::Interner<u32, Type>,
}

impl Import<'_, '_, '_> {
    fn ty(&mut self, ty: &Type) -> Result<Value, OptimizeError> {
        Ok(self.sink.add("TypeRef", i64::from(self.types.intern(ty)))?)
    }

    fn program(&mut self, source: &OwnershipApplied) -> Result<(), OptimizeError> {
        let mut entries = 0;
        let mut stub_interfaces = 0;
        for def in &source.defs {
            let expr = self.term(&def.body)?;
            let sym = self.symbol(def.name)?;
            self.sink.set("DefinitionBody", sym, expr)?;
            let DefMeta::EntryPoint(entry) = &def.meta else {
                continue;
            };
            entries += 1;
            let decl = &entry.declaration;
            let (result, _) = extract_lambda_params_ref(&def.body);
            let compute = decl.entry_kind == EntryKind::Compute
                && decl.compute_dispatch.is_none()
                && decl.source_entry.is_none()
                && decl.graphics_group.is_none()
                && !decl.buffer_demand;
            let body = match decl.outputs.as_slice() {
                [] if compute && result.ty == types::unit() => {
                    self.sink.add("EmptyBody", RawValues(vec![]))?
                }
                [out]
                    if compute
                        && out.attribute.is_none()
                        && out.ty == types::i32()
                        && result.ty == types::i32() =>
                {
                    self.sink.add("ReturnBody", expr)?
                }
                _ => {
                    stub_interfaces += 1;
                    self.sink.add("StubBody", expr)?
                }
            };
            let entry = self.sink.add("EntryDef", (decl.name.as_str(), body))?;
            self.sink.add("ProgramEntry", entry)?;
        }
        if entries == 0 {
            return Err(OptimizeError::Output("program has no entries".into()));
        }
        if stub_interfaces > 0 {
            log::warn!("egglog benchmark: {stub_interfaces} stub entry interfaces");
        }
        Ok(())
    }

    fn vector(&mut self, data: Vec<Value>) -> Value {
        self.sink.container_to_value(VecContainer {
            data,
            do_rebuild: true,
        })
    }

    fn symbol(&mut self, sym: SymbolId) -> Result<Value, OptimizeError> {
        Ok(self.sink.add("Sym", i64::from(sym.0))?)
    }

    fn terms(&mut self, terms: &[TlcTerm]) -> Result<Value, OptimizeError> {
        let items = terms.iter().map(|t| self.term(t)).collect::<Result<_, _>>()?;
        Ok(self.vector(items))
    }

    fn term(&mut self, term: &TlcTerm) -> Result<Value, OptimizeError> {
        use TermKind::*;
        let kind = match &term.kind {
            Var(VarRef::Symbol(id)) => {
                let id = self.symbol(*id)?;
                self.sink.add("Var", id)?
            }
            Var(VarRef::Builtin { id, overload_idx }) => {
                self.sink.add("Builtin", (id.as_index() as i64, *overload_idx as i64))?
            }
            BinOp(op) => {
                let value = self.sink.add("Binary", op.op.symbol())?;
                self.sink.add("BinOp", value)?
            }
            UnOp(op) => {
                let value = self.sink.add("Unary", op.op.symbol())?;
                self.sink.add("UnOp", value)?
            }
            IntLit(n) => self.sink.add("IntLit", n.as_str())?,
            FloatLit(n) => self.sink.add("FloatBits", i64::from(n.to_bits()))?,
            BoolLit(b) => self.sink.add("BoolLit", *b)?,
            UnitLit => self.sink.add("UnitLit", RawValues(vec![]))?,
            App { func, args } => {
                let func = self.term(func)?;
                let args = self.terms(args)?;
                self.sink.add("App", (func, args))?
            }
            Let {
                name,
                name_ty,
                rhs,
                body,
            } => {
                let name = self.symbol(*name)?;
                let ty = self.ty(name_ty)?;
                let rhs = self.term(rhs)?;
                let body = self.term(body)?;
                self.sink.add("Let", (name, ty, rhs, body))?
            }
            If {
                cond,
                then_branch,
                else_branch,
            } => {
                let cond = self.term(cond)?;
                let yes = self.term(then_branch)?;
                let no = self.term(else_branch)?;
                self.sink.add("If", (cond, yes, no))?
            }
            Tuple(fields) | VecLit(fields) => {
                let fields = self.terms(fields)?;
                self.sink.add(
                    if matches!(term.kind, Tuple(_)) { "Tuple" } else { "VecLit" },
                    fields,
                )?
            }
            TupleProj { tuple, idx } => {
                let tuple = self.term(tuple)?;
                self.sink.add("TupleProj", (tuple, *idx as i64))?
            }
            Lambda(lam) => {
                let mut params = Vec::with_capacity(lam.params.len());
                for (name, ty) in &lam.params {
                    let name = self.symbol(*name)?;
                    let ty = self.ty(ty)?;
                    params.push(self.sink.add("Bind", (name, ty))?);
                }
                let params = self.vector(params);
                let ret = self.ty(&lam.ret_ty)?;
                let body = self.term(&lam.body)?;
                self.sink.add("Lambda", (params, ret, body))?
            }
            Closure(closure) => {
                let code = self.symbol(closure.code)?;
                let captures = self.terms(&closure.captures)?;
                self.sink.add("Closure", (code, closure.param_count as i64, captures))?
            }
            Coerce { inner, target_ty } => {
                let inner = self.term(inner)?;
                let target = self.ty(target_ty)?;
                self.sink.add("Coerce", (inner, target))?
            }
            Index { array, index } => {
                let array = self.term(array)?;
                let index = self.term(index)?;
                self.sink.add("Index", (array, index))?
            }
            Extern(name) => self.sink.add("Extern", name.as_str())?,
            ArrayExpr(_) | Loop { .. } | Soac(_) => {
                let op = match &term.kind {
                    ArrayExpr(_) => "array",
                    Loop { .. } => "loop",
                    _ => "soac",
                };
                let mut children = Vec::new();
                let mut result = Ok(());
                term.for_each_child(&mut |child| {
                    if result.is_ok() {
                        result = self.term(child).map(|v| children.push(v));
                    }
                });
                result?;
                let children = self.vector(children);
                self.sink.add("Pending", (op, children))?
            }
        };
        let ty = self.ty(&term.ty)?;
        Ok(self.sink.add("Typed", (ty, kind))?)
    }
}

#[cfg(test)]
#[test]
fn native_let_round_trip_preserves_symbols_and_literal_spelling() {
    let mut ids = tlc::TermIdSource::new();
    let mut node = |k| TlcTerm::fresh(&mut ids, types::i32(), crate::ast::Span::generated(), k);
    let symbol = SymbolId(17);
    let rhs = node(TermKind::IntLit("002".into()));
    let body = node(TermKind::Var(VarRef::Symbol(symbol)));
    let term = node(TermKind::Let {
        name: symbol,
        name_ty: types::i32(),
        rhs: rhs.into(),
        body: body.into(),
    });
    let mut graph = EGraph::default();
    graph.parse_and_run_program(None, include_str!("schema.egg")).unwrap();
    let mut types = wyn_base::Interner::new();
    graph
        .update(|sink| {
            let mut import = Import {
                sink,
                types: &mut types,
            };
            let expr = import.term(&term).unwrap();
            let key = import.symbol(SymbolId(42)).unwrap();
            import.sink.set("DefinitionBody", key, expr)?;
            Ok(())
        })
        .unwrap();
    let program = Program::<Imported> {
        graph,
        types: types.into_arena(),
        stage: PhantomData,
    };
    let restored = program.tlc_body(SymbolId(42), &mut ids).unwrap();
    let TermKind::Let {
        name,
        name_ty,
        rhs,
        body,
    } = restored.kind
    else {
        panic!("expected let")
    };
    assert_eq!((name, name_ty), (symbol, types::i32()));
    assert!(matches!(rhs.kind, TermKind::IntLit(ref text) if text == "002"));
    assert!(matches!(body.kind, TermKind::Var(VarRef::Symbol(id)) if id == symbol));
}
