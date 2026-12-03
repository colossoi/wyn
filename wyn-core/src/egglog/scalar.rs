//! Temporary SSA benchmark boundary: extract native entry roots, then build a fresh
//! graph containing only the scalar expressions the current destination-passing emitter consumes.
//! The projected graph can run the existing folding rule without equating native TLC with defaults.
use super::graphics::{self, GraphicsStage};
use super::to_tlc::{invalid, Decode};
use super::OptimizeError;
use crate::{types, EntryId, LookupMap, SymbolId};
use egglog_engine::{EGraph, FullState, RawValues, TermId, Value, Write};
use wyn_base::{IdArena, IdSource};

pub(super) fn lower(
    source: EGraph,
    types: &IdArena<u32, types::Type>,
    ids: &mut IdSource<EntryId>,
) -> Result<(EGraph, Vec<GraphicsStage>), OptimizeError> {
    let (rows, _, dag) = source.function_to_dag("ProgramEntry", usize::MAX, false)?;
    drop(source);
    let src = Decode(&dag, types);
    let mut graphics = Vec::new();
    let mut scalar_rows = Vec::new();
    for row in rows {
        let ("ProgramEntry", [entry]) = src.app(row)? else {
            return Err(invalid("entry"));
        };
        let ("EntryDef", [name, body]) = src.app(*entry)? else {
            return Err(invalid("entry definition"));
        };
        match src.app(*body)? {
            (stage @ ("VertexBody" | "FragmentStub"), [interface, expr]) => {
                graphics.push(graphics::lower(
                    &src,
                    src.text(*name)?,
                    stage,
                    *interface,
                    *expr,
                    ids.next_id(),
                )?);
            }
            _ => scalar_rows.push(row),
        }
    }
    let mut graph = EGraph::default();
    graph.parse_and_run_program(Some("benchmark scalar schema".into()), include_str!("scalar.egg"))?;
    graph.update(|sink| -> Result<_, egglog_engine::Error> {
        let mut projection = Projection {
            sink,
            src,
            locals: LookupMap::default(),
        };
        Ok(projection.entries(&scalar_rows))
    })??;
    graph.parse_and_run_program(None, "(run-schedule (saturate constant-folding))")?;
    Ok((graph, graphics))
}

struct Projection<'a, 'db, 'dag> {
    sink: FullState<'a, 'db>,
    src: Decode<'dag>,
    locals: LookupMap<SymbolId, Value>,
}

impl Projection<'_, '_, '_> {
    fn entries(&mut self, roots: &[TermId]) -> Result<(), OptimizeError> {
        for &row in roots {
            let ("ProgramEntry", [entry]) = self.src.app(row)? else {
                return Err(invalid("ProgramEntry"));
            };
            let ("EntryDef", [name, body]) = self.src.app(*entry)? else {
                return Err(invalid("EntryDef"));
            };
            let name = *name;
            let body = match self.src.app(*body)? {
                ("EmptyBody", []) | ("StubBody", [_]) => self.sink.add("EmptyBody", RawValues(vec![]))?,
                ("ReturnBody", [expr]) => {
                    let mut root = *expr;
                    while let ("Lambda", [_, _, body]) = self.kind(root)? {
                        root = *body;
                    }
                    let expr = self.scalar(root)?;
                    self.sink.add("ReturnBody", expr)?
                }
                _ => return Err(invalid("entry body")),
            };
            let entry = self.sink.add("EntryDef", (self.src.text(name)?, body))?;
            self.sink.add("ProgramEntry", entry)?;
        }
        Ok(())
    }

    fn kind(&self, id: TermId) -> Result<(&str, &[TermId]), OptimizeError> {
        let ("Typed", [_, kind]) = self.src.app(id)? else {
            return Err(invalid("typed expression"));
        };
        self.src.app(*kind)
    }

    fn scalar(&mut self, id: TermId) -> Result<Value, OptimizeError> {
        let ("Typed", [ty, expr]) = self.src.app(id)? else {
            return Err(invalid("typed expression"));
        };
        let result = match self.src.app(*expr)? {
            ("IntLit", [n]) if *self.src.ty(*ty)? == types::i32() => {
                let n: i32 = self.src.text(*n)?.parse().map_err(|_| invalid("i32 literal"))?;
                self.sink.add("Int", i64::from(n))?
            }
            ("Var", [sym]) => {
                if let Some(value) = self.locals.get(&self.src.symbol(*sym)?) {
                    return Ok(*value);
                }
                self.sink.add("Int", 0_i64)?
            }
            ("Let", [sym, _, rhs, body]) => {
                let (sym, rhs, body) = (self.src.symbol(*sym)?, *rhs, *body);
                let value = self.scalar(rhs)?;
                let previous = self.locals.insert(sym, value);
                let result = self.scalar(body);
                if let Some(old) = previous {
                    self.locals.insert(sym, old);
                } else {
                    self.locals.remove(&sym);
                }
                return result;
            }
            ("App", [func, args]) if self.is_add(*func)? && *self.src.ty(*ty)? == types::i32() => {
                let [a, b] = self.src.vector(*args)? else {
                    return Err(invalid("two arguments to addition"));
                };
                let (a, b) = (*a, *b);
                let a = self.scalar(a)?;
                let b = self.scalar(b)?;
                self.sink.add("Add", (a, b))?
            }
            ("Coerce", [inner, target]) if matches!(self.src.app(*inner)?, ("Typed", [t, _]) if t == target) =>
            {
                return self.scalar(*inner);
            }
            // Temporary typed zero for operations the scalar SSA emitter cannot lower.
            _ => self.sink.add("Int", 0_i64)?,
        };
        Ok(result)
    }

    fn is_add(&self, id: TermId) -> Result<bool, OptimizeError> {
        let ("BinOp", [op]) = self.kind(id)? else {
            return Ok(false);
        };
        let ("Binary", [name]) = self.src.app(*op)? else {
            return Err(invalid("binary operator"));
        };
        Ok(self.src.text(*name)? == "+")
    }
}
