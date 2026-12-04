//! Read typed values and binders from the minimum-cost term DAG.
use super::{OptimizeError, FUNDAMENTAL_TYPES};
use crate::types::Type;
use crate::{LookupMap, SymbolId};
use egglog_engine::extract::{Extractor, TreeAdditiveCostModel};
use egglog_engine::{ast::Literal, EGraph, Term, TermDag, TermId};

pub(super) fn invalid(expected: &str) -> OptimizeError {
    OptimizeError::Output(format!("expected {expected} in extracted egglog term"))
}

// The extractor computes costs once. Entries and helper definitions share one term DAG.
pub(super) struct Extracted {
    pub entries: Vec<TermId>,
    pub definitions: LookupMap<TermId, TermId>,
    pub dag: TermDag,
}

pub(super) fn extract_program(graph: &EGraph) -> Result<Extracted, OptimizeError> {
    let (Some(entry_sort), Some(symbol_sort), Some(region_sort)) = (
        graph.get_sort_by_name("Entry"),
        graph.get_sort_by_name("SymbolId"),
        graph.get_sort_by_name("Region"),
    ) else {
        return Err(invalid("program sorts"));
    };
    let extractor = Extractor::compute_costs_from_rootsorts(
        Some(vec![entry_sort.clone(), region_sort.clone(), symbol_sort.clone()]),
        graph,
        TreeAdditiveCostModel::default(),
    );
    let mut dag = TermDag::default();
    let mut extract = |value, sort| {
        let Some((_, id)) = extractor.extract_best_with_sort(graph, &mut dag, value, sort) else {
            return Err(invalid("extractable program root"));
        };
        Ok(id)
    };
    let mut entry_roots = Vec::with_capacity(graph.get_size("ProgramEntry"));
    graph.constructor_enodes("ProgramEntry", |row| entry_roots.push(row.children[0]))?;
    let mut order = LookupMap::default();
    graph.function_entries("EntryOrder", |row| {
        order.insert(row.inputs[0], graph.value_to_base::<i64>(row.output));
    })?;
    entry_roots.sort_by_key(|e| order.get(e).copied());
    let entries =
        entry_roots.into_iter().map(|root| extract(root, entry_sort.clone())).collect::<Result<_, _>>()?;
    let mut roots = Vec::with_capacity(graph.get_size("DefinitionBody"));
    graph.function_entries("DefinitionBody", |row| roots.push((row.inputs[0], row.output)))?;
    let mut definitions = LookupMap::default();
    for (symbol, body) in roots {
        definitions.insert(
            extract(symbol, symbol_sort.clone())?,
            extract(body, region_sort.clone())?,
        );
    }
    Ok(Extracted {
        entries,
        definitions,
        dag,
    })
}

pub(super) struct Decode<'a> {
    pub dag: &'a TermDag,
    pub types: &'a wyn_base::IdArena<u32, Type>,
    pub graph: &'a EGraph,
    pub definitions: &'a LookupMap<TermId, TermId>,
}

impl Decode<'_> {
    pub(super) fn function_body(
        &self,
        mut region: TermId,
    ) -> Result<(Vec<(SymbolId, Type)>, TermId), OptimizeError> {
        let mut params = Vec::new();
        loop {
            let (_, _, result) = self.region_parts(region)?;
            let ("Lambda", [_, binders, inner]) = self.app(result)? else {
                return Ok((params, region));
            };
            self.pure_result(region)?;
            for &binder in self.vector(*binders)? {
                params.push(self.binder(binder)?);
            }
            region = *inner;
        }
    }

    pub(super) fn binder(&self, binder: TermId) -> Result<(SymbolId, Type), OptimizeError> {
        let ("Bind", [sym, ty]) = self.app(binder)? else {
            return Err(invalid("parameter binder"));
        };
        Ok((self.symbol(*sym)?, self.ty(*ty)?))
    }

    pub(super) fn ty(&self, id: TermId) -> Result<Type, OptimizeError> {
        match self.app(id)? {
            ("TypeRef", [slot]) => {
                let Some(ty) = self.types.get(self.u32(*slot)?) else {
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
        match self.dag.get(id) {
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
        match self.dag.get(id) {
            Term::Lit(Literal::String(s)) => Ok(s),
            _ => Err(invalid("string")),
        }
    }
    pub(super) fn number(&self, id: TermId) -> Result<i64, OptimizeError> {
        match self.dag.get(id) {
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
