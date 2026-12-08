//! Read typed values and binders from the minimum-cost term DAG.
use super::region::{plan_schedules, Schedule};
use super::{OptimizeError, FUNDAMENTAL_TYPES};
use crate::ast::Span;
use crate::types::Type;
use crate::{LookupMap, LookupSet, SymbolId};
use egglog_engine::extract::{Extractor, TreeAdditiveCostModel};
use egglog_engine::{ast::Literal, EGraph, Term, TermDag, TermId};
use wyn_module_graph::{ModuleId, TextRange};

pub(super) fn invalid(expected: &str) -> OptimizeError {
    OptimizeError::Output(format!("expected {expected} in extracted egglog term"))
}

#[derive(Default)]
pub(super) struct PhysicalPlan {
    pub(super) reused_partials: LookupMap<i64, i64>,
    pub(super) loop_carry_domains: LookupSet<(TermId, TermId)>,
    pub(super) loop_carry_fields: LookupMap<(TermId, TermId), Vec<(usize, usize)>>,
    pub(super) static_widths: LookupMap<TermId, u32>,
    pub(super) traversals: LookupMap<TermId, TermId>,
    pub(super) strict_operands: LookupMap<TermId, Vec<TermId>>,
    pub(super) schedules: LookupMap<TermId, Schedule>,
}

// The extractor computes costs once. Entries and helper definitions share one term DAG.
pub(super) struct Extracted {
    pub entries: Vec<TermId>,
    pub definitions: LookupMap<TermId, TermId>,
    pub dag: TermDag,
    pub spans: LookupMap<TermId, Span>,
    pub physical: PhysicalPlan,
}

pub(super) fn extract_program(graph: &mut EGraph) -> Result<Extracted, OptimizeError> {
    let (Some(entry_sort), Some(symbol_sort), Some(region_sort)) = (
        graph.get_sort_by_name("Entry"),
        graph.get_sort_by_name("SymbolId"),
        graph.get_sort_by_name("Region"),
    ) else {
        return Err(invalid("program sorts"));
    };
    let Some(plan_sort) = graph.get_sort_by_name("LaneIteration") else {
        return Err(invalid("iteration plan sort"));
    };
    let Some(operation_sort) = graph.get_sort_by_name("Operation") else {
        return Err(invalid("operation sort"));
    };
    let extractor = Extractor::compute_costs_from_rootsorts(
        Some(vec![
            entry_sort.clone(),
            region_sort.clone(),
            symbol_sort.clone(),
            plan_sort.clone(),
        ]),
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
    let entries: Vec<_> =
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
    let mut plans = Vec::new();
    graph.function_entries("SelectedIteration", |row| plans.push((row.inputs[0], row.output)))?;
    let mut widths = LookupMap::default();
    graph.function_entries("StaticIterationWidth", |row| {
        widths.insert(row.inputs[0], graph.value_to_base::<i64>(row.output));
    })?;
    let mut static_widths = LookupMap::default();
    let mut traversals = LookupMap::default();
    for (operation, iteration) in plans {
        let op = extract(operation, operation_sort.clone())?;
        if let Some(&n) = widths.get(&operation) {
            static_widths.insert(op, u32::try_from(n).map_err(|_| invalid("iteration width"))?);
        }
        traversals.insert(op, extract(iteration, plan_sort.clone())?);
    }
    let Some(expr_sort) = graph.get_sort_by_name("Expr") else {
        return Err(invalid("expression sort"));
    };
    let mut operands = Vec::new();
    graph.constructor_enodes("StrictLaneOperand", |row| {
        operands.push((row.children[0], row.children[1]))
    })?;
    let mut strict_operands = LookupMap::<TermId, Vec<TermId>>::default();
    for (op, term) in operands {
        let op = extract(op, operation_sort.clone())?;
        strict_operands.entry(op).or_default().push(extract(term, expr_sort.clone())?);
    }
    let mut domains = Vec::new();
    graph.constructor_enodes("LoopCarryDomain", |row| {
        domains.push((row.children[0], row.children[1]))
    })?;
    let mut loop_carry_domains = LookupSet::default();
    let binder_sort = graph.get_sort_by_name("Binder").ok_or_else(|| invalid("binder sort"))?;
    for (body, binder) in domains {
        loop_carry_domains.insert((
            extract(body, region_sort.clone())?,
            extract(binder, binder_sort.clone())?,
        ));
    }
    let mut fields = Vec::new();
    graph.constructor_enodes("LoopCarryField", |row| {
        fields.push((
            row.children[0],
            row.children[1],
            graph.value_to_base::<i64>(row.children[2]),
            graph.value_to_base::<i64>(row.children[3]),
        ))
    })?;
    let mut loop_carry_fields = LookupMap::<_, Vec<_>>::default();
    for (body, binder, field, from) in fields {
        let key = (
            extract(body, region_sort.clone())?,
            extract(binder, binder_sort.clone())?,
        );
        let field = usize::try_from(field).map_err(|_| invalid("loop carry field"))?;
        let from = usize::try_from(from).map_err(|_| invalid("loop carry source field"))?;
        loop_carry_fields.entry(key).or_default().push((field, from));
    }
    let mut ranges = LookupMap::default();
    graph.constructor_enodes("SourceRange", |row| {
        let [module, start, end] = row.children else {
            return;
        };
        let index = |value| u32::try_from(graph.value_to_base::<i64>(value)).ok();
        if let (Some(module), Some(start), Some(end)) = (index(*module), index(*start), index(*end)) {
            if let Ok(range) = TextRange::new(start, end) {
                ranges.insert(row.eclass, Span::new(ModuleId::from(module), range));
            }
        }
    })?;
    let mut spans = LookupMap::default();
    for (table, sort_name) in [("ExpressionSpan", "Expr"), ("EventSpan", "EventId")] {
        let Some(sort) = graph.get_sort_by_name(sort_name) else {
            return Err(invalid("source span key sort"));
        };
        let mut rows = Vec::new();
        graph.function_entries(table, |row| rows.push((row.inputs[0], row.output)))?;
        for (key, location) in rows {
            let Some((_, key)) = extractor.extract_best_with_sort(graph, &mut dag, key, sort.clone())
            else {
                continue;
            };
            if let Some(&span) = ranges.get(&location) {
                spans.entry(key).or_insert(span);
            }
        }
    }
    let mut reused_partials = LookupMap::default();
    graph.function_entries("ReusedPartial", |row| {
        reused_partials.insert(
            graph.value_to_base::<i64>(row.inputs[0]),
            graph.value_to_base::<i64>(row.output),
        );
    })?;
    let physical = PhysicalPlan {
        loop_carry_domains,
        loop_carry_fields,
        reused_partials,
        static_widths,
        traversals,
        strict_operands,
        schedules: plan_schedules(graph, &dag, entries.iter().chain(definitions.values()).copied())?,
    };
    Ok(Extracted {
        entries,
        definitions,
        dag,
        spans,
        physical,
    })
}

pub(super) struct Decode<'a> {
    pub dag: &'a TermDag,
    pub spans: &'a LookupMap<TermId, Span>,
    pub types: &'a wyn_base::IdArena<u32, Type>,
    pub graph: &'a EGraph,
    pub definitions: &'a LookupMap<TermId, TermId>,
    pub physical: &'a PhysicalPlan,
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
        app(self.dag, id)
    }
    pub(super) fn vector(&self, id: TermId) -> Result<&[TermId], OptimizeError> {
        vector(self.dag, id)
    }

    pub(super) fn text(&self, id: TermId) -> Result<&str, OptimizeError> {
        match self.dag.get(id) {
            Term::Lit(Literal::String(s)) => Ok(s),
            _ => Err(invalid("string")),
        }
    }
    pub(super) fn number(&self, id: TermId) -> Result<i64, OptimizeError> {
        number(self.dag, id)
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

pub(super) fn app(dag: &TermDag, id: TermId) -> Result<(&str, &[TermId]), OptimizeError> {
    match dag.get(id) {
        Term::App(head, args) => Ok((head, args)),
        _ => Err(invalid("constructor")),
    }
}

pub(super) fn vector(dag: &TermDag, id: TermId) -> Result<&[TermId], OptimizeError> {
    match app(dag, id)? {
        ("vec-of", fields) | ("vec-empty", fields @ []) => Ok(fields),
        _ => Err(invalid("vector")),
    }
}

pub(super) fn number(dag: &TermDag, id: TermId) -> Result<i64, OptimizeError> {
    match dag.get(id) {
        Term::Lit(Literal::Int(n)) => Ok(*n),
        _ => Err(invalid("integer")),
    }
}

pub(super) fn event_number(dag: &TermDag, id: TermId) -> Result<i64, OptimizeError> {
    let ("Ev", [n]) = app(dag, id)? else {
        return Err(invalid("event identity"));
    };
    number(dag, *n)
}
