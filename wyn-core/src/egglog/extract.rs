//! Decode selected Egglog facts for the GPU importer.
use super::region::plan_schedules;
use super::{OptimizeError, FUNDAMENTAL_TYPES};
use crate::ast::Span;
use crate::types::Type;
use crate::{LookupMap, LookupSet};
use egglog_engine::extract::{Extractor, TreeAdditiveCostModel};
use egglog_engine::{ast::Literal, EGraph, Read, Term, TermDag, TermId, Value};
use std::collections::BTreeMap;
use wyn_module_graph::{ModuleId, TextRange};

pub(super) fn invalid(expected: &str) -> OptimizeError {
    OptimizeError::Output(format!("expected {expected} in extracted egglog term"))
}

pub(super) fn facts<const N: usize>(graph: &EGraph, name: &str) -> Result<Vec<[Value; N]>, OptimizeError> {
    let mut rows = Vec::new();
    graph.constructor_enodes(name, |r| {
        rows.push(r.children.try_into().map_err(|_| invalid(name)))
    })?;
    rows.into_iter().collect()
}
fn mappings<const N: usize>(graph: &EGraph, name: &str) -> Result<Vec<([Value; N], Value)>, OptimizeError> {
    let mut rows = Vec::new();
    graph.function_entries(name, |r| {
        rows.push(r.inputs.try_into().map(|key| (key, r.output)).map_err(|_| invalid(name)))
    })?;
    rows.into_iter().collect()
}

#[derive(Default)]
pub(super) struct SelectedFacts {
    pub entries: Vec<TermId>,
    pub definitions: LookupMap<TermId, TermId>,
    pub spans: LookupMap<TermId, Span>,
    pub in_place: LookupSet<(TermId, i64)>,
    pub atomic_writes: LookupMap<i64, crate::op::primitive::AtomicOp>,
    pub regions: LookupMap<TermId, Region>,
    pub host_branches: LookupSet<(TermId, i64)>,
    pub host_entries: LookupSet<String>,
    pub compute_outputs: LookupMap<String, TermId>,
    pub returned_fields: LookupMap<TermId, BTreeMap<usize, TermId>>,
    pub host_loops: LookupMap<(TermId, i64), (TermId, TermId)>,
    pub loop_outputs: LookupMap<(i64, TermId), TermId>,
    pub scalar_merges: LookupMap<(TermId, i64, TermId), (TermId, TermId)>,
    pub direct_rows: LookupSet<(TermId, i64, usize)>,
    pub allocation_tails: LookupMap<(i64, usize, usize), TermId>,
    pub launches: LookupMap<(TermId, i64), Kernel>,
    pub scalars: LookupMap<(TermId, i64), TermId>,
    pub prefixes: LookupMap<(TermId, Option<i64>), std::collections::BTreeSet<TermId>>,
}
impl SelectedFacts {
    fn field(&self, value: TermId, i: usize, count: usize) -> Result<TermId, OptimizeError> {
        if count == 1 {
            return Ok(value);
        }
        self.returned_fields
            .get(&value)
            .and_then(|fields| fields.get(&i))
            .copied()
            .ok_or_else(|| invalid("planned result field"))
    }
}
pub(super) struct Region {
    pub checks: Vec<TermId>,
    pub entry: Option<Kernel>,
    pub members: Vec<TermId>,
    pub packed_result: TermId,
    pub returned_writer: Option<TermId>,
}
/// Borrow an Eval constructor only while translating it. No copied operands or slot vectors.
#[derive(Clone, Copy)]
pub(super) struct Event<'a> {
    pub site: i64,
    pub id: TermId,
    pub op: TermId,
    pub args: &'a [TermId],
    pub slots: &'a [TermId],
}
impl<'a> Event<'a> {
    pub fn read(dag: &'a TermDag, member: TermId) -> Result<Self, OptimizeError> {
        let ("Eval", &[id, op, args, types, _]) = app(dag, member)? else {
            return Err(invalid("region member"));
        };
        Ok(Self {
            site: event_number(dag, id)?,
            id,
            op,
            args: vector(dag, args)?,
            slots: vector(dag, types)?,
        })
    }
}
/// A launch fact from Egglog. Dimensions are decoded in lexical scope,
/// when the names for their operands have been bound.
#[derive(Default)]
pub(super) struct Kernel {
    pub width: Option<TermId>,
    pub lanes: u32,
    pub groups: Option<u32>,
    pub tile: Option<TermId>,
    pub grid: Option<[u32; 4]>,
    pub outputs: Vec<TermId>,
}

pub(super) fn select_schedule(
    graph: &mut EGraph,
    resident_groups: u32,
) -> Result<(TermDag, SelectedFacts), OptimizeError> {
    let sort = |name: &str| graph.get_sort_by_name(name).ok_or_else(|| invalid(name));
    let entry_sort = sort("Entry")?;
    let region_sort = sort("Region")?;
    let symbol_sort = sort("SymbolId")?;
    let op_sort = sort("Operation")?;
    let expr_sort = sort("Expr")?;
    let extractor = Extractor::compute_costs_from_rootsorts(
        Some(vec![entry_sort.clone(), region_sort.clone()]),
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
    let num = |v| graph.value_to_base::<i64>(v);
    let mut roots = facts::<1>(graph, "ProgramEntry")?;
    let order: LookupMap<_, _> =
        mappings(graph, "EntryOrder")?.into_iter().map(|([e], v)| (e, num(v))).collect();
    roots.sort_by_key(|[e]| order.get(e).copied());
    let exports: LookupMap<_, _> = mappings(graph, "PlannedEntry")?.into_iter().collect();
    let entries: Vec<_> = roots
        .into_iter()
        .map(|root| extract(exports.get(&root).copied().unwrap_or(root[0]), entry_sort.clone()))
        .collect::<Result<_, _>>()?;
    let mut definitions = LookupMap::default();
    for ([s], r) in mappings(graph, "DefinitionBody")? {
        definitions.insert(extract(s, symbol_sort.clone())?, extract(r, region_sort.clone())?);
    }
    for symbol in facts::<1>(graph, "LinkedDefinition")?
        .into_iter()
        .map(|[s]| s)
        .chain(mappings::<1>(graph, "OutlinedDefinition")?.into_iter().map(|([s], _)| s))
    {
        if !definitions.contains_key(&extract(symbol, symbol_sort.clone())?) {
            return Err(invalid("linked function definition"));
        }
    }
    let mut plan = SelectedFacts::default();
    let mut stages = LookupMap::default();
    let mut grids = LookupMap::default();
    let mut term_ids = Vec::new();
    for (relation, table, sort) in [
        ("LaunchOperation", "OperationId", op_sort),
        ("LaunchWidth", "WidthId", expr_sort),
        ("LoopEvent", "LoopEventId", sort("Event")?),
        ("LoopRegion", "LoopRegionId", region_sort),
        ("LoopBodyResult", "LoopReturnId", expr_sort),
    ] {
        for [term] in facts(graph, relation)? {
            term_ids.push((table, term, extract(term, sort.clone())? as i64));
        }
    }
    let event_id = sort("EventId")?;
    let mut scopes = LookupMap::default();
    for ([region], site) in mappings(graph, "RowSite")? {
        scopes.insert(
            extract(region, region_sort.clone())?,
            extract(site, event_id.clone())?,
        );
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
    plan.regions = plan_schedules(graph, &dag, entries.iter().chain(definitions.values()).copied())?;
    for &region in plan.regions.keys() {
        super::region::validate_scope(&dag, region, scopes.get(&region).copied())?;
    }
    graph.update(|mut db| {
        use egglog_engine::Write;
        db.add("ResidentGroups", i64::from(resident_groups))?;
        for (table, term, id) in term_ids {
            db.set(table, term, id)?;
        }
        Ok(())
    })?;
    super::migration::register(graph)?;
    graph.parse_and_run_program(None, super::phases::SELECT_LAUNCH)?;
    let index = |v| usize::try_from(graph.value_to_base::<i64>(v)).map_err(|_| invalid("witness index"));
    let tile_sort = graph.get_sort_by_name("TileSchedule").ok_or_else(|| invalid("tile schedule"))?.clone();
    let extractor = Extractor::compute_costs_from_rootsorts(
        Some(vec![tile_sort.clone()]),
        graph,
        TreeAdditiveCostModel::default(),
    );
    let mut tile = |p| {
        extractor
            .extract_best_with_sort(graph, &mut dag, p, tile_sort.clone())
            .map(|(_, id)| id)
            .ok_or_else(|| invalid("tile pipeline"))
    };
    for [r] in facts(graph, "WitnessSingleInvocation")? {
        stages.insert(index(r)?, Kernel::default());
    }
    for [r, w, n, g, p] in facts(graph, "WitnessOrderedTiles")? {
        stages.insert(
            index(r)?,
            Kernel {
                width: Some(index(w)?),
                lanes: u32::try_from(index(n)?).map_err(|_| invalid("lanes"))?,
                groups: Some(index(g)? as u32),
                tile: Some(tile(p)?),
                ..Default::default()
            },
        );
    }
    for name in ["WitnessSegmented", "WitnessGridStride"] {
        for [r, w, n] in facts(graph, name)? {
            stages.insert(
                index(r)?,
                Kernel {
                    width: Some(index(w)?),
                    lanes: u32::try_from(index(n)?).map_err(|_| invalid("lanes"))?,
                    ..Default::default()
                },
            );
        }
    }
    for [r, x, y, z, n] in facts(graph, "WitnessFixedGrid")? {
        let dim = |v| u32::try_from(index(v)?).map_err(|_| invalid("dispatch extent"));
        grids.insert(index(r)?, [dim(x)?, dim(y)?, dim(z)?, dim(n)?]);
    }
    for [r, site] in facts(graph, "WitnessReturnedWriter")? {
        plan.regions.get_mut(&index(r)?).ok_or_else(|| invalid("writer region"))?.returned_writer =
            Some(index(site)?);
    }
    let mut kernels = LookupMap::default();
    for [r, s, p] in facts(graph, "KernelTiles")? {
        kernels.insert((index(r)?, graph.value_to_base::<i64>(s)), tile(p)?);
    }
    let expr = graph.get_sort_by_name("Expr").ok_or_else(|| invalid("expression"))?;
    let merges = graph.get_sort_by_name("MergeList").ok_or_else(|| invalid("merge list"))?;
    let ty = graph.get_sort_by_name("Type").ok_or_else(|| invalid("merge type"))?;
    let extractor = Extractor::compute_costs_from_rootsorts(
        Some(vec![expr.clone(), merges.clone(), ty.clone()]),
        graph,
        TreeAdditiveCostModel::default(),
    );
    let mut event_sites = LookupSet::default();
    for (&r, region) in &plan.regions {
        for &member in &region.members {
            event_sites.insert((r, Event::read(&dag, member)?.site));
        }
    }
    let mut operand = |v, sort| {
        extractor
            .extract_best_with_sort(graph, &mut dag, v, sort)
            .map(|(_, id)| id)
            .ok_or_else(|| invalid("kernel operand"))
    };
    let num = |v| graph.value_to_base::<i64>(v);
    let mut outputs: LookupMap<_, std::collections::BTreeMap<_, _>> = LookupMap::default();
    for [r, s, i, v, _] in facts(graph, "KernelPort")? {
        outputs.entry((index(r)?, num(s))).or_default().insert(index(i)?, operand(v, expr.clone())?);
    }
    let mut sites = LookupSet::default();
    for [r, s] in facts(graph, "ScheduledSite")? {
        sites.insert((index(r)?, num(s)));
    }
    let mut migrated = LookupSet::default();
    for [r, s, v] in facts(graph, "ScalarKernel")? {
        migrated.insert((index(r)?, num(s), operand(v, expr.clone())?));
    }
    for [r, s, v] in facts(graph, "HostBinding")? {
        let key = (index(r)?, num(s));
        let id = operand(v, expr.clone())?;
        if migrated.contains(&(key.0, key.1, id)) {
            plan.launches.insert(
                key,
                Kernel {
                    outputs: vec![id],
                    ..Default::default()
                },
            );
        } else {
            plan.scalars.insert(key, id);
        }
    }
    for [r, s, v, _] in facts(graph, "ScalarExpression")? {
        let site = (index(r)?, num(s));
        let key = (site.0, event_sites.contains(&site).then_some(site.1));
        plan.prefixes.entry(key).or_default().insert(operand(v, expr.clone())?);
    }
    for [r, s, w, n, ordered] in facts(graph, "DeviceOp")? {
        let key = (index(r)?, num(s));
        if !sites.contains(&key) {
            continue;
        }
        let width = operand(w, expr.clone())?;
        let lanes = u32::try_from(num(n)).map_err(|_| invalid("kernel lanes"))?;
        let tile = kernels.remove(&key);
        let ordered = graph.value_to_base::<bool>(ordered);
        if ordered && tile.is_none() {
            return Err(invalid("ordered passes"));
        }
        let fields = outputs.remove(&key).ok_or_else(|| invalid("kernel outputs"))?;
        plan.launches.insert(
            key,
            Kernel {
                width: Some(width),
                lanes,
                groups: ordered.then_some(1),
                tile,
                grid: None,
                outputs: fields.into_values().collect(),
            },
        );
    }
    for [site, _, _, param, _, out] in facts(graph, "MergeParameter")? {
        plan.loop_outputs.insert(
            (num(site), operand(param, expr.clone())?),
            operand(out, expr.clone())?,
        );
    }
    for [r, s, param, _, seed, back] in facts(graph, "ScalarMergeOperand")? {
        plan.scalar_merges.insert(
            (index(r)?, num(s), operand(param, expr.clone())?),
            (operand(seed, expr.clone())?, operand(back, expr.clone())?),
        );
    }
    for [r, s, test, _, fields, _] in facts(graph, "LoopStatement")? {
        let key = (index(r)?, num(s));
        if sites.contains(&key) {
            plan.host_loops.insert(
                key,
                (operand(test, expr.clone())?, operand(fields, merges.clone())?),
            );
        }
    }
    for [r, s, _, _, _, _] in facts(graph, "HostBranch")? {
        let key = (index(r)?, num(s));
        if sites.contains(&key) {
            plan.host_branches.insert(key);
        }
    }
    for [r] in facts(graph, "EntryKernel")? {
        let r = index(r)?;
        // Empty entries have a stage but no region. Validate their stage below.
        if matches!(app(&dag, r)?, ("EmptyBody", [])) {
            continue;
        }
        let mut launch = stages.remove(&r).ok_or_else(|| invalid("entry stage"))?;
        launch.grid = grids.remove(&r);
        plan.regions.get_mut(&r).ok_or_else(|| invalid("entry region"))?.entry = Some(launch);
    }
    for &entry in &entries {
        if let ("EntryDef", [_, body]) = app(&dag, entry)? {
            if matches!(app(&dag, *body)?, ("EmptyBody", [])) {
                let Some(_) = stages.get(body) else {
                    return Err(invalid("empty stage"));
                };
            }
        }
    }
    plan.entries = entries;
    plan.definitions = definitions;
    plan.spans = spans;
    Ok((dag, plan))
}

pub(super) fn read_interfaces(
    graph: &EGraph,
    dag: &mut TermDag,
    plan: &mut SelectedFacts,
) -> Result<(), OptimizeError> {
    let sort = |name: &str| graph.get_sort_by_name(name).ok_or_else(|| invalid(name));
    let region_sort = sort("Region")?;
    let symbol_sort = sort("SymbolId")?;
    let op_sort = sort("Operation")?;

    let expr_sort = sort("Expr")?;
    let extractor = Extractor::compute_costs_from_rootsorts(
        Some(vec![
            sort("StorageResults")?.clone(),
            sort("Parameter")?.clone(),
            op_sort.clone(),
            region_sort.clone(),
            symbol_sort.clone(),
            sort("Dimensions")?.clone(),
            sort("ShapeSource")?.clone(),
        ]),
        graph,
        TreeAdditiveCostModel::default(),
    );
    let mut extract = |value, sort| {
        let Some((_, id)) = extractor.extract_best_with_sort(graph, dag, value, sort) else {
            return Err(invalid("extractable program root"));
        };
        Ok(id)
    };
    let num = |v| graph.value_to_base::<i64>(v);
    let index = |v| usize::try_from(num(v)).map_err(|_| invalid("plan index"));
    for [region, width, lanes] in facts(graph, "IndexedGrid")? {
        let width = extract(width, expr_sort.clone())?;
        let lanes = u32::try_from(num(lanes)).map_err(|_| invalid("workgroup size"))?;
        let kernel = plan
            .regions
            .get_mut(&index(region)?)
            .and_then(|b| b.entry.as_mut())
            .ok_or_else(|| invalid("indexed entry dispatch"))?;
        kernel.width = Some(width);
        kernel.lanes = lanes;
        kernel.groups = None;
    }
    for [r, site, _, _] in facts(graph, "WitnessEntryWriter")? {
        plan.in_place.insert((index(r)?, num(site)));
    }
    for [_, site, operator] in facts(graph, "AtomicLaunch")? {
        use crate::op::primitive::AtomicOp;
        let op = match graph.value_to_base::<egglog_engine::sort::S>(operator).to_string().as_str() {
            "+" => AtomicOp::Add,
            "&" => AtomicOp::And,
            "|" => AtomicOp::Or,
            "^" => AtomicOp::Xor,
            "max" => AtomicOp::SignedMax,
            "*" => AtomicOp::CompareExchange,
            _ => return Err(invalid("atomic reduction")),
        };
        plan.atomic_writes.insert(num(site), op);
    }
    for [name, _] in facts(graph, "ExecuteOnHost")? {
        plan.host_entries.insert(graph.value_to_base::<egglog_engine::sort::S>(name).to_string());
    }
    for ([entry], outs) in mappings(graph, "EntryResultStorage")? {
        plan.compute_outputs.insert(
            graph.value_to_base::<egglog_engine::sort::S>(entry).to_string(),
            extract(outs, sort("StorageResults")?.clone())?,
        );
    }
    for [region, width] in facts(graph, "CheckRange")? {
        let id = extract(region, region_sort.clone())?;
        if let Some(body) = plan.regions.get_mut(&id) {
            body.checks.push(extract(width, expr_sort.clone())?);
        }
    }
    let axes_sort = sort("Exprs")?;
    let mut shaped = LookupSet::default();
    for ([a], _) in mappings(graph, "AllocationShape")? {
        shaped.insert(extract(a, expr_sort.clone())?);
    }
    let mut array_types = LookupSet::default();
    for [t] in facts(graph, "RegularArrayType")? {
        array_types.insert(extract(t, sort("Type")?.clone())?);
    }
    for ([base, field], value) in mappings(graph, "ReturnedField")? {
        plan.returned_fields
            .entry(extract(base, expr_sort.clone())?)
            .or_default()
            .insert(index(field)?, extract(value, expr_sort.clone())?);
    }
    for ([s, f, rank], axes) in mappings(graph, "TailPrefix")? {
        plan.allocation_tails.insert(
            (num(s), index(f)?, index(rank)?),
            extract(axes, axes_sort.clone())?,
        );
    }
    for ([op, site, _], field) in mappings(graph, "DirectRowField")? {
        plan.direct_rows.insert((extract(op, op_sort.clone())?, num(site), index(field)?));
    }
    let mut allocated_fields = LookupMap::default();
    for [s, op, f, rank] in facts(graph, "AllocatesSeries")? {
        allocated_fields
            .entry((num(s), extract(op, op_sort.clone())?))
            .or_insert_with(Vec::new)
            .push((index(f)?, index(rank)?));
    }
    for &entry in &plan.entries {
        let ("EntryDef", [name, body]) = app(dag, entry)? else {
            return Err(invalid("entry"));
        };
        if let ("KernelBody", [_, _, _, root]) = app(dag, *body)? {
            let Term::Lit(Literal::String(entry_name)) = dag.get(*name) else {
                return Err(invalid("entry name"));
            };
            let mut region = *root;
            loop {
                let schedule = plan.regions.get(&region).ok_or_else(|| invalid("kernel region"))?;
                if let ("Lambda", [_, _, inner]) = app(dag, schedule.packed_result)? {
                    region = *inner;
                    continue;
                }
                if schedule.entry.as_ref().and_then(|k| k.grid).is_none()
                    && !graph.read(|db| db.contains("AutomaticGrid", entry_name.as_str()))?
                {
                    return Err(invalid("authored grid plan"));
                }
                if schedule.returned_writer.is_none() {
                    let outputs = vector(
                        dag,
                        *plan
                            .compute_outputs
                            .get(entry_name.as_str())
                            .ok_or_else(|| invalid("entry result storage"))?,
                    )?;
                    for (i, &out) in outputs.iter().enumerate() {
                        let ("StorageOutput", [t, ..]) = app(dag, out)? else {
                            continue;
                        };
                        if !array_types.contains(t) {
                            continue;
                        }
                        let operand = plan.field(schedule.packed_result, i, outputs.len())?;
                        if !shaped.contains(&operand) {
                            return Err(OptimizeError::Output(format!(
                                "{}: no allocation shape for output {i} ({})",
                                dag.to_string(*name),
                                dag.to_string(operand)
                            )));
                        }
                    }
                }
                for &member in &schedule.members {
                    let event = Event::read(dag, member)?;
                    let site = event.site;
                    if let ("ApplyWrites", [_, _, _, initial, _]) = app(dag, event.op)? {
                        if !shaped.contains(initial) {
                            return Err(OptimizeError::Output(format!(
                                "{}: no allocation shape for indexed destination at site {site} ({})",
                                dag.to_string(*name),
                                dag.to_string(*initial)
                            )));
                        }
                    }
                    for &(field, rank) in allocated_fields.get(&(site, event.op)).into_iter().flatten() {
                        if !plan.allocation_tails.contains_key(&(site, field, rank)) {
                            return Err(OptimizeError::Output(format!(
                                "{}: missing allocation axes at site {site}, field {field}",
                                dag.to_string(*name)
                            )));
                        }
                    }
                }
                break;
            }
        }
    }
    Ok(())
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

pub(super) fn text(dag: &TermDag, id: TermId) -> Result<&str, OptimizeError> {
    match dag.get(id) {
        Term::Lit(Literal::String(s)) => Ok(s),
        _ => Err(invalid("text")),
    }
}
pub(super) fn index(dag: &TermDag, id: TermId) -> Result<usize, OptimizeError> {
    usize::try_from(number(dag, id)?).map_err(|_| invalid("nonnegative index"))
}
pub(super) fn ty(
    dag: &TermDag,
    types: &wyn_base::IdArena<u32, Type>,
    id: TermId,
) -> Result<Type, OptimizeError> {
    match app(dag, id)? {
        ("TypeRef", [slot]) => {
            let slot = u32::try_from(number(dag, *slot)?).map_err(|_| invalid("type slot"))?;
            types.get(slot).cloned().ok_or_else(|| invalid("interned type"))
        }
        (head, []) => FUNDAMENTAL_TYPES
            .iter()
            .find(|(_, name)| *name == head)
            .map(|(ty, _)| Type::Constructed(ty.clone(), vec![]))
            .ok_or_else(|| invalid("fundamental type")),
        _ => Err(invalid("type")),
    }
}
