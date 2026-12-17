//! Extract the selected schedule, storage, and expressions into GPUMem.
use super::region::plan_schedules;
use super::{OptimizeError, FUNDAMENTAL_TYPES};
use crate::ast::Span;
use crate::types::Type;
use crate::{BindingRef, LookupMap, LookupSet};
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
pub(super) struct Extraction {
    pub atomic_writes: LookupMap<i64, crate::op::primitive::AtomicOp>,
    pub schedules: LookupMap<TermId, Body>,
    pub host_entries: LookupSet<String>,
    pub compute_outputs: LookupMap<String, TermId>,
    pub returned_fields: LookupMap<TermId, BTreeMap<usize, TermId>>,
    pub host_loops: LookupMap<(TermId, i64), HostLoop>,
    pub allocation_shapes: LookupMap<TermId, TermId>,
    pub direct_rows: LookupMap<(TermId, i64, usize), usize>,
    pub allocation_tails: LookupMap<(i64, usize, usize), TermId>,
    pub intermediate: LookupMap<(TermId, i64, usize), IntermediateStorage>,
    pub writers: LookupSet<(TermId, i64)>,
    pub columns: LookupMap<(TermId, usize), Vec<usize>>,
}
impl Extraction {
    fn host_mut(&mut self, r: TermId) -> Result<&mut HostCode, OptimizeError> {
        self.schedules.get_mut(&r).map(|s| &mut s.host).ok_or_else(|| invalid("host region"))
    }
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
pub(super) struct HostLoop {
    pub condition: TermId,
    pub fields: Vec<Merge>,
}
pub(super) struct Merge {
    pub parameter: TermId,
    pub seed: TermId,
    pub back: TermId,
    pub output: TermId,
}
pub(super) struct Body {
    pub host: HostCode,
    pub statements: Vec<Statement>,
    pub packed_result: TermId,
    pub returned_writer: Option<TermId>,
    pub captures: std::collections::BTreeSet<(TermId, usize)>,
}
pub(super) struct Statement {
    pub site: i64,
    pub id: TermId,
    pub op: TermId,
    pub args: Vec<TermId>,
    pub slots: Vec<TermId>,
}
#[derive(Default)]
pub(super) struct HostCode {
    pub checks: Vec<TermId>,
    pub code: Vec<HostStatement>,
    pub reads: LookupSet<TermId>,
    pub captures: LookupMap<i64, LookupSet<TermId>>,
}
impl HostCode {
    fn entry_kernel_mut(&mut self) -> Option<&mut Kernel> {
        self.code.iter_mut().find_map(|s| match &mut s.op {
            Instruction::Dispatch(k) if k.outputs.is_none() => Some(k),
            _ => None,
        })
    }
    fn fixed_grid(&self) -> bool {
        self.code.iter().any(|s| matches!(&s.op, Instruction::Dispatch(Kernel { grid: Some(_), .. })))
    }
}
pub(super) struct HostStatement {
    pub statements: Vec<usize>,
    pub op: Instruction,
}
pub(super) enum Instruction {
    Scalar(TermId),
    Control,
    Dispatch(Kernel),
}
pub(super) struct Kernel {
    pub execution: StageExecution,
    pub tile: Option<TileSchedule>,
    pub grid: Option<[u32; 4]>,
    pub outputs: Option<Vec<TermId>>,
}
#[derive(Clone, Copy)]
pub(super) enum StageExecution {
    SingleInvocation,
    OrderedTiles {
        width: TermId,
        lanes: u32,
        groups: u32,
    },
    Segmented {
        width: TermId,
        lanes: u32,
    },
    GridStride {
        width: TermId,
        lanes: u32,
    },
}
pub(super) struct TileSchedule {
    pub partial_per_group: bool,
    pub passes: Vec<(TilePass, TileGrid)>,
    pub private_initializer: Option<i64>,
}
#[derive(Clone, Copy)]
pub(super) enum TileGrid {
    OneGroup,
    GroupGrid,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TilePass {
    Whole,
    Chunks,
    Fold,
    Prefix,
    SeededPrefixes,
}
#[derive(Clone, Copy)]
pub(super) enum IntermediateStorage {
    Borrow,
    Output(usize),
    Scratch,
    Input(BindingRef),
    Workgroup {
        id: u32,
        elements: u32,
    },
}
pub(super) struct Extracted {
    pub entries: Vec<TermId>,
    pub functions: Vec<(TermId, Option<String>)>,
    pub definitions: LookupMap<TermId, TermId>,
    pub dag: TermDag,
    pub spans: LookupMap<TermId, Span>,
    pub physical: Extraction,
}

fn decode_tiles(graph: &EGraph, p: Value) -> Result<TileSchedule, OptimizeError> {
    let tile_sort = graph.get_sort_by_name("TileSchedule").ok_or_else(|| invalid("tile schedule"))?;
    let (terms, root, _) = graph.extract_value(&tile_sort, p)?;
    let ("TilePipeline", [storage, dispatches]) = app(&terms, root)? else {
        return Err(invalid("tile pipeline"));
    };
    let partial_per_group = match app(&terms, *storage)? {
        ("NoPartials", []) => false,
        ("OnePartialPerGroup", []) => true,
        _ => return Err(invalid("partial storage")),
    };
    let mut passes = Vec::new();
    for &dispatch in vector(&terms, *dispatches)? {
        let (grid, [kernel]) = app(&terms, dispatch)? else {
            return Err(invalid("tile dispatch"));
        };
        let grid = match grid {
            "OneGroup" => TileGrid::OneGroup,
            "GroupGrid" => TileGrid::GroupGrid,
            _ => return Err(invalid("tile grid")),
        };
        let pass = match app(&terms, *kernel)? {
            ("WholeTile", []) => TilePass::Whole,
            ("ChunkTotals", []) => TilePass::Chunks,
            ("FoldTotals", []) => TilePass::Fold,
            ("PrefixTotals", []) => TilePass::Prefix,
            ("ScanWithGroupPrefix", []) => TilePass::SeededPrefixes,
            _ => return Err(invalid("tile kernel")),
        };
        passes.push((pass, grid));
    }
    Ok(TileSchedule {
        partial_per_group,
        passes,
        private_initializer: None,
    })
}

pub(super) fn select_schedule(
    graph: &mut EGraph,
    resident_groups: u32,
) -> Result<Extracted, OptimizeError> {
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
    let mut functions = Vec::new();
    for [s] in facts(graph, "LinkedDefinition")? {
        functions.push((extract(s, symbol_sort.clone())?, None));
    }
    for ([s], name) in mappings(graph, "OutlinedDefinition")? {
        let name = graph.value_to_base::<egglog_engine::sort::S>(name).to_string();
        functions.push((extract(s, symbol_sort.clone())?, Some(name)));
    }
    let mut plan = Extraction::default();
    let mut stages = LookupMap::default();
    let mut tiles = LookupMap::default();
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
    plan.schedules = plan_schedules(graph, &dag, entries.iter().chain(definitions.values()).copied())?;
    for &region in plan.schedules.keys() {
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
    for [r] in facts(graph, "WitnessSingleInvocation")? {
        stages.insert(index(r)?, StageExecution::SingleInvocation);
    }
    for [r, w, n, g, p] in facts(graph, "WitnessOrderedTiles")? {
        let lanes = u32::try_from(index(n)?).map_err(|_| invalid("workgroup size"))?;
        stages.insert(
            index(r)?,
            StageExecution::OrderedTiles {
                lanes,
                width: index(w)?,
                groups: index(g)? as u32,
            },
        );
        tiles.insert(index(r)?, decode_tiles(graph, p)?);
    }
    for [region, seed] in facts(graph, "WitnessPrivateInitializer")? {
        let tile = tiles.get_mut(&index(region)?).ok_or_else(|| invalid("initializer schedule"))?;
        tile.private_initializer = Some(graph.value_to_base::<i64>(seed));
    }
    for [r, w, n] in facts(graph, "WitnessSegmented")? {
        let width = index(w)?;
        let lanes = u32::try_from(index(n)?).map_err(|_| invalid("workgroup size"))?;
        stages.insert(index(r)?, StageExecution::Segmented { width, lanes });
    }
    for [r, x, y, z, n] in facts(graph, "WitnessFixedGrid")? {
        let dim = |v| u32::try_from(index(v)?).map_err(|_| invalid("dispatch extent"));
        grids.insert(index(r)?, [dim(x)?, dim(y)?, dim(z)?, dim(n)?]);
    }
    for [r, w, n] in facts(graph, "WitnessGridStride")? {
        let width = index(w)?;
        let lanes = u32::try_from(index(n)?).map_err(|_| invalid("workgroup size"))?;
        stages.insert(index(r)?, StageExecution::GridStride { width, lanes });
    }
    for [op, site] in facts(graph, "WitnessWriterOp")? {
        plan.writers.insert((index(op)?, graph.value_to_base::<i64>(site)));
    }
    for [r, site] in facts(graph, "WitnessReturnedWriter")? {
        plan.schedules.get_mut(&index(r)?).ok_or_else(|| invalid("writer region"))?.returned_writer =
            Some(index(site)?);
    }
    let mut kernels = LookupMap::default();
    for [r, s, p] in facts(graph, "KernelTiles")? {
        kernels.insert(
            (index(r)?, graph.value_to_base::<i64>(s)),
            decode_tiles(graph, p)?,
        );
    }
    let expr = graph.get_sort_by_name("Expr").ok_or_else(|| invalid("expression"))?;
    let merges = graph.get_sort_by_name("MergeList").ok_or_else(|| invalid("merge list"))?;
    let ty = graph.get_sort_by_name("Type").ok_or_else(|| invalid("merge type"))?;
    let extractor = Extractor::compute_costs_from_rootsorts(
        Some(vec![expr.clone(), merges.clone(), ty.clone()]),
        graph,
        TreeAdditiveCostModel::default(),
    );
    let mut event_types = LookupMap::default();
    for (&r, body) in &plan.schedules {
        for e in &body.statements {
            event_types.insert((r, event_number(&dag, e.id)?), e.slots.clone());
        }
    }
    let mut operand = |v, sort| {
        extractor
            .extract_best_with_sort(graph, &mut dag, v, sort)
            .map(|(_, id)| id)
            .ok_or_else(|| invalid("kernel operand"))
    };
    let num = |v| graph.value_to_base::<i64>(v);
    let mut statements = LookupMap::default();
    let mut outputs: LookupMap<_, std::collections::BTreeMap<_, _>> = LookupMap::default();
    for [r, s, i, v, _] in facts(graph, "KernelPort")? {
        outputs.entry((index(r)?, num(s))).or_default().insert(index(i)?, operand(v, expr.clone())?);
    }
    let mut sites = LookupSet::default();
    for [r, s] in facts(graph, "ScheduledSite")? {
        sites.insert((index(r)?, num(s)));
    }
    let mut bodies = LookupSet::default();
    for [r] in facts(graph, "HostCode")? {
        bodies.insert(index(r)?);
    }
    for [r, s, v] in facts(graph, "HostBinding")? {
        statements.insert(
            (index(r)?, num(s)),
            Instruction::Scalar(operand(v, expr.clone())?),
        );
    }
    let mut prefixes = LookupMap::default();
    for [r, s, v, t] in facts(graph, "ScalarExpression")? {
        let site = (index(r)?, num(s));
        let key = (site.0, event_types.contains_key(&site).then_some(site.1));
        prefixes
            .entry(key)
            .or_insert_with(std::collections::BTreeSet::new)
            .insert((operand(v, expr.clone())?, operand(t, ty.clone())?));
    }
    let mut migrated = LookupSet::default();
    for [r, s, v] in facts(graph, "ScalarKernel")? {
        migrated.insert((index(r)?, num(s), operand(v, expr.clone())?));
    }
    for [r, s, w, n, ordered] in facts(graph, "DeviceOp")? {
        let key = (index(r)?, num(s));
        if !sites.contains(&key) {
            continue;
        }
        let width = operand(w, expr.clone())?;
        let lanes = u32::try_from(num(n)).map_err(|_| invalid("kernel lanes"))?;
        let tile = kernels.remove(&key);
        let execution = if graph.value_to_base::<bool>(ordered) {
            if tile.is_none() {
                return Err(invalid("ordered passes"));
            }
            StageExecution::OrderedTiles {
                width,
                lanes,
                groups: 1,
            }
        } else {
            StageExecution::GridStride { width, lanes }
        };
        let Some(fields) = outputs.remove(&key) else {
            return Err(invalid("kernel outputs"));
        };
        statements.insert(
            key,
            Instruction::Dispatch(Kernel {
                execution,
                tile,
                grid: None,
                outputs: Some(fields.into_values().collect()),
            }),
        );
    }
    let mut loop_fields = LookupMap::default();
    for [site, _, _, param, _, out] in facts(graph, "MergeParameter")? {
        loop_fields.insert(
            (num(site), operand(param, expr.clone())?),
            operand(out, expr.clone())?,
        );
    }
    let mut scalar_fields = LookupMap::default();
    for [r, s, param, _, seed, back] in facts(graph, "ScalarMergeOperand")? {
        scalar_fields.insert(
            (index(r)?, num(s), operand(param, expr.clone())?),
            (operand(seed, expr.clone())?, operand(back, expr.clone())?),
        );
    }
    let mut headers = vec![];
    for [r, s, test, _, fields, _] in facts(graph, "LoopStatement")? {
        let key = (index(r)?, num(s));
        if sites.contains(&key) {
            headers.push((
                key,
                operand(test, expr.clone())?,
                operand(fields, merges.clone())?,
            ));
            statements.insert(key, Instruction::Control);
        }
    }
    for [r, s, _, _, _, _] in facts(graph, "HostBranch")? {
        let key = (index(r)?, num(s));
        if sites.contains(&key) {
            statements.insert(key, Instruction::Control);
        }
    }
    for [r, x] in facts(graph, "ReadOnHost")? {
        plan.host_mut(index(r)?)?.reads.insert(operand(x, expr.clone())?);
    }
    for [r, s, x] in facts(graph, "CaptureScalar")? {
        plan.host_mut(index(r)?)?.captures.entry(num(s)).or_default().insert(operand(x, expr.clone())?);
    }
    for (key, condition, ids) in headers {
        let mut fields = Vec::new();
        for &id in vector(&dag, ids)? {
            let ("Merge", &[parameter, seed, back]) = app(&dag, id)? else {
                return Err(invalid("host merge"));
            };
            let (seed, back) =
                scalar_fields.get(&(key.0, key.1, parameter)).copied().unwrap_or((seed, back));
            let Some(&output) = loop_fields.get(&(key.1, parameter)) else {
                return Err(invalid("merge output"));
            };
            fields.push(Merge {
                parameter,
                seed,
                back,
                output,
            });
        }
        plan.host_loops.insert(key, HostLoop { condition, fields });
    }
    let entry_kernels = facts::<1>(graph, "EntryKernel")?
        .into_iter()
        .map(|[r]| index(r))
        .collect::<Result<LookupSet<_>, _>>()?;
    for (&r, schedule) in &mut plan.schedules {
        if !bodies.contains(&r) && !entry_kernels.contains(&r) {
            continue;
        }
        let mut events = Vec::new();
        let mut emitted = LookupSet::default();
        let scalar_kernel = |v| {
            Instruction::Dispatch(Kernel {
                execution: StageExecution::SingleInvocation,
                tile: None,
                grid: None,
                outputs: Some(vec![v]),
            })
        };
        let mut add_scalars = |site, code: &mut Vec<HostStatement>| -> Result<(), OptimizeError> {
            for (v, _) in prefixes.remove(&(r, site)).into_iter().flatten() {
                if emitted.insert(v) {
                    code.push(HostStatement {
                        statements: vec![],
                        op: scalar_kernel(v),
                    });
                }
            }
            Ok(())
        };
        for (position, event) in schedule.statements.iter_mut().enumerate() {
            let key = (r, event_number(&dag, event.id)?);
            add_scalars(Some(key.1), &mut schedule.host.code)?;
            if let Some(mut stmt) = statements.remove(&key) {
                if let Instruction::Scalar(v) = stmt {
                    if migrated.contains(&(r, key.1, v)) {
                        stmt = scalar_kernel(v);
                    }
                }
                schedule.host.code.push(HostStatement {
                    statements: vec![position],
                    op: stmt,
                });
            } else if entry_kernels.contains(&r) {
                events.push(position);
            } else {
                return Err(invalid("scheduled statement"));
            }
        }
        add_scalars(None, &mut schedule.host.code)?;
        if entry_kernels.contains(&r) {
            let Some(&execution) = stages.get(&r) else {
                return Err(invalid("entry stage"));
            };
            let op = Instruction::Dispatch(Kernel {
                execution,
                tile: tiles.remove(&r),
                grid: grids.remove(&r),
                outputs: None,
            });
            schedule.host.code.push(HostStatement {
                statements: events,
                op,
            });
        }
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
    Ok(Extracted {
        functions,
        entries,
        definitions,
        dag,
        spans,
        physical: plan,
    })
}

pub(super) fn plan_storage(graph: &mut EGraph, selected: &mut Extracted) -> Result<(), OptimizeError> {
    let Extracted {
        entries,
        dag,
        physical: plan,
        ..
    } = selected;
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
        let Some(kernel) = plan.host_mut(index(region)?)?.entry_kernel_mut() else {
            return Err(invalid("indexed entry dispatch"));
        };
        kernel.execution = StageExecution::GridStride { width, lanes };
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
        if let Some(body) = plan.schedules.get_mut(&id) {
            body.host.checks.push(extract(width, expr_sort.clone())?);
        }
    }
    let axes_sort = sort("Exprs")?;
    for ([a], recipe) in mappings(graph, "AllocationShape")? {
        plan.allocation_shapes.insert(
            extract(a, expr_sort.clone())?,
            extract(recipe, sort("ShapeSource")?.clone())?,
        );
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
    for ([op, field], path) in mappings(graph, "ColumnPath")? {
        let path = graph
            .value_to_container::<egglog_engine::sort::VecContainer>(path)
            .ok_or_else(|| invalid("column path"))?
            .data
            .iter()
            .copied()
            .map(index)
            .collect::<Result<Vec<_>, _>>()?;
        plan.columns.insert((extract(op, op_sort.clone())?, index(field)?), path);
    }
    for ([op, site, step], field) in mappings(graph, "DirectRowField")? {
        plan.direct_rows.insert(
            (extract(op, op_sort.clone())?, num(site), index(field)?),
            index(step)?,
        );
    }
    let mut allocated_fields = LookupMap::default();
    for [s, op, f, rank] in facts(graph, "AllocatesSeries")? {
        allocated_fields
            .entry((num(s), extract(op, op_sort.clone())?))
            .or_insert_with(Vec::new)
            .push((index(f)?, index(rank)?));
    }
    let mut words = Vec::new();
    for [op, s, f, count, n] in facts(graph, "ScratchFootprint")? {
        words.push((
            extract(op, op_sort.clone())? as i64,
            num(s),
            num(f),
            num(count),
            num(n),
        ));
    }

    let mut type_fields = LookupMap::default();
    for [t, i, _] in facts(graph, "TupleComponent")? {
        let t = extract(t, sort("Type")?.clone())?;
        let len = index(i)? + 1;
        type_fields.entry(t).and_modify(|n: &mut usize| *n = (*n).max(len)).or_insert(len);
    }
    graph.update(|mut db| {
        use egglog_engine::Write;
        Ok((|| -> Result<(), OptimizeError> {
            for w in words {
                db.add("WitnessFootprint", w)?;
            }
            for (&r, schedule) in &plan.schedules {
                let mut i = 0i64;
                for event in &schedule.statements {
                    if Some(event.id) == schedule.returned_writer {
                        continue;
                    }
                    let s = event_number(dag, event.id)?;
                    if !plan.writers.contains(&(event.op, s)) {
                        continue;
                    }
                    let count = match event.slots.as_slice() {
                        [ty] => type_fields.get(ty).copied().unwrap_or(1),
                        slots => slots.len(),
                    };
                    for f in 0..count {
                        db.add("WitnessField", (r as i64, i, s, event.op as i64, f as i64))?;
                        i += 1;
                    }
                }
            }
            Ok(())
        })())
    })??;
    graph.parse_and_run_program(None, super::phases::SELECT_STORAGE)?;
    let n = |v| graph.value_to_base::<i64>(v);
    for [r, s] in facts(graph, "WitnessBorrow")? {
        plan.intermediate.insert((n(r) as usize, n(s), 0), IntermediateStorage::Borrow);
    }
    for [r, s, f, output] in facts(graph, "WitnessOutputPlacement")? {
        plan.intermediate.insert(
            (n(r) as usize, n(s), n(f) as usize),
            IntermediateStorage::Output(n(output) as usize),
        );
    }
    for [r, s, f] in facts(graph, "WitnessBuffer")? {
        plan.intermediate.insert((n(r) as usize, n(s), n(f) as usize), IntermediateStorage::Scratch);
    }
    for [r, s, f, set, slot] in facts(graph, "WitnessInputPlacement")? {
        let binding = crate::BindingRef::new(
            u32::try_from(n(set)).map_err(|_| invalid("storage set"))?,
            u32::try_from(n(slot)).map_err(|_| invalid("storage binding"))?,
        );
        plan.intermediate.insert(
            (n(r) as usize, n(s), n(f) as usize),
            IntermediateStorage::Input(binding),
        );
    }
    for [r, s, f, id, w] in facts(graph, "WitnessShared")? {
        plan.intermediate.insert(
            (n(r) as usize, n(s), n(f) as usize),
            IntermediateStorage::Workgroup {
                id: n(id) as u32,
                elements: n(w) as u32,
            },
        );
    }
    for &entry in entries.iter() {
        let ("EntryDef", [name, body]) = app(dag, entry)? else {
            return Err(invalid("entry"));
        };
        if let ("KernelBody", [_, _, _, root]) = app(dag, *body)? {
            let Term::Lit(Literal::String(entry_name)) = dag.get(*name) else {
                return Err(invalid("entry name"));
            };
            let mut region = *root;
            loop {
                let schedule = plan.schedules.get(&region).ok_or_else(|| invalid("kernel region"))?;
                if let ("Lambda", [_, _, inner]) = app(dag, schedule.packed_result)? {
                    region = *inner;
                    continue;
                }
                if !schedule.host.fixed_grid()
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
                        if !plan.allocation_shapes.contains_key(&operand) {
                            return Err(OptimizeError::Output(format!(
                                "{}: no allocation shape for output {i} ({})",
                                dag.to_string(*name),
                                dag.to_string(operand)
                            )));
                        }
                    }
                }
                for event in &schedule.statements {
                    let site = event_number(dag, event.id)?;
                    if let ("ApplyWrites", [_, _, _, initial, _]) = app(dag, event.op)? {
                        if !plan.allocation_shapes.contains_key(initial) {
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
