//! Read typed values and binders from the minimum-cost term DAG.
use super::region::{plan_schedules, Schedule};
use super::{OptimizeError, FUNDAMENTAL_TYPES};
use crate::ast::Span;
use crate::types::{self, Type};
use crate::{LookupMap, LookupSet, SymbolId};
use egglog_engine::extract::{Extractor, TreeAdditiveCostModel};
use egglog_engine::{ast::Literal, EGraph, Read, Term, TermDag, TermId, Value};
use wyn_module_graph::{ModuleId, TextRange};

pub(super) fn invalid(expected: &str) -> OptimizeError {
    OptimizeError::Output(format!("expected {expected} in extracted egglog term"))
}

#[derive(Clone, Copy)]
pub(super) enum Publication {
    Each {
        gate: TermId,
        source: TermId,
        compact: bool,
    },
    Final(usize),
}

#[derive(Clone, Copy)]
pub(super) enum WriteRoles {
    Destination,
    Rows,
    Buckets,
}

#[derive(Clone, Copy)]
pub(super) enum TilePass {
    Whole,
    Chunks,
    Fold,
    Prefix,
    SeededPrefixes,
}

#[derive(Clone, Copy)]
pub(super) enum StageExecution {
    SingleInvocation,
    OrderedTiles {
        lanes: u32,
        width: TermId,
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

#[derive(Clone, Copy)]
pub(super) enum TileGrid {
    OneGroup,
    GroupGrid,
}

pub(super) struct TileSchedule {
    pub(super) partial_per_group: bool,
    pub(super) passes: Vec<(TilePass, TileGrid)>,
    pub(super) private_initializer: Option<i64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HandleMode {
    Value,
    Offset,
    Inputs,
    Range,
}

pub(super) struct ArrayJoin {
    pub mode: HandleMode,
    pub incoming: [TermId; 2],
    pub axes: Vec<(usize, Option<TermId>)>,
    pub dense: Option<TermId>,
}

pub(super) struct BranchField {
    pub(super) binding: TermId,
    pub(super) borrow: bool,
}

#[derive(Default)]
pub(super) struct PhysicalPlan {
    pub(super) atomic_writes: LookupMap<i64, crate::ssa::types::AtomicOp>,
    pub(super) view_entries: LookupSet<String>,
    pub(super) compute_outputs: LookupMap<String, TermId>,
    pub(super) host_captures: LookupMap<i64, Vec<(usize, TermId, TermId, TermId)>>,
    pub(super) host_entries: LookupMap<String, LookupSet<TermId>>,
    pub(super) identity_views: LookupMap<i64, TermId>,
    pub(super) write_roles: LookupMap<TermId, WriteRoles>,
    pub(super) publications: LookupMap<TermId, Publication>,
    pub(super) fresh_lengths: LookupMap<TermId, TermId>,
    pub(super) allocations: LookupMap<TermId, TermId>,
    pub(super) accumulator_storage: LookupMap<TermId, TermId>,
    pub(super) side_extents: LookupMap<(TermId, usize), TermId>,
    pub(super) tiles: LookupMap<TermId, TileSchedule>,
    pub(super) row_folds: LookupMap<(TermId, i64), i64>,
    pub(super) grids: LookupMap<TermId, [u32; 4]>,
    pub(super) stages: LookupMap<TermId, StageExecution>,
    pub(super) private_inits: LookupMap<i64, TermId>,
    pub(super) local_execution: LookupSet<(TermId, i64)>,
    pub(super) region_actions: LookupMap<(TermId, TermId, i64, bool), TermId>,
    pub(super) memory_loops: LookupMap<(TermId, i64), TermId>,
    pub(super) value_bindings: LookupMap<TermId, TermId>,
    pub(super) external_bindings: LookupMap<TermId, TermId>,
    scalar_binding: Option<TermId>,
    pub(super) lane_bindings: LookupMap<TermId, TermId>,
    pub(super) row_major: LookupSet<TermId>,
    pub(super) views: LookupMap<i64, TermId>,
    pub(super) block_allocations: LookupMap<TermId, TermId>,
    pub(super) block_copies: LookupMap<(i64, TermId), TermId>,
    pub(super) array_bindings: LookupMap<(TermId, i64, usize), TermId>,
    pub(super) intermediate: LookupMap<(TermId, i64, usize), IntermediateStorage>,
    pub(super) input_axes: LookupMap<(TermId, usize), TermId>,
    pub(super) live_shapes: LookupMap<TermId, TermId>,
    pub(super) published_axes: LookupMap<(TermId, usize), TermId>,
    pub(super) returned_fields: LookupMap<TermId, std::collections::BTreeMap<usize, TermId>>,
    pub(super) column_paths: LookupMap<(TermId, usize), Vec<usize>>,
    pub(super) direct_rows: LookupMap<(TermId, i64, usize), usize>,
    pub(super) branch_writes: LookupMap<(i64, i64), usize>,
    pub(super) branch_destinations: LookupMap<(TermId, i64), LookupMap<usize, BranchField>>,
    pub(super) writers: LookupSet<(TermId, i64)>,
    pub(super) allocation_tails: LookupMap<(i64, usize, usize), TermId>,
    pub(super) reused_partials: LookupMap<i64, i64>,
    pub(super) loop_fields: LookupMap<i64, Vec<(TermId, TermId)>>,
    pub(super) joins: LookupMap<(i64, usize), ArrayJoin>,
    pub(super) shader_spaces: LookupMap<TermId, TermId>,
    pub(super) spaces: LookupMap<TermId, TermId>,
    pub(super) output_width: LookupSet<TermId>,
    pub(super) range_extents: LookupMap<TermId, Vec<TermId>>,
    pub(super) host_counts: LookupMap<TermId, TermId>,
    pub(super) publication_capacities: LookupMap<TermId, TermId>,
    pub(super) strict_operands: LookupMap<TermId, Vec<TermId>>,
    pub(super) schedules: LookupMap<TermId, Schedule>,
}

#[derive(Clone, Copy)]
pub(super) enum IntermediateStorage {
    Borrow,
    Output(usize),
    Scratch,
    Workgroup {
        id: u32,
        elements: u32,
    },
    Input(crate::BindingRef),
}

#[derive(Default)]
pub(super) struct Body {
    pub code: Vec<(Vec<super::region::Event>, Instruction)>,
    pub captures: LookupMap<i64, LookupSet<TermId>>,
    pub reads: LookupSet<TermId>,
    pub merges: LookupMap<(i64, TermId), (TermId, TermId, TermId)>,
    pub blocks: LookupMap<TermId, TermId>,
}
pub(super) enum Instruction {
    Scalar(TermId),
    Kernel {
        execution: StageExecution,
        tile: Option<TileSchedule>,
        results: Vec<TermId>,
        types: TermId,
    },
    Loop {
        result: TermId,
        condition: TermId,
        state: TermId,
        fields: TermId,
    },
    Branch {
        test: TermId,
        yes: TermId,
        no: TermId,
        result: TermId,
    },
    Entry,
}

impl PhysicalPlan {
    fn host_mut(&mut self, r: TermId) -> Result<&mut Body, OptimizeError> {
        self.schedules.get_mut(&r).map(|s| &mut s.host).ok_or_else(|| invalid("host region"))
    }
    pub(super) fn field(&self, value: TermId, i: usize, count: usize) -> Result<TermId, OptimizeError> {
        if count == 1 {
            return Ok(value);
        }
        self.returned_fields
            .get(&value)
            .and_then(|fs| fs.get(&i))
            .copied()
            .ok_or_else(|| invalid("planned result field"))
    }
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

// Storage recipes are decoded into the same term DAG as the selected entries and definitions.
pub(super) struct Extracted {
    pub entries: Vec<TermId>,
    pub functions: Vec<(TermId, Option<String>)>,
    pub definitions: LookupMap<TermId, TermId>,
    pub dag: TermDag,
    pub spans: LookupMap<TermId, Span>,
    pub physical: PhysicalPlan,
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
    let mut plan = PhysicalPlan::default();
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
        plan.stages.insert(index(r)?, StageExecution::SingleInvocation);
    }
    for [r, w, n, g, p] in facts(graph, "WitnessOrderedTiles")? {
        let lanes = u32::try_from(index(n)?).map_err(|_| invalid("workgroup size"))?;
        plan.stages.insert(
            index(r)?,
            StageExecution::OrderedTiles {
                lanes,
                width: index(w)?,
                groups: index(g)? as u32,
            },
        );
        plan.tiles.insert(index(r)?, decode_tiles(graph, p)?);
    }
    for [region, seed] in facts(graph, "WitnessPrivateInitializer")? {
        let tile = plan.tiles.get_mut(&index(region)?).ok_or_else(|| invalid("initializer schedule"))?;
        tile.private_initializer = Some(graph.value_to_base::<i64>(seed));
    }
    for ([r, s], inner) in mappings(graph, "RowFold")? {
        plan.row_folds.insert(
            (index(r)?, graph.value_to_base::<i64>(s)),
            graph.value_to_base::<i64>(inner),
        );
    }
    for [r, w, n] in facts(graph, "WitnessSegmented")? {
        let width = index(w)?;
        let lanes = u32::try_from(index(n)?).map_err(|_| invalid("workgroup size"))?;
        plan.stages.insert(index(r)?, StageExecution::Segmented { width, lanes });
    }
    for [r, x, y, z, n] in facts(graph, "WitnessFixedGrid")? {
        let dim = |v| u32::try_from(index(v)?).map_err(|_| invalid("dispatch extent"));
        plan.grids.insert(index(r)?, [dim(x)?, dim(y)?, dim(z)?, dim(n)?]);
    }
    for [r, w, n] in facts(graph, "WitnessGridStride")? {
        let width = index(w)?;
        let lanes = u32::try_from(index(n)?).map_err(|_| invalid("workgroup size"))?;
        plan.stages.insert(index(r)?, StageExecution::GridStride { width, lanes });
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
        for e in &body.events {
            event_types.insert((r, event_number(&dag, e.id)?), e.types);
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
        let types = *event_types.get(&key).ok_or_else(|| invalid("kernel event"))?;
        statements.insert(
            key,
            Instruction::Kernel {
                types,
                execution,
                tile,
                results: fields.into_values().collect(),
            },
        );
    }
    for [r, s, n, state, fields, result] in facts(graph, "LoopStatement")? {
        if !sites.contains(&(index(r)?, num(s))) {
            continue;
        }
        let key = (index(r)?, num(s));
        statements.insert(
            key,
            Instruction::Loop {
                result: operand(result, expr.clone())?,
                condition: operand(n, expr.clone())?,
                state: operand(state, expr.clone())?,
                fields: operand(fields, merges.clone())?,
            },
        );
    }
    for [r, s, c, x, y, v] in facts(graph, "HostBranch")? {
        if !sites.contains(&(index(r)?, num(s))) {
            continue;
        }
        statements.insert(
            (index(r)?, num(s)),
            Instruction::Branch {
                test: operand(c, expr.clone())?,
                yes: operand(x, expr.clone())?,
                no: operand(y, expr.clone())?,
                result: operand(v, expr.clone())?,
            },
        );
    }
    for [r, s, p, t, x, y] in facts(graph, "ScalarMergeOperand")? {
        if sites.contains(&(index(r)?, num(s))) {
            plan.host_mut(index(r)?)?.merges.insert(
                (num(s), operand(p, expr.clone())?),
                (
                    operand(t, ty.clone())?,
                    operand(x, expr.clone())?,
                    operand(y, expr.clone())?,
                ),
            );
        }
    }
    for [r, x] in facts(graph, "ReadOnHost")? {
        plan.host_mut(index(r)?)?.reads.insert(operand(x, expr.clone())?);
    }
    for [r, s, x] in facts(graph, "CaptureScalar")? {
        plan.host_mut(index(r)?)?.captures.entry(num(s)).or_default().insert(operand(x, expr.clone())?);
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
        let scalar_kernel = |v, types| Instruction::Kernel {
            execution: StageExecution::SingleInvocation,
            tile: None,
            results: vec![v],
            types,
        };
        let mut add_scalars = |site, code: &mut Vec<_>, dag: &mut TermDag| {
            for (v, t) in prefixes.remove(&(r, site)).into_iter().flatten() {
                if emitted.insert(v) {
                    let types = dag.app("vec-of".into(), vec![t]);
                    code.push((vec![], scalar_kernel(v, types)));
                }
            }
        };
        for &event in &schedule.events {
            let key = (r, event_number(&dag, event.id)?);
            add_scalars(Some(key.1), &mut schedule.host.code, &mut dag);
            if let Some(mut stmt) = statements.remove(&key) {
                if let Instruction::Scalar(v) = stmt {
                    if migrated.contains(&(r, key.1, v)) {
                        stmt = scalar_kernel(v, event.types);
                    }
                }
                schedule.host.code.push((vec![event], stmt));
            } else if entry_kernels.contains(&r) {
                events.push(event);
            } else {
                return Err(invalid("scheduled statement"));
            }
        }
        add_scalars(None, &mut schedule.host.code, &mut dag);
        if entry_kernels.contains(&r) {
            schedule.host.code.push((events, Instruction::Entry));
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
    let domain_sort = sort("WriteDomain")?;
    let expr_sort = sort("Expr")?;
    let extractor = Extractor::compute_costs_from_rootsorts(
        Some(vec![
            sort("HostBody")?.clone(),
            sort("StorageResults")?.clone(),
            sort("Parameter")?.clone(),
            op_sort.clone(),
            region_sort.clone(),
            symbol_sort.clone(),
            domain_sort.clone(),
            sort("Dimensions")?.clone(),
            sort("ShapeSource")?.clone(),
            sort("PublishedAxis")?.clone(),
            sort("PrivateStorage")?.clone(),
            sort("RegionAction")?.clone(),
            sort("SideExtent")?.clone(),
            sort("PhysicalLoop")?.clone(),
            sort("ArrayBinding")?.clone(),
            sort("ArrayCopy")?.clone(),
            sort("PrivateInit")?.clone(),
            sort("ArrayJoin")?.clone(),
            sort("Allocation")?.clone(),
            sort("Layout")?.clone(),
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
    for [r, _, x, b] in facts(graph, "PortBlock")? {
        plan.host_mut(index(r)?)?
            .blocks
            .insert(extract(x, expr_sort.clone())?, extract(b, expr_sort.clone())?);
    }
    for [region, width, lanes] in facts(graph, "IndexedGrid")? {
        let width = extract(width, expr_sort.clone())?;
        let lanes = u32::try_from(num(lanes)).map_err(|_| invalid("workgroup size"))?;
        plan.stages.insert(index(region)?, StageExecution::GridStride { width, lanes });
    }
    for [_, site, operator] in facts(graph, "AtomicLaunch")? {
        use crate::ssa::types::AtomicOp;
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
    for ([value], binding) in mappings(graph, "MaterializedBinding")? {
        plan.value_bindings.insert(
            extract(value, expr_sort.clone())?,
            extract(binding, sort("ArrayBinding")?.clone())?,
        );
    }
    for (table, key) in [("InputBinding", "Parameter"), ("OutputBinding", "StorageResult")] {
        for ([slot], binding) in mappings(graph, table)? {
            plan.external_bindings.insert(
                extract(slot, sort(key)?.clone())?,
                extract(binding, sort("ArrayBinding")?.clone())?,
            );
        }
    }
    for ([], binding) in mappings(graph, "ScalarBinding")? {
        plan.scalar_binding = Some(extract(binding, sort("ArrayBinding")?.clone())?);
    }
    for ([block], binding) in mappings(graph, "LaneBinding")? {
        plan.lane_bindings.insert(
            extract(block, expr_sort.clone())?,
            extract(binding, sort("ArrayBinding")?.clone())?,
        );
    }
    for ([site], binding) in mappings(graph, "ViewBinding")? {
        plan.views.insert(num(site), extract(binding, sort("ArrayBinding")?.clone())?);
    }
    for ([_], layout) in mappings(graph, "RowMajor")? {
        plan.row_major.insert(extract(layout, sort("Layout")?.clone())?);
    }
    let mut declarations = Vec::new();
    for [allocation] in facts(graph, "Declared")? {
        declarations.push(extract(allocation, sort("Allocation")?.clone())?);
    }
    for ([site, block], value) in mappings(graph, "CopyTo")? {
        plan.block_copies.insert(
            (num(site), extract(block, expr_sort.clone())?),
            extract(value, sort("ArrayCopy")?.clone())?,
        );
    }
    for ([op, site, field], binding) in mappings(graph, "ArrayBindingFor")? {
        let key = (extract(op, op_sort.clone())?, num(site), index(field)?);
        plan.array_bindings.insert(key, extract(binding, sort("ArrayBinding")?.clone())?);
    }
    for [entry] in facts(graph, "EntryViewsOnly")? {
        plan.view_entries.insert(graph.value_to_base::<egglog_engine::sort::S>(entry).to_string());
    }
    for ([entry], outs) in mappings(graph, "EntryResultStorage")? {
        plan.compute_outputs.insert(
            graph.value_to_base::<egglog_engine::sort::S>(entry).to_string(),
            extract(outs, sort("StorageResults")?.clone())?,
        );
    }
    for [site, step, term, actual, ty] in facts(graph, "HostCapture")? {
        plan.host_captures.entry(num(site)).or_default().push((
            index(step)?,
            extract(term, expr_sort.clone())?,
            extract(actual, expr_sort.clone())?,
            extract(ty, sort("Type")?.clone())?,
        ));
    }
    for ([site], value) in mappings(graph, "IdentityView")? {
        plan.identity_views.insert(num(site), extract(value, expr_sort.clone())?);
    }
    let action_sort = sort("WriteAction")?;
    let mut roles = LookupMap::default();
    for (constructor, role) in [
        ("DestinationOnly", WriteRoles::Destination),
        ("ReservedRows", WriteRoles::Rows),
        ("BucketCounts", WriteRoles::Buckets),
    ] {
        graph.constructor_enodes(constructor, |r| {
            roles.insert(r.eclass, role);
        })?;
    }
    for ([action], role) in mappings(graph, "ActionOutputs")? {
        plan.write_roles.insert(extract(action, action_sort.clone())?, roles[&role]);
    }
    let axes_sort = sort("Exprs")?;
    for ([array], length) in mappings(graph, "FreshArrayLength")? {
        plan.fresh_lengths.insert(
            extract(array, expr_sort.clone())?,
            extract(length, expr_sort.clone())?,
        );
    }
    for ([state], storage) in mappings(graph, "AccumulatorStorage")? {
        plan.accumulator_storage.insert(
            extract(state, sort("StateUpdate")?.clone())?,
            extract(storage, sort("PrivateStorage")?.clone())?,
        );
    }
    for ([a, f], extent) in mappings(graph, "SideOutputExtent")? {
        plan.side_extents.insert(
            (extract(a, action_sort.clone())?, index(f)?),
            extract(extent, sort("SideExtent")?.clone())?,
        );
    }
    for (name, target) in [
        ("AllocationShape", &mut plan.allocations),
        ("LiveShape", &mut plan.live_shapes),
    ] {
        for ([a], recipe) in mappings(graph, name)? {
            target.insert(
                extract(a, expr_sort.clone())?,
                extract(recipe, sort("ShapeSource")?.clone())?,
            );
        }
    }
    for ([a, d], recipe) in mappings(graph, "PublishedAxisSource")? {
        plan.published_axes.insert(
            (extract(a, expr_sort.clone())?, index(d)?),
            extract(recipe, sort("PublishedAxis")?.clone())?,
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
    for ([op], n) in mappings(graph, "PublicationCapacity")? {
        plan.publication_capacities.insert(extract(op, op_sort.clone())?, extract(n, expr_sort.clone())?);
    }
    for ([op], d) in mappings(graph, "ShaderDomain")? {
        plan.shader_spaces.insert(extract(op, op_sort.clone())?, extract(d, domain_sort.clone())?);
    }
    for ([op], d) in mappings(graph, "SelectedDomain")? {
        plan.spaces.insert(extract(op, op_sort.clone())?, extract(d, domain_sort.clone())?);
    }
    for [op] in facts(graph, "UsesOutputWidth")? {
        plan.output_width.insert(extract(op, op_sort.clone())?);
    }
    for [region, width] in facts(graph, "CheckRange")? {
        plan.range_extents
            .entry(extract(region, region_sort.clone())?)
            .or_default()
            .push(extract(width, expr_sort.clone())?);
    }
    for ([x], n) in mappings(graph, "EntryCount")? {
        plan.host_counts.insert(extract(x, expr_sort.clone())?, extract(n, expr_sort.clone())?);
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
        plan.column_paths.insert((extract(op, op_sort.clone())?, index(field)?), path);
    }
    for ([op, s, step], f) in mappings(graph, "DirectRowField")? {
        plan.direct_rows.insert((extract(op, op_sort.clone())?, num(s), index(f)?), index(step)?);
    }
    for ([s, w], field) in mappings(graph, "BranchWrite")? {
        plan.branch_writes.insert((num(s), num(w)), index(field)?);
    }
    for [op, s] in facts(graph, "BranchDestination")? {
        plan.branch_destinations.entry((extract(op, op_sort.clone())?, num(s))).or_default();
    }
    for [op, s, field, binding, borrow] in facts(graph, "BranchStorage")? {
        let key = (extract(op, op_sort.clone())?, num(s));
        let binding = extract(binding, sort("ArrayBinding")?.clone())?;
        let borrow = graph.value_to_base::<bool>(borrow);
        plan.branch_destinations
            .entry(key)
            .or_default()
            .insert(index(field)?, BranchField { binding, borrow });
    }
    let mut allocated_fields = LookupMap::default();
    for [s, op, f, rank] in facts(graph, "AllocatesSeries")? {
        allocated_fields
            .entry((num(s), extract(op, op_sort.clone())?))
            .or_insert_with(Vec::new)
            .push((index(f)?, index(rank)?));
    }
    for [op, term] in facts(graph, "StrictLaneOperand")? {
        plan.strict_operands
            .entry(extract(op, op_sort.clone())?)
            .or_default()
            .push(extract(term, expr_sort.clone())?);
    }
    for ([s, path], layout) in mappings(graph, "LoopFieldLayout")? {
        plan.loop_fields.entry(num(s)).or_default().push((
            extract(path, sort("Dimensions")?.clone())?,
            extract(layout, sort("PrivateStorage")?.clone())?,
        ));
    }
    let mut dense = LookupMap::default();
    for ([s, i], l) in mappings(graph, "CommonLayout")? {
        dense.insert((num(s), index(i)?), extract(l, sort("Layout")?.clone())?);
    }
    let mut joins = Vec::new();
    for ([site, field], join) in mappings(graph, "JoinFor")? {
        joins.push((
            (num(site), index(field)?),
            extract(join, sort("ArrayJoin")?.clone())?,
        ));
    }
    for ([s], init) in mappings(graph, "PrivateInitFor")? {
        plan.private_inits.insert(num(s), extract(init, sort("PrivateInit")?.clone())?);
    }
    for [op, s] in facts(graph, "LocalExecution")? {
        plan.local_execution.insert((extract(op, op_sort.clone())?, num(s)));
    }
    let mut uses = LookupMap::default();
    for (name, destination) in [("IntoDestination", true), ("AsValue", false)] {
        graph.constructor_enodes(name, |row| {
            uses.insert(row.eclass, destination);
        })?;
    }
    for ([region, op, s, usage], action) in mappings(graph, "RegionActionFor")? {
        plan.region_actions.insert(
            (
                extract(region, region_sort.clone())?,
                extract(op, op_sort.clone())?,
                num(s),
                uses[&usage],
            ),
            extract(action, sort("RegionAction")?.clone())?,
        );
    }

    for ([s, d], term) in mappings(graph, "InputAxis")? {
        plan.input_axes.insert(
            (extract(s, symbol_sort.clone())?, index(d)?),
            extract(term, expr_sort.clone())?,
        );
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
    for ([root, site], layout) in mappings(graph, "PhysicalLoopFor")? {
        plan.memory_loops.insert(
            (index(root)?, num(site)),
            extract(layout, sort("PhysicalLoop")?.clone())?,
        );
    }
    // Check the selected result types independently of the layout rules.
    // A missing OutputArray must not silently turn into a dense SSA value.
    let mut array_fields = LookupMap::<TermId, Vec<usize>>::default();
    let mut type_fields = LookupMap::default();
    for [t, i, field] in facts(graph, "TupleComponent")? {
        let t = extract(t, sort("Type")?.clone())?;
        if array_types.contains(&extract(field, sort("Type")?.clone())?) {
            array_fields.entry(t).or_default().push(index(i)?);
        }
        let len = index(i)? + 1;
        type_fields.entry(t).and_modify(|n: &mut usize| *n = (*n).max(len)).or_insert(len);
    }
    for (key, id) in joins {
        let ("JoinArray", [mode, a, b, words]) = app(dag, id)? else {
            return Err(invalid("array join"));
        };
        let mode = match app(dag, *mode)?.0 {
            "ValueHandle" => HandleMode::Value,
            "OffsetHandle" => HandleMode::Offset,
            "InputChoice" => HandleMode::Inputs,
            "RangeHandle" => HandleMode::Range,
            _ => return Err(invalid("array handle mode")),
        };
        let axis = |d| usize::try_from(number(dag, d)?).map_err(|_| invalid("join axis"));
        let axes = vector(dag, *words)?
            .iter()
            .map(|&word| match app(dag, word)? {
                ("JoinExtent", [d]) => Ok((axis(*d)?, None)),
                ("BoundedExtentArg", [d, bound]) => Ok((axis(*d)?, Some(*bound))),
                _ => Err(invalid("array join operand")),
            })
            .collect::<Result<_, OptimizeError>>()?;
        let join = ArrayJoin {
            mode,
            incoming: [*a, *b],
            axes,
            dense: dense.remove(&key),
        };
        plan.joins.insert(key, join);
    }
    for id in declarations {
        let ("Alloc", [block, _, _]) = app(dag, id)? else {
            return Err(invalid("named allocation"));
        };
        if plan.block_allocations.insert(*block, id).is_some() {
            return Err(invalid("multiple allocations for one block"));
        }
    }
    for (&(_, block), &copy) in &plan.block_copies {
        let ("CopyInto", [source, target]) = app(dag, copy)? else {
            return Err(invalid("array copy"));
        };
        let ("ArrayIn", [dest, _]) = app(dag, *target)? else {
            return Err(invalid("copy destination"));
        };
        let &id = plan.block_allocations.get(&block).ok_or_else(|| invalid("copy allocation"))?;
        let ("Alloc", [_, space, size]) = app(dag, id)? else {
            return Err(invalid("named allocation"));
        };
        if *dest != block
            || app(dag, *space)?.0 != "Device"
            || !matches!(app(dag, *size)?, ("ViewCellsCapacity", [v]) if v == source)
        {
            return Err(invalid("copy allocation binding"));
        }
    }
    for schedule in plan.schedules.values() {
        for event in &schedule.events {
            let site = event_number(dag, event.id)?;
            let require = |field| {
                let key = (event.op, site, field);
                let Some(&binding) = plan.array_bindings.get(&key) else {
                    return Err(OptimizeError::Output(format!(
                        "missing array binding at site {site}, field {field} ({})",
                        dag.to_string(event.op)
                    )));
                };
                let ("ArrayIn", [block, _]) = app(dag, binding)? else {
                    return Err(invalid("array result binding"));
                };
                if plan.spaces.contains_key(&event.op) && !plan.block_allocations.contains_key(block) {
                    return Err(OptimizeError::Output(format!(
                        "missing writer allocation at site {site}, field {field}"
                    )));
                }
                Ok(())
            };
            let slots = vector(dag, event.types)?;
            for (i, t) in slots.iter().enumerate() {
                if array_types.contains(t) {
                    require(i)?;
                } else if slots.len() == 1 {
                    for &field in array_fields.get(t).into_iter().flatten() {
                        require(field)?;
                    }
                }
            }
            match app(dag, event.op)? {
                ("Screma", [_, _, _, _, fields]) => {
                    for &field in vector(dag, *fields)? {
                        let recipe = match app(dag, field)? {
                            ("WriteEach", [gate, source]) => Publication::Each {
                                gate: *gate,
                                source: *source,
                                compact: app(dag, *gate)?.0 != "FullDomain",
                            },
                            ("FinalValue", [i]) => Publication::Final(
                                usize::try_from(number(dag, *i)?).map_err(|_| invalid("carry index"))?,
                            ),
                            _ => return Err(invalid("selected publication")),
                        };
                        plan.publications.insert(field, recipe);
                    }
                }
                ("ApplyWrites", [_, _, _, _, action]) if !plan.write_roles.contains_key(action) => {
                    return Err(invalid("selected write outputs"))
                }
                _ => {}
            }
        }
    }
    let host_body = |dag: &mut TermDag, body| -> Result<TermId, OptimizeError> {
        let (_, proof) = extractor
            .extract_best_with_sort(graph, dag, body, sort("HostBody")?.clone())
            .ok_or_else(|| invalid("host body proof"))?;
        let ("ProvenBody", parts) = app(dag, proof)? else {
            return Err(invalid("host body proof"));
        };
        Ok(dag.app("RegionDef".into(), parts.to_vec()))
    };
    for [name, body] in facts(graph, "ExecuteOnHost")? {
        let region = host_body(dag, body)?;
        let (_, name) = extractor
            .extract_best_with_sort(graph, dag, name, sort("String")?.clone())
            .ok_or_else(|| invalid("host entry name"))?;
        let Term::Lit(Literal::String(name)) = dag.get(name) else {
            return Err(invalid("host entry name"));
        };
        plan.host_entries.entry(name.to_string()).or_default().insert(region);
    }
    graph.update(|mut db| {
        use egglog_engine::Write;
        Ok((|| -> Result<(), OptimizeError> {
            for w in words {
                db.add("WitnessFootprint", w)?;
            }
            for (&r, schedule) in &plan.schedules {
                let mut i = 0i64;
                for event in &schedule.events {
                    if Some(event.id) == schedule.returned_writer {
                        continue;
                    }
                    let s = event_number(dag, event.id)?;
                    if !plan.writers.contains(&(event.op, s)) {
                        continue;
                    }
                    let count = match vector(dag, event.types)? {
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
                if let ("Lambda", [_, _, inner]) = app(dag, schedule.result)? {
                    region = *inner;
                    continue;
                }
                if !plan.grids.contains_key(&region)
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
                        if !plan.external_bindings.contains_key(&out) {
                            return Err(OptimizeError::Output(format!(
                                "{}: missing array binding for output {i}",
                                dag.to_string(*name)
                            )));
                        }
                        let operand = plan.field(schedule.result, i, outputs.len())?;
                        if !plan.allocations.contains_key(&operand) {
                            return Err(OptimizeError::Output(format!(
                                "{}: no allocation shape for output {i} ({})",
                                dag.to_string(*name),
                                dag.to_string(operand)
                            )));
                        }
                    }
                }
                for event in &schedule.events {
                    let site = event_number(dag, event.id)?;
                    if let ("ApplyWrites", [_, _, _, initial, _]) = app(dag, event.op)? {
                        if !plan.allocations.contains_key(initial) {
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

pub(super) fn read_partial_reuse(graph: &EGraph, selected: &mut Extracted) -> Result<(), OptimizeError> {
    let num = |v| graph.value_to_base::<i64>(v);
    for ([s], v) in mappings(graph, "ReusedPartial")? {
        selected.physical.reused_partials.insert(num(s), num(v));
    }
    Ok(())
}

pub(super) struct Callable {
    pub id: crate::FunctionId,
    pub params: Vec<Type>,
    pub result: Type,
}

pub(super) struct Decode<'a> {
    pub callables: &'a LookupMap<TermId, Callable>,
    pub dag: &'a TermDag,
    pub spans: &'a LookupMap<TermId, Span>,
    pub types: &'a wyn_base::IdArena<u32, Type>,
    pub definitions: &'a LookupMap<TermId, TermId>,
    pub physical: &'a PhysicalPlan,
}

/// An array names storage and supplies a linear memory access descriptor.
/// Every coordinate contributes index * stride to the offset in leaf elements.
#[derive(Clone, Copy)]
pub(super) struct ArrayBinding<'a> {
    pub(super) block: TermId,
    pub(super) layout: Lmad<'a>,
}

#[derive(Clone, Copy)]
pub(super) struct Lmad<'a> {
    pub(super) offset: TermId,
    pub(super) extents: &'a [TermId],
    pub(super) contiguous: bool,
    pub(super) strides: &'a [TermId],
}

impl Decode<'_> {
    pub(super) fn array_binding(&self, term: TermId) -> Result<ArrayBinding<'_>, OptimizeError> {
        let ("ArrayIn", [block, layout]) = self.app(term)? else {
            return Err(invalid("array binding"));
        };
        Ok(ArrayBinding {
            block: *block,
            layout: self.layout(*layout)?,
        })
    }

    pub(super) fn layout(&self, layout: TermId) -> Result<Lmad<'_>, OptimizeError> {
        let ("LMAD", [offset, ns, ss]) = self.app(layout)? else {
            return Err(invalid("linear memory access descriptor"));
        };
        let (extents, strides) = (self.vector(*ns)?, self.vector(*ss)?);
        if extents.len() != strides.len() || extents.is_empty() {
            return Err(invalid("one stride per array axis"));
        }
        Ok(Lmad {
            offset: *offset,
            extents,
            strides,
            contiguous: self.physical.row_major.contains(&layout),
        })
    }

    pub(super) fn allocation(&self, block: TermId) -> Result<(&str, TermId), OptimizeError> {
        let Some(&allocation) = self.physical.block_allocations.get(&block) else {
            return Err(invalid("allocation of named block"));
        };
        let (_, space, capacity) = self.decode_allocation(allocation)?;
        Ok((space, capacity))
    }

    pub(super) fn decode_allocation(&self, id: TermId) -> Result<(TermId, &str, TermId), OptimizeError> {
        let ("Alloc", [block, space, capacity]) = self.app(id)? else {
            return Err(invalid("block allocation"));
        };
        Ok((*block, self.app(*space)?.0, *capacity))
    }

    pub(super) fn branch_bounds(&self, field: &BranchField) -> Result<TermId, OptimizeError> {
        let binding = self.array_binding(field.binding)?;
        let ("Device", size) = self.allocation(binding.block)? else {
            return Err(invalid("branch allocation space"));
        };
        let ("CapacityProduct", [bounds]) = self.app(size)? else {
            return Err(invalid("branch capacity"));
        };
        Ok(*bounds)
    }

    pub(super) fn value_binding(&self, value: TermId) -> Result<ArrayBinding<'_>, OptimizeError> {
        let &binding =
            self.physical.value_bindings.get(&value).ok_or_else(|| invalid("array operand binding"))?;
        self.array_binding(binding)
    }

    pub(super) fn external_binding(&self, slot: TermId) -> Result<ArrayBinding<'_>, OptimizeError> {
        self.array_binding(
            *self.physical.external_bindings.get(&slot).ok_or_else(|| invalid("entry array binding"))?,
        )
    }

    pub(super) fn scalar_binding(&self) -> Result<ArrayBinding<'_>, OptimizeError> {
        self.array_binding(self.physical.scalar_binding.ok_or_else(|| invalid("scalar slot binding"))?)
    }

    pub(super) fn field_binding(
        &self,
        op: TermId,
        site: i64,
        field: usize,
    ) -> Result<ArrayBinding<'_>, OptimizeError> {
        let &binding = self
            .physical
            .array_bindings
            .get(&(op, site, field))
            .ok_or_else(|| invalid("array result binding"))?;
        self.array_binding(binding)
    }
    pub(super) fn callback_body(
        &self,
        callback: TermId,
    ) -> Result<(Vec<(SymbolId, Type)>, TermId), OptimizeError> {
        match self.app(callback)? {
            ("Var", [sym, _]) => {
                let Some(&definition) = self.definitions.get(sym) else {
                    return Err(invalid("callback definition"));
                };
                self.function_body(definition)
            }
            ("Lambda", [_, binders, body]) => Ok((
                self.vector(*binders)?.iter().map(|b| self.binder(*b)).collect::<Result<Vec<_>, _>>()?,
                *body,
            )),
            _ => Err(invalid("collection callback")),
        }
    }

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

    pub(super) fn private_type(&self, plan: TermId, seed: &Type) -> Result<Type, OptimizeError> {
        match self.app(plan)? {
            ("SeedStorage", []) => Ok(seed.clone()),
            ("CopyAs", [ty]) => self.ty(*ty),
            ("CopyWidth", [n]) => {
                let element = types::collection_element(seed).ok_or_else(|| invalid("private array"))?;
                Ok(types::sized_array(self.usize(*n)?, element))
            }
            _ => Err(invalid("private storage")),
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
    pub(super) fn result_fields(&self, types: TermId) -> Result<Vec<Type>, OptimizeError> {
        let slots = self.vector(types)?;
        if let [id] = slots {
            let ty = self.ty(*id)?;
            return Ok(match crate::types::strip_existentials(&ty) {
                Type::Constructed(crate::types::TypeName::Tuple(_), fields) => fields.clone(),
                _ => vec![ty],
            });
        }
        slots.iter().map(|&id| self.ty(id)).collect()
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
