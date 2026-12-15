//! Read typed values and binders from the minimum-cost term DAG.
use super::region::{plan_schedules, Schedule};
use super::{OptimizeError, FUNDAMENTAL_TYPES};
use crate::ast::Span;
use crate::types::Type;
use crate::{LookupMap, LookupSet, SymbolId};
use egglog_engine::extract::{Extractor, TreeAdditiveCostModel};
use egglog_engine::{ast::Literal, EGraph, Read, Term, TermDag, TermId, Value};
use wyn_module_graph::{ModuleId, TextRange};

pub(super) fn invalid(expected: &str) -> OptimizeError {
    OptimizeError::Output(format!("expected {expected} in extracted egglog term"))
}

#[derive(Clone, Copy)]
pub(super) enum CapacityBasis {
    Fixed(u32),
    Domain,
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

pub(super) struct RepeatDispatch {
    pub(super) execution: StageExecution,
    pub(super) result: TermId,
}

#[derive(Default)]
pub(super) struct PhysicalPlan {
    pub(super) host_repeats: LookupMap<TermId, LookupMap<i64, TermId>>,
    pub(super) repeat_dispatches: LookupMap<(TermId, i64), RepeatDispatch>,
    pub(super) view_entries: LookupSet<String>,
    pub(super) compute_outputs: LookupMap<String, TermId>,
    pub(super) host_captures: LookupMap<i64, Vec<(usize, TermId, TermId, TermId)>>,
    pub(super) host_prefixes: LookupMap<TermId, (usize, i64, TermId)>,
    pub(super) host_loop_bounds: LookupMap<(TermId, i64), (TermId, TermId)>,
    pub(super) host_entries: LookupMap<String, LookupSet<TermId>>,
    pub(super) full_slices: LookupSet<i64>,
    pub(super) write_roles: LookupMap<TermId, WriteRoles>,
    pub(super) publications: LookupMap<TermId, Publication>,
    pub(super) fresh_lengths: LookupMap<TermId, TermId>,
    pub(super) allocations: LookupMap<TermId, TermId>,
    pub(super) private_layouts: LookupMap<(TermId, i64, usize), TermId>,
    pub(super) accumulator_storage: LookupMap<TermId, TermId>,
    pub(super) side_extents: LookupMap<(TermId, usize), TermId>,
    pub(super) tiles: LookupMap<TermId, TileSchedule>,
    pub(super) stages: LookupMap<TermId, StageExecution>,
    pub(super) local_execution: LookupSet<(TermId, i64)>,
    pub(super) region_actions: LookupMap<(TermId, TermId, i64, bool), TermId>,
    pub(super) memory_loops: LookupMap<(TermId, i64), TermId>,
    pub(super) intermediate: LookupMap<(TermId, i64, usize), IntermediateStorage>,
    pub(super) input_axes: LookupMap<(TermId, usize), TermId>,
    pub(super) live_shapes: LookupMap<TermId, TermId>,
    pub(super) published_axes: LookupMap<(TermId, usize), TermId>,
    pub(super) returned_fields: LookupMap<TermId, std::collections::BTreeMap<usize, TermId>>,
    pub(super) column_paths: LookupMap<(TermId, usize), Vec<usize>>,
    pub(super) direct_rows: LookupMap<(TermId, i64, usize), usize>,
    pub(super) branch_writes: LookupMap<(i64, i64), usize>,
    pub(super) branch_destinations: LookupMap<(TermId, i64), LookupMap<usize, TermId>>,
    pub(super) allocation_tails: LookupMap<(i64, usize, usize), TermId>,
    pub(super) reused_partials: LookupMap<i64, i64>,
    pub(super) loop_fields: LookupMap<i64, Vec<(TermId, TermId)>>,
    pub(super) loop_initial: LookupMap<i64, TermId>,
    pub(super) invariant_axes: LookupSet<(i64, usize)>,
    pub(super) loop_capacities: LookupMap<(i64, usize), TermId>,
    pub(super) shader_spaces: LookupMap<TermId, TermId>,
    pub(super) spaces: LookupMap<TermId, TermId>,
    pub(super) output_width: LookupSet<TermId>,
    pub(super) range_extents: LookupMap<TermId, Vec<TermId>>,
    pub(super) host_counts: LookupMap<TermId, TermId>,
    pub(super) publication_capacities: LookupMap<TermId, CapacityBasis>,
    pub(super) slice_capacities: LookupMap<i64, CapacityBasis>,
    pub(super) strict_operands: LookupMap<TermId, Vec<TermId>>,
    pub(super) schedules: LookupMap<TermId, Schedule>,
}

#[derive(Clone, Copy)]
pub(super) enum IntermediateStorage {
    Output(usize),
    Scratch,
    Workgroup {
        id: u32,
        words: u32,
    },
    Input(crate::BindingRef),
}

impl PhysicalPlan {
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
    pub definitions: LookupMap<TermId, TermId>,
    pub dag: TermDag,
    pub spans: LookupMap<TermId, Span>,
    pub physical: PhysicalPlan,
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
    graph.parse_and_run_program(None, super::phases::SELECT_LAUNCH)?;
    let index = |v| usize::try_from(graph.value_to_base::<i64>(v)).map_err(|_| invalid("witness index"));
    for [r] in facts(graph, "WitnessSingleInvocation")? {
        plan.stages.insert(index(r)?, StageExecution::SingleInvocation);
    }
    let tile_sort = graph.get_sort_by_name("TileSchedule").ok_or_else(|| invalid("tile schedule"))?;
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
        plan.tiles.insert(
            index(r)?,
            TileSchedule {
                partial_per_group,
                passes,
                private_initializer: None,
            },
        );
    }
    for [region, seed] in facts(graph, "WitnessPrivateInitializer")? {
        let tile = plan.tiles.get_mut(&index(region)?).ok_or_else(|| invalid("initializer schedule"))?;
        tile.private_initializer = Some(graph.value_to_base::<i64>(seed));
    }
    for [r, w, n] in facts(graph, "WitnessGridStride")? {
        let width = index(w)?;
        let lanes = u32::try_from(index(n)?).map_err(|_| invalid("workgroup size"))?;
        plan.stages.insert(index(r)?, StageExecution::GridStride { width, lanes });
    }
    for [r, site] in facts(graph, "WitnessReturnedWriter")? {
        plan.schedules.get_mut(&index(r)?).ok_or_else(|| invalid("writer region"))?.returned_writer =
            Some(index(site)?);
    }
    if graph.get_size("RepeatDispatch") != 0 || graph.get_size("HostRepeatFor") != 0 {
        let expr_sort = graph.get_sort_by_name("Expr").ok_or_else(|| invalid("expression"))?;
        let repeat_sort = graph.get_sort_by_name("HostRepeat").ok_or_else(|| invalid("host repeat"))?;
        let extractor = Extractor::compute_costs_from_rootsorts(
            Some(vec![repeat_sort.clone(), expr_sort.clone()]),
            graph,
            TreeAdditiveCostModel::default(),
        );
        let mut extract = |v, sort| {
            extractor
                .extract_best_with_sort(graph, &mut dag, v, sort)
                .map(|(_, id)| id)
                .ok_or_else(|| invalid("repeat schedule operand"))
        };
        for ([root, site], repeat) in mappings(graph, "HostRepeatFor")? {
            plan.host_repeats.entry(index(root)?).or_default().insert(
                graph.value_to_base::<i64>(site),
                extract(repeat, repeat_sort.clone())?,
            );
        }
        for [region, site, result, width, lanes] in facts(graph, "RepeatDispatch")? {
            plan.repeat_dispatches.insert(
                (index(region)?, graph.value_to_base::<i64>(site)),
                RepeatDispatch {
                    execution: StageExecution::GridStride {
                        width: extract(width, expr_sort.clone())?,
                        lanes: u32::try_from(index(lanes)?).map_err(|_| invalid("workgroup size"))?,
                    },
                    result: extract(result, expr_sort.clone())?,
                },
            );
        }
    }
    Ok(Extracted {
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
            op_sort.clone(),
            region_sort.clone(),
            symbol_sort.clone(),
            domain_sort.clone(),
            sort("Dimensions")?.clone(),
            sort("ShapeSource")?.clone(),
            sort("PublishedAxis")?.clone(),
            sort("PrivateAxes")?.clone(),
            sort("CarryStorage")?.clone(),
            sort("RegionAction")?.clone(),
            sort("SideExtent")?.clone(),
            sort("PhysicalLoop")?.clone(),
            sort("LoopFieldStorage")?.clone(),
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
    let size = |v| u32::try_from(num(v)).map_err(|_| invalid("plan size"));
    for [entry] in facts(graph, "EntryViewsOnly")? {
        plan.view_entries.insert(graph.value_to_base::<egglog_engine::sort::S>(entry).to_string());
    }
    for ([entry], outs) in mappings(graph, "EntryResultStorage")? {
        plan.compute_outputs.insert(
            graph.value_to_base::<egglog_engine::sort::S>(entry).to_string(),
            extract(outs, sort("StorageResults")?.clone())?,
        );
    }
    for [region, site, term, ty] in facts(graph, "HostLoopBound")? {
        plan.host_loop_bounds.insert(
            (extract(region, region_sort.clone())?, num(site)),
            (
                extract(term, expr_sort.clone())?,
                extract(ty, sort("Type")?.clone())?,
            ),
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
    for [site] in facts(graph, "FullSliceSite")? {
        plan.full_slices.insert(num(site));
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
            extract(storage, sort("CarryStorage")?.clone())?,
        );
    }
    for ([op, s, f], layout) in mappings(graph, "PrivateLayout")? {
        plan.private_layouts.insert(
            (extract(op, op_sort.clone())?, num(s), index(f)?),
            extract(layout, sort("PrivateAxes")?.clone())?,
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
    let mut bounds = LookupMap::default();
    graph.constructor_enodes("FixedBound", |row| {
        if let [n] = row.children {
            bounds.insert(row.eclass, size(*n).map(CapacityBasis::Fixed));
        }
    })?;
    graph.constructor_enodes("DomainBound", |row| {
        bounds.insert(row.eclass, Ok(CapacityBasis::Domain));
    })?;
    let bound = |n| {
        bounds.get(&n).and_then(|r| r.as_ref().ok()).copied().ok_or_else(|| invalid("publication bound"))
    };
    for ([op], n) in mappings(graph, "PublicationCapacity")? {
        plan.publication_capacities.insert(extract(op, op_sort.clone())?, bound(n)?);
    }
    for ([site], n) in mappings(graph, "SliceCapacity")? {
        plan.slice_capacities.insert(num(site), bound(n)?);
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
    for ([op, s, field], axes) in mappings(graph, "BranchShape")? {
        if let Some(fields) = plan.branch_destinations.get_mut(&(extract(op, op_sort.clone())?, num(s))) {
            fields.insert(index(field)?, extract(axes, axes_sort.clone())?);
        }
    }
    for [op, s, field] in facts(graph, "ForwardBranchInput")? {
        if let Some(fields) = plan.branch_destinations.get_mut(&(extract(op, op_sort.clone())?, num(s))) {
            fields.remove(&index(field)?);
        }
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
            extract(layout, sort("LoopFieldStorage")?.clone())?,
        ));
    }
    for ([s], v) in mappings(graph, "LoopShapeInitial")? {
        plan.loop_initial.insert(num(s), extract(v, expr_sort.clone())?);
    }
    for [s, d] in facts(graph, "InvariantAxis")? {
        plan.invariant_axes.insert((num(s), index(d)?));
    }
    for ([s, d], n) in mappings(graph, "LoopCapacity")? {
        plan.loop_capacities.insert((num(s), index(d)?), extract(n, expr_sort.clone())?);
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
    for ([op, s, f], n) in mappings(graph, "ScratchWords")? {
        words.push((extract(op, op_sort.clone())? as i64, num(s), num(f), num(n)));
    }
    for ([root, site], layout) in mappings(graph, "PhysicalLoopFor")? {
        plan.memory_loops.insert(
            (index(root)?, num(site)),
            extract(layout, sort("PhysicalLoop")?.clone())?,
        );
    }
    let mut type_fields = LookupMap::default();
    for [t, i, _] in facts(graph, "TupleComponent")? {
        let len = index(i)? + 1;
        type_fields
            .entry(extract(t, sort("Type")?.clone())?)
            .and_modify(|n: &mut usize| *n = (*n).max(len))
            .or_insert(len);
    }
    for schedule in plan.schedules.values() {
        for event in &schedule.events {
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
    let mut host_prefixes = Vec::new();
    for [body, consumer, export, result] in facts(graph, "HostPrefix")? {
        let region = host_body(dag, body)?;
        let (_, result) = extractor
            .extract_best_with_sort(graph, dag, result, expr_sort.clone())
            .ok_or_else(|| invalid("host prefix export"))?;
        host_prefixes.push((region as i64, num(consumer), num(export), result as i64));
    }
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
            for prefix in host_prefixes {
                db.add("WitnessHostCandidate", prefix)?;
            }
            for w in words {
                db.add("WitnessWords", w)?;
            }
            for (&r, schedule) in &plan.schedules {
                let mut i = 0i64;
                for event in &schedule.events {
                    if Some(event.id) == schedule.returned_writer {
                        continue;
                    }
                    let s = event_number(dag, event.id)?;
                    if !plan.spaces.contains_key(&event.op)
                        && !plan.branch_destinations.contains_key(&(event.op, s))
                    {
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
    for [r, len, export, result] in facts(graph, "WitnessHostPrefix")? {
        plan.host_prefixes.insert(n(r) as usize, (n(len) as usize, n(export), n(result) as usize));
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
                words: n(w) as u32,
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
            if !graph.read(|db| db.contains("AutomaticGrid", entry_name.as_str()))? {
                return Err(OptimizeError::Unsupported("authored traversal grid"));
            }
            let mut region = *root;
            loop {
                let schedule = plan.schedules.get(&region).ok_or_else(|| invalid("kernel region"))?;
                if let ("Lambda", [_, _, inner]) = app(dag, schedule.result)? {
                    region = *inner;
                    continue;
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

pub(super) struct Decode<'a> {
    pub dag: &'a TermDag,
    pub spans: &'a LookupMap<TermId, Span>,
    pub types: &'a wyn_base::IdArena<u32, Type>,
    pub definitions: &'a LookupMap<TermId, TermId>,
    pub physical: &'a PhysicalPlan,
}

impl Decode<'_> {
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
