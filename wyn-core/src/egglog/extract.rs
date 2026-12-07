//! Read typed values and binders from the minimum-cost term DAG.
use super::region::{plan_schedules, Schedule};
use super::{OptimizeError, FUNDAMENTAL_TYPES};
use crate::ast::Span;
use crate::types::{Type, TypeExt};
use crate::{FunctionId, LookupMap, SymbolId};
use egglog_engine::extract::{Extractor, TreeAdditiveCostModel};
use egglog_engine::sort::S;
use egglog_engine::{ast::Literal, Core, EGraph, Read, Term, TermDag, TermId};
use wyn_module_graph::{ModuleId, TextRange};

pub(super) fn invalid(expected: &str) -> OptimizeError {
    OptimizeError::Output(format!("expected {expected} in extracted egglog term"))
}

pub(super) struct MapOperands<'a> {
    pub indexed: &'a [TermId],
    pub captures: &'a [TermId],
    pub callbacks: &'a [TermId],
}

impl<'a> MapOperands<'a> {
    pub(super) fn single_input_callback(&self) -> Result<(TermId, TermId, &'a [TermId]), OptimizeError> {
        let ([input], [callback]) = (self.indexed, self.callbacks) else {
            return Err(invalid("single-input map with one callback"));
        };
        Ok((*input, *callback, self.captures))
    }
}

pub(super) enum LengthPublication {
    Host(TermId),
    AfterReadback(TermId, TermId),
    Layout,
    Device,
}

struct CarryExtent {
    path: TermId,
    size: usize,
}

#[derive(Default)]
pub(super) struct PhysicalPlan {
    pub(super) schedules: LookupMap<TermId, Schedule>,
    dispatches: LookupMap<String, TermId>,
    outputs: LookupMap<(TermId, usize), TermId>,
    publications: LookupMap<(TermId, usize), TermId>,
    output_capacities: LookupMap<(TermId, usize), TermId>,
    shapes: LookupMap<TermId, TermId>,
    inline_rows: crate::LookupSet<TermId>,
    shared_rectangles: LookupMap<TermId, TermId>,
    result_axes: LookupMap<TermId, TermId>,
    packed_result_words: LookupMap<TermId, TermId>,
    view_writers: LookupMap<TermId, TermId>,
    capacities: LookupMap<TermId, TermId>,
    logical_lengths: LookupMap<TermId, TermId>,
    event_lengths: LookupMap<TermId, TermId>,
    row_folds: LookupMap<TermId, TermId>,
    extent_instructions: LookupMap<TermId, TermId>,
    scalar_extents: LookupMap<TermId, TermId>,
    expression_capacities: LookupMap<TermId, TermId>,
    collection_capacities: LookupMap<TermId, TermId>,
    initial_capacities: LookupMap<(TermId, i64), TermId>,
    initial_lengths: LookupMap<(TermId, i64), TermId>,
    fixed_carries: LookupMap<TermId, Vec<CarryExtent>>,
    loop_predicates: LookupMap<TermId, TermId>,
    host_loop_uploads: LookupMap<TermId, Vec<(TermId, TermId)>>,
    host_map_uploads: LookupMap<TermId, Vec<(TermId, TermId, TermId)>>,
}

pub(super) struct CallableFunction {
    pub id: FunctionId,
    pub external_abi: bool,
    pub params: Vec<Type>,
    pub result: Type,
}

// The extractor computes costs once. Entries and helper definitions share one term DAG.
pub(super) struct Extracted {
    pub entries: Vec<TermId>,
    pub definitions: LookupMap<TermId, TermId>,
    pub linked_definitions: Vec<TermId>,
    pub outlined_definitions: LookupMap<TermId, String>,
    pub dag: TermDag,
    pub spans: LookupMap<TermId, Span>,
    pub reused_partials: LookupMap<i64, i64>,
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
    let producer_sort =
        graph.get_sort_by_name("OutputProducer").ok_or_else(|| invalid("output producer sort"))?;
    let publication_sort =
        graph.get_sort_by_name("LengthPublication").ok_or_else(|| invalid("length publication sort"))?;
    let extent_sort = graph.get_sort_by_name("Extent").ok_or_else(|| invalid("allocation size sort"))?;
    let event_sort = graph.get_sort_by_name("EventId").ok_or_else(|| invalid("event identity sort"))?;
    let size_sort = graph.get_sort_by_name("Extent").ok_or_else(|| invalid("symbolic extent sort"))?;
    let expr_sort = graph.get_sort_by_name("Expr").ok_or_else(|| invalid("expression sort"))?;
    let Some(axes_sort) = graph.get_sort_by_name("ArrayAxes") else {
        return Err(invalid("array axes sort"));
    };
    let carry_path_sort = graph.get_sort_by_name("CarryPath").ok_or_else(|| invalid("carry path sort"))?;
    let host_loop_sort =
        graph.get_sort_by_name("HostLoopValue").ok_or_else(|| invalid("host loop value sort"))?;
    let host_scalar_sort =
        graph.get_sort_by_name("HostScalarTransfer").ok_or_else(|| invalid("host scalar transfer sort"))?;
    let dispatch_sort =
        graph.get_sort_by_name("DispatchPlan").ok_or_else(|| invalid("dispatch plan sort"))?;
    let row_plan_sort = graph.get_sort_by_name("RowPlan").ok_or_else(|| invalid("row plan sort"))?;
    let extractor = Extractor::compute_costs_from_rootsorts(
        Some(vec![
            entry_sort.clone(),
            region_sort.clone(),
            symbol_sort.clone(),
            producer_sort.clone(),
            publication_sort.clone(),
            extent_sort.clone(),
            carry_path_sort.clone(),
            axes_sort.clone(),
            host_loop_sort.clone(),
            host_scalar_sort.clone(),
            dispatch_sort.clone(),
            row_plan_sort.clone(),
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
    let mut linked_roots = Vec::with_capacity(graph.get_size("LinkedDefinition"));
    graph.constructor_enodes("LinkedDefinition", |row| linked_roots.push(row.children[0]))?;
    let linked_definitions = linked_roots
        .into_iter()
        .map(|symbol| extract(symbol, symbol_sort.clone()))
        .collect::<Result<_, _>>()?;
    let mut outlined_roots = Vec::with_capacity(graph.get_size("OutlinedDefinition"));
    graph.function_entries("OutlinedDefinition", |row| {
        outlined_roots.push((row.inputs[0], row.output))
    })?;
    let mut outlined_definitions = LookupMap::default();
    for (sym, name) in outlined_roots {
        outlined_definitions.insert(
            extract(sym, symbol_sort.clone())?,
            graph.value_to_base::<S>(name).to_string(),
        );
    }
    let mut physical = PhysicalPlan::default();
    let mut dispatches = Vec::new();
    graph.function_entries("EntryDispatches", |row| {
        dispatches.push((graph.value_to_base::<S>(row.inputs[0]), row.output))
    })?;
    for (name, dispatch) in dispatches {
        physical.dispatches.insert(name.to_string(), extract(dispatch, dispatch_sort.clone())?);
    }
    for (table, sort, map) in [
        ("PlannedOutput", producer_sort, &mut physical.outputs),
        ("PublishedLength", publication_sort, &mut physical.publications),
        ("PublishedCapacity", extent_sort, &mut physical.output_capacities),
    ] {
        let mut rows = Vec::with_capacity(graph.get_size(table));
        graph.function_entries(table, |row| {
            rows.push((
                row.inputs[0],
                graph.value_to_base::<i64>(row.inputs[1]),
                row.output,
            ));
        })?;
        for (entry, slot, value) in rows {
            let slot = usize::try_from(slot).map_err(|_| invalid("output slot"))?;
            map.insert(
                (extract(entry, entry_sort.clone())?, slot),
                extract(value, sort.clone())?,
            );
        }
    }
    let mut inline = Vec::new();
    graph.constructor_enodes("InlineRowElements", |row| inline.push(row.children[0]))?;
    for value in inline {
        physical.inline_rows.insert(extract(value, expr_sort.clone())?);
    }
    let mut shapes = Vec::with_capacity(graph.get_size("PhysicalShape"));
    graph.function_entries("PhysicalShape", |row| shapes.push((row.inputs[0], row.output)))?;
    for (value, axes) in shapes {
        physical.shapes.insert(
            extract(value, expr_sort.clone())?,
            extract(axes, axes_sort.clone())?,
        );
    }
    let mut capacities = Vec::with_capacity(graph.get_size("BufferCapacity"));
    graph.function_entries("BufferCapacity", |row| {
        capacities.push((row.inputs[0], row.output))
    })?;
    for (site, extent) in capacities {
        physical.capacities.insert(
            extract(site, event_sort.clone())?,
            extract(extent, extent_sort.clone())?,
        );
    }
    for (table, map) in [
        ("LogicalExtent", &mut physical.logical_lengths),
        ("ScalarExtent", &mut physical.scalar_extents),
        ("ExpressionCapacity", &mut physical.expression_capacities),
        ("CollectionCapacity", &mut physical.collection_capacities),
    ] {
        let mut extents = Vec::with_capacity(graph.get_size(table));
        graph.function_entries(table, |row| extents.push((row.inputs[0], row.output)))?;
        for (value, extent) in extents {
            map.insert(
                extract(value, expr_sort.clone())?,
                extract(extent, size_sort.clone())?,
            );
        }
    }
    let instruction_sort =
        graph.get_sort_by_name("Event").ok_or_else(|| invalid("extent instruction sort"))?;
    let mut instructions = Vec::with_capacity(graph.get_size("ExtentInstruction"));
    graph.function_entries("ExtentInstruction", |row| {
        instructions.push((row.inputs[0], row.output))
    })?;
    for (site, instruction) in instructions {
        physical.extent_instructions.insert(
            extract(site, event_sort.clone())?,
            extract(instruction, instruction_sort.clone())?,
        );
    }
    for (table, sort, map) in [
        ("EventExtent", size_sort.clone(), &mut physical.event_lengths),
        (
            "SharedRectangle",
            expr_sort.clone(),
            &mut physical.shared_rectangles,
        ),
        ("ResultAxes", axes_sort.clone(), &mut physical.result_axes),
        (
            "PackedResultWords",
            size_sort.clone(),
            &mut physical.packed_result_words,
        ),
        (
            "PublishedViewWriter",
            event_sort.clone(),
            &mut physical.view_writers,
        ),
        ("PlannedRowFold", row_plan_sort.clone(), &mut physical.row_folds),
    ] {
        let mut rows = Vec::with_capacity(graph.get_size(table));
        graph.function_entries(table, |row| rows.push((row.inputs[0], row.output)))?;
        for (event, plan) in rows {
            map.insert(extract(event, event_sort.clone())?, extract(plan, sort.clone())?);
        }
    }
    for (table, map) in [
        ("InitialCapacity", &mut physical.initial_capacities),
        ("InitialLength", &mut physical.initial_lengths),
    ] {
        let mut rows = Vec::with_capacity(graph.get_size(table));
        graph.function_entries(table, |row| {
            rows.push((
                row.inputs[0],
                graph.value_to_base::<i64>(row.inputs[1]),
                row.output,
            ));
        })?;
        for (site, slot, extent) in rows {
            map.insert(
                (extract(site, event_sort.clone())?, slot),
                extract(extent, size_sort.clone())?,
            );
        }
    }
    let mut fixed_carries = Vec::new();
    graph.function_entries("FixedCarryExtent", |row| {
        fixed_carries.push((
            row.inputs[0],
            row.inputs[1],
            graph.value_to_base::<i64>(row.output),
        ));
    })?;
    for (event, path, size) in fixed_carries {
        let event = extract(event, event_sort.clone())?;
        let path = extract(path, carry_path_sort.clone())?;
        let size = usize::try_from(size).map_err(|_| invalid("fixed carry extent"))?;
        physical.fixed_carries.entry(event).or_default().push(CarryExtent { path, size });
    }
    let mut loop_predicates = Vec::with_capacity(graph.get_size("GuardedLoopPredicate"));
    graph.function_entries("GuardedLoopPredicate", |row| {
        loop_predicates.push((row.inputs[0], row.output));
    })?;
    for (event, predicate) in loop_predicates {
        physical.loop_predicates.insert(
            extract(event, event_sort.clone())?,
            extract(predicate, expr_sort.clone())?,
        );
    }
    let mut uploads = Vec::with_capacity(graph.get_size("HostLoopUpload"));
    graph.function_entries("HostLoopUpload", |row| {
        uploads.push((row.inputs[0], row.inputs[1], row.output));
    })?;
    for (region, event, upload) in uploads {
        physical.host_loop_uploads.entry(extract(region, region_sort.clone())?).or_default().push((
            extract(event, event_sort.clone())?,
            extract(upload, host_loop_sort.clone())?,
        ));
    }
    for uploads in physical.host_loop_uploads.values_mut() {
        uploads.sort_unstable_by_key(|&(event, _)| event);
    }
    let mut uploads = Vec::with_capacity(graph.get_size("HostMapUpload"));
    graph.function_entries("HostMapUpload", |row| {
        uploads.push((row.inputs[0], row.inputs[1], row.inputs[2], row.output));
    })?;
    for (region, event, value, upload) in uploads {
        physical.host_map_uploads.entry(extract(region, region_sort.clone())?).or_default().push((
            extract(event, event_sort.clone())?,
            extract(value, expr_sort.clone())?,
            extract(upload, host_scalar_sort.clone())?,
        ));
    }
    for uploads in physical.host_map_uploads.values_mut() {
        uploads.sort_unstable();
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
    if graph.get_size("ReusedPartial") > 0 {
        graph.function_entries("ReusedPartial", |row| {
            reused_partials.insert(
                graph.value_to_base::<i64>(row.inputs[0]),
                graph.value_to_base::<i64>(row.output),
            );
        })?;
    }
    let roots = entries
        .iter()
        .chain(definitions.values())
        .chain(physical.dispatches.values())
        .chain(physical.row_folds.values())
        .chain(physical.extent_instructions.values())
        .chain(physical.loop_predicates.values())
        .copied()
        .chain(physical.host_loop_uploads.values().flatten().map(|&(_, upload)| upload))
        .chain(physical.host_map_uploads.values().flatten().map(|&(_, _, upload)| upload));
    physical.schedules = plan_schedules(graph, &dag, roots)?;
    Ok(Extracted {
        entries,
        definitions,
        linked_definitions,
        outlined_definitions,
        dag,
        spans,
        reused_partials,
        physical,
    })
}

pub(super) struct Decode<'a> {
    pub dag: &'a TermDag,
    pub spans: &'a LookupMap<TermId, Span>,
    pub types: &'a wyn_base::IdArena<u32, Type>,
    pub graph: &'a EGraph,
    pub definitions: &'a LookupMap<TermId, TermId>,
    pub callables: &'a LookupMap<TermId, CallableFunction>,
    pub reused_partials: &'a LookupMap<i64, i64>,
    pub physical: &'a PhysicalPlan,
}

impl Decode<'_> {
    pub(super) fn dispatch_plan(&self, name: &str) -> Option<TermId> {
        self.physical.dispatches.get(name).copied()
    }

    pub(super) fn output_producer(
        &self,
        entry: TermId,
        slot: usize,
    ) -> Result<Option<TermId>, OptimizeError> {
        self.physical
            .outputs
            .get(&(entry, slot))
            .map(|&value| match self.app(value)? {
                ("EventProducer" | "ExpressionProducer", [site]) => Ok(*site),
                _ => Err(invalid("planned output producer")),
            })
            .transpose()
    }

    pub(super) fn slice_output_type(&self, producer: TermId) -> Result<Option<Type>, OptimizeError> {
        let ("Ev", [id]) = self.app(producer)? else {
            return Ok(None);
        };
        let id = self.number(*id)?;
        self.graph.read(|db| {
            let Some(event) = db.eclass_of("Ev", id)? else {
                return Err(invalid("slice output event"));
            };
            let Some(layout) = db.lookup("SliceOutputStorage", event)? else {
                return Ok(None);
            };
            let mut shape = None;
            db.enodes_for_eclass("SliceOutputLayout", layout, |row| {
                shape = Some((row.children[0], row.children[1]));
            })?;
            let Some((declared, lowered)) = shape else {
                return Err(invalid("slice output layout"));
            };
            let get_type = |value| {
                let mut slot = None;
                db.enodes_for_eclass("TypeRef", value, |row| {
                    slot = u32::try_from(db.value_to_base::<i64>(row.children[0])).ok();
                })?;
                slot.and_then(|slot| self.types.get(slot)).ok_or_else(|| invalid("slice output type"))
            };
            let ty = crate::interface::results::output_type(get_type(declared)?, get_type(lowered)?)
                .ok_or_else(|| invalid("slice output shape"))?;
            Ok(Some(ty))
        })
    }

    pub(super) fn draws_use_output_length(&self, name: &str, slot: usize) -> Result<bool, OptimizeError> {
        self.graph.read(|db| Ok(db.contains("DrawOutputLength", (name, slot as i64))?))
    }

    pub(super) fn row_plan(&self, event: TermId) -> Option<TermId> {
        self.physical.row_folds.get(&event).copied()
    }

    pub(super) fn row_fold(&self, event: TermId) -> Result<TermId, OptimizeError> {
        self.row_plan(event).ok_or_else(|| invalid("row fold plan"))
    }

    pub(super) fn published_length(
        &self,
        entry: TermId,
        slot: usize,
    ) -> Result<Option<LengthPublication>, OptimizeError> {
        let Some(&value) = self.physical.publications.get(&(entry, slot)) else {
            return Ok(None);
        };
        let plan = match self.app(value)? {
            ("HostLength", [extent]) => LengthPublication::Host(*extent),
            ("AfterReadback", [scalar, extent]) => LengthPublication::AfterReadback(*scalar, *extent),
            ("LayoutLength", []) => LengthPublication::Layout,
            ("DeviceLength", []) => LengthPublication::Device,
            _ => return Err(invalid("output length publication")),
        };
        Ok(Some(plan))
    }

    pub(super) fn published_capacity(&self, entry: TermId, slot: usize) -> Result<TermId, OptimizeError> {
        self.physical
            .output_capacities
            .get(&(entry, slot))
            .copied()
            .ok_or_else(|| invalid("output capacity plan"))
    }

    pub(super) fn allocation_extent(&self, event: TermId) -> Option<TermId> {
        self.physical.capacities.get(&event).copied()
    }

    pub(super) fn packed_result_words(&self, event: TermId) -> Option<TermId> {
        self.physical.packed_result_words.get(&event).copied()
    }

    pub(super) fn result_axes(&self, event: TermId) -> Option<TermId> {
        self.physical.result_axes.get(&event).copied()
    }

    pub(super) fn shared_rectangle(&self, event: TermId) -> Option<TermId> {
        self.physical.shared_rectangles.get(&event).copied()
    }

    pub(super) fn storage_writer(&self, output: TermId) -> TermId {
        self.physical.view_writers.get(&output).copied().unwrap_or(output)
    }

    pub(super) fn inline_rows(&self, value: TermId) -> bool {
        self.physical.inline_rows.contains(&value)
    }

    pub(super) fn physical_shape(&self, value: TermId) -> Option<TermId> {
        self.physical.shapes.get(&value).copied()
    }

    pub(super) fn planned_length(&self, value: TermId) -> Option<TermId> {
        self.physical.logical_lengths.get(&value).copied()
    }

    pub(super) fn host_loop_uploads(&self, region: TermId) -> &[(TermId, TermId)] {
        self.physical.host_loop_uploads.get(&region).map_or(&[], Vec::as_slice)
    }

    pub(super) fn host_map_uploads(&self, region: TermId) -> &[(TermId, TermId, TermId)] {
        self.physical.host_map_uploads.get(&region).map_or(&[], Vec::as_slice)
    }

    pub(super) fn loop_predicate(&self, event: TermId) -> Option<TermId> {
        self.physical.loop_predicates.get(&event).copied()
    }

    pub(super) fn event_length(&self, event: TermId) -> Option<TermId> {
        self.physical.event_lengths.get(&event).copied()
    }

    pub(super) fn extent_instruction(&self, event: TermId) -> Option<TermId> {
        self.physical.extent_instructions.get(&event).copied()
    }

    pub(super) fn scalar_extent(&self, value: TermId) -> Option<TermId> {
        self.physical.scalar_extents.get(&value).copied()
    }

    pub(super) fn collection_capacity(&self, value: TermId) -> Option<TermId> {
        self.physical.collection_capacities.get(&value).copied()
    }

    pub(super) fn expression_capacity(&self, value: TermId) -> Option<TermId> {
        self.physical.expression_capacities.get(&value).copied()
    }

    pub(super) fn initial_capacity(&self, event: TermId, field: i64) -> Option<TermId> {
        self.physical.initial_capacities.get(&(event, field)).copied()
    }

    pub(super) fn initial_length(&self, event: TermId, field: i64) -> Option<TermId> {
        self.physical.initial_lengths.get(&(event, field)).copied()
    }

    pub(super) fn fixed_value_type(
        &self,
        event: TermId,
        mut declared: Type,
    ) -> Result<Type, OptimizeError> {
        if let Some(extents) = self.physical.fixed_carries.get(&event) {
            for &CarryExtent { mut path, size } in extents {
                let mut fields = Vec::new();
                while let ("CarryMember", [parent, field]) = self.app(path)? {
                    fields.push(self.usize(*field)?);
                    path = *parent;
                }
                let mut ty = &mut declared;
                for field in fields.into_iter().rev() {
                    let Type::Constructed(_, fields) = ty else {
                        return Err(invalid("loop carry product"));
                    };
                    ty = fields.get_mut(field).ok_or_else(|| invalid("loop carry member"))?;
                }
                let element = ty.elem_type().ok_or_else(|| invalid("loop carry element"))?;
                *ty = crate::types::sized_array(size, element.clone());
            }
        }
        Ok(declared)
    }

    pub(super) fn fixed_carry_length(&self, event: TermId) -> Result<Option<u32>, OptimizeError> {
        let Some(extents) = self.physical.fixed_carries.get(&event) else {
            return Ok(None);
        };
        for extent in extents {
            if let ("CarryRoot", []) = self.app(extent.path)? {
                return u32::try_from(extent.size).map(Some).map_err(|_| invalid("fixed carry length"));
            }
        }
        Ok(None)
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
    pub(super) fn vector(&self, id: TermId) -> Result<&[TermId], OptimizeError> {
        vector(self.dag, id)
    }

    pub(super) fn map_operands(&self, op: TermId, args: TermId) -> Result<MapOperands<'_>, OptimizeError> {
        let ("Map", [indexed, captures, callbacks]) = self.app(op)? else {
            return Err(invalid("map operation"));
        };
        let Some((indexed, actual_captures)) = self.vector(args)?.split_at_checked(self.usize(*indexed)?)
        else {
            return Err(invalid("map indexed operands"));
        };
        let callbacks = self.vector(*callbacks)?;
        if indexed.is_empty() || actual_captures.len() != self.usize(*captures)? || callbacks.is_empty() {
            return Err(invalid("map arity"));
        }
        Ok(MapOperands {
            indexed,
            captures: actual_captures,
            callbacks,
        })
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
    pub(super) fn storage_index_load(&self, event: TermId) -> Result<Option<bool>, OptimizeError> {
        let id = self.event_number(event)?;
        self.graph.read(|db| {
            let Some(site) = db.eclass_of("Ev", id)? else {
                return Err(invalid("storage index event"));
            };
            Ok(db.lookup("StorageIndexLoad", site)?.map(|load| db.value_to_base::<bool>(load)))
        })
    }

    pub(super) fn storage_column_array(&self, event: TermId) -> Result<Option<&Type>, OptimizeError> {
        let id = self.event_number(event)?;
        let slot = self.graph.read(|db| {
            let Some(site) = db.eclass_of("Ev", id)? else {
                return Err(invalid("storage column event"));
            };
            Ok(db.lookup("StorageColumnArray", site)?.map(|value| db.value_to_base::<i64>(value)))
        })?;
        let Some(slot) = slot else {
            return Ok(None);
        };
        let slot = u32::try_from(slot).map_err(|_| invalid("storage column type slot"))?;
        let Some(ty) = self.types.get(slot) else {
            return Err(invalid("storage column array type"));
        };
        Ok(Some(ty))
    }

    pub(super) fn event_number(&self, id: TermId) -> Result<i64, OptimizeError> {
        event_number(self.dag, id)
    }

    pub(super) fn usize(&self, id: TermId) -> Result<usize, OptimizeError> {
        self.number(id)?.try_into().map_err(|_| invalid("usize"))
    }
    pub(super) fn static_extents(
        &self,
        event: TermId,
        rank: usize,
    ) -> Result<Vec<Option<usize>>, OptimizeError> {
        let ("Ev", [n]) = self.app(event)? else {
            return Err(invalid("event ID"));
        };
        let id = self.number(*n)?;
        self.graph.read(|db| {
            let Some(event) = db.eclass_of("Ev", id)? else {
                return Err(invalid("event site"));
            };
            (0..rank)
                .map(|axis| {
                    let Some(size) = db.lookup("StaticResultExtent", (event, axis as i64))? else {
                        return Ok(None);
                    };
                    let size = usize::try_from(db.value_to_base::<i64>(size))
                        .map_err(|_| invalid("static collection extent"))?;
                    Ok(Some(size))
                })
                .collect()
        })
    }

    pub(super) fn operand_extents(&self, event: TermId) -> Result<Vec<Option<u32>>, OptimizeError> {
        let id = self.event_number(event)?;
        self.graph.read(|db| {
            let event = db.eclass_of("Ev", id)?.ok_or_else(|| invalid("layout event"))?;
            let rank = db.lookup("OperandRank", event)?.ok_or_else(|| invalid("operand rank plan"))?;
            let rank = db.value_to_base::<i64>(rank);
            (0..rank)
                .map(|axis| {
                    db.lookup("FixedOperandAxis", (event, axis))?
                        .map(|n| {
                            u32::try_from(db.value_to_base::<i64>(n)).map_err(|_| invalid("operand extent"))
                        })
                        .transpose()
                })
                .collect()
        })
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
