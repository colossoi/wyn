//! Assign logical destinations after value optimization, before SSA extraction.
use super::extract::{invalid, Decode};
use super::optimization;
use super::OptimizeError;
use crate::ssa::types::AtomicOp;
use crate::{BindingRef, LookupSet, SymbolId};
use egglog_engine::sort::{SetContainer, VecContainer};
use egglog_engine::{Core, EGraph, RawValues, Read, ReadState, TermId, Value};
use wyn_base::timing;

pub(super) fn assign(graph: &mut EGraph) -> Result<(), OptimizeError> {
    graph.parse_and_run_program(None, "(run-schedule (saturate destination-boundaries))")?;
    graph.parse_and_run_program(
        Some("planning bodies".into()),
        include_str!("planning_bodies.egg"),
    )?;
    graph.parse_and_run_program(Some("integer bounds".into()), include_str!("integer_bounds.egg"))?;
    graph.parse_and_run_program(
        Some("execution groups".into()),
        include_str!("execution_groups.egg"),
    )?;
    graph.parse_and_run_program(Some("local planning".into()), include_str!("local_planning.egg"))?;
    graph.parse_and_run_program(Some("range scatter".into()), include_str!("range_scatter.egg"))?;
    graph.parse_and_run_program(Some("virtual arrays".into()), include_str!("virtual_arrays.egg"))?;
    for (label, rules) in [
        ("egglog / planning candidates", "planning-candidates"),
        ("egglog / dispatch candidates", "dispatch-candidates"),
        ("egglog / virtual array candidates", "virtual-array-candidates"),
    ] {
        timing::time(label, || optimization::saturate(graph, rules))?;
    }
    timing::time("egglog / planning uses", || {
        graph.parse_and_run_program(
            None,
            "(run-schedule (saturate planning-bodies) (saturate planning-uses))",
        )
    })?;
    timing::time("egglog / planning legality", || {
        graph.parse_and_run_program(None, "(run-schedule (saturate planning-legality))")
    })?;
    if timing::enabled() {
        eprintln!(
            "egglog use rows: {} active event operands, {} expression operands, {} callback operands,              {} live uses, {} demands, {} planning uses, {} sole uses",
            graph.get_size("ActiveEventInput"),
            graph.get_size("LoopInput"),
            graph.get_size("LoopCallee"),
            graph.get_size("LoopUsedAt"),
            graph.get_size("SoleUseDemand"),
            graph.get_size("PlanningUse"),
            graph.get_size("SoleUse"),
        );
    }
    graph.parse_and_run_program(
        None,
        "(run-schedule destination-roots (saturate destination-forwarding))",
    )?;
    Ok(())
}

fn atomic_indexed(
    db: &ReadState<'_, '_>,
    mode: Value,
    width: u32,
) -> Result<Option<AtomicIndexed>, OptimizeError> {
    let mut detail = None;
    db.enodes_for_eclass("AtomicIndexed", mode, |node| {
        let children = node.children;
        detail = Some((
            db.value_to_base::<i64>(children[0]),
            db.value_to_base::<i64>(children[1]),
            db.value_to_base::<i64>(children[2]),
            children[3],
        ));
    })?;
    let Some((map, count, buckets, reducer)) = detail else {
        return Ok(None);
    };
    for (constructor, op) in [
        ("IndexedAdd", AtomicOp::Add),
        ("IndexedAnd", AtomicOp::And),
        ("IndexedOr", AtomicOp::Or),
        ("IndexedXor", AtomicOp::Xor),
        ("IndexedMax", AtomicOp::CompareExchange),
    ] {
        if db.eclass_of(constructor, RawValues(vec![]))? == Some(reducer) {
            return Ok(Some(AtomicIndexed {
                map,
                count: u32::try_from(count).map_err(|_| invalid("indexed input extent"))?,
                buckets: u32::try_from(buckets).map_err(|_| invalid("indexed bucket extent"))?,
                width,
                op,
            }));
        }
    }
    Err(invalid("indexed reducer"))
}

// A decoded table value lives only while emitting its consumer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Representation {
    Virtual,
    OutputParameter(i64),
    Buffer {
        binding: BindingRef,
        length: u32,
    },
    Discard,
}

fn decode(db: &ReadState<'_, '_>, value: Value) -> Result<Representation, OptimizeError> {
    if db.eclass_of("Virtual", RawValues(vec![]))? == Some(value) {
        return Ok(Representation::Virtual);
    }
    if db.eclass_of("Discard", RawValues(vec![]))? == Some(value) {
        return Ok(Representation::Discard);
    }
    let mut param = None;
    db.enodes_for_eclass("OutputParameter", value, |node| {
        param = Some(db.value_to_base(node.children[0]));
    })?;
    if let Some(slot) = param {
        return Ok(Representation::OutputParameter(slot));
    }
    let mut view = None;
    db.enodes_for_eclass("BufferView", value, |node| {
        let c = node.children;
        view = Some((c[0], db.value_to_base::<i64>(c[1]), c[2], c[3]));
    })?;
    let Some((resource, offset, shape, strides)) = view else {
        return Err(invalid("destination representation"));
    };
    let one = [db.base_to_value(1_i64)];
    let (Some(shape), Some(strides)) = (
        db.value_to_container::<VecContainer>(shape),
        db.value_to_container::<VecContainer>(strides),
    ) else {
        return Err(invalid("buffer view dimensions"));
    };
    let [length] = shape.data.as_slice() else {
        return Err(invalid("rank-one output view"));
    };
    if offset != 0 || strides.data != one {
        return Err(OptimizeError::Unsupported("non-contiguous output view"));
    }
    let length = u32::try_from(db.value_to_base::<i64>(*length)).map_err(|_| invalid("buffer length"))?;
    let mut descriptor = None;
    db.enodes_for_eclass("Resource", resource, |node| {
        descriptor = Some((
            db.value_to_base::<i64>(node.children[0]),
            db.value_to_base::<i64>(node.children[1]),
        ));
    })?;
    let Some((set, slot)) = descriptor else {
        return Err(invalid("output resource"));
    };
    let binding = BindingRef::new(
        u32::try_from(set).map_err(|_| invalid("descriptor set"))?,
        u32::try_from(slot).map_err(|_| invalid("descriptor binding"))?,
    );
    Ok(Representation::Buffer { binding, length })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Traversal {
    AtomicIndexed(AtomicIndexed),
    RangeScatter {
        map: i64,
        capacity: u32,
        width: u32,
    },
    InvocationX,
    SerialRange,
    GridStride(u32),
    WorkgroupFold(u32),
    StagedFold(u32),
    FoldChunk(u32),
    WorkgroupScan(u32),
    StagedScan(u32),
    WorkgroupFilter(u32),
    RectangularMap(u32),
    SubgroupRows(RowFold),
    WorkgroupRows(WorkgroupRows),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WorkgroupRows {
    pub source: SymbolId,
    pub columns: u32,
    pub limit: u32,
    pub width: u32,
    pub scan: bool,
}

fn workgroup_rows(db: &ReadState<'_, '_>, mode: Value, width: u32) -> Result<Option<WorkgroupRows>, OptimizeError> {
    let mut plan = None;
    db.enodes_for_eclass("WorkgroupRows", mode, |node| {
        plan = Some((node.children[0], db.value_to_base::<i64>(node.children[1]),
                     db.value_to_base::<i64>(node.children[2]), db.value_to_base::<bool>(node.children[3])));
    })?;
    let Some((source, columns, limit, scan)) = plan else { return Ok(None); };
    let mut symbol = None;
    db.enodes_for_eclass("Sym", source, |node| {
        symbol = u32::try_from(db.value_to_base::<i64>(node.children[0])).ok().map(SymbolId);
    })?;
    Ok(Some(WorkgroupRows {
        source: symbol.ok_or_else(|| invalid("row source symbol"))?,
        columns: u32::try_from(columns).map_err(|_| invalid("row column count"))?,
        limit: u32::try_from(limit).map_err(|_| invalid("row workgroup limit"))?,
        width,
        scan,
    }))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RowFold {
    pub rows: u32,
    pub columns: u32,
    pub width: u32,
    pub scan: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AtomicIndexed {
    pub map: i64,
    pub count: u32,
    pub buckets: u32,
    pub width: u32,
    pub op: AtomicOp,
}

pub(super) struct Launch {
    pub groups: u32,
    pub width: u32,
    pub traversal: Traversal,
    pub grid: Option<(u32, u32, u32)>,
}

#[derive(Clone, Copy)]
pub(super) enum Activation {
    Invocation,
    Dispatch,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum StoragePlacement {
    Private,
    Scratch,
    PrivateFixed,
}

impl StoragePlacement {
    fn constructor(self) -> &'static str {
        match self {
            Self::Private => "PrivateStorage",
            Self::Scratch => "ScratchStorage",
            Self::PrivateFixed => "PrivateFixedStorage",
        }
    }

    fn decode(db: &ReadState<'_, '_>, value: Value) -> Result<Self, OptimizeError> {
        for placement in [Self::Private, Self::Scratch, Self::PrivateFixed] {
            if db.eclass_of(placement.constructor(), RawValues(vec![]))? == Some(value) {
                return Ok(placement);
            }
        }
        Err(invalid("storage placement"))
    }
}

pub(super) enum CollectionStorage {
    Array(u32),
    Components(u32),
    Buffer,
}

#[derive(Clone, Copy)]
pub(super) enum CarryStorage {
    Value,
    View,
    Owned,
    Field(u32),
}

pub(super) enum SharedBacking {
    Fixed(u32),
    Selected([u32; 2]),
    Runtime(SymbolId, u32),
}

impl Decode<'_> {
    pub(super) fn storage_for(&self, activation: Activation) -> Result<StoragePlacement, OptimizeError> {
        let activation = match activation {
            Activation::Invocation => "InvocationStorage",
            Activation::Dispatch => "DispatchStorage",
        };
        self.graph.read(|db| {
            let scope = db
                .eclass_of(activation, RawValues(vec![]))?
                .ok_or_else(|| invalid("storage activation"))?;
            let placement = db.lookup("StorageFor", scope)?.ok_or_else(|| invalid("storage plan"))?;
            StoragePlacement::decode(&db, placement)
        })
    }

    pub(super) fn callback_storage(
        &self,
        parent: StoragePlacement,
    ) -> Result<StoragePlacement, OptimizeError> {
        self.graph.read(|db| {
            let parent = db
                .eclass_of(parent.constructor(), RawValues(vec![]))?
                .ok_or_else(|| invalid("parent storage"))?;
            let placement =
                db.lookup("CallbackStorage", parent)?.ok_or_else(|| invalid("callback storage plan"))?;
            StoragePlacement::decode(&db, placement)
        })
    }

    pub(super) fn buffered_expression_scope(&self, scope: StoragePlacement) -> Result<bool, OptimizeError> {
        self.graph.read(|db| {
            let scope = db
                .eclass_of(scope.constructor(), RawValues(vec![]))?
                .ok_or_else(|| invalid("storage scope"))?;
            Ok(db.contains("BufferedExpressionScope", scope)?)
        })
    }

    pub(super) fn branch_writes_buffer(&self, event: TermId, on_true: bool) -> Result<bool, OptimizeError> {
        self.graph.read(|db| {
            let id = db
                .eclass_of("Ev", self.event_number(event)?)?
                .ok_or_else(|| invalid("conditional event"))?;
            Ok(db.contains("BranchWritesBuffer", (id, on_true))?)
        })
    }

    pub(super) fn rectangular_depth(&self, event: TermId) -> Result<usize, OptimizeError> {
        let id = self.event_number(event)?;
        self.graph.read(|db| {
            let Some(event) = db.eclass_of("Ev", id)? else {
                return Err(invalid("rectangular map event"));
            };
            let Some(depth) = db.lookup("RectangularDepth", event)? else {
                return Err(invalid("rectangular map depth plan"));
            };
            usize::try_from(db.value_to_base::<i64>(depth)).map_err(|_| invalid("rectangular map depth"))
        })
    }

    pub(super) fn workgroup_map_size(&self, event: TermId) -> Result<u32, OptimizeError> {
        self.graph.read(|db| {
            let id = db
                .eclass_of("Ev", self.event_number(event)?)?
                .ok_or_else(|| invalid("workgroup map event"))?;
            let size =
                db.lookup("WorkgroupMapSize", id)?.ok_or_else(|| invalid("workgroup map size plan"))?;
            u32::try_from(db.value_to_base::<i64>(size)).map_err(|_| invalid("workgroup map size"))
        })
    }

    pub(super) fn collection_storage(
        &self,
        event: TermId,
        scope: StoragePlacement,
    ) -> Result<CollectionStorage, OptimizeError> {
        self.graph.read(|db| {
            let plan = self.scoped_plan(&db, "CollectionStorageFor", event, scope)?.ok_or_else(|| {
                OptimizeError::Output(format!(
                    "missing collection storage plan for {}",
                    self.dag.to_string(event)
                ))
            })?;
            for (name, storage) in [
                ("PrivateArray", CollectionStorage::Array as fn(u32) -> _),
                ("PrivateComponents", CollectionStorage::Components),
            ] {
                let mut extent = None;
                db.enodes_for_eclass(name, plan, |row| {
                    extent = Some(db.value_to_base::<i64>(row.children[0]));
                })?;
                if let Some(n) = extent {
                    return Ok(storage(
                        u32::try_from(n).map_err(|_| invalid("private collection extent"))?,
                    ));
                }
            }
            if db.eclass_of("CollectionBuffer", RawValues(vec![]))? == Some(plan) {
                return Ok(CollectionStorage::Buffer);
            }
            Err(invalid("collection storage plan"))
        })
    }

    fn scoped_plan(
        &self,
        db: &ReadState<'_, '_>,
        name: &str,
        event: TermId,
        scope: StoragePlacement,
    ) -> Result<Option<Value>, OptimizeError> {
        let id = db.eclass_of("Ev", self.event_number(event)?)?.ok_or_else(|| invalid("storage event"))?;
        let scope = db
            .eclass_of(scope.constructor(), RawValues(vec![]))?
            .ok_or_else(|| invalid("storage scope"))?;
        Ok(db.lookup(name, (id, scope))?)
    }

    pub(super) fn staged_workgroup_limit(&self, name: &str) -> Result<u32, OptimizeError> {
        self.graph.read(|db| {
            let limit = db
                .lookup("StagedWorkgroupLimit", name)?
                .ok_or_else(|| invalid("staged workgroup limit"))?;
            u32::try_from(db.value_to_base::<i64>(limit)).map_err(|_| invalid("staged workgroup limit"))
        })
    }

    pub(super) fn launch(&self, name: &str) -> Result<Launch, OptimizeError> {
        self.graph.read(|db| {
            let Some(plan) = db.lookup("EntryLaunch", name)? else {
                return Err(invalid("entry launch plan"));
            };
            let mut parts = None;
            db.enodes_for_eclass("Launch1D", plan, |node| {
                parts = Some((
                    db.value_to_base::<i64>(node.children[0]),
                    db.value_to_base::<i64>(node.children[1]),
                    node.children[2],
                ));
            })?;
            let Some((groups, width, mode)) = parts else {
                return Err(invalid("1D launch"));
            };
            let width = u32::try_from(width).map_err(|_| invalid("launch width"))?;
            let mut range_scatter = None;
            db.enodes_for_eclass("RangeScatter", mode, |node| {
                range_scatter = Some((
                    db.value_to_base::<i64>(node.children[0]),
                    db.value_to_base::<i64>(node.children[1]),
                ));
            })?;
            let traversal = if let Some((map, capacity)) = range_scatter {
                let capacity = u32::try_from(capacity).map_err(|_| invalid("scatter capacity"))?;
                Traversal::RangeScatter { map, capacity, width }
            } else if db.eclass_of("InvocationX", RawValues(vec![]))? == Some(mode) {
                Traversal::InvocationX
            } else if db.eclass_of("SerialRange", RawValues(vec![]))? == Some(mode) {
                Traversal::SerialRange
            } else if db.eclass_of("GridStride", RawValues(vec![]))? == Some(mode) {
                Traversal::GridStride(width)
            } else if db.eclass_of("WorkgroupFold", RawValues(vec![]))? == Some(mode) {
                Traversal::WorkgroupFold(width)
            } else if db.eclass_of("StagedFold", RawValues(vec![]))? == Some(mode) {
                Traversal::StagedFold(width)
            } else if db.eclass_of("WorkgroupScan", RawValues(vec![]))? == Some(mode) {
                Traversal::WorkgroupScan(width)
            } else if db.eclass_of("StagedScan", RawValues(vec![]))? == Some(mode) {
                Traversal::StagedScan(width)
            } else if let Some(plan) = atomic_indexed(&db, mode, width)? {
                Traversal::AtomicIndexed(plan)
            } else if db.eclass_of("RectangularMap", RawValues(vec![]))? == Some(mode) {
                Traversal::RectangularMap(width)
            } else if db.eclass_of("WorkgroupFilter", RawValues(vec![]))? == Some(mode) {
                Traversal::WorkgroupFilter(width)
            } else if let Some(plan) = workgroup_rows(&db, mode, width)? {
                Traversal::WorkgroupRows(plan)
            } else {
                let mut subgroup = None;
                db.enodes_for_eclass("SubgroupRows", mode, |node| {
                    subgroup = Some((
                        db.value_to_base::<i64>(node.children[0]),
                        db.value_to_base::<bool>(node.children[1]),
                    ));
                })?;
                let Some((columns, scan)) = subgroup else {
                    return Err(invalid("map traversal policy"));
                };
                Traversal::SubgroupRows(RowFold {
                    rows: u32::try_from(groups).map_err(|_| invalid("subgroup rows"))?,
                    columns: u32::try_from(columns).map_err(|_| invalid("subgroup columns"))?,
                    width,
                    scan,
                })
            };
            let grid = if let Some(value) = db.lookup("AuthoredGrid", name)? {
                let mut dims = None;
                db.enodes_for_eclass("Grid", value, |node| {
                    let dim = |i: usize| u32::try_from(db.value_to_base::<i64>(node.children[i])).ok();
                    dims = Some((dim(0), dim(1), dim(2)));
                })?;
                let Some((Some(x), Some(y), Some(z))) = dims else {
                    return Err(invalid("authored dispatch geometry"));
                };
                if [x, y, z].into_iter().any(|n| !(1..=65_535).contains(&n))
                    || x.checked_mul(y)
                        .and_then(|xy| xy.checked_mul(z))
                        .and_then(|count| count.checked_mul(width))
                        .is_none()
                {
                    return Err(OptimizeError::Unsupported(
                        "authored dispatch grid outside portable limits",
                    ));
                }
                Some((x, y, z))
            } else {
                None
            };
            Ok(Launch {
                groups: u32::try_from(groups).map_err(|_| invalid("launch group count"))?,
                width,
                traversal,
                grid,
            })
        })
    }

    pub(super) fn entry_output(&self, name: &str) -> Result<Representation, OptimizeError> {
        self.entry_output_at(name, 0)
    }

    pub(super) fn entry_output_at(&self, name: &str, slot: i64) -> Result<Representation, OptimizeError> {
        self.graph.read(|db| {
            let Some(rep) = db.lookup("EntryOutput", (name, slot))? else {
                return Err(invalid("entry output destination"));
            };
            decode(&db, rep)
        })
    }

    pub(super) fn loop_storage(
        &self,
        event: TermId,
        scope: StoragePlacement,
    ) -> Result<CarryStorage, OptimizeError> {
        self.graph.read(|db| {
            let storage = self
                .scoped_plan(&db, "ScopedCarry", event, scope)?
                .ok_or_else(|| invalid("loop storage plan"))?;
            if db.eclass_of("ValueCarry", RawValues(vec![]))? == Some(storage) {
                return Ok(CarryStorage::Value);
            }
            if db.eclass_of("ExistingViewCarry", RawValues(vec![]))? == Some(storage) {
                return Ok(CarryStorage::View);
            }
            if db.eclass_of("OwnedViewCarry", RawValues(vec![]))? == Some(storage) {
                return Ok(CarryStorage::Owned);
            }
            let mut field = None;
            db.enodes_for_eclass("FieldViewCarry", storage, |row| {
                field = u32::try_from(db.value_to_base::<i64>(row.children[0])).ok();
            })?;
            Ok(CarryStorage::Field(
                field.ok_or_else(|| invalid("loop storage field"))?,
            ))
        })
    }

    pub(super) fn fused_reduction_map(&self, name: &str) -> Result<Option<i64>, OptimizeError> {
        self.graph.read(|db| {
            Ok(db.lookup("FusedReductionMap", name)?.map(|value| db.value_to_base::<i64>(value)))
        })
    }
    pub(super) fn fused_scan_map(&self, name: &str) -> Result<Option<i64>, OptimizeError> {
        self.graph
            .read(|db| Ok(db.lookup("FusedScanMap", name)?.map(|value| db.value_to_base::<i64>(value))))
    }

    pub(super) fn fused_scan_producer(&self, name: &str) -> Result<Option<i64>, OptimizeError> {
        self.graph
            .read(|db| Ok(db.lookup("FusedScanProducer", name)?.map(|value| db.value_to_base::<i64>(value))))
    }

    pub(super) fn fused_filter_map_source(&self, event: TermId) -> Result<Option<i64>, OptimizeError> {
        let number = self.event_number(event)?;
        self.graph.read(|db| {
            let id = db.eclass_of("Ev", number)?.ok_or_else(|| invalid("filter map event"))?;
            Ok(db.lookup("FusedFilterMapSource", id)?.map(|source| db.value_to_base::<i64>(source)))
        })
    }

    pub(super) fn kernel_length_input(&self, name: &str) -> Result<Option<SymbolId>, OptimizeError> {
        self.graph.read(|db| {
            let Some(symbol) = db.lookup("KernelLengthInput", name)? else {
                return Ok(None);
            };
            let mut id = None;
            db.enodes_for_eclass("Sym", symbol, |node| {
                id = u32::try_from(db.value_to_base::<i64>(node.children[0])).ok().map(SymbolId);
            })?;
            Ok(Some(id.ok_or_else(|| invalid("kernel input symbol"))?))
        })
    }

    pub(super) fn kernel_input_lengths(&self, name: &str) -> Result<Vec<SymbolId>, OptimizeError> {
        self.graph.read(|db| {
            let Some(lengths) = db.lookup("KernelInputLengths", name)? else {
                return Ok(Vec::new());
            };
            let lengths = db.value_to_container::<SetContainer>(lengths)
                .ok_or_else(|| invalid("kernel input lengths"))?;
            let mut symbols = lengths.data.iter().map(|&symbol| {
                u32::try_from(db.value_to_base::<i64>(symbol))
                    .map(SymbolId)
                    .map_err(|_| invalid("kernel length symbol"))
            }).collect::<Result<Vec<_>, _>>()?;
            symbols.sort_unstable_by_key(|symbol| symbol.0);
            Ok(symbols)
        })
    }

    pub(super) fn executes_on_host(&self, name: &str) -> Result<bool, OptimizeError> {
        self.graph.read(|db| Ok(db.contains("ExecuteOnHost", name)?))
    }

    pub(super) fn event_has_plan(&self, event: TermId, relation: &str) -> Result<bool, OptimizeError> {
        let id = self.event_number(event)?;
        self.graph.read(|db| {
            let Some(event) = db.eclass_of("Ev", id)? else {
                return Err(invalid("layout transform producer"));
            };
            Ok(db.contains(relation, event)?)
        })
    }

    pub(super) fn stream_fold_group(&self, event: TermId) -> Result<Option<LookupSet<i64>>, OptimizeError> {
        let number = self.event_number(event)?;
        self.graph.read(|db| {
            let Some(event) = db.eclass_of("Ev", number)? else {
                return Err(invalid("streamed reduction event"));
            };
            let Some(group) = db.lookup("StreamFoldGroup", event)? else {
                return Ok(None);
            };
            let Some(group) = db.value_to_container::<SetContainer>(group) else {
                return Err(invalid("streamed reduction group"));
            };
            Ok(Some(
                group.data.iter().map(|&member| db.value_to_base::<i64>(member)).collect(),
            ))
        })
    }

    pub(super) fn conditional_backing(
        &self,
        event: TermId,
        scope: StoragePlacement,
    ) -> Result<Option<SharedBacking>, OptimizeError> {
        self.graph.read(|db| {
            let Some(plan) = self.scoped_plan(&db, "ScopedConditionalBacking", event, scope)? else {
                return Ok(None);
            };
            let number = |v| u32::try_from(db.value_to_base::<i64>(v)).ok();
            let mut result = None;
            db.enodes_for_eclass("FixedBacking", plan, |row| {
                result = number(row.children[0]).map(SharedBacking::Fixed);
            })?;
            db.enodes_for_eclass("SelectedBacking", plan, |row| {
                if let (Some(a), Some(b)) = (number(row.children[0]), number(row.children[1])) {
                    result = Some(SharedBacking::Selected([a, b]));
                }
            })?;
            let mut runtime = None;
            db.enodes_for_eclass("RuntimeBacking", plan, |row| {
                runtime = number(row.children[1]).map(|min| (row.children[0], min));
            })?;
            if let Some((symbol, min)) = runtime {
                db.enodes_for_eclass("Sym", symbol, |row| {
                    result = number(row.children[0]).map(|id| SharedBacking::Runtime(SymbolId(id), min));
                })?;
            }
            Ok(Some(result.ok_or_else(|| invalid("conditional backing plan"))?))
        })
    }

    pub(super) fn prefix_choice(&self, event: TermId) -> Result<Option<(SymbolId, bool)>, OptimizeError> {
        let id = self.event_number(event)?;
        self.graph.read(|db| {
            let Some(event) = db.eclass_of("Ev", id)? else {
                return Err(invalid("conditional prefix event"));
            };
            let Some(plan) = db.lookup("PrefixChoicePlan", event)? else {
                return Ok(None);
            };
            let mut args = None;
            db.enodes_for_eclass("ChoosePrefix", plan, |node| {
                args = Some((node.children[0], db.value_to_base::<bool>(node.children[1])));
            })?;
            let (symbol, on_true) = args.ok_or_else(|| invalid("conditional prefix plan"))?;
            let mut id = None;
            db.enodes_for_eclass("Sym", symbol, |node| {
                id = u32::try_from(db.value_to_base::<i64>(node.children[0])).ok();
            })?;
            Ok(Some((
                SymbolId(id.ok_or_else(|| invalid("conditional prefix input"))?),
                on_true,
            )))
        })
    }

    pub(super) fn borrowed_entry_output(
        &self,
        name: &str,
        slot: usize,
    ) -> Result<Option<SymbolId>, OptimizeError> {
        self.graph.read(|db| {
            let Some(symbol) = db.lookup("BorrowedEntryOutput", (name, slot as i64))? else {
                return Ok(None);
            };
            let mut id = None;
            db.enodes_for_eclass("Sym", symbol, |node| {
                id = u32::try_from(db.value_to_base::<i64>(node.children[0])).ok().map(SymbolId);
            })?;
            id.map(Some).ok_or_else(|| invalid("borrowed array input"))
        })
    }

    pub(super) fn conditional_map_inputs(
        &self,
        event: TermId,
    ) -> Result<Option<[SymbolId; 3]>, OptimizeError> {
        let ("Ev", [n]) = self.app(event)? else {
            return Err(invalid("event ID"));
        };
        let id = self.number(*n)?;
        self.graph.read(|db| {
            let Some(event) = db.eclass_of("Ev", id)? else {
                return Err(invalid("event site"));
            };
            let Some(plan) = db.lookup("SharedConditionalMap", event)? else {
                return Ok(None);
            };
            let mut args = None;
            db.enodes_for_eclass("ConditionalMapArgs", plan, |node| {
                if let [cond, yes, no] = node.children {
                    args = Some([*cond, *yes, *no]);
                }
            })?;
            let Some(args) = args else {
                return Err(invalid("conditional map inputs"));
            };
            let mut inputs = [SymbolId(0); 3];
            for (input, symbol) in inputs.iter_mut().zip(args) {
                let mut n = None;
                db.enodes_for_eclass("Sym", symbol, |node| {
                    n = u32::try_from(db.value_to_base::<i64>(node.children[0])).ok();
                })?;
                *input = SymbolId(n.ok_or_else(|| invalid("conditional map input symbol"))?);
            }
            Ok(Some(inputs))
        })
    }

    pub(super) fn output_dest(&self, event: TermId, slot: i64) -> Result<Representation, OptimizeError> {
        let ("Ev", [n]) = self.app(event)? else {
            return Err(invalid("event ID"));
        };
        let id = self.number(*n)?;
        self.graph.read(|db| {
            let Some(event) = db.eclass_of("Ev", id)? else {
                return Err(invalid("event site"));
            };
            let Some(dest) = db.lookup("OutputDest", (event, slot))? else {
                return Err(invalid("event output destination"));
            };
            let Some(rep) = db.lookup("DestRep", dest)? else {
                return Err(invalid("physical destination"));
            };
            decode(&db, rep)
        })
    }
}
