//! Physical execution plan consumed by SSA emission.
mod planner;
use super::query::Query;
use super::{output_error as error, OptimizeError};
use crate::host::ResourceId;
use crate::types::Type;
use crate::{LookupMap, LookupSet};
use egglog_engine::{IntoValues, Value};
#[cfg(test)]
pub(super) use planner::prepare_reducer_states;
pub(super) use planner::Planner;
use std::num::NonZeroU32;

type Result<T> = std::result::Result<T, OptimizeError>;

#[derive(Default)]
pub(super) struct ExecutionPlan {
    dispatches: LookupMap<Value, Dispatch>,
    pub collectives: LookupMap<Value, Collective>,
    pub regions: LookupMap<Value, Vec<Step>>,
    pub host_shapes: LookupSet<Value>,
    inputs: LookupMap<Value, Vec<Value>>,
    captures: LookupMap<Value, Vec<Value>>,
    launches: LookupMap<Value, Launch>,
    workgroups: LookupMap<Value, Workgroup>,
    pub reducer_states: LookupMap<(Value, i64, usize), Type>,
    reuse: LookupMap<Value, StorageReuse>,
    pub atomic_arrays: LookupSet<Value>,
    pub observable: LookupSet<Value>,
    pub speculation: LookupSet<Value>,
    pub storage: StorageShapes,
}

pub(super) enum StorageReuse {
    Fresh,
    Input {
        name: Value,
        resource: ResourceId,
    },
    Candidates(Vec<Value>),
}

#[derive(Clone, Copy)]
pub(super) struct FlatCollection {
    pub lanes: u32,
    pub items: u32,
    pub size: u32,
}

#[derive(Default)]
pub(super) struct StorageShapes {
    pub flat: LookupMap<Value, FlatCollection>,
    pub fixed_loop: LookupSet<(Value, i64)>,
    components: LookupMap<(Value, Value), Option<Value>>,
}

impl StorageShapes {
    pub fn component(&self, initial: Value, path: Value) -> Result<Option<Value>> {
        match self.components.get(&(initial, path)) {
            Some(None) => Err(error("ambiguous ProductComponent")),
            Some(Some(value)) => Ok(Some(*value)),
            None => Ok(None),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Dispatch {
    pub groups: Option<[Value; 3]>,
    pub local_size: (u32, u32, u32),
    pub width: NonZeroU32,
    pub grid: Option<(u32, u32, u32)>,
}

#[derive(Clone, Copy)]
pub(super) enum LaunchGrouping {
    Single,
    PerElement,
    PerWorkgroup,
}

pub(super) struct Launch {
    pub extents: Vec<Value>,
    grouping: [LaunchGrouping; 2],
    minimum: [[i64; 2]; 2],
}

impl Launch {
    pub fn grouping(&self, atomic: bool) -> LaunchGrouping {
        self.grouping[usize::from(atomic)]
    }

    pub fn minimum(&self, atomic: bool, empty: bool) -> i64 {
        self.minimum[usize::from(atomic)][usize::from(empty)]
    }
}

#[derive(Clone, Copy)]
pub(super) struct ColumnScan {
    pub source: Value,
    pub width: Value,
    pub map: Value,
    pub count: Value,
}

#[derive(Clone, Copy)]
pub(super) enum KernelAlgorithm {
    Parallel,
    Compact,
    Ordered,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Workgroup {
    pub per_map_element: bool,
    pub collective: bool,
    pub scan_size: Option<u32>,
    pub map_suffix: Option<Value>,
    pub barrier_after_publish: bool,
    pub uniform_loop: bool,
    pub accumulator: bool,
}

impl ExecutionPlan {
    pub fn launch(&self, operation: Value) -> Result<&Launch> {
        self.launches.get(&operation).ok_or_else(|| error("automatic launch plan missing"))
    }

    pub fn workgroup(&self, operation: Value) -> Workgroup {
        self.workgroups.get(&operation).copied().unwrap_or_default()
    }

    pub fn inputs(&self, operation: Value) -> &[Value] {
        self.inputs.get(&operation).map_or(&[], Vec::as_slice)
    }

    pub fn captures(&self, region: Value) -> &[Value] {
        self.captures.get(&region).map_or(&[], Vec::as_slice)
    }

    pub fn storage_reuse(&self, value: Value) -> Option<&StorageReuse> {
        self.reuse.get(&value)
    }

    pub fn dispatch(&self, stage: Value) -> Result<&Dispatch> {
        let Some(dispatch) = self.dispatches.get(&stage) else {
            return Err(error("operation is outside the emitted dispatch interfaces"));
        };
        Ok(dispatch)
    }
}

impl Query<'_> {
    pub fn outer_capacity(&self, name: Value) -> Result<Option<i64>> {
        optional_i64(*self, "OuterCapacity", name)
    }

    pub fn static_count(&self, name: Value) -> Result<Option<i64>> {
        let Some(count) = self.lookup("LogicalOuterCount", name)? else {
            return Ok(None);
        };
        optional_i64(*self, "StaticIndex", count)
    }

    pub fn ranked(&self, name: Value) -> Result<bool> {
        self.contains("RankedLoopCollection", name)
    }

    pub fn initial_row(&self, name: Value) -> Result<Option<Value>> {
        self.lookup("LoopInitialRow", name)
    }

    pub fn loop_preserves_length(&self, operation: Value, slot: i64) -> Result<bool> {
        self.contains("LoopPreservesOuterLength", (operation, slot))
    }

    pub fn reducer_preserves_length(&self, reducer: Value, slot: i64) -> Result<bool> {
        self.contains("ReducerPreservesOuterLength", (reducer, slot))
    }

    pub fn column_scan(&self, operation: Value) -> Result<Option<ColumnScan>> {
        let Some(value) = self.lookup("ColumnScan", operation)? else {
            return Ok(None);
        };
        let fields = self.fields("ScanColumns", value)?;
        Ok(Some(ColumnScan {
            source: fields[0],
            width: fields[1],
            map: fields[2],
            count: fields[3],
        }))
    }

    pub fn column_load(&self, scan: Value, step: Value) -> Result<Option<usize>> {
        self.lookup("ColumnScanLoad", (scan, step))?
            .map(|value| {
                usize::try_from(self.value_to_base::<i64>(value))
                    .map_err(|_| error("invalid column scan input"))
            })
            .transpose()
    }

    pub fn algorithm(&self, operation: Value, atomic: bool) -> Result<KernelAlgorithm> {
        let value = self.required("SelectedKernelAlgorithm", (operation, atomic))?;
        let (kind, _) =
            self.application(value, &["ParallelKernel", "CompactionKernel", "OrderedKernel"])?;
        Ok(match kind {
            "ParallelKernel" => KernelAlgorithm::Parallel,
            "CompactionKernel" => KernelAlgorithm::Compact,
            "OrderedKernel" => KernelAlgorithm::Ordered,
            _ => unreachable!(),
        })
    }

    pub fn is_device(&self, operation: Value) -> Result<bool> {
        let Some(value) = self.lookup("OperationExecution", operation)? else {
            return Ok(false);
        };
        is_constructor(*self, "DeviceKernel", value)
    }

    pub fn use_subgroups(&self, operation: Value) -> Result<bool> {
        self.contains("UseNativeSubgroups", operation)
    }

    pub fn can_snapshot(&self, value: Value) -> Result<bool> {
        self.contains("CanSnapshotCopy", value)
    }

    pub fn token_binding(&self, token: Value) -> Result<(Value, i64)> {
        let value = self
            .lookup("TokenCapability", token)?
            .ok_or_else(|| error("accumulator capability has no backing"))?;
        let binding = self.fields("TokenBindingAt", value)?;
        Ok((binding[0], self.value_to_base::<i64>(binding[1])))
    }

    pub fn retry_safe(&self, reducer: Value) -> Result<bool> {
        optional_flag(*self, "RetrySafe", reducer)
    }

    pub fn native_reducer(&self, reducer: Value) -> Result<Option<super::payload::Payload>> {
        Ok(self.lookup("NativeBinaryReducer", reducer)?.map(|v| super::payload::read(self, v)))
    }

    pub fn lane_dependent(&self, function: Value) -> Result<bool> {
        optional_flag(*self, "LaneDependentFunction", function)
    }

    pub fn return_only_collection(&self, name: Value) -> Result<bool> {
        optional_flag(*self, "ReturnOnlyCollection", name)
    }

    pub fn host_input_length(&self, name: Value) -> Result<bool> {
        self.contains("HostInputLength", name)
    }

    pub fn output_copy_width(&self, function: Value) -> Result<Option<u32>> {
        self.lookup("ParallelPublicationWidth", function)?
            .map(|v| checked_u32(*self, v, "invalid output copy workgroup size"))
            .transpose()
    }
}

fn optional_i64(query: Query<'_>, table: &str, keys: impl IntoValues) -> Result<Option<i64>> {
    Ok(query.lookup(table, keys)?.map(|value| query.value_to_base::<i64>(value)))
}

fn is_constructor(query: Query<'_>, name: &str, value: Value) -> Result<bool> {
    Ok(query.enode(name, value)?.is_some())
}

fn checked_u32(query: Query<'_>, value: Value, message: &str) -> Result<u32> {
    u32::try_from(query.value_to_base::<i64>(value)).map_err(|_| error(message))
}

fn optional_flag(query: Query<'_>, function: &str, key: Value) -> Result<bool> {
    Ok(query.lookup(function, key)?.is_some_and(|v| query.value_to_base::<bool>(v)))
}

#[cfg(test)]
#[path = "execution_tests.rs"]
mod tests;

/// Scratch layout and launch policy for a multi-dispatch collective.
#[derive(Clone)]
pub(super) struct Collective {
    pub extent: Value,
    pub types: Vec<Type>,
    pub group_limit: u32,
    pub carry_width: u32,
    pub scan: bool,
    pub compact: bool,
}

#[derive(Clone)]
pub(super) struct Step {
    pub operation: Value,
    pub boundary: bool,
    pub live: LookupSet<Value>,
    pub cpu_captures: Vec<Value>,
    pub kind: StepKind,
}

#[derive(Clone)]
pub(super) enum StepKind {
    Shader,
    Branch,
    Loop,
    ScalarLoop,
    Accumulator,
    Dispatch {
        terminal: bool,
        epilogue: Option<Epilogue>,
    },
}

#[derive(Clone)]
pub(super) struct Epilogue {
    pub operation: Value,
    pub preparation: Vec<Value>,
    pub cooperative: bool,
    pub capacity: Value,
}

pub(super) fn control_regions(query: Query<'_>, operation: Value) -> Result<Vec<Value>> {
    Ok(query.controls(operation).map(|(_, child)| child).collect())
}
