//! Decode generated dispatches and bind arrays that cross a dispatch boundary.
use super::super::values::ArrayPlace;
use super::memory::{Arrays, view};
use super::reduction::physical_length;
use crate::BindingRef;
use crate::egglog::OptimizeError;
use crate::egglog::extract::{Decode, invalid};
use crate::host::ScalarExpr;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, ValueRef};
use crate::types::{Type, TypeName};
use egglog_engine::sort::VecContainer;
use egglog_engine::{Core, RawValues, Read, ReadState, Value};

#[derive(Clone, Copy)]
pub(super) enum Step {
    Compact {
        event: i64,
        capacity: u32,
        width: u32,
    },
    ScanChunks(u32),
    ScanCarries(u32),
}

#[derive(Clone, Copy)]
pub(super) enum Length {
    BufferCapacity,
    DeviceCount,
}

pub(super) struct Plan {
    pub steps: Vec<Step>,
    pub length: Length,
}

pub(super) fn plan(src: &Decode<'_>, name: &str) -> Result<Option<Plan>, OptimizeError> {
    src.graph.read(|db| {
        let Some(plan) = db.lookup("EntryDispatches", name)? else {
            return Ok(None);
        };
        let mut chain = None;
        db.enodes_for_eclass("DispatchChain", plan, |node| {
            chain = Some((node.children[0], node.children[1]));
        })?;
        let Some((steps, length)) = chain else {
            return Err(invalid("generated dispatch chain"));
        };
        let length = if db.eclass_of("TransferDeviceCount", RawValues(vec![]))? == Some(length) {
            Length::DeviceCount
        } else if db.eclass_of("TransferCapacity", RawValues(vec![]))? == Some(length) {
            Length::BufferCapacity
        } else {
            return Err(invalid("dispatch transfer length"));
        };
        let Some(steps) = db.value_to_container::<VecContainer>(steps) else {
            return Err(invalid("generated dispatch steps"));
        };
        let steps = steps.data.iter().map(|&step| decode_step(&db, step)).collect::<Result<_, _>>()?;
        Ok(Some(Plan { steps, length }))
    })
}

fn decode_step(db: &ReadState<'_, '_>, step: Value) -> Result<Step, OptimizeError> {
    let mut compact = None;
    db.enodes_for_eclass("CompactDispatch", step, |node| {
        compact = Some((
            db.value_to_base::<i64>(node.children[0]),
            positive_u32(db, node.children[1], "compaction capacity"),
            positive_u32(db, node.children[2], "compaction width"),
        ));
    })?;
    if let Some((event, capacity, width)) = compact {
        return Ok(Step::Compact {
            event,
            capacity: capacity?,
            width: width?,
        });
    }
    let mut scan = None;
    db.enodes_for_eclass("ScanChunksDispatch", step, |node| {
        scan = Some(positive_u32(db, node.children[0], "scan width").map(Step::ScanChunks));
    })?;
    db.enodes_for_eclass("ScanCarriesDispatch", step, |node| {
        scan = Some(positive_u32(db, node.children[0], "scan width").map(Step::ScanCarries));
    })?;
    let Some(scan) = scan else {
        return Err(invalid("generated dispatch step"));
    };
    scan
}

fn positive_u32(db: &ReadState<'_, '_>, value: Value, label: &'static str) -> Result<u32, OptimizeError> {
    u32::try_from(db.value_to_base::<i64>(value)).map_err(|_| invalid(label))
}

pub(super) struct ArrayTransfer {
    data: BindingRef,
    count: Option<BindingRef>,
    element: Type,
}

impl ArrayTransfer {
    pub fn allocate(
        arrays: &mut Arrays,
        element: &Type,
        capacity: ScalarExpr,
        length: Length,
    ) -> Result<Self, OptimizeError> {
        let data = arrays.scratch_binding(element, capacity)?;
        let count = match length {
            Length::BufferCapacity => None,
            Length::DeviceCount => Some(arrays.scratch_binding(&uint(), ScalarExpr::U32(1))?),
        };
        Ok(Self {
            data,
            count,
            element: element.clone(),
        })
    }

    pub fn binding(&self) -> BindingRef {
        self.data
    }

    pub fn output(&self, builder: &mut FuncBuilder, capacity: ValueRef) -> Result<ValueRef, OptimizeError> {
        view(builder, self.data, &self.element, capacity)
    }

    pub fn count_place(&self, builder: &mut FuncBuilder) -> Result<ArrayPlace, OptimizeError> {
        let Some(count) = self.count else {
            return Err(invalid("dispatch device count buffer"));
        };
        let one = ValueRef::Const(ConstantValue::U32(1));
        Ok(ArrayPlace::Value(view(builder, count, &uint(), one)?))
    }

    pub fn input(&self, builder: &mut FuncBuilder) -> Result<ValueRef, OptimizeError> {
        let length = if self.count.is_some() {
            let zero = ValueRef::Const(ConstantValue::U32(0));
            self.count_place(builder)?.read(builder, zero, &uint())?
        } else {
            physical_length(builder, self.data)?
        };
        view(builder, self.data, &self.element, length)
    }
}

fn uint() -> Type {
    Type::Constructed(TypeName::UInt(32), vec![])
}
