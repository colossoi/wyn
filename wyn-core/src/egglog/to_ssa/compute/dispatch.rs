//! Decode generated dispatches and bind arrays that cross a dispatch boundary.
use super::super::values::ArrayPlace;
use super::memory::{view, Arrays};
use super::reduction::physical_length;
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::host::ScalarExpr;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, ValueRef};
use crate::types::{Type, TypeName};
use crate::BindingRef;
use egglog_engine::TermId;

#[derive(Clone, Copy)]
pub(super) enum Step {
    Compact {
        event: i64,
        extent: TermId,
        width: u32,
    },
    ScanChunks(u32),
    ScanCarries(u32),
    Fold(u32),
    Continue {
        width: u32,
        maps: TermId,
        extents: TermId,
    },
    Region(TermId),
    Repeat(TermId),
    CopyBuffer(TermId),
    SelectBuffer(TermId),
    PublishBuffer(TermId),
    Body(TermId),
    Produce {
        events: TermId,
        exports: TermId,
        launch: TermId,
        extent: TermId,
    },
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
    let Some(plan) = src.dispatch_plan(name) else {
        return Ok(None);
    };
    let ("DispatchChain", [steps, length]) = src.app(plan)? else {
        return Err(invalid("generated dispatch chain"));
    };
    let length = match src.app(*length)? {
        ("TransferDeviceCount", []) => Length::DeviceCount,
        ("TransferCapacity", []) => Length::BufferCapacity,
        _ => return Err(invalid("dispatch transfer length")),
    };
    let steps = src.vector(*steps)?.iter().map(|&step| decode_step(src, step)).collect::<Result<_, _>>()?;
    Ok(Some(Plan { steps, length }))
}

pub(super) fn decode_step(src: &Decode<'_>, step: TermId) -> Result<Step, OptimizeError> {
    match src.app(step)? {
        ("CompactDispatch", [event, extent, width]) => Ok(Step::Compact {
            event: src.number(*event)?,
            extent: *extent,
            width: src.u32(*width)?,
        }),
        ("ScanChunksDispatch", [width]) => Ok(Step::ScanChunks(src.u32(*width)?)),
        ("FoldDispatch", [width]) => Ok(Step::Fold(src.u32(*width)?)),
        ("ScanCarriesDispatch", [width]) => Ok(Step::ScanCarries(src.u32(*width)?)),
        ("ContinueDispatch", [width, maps, extents]) => Ok(Step::Continue {
            width: src.u32(*width)?,
            maps: *maps,
            extents: *extents,
        }),
        ("RegionDispatch", _) => Ok(Step::Region(step)),
        ("Repeat", _) => Ok(Step::Repeat(step)),
        ("CopyBuffer", _) => Ok(Step::CopyBuffer(step)),
        ("SelectBuffer", _) => Ok(Step::SelectBuffer(step)),
        ("PublishBuffer", _) => Ok(Step::PublishBuffer(step)),
        ("BodyDispatch", [launch]) => Ok(Step::Body(*launch)),
        ("ProduceDispatch", [events, exports, launch, extent]) => Ok(Step::Produce {
            events: *events,
            exports: *exports,
            launch: *launch,
            extent: *extent,
        }),
        _ => Err(invalid("generated dispatch step")),
    }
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
        Self::bind(arrays, element, data, length)
    }

    pub fn bind(
        arrays: &mut Arrays,
        element: &Type,
        data: BindingRef,
        length: Length,
    ) -> Result<Self, OptimizeError> {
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
