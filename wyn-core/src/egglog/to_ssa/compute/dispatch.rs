//! Decode generated dispatches and bind arrays that cross a dispatch boundary.
use super::super::values::ArrayPlace;
use super::memory::{view, Arrays};
use super::reduction::physical_length;
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::host::{ModuleInterface, ScalarExpr, ScalarSource, ScalarTask, ScalarType};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, ValueRef};
use crate::types::{Type, TypeName};
use crate::{BindingRef, LookupSet};
use egglog_engine::TermId;

#[derive(Clone, Copy)]
pub(super) enum Step {
    Compact {
        event: i64,
        extent: TermId,
        width: u32,
        data: TermId,
        count: TermId,
    },
    Prefix {
        carries: u32,
        roles: TermId,
        apply: TermId,
    },
    Fold {
        events: TermId,
        width: u32,
    },
    UploadValue {
        result: TermId,
        transfer: TermId,
    },
    Continue {
        width: u32,
        maps: TermId,
        extents: TermId,
    },
    Empty(TermId),
    Fields(TermId),
    HostFields(TermId),
    Region(TermId),
    Choose(TermId),
    OtherArm(TermId, usize),
    FinishChoice(TermId, usize, usize),
    Repeat(TermId),
    StartBody(TermId, usize),
    FinishRepeat(TermId, usize, usize),
    CopyBuffer(TermId),
    SelectBuffer(TermId),
    PublishBuffer(TermId),
    PublishFields(TermId),
    Body(TermId),
    Produce {
        events: TermId,
        exports: TermId,
        launch: TermId,
        extent: TermId,
    },
}

pub(super) enum DomainLength {
    Fixed(u32),
    Uploaded(BindingRef),
}

impl DomainLength {
    pub(super) fn new(
        arrays: &mut Arrays,
        module: &mut ModuleInterface,
        stage: String,
        count: ScalarExpr,
    ) -> Result<Self, OptimizeError> {
        if let ScalarExpr::U32(n) = count {
            return Ok(Self::Fixed(n));
        }
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let binding = arrays.scratch_binding(&uint, ScalarExpr::U32(1))?;
        module.scalar_tasks.push(ScalarTask {
            stage,
            destination: ScalarSource::Binding {
                set: binding.set,
                binding: binding.binding,
            },
            offset: 0,
            ty: ScalarType::U32,
            value: count,
            replaces_dispatch: false,
        });
        Ok(Self::Uploaded(binding))
    }

    pub(super) fn read(&self, builder: &mut FuncBuilder) -> Result<ValueRef, OptimizeError> {
        match *self {
            Self::Fixed(n) => Ok(ValueRef::Const(ConstantValue::U32(n))),
            Self::Uploaded(binding) => {
                let uint = Type::Constructed(TypeName::UInt(32), vec![]);
                let extent = view(builder, binding, &uint, ValueRef::Const(ConstantValue::U32(1)))?;
                ArrayPlace::Value(extent).read(builder, ValueRef::Const(ConstantValue::U32(0)), &uint)
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Length {
    BufferCapacity,
    DeviceCount,
}

pub(super) fn member_ids(src: &Decode<'_>, members: TermId) -> Result<LookupSet<TermId>, OptimizeError> {
    src.set(members)?
        .iter()
        .map(|&event| {
            let ("Eval", [id, ..]) = src.app(event)? else {
                return Err(invalid("dispatch member"));
            };
            Ok(*id)
        })
        .collect()
}

pub(super) struct Plan {
    pub launch: TermId,
    pub steps: Vec<Step>,
    pub length: Length,
}

pub(super) fn plan(src: &Decode<'_>, name: &str) -> Result<Plan, OptimizeError> {
    let plan = src.dispatch_plan(name).ok_or_else(|| invalid("selected compute plan"))?;
    let ("DispatchChain", [launch, steps, length]) = src.app(plan)? else {
        return Err(invalid("generated dispatch chain"));
    };
    let length = match src.app(*length)? {
        ("TransferDeviceCount", []) => Length::DeviceCount,
        ("TransferCapacity", []) => Length::BufferCapacity,
        _ => return Err(invalid("dispatch transfer length")),
    };
    let steps = src.vector(*steps)?.iter().map(|&step| decode_step(src, step)).collect::<Result<_, _>>()?;
    Ok(Plan {
        launch: *launch,
        steps,
        length,
    })
}

pub(super) fn decode_step(src: &Decode<'_>, step: TermId) -> Result<Step, OptimizeError> {
    match src.app(step)? {
        ("CompactDispatch", [event, extent, width, data, count]) => Ok(Step::Compact {
            event: src.number(*event)?,
            extent: *extent,
            width: src.u32(*width)?,
            data: *data,
            count: *count,
        }),
        ("PrefixDispatch", [width, roles, apply]) => Ok(Step::Prefix {
            carries: src.u32(*width)?,
            roles: *roles,
            apply: *apply,
        }),
        ("FoldDispatch", [events, width]) => Ok(Step::Fold {
            events: *events,
            width: src.u32(*width)?,
        }),
        ("ContinueDispatch", [width, maps, extents]) => Ok(Step::Continue {
            width: src.u32(*width)?,
            maps: *maps,
            extents: *extents,
        }),
        ("EmptyDispatch", _) => Ok(Step::Empty(step)),
        ("HostFields", _) => Ok(Step::HostFields(step)),
        ("WriteFields", _) => Ok(Step::Fields(step)),
        ("RegionDispatch", _) => Ok(Step::Region(step)),
        ("ChooseDispatch", _) => Ok(Step::Choose(step)),
        ("Repeat", _) => Ok(Step::Repeat(step)),
        ("CopyBuffer", _) => Ok(Step::CopyBuffer(step)),
        ("SelectBuffer", _) => Ok(Step::SelectBuffer(step)),
        ("PublishBuffer", _) => Ok(Step::PublishBuffer(step)),
        ("PublishFields", _) => Ok(Step::PublishFields(step)),
        ("BodyDispatch", [launch]) => Ok(Step::Body(*launch)),
        ("UploadDispatchValue", [result, transfer]) => Ok(Step::UploadValue {
            result: *result,
            transfer: *transfer,
        }),
        ("ProduceDispatch", [events, exports, launch, extent]) => Ok(Step::Produce {
            events: *events,
            exports: *exports,
            launch: *launch,
            extent: *extent,
        }),
        _ => Err(invalid("generated dispatch step")),
    }
}

pub(in crate::egglog) struct ArrayTransfer {
    data: BindingRef,
    count: Option<BindingRef>,
    fixed: Option<u32>,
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
            fixed: None,
            element: element.clone(),
        })
    }

    pub(super) fn with_extent(
        data: BindingRef,
        element: &Type,
        count: Option<BindingRef>,
        fixed: Option<u32>,
    ) -> Self {
        Self {
            data,
            element: element.clone(),
            count,
            fixed,
        }
    }

    pub fn live_count(&self) -> Result<BindingRef, OptimizeError> {
        self.count.ok_or_else(|| invalid("dispatch count binding"))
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
        let length = if let Some(n) = self.fixed {
            ValueRef::Const(ConstantValue::U32(n))
        } else if self.count.is_some() {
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
