use super::{allocation_count, Dimension, Shape};
use crate::egglog::extract::invalid;
use crate::egglog::OptimizeError;
use crate::host::{BufferLen, Expr, ScalarExpr, ScalarSource, ScalarType};
use crate::host::{InitialContents, ScalarTask};
use crate::interface::lowering::AUTO_STORAGE_SET;
use crate::interface::publish::{StorageBindingDecl, StorageHost};
use crate::interface::StorageRole;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::layout::{storage_elem_stride, storage_value_type};
use crate::ssa::types::ValueRef;
use crate::types::{self, Type};
use crate::BindingRef;
use std::cell::{Cell, RefCell};

pub(super) fn bytes(count: ScalarExpr, element: &Type) -> Result<BufferLen, OptimizeError> {
    let physical = storage_value_type(element);
    let stride = storage_elem_stride(&physical)
        .ok_or_else(|| OptimizeError::Output(format!("no fixed storage stride for {physical}")))?;
    let fixed = match &count {
        ScalarExpr::U32(count) => Some(u64::from(*count)),
        ScalarExpr::I32(count) => {
            Some(u64::try_from(*count).map_err(|_| invalid("nonnegative buffer length"))?)
        }
        _ => None,
    };
    if let Some(count) = fixed {
        return Ok(BufferLen::Fixed {
            bytes: count * u64::from(stride),
        });
    }
    Ok(BufferLen::Computed {
        bytes: Expr::Multiply(
            Box::new(Expr::Scalar(count)),
            Box::new(Expr::Integer(i64::from(stride))),
        ),
    })
}

/// Assigns private storage slots for a compute stage and records their host ABI.
pub(super) struct BindingAllocator<'a> {
    stage: &'a str,
    next: &'a Cell<u32>,
    tasks: RefCell<Vec<ScalarTask>>,
    declarations: RefCell<Vec<StorageBindingDecl>>,
}

impl<'a> BindingAllocator<'a> {
    pub(super) fn new(stage: &'a str, next: &'a mut u32) -> Self {
        Self {
            stage,
            next: Cell::from_mut(next),
            tasks: RefCell::default(),
            declarations: RefCell::default(),
        }
    }

    fn allocate(
        &self,
        purpose: &str,
        element: &Type,
        length: BufferLen,
        initial_contents: InitialContents,
    ) -> Result<BindingRef, OptimizeError> {
        let binding = BindingRef::new(AUTO_STORAGE_SET, self.next.get());
        self.next.set(binding.binding.checked_add(1).ok_or_else(|| invalid("available storage binding"))?);
        self.declarations.borrow_mut().push(StorageBindingDecl {
            binding,
            role: StorageRole::Intermediate,
            elem_ty: storage_value_type(element),
            host: StorageHost {
                initial_contents,
                logical_resource: format!("{}_{purpose}_{}", self.stage, binding.binding),
                length,
            },
        });
        Ok(binding)
    }

    pub(super) fn intermediate(
        &self,
        shape: &Shape,
        element: &Type,
        contents: InitialContents,
    ) -> Result<BindingRef, OptimizeError> {
        self.allocate(
            "intermediate",
            element,
            bytes(allocation_count(shape.leaf_capacity()?), element)?,
            contents,
        )
    }

    fn scalar_slot(
        &self,
        b: &mut FuncBuilder,
        purpose: &str,
    ) -> Result<(ScalarSource, ValueRef), OptimizeError> {
        let uint = types::u32();
        let binding = self.allocate(
            purpose,
            &uint,
            bytes(ScalarExpr::U32(1), &uint)?,
            InitialContents::Zeroed,
        )?;
        let table = b.storage_view(binding, &uint, ValueRef::u32(1))?;
        Ok((
            ScalarSource::Binding {
                set: binding.set,
                binding: binding.binding,
            },
            table,
        ))
    }

    pub(super) fn dimension(
        &self,
        b: &mut FuncBuilder,
        count: ScalarExpr,
    ) -> Result<Dimension, OptimizeError> {
        if let ScalarExpr::U32(n) = count {
            return Ok(Dimension::fixed(n));
        }
        let (destination, table) = self.scalar_slot(b, "width")?;
        let device = b.read_element(table, ValueRef::u32(0), &types::u32())?;
        self.tasks.borrow_mut().push(ScalarTask {
            stage: self.stage.into(),
            destination,
            offset: 0,
            ty: ScalarType::U32,
            value: count.clone(),
            replaces_dispatch: false,
        });
        Ok(Dimension::exact(count, device))
    }

    pub(super) fn publish_count(
        &self,
        b: &mut FuncBuilder,
        count: ValueRef,
    ) -> Result<ScalarExpr, OptimizeError> {
        let (source, table) = self.scalar_slot(b, "count")?;
        let place = b.element_place(table, ValueRef::u32(0))?;
        b.store(place, count)?;
        Ok(ScalarExpr::Read {
            source,
            offset: 0,
            ty: ScalarType::U32,
        })
    }

    pub(super) fn finish(self) -> (Vec<StorageBindingDecl>, Vec<ScalarTask>) {
        (self.declarations.into_inner(), self.tasks.into_inner())
    }
}
