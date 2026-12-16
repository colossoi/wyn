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
    storage_bytes(Expr::Scalar(count), element)
}
fn storage_bytes(count: Expr, element: &Type) -> Result<BufferLen, OptimizeError> {
    let stride = storage_elem_stride(&storage_value_type(element))
        .ok_or_else(|| invalid("storage element stride"))?;
    if let Some(n) = count.constant().map_err(|e| OptimizeError::Output(e.to_string()))? {
        let n = u64::try_from(n).map_err(|_| invalid("nonnegative buffer length"))?;
        return Ok(BufferLen::Fixed {
            bytes: n.checked_mul(stride.into()).ok_or_else(|| invalid("buffer size"))?,
        });
    }
    Ok(BufferLen::Computed {
        bytes: Expr::Multiply(Box::new(count), Box::new(Expr::Integer(stride.into()))),
    })
}

pub(super) struct DimensionSlot {
    count: ScalarExpr,
    table: StorageBindingDecl,
    index: u32,
    size: u32,
}

/// Assigns private storage slots for a compute stage and records their host ABI.
pub(super) struct BindingAllocator<'a> {
    stage: &'a str,
    partials: Option<(BindingRef, &'a Expr)>,
    dimensions: &'a RefCell<Vec<DimensionSlot>>,
    next: &'a Cell<u32>,
    tasks: RefCell<Vec<ScalarTask>>,
    declarations: RefCell<Vec<StorageBindingDecl>>,
}

impl<'a> BindingAllocator<'a> {
    pub(super) fn new(
        stage: &'a str,
        next: &'a mut u32,
        dimensions: &'a RefCell<Vec<DimensionSlot>>,
        partials: Option<(BindingRef, &'a Expr)>,
    ) -> Self {
        Self {
            stage,
            partials,
            dimensions,
            next: Cell::from_mut(next),
            tasks: RefCell::default(),
            declarations: RefCell::default(),
        }
    }

    pub(super) fn carry_totals(
        &self,
        b: &mut FuncBuilder,
        element: &Type,
    ) -> Result<Option<ValueRef>, OptimizeError> {
        let Some((binding, count)) = self.partials else {
            return Ok(None);
        };
        let fixed = count.constant().map_err(|e| OptimizeError::Output(e.to_string()))?;
        self.declarations.borrow_mut().push(StorageBindingDecl {
            binding,
            role: StorageRole::Intermediate,
            elem_ty: storage_value_type(element),
            host: StorageHost {
                initial_contents: InitialContents::Uninitialized,
                logical_resource: format!("carry_totals_{}", binding.binding),
                length: storage_bytes(count.clone(), element)?,
            },
        });
        let size = fixed.map_or(types::TypeName::SizePlaceholder, |n| {
            types::TypeName::Size(n as usize)
        });
        Ok(Some(b.input_view(
            binding,
            &types::view_array_with_size(
                &storage_value_type(element),
                Type::Constructed(size, vec![]),
                types::buffer_tag(binding),
            ),
        )?))
    }

    fn reserve(
        &self,
        purpose: &str,
        element: &Type,
        length: BufferLen,
        initial_contents: InitialContents,
    ) -> Result<StorageBindingDecl, OptimizeError> {
        let binding = BindingRef::new(AUTO_STORAGE_SET, self.next.get());
        self.next.set(binding.binding.checked_add(1).ok_or_else(|| invalid("available storage binding"))?);
        Ok(StorageBindingDecl {
            binding,
            role: StorageRole::Intermediate,
            elem_ty: storage_value_type(element),
            host: StorageHost {
                initial_contents,
                logical_resource: format!("{}_{purpose}_{}", self.stage, binding.binding),
                length,
            },
        })
    }

    pub(super) fn intermediate(
        &self,
        shape: &Shape,
        element: &Type,
        contents: InitialContents,
    ) -> Result<BindingRef, OptimizeError> {
        Ok(self.declare(self.reserve_buffer(shape.leaf_capacity()?, element, contents)?))
    }

    pub(super) fn declare(&self, decl: StorageBindingDecl) -> BindingRef {
        let binding = decl.binding;
        self.declarations.borrow_mut().push(decl);
        binding
    }

    pub(super) fn reserve_buffer(
        &self,
        capacity: ScalarExpr,
        element: &Type,
        contents: InitialContents,
    ) -> Result<StorageBindingDecl, OptimizeError> {
        self.reserve(
            "intermediate",
            element,
            bytes(allocation_count(capacity), element)?,
            contents,
        )
    }

    fn scalar_slot(
        &self,
        b: &mut FuncBuilder,
        purpose: &str,
        ty: &Type,
    ) -> Result<(ScalarSource, ValueRef), OptimizeError> {
        let binding = self.declare(self.reserve(
            purpose,
            ty,
            bytes(ScalarExpr::U32(1), ty)?,
            InitialContents::Zeroed,
        )?);
        let table = b.storage_view(binding, ty, ValueRef::u32(1))?;
        Ok((binding.into(), table))
    }

    pub(super) fn upload_scalar(
        &self,
        b: &mut FuncBuilder,
        value: (ScalarExpr, ScalarType),
    ) -> Result<ValueRef, OptimizeError> {
        let ty = match value.1 {
            ScalarType::I32 => types::i32(),
            ScalarType::U32 => types::u32(),
            ScalarType::Bool => types::bool_type(),
            ScalarType::F32 => types::f32(),
        };
        self.upload(b, &ty, value)
    }

    pub(super) fn upload(
        &self,
        b: &mut FuncBuilder,
        ty: &Type,
        (value, scalar): (ScalarExpr, ScalarType),
    ) -> Result<ValueRef, OptimizeError> {
        let (destination, table) = self.scalar_slot(b, "capture", ty)?;
        self.tasks.borrow_mut().push(ScalarTask {
            stage: self.stage.into(),
            destination,
            offset: 0,
            ty: scalar,
            value,
            replaces_dispatch: false,
        });
        Ok(b.read_element(table, ValueRef::u32(0), ty)?)
    }

    // All stages of a dispatch share a table of logical input extents.
    // The host writes each distinct extent once, before its first use.
    pub(super) fn input_dimension(
        &self,
        b: &mut FuncBuilder,
        count: ScalarExpr,
        slots: usize,
    ) -> Result<Dimension, OptimizeError> {
        if let ScalarExpr::U32(n) = count {
            return Ok(Dimension::fixed(n));
        }
        let mut dimensions = self.dimensions.borrow_mut();
        let slot = if let Some(slot) = dimensions.iter().find(|slot| slot.count == count) {
            slot
        } else {
            let size = u32::try_from(slots.max(1)).map_err(|_| invalid("input dimensions"))?;
            let (decl, index) = match dimensions.iter().rev().find(|slot| slot.size > 1) {
                Some(slot) if size > 1 && slot.index + 1 < slot.size => {
                    (slot.table.clone(), slot.index + 1)
                }
                _ => (
                    self.reserve(
                        "dimensions",
                        &types::u32(),
                        bytes(ScalarExpr::U32(size), &types::u32())?,
                        InitialContents::Zeroed,
                    )?,
                    0,
                ),
            };
            let offset = index.checked_mul(4).ok_or_else(|| invalid("dimension offset"))?;
            let (value, ty) = match &count {
                ScalarExpr::Apply { op, args, .. }
                    if op == "to-u32" && matches!(args.as_slice(), [ScalarExpr::BufferLength { .. }]) =>
                {
                    (args[0].clone(), ScalarType::I32)
                }
                _ => (count.clone(), ScalarType::U32),
            };
            self.tasks.borrow_mut().push(ScalarTask {
                stage: self.stage.into(),
                destination: decl.binding.into(),
                offset,
                ty,
                value,
                replaces_dispatch: false,
            });
            dimensions.push(DimensionSlot {
                count: count.clone(),
                table: decl,
                index,
                size,
            });
            dimensions.last().ok_or_else(|| invalid("dimension slot"))?
        };
        let binding = slot.table.binding;
        if !self.declarations.borrow().iter().any(|d| d.binding == binding) {
            self.declarations.borrow_mut().push(slot.table.clone());
        }
        let table = b.storage_view(binding, &types::u32(), ValueRef::u32(slot.size))?;
        let value = b.read_element(table, ValueRef::u32(slot.index), &types::u32())?;
        Ok(Dimension::exact(count, value))
    }

    pub(super) fn dimension(
        &self,
        b: &mut FuncBuilder,
        count: ScalarExpr,
    ) -> Result<Dimension, OptimizeError> {
        self.input_dimension(b, count, 0)
    }

    pub(super) fn publish_count(
        &self,
        b: &mut FuncBuilder,
        count: ValueRef,
    ) -> Result<ScalarExpr, OptimizeError> {
        let (source, table) = self.scalar_slot(b, "count", &types::u32())?;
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
