use super::super::values::{element_place, read_element, store};
use super::{allocation_count, Dimension, Shape};
use crate::egglog::extract::invalid;
use crate::egglog::OptimizeError;
use crate::host::{BufferLen, Expr, ScalarExpr, ScalarSource, ScalarType};
use crate::host::{InitialContents, ScalarTask};
use crate::interface::lowering::AUTO_STORAGE_SET;
use crate::interface::publish::{StorageBindingDecl, StorageHost};
use crate::interface::StorageRole;
use crate::op::{OpTag, PureViewSource};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::layout::{storage_elem_stride, storage_value_type};
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{self, Type, TypeName};
use crate::BindingRef;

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

pub(in crate::egglog) fn view(
    builder: &mut FuncBuilder,
    binding: BindingRef,
    element: &Type,
    length: ValueRef,
) -> Result<ValueRef, OptimizeError> {
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::StorageView(PureViewSource::Storage(binding)),
                operands: vec![ValueRef::Const(ConstantValue::U32(0)), length],
            },
            types::view_array_with_size(
                &storage_value_type(element),
                match length {
                    ValueRef::Const(ConstantValue::U32(n)) => {
                        Type::Constructed(TypeName::Size(n as usize), vec![])
                    }
                    _ => Type::Constructed(TypeName::SizePlaceholder, vec![]),
                },
                types::buffer_tag(binding),
            ),
        )?
        .into())
}

/// Assigns private storage slots for a compute stage and records their host ABI.
pub(super) struct BindingAllocator<'a> {
    stage: &'a str,
    next: &'a mut u32,
    tasks: &'a mut Vec<ScalarTask>,
    declarations: Vec<StorageBindingDecl>,
}

impl<'a> BindingAllocator<'a> {
    pub(super) fn new(stage: &'a str, next: &'a mut u32, tasks: &'a mut Vec<ScalarTask>) -> Self {
        Self {
            stage,
            next,
            tasks,
            declarations: Vec::new(),
        }
    }

    fn allocate(
        &mut self,
        purpose: &str,
        element: &Type,
        length: BufferLen,
    ) -> Result<BindingRef, OptimizeError> {
        let binding = BindingRef::new(AUTO_STORAGE_SET, *self.next);
        *self.next = self.next.checked_add(1).ok_or_else(|| invalid("available storage binding"))?;
        self.declarations.push(StorageBindingDecl {
            binding,
            role: StorageRole::Intermediate,
            elem_ty: storage_value_type(element),
            host: StorageHost {
                initial_contents: InitialContents::Zeroed,
                logical_resource: format!("{}_{purpose}_{}", self.stage, binding.binding),
                length,
            },
        });
        Ok(binding)
    }

    pub(super) fn intermediate(
        &mut self,
        shape: &Shape,
        element: &Type,
    ) -> Result<BindingRef, OptimizeError> {
        self.allocate(
            "intermediate",
            element,
            bytes(allocation_count(shape.leaf_capacity()?), element)?,
        )
    }

    fn scalar_slot(
        &mut self,
        b: &mut FuncBuilder,
        purpose: &str,
    ) -> Result<(ScalarSource, ValueRef), OptimizeError> {
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let binding = self.allocate(purpose, &uint, bytes(ScalarExpr::U32(1), &uint)?)?;
        let table = view(b, binding, &uint, ValueRef::Const(ConstantValue::U32(1)))?;
        Ok((
            ScalarSource::Binding {
                set: binding.set,
                binding: binding.binding,
            },
            table,
        ))
    }

    pub(super) fn dimension(
        &mut self,
        b: &mut FuncBuilder,
        count: ScalarExpr,
    ) -> Result<Dimension, OptimizeError> {
        if let ScalarExpr::U32(n) = count {
            return Ok(Dimension::fixed(n));
        }
        let (destination, table) = self.scalar_slot(b, "width")?;
        let device = read_element(
            b,
            table,
            ValueRef::Const(ConstantValue::U32(0)),
            &Type::Constructed(TypeName::UInt(32), vec![]),
        )?;
        self.tasks.push(ScalarTask {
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
        &mut self,
        b: &mut FuncBuilder,
        count: ValueRef,
    ) -> Result<ScalarExpr, OptimizeError> {
        let (source, table) = self.scalar_slot(b, "count")?;
        let place = element_place(b, table, ValueRef::Const(ConstantValue::U32(0)))?;
        store(b, place, count)?;
        Ok(ScalarExpr::Read {
            source,
            offset: 0,
            ty: ScalarType::U32,
        })
    }

    pub(super) fn into_declarations(self) -> Vec<StorageBindingDecl> {
        self.declarations
    }
}
