//! Resolve the capacities of shader arrays to host expressions and allocate their storage.
use crate::builtins::catalog;
use crate::egglog::extract::invalid;
use crate::egglog::OptimizeError;
use crate::host::{BufferLen, Expr, ScalarExpr, ScalarSource, ScalarType};
use crate::interface::lowering::AUTO_STORAGE_SET;
use crate::interface::publish::{EntryInput, StorageBindingDecl, StorageHost};
use crate::interface::{StorageLayout, StorageRole};
use crate::op::{BinaryOperator, OpTag, PureViewSource};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::ir::ValueDef;
use crate::ssa::layout::{block_layout, storage_elem_stride, storage_value_type, type_byte_size};
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{BindingRef, LookupMap};
use egglog_engine::TermId;

pub(in crate::egglog) struct Arrays {
    pub inputs: Vec<EntryInput>,
    pub outputs: LookupMap<TermId, BindingRef>,
    pub capacities: LookupMap<BindingRef, ScalarExpr>,
    pub scratch: Vec<StorageBindingDecl>,
    pub next: u32,
}

pub(super) fn bytes(count: ScalarExpr, element: &Type) -> Result<BufferLen, OptimizeError> {
    let stride = storage_elem_stride(element).ok_or_else(|| invalid("storage element stride"))?;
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
            types::view_array_of(element, types::buffer_tag(binding)),
        )?
        .into())
}

impl Arrays {
    pub(in crate::egglog) fn allocate(
        &mut self,
        builder: &mut FuncBuilder,
        event: TermId,
        elem: &Type,
        len: ValueRef,
    ) -> Result<ValueRef, OptimizeError> {
        let count = self.scalar(builder, len)?;
        let binding = if let Some(&output) = self.outputs.get(&event) {
            output
        } else {
            let binding = BindingRef::new(AUTO_STORAGE_SET, self.next);
            self.next = self.next.checked_add(1).ok_or_else(|| invalid("available storage binding"))?;
            self.scratch.push(StorageBindingDecl {
                binding,
                role: StorageRole::Intermediate,
                elem_ty: elem.clone(),
                host: StorageHost {
                    logical_resource: format!("scratch_{}_{}", binding.set, binding.binding),
                    length: bytes(count.clone(), elem)?,
                },
            });
            binding
        };
        self.capacities.insert(binding, count);
        view(builder, binding, elem, len)
    }

    pub(super) fn capacity(
        &self,
        binding: BindingRef,
        element: &Type,
    ) -> Result<ScalarExpr, OptimizeError> {
        if let Some(value) = self.capacities.get(&binding) {
            return Ok(value.clone());
        }
        let stride = storage_elem_stride(element).ok_or_else(|| invalid("source element stride"))?;
        Ok(ScalarExpr::BufferLength {
            source: ScalarSource::Binding {
                set: binding.set,
                binding: binding.binding,
            },
            stride,
        })
    }

    fn scalar(&self, b: &FuncBuilder, v: ValueRef) -> Result<ScalarExpr, OptimizeError> {
        let id = match v {
            ValueRef::Const(c) => {
                return Ok(match c {
                    ConstantValue::I32(n) => ScalarExpr::I32(n),
                    ConstantValue::U32(n) => ScalarExpr::U32(n),
                    ConstantValue::F32(n) => ScalarExpr::F32(n),
                    ConstantValue::Bool(n) => ScalarExpr::Bool(n),
                })
            }
            ValueRef::Ssa(id) => id,
        };
        if let Some((binding, offset, ty)) = self.parameter(b, v)? {
            return Ok(ScalarExpr::Parameter {
                source: ScalarSource::Binding {
                    set: binding.set,
                    binding: binding.binding,
                },
                offset,
                ty: scalar_type(&ty)?,
            });
        }
        let ValueDef::Inst { inst } = b.func().values[id].def else {
            return Err(invalid("host-visible array extent"));
        };
        let InstKind::Op { tag, operands } = &b.func().insts[inst].data else {
            return Err(invalid("host array extent instruction"));
        };
        let t = b.func().value_ref_type(v);
        let op = match (tag, operands.as_slice()) {
            (OpTag::Project { index: 2 }, [range]) => {
                if let Some((OpTag::ArrayRange { .. }, args)) = operation(b, *range) {
                    return self.scalar(b, args[1]);
                }
                return Err(invalid("range extent"));
            }
            (OpTag::StorageViewLen, [arr]) => return self.view_capacity(b, *arr),
            (OpTag::Intrinsic { id, .. }, [arr]) if *id == catalog().known().length => {
                return self.view_capacity(b, *arr)
            }
            (OpTag::Intrinsic { id, .. }, [arg]) => {
                let source = b.func().value_ref_type(*arg);
                if let (Type::Constructed(to, _), Type::Constructed(from, _)) = (&t, &source) {
                    if catalog().conversion(to, from) == Some(*id) {
                        match to {
                            TypeName::Int(32) => "to-i32",
                            TypeName::UInt(32) => "to-u32",
                            TypeName::Float(32) => "to-f32",
                            _ => return Err(invalid("host conversion")),
                        }
                    } else {
                        return Err(OptimizeError::Output(format!(
                            "unsupported host extent intrinsic {id:?}"
                        )));
                    }
                } else {
                    return Err(invalid("host scalar conversion"));
                }
            }
            (OpTag::BinOp(op), _) => match op {
                BinaryOperator::Add => "add",
                BinaryOperator::Subtract => "sub",
                BinaryOperator::Multiply => "mul",
                BinaryOperator::Divide => "div",
                BinaryOperator::Remainder => "rem",
                _ => return Err(invalid("host extent arithmetic")),
            },
            _ => {
                return Err(OptimizeError::Output(format!(
                    "unsupported host extent operation {tag:?}"
                )))
            }
        };
        let ty = scalar_type(&b.func().value_ref_type(operands[0]))?;
        let args = operands.iter().map(|v| self.scalar(b, *v)).collect::<Result<Vec<_>, _>>()?;
        Ok(ScalarExpr::Apply {
            op: op.into(),
            ty,
            args,
        })
    }

    fn view_capacity(&self, b: &FuncBuilder, arr: ValueRef) -> Result<ScalarExpr, OptimizeError> {
        let ty = b.func().value_ref_type(arr);
        if let Some(Type::Constructed(TypeName::Size(n), _)) = ty.array_size() {
            return Ok(ScalarExpr::U32(*n as u32));
        }
        let binding = types::array_view_buffer(&ty).ok_or_else(|| invalid("host-visible array backing"))?;
        self.capacity(binding, ty.elem_type().ok_or_else(|| invalid("array element"))?)
    }

    fn parameter(
        &self,
        b: &FuncBuilder,
        v: ValueRef,
    ) -> Result<Option<(BindingRef, u32, Type)>, OptimizeError> {
        let ValueRef::Ssa(id) = v else {
            return Ok(None);
        };
        match b.func().values[id].def {
            ValueDef::FunctionParam { index } => Ok(self.inputs[index]
                .uniform_binding()
                .map(|binding| (binding, 0, self.inputs[index].ty.clone()))),
            ValueDef::Inst { inst } => {
                let InstKind::Op {
                    tag: OpTag::Project { index },
                    operands,
                } = &b.func().insts[inst].data
                else {
                    return Ok(None);
                };
                let Some((binding, offset, parent)) = self.parameter(b, operands[0])? else {
                    return Ok(None);
                };
                let ty = b.func().value_ref_type(v);
                let extra = if parent.is_vec() {
                    *index * type_byte_size(&ty).ok_or_else(|| invalid("vector lane size"))?
                } else {
                    let layout = block_layout(&storage_value_type(&parent), StorageLayout::Std140)
                        .ok_or_else(|| invalid("uniform layout"))?;
                    *layout.member_offsets.get(*index as usize).ok_or_else(|| invalid("uniform field"))?
                };
                Ok(Some((binding, offset + extra, ty)))
            }
            _ => Ok(None),
        }
    }
}

fn operation(b: &FuncBuilder, v: ValueRef) -> Option<(&OpTag<BindingRef, crate::FunctionId>, &[ValueRef])> {
    let ValueRef::Ssa(id) = v else {
        return None;
    };
    let ValueDef::Inst { inst } = b.func().values[id].def else {
        return None;
    };
    let InstKind::Op { tag, operands } = &b.func().insts[inst].data else {
        return None;
    };
    Some((tag, operands))
}

fn scalar_type(ty: &Type) -> Result<ScalarType, OptimizeError> {
    match ty {
        Type::Constructed(TypeName::Int(32), _) => Ok(ScalarType::I32),
        Type::Constructed(TypeName::UInt(32), _) => Ok(ScalarType::U32),
        Type::Constructed(TypeName::Float(32), _) => Ok(ScalarType::F32),
        Type::Constructed(TypeName::Bool, _) => Ok(ScalarType::Bool),
        _ => Err(invalid("host scalar extent type")),
    }
}
