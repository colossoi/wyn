use super::{BuilderError, FuncBuilder};
use crate::builtins::catalog;
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{self, Type, TypeName};

impl FuncBuilder {
    pub(crate) fn binary(
        &mut self,
        op: BinaryOperator,
        left: ValueRef,
        right: ValueRef,
        ty: &Type,
    ) -> Result<ValueRef, BuilderError> {
        Ok(self
            .push_inst(
                InstKind::Op {
                    tag: OpTag::BinOp(op),
                    operands: vec![left, right],
                },
                ty.clone(),
            )?
            .into())
    }

    pub(crate) fn integer_cast(&mut self, value: ValueRef, ty: &Type) -> Result<ValueRef, BuilderError> {
        let actual = self.func().value_ref_type(value);
        if &actual == ty {
            return Ok(value);
        }
        match (value, ty) {
            (ValueRef::Const(ConstantValue::I32(n)), Type::Constructed(TypeName::UInt(32), _)) => {
                return Ok(ValueRef::Const(ConstantValue::U32(n as u32)));
            }
            (ValueRef::Const(ConstantValue::U32(n)), Type::Constructed(TypeName::Int(32), _)) => {
                return Ok(ValueRef::Const(ConstantValue::I32(n as i32)));
            }
            _ => {}
        }
        let (Type::Constructed(from, _), Type::Constructed(to, _)) = (&actual, ty) else {
            return Err(BuilderError::InvalidOperand("expected integer conversion".into()));
        };
        let id = catalog()
            .conversion(to, from)
            .ok_or_else(|| BuilderError::InvalidOperand("expected integer conversion".into()))?;
        Ok(self
            .push_inst(
                InstKind::Op {
                    tag: OpTag::Intrinsic { id, overload_idx: 0 },
                    operands: vec![value],
                },
                ty.clone(),
            )?
            .into())
    }

    pub(crate) fn extent_u32(&mut self, mut value: ValueRef) -> Result<ValueRef, BuilderError> {
        if self.func().value_ref_type(value) == types::i32() {
            let zero = ValueRef::Const(ConstantValue::I32(0));
            let positive = self.binary(BinaryOperator::Greater, value, zero, &types::bool_type())?;
            value = self.push_inst(InstKind::select(zero, value, positive), types::i32())?.into();
        }
        self.integer_cast(value, &types::u32())
    }

    pub(crate) fn tuple(&mut self, operands: Vec<ValueRef>, ty: Type) -> Result<ValueRef, BuilderError> {
        Ok(self
            .push_inst(
                InstKind::Op {
                    tag: OpTag::Tuple,
                    operands,
                },
                ty,
            )?
            .into())
    }

    pub(crate) fn pack(&mut self, values: Vec<ValueRef>) -> Result<ValueRef, BuilderError> {
        if let [value] = values.as_slice() {
            return Ok(*value);
        }
        let ty = types::tuple(values.iter().map(|v| self.func().value_ref_type(*v)).collect());
        self.tuple(values, ty)
    }

    /// Reuse the original operand, including its layout, for a known projection.
    pub(super) fn constructor_element(
        &self,
        value: ValueRef,
        index: ValueRef,
        ty: &Type,
    ) -> Option<ValueRef> {
        let i = match index.as_const()? {
            ConstantValue::U32(n) => n as usize,
            ConstantValue::I32(n) => usize::try_from(n).ok()?,
            _ => return None,
        };
        let func = self.func();
        let def = func.inst_of_value(value.as_ssa()?)?;
        let InstKind::Op {
            tag: OpTag::Tuple | OpTag::ArrayLit,
            operands,
        } = &func.insts[def].data
        else {
            return None;
        };
        let &field = operands.get(i)?;
        (&func.value_ref_type(field) == ty).then_some(field)
    }

    pub(crate) fn project_field(
        &mut self,
        value: ValueRef,
        index: u32,
        ty: &Type,
    ) -> Result<ValueRef, BuilderError> {
        if let Some(field) = self.constructor_element(value, ValueRef::u32(index), ty) {
            return Ok(field);
        }
        Ok(self
            .push_inst(
                InstKind::Op {
                    tag: OpTag::Project { index },
                    operands: vec![value],
                },
                ty.clone(),
            )?
            .into())
    }

    pub(crate) fn field_path(
        &mut self,
        mut value: ValueRef,
        path: &[usize],
    ) -> Result<ValueRef, BuilderError> {
        for &index in path {
            value = self.field(value, index)?;
        }
        Ok(value)
    }

    pub(crate) fn field(&mut self, value: ValueRef, i: usize) -> Result<ValueRef, BuilderError> {
        let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) =
            self.func().value_ref_type(value)
        else {
            return Err(BuilderError::InvalidOperand("expected product field".into()));
        };
        let ty = fields
            .get(i)
            .ok_or_else(|| BuilderError::InvalidOperand("expected product field index".into()))?;
        self.project_field(value, i as u32, ty)
    }
}
