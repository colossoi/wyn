//! Primitive GPUMem operands. Buffer indices use the shader ABI's u32 address space.
use super::{invalid, Result};
use crate::builtins::catalog;
use crate::gpumem::{PrimExp, VName};
use crate::op::primitive::{
    BinOp, CmpOp, ConvOp, FloatType, FloatValue, IntType, IntValue, PrimType, PrimValue, UnOp,
};
use crate::op::{BinaryOperator, OpTag, UnaryOperator};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{self, Type, TypeName};
use crate::{BindingRef, FunctionId};

pub(in crate::gpumem) fn ty(p: PrimType) -> Type {
    match p {
        PrimType::Packed { bytes } => {
            types::sized_array(bytes as usize, Type::Constructed(TypeName::UInt(8), vec![]))
        }
        PrimType::Unit => types::unit(),
        PrimType::Bool => types::bool_type(),
        PrimType::Int(IntType::I64) => types::u32(),
        PrimType::Int(i) => Type::Constructed(
            TypeName::Int(match i {
                IntType::I8 => 8,
                IntType::I16 => 16,
                _ => 32,
            }),
            vec![],
        ),
        PrimType::Float(f) => Type::Constructed(
            TypeName::Float(match f {
                FloatType::F16 => 16,
                FloatType::F32 => 32,
                FloatType::F64 => 64,
            }),
            vec![],
        ),
    }
}
pub(super) fn emit(
    b: &mut FuncBuilder,
    tag: OpTag<BindingRef, FunctionId>,
    operands: Vec<ValueRef>,
    ty: Type,
) -> Result<ValueRef> {
    Ok(b.push_inst(InstKind::Op { tag, operands }, ty)?.into())
}
pub(super) fn literal(b: &mut FuncBuilder, x: PrimValue) -> Result<ValueRef> {
    Ok(ValueRef::Const(match x {
        PrimValue::Int(IntValue::I32(n)) => ConstantValue::I32(n),
        PrimValue::Int(IntValue::I64(n)) => ConstantValue::U32(n as u32),
        PrimValue::Int(IntValue::I8(n)) => return emit(b, OpTag::Int(n.to_string()), vec![], ty(x.ty())),
        PrimValue::Int(IntValue::I16(n)) => return emit(b, OpTag::Int(n.to_string()), vec![], ty(x.ty())),
        PrimValue::Float(FloatValue::F32(n)) => ConstantValue::F32(n),
        PrimValue::Float(FloatValue::F64(n)) => {
            return emit(b, OpTag::Float(f64::from_bits(n).to_string()), vec![], ty(x.ty()))
        }
        PrimValue::Float(FloatValue::F16(n)) => {
            return emit(
                b,
                OpTag::Float(half::f16::from_bits(n).to_f32().to_string()),
                vec![],
                ty(x.ty()),
            )
        }
        PrimValue::Bool(v) => ConstantValue::Bool(v),
        PrimValue::Unit => return emit(b, OpTag::Unit, vec![], types::unit()),
    }))
}
pub(super) fn cast(b: &mut FuncBuilder, v: ValueRef, target: &Type) -> Result<ValueRef> {
    let from = b.func().value_ref_type(v);
    if &from == target {
        return Ok(v);
    }
    if matches!(
        (&from, target),
        (
            Type::Constructed(TypeName::Int(_) | TypeName::UInt(_), _),
            Type::Constructed(TypeName::Int(_) | TypeName::UInt(_), _)
        )
    ) {
        return Ok(b.integer_cast(v, target)?);
    }
    b.storage_cast(v, target).map_err(Into::into)
}
pub(super) fn convert(b: &mut FuncBuilder, op: ConvOp, v: ValueRef) -> Result<ValueRef> {
    let target = match op {
        ConvOp::FPToUI(_, IntType::I32) | ConvOp::ZExt(_, IntType::I32) => types::u32(),
        _ => ty(op.result_type()),
    };
    match op {
        ConvOp::IToB(_) | ConvOp::FToB(_) => {
            let zero = if matches!(op, ConvOp::FToB(_)) {
                ValueRef::Const(ConstantValue::F32(0))
            } else {
                cast(b, ValueRef::u32(0), &b.func().value_ref_type(v))?
            };
            Ok(b.binary(BinaryOperator::NotEqual, v, zero, &types::bool_type())?)
        }
        ConvOp::BToI(_) | ConvOp::BToF(_) => {
            let (zero, one) = if matches!(op, ConvOp::BToF(_)) {
                (
                    ValueRef::Const(ConstantValue::F32(0)),
                    ValueRef::Const(ConstantValue::from_f32(1.0)),
                )
            } else {
                (
                    cast(b, ValueRef::u32(0), &target)?,
                    cast(b, ValueRef::u32(1), &target)?,
                )
            };
            Ok(b.push_inst(InstKind::select(zero, one, v), target)?.into())
        }
        ConvOp::FPToBits(_) | ConvOp::BitsToFP(_) => {
            Err(invalid("bit reinterpretation requires a shader intrinsic"))
        }
        _ => Ok(b.integer_cast(v, &target)?),
    }
}
pub(super) fn unary(b: &mut FuncBuilder, op: UnOp, v: ValueRef) -> Result<ValueRef> {
    let t = b.func().value_ref_type(v);
    match op {
        UnOp::Neg(p) => emit(
            b,
            OpTag::UnaryOp(if p == PrimType::Bool {
                UnaryOperator::LogicalNot
            } else {
                UnaryOperator::Negate
            }),
            vec![v],
            t,
        ),
        UnOp::Complement(_) => {
            let mask = cast(b, ValueRef::u32(u32::MAX), &t)?;
            Ok(b.binary(BinaryOperator::BitwiseXor, v, mask, &t)?)
        }
        UnOp::Abs(_) | UnOp::FAbs(_) => builtin(b, "abs", vec![v], t),
        UnOp::SSignum(_) | UnOp::FSignum(_) => builtin(b, "sign", vec![v], t),
        UnOp::USignum(_) => {
            let one = cast(b, ValueRef::u32(1), &t)?;
            binary(b, BinOp::UMin(IntType::I32), v, one)
        }
    }
}
fn builtin(b: &mut FuncBuilder, name: &str, args: Vec<ValueRef>, t: Type) -> Result<ValueRef> {
    let Some(def) = catalog().lookup_by_any_name(name) else {
        return Err(invalid(format!("primitive function {name}")));
    };
    emit(
        b,
        OpTag::Intrinsic {
            id: def.id,
            overload_idx: 0,
        },
        args,
        t,
    )
}
fn operands(
    b: &mut FuncBuilder,
    x: ValueRef,
    y: ValueRef,
    unsigned: Option<bool>,
) -> Result<(ValueRef, ValueRef, Type)> {
    let a = b.func().value_ref_type(x);
    let c = b.func().value_ref_type(y);
    let t = if a == types::u32() || a == types::i32() {
        if unsigned.unwrap_or(a == types::u32() || c == types::u32()) {
            types::u32()
        } else {
            types::i32()
        }
    } else {
        a
    };
    Ok((cast(b, x, &t)?, cast(b, y, &t)?, t))
}
pub(super) fn binary(b: &mut FuncBuilder, op: BinOp, x: ValueRef, y: ValueRef) -> Result<ValueRef> {
    use BinaryOperator as B;
    let sign = match op {
        BinOp::UMin(_) | BinOp::UMax(_) | BinOp::UDiv(..) | BinOp::UDivUp(..) | BinOp::UMod(..) => {
            Some(true)
        }
        BinOp::SMin(_)
        | BinOp::SMax(_)
        | BinOp::SDiv(..)
        | BinOp::SDivUp(..)
        | BinOp::SMod(..)
        | BinOp::SQuot(..)
        | BinOp::SRem(..) => Some(false),
        _ => None,
    };
    let (x, y, t) = operands(b, x, y, sign)?;
    let operator = match op {
        BinOp::Add(..) | BinOp::FAdd(_) => B::Add,
        BinOp::Sub(..) | BinOp::FSub(_) => B::Subtract,
        BinOp::Mul(..) | BinOp::FMul(_) => B::Multiply,
        BinOp::UDiv(..) | BinOp::SQuot(..) | BinOp::FDiv(_) => B::Divide,
        BinOp::SDiv(..) => B::FloorDivide,
        BinOp::SMod(..) => B::FloorRemainder,
        BinOp::SRem(..) | BinOp::UMod(..) | BinOp::FMod(_) => B::Remainder,
        BinOp::UDivUp(..) | BinOp::SDivUp(..) => {
            let q = b.binary(
                if sign == Some(true) { B::Divide } else { B::FloorDivide },
                x,
                y,
                &t,
            )?;
            let p = b.binary(B::Multiply, q, y, &t)?;
            let exact = b.binary(B::Equal, p, x, &types::bool_type())?;
            let one = cast(b, ValueRef::u32(1), &t)?;
            let next = b.binary(B::Add, q, one, &t)?;
            return Ok(b.push_inst(InstKind::select(next, q, exact), t)?.into());
        }
        BinOp::SMin(_)
        | BinOp::UMin(_)
        | BinOp::FMin(_)
        | BinOp::SMax(_)
        | BinOp::UMax(_)
        | BinOp::FMax(_) => {
            let cmp = if matches!(op, BinOp::SMin(_) | BinOp::UMin(_) | BinOp::FMin(_)) {
                B::Less
            } else {
                B::Greater
            };
            let cond = b.binary(cmp, x, y, &types::bool_type())?;
            return Ok(b.push_inst(InstKind::select(y, x, cond), t)?.into());
        }
        BinOp::Shl(_) => B::ShiftLeft,
        BinOp::LShr(_) => B::ShiftRightLogical,
        BinOp::AShr(_) => B::ShiftRight,
        BinOp::And(_) => B::BitwiseAnd,
        BinOp::Or(_) => B::BitwiseOr,
        BinOp::Xor(_) => B::BitwiseXor,
        BinOp::Pow(_) | BinOp::FPow(_) => B::Power,
        BinOp::LogAnd => B::LogicalAnd,
        BinOp::LogOr => B::LogicalOr,
    };
    Ok(b.binary(operator, x, y, &t)?)
}
pub(super) fn compare(b: &mut FuncBuilder, op: CmpOp, x: ValueRef, y: ValueRef) -> Result<ValueRef> {
    let unsigned = match op {
        CmpOp::Ult(_) | CmpOp::Ule(_) => Some(true),
        CmpOp::Slt(_) | CmpOp::Sle(_) => Some(false),
        _ => None,
    };
    let (x, y, _) = operands(b, x, y, unsigned)?;
    let op = match op {
        CmpOp::Eq(_) => BinaryOperator::Equal,
        CmpOp::Ult(_) | CmpOp::Slt(_) | CmpOp::FLt(_) | CmpOp::LLt => BinaryOperator::Less,
        _ => BinaryOperator::LessEqual,
    };
    Ok(b.binary(op, x, y, &types::bool_type())?)
}
impl super::Shader<'_> {
    pub(super) fn index_expr(&self, b: &mut FuncBuilder, e: &PrimExp<VName>) -> Result<ValueRef> {
        match e {
            PrimExp::Leaf(n, _) => self.var(*n),
            PrimExp::Value(v) => literal(b, *v),
            PrimExp::UnOp(op, x) => {
                let v = self.index_expr(b, x)?;
                unary(b, *op, v)
            }
            PrimExp::ConvOp(op, x) => {
                let v = self.index_expr(b, x)?;
                convert(b, *op, v)
            }
            PrimExp::BinOp(op, x, y) => {
                let a = self.index_expr(b, x)?;
                let c = self.index_expr(b, y)?;
                binary(b, *op, a, c)
            }
            PrimExp::CmpOp(op, x, y) => {
                let a = self.index_expr(b, x)?;
                let c = self.index_expr(b, y)?;
                compare(b, *op, a, c)
            }
            PrimExp::Fun(name, args, t) => {
                let args = args.iter().map(|x| self.index_expr(b, x)).collect::<Result<_>>()?;
                builtin(b, name, args, ty(*t))
            }
        }
    }
}
