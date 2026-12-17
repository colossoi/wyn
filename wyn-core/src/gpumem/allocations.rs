//! Shared block allocation and layout operations for GPUMem construction and expansion.
use super::*;
use crate::op::primitive::{BinOp, IntType, IntValue, Overflow, PrimType, PrimValue};

pub(crate) fn thread_space(
    element: PrimType,
    shape: &Shape,
    constants: &std::collections::HashSet<VName>,
) -> Space {
    if shape
        .iter()
        .all(|s| matches!(s, SubExp::Constant(_)) || matches!(s, SubExp::Var(v) if constants.contains(v)))
    {
        Space::Scalar(shape.clone(), element)
    } else {
        Space::Named("device".into())
    }
}

pub(crate) trait Builder {
    fn fresh(&mut self) -> VName;
    fn statement(&mut self, pattern: Pat<LetDecMem>, exp: Exp<GpuMem>);
    fn product(&mut self, a: SubExp, b: SubExp) -> Result<SubExp, ExpansionError> {
        if a == n(1) {
            return Ok(b);
        }
        if b == n(1) {
            return Ok(a);
        }
        if let (SubExp::Constant(x), SubExp::Constant(y)) = (a, b) {
            let (PrimValue::Int(IntValue::I64(x)), PrimValue::Int(IntValue::I64(y))) = (x, y) else {
                return Err(ExpansionError::Invalid("non-i64 allocation size"));
            };
            if x < 0 || y < 0 {
                return Err(ExpansionError::Invalid("negative allocation size"));
            }
            return Ok(n(x.checked_mul(y).ok_or(ExpansionError::Overflow)?));
        }
        let name = self.fresh();
        self.statement(
            vec![PatElem {
                name,
                dec: MemInfo::MemPrim(SIZE),
            }],
            Exp::BasicOp(BasicOp::BinOp(
                BinOp::Mul(IntType::I64, Overflow::Undefined),
                a,
                b,
            )),
        );
        Ok(SubExp::Var(name))
    }

    fn block(&mut self, name: VName, bytes: SubExp, space: Space) {
        self.statement(
            vec![PatElem {
                name,
                dec: MemInfo::MemMem(space.clone()),
            }],
            Exp::Op(Box::new(MemOp::Alloc { bytes, space })),
        );
    }

    fn allocate(
        &mut self,
        element: PrimType,
        shape: &[SubExp],
        space: Space,
    ) -> Result<ArrayIn, ExpansionError> {
        let mut bytes = n(element.storage_bytes());
        for &dim in shape {
            bytes = self.product(bytes, dim)?;
        }
        let block = self.fresh();
        self.block(block, bytes, space);
        Ok(ArrayIn::dense(block, shape))
    }
}

impl ArrayIn {
    pub(crate) fn dense(block: VName, shape: &[SubExp]) -> Self {
        Self {
            block,
            lmad: Lmad::dense(shape),
        }
    }

    pub(crate) fn view(&self, op: &BasicOp) -> Option<Self> {
        Some(Self {
            block: self.block,
            lmad: self.lmad.view(op)?,
        })
    }
}

const SIZE: PrimType = PrimType::Int(IntType::I64);

fn n(x: i64) -> SubExp {
    SubExp::Constant(PrimValue::Int(IntValue::I64(x)))
}
