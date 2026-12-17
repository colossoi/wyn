//! Construct explicit memory at the boundary of scheduled regions.
use super::*;
use crate::op::primitive::{BinOp, IntType, IntValue, Overflow, PrimType, PrimValue};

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

fn result(value: SubExp) -> SubExpRes {
    SubExpRes { certs: vec![], value }
}

const SIZE: PrimType = PrimType::Int(IntType::I64);

fn n(x: i64) -> SubExp {
    SubExp::Constant(PrimValue::Int(IntValue::I64(x)))
}

/// A loop binds the backing block and dimensions before the array that uses
/// them. Simplify removes invariant operands, including unchanged dimensions.
#[derive(Default)]
pub(crate) struct LoopContext {
    pub params: Vec<(FParam<GpuMem>, SubExp)>,
    pub pattern: Pat<LetDecMem>,
    pub results: Vec<SubExpRes>,
}

impl LoopContext {
    fn bind(&mut self, b: &mut impl Builder, init: SubExp, memory: bool) -> (VName, VName) {
        let param = b.fresh();
        let out = b.fresh();
        self.params.push((
            Param {
                name: param,
                attrs: Default::default(),
                dec: if memory { MemInfo::MemMem(Space::Default) } else { MemInfo::MemPrim(SIZE) },
            },
            init,
        ));
        self.pattern.push(PatElem {
            name: out,
            dec: if memory { MemInfo::MemMem(Space::Default) } else { MemInfo::MemPrim(SIZE) },
        });
        (param, out)
    }

    pub fn array(
        &mut self,
        b: &mut impl Builder,
        block: VName,
        shape: &mut [SubExp],
    ) -> (ArrayIn, Vec<SubExp>, ArrayIn) {
        let (param, out) = self.bind(b, SubExp::Var(block), true);
        let mut dims = Vec::new();
        for n in shape.iter_mut() {
            let (p, r) = self.bind(b, *n, false);
            dims.push(SubExp::Var(p));
            *n = SubExp::Var(r);
        }
        (ArrayIn::dense(param, &dims), dims, ArrayIn::dense(out, shape))
    }

    pub fn backedge(&mut self, array: &ArrayIn, shape: &[SubExp]) {
        self.results.push(result(SubExp::Var(array.block)));
        self.results.extend(shape.iter().copied().map(result));
    }
}

/// Only operands that differ between the two arms escape as additional
/// results. The branch type refers to their positions, never to arm-local names.
pub(crate) fn join(
    b: &mut impl Builder,
    yes: &mut Body<GpuMem>,
    no: &mut Body<GpuMem>,
    left: &mut [LetDecMem],
    right: &[LetDecMem],
) -> Option<(Pat<LetDecMem>, Vec<BranchTypeMem>)> {
    let mut pattern = vec![];
    let mut returns = vec![];
    let mut a = vec![];
    let mut c = vec![];
    if left.len() != right.len() {
        return None;
    }
    let mut fields = Vec::new();
    for (left, right) in left.iter_mut().zip(right) {
        match (left, right) {
            (MemInfo::MemPrim(p), MemInfo::MemPrim(q)) if p == q => fields.push(MemInfo::MemPrim(*p)),
            (
                MemInfo::MemArray {
                    memory,
                    element,
                    shape,
                    ..
                },
                MemInfo::MemArray {
                    memory: other,
                    shape: dims,
                    element: e,
                    ..
                },
            ) if element == e && shape.len() == dims.len() => {
                let block_slot = pattern.len();
                let new_block = memory.block != other.block;
                if new_block {
                    a.push(result(SubExp::Var(memory.block)));
                    c.push(result(SubExp::Var(other.block)));
                    memory.block = b.fresh();
                    pattern.push(PatElem {
                        name: memory.block,
                        dec: MemInfo::MemMem(Space::Default),
                    });
                    returns.push(MemInfo::MemMem(Space::Default));
                }
                let mut ext = vec![];
                for (x, y) in shape.iter_mut().zip(dims) {
                    if x == y {
                        ext.push(Ext::Free(*x));
                        continue;
                    }
                    ext.push(Ext::Ext(pattern.len()));
                    a.push(result(*x));
                    c.push(result(*y));
                    let name = b.fresh();
                    pattern.push(PatElem {
                        name,
                        dec: MemInfo::MemPrim(SIZE),
                    });
                    returns.push(MemInfo::MemPrim(SIZE));
                    *x = SubExp::Var(name);
                }
                if pattern.len() != block_slot {
                    memory.lmad = Lmad::dense(shape);
                }
                let layout = memory.lmad.existential(&pattern.iter().map(|p| p.name).collect::<Vec<_>>());
                fields.push(MemInfo::MemArray {
                    element: *element,
                    shape: ext,
                    uniqueness: NoUniqueness,
                    memory: if new_block {
                        MemReturn::ReturnsNewBlock(Space::Default, block_slot, layout)
                    } else {
                        MemReturn::ReturnsInBlock(memory.block, layout)
                    },
                });
            }
            _ => return None,
        }
    }
    returns.extend(fields);
    yes.results.splice(..0, a);
    no.results.splice(..0, c);
    Some((pattern, returns))
}

#[cfg(test)]
#[path = "allocations_tests.rs"]
mod tests;
