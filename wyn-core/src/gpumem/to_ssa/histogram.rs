//! Indexed writes. Atomic operations are selected by the schedule.
use super::kernel::{product, unflatten};
use super::{invalid, primitive, Result, Shader};
use crate::gpumem::{
    ArrayIn, Attr, Attrs, GpuMem, HistOp, KernelBody, KernelResult, LetDecMem, MemInfo, PatElem, SubExp,
};
use crate::op::BinaryOperator;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{AtomicOp, ConstantValue, InstKind, ValueRef};
use crate::types::{self, TypeExt};

impl Shader<'_> {
    pub(super) fn write_slice(
        &self,
        b: &mut FuncBuilder,
        dst: &ArrayIn,
        indices: &[ValueRef],
        value: ValueRef,
        x: SubExp,
    ) -> Result<()> {
        let view = self.var(dst.block)?;
        if dst.lmad.dims.len() == indices.len() {
            let addr = self.address(b, dst, indices)?;
            return self.store(b, view, addr, value);
        }
        let SubExp::Var(n) = x else {
            return Err(invalid("array slice source"));
        };
        let Some(src) = self.arrays.get(&n) else {
            return Err(invalid(format!("missing source layout for {n:?}")));
        };
        let dims = src
            .lmad
            .dims
            .iter()
            .map(|dim| {
                let size = self.index_expr(b, &dim.shape.0)?;
                Ok(b.integer_cast(size, &types::u32())?)
            })
            .collect::<Result<Vec<_>>>()?;
        let width = product(b, &dims)?;
        let ty = b.func().value_ref_type(value);
        let Some(element) = ty.elem_type() else {
            return Err(invalid("array slice element type"));
        };
        b.serial_range(width, |b, i| {
            let coord = unflatten(b, i, &dims)?;
            let source = self.address(b, src, &coord)?;
            let dest = self.address(b, dst, &[indices, &coord].concat())?;
            let cell = self.read(b, value, source, element)?;
            self.store(b, view, dest, cell)
        })
    }

    pub(super) fn histogram(
        &mut self,
        b: &mut FuncBuilder,
        ops: &[HistOp<GpuMem>],
        attrs: &Attrs,
        row: &[ValueRef],
        body: &KernelBody<GpuMem>,
        pat: &[PatElem<LetDecMem>],
        indices: &[ValueRef],
    ) -> Result<()> {
        let atomic = attrs.iter().find_map(|attr| match attr {
            Attr::Atomic(op) => Some(*op),
            _ => None,
        });
        let mut offset = 0;
        for (j, op) in ops.iter().enumerate() {
            let Some(p) = pat.get(j) else {
                return Err(invalid("histogram destination count"));
            };
            let MemInfo::MemArray { memory, .. } = &p.dec else {
                return Err(invalid("histogram array destination"));
            };
            let mut keys = vec![];
            let mut valid = ValueRef::Const(ConstantValue::Bool(true));
            for &width in &op.shape {
                let Some(&key) = row.get(offset) else {
                    return Err(invalid("missing histogram bucket"));
                };
                let key = b.integer_cast(key, &types::u32())?;
                let bound = self.extent(b, width)?;
                let in_bounds = b.binary(BinaryOperator::Less, key, bound, &types::bool_type())?;
                valid = b.binary(BinaryOperator::LogicalAnd, valid, in_bounds, &types::bool_type())?;
                keys.push(key);
                offset += 1;
            }
            let (Some(&item), Some(KernelResult::Returns(_, _, x))) =
                (row.get(offset), body.results.get(offset))
            else {
                return Err(invalid("missing histogram value"));
            };
            offset += 1;
            b.guard_if(valid, |b| {
                if op.neutral.is_empty() {
                    return self.write_slice(b, memory, &keys, item, *x);
                }
                let index = self.address(b, memory, &keys)?;
                let place = self.cell(b, self.var(memory.block)?, index)?;
                let ty = b.place_elem_ty(place).clone();
                let item = primitive::cast(b, item, &ty)?;
                if let Some(op) = atomic.filter(|&a| a != AtomicOp::CompareExchange) {
                    b.push_inst(
                        InstKind::Atomic {
                            place,
                            op,
                            values: vec![item],
                        },
                        ty,
                    )?;
                    return Ok(());
                }
                let [left, right] = op.op.params.as_slice() else {
                    return Err(invalid("histogram combine parameters"));
                };
                let retry = atomic.map(|_| b.create_loop());
                let old = if let Some(blocks) = &retry {
                    let expected = b.add_block_param(blocks.header, ty.clone()).into();
                    let zero = primitive::cast(b, ValueRef::u32(0), &ty)?;
                    blocks.enter(b, vec![zero])?;
                    expected
                } else {
                    b.load(place)?
                };
                self.values.insert(left.name, old);
                self.values.insert(right.name, item);
                let [next] = self.body(b, &op.op.body)?[..] else {
                    return Err(invalid("histogram combine result"));
                };
                if let Some(blocks) = retry {
                    let result = b
                        .push_inst(
                            InstKind::Atomic {
                                place,
                                op: AtomicOp::CompareExchange,
                                values: vec![old, next],
                            },
                            types::tuple(vec![ty, types::bool_type()]),
                        )?
                        .into();
                    let observed = b.field(result, 0)?;
                    let success = b.field(result, 1)?;
                    let failed = b.binary(
                        BinaryOperator::Equal,
                        success,
                        ValueRef::Const(ConstantValue::Bool(false)),
                        &types::bool_type(),
                    )?;
                    blocks.enter_body(b, failed)?;
                    blocks.enter_continuing(b)?;
                    blocks.finish(b, vec![observed])?;
                } else {
                    b.store(place, next)?
                }
                Ok(())
            })?;
        }
        let Some(rest) = pat.get(ops.len()..) else {
            return Err(invalid("histogram output count"));
        };
        self.write_results(b, rest, indices, &row[offset..])
    }
}
