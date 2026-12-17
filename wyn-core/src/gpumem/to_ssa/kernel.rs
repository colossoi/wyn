//! Segmented operations. Flatten the outer domain onto physical threads.
//! Reductions and scans step through each segment in input order.
use super::{invalid, primitive, Result, Shader};
use crate::builtins::{catalog, BuiltinId};
use crate::gpumem::{
    Attrs, GpuMem, KernelBody, KernelResult, LetDecMem, MemInfo, PatElem, PlanError, SegBinOp, SegOp,
    SegSpace, SubExp,
};
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{InstKind, PlaceId, ValueRef};
use crate::types;

enum Accumulator {
    Scalar(PlaceId),
    Array(SubExp),
}

pub(super) fn product(b: &mut FuncBuilder, dims: &[ValueRef]) -> Result<ValueRef> {
    // An empty domain must not emit coordinate division by a literal zero.
    if dims.contains(&ValueRef::u32(0)) {
        return Ok(ValueRef::u32(0));
    }
    let mut n = ValueRef::u32(1);
    for &d in dims {
        n = if n == ValueRef::u32(1) {
            d
        } else {
            b.binary(BinaryOperator::Multiply, n, d, &types::u32())?
        };
    }
    Ok(n)
}
pub(super) fn unflatten(b: &mut FuncBuilder, mut i: ValueRef, dims: &[ValueRef]) -> Result<Vec<ValueRef>> {
    let mut indices = Vec::with_capacity(dims.len());
    for (j, &n) in dims.iter().enumerate().rev() {
        if j == 0 {
            indices.push(i);
        } else {
            indices.push(b.binary(BinaryOperator::Remainder, i, n, &types::u32())?);
            i = b.binary(BinaryOperator::Divide, i, n, &types::u32())?;
        }
    }
    indices.reverse();
    Ok(indices)
}
pub(super) fn builtin(b: &mut FuncBuilder, id: BuiltinId) -> Result<ValueRef> {
    let t = if id == catalog().known().workgroup_id { types::vec(3, types::u32()) } else { types::u32() };
    primitive::emit(b, OpTag::Intrinsic { id, overload_idx: 0 }, vec![], t)
}
pub(super) struct Grid {
    pub lanes: u32,
    pub fixed: Option<[u32; 4]>,
}
impl Grid {
    fn groups(&self, b: &mut FuncBuilder) -> Result<(ValueRef, ValueRef)> {
        let known = catalog().known();
        let (group, count) = if let Some([nx, ny, _, groups]) = self.fixed {
            let wg = builtin(b, known.workgroup_id)?;
            let mut i = b.project_field(wg, 2, &types::u32())?;
            for (axis, width) in [(1, ny), (0, nx)] {
                let offset = b.project_field(wg, axis, &types::u32())?;
                i = b.binary(BinaryOperator::Multiply, i, ValueRef::u32(width), &types::u32())?;
                i = b.binary(BinaryOperator::Add, i, offset, &types::u32())?;
            }
            (i, ValueRef::u32(groups))
        } else {
            let id = builtin(b, known.workgroup_id)?;
            (
                b.project_field(id, 0, &types::u32())?,
                builtin(b, known.num_workgroups)?,
            )
        };
        Ok((group, count))
    }
    pub(super) fn range(&self, b: &mut FuncBuilder) -> Result<(ValueRef, ValueRef)> {
        let (first, count) = if self.fixed.is_some() {
            let (group, count) = self.groups(b)?;
            let base = product(b, &[group, ValueRef::u32(self.lanes)])?;
            let lane = builtin(b, catalog().known().local_id)?;
            (b.binary(BinaryOperator::Add, base, lane, &types::u32())?, count)
        } else {
            let known = catalog().known();
            (builtin(b, known.thread_id)?, builtin(b, known.num_workgroups)?)
        };
        let stride = b.binary(
            BinaryOperator::Multiply,
            count,
            ValueRef::u32(self.lanes),
            &types::u32(),
        )?;
        Ok((first, stride))
    }
}
impl Shader<'_> {
    fn thread(
        &mut self,
        b: &mut FuncBuilder,
        space: &SegSpace,
        body: &KernelBody<GpuMem>,
        flat: ValueRef,
        indices: &[ValueRef],
    ) -> Result<Vec<ValueRef>> {
        self.values.insert(space.flat, flat);
        for ((name, _), i) in space.dimensions.iter().zip(indices) {
            self.values.insert(*name, *i);
        }
        self.stms(b, &body.stms)?;
        body.results
            .iter()
            .map(|result| match result {
                KernelResult::Returns(_, _, x) => self.value(b, *x),
                _ => Err(PlanError::Unsupported("block-tiled result in thread kernel")),
            })
            .collect()
    }
    pub(super) fn write_results(
        &mut self,
        b: &mut FuncBuilder,
        pat: &[PatElem<LetDecMem>],
        indices: &[ValueRef],
        results: &[ValueRef],
    ) -> Result<()> {
        if pat.len() != results.len() {
            return Err(invalid("kernel result arity"));
        }
        for (p, &value) in pat.iter().zip(results) {
            let (view, addr) = match &p.dec {
                MemInfo::MemPrim(_) => {
                    let Some(&view) = self.values.get(&p.name) else {
                        // A scalar result of an invocation-local reduction is already an SSA value.
                        self.values.insert(p.name, value);
                        continue;
                    };
                    (view, ValueRef::u32(0))
                }
                MemInfo::MemArray { memory, .. } => {
                    (self.var(memory.block)?, self.address(b, memory, indices)?)
                }
                _ => return Err(invalid("kernel result type")),
            };
            self.store(b, view, addr, value)?;
        }
        Ok(())
    }
    fn combine(
        &mut self,
        b: &mut FuncBuilder,
        op: &SegBinOp<GpuMem>,
        args: &[ValueRef],
    ) -> Result<Vec<ValueRef>> {
        if op.lambda.params.len() != args.len() {
            return Err(invalid("segmented operator parameter count"));
        }
        for (param, &arg) in op.lambda.params.iter().zip(args) {
            if matches!(&param.dec, MemInfo::MemArray { .. }) {
                continue;
            }
            let t = self.cx.ty(param.name, &param.dec)?;
            self.values.insert(param.name, primitive::cast(b, arg, &t)?);
        }
        self.body(b, &op.lambda.body)
    }
    /// All lanes traverse the same segments and tiles. Only the input and output
    /// accesses are predicated. Padding with the neutral element keeps the
    /// final lane's inclusive prefix equal to the total even for a short tile.
    fn block_fold(
        &mut self,
        b: &mut FuncBuilder,
        grid: &Grid,
        space: &SegSpace,
        body: &KernelBody<GpuMem>,
        op: &SegBinOp<GpuMem>,
        pat: &[PatElem<LetDecMem>],
        dims: &[ValueRef],
        length: ValueRef,
        scan: bool,
    ) -> Result<()> {
        use BinaryOperator::{Add, Equal, GreaterEqual, Less, Subtract};
        let uint = types::u32();
        let zero = ValueRef::u32(0);
        let lanes = ValueRef::u32(grid.lanes);
        let (group, count) = grid.groups(b)?;
        let lane = builtin(b, catalog().known().local_id)?;
        let base = product(b, &[group, lanes])?;
        let worker = b.binary(Add, base, lane, &uint)?;
        let param = &op.lambda.params[0];
        let ty = self.cx.ty(param.name, &param.dec)?;
        let seed = self.value(b, op.neutral[0])?;
        let seed = primitive::cast(b, seed, &ty)?;
        let bank = b.fixed_scratch(&ty, space.flat.0, grid.lanes)?;
        let width = product(b, dims)?;
        let mut segment = |b: &mut FuncBuilder, id| -> Result<()> {
            let mut indices = unflatten(b, id, dims)?;
            let carry = b.variable(seed)?;
            b.strided_range::<PlanError>(length, zero, lanes, |b, start| {
                let remaining = b.binary(Subtract, length, start, &uint)?;
                let active = b.binary(Less, lane, remaining, &types::bool_type())?;
                let index = b.binary(Add, start, lane, &uint)?;
                indices.push(index);
                let partial = b.variable(seed)?;
                b.guard_if::<PlanError>(active, |b| {
                    let row = self.thread(b, space, body, worker, &indices)?;
                    let value = primitive::cast(b, row[0], &ty)?;
                    b.store(partial, value)?;
                    self.write_results(b, &pat[1..], &indices, &row[1..])
                })?;
                // Read every preceding interval before overwriting the bank.
                for round in 0..grid.lanes.ilog2() {
                    let step = ValueRef::u32(1 << round);
                    let right = b.load(partial)?;
                    self.store(b, bank, lane, right)?;
                    b.push_void_inst(InstKind::ControlBarrier)?;
                    let has_left = b.binary(GreaterEqual, lane, step, &types::bool_type())?;
                    b.guard_if::<PlanError>(has_left, |b| {
                        let src = b.binary(Subtract, lane, step, &uint)?;
                        let left = b.read_element(bank, src, &ty)?;
                        let next = self.combine(b, op, &[left, right])?[0];
                        Ok(b.store(partial, next)?)
                    })?;
                    b.push_void_inst(InstKind::ControlBarrier)?;
                }
                let prior = b.load(carry)?;
                let local = b.load(partial)?;
                let prefix = self.combine(b, op, &[prior, local])?[0];
                self.store(b, bank, lane, prefix)?;
                b.push_void_inst(InstKind::ControlBarrier)?;
                let total = b.read_element(bank, ValueRef::u32(grid.lanes - 1), &ty)?;
                b.store(carry, total)?;
                b.push_void_inst(InstKind::ControlBarrier)?;
                if scan {
                    b.guard_if(active, |b| self.write_results(b, &pat[..1], &indices, &[prefix]))?;
                }
                indices.pop();
                Ok(())
            })?;
            if !scan {
                let first = b.binary(Equal, lane, zero, &types::bool_type())?;
                let total = b.load(carry)?;
                b.guard_if(first, |b| self.write_results(b, &pat[..1], &indices, &[total]))?;
            }
            Ok(())
        };
        if dims.is_empty() {
            let first = b.binary(Equal, group, zero, &types::bool_type())?;
            b.guard_if(first, |b| segment(b, zero))
        } else {
            b.strided_range(width, group, count, segment)
        }
    }
    pub(super) fn segment(
        &mut self,
        b: &mut FuncBuilder,
        seg: &SegOp<GpuMem>,
        pat: &[PatElem<LetDecMem>],
        grid: Option<&Grid>,
        attrs: &Attrs,
    ) -> Result<()> {
        let (space, body, operators, scan) = match seg {
            SegOp::SegMap(_, space, _, body) => (space, body, None, false),
            SegOp::SegRed(_, space, _, body, ops) => (space, body, Some(ops), false),
            SegOp::SegScan(_, space, _, body, ops) => (space, body, Some(ops), true),
            SegOp::SegHist(_, space, _, body, _) => (space, body, None, false),
        };
        let mut dims =
            space.dimensions.iter().map(|(_, d)| self.extent(b, *d)).collect::<Result<Vec<_>>>()?;
        let length = if operators.is_some() {
            let Some(n) = dims.pop() else {
                return Err(invalid("missing segment dimension"));
            };
            n
        } else {
            ValueRef::u32(1)
        };
        if let (Some(grid), Some([op])) = (grid, operators.map(Vec::as_slice)) {
            // A combine that captures a logical lane (e.g. a seeded prefix)
            // cannot be applied at a different position in the reduction tree.
            let independent = op.lambda.body.stms.iter().all(|stm| {
                let names = stm.free_names();
                !space.dimensions.iter().any(|(v, _)| names.contains(v))
            });
            if grid.lanes > 1
                && grid.lanes.is_power_of_two()
                && independent
                && op.neutral.len() == 1
                && op.lambda.body.results.len() == 1
                && op.lambda.params.len() == 2
                && matches!(op.lambda.params[0].dec, MemInfo::MemPrim(_))
                && pat.len() == body.results.len()
                && !pat.is_empty()
            {
                return self.block_fold(b, grid, space, body, op, pat, &dims, length, scan);
            }
        }
        let width = product(b, &dims)?;
        let (first, stride) =
            if let Some(grid) = grid { grid.range(b)? } else { (ValueRef::u32(0), ValueRef::u32(1)) };
        let run = |b: &mut FuncBuilder, i: ValueRef| {
            let mut indices = unflatten(b, i, &dims)?;
            let Some(ops) = operators else {
                let values = self.thread(b, space, body, first, &indices)?;
                if let SegOp::SegHist(_, _, _, _, ops) = seg {
                    return self.histogram(b, ops, attrs, &values, body, pat, &indices);
                }
                if body.results.len() != pat.len() {
                    return Err(invalid("segmented map result arity"));
                }
                for ((field, &value), result) in pat.iter().zip(&values).zip(&body.results) {
                    if let (MemInfo::MemArray { memory, .. }, KernelResult::Returns(_, _, x)) =
                        (&field.dec, result)
                    {
                        if let SubExp::Var(n) = x {
                            if self.arrays.get(n).is_some_and(|src| {
                                src.block == memory.block
                                    && (src == memory
                                        || src.lmad.dims.len() + indices.len() == memory.lmad.dims.len())
                            }) {
                                continue;
                            }
                        }
                        self.write_slice(b, memory, &indices, value, *x)?;
                    } else {
                        self.write_results(b, std::slice::from_ref(field), &indices, &[value])?;
                    }
                }
                return Ok(());
            };
            // The accumulator LMAD already references the physical thread
            // before the first element of this segment is read.
            self.values.insert(space.flat, first);
            let mut acc = vec![];
            for op in ops {
                for (x, p) in op.neutral.iter().zip(&op.lambda.params) {
                    let init = self.value(b, *x)?;
                    if let MemInfo::MemArray { memory, .. } = &p.dec {
                        let field = PatElem {
                            name: p.name,
                            dec: p.dec.clone(),
                        };
                        self.prepare_local(b, &field)?;
                        self.bind_array(&field)?;
                        self.write_slice(b, memory, &[], init, *x)?;
                        acc.push(Accumulator::Array(SubExp::Var(p.name)));
                        continue;
                    }
                    let init = primitive::cast(b, init, &self.cx.ty(p.name, &p.dec)?)?;
                    acc.push(Accumulator::Scalar(b.variable(init)?));
                }
            }
            if pat.len() < acc.len() {
                return Err(invalid("too few reduction outputs"));
            }
            let (reduced, mapped) = pat.split_at(acc.len());
            b.serial_range::<PlanError>(length, |b, j| {
                indices.push(j);
                let row = self.thread(b, space, body, first, &indices)?;
                if row.len() != pat.len() {
                    return Err(invalid("segmented body arity"));
                }
                let mut offset = 0;
                for op in ops {
                    let end = offset + op.neutral.len();
                    let Some(places) = acc.get(offset..end) else {
                        return Err(invalid("operator neutral arity"));
                    };
                    let mut args = vec![];
                    for (slot, place) in places.iter().enumerate() {
                        args.push(match place {
                            Accumulator::Scalar(place) => b.load(*place)?,
                            Accumulator::Array(x) => {
                                let Some(rhs) = op.lambda.params.get(places.len() + slot) else {
                                    return Err(invalid("array operator parameter"));
                                };
                                let MemInfo::MemArray { memory, .. } = &rhs.dec else {
                                    return Err(invalid("array operator layout"));
                                };
                                let field = PatElem {
                                    name: rhs.name,
                                    dec: rhs.dec.clone(),
                                };
                                self.prepare_local(b, &field)?;
                                self.bind_array(&field)?;
                                let KernelResult::Returns(_, _, src) = &body.results[offset + slot] else {
                                    return Err(invalid("array operator input"));
                                };
                                self.write_slice(b, memory, &[], row[offset + slot], *src)?;
                                self.value(b, *x)?
                            }
                        });
                    }
                    args.extend_from_slice(&row[offset..end]);
                    let next = self.combine(b, op, &args)?;
                    if next.len() != places.len() {
                        return Err(invalid("operator result arity"));
                    }
                    for (slot, (p, &v)) in places.iter().zip(&next).enumerate() {
                        let field = &reduced[offset + slot];
                        match p {
                            Accumulator::Scalar(p) => {
                                let v = primitive::cast(b, v, &b.place_elem_ty(*p).clone())?;
                                b.store(*p, v)?;
                                if scan {
                                    self.write_results(b, std::slice::from_ref(field), &indices, &[v])?;
                                }
                            }
                            Accumulator::Array(_) => {
                                let MemInfo::MemArray { memory, .. } = &op.lambda.params[slot].dec else {
                                    return Err(invalid("array accumulator layout"));
                                };
                                let src = op.lambda.body.results[slot].value;
                                self.write_slice(b, memory, &[], v, src)?;
                                if scan {
                                    let MemInfo::MemArray { memory, .. } = &field.dec else {
                                        return Err(invalid("array scan output"));
                                    };
                                    self.write_slice(b, memory, &indices, v, src)?;
                                }
                            }
                        }
                    }
                    offset = end;
                }
                self.write_results(b, mapped, &indices, &row[offset..])?;
                indices.pop();
                Ok(())
            })?;
            if !scan {
                for (field, place) in reduced.iter().zip(acc) {
                    match place {
                        Accumulator::Scalar(place) => {
                            let value = b.load(place)?;
                            self.write_results(b, std::slice::from_ref(field), &indices, &[value])?;
                        }
                        Accumulator::Array(x) => {
                            let MemInfo::MemArray { memory, .. } = &field.dec else {
                                return Err(invalid("array reduction output"));
                            };
                            let value = self.value(b, x)?;
                            self.write_slice(b, memory, &indices, value, x)?;
                        }
                    }
                }
            }
            Ok(())
        };
        if grid.is_some() {
            b.strided_range(width, first, stride, run)
        } else {
            b.serial_range(width, run)
        }
    }
}
