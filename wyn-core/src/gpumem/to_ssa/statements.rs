//! Sequential statements, including the bodies of segmented kernels.
use super::{invalid, primitive, Result, Shader};
use crate::gpumem::{
    ArrayIn, BasicOp, Body, Case, DimIndex, Exp, GpuMem, HostOp, LetDecMem, LoopForm, MemInfo, MemOp,
    PatElem, PlanError, Statement, SubExp,
};
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, Terminator, ValueRef};
use crate::types::{self, Type};

impl Shader<'_> {
    pub(super) fn address(
        &self,
        b: &mut FuncBuilder,
        memory: &ArrayIn,
        indices: &[ValueRef],
    ) -> Result<ValueRef> {
        let offset = self.index_expr(b, &memory.lmad.offset.0)?;
        let mut address = b.integer_cast(offset, &types::u32())?;
        if indices.len() != memory.lmad.dims.len() {
            return Err(invalid(format!(
                "{} indices for rank {} layout",
                indices.len(),
                memory.lmad.dims.len()
            )));
        }
        for (i, d) in indices.iter().zip(&memory.lmad.dims) {
            let stride = self.index_expr(b, &d.stride.0)?;
            let stride = b.integer_cast(stride, &types::u32())?;
            let term = if stride == ValueRef::u32(1) {
                *i
            } else {
                b.binary(BinaryOperator::Multiply, *i, stride, &types::u32())?
            };
            address = if address == ValueRef::u32(0) {
                term
            } else {
                b.binary(BinaryOperator::Add, address, term, &types::u32())?
            };
        }
        Ok(address)
    }
    pub(super) fn store(
        &self,
        b: &mut FuncBuilder,
        view: ValueRef,
        index: ValueRef,
        value: ValueRef,
    ) -> Result<()> {
        let place = self.cell(b, view, index)?;
        let value = primitive::cast(b, value, &b.place_elem_ty(place).clone())?;
        Ok(b.store(place, value)?)
    }
    pub(super) fn body(&mut self, b: &mut FuncBuilder, body: &Body<GpuMem>) -> Result<Vec<ValueRef>> {
        self.stms(b, &body.stms)?;
        body.results.iter().map(|r| self.value(b, r.value)).collect()
    }
    pub(super) fn stms(&mut self, b: &mut FuncBuilder, stms: &[Statement<GpuMem>]) -> Result<()> {
        for stm in stms {
            self.statement(b, stm)?;
        }
        Ok(())
    }
    pub(super) fn bind_array(&mut self, p: &PatElem<LetDecMem>) -> Result<()> {
        if let MemInfo::MemArray { memory, .. } = &p.dec {
            let view = self.var(memory.block)?;
            self.values.insert(p.name, view);
            self.arrays.insert(p.name, memory.clone());
        }
        Ok(())
    }
    pub(super) fn statement(&mut self, b: &mut FuncBuilder, stm: &Statement<GpuMem>) -> Result<()> {
        let pat = &stm.pattern;
        // A returned memory parameter is itself a destination. On targets with
        // statically bound resources both arms must write the same destination.
        if matches!(stm.exp, Exp::Match { .. }) {
            for p in pat {
                if let MemInfo::MemMem(space) = &p.dec {
                    self.allocations.insert(p.name, space.clone());
                }
            }
        }
        for p in pat {
            self.prepare_local(b, p)?;
        }
        if let Exp::Op(op) = &stm.exp {
            match op.as_ref() {
                MemOp::Inner(HostOp::GpuBody(_, body)) => {
                    let values = self.body(b, body)?;
                    return self.bind(b, pat, values);
                }
                MemOp::Inner(HostOp::SegOp(seg)) => return self.segment(b, seg, pat, None, &stm.aux.attrs),
                MemOp::Alloc { space, .. } => {
                    let [p] = pat.as_slice() else {
                        return Err(invalid("allocation pattern"));
                    };
                    self.allocations.insert(p.name, space.clone());
                    return Ok(());
                }
                MemOp::Inner(HostOp::OtherOp(x)) => match *x {},
                MemOp::Inner(HostOp::SizeOp(op)) => {
                    return Err(invalid(format!("unresolved size operation {op:?}")))
                }
            }
        }
        if let Exp::Loop { params, form, body } = &stm.exp {
            let values = self.loop_values(b, pat, params, form, body)?;
            return self.bind(b, pat, values);
        }
        // A block and its array are represented by the same SSA storage view.
        let ts = pat
            .iter()
            .map(|p| {
                if matches!(p.dec, MemInfo::MemMem(_) | MemInfo::MemArray { .. })
                    && self.values.contains_key(&p.name)
                {
                    return Ok(b.func().value_ref_type(self.var(p.name)?));
                }
                if matches!(p.dec, MemInfo::MemMem(_)) {
                    if let Some(a) = pat.iter().find(
                        |a| matches!(&a.dec, MemInfo::MemArray { memory, .. } if memory.block == p.name),
                    ) {
                        return self.cx.ty(a.name, &a.dec);
                    }
                }
                self.cx.ty(p.name, &p.dec)
            })
            .collect::<Result<Vec<_>>>()?;
        let target = match ts.as_slice() {
            [] => types::unit(),
            [t] => t.clone(),
            _ => types::tuple(ts.clone()),
        };
        let values = match &stm.exp {
            Exp::BasicOp(op) => {
                let [p] = pat.as_slice() else {
                    return Err(invalid("basic operation result arity"));
                };
                if let MemInfo::MemArray { memory, .. } = &p.dec {
                    if self.values.contains_key(&memory.block) {
                        self.bind_array(p)?;
                        return self.array_op(b, p, op);
                    }
                }
                vec![self.basic(b, op, &target)?]
            }
            Exp::Apply { function, args, .. } => {
                let mut operands =
                    args.iter().map(|(x, _)| self.value(b, *x)).collect::<Result<Vec<_>>>()?;
                let tag = if let Some((op, parameters)) = self.cx.module.intrinsics.get(function) {
                    if parameters.len() != operands.len() {
                        return Err(invalid("intrinsic arity"));
                    }
                    for (arg, ty) in operands.iter_mut().zip(parameters) {
                        if *ty == types::u32() || *ty == types::i32() {
                            *arg = primitive::cast(b, *arg, ty)?;
                        }
                    }
                    op.clone().try_map_call(&mut |name| self.cx.function(&name))?
                } else {
                    OpTag::Call(self.cx.function(function)?)
                };
                let v = b
                    .push_evaluation(
                        crate::ssa::types::InstKind::Op { tag, operands },
                        target,
                        Some(stm.aux.provenance.location),
                    )?
                    .into();
                match ts.len() {
                    0 => vec![],
                    1 => vec![v],
                    _ => ts
                        .iter()
                        .enumerate()
                        .map(|(i, t)| Ok(b.project_field(v, i as u32, t)?))
                        .collect::<Result<_>>()?,
                }
            }
            Exp::Match {
                scrutinees,
                cases,
                default,
                ..
            } => {
                let xs = scrutinees.iter().map(|x| self.value(b, *x)).collect::<Result<Vec<_>>>()?;
                self.cases(b, &xs, cases, default, &ts, pat)?
            }
            Exp::Loop { .. } => unreachable!("handled loop before scalar statements"),
            Exp::WithAcc(..) => return Err(PlanError::Unsupported("accumulator in sequential body")),
            Exp::Op(_) => unreachable!("handled operation before lowering scalar statements"),
        };
        self.bind(b, pat, values)
    }
    fn loop_values(
        &mut self,
        b: &mut FuncBuilder,
        pat: &[PatElem<LetDecMem>],
        params: &[(crate::gpumem::FParam<GpuMem>, SubExp)],
        form: &LoopForm,
        body: &Body<GpuMem>,
    ) -> Result<Vec<ValueRef>> {
        let swaps = self.swaps(b, pat, params, body)?;
        let mut fixed = self.loop_storage(b, pat, params)?;
        fixed.extend(swaps.iter().map(|(&n, &(v, _))| (n, v)));
        let blocks = b.create_loop();
        let mut init = vec![];
        let mut carried = vec![];
        for (p, x) in params {
            if let Some(&v) = fixed.get(&p.name) {
                self.values.insert(p.name, v);
                carried.push(v);
                continue;
            }
            let v = self.value(b, *x)?;
            let t = b.func().value_ref_type(v);
            let a = b.add_block_param(blocks.header, t).into();
            init.push(v);
            carried.push(a);
            self.values.insert(p.name, a);
            if let MemInfo::MemArray { memory, .. } = &p.dec {
                self.arrays.insert(p.name, memory.clone());
            }
        }
        let counter = if let LoopForm::For { index, bound, .. } = form {
            let i = b.add_block_param(blocks.header, types::u32()).into();
            init.push(ValueRef::u32(0));
            self.values.insert(*index, i);
            let bound = self.value(b, *bound)?;
            Some((i, b.extent_u32(bound)?))
        } else {
            None
        };
        let parity = if swaps.is_empty() {
            None
        } else {
            init.push(ValueRef::u32(0));
            Some(ValueRef::from(b.add_block_param(blocks.header, types::u32())))
        };
        blocks.enter(b, init)?;
        let test = match (counter, form) {
            (Some((i, n)), _) => b.binary(BinaryOperator::Less, i, n, &types::bool_type())?,
            (_, LoopForm::While(n)) => self.var(*n)?,
            _ => return Err(invalid("missing loop counter")),
        };
        let odd = parity
            .map(|i| b.binary(BinaryOperator::Equal, i, ValueRef::u32(1), &types::bool_type()))
            .transpose()?;
        blocks.enter_body(b, test)?;
        // Buffer types encode their binding. Carry a parity bit instead of a
        // resource handle and specialize the two paths to the explicit blocks.
        let step = |shader: &mut Self, b: &mut FuncBuilder| -> Result<Vec<ValueRef>> {
            shader.stms(b, &body.stms)?;
            let mut next = vec![];
            for (((param, _), r), &target) in params.iter().zip(&body.results).zip(&carried) {
                if swaps.contains_key(&param.name) {
                    continue;
                }
                if fixed.contains_key(&param.name) {
                    if let Some(dst) = shader.arrays.get(&param.name) {
                        let v = shader.value(b, r.value)?;
                        if v != target {
                            let SubExp::Var(n) = r.value else {
                                return Err(invalid("loop array backedge"));
                            };
                            let mut next =
                                shader.arrays.get(&n).ok_or_else(|| invalid("loop result layout"))?.clone();
                            next.block = dst.block;
                            shader.write_slice(b, &next, &[], v, r.value)?;
                        }
                    }
                } else {
                    let v = shader.value(b, r.value)?;
                    next.push(primitive::cast(b, v, &b.func().value_ref_type(target))?);
                }
            }

            Ok(next)
        };
        let mut next = if let Some(odd) = odd {
            let (yes, no, merge) = b.selection(odd)?;
            let mut joined = vec![];
            for branch in [yes, no] {
                b.switch_to_block(branch)?;
                let mut shader = self.clone();
                if branch == yes {
                    shader.values.extend(swaps.iter().map(|(&n, &(_, v))| (n, v)));
                }
                let args = step(&mut shader, b)?;
                if branch == yes {
                    for v in &args {
                        let ty = b.func().value_ref_type(*v);
                        joined.push(b.add_block_param(merge, ty).into());
                    }
                }
                b.terminate(Terminator::Branch { target: merge, args })?;
            }
            b.switch_to_block(merge)?;
            joined
        } else {
            step(self, b)?
        };
        blocks.enter_continuing(b)?;
        if let Some((i, _)) = counter {
            next.push(b.binary(BinaryOperator::Add, i, ValueRef::u32(1), &types::u32())?);
        }
        if let Some(i) = parity {
            next.push(b.binary(BinaryOperator::Subtract, ValueRef::u32(1), i, &types::u32())?);
        }
        blocks.finish(b, next)?;
        if let Some(odd) = odd {
            b.guard_if(odd, |b| -> Result<()> {
                for (p, _) in params {
                    let MemInfo::MemArray { memory, .. } = &p.dec else {
                        continue;
                    };
                    if let Some(&(_, other)) = swaps.get(&p.name) {
                        self.write_slice(b, memory, &[], other, SubExp::Var(p.name))?;
                    }
                }
                Ok(())
            })?;
        }
        Ok(carried)
    }
    fn bind(
        &mut self,
        b: &mut FuncBuilder,
        pat: &[PatElem<LetDecMem>],
        values: Vec<ValueRef>,
    ) -> Result<()> {
        if pat.len() != values.len() {
            return Err(invalid("statement result arity"));
        }
        for (p, v) in pat.iter().zip(values) {
            let v = if matches!(p.dec, MemInfo::MemPrim(_)) {
                primitive::cast(b, v, &self.cx.ty(p.name, &p.dec)?)?
            } else {
                v
            };
            if let MemInfo::MemArray { memory, .. } = &p.dec {
                self.arrays.insert(p.name, memory.clone());
                self.values.insert(memory.block, v);
            }
            self.values.insert(p.name, v);
        }
        Ok(())
    }
    /// An array produced in either arm may reside in a branch-local block.
    /// Materialize it into a statically bound result before leaving the arm.
    fn branch_results(
        &mut self,
        b: &mut FuncBuilder,
        body: &Body<GpuMem>,
        pat: &[PatElem<LetDecMem>],
    ) -> Result<Vec<ValueRef>> {
        let mut values = self.body(b, body)?;
        if values.len() != pat.len() {
            return Err(invalid("branch result arity"));
        }
        for ((p, r), v) in pat.iter().zip(&body.results).zip(&mut values) {
            match &p.dec {
                MemInfo::MemArray { memory, .. } => {
                    if let Some(&out) = self.values.get(&memory.block) {
                        if *v != out {
                            self.write_slice(b, memory, &[], *v, r.value)?;
                        }
                        *v = out;
                    }
                }
                MemInfo::MemMem(_) => {
                    if let Some(&out) = self.values.get(&p.name) {
                        *v = out;
                    }
                }
                _ => {}
            }
        }
        Ok(values)
    }
    fn cases(
        &mut self,
        b: &mut FuncBuilder,
        xs: &[ValueRef],
        cases: &[Case<Body<GpuMem>>],
        default: &Body<GpuMem>,
        ts: &[Type],
        pat: &[PatElem<LetDecMem>],
    ) -> Result<Vec<ValueRef>> {
        let Some((case, tail)) = cases.split_first() else {
            return self.branch_results(b, default, pat);
        };
        let mut cond = None;
        for (&x, y) in xs.iter().zip(&case.pattern) {
            if let Some(y) = y {
                let value = primitive::literal(b, *y)?;
                let value = primitive::cast(b, value, &b.func().value_ref_type(x))?;
                let matches = if value == ValueRef::Const(ConstantValue::Bool(true)) {
                    x
                } else {
                    b.binary(BinaryOperator::Equal, x, value, &types::bool_type())?
                };
                cond = Some(match cond {
                    None => matches,
                    Some(prev) => {
                        b.binary(BinaryOperator::LogicalAnd, prev, matches, &types::bool_type())?
                    }
                });
            }
        }
        let (yes, no, merge) = b.selection(cond.unwrap_or(ValueRef::Const(ConstantValue::Bool(true))))?;
        let fixed = pat
            .iter()
            .map(|p| match &p.dec {
                MemInfo::MemArray { memory, .. } => self.values.get(&memory.block).copied(),
                MemInfo::MemMem(_) => self.values.get(&p.name).copied(),
                _ => None,
            })
            .collect::<Vec<_>>();
        let results = ts
            .iter()
            .zip(&fixed)
            .map(|(t, v)| v.unwrap_or_else(|| b.add_block_param(merge, t.clone()).into()))
            .collect();
        for branch in [yes, no] {
            b.switch_to_block(branch)?;
            let values = if branch == yes {
                self.branch_results(b, &case.body, pat)?
            } else {
                self.cases(b, xs, tail, default, ts, pat)?
            };
            let mut args = vec![];
            for ((arg, t), bound) in values.into_iter().zip(ts).zip(&fixed) {
                if bound.is_none() {
                    args.push(primitive::cast(b, arg, t)?);
                }
            }
            b.terminate(Terminator::Branch { target: merge, args })?;
        }
        b.switch_to_block(merge)?;
        Ok(results)
    }
    fn indices(&self, b: &mut FuncBuilder, indices: &[DimIndex<SubExp>]) -> Result<Vec<ValueRef>> {
        indices
            .iter()
            .map(|i| match i {
                DimIndex::Fix(v) => self.extent(b, *v),
                _ => Err(invalid("expected scalar index")),
            })
            .collect()
    }
    fn basic(&self, b: &mut FuncBuilder, op: &BasicOp, target: &Type) -> Result<ValueRef> {
        match op {
            BasicOp::Opaque(_, x) | BasicOp::SubExp(x) => self.value(b, *x),
            BasicOp::BinOp(op, x, y) => {
                let a = self.value(b, *x)?;
                let c = self.value(b, *y)?;
                primitive::binary(b, *op, a, c)
            }
            BasicOp::CmpOp(op, x, y) => {
                let a = self.value(b, *x)?;
                let c = self.value(b, *y)?;
                primitive::compare(b, *op, a, c)
            }
            BasicOp::UnOp(op, x) => {
                let a = self.value(b, *x)?;
                primitive::unary(b, *op, a)
            }
            BasicOp::ConvOp(op, x) => {
                let a = self.value(b, *x)?;
                primitive::convert(b, *op, a)
            }
            BasicOp::Index(n, slice) => {
                let indices = self.indices(b, slice)?;
                let address = if let Some(memory) = self.arrays.get(n) {
                    self.address(b, memory, &indices)?
                } else if let [i] = indices.as_slice() {
                    *i
                } else {
                    return Err(invalid("index without array layout"));
                };
                self.read(b, self.var(*n)?, address, target)
            }
            BasicOp::ArrayLit(xs, _) => {
                let args = xs.iter().map(|x| self.value(b, *x)).collect::<Result<_>>()?;
                primitive::emit(b, OpTag::ArrayLit, args, target.clone())
            }
            BasicOp::ArrayVal(xs, _) => {
                let args = xs.iter().map(|x| primitive::literal(b, *x)).collect::<Result<_>>()?;
                primitive::emit(b, OpTag::ArrayLit, args, target.clone())
            }
            BasicOp::Assert(..) => Err(PlanError::Unsupported("runtime assertion in shader")),
            _ => Err(invalid(format!("missing storage for {op:?}"))),
        }
    }
    fn array_op(&self, b: &mut FuncBuilder, p: &PatElem<LetDecMem>, op: &BasicOp) -> Result<()> {
        let MemInfo::MemArray { memory, shape, .. } = &p.dec else {
            return Err(invalid("array pattern"));
        };
        let view = self.var(p.name)?;
        match op {
            BasicOp::Rearrange(..)
            | BasicOp::Reshape(..)
            | BasicOp::Index(..)
            | BasicOp::FlatIndex(..)
            | BasicOp::SubExp(_)
            | BasicOp::Scratch(..) => Ok(()),
            BasicOp::Update(safety, _, slice, x) => {
                let mut indices = vec![];
                for d in slice {
                    let DimIndex::Fix(i) = d else { break };
                    indices.push(self.extent(b, *i)?);
                }
                let value = self.value(b, *x)?;
                let write = |b: &mut FuncBuilder| self.write_slice(b, memory, &indices, value, *x);
                if *safety == crate::op::primitive::Safety::Safe {
                    let mut cond = ValueRef::Const(ConstantValue::Bool(true));
                    for (&i, &n) in indices.iter().zip(shape) {
                        let n = self.extent(b, n)?;
                        let valid = b.binary(BinaryOperator::Less, i, n, &types::bool_type())?;
                        cond = b.binary(BinaryOperator::LogicalAnd, cond, valid, &types::bool_type())?;
                    }
                    b.guard_if(cond, write)
                } else {
                    write(b)
                }
            }
            BasicOp::ArrayLit(xs, _) => {
                for (i, x) in xs.iter().enumerate() {
                    let v = self.value(b, *x)?;
                    self.write_slice(b, memory, &[ValueRef::u32(i as u32)], v, *x)?;
                }
                Ok(())
            }
            BasicOp::ArrayVal(xs, _) => {
                for (i, x) in xs.iter().enumerate() {
                    let v = primitive::literal(b, *x)?;
                    self.store(b, view, ValueRef::u32(i as u32), v)?;
                }
                Ok(())
            }
            BasicOp::Manifest(n, _) => self.write_slice(b, memory, &[], self.var(*n)?, SubExp::Var(*n)),
            BasicOp::Replicate(prefix, x) => {
                let dims = prefix.iter().map(|x| self.extent(b, *x)).collect::<Result<Vec<_>>>()?;
                let width = super::kernel::product(b, &dims)?;
                let value = self.value(b, *x)?;
                b.serial_range(width, |b, i| {
                    let idx = super::kernel::unflatten(b, i, &dims)?;
                    self.write_slice(b, memory, &idx, value, *x)
                })
            }
            BasicOp::Iota { start, stride, .. } => {
                let [n] = shape.as_slice() else {
                    return Err(invalid("iota rank"));
                };
                let width = self.extent(b, *n)?;
                let a = self.value(b, *start)?;
                let s = self.value(b, *stride)?;
                let ty = b.func().value_ref_type(a);
                b.serial_range(width, |b, index| {
                    let dest = self.address(b, memory, &[index])?;
                    let i = primitive::cast(b, index, &ty)?;
                    let delta = b.binary(BinaryOperator::Multiply, i, s, &ty)?;
                    let value = b.binary(BinaryOperator::Add, a, delta, &ty)?;
                    self.store(b, view, dest, value)
                })
            }
            _ => Err(invalid(format!("unsupported array expression {op:?}"))),
        }
    }
}
