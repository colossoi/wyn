//! SubExp substitution also traverses memory decorations. In a result
//! declaration only Free variables are in the surrounding environment.
use super::{children, eval, Child, Engine};
use crate::gpumem::{
    BasicOp, Body, Certs, DimIndex, ErrorMsgPart, Exp, Ext, ExtSize, FlatSlice, GpuMem, HostOp, IndexExp,
    KernelResult, Lmad, LoopForm, MemBound, MemInfo, MemOp, MemReturn, PrimExp, SegLevel, SegOp, SizeOp,
    Space, SubExp, Type, TypeBase,
};
use crate::op::primitive::PrimValue;

fn value<T>(exp: &PrimExp<T>) -> Option<PrimValue> {
    if let PrimExp::Value(v) = exp {
        Some(*v)
    } else {
        None
    }
}

fn fold<T: Clone + PartialEq>(exp: &mut PrimExp<T>, leaf: &impl Fn(&T) -> Option<PrimValue>) -> bool {
    use PrimExp::{BinOp, CmpOp, ConvOp, Fun, Leaf, UnOp, Value};
    let mut changed = false;
    let new = match exp {
        Leaf(v, _) => leaf(v).map(Value),
        Value(_) => None,
        BinOp(op, x, y) => {
            changed = fold(x, leaf) | fold(y, leaf);
            match (value(x), value(y)) {
                (Some(a), Some(b)) => eval::binary(*op, a, b).map(Value),
                _ => eval::identity(*op, x.as_ref(), y.as_ref(), value),
            }
        }
        CmpOp(op, x, y) => {
            changed = fold(x, leaf) | fold(y, leaf);
            value(x).zip(value(y)).and_then(|(a, b)| eval::compare(*op, a, b)).map(Value)
        }
        ConvOp(op, x) => {
            changed = fold(x, leaf);
            value(x).and_then(|a| eval::convert(*op, a)).map(Value)
        }
        UnOp(op, x) => {
            changed = fold(x, leaf);
            value(x).and_then(|a| eval::unary(*op, a)).map(Value)
        }
        Fun(name, args, _) => {
            for arg in &mut *args {
                changed |= fold(arg, leaf);
            }
            args.iter()
                .map(value)
                .collect::<Option<Vec<_>>>()
                .and_then(|a| eval::function(name, &a))
                .map(Value)
        }
    };
    if let Some(new) = new {
        *exp = new;
        true
    } else {
        changed
    }
}

fn layout<T: Clone + PartialEq>(
    lmad: &mut Lmad<IndexExp<T>>,
    leaf: impl Fn(&T) -> Option<PrimValue>,
) -> bool {
    let mut changed = fold(&mut lmad.offset.0, &leaf);
    for dim in &mut lmad.dims {
        changed |= fold(&mut dim.stride.0, &leaf);
        changed |= fold(&mut dim.shape.0, &leaf);
    }
    changed
}

impl Engine<'_> {
    pub(super) fn certs(&mut self, certs: &mut Certs) {
        self.aliases(certs);
        let before = certs.len();
        certs.retain(|c| !matches!(self.values.get(c), Some(SubExp::Constant(PrimValue::Unit))));
        self.changed |= before != certs.len();
    }
    fn sub(&mut self, x: &mut SubExp) {
        if let SubExp::Var(v) = x {
            if let Some(&new) = self.values.get(v) {
                self.changed |= *x != new;
                *x = new;
            }
        }
    }
    fn shape(&mut self, dims: &mut [SubExp]) {
        for x in dims {
            self.sub(x);
        }
    }
    fn types(&mut self, ts: &mut [Type]) {
        for t in ts {
            match t {
                TypeBase::Acc(_, ds, els, _) => {
                    self.shape(ds);
                    self.types(els);
                }
                TypeBase::Array(_, ds, _) => self.shape(ds),
                TypeBase::Mem(space) => self.space(space),
                TypeBase::Prim(_) => {}
            }
        }
    }
    fn space(&mut self, space: &mut Space) {
        if let Space::Scalar(shape, _) = space {
            self.shape(shape);
        }
    }
    pub(super) fn bound<U>(&mut self, t: &mut MemBound<U>) {
        self.aliases(t);
        match t {
            MemInfo::MemMem(space) => self.space(space),
            MemInfo::MemArray { shape, memory, .. } => {
                self.shape(shape);
                for x in shape {
                    if let SubExp::Var(v) = x {
                        self.sizes.insert(*v);
                    }
                }
                self.changed |= layout(&mut memory.lmad, |v| super::constant(*self.values.get(v)?));
            }
            MemInfo::MemAcc {
                index_space,
                elements,
                ..
            } => {
                self.shape(index_space);
                self.types(elements);
            }
            MemInfo::MemPrim(_) => {}
        }
    }
    pub(super) fn return_type<U>(&mut self, t: &mut MemInfo<ExtSize, U, MemReturn>) {
        self.aliases(t);
        match t {
            MemInfo::MemMem(space) => self.space(space),
            MemInfo::MemArray { shape, memory, .. } => {
                for d in shape {
                    if let Ext::Free(x) = d {
                        self.sub(x);
                    }
                }
                let lmad = match memory {
                    MemReturn::ReturnsInBlock(_, lm) => lm,
                    MemReturn::ReturnsNewBlock(space, _, lm) => {
                        self.space(space);
                        lm
                    }
                };
                self.changed |= layout(lmad, |v| match v {
                    Ext::Free(v) => super::constant(*self.values.get(v)?),
                    Ext::Ext(_) => None,
                });
            }
            MemInfo::MemAcc {
                index_space,
                elements,
                ..
            } => {
                self.shape(index_space);
                self.types(elements);
            }
            MemInfo::MemPrim(_) => {}
        }
    }

    pub(super) fn body(&mut self, b: &mut Body<GpuMem>) {
        self.stms(&mut b.stms);
        for r in &mut b.results {
            self.sub(&mut r.value);
            self.certs(&mut r.certs);
        }
    }

    fn slice(&mut self, slice: &mut [DimIndex<SubExp>]) {
        for d in slice {
            match d {
                DimIndex::Fix(i) => self.sub(i),
                DimIndex::Slice {
                    start,
                    length,
                    stride,
                } => {
                    self.sub(start);
                    self.sub(length);
                    self.sub(stride);
                }
            }
        }
    }
    fn flat(&mut self, slice: &mut FlatSlice<SubExp>) {
        self.sub(&mut slice.offset);
        for d in &mut slice.dims {
            self.sub(&mut d.length);
            self.sub(&mut d.stride);
        }
    }
    fn operands(&mut self, op: &mut BasicOp) {
        match op {
            BasicOp::SubExp(x) | BasicOp::Opaque(_, x) | BasicOp::UnOp(_, x) | BasicOp::ConvOp(_, x) => {
                self.sub(x)
            }
            BasicOp::BinOp(_, x, y) | BasicOp::CmpOp(_, x, y) => {
                self.sub(x);
                self.sub(y);
            }
            BasicOp::ArrayLit(xs, t) => {
                self.shape(xs);
                self.types(std::slice::from_mut(t));
            }
            BasicOp::ArrayVal(..) | BasicOp::Rearrange(..) | BasicOp::Manifest(..) => {}
            BasicOp::Assert(cond, parts) => {
                self.sub(cond);
                for p in parts {
                    if let ErrorMsgPart::Value(_, x) = p {
                        self.sub(x);
                    }
                }
            }
            BasicOp::Index(_, ds) => self.slice(ds),
            BasicOp::Update(_, _, ds, x) => {
                self.slice(ds);
                self.sub(x);
            }
            BasicOp::FlatIndex(_, slice) | BasicOp::FlatUpdate(_, slice, _) => self.flat(slice),
            BasicOp::Concat { length, .. } => self.sub(length),
            BasicOp::Iota {
                length,
                start,
                stride,
                ..
            } => {
                self.sub(length);
                self.sub(start);
                self.sub(stride);
            }
            BasicOp::Replicate(ds, x) => {
                self.shape(ds);
                self.sub(x);
            }
            BasicOp::Scratch(_, ds) => self.shape(ds),
            BasicOp::Reshape(_, new) => {
                self.shape(&mut new.shape);
                for sp in &mut new.splices {
                    self.shape(&mut sp.insert);
                }
            }
            BasicOp::UpdateAcc(_, _, idx, xs) => {
                self.shape(idx);
                self.shape(xs);
            }
        }
    }
    fn seg_op(&mut self, op: &mut SegOp<GpuMem>) {
        let (level, space, ts) = match op {
            SegOp::SegMap(l, s, t, _) => (l, s, t),
            SegOp::SegRed(l, s, t, _, ops) | SegOp::SegScan(l, s, t, _, ops) => {
                for o in ops {
                    self.shape(&mut o.neutral);
                    self.shape(&mut o.shape);
                }
                (l, s, t)
            }
            SegOp::SegHist(l, s, t, _, ops) => {
                for o in ops {
                    self.shape(&mut o.shape);
                    self.sub(&mut o.race_factor);
                    self.shape(&mut o.neutral);
                    self.shape(&mut o.op_shape);
                }
                (l, s, t)
            }
        };
        if let SegLevel::Thread(_, Some(grid)) | SegLevel::Block(_, Some(grid)) = level {
            self.sub(&mut grid.block_size.0);
            self.sub(&mut grid.num_blocks.0);
        }
        for (_, d) in &mut space.dimensions {
            self.sub(d);
        }
        self.types(ts);
    }
    fn kernel_result(&mut self, r: &mut KernelResult) {
        match r {
            KernelResult::Returns(_, certs, x) => {
                self.certs(certs);
                self.sub(x);
            }
            KernelResult::TileReturns { certs, dims, .. } => {
                self.certs(certs);
                for (a, b) in dims {
                    self.sub(a);
                    self.sub(b);
                }
            }
            KernelResult::RegTileReturns { certs, dims, .. } => {
                self.certs(certs);
                for (a, b, c) in dims {
                    self.sub(a);
                    self.sub(b);
                    self.sub(c);
                }
            }
        }
    }
    pub(super) fn expression(&mut self, exp: &mut Exp<GpuMem>) {
        match exp {
            Exp::BasicOp(op) => return self.operands(op),
            Exp::Apply {
                function,
                args,
                returns,
                ..
            } => {
                for (x, _) in &mut *args {
                    self.sub(x);
                }
                for (rt, _) in returns {
                    self.return_type(rt);
                }
                if self.mode == super::Mode::Simplify && !self.functions.contains(function) {
                    let value = match &args[..] {
                        [(SubExp::Constant(PrimValue::Bool(cond)), _), (x, _), (y, _)]
                            if eval::conditional(function) =>
                        {
                            Some(if *cond { *x } else { *y })
                        }
                        _ => args
                            .iter()
                            .map(|(x, _)| super::constant(*x))
                            .collect::<Option<Vec<_>>>()
                            .and_then(|a| eval::function(function, &a))
                            .map(SubExp::Constant),
                    };
                    if let Some(value) = value {
                        *exp = Exp::BasicOp(BasicOp::SubExp(value));
                        self.changed = true;
                    }
                }
                return;
            }
            Exp::Loop { params, form, .. } => {
                for (p, x) in params {
                    self.sub(x);
                    self.bound(&mut p.dec);
                }
                if let LoopForm::For { bound, .. } = form {
                    self.sub(bound);
                }
            }
            Exp::Match { scrutinees, dec, .. } => {
                self.shape(scrutinees);
                for rt in &mut dec.returns {
                    self.return_type(rt);
                }
            }
            Exp::WithAcc(inputs, _) => {
                for i in inputs {
                    self.shape(&mut i.index_space);
                    if let Some((_, neutral)) = &mut i.combine {
                        self.shape(neutral);
                    }
                }
            }
            Exp::Op(op) => match &mut **op {
                MemOp::Alloc { bytes, space } => {
                    self.sub(bytes);
                    self.space(space);
                    return;
                }
                MemOp::Inner(HostOp::SegOp(op)) => self.seg_op(op),
                MemOp::Inner(HostOp::GpuBody(ts, _)) => self.types(ts),
                MemOp::Inner(HostOp::OtherOp(x)) => match *x {},
                MemOp::Inner(HostOp::SizeOp(op)) => {
                    match op {
                        SizeOp::CmpSizeLe(_, _, x) => self.sub(x),
                        SizeOp::CalcNumBlocks {
                            width, block_size, ..
                        } => {
                            self.sub(width);
                            self.sub(block_size);
                        }
                        SizeOp::GetSize(..) | SizeOp::GetSizeMax(..) => {}
                    }
                    return;
                }
            },
        }
        self.bind_indices(exp);
        let repeated = matches!(exp, Exp::Loop { .. } | Exp::WithAcc(..))
            || matches!(exp,Exp::Op(op) if matches!(&**op,MemOp::Inner(HostOp::SegOp(_))));
        self.loop_depth += usize::from(repeated);
        children(exp, |child| {
            let saved = self.unavailable.clone();
            let sizes = self.sizes.clone();
            match child {
                Child::Local(b) | Child::GpuBody(b) => self.body(b),
                Child::Lambda(l) | Child::Combiner(l) => {
                    for p in &mut l.params {
                        self.bound(&mut p.dec);
                        self.types.insert(p.name, p.dec.clone());
                        self.depth.insert(p.name, self.loop_depth);
                    }
                    self.body(&mut l.body);
                    self.types(&mut l.return_types);
                }
                Child::Kernel(k) => {
                    let outer = self.in_kernel;
                    self.in_kernel = true;
                    self.stms(&mut k.stms);
                    for r in &mut k.results {
                        self.kernel_result(r);
                    }
                    self.aliases(&mut k.results);
                    self.in_kernel = outer;
                }
            }
            self.unavailable = saved;
            self.sizes = sizes;
        });
        self.loop_depth -= usize::from(repeated);
    }
}
