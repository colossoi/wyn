//! Check whether writes can move across existing references to a destination.
//! A view creates an alias, not a read. Track the slice actually accessed by
//! each load or store, and reject unknown accesses to overlapping storage.
use super::layout::{self, add, constant, index, lit, Size};
use super::overlap::{disjoint, endpoint_in_bounds, equal, less, nonnegative};
use super::{Plan, Region};
use crate::gpumem::passes::used_names;
use crate::gpumem::{
    ArrayIn, BasicOp, DimIndex, Exp, GpuMem, HostOp, KernelBody, KernelResult, Lmad, LoopForm, MemOp,
    SegOp, SegSpace, SubExp, VName,
};
use crate::op::primitive::CmpOp;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Default)]
pub(super) struct Bounds {
    pub(super) nonnegative: HashSet<VName>,
    pub(super) upper: HashMap<VName, Size>,
}

impl Bounds {
    pub(super) fn dimension(&mut self, index: VName, bound: SubExp) {
        self.nonnegative.insert(index);
        self.upper.insert(index, add(layout::index(bound), lit(-1)));
    }

    fn assertion(&mut self, region: &Region<'_>, condition: VName) {
        let Some(&i) = region.defs.get(&condition) else {
            return;
        };
        let Exp::BasicOp(BasicOp::CmpOp(cmp, a, b)) = region.stms[i].exp else {
            return;
        };
        match (cmp, a, b) {
            (CmpOp::Slt(_), SubExp::Var(x), y) => {
                self.upper.insert(x, add(index(y), lit(-1)));
            }
            (CmpOp::Sle(_), SubExp::Var(x), y) => {
                self.upper.insert(x, index(y));
            }
            (CmpOp::Slt(_) | CmpOp::Sle(_), x, SubExp::Var(y))
                if constant(&index(x)).is_some_and(|n| n >= 0) =>
            {
                self.nonnegative.insert(y);
            }
            _ => {}
        }
    }

    // A checked write can be performed early only if its entire slice
    // is in bounds. This also covers negative strides and full dynamic slices.
    fn covers(&self, shape: &[SubExp], slice: &[DimIndex<SubExp>]) -> bool {
        let nonneg = |x: &Size| nonnegative(x, self);
        slice.len() <= shape.len()
            && shape.iter().zip(slice).all(|(&n, d)| {
                let n = index(n);
                let inside = |x: &Size| nonneg(x) && less(x, &n, self);
                match d {
                    DimIndex::Fix(x) => inside(&index(*x)),
                    DimIndex::Slice {
                        start,
                        length,
                        stride,
                    } => {
                        let (s, l, t) = (index(*start), index(*length), index(*stride));
                        if constant(&l) == Some(0) {
                            return true;
                        }
                        if constant(&s) == Some(0) && equal(&n, &l) && constant(&t) == Some(1) {
                            return true;
                        }
                        inside(&s) && endpoint_in_bounds(&s, &l, &t, &n, self)
                    }
                }
            })
    }
}

impl Region<'_> {
    pub(super) fn in_bounds(&self, source: VName, slc: &[DimIndex<SubExp>], before: usize) -> bool {
        let Some(array) = self.scope.arrays.get(&source) else {
            return false;
        };
        let mut facts = self.scope.bounds.clone();
        for s in &self.stms[..before] {
            if let Exp::BasicOp(BasicOp::Assert(SubExp::Var(cond), _)) = s.exp {
                facts.assertion(self, cond);
            }
        }
        facts.covers(&array.shape, slc)
    }

    pub(super) fn pointwise(
        &self,
        space: &SegSpace,
        kernel: &KernelBody<GpuMem>,
        dst: &Lmad,
    ) -> Vec<(VName, Lmad)> {
        if !matches!(kernel.results.as_slice(), [KernelResult::Returns(..)]) {
            return vec![];
        }
        kernel
            .stms
            .iter()
            .filter_map(|s| {
                let Exp::BasicOp(BasicOp::Index(x, slc)) = &s.exp else {
                    return None;
                };
                let output = s.pattern.first()?.name;
                let array = self.scope.arrays.get(x)?;
                let placed = point_layout(slc, space, dst)?;
                (array.shape.len() == placed.dims.len()
                    && array.shape.iter().zip(&placed.dims).all(|(&n, d)| equal(&index(n), &d.shape))
                    && self.analysis.last_use(output, *x)
                    && self.analysis.last_use(output, array.memory.block)
                    && self.own_reads(
                        space,
                        kernel,
                        &ArrayIn {
                            block: array.memory.block,
                            lmad: dst.clone(),
                        },
                        None,
                        Some((*x, &placed)),
                    ))
                .then_some((*x, placed))
            })
            .collect()
    }

    fn own_reads(
        &self,
        space: &SegSpace,
        kernel: &KernelBody<GpuMem>,
        dst: &ArrayIn,
        plan: Option<&Plan>,
        proposed: Option<(VName, &Lmad)>,
    ) -> bool {
        let target = |v| {
            let memory = plan
                .and_then(|p| p.arrays.get(&v).map(|a| &a.memory))
                .or_else(|| self.scope.arrays.get(&v).map(|a| &a.memory));
            memory.filter(|m| m.block == dst.block)
        };
        for stm in &kernel.stms {
            for v in used_names(stm) {
                if v == dst.block {
                    return false;
                }
                let Some(src) = target(v) else { continue };
                let Exp::BasicOp(BasicOp::Index(x, slc)) = &stm.exp else {
                    return false;
                };
                let lmad = match proposed {
                    Some((name, layout)) if name == v => layout,
                    Some(_) => return false,
                    None => &src.lmad,
                };
                if *x != v || point_layout(slc, space, &dst.lmad).as_ref() != Some(lmad) {
                    return false;
                }
            }
        }
        !used_names(&kernel.results).into_iter().any(|v| target(v).is_some() || v == dst.block)
    }

    // Proving disjointness with an arbitrary iteration variable establishes
    // that all iterations (including future ones) leave our slice alone.
    fn nested_clear(&self, exp: &Exp<GpuMem>, dst: &ArrayIn, plan: &Plan, facts: &Bounds) -> bool {
        let touches = |v| self.memory(plan, v).is_some_and(|m| m.block == dst.block);
        let mut scope = self.scope.clone();
        scope.bounds = facts.clone();
        match exp {
            Exp::Loop { params, form, body } => {
                if let LoopForm::For { index, bound, .. } = form {
                    scope.bounds.dimension(*index, *bound);
                }
                for (p, seed) in params {
                    if matches!(seed,SubExp::Var(v) if touches(*v)) {
                        return false;
                    }
                    scope.bind(p.name, &p.dec);
                }
                let child = Region::new(self.analysis, &scope, &body.stms);
                !used_names(&body.results)
                    .into_iter()
                    .any(|v| child.memory(plan, v).is_some_and(|m| m.block == dst.block))
                    && child.unobserved(0, body.stms.len(), dst, plan, false)
            }
            Exp::Match { cases, default, .. } => {
                cases.iter().map(|c| &c.body).chain([default]).all(|body| {
                    let child = Region::new(self.analysis, &scope, &body.stms);
                    !used_names(&body.results)
                        .into_iter()
                        .any(|v| child.memory(plan, v).is_some_and(|m| m.block == dst.block))
                        && child.unobserved(0, body.stms.len(), dst, plan, false)
                })
            }
            Exp::Op(op) => match &**op {
                MemOp::Inner(HostOp::SegOp(seg)) => {
                    let (space, kernel) = match seg {
                        SegOp::SegMap(_, space, _, k) => (space, k),
                        SegOp::SegRed(_, space, _, k, ops) | SegOp::SegScan(_, space, _, k, ops) => {
                            if ops.iter().any(|o| {
                                used_names(&o.lambda).into_iter().chain(used_names(&o.neutral)).any(touches)
                            }) {
                                return false;
                            }
                            (space, k)
                        }
                        SegOp::SegHist(_, space, _, k, ops) => {
                            if ops.iter().any(|o| {
                                used_names(&o.op)
                                    .into_iter()
                                    .chain(used_names(&o.neutral))
                                    .chain(o.destinations.iter().copied())
                                    .any(touches)
                            }) {
                                return false;
                            }
                            (space, k)
                        }
                    };
                    for &(i, n) in &space.dimensions {
                        scope.bounds.dimension(i, n);
                    }
                    let child = Region::new(self.analysis, &scope, &kernel.stms);
                    !used_names(&kernel.results)
                        .into_iter()
                        .any(|v| child.memory(plan, v).is_some_and(|m| m.block == dst.block))
                        && child.unobserved(0, kernel.stms.len(), dst, plan, false)
                }
                _ => false,
            },
            _ => false,
        }
    }

    pub(super) fn clear(&self, start: usize, end: usize, dst: &ArrayIn, plan: &Plan) -> bool {
        self.unobserved(start, end, dst, plan, true)
    }

    fn unobserved(&self, start: usize, end: usize, dst: &ArrayIn, plan: &Plan, producer: bool) -> bool {
        let mut facts = self.scope.bounds.clone();
        for (i, s) in self.stms[..end].iter().enumerate() {
            if let Exp::BasicOp(BasicOp::Assert(SubExp::Var(cond), _)) = s.exp {
                facts.assertion(self, cond);
            }
            if i < start {
                continue;
            }
            let alias = matches!(&s.exp,Exp::BasicOp(op) if layout::alias(op).is_some());
            if !alias && !matches!(&s.exp, Exp::BasicOp(BasicOp::Scratch(..))) {
                for out in &s.pattern {
                    if self
                        .memory(plan, out.name)
                        .is_some_and(|m| m.block == dst.block && !disjoint(&m.lmad, &dst.lmad, &facts))
                    {
                        return false;
                    }
                }
            }
            let reads = used_names(&s.exp);
            if reads.contains(&dst.block) && !self.nested_clear(&s.exp, dst, plan, &facts) {
                return false;
            }
            for x in reads {
                let Some(mem) = self.memory(plan, x).filter(|m| m.block == dst.block) else {
                    continue;
                };
                let access = match &s.exp {
                    Exp::BasicOp(BasicOp::Index(v, _) | BasicOp::FlatIndex(v, _))
                        if *v == x && s.pattern.iter().any(|p| self.scope.arrays.contains_key(&p.name)) =>
                    {
                        continue
                    }
                    Exp::BasicOp(BasicOp::Index(v, slc) | BasicOp::Update(_, v, slc, _)) if *v == x => {
                        layout::slice(&mem.lmad, slc)
                    }
                    Exp::BasicOp(BasicOp::FlatIndex(v, slc) | BasicOp::FlatUpdate(v, slc, _))
                        if *v == x =>
                    {
                        layout::flat_slice(&mem.lmad, slc)
                    }
                    Exp::BasicOp(op) if layout::alias(op) == Some(x) => continue,
                    Exp::Op(op)
                        if producer
                            && i == start
                            && matches!(&**op,
                        MemOp::Inner(HostOp::SegOp(SegOp::SegMap(_,space,_,kernel)))
                        if matches!(kernel.results.as_slice(),[KernelResult::Returns(..)])
                        && self.own_reads(space,kernel,dst,Some(plan),None)) =>
                    {
                        continue
                    }
                    _ => Some(mem.lmad.clone()),
                };
                if !access.is_some_and(|a| disjoint(&a, &dst.lmad, &facts))
                    && !self.nested_clear(&s.exp, dst, plan, &facts)
                {
                    return false;
                }
            }
        }
        true
    }
}

// The producer can be stored transposed. Reorder its physical axes so
// reading x[j,i] and writing y[i,j] touch exactly the same cell per thread.
fn point_layout(slc: &[DimIndex<SubExp>], space: &SegSpace, dst: &Lmad) -> Option<Lmad> {
    if slc.len() != space.dimensions.len() || slc.len() != dst.dims.len() {
        return None;
    }
    let mut assigned = HashSet::new();
    let mut dims = Vec::new();
    for d in slc {
        let DimIndex::Fix(SubExp::Var(index)) = d else {
            return None;
        };
        if !assigned.insert(*index) {
            return None;
        }
        let axis = space.dimensions.iter().position(|(i, _)| i == index)?;
        dims.push(dst.dims[axis].clone());
    }
    Some(Lmad {
        offset: dst.offset.clone(),
        dims,
    })
}
