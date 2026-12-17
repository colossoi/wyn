//! Expand per-worker allocations and make the resulting memory layouts explicit.
//! Size computations run outside the kernel. Kernel-dependent sizes require a
//! segmented maximum over the same logical iteration space.
#[path = "expand_allocations/rebase.rs"]
mod rebase;
#[path = "expand_allocations/slice.rs"]
mod slice;

use super::explicit_allocations::{shared, Builder};
use super::walk::{children, Child, Names};
use super::{used_names, Fresh};
use crate::gpumem::allocations::Builder as Allocate;
use crate::gpumem::{
    ArrayIn, BasicOp, BlockSize, Exp, GpuMem, GpuMemProgram, HostOp, KernelBody, KernelGrid, Lambda,
    MatchSort, MemBound, MemInfo, MemOp, NumBlocks, PrimExp, SegLevel, SegOp, SegSpace, Shape, SizeClass,
    SizeOp, Space, StmAux, Stms, SubExp, VName, WithAccInput,
};
use crate::op::primitive::{BinOp, IntType, IntValue, Overflow, PrimType, PrimValue};
use std::collections::{HashMap, HashSet};

const I64: PrimType = PrimType::Int(IntType::I64);
const MUL: BinOp = BinOp::Mul(IntType::I64, Overflow::Undefined);
const ADD: BinOp = BinOp::Add(IntType::I64, Overflow::Undefined);

#[derive(Debug, thiserror::Error)]
pub enum ExpansionError {
    #[error("allocation size {0:?} depends on a value that cannot be sliced out of its enclosing {1}")]
    Unsliceable(SubExp, &'static str),
    #[error("invalid memory representation during allocation expansion: {0}")]
    Invalid(&'static str),
    #[error("expanded allocation size exceeds the i64 range")]
    Overflow,
}

use ExpansionError::{Invalid, Unsliceable};

#[cfg(test)]
pub(super) fn expand_allocations(program: &mut GpuMemProgram) -> Result<(), ExpansionError> {
    let mut fresh = Fresh::new(program);
    run_pass(program, &mut fresh)
}

pub(super) fn run_pass(program: &mut GpuMemProgram, fresh: &mut Fresh) -> Result<(), ExpansionError> {
    let mut pass = Expand {
        fresh,
        scope: Scope::default(),
    };
    pass.transform(&mut program.constants)?;
    for function in &mut program.functions {
        for p in &function.params {
            pass.scope.remember(p.name, &p.dec);
        }
        pass.transform(&mut function.body.stms)?;
    }
    super::simplify::copy_propagate(program, fresh);
    Ok(())
}

/// Every binding in a GPUMem program has a globally unique name. Nested
/// scopes can share one table without shadowing one another.
#[derive(Default)]
struct Scope {
    spaces: HashMap<VName, Space>,
    arrays: HashMap<VName, (PrimType, Shape, ArrayIn)>,
}

impl Scope {
    fn remember<U>(&mut self, name: VName, dec: &MemBound<U>) {
        match dec {
            MemInfo::MemMem(space) => {
                self.spaces.insert(name, space.clone());
            }
            MemInfo::MemArray {
                element,
                shape,
                memory,
                ..
            } => {
                self.arrays.insert(name, (*element, shape.clone(), memory.clone()));
            }
            MemInfo::MemPrim(_) | MemInfo::MemAcc { .. } => {}
        }
    }

    fn space(&self, block: VName) -> Result<Space, ExpansionError> {
        let Some(space) = self.spaces.get(&block) else {
            return Err(Invalid("unbound memory block"));
        };
        Ok(space.clone())
    }
}

struct Expand<'a> {
    fresh: &'a mut Fresh,
    scope: Scope,
}

impl Expand<'_> {
    fn transform(&mut self, stms: &mut Stms<GpuMem>) -> Result<(), ExpansionError> {
        let mut output = Vec::with_capacity(stms.len());
        for mut stm in stms.drain(..) {
            match &mut stm.exp {
                Exp::Match {
                    cases, default, dec, ..
                } => {
                    // Equivalent versions can be discarded independently.
                    let mut valid = vec![];
                    for mut case in cases.drain(..) {
                        match self.transform(&mut case.body.stms) {
                            Ok(()) => valid.push(case),
                            Err(_) if dec.sort == MatchSort::Equiv => {}
                            Err(e) => return Err(e),
                        }
                    }
                    if let Err(e) = self.transform(&mut default.stms) {
                        if dec.sort != MatchSort::Equiv {
                            return Err(e);
                        }
                        let Some(last) = valid.pop() else {
                            return Err(e);
                        };
                        *default = last.body;
                    }
                    *cases = valid;
                }
                Exp::Loop { params, body, form } => {
                    for (param, _) in params.iter() {
                        self.scope.remember(param.name, &param.dec);
                    }
                    self.transform(&mut body.stms)?;
                    if !stm.aux.attrs.contains(&crate::gpumem::Attr::Name("host_loop".into())) {
                        self.loop_allocations(params, form, body, &mut output);
                    }
                }
                Exp::WithAcc(inputs, lam) => {
                    for param in &lam.params {
                        self.scope.remember(param.name, &param.dec);
                    }
                    self.transform(&mut lam.body.stms)?;
                    for input in inputs {
                        self.combiner(input, &stm.aux, &mut output)?;
                    }
                }
                Exp::Op(op) => match &mut **op {
                    MemOp::Inner(HostOp::SegOp(seg)) => self.kernel(seg, &stm.aux, &mut output)?,
                    MemOp::Inner(HostOp::GpuBody(_, body)) => self.transform(&mut body.stms)?,
                    MemOp::Inner(HostOp::OtherOp(x)) => match *x {},
                    MemOp::Alloc { .. } | MemOp::Inner(HostOp::SizeOp(_)) => {}
                },
                Exp::Apply { .. } | Exp::BasicOp(_) => {}
            }
            for p in &stm.pattern {
                self.scope.remember(p.name, &p.dec);
            }
            output.push(stm);
        }
        *stms = output;
        Ok(())
    }

    /// Sequential device loops cannot allocate storage. Hoist the capacity
    /// while keeping the live dimensions in the body. A suffix of an array
    /// is bounded by its input, including when the suffix is empty.
    fn loop_allocations(
        &mut self,
        params: &[(crate::gpumem::FParam<GpuMem>, SubExp)],
        form: &crate::gpumem::LoopForm,
        body: &mut crate::gpumem::Body<GpuMem>,
        outer: &mut Stms<GpuMem>,
    ) {
        use crate::gpumem::LoopForm;
        let mut local = bound_names(body);
        local.extend(params.iter().map(|(p, _)| p.name));
        let mut limits = HashMap::new();
        if let LoopForm::For { index, bound, .. } = form {
            local.insert(*index);
            limits.insert(*index, prim(*bound));
        }
        let mut maxima = HashMap::new();
        for s in &body.stms {
            if let ([p], Exp::BasicOp(BasicOp::BinOp(BinOp::UMax(_), a, b))) = (&s.pattern[..], &s.exp) {
                maxima.insert(p.name, (*a, *b));
            }
        }
        for ((param, seed), back) in params.iter().zip(&body.results) {
            let x = SubExp::Var(param.name);
            let shrinking = body.stms.iter().any(|s| {
                let ([p], Exp::BasicOp(BasicOp::BinOp(BinOp::Sub(..), SubExp::Var(m), start))) =
                    (&s.pattern[..], &s.exp)
                else {
                    return false;
                };
                back.value == SubExp::Var(p.name)
                    && maxima.get(m).is_some_and(|pair| *pair == (x, *start) || *pair == (*start, x))
            });
            if shrinking || back.value == x {
                limits.insert(param.name, prim(*seed));
                if let SubExp::Var(v) = back.value {
                    limits.insert(v, prim(*seed));
                }
            }
        }
        let mut inner = vec![];
        for mut s in body.stms.drain(..) {
            let bound = |x: SubExp| match x {
                SubExp::Var(v) if local.contains(&v) => limits.get(&v).cloned(),
                _ => Some(prim(x)),
            };
            if s.aux.certs.is_empty() {
                if let Exp::Op(op) = &mut s.exp {
                    if let MemOp::Alloc {
                        space,
                        bytes: bytes @ SubExp::Var(_),
                    } = op.as_mut()
                    {
                        if let Some(size) = bound(*bytes).filter(|_| {
                            matches!(space, Space::Default)
                                || matches!(space, Space::Named(s) if s == "device")
                        }) {
                            *bytes = super::walk::emit_prim(&size, outer, self.fresh, &s.aux).0;
                            outer.push(s);
                            continue;
                        }
                    }
                }
                if let ([p], Exp::BasicOp(op)) = (&s.pattern[..], &s.exp) {
                    let limit = match *op {
                        BasicOp::BinOp(BinOp::Mul(IntType::I64, _), a, b) => {
                            bound(a).zip(bound(b)).map(|(x, y)| binary(MUL, x, y))
                        }
                        BasicOp::ConvOp(op, SubExp::Var(v)) if limits.contains_key(&v) => {
                            Some(PrimExp::ConvOp(op, Box::new(limits[&v].clone())))
                        }
                        _ => None,
                    };
                    if let Some(x) = limit {
                        limits.insert(p.name, x);
                    }
                }
            }
            inner.push(s);
        }
        body.stms = inner;
    }

    fn kernel(
        &mut self,
        seg: &mut SegOp<GpuMem>,
        aux: &StmAux<()>,
        outer: &mut Stms<GpuMem>,
    ) -> Result<(), ExpansionError> {
        let mut local = bound_names(seg);
        let (level, space, kernel, mut ops) = bodies(seg);
        let is_block = matches!(level, SegLevel::Block(..));
        let slot = match level {
            SegLevel::Block(_, grid) | SegLevel::Thread(_, grid) => grid,
            SegLevel::ThreadInBlock(_) => {
                return Err(Invalid("thread-in-block without an enclosing block"))
            }
        };
        let mut allocations = Vec::new();
        let user = if is_block { User::Block(space.flat) } else { User::Thread(space.flat) };
        collect(&mut kernel.stms, user, &local, &mut allocations)?;
        for op in &mut ops {
            collect(&mut op.body.stms, user, &local, &mut allocations)?;
        }
        if allocations.is_empty() {
            return Ok(());
        }

        let mut builder = Builder::new(self.fresh, aux);
        hoist_uniform_sizes(&mut kernel.stms, &mut local, &allocations, &mut builder.prefix);
        let grid = slot.get_or_insert_with(|| builder.grid());
        let blocks = grid.num_blocks.0;
        let size = grid.block_size.0;
        let threads = builder.product(blocks, size)?;
        let mut offsets = HashMap::new();
        let mut varying = vec![];
        for alloc in allocations {
            if matches!(alloc.bytes, SubExp::Var(v) if local.contains(&v)) {
                if is_block {
                    return Err(Unsliceable(alloc.bytes, "block kernel"));
                }
                varying.push(alloc);
                continue;
            }
            let (id, users) = match alloc.user {
                User::Thread(index) => (leaf(index), threads),
                User::Block(index) => (leaf(index), blocks),
                User::Lane {
                    lane, in_block: true, ..
                } if shared(&alloc.space) => (leaf(lane), size),
                User::Lane { group, lane, .. } => (
                    binary(ADD, binary(MUL, leaf(group), prim(size)), leaf(lane)),
                    threads,
                ),
                User::Accumulator => return Err(Invalid("unexpected accumulator allocation")),
            };
            let total = builder.product(alloc.bytes, users)?;
            offsets.insert(alloc.block, (id, prim(users)));
            builder.block(alloc.block, total, alloc.space);
        }
        let mut shared_stms = builder.shared;
        outer.append(&mut builder.prefix);
        if !varying.is_empty() {
            shared_stms.extend(self.variable_sizes(
                space,
                &mut kernel.stms,
                varying,
                threads,
                aux,
                &mut offsets,
                outer,
            )?);
        }

        self.rebase(&mut kernel.stms, &mut offsets)?;
        for op in ops {
            self.rebase_lambda(op, &mut offsets)?;
        }
        if !shared_stms.is_empty() {
            shared_stms.append(&mut kernel.stms);
            kernel.stms = shared_stms;
        }
        Ok(())
    }

    fn combiner(
        &mut self,
        input: &mut WithAccInput<GpuMem>,
        aux: &StmAux<()>,
        output: &mut Stms<GpuMem>,
    ) -> Result<(), ExpansionError> {
        let Some((lambda, _)) = &mut input.combine else {
            return Ok(());
        };
        let local = bound_names(lambda);
        let mut allocations = vec![];
        collect(&mut lambda.body.stms, User::Accumulator, &local, &mut allocations)?;
        if allocations.is_empty() {
            return Ok(());
        }
        let Some(indices) = lambda.params.get(..input.index_space.len()) else {
            return Err(Invalid("missing accumulator indices"));
        };
        let mut builder = Builder::new(self.fresh, aux);
        let mut users = n(1);
        let mut id = prim(n(0));
        for (dim, param) in input.index_space.iter().zip(indices) {
            if param.dec != MemInfo::MemPrim(I64) {
                return Err(Invalid("non-i64 accumulator index"));
            }
            users = builder.product(users, *dim)?;
            id = binary(ADD, binary(MUL, id, prim(*dim)), leaf(param.name));
        }
        let mut offsets = HashMap::new();
        for a in allocations {
            if matches!(a.bytes,SubExp::Var(v) if local.contains(&v)) {
                return Err(Unsliceable(a.bytes, "accumulator combiner"));
            }
            let total = builder.product(a.bytes, users)?;
            offsets.insert(a.block, (id.clone(), prim(users)));
            builder.block(a.block, total, a.space);
        }
        output.append(&mut builder.prefix);
        output.append(&mut builder.shared);
        self.rebase_lambda(lambda, &mut offsets)
    }
}

type Offsets = HashMap<VName, (PrimExp<VName>, PrimExp<VName>)>;

#[derive(Clone, Copy)]
enum User {
    Thread(VName),
    Block(VName),
    Lane {
        group: VName,
        lane: VName,
        in_block: bool,
    },
    Accumulator,
}

struct Allocation {
    block: VName,
    bytes: SubExp,
    space: Space,
    user: User,
}

fn bodies(
    seg: &mut SegOp<GpuMem>,
) -> (
    &mut SegLevel,
    &SegSpace,
    &mut KernelBody<GpuMem>,
    Vec<&mut Lambda<GpuMem>>,
) {
    match seg {
        SegOp::SegMap(l, s, _, k) => (l, s, k, vec![]),
        SegOp::SegRed(l, s, _, k, ops) | SegOp::SegScan(l, s, _, k, ops) => {
            (l, s, k, ops.iter_mut().map(|op| &mut op.lambda).collect())
        }
        SegOp::SegHist(l, s, _, k, ops) => (l, s, k, ops.iter_mut().map(|op| &mut op.op).collect()),
    }
}

// Collect first. Size slicing still needs the original allocation statements.
fn collect(
    stms: &mut Stms<GpuMem>,
    user: User,
    local: &HashSet<VName>,
    out: &mut Vec<Allocation>,
) -> Result<(), ExpansionError> {
    for stm in stms {
        if let Exp::Op(op) = &mut stm.exp {
            match &mut **op {
                MemOp::Alloc { space, bytes } => {
                    let variant = matches!(bytes, SubExp::Var(v) if local.contains(v));
                    if matches!(space, Space::Scalar(..))
                        || matches!(user, User::Block(_)) && shared(space) && !variant
                    {
                        continue;
                    }
                    let [p] = &stm.pattern[..] else {
                        return Err(Invalid("allocation arity"));
                    };
                    out.push(Allocation {
                        block: p.name,
                        bytes: *bytes,
                        space: space.clone(),
                        user,
                    });
                    continue;
                }
                MemOp::Inner(HostOp::SegOp(seg)) => {
                    let (level, space, kernel, ops) = bodies(seg);
                    let (User::Block(group) | User::Thread(group)) = user else {
                        return Err(Invalid("unexpected nested segment level"));
                    };
                    let lane = User::Lane {
                        group,
                        lane: space.flat,
                        in_block: matches!(level, SegLevel::ThreadInBlock(_)),
                    };
                    collect(&mut kernel.stms, lane, local, out)?;
                    for op in ops {
                        collect(&mut op.body.stms, lane, local, out)?;
                    }
                    continue;
                }
                _ => {}
            }
        }
        let mut result = Ok(());
        children(&mut stm.exp, |child| {
            if result.is_err() {
                return;
            }
            let inner = match child {
                Child::Local(body) | Child::GpuBody(body) => &mut body.stms,
                Child::Lambda(op) | Child::Combiner(op) => &mut op.body.stms,
                Child::Kernel(kernel) => &mut kernel.stms,
            };
            result = collect(inner, user, local, out);
        });
        result?;
    }
    Ok(())
}

fn hoist_uniform_sizes(
    stms: &mut Stms<GpuMem>,
    local: &mut HashSet<VName>,
    allocations: &[Allocation],
    outer: &mut Stms<GpuMem>,
) {
    let mut invariant = HashSet::new();
    for stmt in &*stms {
        let [block] = &stmt.pattern[..] else { continue };
        if matches!(
            stmt.exp,
            Exp::BasicOp(BasicOp::BinOp(
                BinOp::UMax(_)
                    | BinOp::UMin(_)
                    | BinOp::SMax(_)
                    | BinOp::SMin(_)
                    | BinOp::Add(_, Overflow::Wrap)
                    | BinOp::Mul(_, _)
                    | BinOp::Sub(_, Overflow::Wrap),
                _,
                _
            ))
        ) && block.dec == MemInfo::MemPrim(I64)
            && stmt.aux.certs.is_empty()
            && stmt.aux.attrs.is_empty()
            && used_names(stmt).iter().all(|v| !local.contains(v) || invariant.contains(v))
        {
            invariant.insert(block.name);
        }
    }
    if invariant.is_empty() {
        return;
    }
    let mut needed: HashSet<_> = allocations
        .iter()
        .filter_map(|a| match a.bytes {
            SubExp::Var(v) if invariant.contains(&v) => Some(v),
            _ => None,
        })
        .collect();
    for stm in stms.iter().rev() {
        if stm.pattern.iter().any(|p| needed.contains(&p.name)) {
            needed.extend(used_names(stm));
        }
    }
    let mut keep = Vec::new();
    for stm in stms.drain(..) {
        if let [p] = &stm.pattern[..] {
            if invariant.contains(&p.name) && needed.contains(&p.name) {
                local.remove(&p.name);
                outer.push(stm);
                continue;
            }
        }
        keep.push(stm);
    }
    *stms = keep;
}

impl Builder<'_> {
    fn grid(&mut self) -> KernelGrid {
        let mut size = |key: &str, class| {
            let key = format!("{key}_{}", self.fresh.name().0);
            let op = HostOp::SizeOp(SizeOp::GetSize(key, class));
            SubExp::Var(self.bind(MemInfo::MemPrim(I64), Exp::Op(Box::new(MemOp::Inner(op)))))
        };
        KernelGrid {
            num_blocks: NumBlocks(size("num_tblocks", SizeClass::Grid)),
            block_size: BlockSize(size("tblock_size", SizeClass::ThreadBlock)),
        }
    }
}

fn n(x: i64) -> SubExp {
    SubExp::Constant(PrimValue::Int(IntValue::I64(x)))
}
fn leaf(name: VName) -> PrimExp<VName> {
    PrimExp::Leaf(name, I64)
}
fn bound_names(node: &impl Names) -> HashSet<VName> {
    let mut local = HashSet::new();
    node.names(&mut |&v, binder| {
        if binder {
            local.insert(v);
        }
    });
    local
}

fn prim(value: SubExp) -> PrimExp<VName> {
    match value {
        SubExp::Var(v) => PrimExp::Leaf(v, I64),
        SubExp::Constant(x) => PrimExp::Value(x),
    }
}

fn binary(op: BinOp, a: PrimExp<VName>, b: PrimExp<VName>) -> PrimExp<VName> {
    PrimExp::BinOp(op, Box::new(a), Box::new(b))
}

#[cfg(test)]
fn segmented(exp: &mut Exp<GpuMem>) -> Option<&mut SegOp<GpuMem>> {
    let Exp::Op(op) = exp else {
        return None;
    };
    let MemOp::Inner(HostOp::SegOp(seg)) = &mut **op else {
        return None;
    };
    Some(seg)
}

#[cfg(test)]
#[path = "expand_allocations_tests.rs"]
mod expand_allocations_tests;
