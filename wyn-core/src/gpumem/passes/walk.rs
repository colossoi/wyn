//! Name occurrences include shape and layout dependencies. Binders are
//! distinguished so substitution never rewrites a declaration.
use crate::gpumem::{
    ArrayIn, BasicOp, Body, DimIndex, ErrorMsgPart, Exp, Ext, FunDef, GBody, GpuMem, GpuMemProgram, HostOp,
    IndexExp, KernelBody, KernelResult, Lambda, Lmad, LoopForm, MemInfo, MemOp, MemReturn, Param, PatElem,
    PrimExp, SegLevel, SegOp, SizeOp, Space, Statement, Stms, SubExp, SubExpRes, TypeBase, VName,
};
use crate::gpumem::{Diet, RetAls, StmAux};
use crate::op::primitive::{PrimType, Safety};
use crate::SymbolId;
use std::collections::HashSet;

pub(super) fn used_names(node: &impl Names) -> HashSet<VName> {
    let mut names = HashSet::new();
    node.names(&mut |&name, binder| {
        if !binder {
            names.insert(name);
        }
    });
    names
}

pub(super) fn rename(node: &mut impl NamesMut, mut f: impl FnMut(VName) -> VName) {
    node.names_mut(&mut |name, binder| {
        if !binder {
            *name = f(*name);
        }
    });
}

pub(super) struct Fresh {
    last: u32,
    pub(super) types: crate::LookupMap<VName, crate::types::Type>,
}

impl Fresh {
    pub(super) fn new(program: &GpuMemProgram) -> Self {
        let mut last = 0;
        let mut record = |&SymbolId(n): &VName, _| last = last.max(n);
        program.constants.names(&mut record);
        program.functions.names(&mut record);
        Self {
            last,
            types: Default::default(),
        }
    }

    pub(super) fn reserve(&mut self, names: impl Iterator<Item = VName>) {
        for SymbolId(n) in names {
            self.last = self.last.max(n);
        }
    }

    pub(super) fn name(&mut self) -> VName {
        self.last += 1;
        SymbolId(self.last)
    }

    /// A renamed binder retains its target type, including packed vector
    /// and tuple information that is more precise than the byte width.
    pub(super) fn like(&mut self, source: VName) -> VName {
        let name = self.name();
        if let Some(ty) = self.types.get(&source).cloned() {
            self.types.insert(name, ty);
        }
        name
    }
}

/// Turn a layout expression into ordered GPUMem statements. Variables and
/// constants are already atomic and require no binding.
pub(super) fn emit_prim(
    x: &PrimExp<VName>,
    stms: &mut Stms<GpuMem>,
    fresh: &mut Fresh,
    aux: &StmAux<()>,
) -> (SubExp, PrimType) {
    emit_prim_with(x, stms, &mut || fresh.name(), aux)
}

pub(in crate::gpumem) fn emit_prim_with(
    x: &PrimExp<VName>,
    stms: &mut Stms<GpuMem>,
    fresh: &mut impl FnMut() -> VName,
    aux: &StmAux<()>,
) -> (SubExp, PrimType) {
    let mut emit = |x: &PrimExp<VName>| emit_prim_with(x, stms, fresh, aux);
    let (exp, ty) = match x {
        PrimExp::Value(v) => return (SubExp::Constant(*v), v.ty()),
        PrimExp::Leaf(name, ty) => return (SubExp::Var(*name), *ty),
        PrimExp::BinOp(op, a, b) => {
            let (a, ty) = emit(a);
            (Exp::BasicOp(BasicOp::BinOp(*op, a, emit(b).0)), ty)
        }
        PrimExp::CmpOp(op, a, b) => (
            Exp::BasicOp(BasicOp::CmpOp(*op, emit(a).0, emit(b).0)),
            PrimType::Bool,
        ),
        PrimExp::UnOp(op, x) => {
            let (x, ty) = emit(x);
            (Exp::BasicOp(BasicOp::UnOp(*op, x)), ty)
        }
        PrimExp::ConvOp(op, x) => (Exp::BasicOp(BasicOp::ConvOp(*op, emit(x).0)), op.result_type()),
        PrimExp::Fun(function, args, ty) => (
            Exp::Apply {
                function: function.clone(),
                args: args.iter().map(|x| (emit(x).0, Diet::ObservePrim)).collect(),
                returns: vec![(
                    MemInfo::MemPrim(*ty),
                    RetAls {
                        param_aliases: vec![],
                        other_aliases: vec![0],
                    },
                )],
                safety: Safety::Safe,
            },
            *ty,
        ),
    };
    let name = fresh();
    stms.push(Statement {
        pattern: vec![PatElem {
            name,
            dec: MemInfo::MemPrim(ty),
        }],
        aux: aux.clone(),
        exp,
    });
    (SubExp::Var(name), ty)
}

// Generate the read-only and mutable walks from one exhaustive description.
// Both walks borrow the tree, including large nested bodies.
macro_rules! name_walk {
    ($trait:ident, $visit:ident, $($mut:tt)*) => {
        pub(super) trait $trait {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool));
        }

        impl<T: $trait> $trait for Vec<T> {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) { for x in self { x.$visit(f); } }
        }

        impl<T: $trait> $trait for Option<T> {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) { if let Some(x) = self { x.$visit(f); } }
        }

        impl $trait for VName {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) { f(self, false); }
        }

        impl<T: $trait> $trait for Ext<T> {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) { if let Ext::Free(x) = self { x.$visit(f); } }
        }

        impl $trait for SubExp {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) { if let SubExp::Var(v) = self { v.$visit(f); } }
        }

        impl $trait for SubExpRes {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) { self.certs.$visit(f); self.value.$visit(f); }
        }

        impl<T: $trait> $trait for PrimExp<T> {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) {
                match self {
                    Self::Leaf(x, _) => x.$visit(f),
                    Self::BinOp(_, x, y) | Self::CmpOp(_, x, y) => { x.$visit(f); y.$visit(f); }
                    Self::UnOp(_, x) | Self::ConvOp(_, x) => x.$visit(f),
                    Self::Fun(_, args, _) => args.$visit(f),
                    Self::Value(_) => {}
                }
            }
        }

        impl<T: $trait> $trait for Lmad<IndexExp<T>> {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) {
                self.offset.0.$visit(f);
                for dim in & $($mut)* self.dims { dim.stride.0.$visit(f); dim.shape.0.$visit(f); }
            }
        }

        impl $trait for ArrayIn {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) { self.block.$visit(f); self.lmad.$visit(f); }
        }

        impl $trait for MemReturn {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) {
                match self {
                    Self::ReturnsInBlock(name, layout) => { name.$visit(f); layout.$visit(f); }
                    Self::ReturnsNewBlock(space, _, layout) => { space.$visit(f); layout.$visit(f); }
                }
            }
        }

        impl $trait for Space {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) { if let Self::Scalar(shape, _) = self { shape.$visit(f); } }
        }

        impl<D: $trait, U, R: $trait> $trait for MemInfo<D, U, R> {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) {
                match self {
                    Self::MemPrim(_) => {}
                    Self::MemMem(space) => space.$visit(f),
                    Self::MemArray { shape, memory, .. } => { shape.$visit(f); memory.$visit(f); }
                    Self::MemAcc { token, index_space, elements, .. } => {
                        token.$visit(f); index_space.$visit(f); elements.$visit(f);
                    }
                }
            }
        }

        impl<S: $trait, U> $trait for TypeBase<S, U> {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) {
                match self {
                    Self::Prim(_) => {}
                    Self::Mem(space) => space.$visit(f),
                    Self::Array(_, shape, _) => shape.$visit(f),
                    Self::Acc(token, shape, elements, _) => { token.$visit(f); shape.$visit(f); elements.$visit(f); }
                }
            }
        }

        impl<D: $trait> $trait for Param<D> {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) { f(& $($mut)* self.name, true); self.dec.$visit(f); }
        }

        impl<D: $trait> $trait for PatElem<D> {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) { f(& $($mut)* self.name, true); self.dec.$visit(f); }
        }

        impl $trait for BasicOp {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) {
                match self {
                    Self::SubExp(x) | Self::Opaque(_, x) | Self::UnOp(_, x) |
                    Self::ConvOp(_, x) => x.$visit(f),
                    Self::ArrayLit(xs, ty) => { xs.$visit(f); ty.$visit(f); }
                    Self::ArrayVal(..) => {}
                    Self::BinOp(_, x, y) | Self::CmpOp(_, x, y) => { x.$visit(f); y.$visit(f); }
                    Self::Assert(x, parts) => {
                        x.$visit(f);
                        for part in parts { if let ErrorMsgPart::Value(_, v) = part { v.$visit(f); } }
                    }
                    Self::Index(x, slice) | Self::Update(_, x, slice, _) => {
                        x.$visit(f);
                        for dim in slice {
                            match dim {
                                DimIndex::Fix(i) => i.$visit(f),
                                DimIndex::Slice { start, length, stride } => {
                                    start.$visit(f); length.$visit(f); stride.$visit(f);
                                }
                            }
                        }
                        if let Self::Update(_, _, _, value) = self { value.$visit(f); }
                    }
                    Self::FlatIndex(x, slice) | Self::FlatUpdate(x, slice, _) => {
                        x.$visit(f); slice.offset.$visit(f);
                        for dim in & $($mut)* slice.dims { dim.length.$visit(f); dim.stride.$visit(f); }
                        if let Self::FlatUpdate(_, _, value) = self { value.$visit(f); }
                    }
                    Self::Concat { first, rest, length, .. } => { first.$visit(f); rest.$visit(f); length.$visit(f); }
                    Self::Manifest(x, _) | Self::Rearrange(x, _) => x.$visit(f),
                    Self::Iota { length, start, stride, .. } => { length.$visit(f); start.$visit(f); stride.$visit(f); }
                    Self::Replicate(shape, x) => { shape.$visit(f); x.$visit(f); }
                    Self::Scratch(_, shape) => shape.$visit(f),
                    Self::Reshape(x, shape) => {
                        x.$visit(f); shape.shape.$visit(f);
                        for splice in & $($mut)* shape.splices { splice.insert.$visit(f); }
                    }
                    Self::UpdateAcc(_, token, indices, values) => {
                        token.$visit(f); indices.$visit(f); values.$visit(f);
                    }
                }
            }
        }

        impl $trait for KernelResult {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) {
                match self {
                    Self::Returns(_, certs, x) => { certs.$visit(f); x.$visit(f); }
                    Self::TileReturns { certs, dims, tile } => {
                        certs.$visit(f); tile.$visit(f);
                        for (n, t) in dims { n.$visit(f); t.$visit(f); }
                    }
                    Self::RegTileReturns { certs, dims, tile } => {
                        certs.$visit(f); tile.$visit(f);
                        for (n, b, r) in dims { n.$visit(f); b.$visit(f); r.$visit(f); }
                    }
                }
            }
        }

        impl $trait for SegOp<GpuMem> {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) {
                let (level, space, types, body) = match self {
                    Self::SegMap(l, s, t, b) => (l, s, t, b),
                    Self::SegScan(l, s, t, b, ops) | Self::SegRed(l, s, t, b, ops) => {
                        for op in ops { op.lambda.$visit(f); op.neutral.$visit(f); op.shape.$visit(f); }
                        (l, s, t, b)
                    }
                    Self::SegHist(l, s, t, b, ops) => {
                        for op in ops {
                            op.shape.$visit(f); op.race_factor.$visit(f); op.destinations.$visit(f);
                            op.neutral.$visit(f); op.op_shape.$visit(f); op.op.$visit(f);
                        }
                        (l, s, t, b)
                    }
                };
                if let SegLevel::Thread(_, Some(grid)) | SegLevel::Block(_, Some(grid)) = level {
                    grid.num_blocks.0.$visit(f); grid.block_size.0.$visit(f);
                }
                f(& $($mut)* space.flat, true);
                for (i, n) in & $($mut)* space.dimensions { f(i, true); n.$visit(f); }
                types.$visit(f); body.$visit(f);
            }
        }

        impl $trait for Exp<GpuMem> {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) {
                match self {
                    Self::BasicOp(op) => op.$visit(f),
                    Self::Apply { args, returns, .. } => {
                        for (x, _) in args { x.$visit(f); }
                        for (ty, _) in returns { ty.$visit(f); }
                    }
                    Self::Match { scrutinees, cases, default, dec } => {
                        scrutinees.$visit(f); dec.returns.$visit(f);
                        for case in cases { case.body.$visit(f); }
                        default.$visit(f);
                    }
                    Self::Loop { params, form, body } => {
                        for (p, init) in params { p.$visit(f); init.$visit(f); }
                        match form {
                            LoopForm::For { index, bound, .. } => { f(index, true); bound.$visit(f); }
                            LoopForm::While(v) => v.$visit(f),
                        }
                        body.$visit(f);
                    }
                    Self::WithAcc(inputs, lambda) => {
                        for input in inputs {
                            input.index_space.$visit(f); input.arrays.$visit(f);
                            if let Some((op, neutral)) = & $($mut)* input.combine { op.$visit(f); neutral.$visit(f); }
                        }
                        lambda.$visit(f);
                    }
                    Self::Op(op) => match & $($mut)* **op {
                        MemOp::Alloc { bytes, space } => { bytes.$visit(f); space.$visit(f); }
                        MemOp::Inner(HostOp::SegOp(seg)) => seg.$visit(f),
                        MemOp::Inner(HostOp::GpuBody(types, body)) => { types.$visit(f); body.$visit(f); }
                        MemOp::Inner(HostOp::OtherOp(x)) => match *x {},
                        MemOp::Inner(HostOp::SizeOp(size)) => match size {
                            SizeOp::CmpSizeLe(_, _, x) => x.$visit(f),
                            SizeOp::CalcNumBlocks { width, block_size, .. } => { width.$visit(f); block_size.$visit(f); }
                            SizeOp::GetSize(..) | SizeOp::GetSizeMax(..) => {}
                        },
                    }
                }
            }
        }

        impl $trait for Statement<GpuMem> {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) { self.pattern.$visit(f); self.aux.certs.$visit(f); self.exp.$visit(f); }
        }

        impl<R: $trait> $trait for GBody<GpuMem, R> {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) { self.stms.$visit(f); self.results.$visit(f); }
        }

        impl $trait for Lambda<GpuMem> {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) { self.params.$visit(f); self.return_types.$visit(f); self.body.$visit(f); }
        }

        impl $trait for FunDef<GpuMem> {
            fn $visit(& $($mut)* self, f: &mut dyn FnMut(& $($mut)* VName, bool)) {
                self.params.$visit(f);
                for (ret, _) in & $($mut)* self.return_types { ret.$visit(f); }
                self.body.$visit(f);
            }
        }
    };
}
name_walk!(Names, names,);
name_walk!(NamesMut, names_mut, mut);

type Action<'a> = dyn FnMut(&mut Stms<GpuMem>, &[VName]) + 'a;

pub(in crate::gpumem) fn visit_bodies(
    program: &mut GpuMemProgram,
    mut f: impl FnMut(&mut Stms<GpuMem>, &[VName]),
) {
    visit(program, false, &mut f);
}

pub(super) fn visit_kernel_bodies(
    program: &mut GpuMemProgram,
    mut f: impl FnMut(&mut Stms<GpuMem>, &[VName]),
) {
    visit(program, true, &mut f);
}

fn visit(program: &mut GpuMemProgram, kernels_only: bool, f: &mut Action<'_>) {
    for fun in &mut program.functions {
        let mut roots = Vec::new();
        for (ret, _) in &fun.return_types {
            uses(ret, &mut roots);
        }
        visit_body(&mut fun.body, roots, kernels_only, f);
    }
    visit_children(&mut program.constants, kernels_only, f);
    if !kernels_only {
        let mut roots = Vec::new();
        if !program.constants.is_empty() {
            uses(&program.functions, &mut roots);
        }
        f(&mut program.constants, &roots);
    }
}

fn uses(node: &impl Names, out: &mut Vec<VName>) {
    node.names(&mut |&v, binder| {
        if !binder {
            out.push(v)
        }
    });
}

fn visit_body<T: Names>(
    body: &mut GBody<GpuMem, T>,
    mut roots: Vec<VName>,
    skip: bool,
    f: &mut Action<'_>,
) {
    visit_children(&mut body.stms, skip, f);
    if !skip {
        uses(&body.results, &mut roots);
        f(&mut body.stms, &roots);
    }
}

fn visit_lambda(lambda: &mut Lambda<GpuMem>, skip: bool, f: &mut Action<'_>) {
    let mut roots = Vec::new();
    uses(&lambda.return_types, &mut roots);
    visit_body(&mut lambda.body, roots, skip, f);
}

fn visit_children(stms: &mut Stms<GpuMem>, skip: bool, f: &mut Action<'_>) {
    for stmt in stms {
        children(&mut stmt.exp, |child| match child {
            Child::Local(body) | Child::GpuBody(body) => visit_body(body, vec![], skip, f),
            Child::Lambda(op) => visit_lambda(op, skip, f),
            Child::Combiner(op) => visit_lambda(op, false, f),
            Child::Kernel(body) => visit_body(body, vec![], false, f),
        });
    }
}

/// Lift and Lower move allocations within a function, loop, branch, or
/// segmented kernel. Combiners and sequential GPU bodies keep their order.
pub(super) fn visit_allocation_bodies(program: &mut GpuMemProgram, mut f: impl FnMut(&mut Stms<GpuMem>)) {
    fn visit(stms: &mut Stms<GpuMem>, f: &mut impl FnMut(&mut Stms<GpuMem>)) {
        for stmt in &mut *stms {
            children(&mut stmt.exp, |child| match child {
                Child::Local(body) => visit(&mut body.stms, f),
                Child::Kernel(body) => visit(&mut body.stms, f),
                Child::GpuBody(_) | Child::Lambda(_) | Child::Combiner(_) => {}
            });
        }
        f(stms);
    }
    for fun in &mut program.functions {
        visit(&mut fun.body.stms, &mut f);
    }
}

/// The scope boundary controls which substitutions can be inherited and
/// which allocations are local to a segmented operation.
pub(super) enum Child<'a> {
    Local(&'a mut Body<GpuMem>),
    Lambda(&'a mut Lambda<GpuMem>),
    GpuBody(&'a mut Body<GpuMem>),
    Combiner(&'a mut Lambda<GpuMem>),
    Kernel(&'a mut KernelBody<GpuMem>),
}

pub(super) fn children(exp: &mut Exp<GpuMem>, mut f: impl FnMut(Child<'_>)) {
    match exp {
        Exp::BasicOp(_) | Exp::Apply { .. } => {}
        Exp::Match { cases, default, .. } => {
            for case in cases {
                f(Child::Local(&mut case.body));
            }
            f(Child::Local(default));
        }
        Exp::Loop { body, .. } => f(Child::Local(body)),
        Exp::WithAcc(inputs, lambda) => {
            for input in inputs {
                if let Some((op, _)) = &mut input.combine {
                    f(Child::Lambda(op));
                }
            }
            f(Child::Lambda(lambda));
        }
        Exp::Op(op) => match &mut **op {
            MemOp::Inner(HostOp::GpuBody(_, body)) => f(Child::GpuBody(body)),
            MemOp::Inner(HostOp::SegOp(seg)) => {
                let kernel = match seg {
                    SegOp::SegMap(_, _, _, body) => body,
                    SegOp::SegRed(_, _, _, body, ops) | SegOp::SegScan(_, _, _, body, ops) => {
                        for op in ops {
                            f(Child::Combiner(&mut op.lambda));
                        }
                        body
                    }
                    SegOp::SegHist(_, _, _, body, ops) => {
                        for op in ops {
                            f(Child::Combiner(&mut op.op));
                        }
                        body
                    }
                };
                f(Child::Kernel(kernel));
            }
            MemOp::Inner(HostOp::OtherOp(x)) => match *x {},
            MemOp::Inner(HostOp::SizeOp(_)) | MemOp::Alloc { .. } => {}
        },
    }
}
