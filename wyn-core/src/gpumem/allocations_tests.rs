use super::*;
use crate::SymbolId;

#[derive(Default)]
struct Build {
    next: u32,
    code: Vec<(Pat<LetDecMem>, Exp<GpuMem>)>,
}

impl Builder for Build {
    fn fresh(&mut self) -> VName {
        self.next += 1;
        SymbolId(self.next)
    }
    fn statement(&mut self, pattern: Pat<LetDecMem>, exp: Exp<GpuMem>) {
        self.code.push((pattern, exp));
    }
}

fn n(x: i64) -> SubExp {
    SubExp::Constant(PrimValue::Int(IntValue::I64(x)))
}

fn arm(id: u32, shape: Vec<SubExp>) -> (Body<GpuMem>, LetDecMem) {
    let body = Body {
        dec: (),
        stms: vec![],
        results: vec![result(SubExp::Var(SymbolId(id + 1)))],
    };
    let dec = MemInfo::MemArray {
        memory: ArrayIn::dense(SymbolId(id), &shape),
        element: SIZE,
        shape,
        uniqueness: NoUniqueness,
    };
    (body, dec)
}

#[test]
fn branch_returns_block_and_only_varying_dimensions() {
    let (mut yes, mut l) = arm(10, vec![n(2), n(3)]);
    let (mut no, r) = arm(20, vec![n(2), n(4)]);
    let (pat, rets) = join(
        &mut Build::default(),
        &mut yes,
        &mut no,
        std::slice::from_mut(&mut l),
        std::slice::from_ref(&r),
    )
    .unwrap();
    assert_eq!(pat.len(), 2);
    assert_eq!(yes.results[0].value, SubExp::Var(SymbolId(10)));
    assert_eq!(no.results[0].value, SubExp::Var(SymbolId(20)));
    assert_eq!(yes.results[1].value, n(3));
    assert_eq!(no.results[1].value, n(4));
    let MemInfo::MemArray {
        shape,
        memory: MemReturn::ReturnsNewBlock(_, 0, lmad),
        ..
    } = &rets[2]
    else {
        panic!()
    };
    assert_eq!(shape, &[Ext::Free(n(2)), Ext::Ext(1)]);
    assert_eq!(lmad.dims[0].stride.0, PrimExp::Leaf(Ext::Ext(1), SIZE));
    let MemInfo::MemArray { memory, .. } = l else {
        panic!()
    };
    assert_eq!(memory.block, pat[0].name);
    assert_eq!(memory.lmad, Lmad::dense(&[n(2), SubExp::Var(pat[1].name)]));
}

#[test]
fn common_branch_memory_requires_no_context_or_copies() {
    let (mut yes, mut l) = arm(10, vec![n(2)]);
    let (mut no, r) = arm(10, vec![n(2)]);
    let mut b = Build::default();
    let (pat, rets) = join(
        &mut b,
        &mut yes,
        &mut no,
        std::slice::from_mut(&mut l),
        std::slice::from_ref(&r),
    )
    .unwrap();
    assert!(pat.is_empty() && b.code.is_empty());
    assert!(matches!(
        &rets[0],
        MemInfo::MemArray {
            memory: MemReturn::ReturnsInBlock(SymbolId(10), _),
            ..
        }
    ));
}

#[test]
fn loop_keeps_seed_parameter_and_backedge_blocks_distinct() {
    let mut b = Build::default();
    let mut ctx = LoopContext::default();
    let mut shape = vec![n(3)];
    let (param, dims, out) = ctx.array(&mut b, SymbolId(20), &mut shape);
    let next = b.allocate(PrimType::Int(IntType::I32), &[n(4)], Space::Default).unwrap();
    ctx.backedge(&next, &[n(4)]);
    assert_eq!(ctx.params[0].1, SubExp::Var(SymbolId(20)));
    assert_eq!(ctx.params[1].1, n(3));
    assert_eq!(ctx.params[0].0.name, param.block);
    assert_eq!(dims[0], SubExp::Var(ctx.params[1].0.name));
    assert_eq!(ctx.results[0].value, SubExp::Var(next.block));
    assert_eq!(ctx.results[1].value, n(4));
    assert_eq!(ctx.pattern[0].name, out.block);
    assert_eq!(out.lmad, Lmad::dense(&[SubExp::Var(ctx.pattern[1].name)]));
}

#[test]
fn reshape_accepts_strided_rows_and_rejects_column_major_flattening() {
    let mut a = ArrayIn::dense(SymbolId(30), &[n(2), n(8)]);
    a.lmad = a
        .lmad
        .slice(&[
            DimIndex::Slice {
                start: n(0),
                length: n(2),
                stride: n(1),
            },
            DimIndex::Slice {
                start: n(1),
                length: n(4),
                stride: n(2),
            },
        ])
        .unwrap();
    let op = BasicOp::Reshape(
        SymbolId(31),
        NewShape {
            splices: vec![DimSplice {
                start: 0,
                remove: 2,
                insert: vec![n(8)],
            }],
            shape: vec![n(8)],
        },
    );
    let flat = a.view(&op).unwrap();
    assert_eq!(flat.block, a.block);
    assert_eq!(flat.lmad.offset, a.lmad.offset);
    assert_eq!(flat.lmad.dims[0].stride, a.lmad.dims[1].stride);
    let transpose = BasicOp::Rearrange(SymbolId(31), vec![1, 0]);
    let columns = a.view(&transpose).unwrap();
    assert!(columns.view(&op).is_none());
    assert_eq!(columns.view(&transpose).unwrap(), a);
}
