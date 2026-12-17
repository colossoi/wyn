use super::{simplify_stms, Fresh};
use crate::ast::Span;
use crate::gpumem::{
    ArrayIn, BasicOp, Exp, GpuMem, IndexExp, LetDecMem, Lmad, LmadDim, MemInfo, MemOp, NewShape,
    NoUniqueness, PatElem, PrimExp, Provenance, Space, Statement, StmAux, SubExp,
};
use crate::op::primitive::{BinOp, IntType, IntValue, Overflow, PrimType, PrimValue};
use crate::SymbolId;

const I64: PrimType = PrimType::Int(IntType::I64);

pub(super) fn simplify_body(stms: &mut Vec<Statement<GpuMem>>, roots: &[SymbolId]) {
    let program = crate::gpumem::GpuMemProgram {
        constants: stms.clone(),
        functions: vec![],
        opaque_types: vec![],
    };
    simplify_stms(stms, roots, &mut Fresh::new(&program));
}

pub(super) fn int(n: i64) -> SubExp {
    SubExp::Constant(PrimValue::Int(IntValue::I64(n)))
}

pub(super) fn stm(id: u32, dec: LetDecMem, exp: Exp<GpuMem>) -> Statement<GpuMem> {
    Statement {
        pattern: vec![PatElem {
            name: SymbolId(id),
            dec,
        }],
        aux: StmAux {
            dec: (),
            certs: vec![],
            attrs: Default::default(),
            provenance: Provenance {
                callers: vec![],
                location: Span::generated(),
            },
        },
        exp,
    }
}

fn alloc(block: u32, bytes: SubExp) -> Statement<GpuMem> {
    stm(
        block,
        MemInfo::MemMem(Space::Default),
        Exp::Op(Box::new(MemOp::Alloc {
            bytes,
            space: Space::Default,
        })),
    )
}

#[test]
fn only_nonnegative_constant_allocations_lose_certificates() {
    let mut body = vec![
        alloc(1, int(0)),
        alloc(2, int(-1)),
        alloc(3, SubExp::Var(SymbolId(0))),
    ];
    for stm in &mut body {
        stm.aux.certs = vec![SymbolId(4)];
    }
    simplify_body(&mut body, &[SymbolId(1), SymbolId(2), SymbolId(3)]);
    assert!(body[0].aux.certs.is_empty());
    assert_eq!(body[1].aux.certs, [SymbolId(4)]);
    assert_eq!(body[2].aux.certs, [SymbolId(4)]);
}

#[test]
fn forwards_scalar_sizes_and_keeps_unused_assertions() {
    let bytes = SubExp::Var(SymbolId(0));
    let size = BasicOp::BinOp(BinOp::Mul(IntType::I64, Overflow::Wrap), bytes, int(1));
    let check = BasicOp::Assert(SubExp::Constant(PrimValue::Bool(false)), vec![]);
    let mut body = vec![
        stm(1, MemInfo::MemPrim(I64), Exp::BasicOp(size)),
        alloc(2, SubExp::Var(SymbolId(1))),
        stm(3, MemInfo::MemPrim(PrimType::Unit), Exp::BasicOp(check)),
    ];
    simplify_body(&mut body, &[SymbolId(2)]);
    assert_eq!(body.len(), 2);
    assert!(
        matches!(&body[0].exp, Exp::Op(op) if matches!(&**op, MemOp::Alloc {bytes: b, ..} if *b == bytes))
    );
    assert!(matches!(body[1].exp, Exp::BasicOp(BasicOp::Assert(..))));
}

fn array(block: u32) -> LetDecMem {
    let index = |x| IndexExp(PrimExp::Value(PrimValue::Int(IntValue::I64(x))));
    MemInfo::MemArray {
        element: I64,
        shape: vec![int(4)],
        uniqueness: NoUniqueness,
        memory: ArrayIn {
            block: SymbolId(block),
            lmad: Lmad {
                offset: index(0),
                dims: vec![LmadDim {
                    stride: index(1),
                    shape: index(4),
                }],
            },
        },
    }
}

#[test]
fn manifest_is_rebound_to_the_target_even_when_the_original_view_is_live() {
    let manifest = BasicOp::Manifest(SymbolId(0), vec![0, 1]);
    let mut matrix = array(1);
    if let MemInfo::MemArray { shape, memory, .. } = &mut matrix {
        *shape = vec![int(2), int(2)];
        let mut outer = memory.lmad.dims[0].clone();
        outer.stride = IndexExp(PrimExp::Value(PrimValue::Int(IntValue::I64(2))));
        outer.shape = outer.stride.clone();
        memory.lmad.dims[0].shape = outer.shape.clone();
        memory.lmad.dims.insert(0, outer);
    }
    let reshape = BasicOp::Reshape(
        SymbolId(2),
        NewShape {
            splices: vec![crate::gpumem::DimSplice {
                start: 0,
                remove: 2,
                insert: vec![int(4)],
            }],
            shape: vec![int(4)],
        },
    );
    let copy = BasicOp::Replicate(vec![], SubExp::Var(SymbolId(3)));
    let mut body = vec![
        alloc(1, int(32)),
        stm(2, matrix, Exp::BasicOp(manifest)),
        stm(3, array(1), Exp::BasicOp(reshape)),
        alloc(4, int(32)),
        stm(5, array(4), Exp::BasicOp(copy)),
    ];
    body[2].aux.certs.push(SymbolId(6));
    simplify_body(&mut body, &[SymbolId(3), SymbolId(5)]);
    assert_eq!(body.len(), 6);
    assert!(matches!(body[4].exp, Exp::BasicOp(BasicOp::Manifest(..))));
    simplify_body(&mut body, &[SymbolId(5)]);
    assert_eq!(body.len(), 3);
    assert_eq!(body[0].pattern[0].name, SymbolId(4));
    assert!(
        matches!(&body[1].pattern[0].dec, MemInfo::MemArray {memory, ..} if memory.block == SymbolId(4))
    );
    assert_eq!(body[1].aux.certs, [SymbolId(6)]);
    assert!(matches!(
        &body[2].exp,
        Exp::BasicOp(BasicOp::Reshape(src, _)) if *src==body[1].pattern[0].name
    ));
    assert_eq!(body[2].pattern[0].name, SymbolId(5));
}

use crate::gpumem::{
    Attr, Body, Case, DimIndex, Ext, GBody, LoopForm, MatchDec, MatchSort, MemReturn, Param, SubExpRes,
};
use crate::op::primitive::{CmpOp, Safety};

pub(super) fn var(i: u32) -> SubExp {
    SubExp::Var(SymbolId(i))
}
fn body(stms: Vec<Statement<GpuMem>>, values: &[SubExp]) -> Body<GpuMem> {
    GBody {
        dec: (),
        stms,
        results: values.iter().map(|&value| SubExpRes { value, certs: vec![] }).collect(),
    }
}
fn counted(bound: SubExp, init: &[SubExp], b: Body<GpuMem>) -> Statement<GpuMem> {
    let params = init
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            (
                Param {
                    name: SymbolId(10 + i as u32),
                    attrs: Default::default(),
                    dec: MemInfo::MemPrim(I64),
                },
                x,
            )
        })
        .collect();
    let mut lp = stm(
        30,
        MemInfo::MemPrim(I64),
        Exp::Loop {
            params,
            form: LoopForm::For {
                index: SymbolId(20),
                ty: IntType::I64,
                bound,
            },
            body: b,
        },
    );
    lp.pattern = (0..init.len())
        .map(|i| PatElem {
            name: SymbolId(30 + i as u32),
            dec: MemInfo::MemPrim(I64),
        })
        .collect();
    lp
}
fn add(id: u32, x: SubExp, y: SubExp) -> Statement<GpuMem> {
    stm(
        id,
        MemInfo::MemPrim(I64),
        Exp::BasicOp(BasicOp::BinOp(BinOp::Add(IntType::I64, Overflow::Wrap), x, y)),
    )
}

#[test]
fn unroll_simultaneously_substitutes_merge_operands_and_indices() {
    let mut lp = counted(
        int(3),
        &[int(11), int(22)],
        body(vec![add(23, var(10), var(20))], &[var(11), var(23)]),
    );
    lp.aux.attrs.insert(Attr::Name("unroll".into()));
    let mut stms = vec![lp];
    simplify_body(&mut stms, &[SymbolId(30), SymbolId(31)]);
    assert_eq!(stms.len(), 2);
    for (s, x) in stms.iter().zip([23, 13]) {
        assert!(matches!(&s.exp,Exp::BasicOp(BasicOp::SubExp(v)) if *v==int(x)));
    }
}

#[test]
fn trims_invariants_and_dead_loop_carried_cycles_before_closed_form() {
    let steps = vec![
        add(21, var(10), var(11)),
        add(22, var(13), int(1)),
        add(23, var(12), int(1)),
    ];
    let lp = counted(
        var(1),
        &[int(0), int(3), int(7), int(2)],
        body(steps, &[var(21), var(11), var(22), var(23)]),
    );
    let mut stms = vec![lp];
    simplify_body(&mut stms, &[SymbolId(30)]);
    assert!(stms.iter().all(|s| !matches!(s.exp, Exp::Loop { .. })));
    assert!(stms
        .iter()
        .any(|s| matches!(s.exp,Exp::BasicOp(BasicOp::BinOp(BinOp::Mul(..),_,v)) if v==int(3))));
}

#[test]
fn hoisting_protects_assertions_when_loop_takes_no_iterations() {
    let check = stm(
        22,
        MemInfo::MemPrim(PrimType::Unit),
        Exp::BasicOp(BasicOp::Assert(var(2), vec![])),
    );
    let lp = counted(
        var(1),
        &[int(0)],
        body(vec![check, add(21, var(10), var(20))], &[var(21)]),
    );
    let mut stms = vec![lp];
    simplify_body(&mut stms, &[SymbolId(30)]);
    let check = stms.iter().find(|s| matches!(s.exp, Exp::BasicOp(BasicOp::Assert(..)))).unwrap();
    assert!(matches!(&check.exp,Exp::BasicOp(BasicOp::Assert(v,_)) if *v!=var(2)));
    assert!(stms.iter().any(|s| matches!(s.exp, Exp::BasicOp(BasicOp::CmpOp(CmpOp::Slt(_), _, _)))));
    assert!(stms.iter().any(|s| matches!(s.exp, Exp::BasicOp(BasicOp::BinOp(BinOp::LogOr, _, _)))));
}

#[test]
fn constant_owners_and_expressions_are_simplified_in_layouts() {
    let mut ty = array(3);
    if let MemInfo::MemArray { memory, shape, .. } = &mut ty {
        shape[0] = var(2);
        memory.lmad.dims[0].stride = IndexExp(PrimExp::BinOp(
            BinOp::Mul(IntType::I64, Overflow::Wrap),
            Box::new(PrimExp::Leaf(SymbolId(2), I64)),
            Box::new(PrimExp::Leaf(SymbolId(2), I64)),
        ));
    }
    let mut stms = vec![
        add(2, int(1), int(3)),
        alloc(3, int(32)),
        stm(4, ty, Exp::BasicOp(BasicOp::Scratch(I64, vec![var(2)]))),
    ];
    simplify_body(&mut stms, &[SymbolId(4)]);
    assert_eq!(stms.len(), 2);
    let MemInfo::MemArray { memory, shape, .. } = &stms[1].pattern[0].dec else {
        panic!()
    };
    assert_eq!(shape, &[int(4)]);
    assert_eq!(
        memory.lmad.dims[0].stride.0,
        PrimExp::Value(PrimValue::Int(IntValue::I64(16)))
    );
}

#[test]
fn branch_memory_and_extents_follow_result_reindexing() {
    let mut ty = array(11);
    if let MemInfo::MemArray { shape, .. } = &mut ty {
        shape[0] = var(12);
    }
    let mut choice = stm(
        10,
        MemInfo::MemPrim(I64),
        Exp::Match {
            scrutinees: vec![var(0)],
            cases: vec![Case {
                pattern: vec![Some(PrimValue::Bool(true))],
                body: body(vec![], &[int(9), var(1), int(4), var(2)]),
            }],
            default: body(vec![], &[int(9), var(3), int(8), var(4)]),
            dec: MatchDec {
                returns: vec![
                    MemInfo::MemPrim(I64),
                    MemInfo::MemMem(Space::Default),
                    MemInfo::MemPrim(I64),
                    MemInfo::MemArray {
                        element: I64,
                        shape: vec![Ext::Ext(2)],
                        uniqueness: NoUniqueness,
                        memory: MemReturn::ReturnsNewBlock(
                            Space::Default,
                            1,
                            Lmad {
                                offset: IndexExp(PrimExp::Leaf(Ext::Ext(2), I64)),
                                dims: vec![],
                            },
                        ),
                    },
                ],
                sort: MatchSort::Normal,
            },
        },
    );
    for (id, dec) in [
        (11, MemInfo::MemMem(Space::Default)),
        (12, MemInfo::MemPrim(I64)),
        (13, ty),
    ] {
        choice.pattern.push(PatElem {
            name: SymbolId(id),
            dec,
        });
    }
    let mut stms = vec![choice];
    simplify_body(&mut stms, &[SymbolId(13)]);
    assert_eq!(stms.len(), 2);
    let Exp::Match { dec, .. } = &stms[1].exp else {
        panic!()
    };
    let MemInfo::MemArray {
        memory: MemReturn::ReturnsNewBlock(_, i, lm),
        shape,
        ..
    } = &dec.returns[1]
    else {
        panic!()
    };
    assert_eq!(*i, 0);
    assert_eq!(shape, &[Ext::Free(var(12))]);
    assert_eq!(lm.offset.0, PrimExp::Leaf(Ext::Free(SymbolId(12)), I64));
}

#[test]
fn slice_of_iota_then_index_needs_no_array_or_allocation() {
    let source = BasicOp::Iota {
        length: int(4),
        start: int(5),
        stride: int(2),
        element: IntType::I64,
    };
    let view = BasicOp::Index(
        SymbolId(2),
        vec![DimIndex::Slice {
            start: int(1),
            length: int(2),
            stride: int(2),
        }],
    );
    let get = BasicOp::Index(SymbolId(3), vec![DimIndex::Fix(int(1))]);
    let mut stms = vec![
        alloc(1, int(32)),
        stm(2, array(1), Exp::BasicOp(source)),
        stm(3, array(1), Exp::BasicOp(view)),
        stm(4, MemInfo::MemPrim(I64), Exp::BasicOp(get)),
    ];
    simplify_body(&mut stms, &[SymbolId(4)]);
    assert_eq!(stms.len(), 1);
    assert!(matches!(stms[0].exp,Exp::BasicOp(BasicOp::SubExp(v)) if v==int(11)));
}

#[test]
fn hoisted_division_is_safe_and_loop_bound_checks_disappear() {
    let div = BasicOp::BinOp(BinOp::SDiv(IntType::I64, Safety::Unsafe), int(32), var(1));
    let cmp = BasicOp::CmpOp(CmpOp::Slt(IntType::I64), var(20), var(1));
    let mut step = add(23, var(10), var(21));
    step.aux.certs.push(SymbolId(24));
    let steps = vec![
        stm(21, MemInfo::MemPrim(I64), Exp::BasicOp(div)),
        stm(22, MemInfo::MemPrim(PrimType::Bool), Exp::BasicOp(cmp)),
        stm(
            24,
            MemInfo::MemPrim(PrimType::Unit),
            Exp::BasicOp(BasicOp::Assert(var(22), vec![])),
        ),
        step,
    ];
    let mut stms = vec![counted(var(1), &[int(0)], body(steps, &[var(23)]))];
    simplify_body(&mut stms, &[SymbolId(30)]);
    assert!(matches!(
        stms[0].exp,
        Exp::BasicOp(BasicOp::BinOp(BinOp::SDiv(_, Safety::Safe), _, _))
    ));
    assert!(stms.iter().all(|s| !matches!(s.exp, Exp::BasicOp(BasicOp::Assert(..)) | Exp::Loop { .. })));
}

#[test]
fn indexing_a_dynamic_concat_keeps_the_two_reads_in_separate_branches() {
    let concat = BasicOp::Concat {
        axis: 0,
        first: SymbolId(1),
        rest: vec![SymbolId(2)],
        length: int(8),
    };
    let mut stms = vec![
        stm(
            1,
            array(10),
            Exp::BasicOp(BasicOp::Opaque(crate::gpumem::OpaqueOp::Identity, var(100))),
        ),
        stm(
            2,
            array(11),
            Exp::BasicOp(BasicOp::Opaque(crate::gpumem::OpaqueOp::Identity, var(101))),
        ),
        stm(3, array(12), Exp::BasicOp(concat)),
        stm(
            4,
            MemInfo::MemPrim(I64),
            Exp::BasicOp(BasicOp::Index(SymbolId(3), vec![DimIndex::Fix(var(0))])),
        ),
    ];
    simplify_body(&mut stms, &[SymbolId(4)]);
    let reads = |body: &Body<GpuMem>, v| {
        body.stms.iter().any(|s| matches!(s.exp,Exp::BasicOp(BasicOp::Index(SymbolId(a),_)) if a==v))
    };
    assert!(stms
        .iter()
        .all(|s| !matches!(s.exp, Exp::BasicOp(BasicOp::Index(..) | BasicOp::Concat { .. }))));
    assert!(stms.iter().any(
        |s| matches!(&s.exp,Exp::Match{cases,default,..} if reads(default,1)&&reads(&cases[0].body,2))
    ));
}

#[test]
fn primitive_functions_use_their_declared_width() {
    use crate::op::primitive::FloatValue;
    let f32v = |x: f32| PrimValue::Float(FloatValue::F32(x.to_bits()));
    assert_eq!(super::eval::function("sqrt32", &[f32v(9.)]), Some(f32v(3.)));
    assert_eq!(
        super::eval::function("clz8", &[PrimValue::Int(IntValue::I8(1))]),
        Some(PrimValue::Int(IntValue::I32(7)))
    );
}

use crate::gpumem::passes::layout;
use crate::gpumem::{DimSplice, OpaqueOp, TypeBase};

pub(super) fn array_layout(block: u32, extents: &[i64], strides: &[i64]) -> LetDecMem {
    let mut dec = array(block);
    if let MemInfo::MemArray { memory, shape, .. } = &mut dec {
        *shape = extents.iter().copied().map(int).collect();
        memory.lmad.dims = extents
            .iter()
            .zip(strides)
            .map(|(&d, &s)| LmadDim {
                shape: layout::lit(d),
                stride: layout::lit(s),
            })
            .collect();
    }
    dec
}

#[test]
fn a_read_only_slice_can_borrow_the_repeated_row_but_a_consumed_slice_cannot() {
    let src = stm(
        1,
        array(101),
        Exp::BasicOp(BasicOp::Opaque(OpaqueOp::Identity, var(0))),
    );
    let rep = stm(
        2,
        array_layout(102, &[3, 4], &[4, 1]),
        Exp::BasicOp(BasicOp::Replicate(vec![int(3)], var(1))),
    );
    let slice = vec![
        DimIndex::Fix(int(1)),
        DimIndex::Slice {
            start: int(1),
            length: int(2),
            stride: int(2),
        },
    ];
    let mut view = array_layout(102, &[2], &[2]);
    if let MemInfo::MemArray { memory, .. } = &mut view {
        memory.lmad.offset = layout::lit(5);
    }
    let sub = stm(3, view.clone(), Exp::BasicOp(BasicOp::Index(SymbolId(2), slice)));
    let mut read = vec![
        src.clone(),
        rep.clone(),
        sub.clone(),
        stm(
            4,
            array_layout(103, &[2], &[1]),
            Exp::BasicOp(BasicOp::Manifest(SymbolId(3), vec![0])),
        ),
    ];
    simplify_body(&mut read, &[SymbolId(4)]);
    assert_eq!(read.len(), 3);
    assert!(
        matches!(&read[1].pattern[0].dec,MemInfo::MemArray{memory,..} if memory.block==SymbolId(101)&&memory.lmad.offset==layout::lit(1))
    );
    let mut write = vec![
        src,
        rep,
        sub,
        stm(
            4,
            view,
            Exp::BasicOp(BasicOp::Update(
                Safety::Unsafe,
                SymbolId(3),
                vec![DimIndex::Fix(int(0))],
                int(42),
            )),
        ),
    ];
    simplify_body(&mut write, &[SymbolId(4)]);
    assert!(matches!(&write[1].exp, Exp::BasicOp(BasicOp::Replicate(..))));
    assert!(
        matches!(&write[2].pattern[0].dec,MemInfo::MemArray{memory,..} if memory.block==SymbolId(102)&&memory.lmad.offset==layout::lit(5))
    );
}

#[test]
fn partial_concat_fuses_adjacent_literals_with_a_new_block_only_for_that_run() {
    let literal = |id, x, y| {
        stm(
            id,
            array_layout(id + 100, &[2], &[1]),
            Exp::BasicOp(BasicOp::ArrayLit(vec![int(x), int(y)], TypeBase::Prim(I64))),
        )
    };
    let mut stms = vec![
        alloc(101, int(16)),
        alloc(102, int(16)),
        literal(1, 1, 2),
        literal(2, 3, 4),
        stm(
            3,
            array(103),
            Exp::BasicOp(BasicOp::Opaque(OpaqueOp::Identity, var(0))),
        ),
        stm(
            4,
            array_layout(104, &[8], &[1]),
            Exp::BasicOp(BasicOp::Concat {
                axis: 0,
                first: SymbolId(1),
                rest: vec![SymbolId(2), SymbolId(3)],
                length: int(8),
            }),
        ),
    ];
    simplify_body(&mut stms, &[SymbolId(4)]);
    assert_eq!(stms.len(), 4);
    let Exp::Op(a) = &stms[1].exp else { panic!() };
    assert!(matches!(&**a,MemOp::Alloc{bytes,..} if *bytes==int(32)));
    let MemInfo::MemArray { memory, shape, .. } = &stms[2].pattern[0].dec else {
        panic!()
    };
    assert_eq!(memory.block, stms[1].pattern[0].name);
    assert_eq!(shape, &[int(4)]);
    assert!(
        matches!(&stms[2].exp,Exp::BasicOp(BasicOp::ArrayLit(xs,_)) if xs==&[int(1),int(2),int(3),int(4)])
    );
    assert!(
        matches!(&stms[3].exp,Exp::BasicOp(BasicOp::Concat{first,rest,..}) if *first==stms[2].pattern[0].name&&rest==&[SymbolId(3)])
    );
}

#[test]
fn collapse_transpose_then_split_permute_the_original_axes() {
    let mut stms = vec![
        stm(
            1,
            array_layout(100, &[2, 3, 4], &[12, 4, 1]),
            Exp::BasicOp(BasicOp::Opaque(OpaqueOp::Identity, var(0))),
        ),
        stm(
            2,
            array_layout(100, &[2, 12], &[12, 1]),
            Exp::BasicOp(BasicOp::Reshape(
                SymbolId(1),
                super::reshape::all(3, &[int(2), int(12)]),
            )),
        ),
        stm(
            3,
            array_layout(100, &[12, 2], &[1, 12]),
            Exp::BasicOp(BasicOp::Rearrange(SymbolId(2), vec![1, 0])),
        ),
        stm(
            4,
            array_layout(100, &[3, 4, 2], &[4, 1, 12]),
            Exp::BasicOp(BasicOp::Reshape(
                SymbolId(3),
                NewShape {
                    shape: vec![int(3), int(4), int(2)],
                    splices: vec![DimSplice {
                        start: 0,
                        remove: 1,
                        insert: vec![int(3), int(4)],
                    }],
                },
            )),
        ),
    ];
    simplify_body(&mut stms, &[SymbolId(4)]);
    assert!(stms.iter().all(|s| !matches!(s.exp, Exp::BasicOp(BasicOp::Reshape(..)))));
    let perm = stms.iter().find(|s| matches!(s.exp, Exp::BasicOp(BasicOp::Rearrange(..)))).unwrap();
    assert!(matches!(&perm.exp,Exp::BasicOp(BasicOp::Rearrange(SymbolId(1),order)) if order==&[1,2,0]));
    assert_eq!(perm.pattern[0].dec, array_layout(100, &[3, 4, 2], &[4, 1, 12]));
}

#[test]
fn split_after_transpose_fuses_with_original_reshape() {
    let mut stms = vec![
        stm(
            1,
            array_layout(100, &[24], &[1]),
            Exp::BasicOp(BasicOp::Opaque(OpaqueOp::Identity, var(0))),
        ),
        stm(
            2,
            array_layout(100, &[2, 12], &[12, 1]),
            Exp::BasicOp(BasicOp::Reshape(
                SymbolId(1),
                super::reshape::all(1, &[int(2), int(12)]),
            )),
        ),
        stm(
            3,
            array_layout(100, &[12, 2], &[1, 12]),
            Exp::BasicOp(BasicOp::Rearrange(SymbolId(2), vec![1, 0])),
        ),
        stm(
            4,
            array_layout(100, &[3, 4, 2], &[4, 1, 12]),
            Exp::BasicOp(BasicOp::Reshape(
                SymbolId(3),
                NewShape {
                    shape: vec![int(3), int(4), int(2)],
                    splices: vec![DimSplice {
                        start: 0,
                        remove: 1,
                        insert: vec![int(3), int(4)],
                    }],
                },
            )),
        ),
    ];
    simplify_body(&mut stms, &[SymbolId(4)]);
    assert_eq!(stms.len(), 3);
    assert!(
        matches!(&stms[1].exp,Exp::BasicOp(BasicOp::Reshape(SymbolId(1),s)) if s.shape==[int(2),int(3),int(4)])
    );
    assert_eq!(stms[1].pattern[0].dec, array_layout(100, &[2, 3, 4], &[12, 4, 1]));
    assert!(matches!(&stms[2].exp,Exp::BasicOp(BasicOp::Rearrange(_,order)) if order==&[1,2,0]));
}

#[test]
fn nested_branch_hoists_an_invariant_read_only_under_both_guards() {
    let branch = stm(
        21,
        MemInfo::MemPrim(I64),
        Exp::Match {
            scrutinees: vec![var(1)],
            cases: vec![Case {
                pattern: vec![Some(PrimValue::Bool(true))],
                body: body(
                    vec![stm(
                        22,
                        MemInfo::MemPrim(I64),
                        Exp::BasicOp(BasicOp::Index(SymbolId(2), vec![DimIndex::Fix(int(0))])),
                    )],
                    &[var(22)],
                ),
            }],
            default: body(vec![], &[int(0)]),
            dec: MatchDec {
                returns: vec![MemInfo::MemPrim(I64)],
                sort: MatchSort::Normal,
            },
        },
    );
    let mut stms = vec![counted(
        var(0),
        &[int(0)],
        body(vec![branch, add(23, var(10), var(21))], &[var(23)]),
    )];
    simplify_body(&mut stms, &[SymbolId(30)]);
    let guard = stms
        .iter()
        .find_map(|s| match &s.exp {
            Exp::Match {
                scrutinees, cases, ..
            } if cases[0].body.stms.iter().any(|s| matches!(s.exp, Exp::BasicOp(BasicOp::Index(..)))) => {
                Some(scrutinees[0])
            }
            _ => None,
        })
        .unwrap();
    assert!(stms.iter().any(|s| SubExp::Var(s.pattern[0].name) == guard
        && matches!(s.exp, Exp::BasicOp(BasicOp::BinOp(BinOp::LogAnd, ..)))));
}

#[test]
fn floating_point_rewrites_preserve_precision_and_signed_zero() {
    use crate::op::primitive::{FloatType, FloatValue};
    let f = |x: f32| PrimValue::Float(FloatValue::F32(x.to_bits()));
    let x = 16_777_217_i64 * 2048 + 1;
    let y = (1_i64 << 62) + (1_i64 << 38) + 1;
    for n in [x, y] {
        let op = crate::op::primitive::ConvOp::SIToFP(IntType::I64, FloatType::F32);
        assert_eq!(
            super::eval::convert(op, PrimValue::Int(IntValue::I64(n))),
            Some(f(n as f32))
        );
    }
    let op = BasicOp::BinOp(BinOp::FSub(FloatType::F32), var(0), SubExp::Constant(f(-0.)));
    let mut stms = vec![stm(
        1,
        MemInfo::MemPrim(PrimType::Float(FloatType::F32)),
        Exp::BasicOp(op),
    )];
    simplify_body(&mut stms, &[SymbolId(1)]);
    assert!(matches!(
        stms[0].exp,
        Exp::BasicOp(BasicOp::BinOp(BinOp::FSub(_), _, _))
    ));
}

#[test]
fn borrowing_a_copied_slice_rebases_its_entire_view_chain() {
    let input = stm(
        1,
        array_layout(101, &[2, 3, 4], &[12, 4, 1]),
        Exp::BasicOp(BasicOp::Opaque(OpaqueOp::Identity, var(0))),
    );
    let copy = stm(
        2,
        array_layout(102, &[2, 3, 4], &[12, 4, 1]),
        Exp::BasicOp(BasicOp::Replicate(vec![], var(1))),
    );
    let full = |n| DimIndex::Slice {
        start: int(0),
        length: int(n),
        stride: int(1),
    };
    let offset = layout::mul(&layout::lit(12), layout::index(var(20)));
    let view = |dims: &[i64], strides: &[i64]| {
        let mut dec = array_layout(102, dims, strides);
        if let MemInfo::MemArray { memory, .. } = &mut dec {
            memory.lmad.offset = offset.clone();
        }
        dec
    };
    let steps = vec![
        stm(
            21,
            view(&[3, 4], &[4, 1]),
            Exp::BasicOp(BasicOp::Index(
                SymbolId(2),
                vec![DimIndex::Fix(var(20)), full(3), full(4)],
            )),
        ),
        stm(
            22,
            view(&[4, 3], &[1, 4]),
            Exp::BasicOp(BasicOp::Rearrange(SymbolId(21), vec![1, 0])),
        ),
        stm(
            23,
            array_layout(103, &[4, 3], &[3, 1]),
            Exp::BasicOp(BasicOp::Manifest(SymbolId(22), vec![0, 1])),
        ),
        stm(
            24,
            MemInfo::MemPrim(I64),
            Exp::BasicOp(BasicOp::Index(
                SymbolId(23),
                vec![DimIndex::Fix(int(0)), DimIndex::Fix(int(1))],
            )),
        ),
        add(25, var(24), var(10)),
    ];
    let mut stms = vec![input, copy, counted(int(2), &[int(0)], body(steps, &[var(25)]))];
    simplify_body(&mut stms, &[SymbolId(30)]);
    assert_eq!(stms.len(), 2);
    let Exp::Loop { body, .. } = &stms[1].exp else {
        panic!()
    };
    for stmt in &body.stms[..2] {
        let MemInfo::MemArray { memory, .. } = &stmt.pattern[0].dec else {
            panic!()
        };
        assert_eq!(memory.block, SymbolId(101));
        assert_eq!(memory.lmad.offset, offset);
    }
}

use crate::gpumem::{Diet, RetAls};

fn pair_loop(bound: SubExp) -> Statement<GpuMem> {
    let params = [0, 1]
        .into_iter()
        .map(|i| {
            (
                Param {
                    name: SymbolId(40 + i),
                    attrs: Default::default(),
                    dec: MemInfo::MemPrim(I64),
                },
                int(i.into()),
            )
        })
        .collect();
    let mut inner = stm(
        45,
        MemInfo::MemPrim(I64),
        Exp::Loop {
            params,
            form: LoopForm::For {
                index: SymbolId(42),
                ty: IntType::I64,
                bound,
            },
            body: body(
                vec![add(43, var(40), var(42)), add(44, var(41), var(40))],
                &[var(43), var(44)],
            ),
        },
    );
    inner.pattern.push(PatElem {
        name: SymbolId(46),
        dec: MemInfo::MemPrim(I64),
    });
    inner
}

fn pair_call(arg: SubExp, diet: Diet) -> Statement<GpuMem> {
    let mut call = stm(
        45,
        MemInfo::MemPrim(I64),
        Exp::Apply {
            function: "pair".into(),
            args: vec![(arg, diet)],
            returns: (0..2)
                .map(|i| {
                    (
                        MemInfo::MemPrim(I64),
                        RetAls {
                            param_aliases: vec![],
                            other_aliases: vec![i],
                        },
                    )
                })
                .collect(),
            safety: Safety::Safe,
        },
    );
    call.pattern.push(PatElem {
        name: SymbolId(46),
        dec: MemInfo::MemPrim(I64),
    });
    call
}

fn use_pair(mut before: Vec<Statement<GpuMem>>) -> Vec<Statement<GpuMem>> {
    before.extend([
        add(47, var(45), var(46)),
        add(48, var(47), var(20)),
        add(49, var(10), var(48)),
    ]);
    let mut stmts = vec![counted(var(0), &[int(0)], body(before, &[var(49)]))];
    simplify_body(&mut stmts, &[SymbolId(30)]);
    stmts
}

#[test]
fn a_nested_pair_loop_and_its_consumer_move_together_only_when_invariant() {
    let invariant = use_pair(vec![pair_loop(var(1))]);
    assert_eq!(invariant.len(), 3);
    assert!(matches!(&invariant[0].exp,Exp::Loop{params,..} if params.len()==2));
    assert_eq!(invariant[1].pattern[0].name, SymbolId(47));
    let varying = use_pair(vec![pair_loop(var(20))]);
    assert_eq!(varying.len(), 1);
    let Exp::Loop { body, .. } = &varying[0].exp else {
        panic!()
    };
    assert!(matches!(&body.stms[0].exp,Exp::Loop{params,..} if params.len()==2));
    assert_eq!(body.stms[1].pattern[0].name, SymbolId(47));
}

#[test]
fn a_multi_result_call_is_invoked_once_behind_the_loop_entry_guard() {
    let stms = use_pair(vec![pair_call(var(1), Diet::ObservePrim)]);
    let Exp::Match {
        scrutinees,
        cases,
        default,
        dec,
    } = &stms[1].exp
    else {
        panic!()
    };
    assert_eq!(dec.sort, MatchSort::Fallback);
    assert_eq!(dec.returns, vec![MemInfo::MemPrim(I64); 2]);
    assert_eq!(scrutinees, &[SubExp::Var(stms[0].pattern[0].name)]);
    assert!(
        matches!(&stms[0].exp,Exp::BasicOp(BasicOp::CmpOp(CmpOp::Slt(_),a,b)) if *a==int(0)&&*b==var(0))
    );
    assert_eq!(default.results.len(), 2);
    assert!(default.stms.is_empty() && default.results.iter().all(|r| r.value == int(0)));
    let [call] = &cases[0].body.stms[..] else { panic!() };
    assert!(matches!(&call.exp,Exp::Apply{function,..} if function=="pair"));
    for (i, r) in cases[0].body.results.iter().enumerate() {
        assert_eq!(r.value, SubExp::Var(call.pattern[i].name));
        assert_ne!(call.pattern[i].name, stms[1].pattern[i].name);
    }
}

#[test]
fn a_consumed_copy_and_a_call_that_consumes_it_remain_in_the_body() {
    let copy = stm(32, array(31), Exp::BasicOp(BasicOp::Replicate(vec![], var(1))));
    let stms = use_pair(vec![alloc(31, int(32)), copy, pair_call(var(32), Diet::Consume)]);
    let Exp::Loop { body, .. } = &stms.last().unwrap().exp else {
        panic!()
    };
    assert!(body.stms.iter().any(|s| matches!(s.exp, Exp::BasicOp(BasicOp::Replicate(..)))));
    assert!(body.stms.iter().any(|s| matches!(s.exp, Exp::Apply { .. })));
    assert!(body.stms.iter().any(|s| s.pattern[0].name == SymbolId(47)));
}

#[test]
fn loop_variant_certificate_blocks_the_whole_call_and_all_of_its_users() {
    let pred = stm(
        32,
        MemInfo::MemPrim(PrimType::Bool),
        Exp::BasicOp(BasicOp::CmpOp(CmpOp::Slt(IntType::I64), var(20), var(2))),
    );
    let cert = stm(
        33,
        MemInfo::MemPrim(PrimType::Unit),
        Exp::BasicOp(BasicOp::Assert(var(32), vec![])),
    );
    let mut call = pair_call(var(1), Diet::ObservePrim);
    call.aux.certs.push(SymbolId(33));
    let stms = use_pair(vec![pred, cert, call]);
    assert_eq!(stms.len(), 1);
    let Exp::Loop { body, .. } = &stms[0].exp else {
        panic!()
    };
    assert!(matches!(body.stms[2].exp, Exp::Apply { .. }));
    assert_eq!(body.stms[3].pattern[0].name, SymbolId(47));
}

#[test]
fn while_loop_uses_the_initial_condition_to_protect_invariant_calls() {
    let next = stm(
        49,
        MemInfo::MemPrim(PrimType::Bool),
        Exp::BasicOp(BasicOp::CmpOp(CmpOp::Slt(IntType::I64), var(48), var(2))),
    );
    let mut lp = counted(
        int(0),
        &[int(0), var(0)],
        body(
            vec![
                pair_call(var(1), Diet::ObservePrim),
                add(47, var(45), var(46)),
                add(48, var(10), var(47)),
                next,
            ],
            &[var(48), var(49)],
        ),
    );
    let Exp::Loop { params, form, .. } = &mut lp.exp else {
        unreachable!()
    };
    *form = LoopForm::While(SymbolId(11));
    params[1].0.dec = MemInfo::MemPrim(PrimType::Bool);
    lp.pattern[1].dec = MemInfo::MemPrim(PrimType::Bool);
    let mut stms = vec![lp];
    simplify_body(&mut stms, &[SymbolId(30)]);
    let Exp::Match {
        scrutinees, cases, ..
    } = &stms[0].exp
    else {
        panic!()
    };
    assert_eq!(scrutinees, &[var(0)]);
    assert!(matches!(cases[0].body.stms[0].exp, Exp::Apply { .. }));
    assert!(matches!(
        stms.last().unwrap().exp,
        Exp::Loop {
            form: LoopForm::While(_),
            ..
        }
    ));
}
