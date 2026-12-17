use super::memory_block_merging;
use crate::ast::Span;
use crate::gpumem::{
    ArrayIn, BasicOp, Body, Case, Exp, GpuMem, GpuMemProgram, HostOp, IndexExp, KernelBody, KernelResult,
    LetDecMem, Lmad, LmadDim, LoopForm, MatchDec, MatchSort, MemInfo, MemOp, NoUniqueness, Param, PatElem,
    PrimExp, Provenance, ResultManifest, SegLevel, SegOp, SegSpace, SegVirt, Space, Statement, StmAux,
    Stms, SubExp, SubExpRes,
};
use crate::op::primitive::{BinOp, IntType, IntValue, PrimType, PrimValue};
use crate::SymbolId;

fn literal(i: i64) -> SubExp {
    SubExp::Constant(PrimValue::Int(IntValue::I64(i)))
}

fn var(id: u32) -> SubExp {
    SubExp::Var(SymbolId(id))
}

fn bind(id: u32, dec: LetDecMem, exp: Exp<GpuMem>) -> Statement<GpuMem> {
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

fn alloc(id: u32, bytes: SubExp, space: Space) -> Statement<GpuMem> {
    bind(
        id,
        MemInfo::MemMem(space.clone()),
        Exp::Op(Box::new(MemOp::Alloc { bytes, space })),
    )
}

fn write(id: u32, block: u32, ty: IntType) -> Statement<GpuMem> {
    let dim = |n| IndexExp(PrimExp::Value(PrimValue::Int(IntValue::I64(n))));
    let element = PrimType::Int(ty);
    let dec = MemInfo::MemArray {
        element,
        shape: vec![literal(4)],
        uniqueness: NoUniqueness,
        memory: ArrayIn {
            block: SymbolId(block),
            lmad: Lmad {
                offset: dim(0),
                dims: vec![LmadDim {
                    stride: dim(1),
                    shape: dim(4),
                }],
            },
        },
    };
    bind(id, dec, Exp::BasicOp(BasicOp::Scratch(element, vec![literal(4)])))
}

fn program(stms: Stms<GpuMem>, results: &[u32]) -> GpuMemProgram {
    let seg = SegOp::SegMap(
        SegLevel::Thread(SegVirt::NoVirt, None),
        SegSpace {
            flat: SymbolId(10),
            dimensions: vec![(SymbolId(11), literal(16))],
        },
        vec![],
        KernelBody {
            dec: (),
            stms,
            results: results
                .iter()
                .map(|&n| KernelResult::Returns(ResultManifest::MaySimplify, vec![], var(n)))
                .collect(),
        },
    );
    GpuMemProgram {
        opaque_types: vec![],
        constants: vec![bind(
            12,
            MemInfo::MemPrim(PrimType::Unit),
            Exp::Op(Box::new(MemOp::Inner(HostOp::SegOp(seg)))),
        )],
        functions: vec![],
    }
}

fn kernel(stms: Stms<GpuMem>, results: &[u32]) -> Stms<GpuMem> {
    let mut program = program(stms, results);
    memory_block_merging(&mut program);
    let Exp::Op(op) = &mut program.constants[0].exp else {
        panic!()
    };
    let MemOp::Inner(HostOp::SegOp(SegOp::SegMap(_, _, _, kernel))) = &mut **op else {
        panic!()
    };
    std::mem::take(&mut kernel.stms)
}

fn two_buffers() -> Stms<GpuMem> {
    vec![
        alloc(1, literal(16), Space::Default),
        alloc(2, literal(32), Space::Default),
        write(3, 1, IntType::I32),
        write(4, 2, IntType::I32),
    ]
}

#[test]
fn nonoverlapping_writes_reuse_the_larger_capacity() {
    let stms = kernel(two_buffers(), &[4]);
    assert_eq!(stms.len(), 3);
    let Exp::Op(op) = &stms[0].exp else { panic!() };
    assert!(matches!(&**op, MemOp::Alloc { bytes, .. } if *bytes == literal(32)));
    for stm in &stms[1..] {
        let MemInfo::MemArray { memory, .. } = &stm.pattern[0].dec else {
            panic!()
        };
        assert_eq!(memory.block, stms[0].pattern[0].name);
    }
}

#[test]
fn alias_live_at_kernel_exit_prevents_reuse() {
    let mut stms = two_buffers();
    stms.insert(
        3,
        bind(
            5,
            stms[2].pattern[0].dec.clone(),
            Exp::BasicOp(BasicOp::SubExp(var(3))),
        ),
    );
    assert_eq!(kernel(stms, &[5, 4]).len(), 5);
}

#[test]
fn distinct_element_widths_and_spaces_never_interleave() {
    let mut stms = two_buffers();
    stms[3] = write(4, 2, IntType::I64);
    assert_eq!(kernel(stms, &[4]).len(), 4);
    let mut stms = two_buffers();
    stms[1] = alloc(2, literal(32), Space::Named("shared".into()));
    assert_eq!(kernel(stms, &[4]).len(), 4);
}

#[test]
fn computes_maximum_of_invariant_sizes_but_skips_segment_indices() {
    let mut stms = two_buffers();
    stms[1] = alloc(2, var(42), Space::Default);
    let merged = kernel(stms.clone(), &[4]);
    assert!(
        matches!(merged[0].exp, Exp::BasicOp(BasicOp::BinOp(BinOp::UMax(IntType::I64), a,b)) if a==literal(16) && b==var(42))
    );
    stms[1] = alloc(2, var(11), Space::Default);
    let unchanged = kernel(stms, &[4]);
    assert!(matches!(unchanged[0].exp, Exp::Op(_)));
    assert!(matches!(unchanged[1].exp, Exp::Op(_)));
}

#[test]
fn expansion_hoists_the_uniform_maximum_created_by_merging() {
    let mut stms = two_buffers();
    stms[1] = alloc(2, var(42), Space::Default);
    let mut p = program(stms, &[4]);
    memory_block_merging(&mut p);
    super::super::expand_allocations::expand_allocations(&mut p).unwrap();
    let [host @ .., launch] = &p.constants[..] else {
        panic!("allocation stayed in kernel")
    };
    assert_eq!(block_count(host), 1);
    let (block, bytes) = host
        .iter()
        .find_map(|s| {
            let Exp::Op(op) = &s.exp else { return None };
            let MemOp::Alloc { bytes, .. } = &**op else {
                return None;
            };
            Some((s.pattern[0].name, *bytes))
        })
        .unwrap();
    let binding = |value| host.iter().find(|s| SubExp::Var(s.pattern[0].name) == value).map(|s| &s.exp);
    let Some(Exp::BasicOp(BasicOp::BinOp(BinOp::Mul(..), a, b))) = binding(bytes) else {
        panic!("missing per-thread size multiplication")
    };
    assert!([*a, *b].into_iter().any(|size| matches!(
        binding(size),
        Some(Exp::BasicOp(BasicOp::BinOp(BinOp::UMax(IntType::I64), x, y)))
        if [*x, *y].contains(&literal(16)) && [*x, *y].contains(&var(42))
    )));
    let Exp::Op(op) = &launch.exp else { panic!() };
    let MemOp::Inner(HostOp::SegOp(SegOp::SegMap(_, _, _, kernel))) = &**op else {
        panic!()
    };
    assert_eq!(block_count(&kernel.stms), 0);
    let arrays = kernel
        .stms
        .iter()
        .flat_map(|s| &s.pattern)
        .filter(|p| matches!(&p.dec, MemInfo::MemArray {memory, ..} if memory.block == block));
    assert_eq!(arrays.count(), 2);
}

fn body(stms: Stms<GpuMem>, block: u32) -> Body<GpuMem> {
    Body {
        dec: (),
        stms,
        results: vec![SubExpRes {
            certs: vec![],
            value: var(block),
        }],
    }
}

fn block_count(stms: &[Statement<GpuMem>]) -> usize {
    stms.iter().filter(|s| matches!(&s.exp, Exp::Op(op) if matches!(**op, MemOp::Alloc { .. }))).count()
}

fn select_memory() -> Statement<GpuMem> {
    let arm = |block, bytes| {
        body(
            vec![
                alloc(block, literal(bytes), Space::Default),
                write(block + 2, block, IntType::I32),
            ],
            block,
        )
    };
    bind(
        5,
        MemInfo::MemMem(Space::Default),
        Exp::Match {
            scrutinees: vec![var(32)],
            cases: vec![Case {
                pattern: vec![Some(PrimValue::Bool(true))],
                body: arm(1, 16),
            }],
            default: arm(2, 32),
            dec: MatchDec {
                returns: vec![MemInfo::MemMem(Space::Default)],
                sort: MatchSort::Normal,
            },
        },
    )
}

#[test]
fn mutually_exclusive_allocations_share_a_color_and_return_it() {
    let stms = kernel(vec![select_memory()], &[5]);
    let [block, select] = &stms[..] else { panic!() };
    assert!(
        matches!(&block.exp, Exp::Op(op) if matches!(**op, MemOp::Alloc { bytes, .. } if bytes == literal(32)))
    );
    let Exp::Match { cases, default, .. } = &select.exp else {
        panic!()
    };
    for arm in [&cases[0].body, default] {
        assert_eq!(block_count(&arm.stms), 0);
        assert_eq!(arm.results[0].value, SubExp::Var(block.pattern[0].name));
        let MemInfo::MemArray { memory, .. } = &arm.stms[0].pattern[0].dec else {
            panic!()
        };
        assert_eq!(memory.block, block.pattern[0].name);
    }
}

#[test]
fn selected_block_interferes_with_later_storage_until_its_last_use() {
    let stms = vec![
        select_memory(),
        alloc(6, literal(16), Space::Default),
        write(7, 6, IntType::I32),
        write(8, 5, IntType::I32),
    ];
    assert_eq!(block_count(&kernel(stms, &[7, 8])), 2);
}

#[test]
fn loop_arguments_interfere_with_temporaries_but_temporaries_can_share() {
    let repeated = bind(
        5,
        MemInfo::MemMem(Space::Default),
        Exp::Loop {
            params: vec![(
                Param {
                    attrs: Default::default(),
                    name: SymbolId(7),
                    dec: MemInfo::MemMem(Space::Default),
                },
                var(6),
            )],
            form: LoopForm::For {
                index: SymbolId(9),
                ty: IntType::I64,
                bound: var(64),
            },
            body: body(two_buffers(), 7),
        },
    );
    let stms = kernel(vec![alloc(6, literal(32), Space::Default), repeated], &[5]);
    assert_eq!(block_count(&stms), 2);
    let Exp::Loop { params, body, .. } = &stms.last().unwrap().exp else {
        panic!()
    };
    assert_eq!(block_count(&body.stms), 0);
    for s in &body.stms {
        let MemInfo::MemArray { memory, .. } = &s.pattern[0].dec else {
            panic!()
        };
        assert_ne!(SubExp::Var(memory.block), params[0].1);
    }
}

#[test]
fn branch_local_sizes_stay_scoped() {
    let mut select = select_memory();
    let Exp::Match { default, .. } = &mut select.exp else {
        panic!()
    };
    default.stms[0] = alloc(2, var(13), Space::Default);
    default.stms.insert(
        0,
        bind(
            13,
            MemInfo::MemPrim(PrimType::Int(IntType::I64)),
            Exp::BasicOp(BasicOp::SubExp(var(11))),
        ),
    );
    let stms = kernel(vec![select], &[5]);
    let Exp::Match { default, .. } = &stms.last().unwrap().exp else {
        panic!()
    };
    assert_eq!(block_count(&default.stms), 1);
    assert_eq!(block_count(&stms), 1);
}

#[test]
fn variable_capacities_are_deduplicated_and_constants_fold_unsigned() {
    let sizes = [literal(2), var(41), var(41), var(42), literal(-1)];
    let mut stms = vec![];
    for (i, bytes) in sizes.into_iter().enumerate() {
        let id = i as u32 + 20;
        stms.push(alloc(id, bytes, Space::Default));
        stms.push(write(id + 10, id, IntType::I32));
    }
    let merged = kernel(stms, &[34]);
    assert_eq!(block_count(&merged), 1);
    assert_eq!(merged.len(), 8);
    assert!(matches!(merged[0].exp, Exp::BasicOp(BasicOp::BinOp(BinOp::UMax(_), a,_)) if a == literal(-1)));
    assert!(
        matches!(merged[1].exp, Exp::BasicOp(BasicOp::BinOp(BinOp::UMax(_), SubExp::Var(a),_)) if a == merged[0].pattern[0].name)
    );
}

#[test]
fn nested_uniform_maxima_are_available_to_expansion() {
    let mut stms = two_buffers();
    stms[1] = alloc(2, var(42), Space::Default);
    let mut inner = program(stms, &[4]).constants.remove(0);
    inner.pattern[0].name = SymbolId(15);
    let Exp::Op(op) = &mut inner.exp else { panic!() };
    let MemOp::Inner(HostOp::SegOp(SegOp::SegMap(level, space, _, _))) = &mut **op else {
        panic!()
    };
    *level = SegLevel::ThreadInBlock(SegVirt::NoVirt);
    space.flat = SymbolId(13);
    space.dimensions[0].0 = SymbolId(14);
    let mut p = program(vec![inner], &[15]);
    let Exp::Op(op) = &mut p.constants[0].exp else {
        panic!()
    };
    let MemOp::Inner(HostOp::SegOp(SegOp::SegMap(level, _, _, _))) = &mut **op else {
        panic!()
    };
    *level = SegLevel::Block(SegVirt::NoVirt, None);
    memory_block_merging(&mut p);
    super::super::expand_allocations::expand_allocations(&mut p).unwrap();
    assert_eq!(block_count(&p.constants), 1);
    assert!(p
        .constants
        .iter()
        .any(|s| matches!(s.exp, Exp::BasicOp(BasicOp::BinOp(BinOp::UMax(_), _, _)))));
}

#[test]
fn width_restriction_only_applies_when_expansion_interleaves_elements() {
    let shared = Space::Named("shared".into());
    let stms = vec![
        alloc(1, literal(16), shared.clone()),
        alloc(2, literal(32), shared),
        write(3, 1, IntType::I32),
        write(4, 2, IntType::I64),
    ];
    assert_eq!(block_count(&kernel(stms.clone(), &[4])), 2);
    let mut p = program(stms, &[4]);
    let Exp::Op(op) = &mut p.constants[0].exp else {
        panic!()
    };
    let MemOp::Inner(HostOp::SegOp(SegOp::SegMap(level, _, _, _))) = &mut **op else {
        panic!()
    };
    *level = SegLevel::Block(SegVirt::NoVirt, None);
    memory_block_merging(&mut p);
    let Exp::Op(op) = &p.constants[0].exp else {
        panic!()
    };
    let MemOp::Inner(HostOp::SegOp(SegOp::SegMap(_, _, _, k))) = &**op else {
        panic!()
    };
    assert_eq!(block_count(&k.stms), 1);
}

#[test]
fn branch_alias_carries_the_width_to_both_origins() {
    let mut select = select_memory();
    let Exp::Match { cases, default, .. } = &mut select.exp else {
        panic!()
    };
    cases[0].body.stms.truncate(1);
    default.stms.truncate(1);
    let stms = vec![
        select,
        write(6, 5, IntType::I32),
        alloc(7, literal(32), Space::Default),
        write(8, 7, IntType::I64),
    ];
    assert_eq!(block_count(&kernel(stms, &[8])), 2);
}

#[test]
fn allocation_certificates_remain_in_their_original_scope() {
    let mut stms = two_buffers();
    stms[0].aux.certs.push(SymbolId(31));
    let merged = kernel(stms, &[4]);
    assert_eq!(block_count(&merged), 1);
    assert!(merged[0].aux.certs.is_empty());
    assert_eq!(merged[1].aux.certs, vec![SymbolId(31)]);
    assert!(
        matches!(merged[1].exp, Exp::BasicOp(BasicOp::SubExp(SubExp::Var(block))) if block == merged[0].pattern[0].name)
    );
}
