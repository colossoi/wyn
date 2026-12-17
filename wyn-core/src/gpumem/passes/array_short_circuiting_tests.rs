use super::{
    access::Bounds,
    array_short_circuiting, index,
    layout::{add, mul},
    overlap::disjoint,
    Stm,
};
use crate::ast::Span;
use crate::gpumem::{
    ArrayIn, BasicOp, Body, Case, DimIndex, Exp, Ext, FunDef, GpuMem, GpuMemProgram, HistOp, HostOp,
    KernelBody, KernelResult, Lambda, LetDecMem, Lmad, LmadDim, LoopForm, MatchDec, MatchSort, MemInfo,
    MemOp, MemReturn, NoUniqueness, Param, PatElem, Provenance, ResultManifest, SegLevel, SegOp, SegSpace,
    SegVirt, Space, StmAux, SubExp, SubExpRes, Type, Uniqueness,
};
use crate::op::primitive::{IntType, IntValue, PrimType, PrimValue, Safety};
use crate::SymbolId;

const I64: PrimType = PrimType::Int(IntType::I64);

fn n(x: i64) -> SubExp {
    SubExp::Constant(PrimValue::Int(IntValue::I64(x)))
}

fn var(x: u32) -> SubExp {
    SubExp::Var(SymbolId(x))
}

fn statement(name: u32, dec: LetDecMem, exp: Exp<GpuMem>) -> Stm {
    Stm {
        pattern: vec![PatElem {
            name: SymbolId(name),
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

fn alloc(block: u32) -> Stm {
    statement(
        block,
        MemInfo::MemMem(Space::Default),
        Exp::Op(Box::new(MemOp::Alloc {
            bytes: n(64),
            space: Space::Default,
        })),
    )
}

fn array(name: u32, block: u32, len: i64, op: BasicOp) -> Stm {
    statement(
        name,
        MemInfo::MemArray {
            element: I64,
            shape: vec![n(len)],
            uniqueness: NoUniqueness,
            memory: ArrayIn {
                block: SymbolId(block),
                lmad: Lmad {
                    offset: index(n(0)),
                    dims: vec![LmadDim {
                        stride: index(n(1)),
                        shape: index(n(len)),
                    }],
                },
            },
        },
        Exp::BasicOp(op),
    )
}

fn producer(name: u32, block: u32) -> Stm {
    array(
        name,
        block,
        4,
        BasicOp::Iota {
            length: n(4),
            start: n(0),
            stride: n(1),
            element: IntType::I64,
        },
    )
}

fn binding(stm: &Stm) -> &ArrayIn {
    let MemInfo::MemArray { memory, .. } = &stm.pattern[0].dec else {
        panic!()
    };
    memory
}

#[test]
fn copies_move_only_into_dominating_blocks_with_available_certificates() {
    let mut copy = array(4, 2, 4, BasicOp::Replicate(vec![], var(3)));
    copy.aux.certs.push(SymbolId(5));
    let cert = statement(
        5,
        MemInfo::MemPrim(PrimType::Unit),
        Exp::BasicOp(BasicOp::Assert(SubExp::Constant(PrimValue::Bool(true)), vec![])),
    );
    let mut body = vec![alloc(1), alloc(2), producer(3, 1), cert, copy];
    coalesce(&mut body, &[]);
    assert_eq!(binding(&body[2]).block, SymbolId(1));
    body.swap(2, 3);
    for live in [SymbolId(1), SymbolId(3)] {
        coalesce(&mut body, &[live]);
        assert_eq!(binding(&body[3]).block, SymbolId(1));
    }
    coalesce(&mut body, &[]);
    assert_eq!(binding(&body[3]), binding(&body[4]));
    assert_eq!(body[3].aux.certs, vec![SymbolId(5)]);
}

#[test]
fn concat_producers_write_disjoint_destination_slices() {
    let concat = array(
        6,
        3,
        8,
        BasicOp::Concat {
            axis: 0,
            first: SymbolId(4),
            rest: vec![SymbolId(5)],
            length: n(8),
        },
    );
    let mut body = vec![
        alloc(1),
        alloc(2),
        alloc(3),
        producer(4, 1),
        producer(5, 2),
        concat,
    ];
    coalesce(&mut body, &[SymbolId(6)]);
    for (i, offset) in [(3, 0), (4, 4)] {
        let dest = binding(&body[i]);
        assert_eq!(dest.block, SymbolId(3));
        assert_eq!(dest.lmad.offset, index(n(offset)));
        assert_eq!(dest.lmad.dims[0].shape, index(n(4)));
    }
}

#[test]
fn checked_updates_require_a_proof_that_the_slice_is_in_bounds() {
    let update = |start| {
        array(
            5,
            2,
            8,
            BasicOp::Update(
                Safety::Safe,
                SymbolId(3),
                vec![DimIndex::Slice {
                    start,
                    length: n(4),
                    stride: n(1),
                }],
                var(4),
            ),
        )
    };
    let mut body = vec![
        alloc(1),
        alloc(2),
        array(3, 2, 8, BasicOp::Scratch(I64, vec![n(8)])),
        producer(4, 1),
        update(n(5)),
    ];
    coalesce(&mut body, &[SymbolId(5)]);
    assert_eq!(binding(&body[3]).block, SymbolId(1));
    body[4] = update(var(17));
    coalesce(&mut body, &[SymbolId(5)]);
    assert_eq!(binding(&body[3]).block, SymbolId(1));
    body[4] = update(n(2));
    coalesce(&mut body, &[SymbolId(5)]);
    assert_eq!(binding(&body[3]).block, SymbolId(2));
    assert_eq!(binding(&body[3]).lmad.offset, index(n(2)));
}

#[test]
fn only_one_pointwise_input_can_share_the_map_result() {
    let load = |name, input, i| {
        statement(
            name,
            MemInfo::MemPrim(I64),
            Exp::BasicOp(BasicOp::Index(SymbolId(input), vec![DimIndex::Fix(i)])),
        )
    };
    let map = |index| {
        let mut out = producer(6, 3);
        out.exp = Exp::Op(Box::new(MemOp::Inner(HostOp::SegOp(SegOp::SegMap(
            SegLevel::Thread(SegVirt::NoVirt, None),
            SegSpace {
                flat: SymbolId(7),
                dimensions: vec![(SymbolId(8), n(4))],
            },
            vec![Type::Prim(I64)],
            KernelBody {
                dec: (),
                stms: vec![load(9, 4, index), load(10, 5, index)],
                results: vec![KernelResult::Returns(ResultManifest::MaySimplify, vec![], var(9))],
            },
        )))));
        out
    };
    let mut body = vec![
        alloc(1),
        alloc(2),
        alloc(3),
        producer(4, 1),
        producer(5, 2),
        map(n(0)),
    ];
    coalesce(&mut body, &[SymbolId(6)]);
    assert_eq!(binding(&body[3]).block, SymbolId(1));
    assert_eq!(binding(&body[4]).block, SymbolId(2));
    body[5] = map(var(8));
    coalesce(&mut body, &[SymbolId(6)]);
    assert_eq!(binding(&body[3]).block, SymbolId(3));
    assert_eq!(binding(&body[4]).block, SymbolId(2));
}

fn coalesce(stms: &mut Vec<Stm>, results: &[SymbolId]) {
    let mut program = GpuMemProgram {
        opaque_types: vec![],
        constants: vec![],
        functions: vec![FunDef {
            name: "f".into(),
            entry_point: None,
            attrs: Default::default(),
            params: vec![],
            return_types: vec![],
            body: Body {
                dec: (),
                stms: std::mem::take(stms),
                results: results
                    .iter()
                    .map(|&v| SubExpRes {
                        value: SubExp::Var(v),
                        certs: vec![],
                    })
                    .collect(),
            },
        }],
    };
    array_short_circuiting(&mut program);
    *stms = program.functions.remove(0).body.stms;
}

fn copy(name: u32, block: u32, source: u32) -> Stm {
    array(name, block, 4, BasicOp::Replicate(vec![], var(source)))
}

fn result(x: u32) -> SubExpRes {
    SubExpRes {
        value: var(x),
        certs: vec![],
    }
}

#[test]
fn coalesces_chains_and_their_intervening_views_but_not_escaping_aliases() {
    let alias = array(6, 1, 4, BasicOp::SubExp(var(5)));
    let read = statement(
        7,
        MemInfo::MemPrim(I64),
        Exp::BasicOp(BasicOp::Index(SymbolId(6), vec![DimIndex::Fix(n(0))])),
    );
    let mut body = vec![
        alloc(1),
        alloc(2),
        alloc(3),
        producer(5, 1),
        alias,
        read,
        copy(8, 2, 5),
        copy(9, 3, 8),
    ];
    coalesce(&mut body, &[SymbolId(9), SymbolId(6)]);
    assert_eq!(binding(&body[3]).block, SymbolId(1));
    assert_eq!(binding(&body[6]).block, SymbolId(3));
    coalesce(&mut body, &[SymbolId(9)]);
    assert_eq!(binding(&body[3]).block, SymbolId(3));
    assert_eq!(binding(&body[4]), binding(&body[3]));
}

#[test]
fn only_overlapping_reads_inhibit_a_strided_update() {
    for (read, expected) in [(3, 2), (4, 1)] {
        let load = statement(
            7,
            MemInfo::MemPrim(I64),
            Exp::BasicOp(BasicOp::Index(SymbolId(3), vec![DimIndex::Fix(n(read))])),
        );
        let update = array(
            5,
            2,
            8,
            BasicOp::Update(
                Safety::Unsafe,
                SymbolId(3),
                vec![DimIndex::Slice {
                    start: n(0),
                    length: n(4),
                    stride: n(2),
                }],
                var(4),
            ),
        );
        let mut body = vec![
            alloc(1),
            alloc(2),
            array(3, 2, 8, BasicOp::Scratch(I64, vec![n(8)])),
            producer(4, 1),
            load,
            update,
        ];
        coalesce(&mut body, &[SymbolId(5), SymbolId(7)]);
        assert_eq!(binding(&body[3]).block, SymbolId(expected));
    }
}

#[test]
fn a_late_scalar_offset_is_translated_to_the_source_scope() {
    let offset = statement(6, MemInfo::MemPrim(I64), Exp::BasicOp(BasicOp::SubExp(n(2))));
    let update = array(
        5,
        2,
        8,
        BasicOp::Update(
            Safety::Unsafe,
            SymbolId(3),
            vec![DimIndex::Slice {
                start: var(6),
                length: n(4),
                stride: n(1),
            }],
            var(4),
        ),
    );
    let mut body = vec![
        alloc(1),
        alloc(2),
        array(3, 2, 8, BasicOp::Scratch(I64, vec![n(8)])),
        producer(4, 1),
        offset,
        update,
    ];
    coalesce(&mut body, &[SymbolId(5)]);
    assert_eq!(binding(&body[3]).lmad.offset, index(n(2)));
}

#[test]
fn every_branch_must_agree_on_the_destination_including_raw_block_results() {
    let arm = |block, name| Body {
        dec: (),
        stms: vec![alloc(block), producer(name, block)],
        results: vec![result(block), result(name)],
    };
    let mut branch = producer(6, 5);
    branch.pattern.insert(
        0,
        PatElem {
            name: SymbolId(5),
            dec: MemInfo::MemMem(Space::Default),
        },
    );
    branch.exp = Exp::Match {
        scrutinees: vec![var(11)],
        cases: vec![Case {
            pattern: vec![None],
            body: arm(1, 2),
        }],
        default: arm(3, 4),
        dec: MatchDec {
            returns: vec![
                MemInfo::MemMem(Space::Default),
                MemInfo::MemArray {
                    element: I64,
                    shape: vec![Ext::Free(n(4))],
                    uniqueness: NoUniqueness,
                    memory: MemReturn::ReturnsNewBlock(
                        Space::Default,
                        0,
                        binding(&producer(4, 3)).lmad.as_free(),
                    ),
                },
            ],
            sort: MatchSort::Normal,
        },
    };
    let mut body = vec![alloc(7), branch, copy(8, 7, 6)];
    coalesce(&mut body, &[SymbolId(8)]);
    let Exp::Match {
        cases, default, dec, ..
    } = &body[1].exp
    else {
        panic!()
    };
    assert!(matches!(
        dec.returns[1],
        MemInfo::MemArray {
            memory: MemReturn::ReturnsInBlock(SymbolId(7), _),
            ..
        }
    ));
    for arm in [&cases[0].body, default] {
        assert_eq!(binding(&arm.stms[1]).block, SymbolId(7));
        assert_eq!(arm.results[0].value, var(7));
    }
}

#[test]
fn a_late_parameter_read_prevents_the_entire_loop_rewrite() {
    for late in [true, false] {
        let mut loop_stm = producer(6, 1);
        let mut stms = vec![producer(9, 3)];
        if late {
            stms.push(statement(
                10,
                MemInfo::MemPrim(I64),
                Exp::BasicOp(BasicOp::Index(SymbolId(5), vec![DimIndex::Fix(n(0))])),
            ));
        }
        loop_stm.exp = Exp::Loop {
            params: vec![(
                Param {
                    name: SymbolId(5),
                    attrs: Default::default(),
                    dec: MemInfo::MemArray {
                        element: I64,
                        shape: vec![n(4)],
                        uniqueness: Uniqueness::Unique,
                        memory: binding(&loop_stm).clone(),
                    },
                },
                var(4),
            )],
            form: LoopForm::For {
                index: SymbolId(8),
                ty: IntType::I64,
                bound: n(7),
            },
            body: Body {
                dec: (),
                stms,
                results: vec![result(9)],
            },
        };
        let mut body = vec![
            alloc(1),
            alloc(2),
            alloc(3),
            producer(4, 1),
            loop_stm,
            copy(7, 2, 6),
        ];
        coalesce(&mut body, &[SymbolId(7)]);
        let Exp::Loop {
            params, body: inner, ..
        } = &body[4].exp
        else {
            panic!()
        };
        let MemInfo::MemArray { memory, .. } = &params[0].0.dec else {
            panic!()
        };
        assert_eq!(binding(&body[3]).block, SymbolId(if late { 1 } else { 2 }));
        assert_eq!(memory, binding(&body[4]));
        assert_eq!(binding(&inner.stms[0]).block, SymbolId(if late { 3 } else { 2 }));
    }
}

#[test]
fn kernel_arrays_write_to_their_own_slice_of_the_final_destination() {
    let mut map = producer(2, 1);
    let MemInfo::MemArray { shape, memory, .. } = &mut map.pattern[0].dec else {
        panic!()
    };
    shape.insert(0, n(6));
    memory.lmad.dims.insert(
        0,
        LmadDim {
            stride: index(n(4)),
            shape: index(n(6)),
        },
    );
    map.exp = Exp::Op(Box::new(MemOp::Inner(HostOp::SegOp(SegOp::SegMap(
        SegLevel::Thread(SegVirt::NoVirt, None),
        SegSpace {
            flat: SymbolId(3),
            dimensions: vec![(SymbolId(4), n(6))],
        },
        vec![Type::Array(I64, vec![n(4)], NoUniqueness)],
        KernelBody {
            dec: (),
            stms: vec![alloc(5), producer(6, 5)],
            results: vec![KernelResult::Returns(ResultManifest::MaySimplify, vec![], var(6))],
        },
    )))));
    let mut stms = vec![alloc(1), map];
    coalesce(&mut stms, &[SymbolId(2)]);
    let Exp::Op(op) = &stms[1].exp else { panic!() };
    let MemOp::Inner(HostOp::SegOp(SegOp::SegMap(_, _, _, kernel))) = &**op else {
        panic!()
    };
    let row = binding(&kernel.stms[1]);
    assert_eq!(row.block, SymbolId(1));
    assert_eq!(row.lmad.offset, super::layout::mul(&index(n(4)), index(var(4))));
}

#[test]
fn an_argument_supplies_the_destination_only_if_unique() {
    for uniqueness in [Uniqueness::Unique, Uniqueness::Nonunique] {
        let mut program = GpuMemProgram {
            opaque_types: vec![],
            constants: vec![],
            functions: vec![FunDef {
                name: "copy".into(),
                entry_point: None,
                attrs: Default::default(),
                params: vec![
                    Param {
                        name: SymbolId(1),
                        attrs: Default::default(),
                        dec: MemInfo::MemMem(Space::Default),
                    },
                    Param {
                        name: SymbolId(2),
                        attrs: Default::default(),
                        dec: MemInfo::MemArray {
                            element: I64,
                            shape: vec![n(4)],
                            uniqueness,
                            memory: binding(&producer(2, 1)).clone(),
                        },
                    },
                ],
                return_types: vec![],
                body: Body {
                    dec: (),
                    stms: vec![alloc(3), copy(4, 3, 2)],
                    results: vec![result(4)],
                },
            }],
        };
        array_short_circuiting(&mut program);
        let f = &program.functions[0];
        if uniqueness == Uniqueness::Unique {
            assert_eq!(f.params[0].name, SymbolId(3));
            assert_eq!(f.body.stms.len(), 1);
        } else {
            assert_eq!(f.params[0].name, SymbolId(1));
            assert_eq!(f.body.stms.len(), 2);
        }
    }
}

#[test]
fn branches_updating_a_shared_input_move_the_original_producer_once() {
    let arm = |name, i| Body {
        dec: (),
        stms: vec![array(
            name,
            1,
            4,
            BasicOp::Update(Safety::Unsafe, SymbolId(3), vec![DimIndex::Fix(n(i))], n(9)),
        )],
        results: vec![result(name)],
    };
    let mut branch = producer(6, 1);
    branch.exp = Exp::Match {
        scrutinees: vec![var(11)],
        cases: vec![Case {
            pattern: vec![None],
            body: arm(4, 1),
        }],
        default: arm(5, 2),
        dec: MatchDec {
            returns: vec![MemInfo::MemArray {
                element: I64,
                shape: vec![Ext::Free(n(4))],
                uniqueness: NoUniqueness,
                memory: MemReturn::ReturnsInBlock(SymbolId(1), binding(&branch).lmad.as_free()),
            }],
            sort: MatchSort::Normal,
        },
    };
    let mut stms = vec![alloc(1), alloc(2), producer(3, 1), branch, copy(7, 2, 6)];
    coalesce(&mut stms, &[SymbolId(7)]);
    assert_eq!(binding(&stms[2]).block, SymbolId(2));
    let Exp::Match { cases, default, .. } = &stms[3].exp else {
        panic!()
    };
    for body in [&cases[0].body, default] {
        assert_eq!(binding(&body.stms[0]), binding(&stms[2]));
    }
}

#[test]
fn disjoint_loop_reads_allow_a_later_update_but_a_single_overlap_blocks_it() {
    for (iterations, expected) in [(4, 2), (5, 1)] {
        let load = statement(
            9,
            MemInfo::MemPrim(I64),
            Exp::BasicOp(BasicOp::Index(SymbolId(3), vec![DimIndex::Fix(var(8))])),
        );
        let read_loop = statement(
            10,
            MemInfo::MemPrim(I64),
            Exp::Loop {
                params: vec![(
                    Param {
                        name: SymbolId(7),
                        attrs: Default::default(),
                        dec: MemInfo::MemPrim(I64),
                    },
                    n(0),
                )],
                form: LoopForm::For {
                    index: SymbolId(8),
                    ty: IntType::I64,
                    bound: n(iterations),
                },
                body: Body {
                    dec: (),
                    stms: vec![load],
                    results: vec![result(9)],
                },
            },
        );
        let update = array(
            5,
            2,
            8,
            BasicOp::Update(
                Safety::Unsafe,
                SymbolId(3),
                vec![DimIndex::Slice {
                    start: n(4),
                    length: n(4),
                    stride: n(1),
                }],
                var(4),
            ),
        );
        let mut body = vec![
            alloc(1),
            alloc(2),
            array(3, 2, 8, BasicOp::Scratch(I64, vec![n(8)])),
            producer(4, 1),
            read_loop,
            update,
        ];
        coalesce(&mut body, &[SymbolId(5), SymbolId(10)]);
        assert_eq!(binding(&body[3]).block, SymbolId(expected));
    }
}

#[test]
fn symbolic_row_pitches_separate_columns_and_contiguous_slabs() {
    let mut facts = Bounds::default();
    facts.nonnegative.extend([SymbolId(1), SymbolId(2)]);
    let k = index(var(1));
    let pitch = add(index(var(2)), index(n(5)));
    let matrix = |offset, width| Lmad {
        offset,
        dims: vec![
            LmadDim {
                shape: k.clone(),
                stride: pitch.clone(),
            },
            LmadDim {
                shape: width,
                stride: index(n(1)),
            },
        ],
    };
    let left = matrix(index(n(0)), index(n(3)));
    assert!(disjoint(&left, &matrix(index(n(3)), index(n(2))), &facts));
    assert!(!disjoint(&left, &matrix(index(n(2)), index(n(2))), &facts));
    let slab = matrix(index(n(0)), pitch.clone());
    let after = matrix(mul(&k, pitch.clone()), pitch.clone());
    assert!(disjoint(&slab, &after, &facts));
}

#[test]
fn bounded_strided_regions_can_be_disjoint_despite_overlapping_spans() {
    let lane = |base, count, stride| Lmad {
        offset: index(n(base)),
        dims: vec![LmadDim {
            shape: index(n(count)),
            stride: index(n(stride)),
        }],
    };
    let facts = Bounds::default();
    // {0,3,6} vs {1,5} or {2,6}.
    assert!(disjoint(&lane(0, 3, 3), &lane(1, 2, 4), &facts));
    assert!(!disjoint(&lane(0, 3, 3), &lane(2, 2, 4), &facts));
}

#[test]
fn permuted_map_inputs_relay_out_the_producer_without_a_cross_thread_read() {
    let matrix = |name, block| {
        let mut stmt = producer(name, block);
        let MemInfo::MemArray { shape, memory, .. } = &mut stmt.pattern[0].dec else {
            panic!()
        };
        *shape = vec![n(2), n(2)];
        memory.lmad.dims = vec![
            LmadDim {
                shape: index(n(2)),
                stride: index(n(2)),
            },
            LmadDim {
                shape: index(n(2)),
                stride: index(n(1)),
            },
        ];
        stmt.exp = Exp::BasicOp(BasicOp::Replicate(shape.clone(), n(3)));
        stmt
    };
    for conflicting in [false, true] {
        let mut map = matrix(4, 2);
        let load = |name, i, j| {
            statement(
                name,
                MemInfo::MemPrim(I64),
                Exp::BasicOp(BasicOp::Index(
                    SymbolId(3),
                    vec![DimIndex::Fix(var(i)), DimIndex::Fix(var(j))],
                )),
            )
        };
        let mut stms = vec![load(8, 7, 6)];
        if conflicting {
            stms.push(load(9, 6, 7));
        }
        map.exp = Exp::Op(Box::new(MemOp::Inner(HostOp::SegOp(SegOp::SegMap(
            SegLevel::Thread(SegVirt::NoVirt, None),
            SegSpace {
                flat: SymbolId(5),
                dimensions: vec![(SymbolId(6), n(2)), (SymbolId(7), n(2))],
            },
            vec![Type::Prim(I64)],
            KernelBody {
                dec: (),
                stms,
                results: vec![KernelResult::Returns(ResultManifest::MaySimplify, vec![], var(8))],
            },
        )))));
        let mut stms = vec![alloc(1), alloc(2), matrix(3, 1), map];
        coalesce(&mut stms, &[SymbolId(4)]);
        let placed = binding(&stms[2]);
        assert_eq!(placed.block, SymbolId(if conflicting { 1 } else { 2 }));
        if !conflicting {
            assert_eq!(placed.lmad.dims[0].stride, index(n(1)));
            assert_eq!(placed.lmad.dims[1].stride, index(n(2)));
        }
    }
}

#[test]
fn a_captured_array_and_its_branch_result_move_together() {
    let arm = Body {
        dec: (),
        stms: vec![],
        results: vec![result(3)],
    };
    let mut branch = producer(4, 1);
    branch.exp = Exp::Match {
        scrutinees: vec![var(10)],
        cases: vec![Case {
            pattern: vec![None],
            body: arm.clone(),
        }],
        default: arm,
        dec: MatchDec {
            sort: MatchSort::Normal,
            returns: vec![MemInfo::MemArray {
                element: I64,
                shape: vec![Ext::Free(n(4))],
                uniqueness: NoUniqueness,
                memory: MemReturn::ReturnsInBlock(SymbolId(1), binding(&branch).lmad.as_free()),
            }],
        },
    };
    let read = statement(
        5,
        MemInfo::MemPrim(I64),
        Exp::BasicOp(BasicOp::Index(SymbolId(4), vec![DimIndex::Fix(n(0))])),
    );
    let mut stms = vec![alloc(1), alloc(2), producer(3, 1), branch, read, copy(6, 2, 3)];
    coalesce(&mut stms, &[SymbolId(6), SymbolId(5)]);
    assert_eq!(binding(&stms[2]).block, SymbolId(2));
    assert_eq!(binding(&stms[2]), binding(&stms[3]));
}

#[test]
fn coalescing_a_histogram_redirects_its_consumed_destination_and_rejects_captures() {
    for capture in [false, true] {
        let mut hist = producer(4, 1);
        let mut stms = vec![];
        if capture {
            stms.push(statement(
                10,
                MemInfo::MemPrim(I64),
                Exp::BasicOp(BasicOp::Index(SymbolId(3), vec![DimIndex::Fix(n(0))])),
            ));
        }
        let op = HistOp {
            shape: vec![n(4)],
            race_factor: n(1),
            destinations: vec![SymbolId(3)],
            neutral: vec![n(0)],
            op_shape: vec![],
            op: Lambda {
                params: [7, 8]
                    .into_iter()
                    .map(|v| Param {
                        name: SymbolId(v),
                        attrs: Default::default(),
                        dec: MemInfo::MemPrim(I64),
                    })
                    .collect(),
                return_types: vec![Type::Prim(I64)],
                body: Body {
                    dec: (),
                    stms,
                    results: vec![result(7)],
                },
            },
        };
        hist.exp = Exp::Op(Box::new(MemOp::Inner(HostOp::SegOp(SegOp::SegHist(
            SegLevel::Thread(SegVirt::NoVirt, None),
            SegSpace {
                flat: SymbolId(5),
                dimensions: vec![(SymbolId(6), n(4))],
            },
            vec![Type::Prim(I64), Type::Prim(I64)],
            KernelBody {
                dec: (),
                stms: vec![],
                results: vec![
                    KernelResult::Returns(ResultManifest::MaySimplify, vec![], var(6)),
                    KernelResult::Returns(ResultManifest::MaySimplify, vec![], n(1)),
                ],
            },
            vec![op],
        )))));
        let mut stms = vec![alloc(1), alloc(2), producer(3, 1), hist, copy(9, 2, 4)];
        coalesce(&mut stms, &[SymbolId(9)]);
        assert_eq!(binding(&stms[2]).block, SymbolId(if capture { 1 } else { 2 }));
        assert_eq!(binding(&stms[3]), binding(&stms[2]));
    }
}

#[test]
fn failure_inhibition_reaches_indirect_producers_and_keeps_other_destinations_eligible() {
    let decision = |src, out, valid| super::Decision {
        src: SymbolId(src),
        out: SymbolId(out),
        target: binding(&producer(0, 9)).clone(),
        bindings: vec![SymbolId(src)],
        valid,
    };
    let mut plan = super::Plan {
        decisions: vec![
            decision(1, 2, true),
            decision(2, 3, true),
            decision(3, 4, false),
            decision(5, 6, true),
        ],
        ..Default::default()
    };
    assert!(plan.inhibit_failures());
    assert!(!plan.inhibit_failures());
    for source in 1..=3 {
        assert!(plan.inhibited.contains(&(SymbolId(source), SymbolId(9))));
        assert!(!plan.inhibited.contains(&(SymbolId(source), SymbolId(10))));
    }
    assert!(!plan.inhibited.contains(&(SymbolId(5), SymbolId(9))));
}

#[test]
fn checked_updates_use_mathematical_endpoints_even_for_reversed_slices() {
    let in_bounds = |start, len, step| {
        super::overlap::endpoint_in_bounds(
            &index(n(start)),
            &index(n(len)),
            &index(n(step)),
            &index(n(8)),
            &Bounds::default(),
        )
    };
    assert!(in_bounds(7, 4, -2));
    assert!(!in_bounds(5, 4, -2));
    assert!(!in_bounds(0, 5, 1i64 << 62));
}
