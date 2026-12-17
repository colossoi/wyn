use super::{lower, lower_allocations};
use crate::ast::Span;
use crate::gpumem::{
    ArrayIn, BasicOp, Body, Case, Commutativity, Exp, FunDef, GpuMem, GpuMemProgram, HostOp, IndexExp,
    KernelBody, KernelResult, Lambda, LetDecMem, Lmad, LmadDim, LoopForm, MatchDec, MatchSort, MemInfo,
    MemOp, NoUniqueness, Param, PatElem, PrimExp, Provenance, ResultManifest, SegBinOp, SegLevel, SegOp,
    SegSpace, SegVirt, Space, Statement, StmAux, Stms, SubExp, SubExpRes, Type,
};
use crate::op::primitive::{IntType, IntValue, PrimType, PrimValue};
use crate::SymbolId;

const I64: PrimType = PrimType::Int(IntType::I64);

fn int(x: i64) -> SubExp {
    SubExp::Constant(PrimValue::Int(IntValue::I64(x)))
}

fn statement(name: u32, dec: LetDecMem, exp: Exp<GpuMem>) -> Statement<GpuMem> {
    Statement {
        pattern: vec![PatElem {
            name: SymbolId(name),
            dec,
        }],
        aux: StmAux {
            dec: (),
            attrs: Default::default(),
            certs: vec![],
            provenance: Provenance {
                callers: vec![],
                location: Span::generated(),
            },
        },
        exp,
    }
}

fn alloc(name: u32) -> Statement<GpuMem> {
    statement(
        name,
        MemInfo::MemMem(Space::Default),
        Exp::Op(Box::new(MemOp::Alloc {
            bytes: int(8),
            space: Space::Default,
        })),
    )
}

fn scalar(name: u32) -> Statement<GpuMem> {
    statement(name, MemInfo::MemPrim(I64), Exp::BasicOp(BasicOp::SubExp(int(1))))
}

fn write(name: u32, block: u32) -> Statement<GpuMem> {
    let index = |x| IndexExp(PrimExp::Value(PrimValue::Int(IntValue::I64(x))));
    statement(
        name,
        MemInfo::MemArray {
            element: I64,
            shape: vec![int(1)],
            uniqueness: NoUniqueness,
            memory: ArrayIn {
                block: SymbolId(block),
                lmad: Lmad {
                    offset: index(0),
                    dims: vec![LmadDim {
                        stride: index(1),
                        shape: index(1),
                    }],
                },
            },
        },
        Exp::BasicOp(BasicOp::Replicate(vec![int(1)], int(42))),
    )
}

fn names(stms: &[Statement<GpuMem>]) -> Vec<u32> {
    stms.iter().map(|stm| stm.pattern[0].name.0).collect()
}

fn run(stms: Stms<GpuMem>) -> Stms<GpuMem> {
    let mut program = GpuMemProgram {
        opaque_types: vec![],
        constants: vec![alloc(100), scalar(101)],
        functions: vec![FunDef {
            entry_point: None,
            name: "run".into(),
            attrs: Default::default(),
            params: vec![],
            return_types: vec![],
            body: Body {
                dec: (),
                stms,
                results: vec![],
            },
        }],
    };
    lower_allocations(&mut program);
    assert_eq!(names(&program.constants), [100, 101]);
    program.functions.remove(0).body.stms
}

#[test]
fn allocations_follow_destination_order_and_keep_unreferenced_blocks() {
    let mut stms = vec![
        alloc(1),
        alloc(2),
        alloc(3),
        scalar(4),
        write(5, 3),
        scalar(6),
        write(7, 1),
    ];
    lower(&mut stms);
    assert_eq!(names(&stms), [4, 3, 5, 6, 1, 7, 2]);
}

#[test]
fn outer_and_inner_allocations_remain_in_their_own_loop_scopes() {
    let repeat = statement(
        3,
        MemInfo::MemPrim(I64),
        Exp::Loop {
            form: LoopForm::For {
                index: SymbolId(4),
                ty: IntType::I64,
                bound: int(5),
            },
            params: vec![(
                Param {
                    name: SymbolId(5),
                    attrs: Default::default(),
                    dec: MemInfo::MemPrim(I64),
                },
                int(0),
            )],
            body: Body {
                dec: (),
                stms: vec![alloc(6), write(7, 1), write(8, 6)],
                results: vec![SubExpRes {
                    certs: vec![],
                    value: SubExp::Var(SymbolId(5)),
                }],
            },
        },
    );
    let outer = run(vec![alloc(1), scalar(2), repeat]);
    assert_eq!(names(&outer), [2, 1, 3]);
    let Exp::Loop { body, .. } = &outer[2].exp else {
        panic!("expected loop")
    };
    assert_eq!(names(&body.stms), [7, 6, 8]);
}

fn body(stms: Stms<GpuMem>) -> Body<GpuMem> {
    Body {
        dec: (),
        stms,
        results: vec![SubExpRes {
            certs: vec![],
            value: int(0),
        }],
    }
}

#[test]
fn blocks_captured_by_branches_and_tail_blocks_follow_symbol_order() {
    let branch = statement(
        6,
        MemInfo::MemPrim(I64),
        Exp::Match {
            scrutinees: vec![int(0)],
            cases: vec![Case {
                pattern: vec![Some(PrimValue::Int(IntValue::I64(0)))],
                body: body(vec![alloc(7), write(8, 4), write(9, 7)]),
            }],
            default: body(vec![alloc(10), write(11, 2), write(12, 10)]),
            dec: MatchDec {
                returns: vec![MemInfo::MemPrim(I64)],
                sort: MatchSort::Normal,
            },
        },
    );
    let outer = run(vec![alloc(4), alloc(3), alloc(2), alloc(1), scalar(5), branch]);
    assert_eq!(names(&outer), [5, 2, 4, 6, 1, 3]);
    let Exp::Match { cases, default, .. } = &outer[3].exp else {
        panic!("expected match")
    };
    assert_eq!(names(&cases[0].body.stms), [8, 7, 9]);
    assert_eq!(names(&default.stms), [11, 10, 12]);
}

#[test]
fn kernel_statements_move_while_combiners_and_sequential_gpu_bodies_keep_their_order() {
    let combine = SegBinOp {
        commutativity: Commutativity::Commutative,
        lambda: Lambda {
            params: [11, 12]
                .map(|id| Param {
                    attrs: Default::default(),
                    name: SymbolId(id),
                    dec: MemInfo::MemPrim(I64),
                })
                .into(),
            return_types: vec![Type::Prim(I64)],
            body: body(vec![alloc(7), scalar(8), write(9, 7)]),
        },
        neutral: vec![int(0)],
        shape: vec![],
    };
    let kernel = SegOp::SegRed(
        SegLevel::Thread(SegVirt::Virtualized, None),
        SegSpace {
            flat: SymbolId(1),
            dimensions: vec![(SymbolId(2), int(16))],
        },
        vec![Type::Prim(I64)],
        KernelBody {
            dec: (),
            stms: vec![alloc(4), scalar(5), write(6, 4)],
            results: vec![KernelResult::Returns(ResultManifest::MaySimplify, vec![], int(0))],
        },
        vec![combine],
    );
    let gpu_body = HostOp::GpuBody(
        vec![Type::Prim(I64)],
        body(vec![alloc(13), scalar(14), write(15, 13)]),
    );
    let host = |id, op| statement(id, MemInfo::MemPrim(I64), Exp::Op(Box::new(MemOp::Inner(op))));
    let outer = run(vec![host(3, HostOp::SegOp(kernel)), host(10, gpu_body)]);
    let (Exp::Op(red), Exp::Op(seq)) = (&outer[0].exp, &outer[1].exp) else {
        panic!("expected host operations")
    };
    let MemOp::Inner(HostOp::SegOp(SegOp::SegRed(_, _, _, kernel, ops))) = &**red else {
        panic!("expected reduction")
    };
    let MemOp::Inner(HostOp::GpuBody(_, body)) = &**seq else {
        panic!("expected sequential body")
    };
    assert_eq!(names(&kernel.stms), [5, 4, 6]);
    assert_eq!(names(&ops[0].lambda.body.stms), [7, 8, 9]);
    assert_eq!(names(&body.stms), [13, 14, 15]);
}
