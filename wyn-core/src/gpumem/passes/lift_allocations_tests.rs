use super::lift_allocations;
use crate::ast::Span;
use crate::gpumem::{
    ArrayIn, BasicOp, Body, Diet, DimIndex, Exp, FunDef, GpuMem, GpuMemProgram, HostOp, IndexExp,
    KernelBody, LetDecMem, Lmad, LmadDim, LoopForm, MemInfo, MemOp, NoUniqueness, PatElem, PrimExp,
    Provenance, RetAls, SegLevel, SegOp, SegSpace, SegVirt, Space, Statement, StmAux, Stms, SubExp,
};
use crate::op::primitive::{IntType, IntValue, PrimType, PrimValue, Safety};
use crate::SymbolId;

const I64: PrimType = PrimType::Int(IntType::I64);

fn int(value: i64) -> SubExp {
    SubExp::Constant(PrimValue::Int(IntValue::I64(value)))
}

fn aux() -> StmAux<()> {
    StmAux {
        dec: (),
        attrs: Default::default(),
        certs: vec![],
        provenance: Provenance {
            callers: vec![],
            location: Span::generated(),
        },
    }
}

fn stm(id: u32, dec: LetDecMem, exp: Exp<GpuMem>) -> Statement<GpuMem> {
    Statement {
        pattern: vec![PatElem {
            name: SymbolId(id),
            dec,
        }],
        aux: aux(),
        exp,
    }
}

fn number(id: u32) -> Statement<GpuMem> {
    stm(id, MemInfo::MemPrim(I64), Exp::BasicOp(BasicOp::SubExp(int(64))))
}

fn alloc(id: u32, bytes: SubExp) -> Statement<GpuMem> {
    stm(
        id,
        MemInfo::MemMem(Space::Default),
        Exp::Op(Box::new(MemOp::Alloc {
            bytes,
            space: Space::Default,
        })),
    )
}

fn ids(stms: &[Statement<GpuMem>]) -> Vec<u32> {
    stms.iter().map(|s| s.pattern[0].name.0).collect()
}

fn run(stms: Stms<GpuMem>) -> Stms<GpuMem> {
    let mut program = GpuMemProgram {
        opaque_types: vec![],
        constants: vec![number(100), alloc(101, int(8))],
        functions: vec![FunDef {
            entry_point: None,
            attrs: Default::default(),
            name: "run".into(),
            return_types: vec![],
            params: vec![],
            body: Body {
                dec: (),
                stms,
                results: vec![],
            },
        }],
    };
    lift_allocations(&mut program);
    assert_eq!(ids(&program.constants), [100, 101]);
    program.functions.remove(0).body.stms
}

#[test]
fn assertions_sizes_and_certificates_lift_with_their_dependencies_in_order() {
    let proof = stm(
        2,
        MemInfo::MemPrim(PrimType::Unit),
        Exp::BasicOp(BasicOp::SubExp(SubExp::Constant(PrimValue::Unit))),
    );
    let cert = stm(
        3,
        MemInfo::MemPrim(PrimType::Unit),
        Exp::BasicOp(BasicOp::Assert(SubExp::Constant(PrimValue::Bool(true)), vec![])),
    );
    let mut bytes = number(4);
    bytes.aux.certs.push(SymbolId(2));
    let stms = run(vec![
        number(1),
        proof,
        cert,
        bytes,
        number(5),
        alloc(6, SubExp::Var(SymbolId(4))),
        alloc(7, int(16)),
    ]);
    assert_eq!(ids(&stms), [2, 3, 4, 6, 7, 1, 5]);
}

fn read(id: u32, src: u32) -> Statement<GpuMem> {
    stm(
        id,
        MemInfo::MemPrim(I64),
        Exp::BasicOp(BasicOp::Index(SymbolId(src), vec![DimIndex::Fix(int(0))])),
    )
}

fn consuming_size(id: u32, src: u32) -> Statement<GpuMem> {
    stm(
        id,
        MemInfo::MemPrim(I64),
        Exp::Apply {
            function: "consume".into(),
            args: vec![(SubExp::Var(SymbolId(src)), Diet::Consume)],
            returns: vec![(
                MemInfo::MemPrim(I64),
                RetAls {
                    param_aliases: vec![],
                    other_aliases: vec![0],
                },
            )],
            safety: Safety::Safe,
        },
    )
}

#[test]
fn consuming_size_calculation_preserves_earlier_reads() {
    let stms = run(vec![
        read(1, 9),
        read(2, 0),
        consuming_size(3, 0),
        alloc(4, SubExp::Var(SymbolId(3))),
    ]);
    assert_eq!(ids(&stms), [2, 3, 4, 1]);
}

#[test]
fn nonconsuming_size_read_can_cross_an_earlier_read() {
    let stms = run(vec![read(1, 0), read(2, 0), alloc(3, SubExp::Var(SymbolId(2)))]);
    assert_eq!(ids(&stms), [2, 3, 1]);
}

#[test]
fn resultless_consumer_preserves_earlier_reads_when_lifted() {
    let consume = Statement {
        pattern: vec![],
        aux: aux(),
        exp: Exp::Apply {
            function: "observe_and_consume".into(),
            args: vec![
                (SubExp::Var(SymbolId(8)), Diet::Observe),
                (SubExp::Var(SymbolId(9)), Diet::Consume),
            ],
            returns: vec![],
            safety: Safety::Safe,
        },
    };
    let stms = run(vec![
        number(1),
        read(2, 9),
        consume,
        consuming_size(3, 8),
        alloc(4, SubExp::Var(SymbolId(3))),
    ]);
    assert_eq!(ids(&stms[..1]), [2]);
    assert!(stms[1].pattern.is_empty());
    assert_eq!(ids(&stms[2..]), [3, 4, 1]);
}

fn view(id: u32, src: u32) -> Statement<GpuMem> {
    let n = |v| IndexExp(PrimExp::Value(PrimValue::Int(IntValue::I64(v))));
    stm(
        id,
        MemInfo::MemArray {
            element: I64,
            shape: vec![int(8)],
            uniqueness: NoUniqueness,
            memory: ArrayIn {
                block: SymbolId(30),
                lmad: Lmad {
                    offset: n(0),
                    dims: vec![LmadDim {
                        shape: n(8),
                        stride: n(1),
                    }],
                },
            },
        },
        Exp::BasicOp(BasicOp::SubExp(SubExp::Var(SymbolId(src)))),
    )
}

#[test]
fn reads_through_another_view_follow_transitive_and_reverse_aliases() {
    for (observed, consumed) in [(0, 2), (2, 0), (2, 3)] {
        let stms = run(vec![
            view(1, 0),
            view(2, 1),
            view(3, 0),
            read(4, 9),
            read(5, observed),
            consuming_size(6, consumed),
            alloc(7, SubExp::Var(SymbolId(6))),
        ]);
        assert_eq!(ids(&stms), [1, 2, 3, 5, 6, 7, 4]);
    }
}

#[test]
fn nested_allocations_stay_in_their_loop() {
    let loop_stmt = Statement {
        pattern: vec![],
        aux: aux(),
        exp: Exp::Loop {
            params: vec![],
            form: LoopForm::For {
                index: SymbolId(1),
                ty: IntType::I64,
                bound: int(8),
            },
            body: Body {
                dec: (),
                stms: vec![number(2), alloc(3, int(8))],
                results: vec![],
            },
        },
    };
    let stms = run(vec![loop_stmt]);
    let [stmt] = stms.as_slice() else {
        panic!("allocation escaped loop")
    };
    let Exp::Loop { body, .. } = &stmt.exp else {
        panic!("missing loop")
    };
    assert_eq!(ids(&body.stms), [3, 2]);
}

#[test]
fn segmented_body_inherits_outer_aliases() {
    let kernel = SegOp::SegMap(
        SegLevel::Thread(SegVirt::NoVirt, None),
        SegSpace {
            flat: SymbolId(10),
            dimensions: vec![(SymbolId(11), int(1))],
        },
        vec![],
        KernelBody {
            dec: (),
            stms: vec![
                read(2, 9),
                read(3, 1),
                consuming_size(4, 0),
                alloc(5, SubExp::Var(SymbolId(4))),
            ],
            results: vec![],
        },
    );
    let stmt = Statement {
        pattern: vec![],
        aux: aux(),
        exp: Exp::Op(Box::new(MemOp::Inner(HostOp::SegOp(kernel)))),
    };
    let stms = run(vec![view(1, 0), stmt]);
    let Exp::Op(op) = &stms[1].exp else {
        panic!("kernel moved")
    };
    let MemOp::Inner(HostOp::SegOp(SegOp::SegMap(_, _, _, body))) = &**op else {
        panic!("missing kernel")
    };
    assert_eq!(ids(&body.stms), [3, 4, 5, 2]);
}
