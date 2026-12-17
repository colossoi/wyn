use super::{consumed_in, Analysis};
use crate::ast::Span;
use crate::gpumem::{
    ArrayIn, BasicOp, Body, Case, DimIndex, Exp, GpuMem, GpuMemProgram, IndexExp, Lmad, LmadDim, LoopForm,
    MatchDec, MatchSort, MemBound, MemInfo, NoUniqueness, Param, PatElem, PrimExp, Provenance, Statement,
    StmAux, SubExp, SubExpRes, Uniqueness,
};
use crate::op::primitive::{IntType, IntValue, PrimType, PrimValue, Safety};
use crate::SymbolId as Id;
use std::collections::HashSet;

const TY: PrimType = PrimType::Int(IntType::I64);
const ONE: SubExp = SubExp::Constant(PrimValue::Int(IntValue::I64(1)));

fn array<U>(block: u32, uniqueness: U) -> MemBound<U> {
    let n = |v| IndexExp(PrimExp::Value(PrimValue::Int(IntValue::I64(v))));
    MemInfo::MemArray {
        element: TY,
        shape: vec![ONE],
        uniqueness,
        memory: ArrayIn {
            block: Id(block),
            lmad: Lmad {
                offset: n(0),
                dims: vec![LmadDim {
                    shape: n(1),
                    stride: n(1),
                }],
            },
        },
    }
}

fn value(n: u32) -> SubExp {
    SubExp::Var(Id(n))
}

fn bind(id: u32, block: u32, exp: Exp<GpuMem>) -> Statement<GpuMem> {
    Statement {
        pattern: vec![PatElem {
            name: Id(id),
            dec: array(block, NoUniqueness),
        }],
        aux: StmAux {
            dec: (),
            certs: vec![],
            attrs: Default::default(),
            provenance: Provenance {
                location: Span::generated(),
                callers: vec![],
            },
        },
        exp,
    }
}

fn analyze(constants: Vec<Statement<GpuMem>>) -> Analysis {
    Analysis::new(&GpuMemProgram {
        opaque_types: vec![],
        constants,
        functions: vec![],
    })
}

fn result(id: u32) -> SubExpRes {
    SubExpRes {
        certs: vec![],
        value: value(id),
    }
}

#[test]
fn update_consumes_through_a_view_but_its_new_value_has_distinct_ownership() {
    let stms = vec![
        bind(2, 11, Exp::BasicOp(BasicOp::SubExp(value(1)))),
        bind(
            3,
            11,
            Exp::BasicOp(BasicOp::Update(
                Safety::Unsafe,
                Id(2),
                vec![DimIndex::Fix(SubExp::Constant(PrimValue::Int(IntValue::I64(0))))],
                ONE,
            )),
        ),
        bind(4, 12, Exp::BasicOp(BasicOp::Replicate(vec![], value(3)))),
    ];
    assert_eq!(consumed_in(&stms), HashSet::from([Id(1)]));
    let a = analyze(stms);
    assert!(a.consumed(Id(3)).contains(&Id(1)));
    assert_eq!(a.aliases(Id(3)), &HashSet::from([Id(3)]));
    assert!(!a.last_use(Id(3), Id(1)));
    assert!(a.last_use(Id(4), Id(1)));
    assert!(a.last_use(Id(4), Id(11)));
}

#[test]
fn repeated_results_preserve_mutual_aliases_when_the_local_name_goes_out_of_scope() {
    let body = |id| Body {
        dec: (),
        stms: vec![bind(id, 11, Exp::BasicOp(BasicOp::Scratch(TY, vec![ONE])))],
        results: vec![result(id), result(id)],
    };
    let mut stmt = bind(
        3,
        11,
        Exp::Match {
            scrutinees: vec![value(10)],
            cases: vec![Case {
                pattern: vec![Some(PrimValue::Bool(true))],
                body: body(1),
            }],
            default: body(2),
            dec: MatchDec {
                returns: vec![],
                sort: MatchSort::Normal,
            },
        },
    );
    stmt.pattern.push(PatElem {
        name: Id(4),
        dec: array(11, NoUniqueness),
    });
    let a = analyze(vec![stmt]);
    assert_eq!(a.aliases(Id(3)), &HashSet::from([Id(3), Id(4)]));
    assert_eq!(a.aliases(Id(4)), a.aliases(Id(3)));
}

#[test]
fn swapped_loop_results_include_both_seeds_and_keep_captures_live() {
    let param = |id, block| Param {
        attrs: Default::default(),
        name: Id(id),
        dec: array(block, Uniqueness::Nonunique),
    };
    let mut stmt = bind(
        5,
        11,
        Exp::Loop {
            params: vec![(param(3, 11), value(1)), (param(4, 11), value(2))],
            form: LoopForm::For {
                index: Id(9),
                ty: IntType::I64,
                bound: value(10),
            },
            body: Body {
                dec: (),
                stms: vec![bind(7, 12, Exp::BasicOp(BasicOp::Replicate(vec![], value(8))))],
                results: vec![result(4), result(3)],
            },
        },
    );
    stmt.pattern.push(PatElem {
        name: Id(6),
        dec: array(11, NoUniqueness),
    });
    let a = analyze(vec![stmt]);
    for id in [5, 6] {
        assert!(a.aliases(Id(id)).is_superset(&HashSet::from([Id(1), Id(2)])));
    }
    assert!(a.last_use(Id(3), Id(1)));
    assert!(!a.last_use(Id(7), Id(8)));
    assert!(a.last_use(Id(5), Id(8)));
}
