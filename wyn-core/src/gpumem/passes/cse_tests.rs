use super::cse;
use crate::ast::Span;
use crate::gpumem::{
    ArrayIn, BasicOp, Body, Case, DimIndex, Exp, FunDef, GpuMem, GpuMemProgram, HostOp, IndexExp,
    KernelBody, KernelResult, Lmad, LmadDim, LoopForm, MatchDec, MatchSort, MemInfo, MemOp, NewShape,
    NoUniqueness, PatElem, PrimExp, Provenance, ResultManifest, RetAls, SegLevel, SegOp, SegSpace, SegVirt,
    Space, Statement, StmAux, SubExp, SubExpRes, Type,
};
use crate::op::primitive::{FloatType, FloatValue, IntType, IntValue, PrimType, PrimValue, Safety, UnOp};
use crate::SymbolId;

const TY: PrimType = PrimType::Int(IntType::I32);
const ONE: SubExp = SubExp::Constant(PrimValue::Int(IntValue::I32(1)));

fn neg(id: u32, operand: SubExp) -> Statement<GpuMem> {
    Statement {
        pattern: vec![PatElem {
            name: SymbolId(id),
            dec: MemInfo::MemPrim(TY),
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
        exp: Exp::BasicOp(BasicOp::UnOp(UnOp::Neg(TY), operand)),
    }
}

fn returning(stms: Vec<Statement<GpuMem>>, result: u32) -> Body<GpuMem> {
    Body {
        dec: (),
        stms,
        results: vec![SubExpRes {
            certs: vec![],
            value: SubExp::Var(SymbolId(result)),
        }],
    }
}

fn no_aliases() -> RetAls {
    RetAls {
        param_aliases: vec![],
        other_aliases: vec![],
    }
}

fn program(body: Body<GpuMem>) -> GpuMemProgram {
    GpuMemProgram {
        constants: vec![],
        opaque_types: vec![],
        functions: vec![FunDef {
            entry_point: None,
            attrs: Default::default(),
            name: "test".into(),
            return_types: vec![(MemInfo::MemPrim(TY), no_aliases())],
            params: vec![],
            body,
        }],
    }
}

fn optimize(body: Body<GpuMem>) -> Body<GpuMem> {
    let mut p = program(body);
    cse(&mut p);
    p.functions.remove(0).body
}

#[test]
fn sharing_respects_signed_zero_and_nan_payloads() {
    let literal = |id, bits| {
        let mut stm = neg(id, ONE);
        stm.pattern[0].dec = MemInfo::MemPrim(PrimType::Float(FloatType::F32));
        stm.exp = Exp::BasicOp(BasicOp::SubExp(SubExp::Constant(PrimValue::Float(
            FloatValue::F32(bits),
        ))));
        stm
    };
    let mut p = program(returning(
        vec![
            literal(1, 0),
            literal(2, 0x8000_0000),
            literal(3, 0x7fc0_0001),
            literal(4, 0x7fc0_0002),
        ],
        4,
    ));
    p.functions[0].return_types[0].0 = MemInfo::MemPrim(PrimType::Float(FloatType::F32));
    let before = p.functions[0].body.clone();
    cse(&mut p);
    assert_eq!(p.functions[0].body, before);
}

#[test]
fn substitutes_chained_uses_without_bypassing_added_certificates() {
    let mut guarded = neg(5, ONE);
    guarded.aux.certs.push(SymbolId(10));
    let b = returning(
        vec![
            neg(1, ONE),
            neg(2, ONE),
            neg(3, SubExp::Var(SymbolId(1))),
            neg(4, SubExp::Var(SymbolId(2))),
            guarded,
            neg(6, SubExp::Var(SymbolId(5))),
        ],
        4,
    );
    let b = optimize(b);
    assert_eq!(b.results[0].value, SubExp::Var(SymbolId(3)));
    assert!(matches!(
        b.stms[4].exp,
        Exp::BasicOp(BasicOp::SubExp(SubExp::Var(SymbolId(1))))
    ));
    assert_eq!(b.stms[4].aux.certs, [SymbolId(10)]);
    assert!(matches!(
        b.stms[5].exp,
        Exp::BasicOp(BasicOp::UnOp(_, SubExp::Var(SymbolId(5))))
    ));
}

#[test]
fn loops_inherit_pure_expressions_but_gpu_bodies_start_fresh() {
    let mut repeat = neg(2, ONE);
    repeat.pattern.clear();
    repeat.exp = Exp::Loop {
        params: vec![],
        form: LoopForm::For {
            index: SymbolId(3),
            ty: IntType::I32,
            bound: ONE,
        },
        body: Body {
            dec: (),
            stms: vec![neg(4, ONE)],
            results: vec![],
        },
    };
    let mut kernel = neg(5, ONE);
    kernel.exp = Exp::Op(Box::new(MemOp::Inner(HostOp::GpuBody(
        vec![Type::Prim(TY)],
        returning(vec![neg(6, ONE), neg(7, ONE)], 7),
    ))));
    let b = optimize(returning(vec![neg(1, ONE), repeat, kernel], 5));
    let Exp::Loop { body, .. } = &b.stms[1].exp else {
        panic!()
    };
    assert!(matches!(
        body.stms[0].exp,
        Exp::BasicOp(BasicOp::SubExp(SubExp::Var(SymbolId(1))))
    ));
    let Exp::Op(op) = &b.stms[2].exp else { panic!() };
    let MemOp::Inner(HostOp::GpuBody(_, kernel)) = &**op else {
        panic!()
    };
    assert_eq!(kernel.results[0].value, SubExp::Var(SymbolId(6)));
}

#[test]
fn distinct_allocations_keep_their_identity() {
    let mut b = returning(vec![neg(1, ONE), neg(2, ONE)], 2);
    for stm in &mut b.stms {
        stm.pattern[0].dec = MemInfo::MemMem(Space::Default);
        stm.exp = Exp::Op(Box::new(MemOp::Alloc {
            bytes: SubExp::Constant(PrimValue::Int(IntValue::I64(8))),
            space: Space::Default,
        }));
    }
    let b = optimize(b);
    assert!(matches!(b.stms[1].exp, Exp::Op(_)));
    assert_eq!(b.results[0].value, SubExp::Var(SymbolId(2)));
}

#[test]
fn gpu_launch_separates_scopes_without_invalidating_immutable_host_values() {
    let load = |id| {
        let mut stm = neg(id, ONE);
        stm.exp = Exp::BasicOp(BasicOp::Index(SymbolId(0), vec![DimIndex::Fix(ONE)]));
        stm
    };
    let mut dispatch = neg(3, ONE);
    dispatch.exp = Exp::Op(Box::new(MemOp::Inner(HostOp::GpuBody(
        vec![Type::Prim(TY)],
        returning(vec![load(5), load(6)], 6),
    ))));
    let b = optimize(returning(vec![load(1), load(2), dispatch, load(4)], 4));
    assert!(matches!(
        b.stms[1].exp,
        Exp::BasicOp(BasicOp::SubExp(SubExp::Var(SymbolId(1))))
    ));
    assert_eq!(b.results[0].value, SubExp::Var(SymbolId(1)));
    let Exp::Op(op) = &b.stms[2].exp else { panic!() };
    let MemOp::Inner(HostOp::GpuBody(_, kernel)) = &**op else {
        panic!()
    };
    assert!(matches!(kernel.stms[0].exp, Exp::BasicOp(BasicOp::Index(..))));
    assert_eq!(kernel.results[0].value, SubExp::Var(SymbolId(5)));
}

#[test]
fn shares_calls_across_multiple_results_with_the_new_certificates() {
    let call = |first| {
        let mut stm = neg(first, ONE);
        stm.pattern.push(PatElem {
            name: SymbolId(first + 1),
            dec: MemInfo::MemPrim(TY),
        });
        stm.exp = Exp::Apply {
            function: "pair".into(),
            args: vec![],
            returns: vec![(MemInfo::MemPrim(TY), no_aliases()); 2],
            safety: Safety::Safe,
        };
        stm
    };
    let mut guarded = call(3);
    guarded.aux.certs.push(SymbolId(10));
    let b = optimize(returning(vec![call(1), guarded, call(5)], 6));
    assert_eq!(b.stms.len(), 5);
    for (i, stmt) in b.stms[1..].iter().enumerate() {
        let source = 1 + i as u32 % 2;
        assert_eq!(stmt.pattern[0].name, SymbolId(3 + i as u32));
        assert_eq!(
            stmt.exp,
            Exp::BasicOp(BasicOp::SubExp(SubExp::Var(SymbolId(source))))
        );
        if i < 2 {
            assert_eq!(stmt.aux.certs, [SymbolId(10)]);
        } else {
            assert!(stmt.aux.certs.is_empty());
        }
    }
    assert_eq!(b.results[0].value, SubExp::Var(SymbolId(2)));
}

#[test]
fn references_in_functions_preserve_constant_definitions() {
    let mut p = program(returning(vec![neg(4, ONE)], 2));
    p.constants = vec![neg(1, ONE), neg(2, ONE), neg(3, ONE)];
    cse(&mut p);
    assert!(matches!(p.constants[1].exp, Exp::BasicOp(BasicOp::UnOp(..))));
    assert_eq!(
        p.constants[2].exp,
        Exp::BasicOp(BasicOp::SubExp(SubExp::Var(SymbolId(1))))
    );
    assert!(matches!(
        p.functions[0].body.stms[0].exp,
        Exp::BasicOp(BasicOp::UnOp(..))
    ));
}

#[test]
fn shares_reshape_with_the_first_layout_but_never_materialized_copies() {
    let index = |i| IndexExp(PrimExp::Value(PrimValue::Int(IntValue::I64(i))));
    let view = |id, stride| {
        let mut stm = neg(id, ONE);
        stm.pattern[0].dec = MemInfo::MemArray {
            element: TY,
            shape: vec![ONE],
            uniqueness: NoUniqueness,
            memory: ArrayIn {
                block: SymbolId(9),
                lmad: Lmad {
                    offset: index(0),
                    dims: vec![LmadDim {
                        stride: index(stride),
                        shape: index(1),
                    }],
                },
            },
        };
        stm.exp = Exp::BasicOp(BasicOp::Reshape(
            SymbolId(0),
            NewShape {
                splices: vec![],
                shape: vec![ONE],
            },
        ));
        stm
    };
    let copy = |id| {
        let mut stm = view(id, 1);
        stm.exp = Exp::BasicOp(BasicOp::Replicate(vec![], SubExp::Var(SymbolId(0))));
        stm
    };
    let b = optimize(returning(vec![view(1, 1), view(2, 2), copy(3), copy(4)], 2));
    assert_eq!(b.stms[1].pattern[0].dec, b.stms[0].pattern[0].dec);
    assert_eq!(b.results[0].value, SubExp::Var(SymbolId(1)));
    assert!(matches!(b.stms[3].exp, Exp::BasicOp(BasicOp::Replicate(..))));
}

#[test]
fn consumed_match_result_protects_the_corresponding_branch_result() {
    let acc = |id| {
        let mut stm = neg(id, ONE);
        stm.pattern[0].dec = MemInfo::MemAcc {
            token: SymbolId(0),
            index_space: vec![ONE],
            elements: vec![Type::Prim(TY)],
            uniqueness: NoUniqueness,
        };
        stm.exp = Exp::BasicOp(BasicOp::SubExp(SubExp::Var(SymbolId(1))));
        stm
    };
    let mut branch = acc(5);
    branch.exp = Exp::Match {
        scrutinees: vec![SubExp::Var(SymbolId(2))],
        cases: vec![Case {
            pattern: vec![Some(PrimValue::Int(IntValue::I32(0)))],
            body: returning(vec![acc(3), acc(4)], 4),
        }],
        default: returning(vec![], 1),
        dec: MatchDec {
            returns: vec![MemInfo::MemAcc {
                token: SymbolId(0),
                index_space: vec![ONE],
                elements: vec![Type::Prim(TY)],
                uniqueness: NoUniqueness,
            }],
            sort: MatchSort::Normal,
        },
    };
    let mut update = acc(6);
    update.exp = Exp::BasicOp(BasicOp::UpdateAcc(
        Safety::Safe,
        SymbolId(5),
        vec![ONE],
        vec![ONE],
    ));
    for (stm, expected) in [(neg(6, ONE), 3), (update, 4)] {
        let b = optimize(returning(vec![branch.clone(), stm, neg(7, ONE)], 7));
        let Exp::Match { cases, .. } = &b.stms[0].exp else {
            panic!()
        };
        assert_eq!(cases[0].body.results[0].value, SubExp::Var(SymbolId(expected)));
    }
}

#[test]
fn kernel_results_keep_their_named_bindings_after_sharing() {
    let mut launch = neg(2, ONE);
    launch.exp = Exp::Op(Box::new(MemOp::Inner(HostOp::SegOp(SegOp::SegMap(
        SegLevel::Thread(SegVirt::NoVirt, None),
        SegSpace {
            flat: SymbolId(3),
            dimensions: vec![(SymbolId(4), ONE)],
        },
        vec![Type::Prim(TY)],
        KernelBody {
            dec: (),
            stms: vec![neg(5, ONE), neg(6, ONE)],
            results: vec![KernelResult::Returns(
                ResultManifest::MaySimplify,
                vec![],
                SubExp::Var(SymbolId(6)),
            )],
        },
    )))));
    let b = optimize(returning(vec![neg(1, ONE), launch], 2));
    let Exp::Op(op) = &b.stms[1].exp else { panic!() };
    let MemOp::Inner(HostOp::SegOp(SegOp::SegMap(_, _, _, kernel))) = &**op else {
        panic!()
    };
    assert_eq!(
        kernel.stms[1].exp,
        Exp::BasicOp(BasicOp::SubExp(SubExp::Var(SymbolId(5))))
    );
    assert!(matches!(
        kernel.results[0],
        KernelResult::Returns(_, _, SubExp::Var(SymbolId(6)))
    ));
}
