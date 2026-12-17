use super::entry_point_memory;
use crate::ast::Span;
use crate::gpumem::{
    ArrayIn, BasicOp, Body, Exp, FunDef, GpuMem, GpuMemProgram, IndexExp, LetDecMem, Lmad, LmadDim,
    MemInfo, MemOp, NoUniqueness, Param, PatElem, PrimExp, Provenance, Space, Statement, StmAux, SubExp,
    SubExpRes, Uniqueness,
};
use crate::op::primitive::{IntType, IntValue, PrimType, PrimValue};
use crate::SymbolId;

fn int(n: i64) -> PrimValue {
    PrimValue::Int(IntValue::I64(n))
}

fn result(n: u32) -> SubExpRes {
    SubExpRes {
        certs: vec![],
        value: SubExp::Var(SymbolId(n)),
    }
}

fn bind(name: u32, dec: LetDecMem, exp: Exp<GpuMem>) -> Statement<GpuMem> {
    Statement {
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

fn array(block: u32, value: u32, op: BasicOp, stride: i64) -> Vec<Statement<GpuMem>> {
    let index = |n| IndexExp(PrimExp::Value(int(n)));
    let memory = ArrayIn {
        block: SymbolId(block),
        lmad: Lmad {
            offset: index(0),
            dims: vec![LmadDim {
                stride: index(stride),
                shape: index(4),
            }],
        },
    };
    vec![
        bind(
            block,
            MemInfo::MemMem(Space::Default),
            Exp::Op(Box::new(MemOp::Alloc {
                bytes: SubExp::Constant(int(32 * stride)),
                space: Space::Default,
            })),
        ),
        bind(
            value,
            MemInfo::MemArray {
                element: PrimType::Int(IntType::I64),
                shape: vec![SubExp::Constant(int(4))],
                uniqueness: NoUniqueness,
                memory,
            },
            Exp::BasicOp(op),
        ),
    ]
}

fn program(stride: i64) -> GpuMemProgram {
    let values = BasicOp::ArrayVal((0..4).map(int).collect(), PrimType::Int(IntType::I64));
    let copy = BasicOp::Manifest(SymbolId(2), vec![0]);
    GpuMemProgram {
        opaque_types: vec![],
        constants: array(1, 2, values, stride),
        functions: vec![FunDef {
            name: "copy".into(),
            entry_point: None,
            attrs: Default::default(),
            params: vec![],
            return_types: vec![],
            body: Body {
                dec: (),
                stms: array(3, 4, copy, 1),
                results: vec![result(3), result(4)],
            },
        }],
    }
}

#[test]
fn forwards_the_block_and_array_together_when_the_layout_matches() {
    let mut p = program(1);
    entry_point_memory(&mut p);
    let body = &p.functions[0].body;
    assert_eq!(body.results[0].value, SubExp::Var(SymbolId(1)));
    assert_eq!(body.results[1].value, SubExp::Var(SymbolId(2)));
    assert_eq!(body.stms.len(), 2);
}

#[test]
fn preserves_copy_for_an_equal_shape_with_a_different_stride() {
    let mut p = program(2);
    entry_point_memory(&mut p);
    let results = &p.functions[0].body.results;
    assert_eq!(results[0].value, SubExp::Var(SymbolId(3)));
    assert_eq!(results[1].value, SubExp::Var(SymbolId(4)));
}

#[test]
fn substitutes_returned_copies_simultaneously_without_rewriting_the_body() {
    let mut p = program(1);
    let body = &mut p.functions[0].body;
    body.stms.extend(array(5, 6, BasicOp::Manifest(SymbolId(4), vec![0]), 1));
    body.results.extend([result(5), result(6)]);
    let stms = body.stms.clone();
    entry_point_memory(&mut p);
    let body = &p.functions[0].body;
    assert_eq!(body.stms, stms);
    assert_eq!(body.results, [1, 2, 3, 4].map(result));
}

#[test]
fn first_returned_manifest_supplies_the_shared_block_name() {
    let mut p = program(1);
    // Bind the same source array and its block under a second pair of names.
    let mut alias = array(5, 6, BasicOp::SubExp(SubExp::Var(SymbolId(2))), 1);
    alias[0].exp = Exp::BasicOp(BasicOp::SubExp(SubExp::Var(SymbolId(1))));
    p.constants.extend(alias);
    let body = &mut p.functions[0].body;
    body.stms.push(bind(
        7,
        body.stms[1].pattern[0].dec.clone(),
        Exp::BasicOp(BasicOp::Manifest(SymbolId(6), vec![0])),
    ));
    body.results = vec![result(3), result(7), result(4)];
    entry_point_memory(&mut p);
    assert_eq!(p.functions[0].body.results, [5, 6, 2].map(result));
}

#[test]
fn leaves_a_copy_of_a_function_parameter_in_its_own_storage() {
    let mut p = program(1);
    let MemInfo::MemArray {
        element,
        shape,
        memory,
        ..
    } = p.constants[1].pattern[0].dec.clone()
    else {
        panic!("expected an array binding");
    };
    p.constants.clear();
    p.functions[0].params = vec![
        Param {
            attrs: Default::default(),
            name: memory.block,
            dec: MemInfo::MemMem(Space::Default),
        },
        Param {
            attrs: Default::default(),
            name: SymbolId(2),
            dec: MemInfo::MemArray {
                element,
                shape,
                uniqueness: Uniqueness::Nonunique,
                memory,
            },
        },
    ];
    entry_point_memory(&mut p);
    assert_eq!(p.functions[0].body.results, [result(3), result(4)]);
}

#[test]
fn requires_matching_offsets_even_for_unit_stride() {
    let mut p = program(1);
    let MemInfo::MemArray { memory, .. } = &mut p.constants[1].pattern[0].dec else {
        panic!("expected an array binding");
    };
    memory.lmad.offset = IndexExp(PrimExp::Value(int(1)));
    let Exp::Op(op) = &mut p.constants[0].exp else {
        panic!("expected an allocation");
    };
    let MemOp::Alloc { bytes, .. } = op.as_mut() else {
        panic!("expected an allocation");
    };
    *bytes = SubExp::Constant(int(40));
    entry_point_memory(&mut p);
    assert_eq!(p.functions[0].body.results, [result(3), result(4)]);
}

#[test]
fn pipeline_removes_only_the_redundant_result_copy_and_allocation() {
    let direct = crate::gpumem::optimize(program(1)).unwrap();
    assert_eq!(direct.constants.len(), 2);
    assert!(direct.functions[0].body.stms.is_empty());
    let results = &direct.functions[0].body.results;
    assert_eq!(results[0].value, SubExp::Var(SymbolId(1)));
    assert_eq!(results[1].value, SubExp::Var(SymbolId(2)));

    let strided = crate::gpumem::optimize(program(2)).unwrap();
    assert_eq!(strided.constants.len(), 2);
    assert_eq!(strided.functions[0].body.stms.len(), 2);
}
