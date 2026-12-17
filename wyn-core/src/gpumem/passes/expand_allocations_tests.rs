use super::{expand_allocations, segmented, ExpansionError, ADD, I64, MUL};
use crate::ast::Span;
use crate::gpumem::{
    ArrayIn, BasicOp, BlockSize, Body, Case, DimIndex, Exp, Ext, FunDef, GpuMem, GpuMemProgram, HostOp,
    IndexExp, KernelBody, KernelGrid, Lambda, Lmad, LmadDim, LoopForm, MatchDec, MatchSort, MemInfo, MemOp,
    MemReturn, NoUniqueness, NumBlocks, Param, PatElem, PrimExp, Provenance, RetAls, SegLevel, SegOp,
    SegSpace, SegVirt, Space, Statement, StmAux, Stms, SubExp, SubExpRes, Type, Uniqueness, VName,
    WithAccInput,
};
use crate::op::primitive::{BinOp, IntType, IntValue, PrimValue, Safety};
use crate::SymbolId;

fn value(n: i64) -> PrimValue {
    PrimValue::Int(IntValue::I64(n))
}

fn n(i: i64) -> SubExp {
    SubExp::Constant(value(i))
}

fn aux() -> StmAux<()> {
    StmAux {
        dec: (),
        certs: vec![],
        attrs: Default::default(),
        provenance: Provenance {
            callers: vec![],
            location: Span::generated(),
        },
    }
}

fn scratch(space: Space, bytes: SubExp) -> Stms<GpuMem> {
    let dim = |i| IndexExp(PrimExp::Value(value(i)));
    let block = SymbolId(1);
    let alloc = Statement {
        pattern: vec![PatElem {
            name: block,
            dec: MemInfo::MemMem(space.clone()),
        }],
        aux: aux(),
        exp: Exp::Op(Box::new(MemOp::Alloc { bytes, space })),
    };
    let ty = MemInfo::MemArray {
        element: I64,
        shape: vec![n(3)],
        uniqueness: NoUniqueness,
        memory: ArrayIn {
            block,
            lmad: Lmad {
                offset: dim(1),
                dims: vec![LmadDim {
                    shape: dim(3),
                    stride: dim(2),
                }],
            },
        },
    };
    let array = Statement {
        pattern: vec![PatElem {
            name: SymbolId(2),
            dec: ty,
        }],
        aux: aux(),
        exp: Exp::BasicOp(BasicOp::Scratch(I64, vec![n(3)])),
    };
    vec![alloc, array]
}

fn grid() -> KernelGrid {
    KernelGrid {
        num_blocks: NumBlocks(n(2)),
        block_size: BlockSize(n(8)),
    }
}

fn kernel(level: SegLevel, flat: u32, stms: Stms<GpuMem>) -> Statement<GpuMem> {
    let seg = SegOp::SegMap(
        level,
        SegSpace {
            flat: SymbolId(flat),
            dimensions: vec![(SymbolId(flat + 1), n(64))],
        },
        vec![],
        KernelBody {
            dec: (),
            stms,
            results: vec![],
        },
    );
    Statement {
        pattern: vec![],
        aux: aux(),
        exp: Exp::Op(Box::new(MemOp::Inner(HostOp::SegOp(seg)))),
    }
}

fn expand(stmt: Statement<GpuMem>) -> Stms<GpuMem> {
    let mut program = GpuMemProgram {
        opaque_types: vec![],
        functions: vec![],
        constants: vec![stmt],
    };
    expand_allocations(&mut program).unwrap();
    program.constants
}

fn body(stmt: &mut Statement<GpuMem>) -> &mut Stms<GpuMem> {
    let Some(SegOp::SegMap(_, _, _, body)) = segmented(&mut stmt.exp) else {
        panic!()
    };
    &mut body.stms
}

fn bytes(stmt: &Statement<GpuMem>) -> SubExp {
    let Exp::Op(op) = &stmt.exp else { panic!() };
    let MemOp::Alloc { bytes, .. } = **op else {
        panic!()
    };
    bytes
}

fn layout(stmt: &Statement<GpuMem>) -> &Lmad {
    let MemInfo::MemArray { memory, .. } = &stmt.pattern[0].dec else {
        panic!()
    };
    &memory.lmad
}

fn eval(x: &PrimExp<VName>) -> i64 {
    match x {
        PrimExp::Value(PrimValue::Int(IntValue::I64(i))) => *i,
        PrimExp::Leaf(SymbolId(3), _) => 1,
        PrimExp::Leaf(SymbolId(5), _) => 7,
        PrimExp::BinOp(BinOp::Mul(..), a, b) => eval(a) * eval(b),
        PrimExp::BinOp(BinOp::Add(..), a, b) => eval(a) + eval(b),
        _ => panic!("unexpected layout term {x:?}"),
    }
}

#[test]
fn uses_physical_grid_and_interleaves_noncontiguous_views() {
    let mut stms = expand(kernel(
        SegLevel::Thread(SegVirt::Virtualized, Some(grid())),
        3,
        scratch(Space::Default, n(48)),
    ));
    assert_eq!(stms.len(), 2);
    assert_eq!(bytes(&stms[0]), n(48 * 16));
    let lmad = layout(&body(&mut stms[1])[0]);
    assert_eq!(eval(&lmad.offset.0), 1 + 16);
    assert_eq!(eval(&lmad.dims[0].stride.0), 2 * 16);
    assert_eq!(eval(&lmad.dims[0].shape.0), 3);
}

#[test]
fn nested_device_and_shared_allocations_have_different_users() {
    for shared in [false, true] {
        let space = if shared { Space::Named("shared".into()) } else { Space::Named("device".into()) };
        let inner = kernel(SegLevel::ThreadInBlock(SegVirt::NoVirt), 5, scratch(space, n(48)));
        let mut stms = expand(kernel(
            SegLevel::Block(SegVirt::Virtualized, Some(grid())),
            3,
            vec![inner],
        ));
        let (group, count, id) = if shared {
            assert_eq!(stms.len(), 1);
            (body(&mut stms[0]), 8, 7)
        } else {
            (&mut stms, 16, 15)
        };
        assert_eq!(bytes(&group[0]), n(48 * count));
        let inner = if shared { &mut group[1] } else { &mut body(&mut group[1])[0] };
        let lmad = layout(&body(inner)[0]);
        assert_eq!(eval(&lmad.offset.0), id + count);
        assert_eq!(eval(&lmad.dims[0].stride.0), 2 * count);
    }
}

#[test]
fn keeps_private_allocations_in_scope() {
    let mut result = expand(kernel(
        SegLevel::Thread(SegVirt::Virtualized, Some(grid())),
        3,
        scratch(Space::Scalar(vec![n(6)], I64), n(48)),
    ));
    assert_eq!(result.len(), 1);
    assert_eq!(body(&mut result[0]).len(), 2);
}

#[test]
fn uses_the_same_dynamic_grid_for_launch_and_allocation() {
    let mut result = expand(kernel(
        SegLevel::Thread(SegVirt::Virtualized, None),
        3,
        scratch(Space::Default, n(48)),
    ));
    let [blocks, size, threads, total, alloc, launch] = &mut result[..] else {
        panic!()
    };
    let Some(SegOp::SegMap(SegLevel::Thread(_, Some(grid)), _, _, _)) = segmented(&mut launch.exp) else {
        panic!()
    };
    assert_eq!(grid.num_blocks.0, SubExp::Var(blocks.pattern[0].name));
    assert_eq!(grid.block_size.0, SubExp::Var(size.pattern[0].name));
    assert!(
        matches!(threads.exp, Exp::BasicOp(BasicOp::BinOp(MUL,b,s)) if b==grid.num_blocks.0 && s==grid.block_size.0)
    );
    assert!(
        matches!(total.exp, Exp::BasicOp(BasicOp::BinOp(MUL,amount, SubExp::Var(v))) if amount==n(48) && v==threads.pattern[0].name)
    );
    assert_eq!(bytes(alloc), SubExp::Var(total.pattern[0].name));
}

#[test]
fn accumulator_combiners_partition_by_flattened_index() {
    let combiner = Lambda {
        params: [3, 5]
            .map(|i| Param {
                name: SymbolId(i),
                dec: MemInfo::MemPrim(I64),
                attrs: Default::default(),
            })
            .to_vec(),
        return_types: vec![],
        body: Body {
            dec: (),
            stms: scratch(Space::Default, n(48)),
            results: vec![],
        },
    };
    let input = WithAccInput {
        index_space: vec![n(3), n(11)],
        arrays: vec![],
        combine: Some((combiner, vec![])),
    };
    let consumer = Lambda {
        params: vec![],
        return_types: vec![],
        body: Body {
            dec: (),
            stms: vec![],
            results: vec![],
        },
    };
    let result = expand(Statement {
        pattern: vec![],
        aux: aux(),
        exp: Exp::WithAcc(vec![input], consumer),
    });
    assert_eq!(bytes(&result[0]), n(48 * 33));
    let Exp::WithAcc(inputs, _) = &result[1].exp else {
        panic!()
    };
    let (lambda, _) = inputs[0].combine.as_ref().unwrap();
    let lmad = layout(&lambda.body.stms[0]);
    assert_eq!(eval(&lmad.offset.0), 11 + 7 + 33);
    assert_eq!(eval(&lmad.dims[0].stride.0), 2 * 33);
}

fn var(i: u32) -> SubExp {
    SubExp::Var(SymbolId(i))
}
fn result(i: u32) -> SubExpRes {
    SubExpRes {
        certs: vec![],
        value: var(i),
    }
}

fn run(stms: Stms<GpuMem>) -> Result<Stms<GpuMem>, ExpansionError> {
    let mut p = GpuMemProgram {
        opaque_types: vec![],
        functions: vec![],
        constants: stms,
    };
    expand_allocations(&mut p)?;
    Ok(p.constants)
}

fn scalar(id: u32, op: BasicOp) -> Statement<GpuMem> {
    Statement {
        pattern: vec![PatElem {
            name: SymbolId(id),
            dec: MemInfo::MemPrim(I64),
        }],
        aux: aux(),
        exp: Exp::BasicOp(op),
    }
}

fn red(stms: &Stms<GpuMem>) -> &SegOp<GpuMem> {
    stms.iter()
        .find_map(|s| {
            let Exp::Op(op) = &s.exp else {
                return None;
            };
            let MemOp::Inner(HostOp::SegOp(seg @ SegOp::SegRed(..))) = &**op else {
                return None;
            };
            Some(seg)
        })
        .unwrap()
}

#[test]
fn slices_multidimensional_sizes_once_for_blocks_with_the_same_requirement() {
    let count = scalar(8, BasicOp::BinOp(ADD, var(4), n(48)));
    let unrelated = scalar(9, BasicOp::BinOp(ADD, var(4), n(67)));
    let mut stms = vec![count, unrelated];
    let scratch = scratch(Space::Default, var(8));
    let mut other = scratch[0].clone();
    other.pattern[0].name = SymbolId(6);
    stms.push(other);
    stms.extend(scratch);
    let mut k = kernel(SegLevel::Thread(SegVirt::Virtualized, Some(grid())), 3, stms);
    let Some(SegOp::SegMap(_, space, ..)) = segmented(&mut k.exp) else {
        panic!()
    };
    space.dimensions.push((SymbolId(7), n(2)));
    let mut p = expand(k);
    let SegOp::SegRed(_, space, types, k, ops) = red(&p) else {
        panic!()
    };
    assert_eq!(types, &vec![Type::Prim(I64)]);
    assert_eq!(space.dimensions[0].1, n(1));
    assert_eq!(space.dimensions[1].1, n(128));
    assert_eq!(ops.len(), 1);
    assert!(matches!(
        &ops[0].lambda.body.stms[0].exp,
        Exp::BasicOp(BasicOp::BinOp(BinOp::SMax(IntType::I64), ..))
    ));
    assert!(k
        .stms
        .iter()
        .any(|s| matches!(s.exp,Exp::BasicOp(BasicOp::BinOp(BinOp::UDiv(..),_,value)) if value==n(2))));
    assert!(!k
        .stms
        .iter()
        .any(|s| matches!(s.exp,Exp::BasicOp(BasicOp::BinOp(ADD,_,value)) if value==n(67))));
    let [.., mul, a, b, kernel] = &mut p[..] else {
        panic!()
    };
    assert!(matches!(mul.exp,Exp::BasicOp(BasicOp::BinOp(MUL,_,value)) if value==n(16)));
    assert_eq!(bytes(a), SubExp::Var(mul.pattern[0].name));
    assert_eq!(bytes(b), bytes(a));
    assert_eq!(eval(&layout(body(kernel).last().unwrap()).offset.0), 17);
}

fn consumed_capture(extent: SubExp) -> Stms<GpuMem> {
    let mut p = scratch(Space::Default, n(48));
    let MemInfo::MemArray { shape, memory, .. } = &mut p[1].pattern[0].dec else {
        panic!()
    };
    shape[0] = extent;
    memory.lmad.dims[0].shape = IndexExp(super::prim(extent));
    p[1].exp = Exp::BasicOp(BasicOp::Scratch(I64, shape.clone()));
    let mut update = p[1].clone();
    update.pattern[0].name = SymbolId(6);
    update.exp = Exp::BasicOp(BasicOp::Update(
        Safety::Unsafe,
        SymbolId(2),
        vec![DimIndex::Fix(n(0))],
        n(64),
    ));
    let index = scalar(
        11,
        BasicOp::BinOp(BinOp::UMod(IntType::I64, Safety::Safe), var(4), n(3)),
    );
    let count = scalar(8, BasicOp::Index(SymbolId(6), vec![DimIndex::Fix(var(11))]));
    let mut local = scratch(Space::Default, var(8));
    local[0].pattern[0].name = SymbolId(9);
    local[1].pattern[0].name = SymbolId(10);
    let MemInfo::MemArray { memory, .. } = &mut local[1].pattern[0].dec else {
        panic!()
    };
    memory.block = SymbolId(9);
    local.splice(..0, [update, index, count]);
    p.push(kernel(
        SegLevel::Thread(SegVirt::Virtualized, Some(grid())),
        3,
        local,
    ));
    if extent == var(12) {
        p.insert(0, scalar(12, BasicOp::SubExp(n(3))));
    }
    run(p).unwrap()
}

#[test]
fn captures_are_copied_before_a_slice_consumes_them() {
    let p = consumed_capture(n(3));
    let SegOp::SegRed(_, _, _, kernel, _) = red(&p) else {
        panic!()
    };
    let copy = kernel.stms.iter().find(|s| {
        matches!(&s.exp, Exp::BasicOp(BasicOp::Replicate(shape,v)) if shape.is_empty() && *v==var(2))
    }).unwrap();
    let update = kernel
        .stms
        .iter()
        .find(|s| matches!(s.exp,Exp::BasicOp(BasicOp::Update(_,v,..)) if v==copy.pattern[0].name))
        .unwrap();
    assert_eq!(copy.pattern[0].dec, update.pattern[0].dec);
    let MemInfo::MemArray { memory, .. } = &copy.pattern[0].dec else {
        panic!()
    };
    let alloc = kernel.stms.iter().find(|s| s.pattern[0].name == memory.block).unwrap();
    assert_eq!(
        alloc.pattern[0].dec,
        MemInfo::MemMem(Space::Scalar(vec![n(3)], I64))
    );
    assert_eq!(bytes(alloc), n(24));
    assert_eq!(eval(&memory.lmad.offset.0), 0);
    assert_eq!(eval(&memory.lmad.dims[0].stride.0), 1);
}

#[test]
fn branches_return_memory_offset_and_stride_and_views_inherit_them() {
    let mut stms = scratch(Space::Default, n(48));
    let mut alias = stms[1].clone();
    alias.pattern[0].name = SymbolId(6);
    alias.exp = Exp::BasicOp(BasicOp::SubExp(var(2)));
    let returned = Body {
        dec: (),
        stms: vec![],
        results: vec![result(2)],
    };
    let MemInfo::MemArray { memory, .. } = &alias.pattern[0].dec else {
        panic!()
    };
    let output = MemInfo::MemArray {
        element: I64,
        shape: vec![Ext::Free(n(3))],
        uniqueness: NoUniqueness,
        memory: MemReturn::ReturnsInBlock(memory.block, super::rebase::existentials(&[Ext::Free(n(3))], 0)),
    };
    let mut reversed = alias.clone();
    reversed.pattern[0].name = SymbolId(9);
    reversed.exp = Exp::BasicOp(BasicOp::Index(
        SymbolId(2),
        vec![DimIndex::Slice {
            start: n(2),
            length: n(3),
            stride: n(-1),
        }],
    ));
    let mut branch = alias.clone();
    branch.exp = Exp::Match {
        scrutinees: vec![var(4)],
        cases: vec![Case {
            pattern: vec![Some(value(0))],
            body: returned,
        }],
        default: Body {
            dec: (),
            stms: vec![reversed],
            results: vec![result(9)],
        },
        dec: MatchDec {
            returns: vec![output],
            sort: MatchSort::Normal,
        },
    };
    alias.pattern[0].name = SymbolId(7);
    alias.exp = Exp::BasicOp(BasicOp::SubExp(var(6)));
    stms.extend([branch, alias]);
    let mut p = expand(kernel(
        SegLevel::Thread(SegVirt::Virtualized, Some(grid())),
        3,
        stms,
    ));
    let stms = body(p.last_mut().unwrap());
    let branch = &stms[1];
    let Exp::Match {
        cases, default, dec, ..
    } = &branch.exp
    else {
        panic!()
    };
    assert_eq!(branch.pattern.len(), 4);
    assert_eq!(dec.returns.len(), 4);
    let MemInfo::MemArray {
        memory: MemReturn::ReturnsNewBlock(_, 1, lmad),
        ..
    } = &dec.returns[0]
    else {
        panic!()
    };
    assert_eq!(lmad.offset.0, PrimExp::Leaf(Ext::Ext(2), I64));
    assert_eq!(lmad.dims[0].stride.0, PrimExp::Leaf(Ext::Ext(3), I64));
    assert_eq!(default.results.len(), 4);
    assert_eq!(eval(&layout(&default.stms[0]).dims[0].stride.0), -32);
    assert_eq!(eval(&layout(&default.stms[0]).offset.0), 81);
    assert_eq!(cases[0].body.results[1].value, var(1));
    assert_eq!(layout(&stms[2]), layout(branch));
    assert_eq!(
        layout(branch).offset.0,
        PrimExp::Leaf(branch.pattern[2].name, I64)
    );
}

#[test]
fn loop_extends_initial_values_backedges_and_pattern_in_lockstep() {
    let mut stms = scratch(Space::Default, n(48));
    let mut repeat = stms[1].clone();
    repeat.pattern[0].name = SymbolId(6);
    let MemInfo::MemArray { memory, shape, .. } = &repeat.pattern[0].dec else {
        panic!()
    };
    let param = Param {
        name: SymbolId(7),
        attrs: Default::default(),
        dec: MemInfo::MemArray {
            element: I64,
            shape: shape.clone(),
            memory: memory.clone(),
            uniqueness: Uniqueness::Nonunique,
        },
    };
    repeat.exp = Exp::Loop {
        params: vec![(param, var(2))],
        form: LoopForm::For {
            index: SymbolId(8),
            ty: IntType::I64,
            bound: n(0),
        },
        body: Body {
            dec: (),
            stms: vec![],
            results: vec![result(7)],
        },
    };
    stms.push(repeat);
    let mut p = expand(kernel(
        SegLevel::Thread(SegVirt::Virtualized, Some(grid())),
        3,
        stms,
    ));
    let stm = body(p.last_mut().unwrap()).last().unwrap();
    let Exp::Loop { params, body, .. } = &stm.exp else {
        panic!()
    };
    assert_eq!(params.len(), 4);
    assert_eq!(params[1].1, var(1));
    assert_eq!(stm.pattern.len(), params.len());
    assert_eq!(body.results.len(), params.len());
    for (r, (p, _)) in body.results.iter().zip(params) {
        assert_eq!(r.value, SubExp::Var(p.name));
    }
    assert_eq!(layout(stm).offset.0, PrimExp::Leaf(stm.pattern[2].name, I64));
}

#[test]
fn only_equivalent_branches_may_be_dropped_on_unsupported_sizes() {
    let bad = kernel(
        SegLevel::Block(SegVirt::NoVirt, Some(grid())),
        3,
        scratch(Space::Default, var(4)),
    );
    let valid = Body {
        dec: (),
        stms: vec![],
        results: vec![],
    };
    let invalid = Body {
        dec: (),
        stms: vec![bad],
        results: vec![],
    };
    let choice = |sort, case: Body<GpuMem>, default| Statement {
        pattern: vec![],
        aux: aux(),
        exp: Exp::Match {
            scrutinees: vec![n(1)],
            cases: vec![Case {
                pattern: vec![Some(value(1))],
                body: case,
            }],
            default,
            dec: MatchDec {
                returns: vec![],
                sort,
            },
        },
    };
    for (a, b) in [(valid.clone(), invalid.clone()), (invalid.clone(), valid.clone())] {
        assert!(run(vec![choice(MatchSort::Normal, a.clone(), b.clone())]).is_err());
        let stms = run(vec![choice(MatchSort::Equiv, a, b)]).unwrap();
        let Exp::Match { cases, default, .. } = &stms[0].exp else {
            panic!()
        };
        assert!(cases.is_empty());
        assert!(default.stms.is_empty());
    }
    assert!(run(vec![choice(MatchSort::Equiv, invalid.clone(), invalid)]).is_err());
}

#[test]
fn overflow_is_an_explicit_error() {
    let k = kernel(
        SegLevel::Thread(SegVirt::Virtualized, Some(grid())),
        3,
        scratch(Space::Default, n(i64::MAX)),
    );
    assert!(matches!(run(vec![k]), Err(ExpansionError::Overflow)));
}

#[test]
fn distinct_sizes_are_computed_by_one_tuple_reduction() {
    let mut stms = vec![
        scalar(8, BasicOp::BinOp(ADD, var(4), n(48))),
        scalar(9, BasicOp::BinOp(ADD, var(4), n(64))),
    ];
    let mut other = scratch(Space::Default, var(9)).remove(0);
    other.pattern[0].name = SymbolId(6);
    stms.push(other);
    stms.extend(scratch(Space::Default, var(8)));
    let p = expand(kernel(
        SegLevel::Thread(SegVirt::Virtualized, Some(grid())),
        3,
        stms,
    ));
    let SegOp::SegRed(_, _, types, k, ops) = red(&p) else {
        panic!()
    };
    assert_eq!(types.len(), 2);
    assert_eq!(k.results.len(), 2);
    assert_eq!(ops[0].lambda.body.results.len(), 2);
    assert_eq!(ops[0].lambda.params.len(), 4);
}

#[test]
fn irregular_size_slice_excludes_unrelated_nested_allocations() {
    let nested = Statement {
        pattern: vec![],
        aux: aux(),
        exp: Exp::Loop {
            params: vec![],
            form: LoopForm::For {
                index: SymbolId(8),
                ty: IntType::I64,
                bound: n(2),
            },
            body: Body {
                dec: (),
                stms: scratch(Space::Default, var(4)),
                results: vec![],
            },
        },
    };
    let k = kernel(
        SegLevel::Thread(SegVirt::Virtualized, Some(grid())),
        3,
        vec![nested],
    );
    let stms = run(vec![k]).unwrap();
    let SegOp::SegRed(_, _, _, body, _) = red(&stms) else {
        panic!()
    };
    assert!(!body.stms.iter().any(|s| matches!(s.exp, Exp::Loop { .. })));
}

#[test]
fn irregular_size_slice_rejects_a_loop_local_size() {
    let mut stms = vec![scalar(9, BasicOp::SubExp(var(8)))];
    stms.extend(scratch(Space::Default, var(9)));
    let nested = Statement {
        pattern: vec![],
        aux: aux(),
        exp: Exp::Loop {
            params: vec![],
            form: LoopForm::For {
                index: SymbolId(8),
                ty: IntType::I64,
                bound: n(2),
            },
            body: Body {
                dec: (),
                stms,
                results: vec![],
            },
        },
    };
    let k = kernel(
        SegLevel::Thread(SegVirt::Virtualized, Some(grid())),
        3,
        vec![nested],
    );
    assert!(matches!(
        run(vec![k]),
        Err(ExpansionError::Unsliceable(
            SubExp::Var(SymbolId(9)),
            "nested parallel construct"
        ))
    ));
}

#[test]
fn propagates_copies_through_functions_without_rewriting_global_definitions() {
    let constants = vec![scalar(1, BasicOp::SubExp(n(6)))];
    let mut p = GpuMemProgram {
        opaque_types: vec![],
        constants: constants.clone(),
        functions: vec![FunDef {
            entry_point: None,
            attrs: Default::default(),
            name: "identity".into(),
            return_types: vec![(
                MemInfo::MemPrim(I64),
                RetAls {
                    param_aliases: vec![],
                    other_aliases: vec![0],
                },
            )],
            params: vec![Param {
                attrs: Default::default(),
                name: SymbolId(2),
                dec: MemInfo::MemPrim(I64),
            }],
            body: Body {
                dec: (),
                stms: vec![
                    scalar(3, BasicOp::SubExp(var(2))),
                    scalar(4, BasicOp::SubExp(var(3))),
                ],
                results: vec![result(4)],
            },
        }],
    };
    expand_allocations(&mut p).unwrap();
    assert_eq!(p.constants, constants);
    assert!(p.functions[0].body.stms.is_empty());
    assert_eq!(p.functions[0].body.results, vec![result(2)]);
}

#[test]
fn size_slice_reallocates_surviving_arrays_from_shape_after_simplification() {
    let mut stms = scratch(Space::Default, n(128));
    stms[1].exp = Exp::BasicOp(BasicOp::ArrayVal(vec![value(48), value(64), value(80)], I64));
    stms.push(scalar(
        6,
        BasicOp::BinOp(BinOp::UMod(IntType::I64, Safety::Safe), var(4), n(3)),
    ));
    stms.push(scalar(
        7,
        BasicOp::Index(SymbolId(2), vec![DimIndex::Fix(var(6))]),
    ));
    let mut alloc = scratch(Space::Default, var(7)).remove(0);
    alloc.pattern[0].name = SymbolId(9);
    stms.push(alloc);
    let p = expand(kernel(
        SegLevel::Thread(SegVirt::Virtualized, Some(grid())),
        3,
        stms,
    ));
    let SegOp::SegRed(_, _, _, kernel, _) = red(&p) else {
        panic!()
    };
    let alloc = kernel.stms.iter().find(|s| matches!(s.pattern[0].dec, MemInfo::MemMem(_))).unwrap();
    assert_eq!(
        alloc.pattern[0].dec,
        MemInfo::MemMem(Space::Scalar(vec![n(3)], I64))
    );
    assert_eq!(bytes(alloc), n(24));
    let arr = kernel.stms.iter().find(|s| matches!(s.exp, Exp::BasicOp(BasicOp::ArrayVal(..)))).unwrap();
    let MemInfo::MemArray { memory, .. } = &arr.pattern[0].dec else {
        panic!()
    };
    assert_eq!(memory.block, alloc.pattern[0].name);
    assert_eq!(eval(&memory.lmad.offset.0), 0);
    assert_eq!(eval(&memory.lmad.dims[0].stride.0), 1);
}

#[test]
fn dynamic_captures_get_fresh_device_memory_shared_across_physical_threads() {
    let p = consumed_capture(var(12));
    let SegOp::SegRed(_, space, _, kernel, _) = red(&p) else {
        panic!()
    };
    assert!(!kernel.stms.iter().any(|s| matches!(&s.pattern[0].dec, MemInfo::MemMem(_))));
    let copy = kernel.stms.iter().find(|s| {
        matches!(&s.exp, Exp::BasicOp(BasicOp::Replicate(shape,v)) if shape.is_empty() && *v==var(2))
    }).unwrap();
    let MemInfo::MemArray { memory, .. } = &copy.pattern[0].dec else {
        panic!()
    };
    let alloc = p.iter().find(|s| s.pattern.iter().any(|pat| pat.name == memory.block)).unwrap();
    assert_eq!(
        alloc.pattern[0].dec,
        MemInfo::MemMem(Space::Named("device".into()))
    );
    assert_ne!(memory.block, SymbolId(1));
    let PrimExp::BinOp(ADD, worker, _) = &memory.lmad.offset.0 else {
        panic!()
    };
    assert_eq!(**worker, PrimExp::Leaf(space.flat, I64));
    let SubExp::Var(total) = bytes(alloc) else {
        panic!()
    };
    let total = p.iter().find(|s| s.pattern.iter().any(|pat| pat.name == total)).unwrap();
    let Exp::BasicOp(BasicOp::BinOp(MUL, SubExp::Var(one), _)) = total.exp else {
        panic!()
    };
    let amount = p.iter().find(|s| s.pattern.iter().any(|pat| pat.name == one)).unwrap();
    assert_eq!(amount.exp, Exp::BasicOp(BasicOp::BinOp(MUL, var(12), n(8))));
}

#[test]
fn only_device_loop_allocations_hoist_to_the_iteration_bound() {
    for (space, hoisted) in [
        (Space::Named("device".into()), true),
        (Space::Default, true),
        (Space::Named("shared".into()), false),
        (Space::Scalar(vec![n(8)], I64), false),
    ] {
        let stmt = Statement {
            aux: aux(),
            pattern: vec![],
            exp: Exp::Loop {
                params: vec![],
                form: LoopForm::For {
                    index: SymbolId(4),
                    ty: IntType::I64,
                    bound: n(64),
                },
                body: Body {
                    dec: (),
                    stms: vec![scratch(space.clone(), var(4)).remove(0)],
                    results: vec![],
                },
            },
        };
        let result = run(vec![stmt]).unwrap();
        let Exp::Loop { body, .. } = &result.last().unwrap().exp else {
            panic!()
        };
        if hoisted {
            assert_eq!(bytes(&result[0]), n(64));
            assert_eq!(result[0].pattern[0].dec, MemInfo::MemMem(space));
            assert!(body.stms.is_empty());
        } else {
            assert_eq!(result.len(), 1);
            assert_eq!(bytes(&body.stms[0]), var(4));
        }
    }
}
