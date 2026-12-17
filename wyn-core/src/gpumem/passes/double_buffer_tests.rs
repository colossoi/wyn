use super::super::walk::NamesMut;
use super::double_buffer;
use crate::ast::Span;
use crate::gpumem::optimize;
use crate::gpumem::{
    ArrayIn, BasicOp, BlockSize, Body, DimIndex, Exp, GpuMem, GpuMemProgram, HostOp, IndexExp, KernelBody,
    KernelGrid, Lmad, LmadDim, LoopForm, MemBound, MemInfo, MemOp, NoUniqueness, NumBlocks, OpaqueOp,
    Param, PatElem, PrimExp, Provenance, SegLevel, SegOp, SegSpace, SegVirt, Space, Statement, StmAux,
    Stms, SubExp, SubExpRes, Uniqueness,
};
use crate::op::primitive::{BinOp, IntType, IntValue, Overflow, PrimType, PrimValue};
use crate::SymbolId;

fn literal(i: i64) -> PrimValue {
    PrimValue::Int(IntValue::I64(i))
}

fn var(id: u32) -> SubExp {
    SubExp::Var(SymbolId(id))
}

fn bytes(stm: &Statement<GpuMem>) -> SubExp {
    let Exp::Op(op) = &stm.exp else { panic!() };
    let MemOp::Alloc { bytes, .. } = &**op else {
        panic!()
    };
    *bytes
}

fn array<U>(block: u32, uniqueness: U) -> MemBound<U> {
    let dim = |i| IndexExp(PrimExp::Value(literal(i)));
    MemInfo::MemArray {
        element: PrimType::Int(IntType::I32),
        shape: vec![SubExp::Constant(literal(4))],
        uniqueness,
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
    }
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

fn sequential_loop(bytes: SubExp) -> Statement<GpuMem> {
    let mem = || MemInfo::MemMem(Space::Default);
    let allocate = Statement {
        pattern: vec![PatElem {
            name: SymbolId(5),
            dec: mem(),
        }],
        aux: aux(),
        exp: Exp::Op(Box::new(MemOp::Alloc {
            bytes,
            space: Space::Default,
        })),
    };
    let write = Statement {
        pattern: vec![PatElem {
            name: SymbolId(6),
            dec: array(5, NoUniqueness),
        }],
        aux: aux(),
        exp: Exp::BasicOp(BasicOp::Replicate(vec![], var(4))),
    };
    let param = |id, dec| Param {
        attrs: Default::default(),
        name: SymbolId(id),
        dec,
    };
    Statement {
        pattern: vec![
            PatElem {
                name: SymbolId(7),
                dec: mem(),
            },
            PatElem {
                name: SymbolId(8),
                dec: array(7, NoUniqueness),
            },
        ],
        aux: aux(),
        exp: Exp::Loop {
            params: vec![
                (param(3, MemInfo::MemMem(Space::Default)), var(1)),
                (param(4, array(3, Uniqueness::Nonunique)), var(2)),
            ],
            form: LoopForm::For {
                index: SymbolId(9),
                ty: IntType::I64,
                bound: SubExp::Constant(literal(3)),
            },
            body: Body {
                dec: (),
                stms: vec![allocate, write],
                results: [5, 6]
                    .map(|i| SubExpRes {
                        certs: vec![],
                        value: var(i),
                    })
                    .to_vec(),
            },
        },
    }
}

fn program(stm: Statement<GpuMem>) -> GpuMemProgram {
    let kernel = SegOp::SegMap(
        SegLevel::Thread(
            SegVirt::NoVirt,
            Some(KernelGrid {
                num_blocks: NumBlocks(SubExp::Constant(literal(1))),
                block_size: BlockSize(SubExp::Constant(literal(4))),
            }),
        ),
        SegSpace {
            flat: SymbolId(10),
            dimensions: vec![(SymbolId(11), SubExp::Constant(literal(4)))],
        },
        vec![],
        KernelBody {
            dec: (),
            stms: vec![stm],
            results: vec![],
        },
    );
    GpuMemProgram {
        opaque_types: vec![],
        constants: vec![Statement {
            pattern: vec![],
            aux: aux(),
            exp: Exp::Op(Box::new(MemOp::Inner(HostOp::SegOp(kernel)))),
        }],
        functions: vec![],
    }
}

fn optimize_kernel(stm: Statement<GpuMem>) -> Stms<GpuMem> {
    let mut program = program(stm);
    double_buffer(&mut program);
    let Exp::Op(op) = program.constants.pop().unwrap().exp else {
        panic!()
    };
    let MemOp::Inner(HostOp::SegOp(SegOp::SegMap(_, _, _, kernel))) = *op else {
        panic!()
    };
    kernel.stms
}

#[test]
fn returned_allocation_swaps_with_a_private_copy_of_the_seed() {
    let stms = optimize_kernel(sequential_loop(SubExp::Constant(literal(64))));
    let [seed, next, copy, stm] = &stms[..] else {
        panic!("expected two allocations and a seed copy")
    };
    assert_eq!(bytes(seed), SubExp::Constant(literal(16)));
    assert_eq!(bytes(next), SubExp::Constant(literal(64)));
    assert_eq!(next.pattern[0].name, SymbolId(5));
    assert_ne!(seed.pattern[0].name, next.pattern[0].name);
    assert!(
        matches!(&copy.exp, Exp::BasicOp(BasicOp::Replicate(shape, x)) if shape.is_empty() && *x == var(2))
    );
    let MemInfo::MemArray { memory, .. } = &copy.pattern[0].dec else {
        panic!()
    };
    assert_eq!(memory.block, seed.pattern[0].name);
    let Exp::Loop { params, body, .. } = &stm.exp else {
        panic!()
    };
    assert_eq!(stm.pattern.len(), 3);
    assert_eq!(params[0].1, SubExp::Var(seed.pattern[0].name));
    assert_eq!(params[1].1, SubExp::Var(next.pattern[0].name));
    assert_eq!(params[2].1, SubExp::Var(copy.pattern[0].name));
    assert!(matches!(
        params[2].0.dec,
        MemInfo::MemArray {
            uniqueness: Uniqueness::Unique,
            ..
        }
    ));
    assert_eq!(body.stms.len(), 1);
    assert_eq!(body.results[0].value, SubExp::Var(params[1].0.name));
    assert_eq!(body.results[1].value, SubExp::Var(params[0].0.name));
    assert_eq!(body.results[2].value, var(6));
}

#[test]
fn loop_index_dependent_allocations_stay_in_the_loop() {
    assert_eq!(optimize_kernel(sequential_loop(var(9))).len(), 1);
}

#[test]
fn seed_size_uses_the_stride_of_a_packed_result() {
    let layout = Lmad::dense(&[SubExp::Constant(literal(4))]);
    assert_eq!(
        super::bytes_for(&layout, PrimType::Packed { bytes: 8 }),
        PrimExp::Value(literal(32))
    );
}

#[test]
fn seed_size_includes_padding_reversed_axes_and_empty_dimensions() {
    let dim = |n| IndexExp(PrimExp::Value(literal(n)));
    let layout = Lmad {
        offset: dim(6),
        dims: [(3, -3), (2, 8), (0, 20)]
            .map(|(size, stride)| LmadDim {
                shape: dim(size),
                stride: dim(stride),
            })
            .to_vec(),
    };
    assert_eq!(
        super::bytes_for(&layout, PrimType::Int(IntType::I16)),
        PrimExp::Value(literal(30))
    );
}

#[test]
fn seed_layout_operands_are_initialized_from_invariant_backedge_values() {
    let mut stm = sequential_loop(SubExp::Constant(literal(64)));
    let Exp::Loop { params, body, .. } = &mut stm.exp else {
        panic!()
    };
    let ty = PrimType::Int(IntType::I64);
    let MemInfo::MemArray { memory, shape, .. } = &mut params[1].0.dec else {
        panic!()
    };
    shape[0] = var(12);
    memory.lmad.dims[0].shape = IndexExp(PrimExp::Leaf(SymbolId(12), ty));
    memory.lmad.dims[0].stride = IndexExp(PrimExp::Leaf(SymbolId(13), ty));
    for (id, initial, returned) in [(12, 4, 4), (13, 1, 3)] {
        params.push((
            Param {
                attrs: Default::default(),
                name: SymbolId(id),
                dec: MemInfo::MemPrim(ty),
            },
            SubExp::Constant(literal(initial)),
        ));
        stm.pattern.push(PatElem {
            name: SymbolId(id + 2),
            dec: MemInfo::MemPrim(ty),
        });
        body.results.push(SubExpRes {
            certs: vec![],
            value: SubExp::Constant(literal(returned)),
        });
    }
    let MemInfo::MemArray { memory, .. } = &mut body.stms[1].pattern[0].dec else {
        panic!()
    };
    memory.lmad.dims[0].stride = IndexExp(PrimExp::Value(literal(3)));
    let layout = memory.lmad.clone();
    let stms = optimize_kernel(stm);
    let [seed, _, copy, repeat] = &stms[..] else {
        panic!()
    };
    assert_eq!(bytes(seed), SubExp::Constant(literal(40)));
    let MemInfo::MemArray { memory, shape, .. } = &copy.pattern[0].dec else {
        panic!()
    };
    assert_eq!(memory.lmad, layout);
    assert_eq!(shape, &[SubExp::Constant(literal(4))]);
    let Exp::Loop { params, body, .. } = &repeat.exp else {
        panic!()
    };
    assert_eq!(params[4].1, SubExp::Constant(literal(3)));
    let MemInfo::MemArray { memory, .. } = &body.stms[0].pattern[0].dec else {
        panic!()
    };
    assert_eq!(memory.block, params[1].0.name);
}

#[test]
fn symbolic_layout_arithmetic_is_scoped_outside_the_loop() {
    let rewrite = |stride| {
        let mut stm = sequential_loop(var(20));
        let Exp::Loop { body, .. } = &mut stm.exp else {
            panic!()
        };
        let MemInfo::MemArray { memory, .. } = &mut body.stms[1].pattern[0].dec else {
            panic!()
        };
        memory.lmad.dims[0].stride = IndexExp(PrimExp::Leaf(SymbolId(stride), PrimType::Int(IntType::I64)));
        optimize_kernel(stm)
    };
    assert_eq!(rewrite(9).len(), 1);
    let stms = rewrite(21);
    let [arithmetic @ .., seed, next, _, _] = &stms[..] else {
        panic!()
    };
    assert_eq!(bytes(next), var(20));
    assert_eq!(
        bytes(seed),
        SubExp::Var(arithmetic.last().unwrap().pattern[0].name)
    );
    assert!(arithmetic.iter().any(|s| super::used_names(s).contains(&SymbolId(21))));
}

#[test]
fn array_parameters_sharing_the_same_block_do_not_acquire_spares() {
    let mut stm = sequential_loop(SubExp::Constant(literal(64)));
    let Exp::Loop { params, body, .. } = &mut stm.exp else {
        panic!()
    };
    let mut other = params[1].clone();
    other.0.name = SymbolId(12);
    params.push(other);
    stm.pattern.push(PatElem {
        name: SymbolId(13),
        dec: array(7, NoUniqueness),
    });
    body.results.push(body.results[1].clone());
    assert_eq!(optimize_kernel(stm).len(), 1);
}

#[test]
fn while_loops_swap_each_block_in_merge_order() {
    let mut stm = sequential_loop(SubExp::Constant(literal(64)));
    let mut other = stm.clone();
    other.names_mut(&mut |name, _| name.0 += 20);
    let Exp::Loop { params, body, form } = &mut stm.exp else {
        panic!()
    };
    let Exp::Loop {
        params: extra,
        body: second,
        ..
    } = other.exp
    else {
        panic!()
    };
    stm.pattern.extend(other.pattern);
    params.extend(extra);
    body.stms.extend(second.stms);
    body.results.extend(second.results);
    *form = LoopForm::While(SymbolId(30));
    stm.pattern.push(PatElem {
        name: SymbolId(31),
        dec: MemInfo::MemPrim(PrimType::Bool),
    });
    params.push((
        Param {
            name: SymbolId(30),
            attrs: Default::default(),
            dec: MemInfo::MemPrim(PrimType::Bool),
        },
        var(32),
    ));
    body.results.push(SubExpRes {
        certs: vec![],
        value: SubExp::Constant(PrimValue::Bool(false)),
    });
    let stms = optimize_kernel(stm);
    let [_, first, _, _, second, _, repeat] = &stms[..] else {
        panic!()
    };
    assert_eq!(first.pattern[0].name, SymbolId(5));
    assert_eq!(second.pattern[0].name, SymbolId(25));
    let Exp::Loop {
        params,
        body,
        form: LoopForm::While(SymbolId(30)),
    } = &repeat.exp
    else {
        panic!()
    };
    assert_eq!(params.len(), 7);
    assert_eq!(params[6].1, var(32));
    for slot in [0, 3] {
        assert_eq!(body.results[slot].value, SubExp::Var(params[slot + 1].0.name));
        assert_eq!(body.results[slot + 1].value, SubExp::Var(params[slot].0.name));
    }
}

#[test]
fn host_loops_do_not_acquire_spares() {
    let mut program = GpuMemProgram {
        opaque_types: vec![],
        constants: vec![sequential_loop(SubExp::Constant(literal(64)))],
        functions: vec![],
    };
    double_buffer(&mut program);
    assert_eq!(program.constants.len(), 1);
}

#[test]
fn pipeline_keeps_two_disjoint_slices_through_buffering_and_expansion() {
    let mut p = program(sequential_loop(SubExp::Constant(literal(64))));
    let mut launch = p.constants.pop().unwrap();
    let Exp::Op(op) = &mut launch.exp else { panic!() };
    let MemOp::Inner(HostOp::SegOp(SegOp::SegMap(_, _, _, kernel))) = &mut **op else {
        panic!()
    };
    let Exp::Loop { body, form, .. } = &mut kernel.stms[0].exp else {
        panic!()
    };
    let LoopForm::For { bound, .. } = form else {
        panic!()
    };
    *bound = var(11);
    let mut seed_block = body.stms[0].clone();
    seed_block.pattern[0].name = SymbolId(1);
    let mut seed_array = body.stms[1].clone();
    seed_array.pattern[0] = PatElem {
        name: SymbolId(2),
        dec: array(1, NoUniqueness),
    };
    seed_array.exp = Exp::BasicOp(BasicOp::ArrayVal(
        (0..4).map(|x| PrimValue::Int(IntValue::I32(x))).collect(),
        PrimType::Int(IntType::I32),
    ));
    let scalar = |id, op| Statement {
        pattern: vec![PatElem {
            name: SymbolId(id),
            dec: MemInfo::MemPrim(PrimType::Int(IntType::I32)),
        }],
        aux: aux(),
        exp: Exp::BasicOp(op),
    };
    let read = |id| BasicOp::Index(SymbolId(id), vec![DimIndex::Fix(SubExp::Constant(literal(0)))]);
    body.stms[1].exp = Exp::BasicOp(BasicOp::Replicate(vec![SubExp::Constant(literal(4))], var(13)));
    body.stms.insert(0, scalar(12, read(4)));
    body.stms.insert(
        1,
        scalar(
            13,
            BasicOp::BinOp(
                BinOp::Add(IntType::I32, Overflow::Wrap),
                var(12),
                SubExp::Constant(PrimValue::Int(IntValue::I32(1))),
            ),
        ),
    );
    kernel.stms.push(scalar(14, read(8)));
    kernel.stms.push(scalar(
        15,
        BasicOp::Opaque(OpaqueOp::Trace("result".into()), var(14)),
    ));
    p.constants.extend([seed_block, seed_array, launch]);
    let p = optimize(p).unwrap();
    let [_, _, a, b, launch] = &p.constants[..] else {
        panic!("expected seed and two expanded blocks")
    };
    assert_eq!(bytes(a), SubExp::Constant(literal(4 * 16)));
    assert_eq!(bytes(b), SubExp::Constant(literal(4 * 64)));
    let Exp::Op(op) = &launch.exp else { panic!() };
    let MemOp::Inner(HostOp::SegOp(SegOp::SegMap(_, _, _, kernel))) = &**op else {
        panic!()
    };
    let seed = &kernel.stms[0];
    let repeat = kernel.stms.iter().find(|s| matches!(s.exp, Exp::Loop { .. })).unwrap();
    let Exp::Loop { params, body, .. } = &repeat.exp else {
        panic!()
    };
    assert_eq!(params[0].1, SubExp::Var(a.pattern[0].name));
    assert_eq!(params[1].1, SubExp::Var(b.pattern[0].name));
    assert_ne!(params[0].1, params[1].1);
    assert_eq!(body.results[0].value, SubExp::Var(params[1].0.name));
    assert_eq!(body.results[1].value, SubExp::Var(params[0].0.name));
    let MemInfo::MemArray { memory: current, .. } = &params[2].0.dec else {
        panic!()
    };
    // Expansion can carry additional memory and layout results. The array's
    // block follows the current buffer, including on the zero-trip path.
    let block = params.iter().position(|(p, _)| p.name == current.block).unwrap();
    assert_eq!(params[block].1, params[0].1);
    assert_eq!(body.results[block].value, body.results[0].value);
    let write = body
        .stms
        .iter()
        .flat_map(|s| &s.pattern)
        .find(|p| SubExp::Var(p.name) == body.results[2].value)
        .unwrap();
    for (p, expected) in [
        (&seed.pattern[0], a.pattern[0].name),
        (&repeat.pattern[2], repeat.pattern[block].name),
        (write, params[1].0.name),
    ] {
        let MemInfo::MemArray { memory, .. } = &p.dec else {
            panic!()
        };
        assert_eq!(memory.lmad, current.lmad);
        assert_eq!(memory.block, expected);
        assert_eq!(
            memory.lmad.offset.0,
            PrimExp::Leaf(SymbolId(10), PrimType::Int(IntType::I64))
        );
        assert_eq!(memory.lmad.dims[0].stride.0, PrimExp::Value(literal(4)));
    }
}
