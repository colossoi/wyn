use super::*;
use crate::op::primitive::{IntType, IntValue, PrimValue};
use crate::SymbolId;
const SIZE: PrimType = PrimType::Int(IntType::I64);
fn n(x: i64) -> SubExp {
    SubExp::Constant(PrimValue::Int(IntValue::I64(x)))
}

fn bind(a: &mut Allocator<'_>, id: u32, shape: Shape) {
    a.builder.scope.insert(
        SymbolId(id),
        NameInfo::LetName(MemInfo::MemMem(a.context.space())),
    );
    let dec = MemInfo::MemArray {
        element: SIZE,
        memory: ArrayIn::dense(SymbolId(id), &shape),
        shape,
        uniqueness: NoUniqueness,
    };
    a.builder.scope.insert(SymbolId(id + 1), NameInfo::LetName(dec));
}

fn arm(id: u32) -> Body<Gpu> {
    Body {
        dec: (),
        stms: vec![],
        results: vec![res(SymbolId(id + 1))],
    }
}

#[test]
fn branch_returns_block_and_only_varying_dimensions() {
    let mut types = Default::default();
    let mut a = Allocator::new(Default::default(), &mut types);
    bind(&mut a, 10, vec![n(2), n(3)]);
    bind(&mut a, 20, vec![n(2), n(4)]);
    let mut yes = arm(10);
    let mut no = arm(20);
    yes.results.insert(
        0,
        SubExpRes {
            certs: vec![],
            value: n(3),
        },
    );
    no.results.insert(
        0,
        SubExpRes {
            certs: vec![],
            value: n(4),
        },
    );
    let pat = vec![
        PatElem {
            name: SymbolId(30),
            dec: Type::Prim(SIZE),
        },
        PatElem {
            name: SymbolId(31),
            dec: Type::Array(SIZE, vec![n(2), SubExp::Var(SymbolId(30))], NoUniqueness),
        },
    ];
    let dec = MatchDec {
        returns: vec![
            ExtType::Prim(SIZE),
            ExtType::Array(SIZE, vec![Ext::Free(n(2)), Ext::Ext(0)], NoUniqueness),
        ],
        sort: MatchSort::Normal,
    };
    let mut prefix = vec![];
    let mut locations = vec![None, None];
    let (cases, no, dec) = a
        .branches(
            vec![Case {
                pattern: vec![None],
                body: yes,
            }],
            no,
            dec,
            &pat,
            &mut prefix,
            &mut locations,
        )
        .unwrap();
    assert_eq!(prefix.len(), 1);
    assert_eq!(cases[0].body.results[0].value, SubExp::Var(SymbolId(10)));
    assert_eq!(no.results[0].value, SubExp::Var(SymbolId(20)));
    assert_eq!(cases[0].body.results[1].value, n(3));
    assert_eq!(no.results[1].value, n(4));
    let MemInfo::MemArray {
        shape,
        memory: MemReturn::ReturnsNewBlock(_, 0, lmad),
        ..
    } = &dec.returns[2]
    else {
        panic!()
    };
    assert_eq!(shape, &[Ext::Free(n(2)), Ext::Ext(1)]);
    assert_eq!(lmad.dims[0].stride.0, PrimExp::Leaf(Ext::Ext(1), SIZE));
    assert_eq!(locations[1].as_ref().unwrap().block, prefix[0].name);
}

#[test]
fn common_branch_memory_requires_no_context_or_copies() {
    let mut types = Default::default();
    let mut a = Allocator::new(Default::default(), &mut types);
    bind(&mut a, 10, vec![n(2)]);
    let pat = vec![PatElem {
        name: SymbolId(30),
        dec: Type::Array(SIZE, vec![n(2)], NoUniqueness),
    }];
    let dec = MatchDec {
        returns: vec![ExtType::Array(SIZE, vec![Ext::Free(n(2))], NoUniqueness)],
        sort: MatchSort::Normal,
    };
    let mut prefix = vec![];
    let (arms, other, dec) = a
        .branches(
            vec![Case {
                pattern: vec![None],
                body: arm(10),
            }],
            arm(10),
            dec,
            &pat,
            &mut prefix,
            &mut [None],
        )
        .unwrap();
    assert!(prefix.is_empty() && arms[0].body.stms.is_empty() && other.stms.is_empty());
    assert!(matches!(
        dec.returns[0],
        MemInfo::MemArray {
            memory: MemReturn::ReturnsInBlock(SymbolId(10), _),
            ..
        }
    ));
}

#[test]
fn loop_keeps_seed_parameter_and_backedge_blocks_distinct() {
    let mut types = Default::default();
    let mut a = Allocator::new(Default::default(), &mut types);
    bind(&mut a, 20, vec![n(3)]);
    bind(&mut a, 30, vec![n(4)]);
    let param = Param {
        name: SymbolId(40),
        attrs: Default::default(),
        dec: DeclType::Array(SIZE, vec![n(3)], Uniqueness::Nonunique),
    };
    let form = LoopForm::For {
        index: SymbolId(41),
        ty: IntType::I64,
        bound: n(1),
    };
    let mut prefix = vec![];
    let mut locations = [None];
    let pat = [PatElem {
        name: SymbolId(42),
        dec: Type::Array(SIZE, vec![n(4)], NoUniqueness),
    }];
    let Exp::Loop { params, body, .. } = a
        .loop_body(
            vec![(param, SubExp::Var(SymbolId(21)))],
            form,
            arm(30),
            &pat,
            &mut prefix,
            &mut locations,
        )
        .unwrap()
    else {
        panic!()
    };
    assert_eq!(params[0].1, SubExp::Var(SymbolId(20)));
    assert_eq!(params[1].1, n(0));
    assert_eq!(params[2].1, n(1));
    assert_eq!(body.results[1].value, n(0));
    assert_eq!(body.results[2].value, n(1));
    let MemInfo::MemArray { memory, .. } = &params[3].0.dec else {
        panic!()
    };
    assert_eq!(memory.block, params[0].0.name);
    assert_eq!(body.results[0].value, SubExp::Var(SymbolId(30)));
    assert_eq!(prefix[0].name, locations[0].as_ref().unwrap().block);
    assert_ne!(memory.block, prefix[0].name);
}

#[test]
fn reshape_accepts_strided_rows_and_rejects_column_major_flattening() {
    let mut a = ArrayIn::dense(SymbolId(30), &[n(2), n(8)]);
    a.lmad = a
        .lmad
        .slice(&[
            DimIndex::Slice {
                start: n(0),
                length: n(2),
                stride: n(1),
            },
            DimIndex::Slice {
                start: n(1),
                length: n(4),
                stride: n(2),
            },
        ])
        .unwrap();
    let op = BasicOp::Reshape(
        SymbolId(31),
        NewShape {
            splices: vec![DimSplice {
                start: 0,
                remove: 2,
                insert: vec![n(8)],
            }],
            shape: vec![n(8)],
        },
    );
    let flat = a.view(&op).unwrap();
    assert_eq!(flat.block, a.block);
    assert_eq!(flat.lmad.offset, a.lmad.offset);
    assert_eq!(flat.lmad.dims[0].stride, a.lmad.dims[1].stride);
    let transpose = BasicOp::Rearrange(SymbolId(31), vec![1, 0]);
    let columns = a.view(&transpose).unwrap();
    assert!(columns.view(&op).is_none());
    assert_eq!(columns.view(&transpose).unwrap(), a);
}

fn scratch(a: &Allocator<'_>, shape: Shape) -> Statement<Gpu> {
    Statement {
        pattern: vec![PatElem {
            name: SymbolId(100),
            dec: Type::Array(SIZE, shape.clone(), NoUniqueness),
        }],
        aux: a.aux.clone(),
        exp: Exp::BasicOp(BasicOp::Scratch(SIZE, shape)),
    }
}

fn allocated_space(stms: &[Statement<GpuMem>]) -> &Space {
    stms.iter()
        .find_map(|s| match &s.exp {
            Exp::Op(op) => match &**op {
                MemOp::Alloc { space, .. } => {
                    assert_eq!(s.pattern[0].dec, MemInfo::MemMem(space.clone()));
                    Some(space)
                }
                _ => None,
            },
            _ => None,
        })
        .unwrap()
}

#[test]
fn nested_kernel_allocations_follow_the_execution_level() {
    let mut types = Default::default();
    let mut a = Allocator::new(Default::default(), &mut types);
    let dynamic = SubExp::Var(SymbolId(500));
    for (level, dim, expected) in [
        (
            SegLevel::Thread(SegVirt::NoVirt, None),
            n(4),
            Space::Scalar(vec![n(4)], SIZE),
        ),
        (
            SegLevel::ThreadInBlock(SegVirt::NoVirt),
            n(4),
            Space::Scalar(vec![n(4)], SIZE),
        ),
        (
            SegLevel::ThreadInBlock(SegVirt::NoVirt),
            dynamic,
            Space::Named("device".into()),
        ),
    ] {
        let body = KernelBody {
            dec: (),
            stms: vec![scratch(&a, vec![dim])],
            results: vec![],
        };
        let nested = Statement {
            pattern: vec![],
            aux: a.aux.clone(),
            exp: Exp::Op(Box::new(HostOp::SegOp(SegOp::SegMap(
                level,
                SegSpace {
                    flat: SymbolId(300),
                    dimensions: vec![(SymbolId(301), n(16))],
                },
                vec![],
                body,
            )))),
        };
        let mut local = scratch(&a, vec![n(4)]);
        local.pattern[0].name = SymbolId(101);
        let SegOp::SegMap(_, _, _, block) = a
            .segment(SegOp::SegMap(
                SegLevel::Block(SegVirt::NoVirt, None),
                SegSpace {
                    flat: SymbolId(302),
                    dimensions: vec![(SymbolId(303), n(4))],
                },
                vec![],
                KernelBody {
                    dec: (),
                    stms: vec![nested, local],
                    results: vec![],
                },
            ))
            .unwrap()
        else {
            panic!()
        };
        let Exp::Op(op) = &block.stms[0].exp else { panic!() };
        let MemOp::Inner(HostOp::SegOp(SegOp::SegMap(_, _, _, inner))) = &**op else {
            panic!()
        };
        assert_eq!(allocated_space(&inner.stms), &expected);
        assert_eq!(allocated_space(&block.stms), &Space::Named("shared".into()));
        let host = a.statements(vec![scratch(&a, vec![n(4)])]).unwrap();
        assert_eq!(allocated_space(&host), &Space::Named("device".into()));
    }
}

#[test]
fn private_map_results_allocate_only_the_lane_slice() {
    let mut types = Default::default();
    let mut a = Allocator::new(Default::default(), &mut types);
    let group = SegSpace {
        flat: SymbolId(30),
        dimensions: vec![(SymbolId(31), n(64))],
    };
    let k = SymbolId(44);
    let ty = Type::Array(SIZE, vec![SubExp::Var(k)], NoUniqueness);
    assert!(a.private_result(&group, &ty).unwrap().is_none());
    a.constants.insert(k);
    let view = a.private_result(&group, &ty).unwrap().unwrap();
    assert_eq!(
        allocated_space(&a.builder.stms),
        &Space::Scalar(vec![SubExp::Var(k)], SIZE)
    );
    assert_eq!(view.lmad.dims[0].stride, view.lmad.offset);
    assert_eq!(&view.lmad.dims[1..], &Lmad::dense(&[SubExp::Var(k)]).dims);
}

#[test]
fn reduction_array_parameters_use_opposite_halves_of_the_same_thread_buffer() {
    let mut types = Default::default();
    let mut a = Allocator::new(Default::default(), &mut types);
    let grid = KernelGrid {
        num_blocks: NumBlocks(n(3)),
        block_size: BlockSize(n(8)),
    };
    let level = SegLevel::Thread(SegVirt::Virtualized, Some(grid.clone()));
    let space = SegSpace {
        flat: SymbolId(50),
        dimensions: vec![(SymbolId(51), n(13)), (SymbolId(52), n(4))],
    };
    assert_eq!(a.thread_count(&level, &space).unwrap(), n(24));
    let inner = SegLevel::ThreadInBlock(SegVirt::NoVirt);
    assert_eq!(a.thread_count(&inner, &space).unwrap(), n(52));
    a.level = Some(level.clone());
    assert_eq!(a.thread_count(&inner, &space).unwrap(), n(24));
    a.level = Some(SegLevel::Block(SegVirt::NoVirt, Some(grid)));
    assert_eq!(a.thread_count(&level, &space).unwrap(), n(8));
    a.level = None;
    let ty = Type::Array(SIZE, vec![n(2)], NoUniqueness);
    let params = [61, 62]
        .into_iter()
        .map(|i| Param {
            name: SymbolId(i),
            attrs: Default::default(),
            dec: ty.clone(),
        })
        .collect();
    let op = SegBinOp {
        commutativity: Commutativity::Noncommutative,
        lambda: Lambda {
            params,
            return_types: vec![ty.clone()],
            body: arm(60),
        },
        neutral: vec![SubExp::Var(SymbolId(63))],
        shape: vec![],
    };
    let body = KernelBody {
        dec: (),
        stms: vec![],
        results: vec![KernelResult::Returns(
            ResultManifest::MaySimplify,
            vec![],
            SubExp::Var(SymbolId(64)),
        )],
    };
    let SegOp::SegRed(_, _, _, _, ops) =
        a.segment(SegOp::SegRed(level, space.clone(), vec![ty], body, vec![op])).unwrap()
    else {
        panic!()
    };
    let [x, y] = ops[0].lambda.params.as_slice() else {
        panic!()
    };
    let (MemInfo::MemArray { memory: x, .. }, MemInfo::MemArray { memory: y, .. }) = (&x.dec, &y.dec)
    else {
        panic!()
    };
    assert_eq!(x.block, y.block);
    assert!(a.types.contains_key(&x.block));
    assert_eq!(a.builder.stms.len(), 1);
    let Exp::Op(op) = &a.builder.stms[0].exp else {
        panic!()
    };
    assert_eq!(
        **op,
        MemOp::Alloc {
            space: Space::Named("device".into()),
            bytes: n(2 * 24 * 2 * 8)
        }
    );
    let flat = layout::index(SubExp::Var(space.flat));
    let row = layout::index(n(2));
    assert_eq!(x.lmad.offset, layout::mul(&row, flat.clone()));
    assert_eq!(
        y.lmad.offset,
        layout::mul(&row, layout::add(flat, layout::index(n(24))))
    );
    assert_eq!(x.lmad.dims, Lmad::dense(&[n(2)]).dims);
}

#[test]
fn map_hint_uses_logical_bytes_and_places_segment_indices_innermost() {
    let mut types = Default::default();
    let mut a = Allocator::new(Default::default(), &mut types);
    for (element, ncols, coalesce) in [
        (SIZE, 1, false),
        (SIZE, 2, true),
        (PrimType::Bool, 8, false),
        (PrimType::Bool, 9, true),
        (PrimType::Unit, 16, false),
    ] {
        let body = KernelBody {
            dec: (),
            stms: vec![],
            results: vec![KernelResult::Returns(
                ResultManifest::MaySimplify,
                vec![],
                SubExp::Var(SymbolId(60)),
            )],
        };
        let space = SegSpace {
            flat: SymbolId(50),
            dimensions: vec![(SymbolId(51), n(3)), (SymbolId(52), n(4))],
        };
        let seg = SegOp::SegMap(
            SegLevel::Thread(SegVirt::Virtualized, None),
            space,
            vec![Type::Array(element, vec![n(ncols)], NoUniqueness)],
            body,
        );
        let mut locations = [None];
        a.result_hints(&seg, &mut locations).unwrap();
        assert_eq!(locations[0].is_some(), coalesce);
        if let Some(m) = &locations[0] {
            let strides: Vec<_> = m.lmad.dims.iter().map(|d| d.stride.clone()).collect();
            assert_eq!(strides, [4, 1, 12].map(|s| layout::index(n(s))));
        }
    }
}

fn set_view(a: &mut Allocator<'_>, id: u32, space: Space, offset: i64, stride: i64) {
    bind(a, id, vec![n(2)]);
    a.builder.scope.insert(SymbolId(id), NameInfo::LetName(MemInfo::MemMem(space)));
    let Some(NameInfo::LetName(MemInfo::MemArray { memory, .. })) =
        a.builder.scope.get_mut(&SymbolId(id + 1))
    else {
        panic!()
    };
    memory.lmad.offset = layout::index(n(offset));
    memory.lmad.dims[0].stride = layout::index(n(stride));
}

fn array_param(id: u32, len: SubExp) -> FParam<Gpu> {
    Param {
        name: SymbolId(id),
        attrs: Default::default(),
        dec: DeclType::Array(SIZE, vec![len], Uniqueness::Unique),
    }
}

fn array_pattern(id: u32, len: SubExp) -> PatElem<Type> {
    PatElem {
        name: SymbolId(id),
        dec: Type::Array(SIZE, vec![len], NoUniqueness),
    }
}

fn for_loop() -> LoopForm {
    LoopForm::For {
        index: SymbolId(49),
        ty: IntType::I64,
        bound: n(3),
    }
}

#[test]
fn unique_loop_carries_the_seed_and_backedge_layouts() {
    let mut types = Default::default();
    let mut a = Allocator::new(Default::default(), &mut types);
    let device = Space::Named("device".into());
    set_view(&mut a, 20, device.clone(), 3, 2);
    set_view(&mut a, 30, device, 1, 4);
    let mut prefix = vec![];
    let mut locations = [None];
    let Exp::Loop { params, body, .. } = a
        .loop_body(
            vec![(array_param(41, n(2)), SubExp::Var(SymbolId(21)))],
            for_loop(),
            arm(30),
            &[array_pattern(42, n(2))],
            &mut prefix,
            &mut locations,
        )
        .unwrap()
    else {
        panic!()
    };
    assert!(body.stms.is_empty());
    assert_eq!((params[1].1, params[2].1), (n(3), n(2)));
    assert_eq!((body.results[1].value, body.results[2].value), (n(1), n(4)));
    let dst = &locations[0].as_ref().unwrap().lmad;
    assert_eq!(dst.offset, layout::index(SubExp::Var(prefix[1].name)));
    assert_eq!(dst.dims[0].stride, layout::index(SubExp::Var(prefix[2].name)));
}

#[test]
fn private_loop_preserves_layout_and_copies_only_mismatched_backedges() {
    for (offset, copy) in [(1, false), (0, true)] {
        let mut types = Default::default();
        let mut a = Allocator::new(Default::default(), &mut types);
        let scalar = Space::Scalar(vec![n(4)], SIZE);
        set_view(&mut a, 20, scalar.clone(), 1, 2);
        set_view(&mut a, 30, scalar.clone(), offset, 2);
        let mut prefix = vec![];
        let mut locations = [None];
        let Exp::Loop { params, body, .. } = a
            .loop_body(
                vec![(array_param(41, n(2)), SubExp::Var(SymbolId(21)))],
                for_loop(),
                arm(30),
                &[array_pattern(42, n(2))],
                &mut prefix,
                &mut locations,
            )
            .unwrap()
        else {
            panic!()
        };
        assert_eq!(params.len(), 2);
        assert_eq!(params[0].0.dec, MemInfo::MemMem(scalar.clone()));
        assert_eq!(prefix.len(), 1);
        assert_eq!(
            locations[0].as_ref().unwrap().lmad,
            a.array(SubExp::Var(SymbolId(21))).unwrap().2.lmad
        );
        assert_eq!(!body.stms.is_empty(), copy);
        if copy {
            assert_eq!(allocated_space(&body.stms), &scalar);
        }
        let actual = a.array(body.results[1].value).unwrap().2;
        assert_eq!(actual.lmad, locations[0].as_ref().unwrap().lmad);
    }
}

#[test]
fn loop_variant_shape_moves_private_seed_to_device() {
    let mut types = Default::default();
    let mut a = Allocator::new(Default::default(), &mut types);
    a.context = Context::Thread;
    set_view(&mut a, 20, Space::Scalar(vec![n(2)], SIZE), 0, 1);
    set_view(&mut a, 30, Space::Named("device".into()), 0, 1);
    let mut body = arm(30);
    body.results.insert(
        0,
        SubExpRes {
            value: n(2),
            certs: vec![],
        },
    );
    let len = Param {
        name: SymbolId(40),
        dec: DeclType::Prim(SIZE),
        attrs: Default::default(),
    };
    let pat = [
        PatElem {
            name: SymbolId(42),
            dec: Type::Prim(SIZE),
        },
        array_pattern(43, SubExp::Var(SymbolId(42))),
    ];
    let args = vec![
        (len, n(2)),
        (
            array_param(41, SubExp::Var(SymbolId(40))),
            SubExp::Var(SymbolId(21)),
        ),
    ];
    let Exp::Loop { params, .. } =
        a.loop_body(args, for_loop(), body, &pat, &mut vec![], &mut [None, None]).unwrap()
    else {
        panic!()
    };
    assert_eq!(allocated_space(&a.builder.stms), &Space::Named("device".into()));
    assert_eq!(params[0].0.dec, MemInfo::MemMem(Space::Named("device".into())));
    assert_ne!(params[0].1, SubExp::Var(SymbolId(20)));
}

#[test]
fn branches_preserve_distinct_strided_views_without_copies() {
    let mut types = Default::default();
    let mut a = Allocator::new(Default::default(), &mut types);
    let device = Space::Named("device".into());
    set_view(&mut a, 20, device.clone(), 3, 2);
    set_view(&mut a, 30, device.clone(), 1, 4);
    let mut prefix = vec![];
    let mut locations = [None];
    let dec = MatchDec {
        returns: vec![ExtType::Array(SIZE, vec![Ext::Free(n(2))], NoUniqueness)],
        sort: MatchSort::Normal,
    };
    let (arms, other, dec) = a
        .branches(
            vec![Case {
                pattern: vec![None],
                body: arm(20),
            }],
            arm(30),
            dec,
            &[array_pattern(42, n(2))],
            &mut prefix,
            &mut locations,
        )
        .unwrap();
    assert!(arms[0].body.stms.is_empty() && other.stms.is_empty());
    assert_eq!(
        (arms[0].body.results[1].value, arms[0].body.results[2].value),
        (n(3), n(2))
    );
    assert_eq!((other.results[1].value, other.results[2].value), (n(1), n(4)));
    let MemInfo::MemArray {
        memory: MemReturn::ReturnsNewBlock(s, 0, m),
        ..
    } = &dec.returns[3]
    else {
        panic!()
    };
    assert_eq!(s, &device);
    assert_eq!(m.offset.0, PrimExp::Leaf(Ext::Ext(1), SIZE));
    assert_eq!(m.dims[0].stride.0, PrimExp::Leaf(Ext::Ext(2), SIZE));
}

#[test]
fn mixed_branch_spaces_prefer_a_compatible_private_default() {
    let mut types = Default::default();
    let mut a = Allocator::new(Default::default(), &mut types);
    set_view(&mut a, 20, Space::Named("device".into()), 0, 1);
    let scalar = Space::Scalar(vec![n(2)], SIZE);
    set_view(&mut a, 30, scalar.clone(), 0, 1);
    let mut prefix = vec![];
    let dec = MatchDec {
        returns: vec![ExtType::Array(SIZE, vec![Ext::Free(n(2))], NoUniqueness)],
        sort: MatchSort::Normal,
    };
    let (arms, other, _) = a
        .branches(
            vec![Case {
                pattern: vec![None],
                body: arm(20),
            }],
            arm(30),
            dec,
            &[array_pattern(42, n(2))],
            &mut prefix,
            &mut [None],
        )
        .unwrap();
    assert!(other.stms.is_empty());
    assert_eq!(allocated_space(&arms[0].body.stms), &scalar);
    assert_eq!(prefix[0].dec, MemInfo::MemMem(scalar));
}
