use super::super::simplify_tests::{array_layout, int, simplify_body, stm, var};
use crate::gpumem::{
    BasicOp, DimIndex, Exp, GpuMem, HostOp, KernelBody, KernelResult, MemInfo, MemOp, OpaqueOp,
    ResultManifest, SegLevel, SegOp, SegSpace, SegVirt, Statement, Type,
};
use crate::op::primitive::{BinOp, IntType, Overflow, PrimType};
use crate::SymbolId;
use DimIndex::{Fix, Slice};

const I64: PrimType = PrimType::Int(IntType::I64);

fn map(stms: Vec<Statement<GpuMem>>, manifest: ResultManifest) -> Statement<GpuMem> {
    stm(
        10,
        array_layout(110, &[4, 4], &[4, 1]),
        Exp::Op(Box::new(MemOp::Inner(HostOp::SegOp(SegOp::SegMap(
            SegLevel::Thread(SegVirt::NoVirt, None),
            SegSpace {
                flat: SymbolId(2),
                dimensions: vec![(SymbolId(3), int(4)), (SymbolId(4), int(4))],
            },
            vec![Type::Prim(I64)],
            KernelBody {
                dec: (),
                stms,
                results: vec![KernelResult::Returns(manifest, vec![], var(7))],
            },
        ))))),
    )
}

#[test]
fn map_coordinates_are_scoped_and_substituted_through_a_transpose() {
    let add = stm(
        7,
        MemInfo::MemPrim(I64),
        Exp::BasicOp(BasicOp::BinOp(
            BinOp::Sub(IntType::I64, Overflow::Wrap),
            var(3),
            var(4),
        )),
    );
    let mut body = vec![
        map(vec![add], ResultManifest::MaySimplify),
        stm(
            11,
            array_layout(110, &[4, 4], &[1, 4]),
            Exp::BasicOp(BasicOp::Rearrange(SymbolId(10), vec![1, 0])),
        ),
        stm(
            12,
            MemInfo::MemPrim(I64),
            Exp::BasicOp(BasicOp::Index(SymbolId(11), vec![Fix(int(1)), Fix(int(3))])),
        ),
    ];
    simplify_body(&mut body, &[SymbolId(12)]);
    assert_eq!(body.len(), 1);
    assert_eq!(body[0].exp, Exp::BasicOp(BasicOp::SubExp(int(2))));
}

#[test]
fn map_slices_restore_axis_order_and_rebase_the_layout() {
    let src = stm(
        1,
        array_layout(101, &[4, 4], &[4, 1]),
        Exp::BasicOp(BasicOp::Opaque(OpaqueOp::Identity, var(0))),
    );
    let load = stm(
        7,
        MemInfo::MemPrim(I64),
        Exp::BasicOp(BasicOp::Index(SymbolId(1), vec![Fix(var(4)), Fix(var(3))])),
    );
    let axis = |length, stride| Slice {
        start: int(0),
        length: int(length),
        stride: int(stride),
    };
    let mut body = vec![
        src,
        map(vec![load], ResultManifest::MaySimplify),
        stm(
            11,
            array_layout(110, &[2, 3], &[8, 1]),
            Exp::BasicOp(BasicOp::Index(SymbolId(10), vec![axis(2, 2), axis(3, 1)])),
        ),
        stm(
            12,
            array_layout(112, &[2, 3], &[3, 1]),
            Exp::BasicOp(BasicOp::Manifest(SymbolId(11), vec![0, 1])),
        ),
    ];
    let mut escaping = body[..3].to_vec();
    simplify_body(&mut escaping, &[SymbolId(11)]);
    assert!(escaping.iter().any(|s| s.pattern[0].name == SymbolId(10)));
    simplify_body(&mut body, &[SymbolId(12)]);
    assert!(body.iter().all(|s| s.pattern[0].name != SymbolId(10)));
    let slice = body.iter().find(|s| matches!(s.exp, Exp::BasicOp(BasicOp::Index(..)))).unwrap();
    assert_eq!(
        slice.exp,
        Exp::BasicOp(BasicOp::Index(SymbolId(1), vec![axis(3, 1), axis(2, 2)]))
    );
    let view = body.iter().find(|s| s.pattern[0].name == SymbolId(11)).unwrap();
    assert_eq!(view.pattern[0].dec, array_layout(101, &[2, 3], &[2, 4]));
    assert_eq!(
        view.exp,
        Exp::BasicOp(BasicOp::Rearrange(slice.pattern[0].name, vec![1, 0]))
    );
}

#[test]
fn physical_thread_ids_and_private_results_stay_inside_the_kernel() {
    for (manifest, x) in [
        (ResultManifest::MaySimplify, 2),
        (ResultManifest::NoSimplify, 3),
        (ResultManifest::Private, 4),
    ] {
        let add = stm(
            7,
            MemInfo::MemPrim(I64),
            Exp::BasicOp(BasicOp::BinOp(
                BinOp::Add(IntType::I64, Overflow::Wrap),
                var(x),
                int(1),
            )),
        );
        let read = BasicOp::Index(SymbolId(10), vec![Fix(int(1)), Fix(int(3))]);
        let mut body = vec![
            map(vec![add], manifest),
            stm(12, MemInfo::MemPrim(I64), Exp::BasicOp(read.clone())),
        ];
        simplify_body(&mut body, &[SymbolId(12)]);
        assert_eq!(body.last().unwrap().exp, Exp::BasicOp(read));
    }
}

#[test]
fn synthetic_slice_axes_must_survive_once_and_outside_arithmetic() {
    let src = stm(
        1,
        array_layout(101, &[4, 4], &[4, 1]),
        Exp::BasicOp(BasicOp::Opaque(OpaqueOp::Identity, var(0))),
    );
    let reverse = stm(
        6,
        MemInfo::MemPrim(I64),
        Exp::BasicOp(BasicOp::BinOp(
            BinOp::Sub(IntType::I64, Overflow::Wrap),
            int(3),
            var(3),
        )),
    );
    let read = BasicOp::Index(
        SymbolId(10),
        vec![
            Slice {
                start: int(0),
                length: int(3),
                stride: int(1),
            },
            Fix(int(0)),
        ],
    );
    for (x, y) in [(3, 3), (4, 4), (6, 4)] {
        let load = stm(
            7,
            MemInfo::MemPrim(I64),
            Exp::BasicOp(BasicOp::Index(SymbolId(1), vec![Fix(var(x)), Fix(var(y))])),
        );
        let mut body = vec![
            src.clone(),
            map(vec![reverse.clone(), load], ResultManifest::MaySimplify),
            stm(11, array_layout(110, &[3], &[4]), Exp::BasicOp(read.clone())),
            stm(
                12,
                array_layout(112, &[3], &[1]),
                Exp::BasicOp(BasicOp::Manifest(SymbolId(11), vec![0])),
            ),
        ];
        simplify_body(&mut body, &[SymbolId(12)]);
        let view = body.iter().find(|s| s.pattern[0].name == SymbolId(11)).unwrap();
        assert_eq!(view.exp, Exp::BasicOp(read.clone()));
        assert_eq!(view.pattern[0].dec, array_layout(110, &[3], &[4]));
    }
}
