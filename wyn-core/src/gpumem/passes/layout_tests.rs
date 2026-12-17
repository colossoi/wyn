use super::{dense, forward, index, inverse, lit, mul, reshape};
use crate::gpumem::{BasicOp, DimSplice, Lmad, NewShape, SubExp};
use crate::SymbolId;

fn var(i: u32) -> SubExp {
    SubExp::Var(SymbolId(i))
}

#[test]
fn a_shape_coercion_keeps_the_offset_and_transposed_strides_in_both_directions() {
    let mut src = Lmad {
        offset: lit(9),
        dims: dense(&[var(1), var(2)], lit(1)),
    };
    src.dims.swap(0, 1);
    let op = BasicOp::Reshape(
        SymbolId(0),
        NewShape {
            splices: vec![DimSplice {
                start: 0,
                remove: 1,
                insert: vec![var(3)],
            }],
            shape: vec![var(3), var(1)],
        },
    );
    let dst = forward(&op, &src).unwrap();
    let mut expected = src.clone();
    expected.dims[0].shape = index(var(3));
    assert_eq!(dst, expected);
    assert_eq!(inverse(&op, &dst, &[var(2), var(1)]), Some(src));
}

#[test]
fn reshape_accepts_reassociated_strides_but_preserves_factor_multiplicity() {
    let mut src = Lmad {
        offset: lit(7),
        dims: dense(&[var(1), var(2), var(3)], index(var(2))),
    };
    src.dims[0].stride = mul(&index(var(3)), mul(&index(var(2)), index(var(2))));
    let flat = reshape(&src, &[var(4)]).unwrap();
    assert_eq!(flat.offset, src.offset);
    assert_eq!(flat.dims, dense(&[var(4)], index(var(2))));
    src.dims[0].stride = mul(&index(var(3)), mul(&index(var(2)), index(var(3))));
    assert!(reshape(&src, &[var(4)]).is_none());
}
