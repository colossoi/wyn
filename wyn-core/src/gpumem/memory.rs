//! Memory decorations for statements, parameters and results.
use super::expressions::{PrimExp, SubExp};
use super::syntax::{Ext, ExtSize, NoUniqueness, Shape, Space, Type, Uniqueness, VName};
use crate::op::primitive::PrimType;

/// A layout expression has a signed 64-bit result in element units. Intermediate
/// values in the expression can have other primitive types.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct IndexExp<V>(pub PrimExp<V>);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LmadDim<N> {
    pub stride: N,
    pub shape: N,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Lmad<N = IndexExp<VName>> {
    pub offset: N,
    pub dims: Vec<LmadDim<N>>,
}

/// Existentials can occur inside arithmetic in a stride or offset.
pub type ExtLmad = Lmad<IndexExp<Ext<VName>>>;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArrayIn {
    pub block: VName,
    pub lmad: Lmad,
}

pub type MemBind = ArrayIn;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MemReturn {
    ReturnsInBlock(VName, ExtLmad),
    /// The index names the memory result in the same result list.
    ReturnsNewBlock(Space, usize, ExtLmad),
}

/// D determines how dimensions are named. U determines whether uniqueness
/// is meaningful here. R is the storage contract of an array.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MemInfo<D, U, R> {
    MemPrim(PrimType),
    MemMem(Space),
    MemArray {
        element: PrimType,
        shape: Shape<D>,
        uniqueness: U,
        memory: R,
    },
    MemAcc {
        token: VName,
        index_space: Shape,
        elements: Vec<Type>,
        uniqueness: U,
    },
}

pub type MemBound<U> = MemInfo<SubExp, U, MemBind>;
pub type LetDecMem = MemBound<NoUniqueness>;
pub type FParamMem = MemBound<Uniqueness>;
pub type LParamMem = MemBound<NoUniqueness>;

/// Only expression inference can leave the result location undecided.
pub type ExpReturns = MemInfo<ExtSize, NoUniqueness, Option<MemReturn>>;
pub type BodyReturns = MemInfo<ExtSize, NoUniqueness, MemReturn>;
pub type FunReturns = MemInfo<ExtSize, Uniqueness, MemReturn>;
pub type RetTypeMem = FunReturns;
pub type BranchTypeMem = BodyReturns;

/// An allocation binds a block through the enclosing statement pattern.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MemOp<Inner> {
    Alloc {
        bytes: SubExp,
        space: Space,
    },
    Inner(Inner),
}

impl crate::op::primitive::PrimType {
    /// Shader buffers represent booleans as words. Allocation sizes and
    /// byte-level alias checks must use the same representation as storage.
    pub(crate) const fn storage_bytes(self) -> i64 {
        match self {
            Self::Bool => 4,
            _ => self.byte_width(),
        }
    }
}
