//! Core expressions and representation-specific operations.
use super::rep::{Op, Rep};
use super::syntax::{Body, Diet, FParam, Lambda, Name, RetAls, Shape, Type, VName};
use crate::op::primitive::{BinOp, CmpOp, ConvOp, IntType, PrimType, PrimValue, Safety, UnOp};

/// Statement operands are atomic. Nested computations bind names in the body.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SubExp {
    Constant(PrimValue),
    Var(VName),
}

/// Symbolic primitive expressions used in layouts. The leaf type determines
/// whether a variable can refer to a result that is still existential.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum PrimExp<V> {
    Leaf(V, PrimType),
    Value(PrimValue),
    BinOp(BinOp, Box<Self>, Box<Self>),
    CmpOp(CmpOp, Box<Self>, Box<Self>),
    UnOp(UnOp, Box<Self>),
    ConvOp(ConvOp, Box<Self>),
    Fun(Name, Vec<Self>, PrimType),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DimIndex<D> {
    Fix(D),
    Slice {
        start: D,
        length: D,
        stride: D,
    },
}

pub type Slice<D> = Vec<DimIndex<D>>;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FlatDimIndex<D> {
    pub length: D,
    pub stride: D,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FlatSlice<D> {
    pub offset: D,
    pub dims: Vec<FlatDimIndex<D>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DimSplice<D> {
    pub start: usize,
    pub remove: usize,
    pub insert: Shape<D>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct NewShape<D> {
    pub splices: Vec<DimSplice<D>>,
    pub shape: Shape<D>,
}

impl<D> NewShape<D> {
    /// A coercion refines extents without combining or splitting dimensions.
    pub fn is_coercion(&self) -> bool {
        self.splices.iter().all(|s| s.remove == 1 && s.insert.len() == 1)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum OpaqueOp {
    Identity,
    Trace(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ErrorMsgPart<T> {
    String(String),
    Value(PrimType, T),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum BasicOp {
    SubExp(SubExp),
    Opaque(OpaqueOp, SubExp),
    ArrayLit(Vec<SubExp>, Type),
    ArrayVal(Vec<PrimValue>, PrimType),
    UnOp(UnOp, SubExp),
    BinOp(BinOp, SubExp, SubExp),
    CmpOp(CmpOp, SubExp, SubExp),
    ConvOp(ConvOp, SubExp),
    Assert(SubExp, Vec<ErrorMsgPart<SubExp>>),
    Index(VName, Slice<SubExp>),
    Update(Safety, VName, Slice<SubExp>, SubExp),
    FlatIndex(VName, FlatSlice<SubExp>),
    FlatUpdate(VName, FlatSlice<SubExp>, VName),
    Concat {
        axis: usize,
        first: VName,
        rest: Vec<VName>,
        length: SubExp,
    },
    Manifest(VName, Vec<usize>),
    Iota {
        length: SubExp,
        start: SubExp,
        stride: SubExp,
        element: IntType,
    },
    /// An empty replication shape copies the operand.
    Replicate(Shape, SubExp),
    Scratch(PrimType, Shape),
    Reshape(VName, NewShape<SubExp>),
    Rearrange(VName, Vec<usize>),
    UpdateAcc(Safety, VName, Vec<SubExp>, Vec<SubExp>),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Case<B> {
    /// None matches any value in this position.
    pub pattern: Vec<Option<PrimValue>>,
    pub body: B,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MatchSort {
    Normal,
    Fallback,
    Equiv,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MatchDec<T> {
    pub returns: Vec<T>,
    pub sort: MatchSort,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LoopForm {
    For {
        index: VName,
        ty: IntType,
        bound: SubExp,
    },
    While(VName),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WithAccInput<R: Rep> {
    pub index_space: Shape,
    pub arrays: Vec<VName>,
    pub combine: Option<(Lambda<R>, Vec<SubExp>)>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Exp<R: Rep> {
    BasicOp(BasicOp),
    Apply {
        function: Name,
        args: Vec<(SubExp, Diet)>,
        returns: Vec<(R::RetType, RetAls)>,
        safety: Safety,
    },
    Match {
        scrutinees: Vec<SubExp>,
        cases: Vec<Case<Body<R>>>,
        default: Body<R>,
        dec: MatchDec<R::BranchType>,
    },
    /// The body returns one next value per parameter, in parameter order.
    Loop {
        params: Vec<(FParam<R>, SubExp)>,
        form: LoopForm,
        body: Body<R>,
    },
    WithAcc(Vec<WithAccInput<R>>, Lambda<R>),
    Op(Box<Op<R>>),
}
