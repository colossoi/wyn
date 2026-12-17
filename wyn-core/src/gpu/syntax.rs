//! Core syntax shared by the GPU and explicit-memory representations.
use super::expressions::{Exp, SubExp};
use super::rep::{Gpu, Rep};
use crate::ast::Span;
use crate::op::primitive::PrimType;
use crate::SymbolId;
use std::collections::BTreeSet;

pub type Name = String;
/// Every binder in a program gets a fresh symbol, including generated block names.
pub type VName = SymbolId;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ext<T> {
    /// Zero-based position in the corresponding result list.
    Ext(usize),
    Free(T),
}

pub type ExtSize = Ext<SubExp>;
pub type Shape<D = SubExp> = Vec<D>;
pub type ExtShape = Shape<ExtSize>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Uniqueness {
    Nonunique,
    Unique,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NoUniqueness;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Space {
    Default,
    Named(Name),
    /// Statically sized private storage.
    Scalar(Shape, PrimType),
}

/// Value types used by basic operations, accumulators and kernel bodies.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum TypeBase<S, U> {
    Prim(PrimType),
    Acc(VName, Shape, Vec<Type>, U),
    Array(PrimType, S, U),
    Mem(Space),
}

pub type Type = TypeBase<Shape, NoUniqueness>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Diet {
    Consume,
    Observe,
    ObservePrim,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Attr {
    Atomic(crate::op::primitive::AtomicOp),
    Name(Name),
    Int(i128),
    Compound(Name, Vec<Attr>),
}

pub type Attrs = BTreeSet<Attr>;
pub type Certs = Vec<VName>;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Provenance {
    pub callers: Vec<Span>,
    pub location: Span,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Param<D> {
    pub attrs: Attrs,
    pub name: VName,
    pub dec: D,
}

pub type FParam<R> = Param<<R as Rep>::FParamInfo>;
pub type LParam<R> = Param<<R as Rep>::LParamInfo>;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PatElem<D> {
    pub name: VName,
    pub dec: D,
}

pub type Pat<D> = Vec<PatElem<D>>;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StmAux<D> {
    pub dec: D,
    pub certs: Certs,
    pub attrs: Attrs,
    pub provenance: Provenance,
}

/// One let-binding. Allocation, control flow, arithmetic and launches have
/// the same statement form and the same rules for naming their results.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Statement<R: Rep> {
    pub pattern: Pat<R::LetDec>,
    pub aux: StmAux<R::ExpDec>,
    pub exp: Exp<R>,
}

pub type Stms<R> = Vec<Statement<R>>;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SubExpRes {
    pub certs: Certs,
    pub value: SubExp,
}

/// Ordinary bodies and kernel bodies differ only in the kind of result.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GBody<R: Rep, Res> {
    pub dec: R::BodyDec,
    pub stms: Stms<R>,
    pub results: Vec<Res>,
}

pub type Body<R> = GBody<R, SubExpRes>;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Lambda<R: Rep> {
    pub params: Vec<LParam<R>>,
    pub return_types: Vec<Type>,
    pub body: Body<R>,
}

/// Sorted zero-based indices. Result aliases include the result itself.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RetAls {
    pub param_aliases: Vec<usize>,
    pub other_aliases: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FunDef<R: Rep> {
    pub entry_point: Option<EntryPoint>,
    pub attrs: Attrs,
    pub name: Name,
    pub return_types: Vec<(R::RetType, RetAls)>,
    pub params: Vec<FParam<R>>,
    pub body: Body<R>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Signedness {
    Unsigned,
    Signed,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ValueType {
    pub signedness: Signedness,
    pub rank: usize,
    pub element: PrimType,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum EntryPointType {
    Opaque(Name),
    Transparent(ValueType),
}

pub type RecordFields = Vec<(Name, EntryPointType)>;
pub type ConstructorPayload = Vec<(EntryPointType, Vec<usize>)>;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum OpaqueType {
    Values(Vec<ValueType>),
    Record(RecordFields),
    Sum(Vec<ValueType>, Vec<(Name, ConstructorPayload)>),
    Array(usize, Name, Vec<ValueType>),
    RecordArray(usize, Name, RecordFields),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EntryParam {
    pub name: Name,
    pub uniqueness: Uniqueness,
    pub ty: EntryPointType,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EntryResult {
    pub uniqueness: Uniqueness,
    pub ty: EntryPointType,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EntryPoint {
    pub name: Name,
    pub params: Vec<EntryParam>,
    pub results: Vec<EntryResult>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Program<R: Rep> {
    pub opaque_types: Vec<(Name, OpaqueType)>,
    pub constants: Stms<R>,
    pub functions: Vec<FunDef<R>>,
}

pub type DeclType = TypeBase<Shape, Uniqueness>;
pub type ExtType = TypeBase<ExtShape, NoUniqueness>;
pub type DeclExtType = TypeBase<ExtShape, Uniqueness>;
pub type GpuProgram = Program<Gpu>;
