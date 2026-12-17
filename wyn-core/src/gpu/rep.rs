//! The representation selects decorations and the operation family throughout a program.
use super::op::HostOp;
use std::fmt::Debug;
use std::hash::Hash;

pub trait Rep: Clone + Debug + Eq + Hash {
    type LetDec: Clone + Debug + Eq + Hash;
    type ExpDec: Clone + Debug + Eq + Hash;
    type BodyDec: Clone + Debug + Eq + Hash;
    type FParamInfo: Clone + Debug + Eq + Hash;
    type LParamInfo: Clone + Debug + Eq + Hash;
    type RetType: Clone + Debug + Eq + Hash;
    type BranchType: Clone + Debug + Eq + Hash;

    /// A pass can reuse this operation family with a decorated representation
    /// for its nested bodies, for example during alias analysis.
    type OpC<R: Rep>: Clone + Debug + Eq + Hash;
}

pub type Op<R> = <R as Rep>::OpC<R>;

/// Scheduled kernels before explicit allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Gpu {}

impl Rep for Gpu {
    type LetDec = super::Type;
    type ExpDec = ();
    type BodyDec = ();
    type FParamInfo = super::DeclType;
    type LParamInfo = super::Type;
    type RetType = super::DeclExtType;
    type BranchType = super::ExtType;
    type OpC<R: Rep> = HostOp<R, super::soac::Soac<R>>;
}
