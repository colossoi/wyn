//! The representation selects decorations and the operation family throughout a program.
use super::gpu::HostOp;
use super::memory::{BranchTypeMem, FParamMem, LParamMem, LetDecMem, MemOp, RetTypeMem};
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

/// All array bindings have explicit storage. Residual SOACs are gone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuMem {}

impl Rep for GpuMem {
    type LetDec = LetDecMem;
    type ExpDec = ();
    type BodyDec = ();
    type FParamInfo = FParamMem;
    type LParamInfo = LParamMem;
    type RetType = RetTypeMem;
    type BranchType = BranchTypeMem;
    type OpC<R: Rep> = MemOp<HostOp<R>>;
}
