use super::{BranchTypeMem, FParamMem, HostOp, LParamMem, LetDecMem, MemOp, Rep, RetTypeMem};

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
