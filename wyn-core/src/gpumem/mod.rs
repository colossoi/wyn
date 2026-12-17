//! Explicit memory representation of the scheduled program.
//!
//! [`optimize`] transforms a typed, explicitly allocated [`GpuMemProgram`].
pub(crate) mod allocations;
mod expressions;
mod gpu;
mod memory;
mod module;
mod passes;
mod rep;
mod syntax;
mod to_ssa;

pub use expressions::{
    BasicOp, Case, DimIndex, DimSplice, ErrorMsgPart, Exp, FlatDimIndex, FlatSlice, LoopForm, MatchDec,
    MatchSort, NewShape, OpaqueOp, PrimExp, Slice, SubExp, WithAccInput,
};
pub use gpu::{
    BlockSize, Commutativity, HistOp, HostOp, KernelBody, KernelGrid, KernelResult, NumBlocks,
    ResultManifest, SegBinOp, SegLevel, SegOp, SegSpace, SegVirt, SizeClass, SizeOp,
};
pub use memory::{
    ArrayIn, BodyReturns, BranchTypeMem, ExpReturns, ExtLmad, FParamMem, FunReturns, IndexExp, LParamMem,
    LetDecMem, Lmad, LmadDim, MemBind, MemBound, MemInfo, MemOp, MemReturn, RetTypeMem,
};
pub use passes::{optimize, ExpansionError};
pub use rep::{GpuMem, Op, Rep};
pub use syntax::{
    Attr, Attrs, Body, Certs, ConstructorPayload, Diet, EntryParam, EntryPoint, EntryPointType,
    EntryResult, Ext, ExtShape, ExtSize, FParam, FunDef, GBody, GpuMemProgram, LParam, Lambda, Name,
    NoUniqueness, OpaqueType, Param, Pat, PatElem, Program, Provenance, RecordFields, RetAls, Shape,
    Signedness, Space, Statement, StmAux, Stms, SubExpRes, Type, TypeBase, Uniqueness, VName, ValueType,
};

pub(crate) use module::{EntryInterface, EntryMetadata, Output, SourceOutput, Stage};
pub use module::{Module, PlanError};

/// Optimize the physical program before emitting target-specific SSA.
pub fn to_ssa(
    mut module: Module,
    target: crate::CodegenTarget,
) -> Result<crate::ssa::stage::Elaborated, PlanError> {
    module.validate()?;
    module.program = passes::optimize_with_types(module.program, &mut module.types)?;
    // Expansion can lift an allocation outside its only typed use. Preserve
    // the element type for backends that require typed storage bindings.
    passes::visit_bodies(&mut module.program, |stms, _| {
        for p in stms.iter().flat_map(|s| &s.pattern) {
            if let MemInfo::MemArray { memory, element, .. } = &p.dec {
                let ty = module
                    .types
                    .get(&p.name)
                    .map(|t| crate::types::rectangular_axes(t).1.clone())
                    .unwrap_or_else(|| to_ssa::primitive::ty(*element));
                module.types.entry(memory.block).or_insert(ty);
            }
        }
        for s in stms {
            if let Exp::Loop { params, .. } = &s.exp {
                for (p, seed) in params {
                    if let (MemInfo::MemMem(_), SubExp::Var(block)) = (&p.dec, seed) {
                        if let Some(ty) = module.types.get(&p.name).cloned() {
                            module.types.entry(*block).or_insert(ty);
                        }
                    }
                }
            }
        }
    });
    to_ssa::lower(module, target)
}
