//! Explicit memory representation of the scheduled program.
//!
//! [`optimize`] transforms a typed, explicitly allocated [`GpuMemProgram`].
mod allocate;
pub use allocate::explicit_allocations;
pub(crate) mod allocations;
mod memory;
mod module;
mod passes;
mod rep;
mod to_ssa;

pub use crate::gpu::*;
pub(crate) use crate::gpu::{EntryInterface, Output, SourceOutput, Stage};
pub type Module = crate::gpu::Module<GpuMem>;
pub type GpuMemProgram = Program<GpuMem>;
pub use memory::{
    ArrayIn, BodyReturns, BranchTypeMem, ExpReturns, ExtLmad, FParamMem, FunReturns, IndexExp, LParamMem,
    LetDecMem, Lmad, LmadDim, MemBind, MemBound, MemInfo, MemOp, MemReturn, RetTypeMem,
};
pub use module::PlanError;
pub use passes::{optimize, ExpansionError};
pub use rep::GpuMem;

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
