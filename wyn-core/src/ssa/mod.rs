//! SSA-based intermediate representation for the Wyn compiler.
//!
//! Egglog emits scheduled blocks into SSA. This layer optimizes and places
//! pure instructions, prunes unreachable definitions, and validates the
//! program for the SPIR-V and WGSL backends.
//!
//! ## Submodules
//!
//! - `ir`: Generic SSA representation and structural transformations.
//! - `types`: Wyn-specific `InstKind`, `Program`, and the
//!   concrete `FuncBody = Function<InstKind, Type>` instantiation.
//! - `builder`: `FuncBuilder` used by `egglog::to_ssa`.
//! - `reachability`: whole-module function definition pruning.
//! - `backend_validation`: Concrete type representation checks for backend emission.
//! - `layout`: Type byte-size helpers for SPIR-V memory operations.
//! - `print`: Debug formatter for SSA bodies.

pub mod addressable_constants;
pub(crate) mod array_copy;
pub mod backend_validation;
pub mod builder;
mod constant_folding;
mod dataflow;
mod destinations;
mod if_conversion;
pub mod ir;
pub mod layout;
mod local_storage;
mod optimize;
mod ownership;
pub mod print;
pub mod reachability;
pub(crate) mod storage;
pub(crate) mod storage_function_variants;
mod texture_sampling;
pub mod types;
pub mod uses;

use crate::err_spirv;
use crate::error;
use crate::timing;
use crate::CodegenTarget;
pub use addressable_constants::promote_addressable_constants;
pub use optimize::optimize;
pub use reachability::filter_reachable;
pub use types::{context, stage, Program};
pub use uses::{eliminate_dead_pure_instructions, UseSite, ValueUses};

/// Assign every reachable floating expression to a concrete SSA block.
pub fn place_floating(mut program: stage::Optimized) -> error::Result<stage::Placed> {
    for body in program
        .functions
        .iter_mut()
        .map(|function| &mut function.body)
        .chain(program.entry_points.iter_mut().map(|entry| &mut entry.body))
    {
        ir::schedule_floating(&mut body.inner)
            .map_err(|error| error::CompilerError::Internal(error.to_string()))?;
    }
    Ok(program.retag())
}

fn simplify_values(program: &mut stage::Reachable) {
    for body in program
        .functions
        .iter_mut()
        .map(|function| &mut function.body)
        .chain(program.entry_points.iter_mut().map(|entry| &mut entry.body))
    {
        eliminate_dead_pure_instructions(body);
        if_conversion::run(body);
        constant_folding::fold(body);
        eliminate_dead_pure_instructions(body);
        ir::eliminate_single_input_params(&mut body.inner);
    }
}

/// Validate reachable SSA for SPIR-V and record that proof in its
/// top-level type.
pub fn prepare_spirv(mut program: stage::Reachable) -> error::Result<stage::SpirvReady> {
    if program.global_context.target == CodegenTarget::Wgsl {
        return Err(err_spirv!(
            "SSA was scheduled for WGSL and cannot be lowered as SPIR-V"
        ));
    }
    timing::time("ssa / simplify values", || simplify_values(&mut program));
    timing::time("ssa / local storage", || local_storage::apply(&mut program))?;
    timing::time("ssa / texture sampling", || {
        texture_sampling::publish_texture_sampling(&mut program)
    });
    timing::time("ssa / validate types", || {
        backend_validation::verify_no_abstract_types(&program)
    })?;
    destinations::verify(&program)?;
    Ok(program.retag())
}

/// Validate reachable SSA for WGSL and record that proof in its
/// top-level type.
pub fn prepare_wgsl(mut program: stage::Reachable) -> error::Result<stage::WgslReady> {
    if program.global_context.target == CodegenTarget::Spirv {
        return Err(err_spirv!(
            "SSA was scheduled for SPIR-V and cannot be lowered as WGSL"
        ));
    }
    promote_addressable_constants(&mut program);
    simplify_values(&mut program);
    local_storage::apply(&mut program)?;
    texture_sampling::publish_texture_sampling(&mut program);
    backend_validation::verify_no_abstract_types(&program)?;
    destinations::verify(&program)?;
    Ok(program.retag())
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) mod test_support;
