//! GPUMem optimization order after explicit allocation.
mod analysis;
mod array_short_circuiting;
mod cse;
mod double_buffer;
mod entry_point_memory;
mod expand_allocations;
mod explicit_allocations;
pub(super) mod layout;
mod lift_allocations;
mod lower_allocations;
mod memory_block_merging;
mod simplify;
mod walk;

use super::GpuMemProgram;
pub use expand_allocations::ExpansionError;
pub(super) use walk::{emit_prim_with, visit_bodies};
use walk::{rename, used_names, visit_kernel_bodies, Fresh};

/// Optimize an explicitly allocated program. Each pass preserves the
/// GPUMem representation, including unique names and result positions.
pub fn optimize(program: GpuMemProgram) -> Result<GpuMemProgram, ExpansionError> {
    optimize_with_types(program, &mut Default::default())
}

// A name remains reserved even after its defining statement disappears.
// The target type and entry interface can still refer to it.
pub(super) fn optimize_with_types(
    mut program: GpuMemProgram,
    types: &mut crate::LookupMap<super::VName, crate::types::Type>,
) -> Result<GpuMemProgram, ExpansionError> {
    let mut fresh = Fresh::new(&program);
    fresh.reserve(types.keys().copied());
    fresh.types = std::mem::take(types);
    simplify::run_pass(&mut program, &mut fresh);
    cse::cse(&mut program);
    simplify::run_pass(&mut program, &mut fresh);
    entry_point_memory::entry_point_memory(&mut program);
    double_buffer::run_pass(&mut program, &mut fresh);
    simplify::run_pass(&mut program, &mut fresh);
    cse::cse(&mut program);
    lift_allocations::lift_allocations(&mut program);
    simplify::run_pass(&mut program, &mut fresh);
    array_short_circuiting::array_short_circuiting(&mut program);
    simplify::run_pass(&mut program, &mut fresh);
    cse::cse(&mut program);
    simplify::run_pass(&mut program, &mut fresh);
    lower_allocations::lower_allocations(&mut program);
    cse::cse(&mut program);
    simplify::run_pass(&mut program, &mut fresh);
    memory_block_merging::run_pass(&mut program, &mut fresh);
    simplify::run_pass(&mut program, &mut fresh);
    expand_allocations::run_pass(&mut program, &mut fresh)?;
    simplify::run_pass(&mut program, &mut fresh);
    *types = fresh.types;
    Ok(program)
}

pub(crate) use layout::alias as alias_source;
