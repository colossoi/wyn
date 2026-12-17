//! Delay each allocation until the first statement that mentions its block.
use super::walk::{visit_allocation_bodies, Names};
use crate::gpumem::{Exp, GpuMem, GpuMemProgram, MemOp, Statement, Stms};
use std::collections::BTreeMap;

pub(super) fn lower_allocations(program: &mut GpuMemProgram) {
    visit_allocation_bodies(program, lower);
}

fn allocation(stm: &Statement<GpuMem>) -> bool {
    stm.pattern.len() == 1 && matches!(&stm.exp, Exp::Op(op) if matches!(&**op, MemOp::Alloc { .. }))
}

fn lower(stms: &mut Stms<GpuMem>) {
    if !stms.iter().any(allocation) {
        return;
    }

    let mut pending = BTreeMap::new();
    let mut output = Vec::with_capacity(stms.len());
    for stm in stms.drain(..) {
        if allocation(&stm) {
            pending.insert(stm.pattern[0].name.0, stm);
            continue;
        }
        if !pending.is_empty() {
            // All binders are globally fresh, so any occurrence matching a
            // pending block is a free use, even inside a nested lambda.
            let first = output.len();
            stm.names(&mut |v, _| {
                if let Some(alloc) = pending.remove(&v.0) {
                    output.push(alloc);
                }
            });
            // Blocks first used together follow symbol order, like the tail.
            output[first..].sort_unstable_by_key(|alloc| alloc.pattern[0].name.0);
        }
        output.push(stm);
    }
    // Some memory blocks are referenced only by the body result.
    output.extend(pending.into_values());
    *stms = output;
}

#[cfg(test)]
#[path = "lower_allocations_tests.rs"]
mod lower_allocations_tests;
