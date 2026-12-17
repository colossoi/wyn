//! Bring allocations and assertions to the front of their own body, so
//! short-circuiting can use their blocks at earlier producers.
use super::analysis::{consumed_in, Analysis};
use super::walk::{used_names, visit_allocation_bodies};
use crate::gpumem::{BasicOp, Exp, GpuMem, GpuMemProgram, MemOp, Statement, Stms};
use std::collections::HashSet;

pub(super) fn lift_allocations(program: &mut GpuMemProgram) {
    let analysis = Analysis::new(program);
    visit_allocation_bodies(program, |stms| lift(stms, &analysis));
}

fn is_root(stm: &Statement<GpuMem>) -> bool {
    matches!(stm.exp, Exp::BasicOp(BasicOp::Assert(..)))
        || matches!(&stm.exp, Exp::Op(op) if matches!(&**op, MemOp::Alloc { .. }))
}

fn lift(stms: &mut Stms<GpuMem>, analysis: &Analysis) {
    if !stms.iter().any(is_root) {
        return;
    }
    let mut needed = HashSet::new();
    let mut consumed = HashSet::new();
    let mut lifted = Vec::new();
    let mut rest = Vec::new();
    while let Some(stm) = stms.pop() {
        let uses = used_names(&stm);
        // A lifted computation that consumes an array must follow all earlier
        // uses of that array, including uses through a different view.
        if !is_root(&stm)
            && !stm.pattern.iter().any(|out| needed.contains(&out.name))
            && !uses.iter().any(|v| consumed.contains(v) || !analysis.aliases(*v).is_disjoint(&consumed))
        {
            rest.push(stm);
            continue;
        }
        for out in &stm.pattern {
            needed.remove(&out.name);
        }
        needed.extend(uses);
        if let Some(first) = stm.pattern.first() {
            consumed.extend(analysis.consumed(first.name));
        } else {
            // Statements with no result have no name in the analysis table.
            for name in consumed_in(std::slice::from_ref(&stm)) {
                consumed.insert(name);
                consumed.extend(analysis.aliases(name));
            }
        }
        lifted.push(stm);
    }
    stms.extend(lifted.into_iter().rev());
    stms.extend(rest.into_iter().rev());
}

#[cfg(test)]
#[path = "lift_allocations_tests.rs"]
mod lift_allocations_tests;
