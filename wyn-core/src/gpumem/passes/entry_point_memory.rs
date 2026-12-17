//! Bypass result copies whose source already has the required physical layout.
use super::rename;
use crate::gpumem::{ArrayIn, BasicOp, Exp, GpuMem, GpuMemProgram, MemInfo, Statement, SubExp, VName};
use std::collections::HashMap;

/// Only top-level let bindings are candidates. Reusing a parameter's block
/// could introduce a new alias between the caller's inputs and outputs.
fn arrays(stms: &[Statement<GpuMem>]) -> HashMap<VName, (&ArrayIn, Option<VName>)> {
    let mut bindings = HashMap::new();
    for stm in stms {
        let source = match &stm.exp {
            Exp::BasicOp(BasicOp::Manifest(name, _)) => Some(*name),
            _ => None,
        };
        for field in &stm.pattern {
            if let MemInfo::MemArray { memory, .. } = &field.dec {
                bindings.entry(field.name).or_insert((memory, source));
            }
        }
    }
    bindings
}

pub(super) fn entry_point_memory(program: &mut GpuMemProgram) {
    let constants = arrays(&program.constants);
    for function in &mut program.functions {
        let body = &mut function.body;
        let local = arrays(&body.stms);
        let binding = |name| constants.get(&name).or_else(|| local.get(&name)).copied();
        let mut substitutions = HashMap::new();
        for result in &body.results {
            let SubExp::Var(copy) = result.value else { continue };
            let Some((dst, Some(source))) = binding(copy) else {
                continue;
            };
            let Some((src, _)) = binding(source) else { continue };
            if src.lmad == dst.lmad {
                // Compose substitutions in result order. Multiple return
                // values can refer to the same existential block.
                substitutions.entry(copy).or_insert(source);
                substitutions.entry(dst.block).or_insert(src.block);
            }
        }

        // The existential memory result can precede the array in the result
        // list. Substitute both together and leave dead bindings to Simplify.
        rename(&mut body.results, |v| substitutions.get(&v).copied().unwrap_or(v));
    }
}

#[cfg(test)]
#[path = "entry_point_memory_tests.rs"]
mod entry_point_memory_tests;
