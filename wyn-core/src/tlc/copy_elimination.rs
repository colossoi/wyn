//! Reuse a fresh array when its only use is a copy in the same body.
use super::{Term, TermKind, VarRef};
use crate::types::{is_copy, TypeExt};
use crate::{LookupMap, LookupSet, SymbolId, SymbolTable};

pub(super) fn run(term: &mut Term, symbols: &SymbolTable) {
    visit(term, symbols, &mut LookupMap::new());
}

fn visit(term: &mut Term, symbols: &SymbolTable, uses: &mut LookupMap<SymbolId, usize>) {
    if let TermKind::Var(VarRef::Symbol(name)) = term.kind {
        *uses.entry(name).or_default() += 1;
        return;
    }
    term.for_each_child_mut(&mut |child| visit(child, symbols, uses));
    let TermKind::Body(body) = &mut term.kind else {
        return;
    };
    // All uses of a local binder, including captures and body results, have now been visited.
    let mut copies = LookupMap::new();
    for stmt in &body.statements {
        let (TermKind::Copy(input), [(dest, ty)]) = (&stmt.operation.kind, stmt.outputs.as_slice()) else {
            continue;
        };
        let TermKind::Var(VarRef::Symbol(src)) = input.kind else {
            continue;
        };
        if uses.get(&src) == Some(&1) && ty.array_rank() == Some(1) && ty.elem_type().is_some_and(is_copy) {
            copies.insert(src, (*dest, ty.clone(), stmt.operation.id));
        }
    }
    if copies.is_empty() {
        return;
    }
    let mut removed = LookupSet::new();
    for stmt in &mut body.statements {
        if !stmt.operation.allocates_fresh_outer(symbols) {
            continue;
        }
        for (name, ty) in &mut stmt.outputs {
            while let Some((dest, copy_ty, id)) = copies.remove(name) {
                if *ty != copy_ty {
                    break;
                }
                *name = dest;
                removed.insert(id);
            }
        }
    }
    body.statements.retain(|stmt| !removed.contains(&stmt.operation.id));
}
