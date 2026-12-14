//! Drop unused pure producers and reuse fresh arrays whose only use is a copy.
use super::{callback_safety::SafetyAnalysis, Term, TermKind, VarRef};
use crate::types::{is_copy, TypeExt};
use crate::{LookupMap, LookupSet, SymbolId, SymbolTable};

pub(super) fn run(term: &mut Term, symbols: &SymbolTable) {
    visit(term, symbols, &mut LookupMap::new());
}

fn visit(term: &mut Term, symbols: &SymbolTable, uses: &mut LookupMap<SymbolId, usize>) {
    term.size_uses(|n| {
        uses.entry(n).or_insert(1);
    });
    if let TermKind::Var(VarRef::Symbol(name)) = term.kind {
        *uses.entry(name).or_default() += 1;
        return;
    }
    let TermKind::Body(body) = &mut term.kind else {
        term.for_each_child_mut(&mut |child| visit(child, symbols, uses));
        return;
    };
    for result in &mut body.results {
        visit(result, symbols, uses);
    }
    // Count only retained uses so an entire chain can disappear in one pass.
    let mut removed = LookupSet::new();
    let mut safety = SafetyAnalysis::default();
    for stmt in body.statements.iter_mut().rev() {
        if stmt.outputs.iter().all(|(name, _)| !uses.contains_key(name))
            && safety.discardable(&stmt.operation)
        {
            removed.insert(stmt.operation.id);
        } else {
            prune_branch_results(stmt, uses);
            visit(&mut stmt.operation, symbols, uses);
        }
    }

    // All uses of a local binder, including captures and body results, have now been visited.
    let mut copies = LookupMap::new();
    for stmt in &body.statements {
        if removed.contains(&stmt.operation.id) {
            continue;
        }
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
    if copies.is_empty() && removed.is_empty() {
        return;
    }
    for stmt in &mut body.statements {
        if copies.is_empty() {
            break;
        }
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

// Project both branches before counting their uses, so a live size need
// not keep the array or its producer alive.
fn prune_branch_results(stmt: &mut super::Statement, uses: &LookupMap<SymbolId, usize>) {
    let TermKind::If {
        then_branch,
        else_branch,
        ..
    } = &mut stmt.operation.kind
    else {
        return;
    };
    if stmt.outputs.len() < 2 {
        return;
    }
    let keep: Vec<_> = stmt.outputs.iter().map(|(v, _)| uses.contains_key(v)).collect();
    if keep.iter().all(|k| *k) || !keep.contains(&true) {
        return;
    }
    for branch in [then_branch, else_branch] {
        let TermKind::Body(body) = &mut branch.kind else {
            unreachable!()
        };
        let mut mask = keep.iter();
        body.results.retain(|_| *mask.next().unwrap());
        branch.ty = super::soa::result_type(&body.results);
    }
    let mut mask = keep.iter();
    stmt.outputs.retain(|_| *mask.next().unwrap());
    stmt.operation.ty = super::soa::output_type(&stmt.outputs);
}
