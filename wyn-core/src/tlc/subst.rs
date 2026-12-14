//! Shadow-correct symbol substitution over TLC terms.
//!
//! One traversal ([`substitute_with`]) handles binder shadowing for `Let`,
//! `Lambda`, and `Loop` exactly once. Passes supply what a matched `Var(old)`
//! occurrence becomes instead of re-rolling the recursion; symbol renaming is
//! the common specialization below.

use super::{LoopKind, Payload, Term, TermIdSource, TermKind, VarRef};
use crate::SymbolId;

/// Shadow-correct substitution traversal. `make_replacement` receives the
/// matched variable occurrence, allowing callers to preserve its type/span or
/// replace it with arbitrary syntax. Shadowing by `Let`, `Lambda`, and `Loop`
/// binders is handled here once.
pub(crate) fn substitute_with<C, S, F>(
    mut term: Term<C, S>,
    old: SymbolId,
    make_replacement: &mut F,
    term_ids: &mut TermIdSource,
) -> Term<C, S>
where
    C: Payload,
    S: Payload,
    F: FnMut(Term<C, S>, &mut TermIdSource) -> Term<C, S>,
{
    substitute_sizes(&mut term, old, || {
        make_replacement(
            super::synthetic_atom_var_term(VarRef::Symbol(old), crate::types::i32()),
            term_ids,
        )
    });
    match term.kind {
        TermKind::Var(VarRef::Symbol(sym)) if sym == old => make_replacement(term, term_ids),
        TermKind::Lambda(lam) if lam.params.iter().any(|(param, _)| *param == old) => Term {
            kind: TermKind::Lambda(lam),
            ..term
        },
        TermKind::Body(mut body) => {
            let mut shadowed = false;
            crate::map_in_place(&mut body.statements, |mut stmt| {
                if !shadowed {
                    stmt.operation = substitute_with(stmt.operation, old, make_replacement, term_ids);
                    shadowed = stmt.outputs.iter().any(|(name, _)| *name == old);
                }
                stmt
            });
            if !shadowed {
                crate::map_in_place(&mut body.results, |value| {
                    substitute_with(value, old, make_replacement, term_ids)
                });
            }
            Term::fresh(term_ids, term.ty, term.span, TermKind::Body(body))
        }
        TermKind::Let {
            name,
            name_ty,
            rhs,
            body,
        } => {
            let rhs = substitute_with(*rhs, old, make_replacement, term_ids);
            let body =
                if name == old { *body } else { substitute_with(*body, old, make_replacement, term_ids) };
            Term::fresh(
                term_ids,
                term.ty,
                term.span,
                TermKind::Let {
                    name,
                    name_ty,
                    rhs: Box::new(rhs),
                    body: Box::new(body),
                },
            )
        }
        TermKind::Loop {
            loop_var,
            loop_var_ty,
            init,
            init_bindings,
            kind,
            body,
        } => {
            let init = substitute_with(*init, old, make_replacement, term_ids);
            let init_binding_shadows = init_bindings.iter().any(|(sym, _, _)| *sym == old);
            let init_bindings = init_bindings
                .into_iter()
                .map(|(sym, ty, extraction)| {
                    if init_binding_shadows {
                        (sym, ty, extraction)
                    } else {
                        (
                            sym,
                            ty,
                            substitute_with(extraction, old, make_replacement, term_ids),
                        )
                    }
                })
                .collect();
            let (kind, kind_shadows) = substitute_loop_kind_core(kind, old, make_replacement, term_ids);
            let body = if loop_var == old || init_binding_shadows || kind_shadows {
                *body
            } else {
                substitute_with(*body, old, make_replacement, term_ids)
            };
            Term::fresh(
                term_ids,
                term.ty,
                term.span,
                TermKind::Loop {
                    loop_var,
                    loop_var_ty,
                    init: Box::new(init),
                    init_bindings,
                    kind,
                    body: Box::new(body),
                },
            )
        }
        other => {
            let fresh_id = term_ids.next_id();
            Term { kind: other, ..term }.map_children(fresh_id, &mut |child| {
                substitute_with(child, old, make_replacement, term_ids)
            })
        }
    }
}

fn substitute_loop_kind_core<C, S, F>(
    kind: LoopKind<C, S>,
    old: SymbolId,
    make_replacement: &mut F,
    term_ids: &mut TermIdSource,
) -> (LoopKind<C, S>, bool)
where
    C: Payload,
    S: Payload,
    F: FnMut(Term<C, S>, &mut TermIdSource) -> Term<C, S>,
{
    match kind {
        LoopKind::For { var, var_ty, iter } => (
            LoopKind::For {
                var,
                var_ty,
                iter: Box::new(substitute_with(*iter, old, make_replacement, term_ids)),
            },
            var == old,
        ),
        LoopKind::ForRange { var, var_ty, bound } => (
            LoopKind::ForRange {
                var,
                var_ty,
                bound: Box::new(substitute_with(*bound, old, make_replacement, term_ids)),
            },
            var == old,
        ),
        LoopKind::While { cond } => (
            LoopKind::While {
                cond: Box::new(substitute_with(*cond, old, make_replacement, term_ids)),
            },
            false,
        ),
    }
}

// Normalized size operands have the same lexical scope as scalar variables.
// Only invoke the replacement when the node actually names the old size.
pub(super) fn substitute_sizes<C: Payload, S: Payload>(
    term: &mut Term<C, S>,
    old: SymbolId,
    replacement: impl FnOnce() -> Term<C, S>,
) {
    use super::Dimension;
    use crate::types::{Type, TypeName};
    // Output types are scoped over the complete pattern, including sizes
    // the operation returns alongside its arrays.
    if matches!(&term.kind,TermKind::Lambda(lam) if lam.params.iter().any(|(n,_)| *n==old)) {
        return;
    }
    let mut used = false;
    if let TermKind::Body(body) = &term.kind {
        for (name, ty) in body.statements.iter().flat_map(|s| &s.outputs) {
            if *name == old {
                return;
            }
            used |= Dimension::outer(ty) == Some(Dimension::Scalar(old));
        }
    }
    term.size_uses(|n| used |= n == old);
    if !used {
        return;
    }
    let (new, size) = match replacement().kind {
        TermKind::Var(VarRef::Symbol(n)) => (Dimension::Scalar(n), TypeName::SizeValue(n)),
        TermKind::IntLit(s) => {
            let n = s.parse::<i32>().expect("normalized scalar dimension");
            (
                Dimension::Constant(n),
                TypeName::Size(n.try_into().expect("array length")),
            )
        }
        _ => panic!("size substitution requires a scalar atom"),
    };
    fn rewrite(ty: &mut Type, old: SymbolId, size: &TypeName) {
        if let Type::Constructed(name, args) = ty {
            if *name == TypeName::SizeValue(old) {
                *name = size.clone();
            }
            for arg in args {
                rewrite(arg, old, size);
            }
        }
    }
    term.rewrite_node_types(&mut |ty| {
        let mut ty = ty.clone();
        rewrite(&mut ty, old, &size);
        ty
    });
    if let TermKind::Soac(op) = &mut term.kind {
        if let Some((width, _)) = op.linear_domain_mut() {
            if *width == Dimension::Scalar(old) {
                *width = new;
            }
        }
    }
}
