//! Early source-level ownership validation.
//!
//! This pass runs before simplification and inlining can erase the call
//! boundaries that carry source `*T` contracts. It does not rewrite TLC.

use super::analysis::{alias_target_of, analyze, owner_display_name, AnalysisState, Origin, OwnerId};
use crate::ast::TypeName;
use crate::builtins::catalog;
use crate::error;
use crate::error::CompilerError;
use crate::tlc;
use crate::tlc::data::Empty;
use crate::tlc::run::{Transformed, UnpinnedPolymorphic};
use crate::tlc::Producer;
use crate::tlc::{
    var_term_builtin_id, ArrayExpr, Family, LoopKind, Program, SoacBody, SoacOp, Term, TermId, TermKind,
    VarRef,
};
use crate::LookupSet;
use polytype::Type;

#[derive(Debug, Clone, Copy)]
pub enum OwnershipValidatedTag {}
pub type OwnershipValidated =
    tlc::Program<OwnershipValidatedTag, UnpinnedPolymorphic, tlc::context::TransformedGlobal>;

pub fn validate_ownership(program: Transformed) -> error::Result<OwnershipValidated> {
    check(&program)?;
    Ok(program.retag())
}

/// Validate source ownership while the unified root still contains its
/// graphics orchestration calls and before partial evaluation can erase
/// source-level consumption boundaries.
pub fn check(program: &Transformed) -> error::Result<()> {
    let model = analyze(program).map_err(|error| CompilerError::Internal(error.to_string()))?;
    if let Some(err) = check_shade_target_capture(program, &model) {
        return Err(err);
    }
    if let Some(err) = check_pipeline_use_after_move(program, &model) {
        return Err(err);
    }
    if let Some(err) = check_linear_rasters(program, &model) {
        return Err(err);
    }
    if let Some(err) = check_use_after_move(program, &model) {
        return Err(err);
    }
    if let Some(err) = check_linear_image_results(program, &model) {
        return Err(err);
    }
    Ok(())
}

/// Walk the model for any owner that is killed at a term while still
/// being in that term's `live_out` — i.e., a successor still reads it.
/// Returns the first such violation as a CompilerError; later
/// violations are not reported in this pass (one diagnostic per
/// compile is consistent with how the rest of the pipeline reports).
fn check_use_after_move<Tag, F: Family, GlobalContext>(
    program: &Program<Tag, F, GlobalContext>,
    model: &AnalysisState,
) -> Option<CompilerError> {
    use CompilerError;
    if let Some((msg, span)) = model.build_errors.first() {
        return Some(CompilerError::AliasError(msg.clone(), *span));
    }
    let mut violations: Vec<(TermId, OwnerId)> = model
        .kills
        .iter()
        .flat_map(|(id, killed)| {
            let live = model.live_out.get(id);
            killed.iter().filter(move |o| live.map_or(false, |s| s.contains(o))).map(move |o| (*id, *o))
        })
        .collect();
    violations.sort_by_key(|(id, _)| id.0);
    let (term_id, owner) = violations.into_iter().next()?;
    let span = model.term_spans.get(&term_id).copied();
    let var_name = owner_display_name(model, &program.symbols, owner);
    Some(CompilerError::AliasError(
        format!("use of moved value `{}`", var_name),
        span,
    ))
}

fn check_shade_target_capture<Tag, F: Family, GlobalContext>(
    program: &Program<Tag, F, GlobalContext>,
    model: &AnalysisState,
) -> Option<CompilerError> {
    for def in &program.defs {
        if let Some(error) = check_shade_target_capture_in_term(&def.body, program, model) {
            return Some(error);
        }
    }
    None
}

fn check_shade_target_capture_in_term<Tag, F: Family, GlobalContext>(
    term: &Term<F::ClosureData, F::SoacBodyData>,
    program: &Program<Tag, F, GlobalContext>,
    model: &AnalysisState,
) -> Option<CompilerError> {
    if let TermKind::Produce {
        destination: _,
        operation: Producer::Call { func, args },
    } = &term.kind
    {
        let builtin = var_term_builtin_id(func, &program.symbols);
        let shade = catalog().lookup_by_surface_name("shade").map(|entry| entry.id);
        let shade_with = catalog().lookup_by_surface_name("shade_with").map(|entry| entry.id);
        let target_index = if builtin == shade {
            Some(0)
        } else if builtin == shade_with {
            Some(1)
        } else {
            None
        };
        if let Some(target_index) = target_index {
            let target = args.get(target_index)?;
            let callback = args.last()?;
            if let Some(owner) = alias_target_of(target, model, &program.symbols) {
                let callback_body = match &callback.kind {
                    TermKind::Lambda(lambda) => Some(lambda.body.as_ref()),
                    TermKind::Var(VarRef::Symbol(symbol)) => program
                        .defs
                        .iter()
                        .find(|definition| definition.name == *symbol)
                        .map(|definition| &definition.body),
                    _ => None,
                };
                if callback_body.is_some_and(|body| term_tree_reads_owner(body, owner, model)) {
                    let name = owner_display_name(model, &program.symbols, owner);
                    return Some(CompilerError::AliasError(
                        format!("fragment callback reads render target `{name}` while `shade` consumes it"),
                        Some(term.span),
                    ));
                }
            }
        }
    }

    let mut error = None;
    term.for_each_child(&mut |child| {
        if error.is_none() {
            error = check_shade_target_capture_in_term(child, program, model);
        }
    });
    error
}

fn term_tree_reads_owner<C: tlc::Payload, S: tlc::Payload>(
    term: &Term<C, S>,
    owner: OwnerId,
    model: &AnalysisState,
) -> bool {
    if model.uses.get(&term.id).is_some_and(|owners| owners.contains(&owner)) {
        return true;
    }
    let mut reads = false;
    term.for_each_child(&mut |child| {
        if !reads {
            reads = term_tree_reads_owner(child, owner, model);
        }
    });
    reads
}

fn check_pipeline_use_after_move<Tag, F: Family, GlobalContext>(
    program: &Program<Tag, F, GlobalContext>,
    model: &AnalysisState,
) -> Option<CompilerError> {
    let mut violations: Vec<(TermId, OwnerId)> = model
        .kills
        .iter()
        .flat_map(|(id, killed)| {
            let live = model.live_out.get(id);
            killed
                .iter()
                .filter(move |owner| {
                    (model.raster_owners.contains(owner) || model.render_target_owners.contains(owner))
                        && live.map_or(false, |owners| owners.contains(owner))
                })
                .map(move |owner| (*id, *owner))
        })
        .collect();
    violations.sort_by_key(|(id, _)| id.0);
    let (term_id, owner) = violations.into_iter().next()?;
    let span = model.term_spans.get(&term_id).copied();
    let var_name = owner_display_name(model, &program.symbols, owner);
    Some(CompilerError::AliasError(
        format!("use of moved value `{var_name}`"),
        span,
    ))
}

fn check_linear_rasters<Tag, F: Family, GlobalContext>(
    program: &Program<Tag, F, GlobalContext>,
    model: &AnalysisState,
) -> Option<CompilerError> {
    let mut unconsumed = model
        .raster_owners
        .iter()
        .copied()
        .filter(|owner| !model.escaped_raster_owners.contains(owner))
        .filter(|owner| !model.kills.values().any(|killed| killed.contains(owner)))
        .collect::<Vec<_>>();
    unconsumed.sort();
    let owner = unconsumed.into_iter().next()?;
    let var_name = owner_display_name(model, &program.symbols, owner);
    let span = model
        .defs
        .iter()
        .find(|(_, owners)| owners.contains(&owner))
        .and_then(|(term, _)| model.term_spans.get(term))
        .copied();
    Some(CompilerError::AliasError(
        format!("raster value `{var_name}` must be consumed exactly once by `shade` or `shade_with`"),
        span,
    ))
}

fn check_linear_image_results(program: &Transformed, model: &AnalysisState) -> Option<CompilerError> {
    for def in &program.defs {
        if let Some(err) =
            check_linear_image_results_in_term(&def.body, program, model, LinearImageUseContext::Used)
        {
            return Some(err);
        }
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LinearImageUseContext {
    Used,
    Discarded,
}

fn is_image_with_app(term: &Term<Empty, Empty>, program: &Transformed) -> bool {
    match &term.kind {
        TermKind::Produce {
            destination,
            operation: Producer::Call { func, args },
        } if args.len() == 3 => {
            var_term_builtin_id(func, &program.symbols) == Some(catalog().known().image_with)
        }
        _ => false,
    }
}

fn is_image_load_app(term: &Term<Empty, Empty>, program: &Transformed) -> bool {
    match &term.kind {
        TermKind::Produce {
            destination,
            operation: Producer::Call { func, args },
        } if args.len() == 2 => {
            var_term_builtin_id(func, &program.symbols) == Some(catalog().known().image_load)
        }
        _ => false,
    }
}

fn image_update_drop_error(term: &Term<Empty, Empty>, model: &AnalysisState) -> CompilerError {
    CompilerError::AliasError(
        "linear storage-image update result must be threaded to another update, observed, returned, or used as the unit entry tail"
            .to_string(),
        model.term_spans.get(&term.id).copied().or(Some(term.span)),
    )
}

fn check_linear_image_results_in_term(
    term: &Term<Empty, Empty>,
    program: &Transformed,
    model: &AnalysisState,
    context: LinearImageUseContext,
) -> Option<CompilerError> {
    if is_image_with_app(term, program) && context == LinearImageUseContext::Discarded {
        return Some(image_update_drop_error(term, model));
    }

    if let TermKind::Let {
        name_ty, rhs, body, ..
    } = &term.kind
    {
        if matches!(name_ty, Type::Constructed(TypeName::StorageTexture, _)) {
            let introduced: LookupSet<OwnerId> = model
                .defs
                .get(&term.id)
                .into_iter()
                .flatten()
                .copied()
                .filter(|owner| model.origin(*owner) == Some(Origin::Fresh))
                .collect();
            if !introduced.is_empty() && !linear_image_owner_is_threaded(body, &introduced, model) {
                let span = model.term_spans.get(&rhs.id).copied().or(Some(rhs.span));
                return Some(CompilerError::AliasError(
                    "linear storage-image update result must be threaded to another update, observed, returned, or used as the unit entry tail"
                        .to_string(),
                    span,
                ));
            }
        }
    }

    match &term.kind {
        TermKind::Let {
            name_ty, rhs, body, ..
        } => {
            let rhs_context = if matches!(name_ty, Type::Constructed(TypeName::StorageTexture, _)) {
                LinearImageUseContext::Used
            } else {
                LinearImageUseContext::Discarded
            };
            check_linear_image_results_in_term(rhs, program, model, rhs_context)
                .or_else(|| check_linear_image_results_in_term(body, program, model, context))
        }
        TermKind::Lambda(lam) => {
            check_linear_image_results_in_term(&lam.body, program, model, LinearImageUseContext::Used)
        }
        TermKind::If {
            cond,
            then_branch,
            else_branch,
        }
        | TermKind::Produce {
            operation:
                Producer::Branch {
                    cond,
                    then_branch,
                    else_branch,
                },
            ..
        } => check_linear_image_results_in_term(cond, program, model, LinearImageUseContext::Discarded)
            .or_else(|| check_linear_image_results_in_term(then_branch, program, model, context))
            .or_else(|| check_linear_image_results_in_term(else_branch, program, model, context)),
        TermKind::Loop {
            init,
            init_bindings,
            kind,
            body,
            ..
        } => {
            let init_err =
                check_linear_image_results_in_term(init, program, model, LinearImageUseContext::Used);
            if init_err.is_some() {
                return init_err;
            }
            for (_, _, extract) in init_bindings {
                if let Some(err) =
                    check_linear_image_results_in_term(extract, program, model, LinearImageUseContext::Used)
                {
                    return Some(err);
                }
            }
            let kind_err = match kind {
                LoopKind::For { iter, .. } => check_linear_image_results_in_term(
                    iter,
                    program,
                    model,
                    LinearImageUseContext::Discarded,
                ),
                LoopKind::ForRange { bound, .. } => check_linear_image_results_in_term(
                    bound,
                    program,
                    model,
                    LinearImageUseContext::Discarded,
                ),
                LoopKind::While { cond } => check_linear_image_results_in_term(
                    cond,
                    program,
                    model,
                    LinearImageUseContext::Discarded,
                ),
            };
            kind_err.or_else(|| {
                check_linear_image_results_in_term(body, program, model, LinearImageUseContext::Used)
            })
        }
        TermKind::Produce {
            destination: _,
            operation: Producer::Call { func, args },
        } => {
            if let Some(err) =
                check_linear_image_results_in_term(func, program, model, LinearImageUseContext::Discarded)
            {
                return Some(err);
            }
            for (index, arg) in args.iter().enumerate() {
                let arg_context = if (is_image_load_app(term, program) || is_image_with_app(term, program))
                    && index == 0
                {
                    LinearImageUseContext::Used
                } else if matches!(arg.ty, Type::Constructed(TypeName::StorageTexture, _)) {
                    LinearImageUseContext::Used
                } else {
                    LinearImageUseContext::Discarded
                };
                if let Some(err) = check_linear_image_results_in_term(arg, program, model, arg_context) {
                    return Some(err);
                }
            }
            None
        }
        TermKind::Produce {
            destination: _,
            operation: Producer::Product(parts),
        }
        | TermKind::VecLit(parts) => {
            for part in parts {
                let part_context = if matches!(part.ty, Type::Constructed(TypeName::StorageTexture, _)) {
                    context
                } else {
                    LinearImageUseContext::Discarded
                };
                if let Some(err) = check_linear_image_results_in_term(part, program, model, part_context) {
                    return Some(err);
                }
            }
            None
        }
        TermKind::TupleProj { tuple, idx } => {
            if let TermKind::Produce {
                destination: _,
                operation: Producer::Product(parts),
            } = &tuple.kind
            {
                for (i, part) in parts.iter().enumerate() {
                    let part_context = if i == *idx { context } else { LinearImageUseContext::Discarded };
                    if let Some(err) =
                        check_linear_image_results_in_term(part, program, model, part_context)
                    {
                        return Some(err);
                    }
                }
                None
            } else {
                check_linear_image_results_in_term(tuple, program, model, context)
            }
        }
        TermKind::Index { array, index } => {
            check_linear_image_results_in_term(array, program, model, LinearImageUseContext::Discarded)
                .or_else(|| {
                    check_linear_image_results_in_term(
                        index,
                        program,
                        model,
                        LinearImageUseContext::Discarded,
                    )
                })
        }
        TermKind::Coerce { inner, .. } => {
            check_linear_image_results_in_term(inner, program, model, context)
        }
        TermKind::Closure(()) => None,
        TermKind::Produce {
            destination: _,
            operation: Producer::Array(ae),
        } => check_linear_image_results_in_array_expr(ae, program, model),
        TermKind::Produce {
            destination: _,
            operation: Producer::Soac(op),
        } => check_linear_image_results_in_soac(op, program, model),
        TermKind::Var(_)
        | TermKind::IntLit(_)
        | TermKind::FloatLit(_)
        | TermKind::BoolLit(_)
        | TermKind::UnitLit
        | TermKind::BinOp(_)
        | TermKind::UnOp(_)
        | TermKind::Extern(_) => None,
    }
}

fn check_linear_image_results_in_array_expr(
    ae: &ArrayExpr<Empty, Empty>,
    program: &Transformed,
    model: &AnalysisState,
) -> Option<CompilerError> {
    match ae {
        ArrayExpr::Literal(terms) => {
            for term in terms {
                if let Some(err) = check_linear_image_results_in_term(
                    term,
                    program,
                    model,
                    LinearImageUseContext::Discarded,
                ) {
                    return Some(err);
                }
            }
            None
        }
        ArrayExpr::Range { start, len, step } => {
            check_linear_image_results_in_term(start, program, model, LinearImageUseContext::Discarded)
                .or_else(|| {
                    check_linear_image_results_in_term(
                        len,
                        program,
                        model,
                        LinearImageUseContext::Discarded,
                    )
                })
                .or_else(|| {
                    step.as_ref().and_then(|s| {
                        check_linear_image_results_in_term(
                            s,
                            program,
                            model,
                            LinearImageUseContext::Discarded,
                        )
                    })
                })
        }
        ArrayExpr::Zip(parts) => {
            for part in parts {
                if let Some(err) = check_linear_image_results_in_array_expr(part, program, model) {
                    return Some(err);
                }
            }
            None
        }
        ArrayExpr::Var(..) => None,
    }
}

fn check_linear_image_results_in_soac(
    op: &SoacOp<Empty, Empty>,
    program: &Transformed,
    model: &AnalysisState,
) -> Option<CompilerError> {
    let check_body = |sb: &SoacBody<Empty, Empty>| {
        check_linear_image_results_in_term(&sb.lam.body, program, model, LinearImageUseContext::Used)
    };
    match op {
        SoacOp::Map { lam, inputs, .. } => {
            for input in inputs {
                if let Some(err) = check_linear_image_results_in_array_expr(input, program, model) {
                    return Some(err);
                }
            }
            check_body(lam)
        }
        SoacOp::Reduce { op, ne, input } => {
            check_linear_image_results_in_term(ne, program, model, LinearImageUseContext::Discarded)
                .or_else(|| check_linear_image_results_in_array_expr(input, program, model))
                .or_else(|| check_body(op))
        }
        SoacOp::Scan { op, ne, input, .. } => {
            check_linear_image_results_in_term(ne, program, model, LinearImageUseContext::Discarded)
                .or_else(|| check_linear_image_results_in_array_expr(input, program, model))
                .or_else(|| check_body(op))
        }
        SoacOp::Filter { pred, input, .. } => {
            check_linear_image_results_in_array_expr(input, program, model).or_else(|| check_body(pred))
        }
        SoacOp::FlatMap { dest, lam, inputs }
        | SoacOp::Scatter { dest, lam, inputs }
        | SoacOp::BucketScatter {
            dest, lam, inputs, ..
        } => check_linear_image_results_in_term(dest, program, model, LinearImageUseContext::Used)
            .or_else(|| {
                inputs
                    .iter()
                    .find_map(|input| check_linear_image_results_in_array_expr(input, program, model))
            })
            .or_else(|| check_body(lam)),
        SoacOp::ScatterRanges {
            dest,
            lam,
            emit,
            inputs,
        } => check_linear_image_results_in_term(dest, program, model, LinearImageUseContext::Used)
            .or_else(|| {
                inputs
                    .iter()
                    .find_map(|input| check_linear_image_results_in_array_expr(input, program, model))
            })
            .or_else(|| check_body(lam))
            .or_else(|| check_body(emit)),
        SoacOp::ReduceByIndex {
            dest,
            op,
            ne,
            indices,
            values,
            ..
        } => check_linear_image_results_in_term(dest, program, model, LinearImageUseContext::Used)
            .or_else(|| {
                check_linear_image_results_in_term(ne, program, model, LinearImageUseContext::Discarded)
            })
            .or_else(|| check_linear_image_results_in_array_expr(indices, program, model))
            .or_else(|| check_linear_image_results_in_array_expr(values, program, model))
            .or_else(|| check_body(op)),
    }
}

fn linear_image_owner_is_threaded(
    term: &Term<Empty, Empty>,
    owners: &LookupSet<OwnerId>,
    model: &AnalysisState,
) -> bool {
    if term_consumes_owner_on_all_paths(term, owners, model) {
        return true;
    }
    if term_observes_owner_on_all_paths(term, owners, model) {
        return true;
    }
    term_returns_owner_on_all_paths(term, owners, model)
}

fn owner_sets_intersect(a: &LookupSet<OwnerId>, b: &LookupSet<OwnerId>) -> bool {
    a.iter().any(|owner| b.contains(owner))
}

fn term_kills_owner(term: &Term<Empty, Empty>, owners: &LookupSet<OwnerId>, model: &AnalysisState) -> bool {
    model.kills.get(&term.id).is_some_and(|kills| owner_sets_intersect(kills, owners))
}

fn term_consumes_owner_on_all_paths(
    term: &Term<Empty, Empty>,
    owners: &LookupSet<OwnerId>,
    model: &AnalysisState,
) -> bool {
    if term_kills_owner(term, owners, model) {
        return true;
    }
    match &term.kind {
        TermKind::Let { rhs, body, .. } => {
            term_consumes_owner_on_all_paths(rhs, owners, model)
                || term_consumes_owner_on_all_paths(body, owners, model)
        }
        TermKind::If {
            then_branch,
            else_branch,
            ..
        }
        | TermKind::Produce {
            operation:
                Producer::Branch {
                    then_branch,
                    else_branch,
                    ..
                },
            ..
        } => {
            term_consumes_owner_on_all_paths(then_branch, owners, model)
                && term_consumes_owner_on_all_paths(else_branch, owners, model)
        }
        TermKind::Coerce { inner, .. } => term_consumes_owner_on_all_paths(inner, owners, model),
        _ => false,
    }
}

fn term_observes_owner_on_all_paths(
    term: &Term<Empty, Empty>,
    owners: &LookupSet<OwnerId>,
    model: &AnalysisState,
) -> bool {
    match &term.kind {
        TermKind::Produce {
            destination: _,
            operation: Producer::Call { func, args },
        } => {
            let observes_here = matches!(&func.kind, TermKind::Var(VarRef::Builtin { id, .. }) if *id == catalog().known().image_load)
                && args.first().is_some_and(|arg| owner_sets_intersect(&arg_aliases(arg, model), owners));
            observes_here || args.iter().any(|arg| term_observes_owner_on_all_paths(arg, owners, model))
        }
        TermKind::Let { rhs, body, .. } => {
            if term_consumes_owner_on_all_paths(rhs, owners, model) {
                false
            } else {
                term_observes_owner_on_all_paths(rhs, owners, model)
                    || term_observes_owner_on_all_paths(body, owners, model)
            }
        }
        TermKind::If {
            then_branch,
            else_branch,
            ..
        }
        | TermKind::Produce {
            operation:
                Producer::Branch {
                    then_branch,
                    else_branch,
                    ..
                },
            ..
        } => {
            term_observes_owner_on_all_paths(then_branch, owners, model)
                && term_observes_owner_on_all_paths(else_branch, owners, model)
        }
        TermKind::Coerce { inner, .. } => term_observes_owner_on_all_paths(inner, owners, model),
        _ => false,
    }
}

fn arg_aliases(term: &Term<Empty, Empty>, model: &AnalysisState) -> LookupSet<OwnerId> {
    match &term.kind {
        TermKind::Var(VarRef::Symbol(sym)) => model.aliases_of(*sym),
        TermKind::Coerce { inner, .. } => arg_aliases(inner, model),
        _ => LookupSet::new(),
    }
}

fn term_returns_owner_on_all_paths(
    term: &Term<Empty, Empty>,
    owners: &LookupSet<OwnerId>,
    model: &AnalysisState,
) -> bool {
    match &term.kind {
        TermKind::Var(VarRef::Symbol(sym)) => owner_sets_intersect(&model.aliases_of(*sym), owners),
        TermKind::Coerce { inner, .. } => term_returns_owner_on_all_paths(inner, owners, model),
        TermKind::Let { rhs, body, .. } => {
            if term_consumes_owner_on_all_paths(rhs, owners, model) {
                false
            } else {
                term_returns_owner_on_all_paths(body, owners, model)
            }
        }
        TermKind::If {
            then_branch,
            else_branch,
            ..
        }
        | TermKind::Produce {
            operation:
                Producer::Branch {
                    then_branch,
                    else_branch,
                    ..
                },
            ..
        } => {
            term_returns_owner_on_all_paths(then_branch, owners, model)
                && term_returns_owner_on_all_paths(else_branch, owners, model)
        }
        _ => false,
    }
}
