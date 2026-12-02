//! TLC inlining passes.
//!
//! Common inlining exposes constants, array work, and compile-time values
//! before stage extraction and physical specialization. After defunctionalization,
//! the same inliner folds generated lambdas back into their call sites.

use super::data::{Empty, ExplicitCapturesPayload, ExplicitClosurePayload};
use super::defunctionalize::{ClosureConverted, Defunctionalized};
use super::monomorphize::Monomorphized;
use super::VarRef;
use super::{
    clone_term_with_fresh_ids, extract_lambda_params, Bindings, Def, DefMeta, Family, LetBinding, Payload,
    Program, RewriteDecision, Term, TermId, TermIdSource, TermKind, TermRewriter,
};
use crate::ast::{Span, TypeName};
use crate::builtins;
use crate::map_in_place;
use crate::timing;
use crate::tlc::Producer;
use crate::{LookupMap, LookupSet};
use crate::{SymbolId, SymbolTable};
use polytype::Type;

/// Unified calls have been specialized and exposed, before execution boundaries
/// assign physical interfaces to their callbacks.
#[derive(Debug, Clone, Copy)]
pub enum UnifiedHelpersInlinedTag {}
pub type UnifiedHelpersInlined =
    Program<UnifiedHelpersInlinedTag, super::run::UnpinnedPolymorphic, super::context::TransformedGlobal>;

pub fn inline_unified_helpers(mut program: super::stage::TypesSpecialized) -> UnifiedHelpersInlined {
    timing::time("tlc helpers / expand constants", || {
        expand_constants(&mut program)
    });
    inline_helpers_to_fixpoint(&mut program);
    program.assert_flat_apps();
    program.retag()
}

#[derive(Debug, Clone, Copy)]
pub enum GeneratedLambdasFoldedTag {}
pub type GeneratedLambdasFolded = super::Program<
    GeneratedLambdasFoldedTag,
    super::defunctionalize::ClosureConverted,
    super::context::PostClosureGlobal,
>;

/// Stage extraction and final specialization must preserve exposed array work.
pub(super) fn assert_array_work_helpers_inlined(program: &Monomorphized) {
    debug_assert!(
        verify_array_work_helpers_inlined(program).is_ok(),
        "an array-work helper remains behind a call boundary after specialization; \
         egglog would need an interprocedural path: {:?}",
        verify_array_work_helpers_inlined(program).err(),
    );
}

#[derive(Debug, PartialEq, Eq)]
struct CalledArrayWorkHelper {
    caller: SymbolId,
    callee: SymbolId,
}

/// egglog fusion and dispatch inference are deliberately intraprocedural. Keep
/// source-level inlining as the one boundary operation that exposes every
/// array-work helper before conversion, then let egglog own all
/// producer/consumer and scheduling decisions.
fn verify_array_work_helpers_inlined(program: &Monomorphized) -> Result<(), Vec<CalledArrayWorkHelper>> {
    let array_work_bearing: LookupSet<SymbolId> =
        program.defs.iter().filter(|def| contains_array_work(&def.body)).map(|def| def.name).collect();
    let mut violations = Vec::new();
    for def in &program.defs {
        collect_called_array_work_helpers(&def.body, def.name, &array_work_bearing, &mut violations);
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

fn collect_called_array_work_helpers(
    term: &Term<Empty, Empty>,
    caller: SymbolId,
    array_work_bearing: &LookupSet<SymbolId>,
    out: &mut Vec<CalledArrayWorkHelper>,
) {
    if let TermKind::Produce {
        destination: _,
        operation: Producer::Call { func, .. },
    } = &term.kind
    {
        if let TermKind::Var(VarRef::Symbol(callee)) = &func.kind {
            if array_work_bearing.contains(callee) {
                out.push(CalledArrayWorkHelper {
                    caller,
                    callee: *callee,
                });
            }
        }
    }
    term.for_each_child(&mut |child| {
        collect_called_array_work_helpers(child, caller, array_work_bearing, out)
    });
}

fn inline_helpers_to_fixpoint<Tag, F, G>(program: &mut Program<Tag, F, G>)
where
    F: Family<ClosureData = Empty, SoacBodyData = Empty>,
{
    // Bound expansion of recursive helpers.
    for _ in 0..16 {
        let candidates = timing::time("tlc helpers / select candidates", || {
            build_helper_candidates(program)
        });
        let mut changed = false;
        timing::time("tlc helpers / rewrite", || {
            map_in_place(&mut program.defs, |def| {
                let mut inliner = FunctionInliner {
                    candidates: &candidates,
                    term_ids: &mut program.term_ids,
                    expand_values: true,
                };
                let (body, inlined) = inliner.rewrite_owned_tracked(def.body);
                // Helper expansion exposes constant dimensions needed by storage planning.
                let (body, folded) =
                    super::partial_eval::fold_residual_constants(body, &mut program.term_ids);
                let (body, normalized) = normalize_values(body, &mut program.term_ids);
                changed |= inlined || folded || normalized;
                Def { body, ..def }
            })
        });
        timing::time("tlc helpers / remove unreachable", || {
            super::dce::eliminate_unreachable_defs(&mut program.defs)
        });
        if !changed {
            break;
        }
    }
}

fn build_helper_candidates<Tag, F, G>(
    program: &Program<Tag, F, G>,
) -> LookupMap<SymbolId, InlineBody<Empty, Empty>>
where
    F: Family<ClosureData = Empty, SoacBodyData = Empty>,
{
    let mut callbacks = LookupSet::new();
    for def in &program.defs {
        let mut body = &def.body;
        while let TermKind::Lambda(lambda) = &body.kind {
            body = &lambda.body;
        }
        collect_function_values(body, &mut callbacks);
    }
    let mut candidates = LookupMap::new();
    for def in &program.defs {
        if !matches!(def.meta, DefMeta::Function) {
            continue;
        }
        // Entry points are roots, never call sites.
        let TermKind::Lambda(lambda) = &def.body.kind else {
            continue;
        };
        if lambda.params.is_empty() {
            continue;
        }
        let body = lambda.body.as_ref();
        // Any helper containing array work is a candidate, control flow or
        // not, so neither a SOAC nor an explicit range/literal producer is
        // reachable behind a call (`verify_array_work_helpers_inlined`).
        if !contains_array_work(body)
            && !contains_opaque_type(&def.ty)
            && !callbacks.contains(&def.name)
            && !is_structural_value(body)
        {
            continue;
        }
        candidates.insert(
            def.name,
            InlineBody {
                params: lambda.params.clone(),
                body: body.clone(),
            },
        );
    }
    candidates
}

/// Function values must expose their bodies before callback interfaces are selected.
fn collect_function_values(term: &Term, out: &mut LookupSet<SymbolId>) {
    match &term.kind {
        TermKind::Var(VarRef::Symbol(symbol)) => {
            out.insert(*symbol);
        }
        TermKind::Produce {
            destination: _,
            operation: Producer::Call { func, args },
        } => {
            if !matches!(func.kind, TermKind::Var(_)) {
                collect_function_values(func, out);
            }
            for arg in args {
                collect_function_values(arg, out);
            }
        }
        TermKind::Lambda(lambda) => {
            // Expose forwarding callbacks without expanding their scalar call trees.
            if let TermKind::Produce {
                destination: _,
                operation: Producer::Call { func, .. },
            } = &lambda.body.kind
            {
                collect_function_values(func, out);
            }
            collect_function_values(&lambda.body, out);
        }
        _ => term.for_each_child(&mut |child| collect_function_values(child, out)),
    }
}

/// True if `term` contains a SOAC, an explicit array producer, or a `length` / `#[scratch]`
/// operation. All must be visible in the caller so egglog can build complete
/// producer/use edges and derive dispatch extents without interprocedural
/// summaries.
pub(super) fn contains_array_work<C: Payload, S: Payload>(term: &Term<C, S>) -> bool {
    if matches!(
        &term.kind,
        TermKind::Produce {
            destination: _,
            operation: Producer::Soac(_)
        } | TermKind::Produce {
            destination: _,
            operation: Producer::Array(_)
        }
    ) {
        return true;
    }
    if is_array_shape_intrinsic_call(term) {
        return true;
    }
    let mut found = false;
    term.for_each_child(&mut |c| {
        if !found {
            found = contains_array_work(c);
        }
    });
    found
}

fn is_array_shape_intrinsic_call<C: Payload, S: Payload>(term: &Term<C, S>) -> bool {
    let TermKind::Produce {
        destination: _,
        operation: Producer::Call { func, args },
    } = &term.kind
    else {
        return false;
    };
    if args.len() != 1 {
        return false;
    }
    let TermKind::Var(super::VarRef::Builtin { id, .. }) = &func.kind else {
        return false;
    };
    *id == builtins::catalog().known().length || *id == builtins::catalog().known().scratch_annotation
}

/// Expose constant bodies before selecting helpers that contain array work.
fn expand_constants<Tag, F, G>(program: &mut Program<Tag, F, G>)
where
    F: Family<ClosureData = Empty, SoacBodyData = Empty>,
{
    let all_constants = find_all_constants(program);
    let mut constants = ConstantInliner {
        constants: &all_constants,
        term_ids: &mut program.term_ids,
    };
    for def in &mut program.defs {
        constants.rewrite_tracked(&mut def.body);
    }
}

/// Inline compiler-generated lifted lambdas, remove unreachable definitions,
/// and verify that the remaining definitions have no function-typed parameters.
pub fn fold_generated_lambdas(mut program: Defunctionalized) -> GeneratedLambdasFolded {
    let inline_candidates = find_inline_candidates(&program.defs, &program.symbols);

    let term_ids = &mut program.term_ids;
    map_in_place(&mut program.defs, |def| {
        let body = inline_term(def.body, &inline_candidates, term_ids);
        Def { body, ..def }
    });

    // DCE: remove defs not referenced by any entry point or reachable def.
    super::dce::eliminate_unreachable_defs(&mut program.defs);

    program.assert_flat_apps();
    super::defunctionalize::verify_hof_specialized(&program).unwrap_or_else(|error| {
        panic!("hof-specialization verifier failed after fold_generated_lambdas: {error}")
    });
    program.retag()
}

// =============================================================================
// Inline candidate analysis
// =============================================================================

/// A function body ready for inlining: flat params + inner body.
struct InlineBody<C: Payload, S: Payload> {
    params: Vec<(SymbolId, Type<TypeName>)>,
    body: Term<C, S>,
}

/// Find zero-arity, non-entry, non-extern definitions by their SymbolId.
fn find_all_constants<Tag, F, G>(program: &Program<Tag, F, G>) -> LookupMap<SymbolId, Term<Empty, Empty>>
where
    F: Family<ClosureData = Empty, SoacBodyData = Empty>,
{
    program
        .defs
        .iter()
        .filter(|def| matches!(def.meta, DefMeta::Function))
        .filter(|def| !matches!(def.body.kind, TermKind::Extern(_)))
        .filter(|def| def.arity == 0)
        .map(|def| (def.name, def.body.clone()))
        .collect()
}

struct ConstantInliner<'a, 'ids> {
    constants: &'a LookupMap<SymbolId, Term<Empty, Empty>>,
    term_ids: &'ids mut TermIdSource,
}

impl TermRewriter<Empty, Empty> for ConstantInliner<'_, '_> {
    fn next_term_id(&mut self) -> TermId {
        self.term_ids.next_id()
    }

    fn rewrite_node_before_children(&mut self, term: &mut Term<Empty, Empty>) -> RewriteDecision {
        let TermKind::Var(VarRef::Symbol(symbol)) = &term.kind else {
            return RewriteDecision::Unchanged;
        };
        let Some(template) = self.constants.get(symbol) else {
            return RewriteDecision::Unchanged;
        };
        let mut replacement = clone_term_with_fresh_ids(template, self.term_ids);
        replacement.id = term.id;
        *term = replacement;
        RewriteDecision::Changed
    }
}

/// Determine which defs are candidates for inlining.
/// Inlines all `DefMeta::LiftedLambda` defs — defunctionalization-produced lifted
/// lambdas that we're putting back where they came from.
fn find_inline_candidates(
    defs: &[Def<ClosureConverted>],
    _symbols: &SymbolTable,
) -> LookupMap<SymbolId, InlineBody<ExplicitClosurePayload, ExplicitCapturesPayload>> {
    let mut candidates = LookupMap::new();

    for def in defs {
        if !matches!(def.meta, DefMeta::LiftedLambda) {
            continue;
        }

        let (params, body) = extract_lambda_params(&def.body);

        if params.is_empty() {
            continue;
        }

        candidates.insert(def.name, InlineBody { params, body });
    }

    candidates
}

// =============================================================================
// Term inlining
// =============================================================================

/// Bottom-up: recurse into all children, then try to inline App nodes.
///
/// SOAC lambda bodies are bare Var refs to lifted defs after defunctionalization,
/// so recursing into them is harmless — the inline rewrite only
/// fires on fully-saturated App nodes matching candidates.
fn inline_term<C: Payload, S: Payload>(
    term: Term<C, S>,
    candidates: &LookupMap<SymbolId, InlineBody<C, S>>,
    term_ids: &mut TermIdSource,
) -> Term<C, S> {
    term.rewrite_owned(&mut FunctionInliner {
        candidates,
        term_ids,
        expand_values: false,
    })
}

struct FunctionInliner<'a, 'ids, C: Payload, S: Payload> {
    expand_values: bool,
    candidates: &'a LookupMap<SymbolId, InlineBody<C, S>>,
    term_ids: &'ids mut TermIdSource,
}

impl<C: Payload, S: Payload> TermRewriter<C, S> for FunctionInliner<'_, '_, C, S> {
    fn next_term_id(&mut self) -> TermId {
        self.term_ids.next_id()
    }

    fn rewrite_owned_node(&mut self, term: Term<C, S>) -> (Term<C, S>, RewriteDecision) {
        if self.expand_values {
            if let TermKind::Var(VarRef::Symbol(symbol)) = &term.kind {
                if let Some(candidate) = self.candidates.get(symbol) {
                    let body = clone_term_with_fresh_ids(&candidate.body, self.term_ids);
                    return (
                        Term {
                            kind: TermKind::Lambda(super::Lambda {
                                params: candidate.params.clone(),
                                destination: self.term_ids.destinations.alloc(body.ty.clone()),
                                body: Box::new(body),
                            }),
                            ..term
                        },
                        RewriteDecision::Changed,
                    );
                }
            }
        }
        let (params, body) = match &term.kind {
            TermKind::Produce {
                destination: _,
                operation: Producer::Call { func, args },
            } => match &func.kind {
                TermKind::Var(VarRef::Symbol(symbol)) => {
                    let Some(candidate) = self
                        .candidates
                        .get(symbol)
                        .filter(|candidate| args.len() == candidate.params.len())
                    else {
                        return (term, RewriteDecision::Unchanged);
                    };
                    (
                        candidate.params.clone(),
                        clone_term_with_fresh_ids(&candidate.body, self.term_ids),
                    )
                }
                TermKind::Lambda(lambda) if lambda.params.len() == args.len() => (
                    lambda.params.clone(),
                    clone_term_with_fresh_ids(&lambda.body, self.term_ids),
                ),
                _ => return (term, RewriteDecision::Unchanged),
            },
            _ => return (term, RewriteDecision::Unchanged),
        };

        let Term {
            id,
            ty: _,
            span,
            kind,
        } = term;
        let TermKind::Produce {
            destination: _,
            operation: Producer::Call { args, .. },
        } = kind
        else {
            unreachable!()
        };
        let mut replacement = build_inline_lets(&params, args, body, span, self.term_ids);
        replacement.id = id;
        (replacement, RewriteDecision::Changed)
    }
}

// =============================================================================
// Small helpers
// =============================================================================

/// Build Let bindings to substitute params with args, wrapping the inlined body.
///
/// The let's `name_ty` comes from the *arg*'s concrete type rather than the
/// param's declared type. The param's declared type may be polymorphic
/// (e.g. `[]T` is `Array[T, Abstract, Skolem, …]`); the arg at the call site
/// has the concrete instantiation. Using the arg type avoids dragging the
/// Abstract array variant into post-inline let chains where it would later
/// hit `ssa::backend_validation` at backend lowering.
///
/// Special case: when the arg is a bare `Var(SymbolId)` reference (i.e. the
/// caller is passing an in-scope binding straight through), we substitute
/// `param_sym → arg_sym` into the body instead of emitting a redundant
/// `let param_sym = arg_var in body`. The alias-let is correct in
/// principle, but substituting the original symbol directly keeps its
/// storage-region and ownership metadata attached to downstream uses. This is *not* general beta-reduction — only the trivial
/// `let x = y in body` case where `y` is a `Var`. Non-Var args still
/// get the `let` wrap so we don't duplicate side-effecting computation
/// under multi-use params.
pub(crate) fn build_inline_lets<C: Payload, S: Payload>(
    params: &[(SymbolId, Type<TypeName>)],
    args: Vec<Term<C, S>>,
    body: Term<C, S>,
    span: Span,
    ids: &mut TermIdSource,
) -> Term<C, S> {
    let mut body_bindings = Bindings::new();
    let tail = body_bindings.append(body);
    let mut result = body_bindings.finish(tail, ids);
    for ((sym, _param_ty), arg) in params.iter().rev().zip(args.into_iter().rev()) {
        if let TermKind::Var(VarRef::Symbol(arg_sym)) = &arg.kind {
            // Substituting the *symbol* alone is not enough: the param's
            // declared type may be polymorphic (e.g. `[]T` with a region
            // type-variable), while the call-site arg carries the
            // concrete instantiation (a `Buffer(set, binding)`). If we
            // only rewrite the symbol, the substituted `Var` still
            // carries the param's polymorphic type and downstream type
            // walks (notably the SPIR-V backend's view-region check)
            // see an unresolved type variable. So replace both: the
            // var ref *and* its type, at every occurrence.
            result = substitute_sym_and_retype(result, *sym, *arg_sym, &arg.ty, ids);
            continue;
        }
        let mut bindings = Bindings::new();
        bindings.push(LetBinding {
            name: *sym,
            name_ty: arg.ty.clone(),
            rhs: arg,
            span,
        });
        result = bindings.finish(result, ids);
    }
    result
}

/// Rename free symbols and override the substituted
/// `Var(old)`'s carried type with `new_ty`. Used by `build_inline_lets`
/// for the bare-Var-arg fast path: when we forward a call-site
/// concrete-region arg through a polymorphic param, the substituted
/// `Var` must end up carrying the concrete type, not the polymorphic
/// param type that was on the original term.
fn substitute_sym_and_retype<C: Payload, S: Payload>(
    term: Term<C, S>,
    old: SymbolId,
    new: SymbolId,
    new_ty: &Type<TypeName>,
    term_ids: &mut TermIdSource,
) -> Term<C, S> {
    super::subst::substitute_with(
        term,
        old,
        &mut |occurrence, ids| {
            Term::fresh(
                ids,
                new_ty.clone(),
                occurrence.span,
                TermKind::Var(VarRef::Symbol(new)),
            )
        },
        term_ids,
    )
}

/// Inline aliases and structural tuple/record packing before stage planning:
/// naming or assembling existing arrays does not create a compute producer.
/// Also scalar-replace aggregates containing compile-time-only resources, whose
/// leaves have no shader representation. Keep projections of computed values
/// bound so SOAC inputs retain symbols and producer provenance. Repeating to a
/// fixed point folds projections exposed by substitution.
fn normalize_values(mut term: Term, term_ids: &mut TermIdSource) -> (Term, bool) {
    let mut any_changed = false;
    loop {
        let (rewritten, changed) = ValueNormalizer { term_ids }.rewrite_owned_tracked(term);
        term = rewritten;
        any_changed |= changed;
        if !changed {
            return (term, any_changed);
        }
    }
}

struct ValueNormalizer<'a> {
    term_ids: &'a mut TermIdSource,
}

impl TermRewriter<Empty, Empty> for ValueNormalizer<'_> {
    fn next_term_id(&mut self) -> super::TermId {
        self.term_ids.next_id()
    }

    fn rewrite_owned_node(&mut self, term: Term) -> (Term, RewriteDecision) {
        match term.kind {
            TermKind::Let {
                name,
                name_ty,
                rhs,
                body,
            } if is_structural_value(&rhs)
                && (matches!(
                    &rhs.kind,
                    TermKind::Var(_)
                        | TermKind::Produce {
                            destination: _,
                            operation: Producer::Product(_)
                        }
                        | TermKind::Lambda(_)
                ) || (!is_static_resource_type(&name_ty)
                    && contains_static_resource_type(&name_ty))) =>
            {
                let replacement = *rhs;
                let body = super::subst::substitute_with(
                    *body,
                    name,
                    &mut |occurrence, ids| {
                        let mut value = clone_term_with_fresh_ids(&replacement, ids);
                        value.span = occurrence.span;
                        value
                    },
                    self.term_ids,
                );
                (body, RewriteDecision::Changed)
            }
            TermKind::TupleProj { tuple, idx } if matches!(&tuple.kind, TermKind::Produce { destination, operation: Producer::Product(values) } if values.iter().all(is_structural_value)) =>
            {
                let TermKind::Produce {
                    destination: _,
                    operation: Producer::Product(mut values),
                } = tuple.kind
                else {
                    unreachable!()
                };
                (values.remove(idx), RewriteDecision::Changed)
            }
            TermKind::TupleProj { tuple, idx }
                if is_structural_value(&tuple) && super::record_update_parts(&tuple).is_some() =>
            {
                let (_, updated, _) = super::record_update_parts(&tuple).unwrap();
                let TermKind::Produce {
                    destination: _,
                    operation: Producer::Call { mut args, .. },
                } = tuple.kind
                else {
                    unreachable!()
                };
                if idx == updated {
                    (args.remove(2), RewriteDecision::Changed)
                } else {
                    (
                        Term {
                            kind: TermKind::TupleProj {
                                tuple: Box::new(args.remove(0)),
                                idx,
                            },
                            ..term
                        },
                        RewriteDecision::Changed,
                    )
                }
            }
            kind => (Term { kind, ..term }, RewriteDecision::Unchanged),
        }
    }
}

fn is_static_resource_type(ty: &Type<TypeName>) -> bool {
    matches!(
        ty,
        Type::Constructed(
            TypeName::RenderTarget | TypeName::StorageTexture | TypeName::Texture2D | TypeName::Sampler,
            _
        )
    )
}

fn contains_static_resource_type(ty: &Type<TypeName>) -> bool {
    match ty {
        _ if is_static_resource_type(ty) => true,
        Type::Constructed(
            TypeName::Record(_) | TypeName::Tuple(_) | TypeName::Existential(_),
            components,
        ) => components.iter().any(contains_static_resource_type),
        _ => false,
    }
}

/// Whether evaluating a term only assembles or projects an already-existing
/// value. This deliberately excludes ordinary calls, indexing, control flow,
/// array work, and loops: dropping any of those merely because their result is
/// unused could discard an effect.
fn is_structural_value(term: &Term) -> bool {
    match &term.kind {
        TermKind::Var(_)
        | TermKind::IntLit(_)
        | TermKind::FloatLit(_)
        | TermKind::BoolLit(_)
        | TermKind::UnitLit => true,
        TermKind::Lambda(_) => true,
        TermKind::Coerce { inner, .. } => is_structural_value(inner),
        TermKind::Produce {
            destination: _,
            operation: Producer::Product(values),
        }
        | TermKind::VecLit(values) => values.iter().all(is_structural_value),
        TermKind::TupleProj { tuple, .. } => is_structural_value(tuple),
        TermKind::Let { rhs, body, .. } => is_structural_value(rhs) && is_structural_value(body),
        TermKind::Produce {
            destination: _,
            operation: Producer::Call { .. },
        } => super::record_update_parts(term).is_some_and(|(record, _, replacement)| {
            is_structural_value(record) && is_structural_value(replacement)
        }),
        _ => false,
    }
}

fn contains_opaque_type(ty: &Type<TypeName>) -> bool {
    match ty {
        // Texture/sampler leaves can be parameters, but resource aggregates cannot.
        Type::Constructed(TypeName::Record(_) | TypeName::Tuple(_), _)
            if contains_static_resource_type(ty) =>
        {
            true
        }
        Type::Constructed(
            TypeName::RenderTarget | TypeName::StorageTexture | TypeName::Raster | TypeName::Vertex,
            _,
        ) => true,
        Type::Constructed(_, fields) => fields.iter().any(contains_opaque_type),
        _ => false,
    }
}
