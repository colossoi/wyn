//! Typed Lambda Calculus (TLC) representation.
//!
//! A minimal typed lambda calculus IR for source-level specialization.
//! Lambdas remain as values (not yet defunctionalized).

pub mod anf;
mod bindings;
pub(crate) mod callback_safety;
mod copy_elimination;
pub mod data;
mod dataflow;
mod dce;
pub mod defunctionalize;
mod from_ast;
pub mod inline;
pub mod monomorphize;
pub mod ownership;
pub mod partial_eval;
pub mod patterns;
pub mod pin_entry_buffers;
#[cfg(test)]
#[path = "rep_specialize_tests.rs"]
mod rep_specialize_tests;
pub mod run;
pub mod soa;
mod specialize;
mod stage_extract;
pub mod subst;
#[cfg(test)]
pub(crate) mod test_support;

mod traversal;

use crate::ast::{self, Span, TypeName};
use crate::builtins::BuiltinId;
use crate::types;
use crate::{interface, LookupMap, LookupSet, SymbolId, SymbolTable};
use polytype::Type;
use std::num::NonZeroU32;
use wyn_module_graph::PackageId;

pub(crate) use bindings::{Bindings, LetBinding};
pub(crate) use from_ast::{PendingBinding, Transformer};

// =============================================================================
// TLC phase families and checkpoints
// =============================================================================

/// A phase-selected payload container whose elements may contain tree nodes.
///
/// Rust cannot pass a generic associated type such as `F::ClosureData<T>`
/// directly as another type's generic argument. `Payload` is the small
/// type-constructor adapter that lets `Term<C, S>` receive the closure and
/// SOAC-body dimensions independently after they are peeled off a [`Family`].
pub trait Payload: Clone + std::fmt::Debug {
    type With<T: Clone + std::fmt::Debug>: Clone + std::fmt::Debug;

    fn map<T, U, M>(data: Self::With<T>, map: &mut M) -> Self::With<U>
    where
        T: Clone + std::fmt::Debug,
        U: Clone + std::fmt::Debug,
        M: FnMut(T) -> U;

    fn for_each<T, V>(data: &Self::With<T>, visit: &mut V)
    where
        T: Clone + std::fmt::Debug,
        V: FnMut(&T);

    fn for_each_rev<T, V>(data: &Self::With<T>, visit: &mut V)
    where
        T: Clone + std::fmt::Debug,
        V: FnMut(&T);

    fn for_each_mut<T, V>(data: &mut Self::With<T>, visit: &mut V)
    where
        T: Clone + std::fmt::Debug,
        V: FnMut(&mut T);
}

/// Whether the generic term walker should visit a term's children.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkDecision {
    /// Visit every immediate child in structural order.
    Recurse,
    /// Do not perform the walker's normal child traversal.
    ///
    /// A visitor may walk selected children itself before returning this,
    /// which supports edge-specific scope and atomic subtree recognition.
    Prune,
}

/// Preorder, read-only traversal over a TLC term tree.
///
/// Implement [`TermVisitor::visit`] for node-specific behavior. Most nodes
/// return [`WalkDecision::Recurse`]. A visitor that needs special treatment
/// for one edge can call [`Term::walk`] on the selected children itself and
/// then return [`WalkDecision::Prune`].
pub trait TermVisitor<C: Payload, S: Payload> {
    fn visit(&mut self, term: &Term<C, S>) -> WalkDecision;

    fn walk(&mut self, term: &Term<C, S>)
    where
        Self: Sized,
    {
        if self.visit(term) == WalkDecision::Recurse {
            term.for_each_child(&mut |child| self.walk(child));
        }
    }
}

impl<C, S, F> TermVisitor<C, S> for F
where
    C: Payload,
    S: Payload,
    F: FnMut(&Term<C, S>) -> WalkDecision,
{
    fn visit(&mut self, term: &Term<C, S>) -> WalkDecision {
        self(term)
    }
}

/// Whether a consuming term rewriter changed the node it was handed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RewriteDecision {
    Unchanged,
    Changed,
}

/// Consuming reconstruction of a TLC term tree.
///
/// Node-local rewrites normally run bottom-up through
/// [`TermRewriter::rewrite_node`]. Edge-sensitive passes may also use
/// [`TermRewriter::rewrite_node_before_children`]. Unchanged nodes retain their
/// IDs. When either hook or a child changes the current node, the walker
/// assigns exactly one fresh ID to it. Passes therefore express only their
/// local rewrite and cannot accidentally preserve an ID for a changed semantic
/// node.
pub trait TermRewriter<C: Payload, S: Payload> {
    /// Allocate from the program that owns the tree being rebuilt.
    fn next_term_id(&mut self) -> TermId;

    /// Apply a node-local rewrite before its children are processed.
    ///
    /// Most rewrites should use [`TermRewriter::rewrite_node`]. This hook is
    /// for transformations whose treatment of an edge determines how that
    /// child must subsequently be visited, such as resolving a direct callee
    /// before the callee term is rewritten independently. A hook that directly
    /// changes a child must also refresh that child's ID; the returned decision
    /// refreshes the current node.
    fn rewrite_node_before_children(&mut self, _term: &mut Term<C, S>) -> RewriteDecision {
        RewriteDecision::Unchanged
    }

    /// Apply a node-local rewrite after all children have been processed.
    fn rewrite_node(&mut self, _term: &mut Term<C, S>) -> RewriteDecision {
        RewriteDecision::Unchanged
    }

    /// Apply the pre-children hook while owning the node.
    ///
    /// Structural rewrites that need to move fields out of a `TermKind` can
    /// override this method. The default delegates to the borrowed hook.
    fn rewrite_owned_node_before_children(
        &mut self,
        mut term: Term<C, S>,
    ) -> (Term<C, S>, RewriteDecision) {
        let decision = self.rewrite_node_before_children(&mut term);
        (term, decision)
    }

    /// Apply the post-children hook while owning the node.
    ///
    /// Structural rewrites that need to move fields out of a `TermKind` can
    /// override this method. The default delegates to the borrowed hook.
    fn rewrite_owned_node(&mut self, mut term: Term<C, S>) -> (Term<C, S>, RewriteDecision) {
        let decision = self.rewrite_node(&mut term);
        (term, decision)
    }

    /// Rewrite an exclusively owned term and report whether its subtree
    /// changed. Existing boxes and vectors are retained.
    fn rewrite_tracked(&mut self, term: &mut Term<C, S>) -> bool
    where
        Self: Sized,
    {
        let node_changed_before = self.rewrite_node_before_children(term) == RewriteDecision::Changed;
        let mut descendant_changed = false;
        term.for_each_child_mut(&mut |child| {
            descendant_changed |= self.rewrite_tracked(child);
        });
        let node_changed_after = self.rewrite_node(term) == RewriteDecision::Changed;
        let changed = node_changed_before || descendant_changed || node_changed_after;
        if changed {
            term.id = self.next_term_id();
        }
        changed
    }

    /// Rewrite an owned term in place so existing child allocations survive.
    fn rewrite(&mut self, mut term: Term<C, S>) -> Term<C, S>
    where
        Self: Sized,
    {
        self.rewrite_tracked(&mut term);
        term
    }

    /// Consume and rebuild a term using the owned-node hooks.
    fn rewrite_owned(&mut self, term: Term<C, S>) -> Term<C, S>
    where
        Self: Sized,
    {
        self.rewrite_owned_tracked(term).0
    }

    /// Consume and rebuild a term while reporting whether its subtree changed.
    fn rewrite_owned_tracked(&mut self, term: Term<C, S>) -> (Term<C, S>, bool)
    where
        Self: Sized,
    {
        let (term, node_changed_before) = self.rewrite_owned_node_before_children(term);
        let old_id = term.id;
        let mut descendant_changed = false;
        let term = term.map_children(old_id, &mut |child| {
            let (child, changed) = self.rewrite_owned_tracked(child);
            descendant_changed |= changed;
            child
        });
        let (mut term, node_changed_after) = self.rewrite_owned_node(term);
        let changed = node_changed_before == RewriteDecision::Changed
            || descendant_changed
            || node_changed_after == RewriteDecision::Changed;
        if changed {
            term.id = self.next_term_id();
        }
        (term, changed)
    }
}

/// The phase-varying data structures embedded in the TLC tree.
///
/// Every associated type corresponds to an actual field stored on a tree node.
/// Structural invariants and proof-only state belong to [`Program`] or to the
/// concrete node shape, not to empty per-node marker payloads.
pub trait Family {
    type DefinitionData: Clone + std::fmt::Debug;
    type EntryData: Clone + std::fmt::Debug;
    type ClosureData: Payload;
    type SoacBodyData: Payload;
}

/// A transparent description of the data physically stored in a TLC tree.
#[derive(Debug, Clone, Copy, Default)]
pub struct TreeFamily<DefinitionData, EntryData, ClosureData, SoacBodyData>(
    std::marker::PhantomData<fn() -> (DefinitionData, EntryData, ClosureData, SoacBodyData)>,
);

impl<DefinitionData, EntryData, ClosureData, SoacBodyData> Family
    for TreeFamily<DefinitionData, EntryData, ClosureData, SoacBodyData>
where
    DefinitionData: Clone + std::fmt::Debug,
    EntryData: Clone + std::fmt::Debug,
    ClosureData: Payload,
    SoacBodyData: Payload,
{
    type DefinitionData = DefinitionData;
    type EntryData = EntryData;
    type ClosureData = ClosureData;
    type SoacBodyData = SoacBodyData;
}

/// Program-wide context selected by TLC pipeline checkpoints.
pub mod context {
    use super::*;
    use wyn_base::IdSource;

    /// Global state immediately after AST-to-TLC conversion.
    ///
    /// AST types, identifier resolutions, and function schemes are read from
    /// their owning typed AST nodes during conversion.
    #[derive(Debug)]
    pub struct TransformedGlobal {
        pub known_defs: LookupSet<SymbolId>,
        pub auto_storage_binding_ids: IdSource<u32>,
    }

    /// Global state shared by tree-rewriting TLC checkpoints.
    #[derive(Debug, Clone)]
    pub struct RewriteGlobal {
        pub known_defs: LookupSet<SymbolId>,
        pub auto_storage_binding_ids: IdSource<u32>,
    }

    /// Global state after closure conversion has consumed `known_defs`.
    #[derive(Debug, Clone)]
    pub struct PostClosureGlobal {
        pub auto_storage_binding_ids: IdSource<u32>,
    }
}

/// Stable names for the recursive families defined by their producing passes.
pub mod family {
    pub use super::defunctionalize::ClosureConverted;
    pub use super::monomorphize::Monomorphic;
    pub use super::pin_entry_buffers::Polymorphic;
}

/// Stable names for checkpoints defined by their producing passes.
pub mod stage {
    pub use super::defunctionalize::Defunctionalized;
    pub use super::inline::{GeneratedLambdasFolded, UnifiedHelpersInlined};
    pub use super::monomorphize::{Monomorphized, TypesSpecialized};
    pub use super::ownership::{OwnershipApplied, OwnershipValidated};
    pub use super::partial_eval::PartialEvaled;
    pub use super::pin_entry_buffers::BuffersPinned;
    pub use super::run::Transformed;
    pub use super::soa::SoacsAnfNormalized;
    pub use super::stage_extract::StagesExtracted;
}

// Named consuming TLC transitions. The stage types remain visible through
// `tlc::stage`, while callers compose the pipeline as ordinary functions.
pub use defunctionalize::defunctionalize;
pub use inline::{fold_generated_lambdas, inline_unified_helpers};
pub use monomorphize::{monomorphize, specialize_types};
pub use ownership::{apply_ownership, validate_ownership};
pub use partial_eval::partial_eval;
pub use pin_entry_buffers::pin_entry_buffers;
pub use run::lower_from_ast;
pub use soa::normalize_soacs;
pub use stage_extract::extract_stages;

// =============================================================================
// Helper functions
// =============================================================================

/// A substitution from type variables to concrete TLC types.
pub(crate) type TypeSubstitution = LookupMap<polytype::Variable, Type<TypeName>>;

/// Apply a type-variable substitution everywhere a TLC type can contain a
/// nested type.
///
/// In addition to ordinary `Type::Constructed` arguments, sum variants store
/// their payload types inside `TypeName` itself. Keeping this operation here
/// prevents individual passes from silently disagreeing about that case.
pub(crate) fn apply_type_substitution(ty: &Type<TypeName>, subst: &TypeSubstitution) -> Type<TypeName> {
    match ty {
        Type::Variable(id) => subst.get(id).cloned().unwrap_or_else(|| ty.clone()),
        Type::Constructed(name, args) => {
            let name = match name {
                TypeName::Sum(variants) => TypeName::Sum(
                    variants
                        .iter()
                        .map(|(name, fields)| {
                            (
                                name.clone(),
                                fields.iter().map(|field| apply_type_substitution(field, subst)).collect(),
                            )
                        })
                        .collect(),
                ),
                _ => name.clone(),
            };
            Type::Constructed(
                name,
                args.iter().map(|arg| apply_type_substitution(arg, subst)).collect(),
            )
        }
    }
}

/// Extend a specialization substitution by structurally matching an expected
/// polymorphic type against an actual type. All constructed arguments are
/// visited, so representation/resource slots participate exactly like element
/// and size variables.
pub(crate) fn extend_type_substitution(
    expected: &Type<TypeName>,
    actual: &Type<TypeName>,
    subst: &mut TypeSubstitution,
) {
    match (expected, actual) {
        (Type::Variable(id), concrete) => {
            subst.insert(*id, concrete.clone());
        }
        (Type::Constructed(expected_name, expected_args), Type::Constructed(actual_name, actual_args))
            if expected_name == actual_name && expected_args.len() == actual_args.len() =>
        {
            for (expected, actual) in expected_args.iter().zip(actual_args) {
                extend_type_substitution(expected, actual, subst);
            }
        }
        _ => {}
    }
}

/// Count the arity of a function type by counting the number of arrow constructors.
/// For `A -> B -> C`, returns 2.
/// For non-function types, returns 0.
fn count_function_arity(ty: &Type<TypeName>) -> usize {
    match ty {
        Type::Constructed(TypeName::Arrow, args) if args.len() == 2 => 1 + count_function_arity(&args[1]),
        _ => 0,
    }
}

/// Extract lambda parameters and body from a term.
/// If the term is a Lambda, returns its params and body.
/// If not, returns empty params and the term itself.
pub fn extract_lambda_params<C: Payload, S: Payload>(
    term: &Term<C, S>,
) -> (Vec<(SymbolId, Type<TypeName>)>, Term<C, S>) {
    match &term.kind {
        TermKind::Lambda(Lambda { params, body, .. }) => (params.clone(), (**body).clone()),
        _ => (vec![], term.clone()),
    }
}

/// Build a curried function type from its parameter and return types.
pub(crate) fn curried_function_type<'a>(
    param_types: impl DoubleEndedIterator<Item = &'a Type<TypeName>>,
    return_ty: &Type<TypeName>,
) -> Type<TypeName> {
    param_types.rev().fold(return_ty.clone(), |result, param_ty| {
        Type::Constructed(TypeName::Arrow, vec![param_ty.clone(), result])
    })
}

/// Build a lambda term from a flattened parameter list and body.
///
/// This is shared by passes that change a callable's parameter ABI. The
/// helper is generic over the two recursive payload dimensions rather than
/// depending on whichever pass first happened to need it.
pub fn rebuild_nested_lam<C: Payload, S: Payload>(
    params: &[(SymbolId, Type<TypeName>)],
    body: Term<C, S>,
    span: Span,
    term_ids: &mut TermIdSource,
) -> Term<C, S> {
    let ret_ty = body.ty.clone();
    let lam_ty = curried_function_type(params.iter().map(|(_, ty)| ty), &ret_ty);
    Term::fresh(
        term_ids,
        lam_ty,
        span,
        TermKind::Lambda(Lambda {
            params: params.to_vec(),
            body: Box::new(body),
            ret_ty,
        }),
    )
}

/// Build `App(Var(func_sym), args)` with the function-position type implied
/// by the argument and result types.
pub fn build_app_call<C: Payload, S: Payload>(
    func_sym: SymbolId,
    args: Vec<Term<C, S>>,
    result_ty: Type<TypeName>,
    span: Span,
    term_ids: &mut TermIdSource,
) -> Term<C, S> {
    let fn_ty = curried_function_type(args.iter().map(|arg| &arg.ty), &result_ty);
    let func_term = Term::fresh(term_ids, fn_ty, span, TermKind::Var(VarRef::Symbol(func_sym)));

    if args.is_empty() {
        return Term {
            ty: result_ty,
            ..func_term
        };
    }

    Term::fresh(
        term_ids,
        result_ty,
        span,
        TermKind::App {
            func: Box::new(func_term),
            args,
        },
    )
}

/// Clone a term subtree into the same program with fresh IDs throughout.
///
/// Ordinary `Clone` is appropriate for analysis snapshots. Any clone that is
/// inserted back into a program must use this helper so globally unique term
/// IDs remain unique.
pub fn clone_term_with_fresh_ids<C: Payload, S: Payload>(
    term: &Term<C, S>,
    term_ids: &mut TermIdSource,
) -> Term<C, S> {
    refresh_term_ids(term.clone(), term_ids)
}

fn refresh_term_ids<C: Payload, S: Payload>(term: Term<C, S>, ids: &mut TermIdSource) -> Term<C, S> {
    term.map_children(ids.next_id(), &mut |child| refresh_term_ids(child, ids))
}

/// Borrowed, all-levels counterpart to [`extract_lambda_params`]: walk through
/// nested `Lambda`s and return the inner non-lambda body by reference plus the
/// accumulated params. (`extract_lambda_params` clones and peels a single level;
/// this avoids the clone and handles curried nesting.)
pub(crate) fn extract_lambda_params_ref<C: Payload, S: Payload>(
    term: &Term<C, S>,
) -> (&Term<C, S>, Vec<(SymbolId, Type<TypeName>)>) {
    let mut params = Vec::new();
    let mut current = term;
    while let TermKind::Lambda(lam) = &current.kind {
        params.extend(lam.params.iter().cloned());
        current = &lam.body;
    }
    (current, params)
}

// =============================================================================
// TLC Terms
// =============================================================================

/// A unique identifier for TLC terms.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct TermId(Option<NonZeroU32>);

impl TermId {
    /// Ephemeral adapter term that is never stored in a TLC program.
    pub const SYNTHETIC: Self = Self(None);

    /// The allocated nonzero numeric ID, or `None` for a synthetic adapter
    /// term.
    pub fn as_u32(self) -> Option<u32> {
        self.0.map(NonZeroU32::get)
    }
}

impl std::fmt::Display for TermId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.as_u32() {
            Some(id) => id.fmt(f),
            None => f.write_str("synthetic"),
        }
    }
}

impl std::fmt::Debug for TermId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.as_u32() {
            Some(id) => write!(f, "TermId({id})"),
            None => f.write_str("TermId::SYNTHETIC"),
        }
    }
}

/// The compiler-wide allocator for TLC term identifiers.
///
/// The cursor uses the same niche representation as `TermId`: nonzero values
/// are available IDs and `None` means that the finite ID space is exhausted.
#[derive(Debug, Clone)]
pub struct TermIdSource {
    next: Option<NonZeroU32>,
}

impl TermIdSource {
    pub fn new() -> Self {
        Self {
            next: Some(NonZeroU32::MIN),
        }
    }

    pub fn next_id(&mut self) -> TermId {
        let next = self.next.expect("TLC TermId space exhausted");
        self.next = next.checked_add(1);
        TermId(Some(next))
    }
}

impl Default for TermIdSource {
    fn default() -> Self {
        Self::new()
    }
}

/// A typed term in the lambda calculus.
#[derive(Debug, Clone)]
pub struct Term<C: Payload = data::Empty, S: Payload = data::Empty> {
    pub id: TermId,
    pub ty: Type<TypeName>,
    pub span: Span,
    pub kind: TermKind<C, S>,
}
impl<C: Payload, S: Payload> Term<C, S> {
    /// Construct a newly synthesized term with an ID from the owning program.
    pub fn fresh(
        term_ids: &mut TermIdSource,
        ty: Type<TypeName>,
        span: Span,
        kind: TermKind<C, S>,
    ) -> Self {
        Self {
            id: term_ids.next_id(),
            ty,
            span,
            kind,
        }
    }
}

/// Reference target for a `Var` term.
///
/// Catalog builtins are identified by `BuiltinId` from type-check
/// onward; everything else (locals, user-defined functions, prelude
/// functions, top-level constants) is a `Symbol(SymbolId)`. The
/// distinction lets TLC → egglog dispatch structurally without
/// re-deriving builtin identity by string-matching `_w_intrinsic_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VarRef {
    /// Catalog builtin — identified by `BuiltinId` plus the overload
    /// index resolved by the type checker. Backends dispatch using
    /// `def.overloads()[overload_idx].lowering`.
    Builtin {
        id: BuiltinId,
        overload_idx: usize,
    },
    /// Symbol-table reference — locals, user-defined functions,
    /// prelude functions, top-level constants.
    Symbol(SymbolId),
}

/// Resolve a `Var`-position term to its `BuiltinId`, if any.
///
/// Only `VarRef::Builtin { id, .. }` returns `Some(id)`. `VarRef::Symbol`
/// always returns `None` — it's a user-defined binding (local, top-level,
/// or prelude function) that may legitimately *shadow* a catalog name
/// (e.g. a user `let outer = …` reused as a SOAC-position closure
/// shadows the catalog `outer` outer-product builtin). The previous
/// catalog-by-name lookup in this branch silently mis-routed shadowing
/// user values through builtin lowering.
///
/// Catalog calls reach TLC as `VarRef::Builtin` end-to-end:
/// `NameResolution` classifies AST identifiers, synthesizers
/// (`buffer_specialize::make_app`, `parallelize::intrinsic_term`,
/// etc.) emit `Var(Builtin)` directly, and `transform_expr`'s
/// Identifier path consults the `NameResolution` side table.
pub fn var_term_builtin_id<C: Payload, S: Payload>(
    term: &Term<C, S>,
    _symbols: &SymbolTable,
) -> Option<BuiltinId> {
    match &term.kind {
        TermKind::Var(VarRef::Builtin { id, .. }) => Some(*id),
        TermKind::Var(VarRef::Symbol(_)) => None,
        _ => None,
    }
}

/// Decode the internal update emitted from type-checked record syntax.
pub(crate) fn record_update_parts<C: Payload, S: Payload>(
    term: &Term<C, S>,
) -> Option<(&Term<C, S>, usize, &Term<C, S>)> {
    let TermKind::App { func, args } = &term.kind else {
        return None;
    };
    if !matches!(func.kind, TermKind::Var(VarRef::Builtin { id, .. })
        if id == crate::builtins::catalog().known().record_with)
    {
        return None;
    }
    let [record, index, replacement] = args.as_slice() else {
        panic!("record update requires three operands");
    };
    let TermKind::IntLit(index) = &index.kind else {
        panic!("record update requires a constant field index");
    };
    Some((record, index.parse().expect("record field index"), replacement))
}

/// The kind of term.
#[derive(Debug, Clone)]
pub enum TermKind<C: Payload = data::Empty, S: Payload = data::Empty> {
    /// An ordered lexical scope in normalized TLC.
    Body(Body<C, S>),
    /// A value with the contents and shape of the operand and independent storage.
    Copy(Box<Term<C, S>>),
    /// Variable reference.
    Var(VarRef),

    /// Binary operator as a value: +, -, *, /, ==, etc.
    BinOp(ast::BinaryOp),

    /// Unary operator as a value: -, !
    UnOp(ast::UnaryOp),

    /// Lambda abstraction (structured).
    Lambda(Lambda<C, S>),

    /// A closure-converted callable value with its lexical environment stored
    /// at the value's tree position rather than in a symbol-keyed side table.
    Closure(C::With<Term<C, S>>),

    /// Application: f(a, b, c) — always fully applied.
    App {
        func: Box<Term<C, S>>,
        args: Vec<Term<C, S>>,
    },

    /// Let binding: let x:T = rhs in body
    Let {
        name: SymbolId,
        name_ty: Type<TypeName>,
        rhs: Box<Term<C, S>>,
        body: Box<Term<C, S>>,
    },

    /// Integer literal.
    IntLit(String),

    /// Float literal.
    FloatLit(f32),

    /// Boolean literal.
    BoolLit(bool),

    /// Unit literal: `()`.
    UnitLit,

    /// Numeric type coercion: `expr :> target_ty`.
    Coerce {
        inner: Box<Term<C, S>>,
        target_ty: Type<TypeName>,
    },

    /// External function reference (linked SPIR-V).
    /// The string is the linkage name for spirv-link.
    /// The Wyn-visible name comes from the parent Def.
    Extern(String),

    /// Conditional: if cond then t else e
    If {
        cond: Box<Term<C, S>>,
        then_branch: Box<Term<C, S>>,
        else_branch: Box<Term<C, S>>,
    },

    /// Loop construct (mirrors MIR::Loop).
    Loop {
        /// The loop accumulator variable name.
        loop_var: SymbolId,
        /// Type of the loop variable.
        loop_var_ty: Type<TypeName>,
        /// Initial value for the accumulator.
        init: Box<Term<C, S>>,
        /// Bindings that extract from loop_var (e.g., for tuple destructuring).
        /// Each is (name, type, extraction_expr).
        init_bindings: Vec<(SymbolId, Type<TypeName>, Term<C, S>)>,
        /// The iteration form.
        kind: LoopKind<C, S>,
        /// Loop body expression.
        body: Box<Term<C, S>>,
    },

    /// First-class SOAC (second-order array combinator).
    Soac(SoacOp<C, S>),

    /// Array producer expression.
    ArrayExpr(ArrayExpr<C, S>),

    /// Tuple constructor: `(a, b, c)` or record literal in tuple form.
    Tuple(Vec<Term<C, S>>),

    /// Tuple projection: `t.idx`. `idx` is the structural field index.
    TupleProj {
        tuple: Box<Term<C, S>>,
        idx: usize,
    },

    /// Array indexing: `arr[idx]`. The result aliases `array` for
    /// ownership analysis.
    Index {
        array: Box<Term<C, S>>,
        index: Box<Term<C, S>>,
    },

    /// Vector literal: `@[x, y, z, w]`.
    VecLit(Vec<Term<C, S>>),
}

/// The kind of loop (mirrors MIR::LoopKind).
#[derive(Debug, Clone)]
pub enum LoopKind<C: Payload = data::Empty, S: Payload = data::Empty> {
    /// For loop over an array: `for x in arr`.
    For {
        var: SymbolId,
        var_ty: Type<TypeName>,
        iter: Box<Term<C, S>>,
    },
    /// For loop with range bound: `for i < n`.
    ForRange {
        var: SymbolId,
        var_ty: Type<TypeName>,
        bound: Box<Term<C, S>>,
    },
    /// While loop: `while cond`.
    While {
        cond: Box<Term<C, S>>,
    },
}

// =============================================================================
// SOAC Types
// =============================================================================

/// A structured lambda with explicit parameters and return type.
#[derive(Debug, Clone)]
pub struct Lambda<C: Payload = data::Empty, S: Payload = data::Empty> {
    pub params: Vec<(SymbolId, Type<TypeName>)>,
    pub body: Box<Term<C, S>>,
    pub ret_ty: Type<TypeName>,
}

/// Lambda plus phase-varying SOAC-body data.
///
/// Before defunctionalization `data` is `()`. Closure-converted families store
/// an `ExplicitCaptures` value containing the environment threaded into the
/// body at SOAC lowering time.
#[derive(Debug, Clone)]
pub struct SoacBody<C: Payload = data::Empty, S: Payload = data::Empty> {
    pub lam: Lambda<C, S>,
    pub data: S::With<(SymbolId, Type<TypeName>, Term<C, S>)>,
}

/// An array-producing expression.
//
// One variant is phase-scoped — it is only valid in part of the
// pipeline, with the boundaries enforced at runtime via `unreachable!`
// in passes that can't see them:
//
// * `Zip` is constructed in `transform_soac_zip`, absorbed at
//   `transform_soac_map`, and anything escaping as a standalone term is
//   rewritten to `_w_tuple(...)` by `tlc::soa`. Post-SoA passes don't
//   meaningfully encounter it.
//
// A future refactor could narrow these via per-phase enum splits
// (`PreSoaArrayExpr` / `PostSoaArrayExpr`, etc.) so the invariants are
// type-enforced rather than runtime-checked. The cost is non-trivial —
// `Term`/`TermKind`/`SoacOp`/`Lambda` would need a phase parameter, so
// it cascades across the whole TLC pipeline. The current runtime checks
// are fine until that pays for itself.
#[derive(Debug, Clone)]
pub enum ArrayExpr<C: Payload = data::Empty, S: Payload = data::Empty> {
    /// A named array value — the canonical atom shape for a SOAC input,
    /// carrying the variable reference and the array's type. A SOAC consumes a
    /// producer only by name: the producer is let-bound and referenced here,
    /// so a producer cannot sit directly in an input position.
    Var(VarRef, Type<TypeName>),
    /// Logical zip — not materialized, consumed by enclosing Map.
    Zip(Vec<ArrayExpr<C, S>>),
    /// Literal small array.
    Literal(Vec<Term<C, S>>),
    /// Range / iota. `step` defaults to 1 when `None`.
    Range {
        start: Box<Term<C, S>>,
        len: Box<Term<C, S>>,
        step: Option<Box<Term<C, S>>>,
    },
}

impl<C: Payload, S: Payload> ArrayExpr<C, S> {
    /// `Var(Symbol(sym), _)` → `Some(sym)`. The canonical "named SOAC input"
    /// shape used by ownership and TLC→egglog conversion to recognize an entry
    /// parameter, intermediate, or let-bound result of a prior SOAC.
    pub fn as_named_ref(&self) -> Option<SymbolId> {
        if let ArrayExpr::Var(VarRef::Symbol(sym), _) = self {
            return Some(*sym);
        }
        None
    }

    pub(crate) fn dimension(&self) -> Option<Dimension> {
        match self {
            Self::Var(_, ty) => {
                Dimension::from_size(types::collection_size(types::strip_existentials(ty))?)
            }
            Self::Zip(xs) => xs.first()?.dimension(),
            Self::Literal(xs) => Some(Dimension::Constant(xs.len().try_into().ok()?)),
            Self::Range { len, .. } if len.ty != types::i32() => None,
            Self::Range { len, .. } => match &len.kind {
                TermKind::Var(VarRef::Symbol(v)) => Some(Dimension::Scalar(*v)),
                TermKind::IntLit(n) => Some(Dimension::Constant(n.parse().ok()?)),
                _ => None,
            },
        }
    }

    /// The array type of this input atom. `Var` carries its type verbatim
    /// (consumers that need the bare type strip uniqueness themselves);
    /// `Literal` is a composite array sized to its element count; `Range` a
    /// virtual array; `Zip` a virtual array of the tuple of its children's element
    /// types. This is the canonical array-type calculation shared by TLC
    /// representation passes and egglog lowering.
    pub fn array_type(&self) -> Type<TypeName> {
        use crate::types::{make_array1, no_buffer};
        let virtual_array = |elem: Type<TypeName>| {
            make_array1(
                elem,
                Type::Constructed(TypeName::ArrayVariantVirtual, vec![]),
                Type::Constructed(TypeName::SizePlaceholder, vec![]),
                no_buffer(),
            )
        };
        match self {
            ArrayExpr::Var(_, ty) => ty.clone(),
            ArrayExpr::Literal(terms) => make_array1(
                terms
                    .first()
                    .map(|t| t.ty.clone())
                    .unwrap_or_else(|| Type::Constructed(TypeName::Unit, vec![])),
                Type::Constructed(TypeName::ArrayVariantComposite, vec![]),
                Type::Constructed(TypeName::Size(terms.len()), vec![]),
                no_buffer(),
            ),
            ArrayExpr::Range { start, .. } => virtual_array(start.ty.clone()),
            ArrayExpr::Zip(children) => {
                let elems: Vec<Type<TypeName>> = children
                    .iter()
                    .map(|c| {
                        types::array_elem(&c.array_type())
                            .cloned()
                            .unwrap_or_else(|| Type::Constructed(TypeName::Unit, vec![]))
                    })
                    .collect();
                virtual_array(Type::Constructed(TypeName::Tuple(elems.len()), elems))
            }
        }
    }
}

/// A second-order array combinator (SOAC) operation.
///
/// `Reduce`, `Scan`, and `ReduceByIndex` parallelize freely on
/// the assumption that their reducer is associative (Futhark convention:
/// the caller asserts associativity by using the SOAC). The compiler
/// never verifies this — float reductions are reordered just like int
/// reductions, so the user accepts non-determinism on `+/f32` etc.
#[derive(Debug, Clone)]
pub enum SoacOp<C: Payload = data::Empty, S: Payload = data::Empty> {
    Map {
        width: Dimension,
        lam: SoacBody<C, S>,
        /// Parallel inputs. `inputs.len() == lam.lam.params.len()`.
        inputs: Vec<ArrayExpr<C, S>>,
    },
    Reduce {
        width: Dimension,
        op: SoacBody<C, S>,
        ne: Box<Term<C, S>>,
        input: ArrayExpr<C, S>,
    },
    Scan {
        width: Dimension,
        /// Pure, associative combiner for inclusive prefixes in input order.
        op: SoacBody<C, S>,
        /// The caller supplies a two-sided identity for the combiner.
        ne: Box<Term<C, S>>,
        input: ArrayExpr<C, S>,
    },
    Filter {
        width: Dimension,
        pred: SoacBody<C, S>,
        input: ArrayExpr<C, S>,
    },
    /// Indexed writes into `dest`: over the parallel `inputs`, `lam` yields an
    /// `(index, value)` pair per element, written as `dest[index] = value`.
    /// Plain `scatter(dest, is, vs)` carries the identity envelope
    /// `lam = λ(i, v) → (i, v)` with `inputs = [is, vs]`. egglog receives that
    /// callable ABI and owns any later producer composition.
    Scatter {
        width: Dimension,
        dest: Box<Term<C, S>>,
        lam: SoacBody<C, S>,
        inputs: Vec<ArrayExpr<C, S>>,
    },
    /// Capacity-bounded insertion into a `[bucket_count][capacity]a`
    /// destination. Every ranked item leaf is `(bucket_key, value)`.
    BucketScatter {
        dest: Box<Term<C, S>>,
        /// Identity at the surface, then available for ordinary producer
        /// composition just like Scatter's envelope.
        lam: SoacBody<C, S>,
        /// Arrays supplying the leaf generator. Each input records which
        /// logical bucket-scatter dimensions index its own array axes.
        inputs: Vec<ArrayExpr<C, S>>,
        input_dimensions: Vec<Vec<u8>>,
        domain_rank: u8,
    },
    FlatMap {
        width: Dimension,
        dest: Box<Term<C, S>>,
        lam: SoacBody<C, S>,
        inputs: Vec<ArrayExpr<C, S>>,
    },
    ScatterRanges {
        width: Dimension,
        dest: Box<Term<C, S>>,
        lam: SoacBody<C, S>,
        emit: SoacBody<C, S>,
        inputs: Vec<ArrayExpr<C, S>>,
    },
    /// General histogram update. egglog retains the reducer and neutral value;
    /// physical expansion currently emits a serial read-combine-write loop.
    ReduceByIndex {
        width: Dimension,
        dest: Box<Term<C, S>>,
        op: SoacBody<C, S>,
        ne: Box<Term<C, S>>,
        indices: ArrayExpr<C, S>,
        values: ArrayExpr<C, S>,
    },
}

// =============================================================================
// TLC Program
// =============================================================================

/// Metadata about how a definition should be lowered to MIR.
#[derive(Debug, Clone)]
pub enum DefMeta<E: Clone + std::fmt::Debug> {
    /// A regular function or constant.
    Function,
    /// A shader entry point with phase-varying entry-local information.
    EntryPoint(EntryPoint<E>),
    /// A lifted lambda produced during defunctionalization. Marks the def so
    /// later passes (inlining, etc.) can recognise it structurally
    /// instead of sniffing the symbol name.
    LiftedLambda,
}

/// Source declaration and compiler information for one shader entry point.
#[derive(Debug, Clone)]
pub struct EntryPoint<E: Clone + std::fmt::Debug> {
    pub declaration: Box<interface::EntryDecl>,
    pub data: E,
}

/// A dimension in normalized TLC refers to a scalar in scope, never a type variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dimension {
    /// Before normalization only. Replaced with a scalar or constant in ANF.
    Input,
    Constant(i32),
    Scalar(SymbolId),
}

impl Dimension {
    pub fn outer(ty: &Type<TypeName>) -> Option<Self> {
        Self::from_size(types::array_size(types::strip_existentials(ty))?)
    }

    fn from_size(size: &Type<TypeName>) -> Option<Self> {
        match size {
            Type::Constructed(TypeName::Size(n), _) => Some(Self::Constant((*n).try_into().ok()?)),
            Type::Constructed(TypeName::SizeValue(v), _) => Some(Self::Scalar(*v)),
            _ => None,
        }
    }

    fn refine(self, ty: &mut Type<TypeName>) {
        if let Type::Constructed(TypeName::Existential(_), args) = ty {
            return self.refine(&mut args[0]);
        }
        let Type::Constructed(TypeName::Array, args) = ty else {
            return;
        };
        args[2] = Type::Constructed(
            match self {
                Self::Constant(n) => TypeName::Size(n.try_into().expect("negative array dimension")),
                Self::Scalar(v) => TypeName::SizeValue(v),
                Self::Input => unreachable!("unnormalized array width"),
            },
            vec![],
        );
    }
}

impl<C: Payload, S: Payload> SoacOp<C, S> {
    /// Ranked writes have a separate multidimensional iteration domain.
    fn linear_domain_mut(&mut self) -> Option<(&mut Dimension, &mut ArrayExpr<C, S>)> {
        Some(match self {
            Self::Map { width, inputs, .. }
            | Self::Scatter { width, inputs, .. }
            | Self::FlatMap { width, inputs, .. }
            | Self::ScatterRanges { width, inputs, .. } => (width, &mut inputs[0]),
            Self::Scan { width, input, .. }
            | Self::Reduce { width, input, .. }
            | Self::Filter { width, input, .. } => (width, input),
            Self::ReduceByIndex { width, indices, .. } => (width, indices),
            Self::BucketScatter { .. } => return None,
        })
    }

    pub fn width(&self) -> Option<Dimension> {
        match self {
            Self::Map { width, .. }
            | Self::Scan { width, .. }
            | Self::Reduce { width, .. }
            | Self::Filter { width, .. }
            | Self::FlatMap { width, .. }
            | Self::Scatter { width, .. }
            | Self::ScatterRanges { width, .. }
            | Self::ReduceByIndex { width, .. } => Some(*width),
            Self::BucketScatter { .. } => None,
        }
    }
}

impl<C: Payload, S: Payload> Term<C, S> {
    /// Scalar operands referenced through the result type or iteration domain.
    fn size_uses(&self, mut visit: impl FnMut(SymbolId)) {
        fn walk(ty: &Type<TypeName>, visit: &mut impl FnMut(SymbolId)) {
            if let Type::Constructed(name, args) = ty {
                if let TypeName::SizeValue(n) = name {
                    visit(*n);
                }
                for t in args {
                    walk(t, visit);
                }
            }
        }
        walk(&self.ty, &mut visit);
        if let TermKind::Soac(op) = &self.kind {
            if let Some(Dimension::Scalar(n)) = op.width() {
                visit(n);
            }
        }
    }
}

/// A statement evaluates its operation once. Multiple binders destructure its tuple result.
#[derive(Debug, Clone)]
pub struct Statement<C: Payload = data::Empty, S: Payload = data::Empty> {
    pub outputs: Vec<(SymbolId, Type<TypeName>)>,
    pub operation: Term<C, S>,
}

/// The statements run in order. Results name the values that leave this scope.
#[derive(Debug, Clone)]
pub struct Body<C: Payload = data::Empty, S: Payload = data::Empty> {
    pub statements: Vec<Statement<C, S>>,
    pub results: Vec<Term<C, S>>,
}

impl<C: Payload, S: Payload> Body<C, S> {
    /// The single expression evaluated by a trivial body, if its full result is returned.
    pub(crate) fn sole_expression(&self) -> Option<&Term<C, S>> {
        match (self.statements.as_slice(), self.results.as_slice()) {
            ([], [one]) => Some(one),
            ([stmt], results) if stmt.outputs.len() == results.len() => {
                let mut bindings = stmt.outputs.iter().zip(results);
                let returned_in_order = bindings.all(|((name, _), value)| {
                    matches!(value.kind, TermKind::Var(VarRef::Symbol(v)) if v == *name)
                });
                returned_in_order.then_some(&stmt.operation)
            }
            _ => None,
        }
    }
}

/// A top-level definition in TLC.
#[derive(Debug, Clone)]
pub struct Def<F: Family> {
    pub data: F::DefinitionData,
    pub name: SymbolId,
    /// Source package whose declaration produced this definition.
    /// Derived compiler definitions inherit their source declaration's package;
    /// definitions without source-package lineage have no package.
    pub package: Option<PackageId>,
    pub ty: Type<TypeName>,
    pub body: Term<F::ClosureData, F::SoacBodyData>,
    pub meta: DefMeta<F::EntryData>,
    /// Number of arguments this function expects.
    pub arity: usize,
    pub param_diets: Vec<types::Diet>,
    pub return_diet: types::Diet,
}

/// A TLC program (collection of definitions).
#[derive(Debug, Clone)]
pub struct Program<Tag, F: Family, GlobalContext> {
    pub defs: Vec<Def<F>>,
    /// Symbol table: maps SymbolId to original name (for errors/debugging).
    pub symbols: SymbolTable,
    /// The sole allocator for terms added to this program.
    term_ids: TermIdSource,
    /// Program-wide state available at this exact pipeline checkpoint.
    pub global_context: GlobalContext,
    pub(crate) state: std::marker::PhantomData<fn() -> Tag>,
}

impl<Tag, F: Family, GlobalContext> Program<Tag, F, GlobalContext> {
    /// Assemble a TLC program from nodes and the allocator that created them.
    pub(crate) fn from_parts(
        defs: Vec<Def<F>>,
        symbols: SymbolTable,
        term_ids: TermIdSource,
        global_context: GlobalContext,
    ) -> Self {
        Self {
            defs,
            symbols,
            term_ids,
            global_context,
            state: std::marker::PhantomData,
        }
    }

    /// Allocate a term ID from this program's unique ID domain.
    pub fn next_term_id(&mut self) -> TermId {
        self.term_ids.next_id()
    }

    /// Change only the program's typestate when both stages select exactly the
    /// same stored tree family and global context.
    ///
    /// Read-only validation passes use this after proving their invariant. No
    /// tree nodes, vectors, symbol tables, or allocator state are rebuilt.
    pub fn retag<NewTag>(self) -> Program<NewTag, F, GlobalContext> {
        Program::from_parts(self.defs, self.symbols, self.term_ids, self.global_context)
    }

    /// Assert no def body contains nested Apps.
    pub fn assert_flat_apps(&self) {
        for def in &self.defs {
            let name = self.symbols.get(def.name).cloned().unwrap_or_else(|| format!("{:?}", def.name));
            def.body.assert_flat_apps_in(&name);
        }
    }
}

/// Parts of a TLC program, without the symbol table.
/// Returned by `Transformer::transform_program` when the caller owns the symbol table.
#[derive(Debug, Clone)]
pub struct ProgramParts<F: Family> {
    pub defs: Vec<Def<F>>,
}

impl<F: Family> ProgramParts<F> {
    /// Combine with a symbol table to create a complete Program.
    pub fn with_symbols<Tag, GlobalContext>(
        self,
        symbols: SymbolTable,
        term_ids: TermIdSource,
        global_context: GlobalContext,
    ) -> Program<Tag, F, GlobalContext> {
        Program::from_parts(self.defs, symbols, term_ids, global_context)
    }
}

impl<Tag, F: Family, GlobalContext> Program<Tag, F, GlobalContext> {
    /// Infallible form of [`Program::try_rebuild`].
    pub fn rebuild<NewTag, NewFamily, NewGlobalContext>(
        self,
        map_global: impl FnOnce(GlobalContext) -> NewGlobalContext,
        mut map_def: impl FnMut(Def<F>, &mut TermIdSource) -> Def<NewFamily>,
    ) -> Program<NewTag, NewFamily, NewGlobalContext>
    where
        NewFamily: Family,
    {
        let Program {
            defs,
            symbols,
            mut term_ids,
            global_context,
            state: _,
        } = self;
        Program {
            defs: defs.into_iter().map(|def| map_def(def, &mut term_ids)).collect(),
            symbols,
            term_ids,
            global_context: map_global(global_context),
            state: std::marker::PhantomData,
        }
    }

    /// Consume this program into another phase, preserving the symbol tables
    /// and the single program-owned term-ID allocator.
    ///
    /// The caller supplies only the pieces that can vary across a phase
    /// boundary: global data and definition reconstruction. A definition
    /// mapper can move unchanged subtrees directly whenever the source and
    /// destination field types agree.
    pub fn try_rebuild<NewTag, NewFamily, NewGlobalContext, E>(
        self,
        map_global: impl FnOnce(GlobalContext) -> Result<NewGlobalContext, E>,
        mut map_def: impl FnMut(Def<F>, &mut TermIdSource) -> Result<Def<NewFamily>, E>,
    ) -> Result<Program<NewTag, NewFamily, NewGlobalContext>, E>
    where
        NewFamily: Family,
    {
        let Program {
            defs,
            symbols,
            mut term_ids,
            global_context,
            state: _,
        } = self;
        let global_context = map_global(global_context)?;
        let defs =
            defs.into_iter().map(|def| map_def(def, &mut term_ids)).collect::<Result<Vec<_>, _>>()?;
        Ok(Program {
            defs,
            symbols,
            term_ids,
            global_context,
            state: std::marker::PhantomData,
        })
    }
}

/// Build a var-reference `Term` for a SOAC-input atom (`Var(vr, ty)`), for
/// passes that walk a SOAC input as a `Term` (ownership analysis, substitution,
/// egglog conversion). A SOAC-input atom has no span of its own, but it still
/// gets a real pass-local `TermId` so synthetic terms never alias on a sentinel
/// placeholder.
pub fn atom_var_term<C: Payload, S: Payload>(
    vr: VarRef,
    ty: Type<TypeName>,
    term_ids: &mut TermIdSource,
) -> Term<C, S> {
    Term::fresh(term_ids, ty, Span::generated(), TermKind::Var(vr))
}

pub(crate) fn synthetic_atom_var_term<C: Payload, S: Payload>(
    vr: VarRef,
    ty: Type<TypeName>,
) -> Term<C, S> {
    Term {
        id: TermId::SYNTHETIC,
        ty,
        span: Span::generated(),
        kind: TermKind::Var(vr),
    }
}

/// Convert a `Term` standing in a SOAC-input position into an input atom: a bare
/// name stays a name; an array expression is itself an atom; a tuple-of-arrays
/// (the SoA form of a `zip`) becomes a `Zip` of atoms. Used where a `Term`-level
/// rewrite (substitution, inlining) lands on a SOAC input and the result must be
/// re-atomized. A producer term has no atomic form for an input position.
pub fn term_as_input_atom<C: Payload, S: Payload>(t: Term<C, S>) -> ArrayExpr<C, S> {
    match t.kind {
        TermKind::Var(vr) => ArrayExpr::Var(vr, t.ty),
        TermKind::ArrayExpr(ae) => ae,
        TermKind::Tuple(elems) => ArrayExpr::Zip(elems.into_iter().map(term_as_input_atom).collect()),
        other => panic!("ANF: cannot use a non-atom term as a SOAC input: {other:?}"),
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod mod_tests;

#[cfg(test)]
#[path = "term_rewriter_tests.rs"]
mod term_rewriter_tests;
