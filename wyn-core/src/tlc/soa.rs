//! Structure-of-Arrays (SoA) lowering for TLC.
//!
//! This pass normalizes the concrete shapes exposed by specialization and inlining:
//!
//! 1. **SoA transform**: Rewrites `[n](A,B)` (array of tuples) into `([n]A, [n]B)`
//!    (tuple of arrays) for local arrays. Operations on array-of-tuple types
//!    (index, array_with, array_lit, uninit, length) operate on the distributed components.
//!
//! 2. Converts standalone `zip(a, b)` into tuple construction. A map over a named
//!    tuple of arrays receives one input and callback parameter per column, just like a map over zip.
//!
//! Runs once, after monomorphization and helper inlining, before fusion and
//! defunctionalization. Storage-backed arrays retain their declared layout.

use super::data::Empty;
use super::stage::Monomorphized;
use super::{
    clone_term_with_fresh_ids, ArrayExpr, Bindings, RewriteDecision, Term, TermId, TermIdSource, TermKind,
    TermRewriter, VarRef,
};
use crate::ast::{Span, TypeName};
use crate::builtins::catalog;
use crate::tlc;
use crate::types::{self, TypeExt};
use crate::SymbolTable;
use polytype::Type;

/// Monomorphic TLC after SoA lowering and SOAC binding normalization.
#[derive(Debug, Clone, Copy)]
pub enum SoacsAnfNormalizedTag {}
pub type SoacsAnfNormalized =
    super::Program<SoacsAnfNormalizedTag, super::monomorphize::Monomorphic, super::context::RewriteGlobal>;

// =============================================================================
// Type rewriting
// =============================================================================

/// Recursively rewrite types so that `Array[Tuple(n)(T1..Tn), v, s]`
/// becomes `Tuple(n)(Array[soa(T1), v, s], …, Array[soa(Tn), v, s])`.
///
/// Field access is positional by now. Keep names in entry declarations only.
pub fn soa_type(ty: &Type<TypeName>) -> Type<TypeName> {
    match ty {
        // Entry-backed arrays retain their declared AoS representation. A
        // single storage resource cannot be rewritten into a tuple of arrays
        // without also changing its ABI into multiple buffers. Generated and
        // function-local composite arrays remain eligible for SoA.
        _ if is_storage_backed_array(ty) => {
            let mut storage = ty.clone();
            types::normalize_shader_type(&mut storage);
            storage
        }
        Type::Constructed(TypeName::Record(_), fields) => {
            types::tuple(fields.iter().map(soa_type).collect())
        }
        _ if ty.is_array() => {
            let Some(tensor) = ty.as_tensor() else {
                return ty.clone();
            };
            let Some(storage) = ty.array_storage() else {
                return ty.clone();
            };
            let elem = soa_type(tensor.elem);
            let dims = tensor.dims;
            // An inline value has no buffer identity. Resolve both slots together
            // so selecting a row never requires a copy to change a region variable.
            let (variant, region) = match storage.variant {
                Type::Variable(_) | Type::Constructed(TypeName::ArrayVariantComposite, _) => {
                    (types::array_variant_composite(), types::no_buffer())
                }
                v => (v.clone(), storage.region.clone()),
            };

            // If the element type is a tuple, distribute the array into each component.
            // Recursively apply soa_type to each distributed array, so nested
            // array-of-tuples like [n](int, vec3) get further distributed.
            if let Type::Constructed(TypeName::Tuple(n), ref component_types) = elem {
                let distributed: Vec<Type<TypeName>> = component_types
                    .iter()
                    .map(|ct| soa_type(&array_type(ct.clone(), variant.clone(), dims, region.clone())))
                    .collect();
                Type::Constructed(TypeName::Tuple(n), distributed)
            } else {
                array_type(elem, variant, dims, region)
            }
        }
        Type::Constructed(name, args) => {
            // For other constructed types (Vec, Mat, scalars, etc.), recurse into args
            let rewritten: Vec<Type<TypeName>> = args.iter().map(soa_type).collect();
            Type::Constructed(name.clone(), rewritten)
        }
        Type::Variable(_) => ty.clone(),
    }
}

fn array_type(
    elem: Type<TypeName>,
    variant: Type<TypeName>,
    dims: &[Type<TypeName>],
    region: Type<TypeName>,
) -> Type<TypeName> {
    let mut args = Vec::with_capacity(dims.len() + 3);
    args.push(elem);
    args.push(variant);
    args.extend_from_slice(dims);
    args.push(region);
    Type::Constructed(TypeName::Array, args)
}

fn is_storage_backed_array(ty: &Type<TypeName>) -> bool {
    matches!(ty.array_buffer(), Some(Type::Constructed(TypeName::Buffer(_), _)))
}

/// Rebuild operations from already-lowered children. Generated terms carry
/// their final types and are never fed back through the source transformation.
struct SoaTransformer<'a, 'ids> {
    term_ids: &'ids mut TermIdSource,
    symbols: &'a mut SymbolTable,
}

mod body;
pub(crate) use body::{output_type, result_type};

impl SoaTransformer<'_, '_> {
    fn normalize_map_inputs(&mut self, mut term: Term, outer: &mut Bindings<Empty, Empty>) -> Term {
        let TermKind::Soac(tlc::SoacOp::Map {
            width,
            mut lam,
            mut inputs,
        }) = term.kind
        else {
            return term;
        };
        // Expand from the right so each index still names its original callback parameter.
        for i in (0..inputs.len()).rev() {
            let ArrayExpr::Var(reference, ty @ Type::Constructed(TypeName::Tuple(n), _)) = &inputs[i]
            else {
                continue;
            };
            lam.lam = lam.lam.split_tuple_param(i, *n, self.symbols, self.term_ids);
            let tuple = self.term(ty.clone(), term.span, TermKind::Var(*reference));
            let columns = (0..*n).map(|field| {
                let projected = self.project(&tuple, field, term.span);
                outer.input(projected, self.symbols, self.term_ids)
            });
            inputs.splice(i..=i, columns);
        }
        term.kind = TermKind::Soac(tlc::SoacOp::Map { width, lam, inputs });
        term
    }

    fn structural_replacement(&mut self, term: &Term) -> Option<Term> {
        let span = term.span;
        let known = catalog().known();
        match &term.kind {
            TermKind::Index { array, index }
                if matches!(array.ty, Type::Constructed(TypeName::Tuple(_), _)) =>
            {
                let mut bindings = Bindings::new();
                let array = bindings.name((**array).clone(), "_soa_array", self.symbols, self.term_ids);
                let index = bindings.name((**index).clone(), "_soa_index", self.symbols, self.term_ids);
                let result = self.distribute_index(&array, &index, None, &term.ty, span);
                Some(bindings.finish(result, self.term_ids))
            }
            TermKind::App { func, args } => {
                let id = tlc::var_term_builtin_id(func, self.symbols)?;
                if id == known.slice
                    && args.len() == 3
                    && matches!(args[0].ty, Type::Constructed(TypeName::Tuple(_), _))
                {
                    let mut bindings = Bindings::new();
                    let array = bindings.name(args[0].clone(), "_soa_array", self.symbols, self.term_ids);
                    let start = bindings.name(args[1].clone(), "_soa_start", self.symbols, self.term_ids);
                    let end = bindings.name(args[2].clone(), "_soa_end", self.symbols, self.term_ids);
                    let result = self.distribute_index(&array, &start, Some(&end), &term.ty, span);
                    return Some(bindings.finish(result, self.term_ids));
                }
                if (id == known.array_with || id == known.array_with_in_place)
                    && args.len() == 3
                    && matches!(args[0].ty, Type::Constructed(TypeName::Tuple(_), _))
                {
                    let mut bindings = Bindings::new();
                    let array = bindings.name(args[0].clone(), "_soa_array", self.symbols, self.term_ids);
                    let index = bindings.name(args[1].clone(), "_soa_index", self.symbols, self.term_ids);
                    let value = bindings.name(args[2].clone(), "_soa_value", self.symbols, self.term_ids);
                    let result = self.distribute_update(&array, &index, &value, span);
                    return Some(bindings.finish(result, self.term_ids));
                }
                if id == known.length
                    && args.len() == 1
                    && matches!(args[0].ty, Type::Constructed(TypeName::Tuple(_), _))
                {
                    let mut bindings = Bindings::new();
                    let mut array =
                        bindings.name(args[0].clone(), "_soa_array", self.symbols, self.term_ids);
                    while matches!(array.ty, Type::Constructed(TypeName::Tuple(_), _)) {
                        array = self.project(&array, 0, span);
                    }
                    let result = self.builtin_call(known.length, vec![array], term.ty.clone(), span);
                    return Some(bindings.finish(result, self.term_ids));
                }
                None
            }
            TermKind::Var(VarRef::Builtin { id, .. })
                if *id == known.uninit && matches!(term.ty, Type::Constructed(TypeName::Tuple(_), _)) =>
            {
                Some(self.distribute_uninit(&term.ty, span))
            }
            TermKind::ArrayExpr(array @ ArrayExpr::Zip(_)) => Some(self.array_value(array, &term.ty, span)),
            TermKind::ArrayExpr(ArrayExpr::Literal(elements))
                if matches!(term.ty, Type::Constructed(TypeName::Tuple(_), _)) =>
            {
                Some(self.literal_value(elements, &term.ty, span))
            }
            _ => None,
        }
    }

    /// Distribute through the target layout, including nested tuple components.
    /// The operands are references, so distribution never repeats a computation.
    fn distribute_index(
        &mut self,
        array: &Term,
        index: &Term,
        end: Option<&Term>,
        result_ty: &Type<TypeName>,
        span: Span,
    ) -> Term {
        if let Type::Constructed(TypeName::Tuple(_), fields) = result_ty {
            // A storage-backed array of tuples remains an array and is indexed
            // directly, even when its element/result type is a tuple.
            if matches!(array.ty, Type::Constructed(TypeName::Tuple(_), _)) {
                let fields = fields
                    .iter()
                    .enumerate()
                    .map(|(i, field_ty)| {
                        let component = self.project(array, i, span);
                        self.distribute_index(&component, index, end, field_ty, span)
                    })
                    .collect();
                return self.tuple(fields, span);
            }
        }
        let array = clone_term_with_fresh_ids(array, self.term_ids);
        let index = clone_term_with_fresh_ids(index, self.term_ids);
        if let Some(end) = end {
            let end = clone_term_with_fresh_ids(end, self.term_ids);
            return self.builtin_call(
                catalog().known().slice,
                vec![array, index, end],
                result_ty.clone(),
                span,
            );
        }
        self.term(
            result_ty.clone(),
            span,
            TermKind::Index {
                array: Box::new(array),
                index: Box::new(index),
            },
        )
    }

    fn distribute_update(&mut self, array: &Term, index: &Term, value: &Term, span: Span) -> Term {
        if let Type::Constructed(TypeName::Tuple(n), _) = &array.ty {
            let fields = (0..*n)
                .map(|i| {
                    let array = self.project(array, i, span);
                    let value = self.project(value, i, span);
                    self.distribute_update(&array, index, &value, span)
                })
                .collect();
            return self.tuple(fields, span);
        }
        let args = [array, index, value]
            .into_iter()
            .map(|term| clone_term_with_fresh_ids(term, self.term_ids))
            .collect();
        self.builtin_call(catalog().known().array_with, args, array.ty.clone(), span)
    }

    fn literal_value(&mut self, elements: &[Term], result_ty: &Type<TypeName>, span: Span) -> Term {
        let mut bindings = Bindings::new();
        let elements: Vec<_> = elements
            .iter()
            .map(|element| bindings.name(element.clone(), "_soa_element", self.symbols, self.term_ids))
            .collect();
        let result = self.distribute_literal(&elements, result_ty, span);
        bindings.finish(result, self.term_ids)
    }

    fn distribute_literal(&mut self, elements: &[Term], result_ty: &Type<TypeName>, span: Span) -> Term {
        if let Type::Constructed(TypeName::Tuple(_), fields) = result_ty {
            let fields = fields
                .iter()
                .enumerate()
                .map(|(i, field_ty)| {
                    let projected: Vec<_> =
                        elements.iter().map(|element| self.project(element, i, span)).collect();
                    self.distribute_literal(&projected, field_ty, span)
                })
                .collect();
            return self.tuple(fields, span);
        }
        let elements =
            elements.iter().map(|element| clone_term_with_fresh_ids(element, self.term_ids)).collect();
        self.term(
            result_ty.clone(),
            span,
            TermKind::ArrayExpr(ArrayExpr::Literal(elements)),
        )
    }

    fn distribute_uninit(&mut self, ty: &Type<TypeName>, span: Span) -> Term {
        if let Type::Constructed(TypeName::Tuple(_), fields) = ty {
            let fields = fields.iter().map(|ty| self.distribute_uninit(ty, span)).collect();
            self.tuple(fields, span)
        } else {
            self.builtin_call(catalog().known().uninit, vec![], ty.clone(), span)
        }
    }

    /// Turn a standalone array atom into a value with its own component type.
    /// Its child terms and named-atom types have already been lowered.
    fn array_value(&mut self, array: &ArrayExpr, ty: &Type<TypeName>, span: Span) -> Term {
        match array {
            ArrayExpr::Var(reference, ty) => self.term(ty.clone(), span, TermKind::Var(*reference)),
            ArrayExpr::Zip(inputs) => {
                let Type::Constructed(TypeName::Tuple(_), fields) = ty else {
                    panic!("lowered zip type")
                };
                assert_eq!(inputs.len(), fields.len(), "zip layout arity");
                let values = inputs
                    .iter()
                    .zip(fields)
                    .map(|(input, ty)| self.array_value(input, ty, span))
                    .collect();
                self.tuple(values, span)
            }
            ArrayExpr::Literal(elements) if matches!(ty, Type::Constructed(TypeName::Tuple(_), _)) => {
                self.literal_value(elements, ty, span)
            }
            _ => {
                let term = self.term(ty.clone(), span, TermKind::ArrayExpr(array.clone()));
                let id = term.id;
                term.map_children(id, &mut |child| tlc::refresh_term_ids(child, self.term_ids))
            }
        }
    }

    fn term(&mut self, ty: Type<TypeName>, span: Span, kind: TermKind) -> Term {
        Term::fresh(self.term_ids, ty, span, kind)
    }

    fn tuple(&mut self, fields: Vec<Term>, span: Span) -> Term {
        let ty = Type::Constructed(
            TypeName::Tuple(fields.len()),
            fields.iter().map(|field| field.ty.clone()).collect(),
        );
        self.term(ty, span, TermKind::Tuple(fields))
    }

    fn project(&mut self, tuple: &Term, idx: usize, span: Span) -> Term {
        let Type::Constructed(TypeName::Tuple(_), fields) = &tuple.ty else {
            panic!("tuple projection input")
        };
        let ty = fields[idx].clone();
        let tuple = Box::new(clone_term_with_fresh_ids(tuple, self.term_ids));
        self.term(ty, span, TermKind::TupleProj { tuple, idx })
    }

    fn builtin_call(
        &mut self,
        id: crate::builtins::BuiltinId,
        args: Vec<Term>,
        result_ty: Type<TypeName>,
        span: Span,
    ) -> Term {
        let ty = tlc::curried_function_type(args.iter().map(|arg| &arg.ty), &result_ty);
        let func = self.term(ty, span, TermKind::Var(VarRef::Builtin { id, overload_idx: 0 }));
        if args.is_empty() {
            return func;
        }
        self.term(
            result_ty,
            span,
            TermKind::App {
                func: Box::new(func),
                args,
            },
        )
    }
}

impl TermRewriter<Empty, Empty> for SoaTransformer<'_, '_> {
    fn next_term_id(&mut self) -> TermId {
        self.term_ids.next_id()
    }

    fn rewrite_node_before_children(&mut self, term: &mut Term) -> RewriteDecision {
        // A nullary uninit denotes the value itself. Consume its call edge
        // before lowering so distribution happens at the value position,
        // rather than turning the callee into a tuple of component values.
        if let TermKind::App { func, args } = &term.kind {
            if args.is_empty()
                && tlc::var_term_builtin_id(func, self.symbols) == Some(catalog().known().uninit)
            {
                term.kind = func.kind.clone();
                return RewriteDecision::Changed;
            }
        }
        RewriteDecision::Unchanged
    }

    fn rewrite_owned_node(&mut self, mut term: Term) -> (Term, RewriteDecision) {
        // Child expressions are already in the target representation. Rewrite
        // this node's annotations and construct its target operation together.
        term.rewrite_node_types(&mut soa_type);
        let mut map_inputs = Bindings::new();
        term = self.normalize_map_inputs(term, &mut map_inputs);
        if let Some(replacement) = self.structural_replacement(&term) {
            term = replacement;
        }
        term = map_inputs.finish(term, self.term_ids);
        (term, RewriteDecision::Changed)
    }
}

// =============================================================================
// Public API
// =============================================================================

/// Normalize concrete array shapes after specialization and helper expansion.
///
/// 1. Rewrites `[n](A,B)` types to `([n]A, [n]B)` and adjusts all operations
///    that touch array-of-tuple types.
/// 2. Converts standalone Zip to tuple construction.
/// 3. Emits ordered, typed statements and explicit results in each lexical body.
pub fn normalize_soacs(mut program: Monomorphized) -> SoacsAnfNormalized {
    let mut transformer = SoaTransformer {
        term_ids: &mut program.term_ids,
        symbols: &mut program.symbols,
    };
    crate::map_in_place(&mut program.defs, |mut def| {
        def.ty = soa_type(&def.ty);
        def.body = def.body.rewrite_owned(&mut transformer);
        def.body = transformer.function_body(def.body);
        super::copy_elimination::run(&mut def.body, transformer.symbols);
        def
    });
    program.retag()
}
// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
#[path = "soa_transform_tests.rs"]
mod soa_transform_tests;
