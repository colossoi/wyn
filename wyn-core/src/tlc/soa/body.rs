//! Normalize strict expressions into bindings within each independently evaluated body.
use super::*;
use crate::tlc::traversal::map_loop_kind_children;
use crate::tlc::{Body, Dimension, LetBinding, LoopKind, SoacOp, Statement};
use crate::{LookupMap, SymbolId};

type BindingsInScope = LookupMap<SymbolId, Term>;

impl SoaTransformer<'_, '_> {
    pub(super) fn function_body(&mut self, term: Term) -> Term {
        self.function(term, &mut BindingsInScope::default())
    }

    fn function(&mut self, term: Term, env: &mut BindingsInScope) -> Term {
        self.lambda(term, env, Vec::new(), &mut LookupMap::default())
    }

    fn lambda(
        &mut self,
        mut body: Term,
        env: &mut BindingsInScope,
        mut statements: Vec<Statement>,
        sizes: &mut LookupMap<Type<TypeName>, Dimension>,
    ) -> Term {
        if let TermKind::Lambda(mut lam) = body.kind {
            for (v, ty) in &lam.params {
                if crate::types::strip_existentials(ty).is_array() && Dimension::outer(ty).is_none() {
                    let arg = self.term(ty.clone(), body.span, TermKind::Var(VarRef::Symbol(*v)));
                    let mut value = clone_term_with_fresh_ids(&arg, self.term_ids);
                    // Parameters quantified over the same size share one scalar.
                    let width = match ty.array_size() {
                        Some(d @ (Type::Variable(_) | Type::Constructed(TypeName::SizeVar(_), _))) => {
                            *sizes.entry(d.clone()).or_insert_with(|| self.length(arg, &mut statements))
                        }
                        _ => self.length(arg, &mut statements),
                    };
                    width.refine(&mut value.ty);
                    env.insert(*v, value);
                }
            }
            lam.body = Box::new(self.lambda(*lam.body, env, statements, sizes));
            body.kind = TermKind::Lambda(lam);
            return body;
        }
        self.normalize_region(body, env, statements)
    }

    fn region(&mut self, term: Term, env: &mut BindingsInScope) -> Term {
        self.normalize_region(term, env, Vec::new())
    }

    fn normalize_region(
        &mut self,
        term: Term,
        env: &mut BindingsInScope,
        mut statements: Vec<Statement>,
    ) -> Term {
        let (ty, span) = (term.ty.clone(), term.span);
        let mut result = self.value(term, env, &mut statements);
        // Returning a tuple parameter exposes the same result slots as constructing the tuple here.
        if matches!(&result.ty, Type::Constructed(TypeName::Tuple(_), fields) if fields.len() > 1)
            && !matches!(result.kind, TermKind::Tuple(_))
        {
            result = self.bind_operation(result, &mut statements);
        }
        let results = match result.kind {
            TermKind::Tuple(parts) => parts,
            _ => vec![result],
        };
        let ty = if crate::types::strip_existentials(&ty).is_array() || results.len() > 1 {
            result_type(&results)
        } else {
            ty
        };
        self.term(ty, span, TermKind::Body(Body { statements, results }))
    }

    fn value(&mut self, term: Term, env: &mut BindingsInScope, out: &mut Vec<Statement>) -> Term {
        match term.kind {
            TermKind::Let { name, rhs, body, .. } => {
                let value = self.value(*rhs, env, out);
                let old = env.insert(name, value);
                let body = self.value(*body, env, out);
                if let Some(old) = old {
                    env.insert(name, old);
                } else {
                    env.remove(&name);
                }
                return body;
            }
            TermKind::Loop {
                loop_var,
                loop_var_ty,
                init,
                init_bindings,
                kind,
                body,
            } => {
                let init = self.value(*init, env, out);
                let repeated = matches!(kind, LoopKind::While { .. });
                let kind = map_loop_kind_children(kind, &mut |v| {
                    if repeated {
                        self.region(v, env)
                    } else {
                        self.value(v, env, out)
                    }
                });
                // The seed and bound are named. Inline a single step in this
                // scope so all projections see the same incoming state.
                if let LoopKind::ForRange { var, var_ty, bound } = &kind {
                    if let TermKind::IntLit(n) = &bound.kind {
                        match n.parse::<i32>() {
                            Ok(..=0) => return init,
                            Ok(1) => {
                                let zero = self.scalar(Dimension::Constant(0), bound.span);
                                let mut bindings = Bindings::new();
                                let seed = (loop_var, loop_var_ty, init);
                                let index = (*var, var_ty.clone(), zero);
                                for (name, name_ty, rhs) in
                                    [seed].into_iter().chain(init_bindings).chain([index])
                                {
                                    bindings.push(LetBinding {
                                        name,
                                        name_ty,
                                        rhs,
                                        span: term.span,
                                    });
                                }
                                let step = bindings.finish(*body, self.term_ids);
                                return self.value(step, env, out);
                            }
                            _ => {}
                        }
                    }
                }
                let init_bindings = init_bindings
                    .into_iter()
                    .map(|(v, ty, projection)| (v, ty, self.region(projection, env)))
                    .collect();
                let kind = TermKind::Loop {
                    loop_var,
                    loop_var_ty,
                    init: Box::new(init),
                    init_bindings,
                    kind,
                    body: Box::new(self.region(*body, env)),
                };
                return self.bind_operation(Term { kind, ..term }, out);
            }
            TermKind::Var(VarRef::Symbol(sym)) if env.contains_key(&sym) => {
                let mut value = clone_term_with_fresh_ids(&env[&sym], self.term_ids);
                let dim = Dimension::outer(&value.ty);
                value.ty = term.ty;
                if let Some(d) = dim {
                    d.refine(&mut value.ty);
                }
                return value;
            }
            TermKind::Lambda(_) => {
                let lam = self.function(term, env);
                return self.bind_operation(lam, out);
            }
            TermKind::TupleProj { tuple, idx } => {
                let tuple = self.value(*tuple, env, out);
                if let TermKind::Tuple(parts) = tuple.kind {
                    return parts.into_iter().nth(idx).expect("typed tuple projection");
                }
                let op = self.term(
                    term.ty,
                    term.span,
                    TermKind::TupleProj {
                        tuple: Box::new(tuple),
                        idx,
                    },
                );
                return self.bind_operation(op, out);
            }
            _ => {}
        }
        // Only strict operands may contribute statements to the current body.
        let mut nested = Vec::new();
        match &term.kind {
            TermKind::If {
                then_branch,
                else_branch,
                ..
            } => nested.extend([then_branch.id, else_branch.id]),
            TermKind::Soac(op) => match op {
                SoacOp::Map { lam, .. }
                | SoacOp::Scatter { lam, .. }
                | SoacOp::FlatMap { lam, .. }
                | SoacOp::BucketScatter { lam, .. } => nested.push(lam.lam.body.id),
                SoacOp::Scan { op, .. } | SoacOp::Reduce { op, .. } | SoacOp::ReduceByIndex { op, .. } => {
                    nested.push(op.lam.body.id)
                }
                SoacOp::Filter { pred, .. } => nested.push(pred.lam.body.id),
                SoacOp::ScatterRanges { lam, emit, .. } => {
                    nested.extend([lam.lam.body.id, emit.lam.body.id])
                }
            },
            _ => {}
        }
        let id = term.id;
        let mut op = term.map_children(id, &mut |child| {
            if nested.contains(&child.id) {
                self.region(child, env)
            } else {
                self.value(child, env, out)
            }
        });
        match &op.kind {
            TermKind::Var(_)
            | TermKind::BinOp(_)
            | TermKind::UnOp(_)
            | TermKind::Extern(_)
            | TermKind::IntLit(_)
            | TermKind::FloatLit(_)
            | TermKind::UnitLit
            | TermKind::BoolLit(_)
            | TermKind::Tuple(_) => return op,
            _ => {}
        }
        if let Some(value) = self.shape_query(&op, out) {
            return value;
        }
        if let TermKind::If {
            then_branch,
            else_branch,
            ..
        } = &mut op.kind
        {
            let (TermKind::Body(a), TermKind::Body(b)) = (&mut then_branch.kind, &mut else_branch.kind)
            else {
                unreachable!()
            };
            // Keep tuple structure at uses. At the join each leaf has one slot.
            for arm in [&mut *a, &mut *b] {
                let results = std::mem::take(&mut arm.results);
                for v in results {
                    self.flatten_result(v, &mut arm.results);
                }
            }
            assert_eq!(a.results.len(), b.results.len());
            let (mut outputs, mut context) = (Vec::new(), Vec::new());
            let result = self.join_result(&op.ty, op.span, a, b, &mut outputs, &mut context);
            then_branch.ty = result_type(&a.results);
            else_branch.ty = result_type(&b.results);
            outputs.extend(context);
            op.ty = output_type(&outputs);
            out.push(Statement {
                outputs,
                operation: op,
            });
            return result;
        }
        if let TermKind::Soac(soac) = &mut op.kind {
            if let Some((width, input)) = soac.linear_domain_mut() {
                *width = self.domain(input, op.span, out);
            }
            if matches!(soac, SoacOp::Map { .. } | SoacOp::Scan { .. }) {
                let width = soac.width().unwrap();
                match &mut op.ty {
                    Type::Constructed(TypeName::Tuple(_), fields) => {
                        fields.iter_mut().for_each(|ty| width.refine(ty))
                    }
                    ty => width.refine(ty),
                }
            }
        } else if let TermKind::Copy(value) = &op.kind {
            if let Some(n) = Dimension::outer(&value.ty) {
                n.refine(&mut op.ty);
            }
        }
        self.bind_results(op, out)
    }

    fn scalar(&mut self, dim: Dimension, span: Span) -> Term {
        let kind = match dim {
            Dimension::Input => unreachable!(),
            Dimension::Constant(n) => TermKind::IntLit(n.to_string()),
            Dimension::Scalar(v) => TermKind::Var(VarRef::Symbol(v)),
        };
        self.term(crate::types::i32(), span, kind)
    }

    fn length(&mut self, array: Term, out: &mut Vec<Statement>) -> Dimension {
        let span = array.span;
        let query = self.builtin_call(catalog().known().length, vec![array], crate::types::i32(), span);
        self.bind_size(query, out)
    }

    fn bind_size(&mut self, operation: Term, out: &mut Vec<Statement>) -> Dimension {
        let size = self.bind_operation(operation, out);
        let TermKind::Var(VarRef::Symbol(n)) = size.kind else {
            unreachable!()
        };
        Dimension::Scalar(n)
    }

    fn domain(&mut self, input: &mut ArrayExpr, span: Span, out: &mut Vec<Statement>) -> Dimension {
        if let Some(width) = input.dimension() {
            // Bind a dynamic range independently. Discarding the map must
            // preserve the range's length check.
            if matches!(input, ArrayExpr::Range { .. }) && matches!(width, Dimension::Scalar(_)) {
                let mut ty = input.array_type();
                width.refine(&mut ty);
                let range = self.array_value(input, &ty, span);
                *input = tlc::term_as_input_atom(self.bind_operation(range, out));
            }
            return width;
        }
        match input {
            ArrayExpr::Zip(parts) => self.domain(&mut parts[0], span, out),
            ArrayExpr::Var(v, ty) => {
                let arg = self.term(ty.clone(), span, TermKind::Var(*v));
                let width = self.length(arg, out);
                width.refine(ty);
                width
            }
            ArrayExpr::Range { len, .. } => {
                // Convert only the width. The descriptor keeps its element type.
                let Type::Constructed(source, _) = &len.ty else {
                    unreachable!()
                };
                let convert = catalog().conversion(&TypeName::Int(32), source).expect("integer range");
                let arg = clone_term_with_fresh_ids(len, self.term_ids);
                let cast = self.builtin_call(convert, vec![arg], crate::types::i32(), span);
                self.bind_size(cast, out)
            }
            ArrayExpr::Literal(_) => unreachable!("literal width"),
        }
    }

    fn shape_query(&mut self, op: &Term, out: &mut Vec<Statement>) -> Option<Term> {
        let TermKind::App { func, args } = &op.kind else {
            return None;
        };
        let [array] = args.as_slice() else { return None };
        let known = catalog().known();
        let id = tlc::var_term_builtin_id(func, self.symbols)?;
        if id != known.length && !(id == known.empty_like && array.ty.array_rank() == Some(1)) {
            return None;
        }
        let n = self.scalar(Dimension::outer(&array.ty)?, op.span);
        if id == known.length {
            return Some(n);
        }
        let alloc = self.builtin_call(known.scratch_alloc, vec![n], op.ty.clone(), op.span);
        Some(self.bind_operation(alloc, out))
    }

    fn flatten_result(&mut self, v: Term, out: &mut Vec<Term>) {
        if let TermKind::Tuple(fields) = v.kind {
            for field in fields {
                self.flatten_result(field, out);
            }
        } else if let Type::Constructed(TypeName::Tuple(n), _) = &v.ty {
            for i in 0..*n {
                let field = self.project(&v, i, v.span);
                self.flatten_result(field, out);
            }
        } else {
            out.push(v);
        }
    }

    fn join_result(
        &mut self,
        ty: &Type<TypeName>,
        span: Span,
        a: &mut Body,
        b: &mut Body,
        outputs: &mut Vec<(SymbolId, Type<TypeName>)>,
        context: &mut Vec<(SymbolId, Type<TypeName>)>,
    ) -> Term {
        if let Type::Constructed(TypeName::Tuple(_), fields) = ty {
            let fields = fields.iter().map(|t| self.join_result(t, span, a, b, outputs, context)).collect();
            return self.tuple(fields, span);
        }
        let i = outputs.len();
        let mut ty = ty.clone();
        if let (Some(x), Some(y)) = (
            Dimension::outer(&a.results[i].ty),
            Dimension::outer(&b.results[i].ty),
        ) {
            let d = if x == y {
                x
            } else {
                let n = self.symbols.alloc("_size".into());
                a.results.push(self.scalar(x, span));
                b.results.push(self.scalar(y, span));
                context.push((n, crate::types::i32()));
                Dimension::Scalar(n)
            };
            d.refine(&mut ty);
        }
        let name = self.symbols.alloc("_result".into());
        outputs.push((name, ty.clone()));
        self.term(ty, span, TermKind::Var(VarRef::Symbol(name)))
    }

    fn bind_results(&mut self, mut op: Term, out: &mut Vec<Statement>) -> Term {
        let TermKind::Soac(SoacOp::Map { lam, inputs, .. }) = &mut op.kind else {
            return self.bind_operation(op, out);
        };
        let TermKind::Body(callback) = &mut lam.lam.body.kind else {
            unreachable!("normalized map callback")
        };
        let types = match &op.ty {
            Type::Constructed(TypeName::Tuple(_), fields) if fields.len() == callback.results.len() => {
                fields.as_slice()
            }
            ty => std::slice::from_ref(ty),
        };
        if types.len() != callback.results.len() {
            return self.bind_operation(op, out);
        }
        let sources: Vec<_> = callback
            .results
            .iter()
            .zip(types)
            .map(|(result, ty)| {
                let TermKind::Var(VarRef::Symbol(name)) = result.kind else {
                    return None;
                };
                let i = lam.lam.params.iter().position(|(param, _)| *param == name)?;
                let input = inputs.get(i)?;
                (ty.is_array() && input.array_type().elem_type() == ty.elem_type()).then_some(input)
            })
            .collect();
        let copied = sources.iter().flatten().count();
        // Dropping the final map would also drop any strict callback evaluations.
        if copied == 0
            || copied == sources.len()
                && (!callback.statements.is_empty()
                    || inputs.len() > 1 && inputs.iter().any(|v| !matches!(v, ArrayExpr::Var(..))))
        {
            return self.bind_operation(op, out);
        }

        let span = op.span;
        let mut kept_types = Vec::new();
        let mut lifted = Vec::new();
        for (source, ty) in sources.into_iter().zip(types) {
            lifted.push(if let Some(input) = source {
                let value = self.array_value(input, &input.array_type(), span);
                let copy = self.term(ty.clone(), span, TermKind::Copy(Box::new(value)));
                Some(self.bind_operation(copy, out))
            } else {
                kept_types.push(ty.clone());
                None
            });
        }
        let mut residual = Vec::new();
        if !kept_types.is_empty() {
            let mut keep = lifted.iter().map(Option::is_none);
            callback.results.retain(|_| keep.next().unwrap());
            lam.lam.ret_ty = result_type(&callback.results);
            lam.lam.body.ty = lam.lam.ret_ty.clone();
            let several = kept_types.len() > 1;
            op.ty = if several { crate::types::tuple(kept_types) } else { kept_types.pop().unwrap() };
            let value = self.bind_operation(op, out);
            residual = match value.kind {
                TermKind::Tuple(fields) if several => fields,
                _ => vec![value],
            };
        }
        let mut residual = residual.into_iter();
        let values = lifted.into_iter().map(|v| v.unwrap_or_else(|| residual.next().unwrap())).collect();
        self.pack(values, span)
    }

    fn pack(&mut self, mut values: Vec<Term>, span: Span) -> Term {
        if values.len() == 1 {
            values.pop().unwrap()
        } else {
            self.tuple(values, span)
        }
    }

    // Distributed products need one destination per column. Rebuild the
    // product at its uses so the writer only sees individual arrays.
    fn bind_column(
        &mut self,
        ty: &Type<TypeName>,
        span: Span,
        outputs: &mut Vec<(SymbolId, Type<TypeName>)>,
        distribute: bool,
    ) -> Term {
        if distribute {
            if let Type::Constructed(TypeName::Tuple(_), fields) = ty {
                let values = fields.iter().map(|t| self.bind_column(t, span, outputs, true)).collect();
                return self.pack(values, span);
            }
        }
        let name = self.symbols.alloc("_result".into());
        outputs.push((name, ty.clone()));
        self.term(ty.clone(), span, TermKind::Var(VarRef::Symbol(name)))
    }

    fn bind_operation(&mut self, mut operation: Term, out: &mut Vec<Statement>) -> Term {
        let distribute = matches!(operation.kind, TermKind::Soac(SoacOp::FlatMap { .. }));
        let types = match &operation.ty {
            Type::Constructed(TypeName::Tuple(_), fields) if fields.len() > 1 => fields.as_slice(),
            ty => std::slice::from_ref(ty),
        };
        let span = operation.span;
        let mut outputs = Vec::new();
        let vars = types.iter().map(|ty| self.bind_column(ty, span, &mut outputs, distribute)).collect();
        operation.ty = output_type(&outputs);
        out.push(Statement { outputs, operation });
        self.pack(vars, span)
    }
}

pub(crate) fn result_type(values: &[Term]) -> Type<TypeName> {
    match values {
        [one] => one.ty.clone(),
        fields => crate::types::tuple(fields.iter().map(|v| v.ty.clone()).collect()),
    }
}

pub(crate) fn output_type(outputs: &[(SymbolId, Type<TypeName>)]) -> Type<TypeName> {
    match outputs {
        [(_, ty)] => ty.clone(),
        _ => crate::types::tuple(outputs.iter().map(|(_, ty)| ty.clone()).collect()),
    }
}
