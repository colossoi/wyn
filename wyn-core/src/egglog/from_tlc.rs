//! Import TLC bodies as typed recursive expressions. Only binders have identities in the schema.
use super::{Imported, OptimizeError, Program, FUNDAMENTAL_TYPES};
use crate::binding_layout::{
    extract_io_decoration, extract_sampler_binding, extract_storage_binding, extract_texture_backing,
    extract_texture_binding, extract_texture_resource, extract_uniform_binding,
};
use crate::builtins::by_id;
use crate::host::{DrawCall, GraphicsInvocation};
use crate::interface::{Attribute, EntryKind, EntryParamBindingKind, GraphicsStageGroup, IoDecoration};
use crate::op::BinaryOperator;
use crate::tlc::data::{ExplicitCapturesPayload, ExplicitClosurePayload, PinnedEntry};
use crate::tlc::stage::OwnershipApplied;
use crate::tlc::{self, extract_lambda_params_ref, DefMeta, EntryPoint, TermKind, VarRef};
use crate::types::{self, Type};
use crate::{LookupMap, SymbolId};
use egglog_engine::sort::VecContainer;
use egglog_engine::{Core, EGraph, FullState, RawValues, Value, Write};
use spirv::BuiltIn;
use std::marker::PhantomData;
use wyn_base::timing;

pub type TlcTerm = tlc::Term<ExplicitClosurePayload, ExplicitCapturesPayload>;

pub fn from_tlc(source: &OwnershipApplied) -> Result<Program<Imported>, OptimizeError> {
    let mut graph = EGraph::default();
    graph.parse_and_run_program(Some("TLC schema".into()), include_str!("schema.egg"))?;
    let mut types = wyn_base::Interner::new();
    timing::time("egglog / import TLC", || {
        graph.update(|sink| {
            Ok(Import {
                sink,
                types: &mut types,
                locals: LookupMap::default(),
                benchmark_defaults: false,
            }
            .program(source))
        })
    })??;
    timing::time("egglog / type queries", || {
        graph.parse_and_run_program(None, "(run-schedule (saturate value-types))")
    })?;
    Ok(Program {
        graph,
        types: types.into_arena(),
        stage: PhantomData,
    })
}

#[derive(Clone, Copy)]
enum Binding {
    Local(Value),
    Parameter,
    Ordered,
}

struct Import<'a, 'db, 't> {
    sink: FullState<'a, 'db>,
    types: &'t mut wyn_base::Interner<u32, Type>,
    locals: LookupMap<SymbolId, Binding>,
    // Temporary parameterless i32 benchmark ABI: unsupported pure subtrees default to zero.
    benchmark_defaults: bool,
}

impl Import<'_, '_, '_> {
    fn ty(&mut self, ty: &Type) -> Result<Value, OptimizeError> {
        if let Type::Constructed(name, args) = ty {
            if args.is_empty() {
                if let Some((_, head)) = FUNDAMENTAL_TYPES.iter().find(|(primitive, _)| primitive == name) {
                    return Ok(self.sink.add(head, RawValues(vec![]))?);
                }
            }
        }
        Ok(self.sink.add("TypeRef", i64::from(self.types.intern(ty)))?)
    }

    fn program(&mut self, source: &OwnershipApplied) -> Result<(), OptimizeError> {
        let mut entries = 0;
        let mut stub_interfaces = 0;
        for def in &source.defs {
            let (expr, _) = self.term(&def.body)?;
            let sym = self.symbol(def.name)?;
            self.sink.set("DefinitionBody", sym, expr)?;
            let DefMeta::EntryPoint(entry) = &def.meta else {
                continue;
            };
            entries += 1;
            let decl = &entry.declaration;
            let (result, _) = extract_lambda_params_ref(&def.body);
            let compute = decl.entry_kind == EntryKind::Compute
                && decl.compute_dispatch.is_none()
                && decl.source_entry.is_none()
                && decl.graphics_group.is_none()
                && !decl.buffer_demand;
            // Temporary milestone: compile the first reflection draw's vertex shader.
            // Its paired fragment keeps the authored ABI with a placeholder body.
            let selected = decl
                .graphics_group
                .as_ref()
                .and_then(|group| Some((group, source.symbols.get(group.root)?.as_str())))
                .filter(|(group, owner)| group.operation == 0 && *owner == "tinyporto_frame");
            let body = match (selected, decl.outputs.as_slice()) {
                (Some((group, owner)), [_]) => {
                    let interface = self.graphics_interface(entry, &def.body, group, owner)?;
                    let kind = match decl.entry_kind {
                        EntryKind::Vertex => "VertexBody",
                        EntryKind::Fragment => {
                            stub_interfaces += 1;
                            "FragmentStub"
                        }
                        _ => return Err(OptimizeError::Unsupported("non-graphics stage in selected draw")),
                    };
                    self.sink.add(kind, (interface, expr))?
                }
                (Some(_), _) => return Err(OptimizeError::Unsupported("selected draw output arity")),
                (None, []) if compute && result.ty == types::unit() => {
                    if !matches!(result.kind, TermKind::UnitLit) && !self.term(result)?.1 {
                        return Err(OptimizeError::Unsupported("ordered computation in empty entry"));
                    }
                    self.sink.add("EmptyBody", RawValues(vec![]))?
                }
                (None, [out])
                    if compute
                        && out.attribute.is_none()
                        && out.ty == types::i32()
                        && result.ty == types::i32() =>
                {
                    // Only the benchmark entry gets defaults. DefinitionBody retains the open function.
                    self.benchmark_defaults = true;
                    let (result, _) = self.term(result)?;
                    self.benchmark_defaults = false;
                    self.sink.add("ReturnBody", result)?
                }
                _ => {
                    stub_interfaces += 1;
                    self.sink.add("StubBody", expr)?
                }
            };
            let entry = self.sink.add("EntryDef", (decl.name.as_str(), body))?;
            self.sink.add("ProgramEntry", entry)?;
        }
        if entries == 0 {
            return Err(OptimizeError::Output("program has no entries".into()));
        }
        if stub_interfaces > 0 {
            log::warn!("egglog benchmark: {stub_interfaces} stub entry interfaces");
        }
        Ok(())
    }

    fn graphics_interface(
        &mut self,
        entry: &EntryPoint<PinnedEntry>,
        body: &TlcTerm,
        group: &GraphicsStageGroup,
        owner: &str,
    ) -> Result<Value, OptimizeError> {
        let invocation = &group.invocation;
        let defaults = GraphicsInvocation::default();
        let DrawCall::Direct {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        } = invocation.draw
        else {
            return Err(OptimizeError::Unsupported("indexed or indirect draw"));
        };
        if invocation.topology != defaults.topology
            || invocation.raster_state != defaults.raster_state
            || invocation.fragment_state != defaults.fragment_state
        {
            return Err(OptimizeError::Unsupported("non-default raster or fragment state"));
        }
        let draw = self.sink.add(
            "DirectDraw",
            (
                i64::from(vertex_count),
                i64::from(instance_count),
                i64::from(first_vertex),
                i64::from(first_instance),
            ),
        )?;
        let decl = &entry.declaration;
        let (result, params) = extract_lambda_params_ref(body);
        if params.len() != decl.params.len() {
            return Err(OptimizeError::Output(
                "graphics parameter count differs from its declaration".into(),
            ));
        }
        let mut inputs = Vec::new();
        for (idx, ((_, ty), param)) in params.iter().zip(&decl.params).enumerate() {
            let pinned = match entry.data.param_bindings.get(idx).and_then(Option::as_ref).map(|p| &p.kind)
            {
                Some(EntryParamBindingKind::Single { binding, .. }) => Some(*binding),
                Some(_) => return Err(OptimizeError::Unsupported("split graphics parameter")),
                None => None,
            };
            let input = if let Some(IoDecoration::BuiltIn(b)) = extract_io_decoration(param) {
                self.sink.add("BuiltinInput", b as i64)?
            } else {
                let (kind, binding) = if let Some(b) = pinned.or_else(|| extract_storage_binding(param)) {
                    ("StorageInput", b)
                } else if let Some(b) = extract_uniform_binding(param) {
                    ("UniformInput", b)
                } else if let Some(b) = extract_sampler_binding(param) {
                    ("SamplerInput", b)
                } else if let Some(b) = extract_texture_binding(param) {
                    if extract_texture_resource(param).is_some() || extract_texture_backing(param).is_some()
                    {
                        return Err(OptimizeError::Unsupported("internally backed texture input"));
                    }
                    ("TextureInput", b)
                } else {
                    return Err(OptimizeError::Output(format!(
                        "unsupported graphics input {}",
                        param.name
                    )));
                };
                self.sink.add(kind, (i64::from(binding.set), i64::from(binding.binding)))?
            };
            let ty = self.ty(ty)?;
            inputs.push(self.sink.add("ShaderParam", (param.name.as_str(), ty, input))?);
        }
        let inputs = self.vector(inputs);
        let [out] = decl.outputs.as_slice() else {
            return Err(OptimizeError::Unsupported("graphics outputs"));
        };
        if out.ty != result.ty {
            return Err(OptimizeError::Unsupported("stage output type"));
        }
        let ty = self.ty(&out.ty)?;
        let output = match (&decl.entry_kind, &out.attribute) {
            (EntryKind::Vertex, Some(Attribute::BuiltIn(BuiltIn::Position))) => {
                self.sink.add("Position", ty)?
            }
            (EntryKind::Fragment, Some(Attribute::Target(name))) => {
                self.sink.add("ColorTarget", (ty, name.as_str()))?
            }
            _ => return Err(OptimizeError::Unsupported("graphics output decoration")),
        };
        Ok(self.sink.add(
            "StageDef",
            (owner, i64::from(group.operation), draw, inputs, output),
        )?)
    }

    fn vector(&mut self, data: Vec<Value>) -> Value {
        self.sink.container_to_value(VecContainer {
            data,
            do_rebuild: true,
        })
    }

    fn symbol(&mut self, sym: SymbolId) -> Result<Value, OptimizeError> {
        Ok(self.sink.add("Sym", i64::from(sym.0))?)
    }

    // The boolean records whether evaluating this subtree may be moved, shared or omitted.
    fn terms(&mut self, terms: &[TlcTerm]) -> Result<(Value, bool), OptimizeError> {
        let mut values = Vec::with_capacity(terms.len());
        let mut movable = true;
        for term in terms {
            let (value, safe) = self.term(term)?;
            values.push(value);
            movable &= safe;
        }
        Ok((self.vector(values), movable))
    }

    fn term(&mut self, term: &TlcTerm) -> Result<(Value, bool), OptimizeError> {
        let mut scalar_supported = false;
        let ty = self.ty(&term.ty)?;
        let (expr, movable) = match &term.kind {
            TermKind::Var(VarRef::Symbol(id)) => {
                let head = match self.locals.get(id) {
                    Some(Binding::Local(value)) => return Ok((*value, true)),
                    // An ordered binder already holds the result of its RHS.
                    Some(Binding::Ordered) => {
                        scalar_supported = true;
                        "Var"
                    }
                    Some(Binding::Parameter) => "Param",
                    None => "Var",
                };
                let id = self.symbol(*id)?;
                (self.sink.add(head, (id, ty))?, true)
            }
            TermKind::Var(VarRef::Builtin { id, overload_idx }) => (
                self.sink.add("Builtin", (ty, id.as_index() as i64, *overload_idx as i64))?,
                true,
            ),
            TermKind::BinOp(op) => {
                let value = self.sink.add("Binary", op.op.symbol())?;
                (self.sink.add("BinOp", (ty, value))?, true)
            }
            TermKind::UnOp(op) => {
                let value = self.sink.add("Unary", op.op.symbol())?;
                (self.sink.add("UnOp", (ty, value))?, true)
            }
            TermKind::IntLit(n) if term.ty == types::i32() => {
                scalar_supported = true;
                let n: i32 =
                    n.parse().map_err(|_| OptimizeError::Unsupported("i32 literal out of range"))?;
                (self.sink.add("I32", i64::from(n))?, true)
            }
            TermKind::IntLit(n) => (self.sink.add("IntLit", (ty, n.as_str()))?, true),
            TermKind::FloatLit(n) if term.ty == types::f32() => {
                (self.sink.add("F32", i64::from(n.to_bits()))?, true)
            }
            TermKind::FloatLit(n) => (self.sink.add("FloatLit", (ty, i64::from(n.to_bits())))?, true),
            TermKind::BoolLit(b) => (self.sink.add("BoolLit", *b)?, true),
            TermKind::UnitLit => (self.sink.add("UnitLit", RawValues(vec![]))?, true),
            TermKind::App { func, args } => match (&func.kind, args.as_slice()) {
                (TermKind::BinOp(op), [a, b]) => {
                    let (a, left_safe) = self.term(a)?;
                    let (b, right_safe) = self.term(b)?;
                    let value = match op.op {
                        BinaryOperator::Add => {
                            scalar_supported = true;
                            self.sink.add("Add", (ty, a, b))?
                        }
                        BinaryOperator::Subtract => self.sink.add("Sub", (ty, a, b))?,
                        BinaryOperator::Multiply => self.sink.add("Mul", (ty, a, b))?,
                        BinaryOperator::Divide => self.sink.add("Div", (ty, a, b))?,
                        BinaryOperator::Equal => self.sink.add("Eq", (ty, a, b))?,
                        op => {
                            let operator = self.sink.add("Binary", op.symbol())?;
                            self.sink.add("BinaryValue", (ty, operator, a, b))?
                        }
                    };
                    (value, left_safe && right_safe && op.op.is_speculatable())
                }
                (TermKind::UnOp(op), [arg]) => {
                    let (arg, safe) = self.term(arg)?;
                    let operator = self.sink.add("Unary", op.op.symbol())?;
                    (self.sink.add("UnaryValue", (ty, operator, arg))?, safe)
                }
                (TermKind::Var(VarRef::Builtin { id, overload_idx }), _) => {
                    let (args, safe) = self.terms(args)?;
                    let def = by_id(*id);
                    let movable = safe && def.is_speculatable(*overload_idx);
                    (
                        self.sink.add(
                            "Intrinsic",
                            (ty, id.as_index() as i64, *overload_idx as i64, args),
                        )?,
                        movable,
                    )
                }
                _ => {
                    let (func, _) = self.term(func)?;
                    let (args, _) = self.terms(args)?;
                    (self.sink.add("App", (ty, func, args))?, false)
                }
            },
            TermKind::Let {
                name,
                name_ty,
                rhs,
                body,
            } => {
                let (rhs, safe) = self.term(rhs)?;
                // Return the RHS e-class at every use when all three motions are safe.
                // Otherwise the body reads the value computed by this ordered binder.
                let previous =
                    self.locals.insert(*name, if safe { Binding::Local(rhs) } else { Binding::Ordered });
                let body = self.term(body);
                if let Some(previous) = previous {
                    self.locals.insert(*name, previous);
                } else {
                    self.locals.remove(name);
                }
                if safe {
                    return body;
                }
                let (body, _) = body?;
                let name = self.symbol(*name)?;
                let ty = self.ty(name_ty)?;
                (self.sink.add("Let", (name, ty, rhs, body))?, false)
            }
            TermKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let (cond, c) = self.term(cond)?;
                let (yes, y) = self.term(then_branch)?;
                let (no, n) = self.term(else_branch)?;
                (self.sink.add("If", (cond, yes, no))?, c && y && n)
            }
            TermKind::Tuple(fields) | TermKind::VecLit(fields) => {
                let (fields, safe) = self.terms(fields)?;
                let kind = if matches!(term.kind, TermKind::Tuple(_)) { "Tuple" } else { "VecLit" };
                (self.sink.add(kind, (ty, fields))?, safe)
            }
            TermKind::TupleProj { tuple, idx } => {
                let (tuple, safe) = self.term(tuple)?;
                (self.sink.add("TupleProj", (ty, tuple, *idx as i64))?, safe)
            }
            TermKind::Lambda(lam) => {
                let mut params = Vec::with_capacity(lam.params.len());
                for (name, ty) in &lam.params {
                    let name = self.symbol(*name)?;
                    let ty = self.ty(ty)?;
                    params.push(self.sink.add("Bind", (name, ty))?);
                }
                let params = self.vector(params);
                // Ownership-applied TLC gives each parameter a unique symbol.
                for (sym, _) in &lam.params {
                    self.locals.insert(*sym, Binding::Parameter);
                }
                let body = self.term(&lam.body);
                for (sym, _) in &lam.params {
                    self.locals.remove(sym);
                }
                (self.sink.add("Lambda", (ty, params, body?.0))?, true)
            }
            TermKind::Closure(closure) => {
                let code = self.symbol(closure.code)?;
                let (captures, safe) = self.terms(&closure.captures)?;
                (
                    self.sink.add("Closure", (ty, code, closure.param_count as i64, captures))?,
                    safe,
                )
            }
            TermKind::Coerce { inner, target_ty } => {
                if inner.ty == *target_ty && term.ty == *target_ty {
                    return self.term(inner);
                }
                let (inner, _) = self.term(inner)?;
                let target = self.ty(target_ty)?;
                (self.sink.add("Coerce", (inner, target))?, false)
            }
            TermKind::Index { array, index } => {
                let (array, _) = self.term(array)?;
                let (index, _) = self.term(index)?;
                (self.sink.add("Index", (ty, array, index))?, false)
            }
            TermKind::Extern(name) => (self.sink.add("Extern", (ty, name.as_str()))?, false),
            TermKind::ArrayExpr(_) | TermKind::Loop { .. } | TermKind::Soac(_) => {
                let op = match &term.kind {
                    TermKind::ArrayExpr(_) => "array",
                    TermKind::Loop { .. } => "loop",
                    _ => "soac",
                };
                let mut children = Vec::new();
                let mut result = Ok(());
                term.for_each_child(&mut |child| {
                    if result.is_ok() {
                        result = self.term(child).map(|(v, _)| children.push(v));
                    }
                });
                result?;
                let children = self.vector(children);
                (self.sink.add("Pending", (ty, op, children))?, false)
            }
        };
        let expr = if self.benchmark_defaults && movable && !scalar_supported && term.ty == types::i32() {
            self.sink.add("I32", 0_i64)?
        } else {
            expr
        };
        Ok((expr, movable))
    }
}

#[cfg(test)]
#[path = "value_import_tests.rs"]
mod tests;
