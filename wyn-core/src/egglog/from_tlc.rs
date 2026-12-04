//! Import TLC as values and region-owned evaluation events.
use super::{Imported, OptimizeError, Program, FUNDAMENTAL_TYPES};
use crate::binding_layout::{
    extract_io_decoration, extract_sampler_binding, extract_storage_binding, extract_texture_backing,
    extract_texture_binding, extract_texture_resource, extract_uniform_binding,
};
use crate::builtins::by_id;
use crate::host::{DrawCall, GraphicsInvocation};
use crate::interface::lowering::AUTO_STORAGE_SET;
use crate::interface::{Attribute, EntryKind, EntryParamBindingKind, GraphicsStageGroup, IoDecoration};
use crate::op::BinaryOperator;
use crate::tlc::data::{ExplicitCapturesPayload, ExplicitClosurePayload, PinnedEntry};
use crate::tlc::stage::OwnershipApplied;
use crate::tlc::{
    self, extract_lambda_params_ref, ArrayExpr, DefMeta, EntryPoint, LoopKind, SoacOp, TermKind, VarRef,
};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{BindingRef, LookupMap, SymbolId};
use egglog_engine::sort::{SetContainer, VecContainer};
use egglog_engine::{Core, EGraph, FullState, RawValues, Value, Write};
use spirv::BuiltIn;
use std::collections::BTreeSet;
use std::marker::PhantomData;
use std::mem;
use wyn_base::timing;

pub type TlcTerm = tlc::Term<ExplicitClosurePayload, ExplicitCapturesPayload>;

fn returns_map(mut term: &TlcTerm) -> bool {
    while let TermKind::Let { body, .. } = &term.kind {
        term = body;
    }
    matches!(term.kind, TermKind::Soac(SoacOp::Map { .. }))
}

fn fixed_i32_len(ty: &Type) -> Option<i64> {
    let Type::Constructed(TypeName::Size(n), _) = ty.array_size()? else {
        return None;
    };
    (ty.elem_type()? == &types::i32()).then_some(*n as i64)
}

pub fn from_tlc(source: &OwnershipApplied) -> Result<Program<Imported>, OptimizeError> {
    let mut graph = timing::time("egglog / initialize", || -> Result<_, OptimizeError> {
        let mut graph = EGraph::default();
        graph.parse_and_run_program(Some("TLC schema".into()), include_str!("schema.egg"))?;
        Ok(graph)
    })?;
    let mut types = wyn_base::Interner::new();
    timing::time("egglog / import TLC", || {
        graph.update(|sink| {
            Ok(Import {
                sink,
                types: &mut types,
                locals: LookupMap::default(),
                benchmark_defaults: false,
                next_event: 0,
                region: OpenRegion::default(),
            }
            .program(source))
        })
    })??;
    if std::env::var_os("WYN_EGGLOG_PROFILE").is_some() {
        super::loop_benchmark::snapshot(&graph, "import")?;
        let count = graph.get_size("DefinitionBody");
        if count != source.defs.len() {
            return Err(OptimizeError::Output(format!(
                "imported {count} of {} definitions",
                source.defs.len()
            )));
        }
    }
    if std::env::var_os("WYN_EGGLOG_LOCAL_EARLY").is_some() {
        if let Ok(stages) = std::env::var("WYN_EGGLOG_STAGE") {
            super::loop_benchmark::run(&mut graph, &stages)?;
        }
    }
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
    Local(Operand),
    Parameter,
}

// Temporary benchmark defaults use this provenance to keep values that depend on events.
#[derive(Clone, Copy)]
struct Operand {
    value: Value,
    latest: Option<i64>,
}

#[derive(Default)]
struct OpenRegion {
    first_id: i64,
    last: Option<i64>,
    capture: Option<i64>,
    events: BTreeSet<Value>,
    orders: BTreeSet<Value>,
}

struct Import<'a, 'db, 't> {
    sink: FullState<'a, 'db>,
    types: &'t mut wyn_base::Interner<u32, Type>,
    locals: LookupMap<SymbolId, Binding>,
    // Temporary parameterless i32 benchmark ABI: unsupported pure subtrees default to zero.
    benchmark_defaults: bool,
    next_event: i64,
    region: OpenRegion,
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
        let mut bindings = source.global_context.auto_storage_binding_ids.clone();
        let mut entries = 0;
        let mut stub_interfaces = 0;
        for def in &source.defs {
            let (expr, result_region, has_events) = self.definition(&def.body)?;
            let sym = self.symbol(def.name)?;
            self.sink.set("DefinitionBody", sym, expr)?;
            let DefMeta::EntryPoint(entry) = &def.meta else {
                continue;
            };
            entries += 1;
            let decl = &entry.declaration;
            let (result, params) = extract_lambda_params_ref(&def.body);
            let compute = decl.entry_kind == EntryKind::Compute
                && decl.compute_dispatch.is_none()
                && decl.source_entry.is_none()
                && decl.graphics_group.is_none()
                && !decl.buffer_demand;
            // Temporary coverage: TinyPorto's full-screen triangle passes share the blit vertex ABI.
            let selected = decl
                .graphics_group
                .as_ref()
                .and_then(|group| Some((group, source.symbols.get(group.root)?.as_str())))
                .filter(|(group, owner)| {
                    *owner == "tinyporto_frame"
                        && matches!(
                            group.invocation.draw,
                            DrawCall::Direct {
                                vertex_count: 3,
                                instance_count: 1,
                                first_vertex: 0,
                                first_instance: 0
                            }
                        )
                });
            let name = decl.name.as_str();
            let body = match (selected, decl.outputs.as_slice()) {
                (Some((group, owner)), [_]) => {
                    let interface = self.graphics_interface(entry, &def.body, group, owner)?;
                    let kind = match decl.entry_kind {
                        EntryKind::Vertex => "VertexBody",
                        EntryKind::Fragment => "FragmentBody",
                        _ => return Err(OptimizeError::Unsupported("non-graphics stage in selected draw")),
                    };
                    let actual = self.sink.add("OutputParameter", 0_i64)?;
                    self.sink.set("EntryOutput", (name, 0_i64), actual)?;
                    self.sink.add(kind, (interface, expr))?
                }
                (Some(_), _) => return Err(OptimizeError::Unsupported("selected draw output arity")),
                (None, []) if compute && result.ty == types::unit() => {
                    if !has_events {
                        self.sink.add("EmptyBody", RawValues(vec![]))?
                    } else {
                        self.sink.add("UnitBody", result_region)?
                    }
                }
                (None, [out])
                    if compute
                        && out.attribute.is_none()
                        && out.ty == types::i32()
                        && result.ty == types::i32() =>
                {
                    // Temporary defaults apply only to pure benchmark bodies. An executable
                    // event uses the exact operands and site already imported for the definition.
                    let region = if has_events {
                        result_region
                    } else {
                        self.benchmark_defaults = true;
                        let region = self.region(result)?.value;
                        self.benchmark_defaults = false;
                        region
                    };
                    self.buffer_output(name, BindingRef::new(AUTO_STORAGE_SET, bindings.next_id()), 1)?;
                    self.sink.add("ReturnBody", region)?
                }
                (None, [out])
                    if compute
                        && out.attribute.is_none()
                        && fixed_i32_len(&out.ty).is_some()
                        && returns_map(result) =>
                {
                    let ([(sym, ty)], [input]) = (params.as_slice(), decl.params.as_slice()) else {
                        return Err(OptimizeError::Unsupported("fixed map entry with multiple inputs"));
                    };
                    let Some(len) = fixed_i32_len(ty) else {
                        return Err(OptimizeError::Unsupported("fixed i32 map input"));
                    };
                    if Some(len) != fixed_i32_len(&out.ty) || !(1..=i64::from(u32::MAX)).contains(&len) {
                        return Err(OptimizeError::Unsupported("fixed map dispatch extent"));
                    }
                    let [Some(p)] = entry.data.param_bindings.as_slice() else {
                        return Err(OptimizeError::Unsupported(
                            "fixed map input without pinned storage",
                        ));
                    };
                    let EntryParamBindingKind::Single { binding, .. } = p.kind else {
                        return Err(OptimizeError::Unsupported("split fixed map input"));
                    };
                    let storage = self.sink.add(
                        "StorageInput",
                        (i64::from(binding.set), i64::from(binding.binding)),
                    )?;
                    let ty = self.ty(ty)?;
                    let param = self.sink.add("ShaderParam", (input.name.as_str(), ty, storage))?;
                    self.buffer_output(name, BindingRef::new(AUTO_STORAGE_SET, bindings.next_id()), len)?;
                    let sym = self.symbol(*sym)?;
                    self.sink.add("BufferBody", (sym, param, result_region))?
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
            log::warn!("egglog benchmark: {stub_interfaces} stub entry bodies");
        }
        Ok(())
    }

    fn buffer_output(&mut self, name: &str, binding: BindingRef, length: i64) -> Result<(), OptimizeError> {
        let resource = self.sink.add("Resource", (i64::from(binding.set), i64::from(binding.binding)))?;
        let n = self.sink.base_to_value(length);
        let one = self.sink.base_to_value(1_i64);
        let shape = self.vector(vec![n]);
        let strides = self.vector(vec![one]);
        let view = self.sink.add("BufferView", (resource, 0_i64, shape, strides))?;
        self.sink.set("EntryOutput", (name, 0_i64), view)?;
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
                    ("TextureInput", b)
                } else {
                    return Err(OptimizeError::Output(format!(
                        "unsupported graphics input {}",
                        param.name
                    )));
                };
                let mut input =
                    self.sink.add(kind, (i64::from(binding.set), i64::from(binding.binding)))?;
                if kind == "TextureInput" {
                    if let Some(resource) = extract_texture_resource(param) {
                        input = self.sink.add("NamedInput", (input, resource.as_str()))?;
                    }
                    if let Some(backing) = extract_texture_backing(param) {
                        input = self.sink.add(
                            "BackedInput",
                            (input, i64::from(backing.set), i64::from(backing.binding)),
                        )?;
                    }
                }
                input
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

    // Keep the innermost invocation region as the entry root as well as the lambda body.
    // This prevents minting a second identity for the same static event site.
    fn definition(&mut self, mut term: &TlcTerm) -> Result<(Value, Value, bool), OptimizeError> {
        let mut layers = Vec::new();
        while let TermKind::Lambda(lambda) = &term.kind {
            let ty = self.ty(&term.ty)?;
            let binders = self.binders(&lambda.params)?;
            layers.push((ty, binders, &lambda.params));
            term = &lambda.body;
        }
        let (scope, result) = self.scoped(term)?;
        let has_events = !scope.events.is_empty();
        let mut full = self.finish_region(scope, result)?;
        let body = full.value;
        for (ty, binders, params) in layers.into_iter().rev() {
            for (sym, _) in params {
                self.locals.remove(sym);
            }
            let lambda = self.sink.add("Lambda", (ty, binders, full.value))?;
            full = self.finish_region(
                OpenRegion::default(),
                Operand {
                    value: lambda,
                    latest: None,
                },
            )?;
        }
        Ok((full.value, body, has_events))
    }

    fn binders(&mut self, params: &[(SymbolId, Type)]) -> Result<Value, OptimizeError> {
        let binders = params.iter().map(|(sym, ty)| self.parameter(*sym, ty)).collect::<Result<_, _>>()?;
        Ok(self.vector(binders))
    }

    fn parameter(&mut self, sym: SymbolId, ty: &Type) -> Result<Value, OptimizeError> {
        self.locals.insert(sym, Binding::Parameter);
        let sym = self.symbol(sym)?;
        let ty = self.ty(ty)?;
        Ok(self.sink.add("Bind", (sym, ty))?)
    }

    fn symbol(&mut self, sym: SymbolId) -> Result<Value, OptimizeError> {
        Ok(self.sink.add("Sym", i64::from(sym.0))?)
    }

    fn scoped(&mut self, term: &TlcTerm) -> Result<(OpenRegion, Operand), OptimizeError> {
        let parent = mem::replace(
            &mut self.region,
            OpenRegion {
                first_id: self.next_event,
                ..OpenRegion::default()
            },
        );
        let result = self.term(term);
        let child = mem::replace(&mut self.region, parent);
        self.capture(child.capture);
        Ok((child, result?))
    }

    fn capture(&mut self, id: Option<i64>) {
        if id.is_some_and(|id| id < self.region.first_id) {
            self.region.capture = self.region.capture.max(id);
        }
    }

    fn finish_region(&mut self, child: OpenRegion, result: Operand) -> Result<Operand, OptimizeError> {
        // Each adjacent pair of local events is explicitly ordered during import.
        let exit = child.last.filter(|_| child.events.len() > 1);
        let events = self.sink.container_to_value(SetContainer {
            data: child.events,
            do_rebuild: true,
        });
        let orders = self.sink.container_to_value(SetContainer {
            data: child.orders,
            do_rebuild: true,
        });
        let region = self.sink.add("RegionDef", (events, orders, result.value))?;
        if let Some(last) = exit {
            let id = self.sink.add("Ev", last)?;
            self.sink.add("RunsLast", (region, id))?;
        }
        Ok(Operand {
            value: region,
            latest: child.capture,
        })
    }

    fn region(&mut self, term: &TlcTerm) -> Result<Operand, OptimizeError> {
        let (child, result) = self.scoped(term)?;
        self.finish_region(child, result)
    }

    fn event(&mut self, op: Value, args: Value, result_ty: &Type) -> Result<Operand, OptimizeError> {
        let n = self.next_event;
        self.next_event += 1;
        let id = self.sink.add("Ev", n)?;
        let unit = *result_ty == types::unit();
        let types = if unit {
            self.vector(vec![])
        } else {
            let ty = self.ty(result_ty)?;
            self.vector(vec![ty])
        };
        let event = self.sink.add("Eval", (id, op, args, types))?;
        self.region.events.insert(event);
        // A rewrite can erase a Result operand. Required source order survives on this edge.
        if let Some(prev) = self.region.last {
            let prev = self.sink.add("Ev", prev)?;
            self.region.orders.insert(self.sink.add("MustPrecede", (prev, id))?);
        }
        self.region.last = Some(n);
        if unit {
            // Unit has no result edge. Its evaluation stays live through region membership.
            return Ok(Operand {
                value: self.sink.add("UnitLit", RawValues(vec![]))?,
                latest: None,
            });
        }
        Ok(Operand {
            value: self.sink.add("Result", (id, 0_i64))?,
            latest: Some(n),
        })
    }

    fn operands(&mut self, items: &[Operand]) -> Operand {
        Operand {
            value: self.vector(items.iter().map(|v| v.value).collect()),
            latest: items.iter().filter_map(|v| v.latest).max(),
        }
    }

    fn terms(&mut self, terms: &[TlcTerm]) -> Result<Operand, OptimizeError> {
        let items = terms.iter().map(|t| self.term(t)).collect::<Result<Vec<_>, _>>()?;
        Ok(self.operands(&items))
    }

    fn pending(&mut self, term: &TlcTerm) -> Result<Operand, OptimizeError> {
        let name = if matches!(term.kind, TermKind::Soac(_)) { "soac" } else { "array" };
        // Pending operators have no emitter. Their callbacks must not execute at definition.
        let mut children = Vec::new();
        let mut result = Ok(());
        term.for_each_child(&mut |child| {
            if result.is_ok() {
                result = self.region(child).map(|region| children.push(region));
            }
        });
        result?;
        let children = self.operands(&children);
        let op = self.sink.add("PendingOp", (name, children.value))?;
        let args = self.vector(vec![]);
        self.event(op, args, &term.ty)
    }

    fn variable(&mut self, sym: SymbolId, ty: Value) -> Result<Operand, OptimizeError> {
        let head = match self.locals.get(&sym).copied() {
            Some(Binding::Local(v)) => {
                self.capture(v.latest);
                return Ok(v);
            }
            Some(Binding::Parameter) => "Param",
            None => "Var",
        };
        let sym = self.symbol(sym)?;
        Ok(Operand {
            value: self.sink.add(head, (sym, ty))?,
            latest: None,
        })
    }

    fn term(&mut self, term: &TlcTerm) -> Result<Operand, OptimizeError> {
        let mut scalar_supported = false;
        let ty = self.ty(&term.ty)?;
        let mut latest = None;
        let value = match &term.kind {
            TermKind::Var(VarRef::Symbol(id))
            | TermKind::ArrayExpr(ArrayExpr::Var(VarRef::Symbol(id), _)) => {
                let operand = self.variable(*id, ty)?;
                if matches!(self.locals.get(id), Some(Binding::Local(_))) {
                    return Ok(operand);
                }
                operand.value
            }
            TermKind::Var(VarRef::Builtin { id, overload_idx }) => {
                self.sink.add("Builtin", (ty, id.as_index() as i64, *overload_idx as i64))?
            }
            TermKind::BinOp(op) => {
                let op = self.sink.add("Binary", op.op.symbol())?;
                self.sink.add("BinOp", (ty, op))?
            }
            TermKind::UnOp(op) => {
                let op = self.sink.add("Unary", op.op.symbol())?;
                self.sink.add("UnOp", (ty, op))?
            }
            TermKind::IntLit(n) if term.ty == types::i32() => {
                scalar_supported = true;
                let n: i32 =
                    n.parse().map_err(|_| OptimizeError::Unsupported("i32 literal out of range"))?;
                self.sink.add("I32", i64::from(n))?
            }
            TermKind::IntLit(n) => self.sink.add("IntLit", (ty, n.as_str()))?,
            TermKind::FloatLit(n) if term.ty == types::f32() => {
                self.sink.add("F32", i64::from(n.to_bits()))?
            }
            TermKind::FloatLit(n) => self.sink.add("FloatLit", (ty, i64::from(n.to_bits())))?,
            TermKind::BoolLit(b) => self.sink.add("BoolLit", *b)?,
            TermKind::UnitLit => self.sink.add("UnitLit", RawValues(vec![]))?,
            TermKind::App { func, args } => match (&func.kind, args.as_slice()) {
                (TermKind::BinOp(op), [a, b]) => {
                    let a = self.term(a)?;
                    let b = self.term(b)?;
                    if !op.op.is_speculatable() {
                        let op = self.sink.add("Binary", op.op.symbol())?;
                        let op = self.sink.add("ApplyBinary", op)?;
                        let args = self.vector(vec![a.value, b.value]);
                        return self.event(op, args, &term.ty);
                    }
                    latest = a.latest.max(b.latest);
                    let (a, b) = (a.value, b.value);
                    match op.op {
                        BinaryOperator::Add => {
                            scalar_supported = true;
                            self.sink.add("Add", (ty, a, b))?
                        }
                        BinaryOperator::Subtract => self.sink.add("Sub", (ty, a, b))?,
                        BinaryOperator::Multiply => self.sink.add("Mul", (ty, a, b))?,
                        BinaryOperator::Equal => self.sink.add("Eq", (ty, a, b))?,
                        op => {
                            let op = self.sink.add("Binary", op.symbol())?;
                            self.sink.add("BinaryValue", (ty, op, a, b))?
                        }
                    }
                }
                (TermKind::UnOp(op), [arg]) => {
                    let arg = self.term(arg)?;
                    latest = arg.latest;
                    let op = self.sink.add("Unary", op.op.symbol())?;
                    self.sink.add("UnaryValue", (ty, op, arg.value))?
                }
                (TermKind::Var(VarRef::Builtin { id, overload_idx }), _)
                    if by_id(*id).is_speculatable(*overload_idx) =>
                {
                    let args = self.terms(args)?;
                    latest = args.latest;
                    self.sink.add(
                        "Intrinsic",
                        (ty, id.as_index() as i64, *overload_idx as i64, args.value),
                    )?
                }
                _ => {
                    let func = self.term(func)?;
                    let args = self.terms(args)?;
                    let op = self.sink.add("Call", func.value)?;
                    return self.event(op, args.value, &term.ty);
                }
            },
            TermKind::Let { name, rhs, body, .. } => {
                let rhs = self.term(rhs)?;
                let previous = self.locals.insert(*name, Binding::Local(rhs));
                let result = self.term(body);
                if let Some(p) = previous {
                    self.locals.insert(*name, p);
                } else {
                    self.locals.remove(name);
                }
                return result;
            }
            TermKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let cond = self.term(cond)?;
                let (yes_region, yes) = self.scoped(then_branch)?;
                let (no_region, no) = self.scoped(else_branch)?;
                if yes_region.events.is_empty() && no_region.events.is_empty() {
                    latest = cond.latest.max(yes.latest).max(no.latest);
                    self.sink.add("If", (cond.value, yes.value, no.value))?
                } else {
                    let yes = self.finish_region(yes_region, yes)?;
                    let no = self.finish_region(no_region, no)?;
                    let op = self.sink.add("Choose", (yes.value, no.value))?;
                    let args = self.vector(vec![cond.value]);
                    return self.event(op, args, &term.ty);
                }
            }
            TermKind::Tuple(fields) | TermKind::VecLit(fields) => {
                let fields = self.terms(fields)?;
                latest = fields.latest;
                let head = if matches!(term.kind, TermKind::Tuple(_)) { "Tuple" } else { "VecLit" };
                self.sink.add(head, (ty, fields.value))?
            }
            TermKind::TupleProj { tuple, idx } => {
                let tuple = self.term(tuple)?;
                latest = tuple.latest;
                self.sink.add("TupleProj", (ty, tuple.value, *idx as i64))?
            }
            TermKind::Lambda(lam) => {
                let binders = self.binders(&lam.params)?;
                let body = self.region(&lam.body)?;
                for (sym, _) in &lam.params {
                    self.locals.remove(sym);
                }
                latest = body.latest;
                self.sink.add("Lambda", (ty, binders, body.value))?
            }
            TermKind::Closure(closure) => {
                let code = self.symbol(closure.code)?;
                let captures = self.terms(&closure.captures)?;
                latest = captures.latest;
                self.sink.add("Closure", (ty, code, closure.param_count as i64, captures.value))?
            }
            TermKind::Coerce { inner, target_ty } => {
                if inner.ty == *target_ty && term.ty == *target_ty {
                    return self.term(inner);
                }
                let inner = self.term(inner)?;
                let target = self.ty(target_ty)?;
                let op = self.sink.add("ConvertTo", target)?;
                let args = self.vector(vec![inner.value]);
                return self.event(op, args, &term.ty);
            }
            TermKind::Index { array, index } => {
                let array = self.term(array)?;
                let index = self.term(index)?;
                let op = self.sink.add("IndexAt", RawValues(vec![]))?;
                let args = self.vector(vec![array.value, index.value]);
                return self.event(op, args, &term.ty);
            }
            TermKind::Extern(name) => self.sink.add("Extern", (ty, name.as_str()))?,
            TermKind::Loop {
                loop_var,
                loop_var_ty,
                init,
                init_bindings,
                kind,
                body,
            } => {
                let init = self.term(init)?;
                let mut inputs = vec![init];
                let iteration = match kind {
                    LoopKind::For { var, var_ty, iter }
                    | LoopKind::ForRange {
                        var,
                        var_ty,
                        bound: iter,
                    } => {
                        inputs.push(self.term(iter)?);
                        Some((*var, self.parameter(*var, var_ty)?))
                    }
                    LoopKind::While { .. } => None,
                };
                let accumulator = self.parameter(*loop_var, loop_var_ty)?;
                // TLC loop-pattern bindings are projections of the accumulator parameter.
                for (sym, _, projection) in init_bindings {
                    let (scope, value) = self.scoped(projection)?;
                    if !scope.events.is_empty() {
                        return Err(OptimizeError::Unsupported("effectful loop pattern"));
                    }
                    self.locals.insert(*sym, Binding::Local(value));
                }
                let body = self.region(body)?;
                let args = self.operands(&inputs);
                let op = match (kind, iteration) {
                    (LoopKind::While { cond }, None) => {
                        let cond = self.region(cond)?;
                        self.sink.add("WhileLoop", (accumulator, cond.value, body.value))?
                    }
                    (_, Some((sym, binder))) => {
                        self.locals.remove(&sym);
                        let head =
                            if matches!(kind, LoopKind::For { .. }) { "ForEach" } else { "ForRange" };
                        self.sink.add(head, (accumulator, binder, body.value))?
                    }
                    _ => return Err(OptimizeError::Unsupported("loop form")),
                };
                self.locals.remove(loop_var);
                for (sym, _, _) in init_bindings {
                    self.locals.remove(sym);
                }
                return self.event(op, args.value, &term.ty);
            }
            TermKind::Soac(SoacOp::Map { lam, inputs }) => {
                let ([ArrayExpr::Var(VarRef::Symbol(input), input_ty)], [(_, element_ty)]) =
                    (inputs.as_slice(), lam.lam.params.as_slice())
                else {
                    return self.pending(term);
                };
                if fixed_i32_len(input_ty).is_none()
                    || *element_ty != types::i32()
                    || lam.lam.ret_ty != types::i32()
                    || !lam.data.captures.is_empty()
                {
                    return self.pending(term);
                }
                let input_ty = self.ty(input_ty)?;
                let arg = self.variable(*input, input_ty)?;
                let callback = self.term(&lam.lam.body)?;
                let op = self.sink.add("Map", callback.value)?;
                let args = self.vector(vec![arg.value]);
                return self.event(op, args, &term.ty);
            }
            TermKind::ArrayExpr(_) | TermKind::Soac(_) => {
                return self.pending(term);
            }
        };
        let value = if self.benchmark_defaults
            && !scalar_supported
            && latest.is_none()
            && term.ty == types::i32()
        {
            self.sink.add("I32", 0_i64)?
        } else {
            value
        };
        Ok(Operand { value, latest })
    }
}

#[cfg(test)]
#[path = "value_import_tests.rs"]
mod tests;
