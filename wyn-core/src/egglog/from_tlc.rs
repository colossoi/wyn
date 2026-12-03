//! Import TLC bodies as typed recursive expressions. Only binders have identities in the schema.
use super::{Imported, OptimizeError, Program};
use crate::binding_layout::{
    extract_io_decoration, extract_sampler_binding, extract_storage_binding, extract_texture_backing,
    extract_texture_binding, extract_texture_resource, extract_uniform_binding,
};
use crate::host::{DrawCall, GraphicsInvocation};
use crate::interface::{Attribute, EntryKind, EntryParamBindingKind, GraphicsStageGroup, IoDecoration};
use crate::tlc::data::{ExplicitCapturesPayload, ExplicitClosurePayload, PinnedEntry};
use crate::tlc::stage::OwnershipApplied;
use crate::tlc::{self, extract_lambda_params_ref, DefMeta, EntryPoint, TermKind, VarRef};
use crate::types::{self, Type};
use crate::SymbolId;
use egglog_engine::sort::VecContainer;
use egglog_engine::{Core, EGraph, FullState, RawValues, Value, Write};
use spirv::BuiltIn;
use std::marker::PhantomData;

pub type TlcTerm = tlc::Term<ExplicitClosurePayload, ExplicitCapturesPayload>;

pub fn from_tlc(source: &OwnershipApplied) -> Result<Program<Imported>, OptimizeError> {
    let mut graph = EGraph::default();
    graph.parse_and_run_program(Some("TLC schema".into()), include_str!("schema.egg"))?;
    let mut types = wyn_base::Interner::new();
    graph.update(|sink| {
        Ok(Import {
            sink,
            types: &mut types,
        }
        .program(source))
    })??;
    Ok(Program {
        graph,
        types: types.into_arena(),
        stage: PhantomData,
    })
}

struct Import<'a, 'db, 't> {
    sink: FullState<'a, 'db>,
    types: &'t mut wyn_base::Interner<u32, Type>,
}

impl Import<'_, '_, '_> {
    fn ty(&mut self, ty: &Type) -> Result<Value, OptimizeError> {
        Ok(self.sink.add("TypeRef", i64::from(self.types.intern(ty)))?)
    }

    fn program(&mut self, source: &OwnershipApplied) -> Result<(), OptimizeError> {
        let mut entries = 0;
        let mut stub_interfaces = 0;
        for def in &source.defs {
            let expr = self.term(&def.body)?;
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
                    self.sink.add("EmptyBody", RawValues(vec![]))?
                }
                (None, [out])
                    if compute
                        && out.attribute.is_none()
                        && out.ty == types::i32()
                        && result.ty == types::i32() =>
                {
                    self.sink.add("ReturnBody", expr)?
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
        let (_, params) = extract_lambda_params_ref(body);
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

    fn terms(&mut self, terms: &[TlcTerm]) -> Result<Value, OptimizeError> {
        let items = terms.iter().map(|t| self.term(t)).collect::<Result<_, _>>()?;
        Ok(self.vector(items))
    }

    fn term(&mut self, term: &TlcTerm) -> Result<Value, OptimizeError> {
        use TermKind::*;
        let kind = match &term.kind {
            Var(VarRef::Symbol(id)) => {
                let id = self.symbol(*id)?;
                self.sink.add("Var", id)?
            }
            Var(VarRef::Builtin { id, overload_idx }) => {
                self.sink.add("Builtin", (id.as_index() as i64, *overload_idx as i64))?
            }
            BinOp(op) => {
                let value = self.sink.add("Binary", op.op.symbol())?;
                self.sink.add("BinOp", value)?
            }
            UnOp(op) => {
                let value = self.sink.add("Unary", op.op.symbol())?;
                self.sink.add("UnOp", value)?
            }
            IntLit(n) => self.sink.add("IntLit", n.as_str())?,
            FloatLit(n) => self.sink.add("FloatBits", i64::from(n.to_bits()))?,
            BoolLit(b) => self.sink.add("BoolLit", *b)?,
            UnitLit => self.sink.add("UnitLit", RawValues(vec![]))?,
            App { func, args } => {
                let func = self.term(func)?;
                let args = self.terms(args)?;
                self.sink.add("App", (func, args))?
            }
            Let {
                name,
                name_ty,
                rhs,
                body,
            } => {
                let name = self.symbol(*name)?;
                let ty = self.ty(name_ty)?;
                let rhs = self.term(rhs)?;
                let body = self.term(body)?;
                self.sink.add("Let", (name, ty, rhs, body))?
            }
            If {
                cond,
                then_branch,
                else_branch,
            } => {
                let cond = self.term(cond)?;
                let yes = self.term(then_branch)?;
                let no = self.term(else_branch)?;
                self.sink.add("If", (cond, yes, no))?
            }
            Tuple(fields) | VecLit(fields) => {
                let fields = self.terms(fields)?;
                self.sink.add(
                    if matches!(term.kind, Tuple(_)) { "Tuple" } else { "VecLit" },
                    fields,
                )?
            }
            TupleProj { tuple, idx } => {
                let tuple = self.term(tuple)?;
                self.sink.add("TupleProj", (tuple, *idx as i64))?
            }
            Lambda(lam) => {
                let mut params = Vec::with_capacity(lam.params.len());
                for (name, ty) in &lam.params {
                    let name = self.symbol(*name)?;
                    let ty = self.ty(ty)?;
                    params.push(self.sink.add("Bind", (name, ty))?);
                }
                let params = self.vector(params);
                let ret = self.ty(&lam.ret_ty)?;
                let body = self.term(&lam.body)?;
                self.sink.add("Lambda", (params, ret, body))?
            }
            Closure(closure) => {
                let code = self.symbol(closure.code)?;
                let captures = self.terms(&closure.captures)?;
                self.sink.add("Closure", (code, closure.param_count as i64, captures))?
            }
            Coerce { inner, target_ty } => {
                let inner = self.term(inner)?;
                let target = self.ty(target_ty)?;
                self.sink.add("Coerce", (inner, target))?
            }
            Index { array, index } => {
                let array = self.term(array)?;
                let index = self.term(index)?;
                self.sink.add("Index", (array, index))?
            }
            Extern(name) => self.sink.add("Extern", name.as_str())?,
            ArrayExpr(_) | Loop { .. } | Soac(_) => {
                let op = match &term.kind {
                    ArrayExpr(_) => "array",
                    Loop { .. } => "loop",
                    _ => "soac",
                };
                let mut children = Vec::new();
                let mut result = Ok(());
                term.for_each_child(&mut |child| {
                    if result.is_ok() {
                        result = self.term(child).map(|v| children.push(v));
                    }
                });
                result?;
                let children = self.vector(children);
                self.sink.add("Pending", (op, children))?
            }
        };
        let ty = self.ty(&term.ty)?;
        Ok(self.sink.add("Typed", (ty, kind))?)
    }
}

#[cfg(test)]
#[test]
fn native_let_round_trip_preserves_symbols_and_literal_spelling() {
    let mut ids = tlc::TermIdSource::new();
    let mut node = |k| TlcTerm::fresh(&mut ids, types::i32(), crate::ast::Span::generated(), k);
    let symbol = SymbolId(17);
    let rhs = node(TermKind::IntLit("002".into()));
    let body = node(TermKind::Var(VarRef::Symbol(symbol)));
    let term = node(TermKind::Let {
        name: symbol,
        name_ty: types::i32(),
        rhs: rhs.into(),
        body: body.into(),
    });
    let mut graph = EGraph::default();
    graph.parse_and_run_program(None, include_str!("schema.egg")).unwrap();
    let mut types = wyn_base::Interner::new();
    graph
        .update(|sink| {
            let mut import = Import {
                sink,
                types: &mut types,
            };
            let expr = import.term(&term).unwrap();
            let key = import.symbol(SymbolId(42)).unwrap();
            import.sink.set("DefinitionBody", key, expr)?;
            Ok(())
        })
        .unwrap();
    let program = Program::<Imported> {
        graph,
        types: types.into_arena(),
        stage: PhantomData,
    };
    let restored = program.tlc_body(SymbolId(42), &mut ids).unwrap();
    let TermKind::Let {
        name,
        name_ty,
        rhs,
        body,
    } = restored.kind
    else {
        panic!("expected let")
    };
    assert_eq!((name, name_ty), (symbol, types::i32()));
    assert!(matches!(rhs.kind, TermKind::IntLit(ref text) if text == "002"));
    assert!(matches!(body.kind, TermKind::Var(VarRef::Symbol(id)) if id == symbol));
}
