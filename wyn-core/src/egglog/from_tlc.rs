//! Import TLC as values and region-owned evaluation events.
use super::{GraphicsDraws, Imported, OptimizeError, Program, FUNDAMENTAL_TYPES};
use crate::ast::Span;
use crate::binding_layout::{
    extract_io_decoration, extract_sampler_binding, extract_storage_binding, extract_texture_backing,
    extract_texture_binding, extract_texture_resource, extract_uniform_binding,
};
use crate::builtins::lowering::PrimOp;
use crate::builtins::{by_id, catalog, BuiltinKind, BuiltinLowering, Purity};
use crate::host::{DrawCall, RasterState, ResultKind};
use crate::interface::lowering::{entry_output_arity, AUTO_STORAGE_SET};
use crate::interface::{
    Attribute, DrawBufferOperand, EntryKind, EntryParamBindingKind, GraphicsStageGroup, IoDecoration,
};
use crate::op::{BinaryOperator, Speculation};
use crate::ssa::layout::{std430_type_layout, storage_value_type};
use crate::tlc::callback_safety::{CallbackSafety, SafetyAnalysis};
use crate::tlc::data::{ExplicitCapturesPayload, ExplicitClosurePayload, PinnedEntry};
use crate::tlc::stage::OwnershipApplied;
use crate::tlc::{
    self, extract_lambda_params_ref, ArrayExpr, DefMeta, EntryPoint, LoopKind, SoacOp, TermKind, VarRef,
};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{BindingRef, LookupMap, SymbolId};
use egglog_engine::sort::{SetContainer, VecContainer};
use egglog_engine::{Core, EGraph, FullState, RawValues, Value, Write};
use std::collections::BTreeSet;
use std::mem;
use wyn_base::timing;

pub type TlcTerm = tlc::Term<ExplicitClosurePayload, ExplicitCapturesPayload>;

// Linked arrays cross the shader ABI by value, with their declared dimensions.
fn linked_value_type(ty: &Type) -> Type {
    let Type::Constructed(name, args) = ty else {
        return ty.clone();
    };
    let mut args = args.iter().map(linked_value_type).collect::<Vec<_>>();
    if let (TypeName::Array, [_, variant, dims @ .., buffer]) = (name, args.as_mut_slice()) {
        if !dims.is_empty() && dims.iter().all(|dim| matches!(dim, Type::Constructed(TypeName::Size(_), _)))
        {
            *variant = types::array_variant_composite();
            *buffer = types::no_buffer();
        }
    }
    Type::Constructed(name.clone(), args)
}

pub fn from_tlc(source: &OwnershipApplied) -> Result<Program<Imported>, OptimizeError> {
    let mut graph = timing::time("egglog / initialize", || -> Result<_, OptimizeError> {
        let mut graph = EGraph::default();
        graph.parse_and_run_program(Some("TLC schema".into()), super::phases::SCHEMA)?;
        Ok(graph)
    })?;
    let mut types = wyn_base::Interner::new();
    let mut draws = GraphicsDraws::default();
    let first_scratch_binding = timing::time("egglog / import TLC", || {
        graph.update(|sink| {
            Ok(Import {
                sink,
                types: &mut types,
                safety: SafetyAnalysis::new(source),
                locals: LookupMap::default(),
                repacked: LookupMap::new(),
                columns: LookupMap::new(),
                next_event: 0,
                definition_symbol: None,
                region: OpenRegion::default(),
            }
            .program(source, &mut draws))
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
    timing::time("egglog / type queries", || {
        graph.parse_and_run_program(None, super::phases::IMPORT_TYPES)
    })?;
    Ok(Program {
        graph,
        types,
        first_scratch_binding,
        draws,
        stage: Imported,
    })
}

#[derive(Clone, Copy)]
enum Binding {
    Local(Operand),
    ParameterProjection(Operand),
    Parameter(Value),
}

// The latest dependency identifies captures from an enclosing evaluation region.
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
    ranges: BTreeSet<Value>,
    events: BTreeSet<Value>,
    orders: BTreeSet<Value>,
}

struct StorageParameterField {
    symbol: SymbolId,
    ty: Type,
    binding: BindingRef,
}

struct Import<'a, 'db, 't> {
    sink: FullState<'a, 'db>,
    types: &'t mut wyn_base::Interner<u32, Type>,
    locals: LookupMap<SymbolId, Binding>,
    // Preserve unprojected tuple results and resolve columns of named series directly.
    repacked: LookupMap<Value, Value>,
    columns: LookupMap<Value, Vec<Value>>,
    safety: SafetyAnalysis<'t>,
    next_event: i64,
    definition_symbol: Option<Value>,
    region: OpenRegion,
}

impl Import<'_, '_, '_> {
    fn ty(&mut self, ty: &Type) -> Result<Value, OptimizeError> {
        if let Type::Constructed(name, args) = ty {
            if args.is_empty() {
                if let Some((_, head)) = FUNDAMENTAL_TYPES.iter().find(|(primitive, _)| primitive == name) {
                    let value = self.sink.add(head, RawValues(vec![]))?;
                    self.sink.add("RegisterValueType", value)?;
                    return Ok(value);
                }
            }
        }
        let value = self.sink.add("TypeRef", i64::from(self.types.intern(ty)))?;
        if ty.array_variant().is_some_and(types::is_array_variant_view) {
            self.sink.add("StorageArrayType", value)?;
        }
        if ty.array_variant().is_some_and(types::is_array_variant_composite) {
            self.sink.add("LocalArrayValueType", value)?;
        }
        let unwrapped = types::strip_existentials(ty);
        if unwrapped.is_vec() || unwrapped.is_mat() {
            self.sink.add("RegisterValueType", value)?;
        }
        if unwrapped.is_array() {
            self.sink.add("RegularArrayType", value)?;
        }
        if let Type::Constructed(name @ (TypeName::Tuple(_) | TypeName::Record(_)), fields) = unwrapped {
            let mut members = Vec::with_capacity(fields.len());
            for (slot, field) in fields.iter().enumerate() {
                let field = self.ty(field)?;
                if matches!(name, TypeName::Tuple(_)) {
                    self.sink.add("TupleComponent", (value, slot as i64, field))?;
                }
                members.push(field);
            }
            let members = self.vector(members);
            self.sink.set("ProductMembers", value, members)?;
        }
        if unwrapped.is_array() || types::as_soa_tuple(unwrapped).is_some() {
            self.sink.add("CollectionType", value)?;
        }
        let member = types::as_soa_tuple(unwrapped).and_then(|fields| fields.first()).unwrap_or(unwrapped);
        if member.is_array() {
            let mut axis = 0_i64;
            let (dimensions, array) = crate::types::rectangular_axes(member);
            for dim in dimensions {
                if let Type::Constructed(TypeName::Size(size), _) = dim {
                    let size =
                        i64::try_from(*size).map_err(|_| OptimizeError::Unsupported("array extent"))?;
                    self.sink.add("FixedCollectionAxis", (value, axis, size))?;
                } else {
                    self.sink.add("DynamicCollectionAxis", (value, axis))?;
                }
                axis += 1;
            }
            self.sink.add("CollectionRank", (value, axis))?;
            if unwrapped.is_array() {
                let leaf = self.ty(array)?;
                self.sink.add("RectangularLeaf", (value, leaf))?;
                if crate::types::collection_element(unwrapped).as_ref() == Some(array) {
                    self.sink.add("LeafLane", value)?;
                }
            }
        }
        Ok(value)
    }

    fn program(
        &mut self,
        source: &OwnershipApplied,
        draws: &mut GraphicsDraws,
    ) -> Result<u32, OptimizeError> {
        let mut bindings = source.global_context.auto_storage_binding_ids.clone();
        let mut entries = 0;
        let mut last_symbol = None;

        for builtin in catalog().defs() {
            for overload in 0..builtin.overloads().len() {
                if builtin.is_reusable(overload) && !builtin.is_speculatable(overload) {
                    self.sink.add("ReusableBuiltin", (builtin.id.as_index() as i64, overload as i64))?;
                }
            }
        }
        self.sink.add("ViewSliceBuiltin", catalog().known().slice.as_index() as i64)?;
        let known = catalog().known();
        for id in [known.scratch_alloc, known.empty_like] {
            self.sink.add("FreshArrayBuiltin", id.as_index() as i64)?;
        }
        self.sink.add("SizedArrayBuiltin", known.scratch_alloc.as_index() as i64)?;
        self.sink.add("LengthBuiltin", known.length.as_index() as i64)?;
        self.sink.add("RecordUpdateBuiltin", known.record_with.as_index() as i64)?;
        for builtin in [known.array_with, known.array_with_in_place] {
            self.sink.add("ArrayUpdateBuiltin", builtin.as_index() as i64)?;
        }
        self.sink.add("TextureLoadBuiltin", known.texture_load.as_index() as i64)?;
        for builtin in [known.array_with, known.array_with_in_place, known.empty_like] {
            self.sink.add("CopiesExtentBuiltin", builtin.as_index() as i64)?;
        }
        for &(op, _) in super::HOST_BINARY {
            let binary = self.sink.add("Binary", op.symbol())?;
            self.sink.add("HostBinary", binary)?;
            let fact = match op.speculation() {
                Speculation::Always => "SpeculatableBinary",
                Speculation::PositiveDivisor => "NeedsPositiveDivisor",
                Speculation::Guarded => continue,
            };
            self.sink.add(fact, binary)?;
        }
        let host_types = [
            TypeName::Bool,
            TypeName::Int(32),
            TypeName::UInt(32),
            TypeName::Float(32),
        ];
        for from in &host_types {
            for to in &host_types {
                if let Some(id) = catalog().conversion(to, from) {
                    if *to != TypeName::Bool {
                        self.sink.add("ShapeCastBuiltin", id.as_index() as i64)?;
                        let def = by_id(id);
                        if (0..def.overloads().len()).all(|i| def.is_speculatable(i)) {
                            let source = self.ty(&Type::Constructed(from.clone(), vec![]))?;
                            let target = self.ty(&Type::Constructed(to.clone(), vec![]))?;
                            self.sink.add("SpeculatableCast", (source, target))?;
                        }
                    }
                }
            }
        }
        for builtin in catalog().defs() {
            for (overload, signature) in builtin.overloads().iter().enumerate() {
                if (builtin.id == known.max
                    || matches!(signature.lowering, BuiltinLowering::PrimOp(PrimOp::GlslExt(42))))
                    && builtin.is_speculatable(overload)
                {
                    self.sink.add(
                        "IntegerMaxBuiltin",
                        (builtin.id.as_index() as i64, overload as i64),
                    )?;
                }
            }
            if builtin.raw.purity == Purity::Effectful || builtin.raw.kind == BuiltinKind::InternalIntrinsic
            {
                self.sink.add("SerialBuiltin", builtin.id.as_index() as i64)?;
            }
        }
        for def in &source.defs {
            let sym = self.symbol(def.name)?;
            self.definition_symbol = Some(sym);
            let mut split = LookupMap::default();
            if let DefMeta::EntryPoint(entry) = &def.meta {
                if entry
                    .data
                    .param_bindings
                    .iter()
                    .flatten()
                    .any(|param| matches!(&param.kind, EntryParamBindingKind::TupleOfViews(_)))
                {
                    let (_, params) = extract_lambda_params_ref(&def.body);
                    let last = last_symbol
                        .get_or_insert_with(|| source.symbols.ids().map(|id| id.0).max().unwrap_or(0));
                    for ((symbol, ty), binding) in params.iter().zip(&entry.data.param_bindings) {
                        let Some(EntryParamBindingKind::TupleOfViews(bindings)) =
                            binding.as_ref().map(|binding| &binding.kind)
                        else {
                            continue;
                        };
                        let Type::Constructed(TypeName::Tuple(_), fields) = types::strip_existentials(ty)
                        else {
                            return Err(OptimizeError::Unsupported("split storage parameter type"));
                        };
                        if fields.len() != bindings.len() {
                            return Err(OptimizeError::Unsupported("split storage parameter arity"));
                        }
                        let mut storage_fields = Vec::with_capacity(fields.len());
                        for (ty, binding) in fields.iter().zip(bindings) {
                            *last = last
                                .checked_add(1)
                                .ok_or(OptimizeError::Unsupported("split storage parameter symbols"))?;
                            storage_fields.push(StorageParameterField {
                                symbol: SymbolId(*last),
                                ty: ty.clone(),
                                binding: binding.binding,
                            });
                        }
                        split.insert(*symbol, storage_fields);
                    }
                }
            }
            let (expr, result_region, has_events) = self.definition(&def.body, &split)?;
            self.definition_symbol = None;
            self.sink.set("DefinitionBody", sym, expr)?;
            if let DefMeta::Function = &def.meta {
                if let Some(name) = source.symbols.get(def.name) {
                    self.sink.set("DefinitionName", sym, name.as_str())?;
                }
            }
            let DefMeta::EntryPoint(entry) = &def.meta else {
                continue;
            };
            entries += 1;
            let decl = &entry.declaration;
            let (result, params) = extract_lambda_params_ref(&def.body);
            for ((symbol, _), diet) in params.iter().zip(&def.param_diets) {
                if diet.is_consuming_at_root() {
                    let sym = self.symbol(*symbol)?;
                    self.sink.add("ConsumingShaderParameter", sym)?;
                }
            }
            let compute = decl.entry_kind == EntryKind::Compute
                && decl.compute_dispatch.is_none()
                && decl.source_entry.is_none()
                && decl.graphics_group.is_none()
                && !decl.buffer_demand;
            let name = decl.name.as_str();
            if decl.entry_kind == EntryKind::Compute {
                self.sink.add("ComputeEntryRegion", (name, result_region))?;
            }
            if let Some(grid) = &decl.compute_dispatch {
                let grid =
                    self.sink.add("Grid", (i64::from(grid.x), i64::from(grid.y), i64::from(grid.z)))?;
                self.sink.set("AuthoredGrid", name, grid)?;
            } else {
                self.sink.add("AutomaticGrid", name)?;
            }
            let body = match (&decl.graphics_group, decl.outputs.as_slice()) {
                (Some(group), _) => {
                    let interface =
                        self.graphics_interface(entry, &def.body, group, source, draws, &split)?;
                    let kind = match decl.entry_kind {
                        EntryKind::Vertex => "VertexBody",
                        EntryKind::Fragment => "FragmentBody",
                        _ => return Err(OptimizeError::Unsupported("non-graphics stage in selected draw")),
                    };
                    for slot in 0..decl.outputs.len() as i64 {
                        let actual = self.sink.add("OutputParameter", slot)?;
                        self.sink.set("EntryOutput", (name, slot), actual)?;
                    }
                    self.sink.add(kind, (interface, expr))?
                }
                (None, []) if compute && params.is_empty() && result.ty == types::unit() && !has_events => {
                    self.sink.add("EmptyBody", RawValues(vec![]))?
                }
                (None, _) if decl.entry_kind == EntryKind::Compute => {
                    if decl.buffer_demand {
                        self.sink.add("GeneratedResultKernel", name)?;
                    }
                    let inputs = self.shader_inputs(entry, &def.body, &split)?;
                    let owner = decl.source_entry.as_ref().map_or(name, |source| source.name.as_str());
                    let mut outputs = Vec::new();
                    let demanded_output =
                        (decl.buffer_demand && decl.outputs.is_empty()).then_some((&result.ty, None));
                    let record_fields =
                        match (decl.outputs.as_slice(), types::strip_existentials(&result.ty)) {
                            ([output], Type::Constructed(TypeName::Record(_), fields))
                                if output.attribute.is_none()
                                    && entry_output_arity(decl, &result.ty) > 1
                                    && fields.iter().any(|ty| types::strip_existentials(ty).is_array()) =>
                            {
                                Some(fields.as_slice())
                            }
                            _ => None,
                        };
                    let interface_outputs = decl
                        .outputs
                        .iter()
                        .flat_map(|output| {
                            let fields = record_fields.unwrap_or_else(|| std::slice::from_ref(&output.ty));
                            fields.iter().map(move |ty| (ty, output.attribute.as_ref()))
                        })
                        .chain(demanded_output);
                    for (i, (ty, attribute)) in interface_outputs.enumerate() {
                        if attribute.is_none() && !decl.buffer_demand {
                            self.sink.add("ImplicitKernelOutput", (name, i as i64))?;
                        }
                        let binding = match attribute {
                            Some(Attribute::Storage { set, binding, .. }) => {
                                BindingRef::new(*set, *binding)
                            }
                            None => BindingRef::new(AUTO_STORAGE_SET, bindings.next_id()),
                            _ => return Err(OptimizeError::Unsupported("compute output decoration")),
                        };
                        let mut aliases = Vec::new();
                        if let Some(source) = &decl.source_entry {
                            for field in source
                                .outputs
                                .get(i)
                                .ok_or(OptimizeError::Unsupported("source output mapping"))?
                            {
                                let kind = match field.kind {
                                    ResultKind::Value => "value",
                                    ResultKind::TupleField => "tuple",
                                    ResultKind::RecordField => "record",
                                };
                                aliases.push(
                                    self.sink.add(
                                        "SourceField",
                                        (field.index as i64, field.name.as_str(), kind),
                                    )?,
                                );
                            }
                        } else if !decl.buffer_demand {
                            let (label, kind) = if decl.outputs.len() == 1 && record_fields.is_none() {
                                (name.to_owned(), "value")
                            } else if let Type::Constructed(TypeName::Record(fields), _) =
                                types::strip_existentials(&result.ty)
                            {
                                (
                                    fields
                                        .0
                                        .get(i)
                                        .ok_or_else(|| {
                                            OptimizeError::Output(format!("missing result field {i}"))
                                        })?
                                        .clone(),
                                    "record",
                                )
                            } else {
                                (format!("result_{i}"), "tuple")
                            };
                            aliases.push(self.sink.add("SourceField", (i as i64, label.as_str(), kind))?);
                        }
                        let aliases = self.vector(aliases);
                        let ty = self.ty(ty)?;
                        outputs.push(self.sink.add(
                            "StorageOutput",
                            (ty, i64::from(binding.set), i64::from(binding.binding), aliases),
                        )?);
                    }
                    let outputs = self.vector(outputs);
                    let declared: Vec<_> = decl.outputs.iter().map(|output| &output.ty).collect();
                    if let Some(layout) = self.output_layout(&result.ty, &declared, result.span)? {
                        self.sink.add("EntryOutputLayout", (name, result_region, layout))?;
                    }
                    self.sink.add("KernelBody", (owner, inputs, outputs, expr))?
                }
                _ => return Err(OptimizeError::Unsupported("entry invocation")),
            };
            let entry = self.sink.add("EntryDef", (decl.name.as_str(), body))?;
            self.sink.add("ProgramEntry", entry)?;
            self.sink.set("EntryOrder", entry, entries as i64)?;
        }
        if entries == 0 {
            return Err(OptimizeError::Output("program has no entries".into()));
        }
        Ok(bindings.peek_id())
    }

    fn graphics_interface(
        &mut self,
        entry: &EntryPoint<PinnedEntry>,
        body: &TlcTerm,
        group: &GraphicsStageGroup,
        source: &OwnershipApplied,
        draws: &mut GraphicsDraws,
        split: &LookupMap<SymbolId, Vec<StorageParameterField>>,
    ) -> Result<Value, OptimizeError> {
        let owner = source.symbols.get(group.root).ok_or(OptimizeError::Unsupported("graphics owner"))?;
        let mut invocation = group.invocation.clone();
        if invocation.raster_state != RasterState::default() {
            return Err(OptimizeError::Unsupported("draw raster state"));
        }
        if let DrawCall::Indirect { offset, .. } | DrawCall::IndexedIndirect { offset, .. } =
            &invocation.draw
        {
            i64::try_from(*offset).map_err(|_| OptimizeError::Unsupported("indirect offset"))?;
        }
        for operand in invocation.draw.indices().into_iter().chain(invocation.draw.indirect_commands()) {
            match operand {
                DrawBufferOperand::Input(input) if input.elements.is_some() => {
                    return Err(OptimizeError::Unsupported(
                        "imported draw input with computed extent",
                    ));
                }
                DrawBufferOperand::Result { entry, .. } if !draws.producers.contains_key(entry) => {
                    let producer = source
                        .defs
                        .iter()
                        .find_map(|def| match &def.meta {
                            DefMeta::EntryPoint(ep) if def.name == *entry => Some(&ep.declaration.name),
                            _ => None,
                        })
                        .ok_or(OptimizeError::Unsupported("draw producer"))?;
                    draws.producers.insert(*entry, producer.clone());
                }
                _ => {}
            }
        }
        if let Some(DrawBufferOperand::Result { entry, slot }) = invocation.draw.counted_buffer_mut() {
            let producer = &draws.producers[entry];
            self.sink.add("DrawOutputLength", (producer.as_str(), *slot as i64))?;
        }
        let draw = draws.invocations.len() as i64;
        draws.invocations.push(invocation);
        let decl = &entry.declaration;
        let inputs = self.shader_inputs(entry, body, split)?;
        let mut outputs = Vec::new();
        for out in &decl.outputs {
            let ty = self.ty(&out.ty)?;
            outputs.push(match &out.attribute {
                Some(Attribute::BuiltIn(b)) => self.sink.add("BuiltinOutput", (ty, *b as i64))?,
                Some(Attribute::Varying(n)) => self.sink.add("LocationOutput", (ty, i64::from(*n)))?,
                Some(Attribute::Target(name)) => self.sink.add("ColorTarget", (ty, name.as_str()))?,
                _ => return Err(OptimizeError::Unsupported("graphics output decoration")),
            });
        }
        let outputs = self.vector(outputs);
        Ok(self.sink.add(
            "StageDef",
            (owner.as_str(), i64::from(group.operation), draw, inputs, outputs),
        )?)
    }

    fn shader_inputs(
        &mut self,
        entry: &EntryPoint<PinnedEntry>,
        body: &TlcTerm,
        split: &LookupMap<SymbolId, Vec<StorageParameterField>>,
    ) -> Result<Value, OptimizeError> {
        let decl = &entry.declaration;
        let (_, params) = extract_lambda_params_ref(body);
        if params.len() != decl.params.len() {
            return Err(OptimizeError::Output(
                "entry parameter count differs from its declaration".into(),
            ));
        }
        let mut inputs = Vec::new();
        let mut constant_offset = 0u32;
        for (idx, ((sym, ty), param)) in params.iter().zip(&decl.params).enumerate() {
            if let Some(fields) = split.get(sym) {
                for (index, field) in fields.iter().enumerate() {
                    let name = format!("{}_{index}", param.name);
                    let ty = self.ty(&field.ty)?;
                    let sym = self.symbol(field.symbol)?;
                    self.sink.add(
                        "InputStorageSlot",
                        (
                            sym,
                            i64::from(field.binding.set),
                            i64::from(field.binding.binding),
                        ),
                    )?;
                    let storage = self.sink.add(
                        "StorageInput",
                        (i64::from(field.binding.set), i64::from(field.binding.binding)),
                    )?;
                    let storage = if decl.entry_kind == EntryKind::Compute {
                        self.input_layout(storage, sym, &field.ty)?
                    } else {
                        storage
                    };
                    let input = self.sink.add("ShaderParam", (name.as_str(), ty, storage))?;
                    inputs.push(input);
                }
                continue;
            }
            let pinned = match entry.data.param_bindings.get(idx).and_then(Option::as_ref).map(|p| &p.kind)
            {
                Some(EntryParamBindingKind::Single { binding, .. }) => Some(*binding),
                Some(EntryParamBindingKind::TupleOfViews(_)) => {
                    return Err(OptimizeError::Unsupported("missing split storage parameters"));
                }
                None => None,
            };
            let input = if let Some(d) = extract_io_decoration(param) {
                match d {
                    IoDecoration::BuiltIn(b) => self.sink.add("BuiltinInput", b as i64)?,
                    IoDecoration::Location(n) => self.sink.add("LocationInput", i64::from(n))?,
                }
            } else {
                let binding = if let Some(b) = pinned.or_else(|| extract_storage_binding(param)) {
                    Some(("StorageInput", b))
                } else if let Some(b) = extract_uniform_binding(param) {
                    Some(("UniformInput", b))
                } else if let Some(b) = extract_sampler_binding(param) {
                    Some(("SamplerInput", b))
                } else {
                    extract_texture_binding(param).map(|b| ("TextureInput", b))
                };
                if let Some((kind, binding)) = binding {
                    if kind == "StorageInput" && ty.is_array() {
                        let sym = self.symbol(*sym)?;
                        self.sink.add(
                            "InputStorageSlot",
                            (sym, i64::from(binding.set), i64::from(binding.binding)),
                        )?;
                    }
                    if kind == "UniformInput" {
                        let sym = self.symbol(*sym)?;
                        self.sink.add("UniformShapeParameter", sym)?;
                        self.sink.add("HostEntryParameter", sym)?;
                    }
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
                } else if decl.entry_kind == EntryKind::Compute {
                    let Some((size, align)) = std430_type_layout(&storage_value_type(ty)) else {
                        return Err(OptimizeError::Output(format!(
                            "entry input {} has no fixed layout",
                            param.name
                        )));
                    };
                    let offset = constant_offset.div_ceil(align) * align;
                    constant_offset = offset + size;
                    let sym = self.symbol(*sym)?;
                    self.sink.add("HostEntryParameter", sym)?;
                    self.sink.add("PushConstantInput", (i64::from(offset), i64::from(size)))?
                } else {
                    return Err(OptimizeError::Output(format!(
                        "unsupported entry input {}",
                        param.name
                    )));
                }
            };
            let t = self.ty(ty)?;
            let input = if decl.entry_kind == EntryKind::Compute
                && ty.is_array()
                && (pinned.is_some() || extract_storage_binding(param).is_some())
            {
                let sym = self.symbol(*sym)?;
                self.input_layout(input, sym, ty)?
            } else {
                input
            };
            let parameter = self.sink.add("ShaderParam", (param.name.as_str(), t, input))?;
            inputs.push(parameter);
        }
        Ok(self.vector(inputs))
    }

    fn input_layout(
        &mut self,
        storage_input: Value,
        sym: Value,
        ty: &Type,
    ) -> Result<Value, OptimizeError> {
        let storage = storage_value_type(&types::canonical_storage_buffer_ty(ty));
        let (axes, leaf) = crate::types::rectangular_axes(&storage);
        if axes.is_empty() {
            return Ok(storage_input);
        }
        let fixed = axes
            .into_iter()
            .map(|a| match a {
                Type::Constructed(TypeName::Size(n), _) => i64::try_from(*n)
                    .ok()
                    .filter(|n| *n <= i64::from(u32::MAX))
                    .ok_or(OptimizeError::Unsupported("array dimension")),
                _ => Ok(-1),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let stride = crate::ssa::layout::storage_elem_stride(leaf)
            .ok_or(OptimizeError::Unsupported("array leaf stride"))?;
        let row = fixed[1..].iter().try_fold(stride, |n, &d| n.checked_mul(u32::try_from(d).ok()?));
        let constraints = fixed.iter().map(|&d| self.sink.base_to_value(d)).collect();
        let constraints = self.vector(constraints);
        let mut axes = Vec::new();
        for (i, &d) in fixed.iter().enumerate() {
            let source = match (d, i, row) {
                (n, _, _) if n >= 0 => self.sink.add("I32", n)?,
                (_, 0, Some(n)) if n > 0 => self.sink.add("BufferRows", (sym, i64::from(n)))?,
                _ => self.sink.add("CallerDimension", (sym, i as i64, constraints, i64::from(stride)))?,
            };
            self.sink.set("InputAxis", (sym, i as i64), source)?;
            axes.push(source);
        }
        let bytes = if fixed.contains(&-1) {
            self.sink.add("RuntimeInputBytes", RawValues(vec![]))?
        } else {
            let n = if fixed.contains(&0) {
                0
            } else {
                fixed
                    .iter()
                    .try_fold(u64::from(stride), |n, &d| n.checked_mul(d as u64))
                    .ok_or(OptimizeError::Unsupported("input size overflow"))?
            };
            self.sink.add("FixedInputBytes", n.to_string().as_str())?
        };
        let axes = self.vector(axes);
        let leaf = self.ty(leaf)?;
        Ok(self.sink.add("RectangularInput", (storage_input, leaf, bytes, axes))?)
    }
    fn vector(&mut self, data: Vec<Value>) -> Value {
        self.sink.container_to_value(VecContainer {
            data,
            do_rebuild: true,
        })
    }

    // Keep the innermost invocation region as the entry root as well as the lambda body.
    // This prevents minting a second identity for the same static event site.
    fn definition(
        &mut self,
        mut term: &TlcTerm,
        split: &LookupMap<SymbolId, Vec<StorageParameterField>>,
    ) -> Result<(Value, Value, bool), OptimizeError> {
        let mut layers = Vec::new();
        while let TermKind::Lambda(lambda) = &term.kind {
            let ty = self.ty(&term.ty)?;
            let mut binders = Vec::new();
            for (sym, ty) in &lambda.params {
                if let Some(fields) = split.get(sym) {
                    let mut values = Vec::with_capacity(fields.len());
                    for field in fields {
                        let sym = self.symbol(field.symbol)?;
                        let ty = self.ty(&field.ty)?;
                        binders.push(self.sink.add("Bind", (sym, ty))?);
                        values.push(self.sink.add("Param", (sym, ty))?);
                    }
                    let ty = self.ty(ty)?;
                    let values = self.vector(values);
                    let value = self.sink.add("Tuple", (ty, values))?;
                    self.locals.insert(*sym, Binding::Local(Operand { value, latest: None }));
                } else {
                    binders.push(self.parameter(*sym, ty)?);
                }
            }
            let binders = self.vector(binders);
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
            let wrapper = self.open_region();
            full = self.finish_region(
                wrapper,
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
        let ty = self.ty(ty)?;
        self.locals.insert(sym, Binding::Parameter(ty));
        let sym = self.symbol(sym)?;
        Ok(self.sink.add("Bind", (sym, ty))?)
    }

    fn symbol(&mut self, sym: SymbolId) -> Result<Value, OptimizeError> {
        Ok(self.sink.add("Sym", i64::from(sym.0))?)
    }

    fn open_region(&mut self) -> OpenRegion {
        // Reserve the activation before importing any nested bodies.
        let first_id = self.next_event;
        self.next_event += 1;
        OpenRegion {
            first_id,
            ..OpenRegion::default()
        }
    }

    fn scoped(&mut self, term: &TlcTerm) -> Result<(OpenRegion, Operand), OptimizeError> {
        let child = self.open_region();
        let parent = mem::replace(&mut self.region, child);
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
        let exit = child.last;
        let events = self.sink.container_to_value(SetContainer {
            data: child.events.clone(),
            do_rebuild: true,
        });
        let orders = self.sink.container_to_value(SetContainer {
            data: child.orders,
            do_rebuild: true,
        });
        let row = self.sink.add("Ev", child.first_id)?;
        let mut data = BTreeSet::new();
        for n in child.ranges {
            let cert = self.sink.add("RangeSize", row)?;
            data.insert(self.sink.add("Requires", (n, cert))?);
        }
        let proofs = self.sink.container_to_value(SetContainer {
            data,
            do_rebuild: true,
        });
        let region = self.sink.add("RegionDef", (events, orders, result.value, proofs))?;
        self.sink.set("RowSite", region, row)?;
        for event in child.events {
            self.sink.add("RegionMember", (region, event))?;
        }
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

    fn source_span(&mut self, span: Span) -> Result<Option<Value>, OptimizeError> {
        let Some(module) = span.module() else {
            return Ok(None);
        };
        let range = span.range();
        Ok(Some(self.sink.add(
            "SourceRange",
            (
                i64::from(u32::from(module)),
                i64::from(range.start()),
                i64::from(range.end()),
            ),
        )?))
    }

    fn event(
        &mut self,
        op: Value,
        args: Value,
        result_ty: &Type,
        span: Span,
    ) -> Result<Operand, OptimizeError> {
        self.bind_event(op, args, result_ty, span, None)
    }

    fn path_certificate(&mut self) -> Result<Value, OptimizeError> {
        let scope = self.sink.add("Ev", self.region.first_id)?;
        Ok(self.sink.add("OnPath", scope)?)
    }

    fn guarded_event(
        &mut self,
        op: Value,
        args: Value,
        result_ty: &Type,
        span: Span,
    ) -> Result<Operand, OptimizeError> {
        let cert = self.path_certificate()?;
        self.bind_event(op, args, result_ty, span, Some(cert))
    }

    fn bind_event(
        &mut self,
        op: Value,
        args: Value,
        result_ty: &Type,
        span: Span,
        cert: Option<Value>,
    ) -> Result<Operand, OptimizeError> {
        if *result_ty == types::unit() {
            let types = self.vector(vec![]);
            self.emit_event(op, args, types, span, cert)?;
            let value = self.sink.add("UnitLit", RawValues(vec![]))?;
            return Ok(Operand { value, latest: None });
        }
        let ty = self.ty(result_ty)?;
        let types = self.vector(vec![ty]);
        let (n, id) = self.emit_event(op, args, types, span, cert)?;
        Ok(Operand {
            value: self.sink.add("Result", (id, 0_i64))?,
            latest: Some(n),
        })
    }

    fn emit_event(
        &mut self,
        op: Value,
        args: Value,
        types: Value,
        span: Span,
        cert: Option<Value>,
    ) -> Result<(i64, Value), OptimizeError> {
        let n = self.next_event;
        self.next_event += 1;
        let id = self.sink.add("Ev", n)?;
        let certs = self.sink.container_to_value(SetContainer {
            data: cert.into_iter().collect(),
            do_rebuild: true,
        });
        let event = self.sink.add("Eval", (id, op, args, types, certs))?;
        if let Some(span) = self.source_span(span)? {
            self.sink.set("EventSpan", id, span)?;
        }
        self.region.events.insert(event);
        // A rewrite can erase a Result operand. Required source order survives on this edge.
        if let Some(prev) = self.region.last {
            let prev = self.sink.add("Ev", prev)?;
            self.region.orders.insert(self.sink.add("MustPrecede", (prev, id))?);
        }
        self.region.last = Some(n);
        Ok((n, id))
    }

    fn operands(&mut self, items: &[Operand]) -> Operand {
        Operand {
            value: self.vector(items.iter().map(|v| v.value).collect()),
            latest: items.iter().filter_map(|v| v.latest).max(),
        }
    }

    fn project(&mut self, ty: Value, tuple: Value, i: usize) -> Result<Value, OptimizeError> {
        match self.columns.get(&tuple) {
            Some(fields) => fields.get(i).copied().ok_or(OptimizeError::Unsupported("column index")),
            None => Ok(self.sink.add("TupleProj", (ty, tuple, i as i64))?),
        }
    }

    fn pack_results(&mut self, ty: Value, fields: Value) -> Result<Value, OptimizeError> {
        let tuple = self.sink.add("Tuple", (ty, fields))?;
        Ok(self.repacked.get(&tuple).copied().unwrap_or(tuple))
    }

    fn terms(&mut self, terms: &[TlcTerm]) -> Result<Operand, OptimizeError> {
        let items = terms.iter().map(|t| self.term(t)).collect::<Result<Vec<_>, _>>()?;
        Ok(self.operands(&items))
    }

    fn callback(&mut self, term: &TlcTerm) -> Result<Value, OptimizeError> {
        let value = self.term(term)?.value;
        match self.safety.callback(term) {
            CallbackSafety::Total => self.sink.add("TotalLaneFunction", value)?,
            CallbackSafety::Guarded => self.sink.add("GuardedLaneFunction", value)?,
            CallbackSafety::Unknown => return Ok(value),
        };
        Ok(value)
    }

    fn traversal_operand(&mut self, term: &TlcTerm) -> Result<Value, OptimizeError> {
        let operand = self.term(term)?;
        let locals = &self.locals;
        if operand.latest.is_none()
            && self.safety.total_value(term, &|sym| {
                matches!(
                    locals.get(&sym),
                    Some(Binding::Parameter(_) | Binding::ParameterProjection(_))
                )
            })
        {
            self.sink.add("TotalLaneValue", operand.value)?;
        }
        Ok(operand.value)
    }

    fn captures(
        &mut self,
        callback: &tlc::SoacBody<ExplicitClosurePayload, ExplicitCapturesPayload>,
    ) -> Result<Vec<Value>, OptimizeError> {
        callback.data.captures.iter().map(|(_, _, capture)| self.traversal_operand(capture)).collect()
    }

    fn lane_call(
        &mut self,
        gate: Value,
        f: Value,
        callback: &tlc::SoacBody<ExplicitClosurePayload, ExplicitCapturesPayload>,
        mut actuals: Vec<Value>,
    ) -> Result<Value, OptimizeError> {
        for capture in self.captures(callback)? {
            actuals.push(self.sink.add("BoundValue", capture)?);
        }
        let actuals = self.vector(actuals);
        Ok(self.sink.add("InvokeLane", (gate, f, actuals))?)
    }

    // Keep the descriptor form when it denotes the exact scalar width.
    // This preserves the array identity needed for fusion and scheduling.
    fn traversal_width(
        &mut self,
        width: tlc::Dimension,
        input: &ArrayExpr<ExplicitClosurePayload, ExplicitCapturesPayload>,
        source: Value,
    ) -> Result<Value, OptimizeError> {
        if input.dimension() == Some(width) {
            return Ok(self.sink.add("OuterLength", source)?);
        }
        let n = match width {
            tlc::Dimension::Constant(n) => self.sink.add("I32", i64::from(n))?,
            tlc::Dimension::Scalar(n) => {
                let ty = self.ty(&types::i32())?;
                self.variable(n, ty)?.value
            }
            tlc::Dimension::Input => return Err(OptimizeError::Unsupported("unresolved SOAC width")),
        };
        Ok(self.sink.add("ExplicitWidth", n)?)
    }

    fn array_operand(
        &mut self,
        array: &ArrayExpr<ExplicitClosurePayload, ExplicitCapturesPayload>,
    ) -> Result<Operand, OptimizeError> {
        if let ArrayExpr::Var(VarRef::Symbol(sym), ty) = array {
            let ty = self.ty(ty)?;
            return self.variable(*sym, ty);
        }
        if let ArrayExpr::Zip(inputs) = array {
            let ty = types::tuple(inputs.iter().map(ArrayExpr::array_type).collect());
            let ty = self.ty(&ty)?;
            let items =
                inputs.iter().map(|input| self.array_operand(input)).collect::<Result<Vec<_>, _>>()?;
            let items = self.operands(&items);
            return Ok(Operand {
                value: self.pack_results(ty, items.value)?,
                latest: items.latest,
            });
        }
        let ty = self.ty(&array.array_type())?;
        let (head, args) = match array {
            ArrayExpr::Literal(items) => ("ArrayLit", self.terms(items)?),
            ArrayExpr::Range { start, len, step } => {
                let mut args = vec![self.term(start)?, self.term(len)?];
                if let Some(step) = step {
                    args.push(self.term(step)?);
                }
                if len.ty == types::i32() {
                    self.region.ranges.insert(args[1].value);
                }
                ("RangeValue", self.operands(&args))
            }
            _ => return Err(OptimizeError::Unsupported("non-atomic collection input")),
        };
        Ok(Operand {
            value: self.sink.add(head, (ty, args.value))?,
            latest: args.latest,
        })
    }

    fn pending(&mut self, term: &TlcTerm) -> Result<Operand, OptimizeError> {
        let name = match &term.kind {
            TermKind::ArrayExpr(a) => match a {
                ArrayExpr::Literal(_) => "ArrayLiteral",
                ArrayExpr::Range { .. } => "Range",
                ArrayExpr::Zip(_) => "Zip",
                ArrayExpr::Var(..) => "ArrayVar",
            },
            _ => return Err(OptimizeError::Unsupported("unexpected pending operation")),
        };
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
        self.event(op, args, &term.ty, term.span)
    }

    // Both publication and indexing follow the same leaf order. The source is a
    // series in one case and an array expression in the other.
    fn map_columns(
        &mut self,
        value: Value,
        columns: &Type,
        result: &Type,
        project: fn(&mut Self, Value, usize, &Type) -> Result<Value, OptimizeError>,
        leaf: &mut impl FnMut(&mut Self, Value, &Type, &Type) -> Result<Operand, OptimizeError>,
    ) -> Result<Operand, OptimizeError> {
        let Some(columns) = types::as_soa_tuple(types::strip_existentials(columns)) else {
            return leaf(self, value, columns, result);
        };
        let Type::Constructed(TypeName::Tuple(_), fields) = types::strip_existentials(result) else {
            return Err(OptimizeError::Unsupported("product row type"));
        };
        if columns.len() != fields.len() {
            return Err(OptimizeError::Unsupported("product row arity"));
        }
        let mut items = Vec::with_capacity(fields.len());
        for (i, (column, field)) in columns.iter().zip(fields).enumerate() {
            let child = project(self, value, i, column)?;
            items.push(self.map_columns(child, column, field, project, leaf)?);
        }
        let fields = self.operands(&items);
        let ty = self.ty(result)?;
        let value = self.sink.add("Tuple", (ty, fields.value))?;
        self.columns.insert(value, items.iter().map(|x| x.value).collect());
        Ok(Operand { value, ..fields })
    }

    fn series_event(
        &mut self,
        term: &TlcTerm,
        width: Value,
        inputs: Value,
        steps: Value,
        states: Value,
        gate: Value,
        source: Value,
    ) -> Result<Operand, OptimizeError> {
        let n = self.next_event;
        let id = self.sink.add("Ev", n)?;
        let mut columns = Vec::new();
        let mut outputs = Vec::new();
        let logical = self.map_columns(
            source,
            &term.ty,
            &term.ty,
            |this, base, i, _| Ok(this.sink.add("SeriesField", (base, i as i64))?),
            &mut |this, source, column, _| {
                let value = this.sink.add("Result", (id, columns.len() as i64))?;
                columns.push(this.ty(column)?);
                outputs.push(this.sink.add("WriteEach", (gate, source))?);
                Ok(Operand {
                    value,
                    latest: Some(n),
                })
            },
        )?;
        let outputs = self.vector(outputs);
        let op = self.sink.add("Screma", (width, inputs, steps, states, outputs))?;
        let args = self.vector(vec![]);
        if columns.len() > 1 {
            let row = self.sink.add("WriteEach", (gate, source))?;
            self.sink.add("ColumnarSeries", (logical.value, id, op, row))?;
        }
        let types = self.vector(columns);
        self.emit_event(op, args, types, term.span, None)?;
        Ok(logical)
    }

    // Record the row layout required by the entry ABI. The producer and its consumers
    // stay logical through fusion. Each row output gets an identity for placement.
    fn output_layout(
        &mut self,
        ty: &Type,
        outputs: &[&Type],
        span: Span,
    ) -> Result<Option<Value>, OptimizeError> {
        let interleaved = |logical: &Type, target: &Type| {
            types::as_soa_tuple(types::strip_existentials(logical)).is_some()
                && types::strip_existentials(target).is_array()
        };
        let rows = |this: &mut Self, target: &Type| -> Result<_, OptimizeError> {
            let id = this.sink.add("Ev", this.next_event)?;
            this.next_event += 1;
            if let Some(span) = this.source_span(span)? {
                this.sink.set("EventSpan", id, span)?;
            }
            let ty = this.ty(target)?;
            let mut parent = ty;
            let mut row = types::strip_existentials(target).clone();
            while let Type::Constructed(TypeName::Array, args) = &mut row {
                // Array[elem, variant, outer, inner..., region].
                if args.len() == 4 {
                    row = args[0].clone();
                } else {
                    args.remove(2);
                }
                let child = this.ty(&row)?;
                this.sink.set("OutputRowType", parent, child)?;
                parent = child;
            }
            Ok((ty, id))
        };
        if let [target] = outputs {
            if interleaved(ty, target) {
                let row = rows(self, target)?;
                return Ok(Some(self.sink.add("InterleavedOutput", row)?));
            }
            return Ok(None);
        }
        let Type::Constructed(name @ (TypeName::Tuple(_) | TypeName::Record(_)), fields) =
            types::strip_existentials(ty)
        else {
            return Ok(None);
        };
        if fields.len() != outputs.len() || !fields.iter().zip(outputs).any(|(f, out)| interleaved(f, out))
        {
            return Ok(None);
        }
        let mut layouts = Vec::new();
        let mut types = Vec::new();
        for (field, target) in fields.iter().zip(outputs) {
            let logical = self.ty(field)?;
            if interleaved(field, target) {
                let (ty, id) = rows(self, target)?;
                layouts.push(self.sink.add("InterleavedField", (logical, ty, id))?);
                types.push((*target).clone());
            } else {
                layouts.push(self.sink.add("NativeField", logical)?);
                types.push(field.clone());
            }
        }
        let ty = self.ty(&Type::Constructed(name.clone(), types))?;
        let fields = self.vector(layouts);
        Ok(Some(self.sink.add("ProductLayout", (ty, fields))?))
    }

    fn column_event(
        &mut self,
        array: Value,
        array_ty: &Type,
        op: Value,
        index: Option<Value>,
        row_ty: &Type,
        span: Span,
    ) -> Result<Operand, OptimizeError> {
        self.map_columns(
            array,
            array_ty,
            row_ty,
            |this, base, i, ty| {
                let t = this.ty(ty)?;
                this.project(t, base, i)
            },
            &mut |this, column, _, ty| {
                let args = this.vector(std::iter::once(column).chain(index).collect());
                this.guarded_event(op, args, ty, span)
            },
        )
    }

    fn variable(&mut self, sym: SymbolId, ty: Value) -> Result<Operand, OptimizeError> {
        let (head, ty) = match self.locals.get(&sym).copied() {
            Some(Binding::Local(v) | Binding::ParameterProjection(v)) => {
                self.capture(v.latest);
                return Ok(v);
            }
            // Uses can have a more precise runtime dimension than the ABI binder.
            Some(Binding::Parameter(declared)) => ("Param", declared),
            None => ("Var", ty),
        };
        let sym = self.symbol(sym)?;
        if let Some(caller) = self.definition_symbol.filter(|_| head == "Var") {
            self.sink.add("DefinitionReference", (caller, sym))?;
        }
        Ok(Operand {
            value: self.sink.add(head, (sym, ty))?,
            latest: None,
        })
    }

    fn statement(
        &mut self,
        stmt: &tlc::Statement<ExplicitClosurePayload, ExplicitCapturesPayload>,
    ) -> Result<Vec<Operand>, OptimizeError> {
        let op = &stmt.operation;
        if stmt.outputs.len() == 1 {
            return Ok(vec![self.term(op)?]);
        }
        let TermKind::If {
            cond,
            then_branch,
            else_branch,
        } = &op.kind
        else {
            let rhs = self.term(op)?;
            let mut fields = Vec::new();
            for (i, (_, field)) in stmt.outputs.iter().enumerate() {
                let ty = self.ty(field)?;
                fields.push(Operand {
                    value: self.project(ty, rhs.value, i)?,
                    ..rhs
                });
            }
            if !self.columns.contains_key(&rhs.value) {
                let ty = self.ty(&op.ty)?;
                let items = self.operands(&fields);
                let packed = self.sink.add("Tuple", (ty, items.value))?;
                self.repacked.insert(packed, rhs.value);
            }
            return Ok(fields);
        };
        let cond = self.term(cond)?;
        let yes = self.region(then_branch)?;
        let no = self.region(else_branch)?;
        let choose = self.sink.add("Choose", (yes.value, no.value))?;
        let args = self.vector(vec![cond.value]);
        let types = stmt.outputs.iter().map(|(_, t)| self.ty(t)).collect::<Result<Vec<_>, _>>()?;
        let types = self.vector(types);
        let cert = self.path_certificate()?;
        let (n, id) = self.emit_event(choose, args, types, op.span, Some(cert))?;
        let mut fields = Vec::with_capacity(stmt.outputs.len());
        for i in 0..stmt.outputs.len() {
            let value = self.sink.add("Result", (id, i as i64))?;
            fields.push(Operand {
                value,
                latest: Some(n),
            });
        }
        Ok(fields)
    }

    fn term(&mut self, term: &TlcTerm) -> Result<Operand, OptimizeError> {
        if let Some(owner) = self.definition_symbol {
            match &term.kind {
                TermKind::Var(VarRef::Builtin { id, .. }) => {
                    self.sink.add("DefinitionBuiltin", (owner, id.as_index() as i64))?;
                }
                TermKind::App { func, .. } => {
                    if let TermKind::Var(VarRef::Builtin { id, .. }) = func.kind {
                        self.sink.add("DefinitionBuiltin", (owner, id.as_index() as i64))?;
                    }
                }
                TermKind::Soac(_) | TermKind::Copy(_) | TermKind::Extern(_) => {
                    self.sink.add("DefinitionCollection", owner)?;
                }
                _ => {}
            }
        }
        let ty = self.ty(&term.ty)?;
        let mut latest = None;
        let value = match &term.kind {
            TermKind::Var(VarRef::Symbol(id))
            | TermKind::ArrayExpr(ArrayExpr::Var(VarRef::Symbol(id), _)) => {
                let operand = self.variable(*id, ty)?;
                if matches!(
                    self.locals.get(id),
                    Some(Binding::Local(_) | Binding::ParameterProjection(_))
                ) {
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
                        return self.guarded_event(op, args, &term.ty, term.span);
                    }
                    latest = a.latest.max(b.latest);
                    let (a, b) = (a.value, b.value);
                    match op.op {
                        BinaryOperator::Add => self.sink.add("Add", (ty, a, b))?,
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
                (TermKind::Var(VarRef::Builtin { id, .. }), [array])
                    if *id == catalog().known().transpose || *id == catalog().known().flatten =>
                {
                    let layout = if *id == catalog().known().transpose {
                        let axes = [1i64, 0].map(|i| self.sink.base_to_value(i));
                        let permutation = self.vector(axes.into());
                        self.sink.add("Permute", permutation)?
                    } else {
                        self.sink.add("Collapse", 2i64)?
                    };
                    let op = self.sink.add("ChangeLayout", layout)?;
                    let input = self.term(array)?;
                    return self.column_event(input.value, &array.ty, op, None, &term.ty, term.span);
                }
                (TermKind::Var(VarRef::Builtin { id, overload_idx }), args)
                    if by_id(*id).is_speculatable(*overload_idx)
                        || [catalog().known().scratch_alloc, catalog().known().empty_like].contains(id)
                        || (*id == catalog().known().length
                            && matches!(args, [arg] if matches!(arg.kind, TermKind::Var(VarRef::Symbol(_))))) =>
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
                    return self.guarded_event(op, args.value, &term.ty, term.span);
                }
            },
            TermKind::Body(body) => {
                let mut saved = Vec::new();
                for stmt in &body.statements {
                    let fields = self.statement(stmt)?;
                    if fields.len() != stmt.outputs.len() {
                        return Err(OptimizeError::Unsupported("statement result arity"));
                    }
                    for ((name, _), field) in stmt.outputs.iter().zip(fields) {
                        saved.push((*name, self.locals.insert(*name, Binding::Local(field))));
                    }
                }
                let fields = body.results.iter().map(|r| self.term(r)).collect::<Result<Vec<_>, _>>()?;
                for (name, old) in saved.into_iter().rev() {
                    if let Some(old) = old {
                        self.locals.insert(name, old);
                    } else {
                        self.locals.remove(&name);
                    }
                }

                if matches!(body.results.as_slice(), [one] if one.ty == term.ty) {
                    return Ok(fields[0]);
                }
                let items = self.operands(&fields);
                return Ok(Operand {
                    value: self.pack_results(ty, items.value)?,
                    ..items
                });
            }
            TermKind::Copy(value) => {
                let input = self.term(value)?.value;
                let width = self.sink.add("OuterLength", input)?;
                let item = self.sink.add("IndexedElement", 0_i64)?;
                let source = self.sink.add("FromLane", item)?;
                let full = self.sink.add("FullDomain", RawValues(vec![]))?;
                let empty = self.vector(vec![]);
                let inputs = self.vector(vec![input]);
                return self.series_event(term, width, inputs, empty, empty, full, source);
            }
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
                let (a, x) = self.scoped(then_branch)?;
                let (b, y) = self.scoped(else_branch)?;
                if [&a, &b].iter().all(|arm| arm.events.is_empty() && arm.ranges.is_empty())
                    && crate::builtins::select::supported_type(&term.ty)
                {
                    return Ok(Operand {
                        value: self.sink.add("If", (cond.value, x.value, y.value))?,
                        latest: cond.latest.max(x.latest).max(y.latest),
                    });
                }
                let yes = self.finish_region(a, x)?;
                let no = self.finish_region(b, y)?;
                let op = self.sink.add("Choose", (yes.value, no.value))?;
                let args = self.vector(vec![cond.value]);
                return self.guarded_event(op, args, &term.ty, term.span);
            }
            TermKind::Tuple(fields) | TermKind::VecLit(fields) => {
                let fields = self.terms(fields)?;
                latest = fields.latest;
                let head = if matches!(term.kind, TermKind::Tuple(_)) { "Tuple" } else { "VecLit" };
                if head == "Tuple" {
                    self.pack_results(ty, fields.value)?
                } else {
                    self.sink.add(head, (ty, fields.value))?
                }
            }
            TermKind::TupleProj { tuple, idx } => {
                let tuple = self.term(tuple)?;
                latest = tuple.latest;
                self.project(ty, tuple.value, *idx as usize)?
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
                return self.guarded_event(op, args, &term.ty, term.span);
            }
            TermKind::Index { array, index } => {
                let array_ty = &array.ty;
                let array = self.term(array)?;
                let index = self.term(index)?;
                let op = self.sink.add("IndexAt", RawValues(vec![]))?;
                return self.column_event(
                    array.value,
                    array_ty,
                    op,
                    Some(index.value),
                    &term.ty,
                    term.span,
                );
            }
            TermKind::Extern(name) => {
                let signature = self.ty(&linked_value_type(&term.ty))?;
                self.sink.add("Extern", (signature, name.as_str()))?
            }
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
                    self.locals.insert(*sym, Binding::ParameterProjection(value));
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
                return self.event(op, args.value, &term.ty, term.span);
            }
            TermKind::Soac(SoacOp::Map { width, lam, inputs }) => {
                let mut indexed = Vec::new();
                let mut lane_args = Vec::new();
                for (i, input) in inputs.iter().enumerate() {
                    indexed.push(self.array_operand(input)?.value);
                    lane_args.push(self.sink.add("IndexedElement", i as i64)?);
                }
                let Some(&first) = indexed.first() else {
                    return Err(OptimizeError::Unsupported("traversal without an input width"));
                };
                let callback = self.callback(&lam.lam.body)?;
                let width = self.traversal_width(*width, &inputs[0], first)?;
                let full = self.sink.add("FullDomain", RawValues(vec![]))?;
                let step = self.lane_call(full, callback, lam, lane_args)?;
                let result = self.sink.add("StepValue", 0_i64)?;
                let value = self.sink.add("FromLane", result)?;
                let indexed = self.vector(indexed);
                let steps = self.vector(vec![step]);
                let states = self.vector(vec![]);
                return self.series_event(term, width, indexed, steps, states, full, value);
            }
            TermKind::Soac(
                SoacOp::Reduce { width, op, ne, input } | SoacOp::Scan { width, op, ne, input },
            ) => {
                let seed = self.traversal_operand(ne)?;
                let array = self.array_operand(input)?.value;
                let width = self.traversal_width(*width, input, array)?;
                let callback = self.callback(&op.lam.body)?;
                let captures = self.captures(op)?;
                let captures = self.vector(captures);
                let full = self.sink.add("FullDomain", RawValues(vec![]))?;

                let item = self.sink.add("IndexedElement", 0_i64)?;
                let state = self.sink.add("CarryStep", (full, seed, callback, captures, item))?;
                let inputs = self.vector(vec![array]);
                let steps = self.vector(vec![]);
                let states = self.vector(vec![state]);
                if matches!(term.kind, TermKind::Soac(SoacOp::Scan { .. })) {
                    let value = self.sink.add("InclusiveState", 0_i64)?;
                    return self.series_event(term, width, inputs, steps, states, full, value);
                }
                let output = self.sink.add("FinalValue", 0_i64)?;
                let outputs = self.vector(vec![output]);
                let traversal = self.sink.add("Screma", (width, inputs, steps, states, outputs))?;
                let args = self.vector(vec![]);
                return self.event(traversal, args, &term.ty, term.span);
            }
            TermKind::Soac(SoacOp::Filter { width, pred, input }) => {
                let arg = self.array_operand(input)?.value;
                let item = self.sink.add("IndexedElement", 0_i64)?;
                let actuals = vec![item];
                let callback = self.callback(&pred.lam.body)?;

                let width = self.traversal_width(*width, input, arg)?;
                let full = self.sink.add("FullDomain", RawValues(vec![]))?;
                let step = self.lane_call(full, callback, pred, actuals)?;
                let predicate = self.sink.add("StepValue", 0_i64)?;
                let gate = self.sink.add("WhereTrue", (full, predicate))?;
                let value = self.sink.add("FromLane", item)?;
                let inputs = self.vector(vec![arg]);
                let steps = self.vector(vec![step]);
                let states = self.vector(vec![]);
                return self.series_event(term, width, inputs, steps, states, gate, value);
            }
            TermKind::Soac(SoacOp::ReduceByIndex {
                dest,
                op,
                ne,
                indices,
                values,
                width,
            }) => {
                let dest = self.term(dest)?.value;
                let seed = self.traversal_operand(ne)?;
                let keys = self.array_operand(indices)?.value;
                let items = self.array_operand(values)?.value;
                let callback = self.callback(&op.lam.body)?;
                let captures = self.captures(op)?;
                let captures = self.vector(captures);
                let key = self.sink.add("IndexedElement", 0_i64)?;
                let item = self.sink.add("IndexedElement", 1_i64)?;

                let action = self.sink.add("AccumulateAt", (key, item, seed, callback, captures))?;

                let indexed = self.vector(vec![keys, items]);
                let width = self.traversal_width(*width, indices, keys)?;
                let domain = self.sink.add("LinearWidth", width)?;

                let steps = self.vector(vec![]);
                let operation = self.sink.add("ApplyWrites", (domain, indexed, steps, dest, action))?;
                let args = self.vector(vec![]);
                return self.event(operation, args, &term.ty, term.span);
            }
            TermKind::Soac(
                soac @ (SoacOp::Scatter {
                    dest, lam, inputs, ..
                }
                | SoacOp::FlatMap {
                    dest, lam, inputs, ..
                }
                | SoacOp::ScatterRanges {
                    dest, lam, inputs, ..
                }
                | SoacOp::BucketScatter {
                    dest, lam, inputs, ..
                }),
            ) => {
                let dest = self.term(dest)?.value;
                // The indexed replacement callback precedes the input expressions in TLC.
                let early = if matches!(soac, SoacOp::Scatter { .. }) {
                    Some(self.callback(&lam.lam.body)?)
                } else {
                    None
                };
                let mut indexed = Vec::new();
                let mut actuals = Vec::new();
                for (i, input) in inputs.iter().enumerate() {
                    indexed.push(self.array_operand(input)?.value);
                    actuals.push(self.sink.add("IndexedElement", i as i64)?);
                }
                let callback = match early {
                    Some(f) => f,
                    None => self.callback(&lam.lam.body)?,
                };
                let full = self.sink.add("FullDomain", RawValues(vec![]))?;
                let invoke = self.lane_call(full, callback, lam, actuals)?;
                let steps = self.vector(vec![invoke]);
                let result = self.sink.add("StepValue", 0_i64)?;
                let first = self.sink.add("RowField", (result, 0_i64))?;
                let second = self.sink.add("RowField", (result, 1_i64))?;
                let (domain, action) = if let SoacOp::BucketScatter {
                    input_dimensions,
                    domain_rank,
                    ..
                } = soac
                {
                    if input_dimensions.len() != indexed.len() {
                        return Err(OptimizeError::Unsupported("ranked operand mappings"));
                    }
                    let mut mappings = Vec::with_capacity(indexed.len());
                    for mapping in input_dimensions {
                        let dims = mapping.iter().map(|&d| self.sink.base_to_value(i64::from(d))).collect();
                        mappings.push(self.vector(dims));
                    }
                    let mappings = self.vector(mappings);
                    let domain = self.sink.add("RankedDomain", (i64::from(*domain_rank), mappings))?;
                    let item = self.sink.add("RowField", (result, 2_i64))?;
                    let append = self.sink.add("AppendAtKey", (second, item))?;
                    let gate = self.sink.add("WhereTrue", (full, first))?;
                    (domain, self.sink.add("WhenWriting", (gate, append))?)
                } else {
                    let Some(&source) = indexed.first() else {
                        return Err(OptimizeError::Unsupported("write traversal without width"));
                    };
                    let width = self.traversal_width(soac.width().unwrap(), &inputs[0], source)?;
                    let domain = self.sink.add("LinearWidth", width)?;
                    let action = match soac {
                        SoacOp::FlatMap { .. } => self.sink.add("ReserveWholeRow", (first, second))?,
                        SoacOp::ScatterRanges { emit, .. } => {
                            let callback = self.callback(&emit.lam.body)?;
                            let offset = self.sink.add("RepeatIndex", RawValues(vec![]))?;
                            let invoke = self.lane_call(full, callback, emit, vec![second, offset])?;
                            let child = self.vector(vec![invoke]);
                            let pair = self.sink.add("StepValue", 1_i64)?;
                            let key = self.sink.add("RowField", (pair, 0_i64))?;
                            let item = self.sink.add("RowField", (pair, 1_i64))?;
                            let action = self.sink.add("ReplaceAt", (key, item))?;
                            self.sink.add("RepeatEmissions", (first, child, action))?
                        }
                        _ => self.sink.add("ReplaceAt", (first, second))?,
                    };
                    (domain, action)
                };

                let indexed = self.vector(indexed);
                let op = self.sink.add("ApplyWrites", (domain, indexed, steps, dest, action))?;
                let args = self.vector(vec![]);
                return self.event(op, args, &term.ty, term.span);
            }
            TermKind::ArrayExpr(
                array @ (ArrayExpr::Range { .. } | ArrayExpr::Literal(_) | ArrayExpr::Zip(_)),
            ) => return self.array_operand(array),
            TermKind::ArrayExpr(_) => {
                return self.pending(term);
            }
        };
        if matches!(term.kind, TermKind::App { .. }) {
            if let Some(span) = self.source_span(term.span)? {
                self.sink.set("ExpressionSpan", value, span)?;
            }
        }
        Ok(Operand { value, latest })
    }
}

#[cfg(test)]
#[path = "value_import_tests.rs"]
mod tests;
