//! Import TLC as values and region-owned evaluation events.
use super::{Imported, OptimizeError, Program, FUNDAMENTAL_TYPES};
use crate::ast::Span;
use crate::binding_layout::{
    extract_io_decoration, extract_sampler_binding, extract_storage_binding, extract_texture_backing,
    extract_texture_binding, extract_texture_resource, extract_uniform_binding,
};
use crate::builtins::lowering::PrimOp;
use crate::builtins::{by_id, catalog, BuiltinKind, BuiltinLowering, Purity};
use crate::host::{
    BlendMode, DepthTest, DrawCall, DrawCount, IndexFormat, PrimitiveTopology, RasterState, ResultKind,
};
use crate::interface::lowering::{entry_output_arity, AUTO_STORAGE_SET};
use crate::interface::{
    Attribute, DrawBufferOperand, EntryKind, EntryParamBindingKind, GraphicsStageGroup, IoDecoration,
};
use crate::op::BinaryOperator;
use crate::ssa::layout::{std430_type_layout, storage_value_type};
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
use std::marker::PhantomData;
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
        graph.parse_and_run_program(Some("TLC schema".into()), include_str!("schema.egg"))?;
        graph.parse_and_run_program(Some("physical plan".into()), include_str!("physical_plan.egg"))?;
        Ok(graph)
    })?;
    let mut types = wyn_base::Interner::new();
    timing::time("egglog / import TLC", || {
        graph.update(|sink| {
            Ok(Import {
                sink,
                types: &mut types,
                locals: LookupMap::default(),
                next_event: 0,
                definition_symbol: None,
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
    ParameterProjection(Operand),
    Parameter,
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
    next_event: i64,
    definition_symbol: Option<Value>,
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
        let value = self.sink.add("TypeRef", i64::from(self.types.intern(ty)))?;
        if ty.array_variant().is_some_and(types::is_array_variant_view) {
            self.sink.add("StorageArrayType", value)?;
        }
        if ty.array_variant().is_some_and(types::is_array_variant_composite) {
            self.sink.add("LocalArrayValueType", value)?;
        }
        let unwrapped = types::strip_existentials(ty);
        if crate::interface::results::descriptor_rows(unwrapped).is_some() {
            self.sink.add("DescriptorRowsType", value)?;
        }
        if unwrapped.is_array() || types::as_soa_tuple(unwrapped).is_some() {
            self.sink.add("CollectionType", value)?;
            if let Some(extent) = super::collections::fixed_collection_size(unwrapped) {
                let extent =
                    i64::try_from(extent).map_err(|_| OptimizeError::Unsupported("array extent"))?;
                let table =
                    if unwrapped.is_array() { "FixedCollectionExtent" } else { "FixedProductCollection" };
                self.sink.add(table, (value, extent))?;
            } else {
                self.sink.add("RuntimeCollectionType", value)?;
            }
        }
        if unwrapped.elem_type().is_some_and(|element| {
            !matches!(
                element,
                Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), _)
            )
        }) {
            self.sink.add("DirectMapResult", value)?;
        }
        let member = types::as_soa_tuple(unwrapped).and_then(|fields| fields.first()).unwrap_or(unwrapped);
        if member.is_array() {
            let mut axis = 0_i64;
            let mut array = member;
            while let Some(tensor) = array.as_tensor().filter(|_| array.is_array()) {
                for dim in tensor.dims {
                    if let Type::Constructed(TypeName::Size(size), _) = dim {
                        let size =
                            i64::try_from(*size).map_err(|_| OptimizeError::Unsupported("array extent"))?;
                        self.sink.add("FixedCollectionAxis", (value, axis, size))?;
                    }
                    axis += 1;
                }
                array = tensor.elem;
            }
            self.sink.add("CollectionRank", (value, axis))?;
            if axis > 1 && unwrapped.is_array() {
                let leaf = self.ty(array)?;
                self.sink.add("RectangularLeaf", (value, leaf))?;
            }
        }
        if member.elem_type().is_some_and(|row| {
            let row = types::strip_existentials(row);
            (row.is_array() || types::as_soa_tuple(row).is_some())
                && crate::ssa::layout::storage_elem_stride(&crate::ssa::layout::storage_value_type(row))
                    .is_none()
        }) || member.array_dims().is_some_and(|dims| {
            dims.iter().skip(1).any(|dim| !matches!(dim, Type::Constructed(TypeName::Size(_), _)))
        }) {
            self.sink.add("RuntimeRowType", value)?;
        }
        if unwrapped.array_rank() == Some(1) {
            self.sink.add("RankOneArray", value)?;
        }
        if member.array_rank() == Some(1) {
            let stride = super::collections::collection_element(unwrapped).and_then(|element| {
                crate::ssa::layout::storage_elem_stride(&crate::ssa::layout::storage_value_type(&element))
            });
            if let Some(stride) = stride {
                self.sink.add("StridedArrayType", value)?;
                self.sink.add("StridedArrayElementBytes", (value, i64::from(stride)))?;
                if unwrapped.array_rank() == Some(1) {
                    let element = self.ty(unwrapped.elem_type().expect("rank-one array element"))?;
                    self.sink.add("StridedArrayElementType", (value, element))?;
                }
            }
        }
        if matches!(
            unwrapped,
            Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), _)
        ) && crate::ssa::layout::storage_elem_stride(&crate::ssa::layout::storage_value_type(unwrapped))
            .is_some()
        {
            self.sink.add("StridedProductType", value)?;
            if matches!(unwrapped, Type::Constructed(TypeName::Tuple(_), _)) {
                self.sink.add("StorageIndexTuple", value)?;
            }
        }
        if ty.array_rank() == Some(1)
            && matches!(
                ty.elem_type(),
                Some(Type::Constructed(
                    TypeName::Bool | TypeName::Int(32) | TypeName::UInt(32) | TypeName::Float(32),
                    _
                ))
            )
        {
            self.sink.add("ScalarArrayType", value)?;
            if let Some(element) = ty.elem_type() {
                let element = self.ty(element)?;
                self.sink.add("ScalarArrayElement", (value, element))?;
            }
            if let Some(Type::Constructed(TypeName::Size(size), _)) = ty.array_size() {
                let size = i64::try_from(*size).map_err(|_| OptimizeError::Unsupported("array length"))?;
                self.sink.add("FixedScalarArrayLength", (value, size))?;
                if ty.elem_type() == Some(&types::i32()) {
                    self.sink.add("FixedI32ArrayLength", (value, size))?;
                }
                if size > 256 {
                    self.sink.add("StagedScanArray", value)?;
                }
            } else {
                self.sink.add("StagedScanArray", value)?;
            }
        }
        Ok(value)
    }

    fn program(&mut self, source: &OwnershipApplied) -> Result<(), OptimizeError> {
        let mut bindings = source.global_context.auto_storage_binding_ids.clone();
        let mut entries = 0;
        let mut last_symbol = None;

        for builtin in catalog().defs() {
            if builtin.raw.purity == crate::builtins::Purity::Pure {
                for (overload, info) in builtin.overloads().iter().enumerate() {
                    if info.lowering.is_reusable() && !info.lowering.is_speculatable() {
                        self.sink
                            .add("ReusableBuiltin", (builtin.id.as_index() as i64, overload as i64))?;
                    }
                }
            }
        }
        self.sink.add("ViewSliceBuiltin", catalog().known().slice.as_index() as i64)?;
        let known = catalog().known();
        self.sink.add("LengthBuiltin", known.length.as_index() as i64)?;
        self.sink.add("RecordUpdateBuiltin", known.record_with.as_index() as i64)?;
        self.sink.add("TextureLoadBuiltin", known.texture_load.as_index() as i64)?;
        self.sink.add("ImmutableArrayUpdateBuiltin", known.array_with.as_index() as i64)?;
        for builtin in [
            known.array_with,
            known.array_with_in_place,
            known.scratch_annotation,
        ] {
            self.sink.add("CopiesExtentBuiltin", builtin.as_index() as i64)?;
        }
        self.sink.add(
            "ScratchAnnotationBuiltin",
            known.scratch_annotation.as_index() as i64,
        )?;
        self.sink.add("ExplicitExtentBuiltin", known.scratch_alloc.as_index() as i64)?;
        self.sink.add("HostScalarIntrinsic", known.select.as_index() as i64)?;
        let host_types = [
            TypeName::Bool,
            TypeName::Int(32),
            TypeName::UInt(32),
            TypeName::Float(32),
        ];
        for from in &host_types {
            for to in &host_types {
                if let Some(id) = catalog().conversion(to, from) {
                    self.sink.add("HostScalarIntrinsic", id.as_index() as i64)?;
                }
            }
        }
        self.sink.add("TransposeBuiltin", known.transpose.as_index() as i64)?;
        self.sink.add("FlattenBuiltin", known.flatten.as_index() as i64)?;
        for id in [known.transpose, known.flatten] {
            self.sink.add("LayoutTransformBuiltin", id.as_index() as i64)?;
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
        if let Some(cast) = catalog().conversion(&TypeName::Int(32), &TypeName::Float(32)) {
            self.sink.add("ShapeCastBuiltin", cast.as_index() as i64)?;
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
                    let owner = source
                        .symbols
                        .get(group.root)
                        .ok_or(OptimizeError::Unsupported("graphics owner"))?;
                    let interface =
                        self.graphics_interface(entry, &def.body, group, owner.as_str(), source, &split)?;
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
                (None, []) if compute && params.is_empty() && result.ty == types::unit() => {
                    if !has_events {
                        self.sink.add("EmptyBody", RawValues(vec![]))?
                    } else {
                        self.sink.add("UnitBody", result_region)?
                    }
                }
                (None, [out])
                    if compute
                        && out.attribute.is_none()
                        && params.is_empty()
                        && out.ty == types::i32()
                        && result.ty == types::i32() =>
                {
                    self.buffer_output(name, BindingRef::new(AUTO_STORAGE_SET, bindings.next_id()), 1)?;
                    self.sink.add("ReturnBody", result_region)?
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
                        let resource = self
                            .sink
                            .add("Resource", (i64::from(binding.set), i64::from(binding.binding)))?;
                        self.sink.set("ComputeOutputBuffer", (name, i as i64), resource)?;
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
                        let physical = types::strip_existentials(ty);
                        if physical.is_array() || types::as_soa_tuple(physical).is_some() {
                            self.sink.add("CollectionOutput", (name, i as i64))?;
                        }
                        let ty = self.ty(ty)?;
                        outputs.push(self.sink.add(
                            "StorageOutput",
                            (ty, i64::from(binding.set), i64::from(binding.binding), aliases),
                        )?);
                    }
                    let outputs = self.vector(outputs);
                    self.sink.add("KernelBody", (owner, inputs, outputs, expr))?
                }
                _ => return Err(OptimizeError::Unsupported("entry invocation")),
            };
            let entry = self.sink.add("EntryDef", (decl.name.as_str(), body))?;
            self.sink.add("ProgramEntry", entry)?;
            self.sink.set("EntryOrder", entry, entries as i64)?;
        }
        self.sink.set(
            "FirstScratchBinding",
            RawValues(vec![]),
            i64::from(bindings.peek_id()),
        )?;
        if entries == 0 {
            return Err(OptimizeError::Output("program has no entries".into()));
        }
        Ok(())
    }

    fn buffer_output(&mut self, name: &str, binding: BindingRef, length: i64) -> Result<(), OptimizeError> {
        let resource = self.sink.add("Resource", (i64::from(binding.set), i64::from(binding.binding)))?;
        self.sink.set("ComputeOutputBuffer", (name, 0_i64), resource)?;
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
        source: &OwnershipApplied,
        split: &LookupMap<SymbolId, Vec<StorageParameterField>>,
    ) -> Result<Value, OptimizeError> {
        let invocation = &group.invocation;
        if invocation.raster_state != RasterState::default() {
            return Err(OptimizeError::Unsupported("draw raster state"));
        }
        let depth = match invocation.fragment_state.depth_test {
            DepthTest::Disabled => "DepthDisabled",
            DepthTest::Never => "DepthNever",
            DepthTest::Less => "DepthLess",
            DepthTest::LessEqual => "DepthLessEqual",
            DepthTest::Equal => "DepthEqual",
            DepthTest::GreaterEqual => "DepthGreaterEqual",
            DepthTest::Greater => "DepthGreater",
            DepthTest::Always => "DepthAlways",
        };
        let depth = self.sink.add(depth, RawValues(vec![]))?;
        let blend = match invocation.fragment_state.blend {
            BlendMode::Replace => "BlendReplace",
            BlendMode::SourceOver => "BlendSourceOver",
            BlendMode::Add => "BlendAdd",
        };
        let blend = self.sink.add(blend, RawValues(vec![]))?;
        let topology = match invocation.topology {
            PrimitiveTopology::TriangleList => "Triangles",
            PrimitiveTopology::TriangleStrip => "TriangleStrip",
            PrimitiveTopology::LineList => "Lines",
            PrimitiveTopology::LineStrip => "LineStrip",
            PrimitiveTopology::PointList => "Points",
        };
        let topology = self.sink.add(topology, RawValues(vec![]))?;
        let fragment = self.sink.add(
            "DrawFragment",
            (
                depth,
                invocation.fragment_state.depth_write,
                blend,
                invocation.fragment_state.color_write,
            ),
        )?;
        let draw = match &invocation.draw {
            DrawCall::Direct {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => self.sink.add(
                "DirectDraw",
                (
                    i64::from(*vertex_count),
                    i64::from(*instance_count),
                    i64::from(*first_vertex),
                    i64::from(*first_instance),
                ),
            )?,
            DrawCall::Indirect {
                commands,
                offset,
                draw_count,
            } => {
                let buffer = self.draw_buffer(commands, source)?;
                let count = self.draw_count(*draw_count)?;
                let offset =
                    i64::try_from(*offset).map_err(|_| OptimizeError::Unsupported("indirect offset"))?;
                self.sink.add("IndirectDraw", (buffer, offset, count))?
            }
            DrawCall::Indexed {
                indices,
                index_format,
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                let indices = self.draw_indices(indices, *index_format, source)?;
                let count = self.draw_count(*index_count)?;
                self.sink.add(
                    "IndexedDraw",
                    (
                        indices,
                        count,
                        i64::from(*instance_count),
                        i64::from(*first_index),
                        i64::from(*vertex_offset),
                        i64::from(*first_instance),
                    ),
                )?
            }
            DrawCall::IndexedIndirect {
                indices,
                index_format,
                commands,
                offset,
                draw_count,
            } => {
                let indices = self.draw_indices(indices, *index_format, source)?;
                let commands = self.draw_buffer(commands, source)?;
                let count = self.draw_count(*draw_count)?;
                let offset =
                    i64::try_from(*offset).map_err(|_| OptimizeError::Unsupported("indirect offset"))?;
                self.sink.add("IndexedIndirectDraw", (indices, commands, offset, count))?
            }
        };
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
        let invocation = self.sink.add("Invocation", (draw, topology, fragment))?;
        Ok(self.sink.add(
            "StageDef",
            (owner, i64::from(group.operation), invocation, inputs, outputs),
        )?)
    }

    fn draw_buffer(
        &mut self,
        operand: &DrawBufferOperand,
        source: &OwnershipApplied,
    ) -> Result<Value, OptimizeError> {
        Ok(match operand {
            DrawBufferOperand::Input(input) => {
                if input.elements.is_some() {
                    return Err(OptimizeError::Unsupported(
                        "imported draw input with computed extent",
                    ));
                }
                let set = i64::from(input.set);
                let binding = i64::from(input.binding);
                if let Some(resource) = &input.resource {
                    self.sink.add(
                        "NamedDrawBuffer",
                        (input.name.as_str(), resource.as_str(), set, binding),
                    )?
                } else {
                    self.sink.add("InputDrawBuffer", (input.name.as_str(), set, binding))?
                }
            }
            DrawBufferOperand::Result { entry, slot } => {
                let Some(producer) = source.defs.iter().find_map(|def| {
                    if let DefMeta::EntryPoint(entrypoint) = &def.meta {
                        (def.name == *entry).then_some(&entrypoint.declaration.name)
                    } else {
                        None
                    }
                }) else {
                    return Err(OptimizeError::Unsupported("draw producer"));
                };
                self.sink.add("ResultDrawBuffer", (producer.as_str(), *slot as i64))?
            }
        })
    }

    fn draw_indices(
        &mut self,
        operand: &DrawBufferOperand,
        format: IndexFormat,
        source: &OwnershipApplied,
    ) -> Result<Value, OptimizeError> {
        let buffer = self.draw_buffer(operand, source)?;
        let width: i64 = match format {
            IndexFormat::Uint16 => 16,
            IndexFormat::Uint32 => 32,
        };
        Ok(self.sink.add("DrawIndices", (buffer, width))?)
    }

    fn draw_count(&mut self, count: DrawCount) -> Result<Value, OptimizeError> {
        Ok(match count {
            DrawCount::Fixed(count) => self.sink.add("DrawLengthFixed", i64::from(count))?,
            DrawCount::BufferLength => self.sink.add("DrawLengthBuffer", RawValues(vec![]))?,
        })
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
                    self.sink.add("StorageShaderParameter", sym)?;
                    let storage = self.sink.add(
                        "StorageInput",
                        (i64::from(field.binding.set), i64::from(field.binding.binding)),
                    )?;
                    inputs.push(self.sink.add("ShaderParam", (name.as_str(), ty, storage))?);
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
                        self.sink.add("StorageShaderParameter", sym)?;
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
            let ty = self.ty(ty)?;
            inputs.push(self.sink.add("ShaderParam", (param.name.as_str(), ty, input))?);
        }
        Ok(self.vector(inputs))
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
            data: child.events.clone(),
            do_rebuild: true,
        });
        let orders = self.sink.container_to_value(SetContainer {
            data: child.orders,
            do_rebuild: true,
        });
        let region = self.sink.add("RegionDef", (events, orders, result.value))?;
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
                value: self.sink.add("Tuple", (ty, items.value))?,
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
            TermKind::Soac(s) => match s {
                SoacOp::Map { .. } => "Map",
                SoacOp::Reduce { .. } => "Reduce",
                SoacOp::Scan { .. } => "Scan",
                SoacOp::Filter { .. } => "Filter",
                SoacOp::FlatMap { .. } => "FlatMap",
                SoacOp::ScatterRanges { .. } => "ScatterRanges",
                SoacOp::Scatter { .. } => "Scatter",
                SoacOp::BucketScatter { .. } => "BucketScatter",
                SoacOp::ReduceByIndex { .. } => "ReduceByIndex",
            },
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

    fn variable(&mut self, sym: SymbolId, ty: Value) -> Result<Operand, OptimizeError> {
        let head = match self.locals.get(&sym).copied() {
            Some(Binding::Local(v) | Binding::ParameterProjection(v)) => {
                self.capture(v.latest);
                return Ok(v);
            }
            Some(Binding::Parameter) => "Param",
            None => "Var",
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
                TermKind::Soac(_) | TermKind::Extern(_) => {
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
                        return self.event(op, args, &term.ty, term.span);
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
                (TermKind::Var(VarRef::Builtin { id, overload_idx }), [arg])
                    if *id == catalog().known().length
                        && matches!(&arg.kind, TermKind::Var(VarRef::Symbol(symbol))
                        if matches!(
                            self.locals.get(symbol),
                            Some(Binding::Parameter | Binding::ParameterProjection(_))
                        )) =>
                {
                    // A parameter field has its own descriptor in the bound product.
                    let args = self.terms(args)?;
                    latest = args.latest;
                    self.sink.add(
                        "Intrinsic",
                        (ty, id.as_index() as i64, *overload_idx as i64, args.value),
                    )?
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
                    return self.event(op, args.value, &term.ty, term.span);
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
                    return self.event(op, args, &term.ty, term.span);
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
                return self.event(op, args, &term.ty, term.span);
            }
            TermKind::Index { array, index } => {
                let array = self.term(array)?;
                let index = self.term(index)?;
                let op = self.sink.add("IndexAt", RawValues(vec![]))?;
                let args = self.vector(vec![array.value, index.value]);
                return self.event(op, args, &term.ty, term.span);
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
            TermKind::Soac(SoacOp::Map { lam, inputs }) => {
                let mut operands = Vec::new();
                for input in inputs {
                    operands.push(self.array_operand(input)?.value);
                }
                let callback = self.term(&lam.lam.body)?;
                for (_, _, capture) in &lam.data.captures {
                    operands.push(self.term(capture)?.value);
                }
                let callbacks = self.vector(vec![callback.value]);
                let op = if inputs.len() != 1 {
                    self.sink.add("MultiInputMap", (callback.value, inputs.len() as i64))?
                } else if operands.len() == 1 {
                    self.sink.add("Map", callbacks)?
                } else {
                    self.sink.add("CapturedMap", callback.value)?
                };
                let args = self.vector(operands);
                return self.event(op, args, &term.ty, term.span);
            }
            TermKind::Soac(SoacOp::ReduceByIndex {
                dest,
                op,
                ne,
                indices,
                values,
            }) => {
                let dest = self.term(dest)?;
                let neutral = self.term(ne)?;
                let indices = self.array_operand(indices)?;
                let values = self.array_operand(values)?;
                let callback = self.term(&op.lam.body)?;
                let mut operands = vec![dest.value, neutral.value, indices.value, values.value];
                for (_, _, capture) in &op.data.captures {
                    operands.push(self.term(capture)?.value);
                }
                let operation = self.sink.add("ReduceByIndex", callback.value)?;
                let args = self.vector(operands);
                return self.event(operation, args, &term.ty, term.span);
            }
            TermKind::Soac(SoacOp::BucketScatter {
                dest,
                lam,
                inputs,
                input_dimensions,
                domain_rank,
            }) => {
                let mut operands = vec![self.term(dest)?.value];
                for input in inputs {
                    operands.push(self.array_operand(input)?.value);
                }
                let callback = self.term(&lam.lam.body)?;
                for (_, _, capture) in &lam.data.captures {
                    operands.push(self.term(capture)?.value);
                }
                let mut axes = Vec::with_capacity(input_dimensions.len());
                for mapping in input_dimensions {
                    let mapping =
                        mapping.iter().map(|&axis| self.sink.base_to_value(i64::from(axis))).collect();
                    axes.push(self.vector(mapping));
                }
                let axes = self.vector(axes);
                let op = self.sink.add("BucketScatter", (callback.value, axes, i64::from(*domain_rank)))?;
                let args = self.vector(operands);
                return self.event(op, args, &term.ty, term.span);
            }
            TermKind::Soac(
                SoacOp::FlatMap { dest, lam, inputs }
                | SoacOp::ScatterRanges {
                    dest, lam, inputs, ..
                },
            ) => {
                let [input] = inputs.as_slice() else {
                    return Err(OptimizeError::Output(
                        "segmented traversal needs one input".into(),
                    ));
                };
                let mut operands = vec![self.term(dest)?.value, self.array_operand(input)?.value];
                let callback = self.term(&lam.lam.body)?.value;
                for (_, _, capture) in &lam.data.captures {
                    operands.push(self.term(capture)?.value);
                }
                let operation = if let TermKind::Soac(SoacOp::ScatterRanges { emit, .. }) = &term.kind {
                    let writer = self.term(&emit.lam.body)?.value;
                    for (_, _, capture) in &emit.data.captures {
                        operands.push(self.term(capture)?.value);
                    }
                    self.sink.add(
                        "ScatterRanges",
                        (callback, writer, lam.data.captures.len() as i64),
                    )?
                } else {
                    self.sink.add("SegmentedFlatMap", callback)?
                };
                let args = self.vector(operands);
                return self.event(operation, args, &term.ty, term.span);
            }
            TermKind::Soac(SoacOp::Scatter { dest, lam, inputs }) => {
                let dest = self.term(dest)?;
                let callback = self.term(&lam.lam.body)?;
                let mut operands = vec![dest.value];
                for input in inputs {
                    operands.push(self.array_operand(input)?.value);
                }
                for (_, _, capture) in &lam.data.captures {
                    operands.push(self.term(capture)?.value);
                }
                let op = self.sink.add("Scatter", (callback.value, inputs.len() as i64))?;
                let args = self.vector(operands);
                return self.event(op, args, &term.ty, term.span);
            }
            TermKind::Soac(SoacOp::Reduce { op, ne, input } | SoacOp::Scan { op, ne, input }) => {
                let head = if matches!(&term.kind, TermKind::Soac(SoacOp::Reduce { .. })) {
                    "Reduce"
                } else {
                    "Scan"
                };
                let initial = self.term(ne)?;
                let input = self.array_operand(input)?;
                let callback = self.term(&op.lam.body)?;
                let mut operands = vec![initial.value, input.value];
                for (_, _, capture) in &op.data.captures {
                    operands.push(self.term(capture)?.value);
                }
                let operation = self.sink.add(head, callback.value)?;
                let args = self.vector(operands);
                return self.event(operation, args, &term.ty, term.span);
            }
            TermKind::Soac(SoacOp::Filter { pred, input }) => {
                let input = self.array_operand(input)?;
                let callback = self.term(&pred.lam.body)?;
                let mut operands = vec![input.value];
                for (_, _, capture) in &pred.data.captures {
                    operands.push(self.term(capture)?.value);
                }
                let op = self.sink.add("Filter", callback.value)?;
                let args = self.vector(operands);
                return self.event(op, args, &term.ty, term.span);
            }
            TermKind::ArrayExpr(ArrayExpr::Range { start, len, step }) => {
                let mut args = vec![self.term(start)?, self.term(len)?];
                if let Some(step) = step {
                    args.push(self.term(step)?);
                }
                let args = self.operands(&args);
                latest = args.latest;
                self.sink.add("RangeValue", (ty, args.value))?
            }
            TermKind::ArrayExpr(ArrayExpr::Literal(items)) => {
                let args = self.terms(items)?;
                latest = args.latest;
                self.sink.add("ArrayLit", (ty, args.value))?
            }
            TermKind::ArrayExpr(array @ ArrayExpr::Zip(_)) => return self.array_operand(array),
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
