//! Resolve the capacities of shader arrays to host expressions and allocate their storage.
use crate::builtins::catalog;
use crate::egglog::collections::{collection_element, fixed_collection_size};
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::host::{BufferLen, Expr, ScalarExpr, ScalarSource, ScalarType};
use crate::interface::lowering::AUTO_STORAGE_SET;
use crate::interface::publish::{EntryInput, StorageBindingDecl, StorageHost};
use crate::interface::{StorageLayout, StorageRole};
use crate::op::{BinaryOperator, OpTag, PureViewSource};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::layout::{block_layout, storage_elem_stride, storage_value_type, type_byte_size};
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{BindingRef, LookupMap, SymbolId};
use egglog_engine::TermId;

#[derive(Clone, Copy)]
pub(in crate::egglog) enum LoopUpload {
    Count(ValueRef),
    Result(ValueRef),
}

pub(super) struct InputLengths {
    pub(super) binding: BindingRef,
    pub(super) inputs: Vec<(SymbolId, ScalarExpr)>,
}

impl InputLengths {
    fn read(&self, builder: &mut FuncBuilder, word: usize) -> Result<ValueRef, OptimizeError> {
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let count = u32::try_from(self.inputs.len()).map_err(|_| invalid("input length count"))?;
        let metadata = view(
            builder,
            self.binding,
            &uint,
            ValueRef::Const(ConstantValue::U32(count)),
        )?;
        let index = ValueRef::Const(ConstantValue::U32(word as u32));
        super::ArrayPlace::Value(metadata).read(builder, index, &uint)
    }
}

pub(in crate::egglog) struct Arrays {
    pub(super) input_lengths: Option<InputLengths>,
    pub dispatch_bindings: LookupMap<TermId, BindingRef>,
    pub inputs: Vec<EntryInput>,
    pub parameters: LookupMap<SymbolId, usize>,
    pub outputs: LookupMap<TermId, BindingRef>,
    pub output_types: LookupMap<TermId, Type>,
    pub grid: Option<(u32, u32, u32)>,
    pub scratch: Vec<StorageBindingDecl>,
    pub next: u32,
    pub prefix_results: LookupMap<TermId, Option<ValueRef>>,
    pub transfers: LookupMap<TermId, super::producer::Transfer>,
    pub dispatch_output: Option<(TermId, ValueRef)>,
    pub prefix_scalar_reads: LookupMap<TermId, (ScalarExpr, ScalarType)>,
    pub result_exports: Option<(TermId, Vec<TermId>)>,
    pub result_extents: ExtentBindings,
    pub fold_input: Option<ValueRef>,
    pub partial_reduction_inputs: LookupMap<TermId, ValueRef>,
    pub reduction_map: Option<super::reduction::ReductionMap>,
    pub skipped_reduction_map: Option<TermId>,
    pub loop_uploads: LookupMap<TermId, LoopUpload>,
    pub map_uploads: LookupMap<TermId, LookupMap<TermId, ValueRef>>,
    pub scan_phase: Option<super::scan::Phase>,
    pub scan_map: Option<super::scan::Map>,
    pub flat_layouts: LookupMap<ValueRef, FlatLayout>,
}

#[derive(Default, Clone)]
pub(in crate::egglog) struct ExtentBindings {
    pub shader_lengths: LookupMap<SymbolId, ValueRef>,
    pub shader_fields: LookupMap<(SymbolId, u32), ValueRef>,
    pub reads: LookupMap<TermId, (ScalarExpr, ScalarType)>,
    pub scalar: LookupMap<SymbolId, (ScalarExpr, ScalarType)>,
    pub lengths: LookupMap<SymbolId, ScalarExpr>,
    pub capacities: LookupMap<SymbolId, ScalarExpr>,
    pub field_lengths: LookupMap<(SymbolId, u32), ScalarExpr>,
    pub field_capacities: LookupMap<(SymbolId, u32), ScalarExpr>,
}

impl ExtentBindings {
    pub(in crate::egglog) fn bind_shader_field(
        &mut self,
        src: &Decode<'_>,
        expr: TermId,
        value: ValueRef,
    ) -> Result<(), OptimizeError> {
        if let ("TupleProj", [_, base, field]) = src.app(expr)? {
            if let ("Param", [symbol, _]) = src.app(*base)? {
                self.shader_fields.insert((src.symbol(*symbol)?, src.u32(*field)?), value);
            }
        }
        Ok(())
    }

    pub(in crate::egglog) fn bind_fixed_collection(&mut self, symbol: SymbolId, length: u32) {
        let length = ScalarExpr::U32(length);
        self.lengths.insert(symbol, length.clone());
        self.capacities.insert(symbol, length);
    }
}

#[derive(Clone)]
pub(in crate::egglog) struct FlatLayout<Axes = Vec<ValueRef>> {
    pub binding: BindingRef,
    pub logical_element: Type,
    pub extents: Axes,
    pub host_extents: Vec<ScalarExpr>,
    pub count: ScalarExpr,
}

impl FlatLayout {
    pub(in crate::egglog) fn tail(&self) -> Self {
        let host_extents = self.host_extents[1..].to_vec();
        Self {
            binding: self.binding,
            logical_element: self.logical_element.clone(),
            extents: self.extents[1..].to_vec(),
            count: super::super::values::extent_product(&host_extents),
            host_extents,
        }
    }
}

impl<Axes> FlatLayout<Axes> {
    pub(super) fn with_extents<Other>(&self, extents: Other) -> FlatLayout<Other> {
        FlatLayout {
            binding: self.binding,
            logical_element: self.logical_element.clone(),
            extents,
            host_extents: self.host_extents.clone(),
            count: self.count.clone(),
        }
    }
}

pub(super) fn bytes(count: ScalarExpr, element: &Type) -> Result<BufferLen, OptimizeError> {
    let physical = storage_value_type(element);
    let stride = storage_elem_stride(&physical)
        .ok_or_else(|| OptimizeError::Output(format!("no fixed storage stride for {physical}")))?;
    let fixed = match &count {
        ScalarExpr::U32(count) => Some(u64::from(*count)),
        ScalarExpr::I32(count) => {
            Some(u64::try_from(*count).map_err(|_| invalid("nonnegative buffer length"))?)
        }
        _ => None,
    };
    if let Some(count) = fixed {
        return Ok(BufferLen::Fixed {
            bytes: count * u64::from(stride),
        });
    }
    Ok(BufferLen::Computed {
        bytes: Expr::Multiply(
            Box::new(Expr::Scalar(count)),
            Box::new(Expr::Integer(i64::from(stride))),
        ),
    })
}

pub(super) fn bound_view_type(binding: BindingRef, element: &Type) -> Type {
    types::view_array_with_size(
        &storage_value_type(element),
        Type::Constructed(TypeName::SizePlaceholder, vec![]),
        types::buffer_tag(binding),
    )
}

pub(in crate::egglog) fn view(
    builder: &mut FuncBuilder,
    binding: BindingRef,
    element: &Type,
    length: ValueRef,
) -> Result<ValueRef, OptimizeError> {
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::StorageView(PureViewSource::Storage(binding)),
                operands: vec![ValueRef::Const(ConstantValue::U32(0)), length],
            },
            bound_view_type(binding, element),
        )?
        .into())
}

impl Arrays {
    pub(super) fn shader_input_length(
        &self,
        builder: &mut FuncBuilder,
        symbol: SymbolId,
    ) -> Result<Option<ValueRef>, OptimizeError> {
        let Some(table) = &self.input_lengths else {
            return Ok(None);
        };
        let Some(word) = table.inputs.iter().position(|(s, _)| *s == symbol) else {
            return Ok(None);
        };
        table.read(builder, word).map(Some)
    }

    pub(super) fn bind_logical_lengths(
        &self,
        builder: &mut FuncBuilder,
        locals: &mut LookupMap<SymbolId, ValueRef>,
    ) -> Result<(), OptimizeError> {
        if let Some(table) = &self.input_lengths {
            for (word, (symbol, _)) in table.inputs.iter().enumerate() {
                if let Some(slot) = locals.get_mut(symbol) {
                    let input = &self.inputs[self.parameters[symbol]];
                    let binding = input.storage_binding().ok_or_else(|| invalid("input length binding"))?;
                    let element = input.ty.elem_type().ok_or_else(|| invalid("input length element"))?;
                    let len = table.read(builder, word)?;
                    *slot = view(builder, binding, element, len)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn dispatch_binding(&self, destination: TermId) -> Result<BindingRef, OptimizeError> {
        self.dispatch_bindings
            .get(&destination)
            .copied()
            .ok_or_else(|| invalid("allocated dispatch destination"))
    }

    /// SSA handles are local to a shader. Only bindings and transfer descriptors cross dispatches.
    pub(super) fn in_shader<T>(&mut self, emit: impl FnOnce(&mut Self) -> T) -> T {
        let outer = std::mem::take(&mut self.prefix_results);
        let layouts = std::mem::take(&mut self.flat_layouts);
        let result = emit(self);
        self.flat_layouts = layouts;
        self.prefix_results = outer;
        result
    }

    pub(in crate::egglog) fn scratch_view(
        &mut self,
        builder: &mut FuncBuilder,
        elem: &Type,
        len: ValueRef,
        count: ScalarExpr,
    ) -> Result<ValueRef, OptimizeError> {
        let binding = self.scratch_binding(elem, count)?;
        view(builder, binding, elem, len)
    }

    pub(in crate::egglog) fn producer_view(
        &mut self,
        builder: &mut FuncBuilder,
        producer: TermId,
        elem: &Type,
        len: ValueRef,
        count: ScalarExpr,
    ) -> Result<ValueRef, OptimizeError> {
        match self.outputs.get(&producer).copied() {
            Some(binding) => {
                // The external row layout comes from the entry's declared destination.
                let abi_row = self
                    .output_types
                    .get(&producer)
                    .and_then(|ty| collection_element(types::strip_existentials(ty)));
                if let Some(row) =
                    abi_row.filter(|row| row.is_array() && types::as_soa_tuple(elem).is_some())
                {
                    let row = crate::interface::results::output_type(&row, elem)
                        .ok_or_else(|| invalid("published row layout"))?;
                    return view(builder, binding, &row, len);
                }
                view(builder, binding, elem, len)
            }
            None => self.scratch_view(builder, elem, len, count),
        }
    }

    pub(in crate::egglog) fn planned_extent(
        &self,
        src: &Decode<'_>,
        extent: TermId,
    ) -> Result<Option<ScalarExpr>, OptimizeError> {
        self.extent_in_scope(src, extent, &ExtentBindings::default())
    }

    pub(super) fn host_axes(
        &self,
        src: &Decode<'_>,
        extent: TermId,
        scope: &ExtentBindings,
    ) -> Result<Vec<ScalarExpr>, OptimizeError> {
        let axes = match src.app(extent)? {
            ("ShapeExtent", [axes]) => src.vector(*axes)?,
            _ => std::slice::from_ref(&extent),
        };
        axes.iter()
            .map(|&axis| {
                self.extent_in_scope(src, axis, scope)?.ok_or_else(|| {
                    OptimizeError::Output(format!("unbound dispatch dimension {}", src.dag.to_string(axis)))
                })
            })
            .collect()
    }

    pub(in crate::egglog) fn extent_in_scope(
        &self,
        src: &Decode<'_>,
        extent: TermId,
        scope: &ExtentBindings,
    ) -> Result<Option<ScalarExpr>, OptimizeError> {
        match src.app(extent)? {
            ("FixedExtent", [n]) => Ok(Some(ScalarExpr::U32(src.u32(*n)?))),
            ("OuterExtent", [extent]) => match src.app(*extent)? {
                ("ShapeExtent", [axes]) => self.extent_in_scope(
                    src,
                    *src.vector(*axes)?.first().ok_or_else(|| invalid("array rank"))?,
                    scope,
                ),
                _ => self.extent_in_scope(src, *extent, scope),
            },
            ("ShapeExtent", [_]) => Ok(Some(super::super::values::extent_product(
                &self.host_axes(src, extent, scope)?,
            ))),
            ("WithLength", [symbol, axis, body]) => {
                let Some(length) = self.extent_in_scope(src, *axis, scope)? else {
                    return Ok(None);
                };
                let mut rebound = scope.clone();
                rebound.lengths.insert(src.symbol(*symbol)?, length);
                self.extent_in_scope(src, *body, &rebound)
            }
            (head @ ("SlotExtent" | "AxisSlot"), operands) => {
                let binding = self.dispatch_binding(operands[0])?;
                let offset = if head == "AxisSlot" {
                    src.u32(operands[1])?
                        .checked_mul(4)
                        .ok_or_else(|| invalid("shape descriptor offset"))?
                } else {
                    0
                };
                Ok(Some(ScalarExpr::Read {
                    source: ScalarSource::Binding {
                        set: binding.set,
                        binding: binding.binding,
                    },
                    offset,
                    ty: ScalarType::U32,
                }))
            }
            (head @ ("InputExtent" | "InputCapacity"), [symbol]) => {
                let symbol = src.symbol(*symbol)?;
                let binding = if head == "InputExtent" { &scope.lengths } else { &scope.capacities };
                match binding.get(&symbol) {
                    Some(length) => Ok(Some(length.clone())),
                    None => self.input_length(symbol),
                }
            }
            (head @ ("FieldExtent" | "FieldCapacity"), [symbol, field]) => {
                let binding =
                    if head == "FieldExtent" { &scope.field_lengths } else { &scope.field_capacities };
                Ok(binding.get(&(src.symbol(*symbol)?, src.u32(*field)?)).cloned())
            }
            ("RangeExtent", [value]) => {
                let Some(value) = super::scalar::planned_extent_value(src, self, scope, *value)? else {
                    return Ok(None);
                };
                Ok(Some(match value {
                    (ScalarExpr::I32(n), ScalarType::I32) => ScalarExpr::U32(n.max(0) as u32),
                    (value, ScalarType::I32) => ScalarExpr::Apply {
                        op: "to-u32".into(),
                        ty: ScalarType::I32,
                        args: vec![ScalarExpr::Apply {
                            op: "max".into(),
                            ty: ScalarType::I32,
                            args: vec![value, ScalarExpr::I32(0)],
                        }],
                    },
                    (value, ScalarType::U32) => value,
                    _ => return Err(invalid("range extent type")),
                }))
            }
            ("SliceExtent", [start, end]) => {
                let (Some((start, from)), Some((end, to))) = (
                    super::scalar::planned_extent_value(src, self, scope, *start)?,
                    super::scalar::planned_extent_value(src, self, scope, *end)?,
                ) else {
                    return Ok(None);
                };
                if from != to {
                    return Err(invalid("slice extent operand types"));
                }
                let count = ScalarExpr::Apply {
                    op: "sub".into(),
                    ty: to,
                    args: vec![end, start],
                };
                Ok(Some(super::scalar::convert((count, to), ScalarType::U32)?))
            }
            ("RemainingExtent", [length, start]) => {
                let (Some(len), Some(start)) = (
                    self.extent_in_scope(src, *length, scope)?,
                    self.extent_in_scope(src, *start, scope)?,
                ) else {
                    return Ok(None);
                };
                if let (ScalarExpr::U32(len), ScalarExpr::U32(start)) = (&len, &start) {
                    return Ok(Some(ScalarExpr::U32(len.saturating_sub(*start))));
                }
                let clamped = ScalarExpr::Apply {
                    op: "min".into(),
                    ty: ScalarType::U32,
                    args: vec![start, len.clone()],
                };
                Ok(Some(ScalarExpr::Apply {
                    op: "sub".into(),
                    ty: ScalarType::U32,
                    args: vec![len, clamped],
                }))
            }
            ("GroupCountExtent", [domain, width, minimum, maximum]) => {
                let Some(domain) = self.extent_in_scope(src, *domain, scope)? else {
                    return Ok(None);
                };
                Ok(Some(super::reduction::chunk_count(
                    &domain,
                    src.u32(*width)?,
                    src.u32(*minimum)?,
                    src.u32(*maximum)?,
                )))
            }
            (head @ ("MaximumExtent" | "SumExtent"), [a, b]) => {
                let (Some(a), Some(b)) = (
                    self.extent_in_scope(src, *a, scope)?,
                    self.extent_in_scope(src, *b, scope)?,
                ) else {
                    return Ok(None);
                };
                Ok(Some(ScalarExpr::Apply {
                    op: if head == "SumExtent" { "checked-add" } else { "max" }.into(),
                    ty: ScalarType::U32,
                    args: vec![a, b],
                }))
            }
            ("SelectedExtent", [cond, yes, no]) => {
                let (Some(yes), Some(no)) = (
                    self.extent_in_scope(src, *yes, scope)?,
                    self.extent_in_scope(src, *no, scope)?,
                ) else {
                    return Ok(None);
                };
                // Equal shapes do not depend on the shader's choice of branch.
                if yes == no {
                    return Ok(Some(yes));
                }
                let Some(cond) = super::scalar::planned_extent_value(src, self, scope, *cond)? else {
                    return Ok(None);
                };
                Ok(Some(ScalarExpr::If {
                    condition: Box::new(super::scalar::convert(cond, ScalarType::Bool)?),
                    yes: Box::new(yes),
                    no: Box::new(no),
                }))
            }
            _ => Err(invalid("planned extent")),
        }
    }

    pub(in crate::egglog) fn decode_extent(
        &self,
        src: &Decode<'_>,
        plan: Option<TermId>,
    ) -> Result<Option<ScalarExpr>, OptimizeError> {
        plan.map_or(Ok(None), |extent| self.planned_extent(src, extent))
    }

    /// Resolve the storage visible in this region. Ranges generate their elements in the shader.
    pub(super) fn array_input(
        &self,
        src: &Decode<'_>,
        source: TermId,
        inputs: &[TermId],
    ) -> Result<Option<(BindingRef, Type)>, OptimizeError> {
        for &input in inputs {
            if let ("ArrayDispatchInput", [value, dest, element, _]) = src.app(input)? {
                if *value == source {
                    return Ok(Some((self.dispatch_binding(*dest)?, src.ty(*element)?)));
                }
            }
        }
        match src.app(source)? {
            ("Param", [symbol, _]) => {
                let symbol = src.symbol(*symbol)?;
                let input = self
                    .parameters
                    .get(&symbol)
                    .and_then(|&i| self.inputs.get(i))
                    .ok_or_else(|| invalid("array input parameter"))?;
                let binding = input.storage_binding().ok_or_else(|| invalid("array input binding"))?;
                let element = input.ty.elem_type().ok_or_else(|| invalid("array input element"))?;
                Ok(Some((binding, element.clone())))
            }
            ("RangeValue", _) => Ok(None),
            _ => Err(invalid("array input")),
        }
    }

    pub(in crate::egglog) fn input_length(
        &self,
        symbol: SymbolId,
    ) -> Result<Option<ScalarExpr>, OptimizeError> {
        let Some(input) = self.parameters.get(&symbol).map(|&i| &self.inputs[i]) else {
            return Ok(None);
        };
        Ok(Some(match input_length_expr(input)? {
            length @ ScalarExpr::BufferLength { .. } => ScalarExpr::Apply {
                op: "to-u32".into(),
                ty: ScalarType::I32,
                args: vec![length],
            },
            length => length,
        }))
    }

    pub(super) fn scalar_parameter(&self, symbol: SymbolId) -> Option<(ScalarExpr, ScalarType)> {
        self.scalar_input_field(symbol, &[])
    }

    pub(super) fn scalar_input_field(
        &self,
        symbol: SymbolId,
        fields: &[u32],
    ) -> Option<(ScalarExpr, ScalarType)> {
        let &index = self.parameters.get(&symbol)?;
        let input = &self.inputs[index];
        let (source, layout) = if let Some(slot) = input.push_constant() {
            (
                ScalarSource::PushConstant {
                    name: input.name.clone(),
                    offset: slot.offset,
                },
                StorageLayout::Std430,
            )
        } else {
            let binding = input.uniform_binding()?;
            (
                ScalarSource::Binding {
                    set: binding.set,
                    binding: binding.binding,
                },
                StorageLayout::Std140,
            )
        };
        let mut ty = &input.ty;
        let mut offset = 0;
        for &index in fields {
            if ty.is_vec() {
                ty = ty.elem_type()?;
                offset += index * type_byte_size(ty)?;
            } else {
                let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), members) = ty else {
                    return None;
                };
                let index = index as usize;
                offset += *block_layout(ty, layout)?.member_offsets.get(index)?;
                ty = members.get(index)?;
            }
        }
        let ty = scalar_type(ty).ok()?;
        Some((ScalarExpr::Parameter { source, offset, ty }, ty))
    }

    /// Only explicitly allocated scratch has unspecified initial contents.
    pub(in crate::egglog) fn mark_uninitialized(&mut self, ty: &Type) {
        if let Some(fields) = types::as_soa_tuple(ty) {
            for field in fields {
                self.mark_uninitialized(field);
            }
        } else if let Some(binding) = types::array_view_buffer(ty) {
            if let Some(decl) = self.scratch.iter_mut().find(|decl| decl.binding == binding) {
                decl.host.initial_contents = crate::host::InitialContents::Uninitialized;
            }
        }
    }

    pub(in crate::egglog) fn scratch_binding(
        &mut self,
        element: &Type,
        count: ScalarExpr,
    ) -> Result<BindingRef, OptimizeError> {
        let binding = BindingRef::new(AUTO_STORAGE_SET, self.next);
        self.next = self.next.checked_add(1).ok_or_else(|| invalid("available storage binding"))?;
        self.scratch.push(StorageBindingDecl {
            binding,
            role: StorageRole::Intermediate,
            elem_ty: storage_value_type(element),
            host: StorageHost {
                initial_contents: crate::host::InitialContents::Zeroed,
                logical_resource: format!("scratch_{}_{}", binding.set, binding.binding),
                length: bytes(count, element)?,
            },
        });
        Ok(binding)
    }

    pub(in crate::egglog) fn publish_length(
        &mut self,
        builder: &mut FuncBuilder,
        length: ValueRef,
        cooperative: bool,
    ) -> Result<ScalarExpr, OptimizeError> {
        let ty = Type::Constructed(TypeName::UInt(32), vec![]);
        let binding = self.scratch_binding(&ty, ScalarExpr::U32(1))?;
        let one = ValueRef::Const(ConstantValue::U32(1));
        let zero = ValueRef::Const(ConstantValue::U32(0));
        let output = view(builder, binding, &ty, one)?;
        let place = super::super::values::ArrayPlace::Value(output).at(builder, zero, &ty)?;
        if cooperative {
            let lane = super::super::values::invocation_value(builder, catalog().known().local_id, &ty)?;
            let leader = builder.push_inst(
                InstKind::Op {
                    tag: OpTag::BinOp(BinaryOperator::Equal),
                    operands: vec![lane, zero],
                },
                types::bool_type(),
            )?;
            super::super::values::guard_if(builder, leader.into(), |builder| {
                super::super::values::store(builder, place, length)
            })?;
        } else {
            super::super::values::store(builder, place, length)?;
        }
        Ok(ScalarExpr::Read {
            source: ScalarSource::Binding {
                set: binding.set,
                binding: binding.binding,
            },
            offset: 0,
            ty: ScalarType::U32,
        })
    }
}

pub(super) fn input_length_expr(input: &EntryInput) -> Result<ScalarExpr, OptimizeError> {
    if let Some(n) = fixed_collection_size(&input.ty) {
        return Ok(ScalarExpr::U32(
            u32::try_from(n).map_err(|_| invalid("input extent"))?,
        ));
    }
    let binding = input.storage_binding().ok_or_else(|| invalid("extent input binding"))?;
    let element = input.ty.elem_type().ok_or_else(|| invalid("extent input element"))?;
    let stride = storage_elem_stride(&storage_value_type(element))
        .ok_or_else(|| invalid("source element stride"))?;
    Ok(ScalarExpr::BufferLength {
        source: ScalarSource::Binding {
            set: binding.set,
            binding: binding.binding,
        },
        stride,
    })
}

pub(super) fn scalar_type(ty: &Type) -> Result<ScalarType, OptimizeError> {
    match ty {
        Type::Constructed(TypeName::Int(32), _) => Ok(ScalarType::I32),
        Type::Constructed(TypeName::UInt(32), _) => Ok(ScalarType::U32),
        Type::Constructed(TypeName::Float(32), _) => Ok(ScalarType::F32),
        Type::Constructed(TypeName::Bool, _) => Ok(ScalarType::Bool),
        _ => Err(invalid("host scalar extent type")),
    }
}
