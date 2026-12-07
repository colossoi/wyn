//! Emit region dispatches and bind their planned inputs and destinations.
use super::super::graphics::bind_inputs;
use super::super::values::{
    clamp_range_length, grid_stride, integer_cast, logical_length, lower_bound_region, lower_region_fields,
    lower_scoped_value, project_field, scan_binary, shaped_view, store, strides, write_array_result,
    ArrayPlace, Destination,
};
use super::memory::{bound_view_type, scalar_type, view, Arrays, ExtentBindings};
use super::reduction::{grid_dispatch, physical_length};
use super::scalar::{convert, planned_extent_value};
use crate::ast::Span;
use crate::egglog::destinations::Traversal;
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::flow::ExecutionModel;
use crate::host::{
    BufferJoin, BufferSource, DispatchSize, ModuleInterface, ScalarExpr, ScalarSource, ScalarTask,
    ScalarType,
};
use crate::interface::publish::EntryPoint;
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, Terminator, ValueRef};
use crate::types::{self, Type, TypeName};
use crate::{BindingRef, EntryId, LookupMap, ResourceAccess, SymbolId};
use egglog_engine::TermId;

#[derive(Default)]
pub(super) struct Bindings {
    pub values: LookupMap<TermId, ValueRef>,
    producers: LookupMap<TermId, usize>,
    capacities: LookupMap<BindingRef, TermId>,
}

impl Bindings {
    pub(super) fn allocate(
        &mut self,
        src: &Decode<'_>,
        arrays: &mut Arrays,
        allocation: TermId,
        scope: &ExtentBindings,
        output: impl FnOnce(usize) -> Option<BindingRef>,
    ) -> Result<(TermId, BindingRef, Type, TermId), OptimizeError> {
        let ("DispatchBuffer", [destination, element, capacity]) = src.app(allocation)? else {
            return Err(invalid("dispatch buffer allocation"));
        };
        let element = src.ty(*element)?;
        if let Some(&binding) = arrays.dispatch_bindings.get(destination) {
            return Ok((*destination, binding, element, *capacity));
        }
        let binding = match src.app(*destination)? {
            ("OutputParameter", [slot]) => {
                output(src.usize(*slot)?).ok_or_else(|| invalid("dispatch output destination"))?
            }
            ("DispatchTemporary", [_, _]) => {
                let capacity = arrays
                    .extent_in_scope(src, *capacity, scope)?
                    .ok_or_else(|| invalid("dispatch buffer capacity"))?;
                arrays.scratch_binding(&element, capacity)?
            }
            _ => return Err(invalid("dispatch destination")),
        };
        arrays.dispatch_bindings.insert(*destination, binding);
        Ok((*destination, binding, element, *capacity))
    }

    pub(super) fn capacity(&self, binding: BindingRef) -> Option<TermId> {
        self.capacities.get(&binding).copied()
    }

    pub(super) fn host_actuals(
        &self,
        src: &Decode<'_>,
        arrays: &Arrays,
        inputs: TermId,
    ) -> Result<ExtentBindings, OptimizeError> {
        let mut scope = ExtentBindings::default();
        for &input in src.vector(inputs)? {
            match src.app(input)? {
                ("ScalarDispatchInput", [value, destination, ty]) => {
                    let binding = arrays.dispatch_binding(*destination)?;
                    let ty = scalar_type(&src.ty(*ty)?)?;
                    let read = ScalarExpr::Read {
                        source: ScalarSource::Binding {
                            set: binding.set,
                            binding: binding.binding,
                        },
                        offset: 0,
                        ty,
                    };
                    scope.reads.insert(*value, (read, ty));
                }
                ("ArrayDispatchInput", [value, _, _, extent]) => {
                    let (symbol, field) = match src.app(*value)? {
                        ("Param", [symbol, _]) => (src.symbol(*symbol)?, None),
                        ("TupleProj", [_, parent, field]) => {
                            let ("Param", [symbol, _]) = src.app(*parent)? else {
                                continue;
                            };
                            (src.symbol(*symbol)?, Some(src.u32(*field)?))
                        }
                        _ => continue,
                    };
                    let length = arrays
                        .host_axes(src, *extent, &scope)?
                        .into_iter()
                        .next()
                        .ok_or_else(|| invalid("region input rank"))?;
                    let capacity = arrays
                        .extent_in_scope(src, *extent, &scope)?
                        .ok_or_else(|| invalid("region input capacity"))?;
                    if let Some(field) = field {
                        scope.field_lengths.insert((symbol, field), length);
                        scope.field_capacities.insert((symbol, field), capacity);
                    } else {
                        scope.lengths.insert(symbol, length);
                        scope.capacities.insert(symbol, capacity);
                    }
                }
                ("ValueDispatchInput", [formal, actual]) => {
                    if let Some(value) = planned_extent_value(src, arrays, &scope, *actual)? {
                        scope.reads.insert(*formal, value);
                    }
                }
                _ => return Err(invalid("region dispatch input")),
            }
        }
        Ok(scope)
    }

    pub(super) fn fields(
        &mut self,
        src: &Decode<'_>,
        step: TermId,
        name: &str,
        params: &[(SymbolId, Type)],
        arrays: &mut Arrays,
        id: EntryId,
        stage: usize,
        output: impl Fn(usize) -> Option<BindingRef>,
    ) -> Result<(EntryPoint, DispatchSize), OptimizeError> {
        let ("WriteFields", [region, inputs, fields]) = src.app(step)? else {
            return Err(invalid("region outputs"));
        };
        let mut extents = self.host_actuals(src, arrays, *inputs)?;
        let mut builder = FuncBuilder::new(
            arrays.inputs.iter().map(|p| p.ty.clone()).collect(),
            types::unit(),
        );
        builder.track_buffer_accesses();
        let (mut locals, accesses) = bind_inputs(src, &mut builder, &arrays.inputs, params, step)?;
        arrays.bind_logical_lengths(&mut builder, &mut locals)?;
        let fields = src.vector(*fields)?;
        let expressions = fields
            .iter()
            .map(|&field| match src.app(field)? {
                ("StoreScalar", [value, _]) | ("StoreArray", [value, _, _]) => Ok(*value),
                _ => Err(invalid("shader output field")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        arrays.in_shader(|arrays| {
            let actuals = self.actuals(src, *inputs, &mut builder, arrays, &mut locals, &mut extents)?;
            let values = lower_region_fields(
                src,
                *region,
                &mut builder,
                locals.clone(),
                arrays,
                actuals,
                extents.clone(),
                &expressions,
            )?;
            for (&field, value) in fields.iter().zip(values) {
                let (_, args) = src.app(field)?;
                let (destination, binding, elem, capacity) =
                    self.allocate(src, arrays, args[1], &extents, &output)?;
                self.capacities.insert(binding, capacity);
                if let [_, _, extent] = args {
                    let (target, length) = array_view(
                        src,
                        arrays,
                        &mut builder,
                        &locals,
                        &extents,
                        binding,
                        &elem,
                        *extent,
                    )?;
                    write_array_result(&mut builder, arrays, value, target, length, &elem, None)?;
                } else {
                    let scalar = view(
                        &mut builder,
                        binding,
                        &elem,
                        ValueRef::Const(ConstantValue::U32(1)),
                    )?;
                    let place = ArrayPlace::Value(scalar).at(
                        &mut builder,
                        ValueRef::Const(ConstantValue::U32(0)),
                        &elem,
                    )?;
                    store(&mut builder, place, value)?;
                }
                self.producers.insert(destination, stage);
            }
            Ok::<_, OptimizeError>(())
        })?;
        Ok((
            finish(format!("{name}_region_{stage}"), id, 1, builder, accesses, arrays)?,
            DispatchSize::Fixed {
                x: 1,
                y: 1,
                z: 1,
                explicit: true,
            },
        ))
    }

    pub(super) fn host_fields(
        &mut self,
        src: &Decode<'_>,
        step: TermId,
        name: &str,
        arrays: &mut Arrays,
        module: &mut ModuleInterface,
        id: EntryId,
        stage: usize,
        output: impl Fn(usize) -> Option<BindingRef>,
    ) -> Result<(EntryPoint, DispatchSize), OptimizeError> {
        let ("HostFields", [inputs, fields]) = src.app(step)? else {
            return Err(invalid("host fields"));
        };
        let scope = self.host_actuals(src, arrays, *inputs)?;
        let name = format!("{name}_host_{stage}");
        for &field in src.vector(*fields)? {
            let (values, allocation) = match src.app(field)? {
                ("StoreScalar", [value, allocation]) => (
                    vec![
                        planned_extent_value(src, arrays, &scope, *value)?
                            .ok_or_else(|| invalid("host scalar field"))?
                            .0,
                    ],
                    *allocation,
                ),
                ("StoreExtent", [extent, allocation]) => {
                    (arrays.host_axes(src, *extent, &scope)?, *allocation)
                }
                _ => return Err(invalid("host output field")),
            };
            let (dest, binding, element, _) = self.allocate(src, arrays, allocation, &scope, &output)?;
            for (word, value) in values.into_iter().enumerate() {
                module.scalar_tasks.push(ScalarTask {
                    stage: name.clone(),
                    destination: ScalarSource::Binding {
                        set: binding.set,
                        binding: binding.binding,
                    },
                    offset: u32::try_from(word).map_err(|_| invalid("shape descriptor offset"))? * 4,
                    ty: scalar_type(&element)?,
                    value,
                    replaces_dispatch: true,
                });
            }
            self.producers.insert(dest, stage);
        }
        let builder = FuncBuilder::new(
            arrays.inputs.iter().map(|p| p.ty.clone()).collect(),
            types::unit(),
        );
        Ok((
            finish(name, id, 1, builder, LookupMap::default(), arrays)?,
            DispatchSize::Fixed {
                x: 0,
                y: 1,
                z: 1,
                explicit: true,
            },
        ))
    }

    pub(super) fn actuals(
        &self,
        src: &Decode<'_>,
        inputs: TermId,
        builder: &mut FuncBuilder,
        arrays: &mut Arrays,
        locals: &mut LookupMap<SymbolId, ValueRef>,
        scope: &mut ExtentBindings,
    ) -> Result<LookupMap<TermId, ValueRef>, OptimizeError> {
        let mut values = LookupMap::default();
        for &input in src.vector(inputs)? {
            let (expr, value) = match src.app(input)? {
                ("ValueDispatchInput", [formal, actual]) => {
                    let value = match values.get(actual) {
                        Some(&value) => value,
                        None => lower_scoped_value(src, builder, locals.clone(), scope.clone(), *actual)?,
                    };
                    (*formal, value)
                }
                ("ArrayDispatchInput", [expr, destination, element, extent]) => {
                    let binding = arrays.dispatch_binding(*destination)?;
                    (
                        *expr,
                        array_view(
                            src,
                            arrays,
                            builder,
                            locals,
                            scope,
                            binding,
                            &src.ty(*element)?,
                            *extent,
                        )?
                        .0,
                    )
                }
                ("ScalarDispatchInput", [expr, destination, element]) => {
                    let element = src.ty(*element)?;
                    let value = view(
                        builder,
                        arrays.dispatch_binding(*destination)?,
                        &element,
                        ValueRef::Const(ConstantValue::U32(1)),
                    )?;
                    let value = ArrayPlace::Value(value).read(
                        builder,
                        ValueRef::Const(ConstantValue::U32(0)),
                        &element,
                    )?;
                    (*expr, value)
                }
                _ => return Err(invalid("region dispatch input")),
            };
            if let ("Param", [symbol, _]) = src.app(expr)? {
                locals.insert(src.symbol(*symbol)?, value);
            }
            scope.bind_shader_field(src, expr, value)?;
            values.insert(expr, value);
        }
        Ok(values)
    }

    pub(super) fn region(
        &mut self,
        src: &Decode<'_>,
        step: TermId,
        name: &str,
        params: &[(SymbolId, Type)],
        arrays: &mut Arrays,
        entry_id: EntryId,
        stage: usize,
        output: impl FnOnce(usize) -> Option<BindingRef>,
    ) -> Result<(EntryPoint, DispatchSize), OptimizeError> {
        let ("RegionDispatch", [region, writer, inputs, allocation, domain, launch, groups]) =
            src.app(step)?
        else {
            return Err(invalid("region dispatch"));
        };
        let scope = self.host_actuals(src, arrays, *inputs)?;
        let (width, traversal, dispatch) = grid_launch(src, arrays, *domain, *launch, *groups, &scope)?;
        let (destination, binding, element, capacity) =
            self.allocate(src, arrays, *allocation, &scope, output)?;
        self.capacities.insert(binding, capacity);
        let entry = emit_region(
            src,
            *region,
            *writer,
            *inputs,
            self,
            format!("{name}_region_{stage}"),
            params,
            arrays,
            entry_id,
            width,
            traversal,
            scope,
            binding,
            &element,
            *domain,
        )?;
        self.producers.insert(destination, stage);
        Ok((entry, dispatch))
    }

    pub(super) fn copy(
        &mut self,
        src: &Decode<'_>,
        step: TermId,
        locals: &LookupMap<SymbolId, ValueRef>,
        builder: &mut FuncBuilder,
        arrays: &mut Arrays,
        output: impl FnOnce(usize) -> Option<BindingRef>,
    ) -> Result<(u32, DispatchSize), OptimizeError> {
        let ("CopyBuffer", [source, allocation, extent, launch, groups]) = src.app(step)? else {
            return Err(invalid("dispatch buffer copy"));
        };
        let scope = ExtentBindings::default();
        let (width, _, dispatch) = grid_launch(src, arrays, *extent, *launch, *groups, &scope)?;
        let (_, target, element, capacity) = self.allocate(src, arrays, *allocation, &scope, output)?;
        self.capacities.insert(target, capacity);
        let len = emit_extent(src, arrays, builder, locals, &scope, *extent)?;
        let source = ArrayPlace::Value(view(builder, arrays.dispatch_binding(*source)?, &element, len)?);
        let target = ArrayPlace::Value(view(builder, target, &element, len)?);
        grid_stride(builder, len, None, width, |builder, index| {
            let value = source.read(builder, index, &element)?;
            let place = target.at(builder, index, &element)?;
            store(builder, place, value)
        })?;
        Ok((width, dispatch))
    }

    pub(super) fn publish_fields(
        &self,
        src: &Decode<'_>,
        step: TermId,
        locals: &LookupMap<SymbolId, ValueRef>,
        builder: &mut FuncBuilder,
        arrays: &mut Arrays,
    ) -> Result<(), OptimizeError> {
        let ("PublishFields", [event, ty, inputs]) = src.app(step)? else {
            return Err(invalid("product publication"));
        };
        let mut locals = locals.clone();
        let mut scope = self.host_actuals(src, arrays, *inputs)?;
        let values = self.actuals(src, *inputs, builder, arrays, &mut locals, &mut scope)?;
        let declared = src.ty(*ty)?;
        let mut fields = Vec::new();
        let mut operands = Vec::new();
        for &input in src.vector(*inputs)? {
            let (expr, ty) = match src.app(input)? {
                ("ArrayDispatchInput", [expr, destination, element, _]) => (
                    *expr,
                    bound_view_type(arrays.dispatch_binding(*destination)?, &src.ty(*element)?),
                ),
                ("ScalarDispatchInput", [expr, _, element]) => (*expr, src.ty(*element)?),
                _ => return Err(invalid("published product field")),
            };
            fields.push(ty);
            operands.push(values[&expr]);
        }
        let value = match declared {
            Type::Constructed(kind @ (TypeName::Tuple(_) | TypeName::Record(_)), _) => builder
                .push_inst(
                    InstKind::Op {
                        tag: OpTag::Tuple,
                        operands,
                    },
                    Type::Constructed(kind, fields),
                )?
                .into(),
            _ => {
                let [value] = operands.as_slice() else {
                    return Err(invalid("scalar publication arity"));
                };
                *value
            }
        };
        arrays.prefix_results.insert(*event, Some(value));
        Ok(())
    }

    pub(super) fn publish(
        &mut self,
        src: &Decode<'_>,
        step: TermId,
        locals: &LookupMap<SymbolId, ValueRef>,
        builder: &mut FuncBuilder,
        arrays: &mut Arrays,
    ) -> Result<(), OptimizeError> {
        let ("PublishBuffer", [result, destination, element, extent]) = src.app(step)? else {
            return Err(invalid("publish dispatch buffer"));
        };
        let binding = arrays.dispatch_binding(*destination)?;
        let (value, _) = array_view(
            src,
            arrays,
            builder,
            locals,
            &ExtentBindings::default(),
            binding,
            &src.ty(*element)?,
            *extent,
        )?;
        match src.app(*result)? {
            ("Result", [event, slot]) if src.number(*slot)? == 0 => {
                arrays.prefix_results.insert(*event, Some(value));
            }
            _ => {
                self.values.insert(*result, value);
            }
        }
        Ok(())
    }

    pub(super) fn join(
        &mut self,
        src: &Decode<'_>,
        step: TermId,
        locals: &LookupMap<SymbolId, ValueRef>,
        builder: &mut FuncBuilder,
        arrays: &mut Arrays,
        pipeline: usize,
        output: impl FnOnce(usize) -> Option<BindingRef>,
    ) -> Result<(BindingRef, BufferJoin), OptimizeError> {
        let ("SelectBuffer", [event, allocation, tag, yes, no, after, extent]) = src.app(step)? else {
            return Err(invalid("select buffer"));
        };
        let stage = *self.producers.get(after).ok_or_else(|| invalid("buffer join predecessor"))?;
        let source = |b: BindingRef| ScalarSource::Binding {
            set: b.set,
            binding: b.binding,
        };
        let get = |dest: &TermId| {
            arrays
                .dispatch_bindings
                .get(dest)
                .copied()
                .map(source)
                .ok_or_else(|| invalid("buffer join source"))
        };
        let cases = vec![(0, get(yes)?), (1, get(no)?)];
        let scope = ExtentBindings::default();
        let tag =
            planned_extent_value(src, arrays, &scope, *tag)?.ok_or_else(|| invalid("buffer join tag"))?;
        let (_, binding, element, _) = self.allocate(src, arrays, *allocation, &scope, output)?;
        let len = emit_extent(src, arrays, builder, locals, &scope, *extent)?;
        arrays.prefix_results.insert(*event, Some(view(builder, binding, &element, len)?));
        Ok((
            binding,
            BufferJoin {
                pipeline,
                stage,
                binding: source(binding),
                source: BufferSource::Select {
                    tag: convert(tag, ScalarType::I32)?,
                    cases,
                },
            },
        ))
    }
}

fn grid_launch(
    src: &Decode<'_>,
    arrays: &Arrays,
    domain: TermId,
    launch: TermId,
    groups: TermId,
    scope: &ExtentBindings,
) -> Result<(u32, Traversal, DispatchSize), OptimizeError> {
    let ("Launch1D", [_, width, mode]) = src.app(launch)? else {
        return Err(invalid("grid launch"));
    };
    let width = src.u32(*width)?;
    let traversal = match src.app(*mode)? {
        ("GridStride", []) => Traversal::GridStride(width),
        ("SerialRange", []) => Traversal::SerialRange,
        _ => return Err(invalid("region traversal")),
    };
    let domain = match src.app(groups)? {
        ("GroupCountExtent", [items, _, _, _]) => *items,
        _ => domain,
    };
    let count = arrays.extent_in_scope(src, domain, scope)?.ok_or_else(|| invalid("dispatch domain"))?;
    let groups = arrays.extent_in_scope(src, groups, scope)?.ok_or_else(|| invalid("dispatch groups"))?;
    Ok((width, traversal, grid_dispatch(None, count, groups)))
}

pub(in crate::egglog) fn emit_extent(
    src: &Decode<'_>,
    arrays: &Arrays,
    builder: &mut FuncBuilder,
    locals: &LookupMap<SymbolId, ValueRef>,
    scope: &ExtentBindings,
    extent: TermId,
) -> Result<ValueRef, OptimizeError> {
    match src.app(extent)? {
        ("WithLength", [symbol, length, body]) => {
            let length = emit_extent(src, arrays, builder, locals, scope, *length)?;
            let mut inner = scope.clone();
            inner.shader_lengths.insert(src.symbol(*symbol)?, length);
            emit_extent(src, arrays, builder, locals, &inner, *body)
        }
        ("FixedExtent", [n]) => Ok(ValueRef::Const(ConstantValue::U32(src.u32(*n)?))),
        ("ShapeExtent", [axes]) => {
            let dims = src
                .vector(*axes)?
                .iter()
                .map(|&axis| emit_extent(src, arrays, builder, locals, scope, axis))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(strides(builder, &dims)?.0)
        }
        (head @ ("SlotExtent" | "AxisSlot"), operands) => {
            let binding = arrays.dispatch_binding(operands[0])?;
            let index = if head == "AxisSlot" { src.u32(operands[1])? } else { 0 };
            let ty = Type::Constructed(TypeName::UInt(32), vec![]);
            let desc = view(
                builder,
                binding,
                &ty,
                ValueRef::Const(ConstantValue::U32(index + 1)),
            )?;
            ArrayPlace::Value(desc).read(builder, ValueRef::Const(ConstantValue::U32(index)), &ty)
        }
        ("RangeExtent", [length]) => {
            let n = lower_scoped_value(src, builder, locals.clone(), scope.clone(), *length)?;
            let n = clamp_range_length(builder, n)?;
            integer_cast(builder, n, &Type::Constructed(TypeName::UInt(32), vec![]))
        }
        ("FieldExtent", [symbol, field]) => {
            let symbol = src.symbol(*symbol)?;
            let field = src.u32(*field)?;
            if let Some(&value) = scope.shader_fields.get(&(symbol, field)) {
                return logical_length(builder, value, Some(arrays));
            }
            let product = *locals.get(&symbol).ok_or_else(|| invalid("bound extent product"))?;
            let Type::Constructed(_, fields) = builder.func().value_ref_type(product) else {
                return Err(invalid("bound extent product type"));
            };
            let ty = fields.get(field as usize).ok_or_else(|| invalid("bound extent field"))?;
            let value = project_field(builder, product, field, ty)?;
            logical_length(builder, value, Some(arrays))
        }
        ("InputExtent", [symbol]) => {
            let symbol = src.symbol(*symbol)?;
            if let Some(&length) = scope.shader_lengths.get(&symbol) {
                return Ok(length);
            }
            if let Some(length) = arrays.shader_input_length(builder, symbol)? {
                return Ok(length);
            }
            if let Some(&value) = locals.get(&symbol) {
                return logical_length(builder, value, Some(arrays));
            }
            let binding = arrays
                .parameters
                .get(&symbol)
                .and_then(|&i| arrays.inputs[i].storage_binding())
                .ok_or_else(|| invalid("dispatch extent input binding"))?;
            physical_length(builder, binding)
        }
        ("SumExtent", [left, right]) => {
            let left = emit_extent(src, arrays, builder, locals, scope, *left)?;
            let right = emit_extent(src, arrays, builder, locals, scope, *right)?;
            scan_binary(
                builder,
                BinaryOperator::Add,
                left,
                right,
                &Type::Constructed(TypeName::UInt(32), vec![]),
            )
        }
        ("RemainingExtent", [len, start]) => {
            let len = emit_extent(src, arrays, builder, locals, scope, *len)?;
            let start = emit_extent(src, arrays, builder, locals, scope, *start)?;
            let within = scan_binary(builder, BinaryOperator::Less, start, len, &types::bool_type())?;
            let uint = Type::Constructed(TypeName::UInt(32), vec![]);
            let start = builder.push_inst(InstKind::select(len, start, within), uint.clone())?.into();
            scan_binary(builder, BinaryOperator::Subtract, len, start, &uint)
        }
        ("MaximumExtent", [left, right]) => {
            let left = emit_extent(src, arrays, builder, locals, scope, *left)?;
            let right = emit_extent(src, arrays, builder, locals, scope, *right)?;
            let larger = scan_binary(builder, BinaryOperator::Greater, left, right, &types::bool_type())?;
            Ok(builder
                .push_inst(
                    InstKind::select(right, left, larger),
                    Type::Constructed(TypeName::UInt(32), vec![]),
                )?
                .into())
        }
        ("SliceExtent", [start, end]) => {
            let start = lower_scoped_value(src, builder, locals.clone(), scope.clone(), *start)?;
            let end = lower_scoped_value(src, builder, locals.clone(), scope.clone(), *end)?;
            let ty = builder.func().value_ref_type(end);
            let length = scan_binary(builder, BinaryOperator::Subtract, end, start, &ty)?;
            integer_cast(builder, length, &Type::Constructed(TypeName::UInt(32), vec![]))
        }
        ("SelectedExtent", [condition, yes, no]) => {
            let test = lower_scoped_value(src, builder, locals.clone(), scope.clone(), *condition)?;
            let yes = emit_extent(src, arrays, builder, locals, scope, *yes)?;
            let no = emit_extent(src, arrays, builder, locals, scope, *no)?;
            Ok(builder
                .push_inst(
                    InstKind::select(no, yes, test),
                    Type::Constructed(TypeName::UInt(32), vec![]),
                )?
                .into())
        }
        _ => Err(invalid("shader dispatch extent")),
    }
}

fn array_view(
    src: &Decode<'_>,
    arrays: &mut Arrays,
    builder: &mut FuncBuilder,
    locals: &LookupMap<SymbolId, ValueRef>,
    scope: &ExtentBindings,
    binding: BindingRef,
    element: &Type,
    extent: TermId,
) -> Result<(ValueRef, ValueRef), OptimizeError> {
    let ("ShapeExtent", [axes]) = src.app(extent)? else {
        let length = emit_extent(src, arrays, builder, locals, scope, extent)?;
        return Ok((view(builder, binding, element, length)?, length));
    };
    let (value, length, layout, _) =
        shaped_view(src, arrays, builder, locals, scope, *axes, element, binding)?;
    arrays.flat_layouts.insert(value, layout);
    Ok((value, length))
}

fn emit_region(
    src: &Decode<'_>,
    region: TermId,
    writer: TermId,
    inputs: TermId,
    bindings: &Bindings,
    name: String,
    params: &[(SymbolId, Type)],
    arrays: &mut Arrays,
    entry_id: EntryId,
    width: u32,
    traversal: Traversal,
    mut scope: ExtentBindings,
    binding: BindingRef,
    element: &Type,
    extent: TermId,
) -> Result<EntryPoint, OptimizeError> {
    let mut builder = FuncBuilder::new(
        arrays.inputs.iter().map(|input| input.ty.clone()).collect(),
        types::unit(),
    );
    builder.track_buffer_accesses();
    let (mut locals, accesses) = bind_inputs(src, &mut builder, &arrays.inputs, params, region)?;
    arrays.bind_logical_lengths(&mut builder, &mut locals)?;
    // The plan publishes this destination even when its logical extent is empty.
    builder.record_buffer_access(binding, ResourceAccess::Write);
    arrays.in_shader(|arrays| {
        let bound = bindings.actuals(src, inputs, &mut builder, arrays, &mut locals, &mut scope)?;
        let (dest, length) = array_view(
            src,
            arrays,
            &mut builder,
            &locals,
            &scope,
            binding,
            element,
            extent,
        )?;
        let (actual, writer) = match src.app(writer)? {
            ("EventProducer", [event]) => (Destination::Buffer(dest), Some((*event, dest))),
            ("ExpressionProducer", [_]) => (Destination::Virtual, None),
            _ => return Err(invalid("region output producer")),
        };
        let previous = std::mem::replace(&mut arrays.dispatch_output, writer);
        let lowered = lower_bound_region(
            src,
            region,
            &mut builder,
            locals,
            actual,
            Some(traversal),
            arrays,
            bound,
            scope,
        );
        arrays.dispatch_output = previous;
        if let Some(value) = lowered? {
            let grid = matches!(traversal, Traversal::GridStride(_)).then_some(width);
            write_array_result(&mut builder, arrays, value, dest, length, element, grid)?;
        }
        Ok::<_, OptimizeError>(())
    })?;
    finish(name, entry_id, width, builder, accesses, arrays)
}

pub(super) fn finish(
    name: String,
    entry_id: EntryId,
    width: u32,
    mut builder: FuncBuilder,
    mut accesses: LookupMap<BindingRef, ResourceAccess>,
    arrays: &Arrays,
) -> Result<EntryPoint, OptimizeError> {
    builder.terminate(Terminator::Return(None))?;
    for (binding, access) in builder.take_buffer_accesses() {
        accesses.entry(binding).and_modify(|prior| *prior = prior.merge(access)).or_insert(access);
    }
    Ok(EntryPoint {
        id: entry_id,
        name,
        execution_model: ExecutionModel::Compute {
            local_size: (width, 1, 1),
        },
        body: builder.finish()?,
        parameter_inputs: (0..arrays.inputs.len()).map(|index| vec![index]).collect(),
        inputs: arrays.inputs.clone(),
        outputs: vec![],
        storage_bindings: arrays.scratch.clone(),
        stage_descriptor_storage_accesses: accesses.clone(),
        pipeline_storage_accesses: accesses,
        span: Span::generated(),
    })
}
