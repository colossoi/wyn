//! Emit the flat traversal selected for nested maps with uniform runtime dimensions.
use super::super::compute::{
    memory::{ExtentBindings, FlatLayout},
    scalar::planned_extent_value,
};
use super::{
    ArrayPlace, Destination, Output, Values, array_length, callback_body, clamp_range_length,
    collection_element, index_range, integer_cast, invocation_value, lower_pure_value, lower_region,
    scan_binary, serial_range, store, view, workgroup_geometry,
};
use crate::builtins::catalog;
use crate::egglog::OptimizeError;
use crate::egglog::extract::{Decode, invalid};
use crate::host::{ScalarExpr, ScalarType};
use crate::op::{BinaryOperator, OpTag, PureViewSource};
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{LookupMap, SymbolId};
use egglog_engine::TermId;

struct Axis {
    domain: TermId,
    captures: Vec<TermId>,
    params: Vec<(SymbolId, Type)>,
    body: TermId,
    result_type: TermId,
}

impl Values<'_, '_> {
    pub(super) fn rectangular_map(
        &mut self,
        event: TermId,
        callbacks: &[TermId],
        inputs: &[TermId],
        captures: &[TermId],
        array_type: TermId,
        to: Destination,
        width: Option<u32>,
    ) -> Result<Output, OptimizeError> {
        let ([callback], [input]) = (callbacks, inputs) else {
            return Err(invalid("rectangular map operands"));
        };
        let src = self.src;
        let axes = axes(
            src,
            *input,
            *callback,
            captures,
            array_type,
            src.rectangular_depth(event)?,
        )?;
        let last = axes.last().ok_or_else(|| invalid("rectangular map leaf"))?;
        let result_ty = src.ty(last.result_type)?;
        let element = collection_element(types::strip_existentials(&result_ty))
            .ok_or_else(|| invalid("rectangular element"))?;
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let builder = &mut *self.builder;
        let arrays = self.arrays.as_deref_mut().ok_or_else(|| invalid("rectangular destination layout"))?;
        let mut host_scope = ExtentBindings::default();
        let mut dimensions = Vec::with_capacity(axes.len());
        let mut shape_params = self.params.clone();
        let mut lengths = Vec::with_capacity(axes.len());
        for axis in &axes {
            let plan =
                src.planned_length(axis.domain).ok_or_else(|| invalid("rectangular axis extent plan"))?;
            dimensions.push(
                arrays
                    .extent_in_scope(src, plan, &host_scope)?
                    .ok_or_else(|| invalid("host rectangular axis extent"))?,
            );
            let length = match src.app(axis.domain)? {
                ("RangeValue", [_, args]) => {
                    let args = src.vector(*args)?;
                    let len = *args.get(1).ok_or_else(|| invalid("rectangular range length"))?;
                    let len = lower_pure_value(src, builder, shape_params.clone(), len)?;
                    let len = clamp_range_length(builder, len)?;
                    integer_cast(builder, len, &uint)?
                }
                ("Param", _) if shape_capture_available(src, axis.domain, &shape_params)? => {
                    let domain = lower_pure_value(src, builder, shape_params.clone(), axis.domain)?;
                    array_length(builder, domain)?
                }
                _ if lengths.is_empty() => {
                    let domain = lower_pure_value(src, builder, shape_params.clone(), axis.domain)?;
                    array_length(builder, domain)?
                }
                _ => return Err(invalid("rectangular inner domain")),
            };
            lengths.push(length);
            let mut next = LookupMap::default();
            let mut next_host = ExtentBindings::default();
            for ((symbol, ty), &capture) in axis.params.iter().skip(1).zip(&axis.captures) {
                if ty.is_array() {
                    if let Some(plan) = src.planned_length(capture) {
                        if let Some(length) = arrays.extent_in_scope(src, plan, &host_scope)? {
                            next_host.lengths.insert(*symbol, length);
                        }
                    }
                } else if let Some(value) = planned_extent_value(src, arrays, &host_scope, capture)? {
                    next_host.scalar.insert(*symbol, value);
                }
                if shape_capture_available(src, capture, &shape_params)? {
                    next.insert(
                        *symbol,
                        lower_pure_value(src, builder, shape_params.clone(), capture)?,
                    );
                }
            }
            shape_params = next;
            host_scope = next_host;
        }
        let (suffix, strides) = strides(builder, &lengths)?;
        let host_count = extent_product(&dimensions);
        let binding = if let Some(&binding) = arrays.outputs.get(&event) {
            binding
        } else {
            arrays.scratch_binding(&element, host_count.clone())?
        };
        let output = view(builder, binding, &element, suffix)?;
        arrays.flat_layouts.insert(
            output,
            FlatLayout {
                logical_element: element.clone(),
                extents: lengths.clone(),
                host_extents: dimensions,
                count: host_count,
            },
        );
        let (start, stride) = if let Some(width) = width {
            let (group, groups) = workgroup_geometry(builder, arrays.grid)?;
            let lane = invocation_value(builder, catalog().known().local_id, &uint)?;
            let base = scan_binary(builder, BinaryOperator::Multiply, group, literal(width), &uint)?;
            let start = scan_binary(builder, BinaryOperator::Add, base, lane, &uint)?;
            let stride = scan_binary(builder, BinaryOperator::Multiply, groups, literal(width), &uint)?;
            (start, stride)
        } else {
            (literal(0), literal(1))
        };
        index_range(builder, suffix, start, stride, |builder, flat| {
            let mut locals = self.params.clone();
            for ((axis, &length), &stride) in axes.iter().zip(&lengths).zip(&strides) {
                let domain = lower_pure_value(src, builder, locals.clone(), axis.domain)?;
                let axis_index = scan_binary(builder, BinaryOperator::Divide, flat, stride, &uint)?;
                let axis_index =
                    scan_binary(builder, BinaryOperator::Remainder, axis_index, length, &uint)?;
                let (symbol, ty) = &axis.params[0];
                let item = ArrayPlace::Value(domain).read(builder, axis_index, ty)?;
                let mut next = LookupMap::default();
                next.insert(*symbol, item);
                for ((symbol, _), &capture) in axis.params.iter().skip(1).zip(&axis.captures) {
                    next.insert(*symbol, lower_pure_value(src, builder, locals.clone(), capture)?);
                }
                locals = next;
            }
            let slot = ArrayPlace::Value(output).at(builder, flat, &element)?;
            lower_region(src, last.body, builder, locals, Destination::Place(slot), None)?;
            Ok(())
        })?;
        Output::Value(output).deliver(to, builder)
    }
    pub(super) fn flat_subview(
        &mut self,
        event: TermId,
        input: ValueRef,
        first: ValueRef,
        end: Option<ValueRef>,
        span: Option<crate::ast::Span>,
    ) -> Result<Option<ValueRef>, OptimizeError> {
        let Some(arrays) = self.arrays.as_deref_mut() else {
            return Ok(None);
        };
        let Some(mut layout) =
            arrays.flat_layouts.get(&input).filter(|layout| layout.extents.len() > 1).cloned()
        else {
            return Ok(None);
        };
        let builder = &mut *self.builder;
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let first = integer_cast(builder, first, &uint)?;
        let row_stride = strides(builder, &layout.extents[1..])?.0;
        let offset = scan_binary(builder, BinaryOperator::Multiply, first, row_stride, &uint)?;
        let count = if let Some(end) = end {
            let end = integer_cast(builder, end, &uint)?;
            let rows = scan_binary(builder, BinaryOperator::Subtract, end, first, &uint)?;
            layout.extents[0] = rows;
            layout.host_extents[0] = arrays
                .decode_extent(self.src, self.src.event_length(event))?
                .ok_or_else(|| invalid("planned rectangular slice extent"))?;
            scan_binary(builder, BinaryOperator::Multiply, rows, row_stride, &uint)?
        } else {
            layout.extents.remove(0);
            layout.host_extents.remove(0);
            row_stride
        };
        let ty = builder.func().value_ref_type(input);
        let binding = types::array_view_buffer(&ty).ok_or_else(|| invalid("rectangular view binding"))?;
        let element = ty.elem_type().ok_or_else(|| invalid("rectangular view element"))?;
        let result = builder
            .push_evaluation(
                InstKind::Op {
                    tag: OpTag::StorageView(PureViewSource::Inherited),
                    operands: vec![offset, count, input],
                },
                types::view_array_with_size(
                    element,
                    Type::Constructed(TypeName::SizePlaceholder, vec![]),
                    types::buffer_tag(binding),
                ),
                span,
            )?
            .into();
        let length = extent_product(&layout.host_extents);
        layout.count = length;
        arrays.flat_layouts.insert(result, layout);
        Ok(Some(result))
    }

    pub(super) fn transform_layout(
        &mut self,
        event: TermId,
        operand: TermId,
        input: ValueRef,
        transpose: bool,
        to: Destination,
    ) -> Result<Output, OptimizeError> {
        let builder = &mut *self.builder;
        let arrays = self.arrays.as_deref_mut().ok_or_else(|| invalid("array layout storage"))?;
        let input_ty = builder.func().value_ref_type(input);
        let flat = arrays.flat_layouts.get(&input).cloned();
        let mut nested = Vec::new();
        let (source, host_source, element) = if let Some(flat) = &flat {
            (
                flat.extents.clone(),
                flat.host_extents.clone(),
                flat.logical_element.clone(),
            )
        } else {
            let shape = self.src.operand_extents(event)?;
            let [outer, inner @ ..] = shape.as_slice() else {
                return Err(invalid("layout shape plan"));
            };
            let outer = self
                .src
                .planned_length(operand)
                .map(|extent| arrays.extent_in_scope(self.src, extent, &self.extents))
                .transpose()?
                .flatten()
                .or_else(|| outer.map(ScalarExpr::U32))
                .ok_or_else(|| invalid("layout outer extent plan"))?;
            let mut extents = vec![array_length(builder, input)?];
            let mut host = vec![outer];
            for len in inner {
                let len = len.ok_or_else(|| invalid("layout inner extent plan"))?;
                extents.push(literal(len));
                host.push(ScalarExpr::U32(len));
            }
            let mut element = input_ty.clone();
            for _ in &shape {
                let next = collection_element(&element).ok_or_else(|| invalid("layout element"))?;
                nested.push(next.clone());
                element = next;
            }
            (extents, host, element)
        };
        let element = &element;
        if source.len() < 2 {
            return Err(invalid("array layout rank"));
        }
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let mut output_axes = source.clone();
        let mut host_axes = host_source.clone();
        let mut order: Vec<_> = (0..source.len()).collect();
        if transpose {
            output_axes.swap(0, 1);
            host_axes.swap(0, 1);
            order.swap(0, 1);
        }
        let (total, output_strides) = strides(builder, &output_axes)?;
        let host_count = extent_product(&host_source);
        let dst = if !transpose && flat.is_some() {
            // Flattening an already packed rectangle only changes its shape.
            let binding =
                types::array_view_buffer(&input_ty).ok_or_else(|| invalid("flat layout backing"))?;
            view(builder, binding, element, total)?
        } else {
            let binding = if let Some(&binding) = arrays.outputs.get(&event) {
                binding
            } else {
                arrays.scratch_binding(element, host_count.clone())?
            };
            let output = view(builder, binding, element, total)?;
            let (_, input_strides) = strides(builder, &source)?;
            serial_range(builder, total, |builder, i| {
                let mut indices = vec![literal(0); source.len()];
                for axis in 0..output_axes.len() {
                    let coordinate =
                        scan_binary(builder, BinaryOperator::Divide, i, output_strides[axis], &uint)?;
                    indices[order[axis]] = scan_binary(
                        builder,
                        BinaryOperator::Remainder,
                        coordinate,
                        output_axes[axis],
                        &uint,
                    )?;
                }
                let item = if flat.is_some() {
                    let mut offset = literal(0);
                    for (index, stride) in indices.into_iter().zip(input_strides.iter().copied()) {
                        let term = scan_binary(builder, BinaryOperator::Multiply, index, stride, &uint)?;
                        offset = scan_binary(builder, BinaryOperator::Add, offset, term, &uint)?;
                    }
                    ArrayPlace::Value(input).read(builder, offset, element)?
                } else {
                    let mut value = input;
                    for (i, ty) in indices.into_iter().zip(nested.iter()) {
                        value = ArrayPlace::Value(value).read(builder, i, ty)?;
                    }
                    value
                };
                let slot = ArrayPlace::Value(output).at(builder, i, element)?;
                store(builder, slot, item)
            })?;
            output
        };
        if !transpose {
            output_axes.splice(..2, [strides(builder, &source[..2])?.0]);
            host_axes.splice(..2, [extent_product(&host_source[..2])]);
        }
        arrays.flat_layouts.insert(
            dst,
            FlatLayout {
                logical_element: element.clone(),
                extents: output_axes,
                host_extents: host_axes,
                count: host_count,
            },
        );
        Output::Value(dst).deliver(to, builder)
    }
}

fn strides(
    builder: &mut crate::ssa::builder::FuncBuilder,
    extents: &[ValueRef],
) -> Result<(ValueRef, Vec<ValueRef>), OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let mut total = literal(1);
    let mut strides = Vec::with_capacity(extents.len());
    for &extent in extents.iter().rev() {
        strides.push(total);
        total = scan_binary(builder, BinaryOperator::Multiply, total, extent, &uint)?;
    }
    strides.reverse();
    Ok((total, strides))
}

fn extent_product(extents: &[ScalarExpr]) -> ScalarExpr {
    extents.iter().fold(ScalarExpr::U32(1), |left, right| ScalarExpr::Apply {
        op: "checked-mul".into(),
        ty: ScalarType::U32,
        args: vec![left, right.clone()],
    })
}

fn axes(
    src: &Decode<'_>,
    mut domain: TermId,
    mut callback: TermId,
    captures: &[TermId],
    mut result_type: TermId,
    depth: usize,
) -> Result<Vec<Axis>, OptimizeError> {
    let mut captures = captures.to_vec();
    let mut axes = Vec::with_capacity(depth);
    for index in 0..depth {
        let (params, body) = callback_body(src, callback)?;
        if params.len() != captures.len() + 1 {
            return Err(invalid("rectangular map capture arity"));
        }
        axes.push(Axis {
            domain,
            captures,
            params,
            body,
            result_type,
        });
        if index + 1 == depth {
            break;
        }
        let (events, _, _) = src.region_parts(body)?;
        let [event] = events else {
            return Err(invalid("rectangular row producer"));
        };
        let ("Eval", [_, op, arguments, result]) = src.app(*event)? else {
            return Err(invalid("rectangular map event"));
        };
        let [input, rest @ ..] = src.vector(*arguments)? else {
            return Err(invalid("rectangular row domain"));
        };
        let [ty] = src.vector(*result)? else {
            return Err(invalid("rectangular row type"));
        };
        callback = match src.app(*op)? {
            ("CapturedMap", [f]) => *f,
            ("Map", [f]) => {
                let [f] = src.vector(*f)? else {
                    return Err(invalid("rectangular row callback"));
                };
                *f
            }
            _ => return Err(invalid("rectangular row map")),
        };
        domain = *input;
        result_type = *ty;
        captures = rest.to_vec();
    }
    Ok(axes)
}

fn shape_capture_available(
    src: &Decode<'_>,
    term: TermId,
    params: &LookupMap<SymbolId, ValueRef>,
) -> Result<bool, OptimizeError> {
    let mut work = vec![term];
    while let Some(term) = work.pop() {
        if let egglog_engine::Term::App(head, args) = src.dag.get(term) {
            match (head.as_str(), args.as_slice()) {
                ("Param", [sym, _]) if !params.contains_key(&src.symbol(*sym)?) => return Ok(false),
                ("Result", _) => return Ok(false),
                _ => work.extend(args),
            }
        }
    }
    Ok(true)
}

fn literal(n: u32) -> ValueRef {
    ValueRef::Const(ConstantValue::U32(n))
}
