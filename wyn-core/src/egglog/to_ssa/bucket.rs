//! Lower the ranked traversal and bounded bucket writes selected by the graph.
use super::{
    ArrayPlace, Destination, OptimizeError, Output, Values, array_length, callback_body,
    collection_element, emit_region, guard_if, in_bounds, integer_cast, invalid, project_field,
    serial_range, store,
};
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use egglog_engine::TermId;

impl Values<'_, '_> {
    pub(super) fn bucket_scatter(
        &mut self,
        event: TermId,
        callback: TermId,
        destination: TermId,
        args: &[TermId],
        axes: TermId,
        rank: usize,
        to: Destination,
    ) -> Result<Output, OptimizeError> {
        let src = self.src;
        let axes = src
            .vector(axes)?
            .iter()
            .map(|axis| src.vector(*axis)?.iter().map(|axis| src.usize(*axis)).collect())
            .collect::<Result<Vec<Vec<usize>>, OptimizeError>>()?;
        let Some((inputs, captures)) = args.split_at_checked(axes.len()) else {
            return Err(invalid("bucket inputs"));
        };
        let sources = inputs.iter().map(|id| self.value(*id)).collect::<Result<Vec<_>, _>>()?;
        let captures = captures.iter().map(|id| self.value(*id)).collect::<Result<Vec<_>, _>>()?;
        let (params, body) = callback_body(src, callback)?;
        if params.len() != inputs.len() + captures.len() {
            return Err(invalid("bucket callback arity"));
        }
        let destination = self.value(destination)?;
        let array = self.builder.func().value_ref_type(destination);
        let row = collection_element(&array).ok_or_else(|| invalid("bucket rows"))?;
        let shape = src.operand_extents(event)?;
        let [outer, Some(capacity), ..] = shape.as_slice() else {
            return Err(OptimizeError::Unsupported("bucket row without a planned fixed capacity"));
        };
        let capacity = literal(*capacity);
        let buckets = array_length(self.builder, destination)?;
        let (target, data) =
            self.collection_destination(event, &array, &row, buckets, Destination::Virtual)?;
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let counts_ty = types::make_array1(
            uint.clone(),
            types::array_variant_composite(),
            Type::Constructed(outer.map_or(TypeName::SizePlaceholder, |n| TypeName::Size(n as usize)), vec![]),
            types::no_buffer(),
        );
        let (counts, counts_output) =
            self.collection_destination(event, &counts_ty, &uint, buckets, Destination::Virtual)?;
        let overflow = self.builder.new_place(uint.clone());
        self.builder.push_void_inst(InstKind::Alloca { result: overflow })?;
        store(self.builder, overflow, literal(0))?;
        serial_range(self.builder, buckets, |b, index| {
            let initial = ArrayPlace::Value(destination).read(b, index, &row)?;
            let target_row = target.at(b, index, &row)?;
            store(b, target_row, initial)?;
            let count = counts.at(b, index, &uint)?;
            store(b, count, literal(0))
        })?;
        let mut emit = |b: &mut FuncBuilder, coords: &[ValueRef]| {
            let mut items = Vec::with_capacity(sources.len());
            for (&source, axes) in sources.iter().zip(&axes) {
                items.push(read_coordinates(b, source, axes, coords)?);
            }
            let bound = params
                .iter()
                .map(|(sym, _)| *sym)
                .zip(items.into_iter().chain(captures.iter().copied()))
                .collect();
            let result = emit_region(
                src,
                body,
                b,
                bound,
                Destination::Virtual,
                None,
                self.arrays.as_deref_mut(),
                src.callback_storage(self.placement)?,
                Default::default(),
                Default::default(),
            )?
            .ok_or_else(|| invalid("bucket callback result"))?;
            let Type::Constructed(TypeName::Tuple(3), fields) = b.func().value_ref_type(result) else {
                return Err(invalid("bucket callback fields"));
            };
            let active = project_field(b, result, 0, &fields[0])?;
            guard_if(b, active, |b| {
                let key = project_field(b, result, 1, &fields[1])?;
                let key = integer_cast(b, key, &uint)?;
                mark_overflow(b, key, buckets, overflow)?;
                in_bounds(b, key, buckets, |b| {
                    let position = counts.read(b, key, &uint)?;
                    let next = b.push_inst(
                        InstKind::Op {
                            tag: OpTag::BinOp(BinaryOperator::Add),
                            operands: vec![position, literal(1)],
                        },
                        uint.clone(),
                    )?;
                    let count = counts.at(b, key, &uint)?;
                    store(b, count, next.into())?;
                    mark_overflow(b, position, capacity, overflow)?;
                    in_bounds(b, position, capacity, |b| {
                        let value = project_field(b, result, 2, &fields[2])?;
                        let row = target.at(b, key, &row)?;
                        let physical = b
                            .place_elem_ty(row)
                            .elem_type()
                            .ok_or_else(|| invalid("bucket storage element"))?
                            .clone();
                        let place = b.new_place(physical);
                        b.push_void_inst(InstKind::PlaceIndex {
                            place: row,
                            index: position,
                            result: place,
                        })?;
                        store(b, place, value)
                    })
                })
            })
        };
        // Temporary serial traversal until the graph selects a parallel bucket plan.
        traverse(self.builder, &sources, &axes, rank, &mut Vec::new(), &mut emit)?;
        let data = data.value(self.builder)?;
        let counts = counts_output.value(self.builder)?;
        let overflow = self.builder.push_inst(InstKind::Load { place: overflow }, uint)?.into();
        let values = vec![data, counts, overflow];
        let ty =
            types::tuple(values.iter().map(|value| self.builder.func().value_ref_type(*value)).collect());
        let result = self.builder.push_inst(
            InstKind::Op {
                tag: OpTag::Tuple,
                operands: values,
            },
            ty,
        )?;
        Output::Value(result.into()).deliver(to, self.builder)
    }
}

fn literal(n: u32) -> ValueRef {
    ValueRef::Const(ConstantValue::U32(n))
}

fn mark_overflow(
    builder: &mut FuncBuilder,
    index: ValueRef,
    bound: ValueRef,
    overflow: crate::ssa::types::PlaceId,
) -> Result<(), OptimizeError> {
    let too_far = builder.push_inst(
        InstKind::Op {
            tag: OpTag::BinOp(BinaryOperator::GreaterEqual),
            operands: vec![index, bound],
        },
        types::bool_type(),
    )?;
    guard_if(builder, too_far.into(), |b| store(b, overflow, literal(1)))
}

fn read_coordinates(
    builder: &mut FuncBuilder,
    mut value: ValueRef,
    axes: &[usize],
    coordinates: &[ValueRef],
) -> Result<ValueRef, OptimizeError> {
    for &axis in axes {
        let index = *coordinates.get(axis).ok_or_else(|| invalid("bucket coordinate"))?;
        let ty = builder.func().value_ref_type(value);
        let element = collection_element(&ty).ok_or_else(|| invalid("bucket input element"))?;
        value = ArrayPlace::Value(value).read(builder, index, &element)?;
    }
    Ok(value)
}

fn traverse(
    builder: &mut FuncBuilder,
    sources: &[ValueRef],
    axes: &[Vec<usize>],
    rank: usize,
    coordinates: &mut Vec<ValueRef>,
    emit: &mut impl FnMut(&mut FuncBuilder, &[ValueRef]) -> Result<(), OptimizeError>,
) -> Result<(), OptimizeError> {
    let axis = coordinates.len();
    if axis == rank {
        return emit(builder, coordinates);
    }
    let (source, prefix) = sources
        .iter()
        .zip(axes)
        .find_map(|(&source, axes)| {
            let position = axes.iter().position(|&n| n == axis)?;
            let prefix = &axes[..position];
            prefix.iter().all(|&n| n < axis).then_some((source, prefix))
        })
        .ok_or_else(|| invalid("bucket traversal axis"))?;
    let domain = read_coordinates(builder, source, prefix, coordinates)?;
    let length = array_length(builder, domain)?;
    serial_range(builder, length, |builder, index| {
        coordinates.push(index);
        let result = traverse(builder, sources, axes, rank, coordinates, emit);
        coordinates.pop();
        result
    })
}
