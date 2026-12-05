//! Emit the graph's indexed reduction and range scatter plans.
use super::{
    callback_body, clamp_range_length, combine_reduction, grid_stride, in_bounds, index_range,
    integer_cast, invalid, invocation_value, lower_region, project_field, store, view, ArrayPlace,
    Destination, Output, ReductionMap, Values,
};
use crate::builtins::catalog;
use crate::egglog::destinations::AtomicIndexed;
use crate::egglog::region::Event;
use crate::egglog::OptimizeError;
use crate::flow::ControlHeader;
use crate::op::OpTag;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{AtomicOp, ConstantValue, InstKind, PlaceId, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use egglog_engine::TermId;

impl Values<'_, '_> {
    pub(super) fn bind_index_mapper(&mut self, event: &Event) -> Result<(), OptimizeError> {
        let ("Map", [callbacks]) = self.src.app(event.op)? else {
            return Err(invalid("planned index map"));
        };
        let [callback] = self.src.vector(*callbacks)? else {
            return Err(invalid("planned index callback"));
        };
        let (params, body) = callback_body(self.src, *callback)?;
        let Some(arrays) = self.arrays.as_deref_mut() else {
            return Err(invalid("indexed map outside compute"));
        };
        arrays.reduction_map = Some(ReductionMap {
            params,
            body,
            captures: Vec::new(),
        });
        Ok(())
    }

    pub(super) fn range_scatter(
        &mut self,
        destination: TermId,
        range: TermId,
        capacity: u32,
        width: u32,
        ty: Type,
    ) -> Result<Output, OptimizeError> {
        let src = self.src;
        let ("RangeValue", [_, args]) = src.app(range)? else {
            return Err(invalid("planned scatter range"));
        };
        let [_, count] = src.vector(*args)? else {
            return Err(invalid("planned scatter count"));
        };
        let count = self.value(*count)?;
        let dest = self.value(destination)?;
        let Some(mapper) = self.arrays.as_ref().and_then(|arrays| arrays.reduction_map.as_ref()) else {
            return Err(invalid("scatter value mapper"));
        };
        let [(parameter, _)] = mapper.params.as_slice() else {
            return Err(invalid("scatter map parameter"));
        };
        let element =
            types::strip_existentials(&ty).elem_type().ok_or_else(|| invalid("scatter element"))?;
        let length = clamp_range_length(self.builder, count)?;
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let length = integer_cast(self.builder, length, &uint)?;
        grid_stride(self.builder, length, None, width, |builder, lane| {
            in_bounds(builder, lane, literal(capacity), |builder| {
                let index = integer_cast(builder, lane, &types::i32())?;
                let locals = [(*parameter, index)].into_iter().collect();
                let value = lower_region(src, mapper.body, builder, locals, Destination::Virtual, None)?
                    .ok_or_else(|| invalid("scatter mapped value"))?;
                let place = ArrayPlace::Value(dest).at(builder, lane, element)?;
                store(builder, place, value)
            })
        })?;
        Ok(Output::Value(dest))
    }

    pub(super) fn atomic_indexed(
        &mut self,
        event: TermId,
        callback: TermId,
        initial: TermId,
        items: TermId,
        plan: AtomicIndexed,
    ) -> Result<Output, OptimizeError> {
        let initial = ArrayPlace::Value(self.value(initial)?);
        let items = ArrayPlace::Value(self.value(items)?);
        let Some(arrays) = self.arrays.as_ref() else {
            return Err(invalid("indexed storage plan"));
        };
        let Some(&binding) = arrays.outputs.get(&event) else {
            return Err(invalid("indexed result binding"));
        };
        let Some(mapper) = arrays.reduction_map.as_ref() else {
            return Err(invalid("indexed lane mapper"));
        };
        let [(map_parameter, _)] = mapper.params.as_slice() else {
            return Err(invalid("indexed lane mapper parameter"));
        };
        let src = self.src;
        let element = types::i32();
        let capacity = literal(plan.buckets);
        let out = view(self.builder, binding, &element, capacity)?;
        let target = ArrayPlace::Value(out);
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let Some(cast) = catalog().conversion(&TypeName::UInt(32), &TypeName::Int(32)) else {
            return Err(invalid("indexed lane cast"));
        };
        let lane = invocation_value(self.builder, catalog().known().local_id, &uint)?;
        let stride = literal(plan.width);
        index_range(self.builder, capacity, lane, stride, |builder, i| {
            let value = initial.read(builder, i, &element)?;
            let place = target.at(builder, i, &element)?;
            builder.push_void_inst(InstKind::Store { place, value })?;
            Ok(())
        })?;
        self.builder.push_void_inst(InstKind::StorageBarrier)?;
        let (params, body) = callback_body(self.src, callback)?;
        index_range(self.builder, literal(plan.count), lane, stride, |builder, i| {
            let item = items.read(builder, i, &element)?;
            let locals = [(*map_parameter, item)].into_iter().collect();
            let Some(index) = lower_region(src, mapper.body, builder, locals, Destination::Virtual, None)?
            else {
                return Err(invalid("indexed lane index"));
            };
            let index = builder
                .push_inst(
                    InstKind::Op {
                        tag: OpTag::Intrinsic {
                            id: cast,
                            overload_idx: 0,
                        },
                        operands: vec![index],
                    },
                    uint.clone(),
                )?
                .into();
            in_bounds(builder, index, capacity, |builder| {
                let place = target.at(builder, index, &element)?;
                if plan.op == AtomicOp::CompareExchange {
                    retry_atomic(builder, place, &element, |builder, previous| {
                        combine_reduction(src, builder, &params, body, &[], previous, item)
                    })?;
                } else {
                    builder.push_inst(
                        InstKind::Atomic {
                            place,
                            op: plan.op,
                            values: vec![item],
                        },
                        element.clone(),
                    )?;
                }
                Ok(())
            })
        })?;
        Ok(Output::Value(out))
    }
}

fn retry_atomic(
    builder: &mut FuncBuilder,
    place: PlaceId,
    element: &Type,
    replace: impl FnOnce(&mut FuncBuilder, ValueRef) -> Result<ValueRef, OptimizeError>,
) -> Result<(), OptimizeError> {
    let initial = builder
        .push_inst(
            InstKind::Atomic {
                place,
                op: AtomicOp::Load,
                values: vec![],
            },
            element.clone(),
        )?
        .into();
    let header = builder.create_block();
    let retry = builder.create_block();
    let done = builder.create_block();
    let previous = builder.add_block_param(header, element.clone()).into();
    builder.terminate(Terminator::Branch {
        target: header,
        args: vec![initial],
    })?;
    builder.switch_to_block(header)?;
    builder.set_control_header(
        header,
        ControlHeader::Loop {
            merge: done,
            continue_block: retry,
        },
    );
    let replacement = replace(builder, previous)?;
    let boolean = types::bool_type();
    let ty = types::tuple(vec![element.clone(), boolean.clone()]);
    let exchanged = builder
        .push_inst(
            InstKind::Atomic {
                place,
                op: AtomicOp::CompareExchange,
                values: vec![previous, replacement],
            },
            ty,
        )?
        .into();
    let observed = project_field(builder, exchanged, 0, element)?;
    let success = project_field(builder, exchanged, 1, &boolean)?;
    builder.terminate(Terminator::CondBranch {
        cond: success,
        then_target: done,
        then_args: vec![],
        else_target: retry,
        else_args: vec![],
    })?;
    builder.switch_to_block(retry)?;
    builder.terminate(Terminator::Branch {
        target: header,
        args: vec![observed],
    })?;
    builder.switch_to_block(done)?;
    Ok(())
}

fn literal(n: u32) -> ValueRef {
    ValueRef::Const(ConstantValue::U32(n))
}
