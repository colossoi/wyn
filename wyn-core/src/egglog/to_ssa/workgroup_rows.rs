//! Lower row folds into workgroup-uniform traversals of the planned outer domain.
use super::{
    array_length, callback_body, collection_element, combine_reduction, cooperative_reduce, guard_if,
    index_range, invocation_value, scan_binary, scan_tiles, store, view, workgroup_geometry, ArrayPlace,
    Destination, Output, Values,
};
use crate::builtins::catalog;
use crate::egglog::destinations::WorkgroupRows;
use crate::egglog::extract::invalid;
use crate::egglog::OptimizeError;
use crate::op::BinaryOperator;
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{self, Type, TypeName};
use egglog_engine::TermId;

impl Values<'_, '_> {
    pub(super) fn workgroup_rows(
        &mut self,
        event: TermId,
        callback: TermId,
        input: TermId,
        array: TermId,
        to: Destination,
        plan: WorkgroupRows,
    ) -> Result<Output, OptimizeError> {
        let src = self.src;
        let (_, body) = callback_body(src, callback)?;
        let (events, _, _) = src.region_parts(body)?;
        let [fold] = events else {
            return Err(invalid("row fold region"));
        };
        let ("Eval", [_, op, operands, _]) = src.app(*fold)? else {
            return Err(invalid("row fold event"));
        };
        let ("Scan" | "Reduce", [combine]) = src.app(*op)? else {
            return Err(invalid("row fold operation"));
        };
        let [neutral, _] = src.vector(*operands)? else {
            return Err(invalid("row fold operands"));
        };
        let (params, combine) = callback_body(src, *combine)?;
        let [(_, element), _] = params.as_slice() else {
            return Err(invalid("row fold combiner"));
        };
        let neutral = self.value(*neutral)?;
        let input = self.value(input)?;
        let row = types::sized_array(plan.columns as usize, element.clone());
        let array = src.ty(array)?;
        let result = collection_element(types::strip_existentials(&array))
            .ok_or_else(|| invalid("row fold result element"))?;
        let Some(binding) = self.arrays.as_ref().and_then(|arrays| arrays.outputs.get(&event)).copied()
        else {
            return Err(invalid("row fold destination"));
        };
        let builder = &mut *self.builder;
        let rows = array_length(builder, input)?;
        let output = view(builder, binding, &result, rows)?;
        let (group, groups) = workgroup_geometry(builder, None)?;
        let cols = ValueRef::Const(ConstantValue::U32(plan.columns));
        let zero = ValueRef::Const(ConstantValue::U32(0));
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let lane = invocation_value(builder, catalog().known().local_id, &uint)?;
        let leader = scan_binary(builder, BinaryOperator::Equal, lane, zero, &types::bool_type())?;
        index_range(builder, rows, group, groups, |builder, index| {
            let input = ArrayPlace::Local(ArrayPlace::Value(input).at(builder, index, &row)?, cols);
            let place = ArrayPlace::Value(output).at(builder, index, &result)?;
            if plan.scan {
                scan_tiles(
                    builder,
                    plan.width,
                    zero,
                    cols,
                    |b, i| input.read(b, i, element),
                    ArrayPlace::Local(place, cols),
                    neutral,
                    element,
                    |b, a, c| combine_reduction(src, b, &params, combine, &[], a, c),
                )?;
            } else {
                let value = cooperative_reduce(
                    src,
                    builder,
                    plan.width,
                    input,
                    neutral,
                    zero,
                    cols,
                    &params,
                    combine,
                    &[],
                    None,
                )?;
                guard_if(builder, leader, |b| store(b, place, value))?;
                builder.push_void_inst(InstKind::ControlBarrier)?;
            }
            Ok(())
        })?;
        Output::Value(output).deliver(to, builder)
    }
}
