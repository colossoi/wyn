//! Workgroup-wide additive row folds using native subgroup prefixes.
use super::{
    ArrayPlace, Destination, Output, Values, collection_element, guard_if, in_bounds, invocation_value,
    scan_binary, serial_range, store, view, workgroup_bank,
};
use crate::builtins::{BuiltinId, catalog};
use crate::egglog::OptimizeError;
use crate::egglog::destinations::RowFold;
use crate::egglog::extract::invalid;
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{self, Type, TypeName};
use egglog_engine::TermId;

impl Values<'_, '_> {
    pub(super) fn subgroup_rows(
        &mut self,
        event: TermId,
        input: TermId,
        array: TermId,
        to: Destination,
        plan: RowFold,
    ) -> Result<Output, OptimizeError> {
        let ("Param", [_, input_type]) = self.src.app(input)? else {
            return Err(invalid("subgroup input parameter"));
        };
        let row_type =
            collection_element(&self.src.ty(*input_type)?).ok_or_else(|| invalid("subgroup input row"))?;
        let input = self.array_place(input)?;
        let array = self.src.ty(array)?;
        let result_type = collection_element(types::strip_existentials(&array))
            .ok_or_else(|| invalid("subgroup output element"))?;
        let binding = self
            .arrays
            .as_ref()
            .and_then(|arrays| arrays.outputs.get(&event))
            .copied()
            .ok_or_else(|| invalid("published subgroup destination"))?;
        let builder = &mut *self.builder;
        let out = view(builder, binding, &result_type, literal(plan.rows))?;
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let row = invocation_value(builder, catalog().known().workgroup_id, &uint)?;
        let length = literal(plan.columns);
        let row_place = input.at(builder, row, &row_type)?;
        let input = ArrayPlace::Local(row_place, length);
        let output = ArrayPlace::Value(out).at(builder, row, &result_type)?;
        let element = collection_element(&row_type).ok_or_else(|| invalid("subgroup input element"))?;
        let (lane, prefix) = prefix(builder, input, plan.width, length, &element)?;
        if plan.scan {
            in_bounds(builder, lane, length, |builder| {
                let dest = ArrayPlace::Local(output, length).at(builder, lane, &element)?;
                store(builder, dest, prefix)
            })?;
        } else {
            let last = scan_binary(
                builder,
                BinaryOperator::Equal,
                lane,
                literal(plan.columns - 1),
                &types::bool_type(),
            )?;
            guard_if(builder, last, |builder| store(builder, output, prefix))?;
        }
        Output::Value(out).deliver(to, builder)
    }
}

fn prefix(
    builder: &mut FuncBuilder,
    input: ArrayPlace,
    width: u32,
    length: ValueRef,
    element: &Type,
) -> Result<(ValueRef, ValueRef), OptimizeError> {
    let known = catalog().known();
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let group = intrinsic(builder, known.subgroup_id, vec![], &uint)?;
    let groups = intrinsic(builder, known.num_subgroups, vec![], &uint)?;
    let rank = intrinsic(builder, known.subgroup_exclusive_add, vec![literal(1)], &uint)?;
    let count = intrinsic(builder, known.subgroup_add, vec![literal(1)], &uint)?;
    let leader = scan_binary(
        builder,
        BinaryOperator::Equal,
        rank,
        literal(0),
        &types::bool_type(),
    )?;
    let counts = workgroup_bank(builder, &uint, width, 0)?;
    let first = group_prefix(builder, (group, groups), counts, leader, count, literal(0), &uint)?;
    // Native rank and the preceding groups give a contiguous logical order on
    // implementations that map local invocation IDs into subgroups differently.
    let lane = scan_binary(builder, BinaryOperator::Add, first, rank, &uint)?;
    let zero = match element {
        Type::Constructed(TypeName::Int(32), _) => ValueRef::Const(ConstantValue::I32(0)),
        Type::Constructed(TypeName::UInt(32), _) => literal(0),
        Type::Constructed(TypeName::Float(32), _) => ValueRef::Const(ConstantValue::F32(0)),
        _ => return Err(invalid("native subgroup scalar")),
    };
    let item = builder.new_place(element.clone());
    builder.push_void_inst(InstKind::Alloca { result: item })?;
    store(builder, item, zero)?;
    in_bounds(builder, lane, length, |builder| {
        let value = input.read(builder, lane, element)?;
        store(builder, item, value)
    })?;
    let value = builder.push_inst(InstKind::Load { place: item }, element.clone())?.into();
    let within = intrinsic(builder, known.subgroup_inclusive_add, vec![value], element)?;
    let total = intrinsic(builder, known.subgroup_add, vec![value], element)?;
    let sums = workgroup_bank(builder, element, width, 1)?;
    let before = group_prefix(builder, (group, groups), sums, leader, total, zero, element)?;
    Ok((
        lane,
        scan_binary(builder, BinaryOperator::Add, before, within, element)?,
    ))
}

fn group_prefix(
    builder: &mut FuncBuilder,
    (group, groups): (ValueRef, ValueRef),
    bank: ArrayPlace,
    leader: ValueRef,
    value: ValueRef,
    zero: ValueRef,
    element: &Type,
) -> Result<ValueRef, OptimizeError> {
    guard_if(builder, leader, |builder| {
        let dest = bank.at(builder, group, element)?;
        store(builder, dest, value)
    })?;
    builder.push_void_inst(InstKind::ControlBarrier)?;
    let acc = builder.new_place(element.clone());
    builder.push_void_inst(InstKind::Alloca { result: acc })?;
    store(builder, acc, zero)?;
    serial_range(builder, groups, |builder, index| {
        let before = scan_binary(builder, BinaryOperator::Less, index, group, &types::bool_type())?;
        guard_if(builder, before, |builder| {
            let previous = builder.push_inst(InstKind::Load { place: acc }, element.clone())?.into();
            let value = bank.read(builder, index, element)?;
            let sum = scan_binary(builder, BinaryOperator::Add, previous, value, element)?;
            store(builder, acc, sum)
        })
    })?;
    Ok(builder.push_inst(InstKind::Load { place: acc }, element.clone())?.into())
}

fn intrinsic(
    builder: &mut FuncBuilder,
    id: BuiltinId,
    operands: Vec<ValueRef>,
    ty: &Type,
) -> Result<ValueRef, OptimizeError> {
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::Intrinsic { id, overload_idx: 0 },
                operands,
            },
            ty.clone(),
        )?
        .into())
}

fn literal(n: u32) -> ValueRef {
    ValueRef::Const(ConstantValue::U32(n))
}
