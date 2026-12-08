//! Scalar expressions and storage operations shared by entry and lane bodies.
use crate::builtins::catalog;
use crate::egglog::extract::{event_number, invalid, Decode};
use crate::egglog::region::Event;
use crate::egglog::OptimizeError;
use crate::flow::{BlockId, ControlHeader};
use crate::op::{BinaryOperator, OpTag, UnaryOperator};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::layout::storage_value_type;
use crate::ssa::types::{ConstantValue, InstKind, PlaceId, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{LookupMap, SymbolId};
use egglog_engine::{ast::Literal, Term, TermId};

pub(in crate::egglog) fn lower_region(
    src: &Decode<'_>,
    region: TermId,
    builder: &mut FuncBuilder,
    locals: &LookupMap<SymbolId, ValueRef>,
) -> Result<ValueRef, OptimizeError> {
    ScalarScope::new(locals.clone()).region(src, region, builder)
}

#[derive(Clone, Default)]
pub(super) struct ScalarScope {
    pub(super) locals: LookupMap<SymbolId, ValueRef>,
    pub(super) arrays: LookupMap<ValueRef, super::compute::ArrayView>,
    pub(super) results: LookupMap<i64, ValueRef>,
    calls: Vec<TermId>,
}

impl ScalarScope {
    pub(super) fn new(locals: LookupMap<SymbolId, ValueRef>) -> Self {
        Self {
            locals,
            ..Self::default()
        }
    }
    pub(super) fn bind_callback(
        &self,
        src: &Decode<'_>,
        b: &mut FuncBuilder,
        callback: TermId,
        args: &[ValueRef],
    ) -> Result<(ScalarScope, TermId), OptimizeError> {
        let (formals, body) = callback_body(src, callback)?;
        if args.len() != formals.len() {
            return Err(invalid("callback arity"));
        }
        let mut child = self.clone();
        if let ("Var", [symbol, _]) = src.app(callback)? {
            child.enter_call(*symbol)?;
        }
        child.locals.clear();
        for ((sym, ty), value) in formals.into_iter().zip(args.iter().copied()) {
            let value =
                if ty == types::bool_type() || matches!(ty, Type::Constructed(TypeName::Tuple(_), _)) {
                    storage_cast(b, value, &ty)?
                } else {
                    value
                };
            child.locals.insert(sym, value);
        }
        Ok((child, body))
    }

    /// Export the views that escape through the selected region's return fields.
    pub(super) fn result_views(
        &self,
        src: &Decode<'_>,
        term: TermId,
        value: ValueRef,
        b: &mut FuncBuilder,
        views: &mut Vec<super::compute::ArrayView>,
    ) -> Result<(), OptimizeError> {
        if let Some(view) = self.arrays.get(&value) {
            views.push(view.clone());
        } else if let Some(fields) = src.physical.returned_fields.get(&term) {
            let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), types) =
                b.func().value_ref_type(value)
            else {
                return Err(invalid("product return type"));
            };
            for (&i, &field) in fields {
                let ty = types.get(i).ok_or_else(|| invalid("return field index"))?;
                if !ty.is_array() && !src.physical.returned_fields.contains_key(&field) {
                    continue;
                }
                let value = project_field(b, value, i as u32, ty)?;
                self.result_views(src, field, value, b, views)?;
            }
        }
        Ok(())
    }

    fn array_intrinsic(
        &self,
        b: &mut FuncBuilder,
        id: crate::builtins::catalog::BuiltinId,
        args: &[ValueRef],
        ty: &mut Type,
    ) -> Result<Option<ValueRef>, OptimizeError> {
        let known = catalog().known();
        match args {
            [v] if id == known.length && self.arrays.contains_key(v) => {
                Ok(Some(integer_cast(b, self.arrays[v].width(), &types::i32())?))
            }
            [v] if id == known.scratch_annotation
                && b.func()
                    .value_ref_type(*v)
                    .array_variant()
                    .is_some_and(types::is_array_variant_composite) =>
            {
                Ok(Some(*v))
            }
            [v, _, _] if id == known.array_with || id == known.array_with_in_place => {
                *ty = b.func().value_ref_type(*v);
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    pub(super) fn enter_call(&mut self, symbol: TermId) -> Result<(), OptimizeError> {
        if self.calls.contains(&symbol) {
            return Err(OptimizeError::Unsupported("recursive shader call"));
        }
        self.calls.push(symbol);
        Ok(())
    }
    pub(super) fn value(
        &self,
        src: &Decode<'_>,
        id: TermId,
        b: &mut FuncBuilder,
    ) -> Result<ValueRef, OptimizeError> {
        scalar_value(src, id, b, self)
    }
    pub(super) fn operands(
        &self,
        src: &Decode<'_>,
        terms: TermId,
        b: &mut FuncBuilder,
    ) -> Result<Vec<ValueRef>, OptimizeError> {
        src.vector(terms)?.iter().map(|&term| self.value(src, term, b)).collect()
    }
    pub(super) fn region(
        &mut self,
        src: &Decode<'_>,
        region: TermId,
        builder: &mut FuncBuilder,
    ) -> Result<ValueRef, OptimizeError> {
        self.region_with_result(src, region, builder, |scope, event, b| scope.event(src, event, b))
    }

    pub(super) fn region_with_result(
        &mut self,
        src: &Decode<'_>,
        region: TermId,
        builder: &mut FuncBuilder,
        mut emit_result: impl FnMut(&mut Self, Event, &mut FuncBuilder) -> Result<ValueRef, OptimizeError>,
    ) -> Result<ValueRef, OptimizeError> {
        let schedule = src.schedule(region)?;
        let result_site = match src.app(schedule.result)? {
            ("Result", [id, slot]) if src.number(*slot)? == 0 => Some(*id),
            _ => None,
        };
        for &event in &schedule.events {
            let site = event_number(src.dag, event.id)?;
            let value =
                match src.physical.reused_partials.get(&site).and_then(|before| self.results.get(before)) {
                    Some(&value) => value,
                    None if Some(event.id) == result_site => emit_result(self, event, builder)?,
                    None => self.event(src, event, builder)?,
                };
            self.results.insert(site, value);
        }
        scalar_value(src, schedule.result, builder, self)
    }

    pub(super) fn event(
        &mut self,
        src: &Decode<'_>,
        event: Event,
        b: &mut FuncBuilder,
    ) -> Result<ValueRef, OptimizeError> {
        let [ty] = src.vector(event.types)? else {
            return Err(OptimizeError::Unsupported("scalar event arity"));
        };
        let mut ty = src.ty(*ty)?;
        let args = self.operands(src, event.args, b)?;
        let site = event_number(src.dag, event.id)?;
        let tag = match (src.app(event.op)?, args.as_slice()) {
            (("ApplyBinary", [op]), [_, _]) => {
                let ("Binary", [name]) = src.app(*op)? else {
                    return Err(invalid("binary operator"));
                };
                OpTag::BinOp(
                    BinaryOperator::try_from(src.text(*name)?).map_err(|_| invalid("binary operator"))?,
                )
            }
            (("Call", [callee]), _) => {
                if src.app(*callee)?.0 == "Var" {
                    let (mut child, body) = self.bind_callback(src, b, *callee, &args)?;
                    let result = child.region(src, body, b)?;
                    let mut views = Vec::new();
                    child.result_views(src, src.schedule(body)?.result, result, b, &mut views)?;
                    self.arrays.extend(views.into_iter().map(|v| (v.data, v)));
                    return Ok(result);
                }
                let ("Builtin", [_, id, overload]) = src.app(*callee)? else {
                    return Err(OptimizeError::Unsupported("scalar call target"));
                };
                let Some(def) = catalog().defs().get(src.usize(*id)?) else {
                    return Err(invalid("builtin"));
                };
                let known = catalog().known();
                if let Some(value) = self.array_intrinsic(b, def.id, &args, &mut ty)? {
                    return Ok(value);
                }
                if def.id == known.slice {
                    if let [base, lo, hi] = args.as_slice() {
                        let base_term = src.vector(event.args)?[0];
                        if let Some(shape) = super::compute::Shape::operand(src, self, b, base_term, *base)?
                        {
                            let view = shape.view(*base);
                            use egglog_engine::Read;
                            if src.graph.read(|db| db.contains("FullSliceSite", site))? {
                                return Ok(*base);
                            }
                            let delta = binary(b, BinaryOperator::Subtract, *hi, *lo, &types::i32())?;
                            let device = extent_u32(b, delta)?;
                            let width = super::compute::Dimension {
                                device,
                                capacity: src
                                    .physical
                                    .slice_capacities
                                    .get(&site)
                                    .ok_or_else(|| invalid("slice capacity"))?
                                    .resolve(&view.shape.outer().capacity),
                            };
                            let sub = view.slice(b, *lo, width)?;
                            let result = sub.data;
                            self.arrays.insert(result, sub);
                            return Ok(result);
                        }
                    }
                }
                OpTag::Intrinsic {
                    id: def.id,
                    overload_idx: src.usize(*overload)?,
                }
            }
            _ if src.physical.local_execution.contains(&(event.op, site)) => {
                return super::compute::emit_private(src, self, b, event.op, site, &ty)
            }
            (("IndexAt", []), [array, index]) => {
                if let Some(view) = self.arrays.get(array) {
                    if let Some(row) = view.row(b, *index)? {
                        let data = row.data;
                        self.arrays.insert(data, row);
                        return Ok(data);
                    }
                }
                return read_item(b, *array, *index, &ty);
            }
            (("ConvertTo", [_]), [value]) => return integer_cast(b, *value, &ty),
            (("Choose", [yes, no]), [cond]) => {
                let (then_target, else_target, merge) = selection(b, *cond)?;
                use super::compute::{Dimension, Shape};
                use crate::egglog::extract::JoinAxis;
                let axes = src.physical.branch_axes.get(&site);
                let mut emit = |block, region| -> Result<_, OptimizeError> {
                    b.switch_to_block_unchecked(block);
                    let mut scope = self.clone();
                    let value = scope.region(src, region, b)?;
                    let shape = if axes
                        .is_some_and(|xs| xs.values().any(|x| matches!(x, JoinAxis::ArmLengthsMaxCapacity)))
                    {
                        Shape::operand(src, &scope, b, src.schedule(region)?.result, value)?
                    } else {
                        None
                    };
                    let exit = b.current_block().ok_or_else(|| invalid("branch exit"))?;
                    Ok((exit, vec![value], shape))
                };
                let (yes_exit, mut yes_args, yes_shape) = emit(then_target, *yes)?;
                let (no_exit, mut no_args, no_shape) = emit(else_target, *no)?;
                let yes_ty = b.func().value_ref_type(yes_args[0]);
                if yes_ty == b.func().value_ref_type(no_args[0]) {
                    ty = yes_ty;
                }
                let result = b.add_block_param(merge, ty).into();
                if let Some(axes) = axes {
                    let mut dims = Vec::new();
                    for (&axis, recipe) in axes {
                        dims.push(match recipe {
                            JoinAxis::Constant(n) => Dimension::fixed(*n),
                            JoinAxis::ArmLengthsMaxCapacity => {
                                let argument = |shape: &Option<Shape>, args: &mut Vec<ValueRef>| {
                                    let dim = shape
                                        .as_ref()
                                        .and_then(|s| s.axes().get(axis))
                                        .ok_or_else(|| invalid("planned branch axis"))?;
                                    args.push(dim.device);
                                    Ok::<_, OptimizeError>(dim.capacity.clone())
                                };
                                let cap = argument(&yes_shape, &mut yes_args)?
                                    .zip(argument(&no_shape, &mut no_args)?);
                                let uint = Type::Constructed(TypeName::UInt(32), vec![]);
                                Dimension {
                                    device: b.add_block_param(merge, uint).into(),
                                    capacity: cap.map(|(a, b)| super::compute::max_capacity(a, b)),
                                }
                            }
                        });
                    }
                    self.arrays.insert(result, Shape::from_axes(dims)?.view(result));
                }
                for (exit, args) in [(yes_exit, yes_args), (no_exit, no_args)] {
                    b.switch_to_block_unchecked(exit);
                    b.terminate(Terminator::Branch { target: merge, args })?;
                }
                b.switch_to_block(merge)?;
                return Ok(result);
            }
            (("ForRange", [acc, index, body]), [init, bound]) => {
                let (symbol, ty) = src.binder(*index)?;
                let cond = LoopCondition::Bound(symbol, ty, *bound);
                return self.scalar_loop(src, b, site, *acc, *init, *body, cond);
            }
            (("WhileLoop", [acc, condition, body]), [init]) => {
                let cond = LoopCondition::Region(*condition);
                return self.scalar_loop(src, b, site, *acc, *init, *body, cond);
            }
            ((op, _), _) => {
                return Err(OptimizeError::Output(format!(
                    "unsupported scalar region operation {op}"
                )))
            }
        };
        Ok(b.push_evaluation(
            InstKind::Op { tag, operands: args },
            ty,
            src.spans.get(&event.id).copied(),
        )?
        .into())
    }

    fn loop_capacity(
        &self,
        src: &Decode<'_>,
        b: &mut FuncBuilder,
        initial: &super::compute::Shape,
        term: TermId,
    ) -> Result<crate::host::ScalarExpr, OptimizeError> {
        use crate::host::ScalarExpr;
        let capacity = |s: &super::compute::Shape, axis| {
            s.axes()
                .get(axis)
                .and_then(|d: &super::compute::Dimension| d.capacity.clone())
                .ok_or_else(|| invalid("loop axis capacity"))
        };
        match src.app(term)? {
            ("InitialAxisCapacity", [d]) => capacity(initial, src.usize(*d)?),
            ("ViewAxisCapacity", [a, d]) => {
                let value = self.value(src, *a, b)?;
                let view = self.arrays.get(&value).ok_or_else(|| invalid("loop capacity input"))?;
                capacity(&view.shape, src.usize(*d)?)
            }
            ("MaxAxisCapacity", [a, c]) => Ok(super::compute::max_capacity(
                self.loop_capacity(src, b, initial, *a)?,
                self.loop_capacity(src, b, initial, *c)?,
            )),
            ("I32", [n]) => Ok(ScalarExpr::U32(src.u32(*n)?)),
            _ => Err(invalid("planned loop capacity")),
        }
    }

    fn scalar_loop(
        &mut self,
        src: &Decode<'_>,
        b: &mut FuncBuilder,
        site: i64,
        binder: TermId,
        init: ValueRef,
        body: TermId,
        condition: LoopCondition,
    ) -> Result<ValueRef, OptimizeError> {
        let planned_initial = src
            .physical
            .loop_initial
            .get(&site)
            .map(|&operand| {
                super::compute::Shape::operand(src, self, b, operand, init)?
                    .ok_or_else(|| invalid("planned initial loop shape"))
            })
            .transpose()?;
        if matches!(condition,LoopCondition::Bound(_,_,ValueRef::Const(ConstantValue::I32(n))) if n<=0) {
            if let Some(shape) = planned_initial {
                self.arrays.insert(init, shape.view(init));
            }
            return Ok(init);
        }
        let header = b.create_block();
        let active = b.create_block();
        let continuing = b.create_block();
        let merge = b.create_block();
        let (acc, mut ty) = src.binder(binder)?;
        let init_ty = b.func().value_ref_type(init);
        if let (
            Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields),
            Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), initial),
            Some(indices),
        ) = (&mut ty, &init_ty, src.physical.loop_carry_fields.get(&site))
        {
            for &(i, n) in indices {
                let field = fields.get_mut(i).ok_or_else(|| invalid("loop carry field"))?;
                let actual = initial.get(i).ok_or_else(|| invalid("initial carry field"))?;
                let element = crate::egglog::collections::collection_element(actual)
                    .ok_or_else(|| invalid("array carry element"))?;
                *field = if actual.array_variant().is_some_and(types::is_array_variant_composite) {
                    actual.clone()
                } else {
                    types::sized_array(n, element)
                };
            }
        }
        if planned_initial.is_some()
            && init_ty.array_variant().is_some_and(|v| {
                types::is_array_variant_view(v)
                    || types::is_array_variant_bounded(v)
                    || (types::is_array_variant_composite(v)
                        && src.physical.invariant_axes.contains(&(site, 0)))
            })
        {
            ty = init_ty.clone();
        }
        let init = if matches!(&ty, Type::Constructed(TypeName::Tuple(_), _))
            && init_ty != ty
            && src.physical.loop_carry_fields.contains_key(&site)
        {
            storage_cast(b, init, &ty)?
        } else {
            init
        };
        let state = b.add_block_param(header, ty).into();
        let mut scope = self.clone();
        scope.locals.insert(acc, state);
        let mut initial = vec![init];
        let index = if let LoopCondition::Bound(symbol, ty, _) = &condition {
            if ty != &types::i32() {
                return Err(OptimizeError::Unsupported("non-i32 scalar range index"));
            }
            let value = b.add_block_param(header, ty.clone()).into();
            scope.locals.insert(*symbol, value);
            initial.push(ValueRef::Const(ConstantValue::I32(0)));
            Some(value)
        } else {
            None
        };
        let carried = if let Some(initial_shape) = planned_initial {
            let view = initial_shape
                .clone()
                .map_axes(|axis, mut d| {
                    if src.physical.invariant_axes.contains(&(site, axis)) {
                        return Ok(d);
                    }
                    let &bound = src
                        .physical
                        .loop_capacities
                        .get(&(site, axis))
                        .ok_or(OptimizeError::Unsupported("unbounded loop-carried axis"))?;
                    d.capacity = Some(self.loop_capacity(src, b, &initial_shape, bound)?);
                    initial.push(d.device);
                    d.device =
                        b.add_block_param(header, Type::Constructed(TypeName::UInt(32), vec![])).into();
                    Ok(d)
                })?
                .view(state);
            scope.arrays.insert(state, view.clone());
            Some(view)
        } else {
            None
        };
        b.terminate(Terminator::Branch {
            target: header,
            args: initial,
        })?;
        b.switch_to_block(header)?;
        b.set_control_header(
            header,
            ControlHeader::Loop {
                merge,
                continue_block: continuing,
            },
        );
        let cond = match (condition, index) {
            (LoopCondition::Bound(_, _, bound), Some(i)) => {
                binary(b, BinaryOperator::Less, i, bound, &types::bool_type())?
            }
            (LoopCondition::Region(region), None) => {
                let cond = scope.region(src, region, b)?;
                // The condition dominates the loop exit, including on a zero-trip loop.
                self.results.clone_from(&scope.results);
                cond
            }
            _ => return Err(invalid("scalar loop condition")),
        };
        branch_if(b, cond, active, merge)?;
        b.switch_to_block(active)?;
        let next = scope.region(src, body, b)?;
        b.terminate(Terminator::Branch {
            target: continuing,
            args: vec![],
        })?;
        b.switch_to_block(continuing)?;
        let mut back = vec![next];
        if let Some(i) = index {
            let one = ValueRef::Const(ConstantValue::I32(1));
            back.push(binary(b, BinaryOperator::Add, i, one, &types::i32())?);
        }
        if let Some(v) = carried {
            let changing =
                (0..v.shape.rank()).filter(|&axis| !src.physical.invariant_axes.contains(&(site, axis)));
            if changing.clone().next().is_some() {
                let shape =
                    super::compute::Shape::operand(src, &scope, b, src.schedule(body)?.result, next)?
                        .ok_or_else(|| invalid("loop result view"))?;
                for axis in changing {
                    back.push(shape.axes().get(axis).ok_or_else(|| invalid("planned loop axis"))?.device);
                }
            }
            self.arrays.insert(state, v);
        }
        b.terminate(Terminator::Branch {
            target: header,
            args: back,
        })?;
        b.switch_to_block(merge)?;
        Ok(state)
    }
}

enum LoopCondition {
    Bound(SymbolId, Type, ValueRef),
    Region(TermId),
}

fn scalar_value(
    src: &Decode<'_>,
    id: TermId,
    builder: &mut FuncBuilder,
    scope: &ScalarScope,
) -> Result<ValueRef, OptimizeError> {
    let (inst, ty) = match src.app(id)? {
        ("Param", [sym, _]) => {
            let Some(&value) = scope.locals.get(&src.symbol(*sym)?) else {
                return Err(invalid("bound value"));
            };
            return Ok(value);
        }
        ("Result", [site, slot]) if src.number(*slot)? == 0 => {
            let Some(&value) = scope.results.get(&event_number(src.dag, *site)?) else {
                return Err(invalid("scheduled scalar result"));
            };
            return Ok(value);
        }
        ("If", [c, a, b]) => {
            let cond = scalar_value(src, *c, builder, scope)?;
            let yes = scalar_value(src, *a, builder, scope)?;
            let no = scalar_value(src, *b, builder, scope)?;
            (
                InstKind::select(no, yes, cond),
                builder.func().value_ref_type(yes),
            )
        }
        ("TupleProj", [ty, tuple, i]) => {
            let base = scalar_value(src, *tuple, builder, scope)?;
            let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) =
                builder.func().value_ref_type(base)
            else {
                return project_field(builder, base, src.u32(*i)?, &src.ty(*ty)?);
            };
            let i = src.u32(*i)?;
            let Some(ty) = fields.get(i as usize) else {
                return Err(invalid("product field index"));
            };
            return project_field(builder, base, i, ty);
        }
        ("Intrinsic", [ty, id, overload, args]) => {
            let Some(def) = catalog().defs().get(src.usize(*id)?) else {
                return Err(invalid("scalar intrinsic"));
            };
            let operands: Vec<_> = scope.operands(src, *args, builder)?;
            let mut ty = src.ty(*ty)?;
            if let Some(v) = scope.array_intrinsic(builder, def.id, &operands, &mut ty)? {
                return Ok(v);
            }
            (
                InstKind::Op {
                    tag: OpTag::Intrinsic {
                        id: def.id,
                        overload_idx: src.usize(*overload)?,
                    },
                    operands,
                },
                ty,
            )
        }
        ("I32", [n]) => {
            return Ok(ValueRef::Const(ConstantValue::I32(
                i32::try_from(src.number(*n)?).map_err(|_| invalid("i32 literal"))?,
            )));
        }
        ("IntLit", [ty, n]) if src.ty(*ty)? == Type::Constructed(TypeName::UInt(32), vec![]) => {
            let n = src.text(*n)?.parse().map_err(|_| invalid("u32 literal"))?;
            return Ok(ValueRef::Const(ConstantValue::U32(n)));
        }
        ("IntLit", [ty, text]) => {
            let ty = src.ty(*ty)?;
            let text = src.text(*text)?.to_owned();
            let tag = match ty {
                Type::Constructed(TypeName::Int(_), _) => OpTag::Int(text),
                Type::Constructed(TypeName::UInt(_), _) => OpTag::Uint(text),
                _ => return Err(invalid("integer literal type")),
            };
            (
                InstKind::Op {
                    tag,
                    operands: vec![],
                },
                ty,
            )
        }
        ("BoolLit", [b]) => {
            let Term::Lit(Literal::Bool(b)) = src.dag.get(*b) else {
                return Err(invalid("bool literal"));
            };
            return Ok(ValueRef::Const(ConstantValue::Bool(*b)));
        }
        ("F32", [n]) => {
            return Ok(ValueRef::Const(ConstantValue::from_f32(f32::from_bits(
                src.u32(*n)?,
            ))));
        }
        ("FloatLit", [ty, bits]) => {
            let value = f32::from_bits(src.u32(*bits)?);
            (
                InstKind::Op {
                    tag: OpTag::Float(value.to_string()),
                    operands: vec![],
                },
                src.ty(*ty)?,
            )
        }
        (op @ ("Eq" | "Add" | "Sub" | "Mul"), [ty, a, b]) => (
            InstKind::Op {
                tag: OpTag::BinOp(match op {
                    "Eq" => BinaryOperator::Equal,
                    "Add" => BinaryOperator::Add,
                    "Sub" => BinaryOperator::Subtract,
                    _ => BinaryOperator::Multiply,
                }),
                operands: vec![
                    scalar_value(src, *a, builder, scope)?,
                    scalar_value(src, *b, builder, scope)?,
                ],
            },
            src.ty(*ty)?,
        ),
        ("BinaryValue", [ty, op, a, b]) => {
            let ("Binary", [name]) = src.app(*op)? else {
                return Err(invalid("binary operator"));
            };
            let op = BinaryOperator::try_from(src.text(*name)?).map_err(|_| invalid("binary operator"))?;
            (
                InstKind::Op {
                    tag: OpTag::BinOp(op),
                    operands: vec![
                        scalar_value(src, *a, builder, scope)?,
                        scalar_value(src, *b, builder, scope)?,
                    ],
                },
                src.ty(*ty)?,
            )
        }
        ("UnaryValue", [ty, op, a]) => {
            let ("Unary", [name]) = src.app(*op)? else {
                return Err(invalid("unary operator"));
            };
            let op = UnaryOperator::try_from(src.text(*name)?).map_err(|_| invalid("unary operator"))?;
            (
                InstKind::Op {
                    tag: OpTag::UnaryOp(op),
                    operands: vec![scalar_value(src, *a, builder, scope)?],
                },
                src.ty(*ty)?,
            )
        }
        ("Tuple", [ty, fields]) => {
            let operands: Vec<_> = scope.operands(src, *fields, builder)?;
            let mut ty = src.ty(*ty)?;
            if let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) = &mut ty {
                *fields = operands.iter().map(|v| builder.func().value_ref_type(*v)).collect();
            }
            (
                InstKind::Op {
                    tag: OpTag::Tuple,
                    operands,
                },
                ty,
            )
        }
        ("ArrayLit", [ty, fields]) => {
            let values = scope.operands(src, *fields, builder)?;
            let ty = src.ty(*ty)?;
            let element = values
                .first()
                .map(|v| builder.func().value_ref_type(*v))
                .or_else(|| ty.elem_type().cloned())
                .ok_or_else(|| invalid("literal element"))?;
            (
                InstKind::Op {
                    tag: OpTag::ArrayLit,
                    operands: values,
                },
                types::sized_array(src.vector(*fields)?.len(), element),
            )
        }
        ("RangeValue", [ty, args]) => {
            let args = scope.operands(src, *args, builder)?;
            (
                InstKind::Op {
                    tag: OpTag::ArrayRange {
                        has_step: args.len() == 3,
                    },
                    operands: args,
                },
                src.ty(*ty)?,
            )
        }
        ("VecLit", [ty, fields]) => {
            let operands = scope.operands(src, *fields, builder)?;
            (
                InstKind::Op {
                    tag: OpTag::Vector,
                    operands,
                },
                src.ty(*ty)?,
            )
        }
        _ => {
            return Err(OptimizeError::Unsupported(
                "scalar expression in an extracted region",
            ))
        }
    };
    Ok(builder.push_inst_with_span(inst, ty, src.spans.get(&id).copied())?.into())
}

pub(super) fn element_place(
    builder: &mut FuncBuilder,
    view: ValueRef,
    index: ValueRef,
) -> Result<PlaceId, OptimizeError> {
    let element = builder
        .func()
        .value_ref_type(view)
        .elem_type()
        .cloned()
        .ok_or_else(|| invalid("storage view element"))?;
    let result = builder.new_place(element);
    builder.push_void_inst(InstKind::ViewIndex { view, index, result })?;
    Ok(result)
}
pub(super) fn read_element(
    builder: &mut FuncBuilder,
    view: ValueRef,
    index: ValueRef,
    logical: &Type,
) -> Result<ValueRef, OptimizeError> {
    let place = element_place(builder, view, index)?;
    let ty = builder.place_elem_ty(place).clone();
    let value = builder.push_inst(InstKind::Load { place }, ty)?.into();
    storage_cast(builder, value, logical)
}
pub(super) fn callback_body(
    src: &Decode<'_>,
    callback: TermId,
) -> Result<(Vec<(SymbolId, Type)>, TermId), OptimizeError> {
    match src.app(callback)? {
        ("Var", [sym, _]) => {
            let Some(&definition) = src.definitions.get(sym) else {
                return Err(invalid("callback definition"));
            };
            src.function_body(definition)
        }
        ("Lambda", [_, binders, body]) => Ok((
            src.vector(*binders)?.iter().map(|b| src.binder(*b)).collect::<Result<Vec<_>, _>>()?,
            *body,
        )),
        _ => Err(invalid("collection callback")),
    }
}

pub(super) fn store(
    builder: &mut FuncBuilder,
    place: PlaceId,
    value: ValueRef,
) -> Result<(), OptimizeError> {
    let ty = builder.place_elem_ty(place).clone();
    let value = storage_cast(builder, value, &ty)?;
    builder.push_void_inst(InstKind::Store { place, value })?;
    Ok(())
}

pub(super) fn storage_cast(
    builder: &mut FuncBuilder,
    value: ValueRef,
    target: &Type,
) -> Result<ValueRef, OptimizeError> {
    let ty = builder.func().value_ref_type(value);
    if &ty == target || (target.is_array() && ty == storage_value_type(target)) {
        return Ok(value);
    }
    if let (Type::Constructed(TypeName::Tuple(_), fields), Type::Constructed(TypeName::Tuple(_), targets)) =
        (&ty, target)
    {
        if fields.len() != targets.len() {
            return Err(invalid("tuple storage arity"));
        }
        let mut values = Vec::new();
        for (i, (from, to)) in fields.iter().zip(targets).enumerate() {
            let field = project_field(builder, value, i as u32, from)?;
            values.push(storage_cast(builder, field, to)?);
        }
        return tuple(builder, values, target.clone());
    }
    if target.array_variant().is_some_and(types::is_array_variant_composite)
        && ty
            .array_variant()
            .is_some_and(|v| types::is_array_variant_virtual(v) || types::is_array_variant_view(v))
        && ty.array_size() == target.array_size()
    {
        if let Some(n) = crate::egglog::collections::fixed_collection_size(target) {
            let elem = crate::egglog::collections::collection_element(target)
                .ok_or_else(|| invalid("materialized array element"))?;
            let width = u32::try_from(n).map_err(|_| invalid("materialized array length"))?;
            return super::compute::build_private(
                builder,
                n,
                &elem,
                ValueRef::Const(ConstantValue::U32(width)),
                false,
                |b, i| read_item(b, value, i, &elem),
            );
        }
    }
    let bool_ty = types::bool_type();
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let zero = ValueRef::Const(ConstantValue::U32(0));
    if ty == bool_ty && *target == uint {
        return Ok(builder
            .push_inst(
                InstKind::select(zero, ValueRef::Const(ConstantValue::U32(1)), value),
                uint,
            )?
            .into());
    }
    if ty == uint && *target == bool_ty {
        return binary(builder, BinaryOperator::NotEqual, value, zero, &bool_ty);
    }
    Err(OptimizeError::Output(format!(
        "cannot convert storage value {ty} to {target}"
    )))
}

pub(super) fn serial_range(
    builder: &mut FuncBuilder,
    length: ValueRef,
    emit: impl FnOnce(&mut FuncBuilder, ValueRef) -> Result<(), OptimizeError>,
) -> Result<(), OptimizeError> {
    let zero = ValueRef::Const(ConstantValue::U32(0));
    let one = ValueRef::Const(ConstantValue::U32(1));
    if length == ValueRef::Const(ConstantValue::U32(0)) {
        return Ok(());
    }
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let header = builder.create_block();
    let body = builder.create_block();
    let continuing = builder.create_block();
    let end = builder.create_block();
    let index = builder.add_block_param(header, uint.clone()).into();
    builder.terminate(Terminator::Branch {
        target: header,
        args: vec![zero],
    })?;
    builder.switch_to_block(header)?;
    builder.set_control_header(
        header,
        ControlHeader::Loop {
            merge: end,
            continue_block: continuing,
        },
    );
    let cond = binary(builder, BinaryOperator::Less, index, length, &types::bool_type())?;
    branch_if(builder, cond, body, end)?;
    builder.switch_to_block(body)?;
    emit(builder, index)?;
    builder.terminate(Terminator::Branch {
        target: continuing,
        args: vec![],
    })?;
    builder.switch_to_block(continuing)?;
    let next = binary(builder, BinaryOperator::Add, index, one, &uint)?;
    builder.terminate(Terminator::Branch {
        target: header,
        args: vec![next],
    })?;
    builder.switch_to_block(end)?;
    Ok(())
}

pub(super) fn selection(
    b: &mut FuncBuilder,
    cond: ValueRef,
) -> Result<(BlockId, BlockId, BlockId), OptimizeError> {
    let header = b.current_block().ok_or_else(|| invalid("branch header"))?;
    let yes = b.create_block();
    let no = b.create_block();
    let merge = b.create_block();
    b.set_control_header(header, ControlHeader::Selection { merge });
    branch_if(b, cond, yes, no)?;
    Ok((yes, no, merge))
}
fn branch_if(
    b: &mut FuncBuilder,
    cond: ValueRef,
    then_target: BlockId,
    else_target: BlockId,
) -> Result<(), OptimizeError> {
    b.terminate(Terminator::CondBranch {
        cond,
        then_target,
        else_target,
        then_args: vec![],
        else_args: vec![],
    })?;
    Ok(())
}

pub(super) fn guard_if(
    builder: &mut FuncBuilder,
    cond: ValueRef,
    emit: impl FnOnce(&mut FuncBuilder) -> Result<(), OptimizeError>,
) -> Result<(), OptimizeError> {
    let header = builder.current_block().ok_or_else(|| invalid("indexed update block"))?;
    let update = builder.create_block();
    let done = builder.create_block();
    builder.set_control_header(header, ControlHeader::Selection { merge: done });
    branch_if(builder, cond, update, done)?;
    builder.switch_to_block(update)?;
    emit(builder)?;
    builder.terminate(Terminator::Branch {
        target: done,
        args: vec![],
    })?;
    builder.switch_to_block(done)?;
    Ok(())
}

pub(super) fn extent_u32(b: &mut FuncBuilder, mut value: ValueRef) -> Result<ValueRef, OptimizeError> {
    if b.func().value_ref_type(value) == types::i32() {
        let zero = ValueRef::Const(ConstantValue::I32(0));
        let positive = binary(b, BinaryOperator::Greater, value, zero, &types::bool_type())?;
        value = b.push_inst(InstKind::select(zero, value, positive), types::i32())?.into();
    }
    integer_cast(b, value, &Type::Constructed(TypeName::UInt(32), vec![]))
}

pub(super) fn integer_cast(
    builder: &mut FuncBuilder,
    value: ValueRef,
    ty: &Type,
) -> Result<ValueRef, OptimizeError> {
    let actual = builder.func().value_ref_type(value);
    if &actual == ty {
        return Ok(value);
    }
    match (value, ty) {
        (ValueRef::Const(ConstantValue::I32(n)), Type::Constructed(TypeName::UInt(32), _)) => {
            return Ok(ValueRef::Const(ConstantValue::U32(n as u32)));
        }
        (ValueRef::Const(ConstantValue::U32(n)), Type::Constructed(TypeName::Int(32), _)) => {
            return Ok(ValueRef::Const(ConstantValue::I32(n as i32)));
        }
        _ => {}
    }
    let (Type::Constructed(from, _), Type::Constructed(to, _)) = (&actual, ty) else {
        return Err(invalid("integer conversion"));
    };
    let id = catalog().conversion(to, from).ok_or_else(|| invalid("integer conversion"))?;
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::Intrinsic { id, overload_idx: 0 },
                operands: vec![value],
            },
            ty.clone(),
        )?
        .into())
}

pub(super) fn tuple(
    b: &mut FuncBuilder,
    operands: Vec<ValueRef>,
    ty: Type,
) -> Result<ValueRef, OptimizeError> {
    Ok(b.push_inst(
        InstKind::Op {
            tag: OpTag::Tuple,
            operands,
        },
        ty,
    )?
    .into())
}

pub(super) fn pack(b: &mut FuncBuilder, values: Vec<ValueRef>) -> Result<ValueRef, OptimizeError> {
    if let [value] = values.as_slice() {
        return Ok(*value);
    }
    let ty = types::tuple(values.iter().map(|v| b.func().value_ref_type(*v)).collect());
    tuple(b, values, ty)
}

pub(super) fn project_field(
    builder: &mut FuncBuilder,
    value: ValueRef,
    index: u32,
    ty: &Type,
) -> Result<ValueRef, OptimizeError> {
    // Keep layout metadata attached to the original field of a constructed product.
    let func = builder.func();
    if let Some(def) = value.as_ssa().and_then(|v| func.inst_of_value(v)) {
        if let InstKind::Op {
            tag: OpTag::Tuple,
            operands,
        } = &func.insts[def].data
        {
            if let Some(&field) = operands.get(index as usize) {
                if &func.value_ref_type(field) == ty {
                    return Ok(field);
                }
            }
        }
    }
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::Project { index },
                operands: vec![value],
            },
            ty.clone(),
        )?
        .into())
}

pub(super) fn array_length(builder: &mut FuncBuilder, value: ValueRef) -> Result<ValueRef, OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    if let Some(length) = builder.recorded_length(value) {
        return integer_cast(builder, length, &uint);
    }
    let ty = builder.func().value_ref_type(value);
    if ty.array_variant().is_some_and(types::is_array_variant_bounded) {
        let len = project_field(builder, value, 1, &types::i32())?;
        return integer_cast(builder, len, &uint);
    }
    if let Some(fields) = types::as_soa_tuple(&ty) {
        let field = project_field(builder, value, 0, &fields[0])?;
        return array_length(builder, field);
    }
    if ty.array_variant().is_some_and(types::is_array_variant_virtual) {
        let Some(element) = ty.elem_type() else {
            return Err(invalid("range element"));
        };
        let len = builder.push_inst(
            InstKind::Op {
                tag: OpTag::Project { index: 2 },
                operands: vec![value],
            },
            element.clone(),
        )?;
        return integer_cast(builder, len.into(), &uint);
    }
    if ty.array_variant().is_some_and(types::is_array_variant_view) {
        return Ok(builder
            .push_inst(
                InstKind::Op {
                    tag: OpTag::StorageViewLen,
                    operands: vec![value],
                },
                uint,
            )?
            .into());
    }
    if matches!(
        ty.array_variant(),
        Some(Type::Constructed(TypeName::ArrayVariantComposite, _))
    ) {
        let len = builder.push_inst(
            InstKind::Op {
                tag: OpTag::Intrinsic {
                    id: catalog().known().length,
                    overload_idx: 0,
                },
                operands: vec![value],
            },
            types::i32(),
        )?;
        return integer_cast(builder, len.into(), &uint);
    }
    Err(invalid("collection length"))
}

pub(super) fn binary(
    builder: &mut FuncBuilder,
    op: BinaryOperator,
    left: ValueRef,
    right: ValueRef,
    ty: &Type,
) -> Result<ValueRef, OptimizeError> {
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::BinOp(op),
                operands: vec![left, right],
            },
            ty.clone(),
        )?
        .into())
}
pub(super) fn read_item(
    b: &mut FuncBuilder,
    value: ValueRef,
    index: ValueRef,
    ty: &Type,
) -> Result<ValueRef, OptimizeError> {
    let array = b.func().value_ref_type(value);
    if let Some(fields) = types::as_soa_tuple(&array) {
        let Type::Constructed(TypeName::Tuple(_), items) = ty else {
            return Err(invalid("zipped row"));
        };
        let mut values = Vec::new();
        for (i, (field, item)) in fields.iter().zip(items).enumerate() {
            let xs = project_field(b, value, i as u32, field)?;
            values.push(read_item(b, xs, index, item)?);
        }
        return tuple(b, values, ty.clone());
    }
    if array.array_variant().is_some_and(types::is_array_variant_view) {
        return read_element(b, value, index, ty);
    }
    let ty = if ty.is_array() && array.array_variant().is_some_and(types::is_array_variant_composite) {
        array.elem_type().filter(|elem| elem.is_array()).unwrap_or(ty)
    } else {
        ty
    };
    let index = if array.array_variant().is_some_and(types::is_array_variant_virtual) {
        integer_cast(b, index, ty)?
    } else {
        index
    };
    Ok(b.push_inst(
        InstKind::Op {
            tag: OpTag::Index,
            operands: vec![value, index],
        },
        ty.clone(),
    )?
    .into())
}
