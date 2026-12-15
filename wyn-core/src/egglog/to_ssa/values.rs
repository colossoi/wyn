//! Scalar expressions and storage operations shared by entry and lane bodies.
use crate::builtins::catalog;
use crate::egglog::extract::{event_number, invalid, Decode};
use crate::egglog::region::Event;
use crate::egglog::OptimizeError;
use crate::op::{BinaryOperator, OpTag, UnaryOperator};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{LookupMap, SymbolId};
use egglog_engine::{ast::Literal, Term, TermId};

pub(super) type Results = smallvec::SmallVec<[ValueRef; 2]>;
type EventEmitter<'a> =
    dyn Fn(&mut ScalarScope, TermId, Event, &mut FuncBuilder) -> Result<Results, OptimizeError> + 'a;

#[derive(Clone, Default)]
pub(in crate::egglog) struct ScalarScope<'a> {
    pub(super) emit_event: Option<&'a EventEmitter<'a>>,
    pub(super) locals: LookupMap<SymbolId, ValueRef>,
    pub(super) arrays: LookupMap<ValueRef, super::compute::ArrayView>,
    pub(super) substitutions: LookupMap<TermId, ValueRef>,
    input_choices: LookupMap<ValueRef, (ValueRef, [ValueRef; 2])>,
    pub(super) results: LookupMap<(i64, usize), ValueRef>,
    calls: Vec<TermId>,
}

impl<'a> ScalarScope<'a> {
    pub(in crate::egglog) fn new(locals: LookupMap<SymbolId, ValueRef>) -> Self {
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
    ) -> Result<(Self, TermId), OptimizeError> {
        let (formals, body) = src.callback_body(callback)?;
        if args.len() != formals.len() {
            return Err(invalid("callback arity"));
        }
        let mut child = self.clone();
        if let ("Var", [symbol, _]) = src.app(callback)? {
            child.enter_call(*symbol)?;
        }
        child.substitutions.clear();
        child.locals.clear();
        for ((sym, ty), value) in formals.into_iter().zip(args.iter().copied()) {
            child.locals.insert(sym, b.decode_storage(value, &ty)?);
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
                let value = b.project_field(value, i as u32, ty)?;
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
            [v] if id == known.length => {
                let length = match self.arrays.get(v) {
                    Some(view) => view.width(),
                    None => b.array_length(*v)?,
                };
                Ok(Some(b.integer_cast(length, ty)?))
            }
            [v] if id == known.empty_like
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
        scalar_value(src, id, b, self, &mut LookupMap::default())
    }
    pub(super) fn operands(
        &self,
        src: &Decode<'_>,
        terms: TermId,
        b: &mut FuncBuilder,
    ) -> Result<Vec<ValueRef>, OptimizeError> {
        scalar_operands(src, terms, b, self, &mut LookupMap::default())
    }
    pub(in crate::egglog) fn region(
        &mut self,
        src: &Decode<'_>,
        region: TermId,
        builder: &mut FuncBuilder,
    ) -> Result<ValueRef, OptimizeError> {
        Ok(self.region_values(src, region, builder, 1)?[0])
    }

    fn region_values(
        &mut self,
        src: &Decode<'_>,
        region: TermId,
        b: &mut FuncBuilder,
        arity: usize,
    ) -> Result<Results, OptimizeError> {
        self.region_with(src, region, b, arity, |scope, e, b| match scope.emit_event {
            Some(emit) => emit(scope, region, e, b),
            None => scope.event(src, e, b),
        })
    }

    pub(super) fn region_with(
        &mut self,
        src: &Decode<'_>,
        region: TermId,
        b: &mut FuncBuilder,
        arity: usize,
        emit: impl FnMut(&mut Self, Event, &mut FuncBuilder) -> Result<Results, OptimizeError>,
    ) -> Result<Results, OptimizeError> {
        self.region_events(src, region, b, emit)?;
        let result = src.schedule(region)?.result;
        (0..arity).map(|i| self.value(src, src.physical.field(result, i, arity)?, b)).collect()
    }

    pub(super) fn region_events(
        &mut self,
        src: &Decode<'_>,
        region: TermId,
        b: &mut FuncBuilder,
        mut emit: impl FnMut(&mut Self, Event, &mut FuncBuilder) -> Result<Results, OptimizeError>,
    ) -> Result<(), OptimizeError> {
        for &event in &src.schedule(region)?.events {
            self.bind_event(src, event, b, |scope, b| emit(scope, event, b))?;
        }
        Ok(())
    }

    pub(super) fn bind_event(
        &mut self,
        src: &Decode<'_>,
        event: Event,
        b: &mut FuncBuilder,
        emit: impl FnOnce(&mut Self, &mut FuncBuilder) -> Result<Results, OptimizeError>,
    ) -> Result<(), OptimizeError> {
        let site = event_number(src.dag, event.id)?;
        let values =
            match src.physical.reused_partials.get(&site).and_then(|old| self.results.get(&(*old, 0))) {
                Some(&v) => smallvec::smallvec![v],
                None => emit(self, b)?,
            };
        if values.len() != src.vector(event.types)?.len() {
            return Err(invalid("event result arity"));
        }
        for (i, v) in values.into_iter().enumerate() {
            self.results.insert((site, i), v);
        }
        Ok(())
    }

    /// Both arms execute an ordinary region. Merge each returned value and
    /// its live dimensions, sharing storage already common to both arms.
    pub(super) fn choose(
        &mut self,
        src: &Decode<'_>,
        event: Event,
        b: &mut FuncBuilder,
        mut emit: impl FnMut(&mut Self, TermId, &mut FuncBuilder, usize) -> Result<Results, OptimizeError>,
    ) -> Result<Results, OptimizeError> {
        use super::compute::Shape;
        let (("Choose", [yes, no]), [c]) = (src.app(event.op)?, src.vector(event.args)?) else {
            return Err(invalid("conditional plan"));
        };
        let cond = self.value(src, *c, b)?;
        let (a, z, merge) = b.selection(cond)?;
        let slots = src.vector(event.types)?;
        let mut arm = |block, region| -> Result<_, OptimizeError> {
            b.switch_to_block_unchecked(block);
            let mut scope = self.clone();
            let values = emit(&mut scope, region, b, slots.len())?;
            let mut fields = Vec::new();
            for (i, (&t, v)) in slots.iter().zip(values).enumerate() {
                let shape = if let Some(view) = scope.arrays.get(&v) {
                    Some(view.shape.clone())
                } else if types::strip_existentials(&src.ty(t)?).is_array() {
                    let operand = src.physical.field(src.schedule(region)?.result, i, slots.len())?;
                    Shape::operand(src, &scope, b, operand, v)?
                } else {
                    None
                };
                fields.push((v, shape));
            }
            Ok((b.current_block().ok_or_else(|| invalid("branch exit"))?, fields))
        };
        let (left, xs) = arm(a, *yes)?;
        let (right, ys) = arm(z, *no)?;
        let (mut l, mut r, mut results) = (Vec::new(), Vec::new(), Results::new());
        for ((&t, (x, sx)), (y, sy)) in slots.iter().zip(xs).zip(ys) {
            let (tx, ty) = (b.func().value_ref_type(x), b.func().value_ref_type(y));
            let mut join = |x, y, ty| -> ValueRef {
                if x == y {
                    return x;
                }
                l.push(x);
                r.push(y);
                b.add_block_param(merge, ty).into()
            };
            let buffers = types::array_view_buffer(&tx).zip(types::array_view_buffer(&ty));
            // A common storage view survives a join of different live lengths.
            // The length travels as a separate merge operand.
            let merged = match (buffers, tx.elem_type()) {
                _ if tx == ty => tx.clone(),
                (Some((a, b)), Some(elem)) if a == b && ty.elem_type() == Some(elem) => {
                    types::view_array_with_size(
                        elem,
                        Type::Constructed(TypeName::SizePlaceholder, vec![]),
                        types::buffer_tag(a),
                    )
                }
                _ => src.ty(t)?,
            };
            let result = join(x, y, merged);
            if buffers.is_some_and(|(a, b)| a != b)
                && [x, y].iter().all(|v| self.locals.values().chain(self.results.values()).any(|u| u == v))
            {
                self.input_choices.insert(result, (cond, [x, y]));
            }
            if let (Some(sx), Some(sy)) = (sx, sy) {
                let shape = sx.map_axes(|i, mut d| {
                    let other = sy.axes().get(i).ok_or_else(|| invalid("branch rank"))?;
                    d.device = join(d.device, other.device, types::u32());
                    d.capacity = d
                        .capacity
                        .zip(other.capacity.clone())
                        .map(|(x, y)| super::compute::max_capacity(x, y));
                    Ok(d)
                })?;
                self.arrays.insert(result, shape.view(result));
            }
            results.push(result);
        }
        for (exit, args) in [(left, l), (right, r)] {
            b.switch_to_block_unchecked(exit);
            b.terminate(Terminator::Branch { target: merge, args })?;
        }
        b.switch_to_block(merge)?;
        Ok(results)
    }

    pub(super) fn event(
        &mut self,
        src: &Decode<'_>,
        event: Event,
        b: &mut FuncBuilder,
    ) -> Result<Results, OptimizeError> {
        if src.app(event.op)?.0 == "Choose" {
            return self.choose(src, event, b, |scope, r, b, n| scope.region_values(src, r, b, n));
        }
        let site = event_number(src.dag, event.id)?;
        if src.physical.local_execution.contains(&(event.op, site)) {
            let value = super::compute::emit_private(src, self, b, event.op, site, event.types)?;
            let n = src.vector(event.types)?.len();
            if n > 1 {
                return (0..n).map(|i| Ok(b.field(value, i)?)).collect();
            }
            return Ok(smallvec::smallvec![value]);
        }
        Ok(smallvec::smallvec![self.scalar_event(src, event, site, b)?])
    }

    fn scalar_event(
        &mut self,
        src: &Decode<'_>,
        event: Event,
        site: i64,
        b: &mut FuncBuilder,
    ) -> Result<ValueRef, OptimizeError> {
        let [ty] = src.vector(event.types)? else {
            return Err(OptimizeError::Unsupported("scalar event arity"));
        };
        let mut ty = src.ty(*ty)?;
        let args = self.operands(src, event.args, b)?;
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
                            if src.physical.full_slices.contains(&site) {
                                return Ok(*base);
                            }
                            let delta = b.binary(BinaryOperator::Subtract, *hi, *lo, &types::i32())?;
                            let device = b.extent_u32(delta)?;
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
            (("IndexAt", []), [array, index]) => {
                if let Some(&(cond, inputs)) = self.input_choices.get(array).filter(|_| !ty.is_array()) {
                    let (yes, no, merge) = b.selection(cond)?;
                    for (block, input) in [yes, no].into_iter().zip(inputs) {
                        b.switch_to_block_unchecked(block);
                        let item = b.read_item(input, *index, &ty)?;
                        b.terminate(Terminator::Branch {
                            target: merge,
                            args: vec![item],
                        })?;
                    }
                    b.switch_to_block(merge)?;
                    return Ok(b.add_block_param(merge, ty).into());
                }
                if let Some(view) = self.arrays.get(array) {
                    if let Some(row) = view.row(b, *index)? {
                        let data = row.data;
                        self.arrays.insert(data, row);
                        return Ok(data);
                    }
                }
                return Ok(b.read_item(*array, *index, &ty)?);
            }
            (("ExtentValue", []), [value]) => {
                let extent = b.extent_u32(*value)?;
                return Ok(b.integer_cast(extent, &ty)?);
            }
            (("ConvertTo", [_]), [value]) => return Ok(b.integer_cast(*value, &ty)?),
            (("ForRange" | "WhileLoop", _), _) => {
                return self.lower_loop(src, b, event, &args, None, None, |scope, body, b, _| {
                    scope.region(src, body, b)
                });
            }
            ((op, _), _) => {
                return Err(OptimizeError::Output(format!(
                    "unsupported scalar region operation {op}"
                )));
            }
        };
        Ok(b.push_evaluation(
            InstKind::Op { tag, operands: args },
            ty,
            src.spans.get(&event.id).copied(),
        )?
        .into())
    }

    pub(super) fn loop_capacity(
        &self,
        src: &Decode<'_>,
        b: &mut FuncBuilder,
        initial: Option<&super::compute::Shape>,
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
            ("InitialAxisCapacity", [d]) => capacity(
                initial.ok_or_else(|| invalid("initial loop shape"))?,
                src.usize(*d)?,
            ),
            ("CapacityProduct", [axes]) => {
                let mut bounds = src
                    .vector(*axes)?
                    .iter()
                    .map(|&n| self.loop_capacity(src, b, initial, n))
                    .collect::<Result<Vec<_>, _>>()?
                    .into_iter();
                Ok(super::compute::product(
                    bounds.next().ok_or_else(|| invalid("array rank"))?,
                    bounds,
                ))
            }
            ("ViewCellsCapacity", [a]) => {
                let value = self.value(src, *a, b)?;
                self.arrays
                    .get(&value)
                    .ok_or_else(|| invalid("loop allocation input"))?
                    .shape
                    .leaf_capacity()
            }
            ("ViewAxisCapacity" | "AxisLength", [a, d]) => {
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

    pub(super) fn lower_loop(
        &mut self,
        src: &Decode<'_>,
        b: &mut FuncBuilder,
        event: Event,
        args: &[ValueRef],
        reserved: Option<&super::compute::Shape>,
        unpack: Option<&dyn Fn(&mut Self, &mut FuncBuilder, ValueRef) -> Result<ValueRef, OptimizeError>>,
        step: impl FnOnce(&mut Self, TermId, &mut FuncBuilder, ValueRef) -> Result<ValueRef, OptimizeError>,
    ) -> Result<ValueRef, OptimizeError> {
        let site = event_number(src.dag, event.id)?;
        let (binder, init, body, condition) = match (src.app(event.op)?, args) {
            (("ForRange", [acc, index, body]), [init, bound]) => {
                let (symbol, ty) = src.binder(*index)?;
                (*acc, *init, *body, LoopCondition::Bound(symbol, ty, *bound))
            }
            (("WhileLoop", [acc, predicate, body]), [init]) => {
                (*acc, *init, *body, LoopCondition::Region(*predicate))
            }
            _ => return Err(invalid("loop operands")),
        };
        let planned_initial = if unpack.is_some() {
            None
        } else if let Some(shape) = reserved {
            Some(shape.clone())
        } else {
            src.physical
                .loop_initial
                .get(&site)
                .map(|&operand| {
                    super::compute::Shape::operand(src, self, b, operand, init)?
                        .ok_or_else(|| invalid("planned initial loop shape"))
                })
                .transpose()?
        };
        if matches!(condition,LoopCondition::Bound(_,_,ValueRef::Const(ConstantValue::I32(n))) if n<=0) {
            if let Some(shape) = planned_initial {
                self.arrays.insert(init, shape.view(init));
            }
            return match unpack {
                Some(f) => f(self, b, init),
                None => Ok(init),
            };
        }
        let blocks = b.create_loop();
        let (acc, mut ty) = src.binder(binder)?;
        let init_ty = b.func().value_ref_type(init);
        let mut range_carry = false;
        let mut fixed_fields = false;
        if unpack.is_some() {
            ty = init_ty.clone();
        } else if let Some(fields) = src.physical.loop_fields.get(&site) {
            for &(path, layout) in fields {
                let path = src.vector(path)?;
                let (mut dst, mut seed) = (&mut ty, &init_ty);
                for &field in path {
                    let i = src.usize(field)?;
                    let (Type::Constructed(_, fields), Type::Constructed(_, initial)) = (dst, seed) else {
                        return Err(invalid("loop parameter path"));
                    };
                    dst = fields.get_mut(i).ok_or_else(|| invalid("loop parameter field"))?;
                    seed = initial.get(i).ok_or_else(|| invalid("loop seed field"))?;
                }
                *dst = match src.app(layout)? {
                    ("SeedStorage", []) => {
                        range_carry |= path.is_empty();
                        seed.clone()
                    }
                    ("FixedWidth", [n]) => {
                        fixed_fields = true;
                        if seed.array_variant().is_some_and(types::is_array_variant_composite) {
                            seed.clone()
                        } else {
                            let element = types::collection_element(seed)
                                .ok_or_else(|| invalid("loop array element"))?;
                            types::sized_array(src.usize(*n)?, element)
                        }
                    }
                    _ => return Err(invalid("loop field layout")),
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
        let init =
            if matches!(&ty, Type::Constructed(TypeName::Tuple(_), _)) && init_ty != ty && fixed_fields {
                b.storage_cast(init, &ty)?
            } else {
                init
            };
        let state = b.add_block_param(blocks.header, ty).into();
        let mut scope = self.clone();
        scope.locals.insert(acc, state);
        let mut initial = vec![init];
        let index = if let LoopCondition::Bound(symbol, ty, _) = &condition {
            if ty != &types::i32() {
                return Err(OptimizeError::Unsupported("non-i32 scalar range index"));
            }
            let value = b.add_block_param(blocks.header, ty.clone()).into();
            scope.locals.insert(*symbol, value);
            initial.push(ValueRef::Const(ConstantValue::I32(0)));
            Some(value)
        } else {
            None
        };
        let carried = if let Some(initial_shape) = planned_initial.filter(|_| !range_carry) {
            let view = initial_shape
                .clone()
                .map_axes(|axis, mut d| {
                    if src.physical.invariant_axes.contains(&(site, axis)) {
                        return Ok(d);
                    }
                    if reserved.is_none() {
                        let &bound = src
                            .physical
                            .loop_capacities
                            .get(&(site, axis))
                            .ok_or(OptimizeError::Unsupported("unbounded loop-carried axis"))?;
                        d.capacity = Some(self.loop_capacity(src, b, Some(&initial_shape), bound)?);
                    }
                    initial.push(d.device);
                    d.device = b.add_block_param(blocks.header, types::u32()).into();
                    Ok(d)
                })?
                .view(state);
            scope.arrays.insert(state, view.clone());
            Some(view)
        } else {
            None
        };
        blocks.enter(b, initial)?;
        if let Some(f) = unpack {
            let logical = f(&mut scope, b, state)?;
            scope.locals.insert(acc, logical);
        }
        let cond = match (condition, index) {
            (LoopCondition::Bound(_, _, bound), Some(i)) => {
                b.binary(BinaryOperator::Less, i, bound, &types::bool_type())?
            }
            (LoopCondition::Region(region), None) => {
                let cond = scope.region(src, region, b)?;
                // The condition dominates the loop exit, including on a zero-trip loop.
                self.results.clone_from(&scope.results);
                cond
            }
            _ => return Err(invalid("scalar loop condition")),
        };
        blocks.enter_body(b, cond)?;
        let next = step(&mut scope, body, b, state)?;
        blocks.enter_continuing(b)?;
        let mut back = vec![next];
        if let Some(i) = index {
            let one = ValueRef::Const(ConstantValue::I32(1));
            back.push(b.binary(BinaryOperator::Add, i, one, &types::i32())?);
        }
        if let Some(v) = carried {
            let changing =
                (0..v.shape.rank()).filter(|&axis| !src.physical.invariant_axes.contains(&(site, axis)));
            if changing.clone().next().is_some() {
                let shape = if reserved.is_some() {
                    scope.arrays.get(&next).map(|view| view.shape.clone())
                } else {
                    super::compute::Shape::operand(src, &scope, b, src.schedule(body)?.result, next)?
                }
                .ok_or_else(|| invalid("loop result view"))?;
                for axis in changing {
                    back.push(shape.axes().get(axis).ok_or_else(|| invalid("planned loop axis"))?.device);
                }
            }
            self.arrays.insert(state, v);
        }
        blocks.finish(b, back)?;
        match unpack {
            Some(f) => {
                let outer = self.substitutions.clone();
                let value = f(self, b, state);
                self.substitutions = outer;
                value
            }
            None => Ok(state),
        }
    }
}

enum LoopCondition {
    Bound(SymbolId, Type, ValueRef),
    Region(TermId),
}

fn scalar_operands(
    src: &Decode<'_>,
    terms: TermId,
    builder: &mut FuncBuilder,
    scope: &ScalarScope,
    shared: &mut LookupMap<TermId, ValueRef>,
) -> Result<Vec<ValueRef>, OptimizeError> {
    src.vector(terms)?.iter().map(|&id| scalar_value(src, id, builder, scope, shared)).collect()
}

// The extracted DAG shares subexpressions. Preserve that identity within one
// expression or operand list, where all parameter and event bindings are fixed.
fn scalar_value(
    src: &Decode<'_>,
    id: TermId,
    builder: &mut FuncBuilder,
    scope: &ScalarScope,
    shared: &mut LookupMap<TermId, ValueRef>,
) -> Result<ValueRef, OptimizeError> {
    if let Some(&v) = scope.substitutions.get(&id).or_else(|| shared.get(&id)) {
        return Ok(v);
    }
    let (inst, ty) = match src.app(id)? {
        ("Param", [sym, _]) => {
            let Some(&value) = scope.locals.get(&src.symbol(*sym)?) else {
                return Err(invalid("bound value"));
            };
            return Ok(value);
        }
        ("Result", [site, slot]) => {
            let site = event_number(src.dag, *site)?;
            let slot = src.usize(*slot)?;
            let Some(&value) = scope.results.get(&(site, slot)) else {
                return Err(invalid("scheduled scalar result"));
            };
            return Ok(value);
        }
        ("Guard", [c, a, b]) => {
            let cond = scalar_value(src, *c, builder, scope, shared)?;
            let (yes, no, merge) = builder.selection(cond)?;
            let mut arm = |block, operand| -> Result<_, OptimizeError> {
                builder.switch_to_block_unchecked(block);
                // Arm-local definitions cannot be shared with the sibling or merge.
                let value = scalar_value(src, operand, builder, scope, &mut LookupMap::default())?;
                builder.terminate(Terminator::Branch {
                    target: merge,
                    args: vec![value],
                })?;
                Ok(builder.func().value_ref_type(value))
            };
            let ty = arm(yes, *a)?;
            if arm(no, *b)? != ty {
                return Err(invalid("matching guard result types"));
            }
            builder.switch_to_block(merge)?;
            let result = builder.add_block_param(merge, ty).into();
            shared.insert(id, result);
            return Ok(result);
        }
        ("If", [c, a, b]) => {
            let cond = scalar_value(src, *c, builder, scope, shared)?;
            let yes = scalar_value(src, *a, builder, scope, shared)?;
            let no = scalar_value(src, *b, builder, scope, shared)?;
            (
                InstKind::select(no, yes, cond),
                builder.func().value_ref_type(yes),
            )
        }
        ("TupleProj", [ty, tuple, i]) => {
            let base = scalar_value(src, *tuple, builder, scope, shared)?;
            let index = src.u32(*i)?;
            let ty = src.ty(*ty)?;
            let field = if matches!(
                builder.func().value_ref_type(base),
                Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), _)
            ) {
                builder.field(base, index as usize)?
            } else {
                builder.project_field(base, index, &ty)?
            };
            return Ok(builder.decode_storage(field, &ty)?);
        }
        ("Intrinsic", [ty, _, _, _]) if src.physical.fresh_lengths.contains_key(&id) => {
            let logical = src.ty(*ty)?;
            let mut ty = types::rectangular_axes(&logical).1.clone();
            let source =
                src.physical.live_shapes.get(&id).ok_or_else(|| invalid("private scratch shape"))?;
            let ("EvaluateAxes", [axes]) = src.app(*source)? else {
                return Err(invalid("private scratch axes"));
            };
            for &axis in src.vector(*axes)?.iter().rev() {
                let ("I32", [n]) = src.app(axis)? else {
                    return Err(invalid("fixed private scratch extent"));
                };
                ty = types::sized_array(src.usize(*n)?, ty);
            }
            let place = builder.alloca(ty)?;
            return Ok(builder.load(place)?);
        }
        ("Intrinsic", [ty, id, overload, args]) => {
            let Some(def) = catalog().defs().get(src.usize(*id)?) else {
                return Err(invalid("scalar intrinsic"));
            };
            let operands: Vec<_> = scalar_operands(src, *args, builder, scope, shared)?;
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
        ("IntLit", [ty, n]) if src.ty(*ty)? == types::u32() => {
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
                    scalar_value(src, *a, builder, scope, shared)?,
                    scalar_value(src, *b, builder, scope, shared)?,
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
                        scalar_value(src, *a, builder, scope, shared)?,
                        scalar_value(src, *b, builder, scope, shared)?,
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
                    operands: vec![scalar_value(src, *a, builder, scope, shared)?],
                },
                src.ty(*ty)?,
            )
        }
        ("Tuple", [ty, fields]) => {
            let operands: Vec<_> = scalar_operands(src, *fields, builder, scope, shared)?;
            let mut ty = types::strip_existentials(&src.ty(*ty)?).clone();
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
            let values = scalar_operands(src, *fields, builder, scope, shared)?;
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
            let args = scalar_operands(src, *args, builder, scope, shared)?;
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
            let operands = scalar_operands(src, *fields, builder, scope, shared)?;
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
    let reusable = (ty.is_scalar() || ty.is_vec() || ty == types::bool_type())
        && matches!(&inst, InstKind::Op {tag, ..} if tag.is_reusable());
    let value = builder.push_inst_with_span(inst, ty, src.spans.get(&id).copied())?.into();
    if reusable {
        shared.insert(id, value);
    }
    Ok(value)
}
