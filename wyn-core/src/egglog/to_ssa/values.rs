//! Scalar expressions and storage operations shared by entry and lane bodies.
use crate::builtins::catalog;
use crate::egglog::extract::{event_number, invalid, Decode, HandleMode};
use crate::egglog::region::Event;
use crate::egglog::OptimizeError;
use crate::host::ScalarExpr;
use crate::op::{BinaryOperator, OpTag, UnaryOperator};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{LookupMap, SymbolId};
use egglog_engine::{ast::Literal, Term, TermId};
use std::cell::RefCell;

pub(super) type Results = smallvec::SmallVec<[ValueRef; 2]>;
type EventEmitter<'a> =
    dyn Fn(&mut ScalarScope, TermId, Event, &mut FuncBuilder) -> Result<Results, OptimizeError> + 'a;

#[derive(Clone, Default)]
pub(in crate::egglog) struct ScalarScope<'a> {
    pub(super) grid: Option<[u32; 4]>,
    pub(super) segment: Option<(i64, u32)>,
    pub(super) emit_event: Option<&'a EventEmitter<'a>>,
    pub(super) locals: LookupMap<SymbolId, ValueRef>,
    pub(super) arrays: LookupMap<ValueRef, super::compute::ArrayView>,
    // A child scope inherits dominating definitions. Its own bindings stay local.
    // Shape and traversal lowering can share values through a borrowed scope.
    substitutions: RefCell<LookupMap<TermId, ValueRef>>,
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
        let mut child = Self {
            emit_event: self.emit_event,
            segment: self.segment,
            arrays: self.arrays.clone(),
            input_choices: self.input_choices.clone(),
            results: self.results.clone(),
            calls: self.calls.clone(),
            ..Self::default()
        };
        if let ("Var", [symbol, _]) = src.app(callback)? {
            child.enter_call(*symbol)?;
        }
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
            let Type::Constructed(TypeName::Tuple(_), types) = b.func().value_ref_type(value) else {
                return Err(invalid("product return type"));
            };
            for (&i, &field) in fields {
                let ty = types.get(i).ok_or_else(|| invalid("return field index"))?;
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

    pub(super) fn bind(&self, id: TermId, value: ValueRef) {
        self.substitutions.borrow_mut().insert(id, value);
    }

    pub(super) fn lookup(&self, id: TermId) -> Option<ValueRef> {
        self.substitutions.borrow().get(&id).copied()
    }

    pub(super) fn value(
        &self,
        src: &Decode<'_>,
        id: TermId,
        b: &mut FuncBuilder,
    ) -> Result<ValueRef, OptimizeError> {
        match self.lookup(id) {
            Some(value) => Ok(value),
            None => emit_scalar(src, id, b, self),
        }
    }

    pub(super) fn array(
        &self,
        src: &Decode,
        term: TermId,
        b: &mut FuncBuilder,
    ) -> Result<super::compute::ArrayView, OptimizeError> {
        let value = self.value(src, term, b)?;
        super::compute::ArrayView::operand(src, self, b, term, value)?
            .ok_or_else(|| invalid("bound array operand"))
    }

    pub(super) fn operands(
        &self,
        src: &Decode<'_>,
        terms: TermId,
        b: &mut FuncBuilder,
    ) -> Result<Vec<ValueRef>, OptimizeError> {
        src.vector(terms)?.iter().map(|&id| self.value(src, id, b)).collect()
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
        use super::compute::ArrayView;
        let (("Choose", [yes, no]), [c]) = (src.app(event.op)?, src.vector(event.args)?) else {
            return Err(invalid("conditional plan"));
        };
        let cond = self.value(src, *c, b)?;
        let (a, z, merge) = b.selection(cond)?;
        let site = event_number(src.dag, event.id)?;
        let arity = src.vector(event.types)?.len();
        let slots = src.result_fields(event.types)?;
        let packed = arity == 1 && slots.len() > 1;
        let mut arm = |block, region, edge: usize| -> Result<_, OptimizeError> {
            b.switch_to_block_unchecked(block);
            let mut scope = self.clone();
            let values = emit(&mut scope, region, b, slots.len())?;
            let mut fields = Vec::new();
            for (i, (t, v)) in slots.iter().zip(values).enumerate() {
                if types::strip_existentials(t).is_array() {
                    let plan = src.physical.joins.get(&(site, i)).ok_or_else(|| invalid("array join"))?;
                    let mut view = ArrayView::operand(src, &scope, b, plan.incoming[edge], v)?
                        .ok_or_else(|| invalid("conditional array operand"))?;
                    fields.push((view.edge_handle(plan.mode, b)?, Some(view)));
                } else {
                    fields.push((v, None));
                }
            }
            Ok((b.current_block().ok_or_else(|| invalid("branch exit"))?, fields))
        };
        let (left, xs) = arm(a, *yes, 0)?;
        let (right, ys) = arm(z, *no, 1)?;
        b.switch_to_block_unchecked(merge);
        let (mut l, mut r, mut results) = (Vec::new(), Vec::new(), Results::new());
        for (i, ((t, (x, sx)), (y, sy))) in slots.iter().zip(xs).zip(ys).enumerate() {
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
            // Merge the handle first, then the live extents and strides.
            let merged = match (buffers, tx.elem_type()) {
                _ if tx == ty => tx.clone(),
                (Some((a, b)), Some(elem)) if a == b && ty.elem_type() == Some(elem) => {
                    types::view_array_with_size(
                        elem,
                        Type::Constructed(TypeName::SizePlaceholder, vec![]),
                        types::buffer_tag(a),
                    )
                }
                _ => t.clone(),
            };
            let result = join(x, y, merged);
            if let (Some(mut sx), Some(sy)) = (sx, sy) {
                let plan = &src.physical.joins[&(site, i)];
                for &(d, _) in &plan.axes {
                    let x = &mut sx.shape.axes[d];
                    let y = sy.dimension(d)?;
                    x.capacity =
                        x.capacity.take().zip(y.capacity).map(|(a, b)| super::compute::max_capacity(a, b));
                    x.device = join(x.device, y.device, types::u32());
                }
                if plan.dense.is_none() {
                    for (d, x) in sx.strides.iter_mut().enumerate() {
                        *x = join(*x, sy.stride(d)?, types::u32());
                    }
                }
                sx.merge(src, b, plan, result)?;
                if plan.mode == HandleMode::Inputs {
                    self.input_choices.insert(result, (cond, [x, y]));
                }
                self.arrays.insert(result, sx);
            }
            results.push(result);
        }
        for (exit, args) in [(left, l), (right, r)] {
            b.switch_to_block_unchecked(exit);
            b.terminate(Terminator::Branch { target: merge, args })?;
        }
        b.switch_to_block(merge)?;
        if packed {
            return Ok(smallvec::smallvec![b.pack(results.into_vec())?]);
        }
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
        if let Some(&base) = src.physical.identity_views.get(&site) {
            return self.value(src, base, b);
        }
        if let Some(&id) = src.physical.views.get(&site) {
            let binding = src.array_binding(id)?;
            if let ("BlockOf", [operand]) = src.app(binding.block)? {
                let operand = *operand;
                let base = self.value(src, operand, b)?;
                let source = super::compute::ArrayView::operand(src, self, b, operand, base)?;
                if let Some(view) = source {
                    let sub = view.apply_binding(src, self, b, binding)?;
                    let value = sub.data;
                    self.arrays.insert(value, sub);
                    return Ok(value);
                }
            }
        }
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
                if let ("Var", [sym, _]) = src.app(*callee)? {
                    if let Some(function) = src.callables.get(sym) {
                        if function.params.len() != args.len() {
                            return Err(invalid("call arity"));
                        }
                        let operands = args
                            .iter()
                            .zip(&function.params)
                            .map(|(&v, t)| super::compute::private_value(b, v, t, |v| self.arrays.get(&v)))
                            .collect::<Result<Vec<_>, _>>()?;
                        return Ok(b
                            .push_evaluation(
                                InstKind::Op {
                                    tag: OpTag::Call(function.id),
                                    operands,
                                },
                                function.result.clone(),
                                src.spans.get(&event.id).copied(),
                            )?
                            .into());
                    }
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
                if let Some(value) = self.array_intrinsic(b, def.id, &args, &mut ty)? {
                    return Ok(value);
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
                    return view.read(b, *index, &ty);
                }
                return Ok(b.read_item(*array, *index, &ty)?);
            }
            (("ExtentValue", []), [value]) => {
                let extent = b.extent_u32(*value)?;
                return Ok(b.integer_cast(extent, &ty)?);
            }
            (("ConvertTo", [_]), [value]) => return Ok(b.integer_cast(*value, &ty)?),
            (("ForRange" | "WhileLoop", _), _) => {
                return self.lower_loop(src, b, event, &args, None, |scope, body, b| {
                    scope.region(src, body, b)
                });
            }
            ((op, _), _) => {
                return Err(OptimizeError::Output(format!(
                    "unsupported scalar region operation {op}"
                )));
            }
        };
        // Preserve the scheduled position of a read while allowing SSA
        // liveness to remove it when all consumers disappear.
        let read = matches!(&tag, OpTag::Intrinsic {id,..} if crate::ssa::uses::is_read_only_builtin(*id));
        let inst = InstKind::Op { tag, operands: args };
        let span = src.spans.get(&event.id).copied();
        let value =
            if read { b.push_inst_with_span(inst, ty, span)? } else { b.push_evaluation(inst, ty, span)? };
        Ok(value.into())
    }

    pub(super) fn loop_capacity(
        &self,
        src: &Decode<'_>,
        b: &mut FuncBuilder,
        initial: Option<&super::compute::Shape>,
        term: TermId,
    ) -> Result<ScalarExpr, OptimizeError> {
        self.capacity(src, b, initial, term)?.ok_or_else(|| invalid("loop axis capacity"))
    }

    pub(super) fn capacity(
        &self,
        src: &Decode,
        b: &mut FuncBuilder,
        initial: Option<&super::compute::Shape>,
        term: TermId,
    ) -> Result<Option<ScalarExpr>, OptimizeError> {
        let bound = |b: &mut FuncBuilder, n| self.capacity(src, b, initial, n);
        Ok(match src.app(term)? {
            ("InitialAxisCapacity", [d]) => initial
                .ok_or_else(|| invalid("initial loop shape"))?
                .axes()
                .get(src.usize(*d)?)
                .ok_or_else(|| invalid("loop axis"))?
                .capacity
                .clone(),
            ("BoundedExtent", [_, upper]) => bound(b, *upper)?,
            ("CapacityProduct", [axes]) => {
                let mut dims = Vec::new();
                for &axis in src.vector(*axes)? {
                    let Some(n) = bound(b, axis)? else { return Ok(None) };
                    dims.push(n);
                }
                let mut dims = dims.into_iter();
                Some(super::compute::product(
                    dims.next().ok_or_else(|| invalid("array rank"))?,
                    dims,
                ))
            }
            ("ViewCellsCapacity", [a]) => Some(self.array(src, *a, b)?.shape.leaf_capacity()?),
            ("ViewAxisCapacity" | "AxisLength", [a, d]) => {
                self.array(src, *a, b)?.dimension(src.usize(*d)?)?.capacity
            }
            ("MaxAxisCapacity", [a, c]) => {
                bound(b, *a)?.zip(bound(b, *c)?).map(|(x, y)| super::compute::max_capacity(x, y))
            }
            ("I32", [n]) => Some(ScalarExpr::U32(src.u32(*n)?)),
            _ => return Err(invalid("planned axis capacity")),
        })
    }

    pub(super) fn lower_loop(
        &mut self,
        src: &Decode<'_>,
        b: &mut FuncBuilder,
        event: Event,
        args: &[ValueRef],
        unpack: Option<&dyn Fn(&mut Self, &mut FuncBuilder, ValueRef) -> Result<ValueRef, OptimizeError>>,
        step: impl FnOnce(&mut Self, TermId, &mut FuncBuilder) -> Result<ValueRef, OptimizeError>,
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
        let (acc, mut ty) = src.binder(binder)?;
        let plan = if unpack.is_none() && types::strip_existentials(&ty).is_array() {
            Some(src.physical.joins.get(&(site, 0)).ok_or_else(|| invalid("array loop join"))?)
        } else {
            None
        };
        let mut initial_view = if let Some(p) = plan.filter(|p| p.mode != HandleMode::Range) {
            let mut view = super::compute::ArrayView::operand(src, self, b, p.incoming[0], init)?
                .ok_or_else(|| invalid("planned initial loop shape"))?;
            view.edge_handle(p.mode, b)?;
            Some((p, view))
        } else {
            None
        };
        let init = initial_view.as_ref().map_or(init, |(_, v)| v.data);
        let blocks = b.create_loop();
        let init_ty = b.func().value_ref_type(init);
        let fields = src.physical.loop_fields.get(&site).filter(|_| unpack.is_none() && plan.is_none());
        if unpack.is_some() || plan.is_some() {
            ty = init_ty;
        } else if let Some(fields) = fields {
            for &(path, layout) in fields {
                let (mut dst, mut seed) = (&mut ty, &init_ty);
                for &field in src.vector(path)? {
                    let i = src.usize(field)?;
                    let (Type::Constructed(_, fields), Type::Constructed(_, initial)) = (dst, seed) else {
                        return Err(invalid("loop parameter path"));
                    };
                    dst = fields.get_mut(i).ok_or_else(|| invalid("loop parameter field"))?;
                    seed = initial.get(i).ok_or_else(|| invalid("loop seed field"))?;
                }
                *dst = src.private_type(layout, seed)?;
            }
        }
        let transfer = |b: &mut FuncBuilder, scope: &Self, value| match fields {
            Some(_) => super::compute::private_value(b, value, &ty, |v| scope.arrays.get(&v)),
            None => Ok(value),
        };
        let init = transfer(b, self, init)?;
        let state = b.add_block_param(blocks.header, ty.clone()).into();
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
        if let Some((plan, view)) = &mut initial_view {
            let seed = view.shape.clone();
            for &(d, bound) in &plan.axes {
                let axis = &mut view.shape.axes[d];
                axis.capacity = bound.map(|n| self.loop_capacity(src, b, Some(&seed), n)).transpose()?;
                initial.push(axis.device);
                axis.device = b.add_block_param(blocks.header, types::u32()).into();
            }
            if plan.dense.is_none() {
                for stride in &mut view.strides {
                    initial.push(*stride);
                    *stride = b.add_block_param(blocks.header, types::u32()).into();
                }
            }
        }
        blocks.enter(b, initial)?;
        if let Some((plan, view)) = &mut initial_view {
            view.merge(src, b, plan, state)?;
            scope.arrays.insert(state, view.clone());
        }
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
        let next = step(&mut scope, body, b)?;
        let next = transfer(b, &scope, next)?;
        blocks.enter_continuing(b)?;
        let mut back = vec![next];
        if let Some(i) = index {
            let one = ValueRef::Const(ConstantValue::I32(1));
            back.push(b.binary(BinaryOperator::Add, i, one, &types::i32())?);
        }
        if let Some((plan, view)) = initial_view {
            let mut next_view = super::compute::ArrayView::operand(src, &scope, b, plan.incoming[1], next)?
                .ok_or_else(|| invalid("loop result view"))?;
            back[0] = next_view.edge_handle(plan.mode, b)?;
            for &(d, _) in &plan.axes {
                back.push(next_view.dimension(d)?.device);
            }
            if plan.dense.is_none() {
                back.extend(next_view.strides);
            }
            self.arrays.insert(state, view);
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

fn emit_scalar(
    src: &Decode<'_>,
    id: TermId,
    builder: &mut FuncBuilder,
    scope: &ScalarScope,
) -> Result<ValueRef, OptimizeError> {
    let (inst, ty) = match src.app(id)? {
        ("SlotNumber", [i]) => return Ok(ValueRef::u32(src.u32(*i)?)),
        ("ChooseWord", [condition, left, right]) => {
            let c = scope.value(src, *condition, builder)?;
            let l = scope.value(src, *left, builder)?;
            let r = scope.value(src, *right, builder)?;
            (InstKind::select(r, l, c), types::u32())
        }
        ("BoundedExtent", [n, _]) => {
            let value = scope.value(src, *n, builder)?;
            return Ok(builder.extent_u32(value)?);
        }
        ("ScalarCast", [ty, arg]) => {
            let value = scope.value(src, *arg, builder)?;
            return Ok(builder.integer_cast(value, &src.ty(*ty)?)?);
        }
        (name @ ("AxisLength" | "AxisStride"), [a, d]) => {
            let view = scope.array(src, *a, builder)?;
            let d = src.usize(*d)?;
            return if name == "AxisStride" { view.stride(d) } else { Ok(view.dimension(d)?.device) };
        }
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
            let cond = scope.value(src, *c, builder)?;
            let (yes, no, merge) = builder.selection(cond)?;
            let mut arm = |block, operand| -> Result<_, OptimizeError> {
                builder.switch_to_block_unchecked(block);
                // Arm-local definitions cannot be shared with the sibling or merge.
                let value = scope.clone().value(src, operand, builder)?;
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
            scope.bind(id, result);
            return Ok(result);
        }
        ("If", [c, a, b]) => {
            let cond = scope.value(src, *c, builder)?;
            let yes = scope.value(src, *a, builder)?;
            let no = scope.value(src, *b, builder)?;
            (
                InstKind::select(no, yes, cond),
                builder.func().value_ref_type(yes),
            )
        }
        ("TupleProj", [ty, tuple, i]) => {
            let base = scope.value(src, *tuple, builder)?;
            let index = src.u32(*i)?;
            let ty = src.ty(*ty)?;
            let field = if matches!(
                builder.func().value_ref_type(base),
                Type::Constructed(TypeName::Tuple(_), _)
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
            let binding = src.value_binding(id)?;
            let ("Private", size) = src.allocation(binding.block)? else {
                return Err(invalid("private scratch space"));
            };
            let ("FixedCapacity", [axes, _]) = src.app(size)? else {
                return Err(invalid("private scratch capacity"));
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
                operands: vec![scope.value(src, *a, builder)?, scope.value(src, *b, builder)?],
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
                    operands: vec![scope.value(src, *a, builder)?, scope.value(src, *b, builder)?],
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
                    operands: vec![scope.value(src, *a, builder)?],
                },
                src.ty(*ty)?,
            )
        }
        ("Tuple", [ty, fields]) => {
            let operands: Vec<_> = scope.operands(src, *fields, builder)?;
            let mut ty = types::strip_existentials(&src.ty(*ty)?).clone();
            if let Type::Constructed(TypeName::Tuple(_), fields) = &mut ty {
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
    let reusable = (ty.is_scalar() || ty.is_vec() || ty == types::bool_type())
        && matches!(&inst, InstKind::Op {tag, ..} if tag.is_reusable());
    let value = builder.push_inst_with_span(inst, ty, src.spans.get(&id).copied())?.into();
    if reusable {
        scope.bind(id, value);
    }
    Ok(value)
}
