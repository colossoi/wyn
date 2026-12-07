//! Emit the chunks, carries and prefix publication of a selected accumulator group.
use super::super::graphics::bind_inputs;
use super::super::values::masked::{apply, apply_to};
use super::super::values::{
    array_length, chunk_bounds, guard_if, in_bounds, index_range, integer_cast, invocation_value,
    lower_pure_value, lower_region, project_field, scan_binary, scan_tiles, store, workgroup_geometry,
    ArrayPlace, Destination,
};
use super::dispatch::{ArrayTransfer, DomainLength, Length};
use super::memory::{view, Arrays, ExtentBindings};
use super::reduction::{chunk_count, grid_dispatch, write_from_leader};
use super::region::{finish, Bindings};
use super::scan::Plan;
use crate::builtins::catalog;
use crate::egglog::collections::collection_element;
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::host::{DispatchSize, ModuleInterface, ScalarExpr};
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{AtomicOp, ConstantValue, InstKind, ValueRef};
use crate::types::{self, Type, TypeName};
use crate::{BindingRef, EntryId, LookupMap, LookupSet, SymbolId};
use egglog_engine::TermId;
use wyn_base::IdSource;

struct State {
    result: TermId,
    output: BindingRef,
    partial: ArrayTransfer,
    ty: Type,
    algorithm: TermId,
    mask: TermId,
    operand: TermId,
    prefix: bool,
}

fn integer(n: u32) -> ValueRef {
    ValueRef::Const(ConstantValue::U32(n))
}

fn tuple(b: &mut FuncBuilder, ty: &Type, values: Vec<ValueRef>) -> Result<ValueRef, OptimizeError> {
    Ok(b.push_inst(
        InstKind::Op {
            tag: OpTag::Tuple,
            operands: values,
        },
        ty.clone(),
    )?
    .into())
}

pub(super) struct Continuation<'a> {
    pub bindings: &'a Bindings,
    pub scope: &'a ExtentBindings,
    pub actuals: TermId,
    pub length: TermId,
    pub groups: TermId,
    pub writer: TermId,
    pub output: BindingRef,
    pub element: Type,
}

struct Lane<'a> {
    item: ValueRef,
    locals: &'a LookupMap<SymbolId, ValueRef>,
    values: &'a LookupMap<TermId, ValueRef>,
    cache: LookupMap<TermId, ValueRef>,
}

impl Lane<'_> {
    fn eval(
        &mut self,
        src: &Decode<'_>,
        b: &mut FuncBuilder,
        expr: TermId,
    ) -> Result<ValueRef, OptimizeError> {
        if let Some(&value) = self.cache.get(&expr) {
            return Ok(value);
        }
        let value = match src.app(expr)? {
            ("LaneItem", []) => self.item,
            ("LaneValue", [x]) => match self.values.get(x) {
                Some(&value) => value,
                None => lower_pure_value(src, b, self.locals.clone(), *x)?,
            },
            ("LaneField", [ty, x, field]) => {
                let x = self.eval(src, b, *x)?;
                project_field(b, x, src.u32(*field)?, &src.ty(*ty)?)?
            }
            ("LaneMap", [f, x]) => {
                let x = self.eval(src, b, *x)?;
                apply(src, b, *f, &[x])?
            }
            ("LaneCall", [_, f, inputs]) => {
                let args = src
                    .vector(*inputs)?
                    .iter()
                    .map(|&x| self.eval(src, b, x))
                    .collect::<Result<Vec<_>, _>>()?;
                apply(src, b, *f, &args)?
            }
            _ => return Err(invalid("accumulator operand")),
        };
        self.cache.insert(expr, value);
        Ok(value)
    }
}

impl State {
    fn combine(
        &self,
        src: &Decode<'_>,
        b: &mut FuncBuilder,
        a: ValueRef,
        c: ValueRef,
    ) -> Result<ValueRef, OptimizeError> {
        match src.app(self.algorithm)? {
            ("CombineWith", [f, _]) => apply(src, b, *f, &[a, c]),
            ("CombineFrom", [f, _, _]) => {
                let place = b.new_place(self.ty.clone());
                b.push_void_inst(InstKind::Alloca { result: place })?;
                apply_to(src, b, *f, &[a, c], Destination::Place(place))?;
                Ok(b.push_inst(InstKind::Load { place }, self.ty.clone())?.into())
            }
            ("CountKept", []) => scan_binary(b, BinaryOperator::Add, a, c, &self.ty),
            _ => Err(invalid("accumulator operation")),
        }
    }

    fn neutral(
        &self,
        src: &Decode<'_>,
        b: &mut FuncBuilder,
        locals: &LookupMap<SymbolId, ValueRef>,
    ) -> Result<ValueRef, OptimizeError> {
        match src.app(self.algorithm)? {
            ("CombineWith", [_, seed]) => lower_pure_value(src, b, locals.clone(), *seed),
            ("CombineFrom", [_, region, _]) => {
                lower_region(src, *region, b, locals.clone(), Destination::Virtual, None)?
                    .ok_or_else(|| invalid("accumulator computed identity"))
            }
            ("CountKept", []) => Ok(ValueRef::Const(ConstantValue::I32(0))),
            _ => Err(invalid("accumulator identity")),
        }
    }
}

pub(super) fn prepare(
    src: &Decode<'_>,
    name: &str,
    region: TermId,
    parameters: &[(SymbolId, Type)],
    plan: TermId,
    width: u32,
    carry_width: u32,
    apply_builder: &mut FuncBuilder,
    arrays: &mut Arrays,
    module: &mut ModuleInterface,
    ids: &mut IdSource<EntryId>,
    output_at: impl Fn(usize) -> Option<BindingRef>,
    bound: &mut LookupMap<TermId, ValueRef>,
    published: &mut LookupSet<usize>,
    continuation: Option<&Continuation<'_>>,
) -> Result<Plan, OptimizeError> {
    let ("AccumulateLanes", [source, specs, limit]) = src.app(plan)? else {
        return Err(invalid("accumulator plan"));
    };
    let ("Param", [symbol, ty]) = src.app(*source)? else {
        return Err(invalid("accumulator input"));
    };
    let symbol = src.symbol(*symbol)?;
    let Some(element) = collection_element(types::strip_existentials(&src.ty(*ty)?)) else {
        return Err(invalid("accumulator input type"));
    };
    let (count, groups) = if let Some(c) = continuation {
        let read = |term| {
            arrays.extent_in_scope(src, term, c.scope)?.ok_or_else(|| invalid("accumulator grid extent"))
        };
        (read(c.length)?, read(c.groups)?)
    } else {
        let Some(count) = arrays.input_length(symbol)? else {
            return Err(invalid("accumulator input length"));
        };
        let groups = chunk_count(&count, width, 1, src.u32(*limit)?);
        (count, groups)
    };
    let dispatch = grid_dispatch(None, count.clone(), groups.clone());
    let domain = DomainLength::new(arrays, module, format!("{name}_chunks"), count.clone())?;
    let mut states = Vec::new();
    let mut saved = Vec::new();
    for &descriptor in src.set(*specs)? {
        let (spec, slot) = match src.app(descriptor)? {
            ("PublishState", [slot, spec]) => (spec, Some(src.usize(*slot)?)),
            ("IntermediateState", [spec]) => (spec, None),
            ("KeepLane", [expr, ty, operand]) => {
                let ty = src.ty(*ty)?;
                saved.push((*expr, *operand, arrays.scratch_binding(&ty, count.clone())?, ty));
                continue;
            }
            _ => return Err(invalid("accumulator publication")),
        };
        let ("State", [result, ty, algorithm, mask, operand, publication]) = src.app(*spec)? else {
            return Err(invalid("accumulator descriptor"));
        };
        let mut ty = src.ty(*ty)?;
        if let ("CombineFrom", [_, _, columns]) = src.app(*algorithm)? {
            let element = collection_element(types::strip_existentials(&ty))
                .ok_or_else(|| invalid("accumulator row element"))?;
            ty = types::sized_array(src.usize(*columns)?, element);
        }
        let partial = ArrayTransfer::allocate(arrays, &ty, groups.clone(), Length::BufferCapacity)?;
        let prefix = matches!(src.app(*publication)?, ("EveryPrefix", []));
        let output = if let Some(slot) = slot {
            if !prefix {
                published.insert(slot);
            }
            output_at(slot).ok_or_else(|| invalid("accumulator destination"))?
        } else {
            arrays.scratch_binding(&ty, if prefix { count.clone() } else { ScalarExpr::U32(1) })?
        };
        states.push(State {
            result: *result,
            output,
            partial,
            ty,
            algorithm: *algorithm,
            mask: *mask,
            operand: *operand,
            prefix,
        });
    }
    let product = types::tuple(states.iter().map(|s| s.ty.clone()).collect());
    let Some(first) = states.first() else {
        return Err(invalid("empty accumulator group"));
    };
    let mut stages = Vec::new();
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    for (chunks, width, suffix) in [(true, width, "chunks"), (false, carry_width, "carries")] {
        let mut b = FuncBuilder::new(
            arrays.inputs.iter().map(|p| p.ty.clone()).collect(),
            types::unit(),
        );
        b.track_buffer_accesses();
        let (mut locals, _) = bind_inputs(src, &mut b, &arrays.inputs, parameters, region)?;
        let bound = match continuation {
            Some(c) => {
                c.bindings.actuals(src, c.actuals, &mut b, arrays, &mut locals, &mut c.scope.clone())?
            }
            None => LookupMap::default(),
        };
        let zeros =
            states.iter().map(|s| s.neutral(src, &mut b, &locals)).collect::<Result<Vec<_>, _>>()?;
        let identity = tuple(&mut b, &product, zeros.clone())?;
        let Some(&raw) = locals.get(&symbol) else {
            return Err(invalid("accumulator source binding"));
        };
        let group = workgroup_geometry(&mut b, None)?.0;
        let (offset, len, logical) = if chunks {
            let length = domain.read(&mut b)?;
            let group_count = workgroup_geometry(&mut b, None)?.1;
            let (offset, chunk) = chunk_bounds(&mut b, length, group, group_count)?;
            (offset, chunk, length)
        } else {
            let first = first.partial.input(&mut b)?;
            let len = array_length(&mut b, first)?;
            (integer(0), len, len)
        };
        let buffers = states
            .iter()
            .map(|s| s.partial.input(&mut b).map(ArrayPlace::Value))
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = states
            .iter()
            .map(|s| {
                view(
                    &mut b,
                    s.output,
                    &s.ty,
                    if s.prefix { logical } else { integer(1) },
                )
                .map(ArrayPlace::Value)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let saved_outputs = saved
            .iter()
            .map(|(_, _, binding, ty)| view(&mut b, *binding, ty, logical).map(ArrayPlace::Value))
            .collect::<Result<Vec<_>, _>>()?;
        let final_state = scan_tiles(
            &mut b,
            width,
            offset,
            len,
            |b, i| {
                let item = if chunks { Some(ArrayPlace::Value(raw).read(b, i, &element)?) } else { None };
                let mut operands = Vec::with_capacity(states.len());
                let mut masks = LookupMap::default();
                let mut lane = Lane {
                    item: item.unwrap_or(integer(0)),
                    locals: &locals,
                    values: &bound,
                    cache: LookupMap::default(),
                };
                if chunks {
                    for ((_, operand, _, ty), output) in saved.iter().zip(&saved_outputs) {
                        let value = lane.eval(src, b, *operand)?;
                        let target = output.at(b, i, ty)?;
                        store(b, target, value)?;
                    }
                }
                for ((s, partial), &zero) in states.iter().zip(&buffers).zip(&zeros) {
                    let Some(_) = item else {
                        operands.push(partial.read(b, i, &s.ty)?);
                        continue;
                    };
                    let value = |b: &mut FuncBuilder, lane: &mut Lane<'_>| match src.app(s.algorithm)? {
                        ("CountKept", []) => Ok(ValueRef::Const(ConstantValue::I32(1))),
                        _ => lane.eval(src, b, s.operand),
                    };
                    let value = match src.app(s.mask)? {
                        ("AllLanes", []) => value(b, &mut lane)?,
                        ("KeptBy", [predicate, source]) => {
                            let keep = if let Some(&keep) = masks.get(&s.mask) {
                                keep
                            } else {
                                let value = lane.eval(src, b, *source)?;
                                let keep = apply(src, b, *predicate, &[value])?;
                                masks.insert(s.mask, keep);
                                keep
                            };
                            let cell = b.new_place(s.ty.clone());
                            b.push_void_inst(InstKind::Alloca { result: cell })?;
                            store(b, cell, zero)?;
                            guard_if(b, keep, |b| {
                                let live = value(b, &mut lane)?;
                                store(b, cell, live)
                            })?;
                            b.push_inst(InstKind::Load { place: cell }, s.ty.clone())?.into()
                        }
                        _ => return Err(invalid("accumulator guard")),
                    };
                    operands.push(value);
                }
                tuple(b, &product, operands)
            },
            |b, i, value| {
                for (j, s) in states.iter().enumerate().filter(|(_, s)| s.prefix) {
                    let v = project_field(b, value, j as u32, &s.ty)?;
                    let buffer = if chunks { outputs[j] } else { buffers[j] };
                    let place = buffer.at(b, i, &s.ty)?;
                    store(b, place, v)?;
                }
                Ok(())
            },
            identity,
            &product,
            |b, a, c| {
                let mut fields = Vec::with_capacity(states.len());
                for (j, s) in states.iter().enumerate() {
                    let a = project_field(b, a, j as u32, &s.ty)?;
                    let c = project_field(b, c, j as u32, &s.ty)?;
                    fields.push(s.combine(src, b, a, c)?);
                }
                tuple(b, &product, fields)
            },
        )?;
        for (i, s) in states.iter().enumerate() {
            if chunks || !s.prefix {
                let buf = if chunks { buffers[i] } else { outputs[i] };
                let at = buf.at(&mut b, if chunks { group } else { integer(0) }, &s.ty)?;
                let v = project_field(&mut b, final_state, i as u32, &s.ty)?;
                write_from_leader(&mut b, at, v)?;
            }
        }
        let entry = finish(
            format!("{name}_{suffix}"),
            ids.next_id(),
            width,
            b,
            LookupMap::default(),
            arrays,
        )?;
        stages.push((
            entry,
            if chunks {
                dispatch.clone()
            } else {
                DispatchSize::Fixed {
                    x: 1,
                    y: 1,
                    z: 1,
                    explicit: true,
                }
            },
        ));
    }
    let b = apply_builder;
    let length = domain.read(b)?;
    let (group, ngroups) = workgroup_geometry(b, None)?;
    let (start, n) = chunk_bounds(b, length, group, ngroups)?;
    let lane_id = invocation_value(b, catalog().known().local_id, &uint)?;
    let has_carry = scan_binary(b, BinaryOperator::Greater, group, integer(0), &types::bool_type())?;
    if let Some(c) = continuation {
        let (mut locals, _) = bind_inputs(src, b, &arrays.inputs, parameters, region)?;
        let actuals = c.bindings.actuals(src, c.actuals, b, arrays, &mut locals, &mut c.scope.clone())?;
        let source = locals.get(&symbol).copied().ok_or_else(|| invalid("indexed output input"))?;
        let target = ArrayPlace::Value(view(b, c.output, &c.element, length)?);
        let mut finals = actuals;
        let mut prefixes = Vec::new();
        for s in &states {
            let data = ArrayPlace::Value(view(
                b,
                s.output,
                &s.ty,
                if s.prefix { length } else { integer(1) },
            )?);
            if s.prefix {
                let zero = s.neutral(src, b, &locals)?;
                let carry = b.new_place(s.ty.clone());
                b.push_void_inst(InstKind::Alloca { result: carry })?;
                store(b, carry, zero)?;
                let partial = ArrayPlace::Value(s.partial.input(b)?);
                guard_if(b, has_carry, |b| {
                    let prev = scan_binary(b, BinaryOperator::Subtract, group, integer(1), &uint)?;
                    let value = partial.read(b, prev, &s.ty)?;
                    store(b, carry, value)
                })?;
                let carry = b.push_inst(InstKind::Load { place: carry }, s.ty.clone())?.into();
                prefixes.push((s, carry, data));
            } else {
                finals.insert(s.result, data.read(b, integer(0), &s.ty)?);
            }
        }
        let saved_inputs = saved
            .iter()
            .map(|(x, _, binding, ty)| Ok((*x, ty, ArrayPlace::Value(view(b, *binding, ty, length)?))))
            .collect::<Result<Vec<_>, OptimizeError>>()?;
        let (writer, operands) = src.app(c.writer)?;
        let [_, expression] = operands else {
            return Err(invalid("indexed output expression"));
        };
        index_range(b, n, lane_id, integer(width), |b, i| {
            let index = scan_binary(b, BinaryOperator::Add, start, i, &uint)?;
            let item = ArrayPlace::Value(source).read(b, index, &element)?;
            let mut values = finals.clone();
            for (s, carry, data) in &prefixes {
                let prefix = data.read(b, index, &s.ty)?;
                values.insert(s.result, s.combine(src, b, *carry, prefix)?);
            }
            for (x, ty, source) in &saved_inputs {
                values.insert(*x, source.read(b, index, ty)?);
            }
            let value = Lane {
                item,
                locals: &locals,
                values: &values,
                cache: LookupMap::default(),
            }
            .eval(src, b, *expression)?;
            match writer {
                "PointwiseProducer" => {
                    let place = target.at(b, index, &c.element)?;
                    store(b, place, value)
                }
                "IndexedProducer" => {
                    let at = project_field(b, value, 0, &types::i32())?;
                    let at = integer_cast(b, at, &uint)?;
                    let written = project_field(b, value, 1, &c.element)?;
                    in_bounds(b, at, length, |b| {
                        let place = target.at(b, at, &c.element)?;
                        b.push_inst(
                            InstKind::Atomic {
                                place,
                                op: AtomicOp::Exchange,
                                values: vec![written],
                            },
                            c.element.clone(),
                        )?;
                        Ok(())
                    })
                }
                _ => Err(invalid("accumulator output producer")),
            }
        })?;
    } else {
        for s in &states {
            let output = view(b, s.output, &s.ty, if s.prefix { length } else { integer(1) })?;
            if s.prefix {
                let partial = s.partial.input(b)?;
                guard_if(b, has_carry, |b| {
                    let previous = scan_binary(b, BinaryOperator::Subtract, group, integer(1), &uint)?;
                    let carry = ArrayPlace::Value(partial).read(b, previous, &s.ty)?;
                    index_range(b, n, lane_id, integer(width), |b, i| {
                        let i = scan_binary(b, BinaryOperator::Add, start, i, &uint)?;
                        let value = ArrayPlace::Value(output).read(b, i, &s.ty)?;
                        let value = s.combine(src, b, carry, value)?;
                        let place = ArrayPlace::Value(output).at(b, i, &s.ty)?;
                        store(b, place, value)
                    })
                })?;
                bound.insert(s.result, output);
            } else {
                let value = ArrayPlace::Value(output).read(b, integer(0), &s.ty)?;
                bound.insert(s.result, value);
            }
        }
    }
    Ok(Plan {
        input: None,
        accesses: LookupMap::default(),
        stages,
        dispatch,
    })
}
