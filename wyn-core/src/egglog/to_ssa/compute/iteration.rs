//! Bind indexed elements, advance per-lane state, and publish each result in source order.
use super::super::values::{
    array_length, binary, callback_body, guard_if, integer_cast, project_field, read_item, serial_range,
    storage_cast, ScalarScope,
};
use super::super::values::{element_place, lower_region, read_element, store};
use super::memory::{bytes, input_length_expr, view};
use super::{device_width, Target};
use crate::builtins::catalog;
use crate::egglog::collections::{collection_element, fixed_collection_size};
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::host::{InitialContents, ModuleInterface, ScalarExpr, ScalarSource, ScalarType};
use crate::interface::lowering::AUTO_STORAGE_SET;
use crate::interface::publish::{EntryInput, StorageBindingDecl, StorageHost};
use crate::interface::{EntryInputKind, StorageRole};
use crate::op::BinaryOperator;
use crate::op::OpTag;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, ValueRef};
use crate::ssa::types::{InstKind, PlaceId};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{BindingRef, LookupMap, SymbolId};
use egglog_engine::TermId;

#[derive(Clone)]
pub(super) struct OutputExtent {
    pub(super) live: ScalarExpr,
    pub(super) capacity: ScalarExpr,
}
impl OutputExtent {
    pub(super) fn exact(n: ScalarExpr) -> Self {
        Self {
            live: n.clone(),
            capacity: n,
        }
    }
}

fn uint() -> Type {
    Type::Constructed(TypeName::UInt(32), vec![])
}
fn number(n: u32) -> ValueRef {
    ValueRef::Const(ConstantValue::U32(n))
}
fn variable(b: &mut FuncBuilder, value: ValueRef) -> Result<PlaceId, OptimizeError> {
    let place = b.new_place(b.func().value_ref_type(value));
    b.push_void_inst(InstKind::Alloca { result: place })?;
    store(b, place, value)?;
    Ok(place)
}
fn load(b: &mut FuncBuilder, place: PlaceId) -> Result<ValueRef, OptimizeError> {
    Ok(b.push_inst(InstKind::Load { place }, b.place_elem_ty(place).clone())?.into())
}
fn field(b: &mut FuncBuilder, value: ValueRef, i: usize) -> Result<ValueRef, OptimizeError> {
    let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) =
        b.func().value_ref_type(value)
    else {
        return Err(invalid("product field"));
    };
    let ty = fields.get(i).ok_or_else(|| invalid("product field index"))?;
    project_field(b, value, i as u32, ty)
}

struct Scope<'a, 'db> {
    src: &'a Decode<'db>,
    scalars: &'a ScalarScope,
    bound: LookupMap<TermId, ValueRef>,
    sizes: &'a LookupMap<ValueRef, (OutputExtent, ValueRef)>,
    params: &'a [(SymbolId, Type)],
    inputs: &'a [EntryInput],
}
impl Scope<'_, '_> {
    fn count(&self, term: TermId) -> Result<ScalarExpr, OptimizeError> {
        let src = self.src;
        match src.app(term)? {
            ("Param", [sym, _]) => {
                let symbol = src.symbol(*sym)?;
                let i = self
                    .params
                    .iter()
                    .position(|(s, _)| *s == symbol)
                    .ok_or_else(|| invalid("extent parameter"))?;
                input_length_expr(&self.inputs[i])
            }
            ("ArrayLit", [_, xs]) => Ok(ScalarExpr::U32(src.vector(*xs)?.len() as u32)),
            ("RangeValue", [_, xs]) => {
                self.scalar_count(*src.vector(*xs)?.get(1).ok_or_else(|| invalid("range length"))?)
            }
            ("Tuple", [_, xs]) => {
                self.count(*src.vector(*xs)?.first().ok_or_else(|| invalid("zipped width"))?)
            }
            _ => Err(OptimizeError::Unsupported("computed collection extent")),
        }
    }
    fn scalar_count(&self, term: TermId) -> Result<ScalarExpr, OptimizeError> {
        match self.src.app(term)? {
            ("I32", [n]) => Ok(ScalarExpr::U32(
                u32::try_from(self.src.number(*n)?.max(0)).map_err(|_| invalid("range width"))?,
            )),
            ("IntLit", [_, n]) => Ok(ScalarExpr::U32(
                self.src
                    .text(*n)?
                    .parse::<i64>()
                    .map_err(|_| invalid("range width"))?
                    .max(0)
                    .try_into()
                    .map_err(|_| invalid("range width"))?,
            )),
            ("Param", [sym, ty]) => {
                let symbol = self.src.symbol(*sym)?;
                let Some(i) = self.params.iter().position(|(s, _)| *s == symbol) else {
                    return Err(invalid("scalar width parameter"));
                };
                let input = &self.inputs[i];
                let source = match input.kind {
                    EntryInputKind::PushConstant { slot } => ScalarSource::PushConstant {
                        name: input.name.clone(),
                        offset: slot.offset,
                    },
                    _ => {
                        let Some(slot) = input.descriptor_binding() else {
                            return Err(invalid("scalar width binding"));
                        };
                        ScalarSource::Binding {
                            set: slot.set,
                            binding: slot.binding,
                        }
                    }
                };
                let ty = self.src.ty(*ty)?;
                let source_ty = if ty == types::i32() {
                    ScalarType::I32
                } else if ty == uint() {
                    ScalarType::U32
                } else {
                    return Err(invalid("integer width"));
                };
                let value = ScalarExpr::Parameter {
                    source,
                    offset: 0,
                    ty: source_ty,
                };
                if source_ty == ScalarType::U32 {
                    return Ok(value);
                }
                Ok(ScalarExpr::Apply {
                    op: "to-u32".into(),
                    ty: ScalarType::I32,
                    args: vec![ScalarExpr::Apply {
                        op: "max".into(),
                        ty: ScalarType::I32,
                        args: vec![value, ScalarExpr::I32(0)],
                    }],
                })
            }
            ("Intrinsic", [_, id, _, args])
                if self.src.usize(*id)? == catalog().known().length.as_index() =>
            {
                self.count(self.src.vector(*args)?[0])
            }
            _ => Err(OptimizeError::Unsupported("host scalar extent")),
        }
    }
    fn prior(
        &self,
        b: &mut FuncBuilder,
        term: TermId,
    ) -> Result<Option<&(OutputExtent, ValueRef)>, OptimizeError> {
        if !matches!(self.src.app(term)?.0, "Result" | "TupleProj") {
            return Ok(None);
        }
        let value = self.value(b, term)?;
        if let Some(extent) = self.sizes.get(&value) {
            return Ok(Some(extent));
        }
        if let Some(fields) = types::as_soa_tuple(&b.func().value_ref_type(value)) {
            let first = project_field(b, value, 0, &fields[0])?;
            return Ok(self.sizes.get(&first));
        }
        Ok(None)
    }
    fn width(&self, w: TermId) -> Result<ScalarExpr, OptimizeError> {
        match self.src.app(w)? {
            ("OuterLength", [xs]) => self.count(*xs),
            ("ExplicitWidth", [n]) => self.scalar_count(*n),
            _ => Err(invalid("traversal width")),
        }
    }
    fn value(&self, b: &mut FuncBuilder, id: TermId) -> Result<ValueRef, OptimizeError> {
        self.scalars.value(self.src, id, b)
    }
    fn bound(&self, term: TermId) -> Result<ValueRef, OptimizeError> {
        self.bound.get(&term).copied().ok_or_else(|| invalid("evaluated traversal operand"))
    }
    fn invoke(
        &self,
        b: &mut FuncBuilder,
        callback: TermId,
        args: Vec<ValueRef>,
    ) -> Result<ValueRef, OptimizeError> {
        let src = self.src;
        let callable = if let ("Var", [sym, _]) = src.app(callback)? {
            let (_, _, body) =
                src.region_parts(*src.definitions.get(sym).ok_or_else(|| invalid("callback definition"))?)?;
            body
        } else {
            callback
        };
        if let ("BinOp", [_, operator]) = src.app(callable)? {
            let ("Binary", [op]) = src.app(*operator)? else {
                return Err(invalid("combiner operator"));
            };
            let [a, c] = args.as_slice() else {
                return Err(invalid("operator arity"));
            };
            let operator =
                BinaryOperator::try_from(src.text(*op)?).map_err(|_| invalid("combiner operator"))?;
            return binary(b, operator, *a, *c, &b.func().value_ref_type(*a));
        }
        let (formals, body) = callback_body(src, callback)?;
        if args.len() != formals.len() {
            return Err(invalid("callback arity"));
        }
        let mut locals = LookupMap::default();
        for ((sym, ty), value) in formals.into_iter().zip(args) {
            let value =
                if ty == types::bool_type() || matches!(ty, Type::Constructed(TypeName::Tuple(_), _)) {
                    storage_cast(b, value, &ty)?
                } else {
                    value
                };
            locals.insert(sym, value);
        }
        lower_region(src, body, b, &locals)
    }
}

struct Lane<'a, 's, 'db> {
    scope: &'a Scope<'s, 'db>,
    items: Vec<ValueRef>,
    steps: Vec<ValueRef>,
    repeat: Option<ValueRef>,
}
impl Lane<'_, '_, '_> {
    fn value(&self, b: &mut FuncBuilder, id: TermId) -> Result<ValueRef, OptimizeError> {
        let src = self.scope.src;
        match src.app(id)? {
            ("IndexedElement", [n]) => {
                self.items.get(src.usize(*n)?).copied().ok_or_else(|| invalid("indexed element"))
            }
            ("StepValue", [n]) => {
                self.steps.get(src.usize(*n)?).copied().ok_or_else(|| invalid("lane step result"))
            }
            ("BoundValue", [term]) => self.scope.bound(*term),
            ("RowField", [base, i]) => {
                let v = self.value(b, *base)?;
                field(b, v, src.usize(*i)?)
            }
            ("RepeatIndex", []) => self.repeat.ok_or_else(|| invalid("repeat index")),
            _ => Err(invalid("lane value")),
        }
    }
    fn gated(
        &self,
        b: &mut FuncBuilder,
        gate: TermId,
        body: impl FnOnce(&mut FuncBuilder) -> Result<(), OptimizeError>,
    ) -> Result<(), OptimizeError> {
        let mut predicates = Vec::new();
        let mut gate = gate;
        while let ("WhereTrue", [parent, test]) = self.scope.src.app(gate)? {
            predicates.push(*test);
            gate = *parent;
        }
        if self.scope.src.app(gate)?.0 != "FullDomain" {
            return Err(invalid("lane gate"));
        }
        predicates.reverse();
        self.predicates(b, &predicates, body)
    }
    fn predicates(
        &self,
        b: &mut FuncBuilder,
        tests: &[TermId],
        body: impl FnOnce(&mut FuncBuilder) -> Result<(), OptimizeError>,
    ) -> Result<(), OptimizeError> {
        if let Some((&test, rest)) = tests.split_first() {
            let condition = self.value(b, test)?;
            guard_if(b, condition, |b| self.predicates(b, rest, body))
        } else {
            body(b)
        }
    }
    fn run(&mut self, b: &mut FuncBuilder, steps: TermId) -> Result<(), OptimizeError> {
        let src = self.scope.src;
        for &step in src.vector(steps)? {
            let ("InvokeLane", [gate, f, actuals]) = src.app(step)? else {
                return Err(invalid("lane step"));
            };
            if src.app(*gate)?.0 != "FullDomain" {
                return Err(invalid("guarded call in unfused traversal"));
            }
            let args = src.vector(*actuals)?.iter().map(|a| self.value(b, *a)).collect::<Result<_, _>>()?;
            self.steps.push(self.scope.invoke(b, *f, args)?);
        }
        Ok(())
    }
}

fn publish_count(
    b: &mut FuncBuilder,
    length: ValueRef,
    stage: &str,
    next: &mut u32,
    storage: &mut Vec<StorageBindingDecl>,
) -> Result<ScalarExpr, OptimizeError> {
    let binding = BindingRef::new(AUTO_STORAGE_SET, *next);
    *next = next.checked_add(1).ok_or_else(|| invalid("available count binding"))?;
    let table = view(b, binding, &uint(), number(1))?;
    let place = element_place(b, table, number(0))?;
    store(b, place, length)?;
    storage.push(StorageBindingDecl {
        binding,
        role: StorageRole::Intermediate,
        elem_ty: uint(),
        host: StorageHost {
            initial_contents: InitialContents::Zeroed,
            logical_resource: format!("{stage}_count_{}", binding.binding),
            length: bytes(ScalarExpr::U32(1), &uint())?,
        },
    });
    Ok(ScalarExpr::Read {
        source: ScalarSource::Binding {
            set: binding.set,
            binding: binding.binding,
        },
        offset: 0,
        ty: ScalarType::U32,
    })
}

pub(super) fn emit(
    src: &Decode<'_>,
    op: TermId,
    params: &[(SymbolId, Type)],
    inputs: &[EntryInput],
    scalars: &ScalarScope,
    sizes: &LookupMap<ValueRef, (OutputExtent, ValueRef)>,
    b: &mut FuncBuilder,
    targets: &[Target],
    stage: &str,
    module: &mut ModuleInterface,
    next: &mut u32,
) -> Result<(Vec<(OutputExtent, ValueRef)>, Vec<StorageBindingDecl>), OptimizeError> {
    let mut scope = Scope {
        src,
        params,
        inputs,
        scalars,
        sizes,
        bound: LookupMap::default(),
    };
    if let Some(operands) = src.physical.strict_operands.get(&op) {
        for &term in operands {
            let value = scope.value(b, term)?;
            scope.bound.insert(term, value);
        }
    }
    let (target, extra) = targets.split_first().ok_or_else(|| invalid("traversal result"))?;
    let binding = target.binding;
    let element = target.element();
    let (w, indexed, steps, states, publication, initial, action) = match src.app(op)? {
        ("Screma", [w, indexed, steps, states, pubs]) => {
            let [publication] = src.vector(*pubs)? else {
                return Err(invalid("unfused traversal publication"));
            };
            (
                *w,
                *indexed,
                *steps,
                src.vector(*states)?,
                Some(*publication),
                None,
                None,
            )
        }
        ("ApplyWrites", [domain, indexed, steps, dest, action]) => {
            let w = match src.app(*domain)? {
                ("LinearWidth", [w]) => w,
                ("AxisDomain", _) => domain,
                _ => return Err(invalid("write domain")),
            };
            (*w, *indexed, *steps, &[][..], None, Some(*dest), Some(*action))
        }
        _ => return Err(invalid("traversal plan")),
    };
    let (rank, axes) = if let ("AxisDomain", [rank, axes]) = src.app(w)? {
        (
            src.usize(*rank)?,
            src.vector(*axes)?
                .iter()
                .map(|a| src.vector(*a)?.iter().map(|i| src.usize(*i)).collect())
                .collect::<Result<Vec<Vec<_>>, _>>()?,
        )
    } else {
        (0, Vec::new())
    };
    let existing = match src.app(w)? {
        ("OuterLength", [xs]) => scope.prior(b, *xs)?,
        _ => None,
    };
    let (domain, width, mut storage) = if let Some((extent, width)) = existing {
        (extent.clone(), *width, Vec::new())
    } else {
        let count = if rank == 0 { scope.width(w)? } else { ScalarExpr::U32(1) };
        let (width, storage) = device_width(b, &count, stage, module, next)?;
        (OutputExtent::exact(count), width, storage)
    };
    let arrays = src.vector(indexed)?.iter().map(|t| scope.value(b, *t)).collect::<Result<Vec<_>, _>>()?;
    let mut carries = Vec::new();
    for &state in states {
        let ("CarryStep", [gate, seed, f, captures, item]) = src.app(state)? else {
            return Err(invalid("state update"));
        };
        let seed = scope.bound(*seed)?;
        let captures =
            src.vector(*captures)?.iter().map(|t| scope.bound(*t)).collect::<Result<Vec<_>, _>>()?;
        carries.push((variable(b, seed)?, *gate, *f, captures, *item));
    }
    let mut final_state = None;
    let mut series = None;
    let mut cursor = None;
    if let Some(publication) = publication {
        match src.app(publication)? {
            ("FinalValue", [i]) => final_state = Some(src.usize(*i)?),
            ("WriteEach", [gate, source]) => {
                series = Some((*gate, *source));
                if src.app(*gate)?.0 != "FullDomain" {
                    cursor = Some(variable(b, number(0))?);
                }
            }
            _ => return Err(invalid("publication")),
        }
    }
    let (base_extent, output_width) = if let Some(initial) = initial {
        if let Some((extent, n)) = scope.prior(b, initial)? {
            (extent.clone(), *n)
        } else {
            let capacity = scope.count(initial)?;
            let (n, bindings) = device_width(b, &capacity, stage, module, next)?;
            storage.extend(bindings);
            (OutputExtent::exact(capacity), n)
        }
    } else if final_state.is_some() {
        (OutputExtent::exact(ScalarExpr::U32(1)), number(1))
    } else {
        (domain.clone(), width)
    };
    let dest = view(b, binding, element, output_width)?;
    if let Some(initial) = initial {
        let xs = scope.value(b, initial)?;
        serial_range(b, output_width, |b, i| {
            let item = read_item(b, xs, i, element)?;
            let place = element_place(b, dest, i)?;
            store(b, place, item)
        })?;
    }
    let mut extents = Vec::new();
    let mut series_targets = Vec::new();
    if series.is_some() {
        series_targets.push(dest);
        for target in extra {
            series_targets.push(view(b, target.binding, target.element(), output_width)?);
        }
    }
    let aux = match extra {
        _ if action.is_none() => Aux::None,
        [] => Aux::None,
        [records] => {
            extents.push((domain.clone(), width));
            Aux::Rows {
                records: view(b, records.binding, records.element(), width)?,
                cursor: variable(b, number(0))?,
            }
        }
        [counts, flag] => {
            extents.push((base_extent.clone(), output_width));
            extents.push((OutputExtent::exact(ScalarExpr::U32(1)), number(1)));
            let counts = view(b, counts.binding, &uint(), output_width)?;
            serial_range(b, output_width, |b, i| {
                let p = element_place(b, counts, i)?;
                store(b, p, number(0))
            })?;
            let flag = view(b, flag.binding, &uint(), number(1))?;
            let flag = element_place(b, flag, number(0))?;
            store(b, flag, number(0))?;
            let cap = fixed_collection_size(element).ok_or_else(|| invalid("bucket row capacity"))?;
            Aux::Buckets {
                counts,
                flag,
                cap: number(cap as u32),
            }
        }
        _ => return Err(invalid("write result arity")),
    };
    let mut visit = |b: &mut FuncBuilder, index, items| {
        let mut lane = Lane {
            scope: &scope,
            items,
            steps: vec![],
            repeat: None,
        };
        lane.run(b, steps)?;
        for (place, gate, f, captures, item) in &carries {
            lane.gated(b, *gate, |b| {
                let mut args = vec![load(b, *place)?, lane.value(b, *item)?];
                args.extend(captures);
                let value = scope.invoke(b, *f, args)?;
                store(b, *place, value)
            })?;
        }
        if let Some((gate, source)) = series {
            lane.gated(b, gate, |b| {
                let value = match src.app(source)? {
                    ("FromLane", [item]) => lane.value(b, *item)?,
                    ("InclusiveState", [i]) => load(
                        b,
                        carries.get(src.usize(*i)?).ok_or_else(|| invalid("state index"))?.0,
                    )?,
                    _ => return Err(invalid("series value")),
                };
                let position = if let Some(p) = cursor { load(b, p)? } else { index };
                for (i, &target) in series_targets.iter().enumerate() {
                    let item = if series_targets.len() == 1 { value } else { field(b, value, i)? };
                    let place = element_place(b, target, position)?;
                    store(b, place, item)?;
                }
                if let Some(p) = cursor {
                    let next = binary(b, BinaryOperator::Add, position, number(1), &uint())?;
                    store(b, p, next)?;
                }
                Ok(())
            })?;
        }
        if let Some(action) = action {
            lane.write(b, action, dest, output_width, element, &aux, index)?;
        }
        Ok(())
    };
    if rank == 0 {
        serial_range(b, width, |b, i| {
            let items =
                arrays.iter().map(|&xs| coordinates(b, xs, &[0], &[i])).collect::<Result<_, _>>()?;
            visit(b, i, items)
        })?;
    } else {
        ranked(b, &arrays, &axes, rank, &mut Vec::new(), &mut visit)?;
    }
    if let Some(i) = final_state {
        let value = load(b, carries.get(i).ok_or_else(|| invalid("final state"))?.0)?;
        let results = publish_value(b, value, targets, sizes)?;
        return Ok((results, storage));
    }
    let output = if let Some(p) = cursor {
        let n = load(b, p)?;
        (
            OutputExtent {
                live: publish_count(b, n, stage, next, &mut storage)?,
                capacity: base_extent.capacity,
            },
            n,
        )
    } else {
        (base_extent, output_width)
    };
    if series.is_some() {
        return Ok((vec![output; targets.len()], storage));
    }
    extents.insert(0, output);
    Ok((extents, storage))
}

impl Lane<'_, '_, '_> {
    fn write(
        &self,
        b: &mut FuncBuilder,
        action: TermId,
        dest: ValueRef,
        length: ValueRef,
        element: &Type,
        aux: &Aux,
        index: ValueRef,
    ) -> Result<(), OptimizeError> {
        let src = self.scope.src;
        match src.app(action)? {
            ("ReplaceAt", [key, item]) | ("AccumulateAt", [key, item, ..]) => {
                let key = self.value(b, *key)?;
                let key = integer_cast(b, key, &uint())?;
                let valid = binary(b, BinaryOperator::Less, key, length, &types::bool_type())?;
                guard_if(b, valid, |b| {
                    let mut value = self.value(b, *item)?;
                    if let ("AccumulateAt", [_, _, _, f, captures]) = src.app(action)? {
                        let mut args = vec![read_element(b, dest, key, element)?, value];
                        for &t in src.vector(*captures)? {
                            args.push(self.scope.bound(t)?);
                        }
                        value = self.scope.invoke(b, *f, args)?;
                    }
                    let place = element_place(b, dest, key)?;
                    store(b, place, value)
                })
            }
            ("RepeatEmissions", [count, steps, child]) => {
                let n = self.value(b, *count)?;
                let positive = binary(
                    b,
                    BinaryOperator::Greater,
                    n,
                    ValueRef::Const(ConstantValue::I32(0)),
                    &types::bool_type(),
                )?;
                guard_if(b, positive, |b| {
                    let length_bound = integer_cast(b, n, &uint())?;
                    serial_range(b, length_bound, |b, j| {
                        let mut inner = Lane {
                            scope: self.scope,
                            items: self.items.clone(),
                            steps: self.steps.clone(),
                            repeat: Some(integer_cast(b, j, &types::i32())?),
                        };
                        inner.run(b, *steps)?;
                        inner.write(b, *child, dest, length, element, aux, index)
                    })
                })
            }
            ("WhenWriting", [gate, child]) => self.gated(b, *gate, |b| {
                self.write(b, *child, dest, length, element, aux, index)
            }),
            ("ReserveWholeRow", [row, side]) => {
                let Aux::Rows { records, cursor } = aux else {
                    return Err(invalid("row publication"));
                };
                let row = self.value(b, *row)?;
                let side = self.value(b, *side)?;
                let n = array_length(b, row)?;
                let start = load(b, *cursor)?;
                let remaining = binary(b, BinaryOperator::Subtract, length, start, &uint())?;
                let fits = binary(b, BinaryOperator::LessEqual, n, remaining, &types::bool_type())?;
                guard_if(b, fits, |b| {
                    let end = binary(b, BinaryOperator::Add, start, n, &uint())?;
                    store(b, *cursor, end)?;
                    serial_range(b, n, |b, j| {
                        let at = binary(b, BinaryOperator::Add, start, j, &uint())?;
                        let v = read_item(b, row, j, element)?;
                        let p = element_place(b, dest, at)?;
                        store(b, p, v)
                    })
                })?;
                let start = integer_cast(b, start, &types::i32())?;
                let start = b
                    .push_inst(
                        InstKind::select(ValueRef::Const(ConstantValue::I32(-1)), start, fits),
                        types::i32(),
                    )?
                    .into();
                let used = b.push_inst(InstKind::select(number(0), n, fits), uint())?.into();
                let used = integer_cast(b, used, &types::i32())?;
                let handle = pair(b, start, used)?;
                let record = pair(b, handle, side)?;
                let p = element_place(b, *records, index)?;
                store(b, p, record)
            }
            ("AppendAtKey", [key, item]) => {
                let Aux::Buckets { counts, flag, cap } = aux else {
                    return Err(invalid("bucket publication"));
                };
                let key = self.value(b, *key)?;
                let key = integer_cast(b, key, &uint())?;
                bounded(b, key, length, *flag, |b| {
                    let place = element_place(b, *counts, key)?;
                    let offset = load(b, place)?;
                    let next = binary(b, BinaryOperator::Add, offset, number(1), &uint())?;
                    store(b, place, next)?;
                    bounded(b, offset, *cap, *flag, |b| {
                        let row = element_place(b, dest, key)?;
                        let ty = b
                            .place_elem_ty(row)
                            .elem_type()
                            .cloned()
                            .ok_or_else(|| invalid("bucket element"))?;
                        let result = b.new_place(ty);
                        b.push_void_inst(InstKind::PlaceIndex {
                            place: row,
                            index: offset,
                            result,
                        })?;
                        let v = self.value(b, *item)?;
                        store(b, result, v)
                    })
                })
            }
            _ => Err(invalid("destination action")),
        }
    }
}

enum Aux {
    None,
    Rows {
        records: ValueRef,
        cursor: PlaceId,
    },
    Buckets {
        counts: ValueRef,
        flag: PlaceId,
        cap: ValueRef,
    },
}

fn pair(b: &mut FuncBuilder, a: ValueRef, c: ValueRef) -> Result<ValueRef, OptimizeError> {
    let ty = types::tuple(vec![b.func().value_ref_type(a), b.func().value_ref_type(c)]);
    Ok(b.push_inst(
        InstKind::Op {
            tag: OpTag::Tuple,
            operands: vec![a, c],
        },
        ty,
    )?
    .into())
}
fn bounded(
    b: &mut FuncBuilder,
    i: ValueRef,
    n: ValueRef,
    flag: PlaceId,
    body: impl FnOnce(&mut FuncBuilder) -> Result<(), OptimizeError>,
) -> Result<(), OptimizeError> {
    let invalid = binary(b, BinaryOperator::GreaterEqual, i, n, &types::bool_type())?;
    guard_if(b, invalid, |b| store(b, flag, number(1)))?;
    let valid = binary(b, BinaryOperator::Less, i, n, &types::bool_type())?;
    guard_if(b, valid, body)
}
fn coordinates(
    b: &mut FuncBuilder,
    mut xs: ValueRef,
    axes: &[usize],
    coords: &[ValueRef],
) -> Result<ValueRef, OptimizeError> {
    for &axis in axes {
        let i = *coords.get(axis).ok_or_else(|| invalid("input axis"))?;
        let elem = collection_element(&b.func().value_ref_type(xs))
            .ok_or_else(|| invalid("indexed element type"))?;
        xs = read_item(b, xs, i, &elem)?;
    }
    Ok(xs)
}
fn ranked(
    b: &mut FuncBuilder,
    arrays: &[ValueRef],
    axes: &[Vec<usize>],
    rank: usize,
    coords: &mut Vec<ValueRef>,
    visit: &mut impl FnMut(&mut FuncBuilder, ValueRef, Vec<ValueRef>) -> Result<(), OptimizeError>,
) -> Result<(), OptimizeError> {
    let axis = coords.len();
    if axis == rank {
        let items = arrays
            .iter()
            .zip(axes)
            .map(|(&xs, mapping)| coordinates(b, xs, mapping, coords))
            .collect::<Result<_, _>>()?;
        return visit(b, number(0), items);
    }
    let (xs, prefix) = arrays
        .iter()
        .zip(axes)
        .find_map(|(&xs, mapping)| {
            let i = mapping.iter().position(|&j| j == axis)?;
            mapping[..i].iter().all(|&j| j < axis).then_some((xs, &mapping[..i]))
        })
        .ok_or_else(|| invalid("ranked iteration axis"))?;
    let source = coordinates(b, xs, prefix, coords)?;
    let n = array_length(b, source)?;
    serial_range(b, n, |b, i| {
        coords.push(i);
        let result = ranked(b, arrays, axes, rank, coords, visit);
        coords.pop();
        result
    })
}

pub(super) fn publish_value(
    b: &mut FuncBuilder,
    value: ValueRef,
    targets: &[Target],
    sizes: &LookupMap<ValueRef, (OutputExtent, ValueRef)>,
) -> Result<Vec<(OutputExtent, ValueRef)>, OptimizeError> {
    let mut results = Vec::new();
    for (i, target) in targets.iter().enumerate() {
        let value = if targets.len() == 1 { value } else { field(b, value, i)? };
        let is_array = types::strip_existentials(&target.ty).is_array();
        let (extent, n) = if !is_array {
            (OutputExtent::exact(ScalarExpr::U32(1)), number(1))
        } else if let Some(size) = sizes.get(&value) {
            size.clone()
        } else {
            let Some(n) = fixed_collection_size(&b.func().value_ref_type(value)) else {
                return Err(invalid("returned collection extent"));
            };
            let n = u32::try_from(n).map_err(|_| invalid("array length"))?;
            (OutputExtent::exact(ScalarExpr::U32(n)), number(n))
        };
        let dest = view(b, target.binding, target.element(), n)?;
        if is_array {
            serial_range(b, n, |b, i| {
                let item = read_item(b, value, i, target.element())?;
                let p = element_place(b, dest, i)?;
                store(b, p, item)
            })?;
        } else {
            let p = element_place(b, dest, number(0))?;
            store(b, p, value)?;
        }
        results.push((extent, n));
    }
    Ok(results)
}
