//! Bind indexed elements, advance per-lane state, and publish each result in source order.
use super::super::values::{
    array_length, binary, callback_body, guard_if, integer_cast, project_field, read_item, serial_range,
    storage_cast, ScalarScope,
};
use super::super::values::{element_place, lower_region, store};
use super::memory::{bytes, input_length_expr, view};
use super::{device_width, Target};
use crate::builtins::catalog;
use crate::egglog::collections::{collection_element, fixed_collection_size};
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::host::{InitialContents, ModuleInterface, ScalarExpr, ScalarSource, ScalarType};
use crate::interface::lowering::AUTO_STORAGE_SET;
use crate::interface::publish::{EntryInput, StorageBindingDecl, StorageHost};
use crate::interface::StorageRole;
use crate::op::BinaryOperator;
use crate::op::OpTag;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, ValueRef};
use crate::ssa::types::{InstKind, PlaceId};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{BindingRef, LookupMap, SymbolId};
use egglog_engine::{Core, Read, TermId};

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
    fn bind(&mut self, b: &mut FuncBuilder, op: TermId) -> Result<(), OptimizeError> {
        if let Some(operands) = self.src.physical.strict_operands.get(&op) {
            for &term in operands {
                let value = self.value(b, term)?;
                self.bound.insert(term, value);
            }
        }
        Ok(())
    }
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
            ("Intrinsic", [_, id, _, args])
                if self.src.usize(*id)? == catalog().known().length.as_index() =>
            {
                self.count(self.src.vector(*args)?[0])
            }
            _ => super::extent::count(self.src, self.scalars, self.params, self.inputs, term),
        }
    }
    fn prior(
        &self,
        b: &mut FuncBuilder,
        term: TermId,
    ) -> Result<Option<(OutputExtent, ValueRef)>, OptimizeError> {
        if !matches!(self.src.app(term)?.0, "Result" | "TupleProj") {
            return Ok(None);
        }
        let value = self.value(b, term)?;
        if let Some(extent) = self.sizes.get(&value) {
            return Ok(Some(extent.clone()));
        }
        if let Some(fields) = types::as_soa_tuple(&b.func().value_ref_type(value)) {
            let first = project_field(b, value, 0, &fields[0])?;
            return Ok(self.sizes.get(&first).cloned());
        }
        let ty = b.func().value_ref_type(value);
        if ty
            .array_variant()
            .is_some_and(|v| types::is_array_variant_composite(v) || types::is_array_variant_view(v))
        {
            if let Some(n) = fixed_collection_size(&ty).and_then(|n| u32::try_from(n).ok()) {
                return Ok(Some((OutputExtent::exact(ScalarExpr::U32(n)), number(n))));
            }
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

#[derive(Clone, Copy)]
enum StepResult {
    Value(ValueRef),
    Guarded(PlaceId),
}

struct Lane<'a, 's, 'db> {
    scope: &'a Scope<'s, 'db>,
    items: Vec<ValueRef>,
    steps: Vec<StepResult>,
    repeat: Option<ValueRef>,
}
impl Lane<'_, '_, '_> {
    fn value(&self, b: &mut FuncBuilder, id: TermId) -> Result<ValueRef, OptimizeError> {
        let src = self.scope.src;
        match src.app(id)? {
            ("IndexedElement", [n]) => {
                self.items.get(src.usize(*n)?).copied().ok_or_else(|| invalid("indexed element"))
            }
            ("StepValue", [n]) => match self.steps.get(src.usize(*n)?) {
                Some(StepResult::Value(value)) => Ok(*value),
                Some(StepResult::Guarded(place)) => load(b, *place),
                None => Err(invalid("lane step result")),
            },
            ("BoundValue", [term]) => self.scope.bound(*term),
            ("RowField", [base, i]) => {
                let v = self.value(b, *base)?;
                field(b, v, src.usize(*i)?)
            }
            ("RepeatIndex", []) => self.repeat.ok_or_else(|| invalid("repeat index")),
            _ => Err(invalid("lane value")),
        }
    }
    fn published(
        &self,
        b: &mut FuncBuilder,
        source: TermId,
        carries: &[Carry],
    ) -> Result<ValueRef, OptimizeError> {
        match self.scope.src.app(source)? {
            ("FromLane", [item]) => self.value(b, *item),
            ("InclusiveState", [i]) => load(
                b,
                carries.get(self.scope.src.usize(*i)?).ok_or_else(|| invalid("state index"))?.0,
            ),
            ("ApplySeries", [callback, source]) => {
                let value = self.published(b, *source, carries)?;
                self.scope.invoke(b, *callback, vec![value])
            }
            _ => Err(invalid("series value")),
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
            let invoke = |b: &mut FuncBuilder| {
                let args =
                    src.vector(*actuals)?.iter().map(|a| self.value(b, *a)).collect::<Result<_, _>>()?;
                self.scope.invoke(b, *f, args)
            };
            let result = if src.app(*gate)?.0 == "FullDomain" {
                StepResult::Value(invoke(b)?)
            } else {
                let ty = match src.app(*f)? {
                    ("Lambda", [ty, ..]) | ("BinOp", [ty, _]) | ("Var", [_, ty]) => ty,
                    _ => return Err(invalid("guarded callback type")),
                };
                let (_, result_ty) = types::extract_function_signature(&src.ty(*ty)?);
                let place = b.new_place(result_ty);
                b.push_void_inst(InstKind::Alloca { result: place })?;
                self.gated(b, *gate, |b| {
                    let value = invoke(b)?;
                    store(b, place, value)
                })?;
                StepResult::Guarded(place)
            };
            self.steps.push(result);
        }
        Ok(())
    }
}

type Carry = (PlaceId, TermId, TermId, Vec<ValueRef>, TermId);
fn init_carries(
    scope: &Scope<'_, '_>,
    b: &mut FuncBuilder,
    states: &[TermId],
) -> Result<Vec<Carry>, OptimizeError> {
    let src = scope.src;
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
    Ok(carries)
}
fn advance(lane: &Lane<'_, '_, '_>, b: &mut FuncBuilder, carries: &[Carry]) -> Result<(), OptimizeError> {
    for (place, gate, f, captures, item) in carries {
        lane.gated(b, *gate, |b| {
            let mut args = vec![load(b, *place)?, lane.value(b, *item)?];
            args.extend(captures);
            let value = lane.scope.invoke(b, *f, args)?;
            store(b, *place, value)
        })?;
    }
    Ok(())
}
fn local_element(src: &Decode<'_>, site: i64, axis: i64, element: &Type) -> Result<Type, OptimizeError> {
    if !element.is_array() {
        return Ok(element.clone());
    }
    let n = src.graph.read(|db| -> Result<_, OptimizeError> {
        Ok(db
            .lookup("StaticResultExtent", (site, axis))?
            .and_then(|v| usize::try_from(db.value_to_base::<i64>(v)).ok()))
    })?;
    match (n, element.elem_type(), element.array_rank()) {
        (Some(n), Some(inner), Some(1)) => {
            Ok(types::sized_array(n, local_element(src, site, axis + 1, inner)?))
        }
        _ => Ok(element.clone()),
    }
}

pub(in crate::egglog::to_ssa) fn local(
    src: &Decode<'_>,
    scalars: &ScalarScope,
    b: &mut FuncBuilder,
    op: TermId,
    site: i64,
    ty: &Type,
) -> Result<ValueRef, OptimizeError> {
    let mut scope = Scope {
        src,
        scalars,
        bound: LookupMap::default(),
        sizes: &LookupMap::default(),
        params: &[],
        inputs: &[],
    };
    scope.bind(b, op)?;
    let (w, inputs, steps, states, outputs, write) = match src.app(op)? {
        ("Screma", [w, inputs, steps, states, outputs]) => (
            w,
            inputs,
            steps,
            src.vector(*states)?,
            src.vector(*outputs)?,
            None,
        ),
        ("ApplyWrites", [domain, inputs, steps, initial, action]) => {
            let ("LinearWidth", [w]) = src.app(*domain)? else {
                return Err(OptimizeError::Unsupported("ranked local writes"));
            };
            let initial = scope.value(b, *initial)?;
            let ty = b.func().value_ref_type(initial);
            let cap = fixed_collection_size(&ty)
                .ok_or(OptimizeError::Unsupported("unbounded local destination"))?;
            let elem = collection_element(&ty).ok_or_else(|| invalid("local destination element"))?;
            let data = if ty.array_variant().is_some_and(types::is_array_variant_composite) {
                initial
            } else {
                storage_cast(b, initial, &types::sized_array(cap, elem.clone()))?
            };
            let n = array_length(b, initial)?;
            (
                w,
                inputs,
                steps,
                &[][..],
                &[][..],
                Some((variable(b, data)?, n, elem, *action)),
            )
        }
        _ => return Err(invalid("local traversal")),
    };
    let ("OuterLength", [source]) = src.app(*w)? else {
        return Err(OptimizeError::Unsupported("local explicit width"));
    };
    let source = scope.value(b, *source)?;
    let fixed_width = src.physical.static_widths.get(&op).copied();
    let width = match fixed_width {
        Some(n) => number(n),
        None => array_length(b, source)?,
    };
    let arrays =
        src.vector(*inputs)?.iter().map(|id| scope.value(b, *id)).collect::<Result<Vec<_>, _>>()?;
    let carries = init_carries(&scope, b, states)?;
    let publication = match outputs {
        [publication] => Some(src.app(*publication)?),
        [] if write.is_some() => None,
        _ => return Err(invalid("local traversal publications")),
    };
    let buffer = if let Some(("WriteEach", [gate, _])) = publication {
        let input_ty = b.func().value_ref_type(source);
        let capacity = fixed_width
            .map(|n| n as usize)
            .or_else(|| fixed_collection_size(&input_ty))
            .ok_or(OptimizeError::Unsupported("unbounded local array publication"))?;
        let element = types::strip_existentials(ty)
            .elem_type()
            .ok_or_else(|| invalid("local publication element"))?
            .clone();
        let element = local_element(src, site, 1, &element)?;
        let place = b.new_place(types::sized_array(capacity, element.clone()));
        b.push_void_inst(InstKind::Alloca { result: place })?;
        let compact = src.app(*gate)?.0 != "FullDomain"
            || input_ty.array_variant().is_some_and(types::is_array_variant_bounded);
        let cursor = if compact { Some(variable(b, number(0))?) } else { None };
        Some((place, element, capacity, cursor))
    } else {
        None
    };
    serial_range(b, width, |b, i| {
        let items = arrays.iter().map(|&xs| coordinates(b, xs, &[0], &[i])).collect::<Result<_, _>>()?;
        let mut lane = Lane {
            scope: &scope,
            items,
            steps: vec![],
            repeat: None,
        };
        lane.run(b, *steps)?;
        advance(&lane, b, &carries)?;
        if let Some((dest, n, element, action)) = &write {
            lane.write(b, *action, WriteTarget::Local(*dest), *n, element, &Aux::None, i)?;
        }
        if let (Some((place, element, _, cursor)), Some(("WriteEach", [gate, source]))) =
            (&buffer, publication)
        {
            lane.gated(b, *gate, |b| {
                let value = lane.published(b, *source, &carries)?;
                let index = if let Some(p) = cursor { load(b, *p)? } else { i };
                let result = b.new_place(element.clone());
                b.push_void_inst(InstKind::PlaceIndex {
                    place: *place,
                    index,
                    result,
                })?;
                store(b, result, value)?;
                if let Some(p) = cursor {
                    let next = binary(b, BinaryOperator::Add, index, number(1), &uint())?;
                    store(b, *p, next)?;
                }
                Ok(())
            })?;
        }
        Ok(())
    })?;
    if let Some((dest, ..)) = write {
        return load(b, dest);
    }
    match (buffer, publication) {
        (Some((place, element, capacity, cursor)), _) => {
            let data = load(b, place)?;
            let Some(cursor) = cursor else { return Ok(data) };
            let len = load(b, cursor)?;
            let len = integer_cast(b, len, &types::i32())?;
            let bounded = types::make_array1(
                element,
                types::array_variant_bounded(),
                Type::Constructed(TypeName::Size(capacity), vec![]),
                types::no_buffer(),
            );
            Ok(b.push_inst(
                InstKind::Op {
                    tag: OpTag::Tuple,
                    operands: vec![data, len],
                },
                bounded,
            )?
            .into())
        }
        (_, Some(("FinalValue", [i]))) => load(
            b,
            carries.get(src.usize(*i)?).ok_or_else(|| invalid("final state"))?.0,
        ),
        _ => Err(invalid("local traversal publication")),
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
    scope.bind(b, op)?;
    let (target, extra) = targets.split_first().ok_or_else(|| invalid("traversal result"))?;

    let element = target.element();
    let (w, indexed, steps, states, publications, initial, action) = match src.app(op)? {
        ("Screma", [w, indexed, steps, states, pubs]) => {
            let publications = src.vector(*pubs)?;
            if publications.is_empty() {
                return Err(invalid("traversal without publications"));
            }
            (
                *w,
                *indexed,
                *steps,
                src.vector(*states)?,
                publications,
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
            (*w, *indexed, *steps, &[][..], &[][..], Some(*dest), Some(*action))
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
        (extent, width, Vec::new())
    } else {
        let count = if rank == 0 { scope.width(w)? } else { ScalarExpr::U32(1) };
        let (width, storage) = device_width(b, &count, stage, module, next)?;
        (OutputExtent::exact(count), width, storage)
    };
    let arrays = src.vector(indexed)?.iter().map(|t| scope.value(b, *t)).collect::<Result<Vec<_>, _>>()?;
    let carries = init_carries(&scope, b, states)?;
    let mut final_state = None;
    let mut series = None;
    let mut cursor = None;
    let mut dense_fields = Vec::new();
    let mut final_fields = Vec::new();
    let mut field_extents = Vec::new();
    if publications.len() > 1 {
        if publications.len() != targets.len() {
            return Err(invalid("publication target count"));
        }
        for (&publication, target) in publications.iter().zip(targets) {
            match src.app(publication)? {
                ("WriteEach", [gate, value]) if src.app(*gate)?.0 == "FullDomain" => {
                    dense_fields.push((*value, target.view(b, width)?));
                    field_extents.push((domain.clone(), width));
                }
                ("FinalValue", [i]) => {
                    let carry = carries.get(src.usize(*i)?).ok_or_else(|| invalid("final state"))?;
                    final_fields.push((carry.0, target.view(b, number(1))?));
                    field_extents.push((OutputExtent::exact(ScalarExpr::U32(1)), number(1)));
                }
                _ => return Err(invalid("multi-result publication")),
            }
        }
    } else if let [publication] = publications {
        match src.app(*publication)? {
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
            (extent, n)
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
    let dest = target.view(b, output_width)?;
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
            series_targets.push(target.view(b, output_width)?);
        }
    }
    let aux = match extra {
        _ if action.is_none() => Aux::None,
        [] => Aux::None,
        [records] => {
            extents.push((domain.clone(), width));
            Aux::Rows {
                records: records.view(b, width)?,
                cursor: variable(b, number(0))?,
            }
        }
        [counts, flag] => {
            extents.push((base_extent.clone(), output_width));
            extents.push((OutputExtent::exact(ScalarExpr::U32(1)), number(1)));
            let counts = counts.view(b, output_width)?;
            serial_range(b, output_width, |b, i| {
                let p = element_place(b, counts, i)?;
                store(b, p, number(0))
            })?;
            let flag = flag.view(b, number(1))?;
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
        advance(&lane, b, &carries)?;
        if let Some((gate, source)) = series {
            lane.gated(b, gate, |b| {
                let value = lane.published(b, source, &carries)?;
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
        for &(source, target) in &dense_fields {
            let value = lane.published(b, source, &carries)?;
            let place = element_place(b, target, index)?;
            store(b, place, value)?;
        }
        if let Some(action) = action {
            lane.write(
                b,
                action,
                WriteTarget::Storage(dest),
                output_width,
                element,
                &aux,
                index,
            )?;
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
    if !field_extents.is_empty() {
        for (state, target) in final_fields {
            let value = load(b, state)?;
            let place = element_place(b, target, number(0))?;
            store(b, place, value)?;
        }
        return Ok((field_extents, storage));
    }
    if let Some(i) = final_state {
        let value = load(b, carries.get(i).ok_or_else(|| invalid("final state"))?.0)?;
        let results = publish_value(b, value, targets, sizes, |b, v| {
            forwarded_extent(b, v, scalars, params, inputs, stage, module, next, &mut storage)
        })?;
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

#[derive(Clone, Copy)]
enum WriteTarget {
    Storage(ValueRef),
    Local(PlaceId),
}

impl WriteTarget {
    fn element(self, b: &mut FuncBuilder, index: ValueRef, ty: &Type) -> Result<PlaceId, OptimizeError> {
        match self {
            Self::Storage(view) => element_place(b, view, index),
            Self::Local(place) => {
                let result = b.new_place(ty.clone());
                b.push_void_inst(InstKind::PlaceIndex { place, index, result })?;
                Ok(result)
            }
        }
    }
}

impl Lane<'_, '_, '_> {
    fn write(
        &self,
        b: &mut FuncBuilder,
        action: TermId,
        dest: WriteTarget,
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
                    let place = dest.element(b, key, element)?;
                    let mut value = self.value(b, *item)?;
                    if let ("AccumulateAt", [_, _, _, f, captures]) = src.app(action)? {
                        let old = load(b, place)?;
                        let mut args = vec![storage_cast(b, old, element)?, value];
                        for &t in src.vector(*captures)? {
                            args.push(self.scope.bound(t)?);
                        }
                        value = self.scope.invoke(b, *f, args)?;
                    }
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
                        let p = dest.element(b, at, element)?;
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
                        let row = dest.element(b, key, element)?;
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

pub(super) fn forwarded_extent(
    b: &mut FuncBuilder,
    value: ValueRef,
    scalars: &ScalarScope,
    params: &[(SymbolId, Type)],
    inputs: &[EntryInput],
    stage: &str,
    module: &mut ModuleInterface,
    next: &mut u32,
    storage: &mut Vec<StorageBindingDecl>,
) -> Result<(OutputExtent, ValueRef), OptimizeError> {
    let input = params
        .iter()
        .zip(inputs)
        .find(|((symbol, _), _)| scalars.locals.get(symbol) == Some(&value))
        .map(|(_, input)| input)
        .ok_or_else(|| invalid("returned collection extent"))?;
    let count = input_length_expr(input)?;
    let (n, bindings) = device_width(b, &count, stage, module, next)?;
    storage.extend(bindings);
    Ok((OutputExtent::exact(count), n))
}
pub(super) fn publish_value(
    b: &mut FuncBuilder,
    value: ValueRef,
    targets: &[Target],
    sizes: &LookupMap<ValueRef, (OutputExtent, ValueRef)>,
    mut forwarded: impl FnMut(&mut FuncBuilder, ValueRef) -> Result<(OutputExtent, ValueRef), OptimizeError>,
) -> Result<Vec<(OutputExtent, ValueRef)>, OptimizeError> {
    let mut results = Vec::new();
    for (i, target) in targets.iter().enumerate() {
        let value = if targets.len() == 1 { value } else { field(b, value, i)? };
        let is_array = types::strip_existentials(&target.ty).is_array();
        let (extent, n) = if !is_array {
            (OutputExtent::exact(ScalarExpr::U32(1)), number(1))
        } else if let Some(size) = sizes.get(&value) {
            size.clone()
        } else if let Some(n) = fixed_collection_size(&b.func().value_ref_type(value)) {
            let n = u32::try_from(n).map_err(|_| invalid("array length"))?;
            (OutputExtent::exact(ScalarExpr::U32(n)), number(n))
        } else {
            forwarded(b, value)?
        };
        let dest = target.view(b, n)?;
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
