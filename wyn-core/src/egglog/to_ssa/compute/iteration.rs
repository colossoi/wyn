//! Bind indexed elements, advance per-lane state, and publish each result in source order.
use super::super::values::{
    array_length, binary, guard_if, integer_cast, pack, project_field, read_item, serial_range,
    storage_cast, tuple, ScalarScope,
};
use super::super::values::{element_place, store};
use super::array_view::Shape;
use super::memory::BindingAllocator;
use super::{ArrayView, Destination, Dimension, Target};
use crate::egglog::collections::{collection_element, fixed_collection_size};
use crate::egglog::extract::event_number;
use crate::egglog::extract::Publication as PlannedPublication;
use crate::egglog::extract::{invalid, Decode, WriteRoles};
use crate::egglog::region::Event;
use crate::egglog::OptimizeError;
use crate::host::ScalarExpr;
use crate::interface::publish::EntryInput;
use crate::op::BinaryOperator;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, ValueRef};
use crate::ssa::types::{InstKind, PlaceId};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{LookupMap, SymbolId};
use egglog_engine::TermId;
use std::borrow::Cow;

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
pub(super) fn field(b: &mut FuncBuilder, value: ValueRef, i: usize) -> Result<ValueRef, OptimizeError> {
    let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) =
        b.func().value_ref_type(value)
    else {
        return Err(invalid("product field"));
    };
    let ty = fields.get(i).ok_or_else(|| invalid("product field index"))?;
    project_field(b, value, i as u32, ty)
}

#[derive(Clone, Copy)]
struct Scope<'a, 'db> {
    src: &'a Decode<'db>,
    scalars: &'a ScalarScope,
    bound: &'a LookupMap<TermId, ValueRef>,
    params: &'a [(SymbolId, Type)],
    inputs: &'a [EntryInput],
}
fn strict_operands(
    src: &Decode<'_>,
    scalars: &ScalarScope,
    b: &mut FuncBuilder,
    op: TermId,
) -> Result<LookupMap<TermId, ValueRef>, OptimizeError> {
    let mut bound = LookupMap::default();
    if let Some(operands) = src.physical.strict_operands.get(&op) {
        for &term in operands {
            bound.insert(term, scalars.value(src, term, b)?);
        }
    }
    Ok(bound)
}

impl Scope<'_, '_> {
    fn scalar_count(&self, term: TermId) -> Result<ScalarExpr, OptimizeError> {
        super::extent::count(self.src, self.params, self.inputs, term)
    }
    fn prior(&self, b: &mut FuncBuilder, term: TermId) -> Result<Option<Shape>, OptimizeError> {
        let value = self.value(b, term)?;
        Shape::operand(self.src, self.scalars, b, term, value)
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
        self.callback_result(b, callback, args).map(|(value, _)| value)
    }
    fn callback_result(
        &self,
        b: &mut FuncBuilder,
        callback: TermId,
        args: Vec<ValueRef>,
    ) -> Result<(ValueRef, Vec<ArrayView>), OptimizeError> {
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
            return Ok((
                binary(b, operator, *a, *c, &b.func().value_ref_type(*a))?,
                Vec::new(),
            ));
        }
        let (mut child, body) = self.scalars.bind_callback(src, b, callback, &args)?;
        let value = child.region(src, body, b)?;
        let mut views = Vec::new();
        child.result_views(src, src.schedule(body)?.result, value, b, &mut views)?;
        Ok((value, views))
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
                carries.get(self.scope.src.usize(*i)?).ok_or_else(|| invalid("state index"))?.place,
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
        let scope = self.scope;
        self.run_with(b, steps, |b, _, _, f, args| scope.invoke(b, f, args))
    }
    fn run_with(
        &mut self,
        b: &mut FuncBuilder,
        steps: TermId,
        mut invoke_step: impl FnMut(
            &mut FuncBuilder,
            usize,
            TermId,
            TermId,
            Vec<ValueRef>,
        ) -> Result<ValueRef, OptimizeError>,
    ) -> Result<(), OptimizeError> {
        let src = self.scope.src;
        for (i, &step) in src.vector(steps)?.iter().enumerate() {
            let ("InvokeLane", [gate, f, actuals]) = src.app(step)? else {
                return Err(invalid("lane step"));
            };
            let mut invoke = |b: &mut FuncBuilder| {
                let args =
                    src.vector(*actuals)?.iter().map(|a| self.value(b, *a)).collect::<Result<_, _>>()?;
                invoke_step(b, i, *gate, *f, args)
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
                    store_private(b, place, value, self.scope.scalars.arrays.get(&value))
                })?;
                StepResult::Guarded(place)
            };
            self.steps.push(result);
        }
        Ok(())
    }
}

struct Carry {
    place: PlaceId,
    seed: TermId,
    gate: TermId,
    callback: TermId,
    captures: Vec<ValueRef>,
    item: TermId,
}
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
        let value = scope.bound(*seed)?;
        let captures =
            src.vector(*captures)?.iter().map(|t| scope.bound(*t)).collect::<Result<Vec<_>, _>>()?;
        carries.push(Carry {
            place: variable(b, value)?,
            seed: *seed,
            gate: *gate,
            callback: *f,
            captures,
            item: *item,
        });
    }
    Ok(carries)
}
fn advance(lane: &Lane<'_, '_, '_>, b: &mut FuncBuilder, carries: &[Carry]) -> Result<(), OptimizeError> {
    for Carry {
        place,
        gate,
        callback: f,
        captures,
        item,
        ..
    } in carries
    {
        lane.gated(b, *gate, |b| {
            let mut args = vec![load(b, *place)?, lane.value(b, *item)?];
            args.extend(captures);
            let value = lane.scope.invoke(b, *f, args)?;
            store(b, *place, value)
        })?;
    }
    Ok(())
}
enum Space {
    Input(TermId),
    Count(TermId),
    Axes {
        bounds: Vec<ValueRef>,
        axes: Vec<Vec<usize>>,
    },
}
struct Traversal<'a> {
    space: Space,
    indexed: Vec<ValueRef>,
    steps: TermId,
    carries: Vec<Carry>,
    publications: &'a [TermId],
    write: Option<(TermId, TermId, WriteRoles)>,
}
impl<'a> Traversal<'a> {
    fn prepare(
        src: &'a Decode<'_>,
        op: TermId,
        scope: &Scope<'_, '_>,
        b: &mut FuncBuilder,
    ) -> Result<Self, OptimizeError> {
        let (indexed, steps, states, publications, write) = match src.app(op)? {
            ("Screma", [_, xs, steps, states, pubs]) => {
                (*xs, *steps, src.vector(*states)?, src.vector(*pubs)?, None)
            }
            ("ApplyWrites", [_, xs, steps, dest, action]) => (
                *xs,
                *steps,
                &[][..],
                &[][..],
                Some((
                    *dest,
                    *action,
                    *src.physical.write_roles.get(action).ok_or_else(|| invalid("write outputs"))?,
                )),
            ),
            _ => return Err(invalid("traversal")),
        };
        let operands = src.vector(indexed)?;
        let indexed = operands.iter().map(|&v| scope.value(b, v)).collect::<Result<Vec<_>, _>>()?;
        let &domain = src.physical.spaces.get(&op).ok_or_else(|| invalid("selected iteration space"))?;
        let ("SerialLanes", [domain]) = src.app(domain)? else {
            return Err(invalid("lane schedule"));
        };
        let space = match src.app(*domain)? {
            ("LinearWidth", [w]) => match src.app(*w)? {
                ("OuterLength", [a]) => Space::Input(*a),
                ("ExplicitWidth", [n]) => Space::Count(*n),
                _ => return Err(invalid("linear domain")),
            },
            ("AxisDomain", [bounds, mappings]) => {
                let mut widths = Vec::new();
                for &bound in src.vector(*bounds)? {
                    let ("OperandAxis", [operand, axis]) = src.app(bound)? else {
                        return Err(invalid("ranked axis source"));
                    };
                    let index = src.usize(*operand)?;
                    let term = *operands.get(index).ok_or_else(|| invalid("ranked bound operand"))?;
                    let axis = src.usize(*axis)?;
                    let shape = Shape::operand(src, scope.scalars, b, term, indexed[index])?
                        .ok_or_else(|| invalid("ranked input shape"))?;
                    widths.push(shape.axes().get(axis).ok_or_else(|| invalid("ranked input axis"))?.device);
                }
                let mut axes = Vec::new();
                for &mapping in src.vector(*mappings)? {
                    let dims = src
                        .vector(mapping)?
                        .iter()
                        .map(|&d| src.usize(d))
                        .collect::<Result<Vec<_>, _>>()?;
                    if dims.iter().any(|&d| d >= widths.len()) {
                        return Err(invalid("ranked coordinate mapping"));
                    }
                    axes.push(dims);
                }
                Space::Axes { bounds: widths, axes }
            }
            _ => return Err(invalid("iteration domain")),
        };
        if matches!(&space, Space::Axes { axes, .. } if axes.len() != indexed.len()) {
            return Err(invalid("ranked operand mappings"));
        }
        Ok(Self {
            space,
            indexed,
            steps,
            carries: init_carries(scope, b, states)?,
            publications,
            write,
        })
    }
}

struct PrivateLayout(Vec<(usize, bool)>);
impl PrivateLayout {
    fn for_field(src: &Decode<'_>, op: TermId, site: i64, field: usize) -> Result<Self, OptimizeError> {
        let term = src.physical.private_layouts.get(&(op, site, field)).ok_or_else(|| {
            OptimizeError::Output(format!("no bounded private layout at site {site}, field {field}"))
        })?;
        let axes = src
            .vector(*term)?
            .iter()
            .map(|&a| match src.app(a)? {
                ("ExactAxis", [n]) => Ok((src.usize(*n)?, false)),
                ("BoundedAxis", [n]) => Ok((src.usize(*n)?, true)),
                _ => Err(invalid("private storage axis")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self(axes))
    }
    fn outer(&self) -> Result<(usize, bool), OptimizeError> {
        self.0.first().copied().ok_or_else(|| invalid("private array rank"))
    }
    fn ty(&self, start: usize, leaf: &Type) -> Type {
        self.0[start..].iter().rev().fold(leaf.clone(), |element, &(cap, bounded)| {
            let variant =
                if bounded { types::array_variant_bounded() } else { types::array_variant_composite() };
            types::make_array1(
                element,
                variant,
                Type::Constructed(TypeName::Size(cap), vec![]),
                types::no_buffer(),
            )
        })
    }
}

fn side_extent<T: Clone>(
    src: &Decode<'_>,
    action: TermId,
    field: usize,
    domain: &T,
    dest: &T,
    one: T,
) -> Result<T, OptimizeError> {
    let &extent =
        src.physical.side_extents.get(&(action, field)).ok_or_else(|| invalid("side output extent"))?;
    match src.app(extent)? {
        ("TraversalExtent", []) => Ok(domain.clone()),
        ("DestinationExtent", []) => Ok(dest.clone()),
        ("OneElement", []) => Ok(one),
        _ => Err(invalid("indexed side output extent")),
    }
}

impl crate::egglog::extract::CapacityBasis {
    pub(in crate::egglog::to_ssa) fn resolve(self, domain: &Option<ScalarExpr>) -> Option<ScalarExpr> {
        match self {
            Self::Fixed(n) => Some(ScalarExpr::U32(n)),
            Self::Domain => domain.clone(),
        }
    }
}

pub(in crate::egglog::to_ssa) fn local(
    src: &Decode<'_>,
    scalars: &mut ScalarScope,
    b: &mut FuncBuilder,
    op: TermId,
    site: i64,
    ty: &Type,
) -> Result<ValueRef, OptimizeError> {
    let bound = strict_operands(src, scalars, b, op)?;
    let scope = Scope {
        src,
        scalars,
        bound: &bound,
        params: &[],
        inputs: &[],
    };
    let traversal = Traversal::prepare(src, op, &scope, b)?;
    let outputs = traversal.publications;
    let action = traversal.write;
    let domain = traversal.domain(&scope, b, op, None, None)?;
    let width = domain.device;
    let write = if let Some((initial, action, roles)) = action {
        let initial = scope.value(b, initial)?;
        let initial_shape = scalars.arrays.get(&initial).map(|v| v.shape.clone());
        let layout = PrivateLayout::for_field(src, op, site, 0)?;
        let (cap, bounded_dest) = layout.outer()?;
        let actual = b.func().value_ref_type(initial);
        let (_, leaf) = crate::egglog::collections::rectangular_axes(&actual);
        let initial_ty = layout.ty(0, leaf);
        let initial = match scalars.arrays.get(&initial) {
            Some(view) => private_array(b, view, &initial_ty)?,
            None => storage_cast(b, initial, &initial_ty)?,
        };
        let elem = collection_element(&initial_ty).ok_or_else(|| invalid("local destination element"))?;
        let backing = types::sized_array(cap, elem.clone());
        let data = if bounded_dest {
            project_field(b, initial, 0, &backing)?
        } else {
            storage_cast(b, initial, &backing)?
        };
        let n = array_length(b, initial)?;
        let mut side = Vec::new();
        let fields = match types::strip_existentials(ty) {
            Type::Constructed(TypeName::Tuple(_), fs) => {
                fs.get(1..).ok_or_else(|| invalid("write destination field"))?
            }
            _ => &[],
        };
        let aux = Aux::allocate(b, roles, fields.len(), n, |b, i| {
            let ty = &fields[i];
            let len = side_extent(src, action, i + 1, &width, &n, number(1))?;
            let (count, bounded, elem) = if let Some(elem) = collection_element(ty) {
                let (size, bounded) = PrivateLayout::for_field(src, op, site, i + 1)?.outer()?;
                (size, bounded, elem)
            } else {
                (1, false, ty.clone())
            };
            let place = allocate_local(b, count, &elem)?;
            let data = SideArray::Local(place);
            let result = if ty.is_array() { place } else { data.element(b, number(0))? };
            side.push((result, bounded.then_some(len)));
            Ok(data)
        })?;
        Some((
            variable(b, data)?,
            n,
            elem,
            action,
            aux,
            side,
            bounded_dest,
            initial_shape,
        ))
    } else {
        None
    };
    let mut publications = Vec::with_capacity(outputs.len());
    for (i, &output) in outputs.iter().enumerate() {
        let ty = if outputs.len() == 1 {
            ty
        } else {
            let Type::Constructed(TypeName::Tuple(_), fields) = types::strip_existentials(ty) else {
                return Err(invalid("local publication tuple"));
            };
            fields.get(i).ok_or_else(|| invalid("local publication field"))?
        };
        publications.push(traversal.publication(src, b, output, None, &[], |b| {
            let layout = PrivateLayout::for_field(src, op, site, i)?;
            let (capacity, bounded) = layout.outer()?;
            let (axes, leaf) = crate::egglog::collections::rectangular_axes(ty);
            let tail = result_tail(&scope, b, site, i, ty, None)?;
            let element = if axes.is_empty() {
                collection_element(ty).ok_or_else(|| invalid("local result element"))?
            } else {
                layout.ty(1, leaf)
            };
            let place = allocate_local(b, capacity, &element)?;
            Ok(Items::Local {
                place,
                bounded,
                outer: domain.clone(),
                tail,
                element,
            })
        })?);
    }
    traversal.emit_lanes(
        &scope,
        b,
        width,
        &publications,
        |_, _, _, _, _, _| Ok(None),
        |b, lane, i| {
            if let Some((dest, n, element, action, aux, ..)) = &write {
                lane.write(b, *action, WriteTarget::Local(*dest), *n, element, aux, i)?;
            }
            Ok(())
        },
    )?;
    let mut values = Vec::new();
    if let Some((dest, width, _, _, _, side, bounded_dest, shape)) = write {
        let value = local_value(b, dest, bounded_dest.then_some(width))?;
        if let Some(shape) = shape {
            scalars.arrays.insert(value, shape.view(value));
        }
        values.push(value);
        for (place, length) in side {
            values.push(local_value(b, place, length)?);
        }
    }
    for output in publications {
        values.push(match output {
            Publication::Each {
                items:
                    Items::Local {
                        place,
                        bounded,
                        mut outer,
                        tail,
                        ..
                    },
                cursor,
                ..
            } => {
                let len = match cursor {
                    Some(p) => Some(load(b, p)?),
                    None => bounded.then_some(width),
                };
                let value = local_value(b, place, len)?;
                if let Some(n) = len {
                    outer.device = n;
                }
                scalars.arrays.insert(value, Shape::new(outer, tail).view(value));
                value
            }
            Publication::LocalFinal(p) => load(b, p)?,
            _ => return Err(invalid("private publication")),
        });
    }
    pack(b, values)
}
fn result_tail(
    scope: &Scope<'_, '_>,
    b: &mut FuncBuilder,
    site: i64,
    field: usize,
    storage: &Type,
    mut bindings: Option<&mut BindingAllocator<'_>>,
) -> Result<Vec<Dimension>, OptimizeError> {
    let rank = crate::egglog::collections::rectangular_axes(storage).0.len().max(1);
    let tail = *scope.src.physical.allocation_tails.get(&(site, field, rank)).ok_or_else(|| {
        OptimizeError::Output(format!("missing allocation tail for site {site} field {field}"))
    })?;
    scope
        .src
        .vector(tail)?
        .iter()
        .map(|&operand| {
            if let ("AxisLength", [array, axis]) = scope.src.app(operand)? {
                let axis = scope.src.usize(*axis)?;
                scope
                    .prior(b, *array)?
                    .and_then(|shape| shape.axes().get(axis).cloned())
                    .ok_or_else(|| invalid("source array dimension"))
            } else if let ("I32", [n]) = scope.src.app(operand)? {
                Ok(Dimension::fixed(scope.src.u32(*n)?))
            } else {
                let bindings =
                    bindings.as_deref_mut().ok_or(OptimizeError::Unsupported("unbounded private array"))?;
                bindings.dimension(b, scope.scalar_count(operand)?)
            }
        })
        .collect()
}

enum Items {
    Local {
        place: PlaceId,
        element: Type,
        bounded: bool,
        outer: Dimension,
        tail: Vec<Dimension>,
    },
    Views(Vec<ArrayView>),
}
enum Publication<'a> {
    LocalFinal(PlaceId),
    Each {
        gate: TermId,
        source: TermId,
        items: Items,
        cursor: Option<PlaceId>,
        direct_step: Option<usize>,
    },
    Final {
        place: PlaceId,
        targets: &'a [Target<'a>],
        seed: TermId,
    },
}

impl Publication<'_> {
    fn row_for_step(&self, step: usize) -> Option<&ArrayView> {
        match self {
            Self::Each {
                direct_step: Some(i),
                items: Items::Views(views),
                ..
            } if *i == step => views.first(),
            _ => None,
        }
    }
}

/// Read-only inputs shared by traversals in this entry.
pub(super) struct TraversalLowering<'a, 'db> {
    pub(super) src: &'a Decode<'db>,
    pub(super) params: &'a [(SymbolId, Type)],
    pub(super) inputs: &'a [EntryInput],
}

impl TraversalLowering<'_, '_> {
    // Pass the destination across a region boundary. The selected traversal uses the
    // same emitter at every depth; scalar events keep their original evaluation order.
    pub(super) fn fill_region(
        &self,
        body: TermId,
        scope: &mut ScalarScope,
        b: &mut FuncBuilder,
        dest: &ArrayView,
        bindings: &mut BindingAllocator<'_>,
    ) -> Result<(), OptimizeError> {
        let src = self.src;
        let value = scope.region_with_result(src, body, b, |scope, e, b| {
            match src.app(e.op)? {
                _ if src.physical.forward_calls.contains_key(&(body, e.op)) => {
                    let f = src.physical.forward_calls[&(body, e.op)];
                    let args = scope.operands(src, e.args, b)?;
                    let (mut child, inner) = scope.bind_callback(src, b, f, &args)?;
                    self.fill_region(inner, &mut child, b, dest, bindings)?;
                }
                _ if src.physical.region_writers.contains(&(body, e.op)) => {
                    let [ty] = src.vector(e.types)? else {
                        return Err(invalid("array result type"));
                    };
                    let target = Target {
                        ty: src.ty(*ty)?,
                        destination: Destination::Row(dest),
                        aliases: None,
                    };
                    self.emit(e, scope, b, &[target], bindings)?;
                }
                _ => return scope.event(src, e, b),
            }
            scope.arrays.insert(dest.data, dest.clone());
            Ok(dest.data)
        })?;
        dest.copy_from(b, value, scope.arrays.get(&value))
    }

    pub(super) fn emit(
        &self,
        event: Event,
        scalars: &ScalarScope,
        b: &mut FuncBuilder,
        targets: &[Target],
        bindings: &mut BindingAllocator<'_>,
    ) -> Result<Vec<ArrayView>, OptimizeError> {
        let Self { src, params, inputs } = *self;
        let op = event.op;
        let site = event_number(src.dag, event.id)?;
        let bound = strict_operands(src, scalars, b, op)?;
        let scope = Scope {
            src,
            params,
            inputs,
            scalars,
            bound: &bound,
        };
        let (target, extra) = targets.split_first().ok_or_else(|| invalid("traversal result"))?;

        if let ("Choose", [yes, no]) = src.app(op)? {
            let v = if let Destination::Row(v) = target.destination {
                v.clone()
            } else {
                let Some(&n) = src.physical.host_dimensions.get(&(site, 0, 0)) else {
                    return Err(invalid("branch result dimension"));
                };
                let host = scope.scalar_count(n)?;
                let outer = bindings.dimension(b, host)?;
                let inner = result_tail(&scope, b, site, 0, &target.ty, Some(bindings))?;
                target.resolve(b, Shape::new(outer, inner), bindings)?
            };
            let [c] = src.vector(event.args)? else {
                return Err(invalid("branch predicate"));
            };
            let cond = scope.value(b, *c)?;
            use crate::ssa::types::Terminator;
            let (a, z, merge) = super::super::values::selection(b, cond)?;
            for (block, region) in [(a, *yes), (z, *no)] {
                b.switch_to_block(block)?;
                self.fill_region(region, &mut scalars.clone(), b, &v, bindings)?;
                b.terminate(Terminator::Branch {
                    target: merge,
                    args: vec![],
                })?;
            }
            b.switch_to_block(merge)?;
            return Ok(vec![v]);
        }
        let element = target.element();
        let traversal = Traversal::prepare(src, op, &scope, b)?;
        let publications = traversal.publications;
        let action = traversal.write;
        let row = match target.destination {
            Destination::Row(v) => Some(v),
            _ => None,
        };
        let domain = traversal.domain(&scope, b, op, row, Some(bindings))?;
        let width = domain.device;
        let mut outputs = Vec::new();
        // A single tuple-valued publication can occupy several physical targets.
        if publications.len() > 1 && targets.len() != publications.len() {
            return Err(invalid("publication target count"));
        }
        for (field, &publication) in publications.iter().enumerate() {
            let fields = if publications.len() == 1 { targets } else { &targets[field..=field] };
            let step = src.physical.direct_rows.get(&(op, site, field)).copied();
            outputs.push(traversal.publication(src, b, publication, step, fields, |b| {
                let mut views = Vec::new();
                for (i, t) in fields.iter().enumerate() {
                    let view = match t.destination {
                        Destination::Row(v) => v.clone(),
                        _ => {
                            let tail = result_tail(&scope, b, site, field + i, &t.ty, Some(bindings))?;
                            t.resolve(b, Shape::new(domain.clone(), tail), bindings)?
                        }
                    };
                    views.push(view);
                }
                Ok(Items::Views(views))
            })?);
        }

        let write = if let Some((initial, action, roles)) = action {
            let operand = initial;
            let initial = scope.value(b, operand)?;
            let base = self.allocated_shape(scalars, b, operand, initial, bindings)?;
            let output_width = base.outer().device;
            let destination = target.resolve(b, base, bindings)?;
            destination.copy_from(b, initial, scalars.arrays.get(&initial))?;
            let mut side_outputs = Vec::new();
            let aux = Aux::allocate(b, roles, extra.len(), output_width, |b, i| {
                let extent = side_extent(
                    src,
                    action,
                    i + 1,
                    &domain,
                    destination.shape.outer(),
                    Dimension::fixed(1),
                )?;
                let view = extra[i].resolve(b, Shape::new(extent, vec![]), bindings)?;
                let data = SideArray::View(view.data);
                side_outputs.push(view);
                Ok(data)
            })?;
            Some((action, destination, aux, side_outputs))
        } else {
            None
        };
        traversal.emit_lanes(
            &scope,
            b,
            width,
            &outputs,
            |b, values, index, i, f, args| {
                if let Some(dest) = outputs.iter().find_map(|out| out.row_for_step(i)) {
                    let row = dest.row(b, index)?.ok_or_else(|| invalid("row destination"))?;
                    let (mut child, body) = values.bind_callback(src, b, f, args)?;
                    self.fill_region(body, &mut child, b, &row, bindings)?;
                    let data = row.data;
                    values.to_mut().arrays.insert(data, row);
                    return Ok(Some(data));
                }

                Ok(None)
            },
            |b, lane, index| {
                if let Some((action, destination, aux, _)) = &write {
                    lane.write(
                        b,
                        *action,
                        WriteTarget::Storage(destination),
                        destination.width(),
                        element,
                        &aux,
                        index,
                    )?;
                }
                Ok(())
            },
        )?;
        if let Some((_, dest, _, mut side_outputs)) = write {
            side_outputs.insert(0, dest);
            return Ok(side_outputs);
        }
        let mut results = Vec::new();
        for output in outputs {
            match output {
                Publication::Each {
                    items: Items::Views(views),
                    cursor,
                    ..
                } => {
                    let kept = cursor.map(|p| load(b, p)).transpose()?;
                    for view in views {
                        let output = if let Some(n) = kept {
                            let dim = Dimension {
                                device: n,
                                capacity: view.shape.outer().capacity.clone(),
                            };
                            view.slice(b, number(0), dim)?
                        } else {
                            view
                        };
                        results.push(output);
                    }
                }
                Publication::Each { .. } | Publication::LocalFinal(_) => {
                    return Err(invalid("storage publication"))
                }
                Publication::Final { place, targets, seed } => {
                    let value = load(b, place)?;
                    results.extend(self.publish_value(scalars, seed, b, value, targets, bindings)?);
                }
            }
        }
        Ok(results)
    }
}

#[derive(Clone, Copy)]
enum WriteTarget<'a> {
    Storage(&'a ArrayView),
    Local(PlaceId),
}

impl WriteTarget<'_> {
    fn element(self, b: &mut FuncBuilder, index: ValueRef, ty: &Type) -> Result<PlaceId, OptimizeError> {
        match self {
            Self::Storage(view) => element_place(b, view.data, index),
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
        dest: WriteTarget<'_>,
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
                    if let WriteTarget::Storage(target) = dest {
                        if let Some(row) = target.row(b, key)? {
                            if let ("AccumulateAt", [_, _, _, f, captures]) = src.app(action)? {
                                let mut args = vec![row.data, value];
                                for &t in src.vector(*captures)? {
                                    args.push(self.scope.bound(t)?);
                                }
                                let (mut child, body) =
                                    self.scope.scalars.bind_callback(src, b, *f, &args)?;
                                child.arrays.insert(row.data, row.clone());
                                value = child.region(src, body, b)?;
                                return row.copy_from(b, value, child.arrays.get(&value));
                            }
                            return row.copy_from(b, value, self.scope.scalars.arrays.get(&value));
                        }
                    }
                    let place = dest.element(b, key, element)?;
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
                let count = super::super::values::extent_u32(b, n)?;
                serial_range(b, count, |b, j| {
                    let mut inner = Lane {
                        scope: self.scope,
                        items: self.items.clone(),
                        steps: self.steps.clone(),
                        repeat: Some(integer_cast(b, j, &types::i32())?),
                    };
                    inner.run(b, *steps)?;
                    inner.write(b, *child, dest, length, element, aux, index)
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
                let src_row = self.scope.scalars.arrays.get(&row);
                let n = match src_row {
                    Some(view) => view.width(),
                    None => array_length(b, row)?,
                };
                let start = load(b, *cursor)?;
                let remaining = binary(b, BinaryOperator::Subtract, length, start, &uint())?;
                let fits = binary(b, BinaryOperator::LessEqual, n, remaining, &types::bool_type())?;
                guard_if(b, fits, |b| {
                    let end = binary(b, BinaryOperator::Add, start, n, &uint())?;
                    store(b, *cursor, end)?;
                    serial_range(b, n, |b, j| {
                        let at = binary(b, BinaryOperator::Add, start, j, &uint())?;
                        let sub = match src_row {
                            Some(view) => view.row(b, j)?,
                            None => None,
                        };
                        let value = match &sub {
                            Some(view) => view.data,
                            None => read_item(b, row, j, element)?,
                        };
                        match dest {
                            WriteTarget::Storage(view) => view.write(b, at, value, sub.as_ref()),
                            WriteTarget::Local(_) => {
                                let p = dest.element(b, at, element)?;
                                store_private(b, p, value, sub.as_ref())
                            }
                        }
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
                let handle = pack(b, vec![start, used])?;
                let record = pack(b, vec![handle, side])?;
                let p = records.element(b, index)?;
                store(b, p, record)
            }
            ("AppendAtKey", [key, item]) => {
                let Aux::Buckets { counts, flag } = aux else {
                    return Err(invalid("bucket publication"));
                };
                let key = self.value(b, *key)?;
                let key = integer_cast(b, key, &uint())?;
                bounded(b, key, length, *flag, |b| {
                    let place = counts.element(b, key)?;
                    let offset = load(b, place)?;
                    let next = binary(b, BinaryOperator::Add, offset, number(1), &uint())?;
                    store(b, place, next)?;
                    match dest {
                        WriteTarget::Storage(view) => {
                            let row = view.row(b, key)?.ok_or_else(|| invalid("bucket row shape"))?;
                            bounded(b, offset, row.width(), *flag, |b| {
                                let value = self.value(b, *item)?;
                                row.write(b, offset, value, self.scope.scalars.arrays.get(&value))
                            })
                        }
                        WriteTarget::Local(_) => {
                            let row = dest.element(b, key, element)?;
                            let data = load(b, row)?;
                            let width = array_length(b, data)?;
                            let elem =
                                collection_element(element).ok_or_else(|| invalid("bucket element"))?;
                            bounded(b, offset, width, *flag, |b| {
                                let is_bounded =
                                    element.array_variant().is_some_and(types::is_array_variant_bounded);
                                let target = if is_bounded {
                                    let cap = fixed_collection_size(element)
                                        .ok_or_else(|| invalid("bucket row capacity"))?;
                                    let backing =
                                        project_field(b, data, 0, &types::sized_array(cap, elem.clone()))?;
                                    variable(b, backing)?
                                } else {
                                    row
                                };
                                let p = WriteTarget::Local(target).element(b, offset, &elem)?;
                                let v = self.value(b, *item)?;
                                store_private(b, p, v, self.scope.scalars.arrays.get(&v))?;
                                if is_bounded {
                                    let result = local_value(b, target, Some(width))?;
                                    store(b, row, result)?;
                                }
                                Ok(())
                            })
                        }
                    }
                })
            }
            _ => Err(invalid("destination action")),
        }
    }
}

#[derive(Clone, Copy)]
enum SideArray {
    Local(PlaceId),
    View(ValueRef),
}

impl SideArray {
    fn element(self, b: &mut FuncBuilder, i: ValueRef) -> Result<PlaceId, OptimizeError> {
        match self {
            Self::View(v) => element_place(b, v, i),
            Self::Local(p) => {
                let elem = collection_element(b.place_elem_ty(p))
                    .ok_or_else(|| invalid("local output element"))?;
                WriteTarget::Local(p).element(b, i, &elem)
            }
        }
    }

    fn clear(self, b: &mut FuncBuilder, length: ValueRef) -> Result<(), OptimizeError> {
        serial_range(b, length, |b, i| {
            let p = self.element(b, i)?;
            store(b, p, number(0))
        })
    }
}

fn store_private(
    b: &mut FuncBuilder,
    place: PlaceId,
    value: ValueRef,
    view: Option<&ArrayView>,
) -> Result<(), OptimizeError> {
    if b.place_elem_ty(place) == &b.func().value_ref_type(value) {
        return store(b, place, value);
    }
    let value = match view {
        Some(view) => private_array(b, view, &b.place_elem_ty(place).clone())?,
        None => value,
    };
    store(b, place, value)
}

fn private_array(b: &mut FuncBuilder, view: &ArrayView, ty: &Type) -> Result<ValueRef, OptimizeError> {
    if &b.func().value_ref_type(view.data) == ty
        && ty
            .array_variant()
            .is_some_and(|v| types::is_array_variant_composite(v) || types::is_array_variant_bounded(v))
    {
        return Ok(view.data);
    }
    let capacity =
        fixed_collection_size(ty).ok_or(OptimizeError::Unsupported("unbounded private array"))?;
    let elem = collection_element(ty).ok_or_else(|| invalid("private array element"))?;
    let bounded = ty.array_variant().is_some_and(types::is_array_variant_bounded);
    build_private(b, capacity, &elem, view.width(), bounded, |b, i| {
        match view.row(b, i)? {
            Some(row) => private_array(b, &row, &elem),
            None => read_item(b, view.data, i, &elem),
        }
    })
}

pub(in crate::egglog::to_ssa) fn build_private(
    b: &mut FuncBuilder,
    capacity: usize,
    elem: &Type,
    width: ValueRef,
    bounded: bool,
    item: impl FnOnce(&mut FuncBuilder, ValueRef) -> Result<ValueRef, OptimizeError>,
) -> Result<ValueRef, OptimizeError> {
    let place = allocate_local(b, capacity, elem)?;
    serial_range(b, width, |b, i| {
        let value = item(b, i)?;
        let dest = WriteTarget::Local(place).element(b, i, elem)?;
        store(b, dest, value)
    })?;
    local_value(b, place, bounded.then_some(width))
}

fn allocate_local(b: &mut FuncBuilder, n: usize, elem: &Type) -> Result<PlaceId, OptimizeError> {
    let place = b.new_place(types::sized_array(n, elem.clone()));
    b.push_void_inst(InstKind::Alloca { result: place })?;
    Ok(place)
}

fn local_value(
    b: &mut FuncBuilder,
    place: PlaceId,
    length: Option<ValueRef>,
) -> Result<ValueRef, OptimizeError> {
    let data = load(b, place)?;
    let Some(length) = length else {
        return Ok(data);
    };
    let ty = b.place_elem_ty(place);
    let size = ty.array_size().ok_or_else(|| invalid("private allocation size"))?.clone();
    let elem = collection_element(ty).ok_or_else(|| invalid("private allocation element"))?;
    let bounded = types::make_array1(elem, types::array_variant_bounded(), size, types::no_buffer());
    let length = integer_cast(b, length, &types::i32())?;
    tuple(b, vec![data, length], bounded)
}

enum Aux {
    None,
    Rows {
        records: SideArray,
        cursor: PlaceId,
    },
    Buckets {
        counts: SideArray,
        flag: PlaceId,
    },
}

impl Aux {
    fn allocate(
        b: &mut FuncBuilder,
        roles: WriteRoles,
        fields: usize,
        length: ValueRef,
        mut field: impl FnMut(&mut FuncBuilder, usize) -> Result<SideArray, OptimizeError>,
    ) -> Result<Self, OptimizeError> {
        match (roles, fields) {
            (WriteRoles::Destination, 0) => Ok(Self::None),
            (WriteRoles::Rows, 1) => Ok(Self::Rows {
                records: field(b, 0)?,
                cursor: variable(b, number(0))?,
            }),
            (WriteRoles::Buckets, 2) => {
                let counts = field(b, 0)?;
                counts.clear(b, length)?;
                let flag = field(b, 1)?.element(b, number(0))?;
                store(b, flag, number(0))?;
                Ok(Self::Buckets { counts, flag })
            }
            _ => Err(invalid("indexed output arity")),
        }
    }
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
    values: &mut Cow<'_, ScalarScope>,
    mut xs: ValueRef,
    axes: &[usize],
    coords: &[ValueRef],
) -> Result<ValueRef, OptimizeError> {
    if let Some(fields) = types::as_soa_tuple(&b.func().value_ref_type(xs)) {
        let mut items = Vec::with_capacity(fields.len());
        for (i, ty) in fields.iter().enumerate() {
            let component = project_field(b, xs, i as u32, ty)?;
            items.push(coordinates(b, values, component, axes, coords)?);
        }
        return pack(b, items);
    }
    for &axis in axes {
        let i = *coords.get(axis).ok_or_else(|| invalid("input axis"))?;
        if let Some(view) = values.arrays.get(&xs) {
            if let Some(row) = view.row(b, i)? {
                xs = row.data;
                values.to_mut().arrays.insert(xs, row);
                continue;
            }
        }
        let elem = collection_element(&b.func().value_ref_type(xs))
            .ok_or_else(|| invalid("indexed element type"))?;
        xs = read_item(b, xs, i, &elem)?;
    }
    Ok(xs)
}
impl Traversal<'_> {
    fn domain(
        &self,
        scope: &Scope<'_, '_>,
        b: &mut FuncBuilder,
        op: TermId,
        row: Option<&ArrayView>,
        bindings: Option<&mut BindingAllocator<'_>>,
    ) -> Result<Dimension, OptimizeError> {
        let plan = scope.src.physical;
        let mut d = match (&self.space, row) {
            (_, Some(v)) if plan.output_width.contains(&op) => v.shape.outer().clone(),
            (Space::Input(a), _) => {
                scope.prior(b, *a)?.ok_or_else(|| invalid("iteration input shape"))?.outer().clone()
            }
            (Space::Count(n), _) => match scope.src.app(*n)? {
                ("I32", [k]) => Dimension::fixed(scope.src.number(*k)?.max(0) as u32),
                _ => {
                    if let Some(bindings) = bindings {
                        let host =
                            *plan.host_counts.get(n).ok_or_else(|| invalid("host traversal width"))?;
                        bindings.dimension(b, scope.scalar_count(host)?)?
                    } else {
                        let value = scope.value(b, *n)?;
                        Dimension {
                            device: super::super::values::extent_u32(b, value)?,
                            capacity: None,
                        }
                    }
                }
            },
            (Space::Axes { .. }, _) => Dimension::fixed(1),
        };
        d.capacity = plan
            .publication_capacities
            .get(&op)
            .ok_or_else(|| invalid("publication capacity"))?
            .resolve(&d.capacity);
        Ok(d)
    }
    fn publication<'a>(
        &self,
        src: &Decode<'_>,
        b: &mut FuncBuilder,
        output: TermId,
        direct_step: Option<usize>,
        targets: &'a [Target<'a>],
        allocate: impl FnOnce(&mut FuncBuilder) -> Result<Items, OptimizeError>,
    ) -> Result<Publication<'a>, OptimizeError> {
        match src.physical.publications.get(&output).ok_or_else(|| invalid("publication plan"))? {
            PlannedPublication::Each {
                gate,
                source,
                compact,
            } => Ok(Publication::Each {
                gate: *gate,
                source: *source,
                direct_step,
                items: allocate(b)?,
                cursor: compact.then(|| variable(b, number(0))).transpose()?,
            }),
            PlannedPublication::Final(i) => {
                let c = self.carries.get(*i).ok_or_else(|| invalid("final state"))?;
                Ok(if targets.is_empty() {
                    Publication::LocalFinal(c.place)
                } else {
                    Publication::Final {
                        place: c.place,
                        targets,
                        seed: c.seed,
                    }
                })
            }
        }
    }
    fn emit_lanes(
        &self,
        scope: &Scope<'_, '_>,
        b: &mut FuncBuilder,
        width: ValueRef,
        outputs: &[Publication],
        mut direct: impl FnMut(
            &mut FuncBuilder,
            &mut Cow<'_, ScalarScope>,
            ValueRef,
            usize,
            TermId,
            &[ValueRef],
        ) -> Result<Option<ValueRef>, OptimizeError>,
        mut publish: impl FnMut(&mut FuncBuilder, &Lane<'_, '_, '_>, ValueRef) -> Result<(), OptimizeError>,
    ) -> Result<(), OptimizeError> {
        let arrays = &self.indexed;
        let carries = &self.carries;
        let mut visit = |b: &mut FuncBuilder, index, items, scalars: &ScalarScope| {
            let active = Scope { scalars, ..*scope };
            let mut lane = Lane {
                scope: &active,
                items,
                steps: vec![],
                repeat: None,
            };
            let mut values = Cow::Borrowed(active.scalars);
            lane.run_with(b, self.steps, |b, i, _, f, args| {
                if let Some(v) = direct(b, &mut values, index, i, f, &args)? {
                    return Ok(v);
                }
                let (value, views) = Scope {
                    scalars: &values,
                    ..active
                }
                .callback_result(b, f, args)?;
                for view in views {
                    values.to_mut().arrays.insert(view.data, view);
                }
                Ok(value)
            })?;
            let active = Scope {
                scalars: &values,
                ..active
            };
            let lane = Lane {
                scope: &active,
                ..lane
            };
            advance(&lane, b, carries)?;
            for output in outputs {
                let Publication::Each {
                    gate,
                    source,
                    items,
                    cursor,
                    direct_step: None,
                } = output
                else {
                    continue;
                };
                lane.gated(b, *gate, |b| {
                    let value = lane.published(b, *source, carries)?;
                    let position = if let Some(p) = cursor { load(b, *p)? } else { index };
                    match items {
                        Items::Local { place, element, .. } => {
                            let target = WriteTarget::Local(*place).element(b, position, element)?;
                            store_private(b, target, value, lane.scope.scalars.arrays.get(&value))?;
                        }
                        Items::Views(views) => {
                            for (i, view) in views.iter().enumerate() {
                                if views.len() > 1 && b.func().value_ref_type(value).is_array() {
                                    let dest = view
                                        .row(b, position)?
                                        .ok_or_else(|| invalid("array field destination"))?;
                                    dest.copy_field(
                                        b,
                                        value,
                                        lane.scope.scalars.arrays.get(&value),
                                        Some(i),
                                    )?;
                                } else {
                                    let item = if views.len() == 1 { value } else { field(b, value, i)? };
                                    view.write(b, position, item, lane.scope.scalars.arrays.get(&item))?;
                                }
                            }
                        }
                    }
                    if let Some(p) = cursor {
                        let next = binary(b, BinaryOperator::Add, position, number(1), &uint())?;
                        store(b, *p, next)?;
                    }
                    Ok(())
                })?;
            }

            publish(b, &lane, index)
        };
        if let Space::Axes { axes, bounds } = &self.space {
            ranked(
                b,
                scope.scalars,
                arrays,
                axes,
                bounds,
                &mut Vec::new(),
                &mut visit,
            )?;
        } else {
            serial_range(b, width, |b, i| {
                let mut values = Cow::Borrowed(scope.scalars);
                let items = arrays
                    .iter()
                    .map(|&xs| coordinates(b, &mut values, xs, &[0], &[i]))
                    .collect::<Result<_, _>>()?;
                visit(b, i, items, &values)
            })?;
        }
        Ok(())
    }
}

fn ranked(
    b: &mut FuncBuilder,
    scalars: &ScalarScope,
    arrays: &[ValueRef],
    axes: &[Vec<usize>],
    bounds: &[ValueRef],
    coords: &mut Vec<ValueRef>,
    visit: &mut impl FnMut(&mut FuncBuilder, ValueRef, Vec<ValueRef>, &ScalarScope) -> Result<(), OptimizeError>,
) -> Result<(), OptimizeError> {
    let axis = coords.len();
    let mut values = Cow::Borrowed(scalars);
    if axis == bounds.len() {
        let items = arrays
            .iter()
            .zip(axes)
            .map(|(&xs, mapping)| coordinates(b, &mut values, xs, mapping, coords))
            .collect::<Result<_, _>>()?;
        return visit(b, number(0), items, &values);
    }
    serial_range(b, bounds[axis], |b, i| {
        coords.push(i);
        let result = ranked(b, scalars, arrays, axes, bounds, coords, visit);
        coords.pop();
        result
    })
}

impl TraversalLowering<'_, '_> {
    fn allocated_shape(
        &self,
        scalars: &ScalarScope,
        b: &mut FuncBuilder,
        operand: TermId,
        value: ValueRef,
        bindings: &mut BindingAllocator<'_>,
    ) -> Result<Shape, OptimizeError> {
        let Self { src, params, inputs } = *self;
        let &source =
            src.physical.allocations.get(&operand).ok_or_else(|| invalid("planned allocation source"))?;
        Shape::bind_axes(src, scalars, b, (operand, source), value, |b, _, host| {
            let n = host.ok_or_else(|| invalid("host allocation extent"))?;
            bindings.dimension(b, super::extent::count(src, params, inputs, n)?)
        })
    }

    pub(super) fn publish_value(
        &self,
        scalars: &ScalarScope,
        result: TermId,
        b: &mut FuncBuilder,
        value: ValueRef,
        targets: &[Target],
        bindings: &mut BindingAllocator<'_>,
    ) -> Result<Vec<ArrayView>, OptimizeError> {
        let src = self.src;
        let mut results = Vec::new();
        for (i, target) in targets.iter().enumerate() {
            let value = if targets.len() == 1 { value } else { field(b, value, i)? };
            let is_array = types::strip_existentials(&target.ty).is_array();
            let shape = if !is_array {
                Shape::fixed(1)
            } else {
                let operand = src.physical.field(result, i, targets.len())?;
                self.allocated_shape(scalars, b, operand, value, bindings)?
            };
            let source = shape.clone().view(value);
            let dest = target.resolve(b, shape, bindings)?;
            if is_array {
                dest.copy_from(b, value, Some(&source))?;
            } else {
                let p = element_place(b, dest.data, number(0))?;
                store(b, p, value)?;
            }
            results.push(dest);
        }
        Ok(results)
    }
}
