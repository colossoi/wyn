//! Bind indexed elements, advance per-lane state, and publish each result in source order.
use super::super::values::{Results, ScalarScope};
use super::array_view::Shape;
use super::memory::BindingAllocator;
use super::{ArrayView, Destination, Dimension, Target, TilePass};
use crate::egglog::extract::Publication as PlannedPublication;
use crate::egglog::extract::{event_number, StageExecution};
use crate::egglog::extract::{invalid, Decode, WriteRoles};
use crate::egglog::region::Event;
use crate::egglog::OptimizeError;
use crate::host::{InitialContents, ScalarExpr};
use crate::interface::publish::EntryInput;
use crate::op::BinaryOperator;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{AtomicOp, InstKind, PlaceId};
use crate::ssa::types::{ConstantValue, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::types::{collection_element, fixed_collection_size};
use crate::{LookupMap, SymbolId};
use egglog_engine::TermId;
use std::borrow::Cow;

#[derive(Clone, Copy)]
struct Scope<'a, 'db> {
    src: &'a Decode<'db>,
    scalars: &'a ScalarScope<'a>,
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
                b.binary(operator, *a, *c, &b.func().value_ref_type(*a))?,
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
                Some(StepResult::Guarded(place)) => Ok(b.load(*place)?),
                None => Err(invalid("lane step result")),
            },
            ("BoundValue", [term]) => self.scope.bound(*term),
            ("RowField", [base, i]) => {
                let v = self.value(b, *base)?;
                Ok(b.field(v, src.usize(*i)?)?)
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
            ("SeriesField", [base, i]) => {
                let value = self.published(b, *base, carries)?;
                Ok(b.field(value, self.scope.src.usize(*i)?)?)
            }
            ("InclusiveState", [i]) => Ok(b.load(
                carries.get(self.scope.src.usize(*i)?).ok_or_else(|| invalid("state index"))?.place,
            )?),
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
            b.guard_if(condition, |b| self.predicates(b, rest, body))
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
                let place = b.alloca(result_ty)?;
                self.gated(b, *gate, |b| {
                    let value = invoke(b)?;
                    store_value(b, place, value, |v| self.scope.scalars.arrays.get(&v))
                })?;
                StepResult::Guarded(place)
            };
            self.steps.push(result);
        }
        Ok(())
    }
}

// Flatten the authored grid with x varying fastest. All stages use the
// same linear group number to address their partials.
fn group_range(b: &mut FuncBuilder, scope: &ScalarScope) -> Result<(ValueRef, ValueRef), OptimizeError> {
    let known = crate::builtins::catalog().known();
    let uint = types::u32();
    let id = gpu_index(b, known.workgroup_id)?;
    let x = b.project_field(id, 0, &uint)?;
    let Some([nx, ny, _, count]) = scope.grid else {
        return Ok((x, gpu_index(b, known.num_workgroups)?));
    };
    let y = b.project_field(id, 1, &uint)?;
    let z = b.project_field(id, 2, &uint)?;
    let mut group = z;
    for (step, index) in [(ny, y), (nx, x)] {
        let base = b.binary(BinaryOperator::Multiply, group, ValueRef::u32(step), &uint)?;
        group = b.binary(BinaryOperator::Add, base, index, &uint)?;
    }
    Ok((group, ValueRef::u32(count)))
}

fn gpu_index(b: &mut FuncBuilder, id: crate::builtins::BuiltinId) -> Result<ValueRef, OptimizeError> {
    let ty = if id == crate::builtins::catalog().known().workgroup_id {
        types::vec(3, types::u32())
    } else {
        types::u32()
    };
    Ok(b.push_inst(
        InstKind::Op {
            tag: crate::op::OpTag::Intrinsic { id, overload_idx: 0 },
            operands: vec![],
        },
        ty,
    )?
    .into())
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
        let storage =
            src.physical.accumulator_storage.get(&state).ok_or_else(|| invalid("accumulator storage"))?;
        let ty = src.private_type(*storage, &b.func().value_ref_type(value))?;
        let place = b.alloca(ty)?;
        store_value(b, place, value, |v| scope.scalars.arrays.get(&v))?;
        let captures =
            src.vector(*captures)?.iter().map(|t| scope.bound(*t)).collect::<Result<Vec<_>, _>>()?;
        carries.push(Carry {
            place,
            seed: *seed,
            gate: *gate,
            callback: *f,
            captures,
            item: *item,
        });
    }
    Ok(carries)
}
impl Carry {
    fn combine(
        &self,
        b: &mut FuncBuilder,
        scope: &Scope,
        left: ValueRef,
        right: ValueRef,
    ) -> Result<ValueRef, OptimizeError> {
        let mut args = vec![left, right];
        args.extend(&self.captures);
        let (value, views) = scope.callback_result(b, self.callback, args)?;
        let ty = b.place_elem_ty(self.place).clone();
        private_value(b, value, &ty, |item| views.iter().find(|v| v.data == item))
    }
    fn advance(&self, b: &mut FuncBuilder, lane: &Lane) -> Result<(), OptimizeError> {
        lane.gated(b, self.gate, |b| {
            let left = b.load(self.place)?;
            let right = lane.value(b, self.item)?;
            let value = self.combine(b, lane.scope, left, right)?;
            Ok(b.store(self.place, value)?)
        })
    }
}
enum Space {
    Input(TermId),
    Count(TermId),
    HostCount(TermId),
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
    // Columns with one gate share a position. Advance it after the last column writes.
    cursors: LookupMap<TermId, (PlaceId, usize)>,
    write: Option<(TermId, TermId, WriteRoles)>,
}
impl<'a> Traversal<'a> {
    fn prepare(
        src: &'a Decode<'_>,
        op: TermId,
        domain: Option<&TermId>,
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
        let &domain = domain.ok_or_else(|| invalid("selected iteration space"))?;
        let space = match src.app(domain)? {
            ("LinearWidth", [w]) => match src.app(*w)? {
                ("OuterLength", [a]) => Space::Input(*a),
                ("ExplicitWidth", [n]) => Space::Count(*n),
                _ => return Err(invalid("linear domain")),
            },
            ("HostSizedWidth", [host]) => Space::HostCount(*host),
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
        let mut cursors = LookupMap::default();
        for (field, output) in publications.iter().enumerate() {
            if let Some(PlannedPublication::Each {
                gate, compact: true, ..
            }) = src.physical.publications.get(output)
            {
                match cursors.entry(*gate) {
                    std::collections::hash_map::Entry::Occupied(mut entry) => {
                        let (_, last) = entry.get_mut();
                        *last = field;
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert((b.variable(ValueRef::u32(0))?, field));
                    }
                }
            }
        }
        Ok(Self {
            space,
            indexed,
            steps,
            carries: init_carries(scope, b, states)?,
            publications,
            cursors,
            write,
        })
    }
}

/// Fixed capacities determine the SSA composite type. A varying live
/// extent needs an extra length field in that type.
struct LocalStorage(Vec<(usize, bool)>);
impl LocalStorage {
    fn for_field(src: &Decode, op: TermId, site: i64, field: usize) -> Result<Self, OptimizeError> {
        let binding = src.field_binding(op, site, field)?;
        let ("Private", capacity) = src.allocation(binding.block)? else {
            return Err(invalid("private allocation space"));
        };
        let ("FixedCapacity", [caps, axes]) = src.app(capacity)? else {
            return Err(invalid("private block size"));
        };
        let caps = src.vector(*caps)?;
        let ns = src.vector(*axes)?;
        if caps.len() != ns.len() {
            return Err(invalid("one private capacity per axis"));
        }
        let axes = caps
            .iter()
            .zip(ns)
            .map(|(&cap, &n)| {
                let ("I32", [size]) = src.app(cap)? else {
                    return Err(invalid("private capacity"));
                };
                Ok((src.usize(*size)?, cap != n))
            })
            .collect::<Result<_, OptimizeError>>()?;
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

pub(in crate::egglog::to_ssa) fn local(
    src: &Decode<'_>,
    scalars: &mut ScalarScope,
    b: &mut FuncBuilder,
    op: TermId,
    site: i64,
    types: TermId,
) -> Result<ValueRef, OptimizeError> {
    let bound = strict_operands(src, scalars, b, op)?;
    let scope = Scope {
        src,
        scalars,
        bound: &bound,
        params: &[],
        inputs: &[],
    };
    let traversal = Traversal::prepare(src, op, src.physical.shader_spaces.get(&op), &scope, b)?;
    let fields = src.result_fields(types)?;
    let outputs = traversal.publications;
    let action = traversal.write;
    let domain = traversal.domain(&scope, b, op, None, None)?;
    let width = domain.device;
    let write = if let Some((_, action, roles)) = action {
        let layout = LocalStorage::for_field(src, op, site, 0)?;
        let (cap, bounded_dest) = layout.outer()?;
        let (result_ty, fields) = fields.split_first().ok_or_else(|| invalid("write destination field"))?;
        let leaf = types::rectangular_axes(result_ty).1;
        let elem = layout.ty(1, leaf);
        let init =
            src.physical.private_inits.get(&site).ok_or_else(|| invalid("private initialization"))?;
        let (kind, args) = src.app(*init)?;
        let (place, n, initial_shape) = if let ("EmptyPrivate", [length]) = (kind, args) {
            let n = scope.value(b, *length)?;
            (b.allocate_local(cap, &elem)?, b.extent_u32(n)?, None)
        } else {
            let ("CopyInto", [seed, target]) = src.app(args[0])? else {
                return Err(invalid("private copy"));
            };
            let value = scope.value(b, *seed)?;
            let source = ArrayView::operand(src, scalars, b, *seed, value)?;
            let ty = layout.ty(0, leaf);
            let data = private_value(b, value, &ty, |_| source.as_ref())?;
            if let ("ReplacePrivate", [_, index, item]) = (kind, args) {
                let item = private_value(b, scope.bound(*item)?, &elem, |v| scalars.arrays.get(&v))?;
                let id = crate::builtins::catalog().known().array_with;
                let tag = crate::op::OpTag::Intrinsic { id, overload_idx: 0 };
                let operands = vec![data, scope.bound(*index)?, item];
                let result = b.push_inst(InstKind::Op { tag, operands }, ty)?.into();
                if let Some(view) = source {
                    let binding = src.array_binding(*target)?;
                    scalars.arrays.insert(result, binding.layout.allocate(src, b, result, view.shape)?);
                }
                return Ok(result);
            }
            let backing = if bounded_dest {
                b.project_field(data, 0, &types::sized_array(cap, elem.clone()))?
            } else {
                data
            };
            (
                b.variable(backing)?,
                b.array_length(data)?,
                source.map(|v| v.shape),
            )
        };
        let mut side = Vec::new();
        let aux = Aux::allocate(b, roles, fields.len(), n, |b, i| {
            let ty = &fields[i];
            let len = side_extent(src, action, i + 1, &width, &n, ValueRef::u32(1))?;
            let (count, bounded, elem) = if let Some(elem) = collection_element(ty) {
                let (size, bounded) = LocalStorage::for_field(src, op, site, i + 1)?.outer()?;
                (size, bounded, elem)
            } else {
                (1, false, ty.clone())
            };
            let place = b.allocate_local(count, &elem)?;
            let data = SideArray::Local(place);
            let result = if ty.is_array() { place } else { data.element(b, ValueRef::u32(0))? };
            side.push((result, bounded.then_some(len), ty.is_array().then_some(len)));
            Ok(data)
        })?;
        Some((place, n, elem, action, aux, side, bounded_dest, initial_shape))
    } else {
        None
    };
    let mut publications = Vec::with_capacity(outputs.len());
    for (i, &output) in outputs.iter().enumerate() {
        let ty = fields.get(i).ok_or_else(|| invalid("local publication field"))?;
        publications.push(traversal.publication(src, b, output, None, &[], |b| {
            let layout = LocalStorage::for_field(src, op, site, i)?;
            let (capacity, bounded) = layout.outer()?;
            let (axes, leaf) = crate::types::rectangular_axes(ty);
            let tail = result_tail(&scope, b, site, i, ty, None)?;
            let element = if axes.is_empty() {
                collection_element(ty).ok_or_else(|| invalid("local result element"))?
            } else {
                layout.ty(1, leaf)
            };
            let place = b.allocate_local(capacity, &element)?;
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
        site,
        &scope,
        b,
        width,
        &publications,
        None,
        |_, _, _, _, _, _| Ok(None),
        |b, lane, i| {
            if let Some((dest, n, element, action, aux, ..)) = &write {
                lane.write(b, *action, WriteTarget::Local(*dest), *n, element, aux, i)?;
            }
            Ok(())
        },
    )?;
    let mut values = Vec::new();
    let bind_local = |b: &mut FuncBuilder, field, value, shape| {
        let binding = src.field_binding(op, site, field)?;
        binding.layout.allocate(src, b, value, shape)
    };
    if let Some((dest, width, _, _, _, side, bounded_dest, shape)) = write {
        let value = b.local_value(dest, bounded_dest.then_some(width))?;
        let shape = match shape {
            Some(shape) => shape,
            None => {
                let tail = result_tail(&scope, b, site, 0, &fields[0], None)?;
                Shape::new(
                    Dimension {
                        device: width,
                        capacity: None,
                    },
                    tail,
                )
            }
        };
        scalars.arrays.insert(value, bind_local(b, 0, value, shape)?);
        values.push(value);
        for (place, length, extent) in side {
            let value = b.local_value(place, length)?;
            if let Some(device) = extent {
                let shape = Shape::new(
                    Dimension {
                        device,
                        capacity: None,
                    },
                    vec![],
                );
                let view = bind_local(b, values.len(), value, shape)?;
                scalars.arrays.insert(value, view);
            }
            values.push(value);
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
                    Some(p) => Some(b.load(p)?),
                    None => bounded.then_some(width),
                };
                let value = b.local_value(place, len)?;
                if let Some(n) = len {
                    outer.device = n;
                }
                let view = bind_local(b, values.len(), value, Shape::new(outer, tail))?;
                scalars.arrays.insert(value, view);
                value
            }
            Publication::LocalFinal(p) => b.load(p)?,
            _ => return Err(invalid("private publication")),
        });
    }
    Ok(b.pack(values)?)
}
fn result_tail(
    scope: &Scope<'_, '_>,
    b: &mut FuncBuilder,
    site: i64,
    field: usize,
    storage: &Type,
    bindings: Option<&BindingAllocator<'_>>,
) -> Result<Vec<Dimension>, OptimizeError> {
    let rank = crate::types::rectangular_axes(storage).0.len().max(1);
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
                let bindings = bindings.ok_or(OptimizeError::Unsupported("unbounded private array"))?;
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
    Views(Vec<ArrayView>, Vec<Vec<usize>>),
}
impl Items {
    fn write(
        &self,
        b: &mut FuncBuilder,
        position: ValueRef,
        value: ValueRef,
        scope: &ScalarScope,
    ) -> Result<(), OptimizeError> {
        match self {
            Items::Local { place, element, .. } => {
                let target = WriteTarget::Local(*place).element(b, position, element)?;
                store_value(b, target, value, |v| scope.arrays.get(&v))?;
            }
            Items::Views(views, paths) => {
                let source = scope.arrays.get(&value);
                if views.len() > 1 && (source.is_some() || b.func().value_ref_type(value).is_array()) {
                    let columns = views
                        .iter()
                        .map(|view| {
                            view.row(b, position)?.ok_or_else(|| invalid("array field destination"))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let source = source.ok_or_else(|| invalid("array publication binding"))?;
                    source.split_rows(b, &columns, paths)?;
                } else {
                    for (i, view) in views.iter().enumerate() {
                        let item = b.field_path(value, &paths[i])?;
                        view.write_value(b, position, item, scope)?;
                    }
                }
            }
        }
        Ok(())
    }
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
                items: Items::Views(views, _),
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
        bindings: &BindingAllocator<'_>,
        lane: Option<(&Dimension, ValueRef)>,
    ) -> Result<(), OptimizeError> {
        let result = scope.region_with(self.src, body, b, 1, |scope, e, b| {
            let row = Some(Destination::Row(dest));
            self.region_event(body, scope, e, b, row, None, bindings, lane)
        })?[0];
        dest.copy_value(b, result, scope)
    }

    pub(super) fn region_event(
        &self,
        body: TermId,
        scope: &mut ScalarScope,
        e: Event,
        b: &mut FuncBuilder,
        destination: Option<Destination<'_>>,
        allocation: Option<i64>,
        bindings: &BindingAllocator<'_>,
        lane: Option<(&Dimension, ValueRef)>,
    ) -> Result<Results, OptimizeError> {
        let src = self.src;
        let site = event_number(src.dag, e.id)?;
        if let Some(&plan) = src.physical.memory_loops.get(&(body, site)) {
            return Ok(smallvec::smallvec![super::memory_loop::emit(
                self, plan, e, scope, b, bindings, lane
            )?]);
        }
        let key = (body, e.op, site, destination.is_some() || allocation.is_some());
        let action = src.physical.region_actions.get(&key).map(|&a| src.app(a)).transpose()?;
        let destination = destination.filter(|_| allocation.is_none_or(|assigned| assigned == site));
        let (fields, target) = match (action, destination) {
            (None | Some(("AllocateBuffer", [_]) | ("BorrowArray", [])), Some(dest))
                if allocation == Some(site) =>
            {
                (e.types, Some((0, dest)))
            }
            (None, _) if src.physical.branch_destinations.contains_key(&(e.op, site)) => (e.types, None),
            (None, _) => return scope.event(src, e, b),
            (Some(("BorrowArray", [])), _) => (e.types, Some((0, Destination::Borrow))),
            (Some(("ForwardDestination", [f])), Some(Destination::Row(dest))) => {
                let args = scope.operands(src, e.args, b)?;
                let (mut child, inner) = scope.bind_callback(src, b, *f, &args)?;
                self.fill_region(inner, &mut child, b, dest, bindings, None)?;
                scope.arrays.insert(dest.data, dest.clone());
                return Ok(smallvec::smallvec![dest.data]);
            }
            (Some(("FillDestination", [i])), Some(dest)) => (e.types, Some((src.usize(*i)?, dest))),
            (Some(("AllocateBuffer", [fields])), _) => (*fields, None),
            _ => return Err(invalid("region storage action")),
        };
        self.write_event(scope, b, e, fields, target, bindings)
    }

    fn write_event(
        &self,
        scope: &mut ScalarScope,
        b: &mut FuncBuilder,
        event: Event,
        fields: TermId,
        target: Option<(usize, Destination<'_>)>,
        bindings: &BindingAllocator<'_>,
    ) -> Result<Results, OptimizeError> {
        let src = self.src;
        let mut targets = Vec::new();
        for &t in src.vector(fields)? {
            targets.push(Target {
                ty: src.ty(t)?,
                destination: Destination::Scratch,
                output: None,
            });
        }
        if let Some((i, destination)) = target {
            let Some(field) = targets.get_mut(i) else {
                return Err(invalid("region result slot"));
            };
            field.destination = destination;
        }
        if src.app(event.op)?.0 == "Choose" {
            return self.choose(event, scope, b, &targets, bindings);
        }
        let views = self.emit(event, scope, b, &targets, bindings, None, None)?;
        super::bind_results(scope, b, &targets, views, src.vector(event.types)?.len())
    }

    /// Execute each arm once. Arrays have a common backing block, while
    /// scalars and live dimensions are arguments to the merge block.
    pub(super) fn choose(
        &self,
        event: Event,
        scalars: &mut ScalarScope,
        b: &mut FuncBuilder,
        targets: &[Target],
        bindings: &BindingAllocator<'_>,
    ) -> Result<Results, OptimizeError> {
        let src = self.src;
        let op = event.op;
        let site = event_number(src.dag, event.id)?;
        let fields = src.physical.branch_destinations.get(&(op, site));
        // Reserve only the backing block here. Each arm binds its own live view.
        let mut blocks = Vec::new();
        for (i, t) in targets.iter().enumerate() {
            let field = fields.and_then(|fs| fs.get(&i));
            blocks.push(match (t.destination, field) {
                (Destination::Scratch, Some(field)) if field.borrow => None,
                (Destination::Scratch, Some(field)) => {
                    let dims = src
                        .vector(src.branch_bounds(field)?)?
                        .iter()
                        .map(|&axis| super::extent::count(src, self.params, self.inputs, axis))
                        .collect::<Result<Vec<_>, _>>()?;
                    let mut dims = dims.into_iter();
                    let cells = super::array_view::product(
                        dims.next().ok_or_else(|| invalid("branch rank"))?,
                        dims,
                    );
                    let decl =
                        bindings.reserve_buffer(cells, t.storage_element(), InitialContents::Zeroed)?;
                    Some(Destination::Buffer(bindings.declare(decl)))
                }
                (d @ Destination::Row(_), _) | (d, Some(_)) => Some(d),
                _ => None,
            });
        }
        let results = scalars.choose(src, event, b, |arm, region, b, arity| {
            let mut direct = vec![false; targets.len()];
            let mut values = arm.region_with(src, region, b, arity, |scope, e, b| {
                let w = event_number(src.dag, e.id)?;
                if let Some(&i) = src.physical.branch_writes.get(&(site, w)) {
                    direct[i] = true;
                    let dest = blocks[i].ok_or_else(|| invalid("branch writer destination"))?;
                    return self.write_event(scope, b, e, e.types, Some((0, dest)), bindings);
                }
                self.region_event(region, scope, e, b, None, None, bindings, None)
            })?;
            let result = src.schedule(region)?.result;

            for (i, &dest) in blocks.iter().enumerate() {
                let Some(destination) = dest.filter(|_| !direct[i]) else {
                    continue;
                };
                let term = src.physical.field(result, i, targets.len())?;
                let value = values[i];
                let source = arm.arrays.get(&value);
                let shape = match source {
                    Some(v) => v.shape.clone(),
                    None => Shape::operand(src, arm, b, term, value)?
                        .ok_or_else(|| invalid("branch result shape"))?,
                };
                let target = Target {
                    destination,
                    ty: targets[i].ty.clone(),
                    output: None,
                };
                let view = match destination {
                    Destination::Row(row) => row.clone(),
                    _ => {
                        let field =
                            fields.and_then(|fs| fs.get(&i)).ok_or_else(|| invalid("branch binding"))?;
                        target.resolve(
                            src,
                            src.array_binding(field.binding)?,
                            b,
                            shape,
                            bindings,
                            InitialContents::Zeroed,
                        )?
                    }
                };
                view.copy_value(b, value, arm)?;
                values[i] = view.data;
                arm.arrays.insert(view.data, view);
            }
            Ok(values)
        })?;
        // The merge supplies live lengths. The common block's capacity comes
        // from the guarded plan, even when one arm has no eager host bound.
        for (&i, field) in fields.into_iter().flatten() {
            let value = if results.len() == 1 && targets.len() > 1 {
                b.field(results[0], i)?
            } else {
                *results.get(i).ok_or_else(|| invalid("branch result slot"))?
            };
            let view = scalars.arrays.get_mut(&value).ok_or_else(|| invalid("branch result view"))?;
            self.bind_bounds(&mut view.shape, src.branch_bounds(field)?)?;
        }
        Ok(results)
    }

    fn bind_bounds(&self, shape: &mut Shape, axes: TermId) -> Result<(), OptimizeError> {
        let bounds = self.src.vector(axes)?;
        shape.set_bounds(bounds, |n| {
            super::extent::count(self.src, self.params, self.inputs, n)
        })
    }

    pub(super) fn emit(
        &self,
        event: Event,
        scalars: &ScalarScope,
        b: &mut FuncBuilder,
        targets: &[Target],
        bindings: &BindingAllocator<'_>,
        execution: Option<StageExecution>,
        pass: Option<TilePass>,
    ) -> Result<Vec<ArrayView>, OptimizeError> {
        let Self { src, params, inputs } = *self;
        let op = event.op;
        let site = event_number(src.dag, event.id)?;
        if let Some(&id) = src.physical.views.get(&site) {
            let binding = src.array_binding(id)?;
            let [target] = targets else {
                return Err(invalid("array binding arity"));
            };
            return Ok(vec![target.bind_array(src, scalars, b, site, binding, bindings)?]);
        }
        let bound = strict_operands(src, scalars, b, op)?;
        let scope = Scope {
            src,
            params,
            inputs,
            scalars,
            bound: &bound,
        };
        let (target, extra) = targets.split_first().ok_or_else(|| invalid("traversal result"))?;

        let element = target.element();
        let traversal = Traversal::prepare(src, op, src.physical.spaces.get(&op), &scope, b)?;
        let publications = traversal.publications;
        let action = traversal.write;
        let row = match target.destination {
            Destination::Row(v) => Some(v),
            _ => None,
        };
        let domain = traversal.domain(&scope, b, op, row, Some(bindings))?;
        let width = domain.device;
        let mut outputs = Vec::new();
        let writer = |b: &mut FuncBuilder, i: usize, shape, contents| {
            let t = &targets[i];
            t.resolve(src, t.writer(src, op, site, i)?, b, shape, bindings, contents)
        };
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
                    if let Destination::Row(v) = t.destination {
                        views.push(v.clone());
                        continue;
                    }
                    let tail = result_tail(&scope, b, site, field + i, &t.ty, Some(bindings))?;
                    let shape = Shape::new(domain.clone(), tail);
                    views.push(writer(b, field + i, shape, InitialContents::Zeroed)?);
                }
                let paths = (0..views.len())
                    .map(|i| {
                        src.physical.column_paths.get(&(op, i)).cloned().unwrap_or_else(|| {
                            if views.len() == 1 {
                                vec![]
                            } else {
                                vec![i]
                            }
                        })
                    })
                    .collect();
                Ok(Items::Views(views, paths))
            })?);
        }

        let write = if let Some((initial, action, roles)) = action {
            let seed = if src.physical.fresh_lengths.contains_key(&initial) {
                None
            } else {
                Some(scope.value(b, initial)?)
            };
            // An owned destination preserves its complete binding, including
            // the offset and strides. Only a new destination needs a copy.
            let destination = if let (Destination::Input(_), Some(value)) = (target.destination, seed) {
                ArrayView::operand(src, scalars, b, initial, value)?
                    .ok_or_else(|| invalid("consumed array binding"))?
            } else {
                let dest = if let Some(row) = row {
                    row.clone()
                } else {
                    let shape = self.allocated_shape(scalars, b, initial, seed, bindings)?;
                    let contents = if seed.is_some() {
                        InitialContents::Zeroed
                    } else {
                        InitialContents::Uninitialized
                    };
                    writer(b, 0, shape, contents)?
                };
                if let Some(value) = seed {
                    dest.copy_value(b, value, scalars)?;
                }
                dest
            };
            let output_width = destination.width();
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
                let view = writer(b, i + 1, Shape::new(extent, vec![]), InitialContents::Zeroed)?;
                let data = SideArray::View(view.data);
                side_outputs.push(view);
                Ok(data)
            })?;
            let aux = match src.physical.atomic_writes.get(&site) {
                Some(&op) => Aux::Atomic(op),
                None => aux,
            };
            Some((action, destination, aux, side_outputs))
        } else {
            None
        };
        if let (Some(StageExecution::OrderedTiles { lanes, .. }), Some(pass)) = (execution, pass) {
            traversal.ordered_tiles(&scope, b, width, &outputs, lanes, pass, Some(bindings))?;
        } else {
            let mut captures = std::collections::BTreeMap::<usize, LookupMap<TermId, ValueRef>>::new();
            if execution.is_some() {
                for &(step, term, actual, ty) in src.physical.host_captures.get(&site).into_iter().flatten()
                {
                    let value = super::extent::value(src, params, inputs, actual)?;
                    captures
                        .entry(step)
                        .or_default()
                        .insert(term, bindings.upload(b, &src.ty(ty)?, value)?);
                }
            }
            traversal.emit_lanes(
                site,
                &scope,
                b,
                width,
                &outputs,
                execution,
                |b, values, index, i, f, args| {
                    if let Some(dest) = outputs.iter().find_map(|out| out.row_for_step(i)) {
                        let row = dest.row(b, index)?.ok_or_else(|| invalid("row destination"))?;
                        let (mut child, body) = values.bind_callback(src, b, f, args)?;
                        self.fill_region(body, &mut child, b, &row, bindings, Some((&domain, index)))?;
                        let data = row.data;
                        values.to_mut().arrays.insert(data, row);
                        return Ok(Some(data));
                    }

                    if let Some(substitutions) = captures.get(&i) {
                        let (mut child, body) = values.bind_callback(src, b, f, args)?;
                        for (&term, &value) in substitutions {
                            child.bind(term, value);
                        }
                        return Ok(Some(child.region(src, body, b)?));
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
        }
        if let Some((_, dest, _, mut side_outputs)) = write {
            side_outputs.insert(0, dest);
            return Ok(side_outputs);
        }
        let mut results = Vec::new();
        for output in outputs {
            match output {
                Publication::Each {
                    items: Items::Views(views, _),
                    cursor,
                    ..
                } => {
                    let kept = cursor.map(|p| b.load(p)).transpose()?;
                    for view in views {
                        let output = if let Some(n) = kept {
                            let dim = Dimension {
                                device: n,
                                capacity: view.shape.outer().capacity.clone(),
                            };
                            view.slice(b, ValueRef::u32(0), dim)?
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
                    let value = b.load(place)?;
                    let field = results.len();
                    results.extend(self.publish_value(
                        scalars,
                        seed,
                        b,
                        value,
                        targets,
                        bindings,
                        pass,
                        &[],
                        Some((op, site, field)),
                    )?);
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
            Self::Storage(view) => {
                let offset = view.offset(b, index)?;
                Ok(b.element_place(view.data, offset)?)
            }
            Self::Local(place) => Ok(b.place_index(place, index, ty)?),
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
                let key = b.integer_cast(key, &types::u32())?;
                let valid = b.binary(BinaryOperator::Less, key, length, &types::bool_type())?;
                b.guard_if(valid, |b| {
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
                                return row.copy_value(b, value, &child);
                            }
                            return row.copy_value(b, value, self.scope.scalars);
                        }
                    }
                    let place = dest.element(b, key, element)?;
                    if let ("AccumulateAt", [_, _, _, f, captures]) = src.app(action)? {
                        if let Aux::Atomic(AtomicOp::CompareExchange) = aux {
                            // An unsuccessful weak exchange supplies the next expected
                            // value. Recompute only the pure reducer on each retry.
                            let blocks = b.create_loop();
                            let expected = b.add_block_param(blocks.header, element.clone()).into();
                            blocks.enter(b, vec![ValueRef::Const(ConstantValue::I32(0))])?;
                            let next = self.scope.invoke(b, *f, vec![expected, value])?;
                            let pair = b
                                .push_inst(
                                    InstKind::Atomic {
                                        place,
                                        op: AtomicOp::CompareExchange,
                                        values: vec![expected, next],
                                    },
                                    types::tuple(vec![element.clone(), types::bool_type()]),
                                )?
                                .into();
                            let observed = b.field(pair, 0)?;
                            let success = b.field(pair, 1)?;
                            let retry = b.binary(
                                BinaryOperator::Equal,
                                success,
                                ValueRef::Const(ConstantValue::Bool(false)),
                                &types::bool_type(),
                            )?;
                            blocks.enter_body(b, retry)?;
                            blocks.enter_continuing(b)?;
                            blocks.finish(b, vec![observed])?;
                            return Ok(());
                        }
                        if let Aux::Atomic(op) = aux {
                            b.push_inst(
                                InstKind::Atomic {
                                    place,
                                    op: *op,
                                    values: vec![value],
                                },
                                element.clone(),
                            )?;
                            return Ok(());
                        }
                        let old = b.load(place)?;
                        let mut args = vec![b.storage_cast(old, element)?, value];
                        for &t in src.vector(*captures)? {
                            args.push(self.scope.bound(t)?);
                        }
                        value = self.scope.invoke(b, *f, args)?;
                    }
                    Ok(b.store(place, value)?)
                })
            }
            ("RepeatEmissions", [count, steps, child]) => {
                let n = self.value(b, *count)?;
                let count = b.extent_u32(n)?;
                b.serial_range(count, |b, j| {
                    let mut inner = Lane {
                        scope: self.scope,
                        items: self.items.clone(),
                        steps: self.steps.clone(),
                        repeat: Some(b.integer_cast(j, &types::i32())?),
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
                    None => b.array_length(row)?,
                };
                let start = b.load(*cursor)?;
                let remaining = b.binary(BinaryOperator::Subtract, length, start, &types::u32())?;
                let fits = b.binary(BinaryOperator::LessEqual, n, remaining, &types::bool_type())?;
                b.guard_if(fits, |b| {
                    let end = b.binary(BinaryOperator::Add, start, n, &types::u32())?;
                    b.store(*cursor, end)?;
                    b.serial_range(n, |b, j| {
                        let at = b.binary(BinaryOperator::Add, start, j, &types::u32())?;
                        let sub = match src_row {
                            Some(view) => view.row(b, j)?,
                            None => None,
                        };
                        let value = match (&sub, src_row) {
                            (Some(view), _) => view.data,
                            (None, Some(view)) => view.read(b, j, element)?,
                            (None, None) => b.read_item(row, j, element)?,
                        };
                        match dest {
                            WriteTarget::Storage(view) => {
                                if let Some(src) = sub {
                                    let row = view.row(b, at)?.ok_or_else(|| invalid("destination row"))?;
                                    return row.copy_from(b, &src);
                                }
                                view.write_value(b, at, value, self.scope.scalars)
                            }
                            WriteTarget::Local(_) => {
                                let p = dest.element(b, at, element)?;
                                store_value(b, p, value, |v| sub.as_ref().filter(|row| row.data == v))
                            }
                        }
                    })
                })?;
                let start = b.integer_cast(start, &types::i32())?;
                let start = b
                    .push_inst(
                        InstKind::select(ValueRef::Const(ConstantValue::I32(-1)), start, fits),
                        types::i32(),
                    )?
                    .into();
                let used = b.push_inst(InstKind::select(ValueRef::u32(0), n, fits), types::u32())?.into();
                let used = b.integer_cast(used, &types::i32())?;
                let mut columns = records.iter();
                for value in [start, used, side] {
                    SideArray::publish(b, &mut columns, index, value)?;
                }
                if columns.next().is_some() {
                    return Err(invalid("excess row columns"));
                }
                Ok(())
            }
            ("AppendAtKey", [key, item]) => {
                let Aux::Buckets { counts, flag } = aux else {
                    return Err(invalid("bucket publication"));
                };
                let key = self.value(b, *key)?;
                let key = b.integer_cast(key, &types::u32())?;
                bounded(b, key, length, *flag, |b| {
                    let place = counts.element(b, key)?;
                    let offset = b.load(place)?;
                    let next = b.binary(BinaryOperator::Add, offset, ValueRef::u32(1), &types::u32())?;
                    b.store(place, next)?;
                    match dest {
                        WriteTarget::Storage(view) => {
                            let row = view.row(b, key)?.ok_or_else(|| invalid("bucket row shape"))?;
                            bounded(b, offset, row.width(), *flag, |b| {
                                let value = self.value(b, *item)?;
                                row.write_value(b, offset, value, self.scope.scalars)
                            })
                        }
                        WriteTarget::Local(_) => {
                            let row = dest.element(b, key, element)?;
                            let data = b.load(row)?;
                            let width = b.array_length(data)?;
                            let elem =
                                collection_element(element).ok_or_else(|| invalid("bucket element"))?;
                            bounded(b, offset, width, *flag, |b| {
                                let is_bounded =
                                    element.array_variant().is_some_and(types::is_array_variant_bounded);
                                let target = if is_bounded {
                                    let cap = fixed_collection_size(element)
                                        .ok_or_else(|| invalid("bucket row capacity"))?;
                                    let backing =
                                        b.project_field(data, 0, &types::sized_array(cap, elem.clone()))?;
                                    b.variable(backing)?
                                } else {
                                    row
                                };
                                let p = WriteTarget::Local(target).element(b, offset, &elem)?;
                                let v = self.value(b, *item)?;
                                store_value(b, p, v, |v| self.scope.scalars.arrays.get(&v))?;
                                if is_bounded {
                                    let result = b.local_value(target, Some(width))?;
                                    b.store(row, result)?;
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
    fn publish<'a>(
        b: &mut FuncBuilder,
        columns: &mut impl Iterator<Item = &'a Self>,
        index: ValueRef,
        value: ValueRef,
    ) -> Result<(), OptimizeError> {
        if let Type::Constructed(TypeName::Tuple(_), fields) = b.func().value_ref_type(value) {
            for (i, ty) in fields.iter().enumerate() {
                let field = b.project_field(value, i as u32, ty)?;
                Self::publish(b, columns, index, field)?;
            }
            return Ok(());
        }
        let column = columns.next().ok_or_else(|| invalid("missing row column"))?;
        let place = column.element(b, index)?;
        Ok(b.store(place, value)?)
    }

    fn element(self, b: &mut FuncBuilder, i: ValueRef) -> Result<PlaceId, OptimizeError> {
        match self {
            Self::View(v) => Ok(b.element_place(v, i)?),
            Self::Local(p) => {
                let elem = collection_element(b.place_elem_ty(p))
                    .ok_or_else(|| invalid("local output element"))?;
                WriteTarget::Local(p).element(b, i, &elem)
            }
        }
    }

    fn clear(self, b: &mut FuncBuilder, length: ValueRef) -> Result<(), OptimizeError> {
        b.serial_range(length, |b, i| {
            let p = self.element(b, i)?;
            Ok(b.store(p, ValueRef::u32(0))?)
        })
    }
}

pub(super) fn store_value<'a>(
    b: &mut FuncBuilder,
    place: PlaceId,
    value: ValueRef,
    view: impl Fn(ValueRef) -> Option<&'a ArrayView>,
) -> Result<(), OptimizeError> {
    let ty = b.place_elem_ty(place).clone();
    let value = private_value(b, value, &ty, view)?;
    Ok(b.store(place, value)?)
}

pub(in crate::egglog::to_ssa) fn private_value<'a>(
    b: &mut FuncBuilder,
    value: ValueRef,
    ty: &Type,
    view: impl Fn(ValueRef) -> Option<&'a ArrayView>,
) -> Result<ValueRef, OptimizeError> {
    b.storage_cast_with(value, ty, &|b, item, ty| {
        view(item).map(|v| copy_private(b, v, ty)).transpose()
    })
}

fn copy_private(b: &mut FuncBuilder, view: &ArrayView, ty: &Type) -> Result<ValueRef, OptimizeError> {
    let capacity =
        fixed_collection_size(ty).ok_or(OptimizeError::Unsupported("unbounded private array"))?;
    let elem = collection_element(ty).ok_or_else(|| invalid("private array element"))?;
    let bounded = ty.array_variant().is_some_and(types::is_array_variant_bounded);
    b.build_private(capacity, &elem, view.width(), bounded, |b, i| {
        match view.row(b, i)? {
            Some(row) => copy_private(b, &row, &elem),
            None => view.read(b, i, &elem),
        }
    })
}

enum Aux {
    None,
    Atomic(AtomicOp),
    Rows {
        records: Vec<SideArray>,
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
        mut side_array: impl FnMut(&mut FuncBuilder, usize) -> Result<SideArray, OptimizeError>,
    ) -> Result<Self, OptimizeError> {
        match (roles, fields) {
            (WriteRoles::Destination, 0) => Ok(Self::None),
            (WriteRoles::Rows, 1..) => Ok(Self::Rows {
                records: (0..fields).map(|i| side_array(b, i)).collect::<Result<_, _>>()?,
                cursor: b.variable(ValueRef::u32(0))?,
            }),
            (WriteRoles::Buckets, 2) => {
                let counts = side_array(b, 0)?;
                counts.clear(b, length)?;
                let flag = side_array(b, 1)?.element(b, ValueRef::u32(0))?;
                b.store(flag, ValueRef::u32(0))?;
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
    let invalid = b.binary(BinaryOperator::GreaterEqual, i, n, &types::bool_type())?;
    b.guard_if(invalid, |b| b.store(flag, ValueRef::u32(1)))?;
    let valid = b.binary(BinaryOperator::Less, i, n, &types::bool_type())?;
    b.guard_if(valid, body)
}

impl ArrayView {
    fn write_value(
        &self,
        b: &mut FuncBuilder,
        index: ValueRef,
        item: ValueRef,
        scope: &ScalarScope,
    ) -> Result<(), OptimizeError> {
        if let Some(row) = self.row(b, index)? {
            return row.copy_value(b, item, scope);
        }
        self.store(b, index, item, |v| scope.arrays.get(&v))
    }

    // A product of arrays has one binding per column. Index each through
    // its own layout, just as when supplying arguments to a traversal.
    pub(super) fn copy_value(
        &self,
        b: &mut FuncBuilder,
        value: ValueRef,
        scope: &ScalarScope,
    ) -> Result<(), OptimizeError> {
        if self.is_known_empty() {
            return Ok(());
        }
        if let Some(source) = scope.arrays.get(&value) {
            return self.copy_from(b, source);
        }
        b.serial_range(self.width(), |b, i| {
            let mut values = Cow::Borrowed(scope);
            let item = coordinates(b, &mut values, value, &[0], &[i])?;
            self.write_value(b, i, item, &values)
        })
    }
}

fn coordinates(
    b: &mut FuncBuilder,
    values: &mut Cow<'_, ScalarScope>,
    mut xs: ValueRef,
    axes: &[usize],
    coords: &[ValueRef],
) -> Result<ValueRef, OptimizeError> {
    if let Type::Constructed(types::TypeName::Tuple(_), fields) = b.func().value_ref_type(xs) {
        if !values.arrays.contains_key(&xs) {
            let mut items = Vec::with_capacity(fields.len());
            for (i, ty) in fields.iter().enumerate() {
                let component = b.project_field(xs, i as u32, ty)?;
                items.push(coordinates(b, values, component, axes, coords)?);
            }
            return Ok(b.pack(items)?);
        }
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
        let view = values.arrays.get(&xs);
        let elem = ArrayView::element_type(b, xs, view)?;
        xs = match view {
            Some(view) => view.read(b, i, &elem)?,
            None => b.read_item(xs, i, &elem)?,
        };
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
        bindings: Option<&BindingAllocator<'_>>,
    ) -> Result<Dimension, OptimizeError> {
        let plan = scope.src.physical;
        let mut d = match (&self.space, row) {
            (_, Some(v)) if plan.output_width.contains(&op) => v.shape.outer().clone(),
            (Space::Input(a), _) => {
                scope.prior(b, *a)?.ok_or_else(|| invalid("iteration input shape"))?.outer().clone()
            }
            (Space::HostCount(h), _) => bindings
                .ok_or_else(|| invalid("missing host width binding"))?
                .dimension(b, scope.scalar_count(*h)?)?,
            (Space::Count(n), _) => match scope.src.app(*n)? {
                ("I32", [k]) => Dimension::fixed(scope.src.number(*k)?.max(0) as u32),
                _ => {
                    let value = scope.value(b, *n)?;
                    Dimension {
                        device: b.extent_u32(value)?,
                        capacity: None,
                    }
                }
            },
            (Space::Axes { .. }, _) => Dimension::fixed(1),
        };
        if d.capacity.is_none() {
            d.capacity =
                plan.publication_capacities.get(&op).map(|&n| scope.scalar_count(n)).transpose()?;
        }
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
            PlannedPublication::Each { gate, source, .. } => Ok(Publication::Each {
                gate: *gate,
                source: *source,
                direct_step,
                items: allocate(b)?,
                cursor: self.cursors.get(gate).map(|&(place, _)| place),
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
    fn ordered_tiles(
        &self,
        scope: &Scope<'_, '_>,
        b: &mut FuncBuilder,
        width: ValueRef,
        outputs: &[Publication],
        lanes: u32,
        pass: TilePass,
        bindings: Option<&BindingAllocator>,
    ) -> Result<(), OptimizeError> {
        let [carry] = self.carries.as_slice() else {
            return Err(invalid("workgroup carry"));
        };
        let seed = b.load(carry.place)?;
        let ty = b.func().value_ref_type(seed);
        use BinaryOperator::{Add, Divide, Less, Remainder, Subtract};
        let uint = types::u32();
        let one = ValueRef::u32(1);
        let zero = ValueRef::u32(0);
        let totals = bindings.map(|x| x.carry_totals(b, &ty)).transpose()?.flatten();
        let (group, grid) = group_range(b, scope.scalars)?;
        // All phases use the same contiguous partition, including a short final group.
        let (start, length) = if matches!(pass, TilePass::Whole) {
            (zero, width)
        } else if matches!(pass, TilePass::Fold | TilePass::Prefix) {
            (
                zero,
                b.array_length(totals.ok_or_else(|| invalid("partial input"))?)?,
            )
        } else {
            let q = b.binary(Divide, width, grid, &uint)?;
            let r = b.binary(Remainder, width, grid, &uint)?;
            let more = b.binary(Less, group, r, &types::bool_type())?;
            let prior = b.push_inst(InstKind::select(r, group, more), uint.clone())?.into();
            let extra = b.push_inst(InstKind::select(zero, one, more), uint.clone())?.into();
            let start = b.binary(BinaryOperator::Multiply, group, q, &uint)?;
            (
                b.binary(Add, start, prior, &uint)?,
                b.binary(Add, q, extra, &uint)?,
            )
        };
        let lane = gpu_index(b, crate::builtins::catalog().known().local_id)?;
        if matches!(pass, TilePass::SeededPrefixes) {
            let has_prior = b.binary(Less, zero, group, &types::bool_type())?;
            let totals = totals.ok_or_else(|| invalid("partial input"))?;
            b.guard_if(has_prior, |b| {
                let previous = b.binary(Subtract, group, one, &uint)?;
                let prefix = b.read_element(totals, previous, &ty)?;
                b.store(carry.place, prefix)
            })?;
        }
        let bank = b.fixed_scratch(&ty, 0, lanes)?;
        let slot = b.element_place(bank, lane)?;
        let partial = b.variable(seed)?;
        b.strided_range(length, ValueRef::u32(0), ValueRef::u32(lanes), |b, base| {
            let remaining = b.binary(BinaryOperator::Subtract, length, base, &types::u32())?;
            let active = b.binary(BinaryOperator::Less, lane, remaining, &types::bool_type())?;
            let index = b.binary(BinaryOperator::Add, base, lane, &types::u32())?;
            let index = b.binary(Add, start, index, &uint)?;
            b.store(partial, seed)?;
            b.guard_if(active, |b| {
                if matches!(pass, TilePass::Fold | TilePass::Prefix) {
                    let value =
                        b.read_element(totals.ok_or_else(|| invalid("partial input"))?, index, &ty)?;
                    return Ok::<_, OptimizeError>(b.store(partial, value)?);
                }
                let mut values = Cow::Borrowed(scope.scalars);
                let items = self.linear_items(b, &mut values, index)?;
                let scope = Scope {
                    scalars: &values,
                    ..*scope
                };
                self.with_lane(
                    &scope,
                    b,
                    items,
                    |_, _, _, _, _| Ok(None),
                    |b, lane| {
                        let value = lane.value(b, carry.item)?;
                        store_value(b, partial, value, |v| lane.scope.scalars.arrays.get(&v))
                    },
                )
            })?;
            // Each round reads the preceding interval before any lane overwrites its slot.
            for shift in (0..lanes.trailing_zeros()).map(|k| 1 << k) {
                let value = b.load(partial)?;
                b.store(slot, value)?;
                b.push_void_inst(InstKind::ControlBarrier)?;
                let offset = ValueRef::u32(shift);
                let has_left = b.binary(BinaryOperator::GreaterEqual, lane, offset, &types::bool_type())?;
                b.guard_if(has_left, |b| -> Result<(), OptimizeError> {
                    let index = b.binary(BinaryOperator::Subtract, lane, offset, &types::u32())?;
                    let left = b.read_element(bank, index, &ty)?;
                    let prefix = carry.combine(b, scope, left, value)?;
                    Ok(b.store(partial, prefix)?)
                })?;
                b.push_void_inst(InstKind::ControlBarrier)?;
            }
            let prior = b.load(carry.place)?;
            let local = b.load(partial)?;
            let prefix = carry.combine(b, scope, prior, local)?;
            b.store(slot, prefix)?;
            b.push_void_inst(InstKind::ControlBarrier)?;
            let total = b.read_element(bank, ValueRef::u32(lanes - 1), &ty)?;
            b.store(carry.place, total)?;
            // A private scan result must be visible in full to each lane before reusing the bank.
            for output in outputs {
                if let Publication::Each {
                    items: items @ Items::Local { .. },
                    ..
                } = output
                {
                    let short = b.binary(Less, remaining, ValueRef::u32(lanes), &types::bool_type())?;
                    let n = b.push_inst(
                        InstKind::select(ValueRef::u32(lanes), remaining, short),
                        uint.clone(),
                    )?;
                    b.serial_range(n.into(), |b, i| {
                        let position = b.binary(Add, base, i, &uint)?;
                        let value = b.read_element(bank, i, &ty)?;
                        items.write(b, position, value, scope.scalars)
                    })?;
                }
            }
            b.push_void_inst(InstKind::ControlBarrier)?;
            b.guard_if(active, |b| -> Result<(), OptimizeError> {
                if matches!(pass, TilePass::Fold | TilePass::Prefix) {
                    if matches!(pass, TilePass::Prefix) {
                        let dst =
                            b.element_place(totals.ok_or_else(|| invalid("partial output"))?, index)?;
                        b.store(dst, prefix)?;
                    }
                    return Ok(());
                }
                for output in outputs.iter().filter(|_| !matches!(pass, TilePass::Chunks)) {
                    if let Publication::Each {
                        items: items @ Items::Views(..),
                        ..
                    } = output
                    {
                        items.write(b, index, prefix, scope.scalars)?;
                    }
                }
                Ok(())
            })
        })?;
        if matches!(pass, TilePass::Chunks) {
            let leader = b.binary(BinaryOperator::Equal, lane, zero, &types::bool_type())?;
            b.guard_if(leader, |b| -> Result<(), OptimizeError> {
                let dst = b.element_place(totals.ok_or_else(|| invalid("partial output"))?, group)?;
                let value = b.load(carry.place)?;
                Ok(b.store(dst, value)?)
            })?;
        }
        Ok(())
    }

    fn linear_items(
        &self,
        b: &mut FuncBuilder,
        values: &mut Cow<'_, ScalarScope>,
        i: ValueRef,
    ) -> Result<Vec<ValueRef>, OptimizeError> {
        self.indexed.iter().map(|&xs| coordinates(b, values, xs, &[0], &[i])).collect()
    }

    fn with_lane<R>(
        &self,
        scope: &Scope<'_, '_>,
        b: &mut FuncBuilder,
        items: Vec<ValueRef>,
        mut direct: impl FnMut(
            &mut FuncBuilder,
            &mut Cow<'_, ScalarScope>,
            usize,
            TermId,
            &[ValueRef],
        ) -> Result<Option<ValueRef>, OptimizeError>,
        body: impl FnOnce(&mut FuncBuilder, &Lane<'_, '_, '_>) -> Result<R, OptimizeError>,
    ) -> Result<R, OptimizeError> {
        let active = *scope;
        let mut lane = Lane {
            scope: &active,
            items,
            steps: vec![],
            repeat: None,
        };
        let mut values = Cow::Borrowed(active.scalars);
        lane.run_with(b, self.steps, |b, i, _, f, args| {
            if let Some(v) = direct(b, &mut values, i, f, &args)? {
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
        body(b, &lane)
    }

    fn emit_lanes(
        &self,
        site: i64,
        scope: &Scope<'_, '_>,
        b: &mut FuncBuilder,
        width: ValueRef,
        outputs: &[Publication],
        execution: Option<StageExecution>,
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
        if let Some((_, lanes)) = scope.scalars.segment.filter(|(s, _)| *s == site) {
            return self.ordered_tiles(scope, b, width, outputs, lanes, TilePass::Whole, None);
        }
        let arrays = &self.indexed;
        let carries = &self.carries;
        let mut visit = |b: &mut FuncBuilder, index, items, scalars: &ScalarScope| {
            let active = Scope { scalars, ..*scope };
            self.with_lane(
                &active,
                b,
                items,
                |b, values, i, f, args| direct(b, values, index, i, f, args),
                |b, lane| {
                    for carry in carries {
                        carry.advance(b, lane)?;
                    }
                    for (field, output) in outputs.iter().enumerate() {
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
                            let position = if let Some(p) = cursor { b.load(*p)? } else { index };
                            let store =
                                |b: &mut FuncBuilder| items.write(b, position, value, lane.scope.scalars);
                            if scope.scalars.segment.is_some() && matches!(items, Items::Views(..)) {
                                let id = gpu_index(b, crate::builtins::catalog().known().local_id)?;
                                let leader = b.binary(
                                    BinaryOperator::Equal,
                                    id,
                                    ValueRef::u32(0),
                                    &types::bool_type(),
                                )?;
                                b.guard_if(leader, store)?;
                            } else {
                                store(b)?;
                            }
                            if let Some((p, _)) = self.cursors.get(gate).filter(|(_, last)| *last == field)
                            {
                                let next = b.binary(
                                    BinaryOperator::Add,
                                    position,
                                    ValueRef::u32(1),
                                    &types::u32(),
                                )?;
                                b.store(*p, next)?;
                            }
                            Ok(())
                        })?;
                    }

                    publish(b, &lane, index)
                },
            )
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
            let element = |b: &mut FuncBuilder, i| {
                let mut values = Cow::Borrowed(scope.scalars);
                let items = self.linear_items(b, &mut values, i)?;
                visit(b, i, items, &values)
            };
            if let Some(StageExecution::Segmented { .. }) = execution {
                let (first, stride) = group_range(b, scope.scalars)?;
                b.strided_range(width, first, stride, element)?;
            } else if let Some(StageExecution::GridStride { lanes, .. }) = execution {
                let known = crate::builtins::catalog().known();
                let (first, groups) = if scope.scalars.grid.is_some() {
                    let (group, count) = group_range(b, scope.scalars)?;
                    let base = b.binary(
                        BinaryOperator::Multiply,
                        group,
                        ValueRef::u32(lanes),
                        &types::u32(),
                    )?;
                    let lane = gpu_index(b, known.local_id)?;
                    (b.binary(BinaryOperator::Add, base, lane, &types::u32())?, count)
                } else {
                    (
                        gpu_index(b, known.thread_id)?,
                        gpu_index(b, known.num_workgroups)?,
                    )
                };
                let stride = b.binary(
                    BinaryOperator::Multiply,
                    groups,
                    ValueRef::u32(lanes),
                    &types::u32(),
                )?;
                b.strided_range(width, first, stride, element)?;
            } else {
                b.serial_range(width, element)?;
            }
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
        return visit(b, ValueRef::u32(0), items, &values);
    }
    b.serial_range(bounds[axis], |b, i| {
        coords.push(i);
        let result = ranked(b, scalars, arrays, axes, bounds, coords, visit);
        coords.pop();
        result
    })
}

impl TraversalLowering<'_, '_> {
    pub(super) fn allocated_shape(
        &self,
        scalars: &ScalarScope,
        b: &mut FuncBuilder,
        operand: TermId,
        value: Option<ValueRef>,
        bindings: &BindingAllocator<'_>,
    ) -> Result<Shape, OptimizeError> {
        let Self { src, params, inputs } = *self;
        let &source =
            src.physical.allocations.get(&operand).ok_or_else(|| invalid("planned allocation source"))?;
        if let ("ShapeOf", [array]) = src.app(source)? {
            return self.allocated_shape(scalars, b, *array, None, bindings);
        }
        if let ("LiveWithBounds", [bounds]) = src.app(source)? {
            let value = match value {
                Some(v) => v,
                None => scalars.value(src, operand, b)?,
            };
            let mut shape = Shape::operand(src, scalars, b, operand, value)?
                .ok_or_else(|| invalid("live allocation shape"))?;
            self.bind_bounds(&mut shape, *bounds)?;
            return Ok(shape);
        }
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
        bindings: &BindingAllocator<'_>,
        pass: Option<TilePass>,
        direct: &[Option<ArrayView>],
        writer: Option<(TermId, i64, usize)>,
    ) -> Result<Vec<ArrayView>, OptimizeError> {
        let src = self.src;
        let mut results = Vec::new();
        for (i, target) in targets.iter().enumerate() {
            if let Some(Some(view)) = direct.get(i) {
                results.push(view.clone());
                continue;
            }
            let value = if targets.len() == 1 { value } else { b.field(value, i)? };
            let is_array = types::strip_existentials(&target.ty).is_array();
            let shape = if !is_array {
                Shape::fixed(1)
            } else {
                let operand = src.physical.field(result, i, targets.len())?;
                if matches!(target.destination, Destination::Input(_)) {
                    let view = ArrayView::operand(src, scalars, b, operand, value)?
                        .ok_or_else(|| invalid("returned input binding"))?;
                    results.push(view);
                    continue;
                }
                self.allocated_shape(scalars, b, operand, Some(value), bindings)?
            };
            let binding = match writer {
                Some((op, site, first)) => target.writer(src, op, site, first + i)?,
                None if is_array => target.output_binding(src)?,
                None => src.scalar_binding()?,
            };
            let dest = target.resolve(src, binding, b, shape, bindings, InitialContents::Zeroed)?;
            let write = |b: &mut FuncBuilder| {
                if is_array {
                    dest.copy_value(b, value, scalars)
                } else {
                    let place = b.element_place(dest.data, ValueRef::u32(0))?;
                    Ok(b.store(place, value)?)
                }
            };
            match pass {
                None if !is_array && direct.iter().any(Option::is_some) => {
                    let id = gpu_index(b, crate::builtins::catalog().known().thread_id)?;
                    let first =
                        b.binary(BinaryOperator::Equal, id, ValueRef::u32(0), &types::bool_type())?;
                    b.guard_if(first, write)?;
                }
                None => write(b)?,
                Some(TilePass::Whole | TilePass::Fold | TilePass::Prefix) => {
                    let lane = gpu_index(b, crate::builtins::catalog().known().local_id)?;
                    let leader =
                        b.binary(BinaryOperator::Equal, lane, ValueRef::u32(0), &types::bool_type())?;
                    b.guard_if(leader, write)?;
                }
                _ => (),
            }
            results.push(dest);
        }
        Ok(results)
    }
}
