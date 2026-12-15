//! Emit the physical parameters, copies and writer destinations selected in Egglog.
use super::*;
use crate::egglog::region::Event;

#[derive(Clone)]
struct Allocation {
    data: ValueRef,
    stride: Dimension,
    bounds: Vec<ScalarExpr>,
}

#[derive(Clone)]
struct Frame<'a, 'db> {
    src: &'a Decode<'db>,
    allocations: LookupMap<(TermId, Option<TermId>), Allocation>,
}

impl Frame<'_, '_> {
    fn operand(
        &self,
        scope: &ScalarScope,
        b: &mut FuncBuilder,
        term: TermId,
    ) -> Result<ValueRef, OptimizeError> {
        if let Some(&value) = scope.substitutions.get(&term) {
            return Ok(value);
        }
        match self.src.app(term)? {
            ("ChooseWord", [condition, left, right]) => {
                let c = scope.value(self.src, *condition, b)?;
                let l = self.operand(scope, b, *left)?;
                let r = self.operand(scope, b, *right)?;
                Ok(b.push_inst(crate::ssa::types::InstKind::select(r, l, c), types::u32())?.into())
            }
            ("ScalarCast", [ty, arg]) => {
                let value = scope.value(self.src, *arg, b)?;
                Ok(b.integer_cast(value, &self.src.ty(*ty)?)?)
            }
            ("SlotNumber", [i]) => Ok(ValueRef::u32(self.src.u32(*i)?)),
            ("AxisLength", [a, d]) => {
                let value = scope.value(self.src, *a, b)?;
                scope
                    .arrays
                    .get(&value)
                    .and_then(|v| v.shape.axes().get(self.src.usize(*d).ok()?))
                    .map(|d| d.device)
                    .ok_or_else(|| invalid("physical operand extent"))
            }
            _ => scope.value(self.src, term, b),
        }
    }

    fn view(
        &self,
        scope: &ScalarScope,
        b: &mut FuncBuilder,
        term: TermId,
    ) -> Result<ArrayView, OptimizeError> {
        if let ("ResultDescriptor", [result]) = self.src.app(term)? {
            let value = scope.value(self.src, *result, b)?;
            return scope.arrays.get(&value).cloned().ok_or_else(|| invalid("produced loop view"));
        }
        let ("ViewAt", [key, slot, axes]) = self.src.app(term)? else {
            return Err(invalid("planned view"));
        };
        let (allocation, slot) = match self.allocations.get(&(*key, Some(*slot))) {
            Some(body_block) => (body_block, ValueRef::u32(0)),
            None => (
                self.allocations.get(&(*key, None)).ok_or_else(|| invalid("view allocation"))?,
                self.operand(scope, b, *slot)?,
            ),
        };
        let offset = b.binary(
            crate::op::BinaryOperator::Multiply,
            slot,
            allocation.stride.device,
            &types::u32(),
        )?;
        let axes = self.src.vector(*axes)?;
        if axes.len() != allocation.bounds.len() {
            return Err(invalid("planned view rank"));
        }
        let shape = Shape::from_axes(
            axes.iter()
                .zip(&allocation.bounds)
                .map(|(&axis, bound)| Ok(Dimension::exact(bound.clone(), self.operand(scope, b, axis)?)))
                .collect::<Result<_, OptimizeError>>()?,
        )?
        .with_cell_bound(allocation.stride.capacity.clone().ok_or_else(|| invalid("slot capacity"))?);
        let cells = shape.cells(b)?;
        Ok(shape.view(b.subview(allocation.data, offset, cells)?))
    }

    fn copies(
        &self,
        scope: &ScalarScope,
        b: &mut FuncBuilder,
        copies: TermId,
    ) -> Result<(), OptimizeError> {
        for &copy in self.src.set(copies)? {
            let ("CopyInto", [source, target]) = self.src.app(copy)? else {
                return Err(invalid("planned copy"));
            };
            let source = scope.value(self.src, *source, b)?;
            self.view(scope, b, *target)?.copy_from(b, source, scope.arrays.get(&source))?;
        }
        Ok(())
    }
}

pub(super) fn emit(
    lowering: &TraversalLowering<'_, '_>,
    plan: TermId,
    event: Event,
    scope: &mut ScalarScope,
    b: &mut FuncBuilder,
    bindings: &BindingAllocator<'_>,
    lane: Option<(&Dimension, ValueRef)>,
) -> Result<ValueRef, OptimizeError> {
    let src = lowering.src;

    let ("MemoryLoop", [tree, allocs, entry, merges, views, writers, copies, commits]) = src.app(plan)?
    else {
        return match src.app(plan)? {
            ("ReturnSeed", []) => Ok(scope.operands(src, event.args, b)?[0]),
            ("UpdateCarry", [binder]) => {
                super::array_loop::lower(lowering, *binder, event, scope, b, bindings)
            }
            _ => Err(invalid("physical loop")),
        };
    };
    let mut args = scope.operands(src, event.args, b)?;
    let array_carry = src.app(*tree)?.0 == "Param";
    for &copy in src.set(*entry)? {
        let ("CopyInto", [seed, _]) = src.app(copy)? else {
            return Err(invalid("entry copy"));
        };
        let value = if array_carry { args[0] } else { scope.value(src, *seed, b)? };
        if !scope.arrays.contains_key(&value) {
            let shape = if array_carry {
                Shape::operand(src, scope, b, *seed, value)?.ok_or_else(|| invalid("row seed shape"))?
            } else {
                lowering.allocated_shape(scope, b, *seed, Some(value), bindings)?
            };
            scope.arrays.insert(value, shape.view(value));
        }
        scope.substitutions.insert(*seed, value);
    }
    let mut frame = Frame {
        src,
        allocations: LookupMap::default(),
    };
    let allocate = |scope: &ScalarScope,
                    b: &mut FuncBuilder,
                    (ty, count, stride, axes)|
     -> Result<Allocation, OptimizeError> {
        let count = src.u32(count)?;
        let leaf = src.ty(ty)?;
        let cap = match src.app(stride)? {
            ("CapacityProduct", [bounds]) => {
                let bounds = src.vector(*bounds)?;
                let (first, rest) = bounds.split_first().ok_or_else(|| invalid("row capacity rank"))?;
                let count = |axis| extent::count(src, lowering.params, lowering.inputs, axis);
                product(
                    count(*first)?,
                    rest.iter().map(|&axis| count(axis)).collect::<Result<Vec<_>, _>>()?.into_iter(),
                )
            }
            _ => scope.loop_capacity(src, b, None, stride)?,
        };
        let host_bounds = matches!(src.app(stride)?, ("CapacityProduct", [bounds]) if *bounds == axes);
        let stride = bindings.dimension(b, cap)?;
        let size = Shape::new(Dimension::fixed(count), vec![stride.clone()]);
        let size = match lane {
            Some((rows, _)) => Shape::new(rows.clone(), size.axes().to_vec()),
            None => size,
        };
        let binding = bindings.intermediate(&size, &leaf, crate::host::InitialContents::Uninitialized)?;
        let length = size.cells(b)?;
        let data = b.storage_view(binding, &leaf, length)?;
        let data = match lane {
            Some((_, index)) => size.view(data).row(b, index)?.ok_or_else(|| invalid("lane storage"))?.data,
            None => data,
        };
        let bounds = src
            .vector(axes)?
            .iter()
            .map(|&axis| {
                if host_bounds {
                    extent::count(src, lowering.params, lowering.inputs, axis)
                } else {
                    scope.loop_capacity(src, b, None, axis)
                }
            })
            .collect::<Result<_, _>>()?;
        Ok(Allocation { data, stride, bounds })
    };
    let mut body_allocs = Vec::new();
    for &alloc in src.set(*allocs)? {
        let ("BlockArray", [key, ty, count, stride, axes]) = src.app(alloc)? else {
            return Err(invalid("loop allocation"));
        };
        let spec = (*ty, *count, *stride, *axes);
        if let ("BodyBlock", [arena, name]) = src.app(*key)? {
            body_allocs.push(((*arena, Some(*name)), spec));
        } else {
            frame.allocations.insert((*key, None), allocate(scope, b, spec)?);
        }
    }
    frame.copies(scope, b, *entry)?;
    let params = src
        .set(*merges)?
        .iter()
        .map(|&merge| match src.app(merge)? {
            ("Merge", [key, entry, back]) => Ok((*key, *entry, *back)),
            _ => Err(invalid("physical merge parameter")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let initial =
        params.iter().map(|&(_, value, _)| frame.operand(scope, b, value)).collect::<Result<_, _>>()?;
    args[0] = b.pack(initial)?;
    let bind = |scope: &mut ScalarScope, b: &mut FuncBuilder, state| {
        for (i, &(key, _, _)) in params.iter().enumerate() {
            let value = if params.len() == 1 { state } else { b.field(state, i)? };
            scope.substitutions.insert(key, value);
        }
        for &binding in src.set(*views)? {
            let ("BindView", [name, term]) = src.app(binding)? else {
                return Err(invalid("loop view binding"));
            };
            let view = frame.view(scope, b, *term)?;
            scope.substitutions.insert(*name, view.data);
            scope.arrays.insert(view.data, view);
        }
        scope.value(src, *tree, b)
    };
    let mut destinations = LookupMap::default();
    for &term in src.set(*writers)? {
        let (_, args) = src.app(term)?;
        let id = args.first().ok_or_else(|| invalid("writer id"))?;
        destinations.insert(src.number(*id)?, term);
    }
    scope.lower_loop(src, b, event, &args, None, Some(&bind), |scope, body, b, _| {
        let mut body_frame = frame.clone();
        for &(key, spec) in &body_allocs {
            body_frame.allocations.insert(key, allocate(scope, b, spec)?);
        }
        let frame = &body_frame;
        scope.region_events(src, body, b, |scope, e, b| {
            let site = event_number(src.dag, e.id)?;
            let view;
            let dest = match destinations.get(&site).map(|&term| src.app(term)).transpose()? {
                Some(("WriteInto", [_, term])) => {
                    view = frame.view(scope, b, *term)?;
                    Some(Destination::Row(&view))
                }
                Some(("WriteBlock", [_, arena, slot])) => {
                    let block = frame
                        .allocations
                        .get(&(*arena, Some(*slot)))
                        .ok_or_else(|| invalid("writer block"))?;
                    Some(Destination::Block(block.data))
                }
                None => None,
                _ => return Err(invalid("writer destination")),
            };
            // A row is materialized into caller-owned storage, including when this event is a temporary.
            let allocation = (dest.is_some() || array_carry).then_some(site);
            lowering.region_event(body, scope, e, b, dest, allocation, bindings, lane)
        })?;
        // Snapshot operands and view descriptors while the old parameters are still readable.
        let next = params.iter().map(|&(_, _, v)| frame.operand(scope, b, v)).collect::<Result<_, _>>()?;
        let mut transfers = Vec::new();
        for &copy in src.set(*copies)?.iter().chain(src.set(*commits)?) {
            let ("CopyView", [source, target]) = src.app(copy)? else {
                return Err(invalid("loop result copy"));
            };
            transfers.push((frame.view(scope, b, *source)?, frame.view(scope, b, *target)?));
        }
        for (source, target) in transfers {
            target.copy_from(b, source.data, Some(&source))?;
        }
        Ok(b.pack(next)?)
    })
}
