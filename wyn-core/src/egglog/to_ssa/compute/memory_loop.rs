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
    fn view(
        &self,
        scope: &ScalarScope,
        b: &mut FuncBuilder,
        term: TermId,
    ) -> Result<ArrayView, OptimizeError> {
        let binding = self.src.array_binding(term)?;
        let (key, slot) = match self.src.app(binding.block)? {
            ("BlockOf", [result]) => {
                let value = scope.value(self.src, *result, b)?;
                let base = scope.arrays.get(&value).ok_or_else(|| invalid("bound array"))?;
                return base.apply_binding(self.src, scope, b, binding);
            }
            ("PoolSlot", [pool, slot]) => (*pool, *slot),
            _ => return Err(invalid("pool array binding")),
        };
        let (allocation, slot) = match self.allocations.get(&(key, Some(slot))) {
            Some(block) => (block, ValueRef::u32(0)),
            None => (
                self.allocations.get(&(key, None)).ok_or_else(|| invalid("view allocation"))?,
                scope.value(self.src, slot, b)?,
            ),
        };
        let (shape, relative, strides) =
            binding.layout.view(self.src, scope, b, Some(&allocation.bounds))?;
        let mut offset = b.binary(
            crate::op::BinaryOperator::Multiply,
            slot,
            allocation.stride.device,
            &types::u32(),
        )?;
        if relative != ValueRef::u32(0) {
            offset = b.binary(crate::op::BinaryOperator::Add, offset, relative, &types::u32())?;
        }
        let shape = shape
            .with_cell_bound(allocation.stride.capacity.clone().ok_or_else(|| invalid("slot capacity"))?);
        let cells = shape.cells(b)?;
        Ok(shape.bind(
            b.subview(allocation.data, offset, cells)?,
            strides,
            binding.layout.contiguous,
        ))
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
            self.view(scope, b, *target)?.copy_value(b, source, scope)?;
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
            scope.arrays.insert(value, ArrayView::from_value(src, b, *seed, value, shape)?);
        }
        scope.bind(*seed, value);
    }
    let mut frame = Frame {
        src,
        allocations: LookupMap::default(),
    };
    let allocate = |scope: &ScalarScope,
                    b: &mut FuncBuilder,
                    (key, ty, count, stride, axes)|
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
            Some((_, index)) => {
                let &id = src.physical.lane_bindings.get(&key).ok_or_else(|| invalid("lane binding"))?;
                let view = src.array_binding(id)?.layout.allocate(src, b, data, size)?;
                view.row(b, index)?.ok_or_else(|| invalid("lane storage"))?.data
            }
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
        let (key, "Device", capacity) = src.decode_allocation(alloc)? else {
            return Err(invalid("loop allocation space"));
        };
        let ("SlotCapacity", [ty, count, stride, axes]) = src.app(capacity)? else {
            return Err(invalid("loop slot capacity"));
        };
        let spec = (key, *ty, *count, *stride, *axes);
        if let ("PoolSlot", [arena, name]) = src.app(key)? {
            body_allocs.push(((*arena, Some(*name)), spec));
        } else {
            frame.allocations.insert((key, None), allocate(scope, b, spec)?);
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
        params.iter().map(|&(_, value, _)| scope.value(src, value, b)).collect::<Result<_, _>>()?;
    args[0] = b.pack(initial)?;
    let bind = |scope: &mut ScalarScope, b: &mut FuncBuilder, state| {
        for (i, &(key, _, _)) in params.iter().enumerate() {
            let value = if params.len() == 1 { state } else { b.field(state, i)? };
            scope.bind(key, value);
        }
        for &binding in src.set(*views)? {
            let ("BindView", [name, term]) = src.app(binding)? else {
                return Err(invalid("loop view binding"));
            };
            let view = frame.view(scope, b, *term)?;
            scope.bind(*name, view.data);
            scope.bind(*term, view.data);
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
    scope.lower_loop(src, b, event, &args, Some(&bind), |scope, body, b| {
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
                    view = match scope.lookup(*term).and_then(|data| scope.arrays.get(&data)) {
                        Some(bound) => bound.clone(),
                        None => frame.view(scope, b, *term)?,
                    };
                    Some(Destination::Row(&view))
                }
                Some(("WriteBlock", [_, term])) => {
                    let binding = src.array_binding(*term)?;
                    let ("PoolSlot", [arena, slot]) = src.app(binding.block)? else {
                        return Err(invalid("writer block name"));
                    };
                    let block = frame
                        .allocations
                        .get(&(*arena, Some(*slot)))
                        .ok_or_else(|| invalid("writer block"))?;
                    Some(Destination::Block(block.data, *term))
                }
                None => None,
                _ => return Err(invalid("writer destination")),
            };
            // A row is materialized into caller-owned storage, including when this event is a temporary.
            let allocation = (dest.is_some() || array_carry).then_some(site);
            lowering.region_event(body, scope, e, b, dest, allocation, bindings, lane)
        })?;
        // Snapshot operands and view descriptors while the old parameters are still readable.
        let next = params.iter().map(|&(_, _, v)| scope.value(src, v, b)).collect::<Result<_, _>>()?;
        let mut transfers = Vec::new();
        for &copy in src.set(*copies)?.iter().chain(src.set(*commits)?) {
            let ("CopyView", [source, target]) = src.app(copy)? else {
                return Err(invalid("loop result copy"));
            };
            transfers.push((frame.view(scope, b, *source)?, frame.view(scope, b, *target)?));
        }
        for (source, target) in transfers {
            target.copy_from(b, &source)?;
        }
        Ok(b.pack(next)?)
    })
}
