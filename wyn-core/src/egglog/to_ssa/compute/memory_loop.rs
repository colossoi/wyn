//! Emit the physical parameters, copies and writer destinations selected in Egglog.
use super::*;
use crate::egglog::region::Event;

struct Allocation {
    data: ValueRef,
    stride: Dimension,
    bounds: Vec<ScalarExpr>,
}

struct Frame<'a, 'db> {
    src: &'a Decode<'db>,
    allocations: LookupMap<TermId, Allocation>,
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
            ("CountCast", [ty, arg]) => {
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
        let ("ViewAt", [key, slot, axes]) = self.src.app(term)? else {
            return Err(invalid("planned view"));
        };
        let allocation = &self.allocations[key];
        let slot = self.operand(scope, b, *slot)?;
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
    let mut args = scope.operands(src, event.args, b)?;
    let ("MemoryLoop", [tree, allocs, entry, merges, views, writers, copies, commits]) = src.app(plan)?
    else {
        return match src.app(plan)? {
            ("ReturnSeed", []) => Ok(args[0]),
            _ => Err(invalid("physical loop")),
        };
    };
    if lane.is_some() {
        let seed = src.vector(event.args)?[0];
        let shape =
            Shape::operand(src, scope, b, seed, args[0])?.ok_or_else(|| invalid("row seed shape"))?;
        scope.substitutions.insert(seed, args[0]);
        scope.arrays.insert(args[0], shape.view(args[0]));
    }
    let mut frame = Frame {
        src,
        allocations: LookupMap::default(),
    };
    for &alloc in src.set(*allocs)? {
        let ("BlockArray", [key, ty, count, stride, axes]) = src.app(alloc)? else {
            return Err(invalid("loop allocation"));
        };
        let count = src.u32(*count)?;
        let leaf = src.ty(*ty)?;
        let cap = scope.loop_capacity(src, b, None, *stride)?;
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
            .vector(*axes)?
            .iter()
            .map(|&axis| scope.loop_capacity(src, b, None, axis))
            .collect::<Result<_, _>>()?;
        frame.allocations.insert(*key, Allocation { data, stride, bounds });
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
            scope.substitutions.insert(key, b.field(state, i)?);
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
    scope.lower_loop(src, b, event, &args, None, Some(&bind), |scope, body, b, _| {
        let mut destinations = LookupMap::default();
        for &writer in src.set(*writers)? {
            let ("WriteInto", [site, term]) = src.app(writer)? else {
                return Err(invalid("writer destination"));
            };
            destinations.insert(src.number(*site)?, frame.view(scope, b, *term)?);
        }
        scope.region_events(src, body, b, |scope, e, b| {
            let site = event_number(src.dag, e.id)?;
            let dest = destinations.get(&site).map(Destination::Row);
            // A row is materialized into caller-owned storage, including when this event is a temporary.
            let allocation = (dest.is_some() || lane.is_some()).then_some(site);
            lowering.region_event(body, scope, e, b, dest, allocation, bindings)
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
