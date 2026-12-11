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
) -> Result<ValueRef, OptimizeError> {
    let src = lowering.src;
    let mut args = scope.operands(src, event.args, b)?;
    let ("MemoryLoop", [tree, allocs, entry, merges, views, writers, copies]) = src.app(plan)? else {
        return match src.app(plan)? {
            ("ReturnSeed", []) => Ok(args[0]),
            _ => Err(invalid("physical loop")),
        };
    };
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
        let binding = bindings.intermediate(&size, &leaf, crate::host::InitialContents::Uninitialized)?;
        let length = size.cells(b)?;
        let bounds = src
            .vector(*axes)?
            .iter()
            .map(|&axis| scope.loop_capacity(src, b, None, axis))
            .collect::<Result<_, _>>()?;
        frame.allocations.insert(
            *key,
            Allocation {
                data: b.storage_view(binding, &leaf, length)?,
                stride,
                bounds,
            },
        );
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
        scope.region_with(src, body, b, |scope, e, b| {
            match destinations.get(&event_number(src.dag, e.id)?) {
                Some(view) => lowering.write_event(scope, b, e, Destination::Row(view), bindings),
                None => lowering.region_event(body, scope, e, b, None, None, bindings),
            }
        })?;
        for &copy in src.set(*copies)? {
            let ("CopyView", [source, target]) = src.app(copy)? else {
                return Err(invalid("loop result copy"));
            };
            let value = frame.view(scope, b, *source)?;
            frame.view(scope, b, *target)?.copy_from(b, value.data, Some(&value))?;
        }
        let next = params.iter().map(|&(_, _, v)| frame.operand(scope, b, v)).collect::<Result<_, _>>()?;
        Ok(b.pack(next)?)
    })
}
