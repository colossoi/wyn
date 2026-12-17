//! Storage owned by a shader invocation and explicit array copies at loop boundaries.
use super::{invalid, primitive, Result, Shader};
use crate::gpumem::{Body, FParam, GpuMem, LetDecMem, MemInfo, PatElem, Space, SubExp, VName};
use crate::op::primitive::{IntValue, PrimValue};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{PlaceId, ValueRef};
use crate::types::{self, Type, TypeExt};
use crate::LookupMap;

fn fixed(shape: &[SubExp]) -> Option<usize> {
    shape.iter().try_fold(1usize, |size, d| {
        let SubExp::Constant(PrimValue::Int(IntValue::I64(width))) = d else {
            return None;
        };
        size.checked_mul(usize::try_from(*width).ok()?)
    })
}

pub(super) type Swaps = LookupMap<VName, (ValueRef, ValueRef)>;

impl Shader<'_> {
    /// GPUMem's double-buffer pass returns the spare and current blocks in
    /// reverse order. Expansion can add aliases for the same pair. Resolve
    /// those aliases by their seed and their returned block together.
    pub(super) fn swaps(
        &mut self,
        b: &mut FuncBuilder,
        pat: &[PatElem<LetDecMem>],
        params: &[(FParam<GpuMem>, SubExp)],
        body: &Body<GpuMem>,
    ) -> Result<Swaps> {
        let mut swaps = Swaps::default();
        let mut pairs = LookupMap::default();
        for ((p, seed), result) in params.iter().zip(&body.results) {
            if !matches!(p.dec, MemInfo::MemMem(_)) {
                continue;
            }
            let (SubExp::Var(seed), SubExp::Var(next)) = (*seed, result.value) else {
                continue;
            };
            let Some(((q, SubExp::Var(other)), back)) = params
                .iter()
                .zip(&body.results)
                .find(|((q, _), _)| q.name == next && matches!(q.dec, MemInfo::MemMem(_)))
            else {
                continue;
            };
            if seed != *other && back.value == SubExp::Var(p.name) {
                pairs.insert(p.name, (seed, *other));
                pairs.insert(q.name, (*other, seed));
            }
        }
        if pairs.is_empty() {
            return Ok(swaps);
        }
        for ((p, seed), result) in params.iter().zip(&body.results) {
            if !matches!(p.dec, MemInfo::MemMem(_)) {
                continue;
            }
            let (SubExp::Var(seed), SubExp::Var(next)) = (*seed, result.value) else {
                continue;
            };
            if let Some(&(other, back)) = pairs.get(&next) {
                if seed == back {
                    pairs.insert(p.name, (seed, other));
                }
            }
        }
        for ((param, _), out) in params.iter().zip(pat) {
            let MemInfo::MemArray { memory, .. } = &param.dec else {
                continue;
            };
            let Some(&(seed, other)) = pairs.get(&memory.block) else {
                continue;
            };
            if !self.values.contains_key(&other) {
                let mut spare = out.clone();
                if let MemInfo::MemArray { memory, .. } = &mut spare.dec {
                    memory.block = other;
                    self.prepare_local(b, &spare)?;
                }
            }
            swaps.insert(param.name, (self.var(seed)?, self.var(other)?));
            self.arrays.insert(param.name, memory.clone());
        }
        for (n, (a, b)) in pairs {
            swaps.insert(n, (self.var(a)?, self.var(b)?));
        }
        Ok(swaps)
    }

    pub(super) fn prepare_local(&mut self, b: &mut FuncBuilder, p: &PatElem<LetDecMem>) -> Result<()> {
        let MemInfo::MemArray { memory, shape, .. } = &p.dec else {
            return Ok(());
        };
        if self.values.contains_key(&memory.block) {
            return self.bind_array(p);
        }
        let Some(space) = self.allocations.get(&memory.block) else {
            return Ok(());
        };
        let logical = self.cx.ty(p.name, &p.dec)?;
        let leaf = types::rectangular_axes(&logical).1;
        let capacity = match space {
            Space::Scalar(extents, _) => fixed(extents),
            _ => fixed(shape),
        };
        let Some(n) = capacity else { return Ok(()) };
        let view = if matches!(space,Space::Named(key) if key=="shared"||key.starts_with("workgroup_")) {
            b.fixed_scratch(
                leaf,
                memory.block.0,
                u32::try_from(n.max(1)).map_err(|_| invalid("workgroup size overflow"))?,
            )?
        } else {
            let place = b.allocate_local(n.max(1), leaf)?;
            // The value identifies the block. Reads and writes use the same mutable place.
            let view = b.load(place)?;
            self.private.insert(view, place);
            view
        };
        self.values.insert(memory.block, view);
        self.bind_array(p)
    }
    pub(super) fn cell(&self, b: &mut FuncBuilder, view: ValueRef, i: ValueRef) -> Result<PlaceId> {
        if let Some(&place) = self.private.get(&view) {
            let ty = b.func().value_ref_type(view);
            let Some(element) = ty.elem_type() else {
                return Err(invalid("private block element"));
            };
            return Ok(b.place_index(place, i, element)?);
        }
        Ok(b.element_place(view, i)?)
    }
    pub(super) fn read(
        &self,
        b: &mut FuncBuilder,
        view: ValueRef,
        i: ValueRef,
        t: &Type,
    ) -> Result<ValueRef> {
        if self.private.contains_key(&view) {
            let place = self.cell(b, view, i)?;
            let value = b.load(place)?;
            return primitive::cast(b, value, t);
        }
        Ok(b.read_item(view, i, t)?)
    }
    /// Use loop result storage for an array carried by an explicit block parameter.
    /// The initial copy covers zero-trip loops. A body-local temporary is copied
    /// back after the complete iteration, preserving reads of old elements.
    pub(super) fn loop_storage(
        &mut self,
        b: &mut FuncBuilder,
        pat: &[PatElem<LetDecMem>],
        params: &[(FParam<GpuMem>, SubExp)],
    ) -> Result<LookupMap<VName, ValueRef>> {
        let mut fixed_bindings = LookupMap::default();
        for ((param, seed), out) in params.iter().zip(pat) {
            let (
                MemInfo::MemArray {
                    memory: input, shape, ..
                },
                MemInfo::MemArray {
                    memory: dst,
                    shape: out_shape,
                    ..
                },
            ) = (&param.dec, &out.dec)
            else {
                continue;
            };
            // Explicit block permutations must remain separate loop parameters.
            if shape.len() != out_shape.len()
                || params.iter().filter(|(p, _)| matches!(p.dec, MemInfo::MemMem(_))).count() > 1
            {
                continue;
            }
            let Some(&target) = self.values.get(&dst.block) else {
                continue;
            };
            let source = self.value(b, *seed)?;
            if source != target {
                let SubExp::Var(n) = seed else {
                    return Err(invalid("loop array seed"));
                };
                let mut initial = self.arrays.get(n).ok_or_else(|| invalid("loop seed layout"))?.clone();
                initial.block = dst.block;
                self.write_slice(b, &initial, &[], source, *seed)?;
            }
            fixed_bindings.insert(input.block, target);
            fixed_bindings.insert(param.name, target);
            let mut layout = input.clone();
            layout.block = dst.block;
            self.arrays.insert(param.name, layout);
        }
        Ok(fixed_bindings)
    }
}
