//! SSA function builder.
//!
//! Thin wrapper around the generic SSA builder that adds Wyn return-type and
//! place metadata and exposes exactly the surface the egglog elaborator needs.

use crate::ast::{Span, TypeName};
use crate::builtins::catalog;
use crate::op::OpTag;
use crate::ssa;
use crate::ssa::ir::ValueDef;
use crate::{BindingRef, LookupMap, ResourceAccess};
use polytype::Type;

pub use super::ir::BuilderError;
use super::types::{
    AtomicOp, BlockId, ConstantValue, ControlHeader, FuncBody, InstId, InstKind, PlaceId, PlaceInfo,
    PlaceOrigin, Terminator, ValueId, ValueRef,
};
use slotmap::SlotMap;

#[derive(Default)]
struct BufferAccesses {
    places: LookupMap<PlaceId, BindingRef>,
    bindings: LookupMap<BindingRef, ResourceAccess>,
}

enum BufferUse {
    View(PlaceId, BindingRef),
    PlaceAccess(PlaceId, ResourceAccess),
    BindingAccess(BindingRef, ResourceAccess),
}

/// Builder for constructing SSA functions.
pub struct FuncBuilder {
    inner: ssa::ir::FuncBuilder<InstKind, Type<TypeName>>,
    return_ty: Type<TypeName>,
    places: SlotMap<PlaceId, PlaceInfo>,
    buffer_accesses: Option<BufferAccesses>,
    lengths: LookupMap<ValueId, ValueRef>,
}

impl FuncBuilder {
    /// Create a new function builder with the given parameters and return type.
    pub fn new(params: Vec<Type<TypeName>>, return_ty: Type<TypeName>) -> Self {
        let mut inner = ssa::ir::FuncBuilder::new();

        for ty in params {
            inner.func_mut().add_function_param(ty);
        }

        FuncBuilder {
            inner,
            return_ty,
            places: SlotMap::with_key(),
            buffer_accesses: None,
            lengths: LookupMap::default(),
        }
    }

    /// Get the value for a function parameter by index.
    pub fn get_param(&self, index: usize) -> ValueId {
        self.inner.func().params[index]
    }

    /// Get the number of function parameters.
    pub fn num_params(&self) -> usize {
        self.inner.func().params.len()
    }

    /// Get the entry block ID.
    pub fn entry(&self) -> BlockId {
        self.inner.entry()
    }

    /// Create a new basic block.
    pub fn create_block(&mut self) -> BlockId {
        self.inner.create_block()
    }

    /// Create a new basic block with parameters.
    pub fn create_block_with_params(
        &mut self,
        param_types: Vec<Type<TypeName>>,
    ) -> (BlockId, Vec<ValueId>) {
        self.inner.create_block_with_params(param_types)
    }

    /// Add a parameter to an existing block.
    pub fn add_block_param(&mut self, block: BlockId, ty: Type<TypeName>) -> ValueId {
        self.inner.add_block_param(block, ty)
    }

    /// Switch to building in the specified block.
    pub fn switch_to_block(&mut self, block: BlockId) -> Result<(), BuilderError> {
        self.inner.switch_to_block(block)
    }

    /// Switch to a block without checking if the previous block is terminated.
    pub fn switch_to_block_unchecked(&mut self, block: BlockId) {
        self.inner.switch_to_block_unchecked(block)
    }

    /// Get the current block, if any.
    pub fn current_block(&self) -> Option<BlockId> {
        self.inner.current_block()
    }

    /// Check if the current block is terminated.
    pub fn is_current_terminated(&self) -> bool {
        self.current_block()
            .map(|b| !matches!(self.inner.func().blocks[b].term, Terminator::Unreachable))
            .unwrap_or(false)
    }

    /// Push an instruction that produces a value.
    pub fn push_inst(&mut self, kind: InstKind, ty: Type<TypeName>) -> Result<ValueId, BuilderError> {
        self.push_inst_with_span(kind, ty, None)
    }

    /// Emit a scheduled operation whose evaluation must survive use-based cleanup.
    pub(crate) fn push_evaluation(
        &mut self,
        kind: InstKind,
        ty: Type<TypeName>,
        span: Option<Span>,
    ) -> Result<ValueId, BuilderError> {
        let value = self.push_inst_with_span(kind, ty, span)?;
        let ValueDef::Inst { inst } = self.func().values[value].def else {
            unreachable!("push_inst returned a parameter")
        };
        self.func_mut().insts[inst].required = true;
        Ok(value)
    }

    /// Push an instruction with a source span attached for error blame.
    pub fn push_inst_with_span(
        &mut self,
        kind: InstKind,
        ty: Type<TypeName>,
        span: Option<Span>,
    ) -> Result<ValueId, BuilderError> {
        let access = self.buffer_accesses.as_ref().and_then(|_| match &kind {
            InstKind::Load { place }
            | InstKind::Atomic {
                place,
                op: AtomicOp::Load,
                ..
            } => Some(BufferUse::PlaceAccess(*place, ResourceAccess::Read)),
            InstKind::Atomic { place, .. } => {
                Some(BufferUse::PlaceAccess(*place, ResourceAccess::ReadWrite))
            }
            InstKind::Op {
                tag: OpTag::Intrinsic { id, .. },
                operands,
            } if *id == catalog().known().storage_len => {
                let [
                    ValueRef::Const(ConstantValue::U32(set)),
                    ValueRef::Const(ConstantValue::U32(binding)),
                ] = operands.as_slice()
                else {
                    return None;
                };
                Some(BufferUse::BindingAccess(
                    BindingRef::new(*set, *binding),
                    ResourceAccess::Read,
                ))
            }
            _ => None,
        });
        let length = match &kind {
            InstKind::Op {
                tag: OpTag::StorageView(_) | OpTag::ArrayRange { .. },
                operands,
            } => operands.get(1).copied(),
            _ => None,
        };
        let value = self.inner.push_inst_with_span(kind, ty, span)?;
        if let Some(access) = access {
            self.record_buffer_use(access);
        }
        if let Some(length) = length {
            self.lengths.insert(value, length);
        }
        Ok(value)
    }

    /// Push an instruction that produces no value (e.g., Store).
    pub fn push_void_inst(&mut self, kind: InstKind) -> Result<InstId, BuilderError> {
        self.push_void_inst_with_span(kind, None)
    }

    /// Push a void instruction with a source span attached.
    pub fn push_void_inst_with_span(
        &mut self,
        kind: InstKind,
        span: Option<Span>,
    ) -> Result<InstId, BuilderError> {
        let access = self.buffer_accesses.as_ref().and_then(|_| match &kind {
            InstKind::ViewIndex { view, result, .. } => {
                crate::types::array_view_buffer(&self.func().value_ref_type(*view))
                    .map(|binding| BufferUse::View(*result, binding))
            }
            InstKind::Store { place, .. } => Some(BufferUse::PlaceAccess(*place, ResourceAccess::Write)),
            _ => None,
        });
        let id = self.inner.push_void_inst_with_span(kind, span)?;
        if let Some(access) = access {
            self.record_buffer_use(access);
        }
        Ok(id)
    }

    pub(crate) fn track_buffer_accesses(&mut self) {
        self.buffer_accesses.get_or_insert_with(BufferAccesses::default);
    }

    pub(crate) fn take_buffer_accesses(&mut self) -> LookupMap<BindingRef, ResourceAccess> {
        self.buffer_accesses.take().map_or_else(LookupMap::default, |access| access.bindings)
    }

    fn record_buffer_use(&mut self, event: BufferUse) {
        let Some(accesses) = &mut self.buffer_accesses else {
            return;
        };
        let (binding, access) = match event {
            BufferUse::View(place, binding) => {
                accesses.places.insert(place, binding);
                return;
            }
            BufferUse::PlaceAccess(place, access) => {
                let Some(&binding) = accesses.places.get(&place) else {
                    return;
                };
                (binding, access)
            }
            BufferUse::BindingAccess(binding, access) => (binding, access),
        };
        accesses.bindings.entry(binding).and_modify(|old| *old = old.merge(access)).or_insert(access);
    }

    pub(crate) fn record_length(&mut self, value: ValueRef, length: ValueRef) {
        if let ValueRef::Ssa(value) = value {
            self.lengths.insert(value, length);
        }
    }

    pub(crate) fn recorded_length(&self, value: ValueRef) -> Option<ValueRef> {
        self.lengths.get(&value.as_ssa()?).copied()
    }

    /// Set the terminator for the current block.
    pub fn terminate(&mut self, term: Terminator) -> Result<(), BuilderError> {
        self.inner.terminate(term)
    }

    /// Finish building and return the function body.
    pub fn finish(self) -> Result<FuncBody, BuilderError> {
        let func = self.inner.finish()?;
        Ok(FuncBody {
            inner: func,
            return_ty: self.return_ty,
            places: self.places,
        })
    }

    /// Finish without checking termination (for testing).
    pub fn finish_unchecked(self) -> FuncBody {
        FuncBody {
            inner: self.inner.finish_unchecked(),
            return_ty: self.return_ty,
            places: self.places,
        }
    }

    /// Access the underlying function (read-only).
    pub fn func(&self) -> &ssa::ir::Function<InstKind, Type<TypeName>> {
        self.inner.func()
    }

    /// Access the underlying function (mutable).
    pub fn func_mut(&mut self) -> &mut ssa::ir::Function<InstKind, Type<TypeName>> {
        self.inner.func_mut()
    }

    /// Allocate a fresh `PlaceId` with the given element type. The
    /// caller is responsible for emitting a matching place-producing
    /// instruction (`OutputSlot` / `ViewIndex` / `Alloca`) carrying the
    /// returned `PlaceId` in its `result` field.
    pub fn new_place(&mut self, elem_ty: Type<TypeName>) -> PlaceId {
        self.places.insert(PlaceInfo {
            elem_ty,
            origin: PlaceOrigin::Instruction,
        })
    }

    pub(crate) fn place_elem_ty(&self, place: PlaceId) -> &Type<TypeName> {
        &self.places[place].elem_ty
    }

    /// Bind an addressable physical function parameter to a place. The
    /// generic SSA parameter value remains as its signature identity; uses
    /// inside the body go through the returned `PlaceId`.
    pub fn new_parameter_place(&mut self, index: usize, elem_ty: Type<TypeName>) -> PlaceId {
        assert!(
            index < self.num_params(),
            "place parameter index is out of bounds"
        );
        assert!(
            self.places.values().all(
                |place| !matches!(place.origin, PlaceOrigin::Parameter { index: other } if other == index)
            ),
            "physical parameter {index} already has a place"
        );
        self.places.insert(PlaceInfo {
            elem_ty,
            origin: PlaceOrigin::Parameter { index },
        })
    }

    pub fn set_control_header(&mut self, block: BlockId, control: ControlHeader) {
        self.inner.func_mut().blocks[block].control_header = Some(control);
    }
}

#[cfg(test)]
#[path = "builder_tests.rs"]
mod tests;
