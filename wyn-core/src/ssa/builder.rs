//! SSA function builder.
//!
//! Thin wrapper around the generic SSA builder that adds Wyn destination and
//! place metadata and exposes exactly the surface the egglog elaborator needs.

use crate::ast::{Span, TypeName};
use crate::ssa;
use polytype::Type;

pub use super::ir::BuilderError;
use super::types::{
    BlockId, ControlHeader, FuncBody, InstId, InstKind, PlaceId, PlaceInfo, PlaceOrigin, Terminator,
    ValueId, ValueRef,
};
use slotmap::SlotMap;

/// Builder for constructing SSA functions.
pub struct FuncBuilder {
    inner: ssa::ir::FuncBuilder<InstKind, Type<TypeName>>,
    destination: Option<PlaceId>,
    places: SlotMap<PlaceId, PlaceInfo>,
}

impl FuncBuilder {
    /// Create a new function builder with input parameters and a caller-owned result destination.
    pub fn new(params: Vec<Type<TypeName>>, return_ty: Type<TypeName>) -> Self {
        let mut inner = ssa::ir::FuncBuilder::new();

        for ty in params {
            inner.func_mut().add_function_param(ty);
        }

        let mut places = SlotMap::with_key();
        let destination = (return_ty != crate::types::unit()).then(|| {
            places.insert(PlaceInfo {
                elem_ty: return_ty,
                origin: PlaceOrigin::Destination,
            })
        });
        FuncBuilder {
            inner,
            destination,
            places,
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
        self.inner.push_inst(kind, ty)
    }

    /// Push an instruction with a source span attached for error blame.
    pub fn push_inst_with_span(
        &mut self,
        kind: InstKind,
        ty: Type<TypeName>,
        span: Option<Span>,
    ) -> Result<ValueId, BuilderError> {
        self.inner.push_inst_with_span(kind, ty, span)
    }

    /// Push an instruction that produces no value (e.g., Store).
    pub fn push_void_inst(&mut self, kind: InstKind) -> Result<InstId, BuilderError> {
        self.inner.push_void_inst(kind)
    }

    /// Push a void instruction with a source span attached.
    pub fn push_void_inst_with_span(
        &mut self,
        kind: InstKind,
        span: Option<Span>,
    ) -> Result<InstId, BuilderError> {
        self.inner.push_void_inst_with_span(kind, span)
    }

    /// Set the terminator for the current block.
    pub fn terminate(&mut self, term: Terminator) -> Result<(), BuilderError> {
        self.inner.terminate(term)
    }

    pub fn destination(&self) -> Option<PlaceId> {
        self.destination
    }

    #[cfg(test)]
    pub fn return_value(&mut self, value: ValueRef) -> Result<(), BuilderError> {
        if let Some(place) = self.destination {
            self.push_void_inst(InstKind::Store { place, value })?;
        }
        self.terminate(Terminator::Return(None))
    }

    /// Calls write the destination selected by their consumer.
    pub fn call(
        &mut self,
        function: crate::FunctionId,
        arguments: Vec<ValueRef>,
        destination: Option<PlaceId>,
    ) -> Result<(), BuilderError> {
        self.push_void_inst(InstKind::Call {
            function,
            arguments,
            destination,
        })?;
        Ok(())
    }

    /// Finish building and return the function body.
    pub fn finish(self) -> Result<FuncBody, BuilderError> {
        let func = self.inner.finish()?;
        Ok(FuncBody {
            inner: func,
            destination: self.destination,
            places: self.places,
        })
    }

    /// Finish without checking termination (for testing).
    pub fn finish_unchecked(self) -> FuncBody {
        FuncBody {
            inner: self.inner.finish_unchecked(),
            destination: self.destination,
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
