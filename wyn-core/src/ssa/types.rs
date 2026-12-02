//! Wyn-specific instructions and program records built on the generic SSA IR.
//!
//! This module provides a proper SSA representation with:
//! - **SSA values** (ValueId) produced exactly once
//! - **Explicit CFG** with block parameters (MLIR/Cranelift style, not phi nodes)
//! - **Ordered instructions** for memory effects and destination-passing calls
//!
//! ## Block Parameters vs Phi Nodes
//!
//! Instead of phi nodes at block entry, we use block parameters:
//! ```text
//! // Phi-style (not used):
//! merge:
//!     %result = phi [%then_val, then_block], [%else_val, else_block]
//!
//! // Block-parameter style (used here):
//! merge(%result: T):
//!     // %result is defined here, predecessors pass the value
//!
//! then_block:
//!     br merge(%then_val)
//!
//! else_block:
//!     br merge(%else_val)
//! ```
//!
//! This makes the data flow explicit at branch sites rather than requiring
//! inspection of phi nodes to understand where values come from.

use crate::ast::{Span, TypeName};
use crate::builtins::catalog;
use crate::interface::{self, StorageAccess};
use crate::op::{AddressableConstantId, OpTag};
use crate::ssa;
use crate::BindingRef;
use crate::EntryId;
use crate::FunctionId;
use crate::{LookupMap, ResourceAccess};
use polytype::Type;
use slotmap::SlotMap;
use wyn_host::ResourceId;

// Re-export shared and SSA-specific ID types.
pub use crate::flow::{BlockId, ControlHeader, ExecutionModel};
pub use crate::ssa::ir::{ConstantValue, InstId, PlaceId, ValueId, ValueRef};
// Re-export control-flow types from the generic SSA IR.
pub use crate::ssa::ir::BasicBlock;
pub use crate::ssa::ir::Terminator;

/// Backend-neutral constant-expression tree promoted out of a function body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddressableConstantValue {
    pub ty: Type<TypeName>,
    pub kind: AddressableConstantKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AddressableConstantKind {
    Scalar(ConstantValue),
    Signed(String),
    Unsigned(String),
    Float(String),
    Bool(bool),
    Composite(Vec<AddressableConstantValue>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddressableConstant {
    pub id: AddressableConstantId,
    pub value: AddressableConstantValue,
}

// =============================================================================
// Instructions
// =============================================================================

/// Atomic operations over a scalar integer place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomicOp {
    Load,
    Add,
    SignedMin,
    UnsignedMin,
    SignedMax,
    UnsignedMax,
    And,
    Or,
    Xor,
    Exchange,
    CompareExchange,
}

impl AtomicOp {
    pub const fn value_arity(self) -> usize {
        match self {
            Self::Load => 0,
            Self::CompareExchange => 2,
            _ => 1,
        }
    }
}

/// The kind of operation an instruction performs.
///
/// Register computations use `Op { tag, operands }`. Calls are statements
/// with explicit result destinations, alongside loads, stores and place
/// operations. Their memory effects keep them ordered within a block.
#[derive(Debug, Clone)]
pub enum InstKind<R = ResourceId> {
    /// A pure operation. Operand layout per tag is documented on
    /// `OpTag` in `crate::op`.
    Op {
        tag: OpTag<R>,
        operands: Vec<ValueRef>,
    },

    // =========================================================================
    // Memory and destination operations
    // =========================================================================
    /// Invoke a function, writing its result into caller-owned storage.
    Call {
        function: FunctionId,
        arguments: Vec<ValueRef>,
        destination: Option<PlaceId>,
    },

    /// Allocate a local place (function-scope variable).
    Alloca {
        result: PlaceId,
    },

    /// Load a value from a place.
    Load {
        place: PlaceId,
    },

    /// Store a value to a place.
    Store {
        place: PlaceId,
        value: ValueRef,
    },

    /// Identity transfer between views with matching element layouts.
    /// Keep the transfer intact until storage planning; workers then copy
    /// `start..length` with `step`. Collective transfers cover a whole workgroup.
    Copy {
        destination: ValueRef,
        source: ValueRef,
        length: ValueRef,
        start: ValueRef,
        step: ValueRef,
        collective: bool,
    },

    /// Atomic integer operation. `Load` takes no values. `CompareExchange`
    /// takes `[comparison, replacement]` and returns
    /// `(observed_value, exchanged)`; every other operation takes one value
    /// and returns the value observed before the update.
    Atomic {
        place: PlaceId,
        op: AtomicOp,
        values: Vec<ValueRef>,
    },

    /// Borrow local array storage without reading its elements. The view cannot escape its place.
    PlaceView {
        place: PlaceId,
        length: ValueRef,
    },

    /// Index into a storage view. Produces an addressable place
    /// (see `PlaceId` — registered in `FuncBody.places` at emit time).
    ViewIndex {
        view: ValueRef,
        index: ValueRef,
        result: PlaceId,
    },

    /// Index an array or a constant aggregate field to produce an element place.
    PlaceIndex {
        place: PlaceId,
        index: ValueRef,
        result: PlaceId,
    },

    /// An entry-point output slot — a Place that `Store` writes into before
    /// returning. Registered in `FuncBody.places` at emit time.
    OutputSlot {
        /// Index of the output (0 for single output, 0..n for tuple outputs).
        index: usize,
        result: PlaceId,
    },

    /// Workgroup execution + memory barrier (`workgroupBarrier()` /
    /// `OpControlBarrier`). No operands, no result; ordered by the effect
    /// chain so it isn't reordered around the workgroup-shared loads/stores
    /// it synchronizes. Emitted by the workgroup-parallel reduce phase 2.
    ControlBarrier,

    /// Synchronized read of the same workgroup location by every lane.
    WorkgroupUniformLoad {
        place: PlaceId,
    },
}

impl<R: Clone> InstKind<R> {
    /// Eager select over values already available at this instruction.
    pub(crate) fn select(no: ValueRef, yes: ValueRef, condition: ValueRef) -> Self {
        Self::Op {
            tag: OpTag::Intrinsic {
                id: catalog().known().select,
                overload_idx: 0,
            },
            operands: vec![no, yes, condition],
        }
    }

    /// Return all ValueRefs referenced by this instruction (read-only).
    /// Place operands (see `place_uses`) are traversed separately.
    pub fn value_uses(&self) -> Vec<ValueRef> {
        match self {
            InstKind::Op { operands, .. }
            | InstKind::Call {
                arguments: operands, ..
            } => operands.clone(),
            InstKind::Alloca { .. }
            | InstKind::OutputSlot { .. }
            | InstKind::Load { .. }
            | InstKind::WorkgroupUniformLoad { .. }
            | InstKind::ControlBarrier => vec![],
            InstKind::PlaceView { length, .. } => vec![*length],
            InstKind::Store { value, .. } => vec![*value],
            InstKind::Copy {
                destination,
                source,
                length,
                start,
                step,
                ..
            } => {
                vec![*destination, *source, *length, *start, *step]
            }
            InstKind::Atomic { values, .. } => values.clone(),
            InstKind::ViewIndex { view, index, .. } => vec![*view, *index],
            InstKind::PlaceIndex { index, .. } => vec![*index],
        }
    }

    /// Return all places *consumed* by this instruction — i.e. places that
    /// appear as operands (the `place` field of `Load`/`Store`), not
    /// the place this instruction *produces* (that's its result). Use
    /// `place_result()` for the latter.
    pub fn place_uses(&self) -> Vec<PlaceId> {
        match self {
            InstKind::Call { destination, .. } => destination.iter().copied().collect(),
            InstKind::Load { place } | InstKind::WorkgroupUniformLoad { place } => vec![*place],
            InstKind::Store { place, .. } | InstKind::Atomic { place, .. } => vec![*place],
            InstKind::PlaceIndex { place, .. } | InstKind::PlaceView { place, .. } => vec![*place],
            _ => vec![],
        }
    }

    /// The `PlaceId` this instruction *produces*, if any.
    pub fn place_result(&self) -> Option<PlaceId> {
        match self {
            InstKind::Alloca { result, .. }
            | InstKind::OutputSlot { result, .. }
            | InstKind::ViewIndex { result, .. }
            | InstKind::PlaceIndex { result, .. } => Some(*result),
            _ => None,
        }
    }

    /// Return only the SSA ValueIds referenced by this instruction.
    pub fn ssa_uses(&self) -> Vec<ValueId> {
        self.value_uses().into_iter().filter_map(|r| r.as_ssa()).collect()
    }

    /// Apply a substitution function to all ValueRef references in place.
    pub fn substitute_values(&mut self, sub: &mut (impl FnMut(&mut ValueRef) + ?Sized)) {
        match self {
            InstKind::Op { operands, .. }
            | InstKind::Call {
                arguments: operands, ..
            } => {
                for o in operands {
                    sub(o);
                }
            }
            InstKind::PlaceView { length, .. } => sub(length),
            InstKind::Store { value, .. } => sub(value),
            InstKind::Copy {
                destination,
                source,
                length,
                start,
                step,
                ..
            } => {
                for value in [destination, source, length, start, step] {
                    sub(value);
                }
            }
            InstKind::Atomic { values, .. } => values.iter_mut().for_each(sub),
            InstKind::ViewIndex { view, index, .. } => {
                sub(view);
                sub(index);
            }
            InstKind::PlaceIndex { index, .. } => sub(index),
            InstKind::Alloca { .. }
            | InstKind::OutputSlot { .. }
            | InstKind::Load { .. }
            | InstKind::WorkgroupUniformLoad { .. }
            | InstKind::ControlBarrier => {}
        }
    }

    /// Apply a substitution function to every `PlaceId` referenced by this
    /// instruction (both operand places and the `result` place, if any).
    pub fn substitute_places(&mut self, sub: &mut impl FnMut(&mut PlaceId)) {
        match self {
            InstKind::Call { destination, .. } => {
                if let Some(place) = destination {
                    sub(place);
                }
            }
            InstKind::Load { place } | InstKind::WorkgroupUniformLoad { place } => sub(place),
            InstKind::Store { place, .. }
            | InstKind::Atomic { place, .. }
            | InstKind::PlaceView { place, .. } => sub(place),
            InstKind::Alloca { result, .. }
            | InstKind::OutputSlot { result, .. }
            | InstKind::ViewIndex { result, .. } => sub(result),
            InstKind::PlaceIndex { place, result, .. } => {
                sub(place);
                sub(result);
            }
            InstKind::Op { .. } | InstKind::Copy { .. } | InstKind::ControlBarrier => {}
        }
    }

    /// Create a new InstKind with all ValueIds remapped.
    pub fn remap(&self, rv: &impl Fn(ValueId) -> ValueId) -> InstKind<R> {
        let mut result = self.clone();
        result.substitute_values(&mut |vr| {
            *vr = vr.map_ssa(rv);
        });
        result
    }
}

impl<R: Clone> crate::ssa::ir::VisitValues for InstKind<R> {
    fn values(&self) -> Vec<ValueRef> {
        self.value_uses()
    }

    fn visit_values_mut(&mut self, visit: &mut dyn FnMut(&mut ValueRef)) {
        self.substitute_values(visit);
    }
}

impl<R> InstKind<R> {
    pub fn try_map_resource<S, E>(self, map: &mut impl FnMut(R) -> Result<S, E>) -> Result<InstKind<S>, E> {
        Ok(match self {
            InstKind::Op { tag, operands } => InstKind::Op {
                tag: tag.try_map_resource(map)?,
                operands,
            },
            InstKind::Call {
                function,
                arguments,
                destination,
            } => InstKind::Call {
                function,
                arguments,
                destination,
            },
            InstKind::Alloca { result } => InstKind::Alloca { result },
            InstKind::Load { place } => InstKind::Load { place },
            InstKind::PlaceView { place, length } => InstKind::PlaceView { place, length },
            InstKind::WorkgroupUniformLoad { place } => InstKind::WorkgroupUniformLoad { place },
            InstKind::Store { place, value } => InstKind::Store { place, value },
            InstKind::Copy {
                destination,
                source,
                length,
                start,
                step,
                collective,
            } => InstKind::Copy {
                destination,
                source,
                length,
                start,
                step,
                collective,
            },
            InstKind::Atomic { place, op, values } => InstKind::Atomic { place, op, values },
            InstKind::ViewIndex { view, index, result } => InstKind::ViewIndex { view, index, result },
            InstKind::PlaceIndex { place, index, result } => InstKind::PlaceIndex { place, index, result },
            InstKind::OutputSlot { index, result } => InstKind::OutputSlot { index, result },
            InstKind::ControlBarrier => InstKind::ControlBarrier,
        })
    }
}

/// The structural origin of an addressable place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaceOrigin {
    Instruction,
    /// Caller-owned function result storage.
    Destination,
    Parameter {
        index: usize,
    },
}

/// Metadata for a `PlaceId` — addressable locations that `Load` reads
/// from and `Store` writes to. Projections and parameters may alias; distinct
/// IDs alone do not prove disjointness. Places never flow through block params.
#[derive(Debug, Clone)]
pub struct PlaceInfo {
    pub elem_ty: Type<TypeName>,
    pub origin: PlaceOrigin,
}

// =============================================================================
// Function Body
// =============================================================================

/// The generic SSA function specialized to Wyn instructions and types.
pub type WynFunction = ssa::ir::Function<InstKind, Type<TypeName>>;
/// The generic SSA instruction node specialized to Wyn instructions.
pub type WynInstNode = ssa::ir::InstNode<InstKind>;

/// An SSA function body.
#[derive(Debug, Clone)]
pub struct FuncBody {
    /// The underlying generic SSA function.
    pub inner: WynFunction,

    /// Caller-owned result storage; unit functions have no destination.
    pub destination: Option<PlaceId>,

    /// Addressable places (`OutputSlot`, `ViewIndex`, `Alloca` results).
    pub places: SlotMap<PlaceId, PlaceInfo>,
}

impl FuncBody {
    pub fn result_type(&self) -> Type<TypeName> {
        self.destination.map_or_else(crate::types::unit, |place| self.place_elem_ty(place).clone())
    }

    /// Write the result and terminate in phase-local test fixtures.
    #[cfg(test)]
    pub fn return_value(&mut self, block: BlockId, value: ValueRef) {
        if let Some(place) = self.destination {
            assert_eq!(self.place_elem_ty(place), &self.value_ref_type(value));
            self.inner.append_void_inst(block, InstKind::Store { place, value });
        } else {
            assert_eq!(self.value_ref_type(value), crate::types::unit());
        }
        self.inner.blocks[block].term = Terminator::Return(None);
    }

    /// Get the type of a value.
    pub fn get_value_type(&self, value: ValueId) -> &Type<TypeName> {
        self.inner.value_type(value)
    }

    pub(crate) fn value_ref_type(&self, value: ValueRef) -> Type<TypeName> {
        let name = match value {
            ValueRef::Ssa(value) => return self.get_value_type(value).clone(),
            ValueRef::Const(ConstantValue::I32(_)) => TypeName::Int(32),
            ValueRef::Const(ConstantValue::U32(_)) => TypeName::UInt(32),
            ValueRef::Const(ConstantValue::F32(_)) => TypeName::Float(32),
            ValueRef::Const(ConstantValue::Bool(_)) => TypeName::Bool,
        };
        Type::Constructed(name, vec![])
    }

    /// Get a block by ID.
    pub fn get_block(&self, id: BlockId) -> &BasicBlock {
        &self.inner.blocks[id]
    }

    /// Get a mutable reference to a block.
    pub fn get_block_mut(&mut self, id: BlockId) -> &mut BasicBlock {
        &mut self.inner.blocks[id]
    }

    /// Get an instruction by ID.
    pub fn get_inst(&self, id: InstId) -> &WynInstNode {
        &self.inner.insts[id]
    }

    /// Entry block ID.
    pub fn entry_block(&self) -> BlockId {
        self.inner.entry
    }

    /// Number of blocks in this function.
    pub fn num_blocks(&self) -> usize {
        self.inner.blocks.len()
    }

    /// Number of instructions in this function.
    pub fn num_insts(&self) -> usize {
        self.inner.insts.len()
    }

    /// Number of values in this function.
    pub fn num_values(&self) -> usize {
        self.inner.values.len()
    }

    /// Function parameters in signature order.
    pub fn params(&self) -> impl ExactSizeIterator<Item = (ValueId, &Type<TypeName>)> {
        self.inner.params.iter().copied().map(|value| (value, self.inner.value_type(value)))
    }

    /// Function parameter at `index`, if present.
    pub fn param(&self, index: usize) -> Option<(ValueId, &Type<TypeName>)> {
        let value = *self.inner.params.get(index)?;
        Some((value, self.inner.value_type(value)))
    }

    /// Element type of the place (what `Load` returns / `Store` writes).
    pub fn place_elem_ty(&self, place: PlaceId) -> &Type<TypeName> {
        &self.places[place].elem_ty
    }

    /// Place occupying a physical parameter slot, when that parameter is
    /// addressable rather than a by-value SSA operand.
    pub fn parameter_place(&self, index: usize) -> Option<PlaceId> {
        self.places.iter().find_map(|(place, info)| {
            matches!(info.origin, PlaceOrigin::Parameter { index: candidate } if candidate == index)
                .then_some(place)
        })
    }

    /// `PlaceId` defined by the given instruction, if any.
    pub fn place_of_inst(&self, inst: InstId) -> Option<PlaceId> {
        match &self.inner.insts[inst].data {
            InstKind::Alloca { result, .. }
            | InstKind::OutputSlot { result, .. }
            | InstKind::ViewIndex { result, .. } => Some(*result),
            _ => None,
        }
    }
}

// =============================================================================
// Program-Level Types
// =============================================================================

pub mod context {
    use crate::host::ModuleInterface;
    use crate::CodegenTarget;

    /// Pipeline and planning data carried alongside a backend-bound SSA tree.
    #[derive(Clone, Debug)]
    pub struct BackendGlobal {
        pub pipeline: ModuleInterface,
        pub target: CodegenTarget,
    }
}

pub mod stage {
    use super::{context::BackendGlobal, Program};

    /// Standalone SSA tree without compiler-pipeline context.
    #[derive(Clone, Copy, Debug)]
    pub enum BareTag {}
    pub type Bare = Program<BareTag, ()>;

    /// SSA emitted from scheduled egglog blocks.
    #[derive(Clone, Copy, Debug)]
    pub enum ElaboratedTag {}
    pub type Elaborated = Program<ElaboratedTag, BackendGlobal>;

    /// SSA with dynamic array accesses materialized.
    #[derive(Clone, Copy, Debug)]
    pub enum OptimizedTag {}
    pub type Optimized = Program<OptimizedTag, BackendGlobal>;

    /// Optimized SSA whose reachable expressions have concrete block placement.
    #[derive(Clone, Copy, Debug)]
    pub enum PlacedTag {}
    pub type Placed = Program<PlacedTag, BackendGlobal>;

    /// SSA whose top-level function definitions are reachable
    /// from at least one entry point.
    #[derive(Clone, Copy, Debug)]
    pub enum ReachableTag {}
    pub type Reachable = Program<ReachableTag, BackendGlobal>;

    /// SSA validated for SPIR-V lowering.
    #[derive(Clone, Copy, Debug)]
    pub enum SpirvReadyTag {}
    pub type SpirvReady = Program<SpirvReadyTag, BackendGlobal>;

    /// SSA validated for WGSL lowering.
    #[derive(Clone, Copy, Debug)]
    pub enum WgslReadyTag {}
    pub type WgslReady = Program<WgslReadyTag, BackendGlobal>;
}

/// An SSA program — the result of converting TLC to SSA.
#[derive(Debug, Clone)]
pub struct Program<Tag, GlobalContext> {
    /// Function definitions with their SSA bodies.
    pub functions: Vec<Function>,
    /// Entry point definitions.
    pub entry_points: Vec<EntryPoint>,
    /// Constant values promoted to module-level addressable storage by an
    /// optional target preparation pass.
    pub addressable_constants: Vec<AddressableConstant>,
    /// Program-wide pipeline and planning data.
    pub global_context: GlobalContext,
    state: std::marker::PhantomData<fn() -> Tag>,
}

impl<Tag, GlobalContext> Program<Tag, GlobalContext> {
    pub(crate) fn from_parts(
        mut functions: Vec<Function>,
        mut entry_points: Vec<EntryPoint>,
        global_context: GlobalContext,
    ) -> Self {
        for body in
            functions.iter_mut().map(|f| &mut f.body).chain(entry_points.iter_mut().map(|e| &mut e.body))
        {
            for ty in body
                .inner
                .values
                .values_mut()
                .map(|v| &mut v.ty)
                .chain(body.places.values_mut().map(|p| &mut p.elem_ty))
            {
                normalize_type(ty);
            }
        }
        for entry in &mut entry_points {
            for ty in entry
                .inputs
                .iter_mut()
                .map(|i| &mut i.ty)
                .chain(entry.outputs.iter_mut().map(|o| &mut o.ty))
                .chain(entry.storage_bindings.iter_mut().map(|s| &mut s.elem_ty))
            {
                normalize_type(ty);
            }
        }
        Self {
            functions,
            entry_points,
            addressable_constants: Vec::new(),
            global_context,
            state: std::marker::PhantomData,
        }
    }

    /// Change only the top-level proof state while preserving the SSA tree and
    /// its program-wide context.
    pub(crate) fn retag<NewTag>(self) -> Program<NewTag, GlobalContext> {
        Program {
            functions: self.functions,
            entry_points: self.entry_points,
            addressable_constants: self.addressable_constants,
            global_context: self.global_context,
            state: std::marker::PhantomData,
        }
    }
}

/// Shader layout is positional; source names survive only in the published host ABI.
fn normalize_type(ty: &mut Type<TypeName>) {
    if let Type::Constructed(TypeName::Existential(_), args) = ty {
        if args.len() == 1 {
            *ty = args.remove(0);
            return normalize_type(ty);
        }
    }
    if let Type::Constructed(name, args) = ty {
        if matches!(name, TypeName::Record(_)) {
            *name = TypeName::Tuple(args.len());
        }
        // Inline arrays have no backing descriptor; erase unresolved region variables.
        if *name == TypeName::Array && args.get(1).is_some_and(crate::types::is_array_variant_composite) {
            if let Some(region) = args.last_mut() {
                *region = crate::types::no_buffer();
            }
        }
        for arg in args {
            normalize_type(arg);
        }
    }
}

impl Program<stage::BareTag, ()> {
    pub fn bare(functions: Vec<Function>, entry_points: Vec<EntryPoint>) -> Self {
        Self::from_parts(functions, entry_points, ())
    }
}

/// A function definition.
#[derive(Debug, Clone)]
pub struct Function {
    pub id: FunctionId,
    /// Diagnostic and emitted-symbol metadata.
    pub name: String,
    pub body: FuncBody,
    pub span: Span,
    /// For extern functions, the linkage name.
    pub linkage_name: Option<String>,
}

/// An entry point definition.
#[derive(Debug, Clone)]
pub struct EntryPoint<InputHost = (), OutputHost = (), StorageHost = ()> {
    pub id: EntryId,
    /// Host-facing entry symbol and diagnostic metadata.
    pub name: String,
    pub body: FuncBody,
    pub execution_model: ExecutionModel,
    pub inputs: Vec<interface::EntryInput<InputHost>>,
    /// Structural source-parameter to ABI-input-slot association.
    pub parameter_inputs: Vec<Vec<usize>>,
    pub resource_bindings: LookupMap<ResourceId, BindingRef>,
    pub outputs: Vec<interface::EntryOutput<OutputHost>>,
    /// Compiler-introduced storage bindings the entry touches beyond its
    /// declared inputs/outputs (e.g. partials/intermediate buffers emitted
    /// by `parallelize`). Carried end-to-end so SPIR-V generation has a
    /// single source of truth for each entry's buffer interface.
    pub storage_bindings: Vec<interface::StorageBindingDecl<StorageHost>>,
    /// Exact storage-buffer access published for this physical stage. This is
    /// authoritative over the broader `StorageRole::Intermediate`, which says
    /// who owns an allocation but intentionally does not distinguish a stage
    /// that only reads it from a stage that only writes it.
    pub stage_descriptor_storage_accesses: LookupMap<BindingRef, ResourceAccess>,
    /// Storage access required by the physical pipeline layout containing
    /// this entry. Unlike the entry-local interface above, this is unioned
    /// across every stage that shares the pipeline's binding table.
    pub pipeline_storage_accesses: LookupMap<BindingRef, ResourceAccess>,
    pub span: Span,
}

impl<I, O, S> EntryPoint<I, O, S> {
    /// Access each storage-buffer slot has in this entry alone. This folds
    /// existing interface metadata; it does not inspect the SSA body.
    pub(crate) fn stage_storage_accesses(&self) -> LookupMap<BindingRef, ResourceAccess> {
        let mut accesses: LookupMap<BindingRef, ResourceAccess> = LookupMap::new();
        let mut record = |binding, access| {
            accesses
                .entry(binding)
                .and_modify(|current| *current = current.merge(access))
                .or_insert(access);
        };

        for input in &self.inputs {
            let Some(binding) = input.storage_binding() else {
                continue;
            };
            let access = input.storage_access().map_or(ResourceAccess::Read, ResourceAccess::from);
            record(binding, access);
        }
        for output in &self.outputs {
            if let Some(binding) = output.storage_binding() {
                record(binding, ResourceAccess::Write);
            }
        }
        for declaration in &self.storage_bindings {
            let access = ResourceAccess::from(StorageAccess::from(declaration.role));
            record(declaration.binding, access);
        }
        accesses
    }

    /// Access each storage-buffer slot must expose to shader code using this
    /// entry. Descriptor-backed entries use the access union of their physical
    /// pipeline; bindings absent from that descriptor retain their local
    /// access as a conservative fallback for directly constructed SSA.
    pub(crate) fn shader_storage_accesses(&self) -> LookupMap<BindingRef, ResourceAccess> {
        let mut accesses = self.stage_storage_accesses();
        accesses.extend(self.pipeline_storage_accesses.iter().map(|(&binding, &access)| (binding, access)));
        accesses
    }

    /// Access each storage-buffer slot exposes from this SPIR-V entry point.
    /// SPIR-V can bind access-qualified globals to the same descriptor slot in
    /// disjoint entry-point interfaces, so use the descriptor's exact stage
    /// access. Directly constructed SSA without descriptor metadata falls back
    /// to the entry interface above.
    pub(crate) fn spirv_storage_accesses(&self) -> LookupMap<BindingRef, ResourceAccess> {
        let mut accesses = self.stage_storage_accesses();
        for (&binding, &access) in &self.stage_descriptor_storage_accesses {
            accesses.insert(binding, access);
        }
        accesses
    }
}
