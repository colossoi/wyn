//! Direct emission of the ordered memory IR into typed SSA.
use super::entry::{GeneratedBuffers, Location};
use super::{builder_error, error, Compiler, OptimizeError, Typed};
use crate::ast::Span;
use crate::egglog::bindings::Bindings;
use crate::egglog::query::Query;
use crate::host::{Expr, ScalarExpr};
use crate::op::OpTag;
use crate::ssa::builder::{BuilderError, FuncBuilder};
use crate::ssa::types::{BlockId, FuncBody, InstKind, PlaceId, Terminator, ValueRef};
use crate::types::{self, Type};
use crate::{BindingRef, LookupMap, LookupSet};
use egglog_engine::Value;

mod atomics;
mod bucket;
mod control;
mod destinations;
mod memory;
mod reservation;
mod subgroups;
mod values;
mod workgroup;

use memory::CollectedScatter;

pub(super) enum CollectionShape {
    Local(Typed),
    Device(Vec<(Typed, Expr)>),
}

impl CollectionShape {
    pub fn outer(count: Typed, length: Option<Expr>) -> Self {
        match length {
            Some(length) => Self::Device(vec![(count, length)]),
            None => Self::Local(count),
        }
    }
}

pub(super) enum Collection {
    Pending {
        ty: Type,
        shape: CollectionShape,
        block: BlockId,
    },
    Allocated(Typed),
}

impl Collection {
    fn value(&self) -> Option<&Typed> {
        match self {
            Self::Allocated(value) => Some(value),
            Self::Pending { .. } => None,
        }
    }
}

/// A pure element transform, scoped to a consumer that owns every affected read.
#[derive(Clone)]
pub(super) struct IndexTransform {
    pub function: Value,
    pub arguments: Vec<Typed>,
    pub arrays: Vec<Value>,
    pub output: usize,
}

#[derive(Clone)]
pub(super) enum Binding {
    Register(Typed),
    Place(PlaceId),
}

impl From<Typed> for Binding {
    fn from(value: Typed) -> Self {
        Self::Register(value)
    }
}

impl Binding {
    fn place(&self) -> Option<PlaceId> {
        match self {
            Self::Place(place) => Some(*place),
            Self::Register(_) => None,
        }
    }
}

pub(super) struct Body<'a, 'p, 'source> {
    pub compiler: &'a mut Compiler<'p, 'source>,
    pub builder: FuncBuilder,
    pub function: Value,
    span: Option<Span>,
    pub values: Bindings<Value, Binding>,
    destinations: Bindings<Value, PlaceId>,
    pub locations: LookupMap<ValueRef, Location>,
    local_arrays: LookupMap<ValueRef, PlaceId>,
    // Initializers of fresh, immutable aggregate places; never function/branch destinations.
    aggregate_contents: LookupMap<PlaceId, Vec<Typed>>,
    next_workgroup_array: u32,
    pub subgroup: Option<subgroups::Subgroup>,
    pub index_transforms: LookupMap<Value, IndexTransform>,
    pub storage_accesses: LookupMap<BindingRef, crate::ResourceAccess>,
    pub restored_reads: LookupMap<PlaceId, BindingRef>,
    pub active_dispatch: Option<Value>,
    pub host_values: Bindings<Value, ScalarExpr>,
    pub collections: LookupMap<Value, Collection>,
    pub collection_outputs: LookupMap<Value, Type>,
    collected_scatter: Option<CollectedScatter>,
    pub reused_buffers: LookupSet<BindingRef>,
    pub guard: Option<ScalarExpr>,
    pub generated: Option<GeneratedBuffers>,
}

impl<'a, 'p, 'source> Body<'a, 'p, 'source> {
    pub fn new(
        compiler: &'a mut Compiler<'p, 'source>,
        function: Value,
        parameters: Vec<(Value, Type)>,
        result: Type,
    ) -> Self {
        let builder = FuncBuilder::new(parameters.iter().map(|(_, ty)| ty.clone()).collect(), result);
        let mut values = Bindings::default();
        for (i, (name, ty)) in parameters.into_iter().enumerate() {
            values.insert(
                name,
                Typed {
                    value: builder.get_param(i).into(),
                    ty,
                }
                .into(),
            );
        }
        Self {
            compiler,
            builder,
            function,
            span: None,
            values,
            destinations: Bindings::default(),
            locations: LookupMap::default(),
            local_arrays: LookupMap::default(),
            aggregate_contents: LookupMap::default(),
            next_workgroup_array: 0,
            subgroup: None,
            index_transforms: LookupMap::default(),
            storage_accesses: LookupMap::default(),
            restored_reads: LookupMap::default(),
            active_dispatch: None,
            host_values: Bindings::default(),
            collections: LookupMap::default(),
            collection_outputs: LookupMap::default(),
            collected_scatter: None,
            reused_buffers: LookupSet::default(),
            guard: None,
            generated: None,
        }
    }

    pub fn query(&self) -> Query<'_> {
        Query(&self.compiler.program.graph)
    }

    pub(super) fn collection_output_type(&self, name: Value, logical: Type) -> Type {
        self.collection_outputs.get(&name).cloned().unwrap_or(logical)
    }

    pub fn finish(mut self) -> Result<FuncBody, OptimizeError> {
        self.terminate(Terminator::Return(None)).map_err(builder_error)?;
        let body = self.builder.finish().map_err(builder_error)?;
        Ok(body)
    }

    pub fn reset_shader(&mut self) {
        self.builder = FuncBuilder::new(vec![], types::unit());
        self.values = Bindings::default();
        self.destinations = Bindings::default();
        self.local_arrays.clear();
        self.locations.clear();
        self.aggregate_contents.clear();
        self.collections.clear();
        self.reused_buffers.clear();
        self.storage_accesses.clear();
        self.restored_reads.clear();
        self.next_workgroup_array = 0;
        self.active_dispatch = None;
        self.subgroup = None;
    }

    pub fn finish_shader(&mut self) -> Result<FuncBody, OptimizeError> {
        self.terminate(Terminator::Return(None)).map_err(builder_error)?;
        let builder = std::mem::replace(&mut self.builder, FuncBuilder::new(vec![], types::unit()));
        builder.finish().map_err(builder_error)
    }

    pub fn storage_access(&mut self, ty: &Type, access: crate::ResourceAccess) {
        if let Some(binding) = crate::types::array_view_buffer(ty) {
            self.storage_accesses
                .entry(binding)
                .and_modify(|previous| *previous = previous.merge(access))
                .or_insert(access);
        }
    }

    pub fn current(&self) -> Result<BlockId, OptimizeError> {
        let Some(block) = self.builder.current_block() else {
            return Err(error("no current SSA block"));
        };
        Ok(block)
    }

    fn terminate(&mut self, term: Terminator) -> Result<(), BuilderError> {
        self.builder.terminate(term)
    }

    fn track_argument_accesses(&mut self, arguments: &[Typed], access: crate::ResourceAccess) {
        for argument in arguments {
            if let Some(binding) = crate::types::storage_image_buffer(&argument.ty) {
                self.storage_accesses
                    .entry(binding)
                    .and_modify(|previous| *previous = previous.merge(access))
                    .or_insert(access);
            }
        }
    }

    pub fn op(
        &mut self,
        tag: OpTag<BindingRef>,
        arguments: Vec<Typed>,
        ty: Type,
    ) -> Result<Typed, OptimizeError> {
        let access = if let OpTag::Intrinsic { id, .. } = &tag {
            if crate::builtins::by_id(*id).raw.purity == crate::builtins::Purity::Pure {
                crate::ResourceAccess::Read
            } else {
                crate::ResourceAccess::ReadWrite
            }
        } else {
            crate::ResourceAccess::ReadWrite
        };
        self.track_argument_accesses(&arguments, access);
        let operands = arguments.into_iter().map(|argument| argument.value).collect();
        let value = self
            .builder
            .push_inst_with_span(InstKind::Op { tag, operands }, ty.clone(), self.span)
            .map_err(builder_error)?;
        Ok(Typed {
            value: value.into(),
            ty,
        })
    }
}
