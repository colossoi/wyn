//! Lower source entry declarations into the shared shader interface.

use crate::ast::TypeName;
use crate::host::BufferLen;
use crate::interface::publish::{EntryOutput, OutputHost};
use crate::interface::{
    Attribute, BindingExposure, EntryDecl, EntryOutputDestination, EntryOutputKind, IoDecoration,
    ResolvedAttribute,
};
use crate::types::{canonical_storage_buffer_ty, strip_existentials, TypeExt};
use crate::BindingRef;
use polytype::Type;
use wyn_base::IdSource;

#[derive(Debug, thiserror::Error)]
#[error("internal compiler error: {0}")]
pub(crate) struct InterfaceError(pub(crate) String);

/// Descriptor set reserved for compiler-allocated storage. Compute
/// entry-input/output buffers (from SoA tuple splits), multi-stage SOAC
/// intermediates, and graphical-invariant prepass results all live on this
/// set. User-declared `#[uniform(...)]` and `#[storage(...)]` must use a
/// higher set (the parser enforces `set >= 1`). See SPECIFICATION.md
/// "Descriptor Set Layout" for the rationale.
pub const AUTO_STORAGE_SET: u32 = 0;

/// Convert an AST attribute to an IO decoration.
fn convert_to_io_decoration(attr: &ResolvedAttribute) -> Option<IoDecoration> {
    match attr {
        Attribute::BuiltIn(b) => Some(IoDecoration::BuiltIn(*b)),
        Attribute::VertexSlot(n) | Attribute::Varying(n) => Some(IoDecoration::Location(*n)),
        _ => None,
    }
}

/// The render-target resource name of a `#[target(name)]` output attribute.
fn target_of(attr: Option<&ResolvedAttribute>) -> Option<&str> {
    match attr {
        Some(Attribute::Target(name)) => Some(name),
        _ => None,
    }
}

/// Explicit storage binding requested by an output attribute.
fn storage_output_binding(attr: Option<&ResolvedAttribute>) -> Option<BindingRef> {
    match attr {
        Some(Attribute::Storage { set, binding, .. }) => Some(BindingRef::new(*set, *binding)),
        _ => None,
    }
}

pub(crate) fn is_storage_image_ty(ty: &Type<TypeName>) -> bool {
    matches!(ty, Type::Constructed(TypeName::StorageTexture, _))
}

pub(crate) fn entry_output_arity(entry: &EntryDecl, ret_type: &Type<TypeName>) -> usize {
    match strip_existentials(ret_type) {
        Type::Constructed(TypeName::Unit | TypeName::SideEffect | TypeName::StorageTexture, _) => 0,
        _ if entry.buffer_demand => 1,
        _ if entry.source_entry.is_some() => entry.outputs.len(),
        _ if entry.outputs.len() == 1 && entry.outputs[0].ty.is_array() => 1,
        Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) => fields.len(),
        _ => usize::from(!entry.outputs.is_empty()),
    }
}

pub(crate) fn build_entry_outputs(
    entry: &EntryDecl,
    ret_type: &Type<TypeName>,
    capacities: &[BufferLen],
    destinations: &[Option<BindingRef>],
    is_compute: bool,
    binding_ids: &mut IdSource<u32>,
) -> Result<Vec<EntryOutput>, InterfaceError> {
    let logical_ret_type = strip_existentials(ret_type);
    let output_arity = entry_output_arity(entry, ret_type);
    let length_for = |slot: usize, binding: Option<BindingRef>| {
        if binding.is_none() {
            return Ok(None);
        }
        let Some(capacity) = capacities.get(slot) else {
            return Err(InterfaceError(format!("output {slot} has no selected capacity")));
        };
        Ok(Some(capacity.clone()))
    };
    let mut storage_binding_for = |slot: usize,
                                   ty: &Type<TypeName>,
                                   is_compute: bool,
                                   attribute: Option<&ResolvedAttribute>|
     -> Option<BindingRef> {
        if is_compute && !matches!(ty, Type::Constructed(TypeName::Unit, _)) {
            let selected = if entry.source_entry.is_some()
                && matches!(
                    attribute,
                    Some(Attribute::Storage {
                        set: AUTO_STORAGE_SET,
                        ..
                    })
                ) {
                destinations.get(slot).copied().flatten()
            } else {
                None
            };
            selected
                .or_else(|| storage_output_binding(attribute))
                .or_else(|| destinations.get(slot).copied().flatten())
                .or_else(|| Some(BindingRef::new(AUTO_STORAGE_SET, binding_ids.next_id())))
        } else {
            None
        }
    };

    // Use the lowered return representation, not the parse-time declaration.
    // A source entry with no return value
    // has no logical output slot. Returning a synthetic Unit-typed
    // `EntryOutput` here would surface to the SPIR-V backend as an
    // `Output<void>` variable in the entry's interface — malformed and
    // rejected by naga / the Vulkan validation layer.
    if is_storage_image_ty(ret_type) || entry.outputs.iter().any(|output| is_storage_image_ty(&output.ty)) {
        return Ok(vec![]);
    }

    if entry.outputs.is_empty()
        && matches!(
            ret_type,
            Type::Constructed(TypeName::Unit | TypeName::SideEffect, _)
        )
    {
        return Ok(vec![]);
    }

    if (entry.buffer_demand
        || entry.source_entry.is_some()
        || entry.outputs.iter().all(|o| o.attribute.is_none()))
        && output_arity == 1
    {
        if !matches!(ret_type, Type::Constructed(TypeName::Unit, _)) {
            let ty = canonical_storage_buffer_ty(ret_type);
            let attribute = entry.outputs.first().and_then(|output| output.attribute.as_ref());
            let storage_binding = storage_binding_for(0, &ty, is_compute, attribute);
            let length = length_for(0, storage_binding)?;
            Ok(vec![EntryOutput {
                ty,
                kind: entry_output_kind(storage_binding, None, false, 0),
                host: OutputHost {
                    length,
                    target: None,
                    ..Default::default()
                },
            }])
        } else {
            Ok(vec![])
        }
    } else if let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), component_types) =
        logical_ret_type
    {
        component_types
            .iter()
            .enumerate()
            .map(|(slot, ty)| {
                let ty = canonical_storage_buffer_ty(ty);
                let attribute = entry.outputs.get(slot).and_then(|output| output.attribute.as_ref());
                let storage_binding = storage_binding_for(slot, &ty, is_compute, attribute);
                let length = length_for(slot, storage_binding)?;
                Ok(EntryOutput {
                    ty,
                    kind: entry_output_kind(
                        storage_binding,
                        attribute.and_then(convert_to_io_decoration),
                        target_of(attribute).is_some(),
                        slot as u32,
                    ),
                    host: OutputHost {
                        length,
                        target: target_of(attribute).map(str::to_owned),
                        ..Default::default()
                    },
                })
            })
            .collect()
    } else {
        let ty = canonical_storage_buffer_ty(ret_type);
        let first_attr = entry.outputs.first().and_then(|o| o.attribute.as_ref());
        let storage_binding = storage_binding_for(0, &ty, is_compute, first_attr);
        let length = length_for(0, storage_binding)?;
        Ok(vec![EntryOutput {
            ty,
            kind: entry_output_kind(
                storage_binding,
                first_attr.and_then(convert_to_io_decoration),
                target_of(first_attr).is_some(),
                0,
            ),
            host: OutputHost {
                length,
                target: target_of(first_attr).map(str::to_owned),
                ..Default::default()
            },
        }])
    }
}

fn entry_output_kind(
    storage_binding: Option<BindingRef>,
    decoration: Option<IoDecoration>,
    target: bool,
    location: u32,
) -> EntryOutputKind {
    if let Some(binding) = storage_binding {
        return EntryOutputKind::Storage {
            exposure: BindingExposure::Host(binding),
        };
    }
    let destination = match (decoration, target) {
        (Some(IoDecoration::BuiltIn(builtin)), false) => EntryOutputDestination::BuiltIn(builtin),
        (Some(IoDecoration::Location(location)), false) => EntryOutputDestination::Location(location),
        (None, true) => EntryOutputDestination::Location(location),
        (None, false) => EntryOutputDestination::Plain,
        (Some(_), true) => unreachable!("entry output cannot have both a decoration and target"),
    };
    EntryOutputKind::Value { destination }
}
