//! Runtime types derived from logical values before physical planning.
use super::query::Query;
use super::{output_error as error, OptimizeError};
use crate::types::{self, strip_existentials, Type, TypeExt, TypeName};
use egglog_engine::Value;

/// Erase source size-variable spelling; executable shape expressions carry dynamic extents.
pub(super) fn native_type(ty: &Type) -> Type {
    let ty = strip_existentials(ty);
    let Type::Constructed(name, args) = ty else {
        return ty.clone();
    };
    let mut args = args.iter().map(native_type).collect::<Vec<_>>();
    if *name == TypeName::Array {
        let end = args.len() - 1;
        for extent in &mut args[2..end] {
            if !matches!(extent, Type::Constructed(TypeName::Size(_), _)) {
                *extent = Type::Constructed(TypeName::SizePlaceholder, vec![]);
            }
        }
        if ty.array_variant().is_some_and(types::is_array_variant_composite) {
            args[end] = types::no_buffer();
        }
    }
    Type::Constructed(name.clone(), args)
}

/// A fixed neutral and a length-preserving reducer define fixed SSA state,
/// including when transport has erased that length from a buffer-view type.
pub(super) fn reducer_state_type(
    query: Query<'_>,
    reducer: Value,
    slot: usize,
    neutral: Value,
    ty: Type,
) -> Result<Type, OptimizeError> {
    if !ty.is_array()
        || matches!(ty.array_size(), Some(Type::Constructed(TypeName::Size(_), _)))
        || !query.contains("ReducerPreservesOuterLength", (reducer, slot as i64))?
    {
        return Ok(ty);
    }
    let Some((name, neutral_ty)) = query.0.value_binding(neutral)? else {
        return Err(error("collective neutral has no runtime type"));
    };
    let size = if let Some(count) = query.lookup("LogicalOuterCount", name)? {
        query
            .lookup("StaticIndex", count)?
            .map(|size| {
                usize::try_from(query.0.value_to_base::<i64>(size))
                    .map_err(|_| error("negative reducer state extent"))
            })
            .transpose()?
    } else {
        None
    };
    let size = size.or_else(|| match neutral_ty.array_size() {
        Some(Type::Constructed(TypeName::Size(size), _)) => Some(*size),
        _ => None,
    });
    if let Some(size) = size {
        let Some(element) = ty.elem_type() else {
            return Err(error("array reducer element type missing"));
        };
        return Ok(types::sized_array(size, element.clone()));
    }
    Ok(ty)
}

pub(super) fn primitive_type(query: Query<'_>, primitive: Value) -> Result<Type, OptimizeError> {
    for (name, ty) in [
        ("I8", TypeName::Int(8)),
        ("I16", TypeName::Int(16)),
        ("I32", TypeName::Int(32)),
        ("I64", TypeName::Int(64)),
        ("U8", TypeName::UInt(8)),
        ("U16", TypeName::UInt(16)),
        ("U32", TypeName::UInt(32)),
        ("U64", TypeName::UInt(64)),
        ("F16", TypeName::Float(16)),
        ("F32", TypeName::Float(32)),
        ("F64", TypeName::Float(64)),
        ("Bool", TypeName::Bool),
        ("UnitType", TypeName::Unit),
    ] {
        if query.enode(name, primitive)?.is_some() {
            return Ok(Type::Constructed(ty, vec![]));
        }
    }
    Err(error("unknown memory primitive type"))
}

#[derive(Clone, Copy)]
pub(super) struct Axis {
    pub name: Value,
    pub extent: Value,
}

pub(super) fn domain_axes(query: Query<'_>, domain: Value) -> Result<Vec<Axis>, OptimizeError> {
    (0..query.0.domain_rank(domain)?)
        .map(|slot| {
            Ok(Axis {
                name: query.0.domain_axis(domain, slot)?,
                extent: query.0.domain_extent(domain, slot)?,
            })
        })
        .collect()
}

#[cfg(test)]
#[path = "representation_tests.rs"]
mod tests;
