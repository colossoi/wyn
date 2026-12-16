//! Collection shape queries over tensor and structure-of-arrays types.
use super::{self as types, Type, TypeExt, TypeName};

/// Tensor dimensions may be grouped in one type node or nested across several.
pub(crate) fn rectangular_axes(ty: &Type) -> (Vec<&Type>, &Type) {
    let mut axes = Vec::new();
    let mut ty = types::strip_existentials(ty);
    while let Some(tensor) = ty.as_tensor().filter(|_| ty.is_array()) {
        axes.extend(tensor.dims);
        ty = tensor.elem;
    }
    (axes, ty)
}

pub(crate) fn collection_size(ty: &Type) -> Option<&Type> {
    if let Some(fields) = types::as_soa_tuple(ty) {
        let size = collection_size(&fields[0])?;
        return fields.iter().skip(1).all(|field| collection_size(field) == Some(size)).then_some(size);
    }
    ty.array_size()
}

pub(crate) fn fixed_collection_size(ty: &Type) -> Option<usize> {
    if let Some(Type::Constructed(TypeName::Size(size), _)) = collection_size(ty) {
        return Some(*size);
    }
    None
}

pub(crate) fn collection_element(ty: &Type) -> Option<Type> {
    if let Some(tensor) = ty.as_tensor() {
        let mut element = tensor.elem.clone();
        if ty.is_array() {
            for dimension in tensor.dims[1..].iter().rev() {
                let Type::Constructed(TypeName::Size(size), _) = dimension else {
                    return None;
                };
                element = types::sized_array(*size, element);
            }
        }
        return Some(element);
    }
    let fields = types::as_soa_tuple(ty)?;
    fields.iter().map(collection_element).collect::<Option<Vec<_>>>().map(types::tuple)
}
