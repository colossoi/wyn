//! Collection shape queries shared by TLC import and SSA lowering.
use crate::types::{self, Type, TypeExt, TypeName};

/// Tensor dimensions can be grouped in one type node or nested across several.
pub(super) use crate::interface::array_layout::rectangular_axes;

pub(super) fn fixed_collection_size(ty: &Type) -> Option<usize> {
    if let Some(fields) = types::as_soa_tuple(ty) {
        let size = fixed_collection_size(&fields[0])?;
        return fields
            .iter()
            .skip(1)
            .all(|field| fixed_collection_size(field) == Some(size))
            .then_some(size);
    }
    if let Some(Type::Constructed(TypeName::Size(size), _)) = ty.array_size() {
        return Some(*size);
    }
    None
}

pub(super) fn collection_element(ty: &Type) -> Option<Type> {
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
