//! Publish source result types using the shader's storage layout rules.
use crate::host::{ResultField, ResultLayout, ResultScalar};
use crate::ssa::layout::{
    std430_matrix_stride, std430_struct_layout, storage_elem_stride, storage_value_type, type_byte_size,
};
use crate::types::{self, strip_existentials, Type, TypeExt, TypeName};

#[cfg(test)]
#[path = "results_tests.rs"]
mod results_tests;

pub(crate) fn result_layout(ty: &Type) -> ResultLayout {
    result_layout_with_storage(ty, &storage_value_type(ty))
}

pub(crate) fn array_element(ty: &Type) -> Option<(Type, Type)> {
    if let Some(fields) = crate::types::as_soa_tuple(ty) {
        let fields = fields.iter().map(array_element).collect::<Option<Vec<_>>>()?;
        let size = fields.first()?.1.clone();
        if !fields.iter().all(|(_, n)| *n == size) {
            return None;
        }
        Some((
            crate::types::tuple(fields.into_iter().map(|(t, _)| t).collect()),
            size,
        ))
    } else {
        Some((ty.elem_type()?.clone(), ty.array_size()?.clone()))
    }
}

/// Restore authored array nesting over the lowered component types and extents.
pub(crate) fn output_type(declared: &Type, lowered: &Type) -> Option<Type> {
    let declared = strip_existentials(declared);
    let lowered = strip_existentials(lowered);
    if let (
        Type::Constructed(name @ (TypeName::Tuple(_) | TypeName::Record(_)), fields),
        Type::Constructed(_, components),
    ) = (declared, lowered)
    {
        if fields.len() != components.len() {
            return None;
        }
        return Some(Type::Constructed(
            name.clone(),
            fields
                .iter()
                .zip(components)
                .map(|(field, component)| output_type(field, component))
                .collect::<Option<Vec<_>>>()?,
        ));
    }
    if !declared.is_array() {
        return Some(lowered.clone());
    }
    let (element, size) = array_element(lowered)?;
    Some(types::make_array1(
        output_type(declared.elem_type()?, &element)?,
        types::array_variant_composite(),
        size,
        types::no_buffer(),
    ))
}

/// The storage ABI for a row whose fields are independently sized word arrays.
pub(crate) fn descriptor_rows(ty: &Type) -> Option<ResultLayout> {
    fn field(ty: &Type) -> Option<ResultLayout> {
        match strip_existentials(ty) {
            Type::Constructed(kind @ (TypeName::Tuple(_) | TypeName::Record(_)), members) => {
                let mut size = 0u32;
                let mut fields = Vec::with_capacity(members.len());
                for (index, member) in members.iter().enumerate() {
                    let layout = field(member)?;
                    let offset = size;
                    size = size.checked_add(layout.byte_size()?)?;
                    let name = match kind {
                        TypeName::Record(names) => names.0.get(index)?.clone(),
                        _ => format!("result_{index}"),
                    };
                    fields.push(ResultField { name, offset, layout });
                }
                Some(match kind {
                    TypeName::Record(_) => ResultLayout::Record { fields, size },
                    _ => ResultLayout::Tuple { fields, size },
                })
            }
            ty if ty.is_array() => {
                let scalar = ty.elem_type()?;
                if !matches!(
                    scalar,
                    Type::Constructed(TypeName::Int(32) | TypeName::UInt(32), _)
                ) {
                    return None;
                }
                Some(ResultLayout::BufferSlice {
                    element: Box::new(result_layout(scalar)),
                    stride: 4,
                })
            }
            _ => None,
        }
    }
    let root = strip_existentials(ty);
    let row = root.elem_type()?;
    if !root.is_array()
        || !matches!(
            row,
            Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), _)
        )
    {
        return None;
    }
    if storage_elem_stride(&storage_value_type(row)).is_some() {
        return None;
    }
    let element = field(row)?;
    Some(ResultLayout::Array {
        stride: element.byte_size()?,
        element: Box::new(element),
        length: None,
    })
}

/// Logical counts describe values; physical types supply strides and field offsets.
pub(crate) fn result_layout_with_storage(ty: &Type, physical: &Type) -> ResultLayout {
    let ty = strip_existentials(ty);
    // A root SoA result is published as one array of logical tuple elements.
    // Nested fields inside a scalar storage record retain their own arrays.
    if crate::types::as_soa_tuple(ty).is_some() {
        if let Some((element, size)) = array_element(ty) {
            let array = crate::types::make_array1(
                element,
                crate::types::array_variant_composite(),
                size,
                Type::Constructed(TypeName::NoBuffer, vec![]),
            );
            let physical = array_element(physical).map(|(element, size)| {
                crate::types::make_array1(
                    element,
                    crate::types::array_variant_composite(),
                    size,
                    crate::types::no_buffer(),
                )
            });
            if let Some(physical) = physical {
                return result_layout_with_storage(&array, &physical);
            }
        }
    }
    layout(ty, physical, true).unwrap_or_else(|| ResultLayout::Unsupported(ty.to_string()))
}

fn layout(ty: &Type, physical: &Type, root: bool) -> Option<ResultLayout> {
    let ty = strip_existentials(ty);
    let scalar = match ty {
        Type::Constructed(TypeName::Int(8), _) => Some(ResultScalar::I8),
        Type::Constructed(TypeName::Int(16), _) => Some(ResultScalar::I16),
        Type::Constructed(TypeName::Int(32), _) => Some(ResultScalar::I32),
        Type::Constructed(TypeName::Int(64), _) => Some(ResultScalar::I64),
        Type::Constructed(TypeName::UInt(8), _) => Some(ResultScalar::U8),
        Type::Constructed(TypeName::UInt(16), _) => Some(ResultScalar::U16),
        Type::Constructed(TypeName::UInt(32), _) => Some(ResultScalar::U32),
        Type::Constructed(TypeName::UInt(64), _) => Some(ResultScalar::U64),
        Type::Constructed(TypeName::Float(32), _) => Some(ResultScalar::F32),
        Type::Constructed(TypeName::Float(64), _) => Some(ResultScalar::F64),
        Type::Constructed(TypeName::Bool, _) => Some(ResultScalar::Bool),
        _ => None,
    };
    if let Some(scalar) = scalar {
        return Some(ResultLayout::Scalar(scalar));
    }
    if ty.is_vec() {
        return Some(ResultLayout::Sequence {
            element: Box::new(layout(ty.elem_type()?, physical.elem_type()?, false)?),
            count: u32::try_from(ty.vec_size()?).ok()?,
            stride: type_byte_size(ty.elem_type()?)?,
        });
    }
    if ty.is_mat() {
        let scalar = ty.as_tensor()?.elem;
        return Some(ResultLayout::Sequence {
            element: Box::new(ResultLayout::Sequence {
                element: Box::new(layout(scalar, physical.as_tensor()?.elem, false)?),
                count: u32::try_from(ty.mat_rows()?).ok()?,
                stride: type_byte_size(scalar)?,
            }),
            count: u32::try_from(ty.mat_cols()?).ok()?,
            stride: std430_matrix_stride(ty)?,
        });
    }
    if ty.is_array() {
        if !root && physical.array_variant().is_some_and(types::is_array_variant_view) {
            // Embedded views carry descriptors instead of inline elements.
            return Some(ResultLayout::Unsupported(ty.to_string()));
        }
        let element = ty.elem_type()?;
        let physical = physical.elem_type()?;
        let stride = storage_elem_stride(physical)?;
        let length = match ty.array_size()? {
            Type::Constructed(TypeName::Size(n), _) => u32::try_from(*n).ok(),
            _ => None,
        };
        let element = Box::new(layout(element, physical, false)?);
        return Some(if root {
            ResultLayout::Array {
                element,
                stride,
                length,
            }
        } else {
            ResultLayout::Sequence {
                element,
                count: length?,
                stride,
            }
        });
    }
    match ty {
        Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), types) => {
            let Type::Constructed(_, physical) = strip_existentials(physical) else {
                return None;
            };
            let storage = std430_struct_layout(&physical.iter().collect::<Vec<_>>())?;
            let mut fields = Vec::new();
            for (index, ((ty, physical), offset)) in
                types.iter().zip(physical).zip(storage.member_offsets).enumerate()
            {
                let name = format!("result_{index}");
                fields.push(ResultField {
                    name,
                    offset,
                    layout: layout(ty, physical, false)?,
                });
            }
            if let Type::Constructed(TypeName::Record(names), _) = ty {
                for (field, name) in fields.iter_mut().zip(&names.0) {
                    field.name = name.clone();
                }
                Some(ResultLayout::Record {
                    fields,
                    size: storage.size,
                })
            } else {
                Some(ResultLayout::Tuple {
                    fields,
                    size: storage.size,
                })
            }
        }
        _ => None,
    }
}
