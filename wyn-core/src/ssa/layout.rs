//! Type size and alignment helpers for buffer layout calculations.

use crate::ast::{Type, TypeName};
use crate::interface::StorageLayout;
use crate::types::{self, TypeExt};
use wyn_host::VertexFormat;

#[cfg(test)]
#[path = "layout_tests.rs"]
mod layout_tests;

/// Logical booleans occupy u32 slots in storage, including inside aggregates.
pub(crate) fn storage_value_type(ty: &Type) -> Type {
    match ty {
        Type::Constructed(TypeName::Bool, _) => Type::Constructed(TypeName::UInt(32), vec![]),
        Type::Constructed(name, fields) => {
            let mut fields = fields.iter().map(storage_value_type).collect::<Vec<_>>();
            if *name == TypeName::Array
                && (matches!(ty.array_variant(), Some(Type::Variable(_)))
                    || (ty.array_variant().is_some_and(types::is_array_variant_composite)
                        && matches!(fields.last(), Some(Type::Variable(_)))))
                && ty.array_dims().is_some_and(|dims| {
                    dims.iter().all(|size| matches!(size, Type::Constructed(TypeName::Size(_), _)))
                })
            {
                fields[1] = types::array_variant_composite();
                if let Some(region) = fields.last_mut() {
                    *region = types::no_buffer();
                }
            }
            Type::Constructed(name.clone(), fields)
        }
        _ => ty.clone(),
    }
}

/// Runtime array values store descriptors; only composite arrays store inline elements.
pub(crate) fn array_descriptor_fields(ty: &Type) -> Option<Vec<Type>> {
    let storage = ty.array_storage()?;
    match storage.variant {
        Type::Constructed(TypeName::ArrayVariantView, _) => {
            Some(vec![
                Type::Constructed(TypeName::UInt(32), vec![]);
                ty.array_rank()? + 1
            ])
        }
        Type::Constructed(TypeName::ArrayVariantVirtual, _) => Some(vec![ty.elem_type()?.clone(); 3]),
        Type::Constructed(TypeName::ArrayVariantBounded, _) => Some(vec![
            types::make_array1(
                ty.elem_type()?.clone(),
                types::array_variant_composite(),
                ty.array_size()?.clone(),
                types::no_buffer(),
            ),
            types::i32(),
        ]),
        _ => None,
    }
}

/// Map a Wyn type to its vertex-buffer attribute format, for
/// `#[vertex_slot(n)]` vertex-shader input parameters. Only 32-bit
/// float / signed / unsigned scalars and 2-4 wide vectors of them are
/// valid vertex formats; everything else (arrays, tuples, matrices,
/// non-32-bit scalars, `vec1`) returns `None`. This is the single
/// source of truth keeping the SPIR-V `Input` variable's type and the
/// pipeline descriptor's `VertexFormat` consistent.
pub fn vertex_format(ty: &Type) -> Option<VertexFormat> {
    use VertexFormat::*;

    // Component scalar class: 0 = f32, 1 = i32, 2 = u32. None for
    // anything else (f16/f64, i8/i16/i64, bool, ...).
    fn scalar_class(t: &Type) -> Option<u8> {
        match t {
            Type::Constructed(TypeName::Float(32), _) => Some(0),
            Type::Constructed(TypeName::Int(32), _) => Some(1),
            Type::Constructed(TypeName::UInt(32), _) => Some(2),
            _ => None,
        }
    }

    if let Some(class) = scalar_class(ty) {
        return Some(match class {
            0 => Float32,
            1 => Sint32,
            _ => Uint32,
        });
    }
    if ty.is_vec() {
        let n = ty.vec_size()?;
        let class = scalar_class(ty.elem_type()?)?;
        return match (class, n) {
            (0, 2) => Some(Float32x2),
            (0, 3) => Some(Float32x3),
            (0, 4) => Some(Float32x4),
            (1, 2) => Some(Sint32x2),
            (1, 3) => Some(Sint32x3),
            (1, 4) => Some(Sint32x4),
            (2, 2) => Some(Uint32x2),
            (2, 3) => Some(Uint32x3),
            (2, 4) => Some(Uint32x4),
            _ => None,
        };
    }
    None
}

/// Calculate the byte size of a type for buffer layout purposes.
/// Returns None for types that don't have a fixed size (e.g., runtime arrays).
pub fn type_byte_size(ty: &Type) -> Option<u32> {
    match ty {
        Type::Constructed(TypeName::Int(bits), _) => Some((*bits / 8) as u32),
        Type::Constructed(TypeName::UInt(bits), _) => Some((*bits / 8) as u32),
        Type::Constructed(TypeName::Float(bits), _) => Some((*bits / 8) as u32),
        Type::Constructed(TypeName::Unit, _) => Some(0),
        _ if ty.is_vec() => {
            let tensor = ty.as_tensor()?;
            let size = tensor.concrete_dim(0)? as u32;
            let elem_size = type_byte_size(tensor.elem)?;
            Some(size * elem_size)
        }
        _ if ty.is_mat() => {
            let tensor = ty.as_tensor()?;
            let cols = tensor.concrete_dim(0)? as u32;
            let rows = tensor.concrete_dim(1)? as u32;
            let elem_size = type_byte_size(tensor.elem)?;
            Some(cols * rows * elem_size)
        }
        _ if ty.is_array() => {
            let tensor = ty.as_tensor()?;
            let elem_size = type_byte_size(tensor.elem)?;
            let size = tensor.concrete_dim(0)? as u32;
            Some(size * elem_size)
        }
        Type::Constructed(TypeName::Tuple(arity), args) => {
            let mut total = 0u32;
            for i in 0..*arity {
                total += type_byte_size(&args[i])?;
            }
            Some(total)
        }
        Type::Constructed(TypeName::Record(_), args) => {
            let mut total = 0u32;
            for arg in args {
                total += type_byte_size(arg)?;
            }
            Some(total)
        }
        _ => None,
    }
}

/// Calculate std430 alignment for a type.
/// Returns None for types that don't have a fixed alignment.
pub fn std430_alignment(ty: &Type) -> Option<u32> {
    if let Some(fields) = array_descriptor_fields(ty) {
        return std430_alignment(&types::tuple(fields));
    }
    match ty {
        Type::Constructed(TypeName::Int(bits), _) => Some((*bits / 8) as u32),
        Type::Constructed(TypeName::UInt(bits), _) => Some((*bits / 8) as u32),
        Type::Constructed(TypeName::Float(bits), _) => Some((*bits / 8) as u32),
        Type::Constructed(TypeName::Unit, _) => Some(1),
        _ if ty.is_vec() => {
            let tensor = ty.as_tensor()?;
            let size = tensor.concrete_dim(0)? as u32;
            let elem_align = std430_alignment(tensor.elem)?;
            Some(if size == 2 { 2 * elem_align } else { 4 * elem_align })
        }
        _ if ty.is_mat() => {
            let tensor = ty.as_tensor()?;
            let rows = tensor.concrete_dim(1)? as u32;
            let elem_align = std430_alignment(tensor.elem)?;
            Some(if rows == 2 { 2 * elem_align } else { 4 * elem_align })
        }
        _ if ty.is_array() => std430_alignment(ty.as_tensor()?.elem),
        // A struct's std430 alignment is its largest member alignment.
        Type::Constructed(TypeName::Tuple(_), args) | Type::Constructed(TypeName::Record(_), args) => {
            let mut align = 1u32;
            for arg in args {
                align = align.max(std430_alignment(arg)?);
            }
            Some(align)
        }
        _ => None,
    }
}

/// Byte stride between adjacent columns of a column-major matrix in a
/// std430 interface block. SPIR-V requires this value to be published as a
/// `MatrixStride` member decoration whenever a block contains a matrix (or an
/// array of matrices).
pub fn std430_matrix_stride(ty: &Type) -> Option<u32> {
    if !ty.is_mat() {
        return None;
    }
    let rows = ty.mat_rows()? as u32;
    let elem = ty.elem_type()?;
    let elem_size = type_byte_size(elem)?;
    let column_size = rows * elem_size;
    let column_alignment =
        if rows == 2 { 2 * std430_alignment(elem)? } else { 4 * std430_alignment(elem)? };
    Some(column_size.div_ceil(column_alignment) * column_alignment)
}

/// Calculate std140 alignment for a type.
/// std140 has stricter alignment requirements than std430.
pub fn std140_alignment(ty: &Type) -> Option<u32> {
    match ty {
        Type::Constructed(TypeName::Int(bits), _) => Some((*bits / 8) as u32),
        Type::Constructed(TypeName::UInt(bits), _) => Some((*bits / 8) as u32),
        Type::Constructed(TypeName::Float(bits), _) => Some((*bits / 8) as u32),
        Type::Constructed(TypeName::Unit, _) => Some(1),
        _ if ty.is_vec() => {
            let tensor = ty.as_tensor()?;
            let size = tensor.concrete_dim(0)? as u32;
            let elem_align = std140_alignment(tensor.elem)?;
            Some(if size == 2 { 2 * elem_align } else { 4 * elem_align })
        }
        _ if ty.is_mat() => {
            let tensor = ty.as_tensor()?;
            let elem_align = std140_alignment(tensor.elem)?;
            Some(4 * elem_align) // Always vec4 alignment in std140
        }
        _ if ty.is_array() => {
            let tensor = ty.as_tensor()?;
            let elem_align = std140_alignment(tensor.elem)?;
            Some(((elem_align + 15) / 16) * 16)
        }
        _ => None,
    }
}

/// Compute the ArrayStride values needed for nested fixed-size arrays
/// when this type is used as a storage buffer element.
/// Returns one stride per array nesting level (outermost first).
/// E.g. `[8]u32` → [4], `[4][8]u32` → [32, 4], `u32` → [].
pub fn buffer_array_strides(ty: &Type) -> Vec<u32> {
    let mut strides = Vec::new();
    collect_array_strides(ty, &mut strides);
    strides
}

fn collect_array_strides(ty: &Type, out: &mut Vec<u32>) {
    if !ty.is_array() {
        return;
    }
    let Some(tensor) = ty.as_tensor() else {
        return;
    };
    let Some(storage) = ty.array_storage() else {
        return;
    };
    let is_composite = matches!(
        storage.variant,
        Type::Constructed(TypeName::ArrayVariantComposite, _)
    );
    if is_composite && tensor.concrete_dim(0).is_some() {
        if let Some(elem_stride) = storage_elem_stride(tensor.elem) {
            out.push(elem_stride);
        }
        collect_array_strides(tensor.elem, out);
    }
}

/// Block layout rule set for interface blocks (uniform / storage).
/// For the member shapes `block_layout` supports (16/32-bit scalars and
/// vectors of them) the two sets produce identical member offsets;
/// they differ only in the final size rounding — std140 rounds the
/// block size up to 16.
/// Computed layout for an interface block value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockLayout {
    /// Total block size in bytes, rounded to the block alignment (and
    /// to 16 under std140).
    pub size: u32,
    /// The block's alignment: the largest member alignment.
    pub align: u32,
    /// Byte offset of each member, in declaration order. A bare
    /// scalar/vector is a single member at offset 0.
    pub member_offsets: Vec<u32>,
}

/// Compute the natural WGSL/std430 layout of a storage-buffer struct whose
/// fields have the supplied types. Unlike [`block_layout`], this accepts nested
/// tuples/records, fixed arrays, and matrices because WGSL parameter blocks can
/// contain any host-shareable composite accepted by the backend.
pub(crate) fn std430_struct_layout(fields: &[&Type]) -> Option<BlockLayout> {
    if fields.is_empty() {
        return None;
    }

    let mut member_offsets = Vec::with_capacity(fields.len());
    let mut offset = 0u32;
    let mut align = 1u32;
    for field in fields {
        let (field_size, field_align) = std430_type_layout(field)?;
        offset = offset.div_ceil(field_align) * field_align;
        member_offsets.push(offset);
        offset += field_size;
        align = align.max(field_align);
    }

    Some(BlockLayout {
        size: offset.div_ceil(align) * align,
        align,
        member_offsets,
    })
}

pub(crate) fn std430_type_layout(ty: &Type) -> Option<(u32, u32)> {
    if let Some(fields) = array_descriptor_fields(ty) {
        return std430_type_layout(&types::tuple(fields));
    }
    match ty {
        Type::Constructed(TypeName::Int(_), _)
        | Type::Constructed(TypeName::UInt(_), _)
        | Type::Constructed(TypeName::Float(_), _) => Some((type_byte_size(ty)?, std430_alignment(ty)?)),
        _ if ty.is_vec() => Some((type_byte_size(ty)?, std430_alignment(ty)?)),
        _ if ty.is_mat() => {
            let columns = ty.mat_cols()? as u32;
            let stride = std430_matrix_stride(ty)?;
            Some((columns * stride, std430_alignment(ty)?))
        }
        _ if ty.is_array() => {
            let count = match ty.array_size()? {
                Type::Constructed(TypeName::Size(count), _) => *count as u32,
                _ => return None,
            };
            let (element_size, element_align) = std430_type_layout(ty.elem_type()?)?;
            let stride = element_size.div_ceil(element_align) * element_align;
            Some((count.max(1) * stride, element_align))
        }
        Type::Constructed(TypeName::Tuple(_), members)
        | Type::Constructed(TypeName::Record(_), members) => {
            let member_refs = members.iter().collect::<Vec<_>>();
            let layout = std430_struct_layout(&member_refs)?;
            Some((layout.size, layout.align))
        }
        _ => None,
    }
}

/// Layout for an interface-block value: a 16/32-bit numeric scalar, a
/// vec2/3/4 of them, or a FLAT record/tuple of those. Under
/// Std430 (storage buffers) a member may also be a nested aggregate or a fixed-size array of
/// supported members (the SOAC passes synthesize tuple
/// elements like `(u32, [4]u32)`); std140's array rules (16-rounded
/// strides) are not implemented, so arrays stay unsupported for
/// uniforms. Returns `None` for anything else (bool, matrices,
/// runtime arrays, other scalar widths) — callers gate
/// support on this.
pub fn block_layout(ty: &Type, rules: StorageLayout) -> Option<BlockLayout> {
    // (size, alignment) of one supported member.
    fn member(ty: &Type, rules: StorageLayout) -> Option<(u32, u32)> {
        if rules == StorageLayout::Std430 {
            if let Some(fields) = array_descriptor_fields(ty) {
                let layout = block_layout(&types::tuple(fields), rules)?;
                return Some((layout.size, layout.align));
            }
        }
        match ty {
            Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), _)
                if rules == StorageLayout::Std430 =>
            {
                let layout = block_layout(ty, rules)?;
                Some((layout.size, layout.align))
            }
            Type::Constructed(TypeName::Int(bits), _)
            | Type::Constructed(TypeName::UInt(bits), _)
            | Type::Constructed(TypeName::Float(bits), _)
                if matches!(bits, 16 | 32) =>
            {
                let bytes = (*bits / 8) as u32;
                Some((bytes, bytes))
            }
            _ if ty.is_vec() => {
                let (elem_size, _) = member(ty.elem_type()?, rules)?;
                let n = ty.vec_size()? as u32;
                if !(2..=4).contains(&n) {
                    return None;
                }
                Some((elem_size * n, if n == 2 { 2 * elem_size } else { 4 * elem_size }))
            }
            _ if ty.is_array() && rules == StorageLayout::Std430 => {
                let (elem_size, elem_align) = member(ty.elem_type()?, rules)?;
                let n = match ty.array_size()? {
                    Type::Constructed(TypeName::Size(n), _) => *n as u32,
                    _ => return None,
                };
                let elem_stride = elem_size.div_ceil(elem_align) * elem_align;
                Some((n.max(1) * elem_stride, elem_align))
            }
            _ => None,
        }
    }

    let fields: Vec<&Type> = match ty {
        Type::Constructed(TypeName::Tuple(_), args) | Type::Constructed(TypeName::Record(_), args) => {
            args.iter().collect()
        }
        other => vec![other],
    };
    if fields.is_empty() {
        return None;
    }

    let mut member_offsets = Vec::with_capacity(fields.len());
    let mut offset = 0u32;
    let mut align = 1u32;
    for field in fields {
        let (field_size, field_align) = member(field, rules)?;
        offset = offset.div_ceil(field_align) * field_align;
        member_offsets.push(offset);
        offset += field_size;
        align = align.max(field_align);
    }
    let mut size = offset.div_ceil(align) * align;
    if rules == StorageLayout::Std140 {
        size = size.div_ceil(16) * 16;
    }
    Some(BlockLayout {
        size,
        align,
        member_offsets,
    })
}

/// Host-facing byte stride of a storage-buffer ELEMENT: what hosts use
/// to size and index the buffer, so it must match the `ArrayStride`
/// the shader backend emits. Every element uses its aligned std430 size;
/// notably, a three-component 32-bit vector occupies a 16-byte array slot.
pub fn storage_elem_stride(ty: &Type) -> Option<u32> {
    if let Some(fields) = array_descriptor_fields(ty) {
        return storage_elem_stride(&types::tuple(fields));
    }
    match ty {
        Type::Constructed(TypeName::Tuple(_), _) | Type::Constructed(TypeName::Record(_), _) => {
            block_layout(ty, StorageLayout::Std430).map(|l| l.size)
        }
        _ if ty.is_mat() => Some(ty.mat_cols()? as u32 * std430_matrix_stride(ty)?),
        _ if ty.is_array() => {
            let count = match ty.array_size()? {
                Type::Constructed(TypeName::Size(count), _) => *count as u32,
                _ => return None,
            };
            // Shader value types reserve one physical slot for an empty array.
            Some(count.max(1) * storage_elem_stride(ty.elem_type()?)?)
        }
        _ => {
            let size = type_byte_size(ty)?;
            let align = std430_alignment(ty)?;
            Some(size.div_ceil(align) * align)
        }
    }
}
