//! Decode the ABI inputs shared by compute and graphics entries.
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::host::BufferLen;
use crate::interface::publish::{EntryInput, InputHost};
use crate::interface::{BindingExposure, EntryInputKind, IoDecoration, PushConstantSlot, StorageAccess};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::layout::{storage_value_type, type_byte_size};
use crate::ssa::types::ValueRef;
use crate::types::{self, canonical_storage_buffer_ty, collection_element, Type, TypeExt, TypeName};
use crate::{BindingRef, LookupMap, LookupSet, ResourceAccess, SymbolId};
use egglog_engine::{Term, TermId};
use spirv::BuiltIn;

pub(super) fn visit_operands(
    src: &Decode,
    roots: &[TermId],
    mut bound: impl FnMut(TermId) -> Result<bool, OptimizeError>,
) -> Result<(), OptimizeError> {
    let mut seen = LookupSet::default();
    let mut work = roots.to_vec();
    while let Some(id) = work.pop() {
        if seen.insert(id) && !bound(id)? {
            if let Term::App(_, args) = src.dag.get(id) {
                work.extend(args);
            }
        }
    }
    Ok(())
}

pub(super) fn bind_inputs(
    src: &Decode<'_>,
    builder: &mut FuncBuilder,
    inputs: &[EntryInput],
    params: &[(SymbolId, Type)],
    roots: &[TermId],
    mut storage: impl FnMut(&mut FuncBuilder, usize, BindingRef, &Type) -> Result<ValueRef, OptimizeError>,
) -> Result<
    (
        LookupMap<SymbolId, ValueRef>,
        LookupMap<BindingRef, ResourceAccess>,
    ),
    OptimizeError,
> {
    if inputs.len() != params.len() {
        return Err(invalid("entry parameter arity"));
    }
    let mut referenced = LookupSet::default();
    visit_operands(src, roots, |id| {
        if let Term::App(head, args) = src.dag.get(id) {
            if let ("Param", [sym, _]) = (head.as_str(), args.as_slice()) {
                referenced.insert(src.symbol(*sym)?);
                return Ok(true);
            }
        }
        Ok(false)
    })?;
    let mut locals = LookupMap::default();
    for (i, ((sym, logical), input)) in params.iter().zip(inputs).enumerate() {
        if !referenced.contains(sym) {
            continue;
        }
        let value = if let Some(binding) = input.storage_binding() {
            let view = storage(builder, i, binding, &input.ty)?;
            if types::strip_existentials(logical).is_array() {
                view
            } else {
                builder.read_element(view, ValueRef::u32(0), logical)?
            }
        } else {
            let value = builder.get_param(i).into();
            if input.ty.is_array() {
                value
            } else {
                builder.storage_cast(value, logical)?
            }
        };
        locals.insert(*sym, value);
    }
    let accesses = inputs
        .iter()
        .zip(params)
        .filter_map(|(input, (symbol, _))| {
            let slot = input.descriptor_binding()?;
            (input.storage_binding().is_none() || referenced.contains(symbol))
                .then_some((slot, ResourceAccess::Read))
        })
        .collect();
    Ok((locals, accesses))
}

pub(super) fn input(
    src: &Decode<'_>,
    id: TermId,
) -> Result<(EntryInput, Vec<crate::host::ScalarExpr>), OptimizeError> {
    let ("ShaderParam", [name, ty, kind]) = src.app(id)? else {
        return Err(invalid("shader parameter"));
    };
    let logical = src.ty(*ty)?;
    let mut ty = storage_value_type(&canonical_storage_buffer_ty(&logical));
    let mut host = InputHost::default();
    let mut dimensions = Vec::new();
    let mut layout = None;
    let mut decoration = *kind;
    loop {
        match src.app(decoration)? {
            ("RectangularInput", [inner, leaf, bytes, axes]) => {
                layout = Some((*leaf, *bytes, *axes));
                decoration = *inner;
            }
            ("NamedInput", [inner, name]) => {
                host.resource = Some(src.text(*name)?.to_owned());
                decoration = *inner;
            }
            ("BackedInput", [inner, set, slot]) => {
                host.backing = Some(BindingRef::new(src.u32(*set)?, src.u32(*slot)?));
                decoration = *inner;
            }
            _ => break,
        }
    }
    let kind = match src.app(decoration)? {
        ("PushConstantInput", [offset, size]) => EntryInputKind::PushConstant {
            slot: PushConstantSlot {
                offset: src.u32(*offset)?,
                size: src.u32(*size)?,
            },
        },
        ("LocationInput", [n]) => EntryInputKind::Value {
            decoration: Some(IoDecoration::Location(src.u32(*n)?)),
        },
        ("BuiltinInput", [n]) => {
            let Some(builtin) = BuiltIn::from_u32(src.u32(*n)?) else {
                return Err(invalid("SPIR-V builtin"));
            };
            EntryInputKind::Value {
                decoration: Some(IoDecoration::BuiltIn(builtin)),
            }
        }
        (kind, [set, slot]) => {
            let binding = BindingRef::new(src.u32(*set)?, src.u32(*slot)?);
            match kind {
                "StorageInput" => {
                    host.length = type_byte_size(&ty).map(|bytes| BufferLen::Fixed { bytes: bytes.into() });
                    let mut flattened = None;
                    if let Some((leaf, bytes, axes)) = layout {
                        dimensions = src
                            .vector(axes)?
                            .iter()
                            .map(|&axis| input_axis(src, axis, binding))
                            .collect::<Result<_, _>>()?;
                        if dimensions.len() > 1 {
                            let bytes = match src.app(bytes)? {
                                ("FixedInputBytes", [n]) => {
                                    Some(src.text(*n)?.parse().map_err(|_| invalid("input bytes"))?)
                                }
                                ("RuntimeInputBytes", []) => None,
                                _ => return Err(invalid("input bytes")),
                            };
                            flattened = Some((src.ty(leaf)?, bytes));
                        }
                    }
                    let (element, count) = if let Some((leaf, bytes)) = flattened {
                        host.length = bytes.map(|bytes| BufferLen::Fixed { bytes });
                        (leaf, Type::Constructed(TypeName::SizePlaceholder, vec![]))
                    } else if ty.is_array() {
                        let Some(elem) = collection_element(&ty) else {
                            return Err(invalid("storage array element"));
                        };
                        let Some(size) = ty.array_size() else {
                            return Err(invalid("storage array size"));
                        };
                        (elem, size.clone())
                    } else {
                        (ty.clone(), Type::Constructed(TypeName::Size(1), vec![]))
                    };
                    ty = types::view_array_with_size(&element, count, types::buffer_tag(binding));
                    EntryInputKind::Storage {
                        exposure: BindingExposure::Host(binding),
                        access: StorageAccess::ReadWrite,
                    }
                }
                "UniformInput" => EntryInputKind::Uniform { binding },
                "TextureInput" => EntryInputKind::Texture { binding },
                "SamplerInput" => EntryInputKind::Sampler { binding },
                _ => return Err(invalid("shader descriptor")),
            }
        }
        _ => return Err(invalid("shader input")),
    };
    Ok((
        EntryInput {
            name: src.text(*name)?.to_owned(),
            ty,
            host,
            kind,
        },
        dimensions,
    ))
}

pub(super) fn input_axis(
    src: &Decode<'_>,
    term: TermId,
    binding: BindingRef,
) -> Result<crate::host::ScalarExpr, OptimizeError> {
    use crate::host::ScalarExpr;
    match src.app(term)? {
        ("I32", [n]) => Ok(ScalarExpr::U32(src.u32(*n)?)),
        ("BufferRows", [_, stride]) => Ok(crate::interface::array_layout::buffer_length(
            binding,
            src.u32(*stride)?,
        )),
        ("CallerDimension", [_, axis, ds, stride]) => Ok(ScalarExpr::InputDimension {
            source: binding.into(),
            axis: src.usize(*axis)?,
            stride: src.u32(*stride)?,
            dimensions: src
                .vector(*ds)?
                .iter()
                .map(|&d| match src.number(d)? {
                    -1 => Ok(None),
                    _ => Ok(Some(src.u32(d)?)),
                })
                .collect::<Result<_, OptimizeError>>()?,
        }),
        _ => Err(invalid("ABI input axis")),
    }
}
