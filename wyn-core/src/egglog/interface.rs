//! Decode entry descriptors while the selected Egglog terms are in scope.
use super::{
    extract::{self, app, index, invalid, number, text, vector},
    region::region_parts,
    OptimizeError,
};
use crate::gpumem::{EntryInterface, Output, Stage};
use crate::host::BufferLen;
use crate::interface::publish::{EntryInput, EntryOutput, InputHost, OutputHost};
use crate::interface::{
    BindingExposure, EntryInputKind, EntryOutputDestination, EntryOutputKind, IoDecoration,
    PushConstantSlot, StorageAccess,
};
use crate::ssa::layout::{storage_value_type, type_byte_size};
use crate::types::{self, canonical_storage_buffer_ty, collection_element, Type, TypeExt, TypeName};
use crate::{BindingRef, SymbolId};
use egglog_engine::{TermDag, TermId};
use spirv::BuiltIn;
use wyn_base::IdArena;

fn word(dag: &TermDag, id: TermId) -> Result<u32, OptimizeError> {
    number(dag, id)?.try_into().map_err(|_| invalid("u32"))
}

pub(super) fn interface(
    dag: &TermDag,
    types: &IdArena<u32, Type>,
    entry: TermId,
    storage: Option<TermId>,
) -> Result<(EntryInterface, Option<TermId>), OptimizeError> {
    let ("EntryDef", [name, body]) = app(dag, entry)? else {
        return Err(invalid("entry definition"));
    };
    let mut interface = EntryInterface {
        owner: text(dag, *name)?.to_owned(),
        params: vec![],
        inputs: vec![],
        outputs: vec![],
        input_axes: vec![],
        dimensions: Default::default(),
        stage: Stage::Empty,
    };
    let (owner, inputs, mut region) = match app(dag, *body)? {
        ("EmptyBody", []) => return Ok((interface, None)),
        ("KernelBody", [owner, inputs, _, region]) => {
            let Some(storage) = storage else {
                return Err(invalid("entry storage"));
            };
            for &slot in vector(dag, storage)? {
                let (kind, [ty, set, binding, source]) = app(dag, slot)? else {
                    return Err(invalid("storage output"));
                };
                let input_backed = match kind {
                    "StorageOutput" => false,
                    "InputBackedOutput" => true,
                    _ => return Err(invalid("entry output backing")),
                };
                interface.outputs.push(Output {
                    ty: extract::ty(dag, types, *ty)?,
                    binding: BindingRef::new(word(dag, *set)?, word(dag, *binding)?),
                    source: index(dag, *source)?,
                    input_backed,
                });
            }
            interface.stage = Stage::Compute;
            (*owner, *inputs, *region)
        }
        (kind @ ("VertexBody" | "FragmentBody"), [stage, region]) => {
            let ("StageDef", [owner, ordinal, draw, inputs, fields]) = app(dag, *stage)? else {
                return Err(invalid("graphics stage"));
            };
            let operation = word(dag, *ordinal)?;
            let draw = index(dag, *draw)?;
            let mut outputs = Vec::new();
            let mut color = 0;
            for &field in vector(dag, *fields)? {
                let (ty, destination, target) = match app(dag, field)? {
                    ("BuiltinOutput", [ty, n]) => {
                        let Some(builtin) = BuiltIn::from_u32(word(dag, *n)?) else {
                            return Err(invalid("output builtin"));
                        };
                        (*ty, EntryOutputDestination::BuiltIn(builtin), None)
                    }
                    ("LocationOutput", [ty, n]) => {
                        (*ty, EntryOutputDestination::Location(word(dag, *n)?), None)
                    }
                    ("ColorTarget", [ty, target]) => {
                        let location = color;
                        color += 1;
                        (
                            *ty,
                            EntryOutputDestination::Location(location),
                            Some(text(dag, *target)?.to_owned()),
                        )
                    }
                    _ => return Err(invalid("stage output")),
                };
                outputs.push(EntryOutput {
                    ty: extract::ty(dag, types, ty)?,
                    kind: EntryOutputKind::Value { destination },
                    host: OutputHost {
                        target,
                        ..Default::default()
                    },
                });
            }
            interface.stage = if kind == "VertexBody" {
                Stage::Vertex {
                    operation,
                    draw,
                    outputs,
                }
            } else {
                Stage::Fragment {
                    operation,
                    draw,
                    outputs,
                }
            };
            (*owner, *inputs, *region)
        }
        _ => return Err(invalid("entry body")),
    };
    interface.owner = text(dag, owner)?.to_owned();
    for &id in vector(dag, inputs)? {
        let (input, axes) = input(dag, types, id)?;
        interface.inputs.push(input);
        interface.input_axes.push(axes);
    }
    loop {
        let (events, _, value) = region_parts(dag, region)?;
        let ("Lambda", [_, binders, next]) = app(dag, value)? else {
            break;
        };
        if !events.is_empty() {
            return Err(invalid("pure entry lambda"));
        }
        for &id in vector(dag, *binders)? {
            let ("Bind", [sym, ty]) = app(dag, id)? else {
                return Err(invalid("entry binder"));
            };
            let ("Sym", [n]) = app(dag, *sym)? else {
                return Err(invalid("parameter symbol"));
            };
            interface.params.push((SymbolId(word(dag, *n)?), extract::ty(dag, types, *ty)?));
        }
        region = *next;
    }
    if interface.params.len() != interface.inputs.len() {
        return Err(invalid("entry parameter arity"));
    }
    Ok((interface, Some(region)))
}
fn input(
    dag: &TermDag,
    types: &IdArena<u32, Type>,
    id: TermId,
) -> Result<(EntryInput, Vec<crate::host::ScalarExpr>), OptimizeError> {
    let ("ShaderParam", [name, ty, kind]) = app(dag, id)? else {
        return Err(invalid("shader parameter"));
    };
    let logical = extract::ty(dag, types, *ty)?;
    let mut ty = storage_value_type(&canonical_storage_buffer_ty(&logical));
    let mut host = InputHost::default();
    let mut dimensions = Vec::new();
    let mut layout = None;
    let mut decoration = *kind;
    loop {
        match app(dag, decoration)? {
            ("RectangularInput", [inner, leaf, bytes, axes]) => {
                layout = Some((*leaf, *bytes, *axes));
                decoration = *inner;
            }
            ("NamedInput", [inner, name]) => {
                host.resource = Some(text(dag, *name)?.to_owned());
                decoration = *inner;
            }
            ("BackedInput", [inner, set, slot]) => {
                host.backing = Some(BindingRef::new(word(dag, *set)?, word(dag, *slot)?));
                decoration = *inner;
            }
            _ => break,
        }
    }
    let kind = match app(dag, decoration)? {
        ("PushConstantInput", [offset, size]) => EntryInputKind::PushConstant {
            slot: PushConstantSlot {
                offset: word(dag, *offset)?,
                size: word(dag, *size)?,
            },
        },
        ("LocationInput", [n]) => EntryInputKind::Value {
            decoration: Some(IoDecoration::Location(word(dag, *n)?)),
        },
        ("BuiltinInput", [n]) => {
            let Some(builtin) = BuiltIn::from_u32(word(dag, *n)?) else {
                return Err(invalid("SPIR-V builtin"));
            };
            EntryInputKind::Value {
                decoration: Some(IoDecoration::BuiltIn(builtin)),
            }
        }
        (kind, [set, slot]) => {
            let binding = BindingRef::new(word(dag, *set)?, word(dag, *slot)?);
            match kind {
                "StorageInput" => {
                    host.length = type_byte_size(&ty).map(|bytes| BufferLen::Fixed { bytes: bytes.into() });
                    let mut flattened = None;
                    if let Some((leaf, bytes, axes)) = layout {
                        dimensions = vector(dag, axes)?
                            .iter()
                            .map(|&axis| input_axis(dag, axis, binding))
                            .collect::<Result<_, _>>()?;
                        if dimensions.len() > 1 {
                            let bytes = match app(dag, bytes)? {
                                ("FixedInputBytes", [n]) => {
                                    Some(text(dag, *n)?.parse().map_err(|_| invalid("input bytes"))?)
                                }
                                ("RuntimeInputBytes", []) => None,
                                _ => return Err(invalid("input bytes")),
                            };
                            flattened = Some((extract::ty(dag, types, leaf)?, bytes));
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
            name: text(dag, *name)?.to_owned(),
            ty,
            host,
            kind,
        },
        dimensions,
    ))
}

pub(super) fn input_axis(
    dag: &TermDag,
    term: TermId,
    binding: BindingRef,
) -> Result<crate::host::ScalarExpr, OptimizeError> {
    use crate::host::ScalarExpr;
    match app(dag, term)? {
        ("I32", [n]) => Ok(ScalarExpr::U32(word(dag, *n)?)),
        ("BufferRows", [_, stride]) => Ok(crate::interface::array_layout::buffer_length(
            binding,
            word(dag, *stride)?,
        )),
        ("CallerDimension", [_, axis, ds, stride]) => Ok(ScalarExpr::InputDimension {
            source: binding.into(),
            axis: index(dag, *axis)?,
            stride: word(dag, *stride)?,
            dimensions: vector(dag, *ds)?
                .iter()
                .map(|&d| match number(dag, d)? {
                    -1 => Ok(None),
                    _ => Ok(Some(word(dag, d)?)),
                })
                .collect::<Result<_, OptimizeError>>()?,
        }),
        _ => Err(invalid("ABI input axis")),
    }
}
