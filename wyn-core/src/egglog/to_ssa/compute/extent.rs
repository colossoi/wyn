//! Evaluate the scalar inputs to a dispatch extent using their host ABI layout.
use super::*;

use crate::interface::StorageLayout;
use crate::ssa::layout::{block_layout, type_byte_size};
use crate::SymbolId;

pub(super) fn count(
    src: &Decode<'_>,
    params: &[(SymbolId, Type)],
    inputs: &[EntryInput],
    term: TermId,
) -> Result<ScalarExpr, OptimizeError> {
    if let ("GrowingAxisCapacity", [seed, trips, stride]) = src.app(term)? {
        let growth = apply(
            "checked-mul",
            ScalarType::U32,
            vec![
                count(src, params, inputs, *trips)?,
                ScalarExpr::U32(src.u32(*stride)?),
            ],
        );
        return Ok(apply(
            "checked-add",
            ScalarType::U32,
            vec![count(src, params, inputs, *seed)?, growth],
        ));
    }
    if let ("MaxAxisCapacity", [a, b]) = src.app(term)? {
        return Ok(super::max_capacity(
            count(src, params, inputs, *a)?,
            count(src, params, inputs, *b)?,
        ));
    }
    if let ("I32", [n]) = src.app(term)? {
        return Ok(ScalarExpr::U32(
            u32::try_from(src.number(*n)?.max(0)).map_err(|_| invalid("dimension"))?,
        ));
    }
    if let ("Guard" | "If", [c, a, b]) = src.app(term)? {
        let yes = count(src, params, inputs, *a)?;
        let no = count(src, params, inputs, *b)?;
        if yes == no {
            return Ok(yes);
        }
        let (condition, t) = value(src, params, inputs, *c)?;
        if t != ScalarType::Bool {
            return Err(invalid("boolean dimension predicate"));
        }
        return Ok(ScalarExpr::If {
            condition: Box::new(condition),
            yes: Box::new(yes),
            no: Box::new(no),
        });
    }
    if let ("BufferRows", [sym, _]) | ("CallerDimension", [sym, _, _, _]) = src.app(term)? {
        let sym = src.symbol(*sym)?;
        let i = params.iter().position(|(s, _)| *s == sym).ok_or_else(|| invalid("array parameter"))?;
        let binding = inputs[i].storage_binding().ok_or_else(|| invalid("array input binding"))?;
        return super::super::inputs::input_axis(src, term, binding);
    }
    nonnegative_count(value(src, params, inputs, term)?)
}

pub(super) fn nonnegative_count(
    (value, ty): (ScalarExpr, ScalarType),
) -> Result<ScalarExpr, OptimizeError> {
    match (ty, value) {
        (ScalarType::U32, value) => Ok(value),
        (ScalarType::I32, ScalarExpr::I32(n)) => Ok(ScalarExpr::U32(n.max(0) as u32)),
        (ScalarType::I32, value) => Ok(apply(
            "to-u32",
            ty,
            vec![apply("max", ty, vec![value, ScalarExpr::I32(0)])],
        )),
        _ => Err(invalid("integer traversal extent")),
    }
}
use super::host_scalar::apply;
pub(super) fn scalar(ty: &Type) -> Result<ScalarType, OptimizeError> {
    match ty {
        Type::Constructed(TypeName::Bool, _) => Ok(ScalarType::Bool),
        Type::Constructed(TypeName::Int(32), _) => Ok(ScalarType::I32),
        Type::Constructed(TypeName::UInt(32), _) => Ok(ScalarType::U32),
        Type::Constructed(TypeName::Float(32), _) => Ok(ScalarType::F32),
        _ => Err(OptimizeError::Output(format!(
            "expected numeric extent operand, got {ty}"
        ))),
    }
}
fn path(src: &Decode<'_>, mut base: TermId) -> Result<(SymbolId, Vec<usize>), OptimizeError> {
    let mut path = Vec::new();
    while let ("TupleProj", [_, v, i]) = src.app(base)? {
        path.push(src.usize(*i)?);
        base = *v;
    }
    let ("Param", [sym, _]) = src.app(base)? else {
        return Err(invalid("extent input projection"));
    };
    let sym = src.symbol(*sym)?;
    path.reverse();
    Ok((sym, path))
}
pub(super) fn value(
    src: &Decode<'_>,
    params: &[(SymbolId, Type)],
    inputs: &[EntryInput],
    term: TermId,
) -> Result<(ScalarExpr, ScalarType), OptimizeError> {
    super::host_scalar::lower(src, &[], term, params, inputs)
}

pub(super) fn leaf(
    src: &Decode<'_>,
    params: &[(SymbolId, Type)],
    inputs: &[EntryInput],
    term: TermId,
) -> Result<(ScalarExpr, ScalarType), OptimizeError> {
    match src.app(term)? {
        ("AxisLength", [array, axis]) => {
            let ("Param", [sym, _]) = src.app(*array)? else {
                return Err(invalid("host array dimension source"));
            };
            let &source = src
                .physical
                .input_axes
                .get(&(*sym, src.usize(*axis)?))
                .ok_or_else(|| invalid("ABI input axis"))?;
            value(src, params, inputs, source)
        }
        ("BufferRows", _) | ("CallerDimension", _) => {
            let n = count(src, params, inputs, term)?;
            Ok((apply("to-i32", ScalarType::U32, vec![n]), ScalarType::I32))
        }
        ("BoolLit", [v]) => {
            let egglog_engine::Term::Lit(egglog_engine::ast::Literal::Bool(v)) = src.dag.get(*v) else {
                return Err(invalid("boolean dimension operand"));
            };
            Ok((ScalarExpr::Bool(*v), ScalarType::Bool))
        }
        ("I32", [n]) => Ok((ScalarExpr::I32(src.number(*n)? as i32), ScalarType::I32)),
        ("F32", [n]) => Ok((ScalarExpr::F32(src.u32(*n)?), ScalarType::F32)),
        ("IntLit", [ty, n]) => {
            let ty = scalar(&src.ty(*ty)?)?;
            let n = src.text(*n)?;
            Ok((
                match ty {
                    ScalarType::I32 => {
                        ScalarExpr::I32(n.parse().map_err(|_| invalid("i32 extent literal"))?)
                    }
                    ScalarType::U32 => {
                        ScalarExpr::U32(n.parse().map_err(|_| invalid("u32 extent literal"))?)
                    }
                    _ => return Err(invalid("integer extent literal")),
                },
                ty,
            ))
        }
        ("InputElement", [array, index]) => {
            let (sym, _) = path(src, *array)?;
            let i = params.iter().position(|(s, _)| *s == sym).ok_or_else(|| invalid("array parameter"))?;
            let source = inputs[i].storage_binding().ok_or_else(|| invalid("array input binding"))?.into();
            let elem = params[i].1.elem_type().ok_or_else(|| invalid("array element"))?;
            let ty = scalar(elem)?;
            let index = src.u32(*index)?;
            let offset = type_byte_size(elem)
                .and_then(|n| n.checked_mul(index))
                .ok_or_else(|| invalid("array offset"))?;
            Ok((ScalarExpr::Read { source, offset, ty }, ty))
        }
        ("Param", _) | ("TupleProj", _) => {
            let (sym, path) = path(src, term)?;
            let i = params
                .iter()
                .position(|(s, _)| *s == sym)
                .ok_or_else(|| invalid("extent input parameter"))?;
            let input = &inputs[i];
            let (source, layout) = if let Some(slot) = input.push_constant() {
                (
                    ScalarSource::PushConstant {
                        name: input.name.clone(),
                        offset: slot.offset,
                    },
                    StorageLayout::Std430,
                )
            } else {
                let binding = input.descriptor_binding().ok_or_else(|| invalid("extent input binding"))?;
                (
                    binding.into(),
                    if input.uniform_binding().is_some() {
                        StorageLayout::Std140
                    } else {
                        StorageLayout::Std430
                    },
                )
            };
            let mut ty = &params[i].1;
            let mut offset = 0;
            for i in path {
                if ty.is_vec() {
                    ty = ty.elem_type().ok_or_else(|| invalid("extent vector element"))?;
                    offset +=
                        i as u32 * type_byte_size(ty).ok_or_else(|| invalid("extent element size"))?;
                } else {
                    let Type::Constructed(TypeName::Tuple(_), fields) = ty else {
                        return Err(invalid("extent product"));
                    };
                    offset += block_layout(ty, layout)
                        .and_then(|l| l.member_offsets.get(i).copied())
                        .ok_or_else(|| invalid("extent field offset"))?;
                    ty = &fields[i];
                }
            }
            let ty = scalar(ty).map_err(|e| OptimizeError::Output(format!("{e} input {}", input.name)))?;
            Ok((ScalarExpr::Parameter { source, offset, ty }, ty))
        }
        (op, _) => Err(OptimizeError::Output(format!(
            "unsupported extent expression {op}"
        ))),
    }
}
