//! Evaluate the scalar inputs to a dispatch extent using their host ABI layout.
use super::*;

use crate::interface::StorageLayout;
use crate::ssa::layout::{block_layout, type_byte_size};
use crate::SymbolId;

pub(super) fn count(
    src: &Decode<'_>,
    scalars: &ScalarScope,
    params: &[(SymbolId, Type)],
    inputs: &[EntryInput],
    term: TermId,
) -> Result<ScalarExpr, OptimizeError> {
    let (value, ty) = value(src, scalars, params, inputs, &LookupMap::default(), term)?;
    match ty {
        ScalarType::U32 => Ok(value),
        ScalarType::I32 => Ok(apply(
            "to-u32",
            ty,
            vec![apply("max", ty, vec![value, ScalarExpr::I32(0)])],
        )),
        _ => Err(invalid("integer traversal extent")),
    }
}
fn apply(op: &str, ty: ScalarType, args: Vec<ScalarExpr>) -> ScalarExpr {
    ScalarExpr::Apply {
        op: op.into(),
        ty,
        args,
    }
}
fn scalar(ty: &Type) -> Result<ScalarType, OptimizeError> {
    match ty {
        Type::Constructed(TypeName::Int(32), _) => Ok(ScalarType::I32),
        Type::Constructed(TypeName::UInt(32), _) => Ok(ScalarType::U32),
        Type::Constructed(TypeName::Float(32), _) => Ok(ScalarType::F32),
        _ => Err(OptimizeError::Output(format!(
            "expected numeric extent operand, got {ty}"
        ))),
    }
}
#[derive(Clone)]
enum Argument {
    Number(ScalarExpr, ScalarType),
    Field(SymbolId, Vec<usize>),
}
fn path(
    src: &Decode<'_>,
    mut base: TermId,
    env: &LookupMap<SymbolId, Argument>,
) -> Result<(SymbolId, Vec<usize>), OptimizeError> {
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
    if let Some(Argument::Field(root, prefix)) = env.get(&sym) {
        let mut fields = prefix.clone();
        fields.extend(path);
        return Ok((*root, fields));
    }
    Ok((sym, path))
}
fn value(
    src: &Decode<'_>,
    scalars: &ScalarScope,
    params: &[(SymbolId, Type)],
    inputs: &[EntryInput],
    env: &LookupMap<SymbolId, Argument>,
    term: TermId,
) -> Result<(ScalarExpr, ScalarType), OptimizeError> {
    let read = |t| value(src, scalars, params, inputs, env, t);
    let bin = |op, a, b| {
        let (a, ty) = read(a)?;
        Ok((apply(op, ty, vec![a, read(b)?.0]), ty))
    };
    match src.app(term)? {
        ("I32", [n]) => Ok((ScalarExpr::I32(src.number(*n)? as i32), ScalarType::I32)),
        ("F32", [n]) => Ok((ScalarExpr::F32(src.u32(*n)?), ScalarType::F32)),
        ("Mul", [_, a, b]) => bin("mul", *a, *b),
        ("Add", [_, a, b]) => bin("add", *a, *b),
        ("Sub", [_, a, b]) => bin("sub", *a, *b),
        ("Result", [site, slot]) if src.number(*slot)? == 0 => {
            let ev = scalars.events.get(site).ok_or_else(|| invalid("extent event"))?;
            match (src.app(ev.op)?, src.vector(ev.args)?) {
                (("Call", [callee]), args) if src.app(*callee)?.0 == "Var" => {
                    let (formals, body) = super::super::values::callback_body(src, *callee)?;
                    if formals.len() != args.len() {
                        return Err(invalid("extent helper arity"));
                    }
                    let mut arguments = LookupMap::default();
                    for ((sym, ty), &arg) in formals.into_iter().zip(args) {
                        let bound = if scalar(&ty).is_ok() {
                            let (e, s) = read(arg)?;
                            Argument::Number(e, s)
                        } else {
                            let (root, fields) = path(src, arg, env)?;
                            Argument::Field(root, fields)
                        };
                        arguments.insert(sym, bound);
                    }
                    let schedule = src.schedule(body)?;
                    let mut scope = ScalarScope::default();
                    for &ev in &schedule.events {
                        scope.events.insert(ev.id, ev);
                    }
                    value(src, &scope, params, inputs, &arguments, schedule.result)
                }
                ((kind @ ("ConvertTo" | "Call"), [operand]), [x]) => {
                    let (v, from) = read(*x)?;
                    let [result] = src.vector(ev.types)? else {
                        return Err(invalid("scalar conversion result"));
                    };
                    let to = scalar(&src.ty(*result)?)?;
                    if kind == "Call" {
                        let ("Builtin", [_, id, _]) = src.app(*operand)? else {
                            return Err(invalid("host extent callee"));
                        };
                        let name = |ty| match ty {
                            ScalarType::F32 => TypeName::Float(32),
                            ScalarType::I32 => TypeName::Int(32),
                            ScalarType::U32 => TypeName::UInt(32),
                            ScalarType::Bool => TypeName::Bool,
                        };
                        if crate::builtins::catalog()
                            .conversion(&name(to), &name(from))
                            .map(|id| id.as_index())
                            != Some(src.usize(*id)?)
                        {
                            return Err(invalid("host numeric conversion builtin"));
                        }
                    }
                    let op = match to {
                        ScalarType::I32 => "to-i32",
                        ScalarType::U32 => "to-u32",
                        ScalarType::F32 => "to-f32",
                        _ => return Err(invalid("numeric extent conversion")),
                    };
                    Ok((apply(op, from, vec![v]), to))
                }
                (("ApplyBinary", [op]), [a, b]) => {
                    let ("Binary", [name]) = src.app(*op)? else {
                        return Err(invalid("extent operator"));
                    };
                    let op = match src.text(*name)? {
                        "/" => "div",
                        "%" => "rem",
                        _ => return Err(invalid("extent binary operator")),
                    };
                    bin(op, *a, *b)
                }
                ((op, _), _) => Err(OptimizeError::Output(format!(
                    "unsupported extent operation {op} ({})",
                    src.dag.to_string(ev.op)
                ))),
            }
        }
        ("Param", _) | ("TupleProj", _) => {
            if let ("Param", [sym, _]) = src.app(term)? {
                if let Some(Argument::Number(e, s)) = env.get(&src.symbol(*sym)?) {
                    return Ok((e.clone(), *s));
                }
            }
            let (sym, path) = path(src, term, env)?;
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
                    ScalarSource::Binding {
                        set: binding.set,
                        binding: binding.binding,
                    },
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
                    let Type::Constructed(TypeName::Record(_) | TypeName::Tuple(_), fields) = ty else {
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
