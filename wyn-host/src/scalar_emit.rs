use crate::{FrameResourceKind, HostError, Program, ResourceId, ScalarExpr, ScalarTask, ScalarType};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::Index;

impl Program {
    pub(crate) fn whl_scalar(&self, value: &ScalarExpr) -> Result<String, HostError> {
        whl_scalar(value)
    }

    pub(crate) fn whl_scalar_task(&self, task: &ScalarTask) -> Result<String, HostError> {
        Ok(format!(
            "(gpu-write-scalar resource-{} {} '{} {})",
            task.destination.0,
            task.offset,
            task.ty.name(),
            self.whl_scalar(&task.value)?
        ))
    }

    pub(crate) fn rust_scalar(&self, value: &ScalarExpr) -> Result<TokenStream, HostError> {
        rust_scalar(value, &|resource| {
            self.interface.frame_graph.resources[resource.0].kind == FrameResourceKind::PushConstant
        })
    }

    pub(crate) fn rust_scalar_task(&self, task: &ScalarTask) -> Result<TokenStream, HostError> {
        let resource = format_ident!("resource_{}", task.destination.0);
        let value = self.rust_scalar(&task.value)?;
        let offset = u64::from(task.offset);
        let bytes = if task.ty == ScalarType::Bool {
            quote!(u32::from(value).to_le_bytes())
        } else {
            quote!(value.to_le_bytes())
        };
        Ok(
            quote!({let value = #value; support::write_buffer(device, encoder, &#resource, #offset, &#bytes);}),
        )
    }
}

fn rust_operation(op: &str, ty: ScalarType, args: &[TokenStream]) -> Result<TokenStream, HostError> {
    let integer = matches!(ty, ScalarType::I32 | ScalarType::U32);
    Ok(match (op, args) {
        ("select", [no, yes, condition]) => quote!({
            let (no, yes, condition) = (#no, #yes, #condition);
            if condition { yes } else { no }
        }),
        ("add" | "sub" | "mul", [a, b]) if integer => {
            let method = format_ident!("wrapping_{op}");
            quote!((#a).#method(#b))
        }
        ("add", [a, b]) => quote!((#a) + (#b)),
        ("sub", [a, b]) => quote!((#a) - (#b)),
        ("mul", [a, b]) => quote!((#a) * (#b)),
        ("div" | "rem", [a, b]) if integer => {
            let method = format_ident!("checked_{op}");
            quote!({let Some(value) = (#a).#method(#b) else {return Err(HostError::Invalid("invalid scalar division".into()));}; value})
        }
        ("div", [a, b]) => quote!((#a) / (#b)),
        ("rem", [a, b]) => quote!((#a) % (#b)),
        ("eq", [a, b]) => quote!((#a) == (#b)),
        ("ne", [a, b]) if ty == ScalarType::F32 => {
            quote!({let a = #a; let b = #b; !a.is_nan() && !b.is_nan() && a != b})
        }
        ("ne", [a, b]) => quote!((#a) != (#b)),
        ("lt", [a, b]) => quote!((#a) < (#b)),
        ("le", [a, b]) => quote!((#a) <= (#b)),
        ("gt", [a, b]) => quote!((#a) > (#b)),
        ("ge", [a, b]) => quote!((#a) >= (#b)),
        ("and", [a, b]) => quote!((#a) & (#b)),
        ("or", [a, b]) => quote!((#a) | (#b)),
        ("xor", [a, b]) => quote!((#a) ^ (#b)),
        ("shl" | "shr", [a, b]) => {
            let method = format_ident!("wrapping_{op}");
            quote!((#a).#method((#b) as u32))
        }
        ("neg", [a]) if integer => quote!((#a).wrapping_neg()),
        ("neg", [a]) => quote!(-(#a)),
        ("not", [a]) => quote!(!(#a)),
        ("to-i32", [a]) => quote!((#a) as i32),
        ("to-u32", [a]) => quote!((#a) as u32),
        ("to-f32", [a]) => quote!((#a) as f32),
        ("abs", [a]) if ty == ScalarType::I32 => quote!((#a).wrapping_abs()),
        ("sign", [a]) if ty == ScalarType::I32 => quote!((#a).signum()),
        ("sign", [a]) => quote!({ let value = #a; if value == 0.0 { 0.0f32 } else { value.signum() } }),
        ("fract", [a]) => quote!({let value = #a; value - value.floor()}),
        ("rsqrt", [a]) => quote!(1.0f32 / (#a).sqrt()),
        ("round-even", [a]) => quote!((#a).round_ties_even()),
        (
            "round" | "trunc" | "abs" | "floor" | "ceil" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan"
            | "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh" | "exp" | "exp2" | "sqrt" | "log"
            | "log2" | "radians" | "degrees" | "isnan" | "isinf",
            [a],
        ) => {
            let method = format_ident!(
                "{}",
                match op {
                    "log" => "ln",
                    "radians" => "to_radians",
                    "degrees" => "to_degrees",
                    "isnan" => "is_nan",
                    "isinf" => "is_infinite",
                    _ => op,
                }
            );
            quote!((#a).#method())
        }
        ("min" | "max" | "atan2" | "pow", [a, b]) => {
            let method = format_ident!("{}", if op == "pow" { "powf" } else { op });
            quote!((#a).#method(#b))
        }
        _ => return Err(HostError::Invalid(format!("unsupported scalar operation {op}"))),
    })
}

pub(crate) fn whl_scalar(value: &ScalarExpr) -> Result<String, HostError> {
    Ok(match value {
        ScalarExpr::I32(n) => format!("(i32 {n})"),
        ScalarExpr::U32(n) => format!("(u32 {n})"),
        ScalarExpr::F32(bits) => format!("(wyn-f32-bits (u32 {bits}))"),
        ScalarExpr::Bool(b) => if *b { "t" } else { "nil" }.into(),
        ScalarExpr::Local(name) => name.clone(),
        ScalarExpr::BufferLength { source, stride } => {
            format!("(i32 (floor (gpu-buffer-size resource-{}) {stride}))", source.0)
        }
        ScalarExpr::Read { source, offset, ty } => {
            format!("(gpu-read-scalar resource-{} {offset} '{})", source.0, ty.name())
        }
        ScalarExpr::Parameter { source, offset, ty } => {
            format!("(host-read-scalar resource-{} {offset} '{})", source.0, ty.name())
        }
        ScalarExpr::Apply { op, ty, args } => {
            let args = args.iter().map(|a| whl_scalar(a)).collect::<Result<Vec<_>, _>>()?;
            let function = format!("wyn-{}-{op}", ty.name());
            format!("({function} {})", args.join(" "))
        }
        ScalarExpr::If { condition, yes, no } => format!(
            "(if {} {} {})",
            whl_scalar(condition)?,
            whl_scalar(yes)?,
            whl_scalar(no)?
        ),
        ScalarExpr::Let { bindings, result } => {
            let bindings = bindings
                .iter()
                .map(|(name, value)| Ok(format!("({name} {})", whl_scalar(value)?)))
                .collect::<Result<Vec<_>, HostError>>()?;
            format!("(let* ({}) {})", bindings.join(" "), whl_scalar(result)?)
        }
        ScalarExpr::Loop {
            name,
            initial,
            condition,
            step,
        } => format!(
            "(do (({name} {} {})) ((not {}) {name}))",
            whl_scalar(initial)?,
            whl_scalar(step)?,
            whl_scalar(condition)?
        ),
        ScalarExpr::Tuple(fields) => format!(
            "(list {})",
            fields.iter().map(|a| whl_scalar(a)).collect::<Result<Vec<_>, _>>()?.join(" ")
        ),
        ScalarExpr::Field { tuple, index } => {
            format!("(nth {index} {})", whl_scalar(tuple)?)
        }
    })
}

pub(crate) fn rust_scalar(
    value: &ScalarExpr,
    is_push_constant: &impl Fn(ResourceId) -> bool,
) -> Result<TokenStream, HostError> {
    Ok(match value {
        ScalarExpr::I32(n) => quote!(#n),
        ScalarExpr::U32(n) => quote!(#n),
        ScalarExpr::F32(bits) => quote!(f32::from_bits(#bits)),
        ScalarExpr::Bool(b) => quote!(#b),
        ScalarExpr::Local(name) => {
            let name = format_ident!("{}", name.replace('-', "_"));
            quote!(#name)
        }
        ScalarExpr::BufferLength { source, stride } => {
            let resource = *source;
            let name = format_ident!("resource_{}", resource.0);
            let stride = u64::from(*stride);
            quote!(i32::try_from(#name.size() / #stride)
                    .map_err(|_| HostError::Invalid("array length exceeds i32".into()))?)
        }
        ScalarExpr::Read { source, offset, ty } => {
            let resource = *source;
            let push_constant = is_push_constant(resource);
            let name = format_ident!("resource_{}", resource.0);
            let primitive = format_ident!("{}", if *ty == ScalarType::Bool { "u32" } else { ty.name() });
            let read = if push_constant {
                quote!(#primitive::from_le_bytes(support::scalar_bytes(#name, #offset)?))
            } else {
                let reader = format_ident!("read_{}", primitive);
                quote!(support::#reader(device, queue, encoder, &#name, #offset)?)
            };
            if *ty == ScalarType::Bool {
                quote!(#read != 0)
            } else {
                read
            }
        }
        ScalarExpr::Parameter { source, offset, ty } => {
            let resource = *source;
            let push_constant = is_push_constant(resource);
            let bytes = if push_constant {
                crate::rust_wgpu::resource(resource)
            } else {
                crate::rust_wgpu::host_parameter(resource)
            };
            let primitive = format_ident!("{}", if *ty == ScalarType::Bool { "u32" } else { ty.name() });
            let value = quote!(#primitive::from_le_bytes(support::scalar_bytes(#bytes, #offset)?));
            if *ty == ScalarType::Bool {
                quote!(#value != 0)
            } else {
                value
            }
        }
        ScalarExpr::Apply { op, ty, args } => {
            let args =
                args.iter().map(|a| rust_scalar(a, is_push_constant)).collect::<Result<Vec<_>, _>>()?;
            rust_operation(op, *ty, &args)?
        }
        ScalarExpr::If { condition, yes, no } => {
            let condition = rust_scalar(condition, is_push_constant)?;
            let yes = rust_scalar(yes, is_push_constant)?;
            let no = rust_scalar(no, is_push_constant)?;
            quote!(if #condition { #yes } else { #no })
        }
        ScalarExpr::Let { bindings, result } => {
            let bindings = bindings
                .iter()
                .map(|(name, value)| {
                    let name = format_ident!("{}", name.replace('-', "_"));
                    let value = rust_scalar(value, is_push_constant)?;
                    Ok(quote!(let #name = #value;))
                })
                .collect::<Result<Vec<_>, HostError>>()?;
            let result = rust_scalar(result, is_push_constant)?;
            quote!({ #(#bindings)* #result })
        }
        ScalarExpr::Loop {
            name,
            initial,
            condition,
            step,
        } => {
            let name = format_ident!("{}", name.replace('-', "_"));
            let initial = rust_scalar(initial, is_push_constant)?;
            let condition = rust_scalar(condition, is_push_constant)?;
            let step = rust_scalar(step, is_push_constant)?;
            quote!({let mut #name = #initial; while #condition { #name = #step; } #name})
        }
        ScalarExpr::Tuple(fields) => {
            let fields =
                fields.iter().map(|a| rust_scalar(a, is_push_constant)).collect::<Result<Vec<_>, _>>()?;
            quote!((#(#fields,)*))
        }
        ScalarExpr::Field { tuple, index } => {
            let tuple = rust_scalar(tuple, is_push_constant)?;
            let index = Index::from(*index);
            quote!((#tuple).#index)
        }
    })
}
