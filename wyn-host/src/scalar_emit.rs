use crate::{
    FrameResourceKind, HostError, Program, ResourceId, ScalarExpr, ScalarSource, ScalarTask, ScalarType,
};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::Index;

impl Program {
    pub(crate) fn whl_scalar(&self, pipeline: usize, value: &ScalarExpr) -> Result<String, HostError> {
        whl_scalar(value, &|source| self.scalar_resource(pipeline, source))
    }

    pub(crate) fn whl_scalar_task(&self, pipeline: usize, task: &ScalarTask) -> Result<String, HostError> {
        Ok(format!(
            "(gpu-write-scalar resource-{} {} '{} {})",
            self.scalar_resource(pipeline, &task.destination)?.0,
            task.offset,
            task.ty.name(),
            self.whl_scalar(pipeline, &task.value)?
        ))
    }

    pub(crate) fn rust_scalar(
        &self,
        pipeline: usize,
        value: &ScalarExpr,
    ) -> Result<TokenStream, HostError> {
        rust_scalar(value, &|source| {
            let resource = self.scalar_resource(pipeline, source)?;
            Ok((
                resource,
                self.interface.frame_graph.resources[resource.0].kind == FrameResourceKind::PushConstant,
            ))
        })
    }

    pub(crate) fn rust_scalar_task(
        &self,
        pipeline: usize,
        task: &ScalarTask,
    ) -> Result<TokenStream, HostError> {
        let resource = format_ident!(
            "resource_{}",
            self.scalar_resource(pipeline, &task.destination)?.0
        );
        let value = self.rust_scalar(pipeline, &task.value)?;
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
        ("checked-add" | "checked-mul", [a, b]) if integer => {
            let method = if op == "checked-add" {
                format_ident!("checked_add")
            } else {
                format_ident!("checked_mul")
            };
            quote!((#a).#method(#b).ok_or_else(|| HostError::Invalid("array extent exceeds device indexing limits".into()))?)
        }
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
        ("checked-size", [a]) => {
            quote!(u32::try_from(#a).map_err(|_| HostError::Invalid("negative array length".into()))?)
        }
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

pub(crate) fn whl_scalar(
    value: &ScalarExpr,
    resolve: &impl Fn(&ScalarSource) -> Result<ResourceId, HostError>,
) -> Result<String, HostError> {
    Ok(match value {
        ScalarExpr::I32(n) => format!("(i32 {n})"),
        ScalarExpr::U32(n) => format!("(u32 {n})"),
        ScalarExpr::F32(bits) => format!("(wyn-f32-bits (u32 {bits}))"),
        ScalarExpr::Bool(b) => if *b { "t" } else { "nil" }.into(),
        ScalarExpr::Local(name) => name.clone(),
        ScalarExpr::InputDimension { source, axis, .. } => {
            format!("(u32 (nth {axis} shape-{}))", resolve(source)?.0)
        }
        ScalarExpr::BufferLength { source, stride } => format!(
            "(i32 (floor (gpu-buffer-size resource-{}) {stride}))",
            resolve(source)?.0
        ),
        ScalarExpr::Read { source, offset, ty } => format!(
            "(gpu-read-scalar resource-{} {offset} '{})",
            resolve(source)?.0,
            ty.name()
        ),
        ScalarExpr::Parameter { source, offset, ty } => format!(
            "(host-read-scalar resource-{} {offset} '{})",
            resolve(source)?.0,
            ty.name()
        ),
        ScalarExpr::Apply { op, ty, args } => {
            let args = args.iter().map(|a| whl_scalar(a, resolve)).collect::<Result<Vec<_>, _>>()?;
            let function = format!("wyn-{}-{op}", ty.name());
            format!("({function} {})", args.join(" "))
        }
        ScalarExpr::If { condition, yes, no } => format!(
            "(if {} {} {})",
            whl_scalar(condition, resolve)?,
            whl_scalar(yes, resolve)?,
            whl_scalar(no, resolve)?
        ),
        ScalarExpr::Let { bindings, result } => {
            let bindings = bindings
                .iter()
                .map(|(name, value)| Ok(format!("({name} {})", whl_scalar(value, resolve)?)))
                .collect::<Result<Vec<_>, HostError>>()?;
            format!("(let* ({}) {})", bindings.join(" "), whl_scalar(result, resolve)?)
        }
        ScalarExpr::Loop {
            name,
            initial,
            condition,
            step,
        } => format!(
            "(do (({name} {} {})) ((not {}) {name}))",
            whl_scalar(initial, resolve)?,
            whl_scalar(step, resolve)?,
            whl_scalar(condition, resolve)?
        ),
        ScalarExpr::Tuple(fields) => format!(
            "(list {})",
            fields.iter().map(|a| whl_scalar(a, resolve)).collect::<Result<Vec<_>, _>>()?.join(" ")
        ),
        ScalarExpr::Field { tuple, index } => {
            format!("(nth {index} {})", whl_scalar(tuple, resolve)?)
        }
    })
}

pub(crate) fn rust_scalar(
    value: &ScalarExpr,
    resolve: &impl Fn(&ScalarSource) -> Result<(ResourceId, bool), HostError>,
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
        ScalarExpr::InputDimension { source, axis, .. } => {
            let (id, _) = resolve(source)?;
            let shape = format_ident!("shape_{}", id.0);
            quote!(#shape[#axis])
        }
        ScalarExpr::BufferLength { source, stride } => {
            let (resource, _) = resolve(source)?;
            let name = format_ident!("resource_{}", resource.0);
            let stride = u64::from(*stride);
            quote!(i32::try_from(#name.size() / #stride)
                    .map_err(|_| HostError::Invalid("array length exceeds i32".into()))?)
        }
        ScalarExpr::Read { source, offset, ty } => {
            let (resource, push_constant) = resolve(source)?;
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
            let (resource, push_constant) = resolve(source)?;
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
            let args = args.iter().map(|a| rust_scalar(a, resolve)).collect::<Result<Vec<_>, _>>()?;
            rust_operation(op, *ty, &args)?
        }
        ScalarExpr::If { condition, yes, no } => {
            let condition = rust_scalar(condition, resolve)?;
            let yes = rust_scalar(yes, resolve)?;
            let no = rust_scalar(no, resolve)?;
            quote!(if #condition { #yes } else { #no })
        }
        ScalarExpr::Let { bindings, result } => {
            let bindings = bindings
                .iter()
                .map(|(name, value)| {
                    let name = format_ident!("{}", name.replace('-', "_"));
                    let value = rust_scalar(value, resolve)?;
                    Ok(quote!(let #name = #value;))
                })
                .collect::<Result<Vec<_>, HostError>>()?;
            let result = rust_scalar(result, resolve)?;
            quote!({ #(#bindings)* #result })
        }
        ScalarExpr::Loop {
            name,
            initial,
            condition,
            step,
        } => {
            let name = format_ident!("{}", name.replace('-', "_"));
            let initial = rust_scalar(initial, resolve)?;
            let condition = rust_scalar(condition, resolve)?;
            let step = rust_scalar(step, resolve)?;
            quote!({let mut #name = #initial; while #condition { #name = #step; } #name})
        }
        ScalarExpr::Tuple(fields) => {
            let fields = fields.iter().map(|a| rust_scalar(a, resolve)).collect::<Result<Vec<_>, _>>()?;
            quote!((#(#fields,)*))
        }
        ScalarExpr::Field { tuple, index } => {
            let tuple = rust_scalar(tuple, resolve)?;
            let index = Index::from(*index);
            quote!((#tuple).#index)
        }
    })
}
