//! Bind each selected launch to physical resources and publish the host ABI.
mod control;
use super::kernel::{self, Grid};
use super::{builder, finish, invalid, Context, Result, Shader};
use control::{control, Phase, Schedule, Scope};

use crate::flow::ExecutionModel;
use crate::gpumem::{
    Attr, BasicOp, EntryInterface, Exp, FunDef, GpuMem, HostOp, MemInfo, MemOp, Output, SegLevel, SegOp,
    SourceOutput, Stage, Statement, SubExp, VName,
};
use crate::host::{
    BufferLen, ComputeStage, DispatchSize, Expr, ResultLayout, ResultShape, ScalarExpr, ScalarSource,
    ScalarType,
};
use crate::interface::lowering::AUTO_STORAGE_SET;
use crate::interface::publish::{
    EntryOutput, ModulePublisher, OutputHost, OutputResult, StorageBindingDecl, StorageHost,
};
use crate::interface::results::result_layout_with_storage;
use crate::interface::StorageLayout;
use crate::interface::{BindingExposure, EntryOutputKind, StorageRole};
use crate::op::primitive::{BinOp, CmpOp, IntType, IntValue, PrimType, PrimValue};
use crate::op::BinaryOperator;
use crate::op::{
    primitive::{ConvOp, FloatValue},
    OpTag,
};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::layout::{block_layout, type_byte_size};
use crate::ssa::layout::{storage_elem_stride, storage_value_type};
use crate::ssa::types::ValueRef;
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{BindingRef, EntryId, LookupMap};
use wyn_base::IdSource;

fn apply(op: &str, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Apply {
        op: op.into(),
        ty: ScalarType::U32,
        args: vec![a, b],
    }
}
fn signed(value: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Apply {
        op: "to-i32".into(),
        ty: ScalarType::U32,
        args: vec![value],
    }
}
fn count(dims: &[ScalarExpr]) -> ScalarExpr {
    // Any zero axis makes the array empty, even when the product of
    // earlier axes alone would overflow the device index type.
    let mut size = ScalarExpr::U32(1);
    for (i, dim) in dims.iter().enumerate() {
        if i == 0 {
            size = dim.clone();
            continue;
        }
        let product = apply("checked-mul", size, dim.clone());
        size = if i < 2 {
            product
        } else {
            ScalarExpr::If {
                condition: Box::new(apply("eq", dim.clone(), ScalarExpr::U32(0))),
                yes: Box::new(ScalarExpr::U32(0)),
                no: Box::new(product),
            }
        };
    }
    size
}
fn length(n: ScalarExpr, stride: u32) -> Result<BufferLen> {
    let count = Expr::Scalar(n);
    if let Some(n) = count.constant().map_err(|e| invalid(e.to_string()))? {
        let bytes = (n.max(1) as u64).checked_mul(stride.into());
        let Some(bytes) = bytes else {
            return Err(invalid("allocation byte size overflow"));
        };
        Ok(BufferLen::Fixed { bytes })
    } else {
        let cells = Expr::Max(Box::new(Expr::Integer(1)), Box::new(count));
        Ok(BufferLen::Computed {
            bytes: Expr::Multiply(Box::new(cells), Box::new(Expr::Integer(stride.into()))),
        })
    }
}
fn peak(mut size: ScalarExpr) -> ScalarExpr {
    if let ScalarExpr::Field { index, tuple } = &mut size {
        if let ScalarExpr::Loop {
            name, initial, step, ..
        } = tuple.as_mut()
        {
            if let (ScalarExpr::Tuple(seed), ScalarExpr::Tuple(next)) = (initial.as_mut(), step.as_mut()) {
                let slot = seed.len();
                seed.push(seed[*index].clone());
                let max = ScalarExpr::Field {
                    index: slot,
                    tuple: Box::new(ScalarExpr::Local(name.clone())),
                };
                next.push(apply("max", max, next[*index].clone()));
                *index = slot;
            }
        }
    }
    size
}
fn output(o: &Output, source: &SourceOutput, dims: Vec<ScalarExpr>) -> Result<EntryOutput> {
    let (axes, leaf) = types::rectangular_axes(&o.ty);
    let element = storage_value_type(leaf);
    let Some(mut stride) = storage_elem_stride(&element) else {
        return Err(invalid(format!("missing stride for {element:?}")));
    };
    let n = count(&dims);
    let length = if o.input_backed { None } else { Some(length(n.clone(), stride)?) };
    let mut layout = result_layout_with_storage(&source.element, &element);
    let mut element_axes = 0;
    let ty = if axes.is_empty() {
        element
    } else {
        for dim in dims.iter().skip(1).rev() {
            let ScalarExpr::U32(count) = dim else { break };
            layout = ResultLayout::Sequence {
                element: Box::new(layout),
                count: *count,
                stride,
            };
            let Some(row) = stride.checked_mul(*count) else {
                return Err(invalid("row stride overflow"));
            };
            stride = row;
            element_axes += 1;
        }
        let length = match &dims[..dims.len() - element_axes] {
            [ScalarExpr::U32(n)] => Some(*n),
            _ => None,
        };
        layout = ResultLayout::Array {
            element: Box::new(layout),
            stride,
            length,
        };
        types::make_array1(
            element,
            types::array_variant_composite(),
            Type::Constructed(TypeName::SizePlaceholder, vec![]),
            types::no_buffer(),
        )
    };
    Ok(EntryOutput {
        ty,
        kind: EntryOutputKind::Storage {
            exposure: BindingExposure::Host(o.binding),
        },
        host: OutputHost {
            length,
            target: None,
            elements: Some(Expr::Scalar(n)),
            result: Some(OutputResult {
                initial_contents: Default::default(),
                layout,
                element_axes,
                shape: ResultShape::Rectangular(dims.into_iter().map(Expr::Scalar).collect()),
                aliases: source.aliases.clone(),
            }),
        },
    })
}

struct Host<'a> {
    cx: &'a Context<'a>,
    statements: Vec<&'a Statement<GpuMem>>,
    abi: &'a EntryInterface,
    f: &'a FunDef<GpuMem>,
    buffers: LookupMap<VName, BindingRef>,
    scratch: Vec<StorageBindingDecl>,
}
impl Host<'_> {
    fn parameter(&self, mut name: VName, local: &[&Statement<GpuMem>]) -> Result<Option<ScalarExpr>> {
        let mut path = vec![];
        while let Some(s) =
            local.iter().chain(&self.statements).find(|s| matches!(&s.pattern[..],[p] if p.name==name))
        {
            let Exp::Apply { function, args, .. } = &s.exp else {
                break;
            };
            let (Some((OpTag::Project { index }, _)), [(SubExp::Var(n), _)]) =
                (self.cx.module.intrinsics.get(function), &args[..])
            else {
                break;
            };
            path.push(*index as usize);
            name = *n;
        }
        let Some(i) = self.abi.params.iter().position(|(n, _)| *n == name) else {
            return Ok(None);
        };
        let input = &self.abi.inputs[i];
        let source = if let Some(binding) = input.descriptor_binding() {
            binding.into()
        } else if let Some(pc) = input.push_constant() {
            ScalarSource::PushConstant {
                name: input.name.clone(),
                offset: pc.offset,
            }
        } else {
            return Err(invalid("host parameter binding"));
        };
        let layout =
            if input.uniform_binding().is_some() { StorageLayout::Std140 } else { StorageLayout::Std430 };
        let mut ty = &self.abi.params[i].1;
        let mut offset = 0;
        for j in path.into_iter().rev() {
            if ty.is_vec() {
                ty = ty.elem_type().ok_or_else(|| invalid("vector element"))?;
                offset += j as u32 * type_byte_size(ty).ok_or_else(|| invalid("vector stride"))?;
            } else {
                let Type::Constructed(TypeName::Tuple(_), fields) = ty else {
                    return Err(invalid("parameter projection"));
                };
                offset += block_layout(ty, layout)
                    .and_then(|l| l.member_offsets.get(j).copied())
                    .ok_or_else(|| invalid("parameter field offset"))?;
                ty = &fields[j];
            }
        }
        let ty = if *ty == types::i32() {
            ScalarType::I32
        } else if *ty == types::f32() {
            ScalarType::F32
        } else if *ty == types::bool_type() {
            ScalarType::Bool
        } else {
            ScalarType::U32
        };
        let v = ScalarExpr::Parameter { source, offset, ty };
        Ok(Some(if ty == ScalarType::I32 {
            ScalarExpr::Apply {
                op: "to-u32".into(),
                ty,
                args: vec![v],
            }
        } else {
            v
        }))
    }
    fn scalar(&self, x: SubExp) -> Result<ScalarExpr> {
        self.evaluate(x, &[], &LookupMap::default())
    }

    fn evaluate(
        &self,
        x: SubExp,
        local: &[&Statement<GpuMem>],
        vars: &LookupMap<VName, ScalarExpr>,
    ) -> Result<ScalarExpr> {
        let eval = |v| self.evaluate(v, local, vars);
        let name = match x {
            SubExp::Constant(PrimValue::Float(FloatValue::F32(n))) => return Ok(ScalarExpr::F32(n)),
            SubExp::Constant(PrimValue::Bool(v)) => return Ok(ScalarExpr::Bool(v)),
            SubExp::Constant(PrimValue::Int(IntValue::I64(n))) => return Ok(ScalarExpr::U32(n as u32)),
            SubExp::Constant(PrimValue::Int(IntValue::I32(n))) => return Ok(ScalarExpr::U32(n as u32)),
            SubExp::Var(n) => n,
            _ => return Err(invalid("non-integral host extent")),
        };
        if let Some(v) = vars.get(&name) {
            return Ok(v.clone());
        }
        if let Some(v) = self.abi.dimensions.get(&name) {
            return Ok(v.clone());
        }
        if let Some(v) = self.parameter(name, local)? {
            return Ok(v);
        }
        if let Some(binding) = self.buffers.get(&name).filter(|_| {
            self.statements.iter().any(|s| {
                (control(s) || launch(s).is_some())
                    && (s.pattern.iter().any(|p| p.name == name)
                        || matches!(&s.exp,Exp::Loop{params,..} if params.iter().any(|(p,_)|p.name==name)))
            })
        }) {
            return Ok(ScalarExpr::Read {
                source: (*binding).into(),
                offset: 0,
                ty: ScalarType::U32,
            });
        }
        let Some(stm) =
            local.iter().chain(&self.statements).find(|s| s.pattern.iter().any(|p| p.name == name))
        else {
            return Err(invalid(format!("unbound host extent {name:?}")));
        };
        match &stm.exp {
            Exp::Apply { function, args, .. } => {
                let (Some((OpTag::Intrinsic { id, .. }, _)), [(x, _)]) =
                    (self.cx.module.intrinsics.get(function), &args[..])
                else {
                    return Err(invalid(format!("host application {function}")));
                };
                let info = crate::builtins::catalog().get(*id);
                let Type::Constructed(to, _) =
                    self.cx.module.types.get(&name).ok_or_else(|| invalid("conversion target"))?
                else {
                    return Err(invalid("host conversion"));
                };
                if ![
                    TypeName::Int(32),
                    TypeName::UInt(32),
                    TypeName::Bool,
                    TypeName::Float(32),
                ]
                .iter()
                .any(|from| crate::builtins::catalog().conversion(to, from) == Some(*id))
                {
                    return Err(invalid(format!(
                        "unsupported host intrinsic {}",
                        info.raw.surface_name
                    )));
                }
                let arg = eval(*x)?;
                let target = self.cx.module.types.get(&name);
                let src = if let SubExp::Var(v) = x { self.cx.module.types.get(v) } else { None };
                if src == Some(&types::f32()) {
                    Ok(ScalarExpr::Apply {
                        op: "to-u32".into(),
                        ty: ScalarType::I32,
                        args: vec![ScalarExpr::Apply {
                            op: "to-i32".into(),
                            ty: ScalarType::F32,
                            args: vec![arg],
                        }],
                    })
                } else if src == Some(&types::bool_type()) {
                    Ok(ScalarExpr::If {
                        condition: Box::new(arg),
                        yes: Box::new(ScalarExpr::U32(1)),
                        no: Box::new(ScalarExpr::U32(0)),
                    })
                } else if target == Some(&types::f32()) {
                    Ok(ScalarExpr::Apply {
                        op: "to-f32".into(),
                        ty: ScalarType::I32,
                        args: vec![signed(arg)],
                    })
                } else {
                    Ok(arg)
                }
            }
            Exp::BasicOp(BasicOp::ConvOp(ConvOp::BToI(_), x)) => Ok(ScalarExpr::If {
                condition: Box::new(eval(*x)?),
                yes: Box::new(ScalarExpr::U32(1)),
                no: Box::new(ScalarExpr::U32(0)),
            }),
            Exp::BasicOp(BasicOp::ConvOp(ConvOp::FPToSI(..), x)) => Ok(ScalarExpr::Apply {
                op: "to-u32".into(),
                ty: ScalarType::I32,
                args: vec![ScalarExpr::Apply {
                    op: "to-i32".into(),
                    ty: ScalarType::F32,
                    args: vec![eval(*x)?],
                }],
            }),
            Exp::BasicOp(BasicOp::SubExp(x) | BasicOp::ConvOp(_, x)) => eval(*x),
            Exp::BasicOp(BasicOp::CmpOp(op, a, b)) => {
                if matches!(op, CmpOp::FLt(_) | CmpOp::FLe(_)) {
                    return Ok(ScalarExpr::Apply {
                        op: if matches!(op, CmpOp::FLt(_)) { "lt" } else { "le" }.into(),
                        ty: ScalarType::F32,
                        args: vec![eval(*a)?, eval(*b)?],
                    });
                }
                let is_signed = matches!(op, CmpOp::Slt(..) | CmpOp::Sle(..));
                let op = match op {
                    CmpOp::Slt(_) | CmpOp::Ult(_) => "lt",
                    CmpOp::Sle(_) | CmpOp::Ule(_) => "le",
                    CmpOp::Eq(_) => "eq",
                    _ => return Err(invalid("host size comparison")),
                };
                let (a, b) = (eval(*a)?, eval(*b)?);
                if is_signed {
                    Ok(ScalarExpr::Apply {
                        op: op.into(),
                        ty: ScalarType::I32,
                        args: vec![signed(a), signed(b)],
                    })
                } else {
                    if self.cx.module.types.get(&name) == Some(&types::i32())
                        && matches!(op, "mul" | "add" | "sub" | "min" | "max")
                    {
                        let signed_op = ScalarExpr::Apply {
                            op: op.into(),
                            ty: ScalarType::I32,
                            args: vec![signed(a), signed(b)],
                        };
                        return Ok(ScalarExpr::Apply {
                            op: "to-u32".into(),
                            ty: ScalarType::I32,
                            args: vec![signed_op],
                        });
                    }
                    Ok(apply(op, a, b))
                }
            }
            Exp::Loop { params, form, body } => {
                let label = format!("loop-{}", name.0);
                let field = |index| ScalarExpr::Field {
                    tuple: Box::new(ScalarExpr::Local(label.clone())),
                    index,
                };
                let mut nested = vars.clone();
                let mut initial = Vec::new();
                let mut position = None;
                for ((p, seed), out) in params.iter().zip(&stm.pattern) {
                    if matches!(p.dec, MemInfo::MemPrim(_)) {
                        if out.name == name {
                            position = Some(initial.len());
                        }
                        nested.insert(p.name, field(initial.len()));
                        initial.push(eval(*seed)?);
                    }
                }
                let index = position.ok_or_else(|| invalid("non-scalar loop extent"))?;
                let mut scope = local.to_vec();
                scope.extend(&body.stms);
                let mut counter = None;
                let condition = match form {
                    crate::gpumem::LoopForm::For { index, bound, .. } => {
                        let i = field(initial.len());
                        nested.insert(*index, i.clone());
                        initial.push(ScalarExpr::U32(0));
                        counter = Some(apply("add", i.clone(), ScalarExpr::U32(1)));
                        apply("lt", i, eval(*bound)?)
                    }
                    crate::gpumem::LoopForm::While(c) => self.evaluate(SubExp::Var(*c), &scope, &nested)?,
                };
                let mut step = Vec::new();
                for ((p, _), r) in params.iter().zip(&body.results) {
                    if matches!(p.dec, MemInfo::MemPrim(_)) {
                        step.push(self.evaluate(r.value, &scope, &nested)?);
                    }
                }
                step.extend(counter);
                Ok(ScalarExpr::Field {
                    index,
                    tuple: Box::new(ScalarExpr::Loop {
                        name: label,
                        initial: Box::new(ScalarExpr::Tuple(initial)),
                        condition: Box::new(condition),
                        step: Box::new(ScalarExpr::Tuple(step)),
                    }),
                })
            }
            Exp::Match {
                scrutinees,
                cases,
                default,
                ..
            } => {
                let ([test], [case]) = (scrutinees.as_slice(), cases.as_slice()) else {
                    return Err(invalid("allocation size match"));
                };
                let index = stm
                    .pattern
                    .iter()
                    .position(|p| p.name == name)
                    .ok_or_else(|| invalid("match result"))?;
                let (Some(yes), Some(no)) = (case.body.results.get(index), default.results.get(index))
                else {
                    return Err(invalid("allocation size result"));
                };
                let (yes, no) = match case.pattern.as_slice() {
                    [Some(PrimValue::Bool(true))] => (yes, no),
                    [Some(PrimValue::Bool(false))] => (no, yes),
                    _ => return Err(invalid("allocation size predicate")),
                };
                let mut scope = local.to_vec();
                scope.extend(&case.body.stms);
                scope.extend(&default.stms);
                Ok(ScalarExpr::If {
                    condition: Box::new(eval(*test)?),
                    yes: Box::new(self.evaluate(yes.value, &scope, vars)?),
                    no: Box::new(self.evaluate(no.value, &scope, vars)?),
                })
            }
            Exp::BasicOp(BasicOp::BinOp(op, a, b)) => {
                let a = eval(*a)?;
                let b = eval(*b)?;
                let float_op = match op {
                    BinOp::FAdd(_) => Some("add"),
                    BinOp::FSub(_) => Some("sub"),
                    BinOp::FMul(_) => Some("mul"),
                    BinOp::FDiv(_) => Some("div"),
                    _ => None,
                };
                if let Some(op) = float_op {
                    return Ok(ScalarExpr::Apply {
                        op: op.into(),
                        ty: ScalarType::F32,
                        args: vec![a, b],
                    });
                }
                if matches!(op, BinOp::AShr(_)) {
                    let shifted = ScalarExpr::Apply {
                        op: "shr".into(),
                        ty: ScalarType::I32,
                        args: vec![signed(a), signed(b)],
                    };
                    return Ok(ScalarExpr::Apply {
                        op: "to-u32".into(),
                        ty: ScalarType::I32,
                        args: vec![shifted],
                    });
                }
                if matches!(
                    op,
                    BinOp::SQuot(..) | BinOp::SDiv(..) | BinOp::SRem(..) | BinOp::SMod(..)
                ) {
                    let name = if matches!(op, BinOp::SQuot(..) | BinOp::SDiv(..)) { "div" } else { "rem" };
                    let value = ScalarExpr::Apply {
                        op: name.into(),
                        ty: ScalarType::I32,
                        args: vec![signed(a), signed(b)],
                    };
                    return Ok(ScalarExpr::Apply {
                        op: "to-u32".into(),
                        ty: ScalarType::I32,
                        args: vec![value],
                    });
                }
                let op = match op {
                    BinOp::Add(..) => "add",
                    BinOp::Sub(..) => "sub",
                    BinOp::Mul(..) => "mul",
                    BinOp::And(_) => "and",
                    BinOp::Or(_) => "or",
                    BinOp::Xor(_) => "xor",
                    BinOp::Shl(_) => "shl",
                    BinOp::LShr(_) => "shr",
                    BinOp::UMin(_) | BinOp::SMin(_) => "min",
                    BinOp::UMax(_) | BinOp::SMax(_) => "max",
                    BinOp::UDiv(..) | BinOp::SDiv(..) | BinOp::SQuot(..) => "div",
                    BinOp::UMod(..) | BinOp::SRem(..) | BinOp::SMod(..) => "rem",
                    BinOp::UDivUp(..) | BinOp::SDivUp(..) => {
                        let q = apply("div", a.clone(), b.clone());
                        let r = apply("rem", a, b);
                        return Ok(apply("add", q, apply("min", r, ScalarExpr::U32(1))));
                    }
                    _ => return Err(invalid(format!("host extent operator {op:?}"))),
                };
                if self.cx.module.types.get(&name) == Some(&types::i32())
                    && matches!(op, "mul" | "add" | "sub" | "min" | "max")
                {
                    let signed_op = ScalarExpr::Apply {
                        op: op.into(),
                        ty: ScalarType::I32,
                        args: vec![signed(a), signed(b)],
                    };
                    return Ok(ScalarExpr::Apply {
                        op: "to-u32".into(),
                        ty: ScalarType::I32,
                        args: vec![signed_op],
                    });
                }
                Ok(apply(op, a, b))
            }
            _ => Err(invalid(format!("host extent {name:?} requires a scalar binding"))),
        }
    }
    // Keep byte counts in host address arithmetic. Narrowing the result
    // of the GPUMem allocation product to a shader word can wrap at 4 GiB.
    fn bytes(&self, x: SubExp) -> Result<Expr> {
        if let SubExp::Var(n) = x {
            for s in &self.statements {
                if let ([p], Exp::BasicOp(BasicOp::BinOp(BinOp::Mul(IntType::I64, _), a, b))) =
                    (&s.pattern[..], &s.exp)
                {
                    if p.name == n {
                        return Ok(Expr::Multiply(
                            Box::new(self.bytes(*a)?),
                            Box::new(self.bytes(*b)?),
                        ));
                    }
                }
            }
        }
        Ok(Expr::Scalar(self.scalar(x)?))
    }
    fn capacity(&self, block: VName, stride: u32) -> Result<Option<BufferLen>> {
        for &s in &self.statements {
            if let ([p], Exp::Op(op)) = (&s.pattern[..], &s.exp) {
                if p.name == block {
                    if let MemOp::Alloc { bytes, .. } = op.as_ref() {
                        let bytes = Expr::Max(
                            Box::new(self.bytes(*bytes)?),
                            Box::new(Expr::Integer(stride.into())),
                        );
                        return Ok(Some(
                            match bytes.constant().map_err(|e| invalid(e.to_string()))? {
                                Some(n) => BufferLen::Fixed { bytes: n as u64 },
                                None => BufferLen::Computed { bytes },
                            },
                        ));
                    }
                }
            }
            if let Exp::Loop { params, .. } = &s.exp {
                for ((_, seed), p) in params.iter().zip(&s.pattern) {
                    let MemInfo::MemArray { memory, shape, .. } = &p.dec else {
                        continue;
                    };
                    if memory.block != block {
                        continue;
                    }
                    // A host loop carries a handle, a device loop carries data
                    // in a fixed block large enough for every intermediate shape.
                    let dims = if control(s) {
                        self.result(*seed)?.1
                    } else {
                        self.dimensions(shape)?.into_iter().map(peak).collect()
                    };
                    return Ok(Some(length(count(&dims), stride)?));
                }
            }
        }
        Ok(None)
    }
    fn dimensions(&self, dims: &[SubExp]) -> Result<Vec<ScalarExpr>> {
        dims.iter().map(|&x| self.scalar(x)).collect()
    }
    fn result(&self, x: SubExp) -> Result<(Option<VName>, Vec<ScalarExpr>)> {
        let SubExp::Var(n) = x else {
            return Ok((None, vec![]));
        };
        for p in &self.f.params {
            if p.name == n {
                if let MemInfo::MemArray { shape, memory, .. } = &p.dec {
                    return Ok((Some(memory.block), self.dimensions(shape)?));
                }
            }
        }
        for p in self.statements.iter().flat_map(|s| &s.pattern) {
            if p.name == n {
                if let MemInfo::MemArray { shape, memory, .. } = &p.dec {
                    return Ok((Some(memory.block), self.dimensions(shape)?));
                }
            }
        }
        Ok((Some(n), vec![]))
    }
    fn dispatch(&self, stm: Option<&Statement<GpuMem>>) -> Result<(Grid, DispatchSize)> {
        let mut lanes = 1;
        let mut fixed = None;
        let mut groups = None;
        let mut elements = None;
        if let Some(s) = stm {
            for attr in &s.aux.attrs {
                if let Attr::Compound(key, args) = attr {
                    match (key.as_str(), args.as_slice()) {
                        ("lanes", [Attr::Int(n)]) => lanes = *n as u32,
                        ("grid", [Attr::Int(x), Attr::Int(y), Attr::Int(z), Attr::Int(n)]) => {
                            fixed = Some([*x as u32, *y as u32, *z as u32, *n as u32])
                        }
                        _ => {}
                    }
                }
            }
            if let Some(HostOp::SegOp(seg)) = launch(s) {
                let (level, space, reduce) = match seg {
                    SegOp::SegMap(l, s, ..) | SegOp::SegHist(l, s, ..) => (l, s, false),
                    SegOp::SegRed(l, s, ..) | SegOp::SegScan(l, s, ..) => (l, s, true),
                };
                if let SegLevel::Thread(_, Some(grid)) | SegLevel::Block(_, Some(grid)) = level {
                    let ScalarExpr::U32(n) = self.scalar(grid.block_size.0)? else {
                        return Err(invalid("dynamic workgroup size"));
                    };
                    lanes = n;
                    groups = Some(Expr::Scalar(self.scalar(grid.num_blocks.0)?));
                }
                let dims = space
                    .dimensions
                    .iter()
                    .take(space.dimensions.len().saturating_sub(usize::from(reduce)))
                    .map(|(_, x)| self.scalar(*x))
                    .collect::<Result<Vec<_>>>()?;
                elements = Some(Expr::Scalar(count(&dims)));
            }
        }
        if lanes == 0 {
            return Err(invalid("empty workgroup"));
        }
        let size = match (fixed, groups, elements) {
            (Some([x, y, z, _]), _, _) => DispatchSize::Fixed {
                x,
                y,
                z,
                explicit: true,
            },
            (_, Some(n), Some(elements)) => DispatchSize::Computed {
                elements,
                groups: [n, Expr::Integer(1), Expr::Integer(1)],
            },
            (_, None, Some(elements)) => {
                DispatchSize::linear(elements, lanes).map_err(|e| invalid(e.to_string()))?
            }
            _ => DispatchSize::Fixed {
                x: 1,
                y: 1,
                z: 1,
                explicit: true,
            },
        };
        Ok((Grid { lanes, fixed }, size))
    }
}
fn launch(stm: &Statement<GpuMem>) -> Option<&HostOp<GpuMem>> {
    let Exp::Op(op) = &stm.exp else { return None };
    match op.as_ref() {
        MemOp::Inner(inner @ (HostOp::SegOp(_) | HostOp::GpuBody(..))) => Some(inner),
        _ => None,
    }
}

impl Host<'_> {
    fn allocate(&mut self, cx: &Context, next: &mut u32) -> Result<()> {
        for &s in &self.statements {
            for p in &s.pattern {
                let key = match &p.dec {
                    MemInfo::MemArray { memory, .. } => memory.block,
                    MemInfo::MemMem(_)
                        if matches!(&s.exp,Exp::Op(op) if matches!(op.as_ref(),MemOp::Alloc{..}))
                            && cx.module.types.contains_key(&p.name) =>
                    {
                        p.name
                    }
                    MemInfo::MemPrim(_) if launch(s).is_some() || control(s) => p.name,
                    _ => continue,
                };
                if self.buffers.contains_key(&key) {
                    continue;
                }
                let logical = cx.ty(p.name, &p.dec)?;
                let elem_ty = storage_value_type(types::rectangular_axes(&logical).1);
                let Some(stride) = storage_elem_stride(&elem_ty) else {
                    return Err(invalid(format!("missing block stride for {elem_ty:?}")));
                };
                let length = match self.capacity(key, stride)? {
                    Some(length) => length,
                    None => match &p.dec {
                        MemInfo::MemArray { shape, .. } => length(count(&self.dimensions(shape)?), stride)?,
                        _ => length(ScalarExpr::U32(1), stride)?,
                    },
                };
                let binding = BindingRef::new(AUTO_STORAGE_SET, *next);
                let Some(new) = next.checked_add(1) else {
                    return Err(invalid("exhausted storage bindings"));
                };
                *next = new;
                self.buffers.insert(key, binding);
                self.scratch.push(StorageBindingDecl {
                    binding,
                    role: StorageRole::Intermediate,
                    elem_ty,
                    host: StorageHost {
                        logical_resource: format!("{}_block_{}", self.f.name, key.0),
                        length,
                        initial_contents: Default::default(),
                    },
                });
            }
        }
        Ok(())
    }
    fn prepare(&self, shader: &mut Shader, b: &mut FuncBuilder, s: &Statement<GpuMem>) -> Result<()> {
        for p in &s.pattern {
            if matches!(p.dec, MemInfo::MemMem(_)) {
                if let (Some(&binding), Some(ty)) =
                    (self.buffers.get(&p.name), self.cx.module.types.get(&p.name))
                {
                    let view_ty = types::view_array_with_size(
                        &storage_value_type(ty),
                        Type::Constructed(TypeName::SizePlaceholder, vec![]),
                        types::buffer_tag(binding),
                    );
                    shader.values.insert(p.name, b.input_view(binding, &view_ty)?);
                }
                continue;
            }
            let (key, shape) = match &p.dec {
                MemInfo::MemArray { memory, shape, .. } => (memory.block, shape.as_slice()),
                MemInfo::MemPrim(_) if launch(s).is_some() || control(s) => (p.name, &[][..]),
                _ => continue,
            };
            if !shader.values.contains_key(&key) {
                let Some(&binding) = self.buffers.get(&key) else {
                    return Err(invalid(format!("unallocated memory {key:?}")));
                };
                let logical = shader.cx.ty(p.name, &p.dec)?;
                if matches!(p.dec, MemInfo::MemArray { .. })
                    && (control(s) || matches!(s.exp, Exp::Loop { .. } | Exp::Match { .. }))
                {
                    let elem = storage_value_type(types::rectangular_axes(&logical).1);
                    let ty = types::view_array_with_size(
                        &elem,
                        Type::Constructed(TypeName::SizePlaceholder, vec![]),
                        types::buffer_tag(binding),
                    );
                    shader.values.insert(key, b.input_view(binding, &ty)?);
                    shader.bind_array(p)?;
                    continue;
                }
                let dims = shape.iter().map(|&x| shader.extent(b, x)).collect::<Result<Vec<_>>>()?;
                let n = kernel::product(b, &dims)?;
                shader.values.insert(
                    key,
                    b.storage_view(binding, types::rectangular_axes(&logical).1, n)?,
                );
            }
            shader.bind_array(p)?;
        }
        Ok(())
    }
    // A free scalar computed in the host prefix is a kernel argument.
    // Never introduce a device readback to supply one.
    fn captures(
        &mut self,
        phase: &mut Phase<'_>,
        next: &mut u32,
        stage: &str,
    ) -> Result<Vec<crate::host::ScalarTask>> {
        let mut tasks = vec![];
        let Some(kernel) = phase.dispatch else {
            return Ok(tasks);
        };
        if !matches!(launch(kernel), Some(HostOp::SegOp(_))) {
            return Ok(tasks);
        }
        let used = kernel.free_names();
        let mut local: std::collections::HashSet<_> =
            self.f.params.iter().filter(|p| matches!(p.dec, MemInfo::MemPrim(_))).map(|p| p.name).collect();
        for &s in &phase.scope.prefix {
            if std::ptr::eq(kernel, s) {
                break;
            }
            let [p] = s.pattern.as_slice() else { continue };
            if control(s)
                || !matches!(
                    s.exp,
                    Exp::BasicOp(BasicOp::BinOp(
                        BinOp::Add(..)
                            | BinOp::Sub(..)
                            | BinOp::Mul(..)
                            | BinOp::And(..)
                            | BinOp::Or(..)
                            | BinOp::Xor(..),
                        _,
                        _
                    )) | Exp::Loop { .. }
                )
                || !matches!(p.dec, MemInfo::MemPrim(PrimType::Int(IntType::I32)))
                || !s.free_names().is_subset(&local)
            {
                continue;
            }
            local.insert(p.name);
            if !used.contains(&p.name) {
                continue;
            }
            let ty = self.cx.ty(p.name, &p.dec)?;
            let value = self.scalar(SubExp::Var(p.name))?;
            let binding = self.word(next, &ty)?;
            let (value, scalar) = if ty == types::i32() {
                (signed(value), ScalarType::I32)
            } else {
                (value, ScalarType::U32)
            };
            tasks.push(crate::host::ScalarTask {
                stage: stage.into(),
                destination: binding.into(),
                offset: 0,
                value,
                ty: scalar,
                replaces_dispatch: false,
            });
            phase.scope.inputs.push(control::Input {
                name: p.name,
                memory: None,
                binding,
                ty,
            });
        }
        Ok(tasks)
    }

    fn execute(
        &self,
        shader: &mut Shader,
        b: &mut FuncBuilder,
        phase: &Phase<'_>,
        grid: &Grid,
        last: bool,
    ) -> Result<()> {
        shader.inputs(b, self.f, self.abi)?;
        shader.stms(b, &shader.cx.module.program.constants)?;
        for input in &phase.scope.inputs {
            let value = if let Some(memory) = &input.memory {
                let ty = types::view_array_with_size(
                    &storage_value_type(&input.ty),
                    Type::Constructed(TypeName::SizePlaceholder, vec![]),
                    types::buffer_tag(input.binding),
                );
                let view = b.input_view(input.binding, &ty)?;
                shader.values.insert(memory.block, view);
                shader.arrays.insert(input.name, memory.clone());
                view
            } else {
                let view = b.storage_view(input.binding, &input.ty, ValueRef::u32(1))?;
                b.read_element(view, ValueRef::u32(0), &input.ty)?
            };
            shader.values.insert(input.name, value);
        }
        // Dispatch boundaries transport a block separately from the
        // offset and strides needed to index the view in that block.
        let mut live = std::collections::HashSet::new();
        for input in &phase.scope.inputs {
            if let Some(memory) = &input.memory {
                live.extend(memory.lmad.free_names());
            }
        }
        for (x, _, _) in &phase.stores {
            if let SubExp::Var(n) = x {
                live.insert(*n);
            }
        }
        if last {
            for r in self.results()? {
                if let SubExp::Var(n) = r.value {
                    if !self
                        .f
                        .body
                        .stms
                        .iter()
                        .any(|stmt| control(stmt) && stmt.pattern.iter().any(|p| p.name == n))
                    {
                        live.insert(n);
                    }
                }
            }
        }
        let mut prefix = phase.scope.prefix.clone();
        if let Some(s) = phase.dispatch {
            if !prefix.iter().any(|p| std::ptr::eq(*p, s)) {
                prefix.push(s);
            }
        }
        let mut code = Vec::new();
        for &s in prefix.iter().rev() {
            let current = phase.dispatch.is_some_and(|stmt| std::ptr::eq(stmt, s));
            if matches!(s.pattern.as_slice(),[p] if phase.scope.inputs.iter().any(|x|x.name==p.name)) {
                continue;
            }
            let referenced = s.pattern.iter().any(|p| live.contains(&p.name));
            if !current && !referenced && !(phase.dispatch.is_none() && s.pattern.is_empty()) {
                continue;
            }
            if current || (launch(s).is_none() && !control(s)) {
                if !matches!(&s.exp, Exp::Op(op) if matches!(op.as_ref(), MemOp::Alloc { .. })) {
                    live.extend(s.free_names());
                }
            }
            for p in &s.pattern {
                if let MemInfo::MemArray { memory, .. } = &p.dec {
                    live.extend(memory.lmad.free_names());
                }
            }
            code.push((s, current));
        }
        for (s, current) in code.into_iter().rev() {
            self.prepare(shader, b, s)?;
            if !current && launch(s).is_none() && !control(s) {
                shader.statement(b, s)?;
                continue;
            }
            if current {
                let Some(op) = launch(s) else {
                    return Err(invalid("expected dispatch"));
                };
                match op {
                    HostOp::SegOp(seg) => shader.segment(b, seg, &s.pattern, Some(grid), &s.aux.attrs)?,
                    HostOp::GpuBody(_, body) => {
                        let mut run = |b: &mut FuncBuilder| -> Result<()> {
                            let values = shader.body(b, body)?;
                            if values.len() != s.pattern.len() {
                                return Err(invalid("GPU body result arity"));
                            }
                            for (p, value) in s.pattern.iter().zip(values) {
                                if let MemInfo::MemPrim(_) = p.dec {
                                    shader.store(b, shader.var(p.name)?, ValueRef::u32(0), value)?;
                                }
                            }
                            Ok(())
                        };
                        if grid.lanes == 1 && grid.fixed.is_none() {
                            run(b)?;
                        } else {
                            let (id, _) = grid.range(b)?;
                            let leader =
                                b.binary(BinaryOperator::Equal, id, ValueRef::u32(0), &types::bool_type())?;
                            b.guard_if(leader, run)?;
                        }
                    }
                    _ => return Err(invalid("non-dispatch host operation")),
                }
            }
            for p in &s.pattern {
                if matches!(p.dec, MemInfo::MemPrim(_)) && live.contains(&p.name) && !current {
                    let ty = shader.cx.ty(p.name, &p.dec)?;
                    let v = b.read_element(shader.var(p.name)?, ValueRef::u32(0), &ty)?;
                    shader.values.insert(p.name, v);
                }
            }
        }
        for (x, binding, ty) in &phase.stores {
            let v = shader.value(b, *x)?;
            let view = b.storage_view(*binding, ty, ValueRef::u32(1))?;
            let (id, _) = grid.range(b)?;
            let leader = b.binary(BinaryOperator::Equal, id, ValueRef::u32(0), &types::bool_type())?;
            b.guard_if(leader, |b| shader.store(b, view, ValueRef::u32(0), v))?;
        }
        if last {
            let results = self.results()?;
            for (r, o) in results.iter().zip(&self.abi.outputs) {
                let (key, dims) = self.result(r.value)?;
                if !dims.is_empty() {
                    continue;
                }
                if let Some(name) = key {
                    if self.f.body.stms.iter().any(|s| {
                        (launch(s).is_some() || control(s)) && s.pattern.iter().any(|p| p.name == name)
                    }) {
                        continue;
                    }
                }
                let value = shader.value(b, r.value)?;
                let view = b.storage_view(o.binding, &o.ty, ValueRef::u32(1))?;
                let (id, _) = grid.range(b)?;
                let leader = b.binary(BinaryOperator::Equal, id, ValueRef::u32(0), &types::bool_type())?;
                b.guard_if(leader, |b| shader.store(b, view, ValueRef::u32(0), value))?;
            }
        }
        Ok(())
    }
    fn results(&self) -> Result<&[crate::gpumem::SubExpRes]> {
        let results = &self.f.body.results;
        let Some(start) = results.len().checked_sub(self.abi.outputs.len()) else {
            return Err(invalid("compute result arity"));
        };
        Ok(&results[start..])
    }
}

pub(super) fn compute(
    cx: &Context,
    f: &FunDef<GpuMem>,
    abi: &EntryInterface,
    publisher: &mut ModulePublisher,
    ids: &mut IdSource<EntryId>,
    next: &mut u32,
) -> Result<()> {
    let mut statements = vec![];
    control::collect(&f.body, &mut statements);
    let mut host = Host {
        cx,
        statements,
        abi,
        f,
        buffers: Default::default(),
        scratch: vec![],
    };
    let mut outputs = vec![];
    for (p, input) in abi.params.iter().zip(&abi.inputs) {
        if let Some(binding) = input.storage_binding() {
            let (key, _) = host.result(SubExp::Var(p.0))?;
            if let Some(key) = key {
                host.buffers.insert(key, binding);
            }
        }
    }
    let start = f.body.results.len().checked_sub(abi.outputs.len());
    let Some(start) = start else {
        return Err(invalid("entry result arity"));
    };
    for (r, o) in f.body.results[start..].iter().zip(&abi.outputs) {
        if let SubExp::Var(n) = r.value {
            if !types::rectangular_axes(&o.ty).0.is_empty() {
                continue;
            }
            host.buffers.insert(n, o.binding);
        }
    }
    // Reserve all device-produced scalar bindings before looking up any
    // shapes. A result view can have a different live size from its allocation.
    for s in host.statements.clone() {
        if !control(s) && launch(s).is_none() {
            continue;
        }
        for (i, out) in s.pattern.iter().enumerate() {
            if !matches!(out.dec, MemInfo::MemPrim(_)) {
                continue;
            }
            let binding = if let Some(&binding) = host.buffers.get(&out.name) {
                binding
            } else {
                let binding = host.word(next, &cx.ty(out.name, &out.dec)?)?;
                host.buffers.insert(out.name, binding);
                binding
            };
            if let Exp::Loop { params, .. } = &s.exp {
                host.buffers.insert(params[i].0.name, binding);
            }
        }
    }
    for (r, o) in f.body.results[start..].iter().zip(&abi.outputs) {
        let (key, dims) = host.result(r.value)?;
        if let Some(n) = key {
            host.buffers.insert(n, o.binding);
        }
        let Some(source) = cx.module.metadata.outputs.get(o.source) else {
            return Err(invalid("source output metadata"));
        };
        let mut entry = output(o, source, dims)?;
        if let Some(block) = key.filter(|_| !o.input_backed && !types::rectangular_axes(&o.ty).0.is_empty())
        {
            let elem = storage_value_type(types::rectangular_axes(&o.ty).1);
            let stride = storage_elem_stride(&elem).ok_or_else(|| invalid("output stride"))?;
            if let Some(capacity) = host.capacity(block, stride)? {
                entry.host.length = Some(capacity);
            }
        }
        outputs.push(entry);
    }
    host.allocate(cx, next)?;
    let mut schedule = Schedule::default();
    schedule.body(&mut host, next, &f.body, Scope::default())?;
    if schedule.phases.len() == 1
        && schedule.phases[0].dispatch.is_none()
        && !outputs.is_empty()
        && abi.outputs.iter().all(|o| o.input_backed)
    {
        publisher.add_host_views(&abi.owner, &abi.inputs, outputs)?;
        return Ok(());
    }
    let mut checks = Vec::new();
    for s in &f.body.stms {
        if let Exp::BasicOp(BasicOp::Assert(condition, _)) = &s.exp {
            let flag = host.scalar(*condition)?;
            if matches!(flag, ScalarExpr::Bool(false)) {
                return Err(invalid("negative array length"));
            }
            checks.push(ScalarExpr::Apply {
                op: "checked-size".into(),
                ty: ScalarType::I32,
                args: vec![ScalarExpr::If {
                    condition: Box::new(flag),
                    yes: Box::new(ScalarExpr::I32(0)),
                    no: Box::new(ScalarExpr::I32(-1)),
                }],
            });
        }
    }
    let mut phases = vec![];
    let num_phases = schedule.phases.len();
    for (ordinal, phase) in schedule.phases.iter_mut().enumerate() {
        let last = ordinal + 1 == num_phases;
        let name = if matches!(abi.stage, Stage::Empty) {
            f.name.clone()
        } else if last {
            format!("{}_compute", f.name)
        } else {
            format!("{}_stage_{ordinal}", f.name)
        };
        let (grid, dispatch_size) = host.dispatch(phase.dispatch)?;
        let mut b = builder(abi);
        let mut shader = Shader::new(cx);
        let mut tasks = vec![];
        if f.attrs.contains(&Attr::Name("host".into())) {
            let ([r], [o]) = (host.results()?, &abi.outputs[..]) else {
                return Err(invalid("host scalar result"));
            };
            let x = host.scalar(r.value)?;
            let (value, ty) = if o.ty == types::i32() {
                (signed(x), ScalarType::I32)
            } else if o.ty == types::bool_type() {
                (x, ScalarType::Bool)
            } else if o.ty == types::f32() {
                (x, ScalarType::F32)
            } else {
                (x, ScalarType::U32)
            };
            tasks.push(crate::host::ScalarTask {
                stage: name.clone(),
                destination: o.binding.into(),
                offset: 0,
                value,
                ty,
                replaces_dispatch: true,
            });
        } else {
            tasks = host.captures(phase, next, &name)?;
            host.execute(&mut shader, &mut b, phase, &grid, last)?;
        }
        let local_size = (grid.lanes, 1, 1);
        let entry = finish(
            b,
            abi,
            ids.next_id(),
            name.clone(),
            ExecutionModel::Compute { local_size },
            if last { std::mem::take(&mut outputs) } else { vec![] },
            host.scratch.clone(),
        )?;
        let stage = ComputeStage {
            entry_point: name,
            owner: abi.owner.clone(),
            workgroup_size: local_size,
            dispatch_size,
            checks: std::mem::take(&mut checks),
            dependencies: vec![],
            uses: Default::default(),
        };
        phases.push((stage, entry, tasks));
    }
    // A merge can pass a memory block straight to another merge. Such
    // bindings are live on the host even when no shader accesses them.
    let mut sources = Vec::new();
    for branch in &schedule.branches {
        branch.condition.sources(&mut sources);
        sources.extend(branch.outputs.iter().flatten());
    }
    for region in &schedule.loops {
        region.control.expression().sources(&mut sources);
        if let crate::host::DispatchLoopControl::Counted { index, .. } = &region.control {
            sources.push(index);
        }
        for carry in &region.carried {
            sources.push(&carry.binding);
            sources.extend(carry.initial.bindings());
            sources.extend(carry.next.bindings());
        }
    }
    let mut published = crate::LookupSet::default();
    for (_, entry, _) in &phases {
        published.extend(entry.storage_bindings.iter().map(|s| s.binding));
    }
    if let Some((_, entry, _)) = phases.last_mut() {
        entry.storage_bindings.extend(host.scratch.into_iter().filter(|s| {
            !published.contains(&s.binding)
                && sources.iter().any(|&source| *source == ScalarSource::from(s.binding))
        }));
    }
    publisher.add_dispatch_schedule(phases, schedule.loops, schedule.branches, vec![])?;
    Ok(())
}
