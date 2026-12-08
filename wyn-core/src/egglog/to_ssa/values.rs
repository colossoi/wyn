//! Scalar expressions and storage operations shared by entry and lane bodies.
use crate::builtins::catalog;
use crate::egglog::extract::{event_number, invalid, Decode};
use crate::egglog::region::Event;
use crate::egglog::OptimizeError;
use crate::flow::ControlHeader;
use crate::op::{BinaryOperator, OpTag, UnaryOperator};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::layout::storage_value_type;
use crate::ssa::types::{ConstantValue, InstKind, PlaceId, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{LookupMap, SymbolId};
use egglog_engine::{ast::Literal, Term, TermId};

pub(in crate::egglog) fn lower_region(
    src: &Decode<'_>,
    region: TermId,
    builder: &mut FuncBuilder,
    locals: &LookupMap<SymbolId, ValueRef>,
) -> Result<ValueRef, OptimizeError> {
    ScalarScope::new(locals.clone()).region(src, region, builder)
}

#[derive(Clone, Default)]
pub(super) struct ScalarScope {
    pub(super) locals: LookupMap<SymbolId, ValueRef>,
    pub(super) results: LookupMap<i64, ValueRef>,
    pub(super) events: LookupMap<TermId, Event>,
    calls: Vec<TermId>,
}

impl ScalarScope {
    pub(super) fn new(locals: LookupMap<SymbolId, ValueRef>) -> Self {
        Self {
            locals,
            ..Self::default()
        }
    }
    pub(super) fn value(
        &self,
        src: &Decode<'_>,
        id: TermId,
        b: &mut FuncBuilder,
    ) -> Result<ValueRef, OptimizeError> {
        scalar_value(src, id, b, &self.locals, &self.results)
    }
    fn region(
        &mut self,
        src: &Decode<'_>,
        region: TermId,
        builder: &mut FuncBuilder,
    ) -> Result<ValueRef, OptimizeError> {
        let schedule = src.schedule(region)?;
        for &event in &schedule.events {
            let site = event_number(src.dag, event.id)?;
            let value =
                match src.physical.reused_partials.get(&site).and_then(|before| self.results.get(before)) {
                    Some(&value) => value,
                    None => self.event(src, event, builder)?,
                };
            self.results.insert(site, value);
        }
        scalar_value(src, schedule.result, builder, &self.locals, &self.results)
    }

    pub(super) fn event(
        &mut self,
        src: &Decode<'_>,
        event: Event,
        b: &mut FuncBuilder,
    ) -> Result<ValueRef, OptimizeError> {
        self.events.insert(event.id, event);
        let [ty] = src.vector(event.types)? else {
            return Err(OptimizeError::Unsupported("scalar event arity"));
        };
        let mut ty = src.ty(*ty)?;
        let args = src
            .vector(event.args)?
            .iter()
            .map(|arg| scalar_value(src, *arg, b, &self.locals, &self.results))
            .collect::<Result<Vec<_>, _>>()?;
        let tag = match (src.app(event.op)?, args.as_slice()) {
            (("ApplyBinary", [op]), [_, _]) => {
                let ("Binary", [name]) = src.app(*op)? else {
                    return Err(invalid("binary operator"));
                };
                OpTag::BinOp(
                    BinaryOperator::try_from(src.text(*name)?).map_err(|_| invalid("binary operator"))?,
                )
            }
            (("Call", [callee]), _) => {
                if let ("Var", [symbol, _]) = src.app(*callee)? {
                    if self.calls.contains(symbol) {
                        return Err(OptimizeError::Unsupported("recursive shader call"));
                    }
                    let (params, body) = callback_body(src, *callee)?;
                    if params.len() != args.len() {
                        return Err(OptimizeError::Unsupported("partial or over-applied helper"));
                    }
                    let mut calls = self.calls.clone();
                    calls.push(*symbol);
                    return ScalarScope {
                        locals: params.into_iter().map(|(symbol, _)| symbol).zip(args).collect(),
                        results: LookupMap::default(),
                        calls,
                        events: LookupMap::default(),
                    }
                    .region(src, body, b);
                }
                let ("Builtin", [_, id, overload]) = src.app(*callee)? else {
                    return Err(OptimizeError::Unsupported("scalar call target"));
                };
                let Some(def) = catalog().defs().get(src.usize(*id)?) else {
                    return Err(invalid("builtin"));
                };
                let known = catalog().known();
                if (def.id == known.array_with || def.id == known.array_with_in_place) && args.len() == 3 {
                    ty = b.func().value_ref_type(args[0]);
                }
                if def.id == known.scratch_annotation {
                    if let [base] = args.as_slice() {
                        if b.func()
                            .value_ref_type(*base)
                            .array_variant()
                            .is_some_and(types::is_array_variant_composite)
                        {
                            return Ok(*base);
                        }
                    }
                }
                if def.id == known.slice {
                    if let [base, ValueRef::Const(ConstantValue::I32(start)), ValueRef::Const(ConstantValue::I32(end))] =
                        args.as_slice()
                    {
                        let a = b.func().value_ref_type(*base);
                        if a.array_rank() == Some(1)
                            && a.array_variant().is_some_and(types::is_array_variant_view)
                            && *start >= 0
                            && *end >= *start
                        {
                            let n = (*end - *start) as u32;
                            let element = a.elem_type().ok_or_else(|| invalid("slice element"))?;
                            let buffer = a.array_storage().ok_or_else(|| invalid("slice storage"))?.region;
                            let ty = types::view_array_with_size(
                                element,
                                Type::Constructed(TypeName::Size(n as usize), vec![]),
                                buffer.clone(),
                            );
                            return Ok(b
                                .push_evaluation(
                                    InstKind::Op {
                                        tag: OpTag::StorageView(crate::op::PureViewSource::Inherited),
                                        operands: vec![
                                            ValueRef::Const(ConstantValue::U32(*start as u32)),
                                            ValueRef::Const(ConstantValue::U32(n)),
                                            *base,
                                        ],
                                    },
                                    ty,
                                    src.spans.get(&event.id).copied(),
                                )?
                                .into());
                        }
                    }
                }
                OpTag::Intrinsic {
                    id: def.id,
                    overload_idx: src.usize(*overload)?,
                }
            }
            (("Screma" | "ApplyWrites", _), []) => {
                return super::compute::local_traversal(
                    src,
                    self,
                    b,
                    event.op,
                    event_number(src.dag, event.id)?,
                    &ty,
                )
            }
            (("IndexAt", []), [array, index]) => return read_item(b, *array, *index, &ty),
            (("ConvertTo", [_]), [value]) => return integer_cast(b, *value, &ty),
            (("Choose", [yes, no]), [cond]) => {
                let Some(header) = b.current_block() else {
                    return Err(invalid("branch header"));
                };
                let then_target = b.create_block();
                let else_target = b.create_block();
                let merge = b.create_block();

                b.set_control_header(header, ControlHeader::Selection { merge });
                b.terminate(Terminator::CondBranch {
                    cond: *cond,
                    then_target,
                    then_args: vec![],
                    else_target,
                    else_args: vec![],
                })?;
                let mut branches = Vec::new();
                for (block, region) in [(then_target, *yes), (else_target, *no)] {
                    b.switch_to_block(block)?;
                    let value = self.clone().region(src, region, b)?;
                    branches.push(b.func().value_ref_type(value));
                    b.terminate(Terminator::Branch {
                        target: merge,
                        args: vec![value],
                    })?;
                }
                if branches[0] == branches[1] {
                    ty = branches.swap_remove(0);
                }
                let result = b.add_block_param(merge, ty).into();
                b.switch_to_block(merge)?;
                return Ok(result);
            }
            (("ForRange", [acc, index, body]), [init, bound]) => {
                let (symbol, ty) = src.binder(*index)?;
                return self.scalar_loop(
                    src,
                    b,
                    *acc,
                    *init,
                    *body,
                    LoopCondition::Bound(symbol, ty, *bound),
                );
            }
            (("WhileLoop", [acc, condition, body]), [init]) => {
                return self.scalar_loop(src, b, *acc, *init, *body, LoopCondition::Region(*condition));
            }
            ((op, _), _) => {
                return Err(OptimizeError::Output(format!(
                    "unsupported scalar region operation {op}"
                )))
            }
        };
        Ok(b.push_evaluation(
            InstKind::Op { tag, operands: args },
            ty,
            src.spans.get(&event.id).copied(),
        )?
        .into())
    }

    fn scalar_loop(
        &mut self,
        src: &Decode<'_>,
        b: &mut FuncBuilder,
        binder: TermId,
        init: ValueRef,
        body: TermId,
        condition: LoopCondition,
    ) -> Result<ValueRef, OptimizeError> {
        let header = b.create_block();
        let active = b.create_block();
        let continuing = b.create_block();
        let merge = b.create_block();
        let (acc, mut ty) = src.binder(binder)?;
        let init_ty = b.func().value_ref_type(init);
        if let (
            Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields),
            Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), initial),
            Some(indices),
        ) = (
            &mut ty,
            &init_ty,
            src.physical.loop_carry_fields.get(&(body, binder)),
        ) {
            // A field can inherit a width from another carry (for example in a swap).
            // Keep only closed chains whose initial widths agree at every back edge.
            let mut stable = vec![None; fields.len()];
            for &(i, j) in indices {
                if let (Some(left), Some(right)) = (initial.get(i), initial.get(j)) {
                    if left.elem_type() == fields[i].elem_type()
                        && left.elem_type() == right.elem_type()
                        && left.array_rank() == Some(1)
                        && left.array_size() == right.array_size()
                    {
                        stable[i] = crate::egglog::collections::fixed_collection_size(left);
                    }
                }
            }
            loop {
                let mut changed = false;
                for &(i, j) in indices {
                    if stable.get(j).copied().flatten().is_none() && stable[i].take().is_some() {
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            for (i, size) in stable.into_iter().enumerate() {
                if let (Some(n), Some(elem)) = (size, initial[i].elem_type()) {
                    fields[i] = if initial[i].array_variant().is_some_and(types::is_array_variant_composite)
                    {
                        initial[i].clone()
                    } else {
                        types::sized_array(n, elem.clone())
                    };
                }
            }
        }
        let ty = if init_ty.array_variant().is_some_and(types::is_array_variant_composite)
            && init_ty.elem_type() == ty.elem_type()
            && src.physical.loop_carry_domains.contains(&(body, binder))
        {
            init_ty.clone()
        } else {
            ty
        };
        let init = if matches!(&ty, Type::Constructed(TypeName::Tuple(_), _))
            && init_ty != ty
            && src.physical.loop_carry_fields.contains_key(&(body, binder))
        {
            storage_cast(b, init, &ty)?
        } else {
            init
        };
        let state = b.add_block_param(header, ty).into();
        let mut scope = self.clone();
        scope.locals.insert(acc, state);
        let mut initial = vec![init];
        let index = if let LoopCondition::Bound(symbol, ty, _) = &condition {
            if ty != &types::i32() {
                return Err(OptimizeError::Unsupported("non-i32 scalar range index"));
            }
            let value = b.add_block_param(header, ty.clone()).into();
            scope.locals.insert(*symbol, value);
            initial.push(ValueRef::Const(ConstantValue::I32(0)));
            Some(value)
        } else {
            None
        };
        b.terminate(Terminator::Branch {
            target: header,
            args: initial,
        })?;
        b.switch_to_block(header)?;
        b.set_control_header(
            header,
            ControlHeader::Loop {
                merge,
                continue_block: continuing,
            },
        );
        let cond = match (condition, index) {
            (LoopCondition::Bound(_, _, bound), Some(i)) => b
                .push_inst(
                    InstKind::Op {
                        tag: OpTag::BinOp(BinaryOperator::Less),
                        operands: vec![i, bound],
                    },
                    types::bool_type(),
                )?
                .into(),
            (LoopCondition::Region(region), None) => {
                let cond = scope.region(src, region, b)?;
                // The condition dominates the loop exit, including on a zero-trip loop.
                self.results.clone_from(&scope.results);
                cond
            }
            _ => return Err(invalid("scalar loop condition")),
        };
        b.terminate(Terminator::CondBranch {
            cond,
            then_target: active,
            then_args: vec![],
            else_target: merge,
            else_args: vec![],
        })?;
        b.switch_to_block(active)?;
        let next = scope.region(src, body, b)?;
        b.terminate(Terminator::Branch {
            target: continuing,
            args: vec![],
        })?;
        b.switch_to_block(continuing)?;
        let mut back = vec![next];
        if let Some(i) = index {
            back.push(
                b.push_inst(
                    InstKind::Op {
                        tag: OpTag::BinOp(BinaryOperator::Add),
                        operands: vec![i, ValueRef::Const(ConstantValue::I32(1))],
                    },
                    types::i32(),
                )?
                .into(),
            );
        }
        b.terminate(Terminator::Branch {
            target: header,
            args: back,
        })?;
        b.switch_to_block(merge)?;
        Ok(state)
    }
}

enum LoopCondition {
    Bound(SymbolId, Type, ValueRef),
    Region(TermId),
}

fn scalar_value(
    src: &Decode<'_>,
    id: TermId,
    builder: &mut FuncBuilder,
    locals: &LookupMap<SymbolId, ValueRef>,
    results: &LookupMap<i64, ValueRef>,
) -> Result<ValueRef, OptimizeError> {
    let (inst, ty) = match src.app(id)? {
        ("Param", [sym, _]) => {
            let Some(&value) = locals.get(&src.symbol(*sym)?) else {
                return Err(invalid("bound value"));
            };
            return Ok(value);
        }
        ("Result", [site, slot]) if src.number(*slot)? == 0 => {
            let Some(&value) = results.get(&event_number(src.dag, *site)?) else {
                return Err(invalid("scheduled scalar result"));
            };
            return Ok(value);
        }
        ("If", [c, a, b]) => {
            let cond = scalar_value(src, *c, builder, locals, results)?;
            let yes = scalar_value(src, *a, builder, locals, results)?;
            let no = scalar_value(src, *b, builder, locals, results)?;
            (
                InstKind::select(no, yes, cond),
                builder.func().value_ref_type(yes),
            )
        }
        ("TupleProj", [ty, tuple, i]) => {
            let base = scalar_value(src, *tuple, builder, locals, results)?;
            let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) =
                builder.func().value_ref_type(base)
            else {
                return project_field(builder, base, src.u32(*i)?, &src.ty(*ty)?);
            };
            let i = src.u32(*i)?;
            let Some(ty) = fields.get(i as usize) else {
                return Err(invalid("product field index"));
            };
            return project_field(builder, base, i, ty);
        }
        ("Intrinsic", [ty, id, overload, args]) => {
            let Some(def) = catalog().defs().get(src.usize(*id)?) else {
                return Err(invalid("scalar intrinsic"));
            };
            let operands: Vec<_> = src
                .vector(*args)?
                .iter()
                .map(|id| scalar_value(src, *id, builder, locals, results))
                .collect::<Result<_, _>>()?;
            let known = catalog().known();
            if def.id == known.scratch_annotation {
                if let [base] = operands.as_slice() {
                    if builder
                        .func()
                        .value_ref_type(*base)
                        .array_variant()
                        .is_some_and(types::is_array_variant_composite)
                    {
                        return Ok(*base);
                    }
                }
            }
            let ty = if (def.id == known.array_with || def.id == known.array_with_in_place)
                && operands.len() == 3
            {
                builder.func().value_ref_type(operands[0])
            } else {
                src.ty(*ty)?
            };
            (
                InstKind::Op {
                    tag: OpTag::Intrinsic {
                        id: def.id,
                        overload_idx: src.usize(*overload)?,
                    },
                    operands,
                },
                ty,
            )
        }
        ("I32", [n]) => {
            return Ok(ValueRef::Const(ConstantValue::I32(
                i32::try_from(src.number(*n)?).map_err(|_| invalid("i32 literal"))?,
            )));
        }
        ("IntLit", [ty, n]) if src.ty(*ty)? == Type::Constructed(TypeName::UInt(32), vec![]) => {
            let n = src.text(*n)?.parse().map_err(|_| invalid("u32 literal"))?;
            return Ok(ValueRef::Const(ConstantValue::U32(n)));
        }
        ("IntLit", [ty, text]) => {
            let ty = src.ty(*ty)?;
            let text = src.text(*text)?.to_owned();
            let tag = match ty {
                Type::Constructed(TypeName::Int(_), _) => OpTag::Int(text),
                Type::Constructed(TypeName::UInt(_), _) => OpTag::Uint(text),
                _ => return Err(invalid("integer literal type")),
            };
            (
                InstKind::Op {
                    tag,
                    operands: vec![],
                },
                ty,
            )
        }
        ("BoolLit", [b]) => {
            let Term::Lit(Literal::Bool(b)) = src.dag.get(*b) else {
                return Err(invalid("bool literal"));
            };
            return Ok(ValueRef::Const(ConstantValue::Bool(*b)));
        }
        ("F32", [n]) => {
            return Ok(ValueRef::Const(ConstantValue::from_f32(f32::from_bits(
                src.u32(*n)?,
            ))));
        }
        ("FloatLit", [ty, bits]) => {
            let value = f32::from_bits(src.u32(*bits)?);
            (
                InstKind::Op {
                    tag: OpTag::Float(value.to_string()),
                    operands: vec![],
                },
                src.ty(*ty)?,
            )
        }
        (op @ ("Eq" | "Add" | "Sub" | "Mul"), [ty, a, b]) => (
            InstKind::Op {
                tag: OpTag::BinOp(match op {
                    "Eq" => BinaryOperator::Equal,
                    "Add" => BinaryOperator::Add,
                    "Sub" => BinaryOperator::Subtract,
                    _ => BinaryOperator::Multiply,
                }),
                operands: vec![
                    scalar_value(src, *a, builder, locals, results)?,
                    scalar_value(src, *b, builder, locals, results)?,
                ],
            },
            src.ty(*ty)?,
        ),
        ("BinaryValue", [ty, op, a, b]) => {
            let ("Binary", [name]) = src.app(*op)? else {
                return Err(invalid("binary operator"));
            };
            let op = BinaryOperator::try_from(src.text(*name)?).map_err(|_| invalid("binary operator"))?;
            (
                InstKind::Op {
                    tag: OpTag::BinOp(op),
                    operands: vec![
                        scalar_value(src, *a, builder, locals, results)?,
                        scalar_value(src, *b, builder, locals, results)?,
                    ],
                },
                src.ty(*ty)?,
            )
        }
        ("UnaryValue", [ty, op, a]) => {
            let ("Unary", [name]) = src.app(*op)? else {
                return Err(invalid("unary operator"));
            };
            let op = UnaryOperator::try_from(src.text(*name)?).map_err(|_| invalid("unary operator"))?;
            (
                InstKind::Op {
                    tag: OpTag::UnaryOp(op),
                    operands: vec![scalar_value(src, *a, builder, locals, results)?],
                },
                src.ty(*ty)?,
            )
        }
        ("Tuple", [ty, fields]) => {
            let operands: Vec<_> = src
                .vector(*fields)?
                .iter()
                .map(|v| scalar_value(src, *v, builder, locals, results))
                .collect::<Result<_, _>>()?;
            let mut ty = src.ty(*ty)?;
            if let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) = &mut ty {
                *fields = operands.iter().map(|v| builder.func().value_ref_type(*v)).collect();
            }
            (
                InstKind::Op {
                    tag: OpTag::Tuple,
                    operands,
                },
                ty,
            )
        }
        ("ArrayLit", [ty, fields]) => {
            let values = src
                .vector(*fields)?
                .iter()
                .map(|v| scalar_value(src, *v, builder, locals, results))
                .collect::<Result<Vec<_>, _>>()?;
            let ty = src.ty(*ty)?;
            let element = values
                .first()
                .map(|v| builder.func().value_ref_type(*v))
                .or_else(|| ty.elem_type().cloned())
                .ok_or_else(|| invalid("literal element"))?;
            (
                InstKind::Op {
                    tag: OpTag::ArrayLit,
                    operands: values,
                },
                types::sized_array(src.vector(*fields)?.len(), element),
            )
        }
        ("RangeValue", [ty, args]) => {
            let args = src
                .vector(*args)?
                .iter()
                .map(|v| scalar_value(src, *v, builder, locals, results))
                .collect::<Result<Vec<_>, _>>()?;
            (
                InstKind::Op {
                    tag: OpTag::ArrayRange {
                        has_step: args.len() == 3,
                    },
                    operands: args,
                },
                src.ty(*ty)?,
            )
        }
        ("VecLit", [ty, fields]) => {
            let operands = src
                .vector(*fields)?
                .iter()
                .map(|v| scalar_value(src, *v, builder, locals, results))
                .collect::<Result<_, _>>()?;
            (
                InstKind::Op {
                    tag: OpTag::Vector,
                    operands,
                },
                src.ty(*ty)?,
            )
        }
        _ => {
            return Err(OptimizeError::Unsupported(
                "scalar expression in an extracted region",
            ))
        }
    };
    Ok(builder.push_inst_with_span(inst, ty, src.spans.get(&id).copied())?.into())
}

pub(super) fn element_place(
    builder: &mut FuncBuilder,
    view: ValueRef,
    index: ValueRef,
) -> Result<PlaceId, OptimizeError> {
    let element = builder
        .func()
        .value_ref_type(view)
        .elem_type()
        .cloned()
        .ok_or_else(|| invalid("storage view element"))?;
    let result = builder.new_place(element);
    builder.push_void_inst(InstKind::ViewIndex { view, index, result })?;
    Ok(result)
}
pub(super) fn read_element(
    builder: &mut FuncBuilder,
    view: ValueRef,
    index: ValueRef,
    logical: &Type,
) -> Result<ValueRef, OptimizeError> {
    let place = element_place(builder, view, index)?;
    let ty = builder.place_elem_ty(place).clone();
    let value = builder.push_inst(InstKind::Load { place }, ty)?.into();
    storage_cast(builder, value, logical)
}
pub(super) fn callback_body(
    src: &Decode<'_>,
    callback: TermId,
) -> Result<(Vec<(SymbolId, Type)>, TermId), OptimizeError> {
    match src.app(callback)? {
        ("Var", [sym, _]) => {
            let Some(&definition) = src.definitions.get(sym) else {
                return Err(invalid("callback definition"));
            };
            src.function_body(definition)
        }
        ("Lambda", [_, binders, body]) => Ok((
            src.vector(*binders)?.iter().map(|b| src.binder(*b)).collect::<Result<Vec<_>, _>>()?,
            *body,
        )),
        _ => Err(invalid("collection callback")),
    }
}

pub(super) fn store(
    builder: &mut FuncBuilder,
    place: PlaceId,
    value: ValueRef,
) -> Result<(), OptimizeError> {
    let ty = builder.place_elem_ty(place).clone();
    let value = storage_cast(builder, value, &ty)?;
    builder.push_void_inst(InstKind::Store { place, value })?;
    Ok(())
}

pub(super) fn storage_cast(
    builder: &mut FuncBuilder,
    value: ValueRef,
    target: &Type,
) -> Result<ValueRef, OptimizeError> {
    let ty = builder.func().value_ref_type(value);
    if &ty == target || (target.is_array() && ty == storage_value_type(target)) {
        return Ok(value);
    }
    if let (Type::Constructed(TypeName::Tuple(_), fields), Type::Constructed(TypeName::Tuple(_), targets)) =
        (&ty, target)
    {
        if fields.len() != targets.len() {
            return Err(invalid("tuple storage arity"));
        }
        let mut values = Vec::new();
        for (i, (from, to)) in fields.iter().zip(targets).enumerate() {
            let field = project_field(builder, value, i as u32, from)?;
            values.push(storage_cast(builder, field, to)?);
        }
        return Ok(builder
            .push_inst(
                InstKind::Op {
                    tag: OpTag::Tuple,
                    operands: values,
                },
                target.clone(),
            )?
            .into());
    }
    if target.array_variant().is_some_and(types::is_array_variant_composite)
        && ty
            .array_variant()
            .is_some_and(|v| types::is_array_variant_virtual(v) || types::is_array_variant_view(v))
        && ty.array_size() == target.array_size()
    {
        if let Some(n) = crate::egglog::collections::fixed_collection_size(target) {
            let elem = crate::egglog::collections::collection_element(target)
                .ok_or_else(|| invalid("materialized array element"))?;
            let dst = builder.new_place(target.clone());
            builder.push_void_inst(InstKind::Alloca { result: dst })?;
            let n = u32::try_from(n).map_err(|_| invalid("materialized array length"))?;
            if n != 0 {
                serial_range(builder, ValueRef::Const(ConstantValue::U32(n)), |b, i| {
                    let item = read_item(b, value, i, &elem)?;
                    let p = b.new_place(elem.clone());
                    b.push_void_inst(InstKind::PlaceIndex {
                        place: dst,
                        index: i,
                        result: p,
                    })?;
                    store(b, p, item)
                })?;
            }
            return Ok(builder.push_inst(InstKind::Load { place: dst }, target.clone())?.into());
        }
    }
    let bool_ty = types::bool_type();
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let zero = ValueRef::Const(ConstantValue::U32(0));
    if ty == bool_ty && *target == uint {
        return Ok(builder
            .push_inst(
                InstKind::select(zero, ValueRef::Const(ConstantValue::U32(1)), value),
                uint,
            )?
            .into());
    }
    if ty == uint && *target == bool_ty {
        return Ok(builder
            .push_inst(
                InstKind::Op {
                    tag: OpTag::BinOp(BinaryOperator::NotEqual),
                    operands: vec![value, zero],
                },
                bool_ty,
            )?
            .into());
    }
    Err(OptimizeError::Output(format!(
        "cannot convert storage value {ty} to {target}"
    )))
}

pub(super) fn serial_range(
    builder: &mut FuncBuilder,
    length: ValueRef,
    emit: impl FnOnce(&mut FuncBuilder, ValueRef) -> Result<(), OptimizeError>,
) -> Result<(), OptimizeError> {
    let zero = ValueRef::Const(ConstantValue::U32(0));
    let one = ValueRef::Const(ConstantValue::U32(1));
    index_range(builder, length, zero, one, emit)
}

pub(super) fn index_range(
    builder: &mut FuncBuilder,
    length: ValueRef,
    first: ValueRef,
    stride: ValueRef,
    emit: impl FnOnce(&mut FuncBuilder, ValueRef) -> Result<(), OptimizeError>,
) -> Result<(), OptimizeError> {
    if length == ValueRef::Const(ConstantValue::U32(0)) {
        return Ok(());
    }
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let header = builder.create_block();
    let body = builder.create_block();
    let continuing = builder.create_block();
    let end = builder.create_block();
    let index = builder.add_block_param(header, uint.clone()).into();
    builder.terminate(Terminator::Branch {
        target: header,
        args: vec![first],
    })?;
    builder.switch_to_block(header)?;
    builder.set_control_header(
        header,
        ControlHeader::Loop {
            merge: end,
            continue_block: continuing,
        },
    );
    let cond = builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::BinOp(BinaryOperator::Less),
                operands: vec![index, length],
            },
            types::bool_type(),
        )?
        .into();
    builder.terminate(Terminator::CondBranch {
        cond,
        then_target: body,
        then_args: vec![],
        else_target: end,
        else_args: vec![],
    })?;
    builder.switch_to_block(body)?;
    emit(builder, index)?;
    builder.terminate(Terminator::Branch {
        target: continuing,
        args: vec![],
    })?;
    builder.switch_to_block(continuing)?;
    let next = builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::BinOp(BinaryOperator::Add),
                operands: vec![index, stride],
            },
            uint,
        )?
        .into();
    builder.terminate(Terminator::Branch {
        target: header,
        args: vec![next],
    })?;
    builder.switch_to_block(end)?;
    Ok(())
}

pub(super) fn guard_if(
    builder: &mut FuncBuilder,
    cond: ValueRef,
    emit: impl FnOnce(&mut FuncBuilder) -> Result<(), OptimizeError>,
) -> Result<(), OptimizeError> {
    let header = builder.current_block().ok_or_else(|| invalid("indexed update block"))?;
    let update = builder.create_block();
    let done = builder.create_block();
    builder.set_control_header(header, ControlHeader::Selection { merge: done });
    builder.terminate(Terminator::CondBranch {
        cond,
        then_target: update,
        then_args: vec![],
        else_target: done,
        else_args: vec![],
    })?;
    builder.switch_to_block(update)?;
    emit(builder)?;
    builder.terminate(Terminator::Branch {
        target: done,
        args: vec![],
    })?;
    builder.switch_to_block(done)?;
    Ok(())
}

pub(super) fn integer_cast(
    builder: &mut FuncBuilder,
    value: ValueRef,
    ty: &Type,
) -> Result<ValueRef, OptimizeError> {
    let actual = builder.func().value_ref_type(value);
    if &actual == ty {
        return Ok(value);
    }
    match (value, ty) {
        (ValueRef::Const(ConstantValue::I32(n)), Type::Constructed(TypeName::UInt(32), _)) => {
            return Ok(ValueRef::Const(ConstantValue::U32(n as u32)));
        }
        (ValueRef::Const(ConstantValue::U32(n)), Type::Constructed(TypeName::Int(32), _)) => {
            return Ok(ValueRef::Const(ConstantValue::I32(n as i32)));
        }
        _ => {}
    }
    let (Type::Constructed(from, _), Type::Constructed(to, _)) = (&actual, ty) else {
        return Err(invalid("integer conversion"));
    };
    let id = catalog().conversion(to, from).ok_or_else(|| invalid("integer conversion"))?;
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::Intrinsic { id, overload_idx: 0 },
                operands: vec![value],
            },
            ty.clone(),
        )?
        .into())
}

pub(super) fn project_field(
    builder: &mut FuncBuilder,
    value: ValueRef,
    index: u32,
    ty: &Type,
) -> Result<ValueRef, OptimizeError> {
    // Keep layout metadata attached to the original field of a constructed product.
    let func = builder.func();
    if let Some(def) = value.as_ssa().and_then(|v| func.inst_of_value(v)) {
        if let InstKind::Op {
            tag: OpTag::Tuple,
            operands,
        } = &func.insts[def].data
        {
            if let Some(&field) = operands.get(index as usize) {
                if &func.value_ref_type(field) == ty {
                    return Ok(field);
                }
            }
        }
    }
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::Project { index },
                operands: vec![value],
            },
            ty.clone(),
        )?
        .into())
}

pub(super) fn array_length(builder: &mut FuncBuilder, value: ValueRef) -> Result<ValueRef, OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    if let Some(length) = builder.recorded_length(value) {
        return integer_cast(builder, length, &uint);
    }
    let ty = builder.func().value_ref_type(value);
    if ty.array_variant().is_some_and(types::is_array_variant_bounded) {
        let len = project_field(builder, value, 1, &types::i32())?;
        return integer_cast(builder, len, &uint);
    }
    if let Some(fields) = types::as_soa_tuple(&ty) {
        let field = project_field(builder, value, 0, &fields[0])?;
        return array_length(builder, field);
    }
    if ty.array_variant().is_some_and(types::is_array_variant_virtual) {
        let Some(element) = ty.elem_type() else {
            return Err(invalid("range element"));
        };
        let len = builder.push_inst(
            InstKind::Op {
                tag: OpTag::Project { index: 2 },
                operands: vec![value],
            },
            element.clone(),
        )?;
        return integer_cast(builder, len.into(), &uint);
    }
    if ty.array_variant().is_some_and(types::is_array_variant_view) {
        return Ok(builder
            .push_inst(
                InstKind::Op {
                    tag: OpTag::StorageViewLen,
                    operands: vec![value],
                },
                uint,
            )?
            .into());
    }
    if matches!(
        ty.array_variant(),
        Some(Type::Constructed(TypeName::ArrayVariantComposite, _))
    ) {
        let len = builder.push_inst(
            InstKind::Op {
                tag: OpTag::Intrinsic {
                    id: catalog().known().length,
                    overload_idx: 0,
                },
                operands: vec![value],
            },
            types::i32(),
        )?;
        return integer_cast(builder, len.into(), &uint);
    }
    Err(invalid("collection length"))
}

pub(super) fn binary(
    builder: &mut FuncBuilder,
    op: BinaryOperator,
    left: ValueRef,
    right: ValueRef,
    ty: &Type,
) -> Result<ValueRef, OptimizeError> {
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::BinOp(op),
                operands: vec![left, right],
            },
            ty.clone(),
        )?
        .into())
}
pub(super) fn read_item(
    b: &mut FuncBuilder,
    value: ValueRef,
    index: ValueRef,
    ty: &Type,
) -> Result<ValueRef, OptimizeError> {
    let array = b.func().value_ref_type(value);
    if let Some(fields) = types::as_soa_tuple(&array) {
        let Type::Constructed(TypeName::Tuple(_), items) = ty else {
            return Err(invalid("zipped row"));
        };
        let mut values = Vec::new();
        for (i, (field, item)) in fields.iter().zip(items).enumerate() {
            let xs = project_field(b, value, i as u32, field)?;
            values.push(read_item(b, xs, index, item)?);
        }
        return Ok(b
            .push_inst(
                InstKind::Op {
                    tag: OpTag::Tuple,
                    operands: values,
                },
                ty.clone(),
            )?
            .into());
    }
    if array.array_variant().is_some_and(types::is_array_variant_view) {
        return read_element(b, value, index, ty);
    }
    let ty = if ty.is_array() && array.array_variant().is_some_and(types::is_array_variant_composite) {
        array.elem_type().filter(|elem| elem.is_array()).unwrap_or(ty)
    } else {
        ty
    };
    let index = if array.array_variant().is_some_and(types::is_array_variant_virtual) {
        integer_cast(b, index, ty)?
    } else {
        index
    };
    Ok(b.push_inst(
        InstKind::Op {
            tag: OpTag::Index,
            operands: vec![value, index],
        },
        ty.clone(),
    )?
    .into())
}
