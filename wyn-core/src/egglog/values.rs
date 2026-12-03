//! Emit the scheduled members of a region and read its return value.
use super::destinations::{Representation, Traversal};
use super::extract::{invalid, Decode};
use super::region::Event;
use super::OptimizeError;
use crate::builtins::{catalog, Purity};
use crate::flow::ControlHeader;
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, PlaceId, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{LookupMap, SymbolId};
use egglog_engine::{ast::Literal, Term, TermId};

/// Actual output of one invocation in this SSA function.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Destination {
    Virtual,
    Place(PlaceId),
    Buffer(ValueRef),
    Discard,
}

#[derive(Clone, Copy)]
enum Output {
    Value(ValueRef),
    PrivateArray(PlaceId),
    Delivered(Destination),
}

impl Output {
    fn value(self, builder: &mut FuncBuilder) -> Result<ValueRef, OptimizeError> {
        match self {
            Self::Value(value) => Ok(value),
            Self::PrivateArray(place) => Ok(builder
                .push_inst(InstKind::Load { place }, builder.place_elem_ty(place).clone())?
                .into()),
            Self::Delivered(_) => Err(invalid("virtual result")),
        }
    }

    fn deliver(self, to: Destination, builder: &mut FuncBuilder) -> Result<Self, OptimizeError> {
        match (self, to) {
            (_, Destination::Discard) => Ok(Self::Delivered(to)),
            (Self::Value(_) | Self::PrivateArray(_), Destination::Virtual) => Ok(self),
            (Self::Value(value), Destination::Place(place)) => {
                builder.push_void_inst(InstKind::Store { place, value })?;
                Ok(Self::Delivered(to))
            }
            (Self::Value(_), Destination::Buffer(_)) => {
                Err(OptimizeError::Unsupported("scalar delivered to array buffer"))
            }
            (Self::Delivered(previous), _) if previous == to => Ok(self),
            _ => Err(invalid("matching forwarded destination")),
        }
    }
}

pub(super) fn lower_region(
    src: &Decode<'_>,
    body: TermId,
    builder: &mut FuncBuilder,
    params: LookupMap<SymbolId, ValueRef>,
    actual: Destination,
    traversal: Option<Traversal>,
) -> Result<Option<ValueRef>, OptimizeError> {
    let output = Values {
        traversal,
        actual,
        src,
        builder,
        params,
        values: LookupMap::default(),
        results: LookupMap::default(),
    }
    .region(body, actual)?;
    match output {
        Some(output @ (Output::Value(_) | Output::PrivateArray(_))) => Ok(Some(output.value(builder)?)),
        Some(Output::Delivered(_)) => Ok(None),
        None if matches!(actual, Destination::Place(_) | Destination::Buffer(_)) => {
            Err(invalid("value for output place"))
        }
        None => Ok(None),
    }
}

/// Pure expressions have a dominance-scoped cache. Event results belong to one activation.
struct Values<'a, 'dag> {
    src: &'a Decode<'dag>,
    traversal: Option<Traversal>,
    actual: Destination,
    builder: &'a mut FuncBuilder,
    params: LookupMap<SymbolId, ValueRef>,
    values: LookupMap<TermId, ValueRef>,
    results: LookupMap<(TermId, usize), Output>,
}

impl Values<'_, '_> {
    fn region(&mut self, id: TermId, to: Destination) -> Result<Option<Output>, OptimizeError> {
        let schedule = self.src.schedule(id)?;
        if schedule.captures.iter().any(|key| !self.results.contains_key(key)) {
            return Err(invalid("event result in enclosing activation"));
        }
        for event in &schedule.events {
            let target = match self.src.vector(event.types)? {
                [] => Destination::Discard,
                [_] => match self.src.output_dest(event.id, 0)? {
                    Representation::Virtual => Destination::Virtual,
                    Representation::OutputParameter(0) => self.actual,
                    Representation::Discard => Destination::Discard,
                    _ => {
                        return Err(OptimizeError::Unsupported(
                            "event destination outside the current ABI",
                        ))
                    }
                },
                _ => return Err(OptimizeError::Unsupported("multi-result event")),
            };
            let value = self.event(*event, target)?;
            if let Some(value) = value {
                if self.results.insert((event.id, 0), value).is_some() {
                    return Err(invalid("distinct event site"));
                }
            }
        }
        let result = match self.src.app(schedule.result)? {
            ("UnitLit", []) => None,
            ("Result", [site, slot]) => {
                let Some(output) = self.results.get(&(*site, self.src.usize(*slot)?)) else {
                    return Err(invalid("scheduled region result"));
                };
                Some(output.deliver(to, self.builder)?)
            }
            _ if to == Destination::Discard => Some(Output::Delivered(to)),
            _ => Some(Output::Value(self.value(schedule.result)?).deliver(to, self.builder)?),
        };
        for event in schedule.events {
            self.results.remove(&(event.id, 0));
        }
        Ok(result)
    }

    fn event(&mut self, event: Event, to: Destination) -> Result<Option<Output>, OptimizeError> {
        let src = self.src;
        let args = src.vector(event.args)?;
        let types = src.vector(event.types)?;
        match (src.app(event.op)?, args) {
            (("Map", [callback]), [input]) => {
                let [ty] = types else {
                    return Err(invalid("map output type"));
                };
                Ok(Some(self.map(*callback, *input, *ty, to)?))
            }
            (("Choose", [yes, no]), [cond]) => {
                let cond = self.value(*cond)?;
                let Some(header) = self.builder.current_block() else {
                    return Err(invalid("conditional header"));
                };
                let a = self.builder.create_block();
                let b = self.builder.create_block();
                let merge = self.builder.create_block();
                let result = match types {
                    [] => None,
                    [ty] if to == Destination::Virtual => Some(Output::Value(
                        self.builder.add_block_param(merge, src.ty(*ty)?).into(),
                    )),
                    [_] => Some(Output::Delivered(to)),
                    _ => return Err(OptimizeError::Unsupported("multi-result conditional")),
                };
                self.builder.set_control_header(header, ControlHeader::Selection { merge });
                self.builder.terminate(Terminator::CondBranch {
                    cond,
                    then_target: a,
                    then_args: vec![],
                    else_target: b,
                    else_args: vec![],
                })?;
                // Values emitted in one arm do not dominate its sibling or the merge.
                let dominating = std::mem::take(&mut self.values);
                for (block, arm) in [(a, *yes), (b, *no)] {
                    self.builder.switch_to_block(block)?;
                    let value = self.region(arm, to)?;
                    if value.is_some() != result.is_some() {
                        return Err(invalid("arm result arity"));
                    }
                    let args = match value {
                        Some(output @ (Output::Value(_) | Output::PrivateArray(_))) => {
                            vec![output.value(self.builder)?]
                        }
                        _ => vec![],
                    };
                    self.builder.terminate(Terminator::Branch { target: merge, args })?;
                    self.values.clear();
                }
                self.values = dominating;
                self.builder.switch_to_block(merge)?;
                Ok(result)
            }
            (("Call", [callee]), _) => {
                let ("Builtin", [_, id, overload]) = src.app(*callee)? else {
                    return Err(OptimizeError::Unsupported("event call target"));
                };
                let Some(def) = catalog().defs().get(src.usize(*id)?) else {
                    return Err(invalid("builtin"));
                };
                let overload_idx = src.usize(*overload)?;
                if def.overloads().get(overload_idx).is_none() {
                    return Err(invalid("builtin overload"));
                }
                // Current SSA retains effectful intrinsics. Other partial operations require
                // lowering with the source trap/termination behavior before they can be emitted.
                if def.raw.purity != Purity::Effectful {
                    return Err(OptimizeError::Unsupported("partial intrinsic event"));
                }
                let operands = args.iter().map(|id| self.value(*id)).collect::<Result<_, _>>()?;
                let inst = InstKind::Op {
                    tag: OpTag::Intrinsic {
                        id: def.id,
                        overload_idx,
                    },
                    operands,
                };
                match types {
                    [] => {
                        self.builder.push_void_inst(inst)?;
                        Ok(None)
                    }
                    [ty] => {
                        let value = self.builder.push_inst(inst, src.ty(*ty)?)?.into();
                        Ok(Some(Output::Value(value).deliver(to, self.builder)?))
                    }
                    _ => Err(OptimizeError::Unsupported("multi-result intrinsic")),
                }
            }
            _ => Err(OptimizeError::Unsupported("SSA event operation")),
        }
    }

    fn map(
        &mut self,
        callback: TermId,
        input: TermId,
        array_type: TermId,
        to: Destination,
    ) -> Result<Output, OptimizeError> {
        let src = self.src;
        let ("Lambda", [_, binders, body]) = src.app(callback)? else {
            return Err(invalid("map function"));
        };
        let [binder] = src.vector(*binders)? else {
            return Err(invalid("unary map"));
        };
        let ("Bind", [sym, ty]) = src.app(*binder)? else {
            return Err(invalid("map element binder"));
        };
        src.pure_result(*body)?;
        let symbol = src.symbol(*sym)?;
        let element = src.ty(*ty)?;
        let array = src.ty(array_type)?;
        let Some(Type::Constructed(TypeName::Size(n), _)) = array.array_size() else {
            return Err(invalid("fixed map extent"));
        };
        let length = u32::try_from(*n).map_err(|_| invalid("map extent"))?;
        let private = match src.app(input)? {
            ("Result", [id, slot]) => match self.results.get(&(*id, src.usize(*slot)?)) {
                Some(Output::PrivateArray(place)) => Some(*place),
                _ => None,
            },
            _ => None,
        };
        let input = match private {
            Some(place) => ArrayPlace::Local(place),
            None => ArrayPlace::Value(self.value(input)?),
        };
        let (output, result) = match (to, self.traversal) {
            (Destination::Buffer(view), _) => (ArrayPlace::Value(view), Output::Delivered(to)),
            (Destination::Virtual, Some(Traversal::SerialRange)) => {
                let place = self.builder.new_place(types::sized_array(*n, element.clone()));
                self.builder.push_void_inst(InstKind::Alloca { result: place })?;
                (ArrayPlace::Local(place), Output::PrivateArray(place))
            }
            _ => return Err(OptimizeError::Unsupported("map destination for this traversal")),
        };
        let emit = |builder: &mut FuncBuilder, index| {
            let value = input.read(builder, index, &element)?;
            let target = output.at(builder, index, &element)?;
            let params = [(symbol, value)].into_iter().collect();
            lower_region(src, *body, builder, params, Destination::Place(target), None)?;
            Ok(())
        };
        match self.traversal {
            Some(Traversal::InvocationX) => {
                let index = self
                    .builder
                    .push_inst(
                        InstKind::Op {
                            tag: OpTag::Intrinsic {
                                id: catalog().known().thread_id,
                                overload_idx: 0,
                            },
                            operands: vec![],
                        },
                        Type::Constructed(TypeName::UInt(32), vec![]),
                    )?
                    .into();
                emit(self.builder, index)?;
            }
            Some(Traversal::SerialRange) => serial_range(self.builder, length, emit)?,
            None => return Err(invalid("scheduled map traversal")),
        }
        Ok(result)
    }

    fn value(&mut self, id: TermId) -> Result<ValueRef, OptimizeError> {
        if let Some(value) = self.values.get(&id) {
            return Ok(*value);
        }
        let src = self.src;
        let (inst, ty) = match src.app(id)? {
            ("Result", [site, slot]) => {
                let Some(output) = self.results.get(&(*site, src.usize(*slot)?)) else {
                    return Err(invalid("scheduled event result"));
                };
                return output.value(self.builder);
            }
            ("Param", [sym, _]) => {
                let Some(value) = self.params.get(&src.symbol(*sym)?) else {
                    return Err(invalid("bound parameter"));
                };
                return Ok(*value);
            }
            ("I32", [n]) => {
                return Ok(ValueRef::Const(ConstantValue::I32(
                    i32::try_from(src.number(*n)?).map_err(|_| invalid("i32 literal"))?,
                )))
            }
            ("BoolLit", [b]) => {
                let Term::Lit(Literal::Bool(b)) = src.0.get(*b) else {
                    return Err(invalid("bool literal"));
                };
                return Ok(ValueRef::Const(ConstantValue::Bool(*b)));
            }
            ("F32", [n]) => {
                return Ok(ValueRef::Const(ConstantValue::from_f32(f32::from_bits(
                    src.u32(*n)?,
                ))))
            }
            (op @ ("Eq" | "Add" | "Sub" | "Mul"), [ty, a, b]) => (
                InstKind::Op {
                    tag: OpTag::BinOp(match op {
                        "Eq" => BinaryOperator::Equal,
                        "Add" => BinaryOperator::Add,
                        "Sub" => BinaryOperator::Subtract,
                        _ => BinaryOperator::Multiply,
                    }),
                    operands: vec![self.value(*a)?, self.value(*b)?],
                },
                src.ty(*ty)?,
            ),
            ("Intrinsic", [ty, id, overload, args]) => {
                let Some(def) = catalog().defs().get(src.usize(*id)?) else {
                    return Err(invalid("builtin"));
                };
                let overload_idx = src.usize(*overload)?;
                if !def.is_speculatable(overload_idx) {
                    return Err(OptimizeError::Unsupported("non-speculatable vertex intrinsic"));
                }
                let operands =
                    src.vector(*args)?.iter().map(|v| self.value(*v)).collect::<Result<_, _>>()?;
                (
                    InstKind::Op {
                        tag: OpTag::Intrinsic {
                            id: def.id,
                            overload_idx,
                        },
                        operands,
                    },
                    src.ty(*ty)?,
                )
            }
            ("If", [cond, yes, no]) if src.app(*yes)?.0 == "F32" && src.app(*no)?.0 == "F32" => (
                InstKind::select(self.value(*no)?, self.value(*yes)?, self.value(*cond)?),
                types::f32(),
            ),
            ("VecLit", [ty, fields]) => {
                let operands =
                    src.vector(*fields)?.iter().map(|v| self.value(*v)).collect::<Result<_, _>>()?;
                (
                    InstKind::Op {
                        tag: OpTag::Vector,
                        operands,
                    },
                    src.ty(*ty)?,
                )
            }
            ("TupleProj", [_, tuple, index]) => {
                let ("Tuple", [_, fields]) = src.app(*tuple)? else {
                    return Err(invalid("vertex tuple"));
                };
                let index = src.usize(*index)?;
                let fields = src.vector(*fields)?;
                let Some(selected) = fields.get(index) else {
                    return Err(invalid("vertex tuple field"));
                };
                // The current vertex ABI packages position with unit. Only unit fields can be discarded.
                for (i, &field) in fields.iter().enumerate() {
                    if i != index && src.app(field)?.0 != "UnitLit" {
                        return Err(OptimizeError::Unsupported("discarded vertex tuple field"));
                    }
                }
                return self.value(*selected);
            }
            (head, _) => {
                return Err(OptimizeError::Output(format!(
                    "unsupported SSA value expression {head}"
                )))
            }
        };
        let value = self.builder.push_inst(inst, ty)?.into();
        self.values.insert(id, value);
        Ok(value)
    }
}

#[derive(Clone, Copy)]
enum ArrayPlace {
    Value(ValueRef),
    Local(PlaceId),
}

impl ArrayPlace {
    fn read(
        self,
        builder: &mut FuncBuilder,
        index: ValueRef,
        element: &Type,
    ) -> Result<ValueRef, OptimizeError> {
        if let Self::Value(value @ ValueRef::Ssa(id)) = self {
            if builder.func().value_type(id).array_variant().is_some_and(types::is_array_variant_composite)
            {
                return Ok(builder
                    .push_inst(
                        InstKind::Op {
                            tag: OpTag::Index,
                            operands: vec![value, index],
                        },
                        element.clone(),
                    )?
                    .into());
            }
        }
        let place = self.at(builder, index, element)?;
        Ok(builder.push_inst(InstKind::Load { place }, element.clone())?.into())
    }

    fn at(
        self,
        builder: &mut FuncBuilder,
        index: ValueRef,
        element: &Type,
    ) -> Result<PlaceId, OptimizeError> {
        let result = builder.new_place(element.clone());
        builder.push_void_inst(match self {
            Self::Value(view) => InstKind::ViewIndex { view, index, result },
            Self::Local(place) => InstKind::PlaceIndex { place, index, result },
        })?;
        Ok(result)
    }
}

fn serial_range(
    builder: &mut FuncBuilder,
    length: u32,
    emit: impl FnOnce(&mut FuncBuilder, ValueRef) -> Result<(), OptimizeError>,
) -> Result<(), OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let header = builder.create_block();
    let body = builder.create_block();
    let continuing = builder.create_block();
    let end = builder.create_block();
    let index = builder.add_block_param(header, uint.clone()).into();
    let literal = |n| ValueRef::Const(ConstantValue::U32(n));
    builder.terminate(Terminator::Branch {
        target: header,
        args: vec![literal(0)],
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
                operands: vec![index, literal(length)],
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
                operands: vec![index, literal(1)],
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
