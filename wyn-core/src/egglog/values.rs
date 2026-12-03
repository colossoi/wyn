//! Emit the scheduled members of a region and read its return value.
use super::destinations::Representation;
use super::extract::{invalid, Decode};
use super::region::Event;
use super::OptimizeError;
use crate::builtins::{catalog, Purity};
use crate::flow::ControlHeader;
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, PlaceId, Terminator, ValueRef};
use crate::types::{self, Type, TypeName};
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
    Delivered(Destination),
}

impl Output {
    fn deliver(self, to: Destination, builder: &mut FuncBuilder) -> Result<Self, OptimizeError> {
        match (self, to) {
            (_, Destination::Discard) => Ok(Self::Delivered(to)),
            (Self::Value(_), Destination::Virtual) => Ok(self),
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
) -> Result<Option<ValueRef>, OptimizeError> {
    let output = Values {
        actual,
        src,
        builder,
        params,
        values: LookupMap::default(),
        results: LookupMap::default(),
    }
    .region(body, actual)?;
    match output {
        Some(Output::Value(value)) => Ok(Some(value)),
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
                let Destination::Buffer(output) = to else {
                    return Err(OptimizeError::Unsupported(
                        "map without an array output destination",
                    ));
                };
                let ("Lambda", [_, binders, body]) = src.app(*callback)? else {
                    return Err(invalid("map function"));
                };
                let [binder] = src.vector(*binders)? else {
                    return Err(invalid("unary map"));
                };
                let ("Bind", [sym, ty]) = src.app(*binder)? else {
                    return Err(invalid("map element binder"));
                };
                // The entry dispatches exactly one invocation per element of the fixed-length view.
                src.pure_result(*body)?;
                let elem_ty = src.ty(*ty)?;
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
                let input = self.value(*input)?;
                let source = self.builder.new_place(elem_ty.clone());
                self.builder.push_void_inst(InstKind::ViewIndex {
                    view: input,
                    index,
                    result: source,
                })?;
                let elem =
                    self.builder.push_inst(InstKind::Load { place: source }, elem_ty.clone())?.into();
                let target = self.builder.new_place(elem_ty);
                self.builder.push_void_inst(InstKind::ViewIndex {
                    view: output,
                    index,
                    result: target,
                })?;
                let params = [(src.symbol(*sym)?, elem)].into_iter().collect();
                lower_region(src, *body, self.builder, params, Destination::Place(target))?;
                Ok(Some(Output::Delivered(to)))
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
                    self.builder.terminate(Terminator::Branch {
                        target: merge,
                        args: match value {
                            Some(Output::Value(v)) => vec![v],
                            _ => vec![],
                        },
                    })?;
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

    fn value(&mut self, id: TermId) -> Result<ValueRef, OptimizeError> {
        if let Some(value) = self.values.get(&id) {
            return Ok(*value);
        }
        let src = self.src;
        let (inst, ty) = match src.app(id)? {
            ("Result", [site, slot]) => {
                let Some(Output::Value(value)) = self.results.get(&(*site, src.usize(*slot)?)) else {
                    return Err(invalid("scheduled event result"));
                };
                return Ok(*value);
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
