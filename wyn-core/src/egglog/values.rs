//! Emit the scheduled members of a region and read its return value.
use super::extract::{invalid, Decode};
use super::region::Event;
use super::OptimizeError;
use crate::builtins::{catalog, Purity};
use crate::flow::ControlHeader;
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, Terminator, ValueRef};
use crate::{types, LookupMap, SymbolId};
use egglog_engine::{ast::Literal, Term, TermId};

pub(super) fn lower_region(
    src: &Decode<'_>,
    body: TermId,
    builder: &mut FuncBuilder,
    params: LookupMap<SymbolId, ValueRef>,
) -> Result<Option<ValueRef>, OptimizeError> {
    Values {
        src,
        builder,
        params,
        values: LookupMap::default(),
        results: LookupMap::default(),
    }
    .region(body)
}

/// Pure expressions have a dominance-scoped cache. Event results belong to one activation.
struct Values<'a, 'dag> {
    src: &'a Decode<'dag>,
    builder: &'a mut FuncBuilder,
    params: LookupMap<SymbolId, ValueRef>,
    values: LookupMap<TermId, ValueRef>,
    results: LookupMap<(TermId, usize), ValueRef>,
}

impl Values<'_, '_> {
    fn region(&mut self, id: TermId) -> Result<Option<ValueRef>, OptimizeError> {
        let schedule = self.src.schedule(id)?;
        if schedule.captures.iter().any(|key| !self.results.contains_key(key)) {
            return Err(invalid("event result in enclosing activation"));
        }
        for event in &schedule.events {
            let value = self.event(*event)?;
            if let Some(value) = value {
                if self.results.insert((event.id, 0), value).is_some() {
                    return Err(invalid("distinct event site"));
                }
            }
        }
        let result = if matches!(self.src.app(schedule.result)?, ("UnitLit", [])) {
            None
        } else {
            Some(self.value(schedule.result)?)
        };
        for event in schedule.events {
            self.results.remove(&(event.id, 0));
        }
        Ok(result)
    }

    fn event(&mut self, event: Event) -> Result<Option<ValueRef>, OptimizeError> {
        let src = self.src;
        let args = src.vector(event.args)?;
        let types = src.vector(event.types)?;
        match (src.app(event.op)?, args) {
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
                    [ty] => Some(self.builder.add_block_param(merge, src.ty(*ty)?).into()),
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
                    let value = self.region(arm)?;
                    if value.is_some() != result.is_some() {
                        return Err(invalid("arm result arity"));
                    }
                    self.builder.terminate(Terminator::Branch {
                        target: merge,
                        args: value.into_iter().collect(),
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
                    [ty] => Ok(Some(self.builder.push_inst(inst, src.ty(*ty)?)?.into())),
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
                let Some(value) = self.results.get(&(*site, src.usize(*slot)?)) else {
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
            _ => return Err(OptimizeError::Unsupported("SSA value expression")),
        };
        let value = self.builder.push_inst(inst, ty)?.into();
        self.values.insert(id, value);
        Ok(value)
    }
}
