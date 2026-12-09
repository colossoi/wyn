//! Translate a selected scalar region to the host program, preserving its event order.
use super::*;
use crate::egglog::region::Event;
use crate::op::BinaryOperator;
use crate::SymbolId;

type Scalar = (ScalarExpr, ScalarType);

pub(super) fn binary_name(op: BinaryOperator) -> Result<&'static str, OptimizeError> {
    Ok(match op {
        BinaryOperator::Add => "add",
        BinaryOperator::Subtract => "sub",
        BinaryOperator::Multiply => "mul",
        BinaryOperator::Divide => "div",
        BinaryOperator::Remainder => "rem",
        BinaryOperator::Equal => "eq",
        BinaryOperator::NotEqual => "ne",
        BinaryOperator::Less => "lt",
        BinaryOperator::LessEqual => "le",
        BinaryOperator::Greater => "gt",
        BinaryOperator::GreaterEqual => "ge",
        BinaryOperator::BitwiseAnd | BinaryOperator::LogicalAnd => "and",
        BinaryOperator::BitwiseOr | BinaryOperator::LogicalOr => "or",
        BinaryOperator::BitwiseXor => "xor",
        BinaryOperator::ShiftLeft => "shl",
        BinaryOperator::ShiftRight => "shr",
        _ => return Err(invalid("host scalar arithmetic")),
    })
}

pub(super) fn lower(
    src: &Decode<'_>,
    events: &[Event],
    result: TermId,
    params: &[(SymbolId, Type)],
    inputs: &[EntryInput],
) -> Result<Scalar, OptimizeError> {
    Region {
        src,
        params,
        inputs,
        arguments: Default::default(),
        results: Default::default(),
    }
    .lower_events(events, result)
}

#[derive(Clone)]
struct Region<'a, 'src> {
    src: &'a Decode<'src>,
    params: &'a [(SymbolId, Type)],
    inputs: &'a [EntryInput],
    arguments: LookupMap<SymbolId, Scalar>,
    results: LookupMap<TermId, Scalar>,
}

impl Region<'_, '_> {
    fn lower(self, id: TermId) -> Result<Scalar, OptimizeError> {
        let schedule = self.src.schedule(id)?;
        self.lower_events(&schedule.events, schedule.result)
    }

    fn lower_events(mut self, events: &[Event], result: TermId) -> Result<Scalar, OptimizeError> {
        let mut bindings = Vec::with_capacity(events.len());
        for event in events {
            let args = self.src.vector(event.args)?;
            let [ty] = self.src.vector(event.types)? else {
                return Err(invalid("host control result count"));
            };
            let ty = extent::scalar(&self.src.ty(*ty)?)?;
            let site = format!("event-{}", event_number(self.src.dag, event.id)?);
            let value = match (self.src.app(event.op)?, args) {
                (("ApplyBinary", [op]), [a, b]) => self.binary(binary_operator(self.src, *op)?, *a, *b)?.0,
                (("ConvertTo", [target]), [value]) => {
                    convert(self.value(*value)?, extent::scalar(&self.src.ty(*target)?)?)?
                }
                (("Call", [callee]), args) => match self.src.app(*callee)? {
                    ("Builtin", [_, id, _]) => self.intrinsic(self.src.usize(*id)?, args, ty)?,
                    ("Var", [_, _]) => {
                        let (formals, body) = self.src.callback_body(*callee)?;
                        let mut child = self.clone();
                        child.arguments.clear();
                        child.results.clear();
                        for ((formal, _), &argument) in formals.into_iter().zip(args) {
                            child.arguments.insert(formal, self.value(argument)?);
                        }
                        child.lower(body)?.0
                    }
                    _ => return Err(invalid("host callee")),
                },
                (("Choose", [yes, no]), [cond]) => ScalarExpr::If {
                    condition: Box::new(self.value(*cond)?.0),
                    yes: Box::new(self.clone().lower(*yes)?.0),
                    no: Box::new(self.clone().lower(*no)?.0),
                },
                (("WhileLoop", [acc, cond, body]), [init]) => {
                    let initial = self.value(*init)?.0;
                    let (acc, _) = self.src.binder(*acc)?;
                    let name = format!("{site}-acc");
                    let mut inner = self.clone();
                    inner.arguments.insert(acc, (ScalarExpr::Local(name.clone()), ty));
                    ScalarExpr::Loop {
                        name,
                        initial: Box::new(initial),
                        condition: Box::new(inner.clone().lower(*cond)?.0),
                        step: Box::new(inner.lower(*body)?.0),
                    }
                }
                (("ForRange", [acc, index, body]), [init, bound]) => {
                    let init = self.value(*init)?.0;
                    let (bound, index_type) = self.value(*bound)?;
                    let (acc, _) = self.src.binder(*acc)?;
                    let (index, _) = self.src.binder(*index)?;
                    if index_type != ScalarType::I32 {
                        return Err(invalid("host loop index"));
                    }
                    let name = format!("{site}-state");
                    let field = |index| ScalarExpr::Field {
                        tuple: Box::new(ScalarExpr::Local(name.clone())),
                        index,
                    };
                    let position = field(1);
                    let mut inner = self.clone();
                    inner.arguments.insert(acc, (field(0), ty));
                    inner.arguments.insert(index, (position.clone(), index_type));
                    let step = ScalarExpr::Tuple(vec![
                        inner.lower(*body)?.0,
                        apply("add", index_type, vec![position.clone(), ScalarExpr::I32(1)]),
                    ]);
                    ScalarExpr::Field {
                        tuple: Box::new(ScalarExpr::Loop {
                            name,
                            initial: Box::new(ScalarExpr::Tuple(vec![init, ScalarExpr::I32(0)])),
                            condition: Box::new(apply("lt", index_type, vec![position, bound])),
                            step: Box::new(step),
                        }),
                        index: 0,
                    }
                }
                _ => return Err(invalid("host control operation")),
            };
            self.results.insert(event.id, (ScalarExpr::Local(site.clone()), ty));
            bindings.push((site, value));
        }
        let (result, ty) = self.value(result)?;
        Ok((
            if bindings.is_empty() {
                result
            } else {
                ScalarExpr::Let {
                    bindings,
                    result: Box::new(result),
                }
            },
            ty,
        ))
    }

    fn value(&self, id: TermId) -> Result<Scalar, OptimizeError> {
        let src = self.src;
        match src.app(id)? {
            ("Param", [sym, _]) if self.arguments.contains_key(&src.symbol(*sym)?) => {
                Ok(self.arguments[&src.symbol(*sym)?].clone())
            }
            ("Result", [event, _]) => {
                self.results.get(event).cloned().ok_or_else(|| invalid("host scalar event result"))
            }
            ("Add", [_, a, b]) => self.binary(BinaryOperator::Add, *a, *b),
            ("Sub", [_, a, b]) => self.binary(BinaryOperator::Subtract, *a, *b),
            ("Mul", [_, a, b]) => self.binary(BinaryOperator::Multiply, *a, *b),
            ("Eq", [_, a, b]) => self.binary(BinaryOperator::Equal, *a, *b),
            ("BinaryValue", [_, op, a, b]) => self.binary(binary_operator(self.src, *op)?, *a, *b),
            ("UnaryValue", [_, op, child]) => {
                let ("Unary", [name]) = src.app(*op)? else {
                    return Err(invalid("host unary operator"));
                };
                let operator = match src.text(*name)? {
                    "-" => "neg",
                    "!" => "not",
                    _ => return Err(invalid("host unary operator")),
                };
                let (value, ty) = self.value(*child)?;
                Ok((apply(operator, ty, vec![value]), ty))
            }
            ("Intrinsic", [ty, id, _, args]) => {
                let ty = extent::scalar(&src.ty(*ty)?)?;
                Ok((self.intrinsic(src.usize(*id)?, src.vector(*args)?, ty)?, ty))
            }
            ("If", [cond, yes, no]) => {
                let (yes, ty) = self.value(*yes)?;
                Ok((
                    ScalarExpr::If {
                        condition: Box::new(self.value(*cond)?.0),
                        yes: Box::new(yes),
                        no: Box::new(self.value(*no)?.0),
                    },
                    ty,
                ))
            }
            ("CountCast", [ty, x]) => {
                let ty = extent::scalar(&src.ty(*ty)?)?;
                Ok((convert(self.value(*x)?, ty)?, ty))
            }
            _ => extent::leaf(src, self.params, self.inputs, id),
        }
    }

    fn intrinsic(&self, _id: usize, args: &[TermId], ty: ScalarType) -> Result<ScalarExpr, OptimizeError> {
        let [value] = args else {
            return Err(invalid("host conversion arity"));
        };
        convert(self.value(*value)?, ty)
    }

    fn binary(&self, op: BinaryOperator, left: TermId, right: TermId) -> Result<Scalar, OptimizeError> {
        let (left, ty) = self.value(left)?;
        let right = self.value(right)?.0;
        let result_type = binary_result_type(op, ty);
        Ok((apply(binary_name(op)?, ty, vec![left, right]), result_type))
    }
}

fn binary_operator(src: &Decode<'_>, id: TermId) -> Result<BinaryOperator, OptimizeError> {
    let ("Binary", [symbol]) = src.app(id)? else {
        return Err(invalid("host scalar binary operator"));
    };
    BinaryOperator::try_from(src.text(*symbol)?).map_err(|_| invalid("host scalar binary operator"))
}

fn binary_result_type(op: BinaryOperator, ty: ScalarType) -> ScalarType {
    match op {
        BinaryOperator::Equal
        | BinaryOperator::NotEqual
        | BinaryOperator::Less
        | BinaryOperator::LessEqual
        | BinaryOperator::Greater
        | BinaryOperator::GreaterEqual => ScalarType::Bool,
        _ => ty,
    }
}

pub(super) fn convert((value, from): Scalar, to: ScalarType) -> Result<ScalarExpr, OptimizeError> {
    if from == to {
        return Ok(value);
    }
    let literals = |ty| match ty {
        ScalarType::I32 => (ScalarExpr::I32(0), ScalarExpr::I32(1)),
        ScalarType::U32 => (ScalarExpr::U32(0), ScalarExpr::U32(1)),
        ScalarType::F32 => (ScalarExpr::F32(0), ScalarExpr::F32(1.0f32.to_bits())),
        ScalarType::Bool => (ScalarExpr::Bool(false), ScalarExpr::Bool(true)),
    };
    if from == ScalarType::Bool {
        let (no, yes) = literals(to);
        return Ok(ScalarExpr::If {
            condition: Box::new(value),
            yes: Box::new(yes),
            no: Box::new(no),
        });
    }
    let op = match to {
        ScalarType::I32 => "to-i32",
        ScalarType::U32 => "to-u32",
        ScalarType::F32 => "to-f32",
        ScalarType::Bool => return Ok(apply("ne", from, vec![value, literals(from).0])),
    };
    Ok(apply(op, from, vec![value]))
}

pub(super) fn apply(op: &str, ty: ScalarType, args: Vec<ScalarExpr>) -> ScalarExpr {
    ScalarExpr::Apply {
        op: op.into(),
        ty,
        args,
    }
}
