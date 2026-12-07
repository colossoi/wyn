//! Extract an egglog-selected scalar control region for the host interpreter.
use super::memory::{scalar_type, Arrays, ExtentBindings};
use crate::builtins::catalog;
use crate::egglog::region::Event;
use crate::egglog::{
    extract::{invalid, Decode},
    OptimizeError,
};
use crate::host::{ScalarExpr, ScalarType};
use crate::op::BinaryOperator;
use crate::{LookupMap, SymbolId};
use egglog_engine::{ast::Literal, Term, TermId};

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

type InputPath = (SymbolId, Vec<u32>);

fn input_path(src: &Decode<'_>, mut id: TermId) -> Result<Option<InputPath>, OptimizeError> {
    let mut fields = Vec::new();
    while let ("TupleProj", [_, tuple, index]) = src.app(id)? {
        fields.push(src.u32(*index)?);
        id = *tuple;
    }
    let ("Param", [symbol, _]) = src.app(id)? else {
        return Ok(None);
    };
    fields.reverse();
    Ok(Some((src.symbol(*symbol)?, fields)))
}

pub(in crate::egglog) fn planned_extent_value(
    src: &Decode<'_>,
    arrays: &Arrays,
    scope: &ExtentBindings,
    id: TermId,
) -> Result<Option<Scalar>, OptimizeError> {
    if let Some(value) = scope.reads.get(&id) {
        return Ok(Some(value.clone()));
    }
    if let Some(extent) = src.scalar_extent(id) {
        return Ok(arrays
            .extent_in_scope(src, extent, scope)?
            .map(|value| (apply("to-i32", ScalarType::U32, vec![value]), ScalarType::I32)));
    }
    let read = |id| planned_extent_value(src, arrays, scope, id);
    let binary = |op, left, right| -> Result<Option<Scalar>, OptimizeError> {
        let (Some((left, ty)), Some((right, _))) = (read(left)?, read(right)?) else {
            return Ok(None);
        };
        let result = binary_result_type(op, ty);
        Ok(Some((apply(binary_name(op)?, ty, vec![left, right]), result)))
    };
    let intrinsic = |id: usize, args: &[TermId], ty| -> Result<Option<Scalar>, OptimizeError> {
        if id == catalog().known().select.as_index() {
            let [no, yes, cond] = args else {
                return Ok(None);
            };
            let (Some((no, _)), Some((yes, _)), Some((cond, _))) = (read(*no)?, read(*yes)?, read(*cond)?)
            else {
                return Ok(None);
            };
            return Ok(Some((
                ScalarExpr::If {
                    condition: Box::new(cond),
                    yes: Box::new(yes),
                    no: Box::new(no),
                },
                ty,
            )));
        }
        let [value] = args else {
            return Ok(None);
        };
        let Some(value) = read(*value)? else {
            return Ok(None);
        };
        Ok(Some((convert(value, ty)?, ty)))
    };
    let result = match src.app(id)? {
        ("I32", [n]) => (ScalarExpr::I32(src.number(*n)? as i32), ScalarType::I32),
        ("F32", [bits]) => (ScalarExpr::F32(src.u32(*bits)?), ScalarType::F32),
        ("IntLit", [ty, n]) if matches!(src.app(*ty)?, ("TyU32", [])) => (
            ScalarExpr::U32(src.text(*n)?.parse().map_err(|_| invalid("unsigned extent literal"))?),
            ScalarType::U32,
        ),
        ("BoolLit", [n]) => match src.dag.get(*n) {
            Term::Lit(Literal::Bool(value)) => (ScalarExpr::Bool(*value), ScalarType::Bool),
            _ => return Err(invalid("extent condition literal")),
        },
        ("Param", [symbol, _]) => {
            let symbol = src.symbol(*symbol)?;
            return Ok(scope.scalar.get(&symbol).cloned().or_else(|| arrays.scalar_parameter(symbol)));
        }
        ("TupleProj", [_, _, _]) => {
            let Some((symbol, fields)) = input_path(src, id)? else {
                return Ok(None);
            };
            return Ok(arrays.scalar_input_field(symbol, &fields));
        }
        ("Add", [_, a, b]) => return binary(BinaryOperator::Add, *a, *b),
        ("Sub", [_, a, b]) => return binary(BinaryOperator::Subtract, *a, *b),
        ("Mul", [_, a, b]) => return binary(BinaryOperator::Multiply, *a, *b),
        ("Eq", [_, a, b]) => return binary(BinaryOperator::Equal, *a, *b),
        ("BinaryValue", [_, op, a, b]) => return binary(binary_operator(src, *op)?, *a, *b),
        ("If", [cond, yes, no]) => {
            let (Some(cond), Some((yes, ty)), Some((no, _))) = (read(*cond)?, read(*yes)?, read(*no)?)
            else {
                return Ok(None);
            };
            (
                ScalarExpr::If {
                    condition: Box::new(convert(cond, ScalarType::Bool)?),
                    yes: Box::new(yes),
                    no: Box::new(no),
                },
                ty,
            )
        }
        ("Intrinsic", [ty, id, _, args]) => {
            let Ok(ty) = scalar_type(&src.ty(*ty)?) else {
                return Ok(None);
            };
            return intrinsic(src.usize(*id)?, src.vector(*args)?, ty);
        }
        ("Result", [site, slot]) => {
            if let (Some(value), 0) = (arrays.prefix_scalar_reads.get(site), src.number(*slot)?) {
                return Ok(Some(value.clone()));
            }
            let Some(event) = src.extent_instruction(*site) else {
                return Ok(None);
            };
            let ("Eval", [_, op, args, types]) = src.app(event)? else {
                return Err(invalid("extent instruction"));
            };
            let [ty] = src.vector(*types)? else {
                return Ok(None);
            };
            let Ok(ty) = scalar_type(&src.ty(*ty)?) else {
                return Ok(None);
            };
            let args = src.vector(*args)?;
            match (src.app(*op)?, args) {
                (("ApplyBinary", [op]), [a, b]) => return binary(binary_operator(src, *op)?, *a, *b),
                (("Choose", [yes, no]), [condition]) => {
                    let Some((condition, _)) = read(*condition)? else {
                        return Ok(None);
                    };
                    let mut region = Region::entry(src, arrays);
                    region
                        .arguments
                        .extend(scope.scalar.iter().map(|(&symbol, value)| (symbol, value.clone())));
                    let yes = region.clone().lower(*yes)?.0;
                    let no = region.lower(*no)?.0;
                    (
                        ScalarExpr::If {
                            condition: Box::new(condition),
                            yes: Box::new(yes),
                            no: Box::new(no),
                        },
                        ty,
                    )
                }
                (("ConvertTo", [_]), [value]) => {
                    let Some(value) = read(*value)? else {
                        return Ok(None);
                    };
                    (convert(value, ty)?, ty)
                }
                (("Call", [callable]), args) => match src.app(*callable)? {
                    ("Builtin", [_, id, _]) => return intrinsic(src.usize(*id)?, args, ty),
                    ("Var", [sym, _]) => {
                        return helper(src, arrays, *sym, args, read, |arg| input_path(src, arg)).map(Some);
                    }
                    _ => return Ok(None),
                },
                _ => return Ok(None),
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(result))
}

fn helper(
    src: &Decode<'_>,
    arrays: &Arrays,
    symbol: TermId,
    args: &[TermId],
    scalar: impl Fn(TermId) -> Result<Option<Scalar>, OptimizeError>,
    path: impl Fn(TermId) -> Result<Option<InputPath>, OptimizeError>,
) -> Result<Scalar, OptimizeError> {
    let definition = *src.definitions.get(&symbol).ok_or_else(|| invalid("host helper"))?;
    let (params, body) = src.function_body(definition)?;
    if params.len() != args.len() {
        return Err(invalid("host helper arguments"));
    }
    let mut region = Region {
        src,
        arrays,
        arguments: LookupMap::default(),
        paths: LookupMap::default(),
        results: LookupMap::default(),
    };
    for ((symbol, ty), &arg) in params.into_iter().zip(args) {
        if scalar_type(&ty).is_ok() {
            let arg = scalar(arg)?.ok_or_else(|| invalid("planned host scalar argument"))?;
            region.arguments.insert(symbol, arg);
        } else {
            let path = path(arg)?.ok_or_else(|| invalid("planned host input argument"))?;
            region.paths.insert(symbol, path);
        }
    }
    region.lower(body)
}

pub(super) fn lower(src: &Decode<'_>, body: TermId, arrays: &Arrays) -> Result<ScalarExpr, OptimizeError> {
    Ok(Region::entry(src, arrays).lower(body)?.0)
}

#[derive(Clone)]
struct Region<'a, 'src> {
    src: &'a Decode<'src>,
    arrays: &'a Arrays,
    paths: LookupMap<SymbolId, InputPath>,
    arguments: LookupMap<SymbolId, Scalar>,
    results: LookupMap<TermId, Scalar>,
}

impl<'a, 'src> Region<'a, 'src> {
    fn entry(src: &'a Decode<'src>, arrays: &'a Arrays) -> Self {
        let arguments = arrays
            .parameters
            .keys()
            .filter_map(|&symbol| arrays.scalar_parameter(symbol).map(|value| (symbol, value)))
            .collect();
        Self {
            src,
            arrays,
            arguments,
            paths: LookupMap::default(),
            results: LookupMap::default(),
        }
    }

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
            let ty = scalar_type(&self.src.ty(*ty)?)?;
            let site = format!("event-{}", self.src.event_number(event.id)?);
            let value = match (self.src.app(event.op)?, args) {
                (("ApplyBinary", [op]), [a, b]) => self.binary(binary_operator(self.src, *op)?, *a, *b)?.0,
                (("ConvertTo", [target]), [value]) => {
                    convert(self.value(*value)?, scalar_type(&self.src.ty(*target)?)?)?
                }
                (("Call", [callee]), args) => match self.src.app(*callee)? {
                    ("Builtin", [_, id, _]) => self.intrinsic(self.src.usize(*id)?, args, ty)?,
                    ("Var", [sym, _]) => {
                        helper(
                            self.src,
                            self.arrays,
                            *sym,
                            args,
                            |arg| self.value(arg).map(Some),
                            |arg| self.path(arg),
                        )?
                        .0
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

    fn path(&self, id: TermId) -> Result<Option<InputPath>, OptimizeError> {
        Ok(input_path(self.src, id)?.map(|(symbol, fields)| {
            let (root, mut prefix) = self.paths.get(&symbol).cloned().unwrap_or((symbol, Vec::new()));
            prefix.extend(fields);
            (root, prefix)
        }))
    }

    fn value(&self, id: TermId) -> Result<Scalar, OptimizeError> {
        let src = self.src;
        match src.app(id)? {
            ("I32", [value]) => Ok((ScalarExpr::I32(src.number(*value)? as i32), ScalarType::I32)),
            ("IntLit", [ty, value]) if matches!(src.app(*ty)?, ("TyU32", [])) => {
                let value = src.text(*value)?.parse().map_err(|_| invalid("host unsigned literal"))?;
                Ok((ScalarExpr::U32(value), ScalarType::U32))
            }
            ("F32", [value]) => Ok((ScalarExpr::F32(src.u32(*value)?), ScalarType::F32)),
            ("BoolLit", [value]) => match src.dag.get(*value) {
                Term::Lit(Literal::Bool(value)) => Ok((ScalarExpr::Bool(*value), ScalarType::Bool)),
                _ => Err(invalid("host boolean literal")),
            },
            ("Param", [symbol, _]) => self
                .arguments
                .get(&src.symbol(*symbol)?)
                .cloned()
                .ok_or_else(|| invalid("host scalar parameter")),
            ("TupleProj", [_, _, _]) => {
                let (symbol, fields) =
                    self.path(id)?.ok_or_else(|| invalid("host parameter projection"))?;
                self.arrays.scalar_input_field(symbol, &fields).ok_or_else(|| invalid("host input field"))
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
                let ty = scalar_type(&src.ty(*ty)?)?;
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
            _ => Err(invalid("host scalar expression")),
        }
    }

    fn intrinsic(&self, id: usize, args: &[TermId], ty: ScalarType) -> Result<ScalarExpr, OptimizeError> {
        if id == catalog().known().select.as_index() {
            let [no, yes, cond] = args else {
                return Err(invalid("host select arity"));
            };
            return Ok(ScalarExpr::If {
                condition: Box::new(self.value(*cond)?.0),
                yes: Box::new(self.value(*yes)?.0),
                no: Box::new(self.value(*no)?.0),
            });
        }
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

fn apply(op: &str, ty: ScalarType, args: Vec<ScalarExpr>) -> ScalarExpr {
    ScalarExpr::Apply {
        op: op.into(),
        ty,
        args,
    }
}
