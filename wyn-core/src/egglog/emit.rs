//! Bind the selected region DAG directly into the explicit-memory syntax.
mod compact;
mod views;
mod writes;
use super::extract::{
    app, index, invalid, number, text, ty, vector, Extraction, Instruction, IntermediateStorage, Kernel,
    StageExecution, Statement, TileGrid, TilePass,
};
use super::region::region_parts;
use super::{interface, InterfacesPrepared, OptimizeError, Program};
use crate::ast::Span;
use crate::builtins::catalog;
use crate::gpumem::{
    self as mem, ArrayIn, Attr, BasicOp, Body, Case, Diet, DimIndex, EntryPointType, Exp, Ext, GpuMem,
    HostOp, KernelResult, Lmad, MemInfo, MemOp, MemReturn, NoUniqueness, Param, PatElem, SegOp, Space,
    SubExp, SubExpRes, Uniqueness, VName,
};
use crate::interface::array_layout::buffer_length;
use crate::op::primitive::{
    BinOp, CmpOp, ConvOp, FloatType, FloatValue, IntType, IntValue, Overflow, PrimType, PrimValue, Safety,
    UnOp,
};
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::layout::{storage_elem_stride, storage_value_type};
use crate::types::{self, Type, TypeName};
use crate::{BindingRef, LookupMap, SymbolId};
use egglog_engine::{ast::Literal, Term, TermDag, TermId};
use wyn_base::IdArena;

type Result<T> = std::result::Result<T, OptimizeError>;
type Tag = OpTag<BindingRef, String>;

struct Source<'a> {
    dag: &'a TermDag,
    types: &'a IdArena<u32, Type>,
    spans: &'a LookupMap<TermId, Span>,
    definitions: &'a LookupMap<TermId, TermId>,
    plan: &'a Extraction,
}
#[derive(Default)]
struct Names {
    next: u32,
    types: LookupMap<VName, Type>,
    intrinsics: LookupMap<String, (Tag, Vec<Type>)>,
    reusable: LookupMap<(Tag, Type, Vec<Type>), String>,
}
impl Names {
    fn fresh(&mut self) -> VName {
        let n = SymbolId(self.next);
        self.next += 1;
        n
    }
    fn typed(&mut self, t: &Type) -> VName {
        let n = self.fresh();
        self.types.insert(n, t.clone());
        n
    }
}

#[derive(Clone)]
struct Value {
    atom: SubExp,
    ty: Type,
    shape: Vec<SubExp>,
    storage: Option<ArrayIn>,
}
fn integer(n: i64) -> SubExp {
    SubExp::Constant(PrimValue::Int(IntValue::I64(n)))
}
fn extent_type() -> Type {
    Type::Constructed(TypeName::Int(64), vec![])
}
fn primitive(t: &Type) -> Result<PrimType> {
    let Type::Constructed(name, _) = types::strip_existentials(t) else {
        return Err(invalid("concrete type"));
    };
    Ok(match name {
        TypeName::Bool => PrimType::Bool,
        TypeName::Unit | TypeName::SideEffect => PrimType::Unit,
        TypeName::Int(n) | TypeName::UInt(n) => PrimType::Int(match n {
            8 => IntType::I8,
            16 => IntType::I16,
            32 => IntType::I32,
            64 => IntType::I64,
            _ => return Err(invalid("integer width")),
        }),
        TypeName::Float(n) => PrimType::Float(match n {
            16 => FloatType::F16,
            32 => FloatType::F32,
            64 => FloatType::F64,
            _ => return Err(invalid("float width")),
        }),
        // Resource handles have no payload in addressable memory. Their ABI
        // types are preserved on the corresponding entry binders.
        TypeName::Texture2D | TypeName::StorageTexture | TypeName::Sampler => PrimType::Packed { bytes: 0 },
        TypeName::Array => return primitive(types::rectangular_axes(t).1),
        TypeName::Vec | TypeName::Mat | TypeName::Tuple(_) | TypeName::Record(_) => {
            let Some(bytes) = storage_elem_stride(&storage_value_type(t)) else {
                return Err(OptimizeError::Output(format!("packed storage stride {t:?}")));
            };
            PrimType::Packed { bytes }
        }
        _ => return Err(OptimizeError::Output(format!("unsupported primitive {t:?}"))),
    })
}
fn product_arity(ts: &[Type]) -> usize {
    if let [ty] = ts {
        if let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) =
            types::strip_existentials(ty)
        {
            if fields.iter().any(|f| !types::rectangular_axes(f).0.is_empty()) {
                return fields.len();
            }
        }
    }
    ts.len()
}
fn unsigned(t: &Type) -> bool {
    matches!(
        types::strip_existentials(t),
        Type::Constructed(TypeName::UInt(_), _)
    )
}
impl Value {
    fn scalar(atom: SubExp, ty: Type) -> Self {
        Self {
            atom,
            ty,
            shape: vec![],
            storage: None,
        }
    }
    fn name(&self) -> Result<VName> {
        match self.atom {
            SubExp::Var(n) => Ok(n),
            _ => Err(invalid("named value")),
        }
    }
    fn dec<U>(&self, uniqueness: U) -> Result<mem::MemBound<U>> {
        let element = primitive(&self.ty)?;
        Ok(match &self.storage {
            Some(memory) => MemInfo::MemArray {
                element,
                shape: self.shape.clone(),
                uniqueness,
                memory: memory.clone(),
            },
            None => MemInfo::MemPrim(element),
        })
    }
    fn returns<U>(
        &self,
        uniqueness: U,
        block: Option<usize>,
    ) -> Result<MemInfo<mem::ExtSize, U, MemReturn>> {
        let element = primitive(&self.ty)?;
        Ok(match &self.storage {
            Some(array) => {
                let lmad = array.lmad.as_free();
                let memory = match block {
                    Some(i) => MemReturn::ReturnsNewBlock(Space::Default, i, lmad),
                    None => MemReturn::ReturnsInBlock(array.block, lmad),
                };
                MemInfo::MemArray {
                    element,
                    shape: self.shape.iter().copied().map(Ext::Free).collect(),
                    uniqueness,
                    memory,
                }
            }
            None => MemInfo::MemPrim(element),
        })
    }
    fn value_type(&self) -> Result<mem::Type> {
        let t = primitive(&self.ty)?;
        Ok(if self.shape.is_empty() {
            mem::Type::Prim(t)
        } else {
            mem::Type::Array(t, self.shape.clone(), NoUniqueness)
        })
    }
    fn interface_type(&self) -> Result<EntryPointType> {
        Ok(EntryPointType::Transparent(mem::ValueType {
            rank: self.shape.len(),
            element: primitive(&self.ty)?,
            signedness: if unsigned(types::rectangular_axes(&self.ty).1) {
                mem::Signedness::Unsigned
            } else {
                mem::Signedness::Signed
            },
        }))
    }
}
fn result(value: SubExp) -> SubExpRes {
    SubExpRes { certs: vec![], value }
}
fn aliases(i: usize) -> mem::RetAls {
    mem::RetAls {
        param_aliases: vec![],
        other_aliases: vec![i],
    }
}
#[derive(Clone, Default)]
struct Scope {
    symbols: LookupMap<SymbolId, Value>,
    parameters: LookupMap<SymbolId, Vec<Value>>,
    products: LookupMap<(TermId, usize), Vec<Value>>,
    results: LookupMap<(TermId, usize), Value>,
    values: LookupMap<TermId, Value>,
    input_blocks: LookupMap<BindingRef, ArrayIn>,
    output_blocks: LookupMap<usize, VName>,
    entry_outputs: usize,
    row_index: Option<SubExp>,
    columns: LookupMap<VName, Vec<Value>>,
    ranges: LookupMap<VName, (Value, Value)>,
}
struct Builder<'a, 'b> {
    src: &'a Source<'a>,
    names: &'b mut Names,
    scope: Scope,
    stms: mem::Stms<GpuMem>,
    span: Span,
}
impl mem::allocations::Builder for Builder<'_, '_> {
    fn fresh(&mut self) -> VName {
        self.names.fresh()
    }
    fn statement(&mut self, pattern: mem::Pat<mem::LetDecMem>, exp: Exp<GpuMem>) {
        self.emit(pattern, exp, Default::default());
    }
}
impl<'a> Builder<'a, '_> {
    fn child(&mut self) -> Builder<'a, '_> {
        Builder {
            src: self.src,
            names: self.names,
            scope: self.scope.clone(),
            stms: vec![],
            span: self.span,
        }
    }
    fn finish(self, values: &[Value]) -> Body<GpuMem> {
        Body {
            dec: (),
            stms: self.stms,
            results: values.iter().map(|v| result(v.atom)).collect(),
        }
    }
    fn emit(&mut self, pattern: mem::Pat<mem::LetDecMem>, exp: Exp<GpuMem>, attrs: mem::Attrs) {
        self.stms.push(mem::Statement {
            pattern,
            exp,
            aux: mem::StmAux {
                dec: (),
                attrs,
                certs: vec![],
                provenance: mem::Provenance {
                    callers: vec![],
                    location: self.span,
                },
            },
        });
    }
    fn bind(&mut self, values: Vec<Value>, exp: Exp<GpuMem>, attrs: mem::Attrs) -> Result<Vec<Value>> {
        self.bind_with(vec![], values, exp, attrs)
    }
    fn bind_with(
        &mut self,
        mut pattern: mem::Pat<mem::LetDecMem>,
        mut values: Vec<Value>,
        exp: Exp<GpuMem>,
        attrs: mem::Attrs,
    ) -> Result<Vec<Value>> {
        // A result used as a kernel dimension must be available outside the kernel.
        // Keep the original operand when a loop forwards an extent unchanged.
        if let Exp::Loop { params, body, .. } = &exp {
            for v in &mut values {
                if let Some(a) = &mut v.storage {
                    let original = v.shape.clone();
                    for dim in &mut v.shape {
                        if let Some(i) = pattern.iter().position(|p| *dim == SubExp::Var(p.name)) {
                            let (p, init) = &params[i];
                            if body.results[i].value == SubExp::Var(p.name)
                                || body.results[i].value == *init
                            {
                                *dim = *init;
                            }
                        }
                    }
                    if original != v.shape && a.lmad == Lmad::dense(&original) {
                        a.lmad = Lmad::dense(&v.shape);
                    }
                }
            }
        }
        for v in &mut values {
            let name = self.names.typed(&v.ty);
            pattern.push(PatElem {
                name,
                dec: v.dec(NoUniqueness)?,
            });
            v.atom = SubExp::Var(name);
        }
        self.emit(pattern, exp, attrs);
        Ok(values)
    }
    fn scalar(&mut self, ty: Type, op: BasicOp) -> Result<Value> {
        let name = self.names.typed(&ty);
        self.emit(
            vec![PatElem {
                name,
                dec: MemInfo::MemPrim(primitive(&ty)?),
            }],
            Exp::BasicOp(op),
            Default::default(),
        );
        Ok(Value::scalar(SubExp::Var(name), ty))
    }
    fn arithmetic(&mut self, op: BinOp, x: SubExp, y: SubExp) -> Result<SubExp> {
        if let (
            SubExp::Constant(PrimValue::Int(IntValue::I64(a))),
            SubExp::Constant(PrimValue::Int(IntValue::I64(b))),
        ) = (x, y)
        {
            let n = match op {
                BinOp::Mul(..) => a.checked_mul(b),
                BinOp::UDivUp(..) if b > 0 => Some(a / b + i64::from(a % b != 0)),
                _ => None,
            };
            if let Some(n) = n {
                return Ok(integer(n));
            }
        }
        Ok(self.scalar(extent_type(), BasicOp::BinOp(op, x, y))?.atom)
    }
    fn allocate_array(&mut self, t: &Type, shape: &[SubExp], space: Space) -> Result<ArrayIn> {
        mem::allocations::Builder::allocate(self, primitive(t)?, shape, space)
            .map_err(|e| OptimizeError::Output(e.to_string()))
    }
    fn array(
        &mut self,
        ty: Type,
        shape: Vec<SubExp>,
        block: Option<VName>,
        space: Space,
        exp: Exp<GpuMem>,
    ) -> Result<Value> {
        let memory = match block {
            Some(b) => ArrayIn::dense(b, &shape),
            None => self.allocate_array(&ty, &shape, space)?,
        };
        let name = self.names.typed(&ty);
        let value = Value {
            atom: SubExp::Var(name),
            ty,
            storage: Some(memory),
            shape,
        };
        self.emit(
            vec![PatElem {
                name,
                dec: value.dec(NoUniqueness)?,
            }],
            exp,
            Default::default(),
        );
        Ok(value)
    }
    fn ty(&self, id: TermId) -> Result<Type> {
        ty(self.src.dag, self.src.types, id)
    }
    fn apply(&mut self, t: Type, tag: Tag, args: &[Value]) -> Result<Value> {
        if let OpTag::Intrinsic { id, .. } = &tag {
            let known = catalog().known();
            if [known.empty_like, known.scratch_alloc].contains(id) {
                let [x] = args else {
                    return Err(invalid("scratch operands"));
                };
                let shape = if *id == known.empty_like {
                    x.shape.clone()
                } else {
                    vec![self.convert(x.clone(), extent_type())?.atom]
                };
                let op = BasicOp::Scratch(primitive(&t)?, shape.clone());
                return self.array(t, shape, None, Space::Default, Exp::BasicOp(op));
            }
            if catalog()
                .get(*id)
                .intrinsic_source_names()
                .contains(&crate::builtins::names::INTRINSIC_REPLICATE)
            {
                let [n, x] = args else {
                    return Err(invalid("replicate operands"));
                };
                let width = self.convert(n.clone(), extent_type())?.atom;
                let mut shape = vec![width];
                shape.extend(&x.shape);
                let op = BasicOp::Replicate(vec![width], x.atom);
                return self.array(t, shape, None, Space::Default, Exp::BasicOp(op));
            }
        }
        // CSE keys calls by callee. Preserve overload and ABI type identity
        // while keeping each effectful application distinct.
        let parameters: Vec<_> = args.iter().map(|v| v.ty.clone()).collect();
        let mut register = || {
            let function = format!("builtin_{}", self.names.intrinsics.len());
            self.names.intrinsics.insert(function.clone(), (tag.clone(), parameters.clone()));
            function
        };
        let function = if tag.is_reusable() {
            let signature = (tag.clone(), t.clone(), parameters.clone());
            self.names.reusable.entry(signature).or_insert_with(register).clone()
        } else {
            register()
        };
        let ret = MemInfo::MemPrim(primitive(&t)?);
        let name = self.names.typed(&t);
        let exp = Exp::Apply {
            function,
            args: args.iter().map(|x| (x.atom, Diet::Observe)).collect(),
            returns: vec![(ret, aliases(0))],
            safety: Safety::Safe,
        };
        self.emit(
            vec![PatElem {
                name,
                dec: MemInfo::MemPrim(primitive(&t)?),
            }],
            exp,
            Default::default(),
        );
        Ok(Value::scalar(SubExp::Var(name), t))
    }

    fn binary(&mut self, op: BinaryOperator, a: Value, b: Value) -> Result<Value> {
        use BinaryOperator as B;
        let ty = a.ty.clone();
        let p = primitive(&ty)?;
        let u = unsigned(&ty);
        let (x, y) =
            if matches!(op, B::Greater | B::GreaterEqual) { (b.atom, a.atom) } else { (a.atom, b.atom) };
        if matches!(p, PrimType::Packed { .. }) {
            return self.apply(ty, OpTag::BinOp(op), &[a, b]);
        }
        if matches!(
            op,
            B::Equal | B::NotEqual | B::Less | B::LessEqual | B::Greater | B::GreaterEqual
        ) {
            let eq = matches!(op, B::LessEqual | B::GreaterEqual);
            let cmp = if matches!(op, B::Equal | B::NotEqual) {
                CmpOp::Eq(p)
            } else {
                match (p, u, eq) {
                    (PrimType::Int(i), true, true) => CmpOp::Ule(i),
                    (PrimType::Int(i), true, false) => CmpOp::Ult(i),
                    (PrimType::Int(i), false, true) => CmpOp::Sle(i),
                    (PrimType::Int(i), false, false) => CmpOp::Slt(i),
                    (PrimType::Float(i), _, true) => CmpOp::FLe(i),
                    (PrimType::Float(i), _, false) => CmpOp::FLt(i),
                    (PrimType::Bool, _, true) => CmpOp::LLe,
                    (PrimType::Bool, _, false) => CmpOp::LLt,
                    _ => return Err(invalid("comparison")),
                }
            };
            let v = self.scalar(types::bool_type(), BasicOp::CmpOp(cmp, x, y))?;
            if op == B::NotEqual {
                return self.scalar(
                    types::bool_type(),
                    BasicOp::UnOp(UnOp::Neg(PrimType::Bool), v.atom),
                );
            }
            return Ok(v);
        }
        let code = match (p, op) {
            (PrimType::Int(i), B::Add) => BinOp::Add(i, Overflow::Wrap),
            (PrimType::Int(i), B::Multiply) => BinOp::Mul(i, Overflow::Wrap),
            (PrimType::Int(i), B::Subtract) => BinOp::Sub(i, Overflow::Wrap),
            (PrimType::Int(i), B::Divide | B::FloorDivide) if u => BinOp::UDiv(i, Safety::Safe),
            (PrimType::Int(i), B::Remainder | B::FloorRemainder) if u => BinOp::UMod(i, Safety::Safe),
            (PrimType::Int(i), B::Divide) => BinOp::SQuot(i, Safety::Safe),
            (PrimType::Int(i), B::FloorDivide) => BinOp::SDiv(i, Safety::Safe),
            (PrimType::Int(i), B::Remainder) => BinOp::SRem(i, Safety::Safe),
            (PrimType::Int(i), B::FloorRemainder) => BinOp::SMod(i, Safety::Safe),
            (PrimType::Int(i), B::BitwiseAnd) => BinOp::And(i),
            (PrimType::Int(i), B::BitwiseOr) => BinOp::Or(i),
            (PrimType::Int(i), B::BitwiseXor) => BinOp::Xor(i),
            (PrimType::Int(i), B::Power) => BinOp::Pow(i),
            (PrimType::Int(i), B::ShiftLeft) => BinOp::Shl(i),
            (PrimType::Int(i), B::ShiftRight) if !u => BinOp::AShr(i),
            (PrimType::Int(i), B::ShiftRight | B::ShiftRightLogical) => BinOp::LShr(i),
            (PrimType::Float(f), B::Add) => BinOp::FAdd(f),
            (PrimType::Float(f), B::Subtract) => BinOp::FSub(f),
            (PrimType::Float(f), B::Multiply) => BinOp::FMul(f),
            (PrimType::Float(f), B::Divide) => BinOp::FDiv(f),
            (PrimType::Float(f), B::Power) => BinOp::FPow(f),
            (PrimType::Float(f), B::Remainder) => BinOp::FMod(f),
            (PrimType::Bool, B::LogicalAnd) => BinOp::LogAnd,
            (PrimType::Bool, B::LogicalOr) => BinOp::LogOr,
            _ => return self.apply(ty, OpTag::BinOp(op), &[a, b]),
        };
        self.scalar(ty, BasicOp::BinOp(code, x, y))
    }
    fn negate(&mut self, a: Value, t: Type) -> Result<Value> {
        let p = primitive(&a.ty)?;
        if matches!(p, PrimType::Packed { .. }) {
            return self.apply(t, OpTag::UnaryOp(crate::op::UnaryOperator::Negate), &[a]);
        }
        self.scalar(t, BasicOp::UnOp(UnOp::Neg(p), a.atom))
    }
    fn convert(&mut self, v: Value, ty: Type) -> Result<Value> {
        let a = primitive(&v.ty)?;
        let b = primitive(&ty)?;
        if a == b {
            return Ok(Value { ty, ..v });
        }
        let op = match (a, b) {
            (PrimType::Int(i), PrimType::Int(j)) if unsigned(&v.ty) => ConvOp::ZExt(i, j),
            (PrimType::Int(i), PrimType::Int(j)) => ConvOp::SExt(i, j),
            (PrimType::Float(i), PrimType::Float(j)) => ConvOp::FPConv(i, j),
            (PrimType::Float(i), PrimType::Int(j)) if unsigned(&ty) => ConvOp::FPToUI(i, j),
            (PrimType::Float(i), PrimType::Int(j)) => ConvOp::FPToSI(i, j),
            (PrimType::Int(i), PrimType::Float(j)) if unsigned(&v.ty) => ConvOp::UIToFP(i, j),
            (PrimType::Int(i), PrimType::Float(j)) => ConvOp::SIToFP(i, j),
            _ => return Err(invalid("conversion")),
        };
        self.scalar(ty, BasicOp::ConvOp(op, v.atom))
    }
    fn width(&mut self, id: TermId) -> Result<SubExp> {
        let d = self.src.dag;
        match app(d, id)? {
            ("OuterLength", [a]) if app(d, *a)?.0 == "Tuple" || self.projected(*a)?.is_some() => {
                self.column_width(*a)
            }
            ("OuterLength", [a]) if app(d, *a)?.0 == "RangeValue" => {
                let ("RangeValue", [_, xs]) = app(d, *a)? else {
                    return Err(invalid("range width"));
                };
                self.width(vector(d, *xs)?[1])
            }
            ("OuterLength", [a]) => self
                .value(*a)?
                .shape
                .first()
                .copied()
                .ok_or_else(|| OptimizeError::Output(format!("outer dimension {}", d.to_string(*a)))),
            ("BufferRows", [s, _]) | ("CallerDimension", [s, _, _, _]) => {
                let axis = match app(d, id)? {
                    ("CallerDimension", [_, i, _, _]) => index(d, *i)?,
                    _ => 0,
                };
                self.scope
                    .symbols
                    .get(&symbol(d, *s)?)
                    .and_then(|v| v.shape.get(axis))
                    .copied()
                    .ok_or_else(|| invalid("input dimension"))
            }
            ("ExplicitWidth", [n]) => self.width(*n),
            ("AxisLength", [a, _]) if app(d, *a)?.0 == "RangeValue" => {
                let ("RangeValue", [_, xs]) = app(d, *a)? else {
                    return Err(invalid("range width"));
                };
                self.width(vector(d, *xs)?[1])
            }
            ("AxisLength", [a, k]) => {
                self.value(*a)?.shape.get(index(d, *k)?).copied().ok_or_else(|| invalid("axis"))
            }
            _ => {
                let v = self.value(id)?;
                if let SubExp::Constant(PrimValue::Int(IntValue::I32(n))) = v.atom {
                    return Ok(integer(i64::from(n)));
                }
                if let Some(s) = self
                    .stms
                    .iter()
                    .rev()
                    .find(|s| matches!(s.pattern.as_slice(), [p] if v.atom == SubExp::Var(p.name)))
                {
                    if let Exp::BasicOp(BasicOp::ConvOp(ConvOp::SExt(IntType::I64, IntType::I32), n)) =
                        s.exp
                    {
                        return Ok(n);
                    }
                }
                Ok(self.convert(v, extent_type())?.atom)
            }
        }
    }
    fn values(&mut self, ids: &[TermId]) -> Result<Vec<Value>> {
        ids.iter().map(|&v| self.value(v)).collect()
    }
    fn value(&mut self, id: TermId) -> Result<Value> {
        if let Some(v) = self.scope.values.get(&id) {
            return Ok(v.clone());
        }
        let d = self.src.dag;
        let old = self.span;
        if let Some(&s) = self.src.spans.get(&id) {
            self.span = s
        }
        let literal = |x, t| Value::scalar(SubExp::Constant(x), t);
        let v = match app(d, id)? {
            ("Param" | "Var", [sym, _]) => {
                let s = symbol(d, *sym)?;
                if let Some(v) = self.scope.symbols.get(&s) {
                    v.clone()
                } else if let Some(&r) = self.src.definitions.get(sym) {
                    self.region_value(r)?
                } else {
                    return Err(OptimizeError::Output(format!("unbound {}", d.to_string(id))));
                }
            }
            ("Result", [event, i]) => self
                .scope
                .results
                .get(&(*event, index(d, *i)?))
                .cloned()
                .ok_or_else(|| OptimizeError::Output(format!("unbound {}", d.to_string(id))))?,
            ("I32", [n]) => literal(PrimValue::Int(IntValue::I32(number(d, *n)? as i32)), types::i32()),
            ("F32", [n]) => literal(
                PrimValue::Float(FloatValue::F32(number(d, *n)? as u32)),
                types::f32(),
            ),
            ("FloatLit", [t, n]) => {
                let t = self.ty(*t)?;
                let f = number(d, *n)? as u32;
                let bits = match primitive(&t)? {
                    PrimType::Float(FloatType::F64) => {
                        FloatValue::F64(f64::from(f32::from_bits(f)).to_bits())
                    }
                    PrimType::Float(FloatType::F32) => FloatValue::F32(f),
                    PrimType::Float(FloatType::F16) => {
                        FloatValue::F16(half::f16::from_f32(f32::from_bits(f)).to_bits())
                    }
                    _ => return Err(invalid("float literal")),
                };
                literal(PrimValue::Float(bits), t)
            }
            ("IntLit", [t, n]) => {
                let t = self.ty(*t)?;
                let x = text(d, *n)?.parse::<i128>().map_err(|_| invalid("integer literal"))?;
                let n = match primitive(&t)? {
                    PrimType::Int(IntType::I8) => IntValue::I8(x as i8),
                    PrimType::Int(IntType::I16) => IntValue::I16(x as i16),
                    PrimType::Int(IntType::I32) => IntValue::I32(x as i32),
                    PrimType::Int(IntType::I64) => IntValue::I64(x as i64),
                    _ => return Err(invalid("integer type")),
                };
                literal(PrimValue::Int(n), t)
            }
            ("BoolLit", [b]) => {
                let Term::Lit(Literal::Bool(b)) = d.get(*b) else {
                    return Err(invalid("bool literal"));
                };
                literal(PrimValue::Bool(*b), types::bool_type())
            }
            ("UnitLit", []) => literal(PrimValue::Unit, types::unit()),
            (kind @ ("Add" | "Sub" | "Mul" | "Eq"), [_, x, y]) => {
                let op = match kind {
                    "Add" => BinaryOperator::Add,
                    "Sub" => BinaryOperator::Subtract,
                    "Mul" => BinaryOperator::Multiply,
                    _ => BinaryOperator::Equal,
                };
                let a = self.value(*x)?;
                let b = self.value(*y)?;
                self.binary(op, a, b)?
            }
            ("BinaryValue", [_, op, x, y]) => {
                let a = self.value(*x)?;
                let b = self.value(*y)?;
                self.binary(binary(d, *op)?, a, b)?
            }
            ("UnaryValue", [t, _, x]) => {
                let a = self.value(*x)?;
                self.negate(a, self.ty(*t)?)?
            }
            ("ScalarCast", [t, x]) => {
                let a = self.value(*x)?;
                self.convert(a, self.ty(*t)?)?
            }
            ("If" | "Guard", [c, a, b]) => {
                let test = self.value(*c)?;
                self.branch(test, *a, *b, false, 1)?.remove(0)
            }
            ("TupleProj", [t, x, k]) => {
                let i = index(d, *k)?;
                if let ("Tuple", [_, items]) = app(d, *x)? {
                    self.value(*vector(d, *items)?.get(i).ok_or_else(|| invalid("tuple field"))?)?
                } else if let Some(fields) = self.projected(*x)? {
                    fields.get(i).cloned().ok_or_else(|| invalid("product projection"))?
                } else {
                    let a = self.value(*x)?;
                    self.apply(self.ty(*t)?, OpTag::Project { index: i as u32 }, &[a])?
                }
            }
            (kind @ ("Tuple" | "VecLit"), [t, items]) => {
                let args = self.values(vector(d, *items)?)?;
                self.apply(
                    self.ty(*t)?,
                    if kind == "Tuple" { OpTag::Tuple } else { OpTag::Vector },
                    &args,
                )?
            }
            ("Intrinsic", [t, i, o, xs]) => {
                let items = vector(d, *xs)?;
                if index(d, *i)? == catalog().known().length.as_index() {
                    let n = self.column_width(*items.first().ok_or_else(|| invalid("length argument"))?)?;
                    self.convert(Value::scalar(n, extent_type()), self.ty(*t)?)?
                } else {
                    let args = self.values(items)?;
                    self.apply(self.ty(*t)?, intrinsic(d, *i, *o)?, &args)?
                }
            }
            ("AxisLength" | "BufferRows" | "CallerDimension", _) => {
                let n = self.width(id)?;
                self.convert(Value::scalar(n, extent_type()), types::i32())?
            }
            ("ArrayLit", [t, items]) => {
                let args = self.values(vector(d, *items)?)?;
                let t = self.ty(*t)?;
                let mut dims = vec![integer(args.len() as i64)];
                if let Some(a) = args.first() {
                    dims.extend(&a.shape)
                }
                let element = match args.first() {
                    Some(v) => v.value_type()?,
                    None => mem::Type::Prim(primitive(&t)?),
                };
                self.array(
                    t,
                    dims,
                    None,
                    Space::Default,
                    Exp::BasicOp(BasicOp::ArrayLit(args.iter().map(|x| x.atom).collect(), element)),
                )?
            }
            ("RangeValue", [t, items]) => {
                let args = vector(d, *items)?;
                let [start, len, rest @ ..] = args else {
                    return Err(invalid("range operands"));
                };
                let start = self.value(*start)?.atom;
                let length = self.width(*len)?;
                let stride = if let Some(&s) = rest.first() {
                    self.value(s)?.atom
                } else {
                    SubExp::Constant(PrimValue::Int(IntValue::I32(1)))
                };
                self.array(
                    self.ty(*t)?,
                    vec![length],
                    None,
                    Space::Default,
                    Exp::BasicOp(BasicOp::Iota {
                        length,
                        start,
                        stride,
                        element: IntType::I32,
                    }),
                )?
            }
            _ => {
                return Err(OptimizeError::Output(format!(
                    "unsupported value {}",
                    d.to_string(id)
                )))
            }
        };
        self.span = old;
        self.scope.values.insert(id, v.clone());
        Ok(v)
    }
    fn dense(&mut self, value: Value) -> Result<Value> {
        if value.storage.as_ref().is_some_and(|a| a.lmad != Lmad::dense(&value.shape)) {
            let op = BasicOp::Manifest(value.name()?, (0..value.shape.len()).collect());
            self.array(value.ty, value.shape, None, Space::Default, Exp::BasicOp(op))
        } else {
            Ok(value)
        }
    }
    fn projected(&self, id: TermId) -> Result<Option<&[Value]>> {
        let d = self.src.dag;
        Ok(match app(d, id)? {
            ("Param", [sym, _]) => self.scope.parameters.get(&symbol(d, *sym)?),
            ("Result", [site, slot]) => self.scope.products.get(&(*site, index(d, *slot)?)),
            _ => None,
        }
        .map(Vec::as_slice))
    }
    fn fields(&mut self, id: TermId, count: usize) -> Result<Vec<Value>> {
        if count == 1 {
            return Ok(vec![self.value(id)?]);
        }
        if let Some(xs) = self.projected(id)? {
            return Ok(xs.to_vec());
        }
        let d = self.src.dag;
        if let ("Tuple", [_, fields]) = app(d, id)? {
            return self.values(vector(d, *fields)?);
        }
        if let Some(fields) = self.src.plan.returned_fields.get(&id).filter(|fs| fs.len() == count) {
            return fields.values().map(|&v| self.value(v)).collect();
        }
        let v = self.value(id)?;
        let Type::Constructed(_, fields) = types::strip_existentials(&v.ty) else {
            return Err(invalid("product fields"));
        };
        fields
            .iter()
            .enumerate()
            .map(|(i, t)| {
                self.apply(
                    t.clone(),
                    OpTag::Project { index: i as u32 },
                    std::slice::from_ref(&v),
                )
            })
            .collect()
    }
    fn branch(
        &mut self,
        test: Value,
        a: TermId,
        b: TermId,
        regions: bool,
        count: usize,
    ) -> Result<Vec<Value>> {
        let mut arm = |id| -> Result<_> {
            let mut child = self.child();
            let id = if regions {
                child.region(id)?;
                region_parts(child.src.dag, id)?.2
            } else {
                id
            };
            let mut values = child.fields(id, count)?;
            if values.len() != count {
                return Err(invalid("branch arity"));
            }
            values = values.into_iter().map(|v| child.dense(v)).collect::<Result<_>>()?;
            let body = child.finish(&values);
            Ok((values, body))
        };
        let (mut out, mut yes) = arm(a)?;
        let (other, mut no) = arm(b)?;
        let mut bounds = out.iter().map(|v| v.dec(NoUniqueness)).collect::<Result<Vec<_>>>()?;
        let others = other.iter().map(|v| v.dec(NoUniqueness)).collect::<Result<Vec<_>>>()?;
        let (pattern, returns) = mem::allocations::join(self, &mut yes, &mut no, &mut bounds, &others)
            .ok_or_else(|| invalid("branch result type"))?;
        for (value, bound) in out.iter_mut().zip(bounds) {
            if let MemInfo::MemArray { shape, memory, .. } = bound {
                value.storage = Some(memory);
                value.shape = shape;
            }
        }
        let dec = mem::MatchDec {
            sort: mem::MatchSort::Normal,
            returns,
        };
        let exp = Exp::Match {
            scrutinees: vec![test.atom],
            cases: vec![Case {
                pattern: vec![Some(PrimValue::Bool(true))],
                body: yes,
            }],
            default: no,
            dec,
        };
        self.bind_with(pattern, out, exp, Default::default())
    }
    fn call(&mut self, f: TermId, args: &[Value]) -> Result<Value> {
        let mut fields = self.call_fields(f, args, 1)?;
        if fields.len() != 1 {
            return Err(invalid("scalar callback arity"));
        }
        Ok(fields.remove(0))
    }
    fn call_fields(&mut self, f: TermId, args: &[Value], count: usize) -> Result<Vec<Value>> {
        let d = self.src.dag;
        match app(d, f)? {
            ("BinOp", [_, op]) => {
                let [a, b] = args else {
                    return Err(invalid("binary operands"));
                };
                Ok(vec![self.binary(binary(d, *op)?, a.clone(), b.clone())?])
            }
            ("UnOp", [_, _]) => {
                let [a] = args else {
                    return Err(invalid("unary operand"));
                };
                Ok(vec![self.negate(a.clone(), a.ty.clone())?])
            }
            ("Builtin", [t, i, o]) => Ok(vec![self.apply(
                types::extract_function_signature(&self.ty(*t)?).1,
                intrinsic(d, *i, *o)?,
                args,
            )?]),
            ("Var", [s, _]) | ("Closure", [_, s, _, _]) => {
                let Some(&region) = self.src.definitions.get(s) else {
                    return Err(invalid("linked definition"));
                };
                let mut actuals = args.to_vec();
                if let ("Closure", [_, _, _, xs]) = app(d, f)? {
                    actuals.extend(self.values(vector(d, *xs)?)?)
                }
                self.call_fields(region_parts(d, region)?.2, &actuals, count)
            }
            ("Lambda", [_, binders, body]) => {
                let binders = vector(d, *binders)?;
                if binders.len() > args.len() {
                    return Err(invalid("callback arguments"));
                }
                let mut child = self.child();
                for (&b, v) in binders.iter().zip(args) {
                    let key = binder(d, b)?;
                    if let SubExp::Var(name) = v.atom {
                        if let Some(fields) = child.scope.columns.get(&name) {
                            child.scope.parameters.insert(key, fields.clone());
                            continue;
                        }
                    }
                    child.scope.symbols.insert(key, v.clone());
                }
                let v = if binders.len() == args.len() {
                    child.region(*body)?;
                    child.fields(region_parts(d, *body)?.2, count)?
                } else {
                    child.call_fields(region_parts(d, *body)?.2, &args[binders.len()..], count)?
                };
                let stms = child.stms;
                self.stms.extend(stms);
                Ok(v)
            }
            _ => Err(OptimizeError::Output(format!(
                "unsupported call {}",
                d.to_string(f)
            ))),
        }
    }

    fn argument(&mut self, id: TermId) -> Result<Value> {
        if let ("Tuple", [t, _]) = app(self.src.dag, id)? {
            if types::as_soa_tuple(types::strip_existentials(&self.ty(*t)?)).is_some() {
                return self.column_input(id);
            }
        }
        if self.projected(id)?.is_some_and(|xs| xs.iter().all(|v| !v.shape.is_empty())) {
            return self.column_input(id);
        }
        self.value(id)
    }
    fn column_width(&mut self, id: TermId) -> Result<SubExp> {
        let d = self.src.dag;
        if let ("Tuple", [_, items]) = app(d, id)? {
            let Some(&first) = vector(d, *items)?.first() else {
                return Err(invalid("column width"));
            };
            return self.column_width(first);
        }
        if let ("RangeValue", [_, items]) = app(d, id)? {
            let [_, length, ..] = vector(d, *items)? else {
                return Err(invalid("range width"));
            };
            return self.width(*length);
        }
        if let Some(columns) = self.projected(id)? {
            return columns
                .first()
                .and_then(|v| v.shape.first())
                .copied()
                .ok_or_else(|| invalid("column width"));
        }
        self.value(id)?.shape.first().copied().ok_or_else(|| invalid("column width"))
    }
    /// Keep a nested zip as columns until a lane consumes its row.
    fn column_input(&mut self, id: TermId) -> Result<Value> {
        let d = self.src.dag;
        let columns = if let ("Tuple", [_, items]) = app(d, id)? {
            vector(d, *items)?.iter().map(|&x| self.column_input(x)).collect::<Result<Vec<_>>>()?
        } else if let Some(xs) = self.projected(id)? {
            xs.to_vec()
        } else {
            return self.value(id);
        };
        let Some(first) = columns.first() else {
            return Err(invalid("array columns"));
        };
        let shape = first.shape.clone();
        if columns.iter().any(|v| v.shape.is_empty()) {
            return Err(invalid("scalar in zipped input"));
        }
        let ty = types::tuple(columns.iter().map(|v| v.ty.clone()).collect());
        let n = self.names.fresh();
        self.scope.columns.insert(n, columns);
        Ok(Value {
            atom: SubExp::Var(n),
            ty,
            shape,
            storage: None,
        })
    }
    fn read(&mut self, a: &Value, i: SubExp) -> Result<Value> {
        if let Some(columns) = self.scope.columns.get(&a.name()?).cloned() {
            let items = columns.iter().map(|v| self.read(v, i)).collect::<Result<Vec<_>>>()?;
            let ty = types::tuple(items.iter().map(|v| v.ty.clone()).collect());
            return self.apply(ty, OpTag::Tuple, &items);
        }
        if let Some((start, stride)) = self.scope.ranges.get(&a.name()?).cloned() {
            let i = self.convert(Value::scalar(i, types::u32()), start.ty.clone())?;
            let delta = self.binary(BinaryOperator::Multiply, i, stride)?;
            return self.binary(BinaryOperator::Add, start, delta);
        }
        let Some(t) = types::collection_element(&a.ty).or_else(|| types::array_elem(&a.ty).cloned()) else {
            return Err(invalid("array index type"));
        };
        let mut slice = vec![DimIndex::Fix(i)];
        let Some(rest) = a.shape.get(1..) else {
            // A fixed array projected from a packed product is an SSA value.
            // Index its aggregate directly without inventing a memory block.
            if types::fixed_collection_size(&a.ty).is_some() {
                return self.scalar(t, BasicOp::Index(a.name()?, slice));
            }
            return Err(OptimizeError::Output(format!(
                "missing index dimension for {:?}",
                a.ty
            )));
        };
        if rest.is_empty() {
            return self.scalar(t.clone(), BasicOp::Index(a.name()?, slice));
        }
        slice.extend(rest.iter().map(|&length| DimIndex::Slice {
            start: integer(0),
            length,
            stride: integer(1),
        }));
        let Some(array) = &a.storage else {
            return Err(invalid("array binding"));
        };
        let mut memory = array.clone();
        memory.lmad = memory.lmad.slice(&[DimIndex::Fix(i)]).ok_or_else(|| invalid("row rank"))?;
        let row = Value {
            atom: a.atom,
            ty: t.clone(),
            shape: rest.to_vec(),
            storage: Some(memory),
        };
        Ok(self
            .bind(
                vec![row],
                Exp::BasicOp(BasicOp::Index(a.name()?, slice)),
                Default::default(),
            )?
            .remove(0))
    }
    fn region_value(&mut self, r: TermId) -> Result<Value> {
        let id = region_parts(self.src.dag, r)?.2;
        self.region(r)?;
        self.value(id)
    }
    fn region(&mut self, r: TermId) -> Result<()> {
        let Some(body) = self.src.plan.schedules.get(&r) else {
            return Err(invalid("region schedule"));
        };
        if body.host.code.is_empty() {
            for e in &body.statements {
                self.event(r, e, None)?
            }
            return Ok(());
        }
        for stmt in &body.host.code {
            match &stmt.op {
                Instruction::Dispatch(k) => {
                    let mut segmented = false;
                    for &i in &stmt.statements {
                        let e = &body.statements[i];
                        let is_segment = matches!(app(self.src.dag, e.op)?.0, "Screma" | "ApplyWrites");
                        self.event(r, e, is_segment.then_some(k))?;
                        segmented |= is_segment;
                    }
                    if !segmented {
                        let roots = k
                            .outputs
                            .as_deref()
                            .unwrap_or_else(|| std::slice::from_ref(&body.packed_result));
                        let mut child = self.child();
                        let mut roots = roots.to_vec();
                        if let [root] = roots.as_slice() {
                            if let Some(fields) = child.src.plan.returned_fields.get(root).filter(|fs| {
                                fs.len() > 1 && fs.len() == child.scope.entry_outputs && k.outputs.is_none()
                            }) {
                                roots = fields.values().copied().collect()
                            }
                        }
                        let values = child.values(&roots)?;
                        let ts = values.iter().map(Value::value_type).collect::<Result<_>>()?;
                        let nested = child.finish(&values);
                        let exp = Exp::Op(Box::new(MemOp::Inner(HostOp::GpuBody(ts, nested))));
                        let out = self.bind(values, exp, grid_attrs(k, 1))?;
                        for (&id, v) in roots.iter().zip(out) {
                            self.scope.values.insert(id, v);
                        }
                    }
                }
                Instruction::Scalar(id) => {
                    for &i in &stmt.statements {
                        self.event(r, &body.statements[i], None)?
                    }
                    self.value(*id)?;
                }
                Instruction::Control => {
                    for &i in &stmt.statements {
                        self.event(r, &body.statements[i], None)?
                    }
                }
            }
        }
        Ok(())
    }
    fn event(&mut self, r: TermId, e: &Statement, kernel: Option<&Kernel>) -> Result<()> {
        let d = self.src.dag;
        if let Some(&s) = self.src.spans.get(&e.id) {
            self.span = s
        }
        let ts = e.slots.iter().map(|&t| self.ty(t)).collect::<Result<Vec<_>>>()?;
        let values = match app(d, e.op)? {
            ("Screma", [width, xs, steps, states, outputs]) => {
                let mut inputs = vec![];
                for &x in vector(d, *xs)? {
                    if app(d, x)?.0 == "Tuple" || self.projected(x)?.is_some() {
                        inputs.push(self.column_input(x)?);
                    } else if let ("RangeValue", [t, items]) = app(d, x)? {
                        let [start, len, rest @ ..] = vector(d, *items)? else {
                            return Err(invalid("range"));
                        };
                        let start = self.value(*start)?;
                        let stride = if let Some(&s) = rest.first() {
                            self.value(s)?
                        } else {
                            Value::scalar(SubExp::Constant(PrimValue::Int(IntValue::I32(1))), types::i32())
                        };
                        let n = self.names.fresh();
                        self.scope.ranges.insert(n, (start, stride));
                        let v = Value {
                            atom: SubExp::Var(n),
                            ty: self.ty(*t)?,
                            shape: vec![self.width(*len)?],
                            storage: None,
                        };
                        inputs.push(v);
                    } else {
                        inputs.push(self.value(x)?);
                    }
                }
                let width = self.width(*width)?;
                let traversal = Traversal {
                    r,
                    event: e,
                    inputs,
                    steps: vector(d, *steps)?,
                    states: vector(d, *states)?,
                    outputs: vector(d, *outputs)?,
                    width,
                };
                self.traversal(&traversal, kernel, ts)?
            }
            ("ForRange" | "WhileLoop", [p, i, body]) => {
                if let Some(header) = self.src.plan.host_loops.get(&(r, e.site)) {
                    self.host_loop(header, e, *i, *body)?
                } else {
                    self.loop_body(e, *p, *i, *body, product_arity(&ts))?
                }
            }
            ("Choose", [a, b]) => {
                let test = self.value(e.args[0])?;
                self.branch(test, *a, *b, true, product_arity(&ts))?
            }
            ("Call", [f]) => {
                if let ("Builtin", [_, builtin, _]) = app(d, *f)? {
                    let id = index(d, *builtin)?;
                    if id == catalog().known().slice.as_index() {
                        let [source, start, end] = e.args.as_slice() else {
                            return Err(invalid("slice operands"));
                        };
                        let mut a = self.value(*source)?;
                        let start = self.width(*start)?;
                        let end = self.width(*end)?;
                        let length = if start == integer(0) && a.shape.first() == Some(&end) {
                            end
                        } else {
                            let upper = self.arithmetic(BinOp::UMax(IntType::I64), start, end)?;
                            self.arithmetic(BinOp::Sub(IntType::I64, Overflow::Wrap), upper, start)?
                        };
                        let slice = vec![DimIndex::Slice {
                            start,
                            length,
                            stride: integer(1),
                        }];
                        let source = a.name()?;
                        let Some(mem) = a.storage.as_mut() else {
                            return Err(invalid("slice storage"));
                        };
                        mem.lmad = mem.lmad.slice(&slice).ok_or_else(|| invalid("slice rank"))?;
                        a.shape[0] = length;
                        a.ty = ts[0].clone();
                        self.bind(
                            vec![a],
                            Exp::BasicOp(BasicOp::Index(source, slice)),
                            Default::default(),
                        )?
                    } else if id == catalog().known().length.as_index() {
                        let [source] = e.args.as_slice() else {
                            return Err(invalid("length operands"));
                        };
                        let n = self.column_width(*source)?;
                        vec![self.convert(Value::scalar(n, extent_type()), ts[0].clone())?]
                    } else {
                        let args = self.values(&e.args)?;
                        vec![self.call(*f, &args)?]
                    }
                } else {
                    let args = e.args.iter().map(|&x| self.argument(x)).collect::<Result<Vec<_>>>()?;
                    self.call_fields(*f, &args, product_arity(&ts))?
                }
            }
            ("IndexAt", []) => {
                let mut a = self.value(e.args[0])?;
                for &x in &e.args[1..] {
                    let i = self.value(x)?;
                    a = self.read(&a, i.atom)?;
                }
                vec![a]
            }
            ("ExtentValue", []) => {
                let n = self.column_width(e.args[0])?;
                vec![self.convert(Value::scalar(n, extent_type()), ts[0].clone())?]
            }
            ("ApplyBinary", [op]) => {
                let a = self.value(e.args[0])?;
                let b = self.value(e.args[1])?;
                vec![self.binary(binary(d, *op)?, a, b)?]
            }
            ("ConvertTo", [ty]) => {
                let ty = self.ty(*ty)?;
                if let Some(fields) = types::as_soa_tuple(types::strip_existentials(&ty)) {
                    let args = self.fields(e.args[0], fields.len())?;
                    args.into_iter()
                        .zip(fields)
                        .map(|(x, t)| self.convert(x, t.clone()))
                        .collect::<Result<_>>()?
                } else {
                    let x = self.value(e.args[0])?;
                    vec![self.convert(x, ty)?]
                }
            }
            ("ChangeLayout", [layout]) => self.change_layout(e, *layout, &ts[0])?,
            ("ApplyWrites", [width, xs, steps, dest, action]) => {
                self.writes(r, e, kernel, [*width, *xs, *steps, *dest, *action], &ts)?
            }
            _ => {
                return Err(OptimizeError::Output(format!(
                    "unsupported event {}",
                    d.to_string(e.op)
                )))
            }
        };
        if e.slots.len() == 1 && values.len() > 1 {
            self.scope.products.insert((e.id, 0), values);
            return Ok(());
        }
        for (i, v) in values.into_iter().enumerate() {
            self.scope.results.insert((e.id, i), v);
        }
        Ok(())
    }
    fn host_loop(
        &mut self,
        header: &super::extract::HostLoop,
        event: &Statement,
        i: TermId,
        body: TermId,
    ) -> Result<Vec<Value>> {
        let d = self.src.dag;
        let mut context = mem::allocations::LoopContext::default();
        let mut params = vec![];
        let mut initial = vec![];
        let mut bindings = vec![];
        let mut seeds = vec![];
        for field in &header.fields {
            let seed = self.value(field.seed)?;
            let seed = self.dense(seed)?;
            seeds.push(seed.clone());
            let (param, out) = self.loop_param(seed, &mut context, &mut params)?;
            bindings.push((field.parameter, param));
            initial.push(out);
        }
        let mut child;
        let form = if event.args.len() > 1 {
            let bound = self.value(header.condition)?.atom;
            let index = self.names.typed(&types::i32());
            child = self.child();
            child.scope.symbols.insert(binder(d, i)?, Value::scalar(SubExp::Var(index), types::i32()));
            mem::LoopForm::For {
                index,
                ty: IntType::I32,
                bound,
            }
        } else {
            let mut init = self.child();
            for (field, seed) in header.fields.iter().zip(&seeds) {
                init.scope.values.insert(field.parameter, seed.clone());
            }
            let test = init.value(header.condition)?;
            let stms = init.stms;
            self.stms.extend(stms);
            let name = self.names.typed(&types::bool_type());
            params.push((
                Param {
                    name,
                    attrs: Default::default(),
                    dec: MemInfo::MemPrim(PrimType::Bool),
                },
                test.atom,
            ));
            initial.push(test);
            child = self.child();
            mem::LoopForm::While(name)
        };
        child.scope.values.extend(bindings);
        child.region(body)?;
        let mut back =
            header.fields.iter().map(|field| child.value(field.back)).collect::<Result<Vec<_>>>()?;
        if matches!(form, mem::LoopForm::While(_)) {
            child.scope.values.clear();
            for (field, v) in header.fields.iter().zip(&back) {
                child.scope.values.insert(field.parameter, v.clone());
            }
            back.push(child.value(header.condition)?);
        }
        let (body, params, pattern) = child.finish_loop(context, params, back)?;
        let mut values = self.bind_with(
            pattern,
            initial,
            Exp::Loop { params, form, body },
            [Attr::Name("host_loop".into())].into_iter().collect(),
        )?;
        values.truncate(header.fields.len());
        for (f, v) in header.fields.iter().zip(&values) {
            self.scope.values.insert(f.output, v.clone());
        }
        Ok(values)
    }
    fn loop_param(
        &mut self,
        mut out: Value,
        ctx: &mut mem::allocations::LoopContext,
        params: &mut Vec<(mem::FParam<GpuMem>, SubExp)>,
    ) -> Result<(Value, Value)> {
        let name = self.names.typed(&out.ty);
        let mut param = out.clone();
        param.atom = SubExp::Var(name);
        if let Some(storage) = &mut out.storage {
            let (input, dims, result) = ctx.array(self, storage.block, &mut out.shape);
            param.storage = Some(input);
            param.shape = dims;
            *storage = result;
        }
        params.push((
            Param {
                name,
                attrs: Default::default(),
                dec: param.dec(Uniqueness::Nonunique)?,
            },
            out.atom,
        ));
        Ok((param, out))
    }

    fn finish_loop(
        mut self,
        mut ctx: mem::allocations::LoopContext,
        params: Vec<(mem::FParam<GpuMem>, SubExp)>,
        back: Vec<Value>,
    ) -> Result<(
        Body<GpuMem>,
        Vec<(mem::FParam<GpuMem>, SubExp)>,
        mem::Pat<mem::LetDecMem>,
    )> {
        let mut results = vec![];
        for (v, (p, _)) in back.into_iter().zip(&params) {
            let v = self.dense(v)?;
            match (&v.storage, &p.dec) {
                (Some(a), MemInfo::MemArray { shape, .. }) if shape.len() == v.shape.len() => {
                    ctx.backedge(a, &v.shape)
                }
                (None, MemInfo::MemPrim(_)) => (),
                _ => return Err(invalid("loop array rank")),
            }
            results.push(result(v.atom));
        }
        if ctx.results.len() != ctx.params.len() || results.len() != params.len() {
            return Err(invalid("loop arity"));
        }
        ctx.params.extend(params);
        ctx.results.extend(results);
        Ok((
            Body {
                dec: (),
                stms: self.stms,
                results: ctx.results,
            },
            ctx.params,
            ctx.pattern,
        ))
    }

    fn loop_body(
        &mut self,
        e: &Statement,
        p: TermId,
        i: TermId,
        body: TermId,
        count: usize,
    ) -> Result<Vec<Value>> {
        let d = self.src.dag;
        let seeds = self.fields(e.args[0], count)?;
        let key = binder(d, p)?;
        let mut context = mem::allocations::LoopContext::default();
        let mut params = vec![];
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for seed in &seeds {
            let seed = self.dense(seed.clone())?;
            let (param, out) = self.loop_param(seed, &mut context, &mut params)?;
            inputs.push(param);
            outputs.push(out);
        }
        let bind = |scope: &mut Scope, values: Vec<Value>| {
            if let [v] = values.as_slice() {
                scope.symbols.insert(key, v.clone());
            } else {
                scope.parameters.insert(key, values);
            }
        };
        let mut child;
        let form = if e.args.len() > 1 {
            let bound = self.value(e.args[1])?.atom;
            let index = self.names.typed(&types::i32());
            child = self.child();
            child.scope.symbols.insert(binder(d, i)?, Value::scalar(SubExp::Var(index), types::i32()));
            mem::LoopForm::For {
                index,
                ty: IntType::I32,
                bound,
            }
        } else {
            let mut init = self.child();
            bind(&mut init.scope, seeds);
            let test = init.region_value(i)?;
            let stms = init.stms;
            self.stms.extend(stms);
            let name = self.names.typed(&types::bool_type());
            params.push((
                Param {
                    name,
                    attrs: Default::default(),
                    dec: MemInfo::MemPrim(PrimType::Bool),
                },
                test.atom,
            ));
            child = self.child();
            mem::LoopForm::While(name)
        };
        bind(&mut child.scope, inputs);
        child.region(body)?;
        let mut results = child.fields(region_parts(d, body)?.2, count)?;
        if matches!(form, mem::LoopForm::While(_)) {
            bind(&mut child.scope, results.clone());
            child.scope.values.clear();
            let test = child.region_value(i)?;
            outputs.push(test.clone());
            results.push(test);
        }
        let (body, params, pattern) = child.finish_loop(context, params, results)?;
        let mut bound = self.bind_with(
            pattern,
            outputs,
            Exp::Loop { params, form, body },
            Default::default(),
        )?;
        bound.truncate(count);
        Ok(bound)
    }

    fn lane(&mut self, id: TermId, xs: &[Value], steps: &[Value], i: SubExp) -> Result<Value> {
        self.series(id, xs, steps, i, &[])
    }
    fn series(
        &mut self,
        id: TermId,
        xs: &[Value],
        steps: &[Value],
        i: SubExp,
        states: &[Value],
    ) -> Result<Value> {
        let d = self.src.dag;
        match app(d, id)? {
            ("BoundValue", [x]) => self.argument(*x),
            ("IndexedElement", [k]) => {
                self.read(xs.get(index(d, *k)?).ok_or_else(|| invalid("lane operand"))?, i)
            }
            ("StepValue", [k]) => steps.get(index(d, *k)?).cloned().ok_or_else(|| invalid("lane step")),
            ("InclusiveState", [k]) => {
                states.get(index(d, *k)?).cloned().ok_or_else(|| invalid("inclusive state"))
            }
            ("FromLane", [x]) => self.lane(*x, xs, steps, i),
            ("ApplySeries", [f, x]) => {
                let x = self.series(*x, xs, steps, i, states)?;
                self.call(*f, &[x])
            }
            ("RowField" | "SeriesField", [base, k]) => {
                let x = self.series(*base, xs, steps, i, states)?;
                let Type::Constructed(_, fields) = types::strip_existentials(&x.ty) else {
                    return Err(invalid("row fields"));
                };
                let idx = index(d, *k)?;
                self.apply(
                    fields.get(idx).cloned().ok_or_else(|| invalid("row field"))?,
                    OpTag::Project { index: idx as u32 },
                    &[x],
                )
            }
            _ => Err(OptimizeError::Output(format!("unknown lane {}", d.to_string(id)))),
        }
    }
    fn lane_steps(&mut self, xs: &[Value], terms: &[TermId], i: SubExp) -> Result<Vec<Value>> {
        let d = self.src.dag;
        let mut steps = vec![];
        for &step in terms {
            let ("InvokeLane", [gate, f, refs]) = app(d, step)? else {
                return Err(invalid("lane step"));
            };
            if app(d, *gate)?.0 != "FullDomain" {
                return Err(OptimizeError::Unsupported("guarded lane"));
            }
            let args = vector(d, *refs)?
                .iter()
                .map(|&x| self.lane(x, xs, &steps, i))
                .collect::<Result<Vec<_>>>()?;
            steps.push(self.call(*f, &args)?);
        }
        Ok(steps)
    }
    fn row(&mut self, t: &Traversal<'_>, i: SubExp) -> Result<Vec<Value>> {
        let d = self.src.dag;
        let steps = self.lane_steps(&t.inputs, t.steps, i)?;
        t.outputs
            .iter()
            .map(|&output| {
                let source = match app(d, output)? {
                    ("WriteEach", [gate, v]) if app(d, *gate)?.0 == "FullDomain" => match app(d, *v)? {
                        ("InclusiveState", [k]) => state_input(d, t.states, *k)?,
                        _ => *v,
                    },
                    ("FinalValue", [k]) => state_input(d, t.states, *k)?,
                    _ => return Err(OptimizeError::Unsupported("compacted publication")),
                };
                self.lane(source, &t.inputs, &steps, i)
            })
            .collect()
    }
    fn combine(&mut self, state: TermId) -> Result<(mem::SegBinOp<GpuMem>, Value)> {
        let d = self.src.dag;
        let ("CarryStep", [_, seed, f, captures, _]) = app(d, state)? else {
            return Err(invalid("carry"));
        };
        let seed = self.value(*seed)?;
        let mut args = vec![];
        let mut params = vec![];
        for _ in 0..2 {
            // Both operands are live throughout the combine. Their views
            // cannot alias one another or the immutable neutral value.
            let name = self.names.typed(&seed.ty);
            let mut operand = Value {
                atom: SubExp::Var(name),
                ..seed.clone()
            };
            if seed.storage.is_some() {
                operand.storage = Some(self.allocate_array(&seed.ty, &seed.shape, Space::Default)?);
            }
            params.push(Param {
                name,
                attrs: Default::default(),
                dec: operand.dec(NoUniqueness)?,
            });
            args.push(operand);
        }
        args.extend(self.values(vector(d, *captures)?)?);
        let mut child = self.child();
        let value = child.call(*f, &args)?;
        let lambda = mem::Lambda {
            params,
            return_types: vec![value.value_type()?],
            body: child.finish(&[value]),
        };
        Ok((
            mem::SegBinOp {
                commutativity: mem::Commutativity::Noncommutative,
                lambda,
                neutral: vec![seed.atom],
                shape: vec![],
            },
            seed,
        ))
    }
    fn grid(&mut self, kernel: Option<&Kernel>) -> Result<(u32, SubExp)> {
        let (lanes, groups) = match kernel.map(|k| k.execution) {
            Some(
                StageExecution::GridStride { width, lanes } | StageExecution::Segmented { width, lanes },
            ) => {
                let width = self.width(width)?;
                let blocks = self.arithmetic(
                    BinOp::UDivUp(IntType::I64, Safety::Safe),
                    width,
                    integer(lanes.into()),
                )?;
                (
                    lanes,
                    self.arithmetic(BinOp::UMin(IntType::I64), blocks, integer(65_535))?,
                )
            }
            Some(StageExecution::OrderedTiles { width, lanes, groups }) => {
                self.width(width)?;
                (lanes, integer(groups.into()))
            }
            _ => (1, integer(1)),
        };
        Ok((lanes, groups))
    }
    fn local_fold(&mut self, t: &Traversal<'_>) -> Result<Vec<Value>> {
        let d = self.src.dag;
        let index = self.names.typed(&types::u32());
        let mut params = vec![];
        let mut context = mem::allocations::LoopContext::default();
        let mut outputs = vec![];
        let mut operands = vec![];
        for &state in t.states {
            let ("CarryStep", [_, seed, f, captures, _]) = app(d, state)? else {
                return Err(invalid("carry"));
            };
            let seed = self.value(*seed)?;
            let seed = self.dense(seed)?;
            let (param, output) = self.loop_param(seed, &mut context, &mut params)?;
            outputs.push(output);
            operands.push((*f, param, self.values(vector(d, *captures)?)?));
        }
        let mut child = self.child();
        let rows = child.row(t, SubExp::Var(index))?;
        if rows.len() != operands.len() {
            return Err(invalid("sequential reduction arity"));
        }
        let mut values = vec![];
        for ((f, acc, captures), x) in operands.into_iter().zip(rows) {
            let mut args = vec![acc, x];
            args.extend(captures);
            values.push(child.call(f, &args)?);
        }
        let (body, params, pattern) = child.finish_loop(context, params, values)?;
        let form = mem::LoopForm::For {
            index,
            ty: IntType::I64,
            bound: t.width,
        };
        self.bind_with(
            pattern,
            outputs,
            Exp::Loop { params, form, body },
            Default::default(),
        )
    }
    fn traversal(
        &mut self,
        t: &Traversal<'_>,
        kernel: Option<&Kernel>,
        ts: Vec<Type>,
    ) -> Result<Vec<Value>> {
        let d = self.src.dag;
        if kernel.is_none_or(|k| matches!(k.execution, StageExecution::SingleInvocation)) {
            for &output in t.outputs {
                if let ("WriteEach", [gate, _]) = app(d, output)? {
                    if app(d, *gate)?.0 == "WhereTrue" || !t.states.is_empty() {
                        return self.ordered_publication(t, kernel, &ts, *gate);
                    }
                }
            }
            for &state in t.states {
                if let ("CarryStep", [gate, ..]) = app(d, state)? {
                    if app(d, *gate)?.0 == "WhereTrue" {
                        return self.ordered_publication(t, kernel, &ts, *gate);
                    }
                }
            }
        }
        if kernel.is_none()
            && !t.states.is_empty()
            && t.outputs.iter().all(|&o| matches!(app(d, o), Ok(("FinalValue", _))))
        {
            return self.local_fold(t);
        }
        if let Some(i) = self.scope.row_index {
            if t.states.is_empty()
                && self.src.plan.schedules.get(&t.r).is_some_and(|s| {
                    s.returned_writer == Some(t.event.id)
                        || matches!(app(d,s.packed_result),Ok(("Result",[id,_])) if *id==t.event.id)
                })
            {
                self.scope.row_index = None;
                return self.row(t, i);
            }
        }
        let mut tail = vec![];
        if t.outputs.len() == 1 && self.src.plan.direct_rows.contains_key(&(t.event.op, t.event.site, 0)) {
            if let Some(&axes) = self.src.plan.allocation_tails.get(&(t.event.site, 0, 2)) {
                for &axis in vector(d, axes)? {
                    tail.push(self.width(axis)?);
                }
            }
        }
        let (lanes, groups) = self.grid(kernel)?;
        let schedule = kernel.and_then(|k| k.tile.as_ref());
        let passes = schedule.map_or(&[(TilePass::Whole, TileGrid::GroupGrid)][..], |s| &s.passes);
        let chunk = if schedule.is_some_and(|s| s.partial_per_group) {
            self.arithmetic(BinOp::UDivUp(IntType::I64, Safety::Safe), t.width, groups)?
        } else {
            t.width
        };
        let mut previous = vec![];
        for &(pass, grid) in passes {
            let mut ops = vec![];
            let mut seeds = vec![];
            for &state in t.states {
                let (op, seed) = self.combine(state)?;
                ops.push(op);
                seeds.push(seed)
            }
            let scan = match pass {
                TilePass::Whole => {
                    !ops.is_empty()
                        && t.outputs.iter().any(|&id| matches!(app(d, id), Ok(("WriteEach", _))))
                }
                TilePass::Prefix | TilePass::SeededPrefixes => true,
                TilePass::Chunks | TilePass::Fold => false,
            };
            let mut dims = match pass {
                TilePass::Chunks => vec![groups, chunk],
                TilePass::Fold | TilePass::Prefix => vec![groups],
                _ => vec![t.width],
            };
            dims.extend(&tail);
            let flat = self.names.typed(&types::u32());
            let space = mem::SegSpace {
                flat,
                dimensions: dims.iter().map(|&n| (self.names.typed(&types::u32()), n)).collect(),
            };
            let mut child = self.child();
            // The flat name is the physical worker used by expanded storage.
            // Logical coordinates advance independently on a virtualized grid.
            let i = if tail.is_empty() {
                let mut logical = SubExp::Var(space.dimensions[0].0);
                for &(axis, extent) in &space.dimensions[1..] {
                    let width = child.convert(Value::scalar(extent, extent_type()), types::u32())?;
                    let base = child.scalar(
                        types::u32(),
                        BasicOp::BinOp(BinOp::Mul(IntType::I32, Overflow::Wrap), logical, width.atom),
                    )?;
                    logical = child
                        .scalar(
                            types::u32(),
                            BasicOp::BinOp(
                                BinOp::Add(IntType::I32, Overflow::Wrap),
                                base.atom,
                                SubExp::Var(axis),
                            ),
                        )?
                        .atom;
                }
                logical
            } else {
                child.scope.row_index = Some(SubExp::Var(space.dimensions[1].0));
                SubExp::Var(space.dimensions[0].0)
            };
            let rows = match pass {
                TilePass::Fold | TilePass::Prefix => {
                    previous.iter().map(|v| child.read(v, i)).collect::<Result<Vec<_>>>()?
                }
                TilePass::Chunks => {
                    let limit = child.convert(Value::scalar(t.width, extent_type()), types::u32())?;
                    let cond = child.scalar(
                        types::bool_type(),
                        BasicOp::CmpOp(CmpOp::Ult(IntType::I32), i, limit.atom),
                    )?;
                    let mut inner = child.child();
                    let rows = inner.row(t, i)?;
                    let yes = inner.finish(&rows);
                    let no = Body {
                        dec: (),
                        stms: vec![],
                        results: seeds.iter().map(|v| result(v.atom)).collect(),
                    };
                    child.select(cond, yes, no, rows)?
                }
                TilePass::SeededPrefixes => {
                    let rows = child.row(t, i)?;
                    for ((op, partial), &state) in ops.iter_mut().zip(&previous).zip(t.states) {
                        let mut combine = child.child();
                        let n = combine.convert(Value::scalar(chunk, extent_type()), types::u32())?;
                        let rem = combine.scalar(
                            types::u32(),
                            BasicOp::BinOp(BinOp::UMod(IntType::I32, Safety::Safe), i, n.atom),
                        )?;
                        let zero = SubExp::Constant(PrimValue::Int(IntValue::I32(0)));
                        let start = combine.scalar(
                            types::bool_type(),
                            BasicOp::CmpOp(CmpOp::Eq(PrimType::Int(IntType::I32)), rem.atom, zero),
                        )?;
                        let after = combine.scalar(
                            types::bool_type(),
                            BasicOp::CmpOp(CmpOp::Ult(IntType::I32), zero, i),
                        )?;
                        let boundary = combine.scalar(
                            types::bool_type(),
                            BasicOp::BinOp(BinOp::LogAnd, start.atom, after.atom),
                        )?;
                        let mut load = combine.child();
                        let group = load.scalar(
                            types::u32(),
                            BasicOp::BinOp(BinOp::UDiv(IntType::I32, Safety::Safe), i, n.atom),
                        )?;
                        let prev = load.scalar(
                            types::u32(),
                            BasicOp::BinOp(
                                BinOp::Sub(IntType::I32, Overflow::Wrap),
                                group.atom,
                                SubExp::Constant(PrimValue::Int(IntValue::I32(1))),
                            ),
                        )?;
                        let prefix = load.read(partial, prev.atom)?;
                        let yes = load.finish(std::slice::from_ref(&prefix));
                        let no = Body {
                            dec: (),
                            stms: vec![],
                            results: vec![result(SubExp::Var(op.lambda.params[0].name))],
                        };
                        let mut args = combine.select(boundary.clone(), yes, no, vec![prefix])?;
                        args.push(Value::scalar(
                            SubExp::Var(op.lambda.params[1].name),
                            args[0].ty.clone(),
                        ));
                        let ("CarryStep", [_, _, f, captures, _]) = app(d, state)? else {
                            return Err(invalid("carry"));
                        };
                        args.extend(combine.values(vector(d, *captures)?)?);
                        let v = combine.call(*f, &args)?;
                        op.lambda.body = combine.finish(&[v]);
                    }
                    rows
                }
                TilePass::Whole => child.row(t, i)?,
            };
            let body = mem::KernelBody {
                dec: (),
                stms: child.stms,
                results: rows
                    .iter()
                    .map(|v| KernelResult::Returns(mem::ResultManifest::MaySimplify, vec![], v.atom))
                    .collect(),
            };
            let row_types = rows.iter().map(Value::value_type).collect::<Result<Vec<_>>>()?;
            let blocks = match grid {
                TileGrid::OneGroup => integer(1),
                TileGrid::GroupGrid => groups,
            };
            let level = mem::SegLevel::Thread(
                mem::SegVirt::Virtualized,
                Some(mem::KernelGrid {
                    num_blocks: mem::NumBlocks(blocks),
                    block_size: mem::BlockSize(integer(lanes.into())),
                }),
            );
            let reduced = if scan { 0 } else { ops.len() };
            let seg = if ops.is_empty() {
                SegOp::SegMap(level, space, row_types, body)
            } else if scan {
                SegOp::SegScan(level, space, row_types, body, ops)
            } else {
                SegOp::SegRed(level, space, row_types, body, ops)
            };
            let partial = matches!(pass, TilePass::Chunks | TilePass::Prefix);
            let mut values = vec![];
            for (j, row) in rows.into_iter().enumerate() {
                let mut shape = dims[..dims.len() - usize::from(j < reduced)].to_vec();
                shape.extend(&row.shape);
                let ty = if partial {
                    types::unsized_array(row.ty.clone(), types::array_variant_view(), types::no_buffer())
                } else if let Some(ty) = ts.get(j).filter(|_| ts.len() == t.outputs.len()) {
                    ty.clone()
                } else {
                    let Type::Constructed(_, fields) = types::strip_existentials(&ts[0]) else {
                        return Err(invalid("result fields"));
                    };
                    fields.get(j).cloned().ok_or_else(|| invalid("result field"))?
                };
                let storage = if shape.is_empty() {
                    None
                } else {
                    Some(self.destination(t, j, &ty, &shape, partial)?)
                };
                values.push(Value {
                    atom: row.atom,
                    shape,
                    storage,
                    ty,
                });
            }
            let mut attrs = kernel.map(|k| grid_attrs(k, lanes)).unwrap_or_default();
            if schedule.is_some() {
                attrs.insert(Attr::Name(format!("{pass:?}")));
            }
            previous = self.bind(values, Exp::Op(Box::new(MemOp::Inner(HostOp::SegOp(seg)))), attrs)?;
        }
        Ok(previous)
    }
    fn select(
        &mut self,
        test: Value,
        yes: Body<GpuMem>,
        no: Body<GpuMem>,
        values: Vec<Value>,
    ) -> Result<Vec<Value>> {
        let dec = mem::MatchDec {
            sort: mem::MatchSort::Normal,
            returns: values.iter().map(|v| v.returns(NoUniqueness, None)).collect::<Result<_>>()?,
        };
        self.bind(
            values,
            Exp::Match {
                scrutinees: vec![test.atom],
                cases: vec![Case {
                    pattern: vec![Some(PrimValue::Bool(true))],
                    body: yes,
                }],
                default: no,
                dec,
            },
            Default::default(),
        )
    }
    fn destination(
        &mut self,
        t: &Traversal<'_>,
        j: usize,
        ty: &Type,
        shape: &[SubExp],
        partial: bool,
    ) -> Result<ArrayIn> {
        let plan = self.src.plan;
        let e = t.event;
        if partial {
            return self.allocate_array(ty, shape, Space::Default);
        }
        let mut space = Space::Default;
        match plan.intermediate.get(&(t.r, e.site, j)) {
            Some(IntermediateStorage::Input(binding)) => {
                return self
                    .scope
                    .input_blocks
                    .get(binding)
                    .cloned()
                    .ok_or_else(|| invalid("borrowed input"))
            }
            Some(IntermediateStorage::Borrow) => {
                return t
                    .inputs
                    .first()
                    .and_then(|v| v.storage.as_ref())
                    .cloned()
                    .ok_or_else(|| invalid("borrowed array"))
            }
            Some(IntermediateStorage::Workgroup { id, elements }) => {
                space = Space::Named(format!("workgroup_{id}_{elements}"))
            }
            Some(IntermediateStorage::Output(index)) => {
                if let Some(&block) = self.scope.output_blocks.get(index) {
                    return Ok(ArrayIn::dense(block, shape));
                }
                let block = self.allocate_array(ty, shape, Space::Default)?.block;
                self.scope.output_blocks.insert(*index, block);
                return Ok(ArrayIn::dense(block, shape));
            }
            Some(IntermediateStorage::Scratch) | None => {}
        }
        self.allocate_array(ty, shape, space)
    }
}
struct Traversal<'a> {
    r: TermId,
    event: &'a Statement,
    inputs: Vec<Value>,
    steps: &'a [TermId],
    states: &'a [TermId],
    outputs: &'a [TermId],
    width: SubExp,
}
fn state_input(d: &TermDag, states: &[TermId], k: TermId) -> Result<TermId> {
    let &id = states.get(index(d, k)?).ok_or_else(|| invalid("state index"))?;
    let ("CarryStep", [_, _, _, _, x]) = app(d, id)? else {
        return Err(invalid("carry"));
    };
    Ok(*x)
}
fn grid_attrs(k: &Kernel, lanes: u32) -> mem::Attrs {
    let mut attrs = mem::Attrs::new();
    attrs.insert(Attr::Compound("lanes".into(), vec![Attr::Int(lanes.into())]));
    if let Some(grid) = k.grid {
        attrs.insert(Attr::Compound(
            "grid".into(),
            grid.map(|x| Attr::Int(x.into())).to_vec(),
        ));
    }
    attrs
}
fn binary(d: &TermDag, id: TermId) -> Result<BinaryOperator> {
    let ("Binary", [name]) = app(d, id)? else {
        return Err(invalid("binary operator"));
    };
    BinaryOperator::try_from(text(d, *name)?).map_err(|_| invalid("operator symbol"))
}
fn symbol(d: &TermDag, id: TermId) -> Result<SymbolId> {
    let ("Sym", [n]) = app(d, id)? else {
        return Err(invalid("symbol"));
    };
    Ok(SymbolId(
        u32::try_from(number(d, *n)?).map_err(|_| invalid("symbol id"))?,
    ))
}
fn binder(d: &TermDag, id: TermId) -> Result<SymbolId> {
    let ("Bind", [s, _]) = app(d, id)? else {
        return Err(invalid("binder"));
    };
    symbol(d, *s)
}
fn intrinsic(d: &TermDag, id: TermId, overload: TermId) -> Result<Tag> {
    let Some(def) = catalog().defs().get(index(d, id)?) else {
        return Err(invalid("builtin"));
    };
    Ok(OpTag::Intrinsic {
        id: def.id,
        overload_idx: index(d, overload)?,
    })
}

fn function(
    src: &Source<'_>,
    names: &mut Names,
    name: &str,
    abi: &mut mem::EntryInterface,
    root: Option<TermId>,
) -> Result<mem::FunDef<GpuMem>> {
    let mut b = Builder {
        src,
        names,
        scope: Scope::default(),
        stms: vec![],
        span: Span::generated(),
    };
    let mut params = vec![];
    let mut entry = mem::EntryPoint {
        name: name.to_owned(),
        params: vec![],
        results: vec![],
    };
    for (j, (sym, ty)) in abi.params.iter_mut().enumerate() {
        let mut shape = vec![];
        let input = &abi.inputs[j];
        for (axis, dim) in types::rectangular_axes(ty).0.into_iter().enumerate() {
            let n = if let Type::Constructed(TypeName::Size(n), _) = dim {
                integer(*n as i64)
            } else {
                let expr = if let Some(expr) = abi.input_axes[j].get(axis) {
                    expr.clone()
                } else {
                    // A graphics input can be an exported compute buffer. Its
                    // descriptor names rows directly, without RectangularInput.
                    let Some(binding) = input.storage_binding() else {
                        return Err(invalid("dynamic storage dimension"));
                    };
                    let (dims, leaf) = types::rectangular_axes(ty);
                    let Some(stride) = storage_elem_stride(&storage_value_type(leaf)) else {
                        return Err(invalid("input element stride"));
                    };
                    let fixed = dims
                        .iter()
                        .map(|dim| match dim {
                            Type::Constructed(TypeName::Size(n), _) => u32::try_from(*n).ok(),
                            _ => None,
                        })
                        .collect::<Vec<_>>();
                    let row = fixed[1..].iter().try_fold(stride, |n, d| n.checked_mul((*d)?));
                    if let Some(bytes) = row.filter(|&n| axis == 0 && n > 0) {
                        buffer_length(binding, bytes)
                    } else {
                        crate::host::ScalarExpr::InputDimension {
                            source: binding.into(),
                            axis,
                            stride,
                            dimensions: fixed,
                        }
                    }
                };
                let name = b.names.typed(&extent_type());
                abi.dimensions.insert(name, expr);
                params.push(Param {
                    name,
                    attrs: Default::default(),
                    dec: MemInfo::MemPrim(PrimType::Int(IntType::I64)),
                });
                SubExp::Var(name)
            };
            shape.push(n);
        }
        let storage = if shape.is_empty() {
            None
        } else {
            let block = b.names.fresh();
            params.push(Param {
                name: block,
                attrs: Default::default(),
                dec: MemInfo::MemMem(Space::Default),
            });
            if let Some(binding) = input.storage_binding() {
                b.scope.input_blocks.insert(binding, ArrayIn::dense(block, &shape));
            }
            Some(ArrayIn {
                block,
                lmad: Lmad::dense(&shape),
            })
        };
        let n = b.names.typed(ty);
        let v = Value {
            atom: SubExp::Var(n),
            ty: ty.clone(),
            shape,
            storage,
        };
        params.push(Param {
            name: n,
            attrs: Default::default(),
            dec: v.dec(Uniqueness::Nonunique)?,
        });
        entry.params.push(mem::EntryParam {
            name: input.name.clone(),
            uniqueness: Uniqueness::Nonunique,
            ty: v.interface_type()?,
        });
        b.scope.symbols.insert(*sym, v);
        *sym = n;
    }
    let mut values = vec![];
    if let Some(r) = root {
        b.scope.entry_outputs = abi.outputs.len();
        let schedule = &src.plan.schedules[&r];
        if src.plan.host_entries.contains(name) {
            for e in &schedule.statements {
                b.event(r, e, None)?;
            }
        } else {
            b.region(r)?;
        }
        for &size in &schedule.host.checks {
            let width = b.value(size)?;
            if width.ty == types::i32() {
                let zero = SubExp::Constant(PrimValue::Int(IntValue::I32(0)));
                let check = b.scalar(
                    types::bool_type(),
                    BasicOp::CmpOp(CmpOp::Sle(IntType::I32), zero, width.atom),
                )?;
                let msg = vec![
                    mem::ErrorMsgPart::String("negative array length".into()),
                    mem::ErrorMsgPart::Value(PrimType::Int(IntType::I32), width.atom),
                ];
                b.scalar(types::unit(), BasicOp::Assert(check.atom, msg))?;
            }
        }
        let id = schedule.packed_result;
        let count = match &abi.stage {
            mem::Stage::Compute => abi.outputs.len(),
            mem::Stage::Vertex { outputs, .. } | mem::Stage::Fragment { outputs, .. } => outputs.len(),
            mem::Stage::Empty => 0,
        };
        if count > 0 {
            values = b.fields(id, count)?;
        }
        if values.len() != count {
            return Err(invalid("entry result count"));
        }
    }
    // The public buffer descriptor cannot carry a slice offset or permutation.
    // Copy views into their declared output unless Egglog proved input backing.
    for (v, output) in values.iter_mut().zip(&abi.outputs) {
        let Some(array) = &v.storage else { continue };
        if output.input_backed {
            continue;
        }
        if b.scope.input_blocks.values().any(|m| m.block == array.block)
            || array.lmad != Lmad::dense(&v.shape)
        {
            let op = BasicOp::Manifest(v.name()?, (0..v.shape.len()).collect());
            *v = b.array(
                v.ty.clone(),
                v.shape.clone(),
                None,
                Space::Default,
                Exp::BasicOp(op),
            )?;
        }
    }
    let mut blocks = vec![];
    for v in &values {
        if let Some(a) = &v.storage {
            if !params.iter().any(|p| p.name == a.block) && !blocks.contains(&a.block) {
                blocks.push(a.block)
            }
        }
    }
    let mut return_types = blocks
        .iter()
        .enumerate()
        .map(|(i, _)| (MemInfo::MemMem(Space::Default), aliases(i)))
        .collect::<Vec<_>>();
    for v in &values {
        let position = v.storage.as_ref().and_then(|a| blocks.iter().position(|&n| n == a.block));
        let mut als = aliases(return_types.len());
        if let Some(array) = &v.storage {
            als.param_aliases = params
                .iter()
                .enumerate()
                .filter_map(|(i, p)| {
                    matches!(&p.dec,MemInfo::MemArray{memory,..} if memory.block==array.block).then_some(i)
                })
                .collect();
        }
        return_types.push((v.returns(Uniqueness::Nonunique, position)?, als));
        entry.results.push(mem::EntryResult {
            ty: v.interface_type()?,
            uniqueness: Uniqueness::Nonunique,
        });
    }
    let mut body = b.finish(&values);
    body.results.splice(..0, blocks.into_iter().map(|n| result(SubExp::Var(n))));
    Ok(mem::FunDef {
        entry_point: Some(entry),
        attrs: if src.plan.host_entries.contains(name) {
            [Attr::Name("host".into())].into_iter().collect()
        } else {
            Default::default()
        },
        name: name.to_owned(),
        return_types,
        params,
        body,
    })
}

pub(super) fn from_planned(program: Program<InterfacesPrepared>) -> Result<mem::Module> {
    let Program {
        graph,
        metadata,
        first_scratch_binding,
        types,
        stage: InterfacesPrepared(selected),
    } = program;
    drop(graph);
    let src = Source {
        dag: &selected.dag,
        types: types.arena(),
        spans: &selected.spans,
        definitions: &selected.definitions,
        plan: &selected.physical,
    };
    for (symbol, _) in &selected.functions {
        if !src.definitions.contains_key(symbol) {
            return Err(invalid("linked function definition"));
        }
    }
    let mut names = Names::default();
    let mut entries = LookupMap::default();
    let mut functions = vec![];
    if selected.entries.is_empty() {
        return Err(invalid("program entry"));
    }
    for entry in selected.entries {
        let ("EntryDef", [key, _]) = app(src.dag, entry)? else {
            return Err(invalid("entry definition"));
        };
        let name = text(src.dag, *key)?;
        let storage = src.plan.compute_outputs.get(name).copied();
        let (mut abi, root) = interface::interface(src.dag, src.types, entry, storage)?;
        functions.push(function(&src, &mut names, name, &mut abi, root)?);
        entries.insert(name.to_owned(), abi);
    }
    Ok(mem::Module {
        program: mem::GpuMemProgram {
            opaque_types: vec![],
            constants: vec![],
            functions,
        },
        entries,
        metadata,
        first_scratch_binding,
        types: names.types,
        intrinsics: names.intrinsics,
    })
}
#[cfg(test)]
pub(super) fn scalar_body(
    dag: &TermDag,
    types: &IdArena<u32, Type>,
    root: TermId,
    params: &[(SymbolId, PrimType)],
) -> Result<Body<GpuMem>> {
    let src = Source {
        dag,
        types,
        spans: &Default::default(),
        definitions: &Default::default(),
        plan: &Default::default(),
    };
    let mut b = Builder {
        src: &src,
        names: &mut Names::default(),
        scope: Scope::default(),
        stms: vec![],
        span: Span::generated(),
    };
    for &(s, t) in params {
        let ty = match t {
            PrimType::Bool => types::bool_type(),
            PrimType::Int(IntType::I32) => types::i32(),
            _ => return Err(invalid("test parameter")),
        };
        let n = b.names.typed(&ty);
        b.scope.symbols.insert(s, Value::scalar(SubExp::Var(n), ty));
    }
    let v = b.value(region_parts(dag, root)?.2)?;
    Ok(b.finish(&[v]))
}
