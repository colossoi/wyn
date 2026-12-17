//! Typed primitive operators shared by basic operations and symbolic index expressions.
//! Signedness belongs to the operation. A bit pattern can be used at either signedness.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntType {
    I8,
    I16,
    I32,
    I64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatType {
    F16,
    F32,
    F64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrimType {
    /// A Wyn ABI aggregate is indivisible for storage transformations.
    /// Its binding carries the logical field types used for code generation.
    Packed {
        bytes: u32,
    },
    Int(IntType),
    Float(FloatType),
    Bool,
    Unit,
}

impl PrimType {
    /// Size of one explicit-memory element. Unit has no payload.
    pub const fn byte_width(self) -> i64 {
        match self {
            Self::Unit => 0,
            Self::Packed { bytes } => bytes as i64,
            Self::Int(IntType::I8) | Self::Bool => 1,
            Self::Int(IntType::I16) | Self::Float(FloatType::F16) => 2,
            Self::Int(IntType::I32) | Self::Float(FloatType::F32) => 4,
            Self::Int(IntType::I64) | Self::Float(FloatType::F64) => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntValue {
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
}

/// IEEE bit patterns preserve the payload and sign of a literal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatValue {
    F16(u16),
    F32(u32),
    F64(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrimValue {
    Int(IntValue),
    Float(FloatValue),
    Bool(bool),
    Unit,
}

impl PrimValue {
    pub const fn ty(self) -> PrimType {
        match self {
            Self::Int(IntValue::I8(_)) => PrimType::Int(IntType::I8),
            Self::Int(IntValue::I16(_)) => PrimType::Int(IntType::I16),
            Self::Int(IntValue::I32(_)) => PrimType::Int(IntType::I32),
            Self::Int(IntValue::I64(_)) => PrimType::Int(IntType::I64),
            Self::Float(FloatValue::F16(_)) => PrimType::Float(FloatType::F16),
            Self::Float(FloatValue::F32(_)) => PrimType::Float(FloatType::F32),
            Self::Float(FloatValue::F64(_)) => PrimType::Float(FloatType::F64),
            Self::Bool(_) => PrimType::Bool,
            Self::Unit => PrimType::Unit,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Safety {
    Unsafe,
    Safe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Overflow {
    Wrap,
    Undefined,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnOp {
    Neg(PrimType),
    Complement(IntType),
    Abs(IntType),
    FAbs(FloatType),
    SSignum(IntType),
    USignum(IntType),
    FSignum(FloatType),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add(IntType, Overflow),
    FAdd(FloatType),
    Sub(IntType, Overflow),
    FSub(FloatType),
    Mul(IntType, Overflow),
    FMul(FloatType),
    UDiv(IntType, Safety),
    UDivUp(IntType, Safety),
    SDiv(IntType, Safety),
    SDivUp(IntType, Safety),
    FDiv(FloatType),
    FMod(FloatType),
    UMod(IntType, Safety),
    SMod(IntType, Safety),
    SQuot(IntType, Safety),
    SRem(IntType, Safety),
    SMin(IntType),
    UMin(IntType),
    FMin(FloatType),
    SMax(IntType),
    UMax(IntType),
    FMax(FloatType),
    Shl(IntType),
    LShr(IntType),
    AShr(IntType),
    And(IntType),
    Or(IntType),
    Xor(IntType),
    Pow(IntType),
    FPow(FloatType),
    LogAnd,
    LogOr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Eq(PrimType),
    Ult(IntType),
    Ule(IntType),
    Slt(IntType),
    Sle(IntType),
    FLt(FloatType),
    FLe(FloatType),
    LLt,
    LLe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConvOp {
    ZExt(IntType, IntType),
    SExt(IntType, IntType),
    FPConv(FloatType, FloatType),
    FPToUI(FloatType, IntType),
    FPToSI(FloatType, IntType),
    UIToFP(IntType, FloatType),
    SIToFP(IntType, FloatType),
    FPToBits(FloatType),
    BitsToFP(FloatType),
    IToB(IntType),
    BToI(IntType),
    FToB(FloatType),
    BToF(FloatType),
}

impl ConvOp {
    pub const fn result_type(self) -> PrimType {
        match self {
            Self::SExt(_, i)
            | Self::ZExt(_, i)
            | Self::FPToUI(_, i)
            | Self::FPToSI(_, i)
            | Self::BToI(i) => PrimType::Int(i),
            Self::FPToBits(FloatType::F16) => PrimType::Int(IntType::I16),
            Self::FPToBits(FloatType::F32) => PrimType::Int(IntType::I32),
            Self::FPToBits(FloatType::F64) => PrimType::Int(IntType::I64),
            Self::FPConv(_, f)
            | Self::SIToFP(_, f)
            | Self::UIToFP(_, f)
            | Self::BToF(f)
            | Self::BitsToFP(f) => PrimType::Float(f),
            Self::IToB(_) | Self::FToB(_) => PrimType::Bool,
        }
    }
}

/// Atomic operations over a scalar integer place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AtomicOp {
    Load,
    Add,
    SignedMin,
    UnsignedMin,
    SignedMax,
    UnsignedMax,
    And,
    Or,
    Xor,
    Exchange,
    CompareExchange,
}

impl AtomicOp {
    pub const fn value_arity(self) -> usize {
        match self {
            Self::Load => 0,
            Self::CompareExchange => 2,
            _ => 1,
        }
    }
}
