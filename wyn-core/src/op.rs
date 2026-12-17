//! Operator tags used by scalar evaluation and SSA instructions.
//!
//! Each variant identifies a kind of operation; operands are carried
//! separately:
//! - In SSA:  as `Vec<ValueRef>` inside `InstKind::Op { tag, operands }`.
//!
//! ## Operand layout per tag
//!
//! - `Int` / `Uint` / `Float` / `Bool` / `Unit` / `AddressableConstant`: 0
//! - `BinOp(_)`: `[lhs, rhs]`
//! - `UnaryOp(_)`: `[operand]`
//! - `Tuple` / `Vector` / `ArrayLit`: element operands in order
//! - `ArrayRange { has_step }`: `[start, len]` or `[start, len, step]`
//! - `Project { index }`: `[base]`
//! - `Index`: `[base, index]`
//! - `Materialize`: `[value]`
//! - `DynamicExtract`: `[base, index]`
//! - `Call(function)` / `Intrinsic { .. }`: variable-arity arg list
//! - `StorageImageLoad(resource)`: `[coord]`
//! - `StorageImageStore(resource)`: `[coord, texel]`
//! - `StorageView(Storage)`: `[offset, dimension_lengths...]`
//! - `StorageView(Inherited)`: `[offset, dimension_lengths..., parent]`
//! - `StorageViewLen`: `[view]`

use crate::builtins;
use crate::BindingRef;

pub mod primitive;

/// Index into the SSA program's table of promoted addressable constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AddressableConstantId(pub u32);

/// Structurally resolved binary operator.
///
/// The parser may temporarily carry an operator token as text, but TLC and all
/// later IRs use this closed representation. Backends dispatch on variants and
/// use [`BinaryOperator::symbol`] only when rendering output or diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOperator {
    Add,
    Subtract,
    Multiply,
    Divide,
    Remainder,
    FloorDivide,
    FloorRemainder,
    Power,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    LogicalAnd,
    LogicalOr,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    ShiftLeft,
    ShiftRight,
    ShiftRightLogical,
}

/// Sufficient conditions for evaluating a binary operation outside its original guard.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Speculation {
    Always,
    PositiveDivisor,
    Guarded,
}

impl BinaryOperator {
    pub const fn is_speculatable(self) -> bool {
        matches!(self.speculation(), Speculation::Always)
    }

    pub(crate) const fn speculation(self) -> Speculation {
        match self {
            Self::Divide | Self::Remainder | Self::FloorDivide | Self::FloorRemainder => {
                Speculation::PositiveDivisor
            }
            Self::Power | Self::ShiftLeft | Self::ShiftRight | Self::ShiftRightLogical => {
                Speculation::Guarded
            }
            Self::Add
            | Self::Subtract
            | Self::Multiply
            | Self::Equal
            | Self::NotEqual
            | Self::Less
            | Self::LessEqual
            | Self::Greater
            | Self::GreaterEqual
            | Self::LogicalAnd
            | Self::LogicalOr
            | Self::BitwiseAnd
            | Self::BitwiseOr
            | Self::BitwiseXor => Speculation::Always,
        }
    }

    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Subtract => "-",
            Self::Multiply => "*",
            Self::Divide => "/",
            Self::Remainder => "%",
            Self::FloorDivide => "//",
            Self::FloorRemainder => "%%",
            Self::Power => "**",
            Self::Equal => "==",
            Self::NotEqual => "!=",
            Self::Less => "<",
            Self::LessEqual => "<=",
            Self::Greater => ">",
            Self::GreaterEqual => ">=",
            Self::LogicalAnd => "&&",
            Self::LogicalOr => "||",
            Self::BitwiseAnd => "&",
            Self::BitwiseOr => "|",
            Self::BitwiseXor => "^",
            Self::ShiftLeft => "<<",
            Self::ShiftRight => ">>",
            Self::ShiftRightLogical => ">>>",
        }
    }
}

impl TryFrom<&str> for BinaryOperator {
    type Error = ();

    fn try_from(symbol: &str) -> Result<Self, Self::Error> {
        Ok(match symbol {
            "+" => Self::Add,
            "-" => Self::Subtract,
            "*" => Self::Multiply,
            "/" => Self::Divide,
            "%" => Self::Remainder,
            "//" => Self::FloorDivide,
            "%%" => Self::FloorRemainder,
            "**" => Self::Power,
            "==" => Self::Equal,
            "!=" => Self::NotEqual,
            "<" => Self::Less,
            "<=" => Self::LessEqual,
            ">" => Self::Greater,
            ">=" => Self::GreaterEqual,
            "&&" => Self::LogicalAnd,
            "||" => Self::LogicalOr,
            "&" => Self::BitwiseAnd,
            "|" => Self::BitwiseOr,
            "^" => Self::BitwiseXor,
            "<<" => Self::ShiftLeft,
            ">>" => Self::ShiftRight,
            ">>>" => Self::ShiftRightLogical,
            _ => return Err(()),
        })
    }
}

impl std::fmt::Display for BinaryOperator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.symbol())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOperator {
    Negate,
    LogicalNot,
}

impl UnaryOperator {
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Negate => "-",
            Self::LogicalNot => "!",
        }
    }
}

impl TryFrom<&str> for UnaryOperator {
    type Error = ();

    fn try_from(symbol: &str) -> Result<Self, Self::Error> {
        match symbol {
            "-" => Ok(Self::Negate),
            "!" => Ok(Self::LogicalNot),
            _ => Err(()),
        }
    }
}

impl std::fmt::Display for UnaryOperator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.symbol())
    }
}

/// Operator identity with resource and call-target types selected by the IR.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum OpTag<R, C> {
    /// Signed integer literal (i8, i16, i32, i64).
    Int(String),
    /// Unsigned integer literal (u8, u16, u32, u64).
    Uint(String),
    Float(String),
    Bool(bool),
    Unit,
    BinOp(BinaryOperator),
    UnaryOp(UnaryOperator),
    Tuple,
    Vector,
    ArrayLit,
    ArrayRange {
        has_step: bool,
    },
    Project {
        index: u32,
    },
    Index,
    Materialize,
    /// Operand-free reference to a module-level, addressable constant value.
    AddressableConstant(AddressableConstantId),
    DynamicExtract,
    Call(C),
    Intrinsic {
        id: builtins::BuiltinId,
        overload_idx: usize,
    },
    /// Read a storage image whose resource is fixed by region
    /// monomorphization. The image handle is absent from the runtime operands.
    StorageImageLoad(R),
    /// Write a storage image whose resource is fixed by region
    /// monomorphization. Runtime operands are coordinate and texel only.
    StorageImageStore(R),
    /// Storage buffer view creation. The `Inherited` parent (if any) is
    /// carried in the operands tail, not in this tag, so equivalent views
    /// with the same backing source hash-cons together.
    StorageView(PureViewSource<R>),
    StorageViewLen,
}

/// Hashable variant of `ViewSource` for use inside an `OpTag`. Drops the
/// `ValueId` from `Inherited` — that parent is stored as an operand in the
/// containing `ValueKind::Pure` or `InstKind::Op`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum PureViewSource<R = BindingRef> {
    Storage(R),
    Inherited,
    /// Workgroup-shared array, `id`-th in the entry, of `count` elements.
    /// Unlike Storage there is no descriptor binding — the backend declares
    /// a module-scope `array<T, count>` in workgroup storage. The element
    /// type comes from the view's result type. Emitted by the
    /// workgroup-parallel reduce phase 2.
    /// The defining instruction starts an uninitialized logical lifetime;
    /// storage reuse relies on retaining that instruction's block placement.
    Workgroup {
        id: u32,
        count: u32,
    },
}

impl<R> PureViewSource<R> {
    pub fn try_map_resource<S, E>(
        self,
        map: &mut impl FnMut(R) -> Result<S, E>,
    ) -> Result<PureViewSource<S>, E> {
        Ok(match self {
            PureViewSource::Storage(resource) => PureViewSource::Storage(map(resource)?),
            PureViewSource::Inherited => PureViewSource::Inherited,
            PureViewSource::Workgroup { id, count } => PureViewSource::Workgroup { id, count },
        })
    }
}

impl<R, C> OpTag<R, C> {
    /// May execute on a path where this operation was previously absent.
    pub(crate) fn is_speculatable(&self) -> bool {
        match self {
            Self::BinOp(op) => op.is_speculatable(),
            Self::Intrinsic { id, overload_idx } => {
                crate::builtins::by_id(*id).is_speculatable(*overload_idx)
            }
            Self::Int(_)
            | Self::Uint(_)
            | Self::Float(_)
            | Self::Bool(_)
            | Self::Unit
            | Self::UnaryOp(_)
            | Self::Tuple
            | Self::Vector
            | Self::ArrayLit
            | Self::Project { .. }
            | Self::Materialize => true,
            _ => false,
        }
    }

    /// A dominating computation already evaluated these operands under its guard.
    pub(crate) fn is_reusable(&self) -> bool {
        match self {
            Self::BinOp(_) => true,
            Self::Intrinsic { id, overload_idx } => crate::builtins::by_id(*id).is_reusable(*overload_idx),
            _ => self.is_speculatable(),
        }
    }

    /// Resource identity carried directly by this operator, excluding
    /// resource handles represented by ordinary operands.
    pub fn referenced_resource(&self) -> Option<&R> {
        match self {
            OpTag::StorageImageLoad(resource)
            | OpTag::StorageImageStore(resource)
            | OpTag::StorageView(PureViewSource::Storage(resource)) => Some(resource),
            _ => None,
        }
    }

    pub fn try_map_resource<S, E>(self, map: &mut impl FnMut(R) -> Result<S, E>) -> Result<OpTag<S, C>, E> {
        Ok(match self {
            OpTag::Int(value) => OpTag::Int(value),
            OpTag::Uint(value) => OpTag::Uint(value),
            OpTag::Float(value) => OpTag::Float(value),
            OpTag::Bool(value) => OpTag::Bool(value),
            OpTag::Unit => OpTag::Unit,
            OpTag::BinOp(value) => OpTag::BinOp(value),
            OpTag::UnaryOp(value) => OpTag::UnaryOp(value),
            OpTag::Tuple => OpTag::Tuple,
            OpTag::Vector => OpTag::Vector,
            OpTag::ArrayLit => OpTag::ArrayLit,
            OpTag::ArrayRange { has_step } => OpTag::ArrayRange { has_step },
            OpTag::Project { index } => OpTag::Project { index },
            OpTag::Index => OpTag::Index,
            OpTag::Materialize => OpTag::Materialize,
            OpTag::AddressableConstant(value) => OpTag::AddressableConstant(value),
            OpTag::DynamicExtract => OpTag::DynamicExtract,
            OpTag::Call(value) => OpTag::Call(value),
            OpTag::Intrinsic { id, overload_idx } => OpTag::Intrinsic { id, overload_idx },
            OpTag::StorageImageLoad(resource) => OpTag::StorageImageLoad(map(resource)?),
            OpTag::StorageImageStore(resource) => OpTag::StorageImageStore(map(resource)?),
            OpTag::StorageView(source) => OpTag::StorageView(source.try_map_resource(map)?),
            OpTag::StorageViewLen => OpTag::StorageViewLen,
        })
    }

    pub fn try_map_call<D, E>(self, map: &mut impl FnMut(C) -> Result<D, E>) -> Result<OpTag<R, D>, E> {
        Ok(match self {
            OpTag::Int(value) => OpTag::Int(value),
            OpTag::Uint(value) => OpTag::Uint(value),
            OpTag::Float(value) => OpTag::Float(value),
            OpTag::Bool(value) => OpTag::Bool(value),
            OpTag::Unit => OpTag::Unit,
            OpTag::BinOp(value) => OpTag::BinOp(value),
            OpTag::UnaryOp(value) => OpTag::UnaryOp(value),
            OpTag::Tuple => OpTag::Tuple,
            OpTag::Vector => OpTag::Vector,
            OpTag::ArrayLit => OpTag::ArrayLit,
            OpTag::ArrayRange { has_step } => OpTag::ArrayRange { has_step },
            OpTag::Project { index } => OpTag::Project { index },
            OpTag::Index => OpTag::Index,
            OpTag::Materialize => OpTag::Materialize,
            OpTag::AddressableConstant(value) => OpTag::AddressableConstant(value),
            OpTag::DynamicExtract => OpTag::DynamicExtract,
            OpTag::Call(value) => OpTag::Call(map(value)?),
            OpTag::Intrinsic { id, overload_idx } => OpTag::Intrinsic { id, overload_idx },
            OpTag::StorageImageLoad(resource) => OpTag::StorageImageLoad(resource),
            OpTag::StorageImageStore(resource) => OpTag::StorageImageStore(resource),
            OpTag::StorageView(source) => OpTag::StorageView(source),
            OpTag::StorageViewLen => OpTag::StorageViewLen,
        })
    }

    pub fn map_call<D>(self, mut map: impl FnMut(C) -> D) -> OpTag<R, D> {
        self.try_map_call(&mut |call| Ok::<_, std::convert::Infallible>(map(call))).unwrap()
    }
}

// Host capabilities and their WHL spellings, shared by import and emission.
pub(crate) const HOST_BINARY: &[(BinaryOperator, &str)] = &[
    (BinaryOperator::Add, "add"),
    (BinaryOperator::Subtract, "sub"),
    (BinaryOperator::Multiply, "mul"),
    (BinaryOperator::Divide, "div"),
    (BinaryOperator::Remainder, "rem"),
    (BinaryOperator::Equal, "eq"),
    (BinaryOperator::NotEqual, "ne"),
    (BinaryOperator::Less, "lt"),
    (BinaryOperator::LessEqual, "le"),
    (BinaryOperator::Greater, "gt"),
    (BinaryOperator::GreaterEqual, "ge"),
    (BinaryOperator::BitwiseAnd, "and"),
    (BinaryOperator::LogicalAnd, "and"),
    (BinaryOperator::BitwiseOr, "or"),
    (BinaryOperator::LogicalOr, "or"),
    (BinaryOperator::BitwiseXor, "xor"),
    (BinaryOperator::ShiftLeft, "shl"),
    (BinaryOperator::ShiftRight, "shr"),
];
