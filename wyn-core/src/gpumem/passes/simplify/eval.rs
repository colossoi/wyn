//! Primitive evaluation shared by GPUMem statements and symbolic layouts.
use crate::gpumem::SubExp;
use crate::op::primitive::{
    BinOp, CmpOp, ConvOp, FloatType, FloatValue, IntType, IntValue, PrimType, PrimValue, UnOp,
};
use half::f16;

pub(in crate::gpumem::passes) fn int(t: IntType, x: i128) -> PrimValue {
    PrimValue::Int(match t {
        IntType::I8 => IntValue::I8(x as i8),
        IntType::I16 => IntValue::I16(x as i16),
        IntType::I32 => IntValue::I32(x as i32),
        IntType::I64 => IntValue::I64(x as i64),
    })
}

pub(super) fn i64_lit(n: i64) -> SubExp {
    SubExp::Constant(PrimValue::Int(IntValue::I64(n)))
}

fn float(t: FloatType, x: f64) -> PrimValue {
    PrimValue::Float(match t {
        FloatType::F16 => FloatValue::F16(f16::from_f64(x).to_bits()),
        FloatType::F32 => FloatValue::F32((x as f32).to_bits()),
        FloatType::F64 => FloatValue::F64(x.to_bits()),
    })
}

pub(super) fn blank(t: PrimType) -> Option<PrimValue> {
    Some(match t {
        PrimType::Packed { .. } => return None,
        PrimType::Int(t) => int(t, 0),
        PrimType::Float(t) => float(t, 0.0),
        PrimType::Bool => PrimValue::Bool(false),
        PrimType::Unit => PrimValue::Unit,
    })
}

fn signed(v: IntValue) -> i128 {
    match v {
        IntValue::I8(n) => n.into(),
        IntValue::I16(n) => n.into(),
        IntValue::I32(n) => n.into(),
        IntValue::I64(n) => n.into(),
    }
}

fn unsigned(v: IntValue) -> i128 {
    match v {
        IntValue::I8(n) => (n as u8).into(),
        IntValue::I16(n) => (n as u16).into(),
        IntValue::I32(n) => (n as u32).into(),
        IntValue::I64(n) => (n as u64).into(),
    }
}

pub(super) fn integer(x: SubExp) -> Option<i128> {
    if let SubExp::Constant(PrimValue::Int(v)) = x {
        Some(signed(v))
    } else {
        None
    }
}

fn real(v: FloatValue) -> f64 {
    match v {
        FloatValue::F16(n) => f16::from_bits(n).to_f64(),
        FloatValue::F32(n) => f32::from_bits(n).into(),
        FloatValue::F64(n) => f64::from_bits(n),
    }
}

pub(super) fn bits(t: IntType) -> u32 {
    match t {
        IntType::I8 => 8,
        IntType::I16 => 16,
        IntType::I32 => 32,
        IntType::I64 => 64,
    }
}

pub(in crate::gpumem::passes) fn unary(op: UnOp, v: PrimValue) -> Option<PrimValue> {
    use PrimValue::{Bool, Float, Int};
    Some(match (op, v) {
        (UnOp::Neg(_), Bool(x)) => Bool(!x),
        (UnOp::Neg(PrimType::Int(t)), Int(x)) => int(t, -signed(x)),
        (UnOp::Complement(t), Int(x)) => int(t, !signed(x)),
        (UnOp::Abs(t), Int(x)) => int(t, signed(x).abs()),
        (UnOp::SSignum(t), Int(x)) => int(t, signed(x).signum()),
        (UnOp::USignum(t), Int(x)) => int(t, unsigned(x).signum()),
        (UnOp::Neg(PrimType::Float(_)), Float(v)) => Float(match v {
            FloatValue::F16(x) => FloatValue::F16(x ^ 0x8000),
            FloatValue::F32(x) => FloatValue::F32(x ^ 0x8000_0000),
            FloatValue::F64(x) => FloatValue::F64(x ^ 0x8000_0000_0000_0000),
        }),
        (UnOp::FAbs(_), Float(v)) => Float(match v {
            FloatValue::F16(x) => FloatValue::F16(x & 0x7fff),
            FloatValue::F32(x) => FloatValue::F32(x & 0x7fff_ffff),
            FloatValue::F64(x) => FloatValue::F64(x & 0x7fff_ffff_ffff_ffff),
        }),
        (UnOp::FSignum(t), Float(x)) => {
            if real(x) == 0.0 || real(x).is_nan() {
                Float(x)
            } else {
                float(t, real(x).signum())
            }
        }
        _ => return None,
    })
}

pub(in crate::gpumem::passes) fn binary(op: BinOp, x: PrimValue, y: PrimValue) -> Option<PrimValue> {
    use BinOp::{
        AShr, Add, And, FAdd, FDiv, FMax, FMin, FMod, FMul, FPow, FSub, LShr, LogAnd, LogOr, Mul, Or, Pow,
        SDiv, SDivUp, SMax, SMin, SMod, SQuot, SRem, Shl, Sub, UDiv, UDivUp, UMax, UMin, UMod, Xor,
    };
    use PrimValue::{Bool, Float, Int};
    if let (Bool(a), Bool(b)) = (x, y) {
        return match op {
            LogAnd => Some(Bool(a && b)),
            LogOr => Some(Bool(a || b)),
            _ => None,
        };
    }
    if let (Float(x), Float(y)) = (x, y) {
        // Perform each operation at the target precision. In particular,
        // a rounded product must not be fused into the following subtract.
        macro_rules! evaluate {
            ($ty:ty) => {{
                let (a, b) = (real(x) as $ty, real(y) as $ty);
                let round = |v: $ty| {
                    if matches!(x, FloatValue::F16(_)) {
                        f16::from_f32(v as f32).to_f32() as $ty
                    } else {
                        v
                    }
                };
                let v = match op {
                    FAdd(_) => a + b,
                    FSub(_) => a - b,
                    FMul(_) => a * b,
                    FDiv(_) => a / b,
                    FMin(_) => {
                        if b.is_nan() || a <= b {
                            a
                        } else {
                            b
                        }
                    }
                    FMax(_) => {
                        if a.is_nan() || a <= b {
                            b
                        } else {
                            a
                        }
                    }
                    FMod(_) => a - round(round(a / b).floor() * b),
                    FPow(_) => a.powf(b),
                    _ => return None,
                };
                v as f64
            }};
        }
        let PrimType::Float(t) = Float(x).ty() else {
            return None;
        };
        return Some(float(
            t,
            if t == FloatType::F64 { evaluate!(f64) } else { evaluate!(f32) },
        ));
    }
    let (Int(x), Int(y)) = (x, y) else { return None };
    let (a, b) = (signed(x), signed(y));
    let (u, v) = (unsigned(x), unsigned(y));
    // Use a wider integer so even MIN / -1 is evaluated without a host overflow.
    // Div rounds down, Quot truncates, and Mod pairs with Div.
    let floor = || a / b - i128::from(a % b != 0 && (a < 0) != (b < 0));
    Some(match op {
        Add(t, _) => int(t, a + b),
        Sub(t, _) => int(t, a - b),
        Mul(t, _) => int(t, a * b),
        UDiv(t, _) if v != 0 => int(t, u / v),
        UDivUp(t, _) if v != 0 => int(t, (u + v - 1) / v),
        UMod(t, _) if v != 0 => int(t, u % v),
        SDiv(t, _) if b != 0 => int(t, floor()),
        SDivUp(t, _) if b != 0 => int(t, floor() + i128::from(a % b != 0)),
        SMod(t, _) if b != 0 => int(t, a - floor() * b),
        SQuot(t, _) if b != 0 => int(t, a / b),
        SRem(t, _) if b != 0 => int(t, a % b),
        SMin(t) => int(t, a.min(b)),
        SMax(t) => int(t, a.max(b)),
        UMin(t) => int(t, u.min(v)),
        UMax(t) => int(t, u.max(v)),
        And(t) => int(t, a & b),
        Or(t) => int(t, a | b),
        Xor(t) => int(t, a ^ b),
        Shl(t) if v < bits(t).into() => int(t, a << v),
        LShr(t) if v < bits(t).into() => int(t, u >> v),
        AShr(t) if v < bits(t).into() => int(t, a >> v),
        Pow(t) => int(t, a.wrapping_pow(b.try_into().ok()?)),
        _ => return None,
    })
}

pub(in crate::gpumem::passes) fn compare(op: CmpOp, x: PrimValue, y: PrimValue) -> Option<PrimValue> {
    use PrimValue::{Bool, Float, Int};
    Some(Bool(match (op, x, y) {
        (CmpOp::Eq(_), Float(x), Float(y)) => real(x) == real(y),
        (CmpOp::Eq(_), _, _) => x == y,
        (CmpOp::Slt(_), Int(x), Int(y)) => signed(x) < signed(y),
        (CmpOp::Sle(_), Int(x), Int(y)) => signed(x) <= signed(y),
        (CmpOp::Ult(_), Int(x), Int(y)) => unsigned(x) < unsigned(y),
        (CmpOp::Ule(_), Int(x), Int(y)) => unsigned(x) <= unsigned(y),
        (CmpOp::FLt(_), Float(x), Float(y)) => real(x) < real(y),
        (CmpOp::FLe(_), Float(x), Float(y)) => real(x) <= real(y),
        (CmpOp::LLt, Bool(x), Bool(y)) => !x && y,
        (CmpOp::LLe, Bool(x), Bool(y)) => !x || y,
        _ => return None,
    }))
}

pub(in crate::gpumem::passes) fn convert(op: ConvOp, x: PrimValue) -> Option<PrimValue> {
    use PrimValue::{Bool, Float, Int};
    Some(match (op, x) {
        (ConvOp::SExt(_, t), Int(x)) => int(t, signed(x)),
        (ConvOp::ZExt(_, t), Int(x)) => int(t, unsigned(x)),
        (ConvOp::FPConv(_, t), Float(x)) => float(t, real(x)),
        (ConvOp::FPToSI(_, t) | ConvOp::FPToUI(_, t), Float(x)) if real(x).is_finite() => {
            int(t, real(x) as i128)
        }
        (ConvOp::SIToFP(_, FloatType::F32), Int(x)) => Float(FloatValue::F32((signed(x) as f32).to_bits())),
        (ConvOp::UIToFP(_, FloatType::F32), Int(x)) => {
            Float(FloatValue::F32((unsigned(x) as f32).to_bits()))
        }
        (ConvOp::SIToFP(_, t), Int(x)) => float(t, signed(x) as f64),
        (ConvOp::UIToFP(_, t), Int(x)) => float(t, unsigned(x) as f64),
        (ConvOp::IToB(_), Int(x)) => Bool(signed(x) != 0),
        (ConvOp::FToB(_), Float(x)) => Bool(real(x) != 0.0),
        (ConvOp::BToI(t), Bool(x)) => int(t, x.into()),
        (ConvOp::BToF(t), Bool(x)) => float(t, if x { 1.0 } else { 0.0 }),
        (ConvOp::BitsToFP(t), Int(x)) => Float(match t {
            FloatType::F16 => FloatValue::F16(unsigned(x) as u16),
            FloatType::F32 => FloatValue::F32(unsigned(x) as u32),
            FloatType::F64 => FloatValue::F64(unsigned(x) as u64),
        }),
        (ConvOp::FPToBits(_), Float(x)) => Int(match x {
            FloatValue::F16(x) => IntValue::I16(x as i16),
            FloatValue::F32(x) => IntValue::I32(x as i32),
            FloatValue::F64(x) => IntValue::I64(x as i64),
        }),
        _ => return None,
    })
}

pub(super) fn number(x: PrimValue, n: i128) -> bool {
    match x {
        PrimValue::Bool(b) => i128::from(b) == n,
        PrimValue::Int(v) => signed(v) == n,
        PrimValue::Float(v) => real(v) == n as f64,
        PrimValue::Unit => false,
    }
}

pub(super) fn associative(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Add(..)
            | BinOp::Mul(..)
            | BinOp::And(_)
            | BinOp::Or(_)
            | BinOp::Xor(_)
            | BinOp::LogAnd
            | BinOp::LogOr
            | BinOp::SMax(_)
            | BinOp::SMin(_)
            | BinOp::UMax(_)
            | BinOp::UMin(_)
    )
}

pub(super) fn commutative(op: BinOp) -> bool {
    associative(op)
}

pub(super) fn identity<T: Clone + PartialEq>(
    op: BinOp,
    x: &T,
    y: &T,
    get: impl Fn(&T) -> Option<PrimValue>,
) -> Option<T> {
    use BinOp::{
        AShr, Add, And, FDiv, FMul, FSub, LShr, LogAnd, LogOr, Mul, Or, Pow, SDiv, SDivUp, SMax, SMin,
        SMod, SQuot, Shl, Sub, UDiv, UDivUp, UMax, UMin, Xor,
    };
    let n = |e: &T, k| get(e).is_some_and(|v| number(v, k));
    Some(match op {
        Add(..) | Sub(..) | Shl(_) | LShr(_) | AShr(_) | Or(_) | Xor(_) | LogOr if n(y, 0) => x.clone(),
        Add(..) | Or(_) | Xor(_) | LogOr if n(x, 0) => y.clone(),
        Mul(..) | And(_) | LogAnd if n(x, 0) => x.clone(),
        Mul(..) | And(_) | LogAnd if n(y, 0) => y.clone(),
        LogOr if n(x, 1) => x.clone(),
        LogOr if n(y, 1) => y.clone(),
        Mul(..) | FMul(_) | LogAnd if n(x, 1) => y.clone(),
        Mul(..) | FMul(_) | LogAnd | SDiv(..) | SDivUp(..) | UDiv(..) | UDivUp(..) | SQuot(..)
        | FDiv(_) | Pow(_)
            if n(y, 1) =>
        {
            x.clone()
        }
        FSub(_)
            if matches!(
                get(y),
                Some(PrimValue::Float(
                    FloatValue::F16(0) | FloatValue::F32(0) | FloatValue::F64(0)
                ))
            ) =>
        {
            x.clone()
        }
        SMin(_) | SMax(_) | UMin(_) | UMax(_) | And(_) | Or(_) | LogAnd | LogOr if x == y => x.clone(),
        SMod(..) if n(x, 0) && get(y).is_some_and(|v| !number(v, 0)) => x.clone(),
        _ => return None,
    })
}

/// Built-in names are shared by Apply and symbolic layout expressions.
pub(super) fn function(name: &str, args: &[PrimValue]) -> Option<PrimValue> {
    use std::f64::consts::PI;
    use PrimValue::{Bool, Float, Int};
    if let [Bool(b), x, y] = args {
        if conditional(name) {
            return Some(if *b { *x } else { *y });
        }
    }
    let &arg = args.first()?;
    let op = name.strip_suffix(&(arg.ty().byte_width() * 8).to_string())?;
    if let (Int(x), PrimType::Int(t)) = (arg, arg.ty()) {
        let width = bits(t);
        let val = unsigned(x) as u128;
        let count = match (op, args) {
            ("clz", [_]) => val.leading_zeros() - (128 - width),
            ("ctz", [_]) => val.trailing_zeros().min(width),
            ("popc", [_]) => val.count_ones(),
            ("umul_hi" | "smul_hi", [_, Int(y)]) | ("umad_hi" | "smad_hi", [_, Int(y), Int(_)]) => {
                let high = if op.starts_with('u') {
                    ((val * unsigned(*y) as u128) >> width) as i128
                } else {
                    (signed(x) * signed(*y)) >> width
                };
                let add = match args.get(2) {
                    Some(Int(z)) => signed(*z),
                    _ => 0,
                };
                return Some(int(t, high + add));
            }
            _ => return None,
        };
        return Some(int(IntType::I32, count.into()));
    }
    let (Float(x), PrimType::Float(t)) = (arg, arg.ty()) else {
        return None;
    };
    macro_rules! calculate {
        ($ty:ty,$ldexp:ident,$tgamma:ident,$lgamma:ident,$erf:ident,$erfc:ident,$nextafter:ident) => {{
            let a = real(x) as $ty;
            let round =
                |v: $ty| if t == FloatType::F16 { f16::from_f32(v as f32).to_f32() as $ty } else { v };
            let pi = round(PI as $ty);
            let value = match args {
                [_] => match op {
                    "sqrt" => a.sqrt(),
                    "rsqrt" => round(a.sqrt()).recip(),
                    "cbrt" => a.cbrt(),
                    "log" => a.ln(),
                    "log10_" => a.log10(),
                    "log1p_" => a.ln_1p(),
                    "log2_" => a.log2(),
                    "exp" => a.exp(),
                    "sin" => a.sin(),
                    "sinpi" => round(a * pi).sin(),
                    "sinh" => a.sinh(),
                    "cos" => a.cos(),
                    "cospi" => round(a * pi).cos(),
                    "cosh" => a.cosh(),
                    "tan" => a.tan(),
                    "tanpi" => round(a * pi).tan(),
                    "tanh" => a.tanh(),
                    "asin" => a.asin(),
                    "asinpi" => a.asin() / pi,
                    "asinh" => a.asinh(),
                    "acos" => a.acos(),
                    "acospi" => a.acos() / pi,
                    "acosh" => a.acosh(),
                    "atan" => a.atan(),
                    "atanpi" => a.atan() / pi,
                    "atanh" => a.atanh(),
                    "floor" => a.floor(),
                    "ceil" => a.ceil(),
                    "round" => a.round_ties_even(),
                    "gamma" => libm::$tgamma(a),
                    "lgamma" => libm::$lgamma(a),
                    "erf" => libm::$erf(a),
                    "erfc" => libm::$erfc(a),
                    "isinf" => return Some(Bool(a.is_infinite())),
                    "isnan" => return Some(Bool(a.is_nan())),
                    _ => return None,
                },
                [_, Int(IntValue::I32(e))] if op == "ldexp" => libm::$ldexp(a, *e),
                [_, Float(y)] => {
                    let b = real(*y) as $ty;
                    match op {
                        "atan2_" => a.atan2(b),
                        "atan2pi_" => a.atan2(b) / pi,
                        "hypot" => a.hypot(b),
                        "copysign" => a.copysign(b),
                        "nextafter" => libm::$nextafter(a, b),
                        _ => return None,
                    }
                }
                [_, Float(y), Float(z)] => {
                    let (b, c) = (real(*y) as $ty, real(*z) as $ty);
                    match op {
                        "lerp" => a + round(round(b - a) * c.clamp(0., 1.)),
                        "mad" | "fma" => round(a * b) + c,
                        _ => return None,
                    }
                }
                _ => return None,
            };

            value as f64
        }};
    }
    let value = if t == FloatType::F64 {
        calculate!(f64, ldexp, tgamma, lgamma, erf, erfc, nextafter)
    } else {
        calculate!(f32, ldexpf, tgammaf, lgammaf, erff, erfcf, nextafterf)
    };
    Some(float(t, value))
}

pub(super) fn conditional(name: &str) -> bool {
    matches!(
        name,
        "cond_bool"
            | "cond_unit"
            | "cond_i8"
            | "cond_i16"
            | "cond_i32"
            | "cond_i64"
            | "cond_f16"
            | "cond_f32"
            | "cond_f64"
    )
}

/// Only primitive functions may be speculated. User-defined functions are
/// handled by the caller, even if one shadows a built-in.
pub(super) fn builtin(name: &str) -> bool {
    if conditional(name) {
        return true;
    }
    let Some((op, width)) =
        ["16", "32", "64", "8"].into_iter().find_map(|w| name.strip_suffix(w).map(|n| (n, w)))
    else {
        return false;
    };
    matches!(
        op,
        "clz" | "ctz" | "popc" | "umul_hi" | "smul_hi" | "umad_hi" | "smad_hi"
    ) || width != "8"
        && matches!(
            op,
            "sqrt"
                | "rsqrt"
                | "cbrt"
                | "log"
                | "log10_"
                | "log1p_"
                | "log2_"
                | "exp"
                | "sin"
                | "sinpi"
                | "sinh"
                | "cos"
                | "cospi"
                | "cosh"
                | "tan"
                | "tanpi"
                | "tanh"
                | "asin"
                | "asinpi"
                | "asinh"
                | "acos"
                | "acospi"
                | "acosh"
                | "atan"
                | "atanpi"
                | "atanh"
                | "floor"
                | "ceil"
                | "round"
                | "gamma"
                | "lgamma"
                | "erf"
                | "erfc"
                | "isinf"
                | "isnan"
                | "ldexp"
                | "atan2_"
                | "atan2pi_"
                | "hypot"
                | "copysign"
                | "nextafter"
                | "lerp"
                | "mad"
                | "fma"
        )
}
