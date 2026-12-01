//! Elementwise operations, with XLA's semantics.

use half::{bf16, f16};

use crate::dtype::{DType, DTypeKind, Element};

/// An elementwise operation with one operand and a result of the same type.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum UnaryOp {
    /// `-x` (integers wrap around).
    Neg,
    /// `|x|` (integers wrap around).
    Abs,
    /// -1, 0, or 1 (NaN for NaN, and the sign of zero is kept).
    Sign,
    /// Logical or bitwise not.
    Not,
    /// Round toward negative infinity.
    Floor,
    /// Round toward positive infinity.
    Ceil,
    /// Round to the nearest integer, halfway cases away from zero.
    Round,
    /// Round to the nearest integer, halfway cases to even.
    RoundEven,
    /// `e^x`.
    Exp,
    /// `e^x - 1`.
    Expm1,
    /// Natural logarithm.
    Log,
    /// `log(1 + x)`.
    Log1p,
    /// Square root.
    Sqrt,
    /// `1 / sqrt(x)`.
    Rsqrt,
    /// Cube root.
    Cbrt,
    /// Sine.
    Sin,
    /// Cosine.
    Cos,
    /// Tangent.
    Tan,
    /// Hyperbolic tangent.
    Tanh,
    /// `1 / (1 + e^-x)`.
    Logistic,
    /// `x * x` (integers wrap around).
    Square,
    /// The inverse of the error function.
    ErfInv,
    /// The logarithm of the absolute value of the gamma function.
    Lgamma,
    /// The digamma function, the derivative of `lgamma`.
    Digamma,
    /// The error function.
    Erf,
    /// The complementary error function, `1 - erf(x)`.
    Erfc,
    /// The exponentially scaled modified Bessel function of order 0,
    /// `exp(-|x|) I0(x)`.
    BesselI0e,
    /// The exponentially scaled modified Bessel function of order 1,
    /// `exp(-|x|) I1(x)`.
    BesselI1e,
}

/// An elementwise operation with two operands of the same type and a result
/// of that type.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BinaryOp {
    /// `x + y` (integers wrap around).
    Add,
    /// `x - y` (integers wrap around).
    Sub,
    /// `x * y` (integers wrap around).
    Mul,
    /// `x / y`. Integer division rounds toward zero; division by zero gives
    /// -1 (signed) or the maximum (unsigned), and `MIN / -1` gives `MIN`.
    Div,
    /// The remainder of truncated division, with the sign of `x`.
    /// `x % 0` is `x` for integers.
    Rem,
    /// `x^y` (floats).
    Pow,
    /// The maximum, propagating NaN.
    Max,
    /// The minimum, propagating NaN.
    Min,
    /// `atan2(x, y)`.
    Atan2,
    /// Logical or bitwise and.
    And,
    /// Logical or bitwise or.
    Or,
    /// Logical or bitwise exclusive or.
    Xor,
    /// `x << y`; shifts by the bit width or more give 0.
    ShiftLeft,
    /// `x >> y` filling with zeros; shifts by the bit width or more give 0.
    ShiftRightLogical,
    /// `x >> y` filling with the sign bit; shifts by the bit width or more
    /// give 0 or -1.
    ShiftRightArithmetic,
    /// The regularized lower incomplete gamma function `P(x, y)`.
    Igamma,
    /// The regularized upper incomplete gamma function `Q(x, y)`.
    Igammac,
    /// The derivative of `igamma(x, y)` with respect to `x`.
    IgammaGradA,
    /// The derivative of a sample `y` of `Gamma(x, 1)` with respect to `x`.
    RandomGammaGrad,
    /// The polygamma function `psi^(x)(y)` (`x` a natural number).
    Polygamma,
    /// The Hurwitz zeta function `zeta(x, y)`.
    Zeta,
}

/// An elementwise operation with three operands of the same type and a
/// result of that type.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TernaryOp {
    /// The regularized incomplete beta function `I_z(x, y)` of `(x, y, z)`.
    RegularizedIncompleteBeta,
}

/// A comparison.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CompareOp {
    /// `x == y`.
    Eq,
    /// `x != y` (true if either is NaN).
    Ne,
    /// `x < y`.
    Lt,
    /// `x <= y`.
    Le,
    /// `x > y`.
    Gt,
    /// `x >= y`.
    Ge,
}

impl UnaryOp {
    /// Every unary operation.
    pub const ALL: [UnaryOp; 28] = [
        UnaryOp::Neg,
        UnaryOp::Abs,
        UnaryOp::Sign,
        UnaryOp::Not,
        UnaryOp::Floor,
        UnaryOp::Ceil,
        UnaryOp::Round,
        UnaryOp::RoundEven,
        UnaryOp::Exp,
        UnaryOp::Expm1,
        UnaryOp::Log,
        UnaryOp::Log1p,
        UnaryOp::Sqrt,
        UnaryOp::Rsqrt,
        UnaryOp::Cbrt,
        UnaryOp::Sin,
        UnaryOp::Cos,
        UnaryOp::Tan,
        UnaryOp::Tanh,
        UnaryOp::Logistic,
        UnaryOp::Square,
        UnaryOp::ErfInv,
        UnaryOp::Lgamma,
        UnaryOp::Digamma,
        UnaryOp::Erf,
        UnaryOp::Erfc,
        UnaryOp::BesselI0e,
        UnaryOp::BesselI1e,
    ];

    /// The name of the primitive, as in JAX.
    pub fn name(self) -> &'static str {
        match self {
            UnaryOp::Neg => "neg",
            UnaryOp::Abs => "abs",
            UnaryOp::Sign => "sign",
            UnaryOp::Not => "not",
            UnaryOp::Floor => "floor",
            UnaryOp::Ceil => "ceil",
            UnaryOp::Round => "round",
            UnaryOp::RoundEven => "round_even",
            UnaryOp::Exp => "exp",
            UnaryOp::Expm1 => "expm1",
            UnaryOp::Log => "log",
            UnaryOp::Log1p => "log1p",
            UnaryOp::Sqrt => "sqrt",
            UnaryOp::Rsqrt => "rsqrt",
            UnaryOp::Cbrt => "cbrt",
            UnaryOp::Sin => "sin",
            UnaryOp::Cos => "cos",
            UnaryOp::Tan => "tan",
            UnaryOp::Tanh => "tanh",
            UnaryOp::Logistic => "logistic",
            UnaryOp::Square => "square",
            UnaryOp::ErfInv => "erf_inv",
            UnaryOp::Lgamma => "lgamma",
            UnaryOp::Digamma => "digamma",
            UnaryOp::Erf => "erf",
            UnaryOp::Erfc => "erfc",
            UnaryOp::BesselI0e => "bessel_i0e",
            UnaryOp::BesselI1e => "bessel_i1e",
        }
    }

    /// Returns whether the operation accepts `dtype`.
    pub fn supports(self, dtype: DType) -> bool {
        use DTypeKind::*;
        let kind = dtype.kind();
        match self {
            UnaryOp::Not => matches!(kind, Bool | SignedInt | UnsignedInt),
            // As in `lax.abs`, unsigned integers are rejected (`jnp.abs`
            // returns them unchanged). The `abs` of a complex number is real.
            UnaryOp::Abs => matches!(kind, SignedInt | Float | Complex),
            UnaryOp::Neg | UnaryOp::Sign | UnaryOp::Square => kind != Bool,
            UnaryOp::Exp
            | UnaryOp::Expm1
            | UnaryOp::Log
            | UnaryOp::Log1p
            | UnaryOp::Sqrt
            | UnaryOp::Rsqrt
            | UnaryOp::Sin
            | UnaryOp::Cos
            | UnaryOp::Tan
            | UnaryOp::Tanh
            | UnaryOp::Logistic => matches!(kind, Float | Complex),
            _ => kind == Float,
        }
    }
}

impl BinaryOp {
    /// Whether `op(a, b)` is `op(b, a)` bit for bit for every element type
    /// (addition and multiplication, also of floats, and the bitwise
    /// operations; not `max` and `min`, whose NaN handling may depend on
    /// the order).
    pub fn is_commutative(self) -> bool {
        matches!(
            self,
            BinaryOp::Add | BinaryOp::Mul | BinaryOp::And | BinaryOp::Or | BinaryOp::Xor
        )
    }

    /// Every binary operation.
    pub const ALL: [BinaryOp; 21] = [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Rem,
        BinaryOp::Pow,
        BinaryOp::Max,
        BinaryOp::Min,
        BinaryOp::Atan2,
        BinaryOp::And,
        BinaryOp::Or,
        BinaryOp::Xor,
        BinaryOp::ShiftLeft,
        BinaryOp::ShiftRightLogical,
        BinaryOp::ShiftRightArithmetic,
        BinaryOp::Igamma,
        BinaryOp::Igammac,
        BinaryOp::IgammaGradA,
        BinaryOp::RandomGammaGrad,
        BinaryOp::Polygamma,
        BinaryOp::Zeta,
    ];

    /// The name of the primitive, as in JAX.
    pub fn name(self) -> &'static str {
        match self {
            BinaryOp::Add => "add",
            BinaryOp::Sub => "sub",
            BinaryOp::Mul => "mul",
            BinaryOp::Div => "div",
            BinaryOp::Rem => "rem",
            BinaryOp::Pow => "pow",
            BinaryOp::Max => "max",
            BinaryOp::Min => "min",
            BinaryOp::Atan2 => "atan2",
            BinaryOp::And => "and",
            BinaryOp::Or => "or",
            BinaryOp::Xor => "xor",
            BinaryOp::ShiftLeft => "shift_left",
            BinaryOp::ShiftRightLogical => "shift_right_logical",
            BinaryOp::ShiftRightArithmetic => "shift_right_arithmetic",
            BinaryOp::Igamma => "igamma",
            BinaryOp::Igammac => "igammac",
            BinaryOp::IgammaGradA => "igamma_grad_a",
            BinaryOp::RandomGammaGrad => "random_gamma_grad",
            BinaryOp::Polygamma => "polygamma",
            BinaryOp::Zeta => "zeta",
        }
    }

    /// Returns whether the operation accepts `dtype`.
    pub fn supports(self, dtype: DType) -> bool {
        use DTypeKind::*;
        let kind = dtype.kind();
        match self {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => kind != Bool,
            BinaryOp::Rem => !matches!(kind, Bool | Complex),
            BinaryOp::Max | BinaryOp::Min => true,
            BinaryOp::Pow => matches!(kind, Float | Complex),
            BinaryOp::Atan2
            | BinaryOp::Igamma
            | BinaryOp::Igammac
            | BinaryOp::IgammaGradA
            | BinaryOp::RandomGammaGrad
            | BinaryOp::Polygamma
            | BinaryOp::Zeta => kind == Float,
            BinaryOp::And | BinaryOp::Or | BinaryOp::Xor => {
                matches!(kind, Bool | SignedInt | UnsignedInt)
            }
            BinaryOp::ShiftLeft | BinaryOp::ShiftRightLogical | BinaryOp::ShiftRightArithmetic => {
                matches!(kind, SignedInt | UnsignedInt)
            }
        }
    }
}

impl TernaryOp {
    /// Every ternary operation.
    pub const ALL: [TernaryOp; 1] = [TernaryOp::RegularizedIncompleteBeta];

    /// The name of the primitive, as in JAX.
    pub fn name(self) -> &'static str {
        match self {
            TernaryOp::RegularizedIncompleteBeta => "regularized_incomplete_beta",
        }
    }

    /// Returns whether the operation accepts `dtype`.
    pub fn supports(self, dtype: DType) -> bool {
        dtype.kind() == DTypeKind::Float
    }
}

impl CompareOp {
    /// Every comparison.
    pub const ALL: [CompareOp; 6] = [
        CompareOp::Eq,
        CompareOp::Ne,
        CompareOp::Lt,
        CompareOp::Le,
        CompareOp::Gt,
        CompareOp::Ge,
    ];

    /// The name of the primitive, as in JAX.
    pub fn name(self) -> &'static str {
        match self {
            CompareOp::Eq => "eq",
            CompareOp::Ne => "ne",
            CompareOp::Lt => "lt",
            CompareOp::Le => "le",
            CompareOp::Gt => "gt",
            CompareOp::Ge => "ge",
        }
    }

    /// Returns whether the comparison accepts `dtype`: complex numbers
    /// have only `eq` and `ne`, as in JAX.
    pub fn supports(self, dtype: DType) -> bool {
        !dtype.is_complex() || matches!(self, CompareOp::Eq | CompareOp::Ne)
    }
}

/// Elementwise operations on one element type. Calling an operation that
/// the type does not support (see [`UnaryOp::supports`]) panics; callers
/// check the types first.
pub trait Ops: Copy {
    /// Applies a unary operation.
    fn unary(op: UnaryOp, x: Self) -> Self;
    /// Applies a binary operation.
    fn binary(op: BinaryOp, x: Self, y: Self) -> Self;
    /// Applies a ternary operation (only floats support them).
    fn ternary(op: TernaryOp, x: Self, y: Self, z: Self) -> Self {
        let _ = (x, y, z);
        panic!("{} accepts only floats", op.name())
    }
    /// Returns whether the value is neither infinite nor NaN (always true
    /// for integers and booleans).
    fn is_finite(x: Self) -> bool;
    /// The smallest value (negative infinity for floats): the identity of
    /// `max`.
    fn lowest() -> Self;
    /// The largest value (positive infinity for floats): the identity of
    /// `min`.
    fn highest() -> Self;
}

/// Compares two values (floats follow IEEE 754: comparisons with NaN are
/// false, except `Ne`).
#[inline]
pub fn compare<T: Element>(op: CompareOp, x: T, y: T) -> bool {
    match op {
        CompareOp::Eq => x == y,
        CompareOp::Ne => x != y,
        CompareOp::Lt => x < y,
        CompareOp::Le => x <= y,
        CompareOp::Gt => x > y,
        CompareOp::Ge => x >= y,
    }
}

/// `x^y` for an integer exponent, by repeated squaring in the same order as
/// JAX's lowering of `integer_pow` (which fixes the rounding of floats).
/// Negative exponents take the reciprocal at the end.
#[inline]
pub fn integer_pow<T: Element>(x: T, y: i32) -> T {
    let one: T = crate::dtype::cast(1u8);
    if y == 0 {
        return one;
    }
    let mut n = y.unsigned_abs();
    let mut base = x;
    let mut acc: Option<T> = None;
    while n > 0 {
        if n & 1 == 1 {
            acc = Some(match acc {
                None => base,
                Some(a) => T::binary(BinaryOp::Mul, a, base),
            });
        }
        n >>= 1;
        if n > 0 {
            base = T::binary(BinaryOp::Mul, base, base);
        }
    }
    let acc = acc.expect("the exponent is not zero");
    if y < 0 {
        T::binary(BinaryOp::Div, one, acc)
    } else {
        acc
    }
}

fn unsupported(op: &str, dtype: DType) -> ! {
    panic!("{op} does not accept {dtype} operands")
}

macro_rules! impl_signed {
    ($($t:ty, $u:ty;)*) => {$(
        impl Ops for $t {
            #[inline]
            fn unary(op: UnaryOp, x: Self) -> Self {
                match op {
                    UnaryOp::Neg => x.wrapping_neg(),
                    UnaryOp::Abs => x.wrapping_abs(),
                    UnaryOp::Sign => x.signum(),
                    UnaryOp::Not => !x,
                    UnaryOp::Square => x.wrapping_mul(x),
                    _ => unsupported(op.name(), Self::DTYPE),
                }
            }
            #[inline]
            fn binary(op: BinaryOp, x: Self, y: Self) -> Self {
                const BITS: $t = <$t>::BITS as $t;
                match op {
                    BinaryOp::Add => x.wrapping_add(y),
                    BinaryOp::Sub => x.wrapping_sub(y),
                    BinaryOp::Mul => x.wrapping_mul(y),
                    BinaryOp::Div => {
                        if y == 0 {
                            -1
                        } else {
                            x.wrapping_div(y)
                        }
                    }
                    BinaryOp::Rem => {
                        if y == 0 {
                            x
                        } else {
                            x.wrapping_rem(y)
                        }
                    }
                    BinaryOp::Max => x.max(y),
                    BinaryOp::Min => x.min(y),
                    BinaryOp::And => x & y,
                    BinaryOp::Or => x | y,
                    BinaryOp::Xor => x ^ y,
                    BinaryOp::ShiftLeft => {
                        if (0..BITS).contains(&y) { x << y } else { 0 }
                    }
                    BinaryOp::ShiftRightLogical => {
                        if (0..BITS).contains(&y) { ((x as $u) >> y) as $t } else { 0 }
                    }
                    BinaryOp::ShiftRightArithmetic => {
                        if (0..BITS).contains(&y) {
                            x >> y
                        } else if x < 0 {
                            -1
                        } else {
                            0
                        }
                    }
                    _ => unsupported(op.name(), Self::DTYPE),
                }
            }
            #[inline]
            fn is_finite(_: Self) -> bool {
                true
            }
            fn lowest() -> Self {
                <$t>::MIN
            }
            fn highest() -> Self {
                <$t>::MAX
            }
        }
    )*};
}

impl_signed! {
    i8, u8;
    i16, u16;
    i32, u32;
    i64, u64;
}

macro_rules! impl_unsigned {
    ($($t:ty, $s:ty;)*) => {$(
        impl Ops for $t {
            #[inline]
            fn unary(op: UnaryOp, x: Self) -> Self {
                match op {
                    UnaryOp::Neg => x.wrapping_neg(),
                    UnaryOp::Abs => x,
                    UnaryOp::Sign => <$t>::from(x != 0),
                    UnaryOp::Not => !x,
                    UnaryOp::Square => x.wrapping_mul(x),
                    _ => unsupported(op.name(), Self::DTYPE),
                }
            }
            #[inline]
            fn binary(op: BinaryOp, x: Self, y: Self) -> Self {
                const BITS: $t = <$t>::BITS as $t;
                match op {
                    BinaryOp::Add => x.wrapping_add(y),
                    BinaryOp::Sub => x.wrapping_sub(y),
                    BinaryOp::Mul => x.wrapping_mul(y),
                    BinaryOp::Div => x.checked_div(y).unwrap_or(<$t>::MAX),
                    BinaryOp::Rem => x.checked_rem(y).unwrap_or(x),
                    BinaryOp::Max => x.max(y),
                    BinaryOp::Min => x.min(y),
                    BinaryOp::And => x & y,
                    BinaryOp::Or => x | y,
                    BinaryOp::Xor => x ^ y,
                    BinaryOp::ShiftLeft => if y < BITS { x << y } else { 0 },
                    BinaryOp::ShiftRightLogical => if y < BITS { x >> y } else { 0 },
                    // XLA shifts the bits as a signed integer of the same
                    // size, filling with the top bit.
                    BinaryOp::ShiftRightArithmetic => {
                        ((x as $s) >> y.min(BITS - 1)) as $t
                    }
                    _ => unsupported(op.name(), Self::DTYPE),
                }
            }
            #[inline]
            fn is_finite(_: Self) -> bool {
                true
            }
            fn lowest() -> Self {
                0
            }
            fn highest() -> Self {
                <$t>::MAX
            }
        }
    )*};
}

impl_unsigned! {
    u8, i8;
    u16, i16;
    u32, i32;
    u64, i64;
}

impl Ops for bool {
    #[inline]
    fn unary(op: UnaryOp, x: Self) -> Self {
        match op {
            UnaryOp::Not => !x,
            _ => unsupported(op.name(), DType::Bool),
        }
    }
    #[inline]
    fn binary(op: BinaryOp, x: Self, y: Self) -> Self {
        match op {
            BinaryOp::And | BinaryOp::Min => x & y,
            BinaryOp::Or | BinaryOp::Max => x | y,
            BinaryOp::Xor => x ^ y,
            _ => unsupported(op.name(), DType::Bool),
        }
    }
    #[inline]
    fn is_finite(_: Self) -> bool {
        true
    }
    fn lowest() -> Self {
        false
    }
    fn highest() -> Self {
        true
    }
}

/// The argument of a function of the C math library, hidden from the
/// optimizer on Apple targets. There LLVM replaces such calls with other
/// implementations depending on the surrounding code: it merges a `sin` and
/// a `cos` of the same value into one call of the system's `sincos`, and it
/// vectorizes calls in loops with the vector functions of `libsystem_m`.
/// Their results can differ in the last bit from the scalar functions, so
/// the native backend, the interpreter and code compiled ahead of time would
/// round differently. Hiding the argument keeps every call a plain scalar
/// call. Elsewhere nothing changes (glibc's `sincos` matches its `sin` and
/// `cos`, and Rust does not vectorize math calls there).
#[inline(always)]
fn libm_arg<T>(x: T) -> T {
    #[cfg(target_vendor = "apple")]
    {
        std::hint::black_box(x)
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        x
    }
}

macro_rules! impl_float {
    ($($t:ty;)*) => {$(
        impl Ops for $t {
            #[inline]
            fn unary(op: UnaryOp, x: Self) -> Self {
                match op {
                    UnaryOp::Neg => -x,
                    UnaryOp::Abs => x.abs(),
                    UnaryOp::Sign => {
                        if x.is_nan() || x == 0.0 { x } else { x.signum() }
                    }
                    UnaryOp::Floor => x.floor(),
                    UnaryOp::Ceil => x.ceil(),
                    UnaryOp::Round => x.round(),
                    UnaryOp::RoundEven => x.round_ties_even(),
                    UnaryOp::Exp => libm_arg(x).exp(),
                    UnaryOp::Expm1 => libm_arg(x).exp_m1(),
                    UnaryOp::Log => libm_arg(x).ln(),
                    UnaryOp::Log1p => libm_arg(x).ln_1p(),
                    UnaryOp::Sqrt => x.sqrt(),
                    UnaryOp::Rsqrt => 1.0 / x.sqrt(),
                    UnaryOp::Cbrt => libm_arg(x).cbrt(),
                    UnaryOp::Sin => libm_arg(x).sin(),
                    UnaryOp::Cos => libm_arg(x).cos(),
                    UnaryOp::Tan => libm_arg(x).tan(),
                    UnaryOp::Tanh => libm_arg(x).tanh(),
                    UnaryOp::Logistic => 1.0 / (1.0 + libm_arg(-x).exp()),
                    UnaryOp::Square => x * x,
                    UnaryOp::ErfInv
                    | UnaryOp::Lgamma
                    | UnaryOp::Digamma
                    | UnaryOp::Erf
                    | UnaryOp::Erfc
                    | UnaryOp::BesselI0e
                    | UnaryOp::BesselI1e => crate::special::unary(op, x),
                    UnaryOp::Not => unsupported(op.name(), Self::DTYPE),
                }
            }
            #[inline]
            fn binary(op: BinaryOp, x: Self, y: Self) -> Self {
                match op {
                    BinaryOp::Add => x + y,
                    BinaryOp::Sub => x - y,
                    BinaryOp::Mul => x * y,
                    BinaryOp::Div => x / y,
                    BinaryOp::Rem => libm_arg(x) % y,
                    BinaryOp::Pow => libm_arg(x).powf(y),
                    // As XLA: NaN if either is NaN, and -0 below +0 (equal
                    // values have the same bits but for the sign of zero,
                    // which `&` and `|` of the bits pick). `f32::max` leaves
                    // the zero it returns unspecified.
                    BinaryOp::Max => if x.is_nan() || y.is_nan() {
                        <$t>::NAN
                    } else if x == y {
                        <$t>::from_bits(x.to_bits() & y.to_bits())
                    } else if x > y { x } else { y },
                    BinaryOp::Min => if x.is_nan() || y.is_nan() {
                        <$t>::NAN
                    } else if x == y {
                        <$t>::from_bits(x.to_bits() | y.to_bits())
                    } else if x < y { x } else { y },
                    BinaryOp::Atan2 => libm_arg(x).atan2(y),
                    BinaryOp::Igamma
                    | BinaryOp::Igammac
                    | BinaryOp::IgammaGradA
                    | BinaryOp::RandomGammaGrad
                    | BinaryOp::Polygamma
                    | BinaryOp::Zeta => crate::special::binary(op, x, y),
                    _ => unsupported(op.name(), Self::DTYPE),
                }
            }
            #[inline]
            fn ternary(op: TernaryOp, x: Self, y: Self, z: Self) -> Self {
                match op {
                    TernaryOp::RegularizedIncompleteBeta => crate::special::betainc(x, y, z),
                }
            }
            #[inline]
            fn is_finite(x: Self) -> bool {
                x.is_finite()
            }
            fn lowest() -> Self {
                <$t>::NEG_INFINITY
            }
            fn highest() -> Self {
                <$t>::INFINITY
            }
        }
    )*};
}

impl_float! {
    f32;
    f64;
}

macro_rules! impl_half {
    ($($t:ty;)*) => {$(
        impl Ops for $t {
            // 16-bit floats are computed in f32 and rounded back, as XLA does.
            #[inline]
            fn unary(op: UnaryOp, x: Self) -> Self {
                <$t>::from_f32(f32::unary(op, x.to_f32()))
            }
            #[inline]
            fn binary(op: BinaryOp, x: Self, y: Self) -> Self {
                <$t>::from_f32(f32::binary(op, x.to_f32(), y.to_f32()))
            }
            #[inline]
            fn ternary(op: TernaryOp, x: Self, y: Self, z: Self) -> Self {
                <$t>::from_f32(f32::ternary(op, x.to_f32(), y.to_f32(), z.to_f32()))
            }
            #[inline]
            fn is_finite(x: Self) -> bool {
                x.is_finite()
            }
            fn lowest() -> Self {
                <$t>::NEG_INFINITY
            }
            fn highest() -> Self {
                <$t>::INFINITY
            }
        }
    )*};
}

impl_half! {
    f16;
    bf16;
}

macro_rules! impl_complex {
    ($($t:ty, $f:ty;)*) => {$(
        impl Ops for $t {
            #[inline]
            fn unary(op: UnaryOp, x: Self) -> Self {
                match op {
                    UnaryOp::Neg => -x,
                    // The magnitude, as a complex number with a zero
                    // imaginary part (the primitive returns the real part).
                    UnaryOp::Abs => Self::new(x.abs(), 0.0),
                    UnaryOp::Sign => x.sign(),
                    UnaryOp::Exp => x.exp(),
                    UnaryOp::Expm1 => x.expm1(),
                    UnaryOp::Log => x.log(),
                    UnaryOp::Log1p => x.log1p(),
                    UnaryOp::Sqrt => x.sqrt(),
                    UnaryOp::Rsqrt => x.rsqrt(),
                    UnaryOp::Sin => x.sin(),
                    UnaryOp::Cos => x.cos(),
                    UnaryOp::Tan => x.tan(),
                    UnaryOp::Tanh => x.tanh(),
                    UnaryOp::Logistic => x.logistic(),
                    UnaryOp::Square => x * x,
                    _ => unsupported(op.name(), Self::DTYPE),
                }
            }
            #[inline]
            fn binary(op: BinaryOp, x: Self, y: Self) -> Self {
                match op {
                    BinaryOp::Add => x + y,
                    BinaryOp::Sub => x - y,
                    BinaryOp::Mul => x * y,
                    BinaryOp::Div => x / y,
                    BinaryOp::Pow => x.pow(y),
                    BinaryOp::Max => x.max(y),
                    BinaryOp::Min => x.min(y),
                    _ => unsupported(op.name(), Self::DTYPE),
                }
            }
            #[inline]
            fn is_finite(x: Self) -> bool {
                x.is_finite()
            }
            fn lowest() -> Self {
                Self::new(<$f>::NEG_INFINITY, <$f>::NEG_INFINITY)
            }
            fn highest() -> Self {
                Self::new(<$f>::INFINITY, <$f>::INFINITY)
            }
        }
    )*};
}

impl_complex! {
    crate::c64, f32;
    crate::c128, f64;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_edge_cases_follow_xla() {
        assert_eq!(i32::binary(BinaryOp::Div, 7, 0), -1);
        assert_eq!(i32::binary(BinaryOp::Div, i32::MIN, -1), i32::MIN);
        assert_eq!(i32::binary(BinaryOp::Rem, 7, 0), 7);
        assert_eq!(i32::binary(BinaryOp::Rem, i32::MIN, -1), 0);
        assert_eq!(u8::binary(BinaryOp::Div, 7, 0), u8::MAX);
        assert_eq!(i32::binary(BinaryOp::Add, i32::MAX, 1), i32::MIN);
        assert_eq!(i32::binary(BinaryOp::ShiftLeft, 1, 32), 0);
        assert_eq!(i32::binary(BinaryOp::ShiftLeft, 1, -1), 0);
        assert_eq!(i32::binary(BinaryOp::ShiftRightArithmetic, -8, 40), -1);
        assert_eq!(i32::binary(BinaryOp::ShiftRightLogical, -1, 28), 15);
        assert_eq!(u32::binary(BinaryOp::ShiftRightLogical, 8, 32), 0);
        // Arithmetic shifts of unsigned integers fill with the top bit, as
        // in XLA.
        assert_eq!(u8::binary(BinaryOp::ShiftRightArithmetic, 0x80, 7), 0xFF);
        assert_eq!(u8::binary(BinaryOp::ShiftRightArithmetic, 0x40, 200), 0);
        assert_eq!(
            u32::binary(BinaryOp::ShiftRightArithmetic, u32::MAX, 1),
            u32::MAX
        );
        assert!(!UnaryOp::Abs.supports(DType::U8));
        assert_eq!(i32::unary(UnaryOp::Abs, i32::MIN), i32::MIN);
    }

    #[test]
    fn float_edge_cases_follow_xla() {
        assert!(f32::binary(BinaryOp::Max, 1.0, f32::NAN).is_nan());
        assert!(f32::binary(BinaryOp::Min, f32::NAN, 1.0).is_nan());
        assert_eq!(f32::binary(BinaryOp::Rem, -7.0, 3.0), -1.0);
        assert_eq!(
            f32::unary(UnaryOp::Sign, -0.0).to_bits(),
            (-0.0f32).to_bits()
        );
        assert!(f32::unary(UnaryOp::Sign, f32::NAN).is_nan());
        assert_eq!(f32::unary(UnaryOp::Round, 2.5), 3.0);
        assert_eq!(f32::unary(UnaryOp::RoundEven, 2.5), 2.0);
        assert_eq!(f64::unary(UnaryOp::ErfInv, 0.0), 0.0);
        assert!((f64::unary(UnaryOp::ErfInv, 0.5) - 0.476_936_276_204_47).abs() < 1e-12);
        assert!(!compare(CompareOp::Eq, f32::NAN, f32::NAN));
        assert!(compare(CompareOp::Ne, f32::NAN, f32::NAN));
        assert_eq!(
            bf16::binary(BinaryOp::Add, bf16::ONE, bf16::ONE),
            bf16::from_f32(2.0)
        );
    }

    #[test]
    fn support_tables() {
        assert!(UnaryOp::Not.supports(DType::Bool));
        assert!(!UnaryOp::Sin.supports(DType::I32));
        assert!(BinaryOp::Max.supports(DType::Bool));
        assert!(!BinaryOp::Add.supports(DType::Bool));
        assert!(!BinaryOp::ShiftLeft.supports(DType::F32));
    }

    #[test]
    fn integer_powers() {
        assert_eq!(integer_pow(3i32, 5), 243);
        assert_eq!(integer_pow(2.0f32, -2), 0.25);
        assert_eq!(integer_pow(7u8, 0), 1);
    }
}
