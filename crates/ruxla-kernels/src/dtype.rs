//! Element types and conversions between them.

use std::fmt;

use half::{bf16, f16};

use crate::complex::{c64, c128};

/// The element type of a value.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum DType {
    /// `bool`.
    Bool,
    /// `i8`.
    I8,
    /// `i16`.
    I16,
    /// `i32`.
    I32,
    /// `i64`.
    I64,
    /// `u8`.
    U8,
    /// `u16`.
    U16,
    /// `u32`.
    U32,
    /// `u64`.
    U64,
    /// IEEE half precision.
    F16,
    /// bfloat16.
    BF16,
    /// `f32`.
    F32,
    /// `f64`.
    F64,
    /// A complex number made of two `f32`s (`complex64`).
    C64,
    /// A complex number made of two `f64`s (`complex128`).
    C128,
}

/// The kind of an element type.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DTypeKind {
    /// `bool`.
    Bool,
    /// Signed integers.
    SignedInt,
    /// Unsigned integers.
    UnsignedInt,
    /// Floating point numbers.
    Float,
    /// Complex numbers.
    Complex,
}

impl DType {
    /// Every element type.
    pub const ALL: [DType; 15] = [
        DType::Bool,
        DType::I8,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::U8,
        DType::U16,
        DType::U32,
        DType::U64,
        DType::F16,
        DType::BF16,
        DType::F32,
        DType::F64,
        DType::C64,
        DType::C128,
    ];

    /// Returns the kind.
    pub fn kind(self) -> DTypeKind {
        match self {
            DType::Bool => DTypeKind::Bool,
            DType::I8 | DType::I16 | DType::I32 | DType::I64 => DTypeKind::SignedInt,
            DType::U8 | DType::U16 | DType::U32 | DType::U64 => DTypeKind::UnsignedInt,
            DType::F16 | DType::BF16 | DType::F32 | DType::F64 => DTypeKind::Float,
            DType::C64 | DType::C128 => DTypeKind::Complex,
        }
    }

    /// Returns whether this is a floating point type.
    pub fn is_float(self) -> bool {
        self.kind() == DTypeKind::Float
    }

    /// Returns whether this is a complex type.
    pub fn is_complex(self) -> bool {
        self.kind() == DTypeKind::Complex
    }

    /// Returns whether this is a floating point or complex type (NumPy's
    /// `inexact`): the types that have derivatives.
    pub fn is_inexact(self) -> bool {
        matches!(self.kind(), DTypeKind::Float | DTypeKind::Complex)
    }

    /// The type of the real and imaginary parts of a complex type (`f32`
    /// for `c64`), or the type itself for other types.
    pub fn real_dtype(self) -> DType {
        match self {
            DType::C64 => DType::F32,
            DType::C128 => DType::F64,
            d => d,
        }
    }

    /// The complex type made of `f32`s or `f64`s, or `None` for other types.
    pub fn complex_dtype(self) -> Option<DType> {
        match self {
            DType::F32 | DType::C64 => Some(DType::C64),
            DType::F64 | DType::C128 => Some(DType::C128),
            _ => None,
        }
    }

    /// Returns whether this is an integer type.
    pub fn is_int(self) -> bool {
        matches!(self.kind(), DTypeKind::SignedInt | DTypeKind::UnsignedInt)
    }

    /// Returns the size of an element in bytes.
    pub fn size_in_bytes(self) -> usize {
        match self {
            DType::Bool | DType::I8 | DType::U8 => 1,
            DType::I16 | DType::U16 | DType::F16 | DType::BF16 => 2,
            DType::I32 | DType::U32 | DType::F32 => 4,
            DType::I64 | DType::U64 | DType::F64 | DType::C64 => 8,
            DType::C128 => 16,
        }
    }

    /// Returns the name, as JAX prints it in jaxprs (`f32`, `i32`, ...).
    pub fn name(self) -> &'static str {
        match self {
            DType::Bool => "bool",
            DType::I8 => "i8",
            DType::I16 => "i16",
            DType::I32 => "i32",
            DType::I64 => "i64",
            DType::U8 => "u8",
            DType::U16 => "u16",
            DType::U32 => "u32",
            DType::U64 => "u64",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::F32 => "f32",
            DType::F64 => "f64",
            DType::C64 => "c64",
            DType::C128 => "c128",
        }
    }

    /// Returns the element type with the given name.
    pub fn from_name(name: &str) -> Option<DType> {
        DType::ALL.into_iter().find(|d| d.name() == name)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A value of any element type, widened without loss: the common form
/// through which conversions go.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Value {
    /// A boolean.
    Bool(bool),
    /// A signed integer.
    Int(i64),
    /// An unsigned integer.
    UInt(u64),
    /// A floating point number (every element type's values are exact).
    Float(f64),
    /// A complex number: the real and imaginary parts.
    Complex(f64, f64),
}

mod sealed {
    pub trait Sealed {}
}

/// A Rust type that is an element type of ruxla. It is implemented for
/// `bool`, the integer types, `f16`, `bf16`, `f32`, `f64`, [`c64`], and
/// [`c128`].
pub trait Element:
    Copy
    + Send
    + Sync
    + PartialEq
    + PartialOrd
    + Default
    + fmt::Debug
    + 'static
    + sealed::Sealed
    + crate::ops::Ops
    + crate::buffer::BufferElement
{
    /// The element type.
    const DTYPE: DType;

    /// The type of the real and imaginary parts of a complex type, or the
    /// type itself for other types (the type of `abs`).
    type Real: Element;

    /// The real part (the value itself for other types than complex).
    fn re(self) -> Self::Real;

    /// The imaginary part (zero for other types than complex).
    fn im(self) -> Self::Real;

    /// The complex number with the given parts (for other types than
    /// complex, the real part; the imaginary part is ignored).
    fn from_parts(re: Self::Real, im: Self::Real) -> Self;

    /// Widens the value without loss.
    fn to_value(self) -> Value;

    /// Converts a value, with the semantics of XLA's `convert` (see
    /// [`cast`]).
    fn from_value(v: Value) -> Self;

    /// Writes the native-endian bytes of the value.
    fn write_bytes(self, out: &mut Vec<u8>);

    /// Reads a value from native-endian bytes of the right length.
    fn read_bytes(bytes: &[u8]) -> Self;

    /// The bit pattern, zero-extended to 64 bits (`bool` is 0 or 1).
    fn to_bits(self) -> u64;

    /// The value of a bit pattern in the low bits (the rest is ignored).
    fn from_bits(bits: u64) -> Self;
}

/// Converts between element types with the semantics of XLA's `convert` on
/// CPU:
///
/// - from complex to other types: the real part is converted (as
///   `lax.convert_element_type` lowers it);
/// - to complex: the real part is converted, and the imaginary part is 0;
/// - to `bool`: nonzero (and NaN) is `true`;
/// - float to integer: rounds toward zero and saturates; NaN is 0;
/// - integer to integer: wraps around;
/// - to `f32` and `f64`: rounded once;
/// - to `f16` and `bf16`: rounded through `f32`, as XLA does.
#[inline]
pub fn cast<T: Element, U: Element>(x: T) -> U {
    U::from_value(x.to_value())
}

macro_rules! impl_int {
    ($($t:ty => $d:ident, $v:ident;)*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {
            const DTYPE: DType = DType::$d;
            type Real = $t;
            #[inline]
            fn re(self) -> Self {
                self
            }
            #[inline]
            fn im(self) -> Self {
                Self::default()
            }
            #[inline]
            fn from_parts(re: Self, _: Self) -> Self {
                re
            }
            #[inline]
            fn to_value(self) -> Value {
                Value::$v(self as _)
            }
            #[inline]
            fn from_value(v: Value) -> Self {
                match v {
                    Value::Bool(b) => b as $t,
                    Value::Int(i) => i as $t,
                    Value::UInt(u) => u as $t,
                    // `as` rounds toward zero, saturates, and maps NaN to 0.
                    Value::Float(f) | Value::Complex(f, _) => f as $t,
                }
            }
            fn write_bytes(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_ne_bytes());
            }
            fn read_bytes(bytes: &[u8]) -> Self {
                <$t>::from_ne_bytes(bytes.try_into().expect("element size"))
            }
            #[inline]
            fn to_bits(self) -> u64 {
                (self as u64) & (u64::MAX >> (64 - <$t>::BITS))
            }
            #[inline]
            fn from_bits(bits: u64) -> Self {
                bits as $t
            }
        }
    )*};
}

impl_int! {
    i8 => I8, Int;
    i16 => I16, Int;
    i32 => I32, Int;
    i64 => I64, Int;
    u8 => U8, UInt;
    u16 => U16, UInt;
    u32 => U32, UInt;
    u64 => U64, UInt;
}

impl sealed::Sealed for bool {}
impl Element for bool {
    const DTYPE: DType = DType::Bool;
    type Real = bool;
    #[inline]
    fn re(self) -> Self {
        self
    }
    #[inline]
    fn im(self) -> Self {
        Self::default()
    }
    #[inline]
    fn from_parts(re: Self, _: Self) -> Self {
        re
    }
    #[inline]
    fn to_value(self) -> Value {
        Value::Bool(self)
    }
    #[inline]
    fn from_value(v: Value) -> Self {
        match v {
            Value::Bool(b) => b,
            Value::Int(i) => i != 0,
            Value::UInt(u) => u != 0,
            Value::Float(f) | Value::Complex(f, _) => f != 0.0,
        }
    }
    fn write_bytes(self, out: &mut Vec<u8>) {
        out.push(u8::from(self));
    }
    fn read_bytes(bytes: &[u8]) -> Self {
        bytes[0] != 0
    }
    #[inline]
    fn to_bits(self) -> u64 {
        u64::from(self)
    }
    #[inline]
    fn from_bits(bits: u64) -> Self {
        bits & 1 != 0
    }
}

impl sealed::Sealed for f64 {}
impl Element for f64 {
    const DTYPE: DType = DType::F64;
    type Real = f64;
    #[inline]
    fn re(self) -> Self {
        self
    }
    #[inline]
    fn im(self) -> Self {
        Self::default()
    }
    #[inline]
    fn from_parts(re: Self, _: Self) -> Self {
        re
    }
    #[inline]
    fn to_value(self) -> Value {
        Value::Float(self)
    }
    #[inline]
    fn from_value(v: Value) -> Self {
        match v {
            Value::Bool(b) => f64::from(u8::from(b)),
            Value::Int(i) => i as f64,
            Value::UInt(u) => u as f64,
            Value::Float(f) | Value::Complex(f, _) => f,
        }
    }
    fn write_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_ne_bytes());
    }
    fn read_bytes(bytes: &[u8]) -> Self {
        f64::from_ne_bytes(bytes.try_into().expect("element size"))
    }
    #[inline]
    fn to_bits(self) -> u64 {
        f64::to_bits(self)
    }
    #[inline]
    fn from_bits(bits: u64) -> Self {
        f64::from_bits(bits)
    }
}

impl sealed::Sealed for f32 {}
impl Element for f32 {
    const DTYPE: DType = DType::F32;
    type Real = f32;
    #[inline]
    fn re(self) -> Self {
        self
    }
    #[inline]
    fn im(self) -> Self {
        Self::default()
    }
    #[inline]
    fn from_parts(re: Self, _: Self) -> Self {
        re
    }
    #[inline]
    fn to_value(self) -> Value {
        Value::Float(f64::from(self))
    }
    #[inline]
    fn from_value(v: Value) -> Self {
        match v {
            Value::Bool(b) => f32::from(u8::from(b)),
            // `as` rounds integers to f32 once (correctly rounded).
            Value::Int(i) => i as f32,
            Value::UInt(u) => u as f32,
            Value::Float(f) | Value::Complex(f, _) => f as f32,
        }
    }
    fn write_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_ne_bytes());
    }
    fn read_bytes(bytes: &[u8]) -> Self {
        f32::from_ne_bytes(bytes.try_into().expect("element size"))
    }
    #[inline]
    fn to_bits(self) -> u64 {
        u64::from(f32::to_bits(self))
    }
    #[inline]
    fn from_bits(bits: u64) -> Self {
        f32::from_bits(bits as u32)
    }
}

macro_rules! impl_half {
    ($($t:ty => $d:ident;)*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {
            const DTYPE: DType = DType::$d;
            type Real = $t;
            #[inline]
            fn re(self) -> Self {
                self
            }
            #[inline]
            fn im(self) -> Self {
                Self::default()
            }
            #[inline]
            fn from_parts(re: Self, _: Self) -> Self {
                re
            }
            #[inline]
            fn to_value(self) -> Value {
                Value::Float(self.to_f64())
            }
            #[inline]
            fn from_value(v: Value) -> Self {
                // Through f32, as XLA converts to 16-bit floats.
                <$t>::from_f32(f32::from_value(v))
            }
            fn write_bytes(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_ne_bytes());
            }
            fn read_bytes(bytes: &[u8]) -> Self {
                <$t>::from_ne_bytes(bytes.try_into().expect("element size"))
            }
            #[inline]
            fn to_bits(self) -> u64 {
                u64::from(<$t>::to_bits(self))
            }
            #[inline]
            fn from_bits(bits: u64) -> Self {
                <$t>::from_bits(bits as u16)
            }
        }
    )*};
}

impl_half! {
    f16 => F16;
    bf16 => BF16;
}

macro_rules! impl_complex {
    ($($t:ty => $d:ident, $f:ty, $bits:ty;)*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {
            const DTYPE: DType = DType::$d;
            type Real = $f;
            #[inline]
            fn re(self) -> $f {
                self.re
            }
            #[inline]
            fn im(self) -> $f {
                self.im
            }
            #[inline]
            fn from_parts(re: $f, im: $f) -> Self {
                Self::new(re, im)
            }
            #[inline]
            fn to_value(self) -> Value {
                Value::Complex(f64::from(self.re), f64::from(self.im))
            }
            #[inline]
            fn from_value(v: Value) -> Self {
                match v {
                    Value::Complex(re, im) => Self::new(re as $f, im as $f),
                    v => Self::new(<$f>::from_value(v), 0.0),
                }
            }
            fn write_bytes(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.re.to_ne_bytes());
                out.extend_from_slice(&self.im.to_ne_bytes());
            }
            fn read_bytes(bytes: &[u8]) -> Self {
                let (re, im) = bytes.split_at(bytes.len() / 2);
                Self::new(
                    <$f>::from_ne_bytes(re.try_into().expect("element size")),
                    <$f>::from_ne_bytes(im.try_into().expect("element size")),
                )
            }
            /// The bits of the real part in the low half and those of the
            /// imaginary part in the high half (`c128` has more bits than
            /// fit, and panics).
            #[inline]
            fn to_bits(self) -> u64 {
                assert!(
                    std::mem::size_of::<$bits>() <= 4,
                    "{} has more than 64 bits",
                    Self::DTYPE
                );
                (self.re.to_bits() as u64) | ((self.im.to_bits() as u64) << 32)
            }
            #[inline]
            fn from_bits(bits: u64) -> Self {
                assert!(
                    std::mem::size_of::<$bits>() <= 4,
                    "{} has more than 64 bits",
                    Self::DTYPE
                );
                Self::new(<$f>::from_bits(bits as $bits), <$f>::from_bits((bits >> 32) as $bits))
            }
        }
    )*};
}

impl_complex! {
    c64 => C64, f32, u32;
    c128 => C128, f64, u64;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions_follow_xla() {
        assert_eq!(cast::<f32, i32>(f32::NAN), 0);
        assert_eq!(cast::<f32, i32>(1e10), i32::MAX);
        assert_eq!(cast::<f32, u8>(-3.5), 0);
        assert_eq!(cast::<i32, u8>(-2), 254);
        assert!(cast::<f32, bool>(f32::NAN));
        assert_eq!(cast::<bool, f32>(true), 1.0);
        // Integers are rounded to f32 once: halfway between two f32s plus
        // one rounds up, although the nearest f64 is exactly halfway.
        let x = (1i64 << 60) + (1 << 36) + 1;
        assert_eq!(cast::<i64, f32>(x), ((1i64 << 60) + (1 << 37)) as f32);
        // 16-bit floats are rounded through f32.
        let y = (1u64 << 60) + (1 << 52) + 1;
        assert_eq!(cast::<u64, bf16>(y), bf16::from_f32((1u64 << 60) as f32));
    }

    #[test]
    fn bits_round_trip() {
        assert_eq!((-1i8).to_bits(), 0xFF);
        assert_eq!(i8::from_bits(0xFF), -1);
        assert_eq!(f32::from_bits(1.5f32.to_bits()), 1.5);
        assert_eq!(bf16::from_bits(bf16::ONE.to_bits()), bf16::ONE);
        assert_eq!(<u16 as Element>::to_bits(0xABCD), 0xABCD);
    }

    #[test]
    fn names_round_trip() {
        for d in DType::ALL {
            assert_eq!(DType::from_name(d.name()), Some(d));
        }
    }
}
