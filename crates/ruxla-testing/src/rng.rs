//! A small deterministic random number generator for test samples.

use ruxla_ir::{DType, DTypeKind, HostArray, Shape, Value};
use ruxla_kernels::{BinaryOp, Element, Ops, with_dtype};

/// A deterministic random number generator (SplitMix64).
///
/// Test samples must be reproducible, so the generator is seeded explicitly
/// and does not depend on external crates.
#[derive(Clone, Debug)]
pub struct Rng(u64);

/// The range of values to draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Domain {
    /// Small values of either sign: `[-3, 3]` for floats, `[-10, 10]` for
    /// integers (`[0, 20]` for unsigned).
    Any,
    /// Positive values: `[0.1, 3]` for floats, `[1, 10]` for integers.
    Positive,
    /// Nonzero values, for divisors.
    NonZero,
    /// Values in `(-1, 1)`, for `erf_inv`.
    Unit,
    /// Values in `(0, 1)`: `[0.01, 0.99]` for floats, 0 or 1 for integers.
    Probability,
}

impl Rng {
    /// Creates a generator from a seed.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Returns the next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a uniform float in `[lo, hi)`.
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let unit = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        lo + (hi - lo) * unit
    }

    /// Returns a uniform integer in `[lo, hi]`.
    pub fn int(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span) as i64
    }

    fn sign(&mut self, x: f64) -> f64 {
        if self.next_u64().is_multiple_of(2) {
            x
        } else {
            -x
        }
    }

    fn value(&mut self, dtype: DType, domain: Domain) -> Value {
        match dtype.kind() {
            DTypeKind::Complex => {
                let Value::Float(re) = self.value(DType::F64, domain) else {
                    unreachable!("floats")
                };
                let im = match domain {
                    Domain::Unit | Domain::Probability => self.uniform(-0.99, 0.99),
                    _ => self.uniform(-3.0, 3.0),
                };
                Value::Complex(re, im)
            }
            DTypeKind::Bool => Value::Bool(self.next_u64().is_multiple_of(2)),
            DTypeKind::Float => Value::Float(match domain {
                Domain::Any => self.uniform(-3.0, 3.0),
                Domain::Positive => self.uniform(0.1, 3.0),
                Domain::NonZero => {
                    let x = self.uniform(0.5, 3.0);
                    self.sign(x)
                }
                Domain::Unit => self.uniform(-0.99, 0.99),
                Domain::Probability => self.uniform(0.01, 0.99),
            }),
            DTypeKind::UnsignedInt => Value::UInt(match domain {
                Domain::Any => self.int(0, 20) as u64,
                Domain::Positive | Domain::NonZero => self.int(1, 10) as u64,
                Domain::Unit | Domain::Probability => self.int(0, 1) as u64,
            }),
            DTypeKind::SignedInt => Value::Int(match domain {
                Domain::Any => self.int(-10, 10),
                Domain::Positive => self.int(1, 10),
                Domain::NonZero => {
                    let x = self.int(1, 10) as f64;
                    self.sign(x) as i64
                }
                Domain::Unit => self.int(-1, 1),
                Domain::Probability => self.int(0, 1),
            }),
        }
    }

    /// Returns a random host array.
    pub fn array(&mut self, shape: impl Into<Shape>, dtype: DType, domain: Domain) -> HostArray {
        let shape = shape.into();
        let values: Vec<Value> = (0..shape.size())
            .map(|_| self.value(dtype, domain))
            .collect();
        from_values(&values, shape, dtype)
    }
}

/// Builds an array from values, converted to `dtype` as `Element::from_value`
/// does.
pub fn from_values(values: &[Value], shape: impl Into<Shape>, dtype: DType) -> HostArray {
    with_dtype!(dtype, |T| HostArray::from_vec(
        values.iter().map(|&v| T::from_value(v)).collect::<Vec<T>>(),
        shape
    ))
}

/// Returns values at the edges of a type: NaN, infinities, signed zeros, and
/// halfway cases for floats; the extremes, -1, 0, and 1 for integers.
///
/// For complex types, pairs of such values for the real and imaginary
/// parts.
pub fn edge_values(dtype: DType) -> HostArray {
    if dtype.is_complex() {
        let (inf, nan) = (f64::INFINITY, f64::NAN);
        let pairs = [
            (0.0, 0.0),
            (-0.0, 0.0),
            (0.0, -0.0),
            (1.0, 0.0),
            (0.0, 1.0),
            (-1.0, -1.0),
            (2.5, -1.5),
            (-0.5, 0.5),
            (1e-30, 1e-30),
            (3.0e38, 3.0e38),
            (inf, 0.0),
            (-inf, 1.0),
            (0.0, inf),
            (1.0, -inf),
            (inf, inf),
            (nan, 0.0),
            (0.0, nan),
            (nan, nan),
        ];
        let values: Vec<Value> = pairs
            .iter()
            .map(|&(re, im)| Value::Complex(re, im))
            .collect();
        let n = values.len();
        return from_values(&values, [n], dtype);
    }
    with_dtype!(dtype, |T| {
        let mut v: Vec<T> = vec![<T as Ops>::lowest(), <T as Ops>::highest()];
        let small: &[f64] = match dtype.kind() {
            DTypeKind::Bool => &[0.0, 1.0],
            DTypeKind::Float => &[
                f64::NAN,
                0.0,
                -0.0,
                1.0,
                -1.0,
                0.5,
                -0.5,
                1.5,
                2.5,
                -2.5,
                1e-30,
                3.0e38,
                65504.0,
            ],
            DTypeKind::SignedInt => &[-1.0, 0.0, 1.0, 2.0, 7.0, 100.0],
            DTypeKind::UnsignedInt => &[0.0, 1.0, 2.0, 7.0, 100.0],
            DTypeKind::Complex => unreachable!("handled above"),
        };
        v.extend(small.iter().map(|&x| T::from_value(Value::Float(x))));
        if dtype.kind() == DTypeKind::SignedInt {
            let one = T::from_value(Value::Int(1));
            v.push(Ops::binary(BinaryOp::Add, <T as Ops>::lowest(), one));
        }
        let n = v.len();
        HostArray::from_vec(v, [n])
    })
}
