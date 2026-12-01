//! Special functions: `lgamma`, `digamma`, `erf`, `erfc`, the exponentially
//! scaled Bessel functions, the incomplete gamma and beta functions,
//! `polygamma`, and `zeta`.
//!
//! Each function is written once, against [`Builder`], in the masked,
//! vectorized style of XLA's and JAX's own implementations: loops carry a
//! mask of the elements that have not converged, and the elements that
//! have converged keep their state, so each element's result does not
//! depend on the other elements. The kernels run the algorithms on scalars
//! (`unary`, `binary`, `ternary`); `ruxla-prims` runs the same code
//! on IR to lower the primitives that JAX lowers by tracing such code.
//!
//! The algorithms follow:
//!
//! - StableHLO's decomposition of CHLO (`ChloLegalizeToStablehlo.cpp`) for
//!   `lgamma`, `digamma`, `erf`, `erfc`, `bessel_i1e`, `polygamma`, and
//!   `zeta`, which XLA expands;
//! - `jax._src.lax.special` for `igamma`, `igammac`, `igamma_grad_a`,
//!   `random_gamma_grad`, `bessel_i0e`, and `regularized_incomplete_beta`.
//!
//! The operations are evaluated in the same order, so the results match XLA
//! up to the implementations of `exp`, `log`, `sin`, and the like, and up
//! to the fusion of multiplications and additions.

mod coefficients;

use coefficients::*;

use crate::dtype::{Element, cast};
use crate::ops::{BinaryOp, CompareOp, Ops, UnaryOp};

/// The values a [`Builder::while_loop`] carries: masks and floats.
pub struct Carry<B: Builder> {
    /// The boolean values.
    pub bools: Vec<B::B>,
    /// The floating point values.
    pub floats: Vec<B::F>,
}

impl<B: Builder> std::fmt::Debug for Carry<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Carry")
            .field("bools", &self.bools.len())
            .field("floats", &self.floats.len())
            .finish()
    }
}

impl<B: Builder> Clone for Carry<B> {
    fn clone(&self) -> Self {
        Self {
            bools: self.bools.clone(),
            floats: self.floats.clone(),
        }
    }
}

/// The operations the special functions are written with.
///
/// Floats ([`Builder::F`]) have one type, `f32` or `f64` (16-bit floats are
/// computed in `f32`), and every value has the same shape.
pub trait Builder: Sized {
    /// A floating point value.
    type F: Clone;
    /// A boolean value.
    type B: Clone;

    /// Whether the floats are `f64` (otherwise `f32`).
    fn is_f64(&self) -> bool;
    /// A constant, rounded to the float type.
    fn constant(&mut self, v: f64) -> Self::F;
    /// A unary operation.
    fn unary(&mut self, op: UnaryOp, x: &Self::F) -> Self::F;
    /// A binary operation.
    fn binary(&mut self, op: BinaryOp, x: &Self::F, y: &Self::F) -> Self::F;
    /// A comparison.
    fn compare(&mut self, op: CompareOp, x: &Self::F, y: &Self::F) -> Self::B;
    /// A logical operation on masks (`And`, `Or`).
    fn logical(&mut self, op: BinaryOp, x: &Self::B, y: &Self::B) -> Self::B;
    /// Logical not.
    fn not(&mut self, x: &Self::B) -> Self::B;
    /// `pred ? on_true : on_false`, element by element.
    fn select(&mut self, pred: &Self::B, on_true: &Self::F, on_false: &Self::F) -> Self::F;
    /// A constant mask.
    fn mask(&mut self, v: bool) -> Self::B;
    /// Whether each element is finite.
    fn is_finite(&mut self, x: &Self::F) -> Self::B;
    /// Whether any element is true, broadcast to every element.
    fn any(&mut self, x: &Self::B) -> Self::B;
    /// Repeats `body` while `cond` holds (for any element).
    fn while_loop(
        &mut self,
        init: Carry<Self>,
        cond: &mut dyn FnMut(&mut Self, &Carry<Self>) -> Self::B,
        body: &mut dyn FnMut(&mut Self, &Carry<Self>) -> Carry<Self>,
    ) -> Carry<Self>;

    /// `lgamma`, which a builder may emit as a primitive.
    fn lgamma(&mut self, x: &Self::F) -> Self::F {
        lgamma(self, x)
    }
    /// `digamma`, which a builder may emit as a primitive.
    fn digamma(&mut self, x: &Self::F) -> Self::F {
        digamma(self, x)
    }
}

/// Shorthands for the operations of a [`Builder`].
trait Ext: Builder {
    fn c(&mut self, v: f64) -> Self::F {
        self.constant(v)
    }
    fn add(&mut self, x: &Self::F, y: &Self::F) -> Self::F {
        self.binary(BinaryOp::Add, x, y)
    }
    fn sub(&mut self, x: &Self::F, y: &Self::F) -> Self::F {
        self.binary(BinaryOp::Sub, x, y)
    }
    fn mul(&mut self, x: &Self::F, y: &Self::F) -> Self::F {
        self.binary(BinaryOp::Mul, x, y)
    }
    fn div(&mut self, x: &Self::F, y: &Self::F) -> Self::F {
        self.binary(BinaryOp::Div, x, y)
    }
    fn addc(&mut self, x: &Self::F, v: f64) -> Self::F {
        let c = self.c(v);
        self.add(x, &c)
    }
    fn subc(&mut self, x: &Self::F, v: f64) -> Self::F {
        let c = self.c(v);
        self.sub(x, &c)
    }
    fn csub(&mut self, v: f64, x: &Self::F) -> Self::F {
        let c = self.c(v);
        self.sub(&c, x)
    }
    fn mulc(&mut self, x: &Self::F, v: f64) -> Self::F {
        let c = self.c(v);
        self.mul(x, &c)
    }
    fn cmul(&mut self, v: f64, x: &Self::F) -> Self::F {
        let c = self.c(v);
        self.mul(&c, x)
    }
    fn neg(&mut self, x: &Self::F) -> Self::F {
        self.unary(UnaryOp::Neg, x)
    }
    fn abs(&mut self, x: &Self::F) -> Self::F {
        self.unary(UnaryOp::Abs, x)
    }
    fn log(&mut self, x: &Self::F) -> Self::F {
        self.unary(UnaryOp::Log, x)
    }
    fn log1p(&mut self, x: &Self::F) -> Self::F {
        self.unary(UnaryOp::Log1p, x)
    }
    fn exp(&mut self, x: &Self::F) -> Self::F {
        self.unary(UnaryOp::Exp, x)
    }
    fn sqrt(&mut self, x: &Self::F) -> Self::F {
        self.unary(UnaryOp::Sqrt, x)
    }
    fn floor(&mut self, x: &Self::F) -> Self::F {
        self.unary(UnaryOp::Floor, x)
    }
    fn cmp(&mut self, op: CompareOp, x: &Self::F, y: &Self::F) -> Self::B {
        self.compare(op, x, y)
    }
    fn cmpc(&mut self, op: CompareOp, x: &Self::F, v: f64) -> Self::B {
        let c = self.c(v);
        self.compare(op, x, &c)
    }
    fn and(&mut self, x: &Self::B, y: &Self::B) -> Self::B {
        self.logical(BinaryOp::And, x, y)
    }
    fn or(&mut self, x: &Self::B, y: &Self::B) -> Self::B {
        self.logical(BinaryOp::Or, x, y)
    }
    fn or_all(&mut self, xs: &[Self::B]) -> Self::B {
        let mut acc = xs[0].clone();
        for x in &xs[1..] {
            acc = self.or(&acc, x);
        }
        acc
    }
    fn selc(&mut self, pred: &Self::B, v: f64, on_false: &Self::F) -> Self::F {
        let c = self.c(v);
        self.select(pred, &c, on_false)
    }
    fn is_nan(&mut self, x: &Self::F) -> Self::B {
        self.compare(CompareOp::Ne, x, x)
    }
    /// The machine epsilon of the float type.
    fn eps(&self) -> f64 {
        if self.is_f64() {
            f64::EPSILON
        } else {
            f64::from(f32::EPSILON)
        }
    }
    /// The largest finite value of the float type.
    fn max_value(&self) -> f64 {
        if self.is_f64() {
            f64::MAX
        } else {
            f64::from(f32::MAX)
        }
    }
    /// The smallest positive normal value of the float type.
    fn tiny(&self) -> f64 {
        if self.is_f64() {
            f64::MIN_POSITIVE
        } else {
            f64::from(f32::MIN_POSITIVE)
        }
    }
    /// The smallest positive subnormal value of the float type.
    fn smallest(&self) -> f64 {
        if self.is_f64() {
            f64::from_bits(1)
        } else {
            f64::from(f32::from_bits(1))
        }
    }
}

impl<B: Builder> Ext for B {}

use CompareOp::{Eq, Ge, Gt, Le, Lt, Ne};

/// Evaluates `c[0] x^(n-1) + ... + c[n-1]` by Horner's rule.
fn polynomial<B: Builder>(b: &mut B, x: &B::F, coefficients: &[f64]) -> B::F {
    let mut poly = b.c(coefficients[0]);
    for &c in &coefficients[1..] {
        poly = b.mul(&poly, x);
        poly = b.addc(&poly, c);
    }
    poly
}

/// Evaluates a Chebyshev series by Clenshaw's recurrence, as Cephes does.
fn chebyshev<B: Builder>(b: &mut B, x: &B::F, coefficients: &[f64]) -> B::F {
    let mut b0 = b.c(0.0);
    let mut b1 = b0.clone();
    let mut b2 = b0.clone();
    for &c in coefficients {
        b2 = b1;
        b1 = b0;
        let t = b.mul(x, &b1);
        let t = b.sub(&t, &b2);
        b0 = b.addc(&t, c);
    }
    let r = b.sub(&b0, &b2);
    b.mulc(&r, 0.5)
}

/// Widens `f32` literals, so that coefficients written for `f32` round as
/// they do in C++.
fn widen<const N: usize>(c: [f32; N]) -> [f64; N] {
    c.map(f64::from)
}

// ---------------------------------------------------------------------------
// erf and erfc

/// `erfc` for `|x| >= 1` (`f64`).
fn erfc_ge_one_f64<B: Builder>(b: &mut B, x: &B::F) -> B::F {
    let x_sq = b.mul(x, x);
    let z = b.neg(&x_sq);
    let exp_z = b.exp(&z);
    let abs_x = b.abs(x);
    let p = polynomial(b, &abs_x, &ERFC_P_F64);
    let exp_p = b.mul(&exp_z, &p);
    let q = polynomial(b, &abs_x, &ERFC_Q_F64);
    let approx_1_8 = b.div(&exp_p, &q);
    let r = polynomial(b, &abs_x, &ERFC_R_F64);
    let exp_r = b.mul(&exp_z, &r);
    let s = polynomial(b, &abs_x, &ERFC_S_F64);
    let approx_8_inf = b.div(&exp_r, &s);
    let lt8 = b.cmpc(Lt, &abs_x, 8.0);
    let approx = b.select(&lt8, &approx_1_8, &approx_8_inf);
    let underflow = b.cmpc(Lt, &z, -ERFC_MAXLOG_F64);
    let clamped = b.selc(&underflow, 0.0, &approx);
    let negative = b.cmpc(Lt, x, 0.0);
    let reflected = b.csub(2.0, &clamped);
    b.select(&negative, &reflected, &clamped)
}

/// `erf` for `|x| <= 1` (`f64`).
fn erf_le_one_f64<B: Builder>(b: &mut B, x: &B::F) -> B::F {
    let x_sq = b.mul(x, x);
    let t = polynomial(b, &x_sq, &ERF_T_F64);
    let xt = b.mul(x, &t);
    let u = polynomial(b, &x_sq, &ERF_U_F64);
    b.div(&xt, &u)
}

/// `erfc` for `|x| >= 1` (`f32`).
fn erfc_ge_one_f32<B: Builder>(b: &mut B, x: &B::F) -> B::F {
    let x_sq = b.mul(x, x);
    let z = b.neg(&x_sq);
    let abs_x = b.abs(x);
    let one = b.c(1.0);
    let rx_sq = b.div(&one, &x_sq);
    let exp_z = b.exp(&z);
    let r_abs = b.div(&one, &abs_x);
    let e = b.mul(&exp_z, &r_abs);
    let lt2 = b.cmpc(Lt, &abs_x, 2.0);
    let p = polynomial(b, &rx_sq, &widen(ERFC_P_F32));
    let r = polynomial(b, &rx_sq, &widen(ERFC_R_F32));
    let poly = b.select(&lt2, &p, &r);
    let approx = b.mul(&e, &poly);
    let underflow = b.cmpc(Lt, &z, -ERFC_MAXLOG_F32);
    let clamped = b.selc(&underflow, 0.0, &approx);
    let negative = b.cmpc(Lt, x, 0.0);
    let reflected = b.csub(2.0, &clamped);
    b.select(&negative, &reflected, &clamped)
}

/// `erf` for `|x| <= 1` (`f32`).
fn erf_le_one_f32<B: Builder>(b: &mut B, x: &B::F) -> B::F {
    let x_sq = b.mul(x, x);
    let t = polynomial(b, &x_sq, &widen(ERF_T_F32));
    b.mul(x, &t)
}

/// The error function.
pub fn erf<B: Builder>(b: &mut B, x: &B::F) -> B::F {
    if b.is_f64() {
        let erf_approx = erf_le_one_f64(b, x);
        let erfc_approx = erfc_ge_one_f64(b, x);
        let from_erfc = b.csub(1.0, &erfc_approx);
        let abs_x = b.abs(x);
        let lt1 = b.cmpc(Lt, &abs_x, 1.0);
        return b.select(&lt1, &erf_approx, &from_erfc);
    }
    // The same rational approximation as Eigen's.
    let lo = b.c(-4.0);
    let hi = b.c(4.0);
    let x = b.binary(BinaryOp::Max, x, &lo);
    let x = b.binary(BinaryOp::Min, &x, &hi);
    let x_sq = b.mul(&x, &x);
    let a = polynomial(b, &x_sq, &widen(ERF_ALPHA_F32));
    let bt = polynomial(b, &x_sq, &widen(ERF_BETA_F32));
    let xa = b.mul(&x, &a);
    let erf = b.div(&xa, &bt);
    let lo = b.c(-1.0);
    let hi = b.c(1.0);
    let erf = b.binary(BinaryOp::Max, &erf, &lo);
    b.binary(BinaryOp::Min, &erf, &hi)
}

/// The complementary error function.
pub fn erfc<B: Builder>(b: &mut B, x: &B::F) -> B::F {
    let (erfc_approx, erf_approx) = if b.is_f64() {
        (erfc_ge_one_f64(b, x), erf_le_one_f64(b, x))
    } else {
        (erfc_ge_one_f32(b, x), erf_le_one_f32(b, x))
    };
    let from_erf = b.csub(1.0, &erf_approx);
    let abs_x = b.abs(x);
    let lt1 = b.cmpc(Lt, &abs_x, 1.0);
    b.select(&lt1, &from_erf, &erfc_approx)
}

/// The inverse error function: M. Giles' approximation, as StableHLO
/// decomposes `chlo.erf_inv`.
pub fn erf_inv<B: Builder>(b: &mut B, x: &B::F) -> B::F {
    let neg_x = b.neg(x);
    let minus_x_sq = b.mul(x, &neg_x);
    let l = b.log1p(&minus_x_sq);
    let w = b.neg(&l);
    let mut p;
    if b.is_f64() {
        let lt625 = b.cmpc(Lt, &w, 6.25);
        let lt16 = b.cmpc(Lt, &w, 16.0);
        let coefficient = |b: &mut B, i: usize| {
            let mut c = b.c(ERF_INV_LT625_F64[i]);
            if i < 19 {
                let o = b.c(ERF_INV_LT16_F64[i]);
                c = b.select(&lt625, &c, &o);
            }
            if i < 17 {
                let o = b.c(ERF_INV_GE16_F64[i]);
                c = b.select(&lt16, &c, &o);
            }
            c
        };
        let sqrt_w = b.sqrt(&w);
        let w_minus = b.subc(&w, 3.125);
        let c325 = b.c(3.25);
        let c5 = b.c(5.0);
        let s = b.select(&lt16, &c325, &c5);
        let s = b.sub(&sqrt_w, &s);
        let w = b.select(&lt625, &w_minus, &s);
        p = coefficient(b, 0);
        for i in 1..17 {
            let c = coefficient(b, i);
            let pw = b.mul(&p, &w);
            p = b.add(&c, &pw);
        }
        for (i, mask) in (17..23).map(|i| (i, if i < 19 { &lt16 } else { &lt625 })) {
            let c = coefficient(b, i);
            let pw = b.mul(&p, &w);
            let next = b.add(&c, &pw);
            p = b.select(mask, &next, &p);
        }
    } else {
        let lt = b.cmpc(Lt, &w, 5.0);
        let coefficient = |b: &mut B, i: usize| {
            let lo = b.c(f64::from(ERF_INV_LT5_F32[i]));
            let hi = b.c(f64::from(ERF_INV_GE5_F32[i]));
            b.select(&lt, &lo, &hi)
        };
        let w_lt = b.subc(&w, 2.5);
        let sqrt_w = b.sqrt(&w);
        let w_ge = b.subc(&sqrt_w, 3.0);
        let w = b.select(&lt, &w_lt, &w_ge);
        p = coefficient(b, 0);
        for i in 1..ERF_INV_LT5_F32.len() {
            let c = coefficient(b, i);
            let pw = b.mul(&p, &w);
            p = b.add(&c, &pw);
        }
    }
    let result = b.mul(&p, x);
    // erf_inv(+-1) = +-inf.
    let abs_x = b.abs(x);
    let is_one = b.cmpc(Eq, &abs_x, 1.0);
    let inf = b.c(f64::INFINITY);
    let x_inf = b.mul(x, &inf);
    b.select(&is_one, &x_inf, &result)
}

// ---------------------------------------------------------------------------
// lgamma and digamma (Lanczos' approximation)

const LANCZOS_GAMMA: f64 = 7.0;

/// `z = -x` if `x < 1/2`, otherwise `x - 1`; returns `(x < 1/2, z)`.
fn lanczos_argument<B: Builder>(b: &mut B, x: &B::F) -> (B::B, B::F) {
    let reflect = b.cmpc(Lt, x, 0.5);
    let neg_x = b.neg(x);
    let x_sub_one = b.subc(x, 1.0);
    let z = b.select(&reflect, &neg_x, &x_sub_one);
    (reflect, z)
}

/// `log(t)` for `t = z + 7.5`, as `log(7.5) + log1p(z / 7.5)`; returns
/// `(t, log(t))`.
fn lanczos_log_t<B: Builder>(b: &mut B, z: &B::F) -> (B::F, B::F) {
    let lanczos_plus_half = b.c(LANCZOS_GAMMA + 0.5);
    let t = b.add(&lanczos_plus_half, z);
    let log_term = b.c((LANCZOS_GAMMA + 0.5).ln());
    let q = b.div(z, &lanczos_plus_half);
    let log1p_term = b.log1p(&q);
    let log_t = b.add(&log_term, &log1p_term);
    (t, log_t)
}

/// The logarithm of the absolute value of the gamma function.
pub fn lgamma<B: Builder>(b: &mut B, x: &B::F) -> B::F {
    let (reflect, z) = lanczos_argument(b, x);
    let mut a = b.c(BASE_LANCZOS_COEFF);
    for (i, &coeff) in LANCZOS_COEFFICIENTS.iter().enumerate() {
        let c = b.c(coeff);
        let zk = b.addc(&z, (i + 1) as f64);
        let quotient = b.div(&c, &zk);
        a = b.add(&a, &quotient);
    }
    let (t, log_t) = lanczos_log_t(b, &z);
    // r = (z + 1/2 - t / log(t)) * log(t), which does not overflow.
    let t_div_log_t = b.div(&t, &log_t);
    let z_half = b.addc(&z, 0.5);
    let sum = b.sub(&z_half, &t_div_log_t);
    let r = b.mul(&sum, &log_t);
    let log_a = b.log(&a);
    let base = b.c((2f64.ln() + std::f64::consts::PI.ln()) / 2.0);
    let lg = b.add(&base, &r);
    let lg = b.add(&lg, &log_a);

    // The reflection lgamma(x) = log(pi) - lgamma(1 - x) - log|sin(pi x)|,
    // with sin(pi x) computed on the fractional part of |x|.
    let abs = b.abs(x);
    let floor = b.floor(&abs);
    let abs_frac = b.sub(&abs, &floor);
    let half = b.c(0.5);
    let reduce = b.cmp(Lt, &half, &abs_frac);
    let one_sub = b.csub(1.0, &abs_frac);
    let abs_frac = b.select(&reduce, &one_sub, &abs_frac);
    let pi_frac = b.cmul(std::f64::consts::PI, &abs_frac);
    let sin = b.unary(UnaryOp::Sin, &pi_frac);
    let denom = b.log(&sin);
    let log_pi = b.c(std::f64::consts::PI.ln());
    let reflection = b.sub(&log_pi, &denom);
    let reflection = b.sub(&reflection, &lg);
    let finite = b.is_finite(&denom);
    let neg_denom = b.neg(&denom);
    let reflection = b.select(&finite, &reflection, &neg_denom);
    let lg = b.select(&reflect, &reflection, &lg);

    // lgamma(+-inf) = inf.
    let abs_x = b.abs(x);
    let is_inf = b.cmpc(Eq, &abs_x, f64::INFINITY);
    b.selc(&is_inf, f64::INFINITY, &lg)
}

/// The digamma function, the derivative of `lgamma`.
pub fn digamma<B: Builder>(b: &mut B, x: &B::F) -> B::F {
    let (reflect, z) = lanczos_argument(b, x);
    let zero = b.c(0.0);
    let mut a = b.c(BASE_LANCZOS_COEFF);
    let mut a_prime = zero.clone();
    for (i, &coeff) in LANCZOS_COEFFICIENTS.iter().enumerate() {
        let c = b.c(coeff);
        let zk = b.addc(&z, (i + 1) as f64);
        let zk_sq = b.mul(&zk, &zk);
        let q = b.div(&c, &zk_sq);
        a_prime = b.sub(&a_prime, &q);
        let q = b.div(&c, &zk);
        a = b.add(&a, &q);
    }
    let (t, log_t) = lanczos_log_t(b, &z);
    let a_prime_div_a = b.div(&a_prime, &a);
    let gamma = b.c(LANCZOS_GAMMA);
    let gamma_div_t = b.div(&gamma, &t);
    let dg = b.add(&log_t, &a_prime_div_a);
    let dg = b.sub(&dg, &gamma_div_t);

    // The reflection digamma(x) = digamma(1 - x) - pi cot(pi x), with x
    // shifted into [-0.5, 0.5].
    let x_half = b.addc(x, 0.5);
    let fl = b.floor(&x_half);
    let fl = b.abs(&fl);
    let reduced = b.add(x, &fl);
    let pi = b.c(std::f64::consts::PI);
    let pi_reduced = b.mul(&pi, &reduced);
    let cos = b.unary(UnaryOp::Cos, &pi_reduced);
    let sin = b.unary(UnaryOp::Sin, &pi_reduced);
    let pi_cos = b.mul(&pi, &cos);
    let cot = b.div(&pi_cos, &sin);
    let reflection = b.sub(&dg, &cot);
    let dg = b.select(&reflect, &reflection, &dg);

    // Poles: NaN at negative integers, -inf at zero.
    let is_zero = b.cmp(Eq, x, &zero);
    let is_negative = b.cmp(Lt, x, &zero);
    let floor_x = b.floor(x);
    let is_int = b.cmp(Eq, x, &floor_x);
    let negative_int = b.and(&is_negative, &is_int);
    let dg = b.selc(&negative_int, f64::NAN, &dg);
    b.selc(&is_zero, f64::NEG_INFINITY, &dg)
}

// ---------------------------------------------------------------------------
// zeta and polygamma

/// The Hurwitz zeta function `zeta(x, q)`.
pub fn zeta<B: Builder>(b: &mut B, x: &B::F, q: &B::F) -> B::F {
    const TERMS: usize = 12;
    const ITERS: usize = 9;
    const TWO_TERMS_MINUS_ONE: f64 = (2 * TERMS - 1) as f64;
    let zero = b.c(0.0);
    let one = b.c(1.0);
    let mut acc = q.clone();
    let neg_x = b.neg(x);
    let mut power_sum = b.binary(BinaryOp::Pow, q, &neg_x);
    for _ in 0..ITERS {
        acc = b.add(&acc, &one);
        let q_neg_power = b.binary(BinaryOp::Pow, &acc, &neg_x);
        power_sum = b.add(&power_sum, &q_neg_power);
    }
    acc = b.add(&acc, &one);
    let q_neg_power = b.binary(BinaryOp::Pow, &acc, &neg_x);
    let x_minus_one = b.sub(x, &one);
    let neg_x_minus_one = b.neg(&x_minus_one);
    let acc_pow = b.binary(BinaryOp::Pow, &acc, &neg_x_minus_one);
    let correction = b.div(&acc_pow, &x_minus_one);
    let acc_sq = b.mul(&acc, &acc);
    let rsqrt_acc = b.div(&one, &acc_sq);
    let mut horner_sum = zero.clone();
    for (i, &coeff) in ZETA_COEFFS.iter().enumerate().take(TERMS - 1) {
        let lhs = b.addc(x, TWO_TERMS_MINUS_ONE - 1.0 - 2.0 * i as f64);
        let rhs = b.addc(x, TWO_TERMS_MINUS_ONE - 2.0 - 2.0 * i as f64);
        let product = b.mul(&lhs, &rhs);
        let s = b.addc(&horner_sum, 1.0 / coeff);
        let s = b.mul(&rsqrt_acc, &s);
        horner_sum = b.mul(&product, &s);
    }
    let x_div_acc = b.div(x, &acc);
    let tail = b.addc(&horner_sum, 1.0 / ZETA_COEFFS[TERMS - 1]);
    let tail = b.mul(&x_div_acc, &tail);
    let half = b.c(0.5);
    let tail = b.add(&half, &tail);
    let tail = b.mul(&q_neg_power, &tail);
    let accurate = b.add(&power_sum, &correction);
    let accurate = b.add(&accurate, &tail);

    // The partial sum alone, if it is accurate enough.
    let abs_q_neg_power = b.abs(&q_neg_power);
    let abs_power_sum = b.abs(&power_sum);
    let smallest = b.smallest();
    let bound = b.mulc(&abs_power_sum, smallest);
    let small = b.cmp(Lt, &abs_q_neg_power, &bound);
    let mut out = b.select(&small, &power_sum, &accurate);

    // Not defined for x < 1.
    let x_lt_one = b.cmp(Lt, x, &one);
    out = b.selc(&x_lt_one, f64::NAN, &out);
    // For q <= 0, x must be an integer.
    let q_le_zero = b.cmp(Le, q, &zero);
    let floor_x = b.floor(x);
    let x_not_int = b.cmp(Ne, x, &floor_x);
    let domain_error = b.and(&q_le_zero, &x_not_int);
    out = b.selc(&domain_error, f64::NAN, &out);
    // Poles at integers q <= 0, +inf only for even integers x.
    let floor_q = b.floor(q);
    let q_is_int = b.cmp(Eq, q, &floor_q);
    let at_pole = b.and(&q_le_zero, &q_is_int);
    let x_is_int = b.cmp(Eq, x, &floor_x);
    let two = b.c(2.0);
    let x_rem = b.binary(BinaryOp::Rem, x, &two);
    let x_is_even = b.cmp(Eq, &x_rem, &zero);
    let x_is_even_int = b.and(&x_is_int, &x_is_even);
    let inf = b.c(f64::INFINITY);
    let nan = b.c(f64::NAN);
    let pole = b.select(&x_is_even_int, &inf, &nan);
    out = b.select(&at_pole, &pole, &out);
    // x = 1 is the harmonic series.
    let x_is_one = b.cmp(Eq, x, &one);
    b.select(&x_is_one, &inf, &out)
}

/// The polygamma function `psi^(n)(x)`.
pub fn polygamma<B: Builder>(b: &mut B, n: &B::F, x: &B::F) -> B::F {
    let one = b.c(1.0);
    let two = b.c(2.0);
    let n_rem = b.binary(BinaryOp::Rem, n, &two);
    let sign = b.mul(&two, &n_rem);
    let sign = b.sub(&sign, &one);
    let n_plus_one = b.add(n, &one);
    let lg = b.lgamma(&n_plus_one);
    let factorial = b.exp(&lg);
    let z = zeta(b, &n_plus_one, x);
    let result = b.mul(&sign, &factorial);
    let result = b.mul(&result, &z);
    let zero = b.c(0.0);
    let n_is_zero = b.cmp(Eq, n, &zero);
    let dg = b.digamma(x);
    let result = b.select(&n_is_zero, &dg, &result);
    let floor_n = b.floor(n);
    let non_int = b.cmp(Ne, n, &floor_n);
    let negative = b.cmp(Lt, n, &zero);
    let non_natural = b.or(&non_int, &negative);
    b.selc(&non_natural, f64::NAN, &result)
}

// ---------------------------------------------------------------------------
// Bessel functions

/// `exp(-|x|) I0(x)`, as `jax._src.lax.special.bessel_i0e_impl`.
pub fn bessel_i0e<B: Builder>(b: &mut B, x: &B::F) -> B::F {
    let (a, bc): (&[f64], &[f64]) = if b.is_f64() {
        (&I0E_A_F64, &I0E_B_F64)
    } else {
        (&I0E_A_F32, &I0E_B_F32)
    };
    let x = b.abs(x);
    let half = b.c(0.5);
    let hx = b.mul(&half, &x);
    let arg = b.subc(&hx, 2.0);
    let le8 = chebyshev(b, &arg, a);
    let thirty_two = b.c(32.0);
    let q = b.div(&thirty_two, &x);
    let arg = b.subc(&q, 2.0);
    let gt8 = chebyshev(b, &arg, bc);
    let sqrt = b.sqrt(&x);
    let gt8 = b.div(&gt8, &sqrt);
    let is_le8 = b.cmpc(Le, &x, 8.0);
    b.select(&is_le8, &le8, &gt8)
}

/// `exp(-|x|) I1(x)`, as StableHLO decomposes `chlo.bessel_i1e`.
pub fn bessel_i1e<B: Builder>(b: &mut B, x: &B::F) -> B::F {
    let (a, bc): (Vec<f64>, Vec<f64>) = if b.is_f64() {
        (I1E_A_F64.to_vec(), I1E_B_F64.to_vec())
    } else {
        (widen(I1E_A_F32).to_vec(), widen(I1E_B_F32).to_vec())
    };
    let z = b.abs(x);
    let half = b.c(0.5);
    let tmp = b.mul(&half, &z);
    let tmp = b.subc(&tmp, 2.0);
    let le8 = chebyshev(b, &tmp, &a);
    let le8 = b.mul(&z, &le8);
    let thirty_two = b.c(32.0);
    let tmp = b.div(&thirty_two, &z);
    let tmp = b.subc(&tmp, 2.0);
    let gt8 = chebyshev(b, &tmp, &bc);
    let sqrt = b.sqrt(&z);
    let gt8 = b.div(&gt8, &sqrt);
    let is_le8 = b.cmpc(Le, &z, 8.0);
    let sel = b.select(&is_le8, &le8, &gt8);
    let sign = b.unary(UnaryOp::Sign, x);
    b.mul(&sign, &sel)
}

// ---------------------------------------------------------------------------
// The incomplete gamma function

#[derive(Clone, Copy, PartialEq)]
enum IgammaMode {
    Value,
    Derivative,
    SampleDerivative,
}

/// The power series of `igamma`.
fn igamma_series<B: Builder>(
    b: &mut B,
    ax: &B::F,
    x: &B::F,
    a: &B::F,
    enabled: &B::B,
    mode: IgammaMode,
) -> B::F {
    let eps = b.eps();
    let one = b.c(1.0);
    let zero = b.c(0.0);
    // Floats: r, c, ans, dc_da, dans_da.
    let init = Carry {
        bools: vec![enabled.clone()],
        floats: vec![a.clone(), one.clone(), one, zero.clone(), zero],
    };
    let out = b.while_loop(init, &mut |b, s| b.any(&s.bools[0]), &mut |b, s| {
        let enabled = &s.bools[0];
        let [r0, c0, ans0, dc_da0, dans_da0] = &s.floats[..] else {
            unreachable!()
        };
        let r = b.addc(r0, 1.0);
        let x_r = b.div(x, &r);
        let t1 = b.mul(dc_da0, &x_r);
        let cx = b.mul(c0, x);
        let rr = b.mul(&r, &r);
        let t2 = b.div(&cx, &rr);
        let dc_da = b.sub(&t1, &t2);
        let dans_da = b.add(dans_da0, &dc_da);
        let c = b.mul(c0, &x_r);
        let ans = b.add(ans0, &c);
        let conditional = if mode == IgammaMode::Value {
            let ratio = b.div(&c, &ans);
            let gt = b.cmpc(Gt, &ratio, eps);
            b.and(enabled, &gt)
        } else {
            let ratio = b.div(&dc_da, &dans_da);
            let ratio = b.abs(&ratio);
            let gt = b.cmpc(Gt, &ratio, eps);
            b.and(enabled, &gt)
        };
        let floats = [r, c, ans, dc_da, dans_da]
            .iter()
            .zip(&s.floats)
            .map(|(new, old)| b.select(enabled, new, old))
            .collect();
        Carry {
            bools: vec![conditional],
            floats,
        }
    });
    let ans = &out.floats[2];
    let dans_da = &out.floats[4];
    if mode == IgammaMode::Value {
        let p = b.mul(ans, ax);
        return b.div(&p, a);
    }
    let log_x = b.log(x);
    let a1 = b.addc(a, 1.0);
    let dg = b.digamma(&a1);
    let dlogax_da = b.sub(&log_x, &dg);
    let t = b.mul(ans, &dlogax_da);
    if mode == IgammaMode::Derivative {
        let s = b.add(&t, dans_da);
        let p = b.mul(ax, &s);
        b.div(&p, a)
    } else {
        let s = b.add(dans_da, &t);
        let s = b.neg(&s);
        let p = b.mul(&s, x);
        b.div(&p, a)
    }
}

/// The continued fraction of `igammac`.
fn igammac_continued_fraction<B: Builder>(
    b: &mut B,
    ax: &B::F,
    x: &B::F,
    a: &B::F,
    enabled: &B::B,
    mode: IgammaMode,
) -> B::F {
    let eps = b.eps();
    let y = b.csub(1.0, a);
    let xy = b.add(x, &y);
    let z = b.addc(&xy, 1.0);
    let c = b.c(0.0);
    let pkm2 = b.c(1.0);
    let qkm2 = x.clone();
    let pkm1 = b.addc(x, 1.0);
    let qkm1 = b.mul(&z, x);
    let ans = b.div(&pkm1, &qkm1);
    let t = b.c(1.0);
    let dpkm2_da = b.c(0.0);
    let dqkm2_da = b.c(0.0);
    let dpkm1_da = b.c(0.0);
    let dqkm1_da = b.neg(x);
    let p = b.mul(&ans, &dqkm1_da);
    let p = b.sub(&dpkm1_da, &p);
    let dans_da = b.div(&p, &qkm1);
    // Floats: ans, t, y, z, c, pkm1, qkm1, pkm2, qkm2, dpkm2_da, dqkm2_da,
    // dpkm1_da, dqkm1_da, dans_da.
    let init = Carry {
        bools: vec![enabled.clone()],
        floats: vec![
            ans, t, y, z, c, pkm1, qkm1, pkm2, qkm2, dpkm2_da, dqkm2_da, dpkm1_da, dqkm1_da,
            dans_da,
        ],
    };
    let out = b.while_loop(
        init,
        &mut |b, s| {
            let c_lt = b.cmpc(Lt, &s.floats[4], 2000.0);
            let c_lt = b.any(&c_lt);
            let any = b.any(&s.bools[0]);
            b.and(&c_lt, &any)
        },
        &mut |b, s| {
            let enabled = &s.bools[0];
            let [
                ans0,
                _t0,
                y0,
                z0,
                c0,
                pkm1,
                qkm1,
                pkm2,
                qkm2,
                dpkm2_da,
                dqkm2_da,
                dpkm1_da,
                dqkm1_da,
                dans_da0,
            ] = &s.floats[..]
            else {
                unreachable!()
            };
            let c = b.addc(c0, 1.0);
            let y = b.addc(y0, 1.0);
            let z = b.addc(z0, 2.0);
            let yc = b.mul(&y, &c);
            let t1 = b.mul(pkm1, &z);
            let t2 = b.mul(pkm2, &yc);
            let pk = b.sub(&t1, &t2);
            let t1 = b.mul(qkm1, &z);
            let t2 = b.mul(qkm2, &yc);
            let qk = b.sub(&t1, &t2);
            let qk_nonzero = b.cmpc(Ne, &qk, 0.0);
            let r = b.div(&pk, &qk);
            let d = b.sub(ans0, &r);
            let d = b.div(&d, &r);
            let d = b.abs(&d);
            let t = b.selc_rev(&qk_nonzero, &d, 1.0);
            let ans = b.select(&qk_nonzero, &r, ans0);

            let t1 = b.mul(dpkm1_da, &z);
            let t1 = b.sub(&t1, pkm1);
            let t2 = b.mul(dpkm2_da, &yc);
            let t1 = b.sub(&t1, &t2);
            let t2 = b.mul(pkm2, &c);
            let dpk_da = b.add(&t1, &t2);
            let t1 = b.mul(dqkm1_da, &z);
            let t1 = b.sub(&t1, qkm1);
            let t2 = b.mul(dqkm2_da, &yc);
            let t1 = b.sub(&t1, &t2);
            let t2 = b.mul(qkm2, &c);
            let dqk_da = b.add(&t1, &t2);
            let p = b.mul(&ans, &dqk_da);
            let p = b.sub(&dpk_da, &p);
            let p = b.div(&p, &qk);
            let dans_da = b.select(&qk_nonzero, &p, dans_da0);
            let g = b.sub(&dans_da, dans_da0);
            let g = b.abs(&g);
            let grad_conditional = b.selc_rev(&qk_nonzero, &g, 1.0);

            let (mut pkm2n, mut pkm1n, mut qkm2n, mut qkm1n) =
                (pkm1.clone(), pk.clone(), qkm1.clone(), qk);
            let (mut dpkm2n, mut dqkm2n, mut dpkm1n, mut dqkm1n) =
                (dpkm1_da.clone(), dqkm1_da.clone(), dpk_da, dqk_da);
            let abs_pk = b.abs(&pk);
            let big = b.c(1.0 / eps);
            let rescale = b.cmp(Gt, &abs_pk, &big);
            for v in [
                &mut pkm2n,
                &mut pkm1n,
                &mut qkm2n,
                &mut qkm1n,
                &mut dpkm2n,
                &mut dqkm2n,
                &mut dpkm1n,
                &mut dqkm1n,
            ] {
                let scaled = b.mulc(v, eps);
                *v = b.select(&rescale, &scaled, v);
            }
            let conditional = if mode == IgammaMode::Value {
                let gt = b.cmpc(Gt, &t, eps);
                b.and(enabled, &gt)
            } else {
                let gt = b.cmpc(Gt, &grad_conditional, eps);
                b.and(enabled, &gt)
            };
            let new = [
                ans, t, y, z, c, pkm1n, qkm1n, pkm2n, qkm2n, dpkm2n, dqkm2n, dpkm1n, dqkm1n,
                dans_da,
            ];
            let floats = new
                .iter()
                .zip(&s.floats)
                .enumerate()
                .map(|(i, (new, old))| {
                    // The counter `c` advances for every element.
                    if i == 4 {
                        new.clone()
                    } else {
                        b.select(enabled, new, old)
                    }
                })
                .collect();
            Carry {
                bools: vec![conditional],
                floats,
            }
        },
    );
    let ans = &out.floats[0];
    if mode == IgammaMode::Value {
        return b.mul(ans, ax);
    }
    let dans_da = &out.floats[13];
    let log_x = b.log(x);
    let dg = b.digamma(a);
    let dlogax_da = b.sub(&log_x, &dg);
    let t = b.mul(ans, &dlogax_da);
    if mode == IgammaMode::Derivative {
        let s = b.add(&t, dans_da);
        b.mul(ax, &s)
    } else {
        let s = b.add(dans_da, &t);
        let s = b.neg(&s);
        b.mul(&s, x)
    }
}

/// `pred ? on_true : v`.
trait SelcRev: Builder {
    fn selc_rev(&mut self, pred: &Self::B, on_true: &Self::F, v: f64) -> Self::F {
        let c = self.c(v);
        self.select(pred, on_true, &c)
    }
}

impl<B: Builder> SelcRev for B {}

/// `a log(x) - x - lgamma(a)`, and whether it underflows `exp`.
fn log_ax<B: Builder>(b: &mut B, a: &B::F, x: &B::F) -> (B::F, B::B) {
    let log_x = b.log(x);
    let t = b.mul(a, &log_x);
    let t = b.sub(&t, x);
    let lg = b.lgamma(a);
    let ax = b.sub(&t, &lg);
    let max = b.max_value();
    let max = b.c(max);
    let log_max = b.log(&max);
    let neg_log_max = b.neg(&log_max);
    let underflow = b.cmp(Lt, &ax, &neg_log_max);
    (ax, underflow)
}

/// The regularized lower incomplete gamma function `P(a, x)`.
pub fn igamma<B: Builder>(b: &mut B, a: &B::F, x: &B::F) -> B::F {
    let a_nan = b.is_nan(a);
    let x_nan = b.is_nan(x);
    let is_nan = b.or(&a_nan, &x_nan);
    let x_is_infinity = b.cmpc(Eq, x, f64::INFINITY);
    let a_is_infinity = b.cmpc(Eq, a, f64::INFINITY);
    let a_is_zero = b.cmpc(Eq, a, 0.0);
    let x_is_zero = b.cmpc(Eq, x, 0.0);
    let x_neg = b.cmpc(Lt, x, 0.0);
    let a_neg = b.cmpc(Lt, a, 0.0);
    let both_zero = b.and(&a_is_zero, &x_is_zero);
    let both_inf = b.and(&a_is_infinity, &x_is_infinity);
    let domain_error = b.or_all(&[x_neg, a_neg, both_zero, both_inf, is_nan]);
    let x_ge1 = b.cmpc(Ge, x, 1.0);
    let x_gt_a = b.cmp(Gt, x, a);
    let use_igammac = b.and(&x_ge1, &x_gt_a);
    let (ax, underflow) = log_ax(b, a, x);
    let ax = b.exp(&ax);
    let disabled = b.or_all(&[
        x_is_zero.clone(),
        domain_error.clone(),
        underflow,
        x_is_infinity.clone(),
        a_is_infinity.clone(),
    ]);
    let enabled = b.not(&disabled);
    let cf_enabled = b.and(&enabled, &use_igammac);
    let cf = igammac_continued_fraction(b, &ax, x, a, &cf_enabled, IgammaMode::Value);
    let cf = b.csub(1.0, &cf);
    let not_igammac = b.not(&use_igammac);
    let series_enabled = b.and(&enabled, &not_igammac);
    let series = igamma_series(b, &ax, x, a, &series_enabled, IgammaMode::Value);
    let out = b.select(&use_igammac, &cf, &series);
    let out = b.selc(&a_is_infinity, 0.0, &out);
    let out = b.selc(&x_is_zero, 0.0, &out);
    let out = b.selc(&x_is_infinity, 1.0, &out);
    b.selc(&domain_error, f64::NAN, &out)
}

/// The regularized upper incomplete gamma function `Q(a, x)`.
pub fn igammac<B: Builder>(b: &mut B, a: &B::F, x: &B::F) -> B::F {
    let a_nan = b.is_nan(a);
    let x_nan = b.is_nan(x);
    let is_nan = b.or(&a_nan, &x_nan);
    let a_is_zero = b.cmpc(Eq, a, 0.0);
    let x_is_zero = b.cmpc(Eq, x, 0.0);
    let x_is_infinity = b.cmpc(Eq, x, f64::INFINITY);
    let a_is_infinity = b.cmpc(Eq, a, f64::INFINITY);
    let x_neg = b.cmpc(Lt, x, 0.0);
    let a_neg = b.cmpc(Lt, a, 0.0);
    let both_zero = b.and(&a_is_zero, &x_is_zero);
    let both_inf = b.and(&a_is_infinity, &x_is_infinity);
    let domain_error = b.or_all(&[x_neg, a_neg, both_zero, both_inf, is_nan]);
    let x_lt1 = b.cmpc(Lt, x, 1.0);
    let x_lt_a = b.cmp(Lt, x, a);
    let use_igamma = b.or(&x_lt1, &x_lt_a);
    let (ax, underflow) = log_ax(b, a, x);
    let disabled = b.or_all(&[
        domain_error.clone(),
        underflow,
        x_is_infinity.clone(),
        a_is_zero.clone(),
        a_is_infinity.clone(),
    ]);
    let enabled = b.not(&disabled);
    let ax = b.exp(&ax);
    let series_enabled = b.and(&enabled, &use_igamma);
    let series = igamma_series(b, &ax, x, a, &series_enabled, IgammaMode::Value);
    let not_igamma = b.not(&use_igamma);
    let cf_enabled = b.and(&enabled, &not_igamma);
    let cf = igammac_continued_fraction(b, &ax, x, a, &cf_enabled, IgammaMode::Value);
    let from_series = b.csub(1.0, &series);
    let out = b.select(&use_igamma, &from_series, &cf);
    let out = b.selc(&a_is_infinity, 1.0, &out);
    let zero_out = b.or(&x_is_infinity, &a_is_zero);
    let out = b.selc(&zero_out, 0.0, &out);
    b.selc(&domain_error, f64::NAN, &out)
}

/// The derivative of `igamma` with respect to `a`, or of a sample of
/// `Gamma(a, 1)` with respect to `a` (`random_gamma_grad`).
fn igamma_derivative<B: Builder>(b: &mut B, a: &B::F, x: &B::F, mode: IgammaMode) -> B::F {
    let a_nan = b.is_nan(a);
    let x_nan = b.is_nan(x);
    let is_nan = b.or(&a_nan, &x_nan);
    let x_is_zero = b.cmpc(Eq, x, 0.0);
    let x_neg = b.cmpc(Lt, x, 0.0);
    let a_nonpositive = b.cmpc(Le, a, 0.0);
    let domain_error = b.or(&x_neg, &a_nonpositive);
    let x_gt1 = b.cmpc(Gt, x, 1.0);
    let x_gt_a = b.cmp(Gt, x, a);
    let use_igammac = b.and(&x_gt1, &x_gt_a);
    let (ax, underflow) = log_ax(b, a, x);
    let ax = b.exp(&ax);
    let disabled = b.or_all(&[
        x_is_zero.clone(),
        domain_error.clone(),
        underflow,
        is_nan.clone(),
    ]);
    let enabled = b.not(&disabled);
    let cf_enabled = b.and(&enabled, &use_igammac);
    let cf = igammac_continued_fraction(b, &ax, x, a, &cf_enabled, mode);
    let cf = b.neg(&cf);
    let not_igammac = b.not(&use_igammac);
    let series_enabled = b.and(&enabled, &not_igammac);
    let series = igamma_series(b, &ax, x, a, &series_enabled, mode);
    let out = b.select(&use_igammac, &cf, &series);
    let out = b.selc(&x_is_zero, 0.0, &out);
    let invalid = b.or(&domain_error, &is_nan);
    b.selc(&invalid, f64::NAN, &out)
}

/// The derivative of `igamma(a, x)` with respect to `a`.
pub fn igamma_grad_a<B: Builder>(b: &mut B, a: &B::F, x: &B::F) -> B::F {
    igamma_derivative(b, a, x, IgammaMode::Derivative)
}

/// The derivative of a sample `x` of `Gamma(a, 1)` with respect to `a`.
pub fn random_gamma_grad<B: Builder>(b: &mut B, a: &B::F, x: &B::F) -> B::F {
    igamma_derivative(b, a, x, IgammaMode::SampleDerivative)
}

// ---------------------------------------------------------------------------
// The incomplete beta function

/// The regularized incomplete beta function `I_x(a, b)`, by the continued
/// fraction of DLMF 8.17.22 evaluated with the modified Lentz algorithm.
pub fn regularized_incomplete_beta<B: Builder>(bd: &mut B, a: &B::F, b: &B::F, x: &B::F) -> B::F {
    let eps = bd.eps();
    let a_eq0 = bd.cmpc(Eq, a, 0.0);
    let b_inf = bd.cmpc(Eq, b, f64::INFINITY);
    let a_is_zero = bd.or(&a_eq0, &b_inf);
    let b_eq0 = bd.cmpc(Eq, b, 0.0);
    let a_inf = bd.cmpc(Eq, a, f64::INFINITY);
    let b_is_zero = bd.or(&b_eq0, &a_inf);
    let x_is_zero = bd.cmpc(Eq, x, 0.0);
    let x_is_one = bd.cmpc(Eq, x, 1.0);
    let x_not_zero = bd.not(&x_is_zero);
    let x_not_one = bd.not(&x_is_one);
    let a_nan = bd.is_nan(a);
    let b_nan = bd.is_nan(b);
    let x_nan = bd.is_nan(x);
    let is_nan = bd.or(&a_nan, &b_nan);
    let is_nan = bd.or(&is_nan, &x_nan);
    let t1 = bd.and(&b_is_zero, &x_not_one);
    let t2 = bd.and(&a_is_zero, &x_is_zero);
    let result_is_zero = bd.or(&t1, &t2);
    let t1 = bd.and(&a_is_zero, &x_not_zero);
    let t2 = bd.and(&b_is_zero, &x_is_one);
    let result_is_one = bd.or(&t1, &t2);
    let a_neg = bd.cmpc(Lt, a, 0.0);
    let b_neg = bd.cmpc(Lt, b, 0.0);
    let x_neg = bd.cmpc(Lt, x, 0.0);
    let x_gt1 = bd.cmpc(Gt, x, 1.0);
    let nan1 = bd.or(&a_neg, &b_neg);
    let nan1 = bd.or(&nan1, &x_neg);
    let nan1 = bd.or(&nan1, &x_gt1);
    let both_zero = bd.and(&a_is_zero, &b_is_zero);
    let nan2 = bd.or(&both_zero, &is_nan);
    let result_is_nan = bd.or(&nan1, &nan2);

    // The continued fraction converges rapidly for x < (a + 1) / (a + b +
    // 2); otherwise I_x(a, b) = 1 - I_(1-x)(b, a).
    let a1 = bd.addc(a, 1.0);
    let ab = bd.add(a, b);
    let ab2 = bd.addc(&ab, 2.0);
    let bound = bd.div(&a1, &ab2);
    let converges = bd.cmp(Lt, x, &bound);
    let a_s = bd.select(&converges, a, b);
    let b_s = bd.select(&converges, b, a);
    let one_x = bd.csub(1.0, x);
    let x_s = bd.select(&converges, x, &one_x);
    let (a, b, x) = (a_s, b_s, x_s);

    let num_iterations = if bd.is_f64() { 600.0 } else { 200.0 };
    let small = eps / 2.0;
    let threshold = eps / 2.0;
    // The partial numerator of DLMF 8.17.23 (1 for the first iteration).
    let numerator = |bd: &mut B, iteration: &B::F| {
        let rem = bd.c(2.0);
        let rem = bd.binary(BinaryOp::Rem, iteration, &rem);
        let is_even = bd.cmpc(Eq, &rem, 0.0);
        let is_one = bd.cmpc(Eq, iteration, 1.0);
        let m = bd.subc(iteration, 1.0);
        let half = bd.c(2.0);
        let m = bd.div(&m, &half);
        let m = bd.floor(&m);
        let m_is_zero = bd.cmpc(Eq, &m, 0.0);
        let one = bd.c(1.0);
        let two = bd.c(2.0);
        let ab = bd.add(&a, &b);
        let neg_ab = bd.neg(&ab);
        let t = bd.mul(&neg_ab, &x);
        let a1 = bd.add(&a, &one);
        let zero_numerator = bd.div(&t, &a1);
        let am = bd.add(&a, &m);
        let neg_am = bd.neg(&am);
        let abm = bd.add(&ab, &m);
        let t = bd.mul(&neg_am, &abm);
        let t = bd.mul(&t, &x);
        let two_m = bd.mul(&two, &m);
        let a2m = bd.add(&a, &two_m);
        let a2m1 = bd.add(&a2m, &one);
        let d = bd.mul(&a2m, &a2m1);
        let even = bd.div(&t, &d);
        let even = bd.select(&m_is_zero, &zero_numerator, &even);
        let bm = bd.sub(&b, &m);
        let t = bd.mul(&m, &bm);
        let t = bd.mul(&t, &x);
        let a2m_1 = bd.sub(&a2m, &one);
        let d = bd.mul(&a2m_1, &a2m);
        let odd = bd.div(&t, &d);
        let n = bd.select(&is_even, &even, &odd);
        bd.selc(&is_one, 1.0, &n)
    };
    let denominator = |bd: &mut B, iteration: &B::F| {
        let is_zero = bd.cmpc(Eq, iteration, 0.0);
        let one = bd.c(1.0);
        bd.selc(&is_zero, 0.0, &one)
    };

    // The modified Lentz algorithm.
    let zero_iteration = bd.c(0.0);
    let pd = denominator(bd, &zero_iteration);
    let abs_pd = bd.abs(&pd);
    let is_small = bd.cmpc(Lt, &abs_pd, small);
    let h = bd.selc(&is_small, small, &pd);
    let iteration = bd.c(1.0);
    let unconverged = bd.mask(true);
    let d = bd.c(0.0);
    let init = Carry {
        bools: vec![unconverged],
        floats: vec![iteration, h.clone(), d, h],
    };
    let out = bd.while_loop(
        init,
        &mut |bd, s| {
            let lt = bd.cmpc(Lt, &s.floats[0], num_iterations);
            let lt = bd.any(&lt);
            let any = bd.any(&s.bools[0]);
            bd.and(&lt, &any)
        },
        &mut |bd, s| {
            let unconverged = &s.bools[0];
            let [iteration, c0, d0, h0] = &s.floats[..] else {
                unreachable!()
            };
            let pn = numerator(bd, iteration);
            let pd = denominator(bd, iteration);
            let q = bd.div(&pn, c0);
            let c = bd.add(&pd, &q);
            let small_c = bd.c(small);
            let abs_c = bd.abs(&c);
            let c_small = bd.cmp(Lt, &abs_c, &small_c);
            let c = bd.select(&c_small, &small_c, &c);
            let p = bd.mul(&pn, d0);
            let d = bd.add(&pd, &p);
            let abs_d = bd.abs(&d);
            let d_small = bd.cmp(Lt, &abs_d, &small_c);
            let d = bd.select(&d_small, &small_c, &d);
            let one = bd.c(1.0);
            let d = bd.div(&one, &d);
            let delta = bd.mul(&c, &d);
            let h = bd.mul(h0, &delta);
            let dm1 = bd.subc(&delta, 1.0);
            let dm1 = bd.abs(&dm1);
            let tol = bd.cmpc(Ge, &dm1, threshold);
            let next = bd.addc(iteration, 1.0);
            let unconverged_next = bd.and(unconverged, &tol);
            let c = bd.select(unconverged, &c, c0);
            let d = bd.select(unconverged, &d, d0);
            let h = bd.select(unconverged, &h, h0);
            Carry {
                bools: vec![unconverged_next],
                floats: vec![next, c, d, h],
            }
        },
    );
    let continued_fraction = &out.floats[3];

    // For very small a, a gamma(a) = gamma(a + 1) -> 1 avoids a division by
    // zero.
    let very_small = bd.tiny() * 2.0;
    let lg_b = bd.lgamma(&b);
    let ab = bd.add(&a, &b);
    let lg_ab = bd.lgamma(&ab);
    let lbeta_small_a = bd.sub(&lg_b, &lg_ab);
    let lg_a = bd.lgamma(&a);
    let lbeta = bd.add(&lg_a, &lbeta_small_a);
    let neg_x = bd.neg(&x);
    let log1p_neg_x = bd.log1p(&neg_x);
    let t = bd.mul(&log1p_neg_x, &b);
    let t = bd.sub(&t, &lbeta_small_a);
    let small_factor = bd.exp(&t);
    let log_x = bd.log(&x);
    let t1 = bd.mul(&log_x, &a);
    let t2 = bd.mul(&log1p_neg_x, &b);
    let t = bd.add(&t1, &t2);
    let t = bd.sub(&t, &lbeta);
    let t = bd.exp(&t);
    let factor = bd.div(&t, &a);
    let a_small = bd.cmpc(Lt, &a, very_small);
    let factor = bd.select(&a_small, &small_factor, &factor);
    let result = bd.mul(continued_fraction, &factor);
    let one_minus = bd.csub(1.0, &result);
    let result = bd.select(&converges, &result, &one_minus);
    let result = bd.selc(&result_is_zero, 0.0, &result);
    let result = bd.selc(&result_is_one, 1.0, &result);
    bd.selc(&result_is_nan, f64::NAN, &result)
}

// ---------------------------------------------------------------------------
// Dispatch

/// Evaluates a special unary operation with a builder.
///
/// # Panics
///
/// Panics if `op` is not a special function.
pub fn eval_unary<B: Builder>(b: &mut B, op: UnaryOp, x: &B::F) -> B::F {
    match op {
        UnaryOp::ErfInv => erf_inv(b, x),
        UnaryOp::Lgamma => b.lgamma(x),
        UnaryOp::Digamma => b.digamma(x),
        UnaryOp::Erf => erf(b, x),
        UnaryOp::Erfc => erfc(b, x),
        UnaryOp::BesselI0e => bessel_i0e(b, x),
        UnaryOp::BesselI1e => bessel_i1e(b, x),
        _ => panic!("{} is not a special function", op.name()),
    }
}

/// Evaluates a special binary operation with a builder.
///
/// # Panics
///
/// Panics if `op` is not a special function.
pub fn eval_binary<B: Builder>(b: &mut B, op: BinaryOp, x: &B::F, y: &B::F) -> B::F {
    match op {
        BinaryOp::Igamma => igamma(b, x, y),
        BinaryOp::Igammac => igammac(b, x, y),
        BinaryOp::IgammaGradA => igamma_grad_a(b, x, y),
        BinaryOp::RandomGammaGrad => random_gamma_grad(b, x, y),
        BinaryOp::Polygamma => polygamma(b, x, y),
        BinaryOp::Zeta => zeta(b, x, y),
        _ => panic!("{} is not a special function", op.name()),
    }
}

/// Evaluates on scalars of type `T` (`f32` or `f64`).
struct Scalar<T>(std::marker::PhantomData<T>);

impl<T: Element> Builder for Scalar<T> {
    type F = T;
    type B = bool;

    fn is_f64(&self) -> bool {
        T::DTYPE == crate::DType::F64
    }
    fn constant(&mut self, v: f64) -> T {
        cast::<f64, T>(v)
    }
    fn unary(&mut self, op: UnaryOp, x: &T) -> T {
        T::unary(op, *x)
    }
    fn binary(&mut self, op: BinaryOp, x: &T, y: &T) -> T {
        T::binary(op, *x, *y)
    }
    fn compare(&mut self, op: CompareOp, x: &T, y: &T) -> bool {
        crate::ops::compare(op, *x, *y)
    }
    fn logical(&mut self, op: BinaryOp, x: &bool, y: &bool) -> bool {
        bool::binary(op, *x, *y)
    }
    fn not(&mut self, x: &bool) -> bool {
        !*x
    }
    fn select(&mut self, pred: &bool, on_true: &T, on_false: &T) -> T {
        if *pred { *on_true } else { *on_false }
    }
    fn mask(&mut self, v: bool) -> bool {
        v
    }
    fn is_finite(&mut self, x: &T) -> bool {
        T::is_finite(*x)
    }
    fn any(&mut self, x: &bool) -> bool {
        *x
    }
    fn while_loop(
        &mut self,
        init: Carry<Self>,
        cond: &mut dyn FnMut(&mut Self, &Carry<Self>) -> bool,
        body: &mut dyn FnMut(&mut Self, &Carry<Self>) -> Carry<Self>,
    ) -> Carry<Self> {
        let mut carry = init;
        while cond(self, &carry) {
            carry = body(self, &carry);
        }
        carry
    }
}

/// A special unary function on one `f32` or `f64` value.
pub(crate) fn unary<T: Element>(op: UnaryOp, x: T) -> T {
    eval_unary(&mut Scalar::<T>(std::marker::PhantomData), op, &x)
}

/// A special binary function on `f32` or `f64` values.
pub(crate) fn binary<T: Element>(op: BinaryOp, x: T, y: T) -> T {
    eval_binary(&mut Scalar::<T>(std::marker::PhantomData), op, &x, &y)
}

/// The regularized incomplete beta function on `f32` or `f64` values.
pub(crate) fn betainc<T: Element>(a: T, b: T, x: T) -> T {
    regularized_incomplete_beta(&mut Scalar::<T>(std::marker::PhantomData), &a, &b, &x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, e: f64, tol: f64) -> bool {
        (a - e).abs() <= tol * e.abs().max(1.0)
    }

    #[test]
    fn values_match_references() {
        // References from scipy.special.
        let cases: [(UnaryOp, f64, f64); 10] = [
            (UnaryOp::Lgamma, 0.5, 0.572_364_942_924_700_1),
            (UnaryOp::Lgamma, -2.5, -0.056_243_716_497_674_05),
            (UnaryOp::Lgamma, 10.0, 12.801_827_480_081_469),
            (UnaryOp::Digamma, 1.0, -std::f64::consts::EULER_GAMMA),
            (UnaryOp::Digamma, -0.5, 0.036_489_973_978_576_52),
            (UnaryOp::Erf, 0.5, 0.520_499_877_813_046_5),
            (UnaryOp::Erf, -2.0, -0.995_322_265_018_952_7),
            (UnaryOp::Erfc, 3.0, 2.209_049_699_858_544e-5),
            (UnaryOp::BesselI0e, 1.0, 0.465_759_607_593_640_3),
            (UnaryOp::BesselI1e, -9.0, -0.127_224_983_935_891_2),
        ];
        for (op, x, e) in cases {
            let a = unary(op, x);
            assert!(close(a, e, 1e-13), "{op:?}({x}) = {a}, expected {e}");
            let a = f64::from(unary(op, x as f32));
            assert!(close(a, e, 2e-6), "{op:?}({x} f32) = {a}, expected {e}");
        }
        let cases: [(BinaryOp, f64, f64, f64); 6] = [
            (BinaryOp::Igamma, 2.0, 1.5, 0.442_174_599_628_925_8),
            (BinaryOp::Igamma, 0.5, 3.0, 0.985_694_121_564_570_4),
            (BinaryOp::Igammac, 3.0, 2.0, 0.676_676_416_183_063_8),
            (BinaryOp::Polygamma, 1.0, 2.0, 0.644_934_066_848_226_4),
            (BinaryOp::Zeta, 2.0, 1.0, 1.644_934_066_848_226_4),
            (BinaryOp::Zeta, 3.0, 2.5, 0.118_102_025_820_863_68),
        ];
        for (op, x, y, e) in cases {
            let a = binary(op, x, y);
            assert!(close(a, e, 1e-12), "{op:?}({x}, {y}) = {a}, expected {e}");
        }
        let a = betainc(2.0, 3.0, 0.4);
        assert!(close(a, 0.524_8, 1e-13), "{a}");
    }

    #[test]
    fn derivatives_match_finite_differences() {
        for (a, x) in [(2.0, 1.5), (0.7, 3.0), (5.0, 2.0)] {
            let h = 1e-6;
            let fd = (binary(BinaryOp::Igamma, a + h, x) - binary(BinaryOp::Igamma, a - h, x))
                / (2.0 * h);
            let g = binary(BinaryOp::IgammaGradA, a, x);
            assert!(close(g, fd, 1e-6), "igamma_grad_a({a}, {x}) = {g}, fd {fd}");
            // dx/da at fixed quantile: -(dP/da) / (dP/dx).
            let dpdx = (-x + (a - 1.0) * f64::ln(x) - unary(UnaryOp::Lgamma, a)).exp();
            let r = binary(BinaryOp::RandomGammaGrad, a, x);
            assert!(
                close(r, -g / dpdx, 1e-6),
                "random_gamma_grad({a}, {x}) = {r}"
            );
        }
    }

    #[test]
    fn edge_cases() {
        assert_eq!(unary(UnaryOp::Lgamma, f64::INFINITY), f64::INFINITY);
        assert_eq!(unary(UnaryOp::Lgamma, -3.0), f64::INFINITY);
        assert_eq!(unary(UnaryOp::Digamma, 0.0), f64::NEG_INFINITY);
        assert!(unary(UnaryOp::Digamma, -2.0f64).is_nan());
        assert_eq!(binary(BinaryOp::Igamma, 1.0, 0.0), 0.0);
        assert_eq!(binary(BinaryOp::Igamma, 1.0, f64::INFINITY), 1.0);
        assert!(binary(BinaryOp::Igamma, -1.0f64, 1.0).is_nan());
        assert_eq!(binary(BinaryOp::Zeta, 1.0, 2.0), f64::INFINITY);
        assert!(binary(BinaryOp::Polygamma, 0.5f64, 2.0).is_nan());
    }
}
