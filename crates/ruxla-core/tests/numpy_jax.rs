//! `jnp` matches JAX, natively and as IR run by the interpreter (or by XLA, with `--ignored`),
//! including
//! NaN, infinities, signed zeros, and rounding of halfway cases.
//!
//! The reference data was generated with JAX by
//! `python/tools/gen_numpy_testvectors.py` and is stored in `tests/data/`.

mod common;

use ruxla_core::{ALL, Array, Backend, Element, F32, Native, Trace, f16, jnp, lax};
use serde_json::Value;

fn data() -> Value {
    serde_json::from_str(include_str!("data/jax_numpy.json")).unwrap()
}

fn entry(d: &Value, name: &str) -> (Vec<usize>, Vec<u64>) {
    let e = &d[name];
    let shape = e["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let bits = e["bits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().map_or_else(|| v.as_u64().unwrap(), |i| i as u64))
        .collect();
    (shape, bits)
}

fn f32s(d: &Value, name: &str) -> Array<Native, f32> {
    let (shape, bits) = entry(d, name);
    Array::from_vec(
        bits.iter().map(|&b| f32::from_bits(b as u32)).collect(),
        shape,
    )
}

trait Bits: Element {
    fn bits(self) -> u64;
    fn close(self, other: u64) -> bool {
        self.bits() == other
    }
}
impl Bits for f32 {
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
    fn close(self, other: u64) -> bool {
        let e = f32::from_bits(other as u32);
        (self.is_nan() && e.is_nan()) || self.to_bits() == e.to_bits()
    }
}
impl Bits for f16 {
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}
impl Bits for i32 {
    fn bits(self) -> u64 {
        self as i64 as u64
    }
}
impl Bits for bool {
    fn bits(self) -> u64 {
        u64::from(self)
    }
}

/// A function of the two operands on backend `B`.
type Case<B, T> = fn(Array<B, f32>, Array<B, f32>) -> Array<B, T>;

/// Checks a function of the two operands `x` and `y`, natively and as IR.
#[track_caller]
fn check<T: Bits>(d: &Value, name: &str, f: Case<Native, T>, g: Case<Trace, T>) {
    let (shape, bits) = entry(d, name);
    let (x, y) = (f32s(d, "x"), f32s(d, "y"));
    let native = f(x.clone(), y.clone());
    let ir = common::run_ir(|(x, y)| g(x, y), &(x, y));
    for (how, out) in [("natively", native), ("as IR", ir)] {
        assert_eq!(out.shape().dims(), shape, "{name} {how}");
        let got = out.to_vec();
        // XLA divides by a constant count with a multiplication by its
        // reciprocal, which may change the last bit of a mean.
        let ulps = if name.starts_with("mean") { 1 } else { 0 };
        let ok = got
            .iter()
            .zip(&bits)
            .all(|(&a, &b)| a.close(b) || a.bits().abs_diff(b) <= ulps);
        assert!(ok, "{name} {how}: {got:?} vs {bits:?}");
    }
}

macro_rules! cases {
    ($d:expr, $( $name:literal: |$x:ident, $y:ident| -> $t:ty $body:block )*) => {$({
        fn f<B: Backend>($x: Array<B, f32>, $y: Array<B, f32>) -> Array<B, $t> {
            let _ = (&$x, &$y);
            $body
        }
        check::<$t>(&$d, $name, f::<Native>, f::<Trace>);
    })*};
}

#[test]
fn reductions_match_jax() {
    let d = data();
    cases! { d,
        "sum_y_0": |x, y| -> f32 { jnp::sum(&y, 0) }
        "sum_y_1": |x, y| -> f32 { jnp::sum(&y, 1) }
        "sum_y_all": |x, y| -> f32 { jnp::sum(&y, ALL) }
        "mean_y_all": |x, y| -> f32 { jnp::mean(&y, ALL) }
        "mean_y_neg1": |x, y| -> f32 { jnp::mean(&y, -1) }
        "max_x_1": |x, y| -> f32 { jnp::max(&x, 1) }
        "min_x_0": |x, y| -> f32 { jnp::min(&x, 0) }
        "argmax_x_neg1": |x, y| -> i32 { jnp::argmax(&x, -1) }
        "argmin_y_0": |x, y| -> i32 { jnp::argmin(&y, 0) }
        "mean_f16_ones": |x, y| -> f16 { jnp::mean(jnp::ones::<_, f16>([70000]), ALL) }
    }
}

#[test]
fn elementwise_matches_jax() {
    let d = data();
    cases! { d,
        "clip_x": |x, y| -> f32 { jnp::clip(&x, -1.0f32, 1.0f32) }
        "where_x": |x, y| -> f32 { jnp::where_(x.gt(0.0f32), &x, 0.0f32) }
        "sign_x": |x, y| -> f32 { jnp::sign(&x) }
        "abs_x": |x, y| -> f32 { jnp::abs(&x) }
        "isfinite_x": |x, y| -> bool { jnp::isfinite(&x) }
        "maximum_bcast": |x, y| -> f32 {
            jnp::maximum(Array::from_vec(vec![1.0f32, 5.0, f32::NAN], [3]), Array::from_vec(vec![2.0f32, 4.0], [2, 1]))
        }
    }
    fn halves<B: Backend>() -> Array<B, f32> {
        Array::from_vec(vec![-2.5, -0.5, 0.5, 1.5, 2.5, -0.0], [6])
    }
    cases! { d,
        "round_halves": |x, y| -> f32 { jnp::round(halves::<B>()) }
        "floor_halves": |x, y| -> f32 { jnp::floor(halves::<B>()) }
        "ceil_halves": |x, y| -> f32 { jnp::ceil(halves::<B>()) }
    }
    fn ab<B: Backend>() -> (Array<B, i32>, Array<B, i32>) {
        (
            Array::from_vec(vec![-7, 7, -7, 7, 0, 5], [6]),
            Array::from_vec(vec![2, 2, -2, -2, 3, -5], [6]),
        )
    }
    cases! { d,
        "floor_divide_ab": |x, y| -> i32 { let (a, b) = ab::<B>(); jnp::floor_divide(a, b) }
        "fmod_ab": |x, y| -> i32 { let (a, b) = ab::<B>(); jnp::fmod(a, b) }
    }
}

#[test]
fn shapes_and_products_match_jax() {
    let d = data();
    fn m<B: Backend>() -> Array<B, f32> {
        Array::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
    }
    cases! { d,
        "stack_scalars": |x, y| -> f32 { jnp::stack(&[F32::<B>::new(1.0), F32::new(2.0), F32::new(3.0)], 0) }
        "stack_axis1": |x, y| -> f32 { jnp::stack(&[m::<B>(), m::<B>() * 2.0], 1) }
        "matmul_m_mT": |x, y| -> f32 { m::<B>().dot(&m::<B>().transpose(&[1, 0])) }
        "matmul_v_m": |x, y| -> f32 { Array::<B, f32>::from_vec(vec![1.0, -1.0], [2]).dot(&m::<B>()) }
        "expand_dims_m_1": |x, y| -> f32 { jnp::expand_dims(m::<B>(), 1) }
        "concatenate_m_0": |x, y| -> f32 { jnp::concatenate(&[m::<B>(), m::<B>()], 0) }
    }
}

/// A vector longer than the blocks (16) into which XLA rewrites long scans
/// on CPU, whose sums depend on the order of additions.
fn long<B: Backend>() -> Array<B, f32> {
    Array::from_vec(
        (0..40).map(|i| ((i * 7 % 11) - 5) as f32 / 3.0).collect(),
        [40],
    )
}

#[test]
fn cumulative_reductions_and_top_k_match_jax() {
    let d = data();
    cases! { d,
        "cumsum_y_0": |x, y| -> f32 { jnp::cumsum(&y, Some(0)) }
        "cumsum_y_none": |x, y| -> f32 { jnp::cumsum(&y, None) }
        "cumsum_x_neg1": |x, y| -> f32 { jnp::cumsum(&x, Some(-1)) }
        "cumprod_y_1": |x, y| -> f32 { jnp::cumprod(&y, Some(1)) }
        "cumsum_c": |x, y| -> f32 { lax::cumsum(&long::<B>(), 0, false) }
        "cumsum_c_reverse": |x, y| -> f32 { lax::cumsum(&long::<B>(), 0, true) }
        "cumprod_c_reverse": |x, y| -> f32 { lax::cumprod(&long::<B>(), 0, true) }
        "cummax_x_1": |x, y| -> f32 { lax::cummax(&x, 1, false) }
        "cummin_x_0_reverse": |x, y| -> f32 { lax::cummin(&x, 0, true) }
        "top_k_x_values": |x, y| -> f32 { lax::top_k(&x, 2).0 }
        "top_k_x_indices": |x, y| -> i32 { lax::top_k(&x, 2).1 }
        "top_k_ties_indices": |x, y| -> i32 {
            lax::top_k(&Array::<B, i32>::from_vec(vec![1, 3, 3, 1, 2], [5]), 3).1
        }
    }
}

/// Transcendental functions differ from XLA's in the last bits.
#[test]
fn transcendental_functions_match_jax_closely() {
    let d = data();
    let y = f32s(&d, "y");
    for (name, out) in [
        ("exp_y", jnp::exp(&y)),
        ("tanh_y", jnp::tanh(&y)),
        ("log_abs_y", jnp::log(jnp::abs(&y))),
        (
            "cumlogsumexp_c",
            lax::cumlogsumexp(&long::<Native>(), 0, false),
        ),
    ] {
        let (_, bits) = entry(&d, name);
        for (a, b) in out.to_vec().iter().zip(&bits) {
            let e = f32::from_bits(*b as u32);
            assert!(
                (a - e).abs() <= 2e-7 * e.abs().max(1.0),
                "{name}: {a} != {e}"
            );
        }
    }
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn traced_programs_match_jax_with_xla() {
    common::with_xla(|| {
        reductions_match_jax();
        elementwise_matches_jax();
        shapes_and_products_match_jax();
        cumulative_reductions_and_top_k_match_jax();
    });
}
