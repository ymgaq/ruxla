//! The random number generators match JAX bit for bit, both natively and as
//! IR run by the interpreter (or by XLA, with `--ignored`).
//!
//! The reference data was generated with JAX by
//! `python/tools/gen_random_testvectors.py` and is stored in `tests/data/`.

mod common;

use ruxla_core::random::{self, Key};
use ruxla_core::{Array, Backend, Element, Native, Trace, bf16, f16, jnp};
use serde_json::Value;

fn data() -> Value {
    serde_json::from_str(include_str!("data/jax_random.json")).unwrap()
}

/// The raw bits of the elements, widened to `u64` (floats as bit patterns).
trait Bits: Element {
    fn bits(self) -> u64;
}
macro_rules! bits_int {
    ($($t:ty)*) => {$(impl Bits for $t { fn bits(self) -> u64 { self as u64 } })*};
}
bits_int!(u8 u16 u32 u64 i32 i64);
impl Bits for bool {
    fn bits(self) -> u64 {
        u64::from(self)
    }
}
impl Bits for f32 {
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}
impl Bits for f64 {
    fn bits(self) -> u64 {
        self.to_bits()
    }
}
impl Bits for f16 {
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}
impl Bits for bf16 {
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}

fn expected(d: &Value, name: &str) -> (Vec<usize>, Vec<u64>) {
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

/// Checks `f` natively and through the interpreter against JAX's bits.
#[track_caller]
fn check<T: Bits>(
    d: &Value,
    name: &str,
    seed: i64,
    f: fn(Key<Native>) -> Array<Native, T>,
    g: fn(Key<Trace>) -> Array<Trace, T>,
) {
    let (shape, bits) = expected(d, name);
    let key = random::key::<Native>(seed);
    for (how, out) in [
        ("native", f(key.clone())),
        (common::ir_backend(), common::run_ir(g, &key)),
    ] {
        assert_eq!(out.shape().dims(), shape, "{name} ({how})");
        let got: Vec<u64> = out
            .to_vec()
            .into_iter()
            .map(|v| match T::DTYPE {
                // JAX stores signed integers as signed values.
                ruxla_core::DType::I32 => (v.bits() as u32 as i32) as i64 as u64,
                _ => v.bits(),
            })
            .collect();
        assert_eq!(got, bits, "{name} ({how})");
    }
}

#[test]
fn keys_match_jax() {
    let d = data();
    fn key_data<B: Backend>(k: Key<B>) -> Array<B, u32> {
        k.data().clone()
    }
    check(&d, "key_0", 0, key_data, key_data);
    check(&d, "key_42", 42, key_data, key_data);
    check(&d, "key_neg7", -7, key_data, key_data);
    check(&d, "key_2pow31_plus_5", (1 << 31) + 5, key_data, key_data);
    check(&d, "key_2pow40_plus_3", (1 << 40) + 3, key_data, key_data);
    fn split3<B: Backend>(k: Key<B>) -> Array<B, u32> {
        random::split(&k, 3).data().clone()
    }
    check(&d, "split_42_3", 42, split3, split3);
    fn fold7<B: Backend>(k: Key<B>) -> Array<B, u32> {
        random::fold_in(&k, 7u32).data().clone()
    }
    check(&d, "fold_in_42_7", 42, fold7, fold7);
}

#[test]
fn bits_match_jax() {
    let d = data();
    fn b5<B: Backend>(k: Key<B>) -> Array<B, u32> {
        random::bits(&k, [5])
    }
    fn b23<B: Backend>(k: Key<B>) -> Array<B, u32> {
        random::bits(&k, [2, 3])
    }
    fn b0<B: Backend>(k: Key<B>) -> Array<B, u32> {
        random::bits(&k, [])
    }
    check(&d, "bits_1_5", 1, b5, b5);
    check(&d, "bits_1_2x3", 1, b23, b23);
    check(&d, "bits_1_scalar", 1, b0, b0);
}

#[test]
fn uniform_matches_jax() {
    let d = data();
    fn f32_5<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::uniform(&k, [5], 0.0, 1.0)
    }
    fn bf16_6<B: Backend>(k: Key<B>) -> Array<B, bf16> {
        random::uniform(&k, [6], bf16::ZERO, bf16::ONE)
    }
    fn f16_6<B: Backend>(k: Key<B>) -> Array<B, f16> {
        random::uniform(&k, [6], f16::ZERO, f16::ONE)
    }
    fn f64_5<B: Backend>(k: Key<B>) -> Array<B, f64> {
        random::uniform(&k, [5], 0.0, 1.0)
    }
    check(&d, "uniform_1_5_f32", 1, f32_5, f32_5);
    check(&d, "uniform_1_6_bf16", 1, bf16_6, bf16_6);
    check(&d, "uniform_1_6_f16", 1, f16_6, f16_6);
    check(&d, "uniform_1_5_f64", 1, f64_5, f64_5);
}

#[test]
fn integers_and_booleans_match_jax() {
    let d = data();
    fn r6<B: Backend>(k: Key<B>) -> Array<B, i32> {
        random::randint(&k, [6], 0, 10)
    }
    fn r6neg<B: Backend>(k: Key<B>) -> Array<B, i32> {
        random::randint(&k, [6], -5, 5)
    }
    fn r_u32<B: Backend>(k: Key<B>) -> Array<B, u32> {
        random::randint(&k, [8], 0, 3_000_000_000)
    }
    fn r_arrays<B: Backend>(k: Key<B>) -> Array<B, i32> {
        random::randint(
            &k,
            [3],
            Array::from_vec(vec![0, 10, -100], [3]),
            Array::from_vec(vec![5, 20, 1000], [3]),
        )
    }
    fn r_i64<B: Backend>(k: Key<B>) -> Array<B, i64> {
        random::randint(&k, [4], 5_000_000_000, 5_000_000_010)
    }
    fn r_u64<B: Backend>(k: Key<B>) -> Array<B, u64> {
        random::randint(&k, [4], 0, 10_000_000_000_000_000_000)
    }
    fn bern<B: Backend>(k: Key<B>) -> Array<B, bool> {
        random::bernoulli(&k, 0.3f32, [8])
    }
    check(&d, "randint_3_6", 3, r6, r6);
    check(&d, "randint_3_6_neg", 3, r6neg, r6neg);
    check(&d, "randint_3_8_u32_big", 3, r_u32, r_u32);
    check(&d, "randint_3_3_arrays", 3, r_arrays, r_arrays);
    check(&d, "randint_3_4_i64_big", 3, r_i64, r_i64);
    check(&d, "randint_3_4_u64", 3, r_u64, r_u64);
    check(&d, "bernoulli_4_8", 4, bern, bern);
}

#[test]
fn categorical_matches_jax() {
    let d = data();
    fn cat<B: Backend>(k: Key<B>) -> Array<B, i32> {
        let logits = Array::from_vec(vec![0.0f32, 1.0, 2.0, 3.0, 3.0, 2.0, 1.0, 0.0], [2, 4]);
        random::categorical(&k, &logits, -1)
    }
    check(&d, "categorical_5", 5, cat, cat);
}

#[test]
fn permutations_match_jax() {
    let d = data();
    fn p1<B: Backend>(k: Key<B>) -> Array<B, i32> {
        random::permutation(&k, 1)
    }
    fn p2<B: Backend>(k: Key<B>) -> Array<B, i32> {
        random::permutation(&k, 2)
    }
    fn p5<B: Backend>(k: Key<B>) -> Array<B, i32> {
        random::permutation(&k, 5)
    }
    fn p512<B: Backend>(k: Key<B>) -> Array<B, i32> {
        random::permutation(&k, 512)
    }
    fn p2000<B: Backend>(k: Key<B>) -> Array<B, i32> {
        random::permutation(&k, 2000)
    }
    fn rows<B: Backend>(k: Key<B>) -> Array<B, f32> {
        let x = Array::from_vec((0..18).map(|i| i as f32).collect(), [6, 3]);
        random::shuffle(&k, &x)
    }
    fn vector<B: Backend>(k: Key<B>) -> Array<B, i32> {
        random::shuffle(&k, &Array::from_vec((10..20).collect(), [10]))
    }
    check(&d, "permutation_7_1", 7, p1, p1);
    check(&d, "permutation_7_2", 7, p2, p2);
    check(&d, "permutation_7_5", 7, p5, p5);
    check(&d, "permutation_7_512", 7, p512, p512);
    check(&d, "permutation_7_2000", 7, p2000, p2000);
    check(&d, "permutation_8_rows", 8, rows, rows);
    check(&d, "permutation_8_vector", 8, vector, vector);
}

/// `normal` and `gumbel` go through transcendental functions, whose last
/// bits depend on the implementation.
#[test]
fn normal_and_gumbel_match_jax_closely() {
    let d = data();
    fn n6<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::normal(&k, [6])
    }
    fn g3<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::gumbel(&k, [3])
    }
    for (name, seed, f, g) in [
        ("normal_2_6_f32", 2, n6 as fn(_) -> _, n6 as fn(_) -> _),
        ("gumbel_6_3", 6, g3, g3),
    ] {
        let (_, bits) = expected(&d, name);
        let key = random::key::<Native>(seed);
        for out in [f(key.clone()).to_vec(), common::run_ir(g, &key).to_vec()] {
            for (a, b) in out.iter().zip(&bits) {
                let e = f32::from_bits(*b as u32);
                assert!(
                    (a - e).abs() <= 1e-6 * e.abs().max(1.0),
                    "{name}: {a} != {e}"
                );
            }
        }
    }
}

/// A uniform range scales with a multiply and an add, which XLA fuses into
/// an FMA; natively they round separately.
#[test]
fn uniform_ranges_match_jax_closely() {
    let d = data();
    fn r4<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::uniform(&k, [4], -2.0, 3.0)
    }
    let (_, bits) = expected(&d, "uniform_1_4_range");
    let out = r4(random::key::<Native>(1)).to_vec();
    for (a, b) in out.iter().zip(&bits) {
        let e = f32::from_bits(*b as u32);
        assert!((a - e).abs() <= 1e-6 * e.abs().max(1.0), "{a} != {e}");
    }
}

/// Compares `f` natively and through the IR with JAX's values: bit for bit
/// when `rtol` is zero, otherwise within `rtol` (and reports the elements
/// that differ in their last bits).
#[track_caller]
fn check_close<T: Bits + Into<f64>>(
    d: &Value,
    name: &str,
    seed: i64,
    f: fn(Key<Native>) -> Array<Native, T>,
    g: fn(Key<Trace>) -> Array<Trace, T>,
    rtol: f64,
) {
    let (shape, bits) = expected(d, name);
    let key = random::key::<Native>(seed);
    for (how, out) in [
        ("native", f(key.clone())),
        (common::ir_backend(), common::run_ir(g, &key)),
    ] {
        assert_eq!(out.shape().dims(), shape, "{name} ({how})");
        let got = out.to_vec();
        let mut inexact = 0;
        for (i, (a, b)) in got.iter().zip(&bits).enumerate() {
            if a.bits() == *b {
                continue;
            }
            inexact += 1;
            let e: f64 = match T::DTYPE {
                ruxla_core::DType::F64 => f64::from_bits(*b),
                _ => f64::from(f32::from_bits(*b as u32)),
            };
            let a: f64 = (*a).into();
            let close = (a - e).abs() <= rtol * e.abs().max(1.0) || (a.is_nan() && e.is_nan());
            assert!(close, "{name} ({how}), element {i}: {a} != {e}");
        }
        if inexact > 0 {
            eprintln!(
                "{name} ({how}): {inexact} of {} elements differ in the last bits",
                got.len()
            );
        }
    }
}

/// Distributions built on transcendental functions match JAX closely (or
/// exactly, where the functions round the same).
#[test]
fn distributions_match_jax() {
    let d = data();
    const R: f64 = 1e-5;
    fn exp5<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::exponential(&k, [5])
    }
    fn exp5_f64<B: Backend>(k: Key<B>) -> Array<B, f64> {
        random::exponential(&k, [5])
    }
    fn laplace5<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::laplace(&k, [5])
    }
    fn logistic5<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::logistic(&k, [5])
    }
    fn cauchy5<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::cauchy(&k, [5])
    }
    fn truncnorm5<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::truncated_normal(&k, -1.5f32, 2.0f32, [5])
    }
    fn alphas<B: Backend>() -> Array<B, f32> {
        Array::from_vec(vec![0.3, 0.7, 1.0, 2.5, 5.0, 10.0], [6])
    }
    fn gamma6<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::gamma(&k, alphas::<B>(), [6])
    }
    fn loggamma6<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::loggamma(&k, alphas::<B>(), [6])
    }
    fn gamma4_f64<B: Backend>(k: Key<B>) -> Array<B, f64> {
        random::gamma(&k, Array::from_vec(vec![0.3, 1.0, 2.5, 10.0], [4]), [4])
    }
    fn beta4<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::beta(
            &k,
            Array::from_vec(vec![0.5, 1.0, 2.0, 3.0], [4]),
            Array::from_vec(vec![2.0, 0.5, 1.0, 3.0], [4]),
            [4],
        )
    }
    fn dirichlet23<B: Backend>(k: Key<B>) -> Array<B, f32> {
        let alpha = Array::from_vec(vec![0.5, 1.0, 2.0, 3.0, 1.0, 0.2], [2, 3]);
        random::dirichlet(&k, &alpha, [2])
    }
    fn maxwell4<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::maxwell(&k, [4])
    }
    fn dsmaxwell4<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::double_sided_maxwell(&k, 1.0f32, 2.0f32, [4])
    }
    fn weibull5<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::weibull_min(&k, 2.0f32, 1.5f32, [5])
    }
    fn pareto5<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::pareto(&k, 3.0f32, [5])
    }
    fn t5<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::t(&k, 4.0f32, [5])
    }
    fn chisquare5<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::chisquare(&k, 3.0f32, [5])
    }
    fn f5<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::f(&k, 3.0f32, 5.0f32, [5])
    }
    fn binomial8<B: Backend>(k: Key<B>) -> Array<B, f32> {
        random::binomial(
            &k,
            Array::from_vec(vec![5.0, 20.0, 100.0, 1000.0, 3.0, 50.0, 0.0, 10.0], [8]),
            Array::from_vec(vec![0.3, 0.6, 0.1, 0.5, 0.9, 0.02, 0.5, 0.99], [8]),
            [8],
        )
    }
    check_close(&d, "exponential_10_5", 10, exp5, exp5, R);
    check_close(&d, "exponential_10_5_f64", 10, exp5_f64, exp5_f64, 1e-12);
    check_close(&d, "laplace_11_5", 11, laplace5, laplace5, R);
    check_close(&d, "logistic_12_5", 12, logistic5, logistic5, R);
    check_close(&d, "cauchy_13_5", 13, cauchy5, cauchy5, R);
    check_close(&d, "truncated_normal_14_5", 14, truncnorm5, truncnorm5, R);
    check_close(&d, "gamma_15_6", 15, gamma6, gamma6, R);
    check_close(&d, "loggamma_16_6", 16, loggamma6, loggamma6, R);
    check_close(&d, "gamma_15_4_f64", 15, gamma4_f64, gamma4_f64, 1e-12);
    check_close(&d, "beta_17_4", 17, beta4, beta4, R);
    check_close(&d, "dirichlet_18", 18, dirichlet23, dirichlet23, R);
    check_close(&d, "maxwell_22_4", 22, maxwell4, maxwell4, R);
    check_close(
        &d,
        "double_sided_maxwell_23_4",
        23,
        dsmaxwell4,
        dsmaxwell4,
        R,
    );
    check_close(&d, "weibull_min_24_5", 24, weibull5, weibull5, R);
    check_close(&d, "pareto_25_5", 25, pareto5, pareto5, R);
    check_close(&d, "t_26_5", 26, t5, t5, R);
    check_close(&d, "chisquare_27_5", 27, chisquare5, chisquare5, R);
    check_close(&d, "f_28_5", 28, f5, f5, R);
    check_close(&d, "binomial_29_8", 29, binomial8, binomial8, 0.0);
}

/// The derivatives of gamma samples with respect to `a` (through
/// `random_gamma_grad`) match JAX's.
#[test]
fn gamma_gradients_match_jax() {
    let d = data();
    let (_, bits) = expected(&d, "gamma_grad_15_6");
    let a: Array<Native, f32> = Array::from_vec(vec![0.3, 0.7, 1.0, 2.5, 5.0, 10.0], [6]);
    let g = ruxla_core::grad(|a: Array<Trace, f32>, (): ()| {
        let key = random::key::<Trace>(15);
        jnp::sum(random::gamma(&key, &a, [6]), jnp::ALL)
    });
    for (got, b) in g.call(&a, &()).to_vec().iter().zip(&bits) {
        let e = f32::from_bits(*b as u32);
        assert!((got - e).abs() <= 1e-4 * e.abs().max(1.0), "{got} != {e}");
    }
}

/// Discrete distributions match JAX exactly.
#[test]
fn discrete_distributions_match_jax() {
    let d = data();
    fn poisson8<B: Backend>(k: Key<B>) -> Array<B, i32> {
        let lam = Array::from_vec(vec![0.0, 0.5, 3.0, 9.9, 10.0, 25.0, 100.0, 1.0], [8]);
        random::poisson(&k, lam, [8])
    }
    fn digits<B: Backend>() -> Array<B, i32> {
        jnp::arange(10)
    }
    fn replace<B: Backend>(k: Key<B>) -> Array<B, i32> {
        random::choice(&k, &digits::<B>(), [6], true)
    }
    fn no_replace<B: Backend>(k: Key<B>) -> Array<B, i32> {
        random::choice(&k, &digits::<B>(), [6], false)
    }
    fn probs<B: Backend>() -> Array<B, f32> {
        Array::from_vec(vec![0.1, 0.0, 0.3, 0.2, 0.15, 0.25], [6])
    }
    fn with_p<B: Backend>(k: Key<B>) -> Array<B, i32> {
        random::choice_with_p(&k, &jnp::arange::<B, i32>(6), [2, 4], true, &probs::<B>())
    }
    fn with_p_no_replace<B: Backend>(k: Key<B>) -> Array<B, i32> {
        random::choice_with_p(&k, &jnp::arange::<B, i32>(6), [4], false, &probs::<B>())
    }
    fn rows<B: Backend>(k: Key<B>) -> Array<B, f32> {
        let x = Array::from_vec((0..15).map(|i| i as f32).collect(), [5, 3]);
        random::choice(&k, &x, [2], true)
    }
    fn rademacher8<B: Backend>(k: Key<B>) -> Array<B, i32> {
        random::rademacher(&k, [8])
    }
    check(&d, "poisson_19_8", 19, poisson8, poisson8);
    check(&d, "choice_20_replace", 20, replace, replace);
    check(&d, "choice_20_no_replace", 20, no_replace, no_replace);
    check(&d, "choice_20_p", 20, with_p, with_p);
    check(
        &d,
        "choice_20_p_no_replace",
        20,
        with_p_no_replace,
        with_p_no_replace,
    );
    check(&d, "choice_20_rows", 20, rows, rows);
    check(&d, "rademacher_21_8", 21, rademacher8, rademacher8);
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn traced_programs_match_jax_with_xla() {
    common::with_xla(|| {
        keys_match_jax();
        bits_match_jax();
        uniform_matches_jax();
        integers_and_booleans_match_jax();
        categorical_matches_jax();
        permutations_match_jax();
        normal_and_gumbel_match_jax_closely();
        distributions_match_jax();
        discrete_distributions_match_jax();
    });
}
