//! Complex numbers match JAX, natively and as IR run by the interpreter (or
//! by XLA, with `--ignored`): the elementwise functions, `jnp::real`,
//! `jnp::imag`, `jnp::conj`, `jnp::abs`, `jnp::angle`, conversions, and the
//! derivatives of functions of complex numbers.
//!
//! The reference data was generated with JAX by
//! `python/tools/gen_complex_testvectors.py` and is stored in `tests/data/`.

mod common;

use ruxla_core::{ALL, Array, Backend, Element, Native, Trace, c64, c128, grad, jnp, jvp, lax};
use serde_json::Value;

fn data() -> Value {
    serde_json::from_str(include_str!("data/jax_complex.json")).unwrap()
}

/// The values of an entry as `c128`s, and its shape.
fn values(d: &Value, name: &str) -> (Vec<usize>, Vec<c128>) {
    let e = &d[name];
    let shape = e["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let floats = |k: &str| -> Vec<f64> {
        e[k].as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    };
    let v = floats("re")
        .into_iter()
        .zip(floats("im"))
        .map(|(re, im)| c128::new(re, im))
        .collect();
    (shape, v)
}

fn array<T: Element>(d: &Value, name: &str) -> Array<Native, T> {
    let (shape, v) = values(d, name);
    let host = ruxla_ir::HostArray::from_vec(v, shape).convert(T::DTYPE);
    Array::from_vec(host.to_vec::<T>().unwrap(), host.shape().clone())
}

/// Checks `got` against the entry `name` with a relative tolerance.
#[track_caller]
fn assert_close<T: Element>(d: &Value, name: &str, how: &str, got: &Array<Native, T>) {
    let (shape, want) = values(d, name);
    assert_eq!(got.shape().dims(), shape, "{name} {how}");
    let host = ruxla_ir::HostArray::from_vec(got.to_vec(), got.shape()).convert(c128::DTYPE);
    let got = host.to_vec::<c128>().unwrap();
    let tol = if T::DTYPE.real_dtype() == ruxla_core::DType::F64 {
        1e-12
    } else {
        2e-6
    };
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        let scale = w.re.abs().max(w.im.abs()).max(1.0);
        assert!(
            (g.re - w.re).abs() <= tol * scale && (g.im - w.im).abs() <= tol * scale,
            "{name} {how}: element {i} is {g:?}, JAX gives {w:?}"
        );
    }
}

type Case<B, T> = fn(Array<B, c64>, Array<B, c64>) -> Array<B, T>;

/// Checks a function of `z` and `w`, natively and as IR.
#[track_caller]
fn check<T: Element>(d: &Value, name: &str, f: Case<Native, T>, g: Case<Trace, T>) {
    let (z, w) = (array::<c64>(d, "z"), array::<c64>(d, "w"));
    assert_close(d, name, "natively", &f(z.clone(), w.clone()));
    let ir = common::run_ir(|(z, w)| g(z, w), &(z, w));
    assert_close(d, name, common::ir_backend(), &ir);
}

macro_rules! cases {
    ($d:expr, $( $name:literal: |$z:ident, $w:ident| -> $t:ty $body:block )*) => {$({
        fn f<B: Backend>($z: Array<B, c64>, $w: Array<B, c64>) -> Array<B, $t> {
            let _ = (&$z, &$w);
            $body
        }
        check::<$t>(&$d, $name, f::<Native>, f::<Trace>);
    })*};
}

fn elementwise(d: &Value) {
    cases! { d,
        "abs": |z, w| -> f32 { jnp::abs(&z) }
        "angle": |z, w| -> f32 { jnp::angle(&z) }
        "real": |z, w| -> f32 { jnp::real(&z) }
        "imag": |z, w| -> f32 { jnp::imag(&z) }
        "conj": |z, w| -> c64 { jnp::conj(&z) }
        "exp": |z, w| -> c64 { jnp::exp(&z) }
        "expm1": |z, w| -> c64 { jnp::expm1(&z) }
        "log": |z, w| -> c64 { jnp::log(&z) }
        "log1p": |z, w| -> c64 { jnp::log1p(&z) }
        "sqrt": |z, w| -> c64 { jnp::sqrt(&z) }
        "rsqrt": |z, w| -> c64 { z.rsqrt() }
        "sin": |z, w| -> c64 { jnp::sin(&z) }
        "cos": |z, w| -> c64 { jnp::cos(&z) }
        "tan": |z, w| -> c64 { jnp::tan(&z) }
        "tanh": |z, w| -> c64 { jnp::tanh(&z) }
        "logistic": |z, w| -> c64 { z.logistic() }
        "sign": |z, w| -> c64 { jnp::sign(&z) }
        "square": |z, w| -> c64 { jnp::square(&z) }
        "mul": |z, w| -> c64 { z * w }
        "div": |z, w| -> c64 { z / w }
        "pow": |z, w| -> c64 { jnp::power(&z, &w) }
        "sum": |z, w| -> c64 { jnp::sum(&z, ALL) }
        "matmul": |z, w| -> c64 { jnp::matmul(&z.reshape([2, 3]), &w.reshape([3, 2])) }
        "to_real": |z, w| -> f32 { z.cast::<f32>() }
        "exp128": |z, w| -> c128 { jnp::exp(z.cast::<c128>()) }
        "abs128": |z, w| -> f64 { jnp::abs(z.cast::<c128>()) }
    }
    // Functions of real arrays.
    let (x, y) = (array::<f32>(d, "x"), array::<f32>(d, "y"));
    fn make<B: Backend>((x, y): (Array<B, f32>, Array<B, f32>)) -> Array<B, c64> {
        lax::complex(&x, &y)
    }
    assert_close(d, "complex", "natively", &make((x.clone(), y.clone())));
    let ir = common::run_ir(make::<Trace>, &(x.clone(), y));
    assert_close(d, "complex", common::ir_backend(), &ir);
    assert_close(d, "to_complex", "natively", &x.cast::<c64>());
}

#[test]
fn elementwise_matches_jax() {
    elementwise(&data());
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn elementwise_matches_jax_on_xla() {
    common::with_xla(|| elementwise(&data()));
}

#[test]
fn derivatives_match_jax() {
    let d = data();
    let (z, w) = (array::<c64>(&d, "z"), array::<c64>(&d, "w"));
    // A real loss of complex inputs: JAX's gradient (the cotangent of 1).
    let g = grad(|z: Array<Trace, c64>, (): ()| {
        jnp::sum(jnp::abs(z.clone() * z + c64::new(1.0, 0.0)), ALL)
    })
    .call(&z, &());
    assert_close(&d, "grad_abs", "grad", &g);
    let g = grad(|z: Array<Trace, c64>, w: Array<Trace, c64>| {
        jnp::sum(jnp::real(jnp::exp(&z) * w), ALL)
    })
    .call(&z, &w);
    assert_close(&d, "grad_exp", "grad", &g);
    // A holomorphic function in forward mode.
    let (_, t) = jvp(|z: Array<Trace, c64>| jnp::sin(&z) * z).call(&z, &w);
    assert_close(&d, "jvp_sin", "jvp", &t);
}
