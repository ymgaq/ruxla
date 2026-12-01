//! `jnp::fft` matches JAX, natively and as IR run by the interpreter (or by
//! XLA, with `--ignored`), including the derivatives of transforms.
//!
//! The reference data was generated with JAX by
//! `python/tools/gen_fft_testvectors.py` and is stored in `tests/data/`.

mod common;

use ruxla_core::jnp::fft::{self, Norm};
use ruxla_core::{ALL, Array, Backend, Element, Native, Trace, c64, c128, grad, jnp};
use serde_json::Value;

fn data() -> Value {
    serde_json::from_str(include_str!("data/jax_fft.json")).unwrap()
}

fn values(d: &Value, name: &str) -> (Vec<usize>, Vec<c128>) {
    let e = &d[name];
    assert!(!e.is_null(), "no entry {name}");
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

/// Checks `got` against the entry `name`, relative to the largest
/// magnitude (`f32` transforms round differently from XLA's).
#[track_caller]
fn assert_close<T: Element>(d: &Value, name: &str, how: &str, got: &Array<Native, T>) {
    let (shape, want) = values(d, name);
    assert_eq!(got.shape().dims(), shape, "{name} {how}");
    let host = ruxla_ir::HostArray::from_vec(got.to_vec(), got.shape()).convert(c128::DTYPE);
    let got = host.to_vec::<c128>().unwrap();
    let scale = want
        .iter()
        .map(|w| w.re.abs().max(w.im.abs()))
        .fold(1.0, f64::max);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g.re - w.re).abs() <= 1e-5 * scale && (g.im - w.im).abs() <= 1e-5 * scale,
            "{name} {how}: element {i} is {g:?}, JAX gives {w:?}"
        );
    }
}

/// Checks a function of the input `input`, natively and as IR.
#[track_caller]
fn check<T: Element, U: Element>(
    d: &Value,
    name: &str,
    input: &str,
    f: fn(Array<Native, T>) -> Array<Native, U>,
    g: fn(Array<Trace, T>) -> Array<Trace, U>,
) {
    let x = array::<T>(d, input);
    assert_close(d, name, "natively", &f(x.clone()));
    let ir = common::run_ir(g, &x);
    assert_close(d, name, common::ir_backend(), &ir);
}

macro_rules! cases {
    ($d:expr, $( $name:literal: $input:literal |$x:ident: $t:ty| -> $u:ty $body:block )*) => {$({
        fn f<B: Backend>($x: Array<B, $t>) -> Array<B, $u> {
            $body
        }
        check::<$t, $u>(&$d, $name, $input, f::<Native>, f::<Trace>);
    })*};
}

fn transforms(d: &Value) {
    cases! { d,
        "fft": "z8" |x: c64| -> c64 { fft::fft(&x, None, -1, None) }
        "fft_n6": "z8" |x: c64| -> c64 { fft::fft(&x, Some(6), -1, None) }
        "fft_n10": "z8" |x: c64| -> c64 { fft::fft(&x, Some(10), -1, None) }
        "fft_forward": "z8" |x: c64| -> c64 { fft::fft(&x, None, -1, Some(Norm::Forward)) }
        "ifft": "z8" |x: c64| -> c64 { fft::ifft(&x, None, -1, None) }
        "ifft_ortho": "z8" |x: c64| -> c64 { fft::ifft(&x, None, -1, Some(Norm::Ortho)) }
        "fft_axis0": "z34" |x: c64| -> c64 { fft::fft(&x, None, 0, None) }
        "rfft": "r8" |x: f32| -> c64 { fft::rfft(&x, None, -1, None) }
        "rfft_n5": "r8" |x: f32| -> c64 { fft::rfft(&x, Some(5), -1, None) }
        "irfft": "z5" |x: c64| -> f32 { fft::irfft(&x, None, -1, None) }
        "irfft_n7": "z5" |x: c64| -> f32 { fft::irfft(&x, Some(7), -1, None) }
        "irfft_ortho": "z5" |x: c64| -> f32 { fft::irfft(&x, None, -1, Some(Norm::Ortho)) }
        "fft2": "z34" |x: c64| -> c64 { fft::fft2(&x, None, &[-2, -1], None) }
        "ifft2_s": "z34" |x: c64| -> c64 { fft::ifft2(&x, Some(&[2, 5]), &[-2, -1], None) }
        "rfft2": "r34" |x: f32| -> c64 { fft::rfft2(&x, None, &[-2, -1], None) }
        "irfft2": "z34" |x: c64| -> f32 { fft::irfft2(&x, Some(&[3, 4]), &[-2, -1], None) }
        "fftn": "z234" |x: c64| -> c64 { fft::fftn(&x, None, None, None) }
        "fftn_axes": "z234" |x: c64| -> c64 { fft::fftn(&x, None, Some(&[0, 2]), None) }
        "ifftn_s_axes": "z234" |x: c64| -> c64 { fft::ifftn(&x, Some(&[3, 2]), Some(&[1, 0]), None) }
        "rfftn": "r234" |x: f32| -> c64 { fft::rfftn(&x, None, None, None) }
        "irfftn": "z234" |x: c64| -> f32 { fft::irfftn(&x, None, None, None) }
        "irfftn_s": "z234" |x: c64| -> f32 { fft::irfftn(&x, Some(&[2, 3, 5]), None, None) }
        "fftn_5d": "z5d" |x: c64| -> c64 { fft::fftn(&x, None, None, None) }
        "ifftn_5d": "z5d" |x: c64| -> c64 { fft::ifftn(&x, None, None, None) }
        "rfftn_5d": "r5d" |x: f32| -> c64 { fft::rfftn(&x, None, None, None) }
        "irfftn_5d": "h5d" |x: c64| -> f32 { fft::irfftn(&x, Some(&[2, 2, 2, 2, 3]), None, None) }
        "fftshift": "r34" |x: f32| -> f32 { fft::fftshift(&x, None) }
        "ifftshift": "r34" |x: f32| -> f32 { fft::ifftshift(&x, None) }
        "fftshift_axis1": "r234" |x: f32| -> f32 { fft::fftshift(&x, Some(&[1])) }
    }
}

#[test]
fn transforms_match_jax() {
    transforms(&data());
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn transforms_match_jax_on_xla() {
    common::with_xla(|| transforms(&data()));
}

#[test]
fn ir_prints_like_a_jaxpr() {
    let x = Array::<Native, f32>::from_vec(vec![0.0; 12], [3, 4]);
    let f = ruxla_core::make_ir(
        |x: Array<Trace, f32>| fft::rfft2(&x, None, &[-2, -1], None),
        &x,
    );
    assert_eq!(
        f.to_string(),
        "{ lambda ; a:f32[3,4]. let\n    b:c64[3,3] = fft[fft_lengths=(3, 4) fft_type=2] a\n  in (b,) }"
    );
    let bytes = ruxla_ir::serialize::to_bytes(&f);
    let g = ruxla_ir::serialize::from_bytes(&bytes, &ruxla_prims::by_name).unwrap();
    assert_eq!(g.to_string(), f.to_string());
}

#[test]
fn frequencies_match_jax() {
    let d = data();
    assert_close(
        &d,
        "fftfreq_8",
        "natively",
        &fft::fftfreq::<Native, f32>(8, 1.0),
    );
    assert_close(
        &d,
        "fftfreq_7",
        "natively",
        &fft::fftfreq::<Native, f32>(7, 0.5),
    );
    assert_close(
        &d,
        "rfftfreq_8",
        "natively",
        &fft::rfftfreq::<Native, f32>(8, 1.0),
    );
    assert_close(
        &d,
        "rfftfreq_7",
        "natively",
        &fft::rfftfreq::<Native, f32>(7, 0.1),
    );
    let ir = common::run_ir(|(): ()| fft::fftfreq::<Trace, f32>(7, 0.5), &());
    assert_close(&d, "fftfreq_7", "as IR", &ir);
}

#[test]
fn derivatives_match_jax() {
    let d = data();
    let r8 = array::<f32>(&d, "r8");
    let g = grad(|x: Array<Trace, f32>, (): ()| {
        jnp::sum(jnp::square(jnp::abs(fft::rfft(&x, None, -1, None))), ALL)
    })
    .call(&r8, &());
    assert_close(&d, "grad_rfft", "grad", &g);
    let (z8, w8) = (array::<c64>(&d, "z8"), array::<c64>(&d, "w8"));
    let g = grad(|z: Array<Trace, c64>, w: Array<Trace, c64>| {
        jnp::sum(jnp::real(fft::fft(&z, None, -1, None) * w), ALL)
    })
    .call(&z8, &w8);
    assert_close(&d, "grad_fft", "grad", &g);
    let z5 = array::<c64>(&d, "z5");
    let g = grad(|z: Array<Trace, c64>, r: Array<Trace, f32>| {
        jnp::sum(fft::irfft(&z, None, -1, None) * r, ALL)
    })
    .call(&z5, &r8);
    assert_close(&d, "grad_irfft", "grad", &g);
    let r34 = array::<f32>(&d, "r34");
    let g = grad(|x: Array<Trace, f32>, (): ()| {
        let y = fft::rfft2(&x, None, &[-2, -1], None);
        jnp::sum(jnp::real(&y) * jnp::imag(&y), ALL)
    })
    .call(&r34, &());
    assert_close(&d, "grad_rfft2", "grad", &g);
}
