//! Derivatives of the special functions and of the gamma sampler that the
//! OpInfo checks cannot cover, because they differentiate with respect to
//! some operands only.

use ruxla_core::scipy::special;
use ruxla_core::{Array, F64, Native, Trace, grad, lax, random};

fn close(a: f64, e: f64) {
    assert!((a - e).abs() <= 1e-6 * e.abs().max(1.0), "{a} != {e}");
}

#[test]
fn polygamma_differentiates_with_respect_to_x() {
    let g = grad(|x: F64<Trace>, (): ()| {
        lax::polygamma(&F64::<Trace>::new(1.0).to_array(), &x.to_array()).to_scalar()
    });
    let expected = special::polygamma::<Native, f64>(2.0, 2.5)
        .to_scalar()
        .value();
    close(g.call(&F64::new(2.5), &()).value(), expected);
}

#[test]
fn betainc_differentiates_with_respect_to_x() {
    let g = grad(|x: F64<Trace>, (): ()| {
        special::betainc(F64::<Trace>::new(2.0), F64::<Trace>::new(3.0), x).to_scalar()
    });
    // x^(a - 1) (1 - x)^(b - 1) / B(a, b) with B(2, 3) = 1 / 12.
    let x = 0.4f64;
    close(
        g.call(&F64::new(x), &()).value(),
        12.0 * x * (1.0 - x).powi(2),
    );
}

/// The derivative of a sample `x` with respect to `a` keeps the quantile
/// `P(a, x)` fixed (implicit reparameterization, as JAX defines it):
/// `dx/da = -(dP/da) / (dP/dx)`.
#[test]
fn gamma_samples_differentiate_with_respect_to_a() {
    let p = |a: f64, x: f64| special::gammainc::<Native, f64>(a, x).to_scalar().value();
    let g = grad(|a: F64<Trace>, (): ()| {
        let key = random::key::<Trace>(11);
        random::gamma(&key, a.to_array(), []).to_scalar()
    });
    for a in [0.7, 2.5] {
        let key = random::key::<Native>(11);
        let x = random::gamma(&key, Array::<Native, f64>::from_vec(vec![a], []), [])
            .to_scalar()
            .value();
        let h = 1e-6;
        let dp_da = (p(a + h, x) - p(a - h, x)) / (2.0 * h);
        let dp_dx = (p(a, x + h) - p(a, x - h)) / (2.0 * h);
        let d = g.call(&F64::new(a), &()).value();
        let expected = -dp_da / dp_dx;
        assert!(
            (d - expected).abs() <= 1e-5 * expected.abs().max(1.0),
            "{d} != {expected}"
        );
    }
}
