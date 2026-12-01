//! `jit` and `grad` on a GPU (the PJRT CUDA plugin) give the results of the
//! native backend: random numbers bit for bit (the hash is unrolled on GPU),
//! the gradient of a small network and the linear algebra (on the device
//! where XLA implements it, on the host otherwise) within rounding.
//!
//! The platform is process-wide, so these tests are in their own binary.
//! They need the CUDA plugin (`scripts/fetch-pjrt-plugins.sh`) and a GPU;
//! run them with `cargo test -p ruxla-core --test cuda -- --ignored`.

use std::path::PathBuf;

use ruxla_core::runtime::{self, Platform};
use ruxla_core::{Array, Backend, F64, Key, Native, Trace, grad, jit, jnp, random};

fn setup() {
    let path = std::env::var_os("RUXLA_PJRT_CUDA_PLUGIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../.cache/pjrt")
                .join(ruxla_core::runtime::Platform::Cuda.plugin_file())
        });
    runtime::set_plugin_path(Platform::Cuda, path);
    runtime::set_platform(Platform::Cuda);
}

type Params<B> = (Array<B, f64>, Array<B, f64>, F64<B>);

fn loss<B: Backend>((w1, w2, b): &Params<B>, x: &Array<B, f64>) -> Array<B, f64> {
    let h = jnp::tanh(jnp::matmul(x, w1));
    let y = jnp::matmul(&h, w2) + *b;
    jnp::mean(&(y.clone() * y), jnp::ALL)
}

#[test]
#[ignore = "requires the PJRT CUDA plugin and a GPU"]
fn cuda_random_numbers_and_gradients_match_native() {
    setup();
    let key = random::key::<Native>(3);
    let draw = |k: Key<Trace>| {
        let (a, b) = random::split2(&k);
        (
            random::uniform(&a, [5, 7], -1.0f32, 1.0f32),
            random::randint(&b, [9], 0i32, 100i32),
        )
    };
    let (u, i) = jit(draw).call(&key);
    let (a, b) = random::split2(&key);
    assert_eq!(
        u.to_vec(),
        random::uniform(&a, [5, 7], -1.0f32, 1.0f32).to_vec()
    );
    assert_eq!(i.to_vec(), random::randint(&b, [9], 0i32, 100i32).to_vec());

    let p: Params<Native> = (
        random::normal(&random::key(1), [3, 8]),
        random::normal(&random::key(2), [8]),
        F64::new(0.25),
    );
    let x: Array<Native, f64> = random::normal(&random::key(4), [6, 3]);
    let g_native = grad(|p: Params<Trace>, x: Array<Trace, f64>| loss(&p, &x)).call(&p, &x);
    let step = jit(|(p, x): (Params<Trace>, Array<Trace, f64>)| {
        grad(|p: Params<Trace>, x: Array<Trace, f64>| loss(&p, &x)).call_traced(p, x)
    });
    let g_cuda = step.call(&(p, x));
    let flat = |g: &Params<Native>| -> Vec<f64> {
        ruxla_core::leaves(g)
            .iter()
            .flat_map(|l| l.to_vec::<f64>().unwrap())
            .collect()
    };
    for (a, b) in flat(&g_native).iter().zip(flat(&g_cuda)) {
        assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0), "{a} vs {b}");
    }
}

/// Linear algebra of the programs of [`cuda_linear_algebra_matches_native`].
fn linalg_program<B: Backend>(a: &Array<B, f64>, b: &Array<B, f64>) -> Vec<Array<B, f64>> {
    use ruxla_core::jnp::linalg as la;
    let aat = jnp::matmul(a, &a.transpose(&[1, 0]));
    let x = la::solve(a, b);
    let (q, r) = la::qr(a, la::QrMode::Reduced);
    let (w, v) = la::eigh(&aat);
    let (u, s, vt) = la::svd(a, false);
    let (lu, _, _) = ruxla_core::lax::linalg::lu(a);
    vec![
        x,
        q,
        r,
        w,
        v,
        u,
        s,
        vt,
        lu,
        la::det(a),
        la::cholesky(&(aat + 1.0)),
    ]
}

#[test]
#[ignore = "requires the PJRT CUDA plugin and a GPU"]
fn cuda_linear_algebra_matches_native() {
    setup();
    let a: Array<Native, f64> = random::normal(&random::key(5), [4, 4]);
    let b: Array<Native, f64> = random::normal(&random::key(6), [4, 2]);
    let native = linalg_program(&a, &b);
    let cuda = jit(|(a, b): (Array<Trace, f64>, Array<Trace, f64>)| linalg_program(&a, &b))
        .call(&(a.clone(), b.clone()));
    // ruxla's handlers run the native kernels on the host (around device
    // copies), so only the operations around them round differently.
    for (n, c) in native.iter().zip(&cuda) {
        for (x, y) in n.to_vec().iter().zip(c.to_vec()) {
            assert!((x - y).abs() <= 1e-12 * x.abs().max(1.0), "{x} vs {y}");
        }
    }
    let loss = |a: Array<Trace, f64>, b: Array<Trace, f64>| {
        let x = jnp::linalg::solve(&a, &b);
        jnp::sum(&(x.clone() * x), ruxla_core::ALL)
    };
    let g_native = grad(loss).call(&a, &b);
    let step = jit(|(a, b): (Array<Trace, f64>, Array<Trace, f64>)| grad(loss).call_traced(a, b));
    let g_cuda = step.call(&(a, b));
    for (x, y) in g_native.to_vec().iter().zip(g_cuda.to_vec()) {
        assert!((x - y).abs() <= 1e-10 * x.abs().max(1.0), "{x} vs {y}");
    }
}

/// The factorizations that XLA computes on the device (Cholesky, QR, the
/// product of Householder reflectors) agree with the native kernels, with
/// batches, and a matrix that is not positive definite gives NaNs, as
/// natively.
#[test]
#[ignore = "requires the PJRT CUDA plugin and a GPU"]
fn cuda_device_factorizations_match_native() {
    use ruxla_core::lax::linalg as lla;
    setup();
    fn program<B: Backend>(a: &Array<B, f64>, s: &Array<B, f64>) -> Vec<Array<B, f64>> {
        let (q, r) = lla::qr(a, false);
        let (qf, rf) = lla::qr(a, true);
        let taus = ruxla_core::lax::slice(a, &[0, 0, 0], &[3, 1, 3], None).reshape([3, 3]);
        let reflectors = lla::householder_product(a, &taus);
        vec![q, r, qf, rf, reflectors, lla::cholesky(s, false)]
    }
    let a: Array<Native, f64> = random::normal(&random::key(7), [3, 5, 3]);
    // Symmetric and diagonally dominant: positive definite.
    let m = random::normal::<Native, f64>(&random::key(8), [3, 4, 4]).to_vec();
    let mut sym = vec![0.0; 48];
    for b in 0..3 {
        for i in 0..4 {
            for j in 0..4 {
                let v = m[b * 16 + i * 4 + j] + m[b * 16 + j * 4 + i];
                sym[b * 16 + i * 4 + j] = if i == j { v + 10.0 } else { v };
            }
        }
    }
    let s = Array::<Native, f64>::from_vec(sym, [3, 4, 4]);
    let native = program(&a, &s);
    let cuda = jit(|(a, s): (Array<Trace, f64>, Array<Trace, f64>)| program(&a, &s))
        .call(&(a.clone(), s.clone()));
    for (n, c) in native.iter().zip(&cuda) {
        assert_eq!(n.shape(), c.shape());
        for (x, y) in n.to_vec().iter().zip(c.to_vec()) {
            assert!((x - y).abs() <= 1e-10 * x.abs().max(1.0), "{x} vs {y}");
        }
    }
    let not_pd = Array::<Native, f64>::from_vec(vec![1.0, 2.0, 2.0, 1.0], [1, 2, 2]);
    let l = jit(|x: Array<Trace, f64>| lla::cholesky(&x, false)).call(&not_pd);
    // NaN in the lower triangle (`cholesky` keeps only that), as natively.
    let expected = lla::cholesky(&not_pd, false).to_vec();
    assert!(expected[0].is_nan(), "{expected:?}");
    for (x, y) in expected.iter().zip(l.to_vec()) {
        assert!(
            x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
            "{x} vs {y}"
        );
    }
}

/// LU, `eigh`, and `svd` with cuSOLVER on the device agree with the native
/// kernels (with the same phases): batches, wide matrices, full matrices,
/// and complex numbers.
#[test]
#[ignore = "requires the PJRT CUDA plugin and a GPU"]
fn cuda_cusolver_matches_native() {
    use ruxla_core::lax::linalg as lla;
    use ruxla_core::{LinalgScalar, c128};
    setup();
    fn program<B: Backend, T: LinalgScalar>(a: &Array<B, T>, s: &Array<B, T>) -> Vec<Array<B, T>> {
        let (lu, _, _) = lla::lu(a);
        let (u, sv, vt) = lla::svd(a, false, None, None);
        let (uf, _, vtf) = lla::svd(a, true, None, None);
        // The other columns of the full `u` (rows of `vt`) are a basis of a
        // complement, which is not unique: the singular ones are compared.
        let d = a.shape().dims().to_vec();
        let (b, m, n) = (d[0], d[1], d[2]);
        let k = m.min(n);
        let uf = ruxla_core::lax::slice(&uf, &[0, 0, 0], &[b, m, k], None);
        let vtf = ruxla_core::lax::slice(&vtf, &[0, 0, 0], &[b, k, n], None);
        let (v, w) = lla::eigh(s, true, true, true, None, None);
        vec![lu, u, sv.cast(), vt, uf, vtf, v, w.cast()]
    }
    fn check<T: LinalgScalar>(a: Array<Native, T>, s: Array<Native, T>) {
        let native = program(&a, &s);
        let cuda = jit(|(a, s): (Array<Trace, T>, Array<Trace, T>)| program(&a, &s)).call(&(a, s));
        for (k, (n, c)) in native.iter().zip(&cuda).enumerate() {
            assert_eq!(n.shape(), c.shape(), "output {k}");
            for (x, y) in n.to_vec().iter().zip(c.to_vec()) {
                let (x, y) = (
                    ruxla_kernels::cast::<T, c128>(*x),
                    ruxla_kernels::cast::<T, c128>(y),
                );
                let norm = |z: c128| z.re.hypot(z.im);
                let d = norm(x - y);
                assert!(d <= 1e-10 * norm(x).max(1.0), "output {k}: {x:?} vs {y:?}");
            }
        }
    }
    for (m, n) in [(5, 3), (3, 5)] {
        let a: Array<Native, f64> = random::normal(&random::key(9), [2, m, n]);
        let s: Array<Native, f64> = random::normal(&random::key(10), [2, 4, 4]);
        check(a, s);
    }
    let re: Array<Native, f64> = random::normal(&random::key(11), [2, 4, 3]);
    let im: Array<Native, f64> = random::normal(&random::key(12), [2, 4, 3]);
    let a = Array::<Native, c128>::from_vec(
        re.to_vec()
            .iter()
            .zip(im.to_vec())
            .map(|(&r, i)| c128::new(r, i))
            .collect(),
        [2, 4, 3],
    );
    let sr: Array<Native, f64> = random::normal(&random::key(13), [1, 3, 3]);
    let s = Array::<Native, c128>::from_vec(
        sr.to_vec()
            .iter()
            .enumerate()
            .map(|(i, &r)| c128::new(r, (i as f64) * 0.1))
            .collect(),
        [1, 3, 3],
    );
    check(a, s);
}

/// Native code called with `pure_callback` runs on GPU programs (around
/// copies to the host).
#[test]
#[ignore = "requires the PJRT CUDA plugin and a GPU"]
fn cuda_native_callbacks_run() {
    use ruxla_core::pure_callback;
    setup();
    fn reversed(x: Array<Native, f64>) -> Array<Native, f64> {
        let mut v = x.to_vec();
        v.reverse();
        Array::from_vec(v, [3])
    }
    let like = Array::<Native, f64>::from_vec(vec![0.0; 3], [3]);
    let x = Array::<Native, f64>::from_vec(vec![1.0, 2.0, 3.0], [3]);
    let y = jit(move |x: Array<Trace, f64>| pure_callback("reversed", reversed, &like, &(x * 2.0)))
        .call(&x);
    assert_eq!(y.to_vec(), [6.0, 4.0, 2.0]);
}
