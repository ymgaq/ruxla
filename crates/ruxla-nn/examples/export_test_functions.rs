//! Writes a package of small functions for the tests of the Python package
//! (differentiation through `ruxla_call`, `python/tests/test_grad.py`).
//!
//! ```text
//! cargo run -p ruxla-nn --example export_test_functions -- out.ruxlapkg [weights.safetensors]
//! ```
//!
//! With `weights.safetensors` (written by `ruxla.export_model` for a Flax MLP
//! with three `Dense` layers and `tanh`), the package also has `mlp`, which
//! takes the parameters as inputs.

use ruxla_core::{Array, Backend, Native, Trace, Tree, c64, jnp, lax};
use ruxla_nn::{Dense, Weights, tanh};

/// An MLP with the structure of a Flax model with three `Dense` layers.
#[derive(Clone, Debug, Tree)]
struct Mlp<B: Backend> {
    layers: [Dense<B>; 3],
}

impl<B: Backend> Mlp<B> {
    fn apply(&self, x: &Array<B, f32>) -> Array<B, f32> {
        let x = tanh(self.layers[0].apply(x));
        let x = tanh(self.layers[1].apply(&x));
        self.layers[2].apply(&x)
    }
}

/// Four complex matrices.
/// The diagonals and right-hand sides of a tridiagonal system.
type Tridiagonal = (
    Array<Trace, f32>,
    Array<Trace, f32>,
    Array<Trace, f32>,
    Array<Trace, f32>,
);

type ComplexMatrices = (
    Array<Trace, c64>,
    Array<Trace, c64>,
    Array<Trace, c64>,
    Array<Trace, c64>,
);

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .unwrap_or_else(|| String::from("test_functions.ruxlapkg"));
    let mut package = ruxla_env::PackageWriter::new(&path).expect("create the package");

    // Float and integer inputs and outputs, and a select.
    let x = Array::<Native, f32>::from_vec(vec![0.0; 3], [3]);
    let n = Array::<Native, i32>::from_vec(vec![0; 3], [3]);
    package
        .function(
            "mixed",
            |(x, y, n): (Array<Trace, f32>, Array<Trace, f32>, Array<Trace, i32>)| {
                let a = jnp::sin(&x) * &y + jnp::astype::<_, i32, f32>(&n);
                let b = jnp::sum(jnp::exp(&x) * &y, jnp::ALL);
                let c = &n * 2;
                let d = jnp::where_(x.gt(0.0), &x * &y, jnp::exp(&x));
                (a, b, c, d)
            },
            &(x.clone(), x, n),
        )
        .expect("write mixed");

    // Custom differentiation rules: a softplus whose JVP rule is twice its
    // derivative (so that a test sees the rule, not the derivative of the
    // primal), and a gradient clip (a custom VJP; JAX cannot differentiate
    // it in forward mode, so it is a function of its own).
    let x3 = Array::<Native, f32>::from_vec(vec![0.0; 3], [3]);
    package
        .function(
            "custom_jvp_softplus",
            |x: Array<Trace, f32>| {
                let softplus = |x: &Array<Trace, f32>| jnp::log1p(jnp::exp(x));
                lax::custom_jvp(
                    |x: Array<Trace, f32>| softplus(&x),
                    |x: Array<Trace, f32>, t: Array<Trace, f32>| {
                        let dy = t * 2.0 / (jnp::exp(&x * -1.0) + 1.0);
                        (softplus(&x), dy)
                    },
                    x,
                )
            },
            &x3,
        )
        .expect("write custom_jvp_softplus");
    package
        .function(
            "custom_vjp_clip",
            |x: Array<Trace, f32>| {
                lax::custom_vjp(
                    |x: Array<Trace, f32>| x,
                    |x: Array<Trace, f32>| (x, ()),
                    |(), g: Array<Trace, f32>| jnp::clip(&g, -1.0, 1.0),
                    &x * 3.0,
                )
            },
            &x3,
        )
        .expect("write custom_vjp_clip");

    // Linear algebra, which lowers to the LAPACK (or cuSOLVER) calls JAX
    // itself makes.
    let a = Array::<Native, f32>::from_vec(vec![0.0; 16], [4, 4]);
    let b = Array::<Native, f32>::from_vec(vec![0.0; 4], [4]);
    package
        .function(
            "linalg_solve",
            |(a, b): (Array<Trace, f32>, Array<Trace, f32>)| jnp::linalg::solve(&a, &b),
            &(a.clone(), b),
        )
        .expect("write linalg_solve");
    let tall = Array::<Native, f32>::from_vec(vec![0.0; 12], [4, 3]);
    package
        .function(
            "linalg_decompositions",
            |(a, t): (Array<Trace, f32>, Array<Trace, f32>)| {
                use jnp::linalg as la;
                let aat = jnp::matmul(&a, &a.transpose(&[1, 0])) + 1.0;
                let l = la::cholesky(&aat);
                let (q, r) = la::qr(&t, la::QrMode::Reduced);
                let (w, v) = la::eigh(&aat);
                let (u, s, vt) = la::svd(&t, false);
                let (lu, pivots, perm) = ruxla_core::lax::linalg::lu(&a);
                let (sign, logdet) = la::slogdet(&a);
                (
                    (l, q, r, w, v, u, s, vt),
                    (lu, pivots, perm, la::det(&a), sign, logdet, la::inv(&a)),
                )
            },
            &(a, tall),
        )
        .expect("write linalg_decompositions");
    // QR with column pivoting.
    let t = Array::<Native, f32>::from_vec(vec![0.0; 12], [4, 3]);
    package
        .function(
            "linalg_qr_pivoting",
            |t: Array<Trace, f32>| ruxla_core::lax::linalg::qr_pivoting(&t, false),
            &t,
        )
        .expect("write linalg_qr_pivoting");
    // The eigendecomposition of general matrices.
    let sq = Array::<Native, f32>::from_vec(vec![0.0; 16], [4, 4]);
    package
        .function(
            "linalg_eig",
            |a: Array<Trace, f32>| {
                let (w, vl, vr) = ruxla_core::lax::linalg::eig(&a, true, true, false);
                (w, vl.expect("left"), vr.expect("right"))
            },
            &sq,
        )
        .expect("write linalg_eig");
    package
        .function(
            "linalg_eigvals",
            |a: Array<Trace, f32>| ruxla_core::lax::linalg::eig(&a, false, false, false).0,
            &sq,
        )
        .expect("write linalg_eigvals");
    // The Schur and Hessenberg forms.
    package
        .function(
            "linalg_schur_hessenberg",
            |a: Array<Trace, f32>| {
                use ruxla_core::lax::linalg as lla;
                let (t, z) = lla::schur(&a, true);
                let (h, taus) = lla::hessenberg(&a);
                (t, z.expect("vectors"), h, taus)
            },
            &sq,
        )
        .expect("write linalg_schur_hessenberg");
    // Householder reflectors.
    let refl = Array::<Native, f32>::from_vec(vec![0.0; 12], [4, 3]);
    let taus = Array::<Native, f32>::from_vec(vec![0.0; 3], [3]);
    let c = Array::<Native, f32>::from_vec(vec![0.0; 8], [4, 2]);
    package
        .function(
            "linalg_householder",
            |(refl, taus, c): (Array<Trace, f32>, Array<Trace, f32>, Array<Trace, f32>)| {
                use ruxla_core::lax::linalg as lla;
                (
                    lla::householder_product(&refl, &taus),
                    lla::ormqr(&refl, &taus, &c, true, true),
                )
            },
            &(refl, taus, c),
        )
        .expect("write linalg_householder");
    // Partial eigendecompositions and singular value decompositions (JAX
    // computes them on TPU only).
    package
        .function(
            "linalg_subsets",
            |a: Array<Trace, f32>| {
                use ruxla_core::lax::linalg as lla;
                let (v, w) = lla::eigh(&a, true, true, true, Some((1, 3)), None);
                let (u, s, vt) = lla::svd(&a, false, Some((0, 2)), None);
                (v, w, u, s, vt)
            },
            &sq,
        )
        .expect("write linalg_subsets");
    // The algorithms of `svd` and `eigh`.
    package
        .function(
            "linalg_algorithms",
            |a: Array<Trace, f32>| {
                use ruxla_core::lax::linalg::{self as lla, EighImplementation, SvdAlgorithm};
                let (u, s, vt) = lla::svd(&a, false, None, Some(SvdAlgorithm::Qr));
                let (v, w) =
                    lla::eigh(&a, true, true, true, None, Some(EighImplementation::Jacobi));
                (u, s, vt, v, w)
            },
            &sq,
        )
        .expect("write linalg_algorithms");
    // The rank-1 update of a Cholesky factor and the symmetric product.
    let w = Array::<Native, f32>::from_vec(vec![0.0; 4], [4]);
    package
        .function(
            "linalg_cholesky_update",
            |(r, w): (Array<Trace, f32>, Array<Trace, f32>)| {
                ruxla_core::lax::linalg::cholesky_update(&r, &w)
            },
            &(sq.clone(), w),
        )
        .expect("write linalg_cholesky_update");
    let a = Array::<Native, f32>::from_vec(vec![0.0; 24], [2, 4, 3]);
    let c = Array::<Native, f32>::from_vec(vec![0.0; 32], [2, 4, 4]);
    package
        .function(
            "linalg_symmetric_product",
            |(a, c): (Array<Trace, f32>, Array<Trace, f32>)| {
                ruxla_core::lax::linalg::symmetric_product(&a, &c, 2.0, -0.5, true)
            },
            &(a, c),
        )
        .expect("write linalg_symmetric_product");
    // The tridiagonal forms of a matrix (the lower and upper triangles).
    package
        .function(
            "linalg_tridiagonal",
            |a: Array<Trace, f32>| {
                use ruxla_core::lax::linalg::tridiagonal;
                let (al, dl, el, tl) = tridiagonal(&a, true);
                let (au, du, eu, tu) = tridiagonal(&a, false);
                (al, dl, el, tl, au, du, eu, tu)
            },
            &sq,
        )
        .expect("write linalg_tridiagonal");
    // Tridiagonal systems (`m = 2` is solved without cuSPARSE on GPU).
    for (name, m, perturb) in [
        ("linalg_tridiagonal_solve", 4, false),
        ("linalg_tridiagonal_solve_perturbed", 4, true),
        ("linalg_tridiagonal_solve_2", 2, false),
    ] {
        let v = Array::<Native, f32>::from_vec(vec![0.0; m], [m]);
        let b = Array::<Native, f32>::from_vec(vec![0.0; m * 2], [m, 2]);
        package
            .function(
                name,
                move |(dl, d, du, b): Tridiagonal| {
                    ruxla_core::lax::linalg::tridiagonal_solve(&dl, &d, &du, &b, perturb)
                },
                &(v.clone(), v.clone(), v, b),
            )
            .unwrap_or_else(|e| panic!("write {name}: {e}"));
    }
    // Linear algebra of complex matrices.
    let za = Array::<Native, c64>::from_vec(vec![c64::new(0.0, 0.0); 16], [4, 4]);
    let zt = Array::<Native, c64>::from_vec(vec![c64::new(0.0, 0.0); 12], [4, 3]);
    let zb = Array::<Native, c64>::from_vec(vec![c64::new(0.0, 0.0); 8], [4, 2]);
    package
        .function(
            "linalg_complex",
            |(a, hpd, t, b): ComplexMatrices| {
                use jnp::linalg as la;
                use ruxla_core::lax::linalg::{self as lla, TriangularSolveOptions};
                // `hpd` is Hermitian positive definite.
                let l = la::cholesky(&hpd);
                let (q, r) = la::qr(&t, la::QrMode::Reduced);
                let (w, v) = la::eigh(&hpd);
                let (u, s, vt) = la::svd(&t, false);
                let (lu, pivots, perm) = lla::lu(&a);
                let adjoint = TriangularSolveOptions {
                    left_side: true,
                    lower: true,
                    transpose_a: true,
                    conjugate_a: true,
                    unit_diagonal: false,
                };
                let conjugate = TriangularSolveOptions {
                    transpose_a: false,
                    ..adjoint
                };
                (
                    (l.clone(), q, r, w, v, u, s, vt),
                    (
                        lu,
                        pivots,
                        perm,
                        la::solve(&a, &b),
                        la::inv(&a),
                        lla::triangular_solve(&l, &b, adjoint),
                        lla::triangular_solve(&l, &b, conjugate),
                    ),
                )
            },
            &(za.clone(), za, zt, zb),
        )
        .expect("write linalg_complex");
    // Complex inputs and outputs.
    let z = Array::<Native, c64>::from_vec(vec![c64::new(0.0, 0.0); 3], [3]);
    let x = Array::<Native, f32>::from_vec(vec![0.0; 3], [3]);
    package
        .function(
            "complex",
            |(z, x): (Array<Trace, c64>, Array<Trace, f32>)| {
                let a = jnp::abs(jnp::exp(&z) * jnp::conj(&z)) + &x;
                let b = &z * &z + lax::complex(&x, &(&x * 2.0));
                (a, b)
            },
            &(z, x),
        )
        .expect("write complex");

    // Fourier transforms.
    let x = Array::<Native, f32>::from_vec(vec![0.0; 8], [8]);
    package
        .function(
            "fft",
            |x: Array<Trace, f32>| {
                let y = jnp::fft::rfft(&x, None, -1, None);
                let z = jnp::fft::ifft(&(&y * &y), None, -1, None);
                let w = jnp::fft::irfft(&z, Some(8), -1, None);
                (y, w)
            },
            &x,
        )
        .expect("write fft");

    if let Some(weights) = args.next() {
        let weights =
            Weights::from_safetensors(&std::fs::read(&weights).expect("read the weights"))
                .expect("parse the weights");
        let mlp = Mlp::<Native> {
            layers: std::array::from_fn(|i| {
                Dense::load(&weights, &format!("params/Dense_{i}")).expect("load a layer")
            }),
        };
        let x = Array::<Native, f32>::from_vec(
            vec![0.0; mlp.layers[0].in_features()],
            [mlp.layers[0].in_features()],
        );
        package
            .function(
                "mlp",
                |(mlp, x): (Mlp<Trace>, Array<Trace, f32>)| mlp.apply(&x),
                &(mlp, x),
            )
            .expect("write mlp");
    }
    package
        .finish("functions", serde_json::Map::new())
        .expect("write the manifest");
    println!("wrote {path}");
}
