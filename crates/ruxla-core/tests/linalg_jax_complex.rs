//! `lax::linalg` and `jnp::linalg` on complex matrices match JAX within
//! rounding, natively and as IR run by the interpreter (or by XLA, with
//! `--ignored`).
//!
//! Eigenvectors and singular vectors, whose phases LAPACK leaves to its
//! algorithm, are compared after aligning the phase of each vector (and,
//! for the SVD, giving the rows of `vt` the conjugate phase of the columns
//! of `u`). The reference data was generated with JAX by
//! `python/tools/gen_linalg_testvectors.py`.

mod common;

use ruxla_core::jnp::linalg::{self as la, QrMode};
use ruxla_core::lax::linalg::{self as lla, TriangularSolveOptions};
use ruxla_core::{Array, Backend, I32, LinalgScalar, Native, Trace};
use ruxla_kernels::{Complex, c64, c128};
use serde_json::Value;

type Z = Complex<f64>;

fn data() -> Value {
    serde_json::from_str(include_str!("data/jax_linalg_complex.json")).unwrap()
}

/// The shape and values (as `c128`s) of an entry.
fn entry(d: &Value, name: &str) -> (Vec<usize>, Vec<Z>) {
    let e = &d[name];
    assert!(!e.is_null(), "no entry {name}");
    let shape = e["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let bits: Vec<u64> = e["bits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap_or_else(|| v.as_i64().unwrap() as u64))
        .collect();
    let values = match e["dtype"].as_str().unwrap() {
        "complex128" => bits
            .chunks(2)
            .map(|p| Z::new(f64::from_bits(p[0]), f64::from_bits(p[1])))
            .collect(),
        "complex64" => bits
            .chunks(2)
            .map(|p| {
                Z::new(
                    f64::from(f32::from_bits(p[0] as u32)),
                    f64::from(f32::from_bits(p[1] as u32)),
                )
            })
            .collect(),
        "float64" => bits
            .iter()
            .map(|&b| Z::new(f64::from_bits(b), 0.0))
            .collect(),
        "float32" => bits
            .iter()
            .map(|&b| Z::new(f64::from(f32::from_bits(b as u32)), 0.0))
            .collect(),
        _ => bits.iter().map(|&b| Z::new(b as i64 as f64, 0.0)).collect(),
    };
    (shape, values)
}

fn input<T: LinalgScalar>(d: &Value, name: &str) -> Array<Native, T> {
    let (shape, values) = entry(d, name);
    Array::from_vec(
        values
            .iter()
            .map(|&v| ruxla_kernels::cast::<Z, T>(v))
            .collect(),
        shape,
    )
}

fn values<T: ruxla_core::Element>(x: &Array<Native, T>) -> Vec<Z> {
    x.to_vec()
        .into_iter()
        .map(ruxla_kernels::cast::<T, Z>)
        .collect()
}

fn dist(a: Z, b: Z) -> f64 {
    (a - b).re.hypot((a - b).im)
}

/// Compares `got` with the entry `name` within `tol` (relative to the
/// largest magnitude of the entry, absolute below it).
#[track_caller]
fn compare(what: &str, got: &[Z], shape: &[usize], d: &Value, name: &str, tol: f64) {
    let (eshape, expected) = entry(d, name);
    assert_eq!(shape, eshape.as_slice(), "{what}: shape of {name}");
    let scale = expected.iter().fold(1.0f64, |m, v| m.max(v.re.hypot(v.im)));
    let is_nan = |z: Z| z.re.is_nan() || z.im.is_nan();
    for (i, (&a, &e)) in got.iter().zip(&expected).enumerate() {
        assert!(
            (is_nan(a) && is_nan(e)) || dist(a, e) <= tol * scale,
            "{what}: {name}[{i}] = {a:?}, JAX gives {e:?}"
        );
    }
}

/// The phase `p` (`|p| = 1`) that makes `got * p` agree with `expected` at
/// the component of largest magnitude of `expected`.
fn phase(got: &[Z], expected: &[Z]) -> Z {
    let k = (0..expected.len())
        .max_by(|&i, &j| {
            let (a, b) = (expected[i], expected[j]);
            a.re.hypot(a.im).total_cmp(&b.re.hypot(b.im))
        })
        .unwrap();
    let r = expected[k] / got[k];
    let m = r.re.hypot(r.im);
    Z::new(r.re / m, r.im / m)
}

/// Column `c` of an `r x cols` matrix.
fn column(x: &[Z], cols: usize, c: usize) -> Vec<Z> {
    x.iter().skip(c).step_by(cols).copied().collect()
}

/// Compares the columns of `got` (`r x c`) with those of `name`, each up to
/// a phase; returns the phases applied.
#[track_caller]
fn compare_columns(
    what: &str,
    got: &[Z],
    shape: &[usize],
    d: &Value,
    name: &str,
    tol: f64,
) -> Vec<Z> {
    let (_, expected) = entry(d, name);
    let (r, c) = (shape[0], shape[1]);
    let mut phases = Vec::new();
    for col in 0..c {
        let g = column(got, c, col);
        let e = column(&expected, c, col);
        let p = phase(&g, &e);
        for i in 0..r {
            assert!(
                dist(g[i] * p, e[i]) <= tol,
                "{what}: {name} column {col}, row {i}: {:?} vs {:?}",
                g[i] * p,
                e[i]
            );
        }
        phases.push(p);
    }
    phases
}

/// A program of the tests, on a backend.
type Program<B, T> = fn(Vec<Array<B, T>>) -> Vec<Array<B, T>>;

/// Runs `f` natively and as IR, returning both results.
fn both<T: LinalgScalar>(
    inputs: &[Array<Native, T>],
    f: Program<Native, T>,
    g: Program<Trace, T>,
) -> [(String, Vec<Array<Native, T>>); 2] {
    let native = f(inputs.to_vec());
    let ir = common::run_ir(g, &inputs.to_vec());
    [
        (String::from("natively"), native),
        (common::ir_backend().to_string(), ir),
    ]
}

macro_rules! run {
    ($t:ty, $inputs:expr, |$x:ident| $body:expr) => {{
        fn f<B: Backend>($x: Vec<Array<B, $t>>) -> Vec<Array<B, $t>> {
            $body
        }
        both::<$t>(&$inputs, f::<Native>, f::<Trace>)
    }};
}

const TOL: f64 = 1e-10;

#[test]
fn complex_factorizations_match_jax() {
    let d = data();
    let hpd: Array<Native, c128> = input(&d, "hpd");
    let m: Array<Native, c128> = input(&d, "m");
    let tall: Array<Native, c128> = input(&d, "tall");
    let wide: Array<Native, c128> = input(&d, "wide");
    let b: Array<Native, c128> = input(&d, "b");
    for (how, out) in run!(c128, [hpd, m.clone(), b], |x| {
        let (lu, pivots, perm) = lla::lu(&x[1]);
        vec![
            la::cholesky(&x[0]),
            lu,
            pivots.cast(),
            perm.cast(),
            la::solve(&x[1], &x[2]),
            la::inv(&x[1]),
        ]
    }) {
        compare(&how, &values(&out[0]), &[4, 4], &d, "cholesky_hpd", TOL);
        compare(&how, &values(&out[1]), &[4, 4], &d, "lu_m", TOL);
        compare(&how, &values(&out[2]), &[4], &d, "lu_m_pivots", 0.0);
        compare(&how, &values(&out[3]), &[4], &d, "lu_m_perm", 0.0);
        compare(&how, &values(&out[4]), &[4, 2], &d, "solve", TOL);
        compare(&how, &values(&out[5]), &[4, 4], &d, "inv", TOL);
    }
    let batch: Array<Native, c64> = input(&d, "hpd_batch");
    for (how, out) in run!(c64, [batch], |x| vec![la::cholesky(&x[0])]) {
        compare(
            &how,
            &values(&out[0]),
            &[2, 3, 3],
            &d,
            "cholesky_hpd_batch",
            1e-5,
        );
    }
    // QR follows LAPACK's conventions (`zlarfg`), so it is compared
    // directly.
    for (how, out) in run!(c128, [tall, wide], |x| {
        let (q, r) = la::qr(&x[0], QrMode::Reduced);
        let (qc, rc) = la::qr(&x[0], QrMode::Complete);
        let (qw, rw) = la::qr(&x[1], QrMode::Reduced);
        vec![q, r, qc, rc, qw, rw]
    }) {
        compare(&how, &values(&out[0]), &[5, 3], &d, "qr_tall_q", TOL);
        compare(&how, &values(&out[1]), &[3, 3], &d, "qr_tall_r", TOL);
        compare(
            &how,
            &values(&out[2]),
            &[5, 5],
            &d,
            "qr_tall_complete_q",
            TOL,
        );
        compare(
            &how,
            &values(&out[3]),
            &[5, 3],
            &d,
            "qr_tall_complete_r",
            TOL,
        );
        compare(&how, &values(&out[4]), &[3, 3], &d, "qr_wide_q", TOL);
        compare(&how, &values(&out[5]), &[3, 5], &d, "qr_wide_r", TOL);
    }
    let tall: Array<Native, c128> = input(&d, "tall");
    for (how, out) in run!(c128, [tall], |x| {
        let (q, r, p) = lla::qr_pivoting(&x[0], false);
        vec![q, r, p.cast()]
    }) {
        compare(&how, &values(&out[0]), &[5, 3], &d, "qrp_tall_q", TOL);
        compare(&how, &values(&out[1]), &[3, 3], &d, "qrp_tall_r", TOL);
        compare(&how, &values(&out[2]), &[3], &d, "qrp_tall_p", 0.0);
    }
}

#[test]
fn complex_triangular_solves_match_jax() {
    let d = data();
    let tri: Array<Native, c128> = input(&d, "tri");
    let rhs: Array<Native, c128> = input(&d, "rhs");
    let rhs_right: Array<Native, c128> = input(&d, "rhs_right");
    for (how, out) in run!(c128, [tri, rhs, rhs_right], |x| {
        let o =
            |left_side, lower, transpose_a, conjugate_a, unit_diagonal| TriangularSolveOptions {
                left_side,
                lower,
                transpose_a,
                conjugate_a,
                unit_diagonal,
            };
        vec![
            lla::triangular_solve(&x[0], &x[1], o(true, true, false, false, false)),
            lla::triangular_solve(&x[0], &x[1], o(true, true, false, true, false)),
            lla::triangular_solve(&x[0], &x[1], o(true, true, true, true, false)),
            lla::triangular_solve(&x[0], &x[2], o(false, false, true, false, true)),
            lla::triangular_solve(&x[0], &x[2], o(false, true, true, true, false)),
        ]
    }) {
        compare(&how, &values(&out[0]), &[4, 3], &d, "ts_left_lower", TOL);
        compare(
            &how,
            &values(&out[1]),
            &[4, 3],
            &d,
            "ts_left_lower_conj",
            TOL,
        );
        compare(
            &how,
            &values(&out[2]),
            &[4, 3],
            &d,
            "ts_left_lower_adjoint",
            TOL,
        );
        compare(
            &how,
            &values(&out[3]),
            &[3, 4],
            &d,
            "ts_right_upper_trans_unit",
            TOL,
        );
        compare(
            &how,
            &values(&out[4]),
            &[3, 4],
            &d,
            "ts_right_lower_adjoint",
            TOL,
        );
    }
}

#[test]
fn complex_eigh_and_svd_match_jax_up_to_phases() {
    let d = data();
    let herm: Array<Native, c128> = input(&d, "herm");
    let tall: Array<Native, c128> = input(&d, "tall");
    let wide: Array<Native, c128> = input(&d, "wide");
    for (how, out) in run!(c128, [herm, tall, wide], |x| {
        let (w, v) = la::eigh(&x[0]);
        let (vu, wu) = lla::eigh(&x[0], false, false, true, None, None);
        let (ut, st, vtt) = la::svd(&x[1], false);
        let (uw, sw, vtw) = la::svd(&x[2], false);
        vec![
            w.cast(),
            v,
            wu.cast(),
            vu,
            ut,
            st.cast(),
            vtt,
            uw,
            sw.cast(),
            vtw,
        ]
    }) {
        compare(&how, &values(&out[0]), &[4], &d, "eigh_w", TOL);
        compare_columns(&how, &values(&out[1]), &[4, 4], &d, "eigh_v", 1e-9);
        compare(&how, &values(&out[2]), &[4], &d, "eigh_upper_w", TOL);
        compare_columns(&how, &values(&out[3]), &[4, 4], &d, "eigh_upper_v", 1e-9);
        for (base, name, (m, n)) in [(4, "svd_tall", (5, 3)), (7, "svd_wide", (3, 5))] {
            let k = m.min(n);
            compare(
                &how,
                &values(&out[base + 1]),
                &[k],
                &d,
                &format!("{name}_s"),
                TOL,
            );
            let phases = compare_columns(
                &how,
                &values(&out[base]),
                &[m, k],
                &d,
                &format!("{name}_u"),
                1e-9,
            );
            // The rows of `vt` take the conjugate phases of the columns of
            // `u` (`u_c vt_c` does not depend on them).
            let (_, expected) = entry(&d, &format!("{name}_vt"));
            let got = values(&out[base + 2]);
            for (r, p) in phases.iter().enumerate() {
                for c in 0..n {
                    let g = got[r * n + c] * p.conj();
                    let e = expected[r * n + c];
                    assert!(
                        dist(g, e) <= 1e-9,
                        "{how}: {name}_vt[{r}, {c}]: {g:?} vs {e:?}"
                    );
                }
            }
        }
    }
}

/// `eig` gives LAPACK's eigenvalues in LAPACK's order and LAPACK's
/// eigenvectors (unit norm, the component of largest magnitude real), so
/// they are compared directly.
#[test]
fn eig_matches_jax() {
    let real: Value = serde_json::from_str(include_str!("data/jax_linalg.json")).unwrap();
    let d = data();
    for (name, n) in [("m", 4), ("big", 7)] {
        let a: Array<Native, f64> = input(&real, name);
        let (how_native, ir) = {
            fn f<B: Backend>(x: Vec<Array<B, f64>>) -> Vec<Array<B, c128>> {
                let (w, vl, vr) = lla::eig(&x[0], true, true, false);
                let (w_only, _, _) = lla::eig(&x[0], false, false, false);
                vec![w, vl.unwrap(), vr.unwrap(), w_only]
            }
            (
                f::<Native>(vec![a.clone()]),
                common::run_ir(f::<Trace>, &vec![a]),
            )
        };
        for (how, out) in [
            ("natively".to_string(), how_native),
            (common::ir_backend().to_string(), ir),
        ] {
            compare(
                &how,
                &values(&out[0]),
                &[n],
                &real,
                &format!("eig_{name}_w"),
                TOL,
            );
            compare(
                &how,
                &values(&out[1]),
                &[n, n],
                &real,
                &format!("eig_{name}_vl"),
                1e-9,
            );
            compare(
                &how,
                &values(&out[2]),
                &[n, n],
                &real,
                &format!("eig_{name}_vr"),
                1e-9,
            );
            if name == "big" {
                compare(&how, &values(&out[3]), &[n], &real, "eig_big_w_only", TOL);
            }
        }
    }
    let m: Array<Native, c128> = input(&d, "m");
    for (how, out) in run!(c128, [m], |x| {
        let (w, vl, vr) = lla::eig(&x[0], true, true, false);
        vec![w, vl.unwrap(), vr.unwrap()]
    }) {
        compare(&how, &values(&out[0]), &[4], &d, "eig_w", TOL);
        compare(&how, &values(&out[1]), &[4, 4], &d, "eig_vl", 1e-9);
        compare(&how, &values(&out[2]), &[4, 4], &d, "eig_vr", 1e-9);
    }
}

/// `schur`, `hessenberg`, `householder_product`, and `ormqr` follow
/// LAPACK's conventions, so they are compared directly (with the signs),
/// except for the phases of the complex Schur vectors.
#[test]
fn schur_and_householder_match_jax() {
    let real: Value = serde_json::from_str(include_str!("data/jax_linalg.json")).unwrap();
    let d = data();
    fn f<B: Backend>(x: Vec<Array<B, f64>>) -> Vec<Array<B, f64>> {
        let (t, z) = lla::schur(&x[0], true);
        let (tb, zb) = lla::schur(&x[1], true);
        let (h, taus) = lla::hessenberg(&x[0]);
        let (refl, rt) = (&x[2], &x[3]);
        vec![
            t,
            z.unwrap(),
            tb,
            zb.unwrap(),
            h,
            taus,
            lla::householder_product(refl, rt),
            lla::ormqr(refl, rt, &x[4], true, false),
            lla::ormqr(refl, rt, &x[4], true, true),
            lla::ormqr(refl, rt, &x[5], false, false),
            lla::ormqr(refl, rt, &x[5], false, true),
        ]
    }
    let names = [
        "m",
        "big",
        "reflectors",
        "reflector_taus",
        "c_left",
        "c_right",
    ];
    let inputs: Vec<Array<Native, f64>> = names.iter().map(|n| input(&real, n)).collect();
    let native = f::<Native>(inputs.clone());
    let ir = common::run_ir(f::<Trace>, &inputs);
    for (how, out) in [
        ("natively".to_string(), native),
        (common::ir_backend().to_string(), ir),
    ] {
        let expected = [
            ("schur_m_t", vec![4, 4]),
            ("schur_m_z", vec![4, 4]),
            ("schur_big_t", vec![7, 7]),
            ("schur_big_z", vec![7, 7]),
            ("hessenberg_m_h", vec![4, 4]),
            ("hessenberg_m_taus", vec![3]),
            ("householder_product", vec![5, 3]),
            ("ormqr_left", vec![5, 2]),
            ("ormqr_left_t", vec![5, 2]),
            ("ormqr_right", vec![2, 5]),
            ("ormqr_right_t", vec![2, 5]),
        ];
        for (o, (name, shape)) in out.iter().zip(expected) {
            compare(&how, &values(o), &shape, &real, name, 1e-9);
        }
    }
    let m: Array<Native, c128> = input(&d, "m");
    for (how, out) in run!(c128, [m], |x| {
        let (t, z) = lla::schur(&x[0], true);
        let (h, taus) = lla::hessenberg(&x[0]);
        vec![t, z.unwrap(), h, taus]
    }) {
        compare(&how, &values(&out[2]), &[4, 4], &d, "hessenberg_h", 1e-9);
        compare(&how, &values(&out[3]), &[3], &d, "hessenberg_taus", 1e-9);
        // LAPACK's complex QR sweeps leave the Schur vectors free up to a
        // phase per column, and our port lands on other phases than
        // OpenBLAS's: compare `Z D` with JAX's `Z` and `D^H T D` with its `T`.
        let p = compare_columns(&how, &values(&out[1]), &[4, 4], &d, "schur_z", 1e-9);
        let t: Vec<Z> = values(&out[0])
            .iter()
            .enumerate()
            .map(|(k, &v)| p[k / 4].conj() * v * p[k % 4])
            .collect();
        compare(&how, &t, &[4, 4], &d, "schur_t", 1e-9);
    }
}

/// `qdwh` against JAX's `lax.linalg.qdwh` (the same iteration): a tall
/// matrix, an ill-conditioned one (with QR steps), and too few iterations.
#[test]
fn qdwh_matches_jax() {
    let d = data();
    let inputs: Vec<Array<Native, c128>> = ["qdwh_tall", "qdwh_ill"]
        .iter()
        .map(|n| input(&d, n))
        .collect();
    for (how, out) in run!(c128, inputs, |x| {
        let mut outs = Vec::new();
        for (a, max_iterations) in [(&x[0], None), (&x[1], None), (&x[1], Some(2))] {
            let (u, h, iters, converged) = lla::qdwh(a, max_iterations, None, None);
            outs.extend([
                u,
                h,
                iters.cast::<c128>().to_array(),
                converged.cast::<c128>().to_array(),
            ]);
        }
        outs
    }) {
        for (k, (name, n)) in [("tall", 5), ("ill", 4), ("few", 4)].iter().enumerate() {
            let m = if *name == "tall" { 3 } else { 4 };
            let shapes: [&[usize]; 4] = [&[*n, m], &[m, m], &[], &[]];
            for (j, (part, shape)) in ["u", "h", "iters", "converged"]
                .iter()
                .zip(shapes)
                .enumerate()
            {
                let entry = format!("qdwh_{name}_{part}");
                // The polar factor of the ill-conditioned matrix (condition
                // number about 1e9) is only that accurate.
                let tol = if *name == "tall" { TOL } else { 1e-6 };
                compare(&how, &values(&out[4 * k + j]), shape, &d, &entry, tol);
            }
        }
    }
}

/// `qdwh` of a padded matrix (`dynamic_shape`) against JAX.
#[test]
fn padded_qdwh_matches_jax() {
    let d = data();
    let padded: Array<Native, c128> = input(&d, "qdwh_padded");
    for (how, out) in run!(c128, [padded], |x| {
        let shape = Some((I32::new(4), I32::new(3)));
        let (u, h, iters, converged) = lla::qdwh(&x[0], None, None, shape);
        vec![
            u,
            h,
            iters.cast::<c128>().to_array(),
            converged.cast::<c128>().to_array(),
        ]
    }) {
        compare(&how, &values(&out[0]), &[6, 5], &d, "qdwh_padded_u", TOL);
        compare(&how, &values(&out[1]), &[5, 5], &d, "qdwh_padded_h", TOL);
        compare(&how, &values(&out[2]), &[], &d, "qdwh_padded_iters", TOL);
        compare(
            &how,
            &values(&out[3]),
            &[],
            &d,
            "qdwh_padded_converged",
            TOL,
        );
    }
}

/// `tridiagonal` against JAX (LAPACK's `sytrd` or `hetrd`) on a matrix
/// that is not Hermitian, of which it reads one triangle.
#[test]
fn tridiagonal_forms_match_jax() {
    let d = data();
    let a: Array<Native, c128> = input(&d, "trd_input");
    for (how, out) in run!(c128, [a], |x| {
        let mut outs = Vec::new();
        for lower in [true, false] {
            let (a, d, e, taus) = lla::tridiagonal(&x[0], lower);
            outs.extend([a, d.cast(), e.cast(), taus]);
        }
        outs
    }) {
        for (k, suffix) in ["lower", "upper"].iter().enumerate() {
            let shapes: [&[usize]; 4] = [&[5, 5], &[5], &[4], &[4]];
            for (j, (name, shape)) in ["a", "d", "e", "taus"].iter().zip(shapes).enumerate() {
                let name = format!("trd_{suffix}_{name}");
                compare(&how, &values(&out[4 * k + j]), shape, &d, &name, TOL);
            }
        }
    }
}

/// `tridiagonal_solve` against JAX (LAPACK's `gtsv`, and jaxlib's perturbed
/// elimination with `perturb_singular`), including a batch and a singular
/// system (NaNs without `perturb_singular`).
#[test]
fn tridiagonal_solves_match_jax() {
    let d = data();
    let names = |prefix: &str| -> Vec<String> {
        ["dl", "d", "du", "b"]
            .iter()
            .map(|s| format!("{prefix}_{s}"))
            .collect()
    };
    for (prefix, shape, tol) in [
        ("td", vec![5, 2], TOL),
        ("td_batch", vec![2, 3, 1], TOL),
        ("td_singular", vec![3, 1], 1e-6),
    ] {
        let inputs: Vec<Array<Native, c128>> = names(prefix).iter().map(|n| input(&d, n)).collect();
        for (how, out) in run!(c128, inputs, |x| {
            vec![
                lla::tridiagonal_solve(&x[0], &x[1], &x[2], &x[3], false),
                lla::tridiagonal_solve(&x[0], &x[1], &x[2], &x[3], true),
            ]
        }) {
            compare(
                &how,
                &values(&out[0]),
                &shape,
                &d,
                &format!("{prefix}_x"),
                tol,
            );
            if prefix != "td_batch" {
                let name = format!("{prefix}_x_perturbed");
                compare(&how, &values(&out[1]), &shape, &d, &name, tol);
            }
        }
    }
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn complex_programs_match_jax_with_xla() {
    common::with_xla(|| {
        complex_factorizations_match_jax();
        complex_triangular_solves_match_jax();
        complex_eigh_and_svd_match_jax_up_to_phases();
        eig_matches_jax();
        schur_and_householder_match_jax();
        qdwh_matches_jax();
        padded_qdwh_matches_jax();
        tridiagonal_forms_match_jax();
        tridiagonal_solves_match_jax();
    });
}
