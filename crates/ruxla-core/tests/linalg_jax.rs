//! `lax::linalg` and `jnp::linalg` match JAX within rounding, natively and
//! as IR run by the interpreter (or by XLA, with `--ignored`).
//!
//! The algorithms differ from LAPACK's (Jacobi rotations for `eigh` and
//! `svd`), so results are compared with a tolerance; eigenvectors and
//! singular vectors, whose signs LAPACK leaves to its algorithm, are
//! compared after aligning their signs. The reference data was generated
//! with JAX by `python/tools/gen_linalg_testvectors.py`.

mod common;

use ruxla_core::jnp::linalg::{self as la, NormAxes, NormOrd, QrMode};
use ruxla_core::lax::linalg::{self as lla, TriangularSolveOptions};
use ruxla_core::{Array, Backend, I32, LinalgFloat, Native, Trace};
use serde_json::Value;

fn data() -> Value {
    serde_json::from_str(include_str!("data/jax_linalg.json")).unwrap()
}

/// The shape and values (as `f64`s) of an entry.
fn entry(d: &Value, name: &str) -> (Vec<usize>, Vec<f64>) {
    let e = &d[name];
    assert!(!e.is_null(), "no entry {name}");
    let shape = e["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let bits = e["bits"].as_array().unwrap().iter();
    let values = match e["dtype"].as_str().unwrap() {
        "float64" => bits.map(|v| f64::from_bits(v.as_u64().unwrap())).collect(),
        "float32" => bits
            .map(|v| f64::from(f32::from_bits(v.as_u64().unwrap() as u32)))
            .collect(),
        _ => bits.map(|v| v.as_i64().unwrap() as f64).collect(),
    };
    (shape, values)
}

fn input<T: LinalgFloat>(d: &Value, name: &str) -> Array<Native, T> {
    let (shape, values) = entry(d, name);
    Array::from_vec(
        values
            .iter()
            .map(|&v| ruxla_kernels::cast::<f64, T>(v))
            .collect(),
        shape,
    )
}

fn values<T: LinalgFloat>(x: &Array<Native, T>) -> Vec<f64> {
    x.to_vec()
        .into_iter()
        .map(ruxla_kernels::cast::<T, f64>)
        .collect()
}

/// Compares `got` with the entry `name` within `tol` (relative to the
/// largest magnitude of the entry, absolute below it).
#[track_caller]
fn compare(what: &str, got: &[f64], shape: &[usize], d: &Value, name: &str, tol: f64) {
    let (eshape, expected) = entry(d, name);
    assert_eq!(shape, eshape.as_slice(), "{what}: shape of {name}");
    let scale = expected
        .iter()
        .filter(|v| v.is_finite())
        .fold(1.0f64, |m, v| m.max(v.abs()));
    for (i, (a, e)) in got.iter().zip(&expected).enumerate() {
        let ok = (a.is_nan() && e.is_nan()) || a == e || (a - e).abs() <= tol * scale;
        assert!(
            ok,
            "{what}: {name}[{i}] = {a}, JAX gives {e}\n{got:?}\n{expected:?}"
        );
    }
}

/// `got` with the sign of each column (or row, with `rows`) of each matrix
/// of shape `[.., r, c]` flipped to agree with `expected` at its component
/// of largest magnitude; only the first `count` columns (rows).
fn align(got: &[f64], expected: &[f64], shape: &[usize], rows: bool, count: usize) -> Vec<f64> {
    let n = shape.len();
    let (r, c) = (shape[n - 2], shape[n - 1]);
    let mut out = got.to_vec();
    for b in 0..got.len() / (r * c).max(1) {
        let base = b * r * c;
        for v in 0..count {
            let len = if rows { c } else { r };
            let at = |k: usize| {
                if rows {
                    base + v * c + k
                } else {
                    base + k * c + v
                }
            };
            let k = (0..len)
                .max_by(|&i, &j| expected[at(i)].abs().total_cmp(&expected[at(j)].abs()))
                .unwrap();
            if (out[at(k)] < 0.0) != (expected[at(k)] < 0.0) {
                for k in 0..len {
                    out[at(k)] = -out[at(k)];
                }
            }
        }
    }
    out
}

/// The first vectors of matrices: columns or rows.
#[derive(Clone, Copy)]
enum Vectors {
    Columns(usize),
    Rows(usize),
}

/// Compares vectors (the first columns or rows) up to their signs.
#[track_caller]
fn compare_vectors(
    what: &str,
    got: &[f64],
    shape: &[usize],
    d: &Value,
    name: &str,
    vectors: Vectors,
    tol: f64,
) {
    let (rows, count) = match vectors {
        Vectors::Columns(n) => (false, n),
        Vectors::Rows(n) => (true, n),
    };
    let (_, expected) = entry(d, name);
    let aligned = align(got, &expected, shape, rows, count);
    let n = shape.len();
    let (r, c) = (shape[n - 2], shape[n - 1]);
    // Only the vectors that are determined.
    let keep: Vec<usize> = (0..got.len())
        .filter(|&i| {
            let (row, col) = ((i % (r * c)) / c, i % c);
            if rows { row < count } else { col < count }
        })
        .collect();
    let pick = |v: &[f64]| keep.iter().map(|&i| v[i]).collect::<Vec<f64>>();
    let scale = 1.0;
    for (a, e) in pick(&aligned).iter().zip(pick(&expected)) {
        assert!(
            (a - e).abs() <= tol * scale,
            "{what}: {name}: {a} vs {e}\n{aligned:?}\n{expected:?}"
        );
    }
}

/// A program of the tests, on a backend.
type Program<B, T> = fn(Vec<Array<B, T>>) -> Vec<Array<B, T>>;

/// Runs `f` natively and as IR, returning both results.
fn both<T: LinalgFloat>(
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
fn decompositions_match_jax() {
    let d = data();
    let m: Array<Native, f64> = input(&d, "m");
    let spd: Array<Native, f64> = input(&d, "spd");
    let tall: Array<Native, f64> = input(&d, "tall");
    let wide: Array<Native, f64> = input(&d, "wide");
    let not_pd: Array<Native, f64> = input(&d, "not_pd");

    for (how, out) in run!(f64, [spd.clone(), not_pd], |x| vec![
        la::cholesky(&x[0]),
        la::cholesky(&x[1]),
    ]) {
        compare(&how, &values(&out[0]), &[4, 4], &d, "cholesky_spd", TOL);
        compare(&how, &values(&out[1]), &[2, 2], &d, "cholesky_not_pd", TOL);
    }
    let batch: Array<Native, f32> = input(&d, "spd_batch");
    for (how, out) in run!(f32, [batch], |x| vec![la::cholesky(&x[0])]) {
        compare(
            &how,
            &values(&out[0]),
            &[2, 3, 3],
            &d,
            "cholesky_spd_batch",
            1e-5,
        );
    }

    for (how, out) in run!(f64, [m.clone(), tall.clone(), wide.clone()], |x| {
        let mut out = Vec::new();
        for a in &x {
            let (lu, pivots, perm) = lla::lu(a);
            out.extend([lu, pivots.cast(), perm.cast()]);
        }
        out
    }) {
        for (i, (name, shape)) in [("lu_m", [4, 4]), ("lu_tall", [5, 3]), ("lu_wide", [3, 5])]
            .iter()
            .enumerate()
        {
            compare(&how, &values(&out[3 * i]), shape, &d, name, TOL);
            let k = shape[0].min(shape[1]);
            compare(
                &how,
                &values(&out[3 * i + 1]),
                &[k],
                &d,
                &format!("{name}_pivots"),
                0.0,
            );
            let m = shape[0];
            compare(
                &how,
                &values(&out[3 * i + 2]),
                &[m],
                &d,
                &format!("{name}_perm"),
                0.0,
            );
        }
    }

    // QR follows LAPACK's signs, so it is compared directly.
    for (how, out) in run!(f64, [tall.clone(), wide.clone()], |x| {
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

    // QR with column pivoting: the pivots of LAPACK's `geqp3`, exactly.
    let deficient: Array<Native, f64> = input(&d, "deficient");
    for (how, out) in run!(f64, [tall.clone(), wide.clone(), deficient], |x| {
        let mut out = Vec::new();
        for (a, full) in [(&x[0], false), (&x[1], true), (&x[2], false)] {
            let (q, r, p) = lla::qr_pivoting(a, full);
            out.extend([q, r, p.cast()]);
        }
        out
    }) {
        for (i, (name, q, r, n)) in [
            ("qrp_tall", [5, 3], [3, 3], 3),
            ("qrp_wide", [3, 3], [3, 5], 5),
            ("qrp_deficient", [5, 4], [4, 4], 4),
        ]
        .into_iter()
        .enumerate()
        {
            compare(
                &how,
                &values(&out[3 * i]),
                &q,
                &d,
                &format!("{name}_q"),
                TOL,
            );
            compare(
                &how,
                &values(&out[3 * i + 1]),
                &r,
                &d,
                &format!("{name}_r"),
                TOL,
            );
            compare(
                &how,
                &values(&out[3 * i + 2]),
                &[n],
                &d,
                &format!("{name}_p"),
                0.0,
            );
        }
    }

    let sym: Array<Native, f64> = input(&d, "sym");
    for (how, out) in run!(f64, [spd.clone(), sym], |x| {
        let (w, v) = la::eigh(&x[0]);
        vec![w, v, la::eigvalsh(&x[1])]
    }) {
        compare(&how, &values(&out[0]), &[4], &d, "eigh_spd_w", TOL);
        compare_vectors(
            &how,
            &values(&out[1]),
            &[4, 4],
            &d,
            "eigh_spd_v",
            Vectors::Columns(4),
            1e-9,
        );
        compare(&how, &values(&out[2]), &[4], &d, "eigvalsh_sym", TOL);
    }
    let batch: Array<Native, f32> = input(&d, "spd_batch");
    for (how, out) in run!(f32, [batch], |x| {
        let (w, v) = la::eigh(&x[0]);
        vec![w, v]
    }) {
        compare(&how, &values(&out[0]), &[2, 3], &d, "eigh_batch_w", 1e-5);
        compare_vectors(
            &how,
            &values(&out[1]),
            &[2, 3, 3],
            &d,
            "eigh_batch_v",
            Vectors::Columns(3),
            1e-4,
        );
    }

    for (how, out) in run!(f64, [tall, wide, m], |x| {
        let (u, s, vt) = la::svd(&x[0], false);
        let (uw, sw, vtw) = la::svd(&x[1], true);
        vec![u, s, vt, uw, sw, vtw, la::svdvals(&x[2])]
    }) {
        compare_vectors(
            &how,
            &values(&out[0]),
            &[5, 3],
            &d,
            "svd_tall_u",
            Vectors::Columns(3),
            1e-9,
        );
        compare(&how, &values(&out[1]), &[3], &d, "svd_tall_s", TOL);
        compare_vectors(
            &how,
            &values(&out[2]),
            &[3, 3],
            &d,
            "svd_tall_vt",
            Vectors::Rows(3),
            1e-9,
        );
        compare_vectors(
            &how,
            &values(&out[3]),
            &[3, 3],
            &d,
            "svd_wide_full_u",
            Vectors::Columns(3),
            1e-9,
        );
        compare(&how, &values(&out[4]), &[3], &d, "svd_wide_s", TOL);
        // The last two rows of the full `vt` are any basis of the null
        // space; only the first three are determined.
        compare_vectors(
            &how,
            &values(&out[5]),
            &[5, 5],
            &d,
            "svd_wide_full_vt",
            Vectors::Rows(3),
            1e-9,
        );
        compare(&how, &values(&out[6]), &[4], &d, "svdvals_m", TOL);
    }
}

#[test]
fn triangular_solves_match_jax() {
    let d = data();
    let tri: Array<Native, f64> = input(&d, "tri");
    let rhs: Array<Native, f64> = input(&d, "rhs");
    let rhs_right: Array<Native, f64> = input(&d, "rhs_right");
    for (how, out) in run!(f64, [tri, rhs, rhs_right], |x| {
        let o = |left_side, lower, transpose_a, unit_diagonal| TriangularSolveOptions {
            left_side,
            lower,
            transpose_a,
            conjugate_a: false,
            unit_diagonal,
        };
        vec![
            lla::triangular_solve(&x[0], &x[1], o(true, true, false, false)),
            lla::triangular_solve(&x[0], &x[1], o(true, true, true, true)),
            lla::triangular_solve(&x[0], &x[2], o(false, false, false, false)),
            lla::triangular_solve(&x[0], &x[2], o(false, true, true, false)),
        ]
    }) {
        compare(&how, &values(&out[0]), &[4, 3], &d, "ts_left_lower", TOL);
        compare(
            &how,
            &values(&out[1]),
            &[4, 3],
            &d,
            "ts_left_lower_trans_unit",
            TOL,
        );
        compare(&how, &values(&out[2]), &[3, 4], &d, "ts_right_upper", TOL);
        compare(
            &how,
            &values(&out[3]),
            &[3, 4],
            &d,
            "ts_right_lower_trans",
            TOL,
        );
    }
}

#[test]
fn solves_and_determinants_match_jax() {
    let d = data();
    let m: Array<Native, f64> = input(&d, "m");
    let b_vec: Array<Native, f64> = input(&d, "b_vec");
    let b_mat: Array<Native, f64> = input(&d, "b_mat");
    let m_batch: Array<Native, f64> = input(&d, "m_batch");
    for (how, out) in run!(f64, [m, b_vec, b_mat, m_batch], |x| {
        let first = ruxla_core::lax::index_in_dim(&x[3], 0, 0, false);
        let (sign, logdet) = la::slogdet(&x[0]);
        vec![
            la::solve(&x[0], &x[1]),
            la::solve(&x[0], &x[2]),
            la::solve(&x[3], &first),
            la::inv(&x[0]),
            la::det(&x[0]),
            la::det(&x[3]),
            sign,
            logdet,
        ]
    }) {
        compare(&how, &values(&out[0]), &[4], &d, "solve_vec", TOL);
        compare(&how, &values(&out[1]), &[4, 2], &d, "solve_mat", TOL);
        compare(&how, &values(&out[2]), &[2, 3, 3], &d, "solve_batch", TOL);
        compare(&how, &values(&out[3]), &[4, 4], &d, "inv_m", TOL);
        compare(&how, &values(&out[4]), &[], &d, "det_m", TOL);
        compare(&how, &values(&out[5]), &[2], &d, "det_batch", TOL);
        compare(&how, &values(&out[6]), &[], &d, "slogdet_m_sign", 0.0);
        compare(&how, &values(&out[7]), &[], &d, "slogdet_m_logdet", TOL);
    }
}

#[test]
fn norms_match_jax() {
    let d = data();
    let vec: Array<Native, f64> = input(&d, "vec");
    let m: Array<Native, f64> = input(&d, "m");
    let tall: Array<Native, f64> = input(&d, "tall");
    let m_batch: Array<Native, f64> = input(&d, "m_batch");
    for (how, out) in run!(f64, [vec, m, tall, m_batch], |x| {
        let all = |a: &Array<B, f64>, ord| la::norm(a, ord, NormAxes::All, false);
        vec![
            all(&x[0], NormOrd::Default),
            all(&x[0], NormOrd::Inf),
            all(&x[0], NormOrd::NegInf),
            all(&x[0], NormOrd::P(0.0)),
            all(&x[0], NormOrd::P(1.0)),
            all(&x[0], NormOrd::P(3.0)),
            all(&x[1], NormOrd::Default),
            all(&x[1], NormOrd::P(1.0)),
            all(&x[1], NormOrd::P(-1.0)),
            all(&x[1], NormOrd::Inf),
            all(&x[1], NormOrd::NegInf),
            all(&x[1], NormOrd::P(2.0)),
            all(&x[1], NormOrd::P(-2.0)),
            all(&x[1], NormOrd::Nuc),
            la::norm(&x[2], NormOrd::Default, NormAxes::Vector(1), false),
            la::norm(&x[3], NormOrd::P(1.0), NormAxes::Matrix(1, 2), true),
        ]
    }) {
        let names = [
            "norm_vec",
            "norm_vec_inf",
            "norm_vec_neg_inf",
            "norm_vec_0",
            "norm_vec_1",
            "norm_vec_3",
            "norm_m_fro",
            "norm_m_1",
            "norm_m_neg_1",
            "norm_m_inf",
            "norm_m_neg_inf",
            "norm_m_2",
            "norm_m_neg_2",
            "norm_m_nuc",
        ];
        for (i, name) in names.iter().enumerate() {
            compare(&how, &values(&out[i]), &[], &d, name, TOL);
        }
        compare(&how, &values(&out[14]), &[5], &d, "norm_tall_rows", TOL);
        compare(
            &how,
            &values(&out[15]),
            &[2, 1, 1],
            &d,
            "norm_batch_keepdims",
            TOL,
        );
    }
}

/// `cholesky_update` and `symmetric_product` against JAX (its Givens
/// rotations and `alpha a a^T + beta c`).
#[test]
fn products_match_jax() {
    let d = data();
    let names = ["cu_r", "cu_w", "sp_a", "sp_c"];
    let inputs: Vec<Array<Native, f64>> = names.iter().map(|n| input(&d, n)).collect();
    for (how, out) in run!(f64, inputs, |x| {
        vec![
            lla::cholesky_update(&x[0], &x[1]),
            lla::symmetric_product(&x[2], &x[3], 2.0, -0.5, false),
            lla::symmetric_product(&x[2], &x[3], 1.0, 1.0, true),
        ]
    }) {
        compare(&how, &values(&out[0]), &[4, 4], &d, "cu_out", TOL);
        compare(&how, &values(&out[1]), &[2, 3, 3], &d, "sp_out", TOL);
        compare(&how, &values(&out[2]), &[2, 3, 3], &d, "sp_sym", TOL);
    }
}

/// `qdwh` against JAX's `lax.linalg.qdwh` (the same iteration): a tall
/// matrix, an ill-conditioned one (with QR steps), and too few iterations.
#[test]
fn qdwh_matches_jax() {
    let d = data();
    let inputs: Vec<Array<Native, f64>> = ["qdwh_tall", "qdwh_ill"]
        .iter()
        .map(|n| input(&d, n))
        .collect();
    for (how, out) in run!(f64, inputs, |x| {
        let mut outs = Vec::new();
        for (a, max_iterations) in [(&x[0], None), (&x[1], None), (&x[1], Some(2))] {
            let (u, h, iters, converged) = lla::qdwh(a, max_iterations, None, None);
            outs.extend([
                u,
                h,
                iters.cast::<f64>().to_array(),
                converged.cast::<f64>().to_array(),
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
    let padded: Array<Native, f64> = input(&d, "qdwh_padded");
    for (how, out) in run!(f64, [padded], |x| {
        let shape = Some((I32::new(4), I32::new(3)));
        let (u, h, iters, converged) = lla::qdwh(&x[0], None, None, shape);
        vec![
            u,
            h,
            iters.cast::<f64>().to_array(),
            converged.cast::<f64>().to_array(),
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
    let a: Array<Native, f64> = input(&d, "trd_input");
    for (how, out) in run!(f64, [a], |x| {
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
        let inputs: Vec<Array<Native, f64>> = names(prefix).iter().map(|n| input(&d, n)).collect();
        for (how, out) in run!(f64, inputs, |x| {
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
fn traced_programs_match_jax_with_xla() {
    common::with_xla(|| {
        decompositions_match_jax();
        triangular_solves_match_jax();
        solves_and_determinants_match_jax();
        norms_match_jax();
        products_match_jax();
        qdwh_matches_jax();
        padded_qdwh_matches_jax();
        tridiagonal_forms_match_jax();
        tridiagonal_solves_match_jax();
    });
}
