//! The OpInfo declarations of the linear algebra primitives.
//!
//! The samples are well-conditioned matrices built from random ones:
//! `B B^H + n I` for Cholesky, triangles with large diagonals for the
//! solves, Hermitian (symmetric) matrices with distinct eigenvalues for
//! `eigh`, and random matrices (with distinct singular values) elsewhere,
//! so that the derivatives exist and finite differences approximate them.
//! Samples whose derivatives do not exist are named `edge`. Every primitive
//! takes `f32`, `f64`, `c64`, and `c128`.
//!
//! XLA runs ruxla's own handlers of these primitives (the kernels of the
//! interpreter), so it agrees with the interpreter up to the rounding of
//! the operations around the custom calls.

use ruxla_ir::{DType, EighImplementation, HostArray, Params, SvdAlgorithm, Value};
use ruxla_kernels::c128;
use ruxla_prims as p;

use crate::opinfo::{OpInfo, Sample};
use crate::rng::{Domain, Rng, from_values};

const LINALG: [DType; 4] = [DType::F32, DType::F64, DType::C64, DType::C128];

/// The type in which the samples are built (`f64`, or `c128` for complex
/// types).
fn wide(d: DType) -> DType {
    if d.is_complex() {
        DType::C128
    } else {
        DType::F64
    }
}

/// A batch of matrices of random values (with real and imaginary parts in
/// `[-3, 3]`).
fn random(rng: &mut Rng, batch: &[usize], m: usize, n: usize, d: DType) -> HostArray {
    let mut shape = batch.to_vec();
    shape.extend([m, n]);
    rng.array(shape, d, Domain::Any)
}

/// The values of a batch of matrices as `c128`s.
fn values(x: &HostArray) -> Vec<c128> {
    x.convert(DType::C128).to_vec::<c128>().expect("c128")
}

fn from_c128(v: &[c128], shape: Vec<usize>, d: DType) -> HostArray {
    let values: Vec<Value> = v.iter().map(|x| Value::Complex(x.re, x.im)).collect();
    from_values(&values, shape, d)
}

fn from_f64(v: &[f64], shape: Vec<usize>, d: DType) -> HostArray {
    let values: Vec<Value> = v.iter().map(|&x| Value::Float(x)).collect();
    from_values(&values, shape, d)
}

fn z(re: f64) -> c128 {
    c128::new(re, 0.0)
}

/// Hermitian (symmetric) positive definite matrices: `B B^H / n + I`.
fn spd(rng: &mut Rng, batch: &[usize], n: usize, d: DType) -> HostArray {
    let b = values(&random(rng, batch, n, n, wide(d)));
    let count: usize = batch.iter().product();
    let mut out = vec![z(0.0); count * n * n];
    for k in 0..count {
        let m = &b[k * n * n..(k + 1) * n * n];
        for i in 0..n {
            for j in 0..n {
                let mut dot = z(0.0);
                for l in 0..n {
                    dot = dot + m[i * n + l] * m[j * n + l].conj();
                }
                let scale = z(1.0 / n as f64);
                out[k * n * n + i * n + j] = dot * scale + z(if i == j { 1.0 } else { 0.0 });
            }
        }
    }
    let mut shape = batch.to_vec();
    shape.extend([n, n]);
    from_c128(&out, shape, d)
}

/// Hermitian (symmetric) matrices `(B + B^H) / 2`.
fn symmetric(rng: &mut Rng, batch: &[usize], n: usize, d: DType) -> HostArray {
    let b = values(&random(rng, batch, n, n, wide(d)));
    let count: usize = batch.iter().product();
    let mut out = vec![z(0.0); count * n * n];
    for k in 0..count {
        for i in 0..n {
            for j in 0..n {
                let o = k * n * n;
                out[o + i * n + j] = (b[o + i * n + j] + b[o + j * n + i].conj()) * z(0.5);
            }
        }
    }
    let mut shape = batch.to_vec();
    shape.extend([n, n]);
    from_c128(&out, shape, d)
}

/// Matrices whose diagonal is pushed away from zero (by `n + 3` with the
/// sign of its real part), so that their triangles are well conditioned.
fn diagonally_dominant(rng: &mut Rng, batch: &[usize], n: usize, d: DType) -> HostArray {
    let mut v = values(&random(rng, batch, n, n, wide(d)));
    let count: usize = batch.iter().product();
    for k in 0..count {
        for i in 0..n {
            let x = &mut v[k * n * n + i * n + i];
            x.re += (n as f64 + 3.0).copysign(x.re);
        }
    }
    let mut shape = batch.to_vec();
    shape.extend([n, n]);
    from_c128(&v, shape, d)
}

/// Returns the OpInfo declarations of the linear algebra primitives.
pub(crate) fn linalg() -> Vec<OpInfo> {
    vec![
        cholesky(),
        triangular_solve(),
        lu(),
        lu_pivots_to_permutation(),
        qr(),
        eigh(),
        svd(),
        eig(),
        schur(),
        hessenberg(),
        householder_product(),
        ormqr(),
        tridiagonal(),
        tridiagonal_solve(),
        cholesky_update(),
        symmetric_product(),
    ]
}

/// The tolerance against XLA for floats, which fuses and reorders the
/// arithmetic around the custom calls.
const XLA_RTOL: f64 = 1e-5;

fn cholesky() -> OpInfo {
    OpInfo::new(p::CHOLESKY, &LINALG, |rng, d| {
        let none = || Params::None;
        let textbook = from_f64(
            &[4.0, 12.0, -16.0, 12.0, 37.0, -43.0, -16.0, -43.0, 98.0],
            vec![3, 3],
            d,
        );
        let expected = from_f64(
            &[2.0, 12.0, -16.0, 6.0, 1.0, -43.0, -8.0, 5.0, 3.0],
            vec![3, 3],
            d,
        );
        vec![
            Sample::new("3 x 3", none(), vec![spd(rng, &[], 3, d)]),
            Sample::new("1 x 1", none(), vec![spd(rng, &[], 1, d)]),
            Sample::new("batch", none(), vec![spd(rng, &[2], 4, d)]),
            Sample::new("two batch dims", none(), vec![spd(rng, &[2, 1], 2, d)]),
            Sample::new("empty", none(), vec![spd(rng, &[], 0, d)]),
            Sample::new("empty batch", none(), vec![spd(rng, &[0], 2, d)]),
            Sample::new("textbook", none(), vec![textbook]).expect(vec![expected]),
            Sample::new(
                "edge: not positive definite",
                none(),
                vec![from_f64(&[1.0, 2.0, 2.0, 1.0], vec![2, 2], d)],
            ),
        ]
    })
    .xla_tolerance(XLA_RTOL, XLA_RTOL)
}

fn triangular_solve() -> OpInfo {
    OpInfo::new(p::TRIANGULAR_SOLVE, &LINALG, |rng, d| {
        let mut samples = Vec::new();
        for left_side in [true, false] {
            for lower in [true, false] {
                for (transpose_a, conjugate_a) in [(false, false), (true, false), (false, true), (true, true)] {
                    if conjugate_a && !d.is_complex() {
                        continue;
                    }
                    for unit_diagonal in [false, true] {
                        let params = Params::TriangularSolve {
                            left_side,
                            lower,
                            transpose_a,
                            conjugate_a,
                            unit_diagonal,
                        };
                        let a = diagonally_dominant(rng, &[], 3, d);
                        let b = if left_side {
                            random(rng, &[], 3, 2, d)
                        } else {
                            random(rng, &[], 2, 3, d)
                        };
                        let name = format!(
                            "left {left_side} lower {lower} transpose {transpose_a}{} unit {unit_diagonal}",
                            if conjugate_a { " conjugate" } else { "" }
                        );
                        samples.push(Sample::new(name, params, vec![a, b]));
                    }
                }
            }
        }
        let p = |left_side: bool| Params::TriangularSolve {
            left_side,
            lower: true,
            transpose_a: false,
            conjugate_a: false,
            unit_diagonal: false,
        };
        samples.push(Sample::new(
            "batch, left",
            p(true),
            vec![
                diagonally_dominant(rng, &[2], 3, d),
                random(rng, &[2], 3, 4, d),
            ],
        ));
        samples.push(Sample::new(
            "batch, right",
            p(false),
            vec![
                diagonally_dominant(rng, &[2], 3, d),
                random(rng, &[2], 1, 3, d),
            ],
        ));
        samples.push(Sample::new(
            "no right-hand sides",
            p(true),
            vec![diagonally_dominant(rng, &[], 3, d), random(rng, &[], 3, 0, d)],
        ));
        samples.push(Sample::new(
            "empty",
            p(false),
            vec![diagonally_dominant(rng, &[], 0, d), random(rng, &[], 2, 0, d)],
        ));
        samples
    })
    .xla_tolerance(XLA_RTOL, XLA_RTOL)
}

fn lu() -> OpInfo {
    OpInfo::new(p::LU, &LINALG, |rng, d| {
        let none = || Params::None;
        vec![
            Sample::new("3 x 3", none(), vec![random(rng, &[], 3, 3, d)]),
            Sample::new("tall", none(), vec![random(rng, &[], 4, 3, d)]),
            Sample::new("wide", none(), vec![random(rng, &[], 2, 4, d)]),
            Sample::new("batch", none(), vec![random(rng, &[2], 3, 3, d)]),
            Sample::new("empty", none(), vec![random(rng, &[], 0, 0, d)]),
            Sample::new("no columns", none(), vec![random(rng, &[], 3, 0, d)]),
            Sample::new(
                "edge: singular",
                none(),
                vec![from_f64(&[1.0, 2.0, 2.0, 4.0], vec![2, 2], d)],
            ),
            Sample::new(
                "edge: ties and zeros",
                none(),
                vec![from_f64(
                    &[0.0, 1.0, 2.0, 0.0, 1.0, 2.0, -2.0, 0.0, 1.0],
                    vec![3, 3],
                    d,
                )],
            ),
        ]
    })
    .xla_tolerance(XLA_RTOL, XLA_RTOL)
}

fn lu_pivots_to_permutation() -> OpInfo {
    OpInfo::new(p::LU_PIVOTS_TO_PERMUTATION, &[DType::I32], |rng, d| {
        if d != DType::I32 {
            return Vec::new();
        }
        // Pivot i in [i, size), as LU gives.
        let mut pivots = |batch: usize, k: usize, size: usize| {
            let v: Vec<i32> = (0..batch * k)
                .map(|j| rng.int((j % k) as i64, size as i64 - 1) as i32)
                .collect();
            let shape = if batch == 1 { vec![k] } else { vec![batch, k] };
            HostArray::from_vec(v, shape)
        };
        let size = |permutation_size| Params::LuPivotsToPermutation { permutation_size };
        vec![
            Sample::new("square", size(4), vec![pivots(1, 4, 4)]),
            Sample::new("larger", size(6), vec![pivots(1, 3, 6)]),
            Sample::new("batch", size(5), vec![pivots(2, 3, 5)]),
            Sample::new(
                "no pivots",
                size(3),
                vec![HostArray::from_vec(Vec::<i32>::new(), [0])],
            ),
            Sample::new(
                "edge: out of range",
                size(4),
                vec![HostArray::from_vec(vec![-1, 7, 3], [3])],
            ),
        ]
    })
}

fn qr() -> OpInfo {
    OpInfo::new(p::QR, &LINALG, |rng, d| {
        let mut samples = Vec::new();
        for pivoting in [false, true] {
            for full_matrices in [false, true] {
                let params = Params::Qr {
                    full_matrices,
                    pivoting,
                };
                for (name, batch, m, n) in [
                    ("tall", &[][..], 4, 3),
                    ("wide", &[], 3, 4),
                    ("square", &[], 3, 3),
                    ("batch", &[2], 3, 2),
                    ("no columns", &[], 3, 0),
                    ("no rows", &[], 0, 2),
                ] {
                    let p = if pivoting { ", pivoting" } else { "" };
                    samples.push(Sample::new(
                        format!("{name}, full {full_matrices}{p}"),
                        params.clone(),
                        vec![random(rng, batch, m, n, d)],
                    ));
                }
            }
        }
        // A repeated column (rank deficient), where the pivoting reveals
        // the rank and the derivatives do not exist.
        let mut v = values(&random(rng, &[], 4, 3, wide(d)));
        for i in 0..4 {
            v[i * 3 + 2] = v[i * 3];
        }
        samples.push(Sample::new(
            "edge: rank deficient, pivoting",
            Params::Qr {
                full_matrices: false,
                pivoting: true,
            },
            vec![from_c128(&v, vec![4, 3], d)],
        ));
        samples
    })
    .xla_tolerance(XLA_RTOL, XLA_RTOL)
}

fn eigh() -> OpInfo {
    OpInfo::new(p::EIGH, &LINALG, |rng, d| {
        let params = |lower| Params::Eigh {
            lower,
            sort_eigenvalues: true,
            subset_by_index: None,
            algorithm: None,
        };
        // Hermitian in the upper triangle, other values in the lower.
        let upper_only = {
            let s = values(&symmetric(rng, &[], 4, wide(d)));
            let r = values(&random(rng, &[], 4, 4, wide(d)));
            let v: Vec<c128> = (0..16)
                .map(|i| if i / 4 > i % 4 { r[i] } else { s[i] })
                .collect();
            from_c128(&v, vec![4, 4], d)
        };
        vec![
            Sample::new("4 x 4", params(true), vec![symmetric(rng, &[], 4, d)]),
            Sample::new("upper triangle", params(false), vec![upper_only]),
            Sample::new("batch", params(true), vec![symmetric(rng, &[2], 3, d)]),
            Sample::new("1 x 1", params(true), vec![symmetric(rng, &[], 1, d)]),
            Sample::new("empty", params(true), vec![symmetric(rng, &[], 0, d)]),
            Sample::new(
                "jacobi",
                Params::Eigh {
                    lower: true,
                    sort_eigenvalues: true,
                    subset_by_index: None,
                    algorithm: Some(EighImplementation::Jacobi),
                },
                vec![symmetric(rng, &[2], 4, d)],
            ),
            Sample::new(
                "subset",
                Params::Eigh {
                    lower: true,
                    sort_eigenvalues: true,
                    subset_by_index: Some((1, 3)),
                    algorithm: None,
                },
                vec![symmetric(rng, &[2], 4, d)],
            ),
            Sample::new(
                "edge: NaN",
                params(true),
                vec![from_f64(&[1.0, f64::NAN, f64::NAN, 2.0], vec![2, 2], d)],
            ),
        ]
    })
    .xla_tolerance(XLA_RTOL, XLA_RTOL)
}

fn svd() -> OpInfo {
    OpInfo::new(p::SVD, &LINALG, |rng, d| {
        let mut samples = Vec::new();
        for (full_matrices, compute_uv) in [(false, true), (true, true), (false, false)] {
            let params = Params::Svd {
                full_matrices,
                compute_uv,
                subset_by_index: None,
                algorithm: None,
            };
            for (name, batch, m, n) in [
                ("tall", &[][..], 4, 3),
                ("wide", &[], 2, 4),
                ("square", &[], 3, 3),
                ("batch", &[2], 3, 2),
                ("no columns", &[], 3, 0),
                ("no rows", &[], 0, 2),
            ] {
                samples.push(Sample::new(
                    format!("{name}, full {full_matrices}, uv {compute_uv}"),
                    params.clone(),
                    vec![random(rng, batch, m, n, d)],
                ));
            }
        }
        for algorithm in [SvdAlgorithm::Qr, SvdAlgorithm::Jacobi] {
            samples.push(Sample::new(
                format!("algorithm {}", algorithm.name()),
                Params::Svd {
                    full_matrices: false,
                    compute_uv: true,
                    subset_by_index: None,
                    algorithm: Some(algorithm),
                },
                vec![random(rng, &[2], 4, 3, d)],
            ));
        }
        for compute_uv in [true, false] {
            samples.push(Sample::new(
                format!("subset, uv {compute_uv}"),
                Params::Svd {
                    full_matrices: false,
                    compute_uv,
                    subset_by_index: Some((1, 3)),
                    algorithm: None,
                },
                vec![random(rng, &[2], 4, 3, d)],
            ));
        }
        samples.push(Sample::new(
            "edge: NaN",
            Params::Svd {
                full_matrices: false,
                compute_uv: true,
                subset_by_index: None,
                algorithm: None,
            },
            vec![from_f64(&[1.0, f64::NAN, 0.0, 2.0], vec![2, 2], d)],
        ));
        samples
    })
    .xla_tolerance(XLA_RTOL, XLA_RTOL)
}

fn eig() -> OpInfo {
    OpInfo::new(p::EIG, &LINALG, |rng, d| {
        let params = |left, right| Params::Eig {
            compute_left_eigenvectors: left,
            compute_right_eigenvectors: right,
            enable_eigvec_derivs: true,
        };
        let mut samples = Vec::new();
        for (left, right) in [(true, true), (false, true), (true, false), (false, false)] {
            samples.push(Sample::new(
                format!("4 x 4, left {left}, right {right}"),
                params(left, right),
                vec![random(rng, &[], 4, 4, d)],
            ));
        }
        samples.extend([
            Sample::new(
                "batch",
                params(true, true),
                vec![random(rng, &[2], 3, 3, d)],
            ),
            Sample::new("1 x 1", params(true, true), vec![random(rng, &[], 1, 1, d)]),
            Sample::new("empty", params(true, true), vec![random(rng, &[], 0, 0, d)]),
            // Triangular: the balancing isolates the eigenvalues, which a
            // perturbation undoes, changing the signs of the eigenvectors
            // (as in LAPACK), so finite differences do not apply.
            Sample::new(
                "edge: triangular",
                params(true, true),
                vec![from_f64(
                    &[1.0, 2.0, 3.0, 0.0, -2.0, 1.0, 0.0, 0.0, 4.0],
                    vec![3, 3],
                    d,
                )],
            ),
            Sample::new(
                "edge: repeated eigenvalues",
                params(true, true),
                vec![from_f64(&[2.0, 1.0, 0.0, 2.0], vec![2, 2], d)],
            ),
            Sample::new(
                "edge: NaN",
                params(true, true),
                vec![from_f64(&[1.0, f64::NAN, 0.0, 2.0], vec![2, 2], d)],
            ),
        ]);
        samples
    })
    .xla_tolerance(XLA_RTOL, XLA_RTOL)
}

fn schur() -> OpInfo {
    OpInfo::new(p::SCHUR, &LINALG, |rng, d| {
        let params = |compute_schur_vectors| Params::Schur {
            compute_schur_vectors,
        };
        vec![
            Sample::new("4 x 4", params(true), vec![random(rng, &[], 4, 4, d)]),
            Sample::new("no vectors", params(false), vec![random(rng, &[], 3, 3, d)]),
            Sample::new("batch", params(true), vec![random(rng, &[2], 3, 3, d)]),
            Sample::new("1 x 1", params(true), vec![random(rng, &[], 1, 1, d)]),
            Sample::new("empty", params(true), vec![random(rng, &[], 0, 0, d)]),
            Sample::new(
                "edge: NaN",
                params(true),
                vec![from_f64(&[1.0, f64::NAN, 0.0, 2.0], vec![2, 2], d)],
            ),
        ]
    })
    .xla_tolerance(XLA_RTOL, XLA_RTOL)
}

fn hessenberg() -> OpInfo {
    OpInfo::new(p::HESSENBERG, &LINALG, |rng, d| {
        vec![
            Sample::new("5 x 5", Params::None, vec![random(rng, &[], 5, 5, d)]),
            Sample::new("batch", Params::None, vec![random(rng, &[2], 3, 3, d)]),
            Sample::new("1 x 1", Params::None, vec![random(rng, &[], 1, 1, d)]),
        ]
    })
    .xla_tolerance(XLA_RTOL, XLA_RTOL)
}

fn householder_product() -> OpInfo {
    OpInfo::new(p::HOUSEHOLDER_PRODUCT, &LINALG, |rng, d| {
        let taus = |rng: &mut Rng, batch: &[usize], k: usize| {
            let mut shape = batch.to_vec();
            shape.push(k);
            rng.array(shape, d, Domain::Unit)
        };
        vec![
            Sample::new(
                "tall",
                Params::None,
                vec![random(rng, &[], 5, 3, d), taus(rng, &[], 3)],
            ),
            Sample::new(
                "fewer reflectors",
                Params::None,
                vec![random(rng, &[], 4, 3, d), taus(rng, &[], 2)],
            ),
            Sample::new(
                "batch",
                Params::None,
                vec![random(rng, &[2], 3, 3, d), taus(rng, &[2], 3)],
            ),
        ]
    })
    .xla_tolerance(XLA_RTOL, XLA_RTOL)
}

fn ormqr() -> OpInfo {
    OpInfo::new(p::ORMQR, &LINALG, |rng, d| {
        let taus = |rng: &mut Rng, batch: &[usize], k: usize| {
            let mut shape = batch.to_vec();
            shape.push(k);
            rng.array(shape, d, Domain::Unit)
        };
        let mut samples = Vec::new();
        for left in [true, false] {
            for transpose in [false, true] {
                let c = if left {
                    random(rng, &[], 4, 2, d)
                } else {
                    random(rng, &[], 2, 4, d)
                };
                samples.push(Sample::new(
                    format!("left {left}, transpose {transpose}"),
                    Params::Ormqr { left, transpose },
                    vec![random(rng, &[], 4, 3, d), taus(rng, &[], 3), c],
                ));
            }
        }
        samples.push(Sample::new(
            "batch",
            Params::Ormqr {
                left: true,
                transpose: false,
            },
            vec![
                random(rng, &[2], 3, 3, d),
                taus(rng, &[2], 2),
                random(rng, &[2], 3, 1, d),
            ],
        ));
        samples
    })
    .xla_tolerance(XLA_RTOL, XLA_RTOL)
}

fn tridiagonal_solve() -> OpInfo {
    OpInfo::new(p::TRIDIAGONAL_SOLVE, &LINALG, |rng, d| {
        // A vector of `[..., m]`, with `|re| >= shift` (the diagonal of a
        // diagonally dominant matrix for `shift > 6`).
        let vector = |rng: &mut Rng, batch: &[usize], m: usize, shift: f64| {
            let mut shape = batch.to_vec();
            shape.push(m);
            let mut v = values(&rng.array(shape.clone(), wide(d), Domain::Any));
            for x in &mut v {
                x.re += shift.copysign(x.re);
            }
            from_c128(&v, shape, d)
        };
        let system = |rng: &mut Rng, batch: &[usize], m: usize, n: usize, shift: f64| {
            vec![
                vector(rng, batch, m, 0.0),
                vector(rng, batch, m, shift),
                vector(rng, batch, m, 0.0),
                random(rng, batch, m, n, d),
            ]
        };
        let mut samples = Vec::new();
        for perturb_singular in [false, true] {
            let params = Params::TridiagonalSolve { perturb_singular };
            for m in [1, 2, 3, 5] {
                samples.push(Sample::new(
                    format!("m {m}, perturb {perturb_singular}"),
                    params.clone(),
                    system(rng, &[], m, 2, 7.0),
                ));
            }
            // Small diagonals: the elimination swaps rows.
            samples.push(Sample::new(
                format!("pivoting, perturb {perturb_singular}"),
                params.clone(),
                system(rng, &[], 4, 1, 0.5),
            ));
            samples.push(Sample::new(
                format!("batch, perturb {perturb_singular}"),
                params.clone(),
                system(rng, &[2], 3, 2, 7.0),
            ));
        }
        samples.push(Sample::new(
            "no right-hand sides",
            Params::TridiagonalSolve {
                perturb_singular: false,
            },
            system(rng, &[], 3, 0, 7.0),
        ));
        samples
    })
    .xla_tolerance(XLA_RTOL, XLA_RTOL)
}

fn tridiagonal() -> OpInfo {
    OpInfo::new(p::TRIDIAGONAL, &LINALG, |rng, d| {
        let mut samples = Vec::new();
        for lower in [true, false] {
            for n in [1, 2, 4] {
                samples.push(Sample::new(
                    format!("n {n}, lower {lower}"),
                    Params::Tridiagonal { lower },
                    vec![random(rng, &[], n, n, d)],
                ));
            }
        }
        samples.push(Sample::new(
            "batch",
            Params::Tridiagonal { lower: true },
            vec![random(rng, &[2], 3, 3, d)],
        ));
        samples
    })
    .xla_tolerance(XLA_RTOL, XLA_RTOL)
}

/// The real types of `cholesky_update` and `symmetric_product`.
const REAL_LINALG: [DType; 2] = [DType::F32, DType::F64];

fn cholesky_update() -> OpInfo {
    OpInfo::new(p::CHOLESKY_UPDATE, &REAL_LINALG, |rng, d| {
        // An upper triangular factor with a dominant diagonal.
        let factor = |rng: &mut Rng, batch: &[usize], n: usize| {
            let a = diagonally_dominant(rng, batch, n, d);
            let mut v = values(&a);
            for (k, x) in v.iter_mut().enumerate() {
                let (i, j) = ((k / n) % n, k % n);
                if i > j {
                    *x = c128::new(0.0, 0.0);
                }
            }
            from_c128(&v, a.shape().dims().to_vec(), d)
        };
        let vector = |rng: &mut Rng, batch: &[usize], n: usize| {
            let mut shape = batch.to_vec();
            shape.push(n);
            rng.array(shape, d, Domain::Any)
        };
        let mut samples = Vec::new();
        for n in [1, 3] {
            samples.push(Sample::new(
                format!("n {n}"),
                Params::None,
                vec![factor(rng, &[], n), vector(rng, &[], n)],
            ));
        }
        // A zero entry of `w` (the rotation is the identity).
        let mut w = values(&vector(rng, &[], 3));
        w[1] = c128::new(0.0, 0.0);
        samples.push(Sample::new(
            "zero in w",
            Params::None,
            vec![factor(rng, &[], 3), from_c128(&w, vec![3], d)],
        ));
        samples.push(Sample::new(
            "batch",
            Params::None,
            vec![factor(rng, &[2], 3), vector(rng, &[2], 3)],
        ));
        samples
    })
    .xla_tolerance(XLA_RTOL, XLA_RTOL)
}

fn symmetric_product() -> OpInfo {
    OpInfo::new(p::SYMMETRIC_PRODUCT, &REAL_LINALG, |rng, d| {
        let mut samples = Vec::new();
        for (alpha, beta) in [(1.0, 0.0), (2.0, 0.5), (-0.5, 1.0)] {
            samples.push(Sample::new(
                format!("alpha {alpha}, beta {beta}"),
                Params::SymmetricProduct { alpha, beta },
                vec![random(rng, &[], 3, 2, d), random(rng, &[], 3, 3, d)],
            ));
        }
        samples.push(Sample::new(
            "batch",
            Params::SymmetricProduct {
                alpha: 1.5,
                beta: -1.0,
            },
            vec![random(rng, &[2], 2, 4, d), random(rng, &[2], 2, 2, d)],
        ));
        samples
    })
    .xla_tolerance(XLA_RTOL, XLA_RTOL)
}
