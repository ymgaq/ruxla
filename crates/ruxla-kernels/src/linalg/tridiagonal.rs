//! Tridiagonal matrices: the reduction of Hermitian matrices to tridiagonal
//! form, as JAX's `tridiagonal_p` computes it on CPU (LAPACK's `sytrd` and
//! `hetrd`), and tridiagonal systems, as JAX's `tridiagonal_solve_p` does:
//! LAPACK's `gtsv` (Gaussian elimination with partial pivoting), or with
//! `perturb_singular`, jaxlib's `tridiagonal_solve_perturbed_ffi` (the same
//! elimination following LAPACK's `lagtf` and `lagts`, which perturbs tiny
//! pivots so that numerically singular systems give finite solutions).
//!
//! The diagonals follow JAX's convention: `dl[i] = A[i, i - 1]` (`dl[0]` is
//! ignored), `d[i] = A[i, i]`, and `du[i] = A[i, i + 1]` (`du[m - 1]` is
//! ignored), each of length `m`; the right-hand sides `b` are `m x n`
//! (row-major).

use super::{LinalgFloat, LinalgScalar, larfg};

/// Solves `A x = b` for each tridiagonal `A` of the batch (`batch` systems
/// of `m` equations with `n` right-hand sides each): `dl`, `d`, and `du`
/// are `[batch, m]`, `b` is `[batch, m, n]`.
///
/// Without `perturb_singular`, the elimination is LAPACK's `gtsv`, and
/// singular systems (a zero pivot) give NaNs, as JAX's lowering makes of
/// `gtsv`'s error. With `perturb_singular`, it is jaxlib's perturbed
/// elimination.
///
/// # Panics
///
/// Panics if the lengths of the buffers do not match the sizes.
#[allow(clippy::too_many_arguments)] // the buffers and sizes of a kernel
pub fn tridiagonal_solve<T: LinalgScalar>(
    dl: &[T],
    d: &[T],
    du: &[T],
    b: &[T],
    batch: usize,
    m: usize,
    n: usize,
    perturb_singular: bool,
) -> Vec<T> {
    assert_eq!(dl.len(), batch * m, "tridiagonal_solve: dl");
    assert_eq!(d.len(), batch * m, "tridiagonal_solve: d");
    assert_eq!(du.len(), batch * m, "tridiagonal_solve: du");
    assert_eq!(b.len(), batch * m * n, "tridiagonal_solve: b");
    let mut x = b.to_vec();
    if m == 0 || n == 0 {
        return x;
    }
    for i in 0..batch {
        let diags = (
            &dl[i * m..(i + 1) * m],
            &d[i * m..(i + 1) * m],
            &du[i * m..(i + 1) * m],
        );
        let xs = &mut x[i * m * n..(i + 1) * m * n];
        if perturb_singular {
            solve_perturbed(diags, &b[i * m * n..(i + 1) * m * n], xs, m, n);
        } else if !gtsv(diags, xs, m, n) {
            xs.fill(T::NAN);
        }
    }
    x
}

/// LAPACK's `gtsv` (`dgtsv` for real types, `zgtsv` for complex ones) on
/// one system, overwriting `x` (holding `b`) with the solution. Returns
/// false for a zero pivot (LAPACK's `info > 0`).
fn gtsv<T: LinalgScalar>((dl, d, du): (&[T], &[T], &[T]), x: &mut [T], m: usize, n: usize) -> bool {
    // LAPACK's `DL(i)` is `A(i + 1, i)`: JAX's `dl` without its first entry.
    let mut l = dl[1..].to_vec();
    let mut d = d.to_vec();
    let mut u = du[..m - 1].to_vec();
    for i in 0..m - 1 {
        if l[i] == T::ZERO {
            if d[i] == T::ZERO {
                return false;
            }
            // `zgtsv` skips the row; `dgtsv` eliminates with a zero factor,
            // which changes nothing but infinities and NaNs.
            if T::IS_COMPLEX {
                continue;
            }
        }
        if d[i].abs1() >= l[i].abs1() {
            let fact = l[i] / d[i];
            d[i + 1] = d[i + 1] - fact * u[i];
            for j in 0..n {
                x[(i + 1) * n + j] = x[(i + 1) * n + j] - fact * x[i * n + j];
            }
            if i + 2 < m {
                l[i] = T::ZERO;
            }
        } else {
            // Swap the rows `i` and `i + 1`.
            let fact = d[i] / l[i];
            d[i] = l[i];
            let temp = d[i + 1];
            d[i + 1] = u[i] - fact * temp;
            if i + 2 < m {
                l[i] = u[i + 1];
                u[i + 1] = -fact * l[i];
            }
            u[i] = temp;
            for j in 0..n {
                let temp = x[i * n + j];
                x[i * n + j] = x[(i + 1) * n + j];
                x[(i + 1) * n + j] = temp - fact * x[(i + 1) * n + j];
            }
        }
    }
    if d[m - 1] == T::ZERO {
        return false;
    }
    // Back substitution with the two superdiagonals of `U` (`u` and `l`).
    for j in 0..n {
        x[(m - 1) * n + j] = x[(m - 1) * n + j] / d[m - 1];
        if m > 1 {
            x[(m - 2) * n + j] = (x[(m - 2) * n + j] - u[m - 2] * x[(m - 1) * n + j]) / d[m - 2];
        }
        for i in (0..m.saturating_sub(2)).rev() {
            x[i * n + j] =
                (x[i * n + j] - u[i] * x[(i + 1) * n + j] - l[i] * x[(i + 2) * n + j]) / d[i];
        }
    }
    true
}

/// `std::max` of C++ (`b` if `a < b`, else `a`).
fn cmax<R: LinalgFloat>(a: R, b: R) -> R {
    if a < b { b } else { a }
}

/// jaxlib's `MaybePerturbPivot` (from LAPACK's `lagts`): adjusts `pivot`
/// (and possibly scales `row`) so that neither `row / pivot` nor
/// `1 / pivot` overflows.
fn maybe_perturb_pivot<T: LinalgScalar>(perturb: T::LinalgReal, pivot: &mut T, row: &mut [T]) {
    let one = T::LinalgReal::ONE;
    let safemin = T::LinalgReal::MIN_POSITIVE;
    let bignum = one / safemin;
    let mut abs_pivot = pivot.abs();
    if abs_pivot >= one {
        return;
    }
    let perturb = cmax(perturb.abs(), safemin).copysign(pivot.re());
    let mut perturb = T::from_real(perturb);
    let max_factor = row
        .iter()
        .fold(T::LinalgReal::ZERO, |m, v| cmax(m, v.abs()));
    let two = one + one;
    while abs_pivot < one {
        if abs_pivot < safemin {
            if abs_pivot == T::LinalgReal::ZERO || max_factor * safemin > abs_pivot {
                *pivot = *pivot + perturb;
                perturb = perturb.scale(two);
            } else {
                *pivot = pivot.scale(bignum);
                for v in row.iter_mut() {
                    *v = v.scale(bignum);
                }
                break;
            }
        } else if max_factor > abs_pivot * bignum {
            *pivot = *pivot + perturb;
            perturb = perturb.scale(two);
        } else {
            break;
        }
        abs_pivot = pivot.abs();
    }
}

/// jaxlib's `SolveWithGaussianEliminationWithPivotingAndPerturbSingular`
/// on one system: the elimination with partial pivoting (fused with the
/// forward solve), then the back substitution, perturbing pivots smaller
/// than about `eps * max |U|`.
fn solve_perturbed<T: LinalgScalar>(
    (dl, d, du): (&[T], &[T], &[T]),
    b: &[T],
    x: &mut [T],
    m: usize,
    n: usize,
) {
    let eps = T::LinalgReal::EPSILON;
    let mut row = vec![T::ZERO; n];
    if m == 1 {
        let mut p = d[0];
        row.copy_from_slice(&b[..n]);
        maybe_perturb_pivot(eps * p.abs(), &mut p, &mut row);
        for j in 0..n {
            x[j] = row[j] / p;
        }
        return;
    }
    // The diagonal and the two superdiagonals of `U`.
    let mut u = vec![[T::ZERO; 3]; m];
    u[0][0] = d[0];
    u[0][1] = du[0];
    let mut max_abs_u = cmax(u[0][0].abs(), u[0][1].abs());
    let mut scale1 = u[0][0].abs() + u[0][1].abs();
    x[..n].copy_from_slice(&b[..n]);
    for k in 0..m - 1 {
        u[k + 1][0] = d[k + 1];
        let mut scale2 = dl[k + 1].abs() + u[k + 1][0].abs();
        if k + 2 < m {
            scale2 = scale2 + du[k + 1].abs();
        }
        if dl[k + 1] == T::ZERO {
            scale1 = scale2;
            u[k + 1][1] = du[k + 1];
            u[k][2] = T::ZERO;
            x[(k + 1) * n..(k + 2) * n].copy_from_slice(&b[(k + 1) * n..(k + 2) * n]);
        } else {
            let piv1 = if u[k][0] == T::ZERO {
                T::LinalgReal::ZERO
            } else {
                u[k][0].abs() / scale1
            };
            let piv2 = dl[k + 1].abs() / scale2;
            if piv2 <= piv1 {
                scale1 = scale2;
                let factor = dl[k + 1] / u[k][0];
                u[k + 1][0] = u[k + 1][0] - factor * u[k][1];
                u[k + 1][1] = du[k + 1];
                u[k][2] = T::ZERO;
                for j in 0..n {
                    x[(k + 1) * n + j] = b[(k + 1) * n + j] - factor * x[k * n + j];
                }
            } else {
                // Swap the rows `k` and `k + 1`.
                let factor = u[k][0] / dl[k + 1];
                let utmp = u[k][1];
                u[k][0] = dl[k + 1];
                u[k + 1][0] = utmp - factor * d[k + 1];
                u[k][1] = d[k + 1];
                if k + 2 < m {
                    u[k][2] = du[k + 1];
                    u[k + 1][1] = -factor * du[k + 1];
                }
                for j in 0..n {
                    x[(k + 1) * n + j] = x[k * n + j] - factor * b[(k + 1) * n + j];
                    x[k * n + j] = b[(k + 1) * n + j];
                }
                scale1 = u[k + 1][0].abs() + u[k + 1][1].abs();
            }
        }
        if k + 2 < m {
            for v in u[k] {
                max_abs_u = cmax(max_abs_u, v.abs());
            }
        }
    }
    max_abs_u = cmax(max_abs_u, u[m - 1][0].abs());
    let perturb = eps * max_abs_u;
    // Back substitution.
    let mut p = u[m - 1][0];
    row.copy_from_slice(&x[(m - 1) * n..]);
    maybe_perturb_pivot(perturb, &mut p, &mut row);
    let inv = T::ONE / p;
    for j in 0..n {
        x[(m - 1) * n + j] = row[j] * inv;
    }
    for k in (0..m - 1).rev() {
        p = u[k][0];
        for j in 0..n {
            let mut r = x[k * n + j] - u[k][1] * x[(k + 1) * n + j];
            if k + 2 < m {
                r = r - u[k][2] * x[(k + 2) * n + j];
            }
            row[j] = r;
        }
        maybe_perturb_pivot(perturb.copysign(p.re()), &mut p, &mut row);
        let inv = T::ONE / p;
        for j in 0..n {
            x[k * n + j] = row[j] * inv;
        }
    }
}

/// The reduction of each Hermitian (symmetric) `n x n` matrix of the batch
/// to real tridiagonal form by a unitary similarity, as LAPACK's `sytrd`
/// (`hetrd` for complex types; the unblocked `sytd2` and `hetd2`, which
/// `sytrd` uses for matrices smaller than its crossover, 32 by default),
/// reading only the `lower` (or upper) triangle.
///
/// Returns `(a, d, e, taus)` as JAX's `tridiagonal_p`: `a` with the
/// tridiagonal form on its diagonal and first subdiagonal (superdiagonal)
/// and the Householder reflectors below (above) them, the other triangle
/// untouched; the real diagonal `d` (`[batch, n]`), the real off-diagonal
/// `e` (`[batch, n - 1]`), and the factors `taus` (`[batch, n - 1]`).
///
/// # Panics
///
/// Panics if `a` is not `batch` matrices of `n x n`.
#[allow(clippy::type_complexity)] // the four results of `sytrd`
pub fn tridiagonal<T: LinalgScalar>(
    a: &[T],
    batch: usize,
    n: usize,
    lower: bool,
) -> (Vec<T>, Vec<T::LinalgReal>, Vec<T::LinalgReal>, Vec<T>) {
    assert_eq!(a.len(), batch * n * n, "tridiagonal: a");
    let k = n.saturating_sub(1);
    let mut out = a.to_vec();
    let mut d = vec![T::LinalgReal::ZERO; batch * n];
    let mut e = vec![T::LinalgReal::ZERO; batch * k];
    let mut taus = vec![T::ZERO; batch * k];
    for b in 0..batch {
        sytd2(
            &mut out[b * n * n..(b + 1) * n * n],
            n,
            lower,
            &mut d[b * n..(b + 1) * n],
            &mut e[b * k..(b + 1) * k],
            &mut taus[b * k..(b + 1) * k],
        );
    }
    (out, d, e, taus)
}

/// `x` with its imaginary part dropped (LAPACK's `DBLE` of a diagonal
/// entry of a Hermitian matrix).
fn real_part<T: LinalgScalar>(x: T) -> T {
    T::from_real(x.re())
}

/// LAPACK's `sytd2` (`hetd2`) on one row-major matrix.
fn sytd2<T: LinalgScalar>(
    a: &mut [T],
    n: usize,
    lower: bool,
    d: &mut [T::LinalgReal],
    e: &mut [T::LinalgReal],
    taus: &mut [T],
) {
    if n == 0 {
        return;
    }
    let half = T::from_real(T::LinalgReal::ONE / (T::LinalgReal::ONE + T::LinalgReal::ONE));
    if lower {
        a[0] = real_part(a[0]);
        for i in 0..n - 1 {
            // The reflector annihilating `a[i + 2.., i]`.
            let alpha = a[(i + 1) * n + i];
            let mut x: Vec<T> = (i + 2..n).map(|r| a[r * n + i]).collect();
            let (beta, tau) = larfg(alpha, &mut x);
            for (r, v) in (i + 2..n).zip(&x) {
                a[r * n + i] = *v;
            }
            e[i] = beta.re();
            let lo = i + 1;
            if tau == T::ZERO {
                a[lo * n + lo] = real_part(a[lo * n + lo]);
            } else {
                a[lo * n + i] = T::ONE;
                let v: Vec<T> = (lo..n).map(|r| a[r * n + i]).collect();
                hermitian_rank2(a, n, lo..n, &v, tau, half, true);
            }
            a[lo * n + i] = T::from_real(e[i]);
            d[i] = a[i * n + i].re();
            taus[i] = tau;
        }
        d[n - 1] = a[(n - 1) * n + n - 1].re();
    } else {
        a[(n - 1) * n + n - 1] = real_part(a[(n - 1) * n + n - 1]);
        for i in (0..n - 1).rev() {
            // The reflector annihilating `a[..i, i + 1]`, with `v[i] = 1`
            // (LAPACK's `larfg` on `x = a[..i, i + 1]`, `alpha = a[i, i + 1]`).
            let alpha = a[i * n + i + 1];
            let mut x: Vec<T> = (0..i).map(|r| a[r * n + i + 1]).collect();
            let (beta, tau) = larfg(alpha, &mut x);
            for (r, v) in x.iter().enumerate() {
                a[r * n + i + 1] = *v;
            }
            e[i] = beta.re();
            if tau == T::ZERO {
                a[i * n + i] = real_part(a[i * n + i]);
            } else {
                a[i * n + i + 1] = T::ONE;
                let v: Vec<T> = (0..=i).map(|r| a[r * n + i + 1]).collect();
                hermitian_rank2(a, n, 0..i + 1, &v, tau, half, false);
            }
            a[i * n + i + 1] = T::from_real(e[i]);
            d[i + 1] = a[(i + 1) * n + i + 1].re();
            taus[i] = tau;
        }
        d[0] = a[0].re();
    }
}

/// The update of `sytd2` of the block `rows x rows` of `a` (its `lower` or
/// upper triangle) by the reflector `v` and `tau`: `w = tau A v` (`hemv`),
/// `w -= tau / 2 (w^H v) v` (`dotc`, `axpy`), and `A -= v w^H + w v^H`
/// (`her2`, keeping the diagonal real).
fn hermitian_rank2<T: LinalgScalar>(
    a: &mut [T],
    n: usize,
    rows: std::ops::Range<usize>,
    v: &[T],
    tau: T,
    half: T,
    lower: bool,
) {
    let base = rows.start;
    let len = rows.len();
    let at = |i: usize, j: usize| (base + i) * n + base + j;
    // The Hermitian matrix from its stored triangle.
    let entry = |a: &[T], i: usize, j: usize| {
        let stored = if lower { i >= j } else { i <= j };
        if i == j {
            real_part(a[at(i, i)])
        } else if stored {
            a[at(i, j)]
        } else {
            a[at(j, i)].conj()
        }
    };
    let mut w: Vec<T> = (0..len)
        .map(|i| {
            let s = v
                .iter()
                .enumerate()
                .fold(T::ZERO, |s, (j, &vj)| s + entry(a, i, j) * vj);
            tau * s
        })
        .collect();
    let mut dot = T::ZERO;
    for i in 0..len {
        dot = dot + w[i].conj() * v[i];
    }
    let alpha = -(half * tau * dot);
    for i in 0..len {
        w[i] = w[i] + alpha * v[i];
    }
    for i in 0..len {
        let cols = if lower { 0..i + 1 } else { i..len };
        for j in cols {
            let update = v[i] * w[j].conj() + w[i] * v[j].conj();
            let value = a[at(i, j)] - update;
            a[at(i, j)] = if i == j { real_part(value) } else { value };
        }
    }
}

/// The eigendecomposition of one Hermitian `n x n` matrix `s` (row-major,
/// both triangles), as LAPACK's `syev` with `steqr`: the reduction to
/// tridiagonal form (`sytd2`), its unitary factor (`orgtr`), and the
/// implicit QL or QR algorithm (`steqr`) on the tridiagonal matrix,
/// accumulating the rotations into the eigenvectors. Returns the
/// eigenvectors (columns) and the eigenvalues in ascending order, or `None`
/// if the algorithm does not converge.
pub(super) fn eigh_tridiagonal<T: LinalgScalar>(
    s: &[T],
    n: usize,
) -> Option<(Vec<T>, Vec<T::LinalgReal>)> {
    if n == 0 {
        return Some((Vec::new(), Vec::new()));
    }
    let k = n - 1;
    let mut a = s.to_vec();
    let mut d = vec![T::LinalgReal::ZERO; n];
    let mut e = vec![T::LinalgReal::ZERO; k];
    let mut taus = vec![T::ZERO; k];
    sytd2(&mut a, n, true, &mut d, &mut e, &mut taus);
    // `orgtr`: `Q = diag(1, Q1)`, with `Q1` from the reflectors below the
    // subdiagonal (column `j` of rows `j + 1..` of the trailing block).
    let mut q1 = vec![T::ZERO; k * k];
    for i in 0..k {
        for j in 0..i {
            q1[i * k + j] = a[(i + 1) * n + j];
        }
    }
    super::orgqr_one(&mut q1, k, k, &taus);
    // `Z^T`, whose rows (the columns of `Z`) the rotations combine.
    let mut zt = vec![T::ZERO; n * n];
    zt[0] = T::ONE;
    for i in 0..k {
        for j in 0..k {
            zt[(j + 1) * n + i + 1] = q1[i * k + j];
        }
    }
    if !steqr(&mut d, &mut e, &mut zt, n) {
        return None;
    }
    let mut z = vec![T::ZERO; n * n];
    for i in 0..n {
        for j in 0..n {
            z[i * n + j] = zt[j * n + i];
        }
    }
    Some((z, d))
}

/// LAPACK's `laev2`: the eigendecomposition of the symmetric 2 x 2 matrix
/// `[a b; b c]`: `(rt1, rt2, cs1, sn1)` with `|rt1| >= |rt2|` and
/// `(cs1, sn1)` the unit eigenvector of `rt1`.
fn laev2<R: LinalgFloat>(a: R, b: R, c: R) -> (R, R, R, R) {
    let one = R::ONE;
    let two = one + one;
    let half = one / two;
    let sm = a + c;
    let df = a - c;
    let adf = df.abs();
    let tb = b + b;
    let ab = tb.abs();
    let (acmx, acmn) = if a.abs() > c.abs() { (a, c) } else { (c, a) };
    let rt = if adf > ab {
        let r = ab / adf;
        adf * (one + r * r).sqrt()
    } else if adf < ab {
        let r = adf / ab;
        ab * (one + r * r).sqrt()
    } else {
        ab * two.sqrt()
    };
    let (rt1, rt2, sgn1) = if sm < R::ZERO {
        let rt1 = half * (sm - rt);
        (rt1, (acmx / rt1) * acmn - (b / rt1) * b, -1)
    } else if sm > R::ZERO {
        let rt1 = half * (sm + rt);
        (rt1, (acmx / rt1) * acmn - (b / rt1) * b, 1)
    } else {
        (half * rt, -half * rt, 1)
    };
    let (cs, sgn2) = if df >= R::ZERO {
        (df + rt, 1)
    } else {
        (df - rt, -1)
    };
    let (mut cs1, mut sn1);
    if cs.abs() > ab {
        let ct = -tb / cs;
        sn1 = one / (one + ct * ct).sqrt();
        cs1 = ct * sn1;
    } else if ab == R::ZERO {
        cs1 = one;
        sn1 = R::ZERO;
    } else {
        let tn = -cs / tb;
        cs1 = one / (one + tn * tn).sqrt();
        sn1 = tn * cs1;
    }
    if sgn1 == sgn2 {
        let tn = cs1;
        cs1 = -sn1;
        sn1 = tn;
    }
    (rt1, rt2, cs1, sn1)
}

/// LAPACK's `lasr` with `side = 'R'` and `pivot = 'V'` on the columns
/// `first..first + c.len() + 1` of `Z`, given as the row-major `n x n`
/// matrix `zt = Z^T` (so that the columns are contiguous rows): the
/// rotation `j` acts on the columns `first + j` and `first + j + 1`, in
/// increasing `j` if `forward`, decreasing otherwise.
fn rotate_columns<T: LinalgScalar>(
    zt: &mut [T],
    n: usize,
    first: usize,
    c: &[T::LinalgReal],
    s: &[T::LinalgReal],
    forward: bool,
) {
    let count = c.len();
    let mut step = |j: usize| {
        let (ct, st) = (c[j], s[j]);
        if ct == T::LinalgReal::ONE && st == T::LinalgReal::ZERO {
            return;
        }
        let p = first + j;
        let (head, tail) = zt.split_at_mut((p + 1) * n);
        let column_p = &mut head[p * n..];
        let column_q = &mut tail[..n];
        for (zp, zq) in column_p.iter_mut().zip(column_q.iter_mut()) {
            let temp = *zq;
            *zq = temp.scale(ct) - zp.scale(st);
            *zp = temp.scale(st) + zp.scale(ct);
        }
    };
    if forward {
        (0..count).for_each(&mut step);
    } else {
        (0..count).rev().for_each(&mut step);
    }
}

/// LAPACK's `steqr` with `compz = 'V'`: the eigenvalues of the symmetric
/// tridiagonal matrix of the diagonal `d` and the off-diagonal `e`
/// (overwritten with the eigenvalues in ascending order, and destroyed),
/// with the rotations applied to the columns of `Z`, given as `zt = Z^T`
/// (on entry the unitary factor of the reduction, on exit the
/// eigenvectors). Returns false if the algorithm does not converge in
/// `30 n` iterations.
#[allow(clippy::too_many_lines)] // a transcription of `steqr`
fn steqr<T: LinalgScalar>(
    d0: &mut [T::LinalgReal],
    e0: &mut [T::LinalgReal],
    z: &mut [T],
    n: usize,
) -> bool {
    type R<T> = <T as LinalgScalar>::LinalgReal;
    if n <= 1 {
        return true;
    }
    let one = R::<T>::ONE;
    let zero = R::<T>::ZERO;
    let two = one + one;
    let three = two + one;
    let eps = R::<T>::EPSILON / two; // `dlamch('E')`
    let eps2 = eps * eps;
    let safmin = R::<T>::MIN_POSITIVE;
    let safmax = one / safmin;
    let ssfmax = safmax.sqrt() / three;
    let ssfmin = safmin.sqrt() / eps2;
    // 1-based copies, as in LAPACK.
    let mut d = vec![zero; n + 1];
    let mut e = vec![zero; n + 1];
    d[1..].copy_from_slice(d0);
    e[1..n].copy_from_slice(e0);
    let mut work_c = vec![zero; n];
    let mut work_s = vec![zero; n];
    let nmaxit = n * 30;
    let mut jtot = 0;
    let mut l1 = 1;
    let nm1 = n - 1;
    let max_abs = |d: &[R<T>], e: &[R<T>], l: usize, lend: usize| {
        let mut m = zero;
        for x in d[l..=lend].iter().chain(&e[l..lend]) {
            let v = x.abs();
            if v > m || v.is_nan() {
                m = v;
            }
        }
        m
    };
    let scale = |d: &mut [R<T>], e: &mut [R<T>], l: usize, lend: usize, factor: R<T>| {
        for v in &mut d[l..=lend] {
            *v = *v * factor;
        }
        for v in &mut e[l..lend] {
            *v = *v * factor;
        }
    };
    'outer: loop {
        // Look for small subdiagonal elements to split the matrix.
        if l1 > n {
            break;
        }
        if l1 > 1 {
            e[l1 - 1] = zero;
        }
        let mut m = n;
        if l1 <= nm1 {
            for mm in l1..=nm1 {
                let tst = e[mm].abs();
                if tst == zero {
                    m = mm;
                    break;
                }
                if tst <= (d[mm].abs().sqrt() * d[mm + 1].abs().sqrt()) * eps {
                    e[mm] = zero;
                    m = mm;
                    break;
                }
            }
        }
        let mut l = l1;
        let lsv = l;
        let mut lend = m;
        let lendsv = lend;
        l1 = m + 1;
        if lend == l {
            continue;
        }
        // Scale the submatrix in rows and columns l to lend.
        let anorm = max_abs(&d, &e, l, lend);
        let mut iscale = 0;
        if anorm == zero {
            continue;
        }
        if anorm.is_nan() {
            return false;
        }
        if anorm > ssfmax {
            iscale = 1;
            scale(&mut d, &mut e, l, lend, ssfmax / anorm);
        } else if anorm < ssfmin {
            iscale = 2;
            scale(&mut d, &mut e, l, lend, ssfmin / anorm);
        }
        // QL if the end with the smaller diagonal entry is first.
        if d[lend].abs() < d[l].abs() {
            lend = lsv;
            l = lendsv;
        }
        if lend > l {
            // QL iteration.
            loop {
                let mut m = lend;
                if l != lend {
                    for mm in l..lend {
                        let tst = e[mm].abs() * e[mm].abs();
                        if tst <= (eps2 * d[mm].abs()) * d[mm + 1].abs() + safmin {
                            m = mm;
                            break;
                        }
                    }
                }
                if m < lend {
                    e[m] = zero;
                }
                let mut p = d[l];
                if m != l {
                    if m == l + 1 {
                        let (rt1, rt2, c, s) = laev2(d[l], e[l], d[l + 1]);
                        rotate_columns(z, n, l - 1, &[c], &[s], false);
                        d[l] = rt1;
                        d[l + 1] = rt2;
                        e[l] = zero;
                        l += 2;
                        if l <= lend {
                            continue;
                        }
                        break;
                    }
                    if jtot == nmaxit {
                        break;
                    }
                    jtot += 1;
                    // Form the shift.
                    let mut g = (d[l + 1] - p) / (two * e[l]);
                    let mut r = g.hypot(one);
                    g = d[m] - p + (e[l] / (g + r.copysign(g)));
                    let (mut s, mut c) = (one, one);
                    p = zero;
                    for i in (l..m).rev() {
                        let f = s * e[i];
                        let b = c * e[i];
                        let (cc, ss, rr) = lartg_r(g, f);
                        c = cc;
                        s = ss;
                        r = rr;
                        if i != m - 1 {
                            e[i + 1] = r;
                        }
                        g = d[i + 1] - p;
                        r = (d[i] - g) * s + two * c * b;
                        p = s * r;
                        d[i + 1] = g + p;
                        g = c * r - b;
                        work_c[i] = c;
                        work_s[i] = -s;
                    }
                    rotate_columns(z, n, l - 1, &work_c[l..m], &work_s[l..m], false);
                    d[l] = d[l] - p;
                    e[l] = g;
                    continue;
                }
                // Eigenvalue found.
                d[l] = p;
                l += 1;
                if l <= lend {
                    continue;
                }
                break;
            }
        } else {
            // QR iteration.
            loop {
                let mut m = lend;
                if l != lend {
                    let mut mm = l;
                    while mm > lend {
                        let tst = e[mm - 1].abs() * e[mm - 1].abs();
                        if tst <= (eps2 * d[mm].abs()) * d[mm - 1].abs() + safmin {
                            m = mm;
                            break;
                        }
                        mm -= 1;
                    }
                }
                if m > lend {
                    e[m - 1] = zero;
                }
                let mut p = d[l];
                if m != l {
                    if m + 1 == l {
                        let (rt1, rt2, c, s) = laev2(d[l - 1], e[l - 1], d[l]);
                        rotate_columns(z, n, m - 1, &[c], &[s], true);
                        d[l - 1] = rt1;
                        d[l] = rt2;
                        e[l - 1] = zero;
                        if l < lend + 2 {
                            break;
                        }
                        l -= 2;
                        continue;
                    }
                    if jtot == nmaxit {
                        break;
                    }
                    jtot += 1;
                    // Form the shift.
                    let mut g = (d[l - 1] - p) / (two * e[l - 1]);
                    let mut r = g.hypot(one);
                    g = d[m] - p + (e[l - 1] / (g + r.copysign(g)));
                    let (mut s, mut c) = (one, one);
                    p = zero;
                    for i in m..l {
                        let f = s * e[i];
                        let b = c * e[i];
                        let (cc, ss, rr) = lartg_r(g, f);
                        c = cc;
                        s = ss;
                        r = rr;
                        if i != m {
                            e[i - 1] = r;
                        }
                        g = d[i] - p;
                        r = (d[i + 1] - g) * s + two * c * b;
                        p = s * r;
                        d[i] = g + p;
                        g = c * r - b;
                        work_c[i] = c;
                        work_s[i] = s;
                    }
                    rotate_columns(z, n, m - 1, &work_c[m..l], &work_s[m..l], true);
                    d[l] = d[l] - p;
                    e[l - 1] = g;
                    continue;
                }
                // Eigenvalue found.
                d[l] = p;
                if l < lend + 1 {
                    break;
                }
                l -= 1;
                continue;
            }
        }
        // Undo the scaling.
        if iscale == 1 {
            scale(&mut d, &mut e, lsv, lendsv, anorm / ssfmax);
        } else if iscale == 2 {
            scale(&mut d, &mut e, lsv, lendsv, anorm / ssfmin);
        }
        if jtot >= nmaxit {
            break 'outer;
        }
    }
    if (1..n).any(|i| e[i] != zero) {
        return false;
    }
    // Selection sort of the eigenvalues into increasing order.
    for ii in 2..=n {
        let i = ii - 1;
        let mut k = i;
        let mut p = d[i];
        for (j, &dj) in d.iter().enumerate().skip(ii) {
            if dj < p {
                k = j;
                p = dj;
            }
        }
        if k != i {
            d[k] = d[i];
            d[i] = p;
            for col in 0..n {
                z.swap((i - 1) * n + col, (k - 1) * n + col);
            }
        }
    }
    d0.copy_from_slice(&d[1..]);
    true
}

/// LAPACK's `lartg` (the 2023 version): `(c, s, r)` with `[c s; -s c]
/// [f; g] = [r; 0]` and `r` of the sign of `f`.
pub(super) fn lartg_r<R: LinalgFloat>(f: R, g: R) -> (R, R, R) {
    let zero = R::ZERO;
    let one = R::ONE;
    let safmin = R::MIN_POSITIVE;
    let safmax = one / safmin;
    let rtmin = safmin.sqrt();
    let rtmax = (safmax / (one + one)).sqrt();
    let (f1, g1) = (f.abs(), g.abs());
    if g == zero {
        (one, zero, f)
    } else if f == zero {
        (zero, one.copysign(g), g1)
    } else if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
        let d = (f * f + g * g).sqrt();
        let r = d.copysign(f);
        (f1 / d, g / r, r)
    } else {
        let mut u = if f1 > g1 { f1 } else { g1 };
        if safmin > u {
            u = safmin;
        }
        if u > safmax {
            u = safmax;
        }
        let (fs, gs) = (f / u, g / u);
        let d = (fs * fs + gs * gs).sqrt();
        let r = d.copysign(f);
        (fs.abs() / d, gs / r, r * u)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::c128;

    /// `A x` for the diagonals of one system.
    fn product<T: LinalgScalar>(dl: &[T], d: &[T], du: &[T], x: &[T], n: usize) -> Vec<T> {
        let m = d.len();
        let mut y = vec![T::ZERO; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut v = d[i] * x[i * n + j];
                if i > 0 {
                    v = v + dl[i] * x[(i - 1) * n + j];
                }
                if i + 1 < m {
                    v = v + du[i] * x[(i + 1) * n + j];
                }
                y[i * n + j] = v;
            }
        }
        y
    }

    #[test]
    fn solutions_satisfy_the_systems() {
        let dl = [0.0, 2.0, -1.0, 4.0, 0.5];
        let d = [1.0, 0.1, 3.0, -2.0, 1.5];
        let du = [3.0, 1.0, 0.0, 2.0, 0.0];
        let b: Vec<f64> = (0..10).map(|i| f64::from(i) - 4.5).collect();
        for perturb in [false, true] {
            let x = tridiagonal_solve(&dl, &d, &du, &b, 1, 5, 2, perturb);
            let y = product(&dl, &d, &du, &x, 2);
            for (a, e) in y.iter().zip(&b) {
                assert!((a - e).abs() < 1e-12, "{perturb}: {y:?} vs {b:?}");
            }
        }
        let z = |re: f64, im: f64| c128::new(re, im);
        let dl = [z(0.0, 0.0), z(1.0, 2.0), z(0.0, -1.0)];
        let d = [z(0.5, 0.5), z(2.0, 0.0), z(1.0, 1.0)];
        let du = [z(3.0, -1.0), z(0.0, 1.0), z(0.0, 0.0)];
        let b = [z(1.0, 0.0), z(0.0, 1.0), z(-1.0, 2.0)];
        for perturb in [false, true] {
            let x = tridiagonal_solve(&dl, &d, &du, &b, 1, 3, 1, perturb);
            let y = product(&dl, &d, &du, &x, 1);
            for (a, e) in y.iter().zip(&b) {
                assert!(
                    LinalgScalar::abs(*a - *e) < 1e-12,
                    "{perturb}: {y:?} vs {b:?}"
                );
            }
        }
    }

    /// The tridiagonal form reconstructs the matrix: `Q T Q^H = A` with
    /// `Q` the product of the reflectors (`H(0) ... H(n-2)` for the lower
    /// triangle, `H(n-2) ... H(0)` for the upper one).
    #[test]
    fn tridiagonal_form_reconstructs_the_matrix() {
        let z = |re: f64, im: f64| c128::new(re, im);
        let n = 4;
        let mut a = vec![z(0.0, 0.0); n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = z(
                    (i * 3 + j) as f64 * 0.37 - 1.0,
                    if i == j {
                        0.0
                    } else {
                        j as f64 - 0.5 * i as f64
                    },
                );
                a[i * n + j] = v;
                a[j * n + i] = v.conj();
            }
        }
        for lower in [true, false] {
            let (out, d, e, taus) = tridiagonal(&a, 1, n, lower);
            // T, then Q T Q^H by applying the reflectors.
            let mut t = vec![z(0.0, 0.0); n * n];
            for i in 0..n {
                t[i * n + i] = z(d[i], 0.0);
                if i + 1 < n {
                    t[(i + 1) * n + i] = z(e[i], 0.0);
                    t[i * n + i + 1] = z(e[i], 0.0);
                }
            }
            // Apply H = I - tau v v^H on both sides: m <- H m H^H.
            let apply = |m: &mut Vec<c128>, v: &[c128], tau: c128| {
                let h = |i: usize, j: usize| {
                    let id = if i == j { z(1.0, 0.0) } else { z(0.0, 0.0) };
                    id - tau * v[i] * v[j].conj()
                };
                let mut hm = vec![z(0.0, 0.0); n * n];
                for i in 0..n {
                    for j in 0..n {
                        for k in 0..n {
                            hm[i * n + j] = hm[i * n + j] + h(i, k) * m[k * n + j];
                        }
                    }
                }
                for i in 0..n {
                    for j in 0..n {
                        let mut s = z(0.0, 0.0);
                        for k in 0..n {
                            s = s + hm[i * n + k] * h(j, k).conj();
                        }
                        m[i * n + j] = s;
                    }
                }
            };
            let reflector = |i: usize| {
                let mut v = vec![z(0.0, 0.0); n];
                if lower {
                    v[i + 1] = z(1.0, 0.0);
                    for r in i + 2..n {
                        v[r] = out[r * n + i];
                    }
                } else {
                    v[i] = z(1.0, 0.0);
                    for r in 0..i {
                        v[r] = out[r * n + i + 1];
                    }
                }
                v
            };
            let order: Vec<usize> = if lower {
                (0..n - 1).rev().collect()
            } else {
                (0..n - 1).collect()
            };
            for i in order {
                apply(&mut t, &reflector(i), taus[i]);
            }
            for (k, (g, x)) in t.iter().zip(&a).enumerate() {
                assert!(
                    LinalgScalar::abs(*g - *x) < 1e-12,
                    "lower {lower}, entry {k}: {g:?} vs {x:?}"
                );
            }
        }
    }

    #[test]
    fn singular_systems_give_nans_or_perturbed_solutions() {
        // The second row is a multiple of the first.
        let dl = [0.0, 2.0, 1.0];
        let d = [1.0, 2.0, 1.0];
        let du = [1.0, 0.0, 0.0];
        let b = [1.0, 2.0, 3.0];
        let x = tridiagonal_solve(&dl, &d, &du, &b, 1, 3, 1, false);
        assert!(x.iter().all(|v| v.is_nan()), "{x:?}");
        let x = tridiagonal_solve(&dl, &d, &du, &b, 1, 3, 1, true);
        assert!(x.iter().all(|v| v.is_finite()), "{x:?}");
    }
}
