//! The eigendecomposition of general (nonsymmetric) matrices, as LAPACK's
//! `geev` (`dgeev` for real matrices, `zgeev` for complex ones), which JAX
//! calls on CPU.
//!
//! The steps are those of `geev`: balancing (`gebal`), the reduction to
//! upper Hessenberg form (`gehd2`) and its orthogonal factor (`orghr`), the
//! Schur form by the QR algorithm (`lahqr`, which `hseqr` uses for matrices
//! up to 75 x 75: the double-shift algorithm with `lanv2`'s standardized
//! 2 x 2 blocks for real matrices, the single-shift one for complex
//! matrices), the eigenvectors of the Schur form back-transformed by the
//! Schur vectors (`trevc`), the undoing of the balancing (`gebak`), and
//! `geev`'s normalization: unit 2-norm, and the component of largest
//! magnitude real (for complex eigenvectors of real matrices, with the sign
//! of its real part, as `geev`'s rotation gives; positive for complex
//! matrices).
//!
//! The eigenvalues come in the order of the diagonal of the Schur form, as
//! LAPACK's do (the complex conjugate pairs of real matrices with the
//! positive imaginary part first). The eigenvectors of the Schur form are
//! computed by back substitution in complex arithmetic from the same
//! starting components as `trevc` (so they have the same phases), rather
//! than with `trevc`'s scaled real solver, which only changes the rounding.
//! Matrices larger than 75 x 75 (where `hseqr` switches to `laqr0`) may
//! give the eigenvalues in another order than LAPACK. Matrices with
//! infinities or NaNs, and matrices on which the QR algorithm does not
//! converge, give NaNs (where LAPACK reports an error, which JAX turns into
//! NaNs).

use super::{LinalgFloat, LinalgScalar, from_f64, larfg, norm2, orgqr_one};
use crate::dtype::Element;

/// The complex type of the eigenvalues and eigenvectors of matrices of
/// type `T`.
pub type Cx<T> = <<T as LinalgScalar>::LinalgReal as LinalgFloat>::Complex;

/// The eigendecomposition of each `n x n` matrix of a batch (LAPACK's
/// `geev`; see the module's description): the complex eigenvalues (`n` per
/// matrix), and, if requested, the left eigenvectors (`u^H a = w u^H`) and
/// the right eigenvectors (`a v = w v`), one per column of `n x n` complex
/// matrices (empty if not requested).
///
/// # Panics
///
/// Panics if `a` does not have `batch * n * n` elements.
#[allow(clippy::type_complexity)] // The three outputs of `geev`.
pub fn eig<T: LinalgScalar>(
    a: &[T],
    batch: usize,
    n: usize,
    left: bool,
    right: bool,
) -> (Vec<Cx<T>>, Vec<Cx<T>>, Vec<Cx<T>>) {
    assert_eq!(a.len(), batch * n * n, "eig: wrong number of elements");
    let mut w_out = Vec::with_capacity(batch * n);
    let mut vl_out = Vec::new();
    let mut vr_out = Vec::new();
    for b in 0..batch {
        let mat = &a[b * n * n..(b + 1) * n * n];
        let result = if mat.iter().any(|v| !v.is_finite()) {
            None
        } else if T::IS_COMPLEX {
            let c: Vec<Cx<T>> = mat
                .iter()
                .map(|v| Cx::<T>::from_parts(v.re(), v.im()))
                .collect();
            geev_complex(c, n, left, right)
        } else {
            let r: Vec<T::LinalgReal> = mat.iter().map(|v| v.re()).collect();
            geev_real(r, n, left, right)
        };
        let nan = <Cx<T> as LinalgScalar>::NAN;
        match result {
            Some((w, vl, vr)) => {
                w_out.extend(w);
                vl_out.extend(vl);
                vr_out.extend(vr);
            }
            None => {
                w_out.extend(std::iter::repeat_n(nan, n));
                if left {
                    vl_out.extend(std::iter::repeat_n(nan, n * n));
                }
                if right {
                    vr_out.extend(std::iter::repeat_n(nan, n * n));
                }
            }
        }
    }
    (w_out, vl_out, vr_out)
}

/// The eigenvalues and the left and right eigenvectors of one matrix.
type Geev<C> = Option<(Vec<C>, Vec<C>, Vec<C>)>;

/// LAPACK's `gebal` on one row-major `n x n` matrix in place:
/// permutations that isolate eigenvalues, then (unless `permute_only`, `job
/// = 'P'`; otherwise `job = 'B'`) scaling by powers of two that balances
/// the norms of rows and columns. Returns `(ilo, ihi, scale)` (0-based
/// `ilo..=ihi`; `scale` holds the 0-based permutation indices outside
/// `ilo..=ihi` and the scaling factors inside).
fn gebal<T: LinalgScalar>(
    a: &mut [T],
    n: usize,
    permute_only: bool,
) -> (usize, usize, Vec<T::LinalgReal>) {
    let zero = T::LinalgReal::ZERO;
    let one = T::LinalgReal::ONE;
    let mut scale = vec![one; n];
    if n == 0 {
        return (0, 0, scale);
    }
    let at = |i: usize, j: usize| i * n + j;
    let swap_cols = |a: &mut [T], c1: usize, c2: usize, rows: usize| {
        for r in 0..rows {
            a.swap(at(r, c1), at(r, c2));
        }
    };
    let swap_rows = |a: &mut [T], r1: usize, r2: usize, from: usize| {
        for c in from..n {
            a.swap(at(r1, c), at(r2, c));
        }
    };
    // `k` and `l` are LAPACK's 1-based K and L.
    let mut k = 1usize;
    let mut l = n;
    // Rows isolating an eigenvalue are pushed down. (The loop runs over
    // the rows from the initial `l`, as Fortran's DO loop does, while `l`
    // decreases.)
    let mut noconv = true;
    while noconv {
        noconv = false;
        let start = l;
        for i in (1..=start).rev() {
            let canswap = (1..=l).all(|j| i == j || a[at(i - 1, j - 1)] == T::ZERO);
            if canswap {
                scale[l - 1] = from_f64(i as f64 - 1.0);
                if i != l {
                    swap_cols(a, i - 1, l - 1, l);
                    swap_rows(a, i - 1, l - 1, k - 1);
                }
                noconv = true;
                if l == 1 {
                    return (0, 0, scale);
                }
                l -= 1;
            }
        }
    }
    // Columns isolating an eigenvalue are pushed left.
    noconv = true;
    while noconv {
        noconv = false;
        let (k0, l0) = (k, l);
        for j in k0..=l0 {
            let canswap = (k..=l).all(|i| i == j || a[at(i - 1, j - 1)] == T::ZERO);
            if canswap {
                scale[k - 1] = from_f64(j as f64 - 1.0);
                if j != k {
                    swap_cols(a, j - 1, k - 1, l);
                    swap_rows(a, j - 1, k - 1, k - 1);
                }
                noconv = true;
                k += 1;
            }
        }
    }
    for s in &mut scale[k - 1..l] {
        *s = one;
    }
    if permute_only {
        return (k - 1, l - 1, scale);
    }
    // Balance the submatrix in rows k to l.
    let sclfac: T::LinalgReal = from_f64(2.0);
    let factor: T::LinalgReal = from_f64(0.95);
    let sfmin1 = T::LinalgReal::MIN_POSITIVE / T::LinalgReal::EPSILON;
    let sfmax1 = one / sfmin1;
    let sfmin2 = sfmin1 * sclfac;
    let sfmax2 = one / sfmin2;
    let max = |a: T::LinalgReal, b: T::LinalgReal| if b > a { b } else { a };
    let min = |a: T::LinalgReal, b: T::LinalgReal| if b < a { b } else { a };
    // BLAS's `iamax` (by `|re| + |im|` for complex values).
    let iamax = |v: &mut dyn Iterator<Item = T>| -> T {
        let mut best = T::ZERO;
        let mut m = T::LinalgReal::ZERO;
        for (idx, x) in v.enumerate() {
            let x1 = x.abs1();
            if idx == 0 || x1 > m {
                m = x1;
                best = x;
            }
        }
        best
    };
    noconv = true;
    while noconv {
        noconv = false;
        for i in k..=l {
            let mut c = norm2((k..=l).map(|r| a[at(r - 1, i - 1)]));
            let mut r = norm2((k..=l).map(|cc| a[at(i - 1, cc - 1)]));
            let mut ca = iamax(&mut (1..=l).map(|rr| a[at(rr - 1, i - 1)])).abs();
            let mut ra = iamax(&mut (k..=n).map(|cc| a[at(i - 1, cc - 1)])).abs();
            if c == zero || r == zero {
                continue;
            }
            if (c + ca + r + ra).is_nan() {
                return (k - 1, l - 1, scale);
            }
            let mut g = r / sclfac;
            let mut f = one;
            let s = c + r;
            while c < g && max(f, max(c, ca)) < sfmax2 && min(r, min(g, ra)) > sfmin2 {
                f = f * sclfac;
                c = c * sclfac;
                ca = ca * sclfac;
                r = r / sclfac;
                g = g / sclfac;
                ra = ra / sclfac;
            }
            g = c / sclfac;
            while g >= r && max(r, ra) < sfmax2 && min(min(f, c), min(g, ca)) > sfmin2 {
                f = f / sclfac;
                c = c / sclfac;
                g = g / sclfac;
                ca = ca / sclfac;
                r = r * sclfac;
                ra = ra * sclfac;
            }
            if c + r >= factor * s {
                continue;
            }
            if f < one && scale[i - 1] < one && f * scale[i - 1] <= sfmin1 {
                continue;
            }
            if f > one && scale[i - 1] > one && scale[i - 1] >= sfmax1 / f {
                continue;
            }
            let g = one / f;
            scale[i - 1] = scale[i - 1] * f;
            noconv = true;
            for cc in k..=n {
                a[at(i - 1, cc - 1)] = a[at(i - 1, cc - 1)].scale(g);
            }
            for rr in 1..=l {
                a[at(rr - 1, i - 1)] = a[at(rr - 1, i - 1)].scale(f);
            }
        }
    }
    (k - 1, l - 1, scale)
}

/// LAPACK's `gehd2` on one matrix in place: the upper Hessenberg form of
/// rows and columns `ilo..=ihi`, with the reflectors below the
/// subdiagonal; returns their factors `tau` (`ihi - ilo` of them).
fn gehd2<T: LinalgScalar>(a: &mut [T], n: usize, ilo: usize, ihi: usize) -> Vec<T> {
    let mut taus = Vec::new();
    for i in ilo..ihi {
        // The reflector of `a[i+1..=ihi, i]`.
        let mut x: Vec<T> = (i + 2..=ihi).map(|r| a[r * n + i]).collect();
        let (beta, tau) = larfg(a[(i + 1) * n + i], &mut x);
        for (r, v) in (i + 2..=ihi).zip(x) {
            a[r * n + i] = v;
        }
        let v = |a: &[T], r: usize| {
            if r == i + 1 { T::ONE } else { a[r * n + i] }
        };
        // `A := A H` on rows `0..=ihi` and columns `i+1..=ihi`.
        for row in 0..=ihi {
            let mut w = T::ZERO;
            for r in i + 1..=ihi {
                w = w + a[row * n + r] * v(a, r);
            }
            let tw = w * tau;
            for r in i + 1..=ihi {
                let vr = v(a, r);
                a[row * n + r] = a[row * n + r] - tw * vr.conj();
            }
        }
        // `A := H^H A` on rows `i+1..=ihi` and columns `i+1..n`.
        let tc = tau.conj();
        for col in i + 1..n {
            let mut w = T::ZERO;
            for r in i + 1..=ihi {
                w = w + v(a, r).conj() * a[r * n + col];
            }
            let tw = tc * w;
            for r in i + 1..=ihi {
                let vr = v(a, r);
                a[r * n + col] = a[r * n + col] - vr * tw;
            }
        }
        a[(i + 1) * n + i] = beta;
        taus.push(tau);
    }
    taus
}

/// LAPACK's `orghr`: the orthogonal (unitary) matrix `Q` of `gehd2`'s
/// reflectors, stored below the subdiagonal of `h`.
fn orghr<T: LinalgScalar>(h: &[T], n: usize, ilo: usize, ihi: usize, taus: &[T]) -> Vec<T> {
    let mut q = vec![T::ZERO; n * n];
    for i in 0..n {
        q[i * n + i] = T::ONE;
    }
    let nh = ihi - ilo;
    if nh == 0 {
        return q;
    }
    // The `nh x nh` block at `(ilo+1, ilo+1)` holds the reflectors shifted
    // one column right.
    let mut block = vec![T::ZERO; nh * nh];
    for c in 0..nh {
        for r in c + 1..nh {
            block[r * nh + c] = h[(ilo + 1 + r) * n + ilo + c];
        }
    }
    orgqr_one(&mut block, nh, nh, taus);
    for r in 0..nh {
        for c in 0..nh {
            q[(ilo + 1 + r) * n + ilo + 1 + c] = block[r * nh + c];
        }
    }
    q
}

/// LAPACK's `gebak` with `job = 'B'` on the columns of `v` (`n x n`,
/// complex): undoes the scaling (multiplying the rows of right
/// eigenvectors, dividing those of left ones) and the permutations.
fn gebak<R: LinalgFloat>(
    v: &mut [R::Complex],
    n: usize,
    ilo: usize,
    ihi: usize,
    scale: &[R],
    left: bool,
) {
    if n == 0 {
        return;
    }
    if ilo != ihi {
        for (i, &sc) in scale.iter().enumerate().take(ihi + 1).skip(ilo) {
            let s = if left { R::ONE / sc } else { sc };
            for c in 0..n {
                v[i * n + c] = v[i * n + c].scale(s);
            }
        }
    }
    // LAPACK's loop over II = 1..N with I = ILO - II below ILO.
    for ii in 0..n {
        let i = if ii >= ilo && ii <= ihi {
            continue;
        } else if ii < ilo {
            ilo - 1 - ii
        } else {
            ii
        };
        let k = scale[i].re_index();
        if k == i {
            continue;
        }
        for c in 0..n {
            v.swap(i * n + c, k * n + c);
        }
    }
}

/// `x / r` for a real `r` (each part divided, as Fortran divides a complex
/// number by a real one).
trait DivReal: LinalgScalar {
    fn div_real(self, r: Self::LinalgReal) -> Self {
        Self::from_parts(self.re() / r, self.im() / r)
    }
}

impl<C: LinalgScalar> DivReal for C {}

/// The index stored in `gebal`'s `scale` outside `ilo..=ihi`.
trait ReIndex {
    fn re_index(self) -> usize;
}

impl<R: LinalgFloat> ReIndex for R {
    fn re_index(self) -> usize {
        crate::dtype::cast::<R, i64>(self) as usize
    }
}

/// `geev`'s normalization of the eigenvectors (the columns of `v`): unit
/// 2-norm, then the component of largest magnitude (the first one) made
/// real, positive for complex matrices (`zgeev`), with the sign of its real
/// part for the complex eigenvectors of real matrices (`dgeev`'s `lartg`;
/// `pair[c]` marks those, and the eigenvector of the conjugate eigenvalue
/// in the next column is the conjugate). Real eigenvectors of real
/// matrices are only scaled.
fn normalize<C: LinalgScalar>(v: &mut [C], n: usize, kind: &[Kind]) {
    let zero = C::LinalgReal::ZERO;
    let mut c = 0;
    while c < n {
        let nrm = norm2((0..n).map(|r| v[r * n + c]));
        let scl = C::LinalgReal::ONE / nrm;
        for r in 0..n {
            v[r * n + c] = v[r * n + c].scale(scl);
        }
        if kind[c] == Kind::Real {
            c += 1;
            continue;
        }
        // The first component of largest `re^2 + im^2`.
        let mut k = 0;
        let mut best = zero;
        for r in 0..n {
            let x = v[r * n + c];
            let m = x.re() * x.re() + x.im() * x.im();
            if r == 0 || m > best {
                best = m;
                k = r;
            }
        }
        let vk = v[k * n + c];
        let factor = match kind[c] {
            Kind::Complex => {
                let s = best.sqrt();
                C::from_parts(vk.re() / s, -vk.im() / s)
            }
            _ => {
                // `lartg(re, im)`: `cs - i sn` with `r = sign(d, re)`.
                let (f, g) = (vk.re(), vk.im());
                let (cs, sn) = lartg(f, g);
                C::from_parts(cs, -sn)
            }
        };
        for r in 0..n {
            v[r * n + c] = v[r * n + c] * factor;
        }
        v[k * n + c] = C::from_real(v[k * n + c].re());
        if kind[c] == Kind::PairFirst {
            for r in 0..n {
                v[r * n + c + 1] = v[r * n + c].conj();
            }
            c += 2;
        } else {
            c += 1;
        }
    }
}

/// How an eigenvector is normalized.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// A real eigenvalue of a real matrix.
    Real,
    /// The first eigenvalue (positive imaginary part) of a complex
    /// conjugate pair of a real matrix.
    PairFirst,
    /// The second eigenvalue of a pair.
    PairSecond,
    /// An eigenvalue of a complex matrix.
    Complex,
}

/// LAPACK's `lartg` (the 2023 version): `(c, s)` with `[c s; -s c] [f; g]
/// = [r; 0]` and `r` of the sign of `f`.
fn lartg<R: LinalgFloat>(f: R, g: R) -> (R, R) {
    let zero = R::ZERO;
    let one = R::ONE;
    let safmin = R::MIN_POSITIVE;
    let safmax = one / safmin;
    let rtmin = safmin.sqrt();
    let rtmax = (safmax / from_f64(2.0)).sqrt();
    let (f1, g1) = (f.abs(), g.abs());
    if g == zero {
        (one, zero)
    } else if f == zero {
        (zero, one.copysign(g))
    } else if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
        let d = (f * f + g * g).sqrt();
        let r = d.copysign(f);
        (f1 / d, g / r)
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
        (fs.abs() / d, gs / r)
    }
}

/// The Schur decomposition `A = Z T Z^H` of each `n x n` matrix of a batch,
/// as LAPACK's `gees` (without sorting) computes it: the permutations of
/// `gebal`, `gehd2`, `orghr`, the QR algorithm (`lahqr`), and `gebak`. For
/// real matrices, `T` is quasi-triangular with standardized 2 x 2 blocks
/// for the complex conjugate eigenvalues (`lanv2`), and `Z` is orthogonal;
/// for complex matrices, `T` is upper triangular and `Z` unitary. Returns
/// `T` and, with `vectors`, `Z` (empty otherwise). Matrices with infinities
/// or NaNs, and matrices on which the QR algorithm does not converge, give
/// NaNs.
///
/// # Panics
///
/// Panics if `a` does not have `batch * n * n` elements.
pub fn schur<T: LinalgScalar>(a: &[T], batch: usize, n: usize, vectors: bool) -> (Vec<T>, Vec<T>) {
    assert_eq!(a.len(), batch * n * n, "schur: wrong number of elements");
    let mut t_out = Vec::with_capacity(batch * n * n);
    let mut z_out = Vec::new();
    for b in 0..batch {
        let mat = &a[b * n * n..(b + 1) * n * n];
        let result = if mat.iter().any(|v| !v.is_finite()) {
            None
        } else if T::IS_COMPLEX {
            gees(mat.to_vec(), n, vectors, |h, ilo, ihi, z| {
                let mut w = vec![T::ZERO; n];
                lahqr_complex(true, vectors, n, ilo, ihi, h, &mut w, z)
            })
        } else {
            let r: Vec<T::LinalgReal> = mat.iter().map(|v| v.re()).collect();
            gees(r, n, vectors, |h, ilo, ihi, z| {
                let mut wr = vec![T::LinalgReal::ZERO; n];
                let mut wi = vec![T::LinalgReal::ZERO; n];
                lahqr_real(true, vectors, n, ilo, ihi, h, &mut wr, &mut wi, z)
            })
            .map(|(t, z)| {
                let back = |v: Vec<T::LinalgReal>| v.into_iter().map(T::from_real).collect();
                (back(t), back(z))
            })
        };
        match result {
            Some((t, z)) => {
                t_out.extend(t);
                if vectors {
                    z_out.extend(z);
                }
            }
            None => {
                t_out.extend(std::iter::repeat_n(T::NAN, n * n));
                if vectors {
                    z_out.extend(std::iter::repeat_n(T::NAN, n * n));
                }
            }
        }
    }
    (t_out, z_out)
}

/// `gees` on one matrix with the QR algorithm `qr` (`lahqr` of the type).
fn gees<U: LinalgScalar>(
    mut a: Vec<U>,
    n: usize,
    vectors: bool,
    qr: impl FnOnce(&mut [U], usize, usize, &mut [U]) -> bool,
) -> Option<(Vec<U>, Vec<U>)> {
    if n == 0 {
        return Some((Vec::new(), Vec::new()));
    }
    let (ilo, ihi, scale) = gebal(&mut a, n, true);
    let taus = gehd2(&mut a, n, ilo, ihi);
    let mut z = if vectors {
        orghr(&a, n, ilo, ihi, &taus)
    } else {
        Vec::new()
    };
    if !qr(&mut a, ilo, ihi, &mut z) {
        return None;
    }
    // `hseqr` clears the entries below the subdiagonal.
    for i in 2..n {
        for j in 0..i - 1 {
            a[i * n + j] = U::ZERO;
        }
    }
    if vectors {
        // `gebak` with `job = 'P'` on the right Schur vectors.
        for ii in 0..n {
            let i = if ii >= ilo && ii <= ihi {
                continue;
            } else if ii < ilo {
                ilo - 1 - ii
            } else {
                ii
            };
            let k = scale[i].re_index();
            if k != i {
                for c in 0..n {
                    z.swap(i * n + c, k * n + c);
                }
            }
        }
    }
    Some((a, z))
}

/// The reduction of each `n x n` matrix of a batch to upper Hessenberg form
/// `A = Q H Q^H` (LAPACK's `gehrd` with `ilo = 1`, `ihi = n`, as
/// `lax.linalg.hessenberg`): `H` on and above the subdiagonal and the
/// Householder reflectors below it, and their `n - 1` factors `tau`.
///
/// # Panics
///
/// Panics if `a` does not have `batch * n * n` elements.
pub fn hessenberg<T: LinalgScalar>(a: &[T], batch: usize, n: usize) -> (Vec<T>, Vec<T>) {
    assert_eq!(
        a.len(),
        batch * n * n,
        "hessenberg: wrong number of elements"
    );
    let mut out = a.to_vec();
    let mut taus = Vec::with_capacity(batch * n.saturating_sub(1));
    if n == 0 {
        return (out, taus);
    }
    for mat in out.chunks_exact_mut(n * n) {
        taus.extend(gehd2(mat, n, 0, n - 1));
    }
    (out, taus)
}

// --- real matrices (`dgeev`) ----------------------------------------------

fn geev_real<R: LinalgFloat>(
    mut a: Vec<R>,
    n: usize,
    wantvl: bool,
    wantvr: bool,
) -> Geev<R::Complex> {
    let (ilo, ihi, scale) = gebal(&mut a, n, false);
    let taus = gehd2(&mut a, n, ilo, ihi);
    let wantz = wantvl || wantvr;
    let mut z = if wantz {
        orghr(&a, n, ilo, ihi, &taus)
    } else {
        Vec::new()
    };
    // `hseqr`: the eigenvalues outside `ilo..=ihi` are on the diagonal.
    let mut wr = vec![R::ZERO; n];
    let mut wi = vec![R::ZERO; n];
    for i in (0..ilo).chain(ihi + 1..n) {
        wr[i] = a[i * n + i];
    }
    if n > 0 && !lahqr_real(wantz, wantz, n, ilo, ihi, &mut a, &mut wr, &mut wi, &mut z) {
        return None;
    }
    let w: Vec<R::Complex> = wr
        .iter()
        .zip(&wi)
        .map(|(&r, &i)| R::Complex::from_parts(r, i))
        .collect();
    let kind: Vec<Kind> = (0..n)
        .map(|i| {
            if wi[i] == R::ZERO {
                Kind::Real
            } else if wi[i] > R::ZERO {
                Kind::PairFirst
            } else {
                Kind::PairSecond
            }
        })
        .collect();
    let mut vl = Vec::new();
    let mut vr = Vec::new();
    if wantvr {
        vr = trevc_real_right(&a, &z, n);
        gebak::<R>(&mut vr, n, ilo, ihi, &scale, false);
        normalize(&mut vr, n, &kind);
    }
    if wantvl {
        vl = trevc_real_left(&a, &z, n);
        gebak::<R>(&mut vl, n, ilo, ihi, &scale, true);
        normalize(&mut vl, n, &kind);
    }
    Some((w, vl, vr))
}

/// LAPACK's `dlahqr` on the row-major upper Hessenberg matrix `h` (rows
/// and columns `ilo..=ihi` active, 0-based): the Schur form (with `wantt`),
/// the eigenvalues in `wr` and `wi`, and the Schur vectors accumulated in
/// `z` (with `wantz`). Returns `false` if the iteration does not converge.
#[allow(clippy::too_many_arguments)] // The arguments of LAPACK's routine.
fn lahqr_real<R: LinalgFloat>(
    wantt: bool,
    wantz: bool,
    n: usize,
    ilo: usize,
    ihi: usize,
    h: &mut [R],
    wr: &mut [R],
    wi: &mut [R],
    z: &mut [R],
) -> bool {
    let zero = R::ZERO;
    let one = R::ONE;
    let two: R = from_f64(2.0);
    let dat1: R = from_f64(0.75);
    let dat2: R = from_f64(-0.4375);
    const KEXSH: usize = 10;
    let at = |i: usize, j: usize| i * n + j;
    if ilo == ihi {
        wr[ilo] = h[at(ilo, ilo)];
        wi[ilo] = zero;
        return true;
    }
    // Clear out the trash below the subdiagonal.
    for j in ilo..ihi.saturating_sub(2) {
        h[at(j + 2, j)] = zero;
        h[at(j + 3, j)] = zero;
    }
    if ilo + 2 <= ihi {
        h[at(ihi, ihi - 2)] = zero;
    }
    let nh = ihi - ilo + 1;
    let safmin = R::MIN_POSITIVE;
    let ulp = R::EPSILON;
    let smlnum = safmin * (from_f64::<R>(nh as f64) / ulp);
    let (mut i1, mut i2) = (0usize, n - 1);
    let itmax = 30 * nh.max(10);
    let mut kdefl = 0usize;
    let max = |a: R, b: R| if b > a { b } else { a };
    let min = |a: R, b: R| if b < a { b } else { a };
    // `i` is the last row of the active block (LAPACK's I, 0-based); the
    // loop ends when it goes below `ilo`.
    let mut i = ihi as isize;
    while i >= ilo as isize {
        let iu = i as usize;
        let mut l = ilo;
        let mut converged = false;
        for _its in 0..=itmax {
            // Look for a single small subdiagonal element.
            let mut k = iu;
            while k > l {
                if h[at(k, k - 1)].abs() <= smlnum {
                    break;
                }
                let mut tst = h[at(k - 1, k - 1)].abs() + h[at(k, k)].abs();
                if tst == zero {
                    if k >= ilo + 2 {
                        tst = tst + h[at(k - 1, k - 2)].abs();
                    }
                    if k < ihi {
                        tst = tst + h[at(k + 1, k)].abs();
                    }
                }
                if h[at(k, k - 1)].abs() <= ulp * tst {
                    let ab = max(h[at(k, k - 1)].abs(), h[at(k - 1, k)].abs());
                    let ba = min(h[at(k, k - 1)].abs(), h[at(k - 1, k)].abs());
                    let aa = max(h[at(k, k)].abs(), (h[at(k - 1, k - 1)] - h[at(k, k)]).abs());
                    let bb = min(h[at(k, k)].abs(), (h[at(k - 1, k - 1)] - h[at(k, k)]).abs());
                    let s = aa + ab;
                    if ba * (ab / s) <= max(smlnum, ulp * (bb * (aa / s))) {
                        break;
                    }
                }
                k -= 1;
            }
            l = k;
            if l > ilo {
                h[at(l, l - 1)] = zero;
            }
            if l + 1 >= iu {
                converged = true;
                break;
            }
            kdefl += 1;
            if !wantt {
                i1 = l;
                i2 = iu;
            }
            // Shifts.
            let (mut h11, mut h12, mut h21, mut h22);
            if kdefl.is_multiple_of(2 * KEXSH) {
                let s = h[at(iu, iu - 1)].abs() + h[at(iu - 1, iu - 2)].abs();
                h11 = dat1 * s + h[at(iu, iu)];
                h12 = dat2 * s;
                h21 = s;
                h22 = h11;
            } else if kdefl.is_multiple_of(KEXSH) {
                let s = h[at(l + 1, l)].abs() + h[at(l + 2, l + 1)].abs();
                h11 = dat1 * s + h[at(l, l)];
                h12 = dat2 * s;
                h21 = s;
                h22 = h11;
            } else {
                h11 = h[at(iu - 1, iu - 1)];
                h21 = h[at(iu, iu - 1)];
                h12 = h[at(iu - 1, iu)];
                h22 = h[at(iu, iu)];
            }
            let s = h11.abs() + h12.abs() + h21.abs() + h22.abs();
            let (rt1r, rt1i, rt2r, rt2i);
            if s == zero {
                rt1r = zero;
                rt1i = zero;
                rt2r = zero;
                rt2i = zero;
            } else {
                h11 = h11 / s;
                h21 = h21 / s;
                h12 = h12 / s;
                h22 = h22 / s;
                let tr = (h11 + h22) / two;
                let det = (h11 - tr) * (h22 - tr) - h12 * h21;
                let rtdisc = det.abs().sqrt();
                if det >= zero {
                    rt1r = tr * s;
                    rt2r = rt1r;
                    rt1i = rtdisc * s;
                    rt2i = -rt1i;
                } else {
                    let a1 = tr + rtdisc;
                    let a2 = tr - rtdisc;
                    let r = if (a1 - h22).abs() <= (a2 - h22).abs() {
                        a1 * s
                    } else {
                        a2 * s
                    };
                    rt1r = r;
                    rt2r = r;
                    rt1i = zero;
                    rt2i = zero;
                }
            }
            // Look for two consecutive small subdiagonal elements.
            let mut v = [zero; 3];
            let mut m = iu - 2;
            loop {
                let h21s = h[at(m + 1, m)];
                let s = (h[at(m, m)] - rt2r).abs() + rt2i.abs() + h21s.abs();
                let h21s = h[at(m + 1, m)] / s;
                v[0] = h21s * h[at(m, m + 1)] + (h[at(m, m)] - rt1r) * ((h[at(m, m)] - rt2r) / s)
                    - rt1i * (rt2i / s);
                v[1] = h21s * (h[at(m, m)] + h[at(m + 1, m + 1)] - rt1r - rt2r);
                v[2] = h21s * h[at(m + 2, m + 1)];
                let s = v[0].abs() + v[1].abs() + v[2].abs();
                v[0] = v[0] / s;
                v[1] = v[1] / s;
                v[2] = v[2] / s;
                if m == l {
                    break;
                }
                let h00 = h[at(m - 1, m - 1)].abs();
                if h[at(m, m - 1)].abs() * (v[1].abs() + v[2].abs())
                    <= ulp * v[0].abs() * (h00 + h[at(m, m)].abs() + h[at(m + 1, m + 1)].abs())
                {
                    break;
                }
                m -= 1;
            }
            // The double-shift QR step.
            for k in m..iu {
                let nr = 3.min(iu - k + 1);
                if k > m {
                    for (r, vv) in v.iter_mut().enumerate().take(nr) {
                        *vv = h[at(k + r, k - 1)];
                    }
                }
                let (beta, t1) = {
                    let (head, tail) = v.split_at_mut(1);
                    larfg(head[0], &mut tail[..nr - 1])
                };
                v[0] = beta;
                if k > m {
                    h[at(k, k - 1)] = v[0];
                    h[at(k + 1, k - 1)] = zero;
                    if k + 1 < iu {
                        h[at(k + 2, k - 1)] = zero;
                    }
                } else if m > l {
                    // Use the relation `H(K,K-1) = -H(K,K-1)` (LAPACK's
                    // note on rounding).
                    h[at(k, k - 1)] = h[at(k, k - 1)] * (one - t1);
                }
                let v2 = v[1];
                let t2 = t1 * v2;
                if nr == 3 {
                    let v3 = v[2];
                    let t3 = t1 * v3;
                    for j in k..=i2 {
                        let sum = h[at(k, j)] + v2 * h[at(k + 1, j)] + v3 * h[at(k + 2, j)];
                        h[at(k, j)] = h[at(k, j)] - sum * t1;
                        h[at(k + 1, j)] = h[at(k + 1, j)] - sum * t2;
                        h[at(k + 2, j)] = h[at(k + 2, j)] - sum * t3;
                    }
                    for j in i1..=(k + 3).min(iu) {
                        let sum = h[at(j, k)] + v2 * h[at(j, k + 1)] + v3 * h[at(j, k + 2)];
                        h[at(j, k)] = h[at(j, k)] - sum * t1;
                        h[at(j, k + 1)] = h[at(j, k + 1)] - sum * t2;
                        h[at(j, k + 2)] = h[at(j, k + 2)] - sum * t3;
                    }
                    if wantz {
                        for j in 0..n {
                            let sum = z[at(j, k)] + v2 * z[at(j, k + 1)] + v3 * z[at(j, k + 2)];
                            z[at(j, k)] = z[at(j, k)] - sum * t1;
                            z[at(j, k + 1)] = z[at(j, k + 1)] - sum * t2;
                            z[at(j, k + 2)] = z[at(j, k + 2)] - sum * t3;
                        }
                    }
                } else if nr == 2 {
                    for j in k..=i2 {
                        let sum = h[at(k, j)] + v2 * h[at(k + 1, j)];
                        h[at(k, j)] = h[at(k, j)] - sum * t1;
                        h[at(k + 1, j)] = h[at(k + 1, j)] - sum * t2;
                    }
                    for j in i1..=iu {
                        let sum = h[at(j, k)] + v2 * h[at(j, k + 1)];
                        h[at(j, k)] = h[at(j, k)] - sum * t1;
                        h[at(j, k + 1)] = h[at(j, k + 1)] - sum * t2;
                    }
                    if wantz {
                        for j in 0..n {
                            let sum = z[at(j, k)] + v2 * z[at(j, k + 1)];
                            z[at(j, k)] = z[at(j, k)] - sum * t1;
                            z[at(j, k + 1)] = z[at(j, k + 1)] - sum * t2;
                        }
                    }
                }
            }
        }
        if !converged {
            return false;
        }
        if l == iu {
            wr[iu] = h[at(iu, iu)];
            wi[iu] = zero;
        } else if l + 1 == iu {
            // A 2 x 2 block: its eigenvalues and the standardizing rotation.
            let (a, b, c, d) = (
                h[at(iu - 1, iu - 1)],
                h[at(iu - 1, iu)],
                h[at(iu, iu - 1)],
                h[at(iu, iu)],
            );
            let r = lanv2(a, b, c, d);
            h[at(iu - 1, iu - 1)] = r.a;
            h[at(iu - 1, iu)] = r.b;
            h[at(iu, iu - 1)] = r.c;
            h[at(iu, iu)] = r.d;
            wr[iu - 1] = r.rt1r;
            wi[iu - 1] = r.rt1i;
            wr[iu] = r.rt2r;
            wi[iu] = r.rt2i;
            let (cs, sn) = (r.cs, r.sn);
            let rot = |x: &mut R, y: &mut R| {
                let (a, b) = (*x, *y);
                *x = cs * a + sn * b;
                *y = cs * b - sn * a;
            };
            if wantt {
                for j in iu + 1..=i2 {
                    let (mut x, mut y) = (h[at(iu - 1, j)], h[at(iu, j)]);
                    rot(&mut x, &mut y);
                    h[at(iu - 1, j)] = x;
                    h[at(iu, j)] = y;
                }
                for j in i1..iu - 1 {
                    let (mut x, mut y) = (h[at(j, iu - 1)], h[at(j, iu)]);
                    rot(&mut x, &mut y);
                    h[at(j, iu - 1)] = x;
                    h[at(j, iu)] = y;
                }
            }
            if wantz {
                for j in 0..n {
                    let (mut x, mut y) = (z[at(j, iu - 1)], z[at(j, iu)]);
                    rot(&mut x, &mut y);
                    z[at(j, iu - 1)] = x;
                    z[at(j, iu)] = y;
                }
            }
        }
        kdefl = 0;
        i = l as isize - 1;
    }
    true
}

/// The results of `lanv2`.
struct Lanv2<R> {
    a: R,
    b: R,
    c: R,
    d: R,
    rt1r: R,
    rt1i: R,
    rt2r: R,
    rt2i: R,
    cs: R,
    sn: R,
}

/// LAPACK's `dlanv2`: the Schur factorization of a real 2 x 2 matrix in
/// standardized form (`c = 0`, or `a = d` and `b c < 0` for complex
/// eigenvalues).
fn lanv2<R: LinalgFloat>(mut a: R, mut b: R, mut c: R, mut d: R) -> Lanv2<R> {
    let zero = R::ZERO;
    let one = R::ONE;
    let half: R = from_f64(0.5);
    let multpl: R = from_f64(4.0);
    let eps = R::EPSILON;
    let safmin = R::MIN_POSITIVE;
    // `2^int(log2(safmin / eps) / 2)`, rounded toward zero as Fortran's INT.
    let e = ((crate::dtype::cast::<R, f64>(safmin / eps)).log2() / 2.0).trunc();
    let safmn2: R = from_f64(2f64.powf(e));
    let safmx2 = one / safmn2;
    let sign = |x: R, y: R| x.abs().copysign(y);
    let (mut cs, mut sn);
    if c == zero {
        cs = one;
        sn = zero;
    } else if b == zero {
        cs = zero;
        sn = one;
        std::mem::swap(&mut a, &mut d);
        b = -c;
        c = zero;
    } else if (a - d) == zero && sign(one, b) != sign(one, c) {
        cs = one;
        sn = zero;
    } else {
        let mut temp = a - d;
        let mut p = half * temp;
        let bcmax = if b.abs() > c.abs() { b.abs() } else { c.abs() };
        let bcmis =
            (if b.abs() < c.abs() { b.abs() } else { c.abs() }) * sign(one, b) * sign(one, c);
        let mut scale = if p.abs() > bcmax { p.abs() } else { bcmax };
        let mut zz = (p / scale) * p + (bcmax / scale) * bcmis;
        if zz >= multpl * eps {
            // Real eigenvalues.
            zz = p + sign(scale.sqrt() * zz.sqrt(), p);
            a = d + zz;
            d = d - (bcmax / zz) * bcmis;
            let tau = c.hypot(zz);
            cs = zz / tau;
            sn = c / tau;
            b = b - c;
            c = zero;
        } else {
            // Complex or almost equal real eigenvalues: equal diagonal.
            let mut count = 0;
            let mut sigma = b + c;
            loop {
                count += 1;
                scale = if temp.abs() > sigma.abs() {
                    temp.abs()
                } else {
                    sigma.abs()
                };
                if scale >= safmx2 {
                    sigma = sigma * safmn2;
                    temp = temp * safmn2;
                    if count <= 20 {
                        continue;
                    }
                }
                if scale <= safmn2 {
                    sigma = sigma * safmx2;
                    temp = temp * safmx2;
                    if count <= 20 {
                        continue;
                    }
                }
                break;
            }
            p = half * temp;
            let tau = sigma.hypot(temp);
            cs = (half * (one + sigma.abs() / tau)).sqrt();
            sn = -(p / (tau * cs)) * sign(one, sigma);
            let aa = a * cs + b * sn;
            let bb = -a * sn + b * cs;
            let cc = c * cs + d * sn;
            let dd = -c * sn + d * cs;
            a = aa * cs + cc * sn;
            b = (bb * cs) + (dd * sn);
            c = -(aa * sn) + (cc * cs);
            d = -bb * sn + dd * cs;
            let temp = half * (a + d);
            a = temp;
            d = temp;
            if c != zero {
                if b != zero {
                    if sign(one, b) == sign(one, c) {
                        // Real eigenvalues: upper triangular.
                        let sab = b.abs().sqrt();
                        let sac = c.abs().sqrt();
                        let p = sign(sab * sac, c);
                        let tau = one / (b + c).abs().sqrt();
                        a = temp + p;
                        d = temp - p;
                        b = b - c;
                        c = zero;
                        let cs1 = sab * tau;
                        let sn1 = sac * tau;
                        let t = cs * cs1 - sn * sn1;
                        sn = cs * sn1 + sn * cs1;
                        cs = t;
                    }
                } else {
                    b = -c;
                    c = zero;
                    let t = cs;
                    cs = -sn;
                    sn = t;
                }
            }
        }
    }
    let (rt1i, rt2i) = if c == zero {
        (zero, zero)
    } else {
        let im = b.abs().sqrt() * c.abs().sqrt();
        (im, -im)
    };
    Lanv2 {
        a,
        b,
        c,
        d,
        rt1r: a,
        rt1i,
        rt2r: d,
        rt2i,
        cs,
        sn,
    }
}

/// The constants of `trevc`: `smin` for the eigenvalue `(wr, wi)`.
fn smin<R: LinalgFloat>(n: usize, wr: R, wi: R) -> R {
    let ulp = R::EPSILON;
    let smlnum = R::MIN_POSITIVE * (from_f64::<R>(n as f64) / ulp);
    let s = ulp * (wr.abs() + wi.abs());
    if s > smlnum { s } else { smlnum }
}

/// Solves the 2 x 2 complex system `[[a, b], [c, d]] [x; y] = [p; q]` by
/// Gaussian elimination with complete pivoting, perturbing a pivot smaller
/// than `smin` (as `laln2`).
#[allow(clippy::too_many_arguments)] // A 2 x 2 system.
fn solve2<C: LinalgScalar>(a: C, b: C, c: C, d: C, p: C, q: C, smin: C::LinalgReal) -> (C, C) {
    // Pivot on the entry of largest `|re| + |im|`.
    let m = [a.abs1(), b.abs1(), c.abs1(), d.abs1()];
    let mut ip = 0;
    for (idx, &x) in m.iter().enumerate() {
        if x > m[ip] {
            ip = idx;
        }
    }
    // Rows and columns arranged so that the pivot is `u11`.
    let (u11, u12, u21, u22, r1, r2, swap_cols) = match ip {
        0 => (a, b, c, d, p, q, false),
        1 => (b, a, d, c, p, q, true),
        2 => (c, d, a, b, q, p, false),
        _ => (d, c, b, a, q, p, true),
    };
    let tiny = |x: C| {
        if x.abs1() < smin {
            C::from_real(smin)
        } else {
            x
        }
    };
    let u11 = tiny(u11);
    let l21 = u21 / u11;
    let u22 = tiny(u22 - l21 * u12);
    let y2 = (r2 - l21 * r1) / u22;
    let y1 = (r1 - u12 * y2) / u11;
    if swap_cols { (y2, y1) } else { (y1, y2) }
}

/// The right eigenvectors of the real quasi-triangular Schur form `t`,
/// back-transformed by the Schur vectors `z` (`trevc` with `howmny = 'B'`),
/// as complex columns (the conjugate pairs as two conjugate columns).
fn trevc_real_right<R: LinalgFloat>(t: &[R], z: &[R], n: usize) -> Vec<R::Complex> {
    type C<R> = <R as LinalgFloat>::Complex;
    let at = |i: usize, j: usize| i * n + j;
    let cr = |x: R| C::<R>::from_real(x);
    let mut out = vec![C::<R>::ZERO; n * n];
    let mut ki = n;
    while ki > 0 {
        ki -= 1;
        let pair = ki > 0 && t[at(ki, ki - 1)] != R::ZERO;
        let mut x = vec![C::<R>::ZERO; n];
        let (lambda, end, sm) = if !pair {
            let wr = t[at(ki, ki)];
            x[ki] = C::<R>::ONE;
            for k in 0..ki {
                x[k] = cr(-t[at(k, ki)]);
            }
            (cr(wr), ki, smin(n, wr, R::ZERO))
        } else {
            let wr = t[at(ki, ki)];
            let wi = t[at(ki, ki - 1)].abs().sqrt() * t[at(ki - 1, ki)].abs().sqrt();
            if t[at(ki - 1, ki)].abs() >= t[at(ki, ki - 1)].abs() {
                x[ki - 1] = C::<R>::ONE;
                x[ki] = C::<R>::from_parts(R::ZERO, wi / t[at(ki - 1, ki)]);
            } else {
                x[ki - 1] = cr(-wi / t[at(ki, ki - 1)]);
                x[ki] = C::<R>::from_parts(R::ZERO, R::ONE);
            }
            for k in 0..ki - 1 {
                x[k] = -(x[ki - 1].scale(t[at(k, ki - 1)]) + x[ki].scale(t[at(k, ki)]));
            }
            (C::<R>::from_parts(wr, wi), ki - 1, smin(n, wr, wi))
        };
        // Back substitution over the blocks of rows `0..end`.
        let mut j = end;
        while j > 0 {
            j -= 1;
            if j > 0 && t[at(j, j - 1)] != R::ZERO {
                let (y1, y2) = solve2(
                    cr(t[at(j - 1, j - 1)]) - lambda,
                    cr(t[at(j - 1, j)]),
                    cr(t[at(j, j - 1)]),
                    cr(t[at(j, j)]) - lambda,
                    x[j - 1],
                    x[j],
                    sm,
                );
                x[j - 1] = y1;
                x[j] = y2;
                for k in 0..j - 1 {
                    x[k] = x[k] - y1.scale(t[at(k, j - 1)]) - y2.scale(t[at(k, j)]);
                }
                j -= 1;
            } else {
                let mut d = cr(t[at(j, j)]) - lambda;
                if d.abs1() < sm {
                    d = cr(sm);
                }
                let y = x[j] / d;
                x[j] = y;
                for k in 0..j {
                    x[k] = x[k] - y.scale(t[at(k, j)]);
                }
            }
        }
        // `v = Z x`.
        let col = if pair { ki - 1 } else { ki };
        for r in 0..n {
            let mut s = C::<R>::ZERO;
            for (k, &xk) in x.iter().enumerate().take(ki + 1) {
                s = s + xk.scale(z[at(r, k)]);
            }
            out[at(r, col)] = s;
            if pair {
                out[at(r, ki)] = s.conj();
            }
        }
        if pair {
            ki -= 1;
        }
    }
    out
}

/// The left eigenvectors (`u^H T = w u^H`) of the real quasi-triangular
/// Schur form `t`, back-transformed by `z`, as complex columns.
fn trevc_real_left<R: LinalgFloat>(t: &[R], z: &[R], n: usize) -> Vec<R::Complex> {
    type C<R> = <R as LinalgFloat>::Complex;
    let at = |i: usize, j: usize| i * n + j;
    let cr = |x: R| C::<R>::from_real(x);
    let mut out = vec![C::<R>::ZERO; n * n];
    let mut ki = 0;
    while ki < n {
        let pair = ki + 1 < n && t[at(ki + 1, ki)] != R::ZERO;
        let mut x = vec![C::<R>::ZERO; n];
        // `(T^T - lambda) x = 0`, with `lambda = wr - i wi` for a pair.
        let (lambda, start, sm) = if !pair {
            let wr = t[at(ki, ki)];
            x[ki] = C::<R>::ONE;
            for k in ki + 1..n {
                x[k] = cr(-t[at(ki, k)]);
            }
            (cr(wr), ki + 1, smin(n, wr, R::ZERO))
        } else {
            let wr = t[at(ki, ki)];
            let wi = t[at(ki, ki + 1)].abs().sqrt() * t[at(ki + 1, ki)].abs().sqrt();
            if t[at(ki, ki + 1)].abs() >= t[at(ki + 1, ki)].abs() {
                x[ki] = cr(wi / t[at(ki, ki + 1)]);
                x[ki + 1] = C::<R>::from_parts(R::ZERO, R::ONE);
            } else {
                x[ki] = C::<R>::ONE;
                x[ki + 1] = C::<R>::from_parts(R::ZERO, -wi / t[at(ki + 1, ki)]);
            }
            for k in ki + 2..n {
                x[k] = -(x[ki].scale(t[at(ki, k)]) + x[ki + 1].scale(t[at(ki + 1, k)]));
            }
            (C::<R>::from_parts(wr, -wi), ki + 2, smin(n, wr, wi))
        };
        // Forward substitution over the blocks of rows `start..n` of `T^T`.
        let mut j = start;
        while j < n {
            if j + 1 < n && t[at(j + 1, j)] != R::ZERO {
                let (y1, y2) = solve2(
                    cr(t[at(j, j)]) - lambda,
                    cr(t[at(j + 1, j)]),
                    cr(t[at(j, j + 1)]),
                    cr(t[at(j + 1, j + 1)]) - lambda,
                    x[j],
                    x[j + 1],
                    sm,
                );
                x[j] = y1;
                x[j + 1] = y2;
                for k in j + 2..n {
                    x[k] = x[k] - y1.scale(t[at(j, k)]) - y2.scale(t[at(j + 1, k)]);
                }
                j += 2;
            } else {
                let mut d = cr(t[at(j, j)]) - lambda;
                if d.abs1() < sm {
                    d = cr(sm);
                }
                let y = x[j] / d;
                x[j] = y;
                for k in j + 1..n {
                    x[k] = x[k] - y.scale(t[at(j, k)]);
                }
                j += 1;
            }
        }
        for r in 0..n {
            let mut s = C::<R>::ZERO;
            for (k, &xk) in x.iter().enumerate().skip(ki) {
                s = s + xk.scale(z[at(r, k)]);
            }
            out[at(r, ki)] = s;
            if pair {
                out[at(r, ki + 1)] = s.conj();
            }
        }
        ki += if pair { 2 } else { 1 };
    }
    out
}

// --- complex matrices (`zgeev`) -------------------------------------------

fn geev_complex<C: LinalgScalar>(mut a: Vec<C>, n: usize, wantvl: bool, wantvr: bool) -> Geev<C> {
    let (ilo, ihi, scale) = gebal(&mut a, n, false);
    let taus = gehd2(&mut a, n, ilo, ihi);
    let wantz = wantvl || wantvr;
    let mut z = if wantz {
        orghr(&a, n, ilo, ihi, &taus)
    } else {
        Vec::new()
    };
    let mut w = vec![C::ZERO; n];
    for i in (0..ilo).chain(ihi + 1..n) {
        w[i] = a[i * n + i];
    }
    if n > 0 && !lahqr_complex(wantz, wantz, n, ilo, ihi, &mut a, &mut w, &mut z) {
        return None;
    }
    let kind = vec![Kind::Complex; n];
    let mut vl = Vec::new();
    let mut vr = Vec::new();
    // `gebak` works on complex columns of the real type's complex type,
    // which is `C` here.
    let scale_r = scale;
    if wantvr {
        vr = trevc_complex(&a, &z, n, false);
        gebak_c(&mut vr, n, ilo, ihi, &scale_r, false);
        normalize(&mut vr, n, &kind);
    }
    if wantvl {
        vl = trevc_complex(&a, &z, n, true);
        gebak_c(&mut vl, n, ilo, ihi, &scale_r, true);
        normalize(&mut vl, n, &kind);
    }
    Some((w, vl, vr))
}

/// `gebak` on complex columns of type `C` (`gebak` is written for the
/// complex type of a real type, which `C` is, but the compiler cannot see
/// it).
fn gebak_c<C: LinalgScalar>(
    v: &mut [C],
    n: usize,
    ilo: usize,
    ihi: usize,
    scale: &[C::LinalgReal],
    left: bool,
) {
    if n == 0 {
        return;
    }
    if ilo != ihi {
        for (i, &sc) in scale.iter().enumerate().take(ihi + 1).skip(ilo) {
            let s = if left { C::LinalgReal::ONE / sc } else { sc };
            for c in 0..n {
                v[i * n + c] = v[i * n + c].scale(s);
            }
        }
    }
    for ii in 0..n {
        let i = if ii >= ilo && ii <= ihi {
            continue;
        } else if ii < ilo {
            ilo - 1 - ii
        } else {
            ii
        };
        let k = scale[i].re_index();
        if k == i {
            continue;
        }
        for c in 0..n {
            v.swap(i * n + c, k * n + c);
        }
    }
}

/// LAPACK's `zlahqr` (see [`lahqr_real`]): the complex Schur form by the
/// single-shift QR algorithm.
#[allow(clippy::too_many_arguments)] // The arguments of LAPACK's routine.
fn lahqr_complex<C: LinalgScalar>(
    wantt: bool,
    wantz: bool,
    n: usize,
    ilo: usize,
    ihi: usize,
    h: &mut [C],
    w: &mut [C],
    z: &mut [C],
) -> bool {
    let rzero = C::LinalgReal::ZERO;
    let half: C::LinalgReal = from_f64(0.5);
    let dat1: C::LinalgReal = from_f64(0.75);
    const KEXSH: usize = 10;
    let at = |i: usize, j: usize| i * n + j;
    let cr = |x: C::LinalgReal| C::from_real(x);
    if ilo == ihi {
        w[ilo] = h[at(ilo, ilo)];
        return true;
    }
    for j in ilo..ihi.saturating_sub(2) {
        h[at(j + 2, j)] = C::ZERO;
        h[at(j + 3, j)] = C::ZERO;
    }
    if ilo + 2 <= ihi {
        h[at(ihi, ihi - 2)] = C::ZERO;
    }
    let (jlo, jhi) = if wantt { (0, n - 1) } else { (ilo, ihi) };
    // Make the subdiagonal real.
    for i in ilo + 1..=ihi {
        if h[at(i, i - 1)].im() != rzero {
            let sc = h[at(i, i - 1)].div_real(h[at(i, i - 1)].abs1());
            let sc = sc.conj().div_real(sc.abs());
            h[at(i, i - 1)] = cr(h[at(i, i - 1)].abs());
            for j in i..=jhi {
                h[at(i, j)] = sc * h[at(i, j)];
            }
            for j in jlo..=jhi.min(i + 1) {
                h[at(j, i)] = sc.conj() * h[at(j, i)];
            }
            if wantz {
                for j in 0..n {
                    z[at(j, i)] = sc.conj() * z[at(j, i)];
                }
            }
        }
    }
    let nh = ihi - ilo + 1;
    let safmin = C::LinalgReal::MIN_POSITIVE;
    let ulp = C::LinalgReal::EPSILON;
    let smlnum = safmin * (from_f64::<C::LinalgReal>(nh as f64) / ulp);
    let (mut i1, mut i2) = (0usize, n - 1);
    let itmax = 30 * nh.max(10);
    let mut kdefl = 0usize;
    let max = |a: C::LinalgReal, b: C::LinalgReal| if b > a { b } else { a };
    let min = |a: C::LinalgReal, b: C::LinalgReal| if b < a { b } else { a };
    let mut i = ihi as isize;
    while i >= ilo as isize {
        let iu = i as usize;
        let mut l = ilo;
        let mut converged = false;
        for _its in 0..=itmax {
            let mut k = iu;
            while k > l {
                if h[at(k, k - 1)].abs1() <= smlnum {
                    break;
                }
                let mut tst = h[at(k - 1, k - 1)].abs1() + h[at(k, k)].abs1();
                if tst == rzero {
                    if k >= ilo + 2 {
                        tst = tst + h[at(k - 1, k - 2)].re().abs();
                    }
                    if k < ihi {
                        tst = tst + h[at(k + 1, k)].re().abs();
                    }
                }
                if h[at(k, k - 1)].re().abs() <= ulp * tst {
                    let ab = max(h[at(k, k - 1)].abs1(), h[at(k - 1, k)].abs1());
                    let ba = min(h[at(k, k - 1)].abs1(), h[at(k - 1, k)].abs1());
                    let diff = h[at(k - 1, k - 1)] - h[at(k, k)];
                    let aa = max(h[at(k, k)].abs1(), diff.abs1());
                    let bb = min(h[at(k, k)].abs1(), diff.abs1());
                    let s = aa + ab;
                    if ba * (ab / s) <= max(smlnum, ulp * (bb * (aa / s))) {
                        break;
                    }
                }
                k -= 1;
            }
            l = k;
            if l > ilo {
                h[at(l, l - 1)] = C::ZERO;
            }
            if l >= iu {
                converged = true;
                break;
            }
            kdefl += 1;
            if !wantt {
                i1 = l;
                i2 = iu;
            }
            // The shift.
            let t = if kdefl.is_multiple_of(2 * KEXSH) {
                let s = dat1 * h[at(iu, iu - 1)].re().abs();
                cr(s) + h[at(iu, iu)]
            } else if kdefl.is_multiple_of(KEXSH) {
                let s = dat1 * h[at(l + 1, l)].re().abs();
                cr(s) + h[at(l, l)]
            } else {
                let mut tt = h[at(iu, iu)];
                let u = h[at(iu - 1, iu)].csqrt() * h[at(iu, iu - 1)].csqrt();
                let mut s = u.abs1();
                if s != rzero {
                    let x = (h[at(iu - 1, iu - 1)] - tt).scale(half);
                    let sx = x.abs1();
                    s = max(s, x.abs1());
                    let xs = x.div_real(s);
                    let us = u.div_real(s);
                    let mut y = (xs * xs + us * us).csqrt().scale(s);
                    if sx > rzero {
                        let xsx = x.div_real(sx);
                        if xsx.re() * y.re() + xsx.im() * y.im() < rzero {
                            y = -y;
                        }
                    }
                    tt = tt - u * (u / (x + y));
                }
                tt
            };
            // Look for two consecutive small subdiagonal elements.
            let mut v = [C::ZERO; 2];
            let mut m = iu - 1;
            let mut found = false;
            while m > l {
                let h11 = h[at(m, m)];
                let h22 = h[at(m + 1, m + 1)];
                let h11s = h11 - t;
                let h21 = h[at(m + 1, m)].re();
                let s = h11s.abs1() + h21.abs();
                let h11s = h11s.div_real(s);
                let h21 = h21 / s;
                v[0] = h11s;
                v[1] = cr(h21);
                let h10 = h[at(m, m - 1)].re();
                if h10.abs() * h21.abs() <= ulp * (h11s.abs1() * (h11.abs1() + h22.abs1())) {
                    found = true;
                    break;
                }
                m -= 1;
            }
            if !found {
                m = l;
                let h11 = h[at(l, l)];
                let h11s = h11 - t;
                let h21 = h[at(l + 1, l)].re();
                let s = h11s.abs1() + h21.abs();
                v[0] = h11s.div_real(s);
                v[1] = cr(h21 / s);
            }
            // The single-shift QR step.
            for k in m..iu {
                if k > m {
                    v[0] = h[at(k, k - 1)];
                    v[1] = h[at(k + 1, k - 1)];
                }
                let (beta, t1) = {
                    let (head, tail) = v.split_at_mut(1);
                    larfg(head[0], &mut tail[..1])
                };
                v[0] = beta;
                if k > m {
                    h[at(k, k - 1)] = v[0];
                    h[at(k + 1, k - 1)] = C::ZERO;
                }
                let v2 = v[1];
                let t2 = (t1 * v2).re();
                for j in k..=i2 {
                    let sum = t1.conj() * h[at(k, j)] + h[at(k + 1, j)].scale(t2);
                    h[at(k, j)] = h[at(k, j)] - sum;
                    h[at(k + 1, j)] = h[at(k + 1, j)] - sum * v2;
                }
                for j in i1..=(k + 2).min(iu) {
                    let sum = t1 * h[at(j, k)] + h[at(j, k + 1)].scale(t2);
                    h[at(j, k)] = h[at(j, k)] - sum;
                    h[at(j, k + 1)] = h[at(j, k + 1)] - sum * v2.conj();
                }
                if wantz {
                    for j in 0..n {
                        let sum = t1 * z[at(j, k)] + z[at(j, k + 1)].scale(t2);
                        z[at(j, k)] = z[at(j, k)] - sum;
                        z[at(j, k + 1)] = z[at(j, k + 1)] - sum * v2.conj();
                    }
                }
                if k == m && m > l {
                    // Make `H(M+1,M)` real again with a diagonal unitary
                    // transformation.
                    let temp = C::ONE - t1;
                    let temp = temp.div_real(temp.abs());
                    h[at(m + 1, m)] = h[at(m + 1, m)] * temp.conj();
                    if m + 2 <= iu {
                        h[at(m + 2, m + 1)] = h[at(m + 2, m + 1)] * temp;
                    }
                    for j in m..=iu {
                        if j != m + 1 {
                            for c in j + 1..=i2 {
                                h[at(j, c)] = temp * h[at(j, c)];
                            }
                            for r in i1..j {
                                h[at(r, j)] = temp.conj() * h[at(r, j)];
                            }
                            if wantz {
                                for r in 0..n {
                                    z[at(r, j)] = temp.conj() * z[at(r, j)];
                                }
                            }
                        }
                    }
                }
            }
            // Make `H(I,I-1)` real.
            let temp = h[at(iu, iu - 1)];
            if temp.im() != rzero {
                let rtemp = temp.abs();
                h[at(iu, iu - 1)] = cr(rtemp);
                let temp = temp.div_real(rtemp);
                for c in iu + 1..=i2 {
                    h[at(iu, c)] = temp.conj() * h[at(iu, c)];
                }
                for r in i1..iu {
                    h[at(r, iu)] = temp * h[at(r, iu)];
                }
                if wantz {
                    for r in 0..n {
                        z[at(r, iu)] = temp * z[at(r, iu)];
                    }
                }
            }
        }
        if !converged {
            return false;
        }
        w[iu] = h[at(iu, iu)];
        kdefl = 0;
        i = l as isize - 1;
    }
    true
}

/// The right (or, with `left`, left: `u^H T = w u^H`) eigenvectors of the
/// complex upper triangular Schur form `t` (`ztrevc`), back-transformed by
/// `z`.
fn trevc_complex<C: LinalgScalar>(t: &[C], z: &[C], n: usize, left: bool) -> Vec<C> {
    let at = |i: usize, j: usize| i * n + j;
    let ulp = C::LinalgReal::EPSILON;
    let smlnum = C::LinalgReal::MIN_POSITIVE * (from_f64::<C::LinalgReal>(n as f64) / ulp);
    let mut out = vec![C::ZERO; n * n];
    for ki in 0..n {
        let tkk = t[at(ki, ki)];
        let s = ulp * tkk.abs1();
        let sm = if s > smlnum { s } else { smlnum };
        let diag = |j: usize| {
            let d = t[at(j, j)] - tkk;
            if d.abs1() < sm { C::from_real(sm) } else { d }
        };
        let mut x = vec![C::ZERO; n];
        x[ki] = C::ONE;
        if !left {
            for k in 0..ki {
                x[k] = -t[at(k, ki)];
            }
            for j in (0..ki).rev() {
                let y = x[j] / diag(j);
                x[j] = y;
                for k in 0..j {
                    x[k] = x[k] - t[at(k, j)] * y;
                }
            }
            for r in 0..n {
                let mut s = C::ZERO;
                for (k, &xk) in x.iter().enumerate().take(ki + 1) {
                    s = s + z[at(r, k)] * xk;
                }
                out[at(r, ki)] = s;
            }
        } else {
            // `(T - t_kk)^H x = -conj(T(ki, k))` for `k > ki`.
            for k in ki + 1..n {
                x[k] = -t[at(ki, k)].conj();
            }
            for j in ki + 1..n {
                let y = x[j] / diag(j).conj();
                x[j] = y;
                for k in j + 1..n {
                    x[k] = x[k] - t[at(j, k)].conj() * y;
                }
            }
            for r in 0..n {
                let mut s = C::ZERO;
                for (k, &xk) in x.iter().enumerate().skip(ki) {
                    s = s + z[at(r, k)] * xk;
                }
                out[at(r, ki)] = s;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::complex::Complex;

    type Z = Complex<f64>;

    fn matrix(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..n * n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            })
            .collect()
    }

    fn close(a: Z, b: Z, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// Checks `a v = w v` and `u^H a = w u^H` for every eigenvalue, the unit
    /// norms, and the real largest components.
    fn check(a: &[Z], n: usize, w: &[Z], vl: &[Z], vr: &[Z]) {
        for c in 0..n {
            for i in 0..n {
                let mut av = Z::ZERO;
                let mut ua = Z::ZERO;
                for k in 0..n {
                    av = av + a[i * n + k] * vr[k * n + c];
                    ua = ua + vl[k * n + c].conj() * a[k * n + i];
                }
                assert!(close(av, w[c] * vr[i * n + c], 1e-10), "right {c}");
                assert!(close(ua, w[c] * vl[i * n + c].conj(), 1e-10), "left {c}");
            }
            for v in [vl, vr] {
                let norm: f64 = (0..n).map(|r| v[r * n + c].abs2()).sum();
                assert!((norm - 1.0).abs() < 1e-12);
                let k = (0..n)
                    .max_by(|&i, &j| v[i * n + c].abs2().total_cmp(&v[j * n + c].abs2()))
                    .unwrap();
                assert_eq!(v[k * n + c].im, 0.0);
            }
        }
    }

    #[test]
    fn real_matrices() {
        for n in [1, 2, 3, 5, 8] {
            let a = matrix(n, n as u64);
            let (w, vl, vr) = eig(&a, 1, n, true, true);
            let az: Vec<Z> = a.iter().map(|&x| Z::new(x, 0.0)).collect();
            check(&az, n, &w, &vl, &vr);
            // Conjugate pairs: the positive imaginary part first.
            let mut i = 0;
            while i < n {
                if w[i].im != 0.0 {
                    assert!(w[i].im > 0.0);
                    assert_eq!(w[i + 1], w[i].conj());
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let (w2, vl2, vr2) = eig(&a, 1, n, false, false);
            assert!(vl2.is_empty() && vr2.is_empty());
            for (x, y) in w.iter().zip(&w2) {
                assert!(close(*x, *y, 1e-12));
            }
        }
        // A rotation: eigenvalues +-i.
        let (w, _, _) = eig(&[0.0, -1.0, 1.0, 0.0], 1, 2, false, false);
        assert!(close(w[0], Z::new(0.0, 1.0), 1e-15) && close(w[1], Z::new(0.0, -1.0), 1e-15));
        // A triangular matrix (isolated by the balancing's permutations).
        let a = [1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 0.0, 0.0, 6.0];
        let (w, vl, vr) = eig(&a, 1, 3, true, true);
        let az: Vec<Z> = a.iter().map(|&x| Z::new(x, 0.0)).collect();
        check(&az, 3, &w, &vl, &vr);
        let (w, _, _) = eig(&[f64::NAN, 0.0, 0.0, 1.0], 1, 2, false, false);
        assert!(w.iter().all(|x| x.re.is_nan()));
    }

    #[test]
    fn complex_matrices() {
        for n in [1, 2, 3, 6] {
            let re = matrix(n, 30 + n as u64);
            let im = matrix(n, 60 + n as u64);
            let a: Vec<Z> = re.iter().zip(&im).map(|(&r, &i)| Z::new(r, i)).collect();
            let (w, vl, vr) = eig(&a, 1, n, true, true);
            check(&a, n, &w, &vl, &vr);
            for c in 0..n {
                // The largest component is positive.
                let k = (0..n)
                    .max_by(|&i, &j| vr[i * n + c].abs2().total_cmp(&vr[j * n + c].abs2()))
                    .unwrap();
                assert!(vr[k * n + c].re > 0.0);
            }
        }
    }

    #[test]
    fn schur_and_hessenberg_reconstruct() {
        let matmul = |a: &[Z], b: &[Z], n: usize| {
            let mut c = vec![Z::ZERO; n * n];
            for i in 0..n {
                for j in 0..n {
                    for k in 0..n {
                        c[i * n + j] = c[i * n + j] + a[i * n + k] * b[k * n + j];
                    }
                }
            }
            c
        };
        let adj = |a: &[Z], n: usize| {
            let mut t = vec![Z::ZERO; n * n];
            for i in 0..n {
                for j in 0..n {
                    t[j * n + i] = a[i * n + j].conj();
                }
            }
            t
        };
        for n in [1, 2, 4, 6] {
            let a = matrix(n, 90 + n as u64);
            let az: Vec<Z> = a.iter().map(|&x| Z::new(x, 0.0)).collect();
            let (t, z) = schur(&a, 1, n, true);
            let tz: Vec<Z> = t.iter().map(|&x| Z::new(x, 0.0)).collect();
            let zz: Vec<Z> = z.iter().map(|&x| Z::new(x, 0.0)).collect();
            let back = matmul(&matmul(&zz, &tz, n), &adj(&zz, n), n);
            for (x, y) in back.iter().zip(&az) {
                assert!(close(*x, *y, 1e-12));
            }
            // Quasi-triangular: nothing below the subdiagonal.
            for i in 2..n {
                for j in 0..i - 1 {
                    assert_eq!(t[i * n + j], 0.0);
                }
            }
            let (h, taus) = hessenberg(&a, 1, n);
            assert_eq!(taus.len(), n.saturating_sub(1));
            // The Hessenberg part and Q from the reflectors.
            let mut hh = vec![Z::ZERO; n * n];
            for i in 0..n {
                for j in i.saturating_sub(1)..n {
                    hh[i * n + j] = Z::new(h[i * n + j], 0.0);
                }
            }
            let mut q = vec![0.0; n * n];
            for i in 0..n {
                q[i * n + i] = 1.0;
            }
            // `Q = H_0 ... H_{n-2}` applied to the identity with `ormqr` on
            // the shifted reflectors.
            if n > 1 {
                let m = n - 1;
                let mut refl = vec![0.0; m * m];
                for c in 0..m {
                    for r in c + 1..m {
                        refl[r * m + c] = h[(r + 1) * n + c];
                    }
                }
                let mut eye = vec![0.0; m * m];
                for i in 0..m {
                    eye[i * m + i] = 1.0;
                }
                let qb =
                    crate::linalg::ormqr(&refl, &taus, &eye, 1, (m, m, m), (m, m), true, false);
                for r in 0..m {
                    for c in 0..m {
                        q[(r + 1) * n + c + 1] = qb[r * m + c];
                    }
                }
            }
            let qz: Vec<Z> = q.iter().map(|&x| Z::new(x, 0.0)).collect();
            let back = matmul(&matmul(&qz, &hh, n), &adj(&qz, n), n);
            for (x, y) in back.iter().zip(&az) {
                assert!(close(*x, *y, 1e-12));
            }
        }
        // Complex: upper triangular `T` and unitary `Z`.
        let n = 4;
        let re = matrix(n, 7);
        let im = matrix(n, 8);
        let a: Vec<Z> = re.iter().zip(&im).map(|(&r, &i)| Z::new(r, i)).collect();
        let (t, z) = schur(&a, 1, n, true);
        let back = matmul(&matmul(&z, &t, n), &adj(&z, n), n);
        for (x, y) in back.iter().zip(&a) {
            assert!(close(*x, *y, 1e-12));
        }
        for i in 1..n {
            for j in 0..i {
                assert_eq!(t[i * n + j], Z::ZERO);
            }
        }
    }
}
