//! The singular value decomposition by bidiagonalization, as LAPACK's
//! `gesvd`: the reduction to real upper bidiagonal form by Householder
//! reflectors from both sides (`gebd2`, `zgebd2` for complex matrices), the
//! unitary factors of the reduction (`orgbr`), and the implicit
//! zero-shift QR algorithm on the bidiagonal matrix (`bdsqr`), whose
//! rotations are accumulated into the singular vectors.

use super::{LinalgFloat, LinalgScalar, apply_reflector, larfg, orgqr_one};

/// The singular value decomposition `g = U diag(s) V^H` of one row-major
/// `rows x cols` matrix with `rows >= cols`: the singular values in
/// descending order, `U` (`rows x rows`, its first `cols` columns the left
/// singular vectors, the others an orthonormal completion), and `V`
/// (`cols x cols`). Returns `None` if the QR algorithm does not converge.
#[allow(clippy::type_complexity)] // the three factors
pub(super) fn svd_bidiagonal<T: LinalgScalar>(
    g: &[T],
    rows: usize,
    cols: usize,
) -> Option<(Vec<T::LinalgReal>, Vec<T>, Vec<T>)> {
    let (m, n) = (rows, cols);
    let mut a = g.to_vec();
    let mut d = vec![T::LinalgReal::ZERO; n];
    let mut e = vec![T::LinalgReal::ZERO; n.saturating_sub(1)];
    let mut tauq = vec![T::ZERO; n];
    let mut taup = vec![T::ZERO; n.saturating_sub(1)];
    // `gebd2` (`m >= n`): `B = Q^H A P` upper bidiagonal.
    for i in 0..n {
        // `H(i)` annihilates `A[i + 1.., i]`.
        let mut x: Vec<T> = (i + 1..m).map(|r| a[r * n + i]).collect();
        let (beta, tau) = larfg(a[i * n + i], &mut x);
        for (r, v) in (i + 1..m).zip(&x) {
            a[r * n + i] = *v;
        }
        d[i] = beta.re();
        tauq[i] = tau;
        // `A[i.., i + 1..] = H(i)^H A[i.., i + 1..]`.
        apply_reflector(&mut a, n, m, i, i, tau.conj(), i + 1, n);
        a[i * n + i] = T::from_real(d[i]);
        if i + 1 < n {
            // `G(i)` annihilates `A[i, i + 2..]`: `larfg` on the conjugated
            // row (LAPACK's `lacgv`), applied from the right.
            let alpha = a[i * n + i + 1].conj();
            let mut x: Vec<T> = (i + 2..n).map(|c| a[i * n + c].conj()).collect();
            let (beta, tau) = larfg(alpha, &mut x);
            e[i] = beta.re();
            taup[i] = tau;
            let mut v = Vec::with_capacity(n - i - 1);
            v.push(T::ONE);
            v.extend_from_slice(&x);
            // `A[i + 1.., i + 1..] = A[i + 1.., i + 1..] (I - tau v v^H)`.
            for r in i + 1..m {
                let row = &mut a[r * n + i + 1..(r + 1) * n];
                let w = row.iter().zip(&v).fold(T::ZERO, |s, (&y, &vj)| s + y * vj);
                let tw = tau * w;
                for (y, &vj) in row.iter_mut().zip(&v) {
                    *y = *y - tw * vj.conj();
                }
            }
            for (c, &xc) in (i + 2..n).zip(&x) {
                a[i * n + c] = xc.conj();
            }
            a[i * n + i + 1] = T::from_real(e[i]);
        }
    }
    // `Q = H(0) ... H(n - 1)` (`m x m`).
    let mut q = vec![T::ZERO; m * m];
    for r in 0..m {
        for c in 0..n.min(r) {
            q[r * m + c] = a[r * n + c];
        }
    }
    orgqr_one(&mut q, m, m, &tauq);
    // `P = G(0) ... G(n - 2)` (`n x n`), built from the identity by
    // applying the reflectors from the left, last first.
    let mut p = vec![T::ZERO; n * n];
    for i in 0..n {
        p[i * n + i] = T::ONE;
    }
    for i in (0..n.saturating_sub(1)).rev() {
        let tau = taup[i];
        if tau == T::ZERO {
            continue;
        }
        let first = i + 1;
        let v: Vec<T> = (first..n)
            .map(|c| {
                if c == first {
                    T::ONE
                } else {
                    a[i * n + c].conj()
                }
            })
            .collect();
        let mut w = vec![T::ZERO; n];
        for (r, &vr) in (first..n).zip(&v) {
            let vr = vr.conj();
            for (wc, &x) in w.iter_mut().zip(&p[r * n..(r + 1) * n]) {
                *wc = *wc + vr * x;
            }
        }
        for (r, &vr) in (first..n).zip(&v) {
            let tv = tau * vr;
            for (x, &wc) in p[r * n..(r + 1) * n].iter_mut().zip(&w) {
                *x = *x - tv * wc;
            }
        }
    }
    // The rotations act on the columns of `U` (the first `n` columns of
    // `Q`), kept as the rows of `ut = U^T`, and on the rows of `vt = P^H`.
    let mut ut = vec![T::ZERO; n * m];
    for r in 0..m {
        for c in 0..n {
            ut[c * m + r] = q[r * m + c];
        }
    }
    let mut vt = vec![T::ZERO; n * n];
    for r in 0..n {
        for c in 0..n {
            vt[r * n + c] = p[c * n + r].conj();
        }
    }
    if !bdsqr(&mut d, &mut e, &mut vt, n, &mut ut, m) {
        return None;
    }
    for c in 0..n {
        for r in 0..m {
            q[r * m + c] = ut[c * m + r];
        }
    }
    let mut v = vec![T::ZERO; n * n];
    for r in 0..n {
        for c in 0..n {
            v[r * n + c] = vt[c * n + r].conj();
        }
    }
    Some((d, q, v))
}

/// The rotations of LAPACK's `lasr` with `pivot = 'V'` on the vectors
/// `first..first + c.len() + 1` of `x` (contiguous, of length `len`): the
/// rotation `j` turns the pair `(p, q) = (first + j, first + j + 1)` into
/// `(s q + c p, c q - s p)`, in increasing `j` if `forward`, decreasing
/// otherwise. On the rows of `VT` this is `side = 'L'`; on the rows of `U^T`
/// (the columns of `U`), `side = 'R'`.
fn lasr<T: LinalgScalar>(
    x: &mut [T],
    len: usize,
    first: usize,
    c: &[T::LinalgReal],
    s: &[T::LinalgReal],
    forward: bool,
) {
    let mut step = |j: usize| {
        let (ct, st) = (c[j], s[j]);
        if ct == T::LinalgReal::ONE && st == T::LinalgReal::ZERO {
            return;
        }
        let p = first + j;
        let (head, tail) = x.split_at_mut((p + 1) * len);
        for (xp, xq) in head[p * len..].iter_mut().zip(tail[..len].iter_mut()) {
            let temp = *xq;
            *xq = temp.scale(ct) - xp.scale(st);
            *xp = temp.scale(st) + xp.scale(ct);
        }
    };
    if forward {
        (0..c.len()).for_each(&mut step);
    } else {
        (0..c.len()).rev().for_each(&mut step);
    }
}

/// BLAS's `rot` on the vectors `p < q` of `x` (of length `len`):
/// `(c p + s q, c q - s p)`.
fn rot<T: LinalgScalar>(
    x: &mut [T],
    len: usize,
    p: usize,
    q: usize,
    c: T::LinalgReal,
    s: T::LinalgReal,
) {
    let (head, tail) = x.split_at_mut(q * len);
    for (xp, xq) in head[p * len..(p + 1) * len]
        .iter_mut()
        .zip(tail[..len].iter_mut())
    {
        let (a, b) = (*xp, *xq);
        *xp = a.scale(c) + b.scale(s);
        *xq = b.scale(c) - a.scale(s);
    }
}

/// LAPACK's `las2`: the singular values `(ssmin, ssmax)` of the upper
/// triangular 2 x 2 matrix `[f g; 0 h]`.
fn las2<R: LinalgFloat>(f: R, g: R, h: R) -> (R, R) {
    let one = R::ONE;
    let two = one + one;
    let (fa, ga, ha) = (f.abs(), g.abs(), h.abs());
    let (fhmn, fhmx) = if fa < ha { (fa, ha) } else { (ha, fa) };
    if fhmn == R::ZERO {
        let ssmax = if fhmx == R::ZERO {
            ga
        } else {
            let (lo, hi) = if fhmx < ga { (fhmx, ga) } else { (ga, fhmx) };
            let r = lo / hi;
            hi * (one + r * r).sqrt()
        };
        return (R::ZERO, ssmax);
    }
    if ga < fhmx {
        let as_ = one + fhmn / fhmx;
        let at = (fhmx - fhmn) / fhmx;
        let au = (ga / fhmx) * (ga / fhmx);
        let c = two / ((as_ * as_ + au).sqrt() + (at * at + au).sqrt());
        (fhmn * c, fhmx / c)
    } else {
        let au = fhmx / ga;
        if au == R::ZERO {
            ((fhmn * fhmx) / ga, ga)
        } else {
            let as_ = one + fhmn / fhmx;
            let at = (fhmx - fhmn) / fhmx;
            let c = one
                / ((one + (as_ * au) * (as_ * au)).sqrt() + (one + (at * au) * (at * au)).sqrt());
            let ssmin = (fhmn * c) * au;
            (ssmin + ssmin, ga / (c + c))
        }
    }
}

/// The singular value decomposition of the upper triangular 2 x 2 matrix
/// `[f g; 0 h]` (LAPACK's `lasv2`): `(ssmin, ssmax, snr, csr, snl, csl)`
/// with `[csl snl; -snl csl] [f g; 0 h] [csr -snr; snr csr] = diag(ssmax,
/// ssmin)`.
#[allow(clippy::many_single_char_names)] // LAPACK's names
fn lasv2<R: LinalgFloat>(f: R, g: R, h: R) -> (R, R, R, R, R, R) {
    let one = R::ONE;
    let two = one + one;
    let four = two + two;
    let half = one / two;
    let sign = |a: R, b: R| a.abs().copysign(b);
    let mut ft = f;
    let mut fa = ft.abs();
    let mut ht = h;
    let mut ha = h.abs();
    let mut pmax = 1;
    let swap = ha > fa;
    if swap {
        pmax = 3;
        std::mem::swap(&mut ft, &mut ht);
        std::mem::swap(&mut fa, &mut ha);
    }
    let gt = g;
    let ga = gt.abs();
    let (mut ssmin, mut ssmax, mut clt, mut crt, mut slt, mut srt);
    if ga == R::ZERO {
        ssmin = ha;
        ssmax = fa;
        clt = one;
        crt = one;
        slt = R::ZERO;
        srt = R::ZERO;
    } else {
        let mut gasmal = true;
        ssmin = R::ZERO;
        ssmax = R::ZERO;
        clt = one;
        crt = one;
        slt = R::ZERO;
        srt = R::ZERO;
        if ga > fa {
            pmax = 2;
            if fa / ga < R::EPSILON / two {
                gasmal = false;
                ssmax = ga;
                ssmin = if ha > one {
                    fa / (ga / ha)
                } else {
                    (fa / ga) * ha
                };
                clt = one;
                slt = ht / gt;
                srt = one;
                crt = ft / gt;
            }
        }
        if gasmal {
            let dd = fa - ha;
            let mut l = if dd == fa { one } else { dd / fa };
            let m = gt / ft;
            let mut t = two - l;
            let mm = m * m;
            let tt = t * t;
            let s = (tt + mm).sqrt();
            let r = if l == R::ZERO {
                m.abs()
            } else {
                (l * l + mm).sqrt()
            };
            let a = half * (s + r);
            ssmin = ha / a;
            ssmax = fa * a;
            if mm == R::ZERO {
                if l == R::ZERO {
                    t = sign(two, ft) * sign(one, gt);
                } else {
                    t = gt / sign(dd, ft) + m / t;
                }
            } else {
                t = (m / (s + t) + m / (r + l)) * (one + a);
            }
            l = (t * t + four).sqrt();
            crt = two / l;
            srt = t / l;
            clt = (crt + srt * m) / a;
            slt = (ht / ft) * srt / a;
        }
    }
    let (csl, snl, csr, snr) = if swap {
        (srt, crt, slt, clt)
    } else {
        (clt, slt, crt, srt)
    };
    let tsign = match pmax {
        1 => sign(one, csr) * sign(one, csl) * sign(one, f),
        2 => sign(one, snr) * sign(one, csl) * sign(one, g),
        _ => sign(one, snr) * sign(one, snl) * sign(one, h),
    };
    ssmax = sign(ssmax, tsign);
    ssmin = sign(ssmin, tsign * sign(one, f) * sign(one, h));
    (ssmin, ssmax, snr, csr, snl, csl)
}

/// LAPACK's `lartg` (the 2023 version): `(c, s, r)` with `[c s; -s c]
/// [f; g] = [r; 0]`.
fn lartg<R: LinalgFloat>(f: R, g: R) -> (R, R, R) {
    super::tridiagonal::lartg_r(f, g)
}

/// LAPACK's `bdsqr` on the upper bidiagonal matrix of the diagonal `d` and
/// the superdiagonal `e` (`n x n`), with the right rotations applied to the
/// rows of `vt` (`n` rows of `n`) and the left ones to the rows of `ut`
/// (`n` rows of `nru`, the columns of `U`). On exit `d` holds the singular
/// values in decreasing order. Returns false if the algorithm does not
/// converge.
#[allow(clippy::too_many_lines, clippy::many_single_char_names)] // a transcription of `bdsqr`
fn bdsqr<T: LinalgScalar>(
    d0: &mut [T::LinalgReal],
    e0: &mut [T::LinalgReal],
    vt: &mut [T],
    n: usize,
    ut: &mut [T],
    nru: usize,
) -> bool {
    type R<T> = <T as LinalgScalar>::LinalgReal;
    if n == 0 {
        return true;
    }
    let ncvt = n;
    let one = R::<T>::ONE;
    let zero = R::<T>::ZERO;
    let ten = super::from_f64::<R<T>>(10.0);
    let hndrd = super::from_f64::<R<T>>(100.0);
    let hndrth = one / hndrd;
    let maxitr: usize = 6;
    // 1-based copies, as in LAPACK.
    let mut d = vec![zero; n + 1];
    let mut e = vec![zero; n + 1];
    d[1..].copy_from_slice(d0);
    e[1..n].copy_from_slice(e0);
    let mut converged = true;
    if n > 1 {
        let nm1 = n - 1;
        let mut work = vec![zero; 4 * nm1 + 1];
        let (w1, w2, w3, w4) = (0, nm1, 2 * nm1, 3 * nm1);
        let eps = R::<T>::EPSILON / (one + one); // `dlamch('Epsilon')`
        let unfl = R::<T>::MIN_POSITIVE;
        let tolmul = {
            let t = super::from_f64::<R<T>>(crate::cast::<R<T>, f64>(eps).powf(-0.125));
            let t = if hndrd < t { hndrd } else { t };
            if ten > t { ten } else { t }
        };
        let tol = tolmul * eps;
        let fmax = |a: R<T>, b: R<T>| if a < b { b } else { a };
        let fmin = |a: R<T>, b: R<T>| if b < a { b } else { a };
        let n_real = super::from_f64::<R<T>>(n as f64);
        let maxitr_real = super::from_f64::<R<T>>(maxitr as f64);
        // `tol >= 0`: relative accuracy.
        let mut sminoa = d[1].abs();
        if sminoa != zero {
            let mut mu = sminoa;
            for i in 2..=n {
                mu = d[i].abs() * (mu / (mu + e[i - 1].abs()));
                sminoa = fmin(sminoa, mu);
                if sminoa == zero {
                    break;
                }
            }
        }
        sminoa = sminoa / n_real.sqrt();
        let thresh = fmax(tol * sminoa, maxitr_real * (n_real * (n_real * unfl)));
        let maxitdivn = maxitr * n;
        let mut iterdivn = 0;
        let mut iter: isize = -1;
        let mut oldll: isize = -1;
        let mut oldm: isize = -1;
        let mut idir = 0;
        let mut m = n;
        'main: loop {
            if m <= 1 {
                break;
            }
            if iter >= n as isize {
                iter -= n as isize;
                iterdivn += 1;
                if iterdivn >= maxitdivn {
                    converged = false;
                    break;
                }
            }
            // Find the diagonal block to work on.
            let mut smax = d[m].abs();
            let mut ll = 0;
            let mut split = false;
            for lll in 1..m {
                ll = m - lll;
                let abss = d[ll].abs();
                let abse = e[ll].abs();
                if abse <= thresh || abse == zero {
                    split = true;
                    break;
                }
                smax = fmax(smax, fmax(abss, abse));
            }
            if split {
                e[ll] = zero;
                if ll == m - 1 {
                    m -= 1;
                    continue;
                }
            } else {
                ll = 0;
            }
            ll += 1;
            // A 2 x 2 block.
            if ll == m - 1 {
                let (sigmn, sigmx, sinr, cosr, sinl, cosl) = lasv2(d[m - 1], e[m - 1], d[m]);
                d[m - 1] = sigmx;
                e[m - 1] = zero;
                d[m] = sigmn;
                rot(vt, ncvt, m - 2, m - 1, cosr, sinr);
                rot(ut, nru, m - 2, m - 1, cosl, sinl);
                m -= 2;
                continue;
            }
            // Choose the direction for a new submatrix.
            if ll as isize > oldm || (m as isize) < oldll {
                idir = if d[ll].abs() >= d[m].abs() { 1 } else { 2 };
            }
            // Convergence tests.
            let mut smin;
            if idir == 1 {
                if e[m - 1].abs() <= tol.abs() * d[m].abs() {
                    e[m - 1] = zero;
                    continue;
                }
                let mut mu = d[ll].abs();
                smin = mu;
                for lll in ll..m {
                    if e[lll].abs() <= tol * mu {
                        e[lll] = zero;
                        continue 'main;
                    }
                    mu = d[lll + 1].abs() * (mu / (mu + e[lll].abs()));
                    smin = fmin(smin, mu);
                }
            } else {
                if e[ll].abs() <= tol.abs() * d[ll].abs() {
                    e[ll] = zero;
                    continue;
                }
                let mut mu = d[m].abs();
                smin = mu;
                for lll in (ll..m).rev() {
                    if e[lll].abs() <= tol * mu {
                        e[lll] = zero;
                        continue 'main;
                    }
                    mu = d[lll].abs() * (mu / (mu + e[lll].abs()));
                    smin = fmin(smin, mu);
                }
            }
            oldll = ll as isize;
            oldm = m as isize;
            // The shift.
            let mut shift;
            if n_real * tol * (smin / smax) <= fmax(eps, hndrth * tol) {
                shift = zero;
            } else {
                let sll;
                if idir == 1 {
                    sll = d[ll].abs();
                    shift = las2(d[m - 1], e[m - 1], d[m]).0;
                } else {
                    sll = d[m].abs();
                    shift = las2(d[ll], e[ll], d[ll + 1]).0;
                }
                if sll > zero && (shift / sll) * (shift / sll) < eps {
                    shift = zero;
                }
            }
            iter += (m - ll) as isize;
            let count = m - ll;
            if shift == zero {
                // The zero-shift QR sweep.
                if idir == 1 {
                    let mut cs = one;
                    let mut oldcs = one;
                    let mut oldsn = zero;
                    for i in ll..m {
                        let (c, sn, r) = lartg(d[i] * cs, e[i]);
                        cs = c;
                        if i > ll {
                            e[i - 1] = oldsn * r;
                        }
                        let (oc, os, di) = lartg(oldcs * r, d[i + 1] * sn);
                        oldcs = oc;
                        oldsn = os;
                        d[i] = di;
                        let k = i - ll;
                        work[w1 + k] = cs;
                        work[w2 + k] = sn;
                        work[w3 + k] = oldcs;
                        work[w4 + k] = oldsn;
                    }
                    let h = d[m] * cs;
                    d[m] = h * oldcs;
                    e[m - 1] = h * oldsn;
                    lasr(
                        vt,
                        ncvt,
                        ll - 1,
                        &work[w1..w1 + count],
                        &work[w2..w2 + count],
                        true,
                    );
                    lasr(
                        ut,
                        nru,
                        ll - 1,
                        &work[w3..w3 + count],
                        &work[w4..w4 + count],
                        true,
                    );
                    if e[m - 1].abs() <= thresh {
                        e[m - 1] = zero;
                    }
                } else {
                    let mut cs = one;
                    let mut oldcs = one;
                    let mut oldsn = zero;
                    for i in (ll + 1..=m).rev() {
                        let (c, sn, r) = lartg(d[i] * cs, e[i - 1]);
                        cs = c;
                        if i < m {
                            e[i] = oldsn * r;
                        }
                        let (oc, os, di) = lartg(oldcs * r, d[i - 1] * sn);
                        oldcs = oc;
                        oldsn = os;
                        d[i] = di;
                        let k = i - ll - 1;
                        work[w1 + k] = cs;
                        work[w2 + k] = -sn;
                        work[w3 + k] = oldcs;
                        work[w4 + k] = -oldsn;
                    }
                    let h = d[ll] * cs;
                    d[ll] = h * oldcs;
                    e[ll] = h * oldsn;
                    lasr(
                        vt,
                        ncvt,
                        ll - 1,
                        &work[w3..w3 + count],
                        &work[w4..w4 + count],
                        false,
                    );
                    lasr(
                        ut,
                        nru,
                        ll - 1,
                        &work[w1..w1 + count],
                        &work[w2..w2 + count],
                        false,
                    );
                    if e[ll].abs() <= thresh {
                        e[ll] = zero;
                    }
                }
            } else if idir == 1 {
                // The shifted QR sweep, chasing the bulge down.
                let mut f = (d[ll].abs() - shift) * (one.copysign(d[ll]) + shift / d[ll]);
                let mut g = e[ll];
                for i in ll..m {
                    let (cosr, sinr, r) = lartg(f, g);
                    if i > ll {
                        e[i - 1] = r;
                    }
                    f = cosr * d[i] + sinr * e[i];
                    e[i] = cosr * e[i] - sinr * d[i];
                    g = sinr * d[i + 1];
                    d[i + 1] = cosr * d[i + 1];
                    let (cosl, sinl, r) = lartg(f, g);
                    d[i] = r;
                    f = cosl * e[i] + sinl * d[i + 1];
                    d[i + 1] = cosl * d[i + 1] - sinl * e[i];
                    if i < m - 1 {
                        g = sinl * e[i + 1];
                        e[i + 1] = cosl * e[i + 1];
                    }
                    let k = i - ll;
                    work[w1 + k] = cosr;
                    work[w2 + k] = sinr;
                    work[w3 + k] = cosl;
                    work[w4 + k] = sinl;
                }
                e[m - 1] = f;
                lasr(
                    vt,
                    ncvt,
                    ll - 1,
                    &work[w1..w1 + count],
                    &work[w2..w2 + count],
                    true,
                );
                lasr(
                    ut,
                    nru,
                    ll - 1,
                    &work[w3..w3 + count],
                    &work[w4..w4 + count],
                    true,
                );
                if e[m - 1].abs() <= thresh {
                    e[m - 1] = zero;
                }
            } else {
                // The shifted QR sweep, chasing the bulge up.
                let mut f = (d[m].abs() - shift) * (one.copysign(d[m]) + shift / d[m]);
                let mut g = e[m - 1];
                for i in (ll + 1..=m).rev() {
                    let (cosr, sinr, r) = lartg(f, g);
                    if i < m {
                        e[i] = r;
                    }
                    f = cosr * d[i] + sinr * e[i - 1];
                    e[i - 1] = cosr * e[i - 1] - sinr * d[i];
                    g = sinr * d[i - 1];
                    d[i - 1] = cosr * d[i - 1];
                    let (cosl, sinl, r) = lartg(f, g);
                    d[i] = r;
                    f = cosl * e[i - 1] + sinl * d[i - 1];
                    d[i - 1] = cosl * d[i - 1] - sinl * e[i - 1];
                    if i > ll + 1 {
                        g = sinl * e[i - 2];
                        e[i - 2] = cosl * e[i - 2];
                    }
                    let k = i - ll - 1;
                    work[w1 + k] = cosr;
                    work[w2 + k] = -sinr;
                    work[w3 + k] = cosl;
                    work[w4 + k] = -sinl;
                }
                e[ll] = f;
                if e[ll].abs() <= thresh {
                    e[ll] = zero;
                }
                lasr(
                    vt,
                    ncvt,
                    ll - 1,
                    &work[w3..w3 + count],
                    &work[w4..w4 + count],
                    false,
                );
                lasr(
                    ut,
                    nru,
                    ll - 1,
                    &work[w1..w1 + count],
                    &work[w2..w2 + count],
                    false,
                );
            }
        }
    }
    if !converged {
        return false;
    }
    // Make the singular values positive.
    for i in 1..=n {
        if d[i] == zero {
            d[i] = zero;
        }
        if d[i] < zero {
            d[i] = -d[i];
            for x in &mut vt[(i - 1) * ncvt..i * ncvt] {
                *x = -*x;
            }
        }
    }
    // Sort the singular values into decreasing order (insertion sort).
    for i in 1..n {
        let mut isub = 1;
        let mut smin = d[1];
        for (j, &dj) in d.iter().enumerate().take(n + 2 - i).skip(2) {
            if dj <= smin {
                isub = j;
                smin = dj;
            }
        }
        let last = n + 1 - i;
        if isub != last {
            d[isub] = d[last];
            d[last] = smin;
            for c in 0..ncvt {
                vt.swap((isub - 1) * ncvt + c, (last - 1) * ncvt + c);
            }
            for c in 0..nru {
                ut.swap((isub - 1) * nru + c, (last - 1) * nru + c);
            }
        }
    }
    d0.copy_from_slice(&d[1..]);
    true
}
