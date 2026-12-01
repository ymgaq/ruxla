"""Linear algebra in ruxla functions inside JAX.

Embedded in JAX, ruxla lowers its linear algebra to the custom calls JAX itself
makes (jaxlib's LAPACK handlers on CPU, cuSOLVER on GPU), so the results match
``jax.numpy.linalg`` (bit for bit where the computation around the calls is the
same), and the derivatives through ``ruxla_call`` match JAX's.

The functions come from the Rust example ``export_test_functions``. The tests
run on the default JAX platform (CPU in ``conftest.py``; set
``JAX_PLATFORMS=cuda`` to run them on a GPU).
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import ROOT

if TYPE_CHECKING:
    from ruxla import Package


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory) -> Package:
    import ruxla

    path = tmp_path_factory.mktemp("linalg") / "functions.ruxlapkg"
    subprocess.run(
        ["cargo", "run", "-q", "-p", "ruxla-nn", "--example", "export_test_functions", "--", str(path)],
        cwd=ROOT,
        check=True,
    )
    return ruxla.load(path)


RNG = np.random.default_rng(0)
A = jnp.asarray(RNG.uniform(-3, 3, (4, 4)), jnp.float32)
B = jnp.asarray(RNG.uniform(-3, 3, (4,)), jnp.float32)
TALL = jnp.asarray(RNG.uniform(-3, 3, (4, 3)), jnp.float32)


def on_gpu() -> bool:
    return jax.default_backend() == "gpu"


def test_solve_calls_jaxs_handlers_and_matches_jax(package: Package) -> None:
    solve = jax.jit(lambda a, b: package["linalg_solve"](a, b))
    text = solve.lower(A, B).as_text()
    target = "cusolver_getrf_ffi" if on_gpu() else "lapack_sgetrf_ffi"
    assert target in text
    # The same LU and triangular solves as JAX's.
    np.testing.assert_array_equal(solve(A, B), jax.jit(jnp.linalg.solve)(A, B))


def test_solve_derivatives_and_batches_match_jax(package: Package) -> None:
    def loss(solve: Callable[..., Any]) -> Callable[..., Any]:
        return lambda a, b: jnp.sum(solve(a, b) ** 2)

    expected = jax.grad(loss(jnp.linalg.solve), (0, 1))(A, B)
    got = jax.jit(jax.grad(loss(package["linalg_solve"]), (0, 1)))(A, B)
    for g, e in zip(got, expected):
        np.testing.assert_allclose(g, e, rtol=1e-4, atol=1e-5)
    bs = jnp.stack([B, -B, 2 * B])
    np.testing.assert_allclose(
        jax.vmap(package["linalg_solve"], (None, 0))(A, bs),
        jax.vmap(jnp.linalg.solve, (None, 0))(A, bs),
        rtol=1e-6,
        atol=1e-6,
    )


def align_columns(x: Any, ref: Any) -> np.ndarray:
    """``x`` with each column's sign flipped to agree with ``ref`` at its
    largest component (eigenvectors and singular vectors have no sign)."""
    x, ref = np.asarray(x), np.asarray(ref)
    k = np.argmax(np.abs(ref), axis=0)
    flip = np.sign(x[k, np.arange(x.shape[1])]) != np.sign(ref[k, np.arange(x.shape[1])])
    return np.where(flip, -x, x)


def test_decompositions_match_jax(package: Package) -> None:
    (l, q, r, w, v, u, s, vt), (lu, pivots, perm, det, sign, logdet, inv) = jax.jit(
        lambda a, t: package["linalg_decompositions"](a, t)
    )(A, TALL)
    aat = A @ A.T + 1.0
    close: dict[str, Any] = dict(rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(l, jnp.linalg.cholesky(aat), **close)
    q_ref, r_ref = jnp.linalg.qr(TALL)
    np.testing.assert_allclose(q, q_ref, **close)
    np.testing.assert_allclose(r, r_ref, **close)
    w_ref, v_ref = jnp.linalg.eigh(aat)
    np.testing.assert_allclose(w, w_ref, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(align_columns(v, v_ref), v_ref, **close)
    u_ref, s_ref, vt_ref = jnp.linalg.svd(TALL, full_matrices=False)
    np.testing.assert_allclose(s, s_ref, **close)
    np.testing.assert_allclose(align_columns(u, u_ref), u_ref, **close)
    np.testing.assert_allclose(align_columns(vt.T, vt_ref.T), vt_ref.T, **close)
    lu_ref, pivots_ref, perm_ref = jax.lax.linalg.lu(A)
    np.testing.assert_allclose(lu, lu_ref, **close)
    np.testing.assert_array_equal(pivots, pivots_ref)
    np.testing.assert_array_equal(perm, perm_ref)
    np.testing.assert_allclose(det, jnp.linalg.det(A), **close)
    sign_ref, logdet_ref = jnp.linalg.slogdet(A)
    np.testing.assert_array_equal(sign, sign_ref)
    np.testing.assert_allclose(logdet, logdet_ref, **close)
    np.testing.assert_allclose(inv, jnp.linalg.inv(A), **close)


def align_phases(x: Any, ref: Any) -> tuple[np.ndarray, np.ndarray]:
    """``x`` with each column multiplied by the phase that makes it agree with
    ``ref`` at its largest component (complex eigenvectors and singular vectors
    are defined up to a phase); also returns the phases."""
    x, ref = np.asarray(x), np.asarray(ref)
    cols = np.arange(x.shape[1])
    k = np.argmax(np.abs(ref), axis=0)
    p = ref[k, cols] / x[k, cols]
    p = p / np.abs(p)
    return x * p, p


ZRNG = np.random.default_rng(1)


def crandom(*shape: int) -> jax.Array:
    return jnp.asarray(ZRNG.uniform(-3, 3, shape) + 1j * ZRNG.uniform(-3, 3, shape), jnp.complex64)


ZA = crandom(4, 4)
ZHPD = ZA @ ZA.conj().T + 4 * jnp.eye(4, dtype=jnp.complex64)
ZTALL = crandom(4, 3)
ZB = crandom(4, 2)


def test_complex_linear_algebra_matches_jax(package: Package) -> None:
    f = jax.jit(lambda a, h, t, b: package["linalg_complex"](a, h, t, b))
    text = f.lower(ZA, ZHPD, ZTALL, ZB).as_text()
    if not on_gpu():
        for target in ["cpotrf", "cgeqrf", "cungqr", "cheevd", "cgesdd", "cgetrf", "ctrsm"]:
            assert f"lapack_{target}_ffi" in text, target
    (l, q, r, w, v, u, s, vt), (lu, pivots, perm, x, inv, adj, conj) = f(ZA, ZHPD, ZTALL, ZB)
    close: dict[str, Any] = dict(rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(l, jnp.linalg.cholesky(ZHPD), **close)
    q_ref, r_ref = jnp.linalg.qr(ZTALL)
    np.testing.assert_allclose(q, q_ref, **close)
    np.testing.assert_allclose(r, r_ref, **close)
    w_ref, v_ref = jnp.linalg.eigh(ZHPD)
    assert w.dtype == np.float32 and s.dtype == np.float32
    np.testing.assert_allclose(w, w_ref, **close)
    np.testing.assert_allclose(align_phases(v, v_ref)[0], v_ref, **close)
    u_ref, s_ref, vt_ref = jnp.linalg.svd(ZTALL, full_matrices=False)
    np.testing.assert_allclose(s, s_ref, **close)
    u_aligned, p = align_phases(u, u_ref)
    np.testing.assert_allclose(u_aligned, u_ref, **close)
    np.testing.assert_allclose(np.asarray(vt) * p.conj()[:, None], vt_ref, **close)
    lu_ref, pivots_ref, perm_ref = jax.lax.linalg.lu(ZA)
    np.testing.assert_allclose(lu, lu_ref, **close)
    np.testing.assert_array_equal(pivots, pivots_ref)
    np.testing.assert_array_equal(perm, perm_ref)
    np.testing.assert_allclose(x, jnp.linalg.solve(ZA, ZB), **close)
    np.testing.assert_allclose(inv, jnp.linalg.inv(ZA), **close)
    l_ref = jnp.linalg.cholesky(ZHPD)
    ts = jax.lax.linalg.triangular_solve
    np.testing.assert_allclose(
        adj, ts(l_ref, ZB, left_side=True, lower=True, transpose_a=True, conjugate_a=True), **close
    )
    np.testing.assert_allclose(conj, ts(l_ref, ZB, left_side=True, lower=True, conjugate_a=True), **close)


def test_complex_solve_derivatives_match_jax(package: Package) -> None:
    # A real loss of the complex solve: the derivatives with respect to the
    # complex inputs are JAX's (the conjugate of the Wirtinger derivative).
    def loss(f: Callable[..., Any]) -> Callable[..., Any]:
        return lambda a, b: jnp.sum(jnp.abs(f(a, b)) ** 2)

    def solve(a: jax.Array, b: jax.Array) -> jax.Array:
        return package["linalg_complex"](a, ZHPD, ZTALL, b)[1][3]

    expected = jax.grad(loss(jnp.linalg.solve), (0, 1))(ZA, ZB)
    got = jax.jit(jax.grad(loss(solve), (0, 1)))(ZA, ZB)
    for g, e in zip(got, expected):
        np.testing.assert_allclose(g, e, rtol=1e-3, atol=1e-3)


def test_qr_pivoting_matches_jax(package: Package) -> None:
    f = jax.jit(lambda t: package["linalg_qr_pivoting"](t))
    if not on_gpu():
        assert "lapack_sgeqp3_ffi" in f.lower(TALL).as_text()
    q, r, p = f(TALL)
    q_ref, r_ref, p_ref = jax.lax.linalg.qr(TALL, pivoting=True, full_matrices=False)
    np.testing.assert_array_equal(p, p_ref)
    np.testing.assert_allclose(q, q_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(r, r_ref, rtol=1e-5, atol=1e-5)

    # The derivatives (of a tall matrix, where JAX's rule and ruxla's agree).
    def loss(qr: Callable[..., Any]) -> Callable[[jax.Array], jax.Array]:
        def f(t: jax.Array) -> jax.Array:
            q, r, _ = qr(t)
            return jnp.sum(q * jnp.arange(3.0)) + jnp.sum(r**2)

        return f

    expected = jax.grad(loss(lambda t: jax.lax.linalg.qr(t, pivoting=True, full_matrices=False)))(TALL)
    got = jax.jit(jax.grad(loss(package["linalg_qr_pivoting"])))(TALL)
    np.testing.assert_allclose(got, expected, rtol=1e-3, atol=1e-3)


def test_eig_matches_jax(package: Package) -> None:
    f = jax.jit(lambda a: package["linalg_eig"](a))
    if not on_gpu():
        assert "lapack_sgeev_ffi" in f.lower(A).as_text()
    w, vl, vr = f(A)
    w_ref, vl_ref, vr_ref = jax.lax.linalg.eig(A)
    # LAPACK's order and normalization: compared directly.
    np.testing.assert_allclose(w, w_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(vl, vl_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(vr, vr_ref, rtol=1e-4, atol=1e-4)

    # The derivatives of the eigenvalues.
    def loss(eigvals: Callable[..., Any]) -> Callable[..., Any]:
        return lambda a: jnp.sum(jnp.abs(eigvals(a)) ** 2)

    expected = jax.grad(loss(lambda a: jax.lax.linalg.eig(a, compute_left_eigenvectors=False, compute_right_eigenvectors=False)[0]))(A)
    got = jax.jit(jax.grad(loss(package["linalg_eigvals"])))(A)
    np.testing.assert_allclose(got, expected, rtol=1e-3, atol=1e-3)



def test_schur_and_hessenberg_match_jax(package: Package) -> None:
    if on_gpu():
        pytest.skip("schur and hessenberg have no GPU implementation (as in JAX)")
    f = jax.jit(lambda a: package["linalg_schur_hessenberg"](a))
    text = f.lower(A).as_text()
    assert "lapack_sgees_ffi" in text and "lapack_sgehrd_ffi" in text
    t, z, h, taus = f(A)
    t_ref, z_ref = jax.lax.linalg.schur(A)
    h_ref, taus_ref = jax.lax.linalg.hessenberg(A)
    # The same LAPACK routines: compared directly (with the signs).
    np.testing.assert_allclose(t, t_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(z, z_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(h, h_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(taus, taus_ref, rtol=1e-5, atol=1e-5)


def test_householder_product_and_ormqr_match_jax(package: Package) -> None:
    f = jax.jit(lambda *xs: package["linalg_householder"](*xs))
    raw_h, raw_taus = jnp.linalg.qr(TALL, mode="raw")
    refl = raw_h.mT
    c = jnp.asarray(RNG.uniform(-3, 3, (4, 2)), jnp.float32)
    text = f.lower(refl, raw_taus, c).as_text()
    prefix = "cusolver_" if on_gpu() else "lapack_s"
    assert f"{prefix}orgqr_ffi" in text and f"{prefix}ormqr_ffi" in text
    q, qc = f(refl, raw_taus, c)
    q_ref = jax.lax.linalg.householder_product(refl, raw_taus)
    qc_ref = jax.lax.linalg.ormqr(refl, raw_taus, c, left=True, transpose=True)
    np.testing.assert_allclose(q, q_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(qc, qc_ref, rtol=1e-5, atol=1e-5)


def tridiagonal(m: int, singular: bool = False) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    rng = np.random.default_rng(m)
    dl, d, du = (jnp.asarray(rng.uniform(-3, 3, (m,)), jnp.float32) for _ in range(3))
    if singular:
        # The second row twice the first.
        dl = dl.at[1].set(2 * d[0])
        d = d.at[1].set(2 * du[0])
        du = du.at[1].set(0.0)
    b = jnp.asarray(rng.uniform(-3, 3, (m, 2)), jnp.float32)
    return dl, d, du, b


@pytest.mark.parametrize(
    "name, m, perturb",
    [
        ("linalg_tridiagonal_solve", 4, False),
        ("linalg_tridiagonal_solve_perturbed", 4, True),
        ("linalg_tridiagonal_solve_2", 2, False),
    ],
)
def test_tridiagonal_solve_matches_jax(package: Package, name: str, m: int, perturb: bool) -> None:
    f = jax.jit(lambda *xs: package[name](*xs))
    args = tridiagonal(m)
    text = f.lower(*args).as_text()
    if on_gpu():
        target = "cu_tridiagonal_solve_perturbed" if perturb else "cusparse_gtsv2_ffi"
        assert (target in text) == (perturb or m > 2)
    else:
        assert ("tridiagonal_solve_perturbed_ffi" if perturb else "lapack_sgtsv_ffi") in text

    def reference(dl: jax.Array, d: jax.Array, du: jax.Array, b: jax.Array) -> jax.Array:
        return jax.lax.linalg.tridiagonal_solve(dl, d, du, b, perturb_singular=perturb)

    np.testing.assert_allclose(f(*args), reference(*args), rtol=1e-5, atol=1e-5)
    if perturb:
        singular = tridiagonal(m, singular=True)
        np.testing.assert_allclose(f(*singular), reference(*singular), rtol=1e-3)

    # The derivatives in all the inputs.
    def loss(solve: Callable[..., Any]) -> Callable[..., Any]:
        return lambda *xs: jnp.sum(solve(*xs) * jnp.arange(1.0, 2 * m + 1).reshape(m, 2))

    expected = jax.grad(loss(reference), argnums=(0, 1, 2, 3))(*args)
    got = jax.jit(jax.grad(loss(package[name]), argnums=(0, 1, 2, 3)))(*args)
    for g, e in zip(got, expected):
        np.testing.assert_allclose(g, e, rtol=1e-3, atol=1e-3)


def test_tridiagonal_matches_jax(package: Package) -> None:
    f = jax.jit(lambda a: package["linalg_tridiagonal"](a))
    text = f.lower(A).as_text()
    assert ("cusolver_sytrd_ffi" if on_gpu() else "lapack_ssytrd_ffi") in text
    got = f(A)
    expected = [*jax.lax.linalg.tridiagonal(A, lower=True), *jax.lax.linalg.tridiagonal(A, lower=False)]
    for g, e in zip(got, expected, strict=True):
        np.testing.assert_allclose(g, e, rtol=1e-5, atol=1e-5)


def test_cholesky_update_matches_jax(package: Package) -> None:
    f = jax.jit(lambda r, w: package["linalg_cholesky_update"](r, w))
    r = jnp.linalg.cholesky(A @ A.T / 4 + jnp.eye(4)).T
    w = B
    if on_gpu():
        assert "cu_cholesky_update_ffi" in f.lower(r, w).as_text()
    np.testing.assert_allclose(f(r, w), jax.lax.linalg.cholesky_update(r, w), rtol=1e-5, atol=1e-5)


def test_symmetric_product_matches_jax(package: Package) -> None:
    f = jax.jit(lambda a, c: package["linalg_symmetric_product"](a, c))
    rng = np.random.default_rng(5)
    a = jnp.asarray(rng.uniform(-3, 3, (2, 4, 3)), jnp.float32)
    c = jnp.asarray(rng.uniform(-3, 3, (2, 4, 4)), jnp.float32)
    if on_gpu():
        assert "cusolver_syrk_ffi" in f.lower(a, c).as_text()
    expected = jax.lax.linalg.symmetric_product(a, c, alpha=2.0, beta=-0.5, symmetrize_output=True)
    np.testing.assert_allclose(f(a, c), expected, rtol=1e-5, atol=1e-5)


def test_subsets_match_jax(package: Package) -> None:
    # JAX implements subset_by_index on TPU only: compare with the slices of
    # the whole decompositions.
    v, w, u, s, vt = jax.jit(lambda a: package["linalg_subsets"](a))(A)
    w_ref, v_ref = jnp.linalg.eigh(A)
    u_ref, s_ref, vt_ref = jnp.linalg.svd(A, full_matrices=False)
    np.testing.assert_allclose(w, w_ref[1:3], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(s, s_ref[:2], rtol=1e-5, atol=1e-5)
    # Vectors up to their signs.
    for got, ref in [(v, v_ref[:, 1:3]), (u, u_ref[:, :2]), (vt.T, vt_ref[:2].T)]:
        np.testing.assert_allclose(np.abs(got), np.abs(ref), rtol=1e-4, atol=1e-4)


def test_algorithms_match_jax(package: Package) -> None:
    f = jax.jit(lambda a: package["linalg_algorithms"](a))
    text = f.lower(A).as_text()
    lin = jax.lax.linalg
    if on_gpu():
        # JAX's choices: gesvd for QR, syevd's algorithm 2 for Jacobi.
        assert "cusolver_gesvd_ffi" in text and "algorithm = 2 : ui8" in text
        v_ref, w_ref = lin.eigh(A, implementation=lin.EighImplementation.JACOBI)
    else:
        # JAX has no Jacobi eigh on CPU: ruxla calls syevd.
        assert "lapack_sgesvd_ffi" in text and "lapack_ssyevd_ffi" in text
        v_ref, w_ref = lin.eigh(A)
    u, s, vt, v, w = f(A)
    u_ref, s_ref, vt_ref = lin.svd(A, full_matrices=False, algorithm=lin.SvdAlgorithm.QR)
    np.testing.assert_allclose(s, s_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(u, u_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(vt, vt_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(w, w_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.abs(v), np.abs(v_ref), rtol=1e-4, atol=1e-4)
