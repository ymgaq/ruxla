"""Writes the reference data that checks ruxla's linear algebra
(``lax.linalg``, ``jnp.linalg``) against JAX:
``crates/ruxla-core/tests/data/jax_linalg.json`` and, for complex matrices,
``jax_linalg_complex.json`` (small, committed). Floats are stored as their bits
(NaN included; complex numbers as alternating bits of the real and imaginary
parts). The signs (phases, for complex numbers) of eigenvectors and singular
vectors are not determined, even by LAPACK, so the tests align the sign of
each column before comparing.

Usage::

    JAX_PLATFORMS=cpu python python/tools/gen_linalg_testvectors.py
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

jax.config.update("jax_enable_x64", True)


def raw(x: Any) -> dict[str, Any]:
    x = np.asarray(x)
    if x.dtype == np.complex64:
        bits = x.view(np.float32).view(np.uint32)
    elif x.dtype == np.complex128:
        bits = x.view(np.float64).view(np.uint64)
    elif x.dtype == np.float32:
        bits = x.view(np.uint32)
    elif x.dtype == np.float64:
        bits = x.view(np.uint64)
    else:
        bits = x
    return {"dtype": str(x.dtype), "shape": list(x.shape), "bits": [int(b) for b in bits.ravel()]}


def tridiagonal_vectors(rng: np.random.Generator, complex_values: bool) -> dict[str, Any]:
    """The systems of tridiagonal_solve: one whose elimination swaps rows
    (small diagonal), a batch, and a singular one (the second row twice the
    first), with and without perturb_singular; and the tridiagonal forms of
    a matrix."""

    def v(*shape: int) -> np.ndarray:
        x = rng.uniform(-3, 3, shape)
        return x + 1j * rng.uniform(-3, 3, shape) if complex_values else x

    m = 5
    dl, d, du = v(m), v(m) * 0.1, v(m)
    b = v(m, 2)
    bdl, bd, bdu = v(2, 3), v(2, 3) + 8, v(2, 3)
    bb = v(2, 3, 1)
    sdl, sd, sdu = v(3), v(3), v(3)
    sdl[1], sd[1], sdu[1] = 2 * sd[0], 2 * sdu[0], 0.0
    sb = v(3, 1)
    # JAX annotates its operands as `Array`; it takes NumPy arrays too.
    solve: Callable[..., jax.Array] = lax.linalg.tridiagonal_solve
    # tridiagonal reads one triangle only: a matrix that is not Hermitian
    # (with a complex diagonal) checks that the other one is left alone.
    general = v(5, 5)
    reduced: dict[str, Any] = {}
    for lower in [True, False]:
        suffix = "lower" if lower else "upper"
        for name, x in zip(["a", "d", "e", "taus"], lax.linalg.tridiagonal(general, lower=lower)):
            reduced[f"trd_{suffix}_{name}"] = raw(x)
    return {
        "trd_input": raw(general),
        **reduced,
        "td_dl": raw(dl),
        "td_d": raw(d),
        "td_du": raw(du),
        "td_b": raw(b),
        "td_x": raw(solve(dl, d, du, b)),
        "td_x_perturbed": raw(solve(dl, d, du, b, perturb_singular=True)),
        "td_batch_dl": raw(bdl),
        "td_batch_d": raw(bd),
        "td_batch_du": raw(bdu),
        "td_batch_b": raw(bb),
        "td_batch_x": raw(solve(bdl, bd, bdu, bb)),
        "td_singular_dl": raw(sdl),
        "td_singular_d": raw(sd),
        "td_singular_du": raw(sdu),
        "td_singular_b": raw(sb),
        "td_singular_x": raw(solve(sdl, sd, sdu, sb)),
        "td_singular_x_perturbed": raw(solve(sdl, sd, sdu, sb, perturb_singular=True)),
    }


def product_vectors(rng: np.random.Generator) -> dict[str, Any]:
    """cholesky_update (of the Cholesky factor of a positive definite matrix,
    with a zero in w) and symmetric_product (real matrices only, as in JAX)."""
    m = rng.uniform(-3, 3, (4, 4))
    r = np.linalg.cholesky(m @ m.T / 4 + np.eye(4)).T
    w = rng.uniform(-3, 3, (4,))
    w[2] = 0.0
    a = rng.uniform(-3, 3, (2, 3, 4))
    c = rng.uniform(-3, 3, (2, 3, 3))
    return {
        "cu_r": raw(r),
        "cu_w": raw(w),
        "cu_out": raw(lax.linalg.cholesky_update(r, w)),
        "sp_a": raw(a),
        "sp_c": raw(c),
        "sp_out": raw(lax.linalg.symmetric_product(a, c, alpha=2.0, beta=-0.5)),
        "sp_sym": raw(lax.linalg.symmetric_product(a, c, alpha=1.0, beta=1.0, symmetrize_output=True)),
    }


def qdwh_vectors(rng: np.random.Generator, complex_values: bool) -> dict[str, Any]:
    """The polar decompositions of lax.linalg.qdwh (a tall matrix, a square
    ill-conditioned one that needs QR steps, and few iterations)."""

    def v(*shape: int) -> np.ndarray:
        x = rng.uniform(-3, 3, shape)
        return x + 1j * rng.uniform(-3, 3, shape) if complex_values else x

    tall = v(5, 3)
    ill = v(4, 4) @ np.diag([1.0, 1e-3, 1e-6, 1e-9]) @ v(4, 4)
    out = {"qdwh_tall": raw(tall), "qdwh_ill": raw(ill)}
    for name, x, kw in [("tall", tall, {}), ("ill", ill, {}), ("few", ill, {"max_iterations": 2})]:
        u, h, num_iters, converged = lax.linalg.qdwh(x, **kw)
        out[f"qdwh_{name}_u"] = raw(u)
        out[f"qdwh_{name}_h"] = raw(h)
        out[f"qdwh_{name}_iters"] = raw(num_iters)
        out[f"qdwh_{name}_converged"] = raw(np.asarray(converged, np.int32))
    # A 4 x 3 matrix padded to 6 x 5 (with garbage outside, which is masked).
    padded = v(6, 5)
    out["qdwh_padded"] = raw(padded)
    u, h, num_iters, converged = lax.linalg.qdwh(padded, dynamic_shape=(4, 3))
    out["qdwh_padded_u"] = raw(u)
    out["qdwh_padded_h"] = raw(h)
    out["qdwh_padded_iters"] = raw(num_iters)
    out["qdwh_padded_converged"] = raw(np.asarray(converged, np.int32))
    return out


def main() -> None:
    rng = np.random.default_rng(0)
    m = rng.uniform(-3, 3, (4, 4))
    spd = m @ m.T / 4 + np.eye(4)
    spd_batch: np.ndarray = rng.uniform(-3, 3, (2, 3, 3)).astype(np.float32)
    spd_batch = spd_batch @ np.swapaxes(spd_batch, -1, -2) / 3 + np.eye(3, dtype=np.float32)
    tall = rng.uniform(-3, 3, (5, 3))
    wide = rng.uniform(-3, 3, (3, 5))
    b_vec = rng.uniform(-3, 3, (4,))
    b_mat = rng.uniform(-3, 3, (4, 2))
    m_batch = rng.uniform(-3, 3, (2, 3, 3))
    sym = (m + m.T) / 2
    not_pd = np.array([[1.0, 2.0], [2.0, 1.0]])
    tri = np.tril(m) + 5 * np.eye(4)
    rhs = rng.uniform(-3, 3, (4, 3))
    rhs_right = rng.uniform(-3, 3, (3, 4))
    vec = np.array([3.0, -4.0, 0.0, 1.5])

    def ts(**kw: Any) -> jax.Array:
        return lax.linalg.triangular_solve(tri, rhs if kw.get("left_side") else rhs_right, **kw)

    lu, piv, perm = lax.linalg.lu(m)
    lu_t, piv_t, perm_t = lax.linalg.lu(tall)
    lu_w, piv_w, perm_w = lax.linalg.lu(wide)
    q_t, r_t = jnp.linalg.qr(tall)
    qc_t, rc_t = jnp.linalg.qr(tall, mode="complete")
    q_w, r_w = jnp.linalg.qr(wide)
    qp_t, rp_t, pp_t = lax.linalg.qr(tall, pivoting=True, full_matrices=False)
    qp_w, rp_w, pp_w = lax.linalg.qr(wide, pivoting=True, full_matrices=True)
    # A rank-deficient matrix (a repeated column) and ties of norms.
    deficient = np.concatenate([tall, tall[:, :1]], axis=1)
    qp_d, rp_d, pp_d = lax.linalg.qr(deficient, pivoting=True, full_matrices=False)
    w_m, vl_m, vr_m = lax.linalg.eig(m)
    big = rng.uniform(-3, 3, (7, 7))
    w_big, vl_big, vr_big = lax.linalg.eig(big)
    (w_only,) = lax.linalg.eig(big, compute_left_eigenvectors=False, compute_right_eigenvectors=False)
    t_m, z_m = lax.linalg.schur(m)
    t_big, z_big = lax.linalg.schur(big)
    h_m, taus_m = lax.linalg.hessenberg(m)
    raw_h, raw_taus = jnp.linalg.qr(tall, mode="raw")
    refl = raw_h.mT
    hp = lax.linalg.householder_product(refl, raw_taus)
    c_left = rng.uniform(-3, 3, (5, 2))
    c_right = rng.uniform(-3, 3, (2, 5))
    w_spd, v_spd = jnp.linalg.eigh(spd)
    w_b, v_b = jnp.linalg.eigh(spd_batch)
    u_t, s_t, vt_t = jnp.linalg.svd(tall, full_matrices=False)
    uf_w, s_w, vtf_w = jnp.linalg.svd(wide)
    sign_m, logdet_m = jnp.linalg.slogdet(m)
    out = {
        "m": raw(m),
        "spd": raw(spd),
        "spd_batch": raw(spd_batch),
        "tall": raw(tall),
        "wide": raw(wide),
        "b_vec": raw(b_vec),
        "b_mat": raw(b_mat),
        "m_batch": raw(m_batch),
        "sym": raw(sym),
        "not_pd": raw(not_pd),
        "tri": raw(tri),
        "rhs": raw(rhs),
        "rhs_right": raw(rhs_right),
        "vec": raw(vec),
        "cholesky_spd": raw(jnp.linalg.cholesky(spd)),
        "cholesky_spd_batch": raw(jnp.linalg.cholesky(spd_batch)),
        "cholesky_not_pd": raw(jnp.linalg.cholesky(not_pd)),
        "ts_left_lower": raw(ts(left_side=True, lower=True)),
        "ts_left_lower_trans_unit": raw(ts(left_side=True, lower=True, transpose_a=True, unit_diagonal=True)),
        "ts_right_upper": raw(ts(left_side=False, lower=False)),
        "ts_right_lower_trans": raw(ts(left_side=False, lower=True, transpose_a=True)),
        "lu_m": raw(lu),
        "lu_m_pivots": raw(piv),
        "lu_m_perm": raw(perm),
        "lu_tall": raw(lu_t),
        "lu_tall_pivots": raw(piv_t),
        "lu_tall_perm": raw(perm_t),
        "lu_wide": raw(lu_w),
        "lu_wide_pivots": raw(piv_w),
        "lu_wide_perm": raw(perm_w),
        "qr_tall_q": raw(q_t),
        "qr_tall_r": raw(r_t),
        "qr_tall_complete_q": raw(qc_t),
        "qr_tall_complete_r": raw(rc_t),
        "qr_wide_q": raw(q_w),
        "qr_wide_r": raw(r_w),
        "qrp_tall_q": raw(qp_t),
        "qrp_tall_r": raw(rp_t),
        "qrp_tall_p": raw(pp_t),
        "qrp_wide_q": raw(qp_w),
        "qrp_wide_r": raw(rp_w),
        "qrp_wide_p": raw(pp_w),
        "deficient": raw(deficient),
        "qrp_deficient_q": raw(qp_d),
        "qrp_deficient_r": raw(rp_d),
        "qrp_deficient_p": raw(pp_d),
        "eig_m_w": raw(w_m),
        "eig_m_vl": raw(vl_m),
        "eig_m_vr": raw(vr_m),
        "big": raw(big),
        "eig_big_w": raw(w_big),
        "eig_big_vl": raw(vl_big),
        "eig_big_vr": raw(vr_big),
        "eig_big_w_only": raw(w_only),
        "schur_m_t": raw(t_m),
        "schur_m_z": raw(z_m),
        "schur_big_t": raw(t_big),
        "schur_big_z": raw(z_big),
        "hessenberg_m_h": raw(h_m),
        "hessenberg_m_taus": raw(taus_m),
        "reflectors": raw(refl),
        "reflector_taus": raw(raw_taus),
        "householder_product": raw(hp),
        "c_left": raw(c_left),
        "c_right": raw(c_right),
        "ormqr_left": raw(lax.linalg.ormqr(refl, raw_taus, c_left, left=True, transpose=False)),
        "ormqr_left_t": raw(lax.linalg.ormqr(refl, raw_taus, c_left, left=True, transpose=True)),
        "ormqr_right": raw(lax.linalg.ormqr(refl, raw_taus, c_right, left=False, transpose=False)),
        "ormqr_right_t": raw(lax.linalg.ormqr(refl, raw_taus, c_right, left=False, transpose=True)),
        "eigh_spd_w": raw(w_spd),
        "eigh_spd_v": raw(v_spd),
        "eigh_batch_w": raw(w_b),
        "eigh_batch_v": raw(v_b),
        "eigvalsh_sym": raw(jnp.linalg.eigvalsh(sym)),
        "svd_tall_u": raw(u_t),
        "svd_tall_s": raw(s_t),
        "svd_tall_vt": raw(vt_t),
        "svd_wide_full_u": raw(uf_w),
        "svd_wide_s": raw(s_w),
        "svd_wide_full_vt": raw(vtf_w),
        "svdvals_m": raw(jnp.linalg.svdvals(m)),
        "solve_vec": raw(jnp.linalg.solve(m, b_vec)),
        "solve_mat": raw(jnp.linalg.solve(m, b_mat)),
        "solve_batch": raw(jnp.linalg.solve(m_batch, m_batch[0])),
        "inv_m": raw(jnp.linalg.inv(m)),
        "det_m": raw(jnp.linalg.det(m)),
        "det_batch": raw(jnp.linalg.det(m_batch)),
        "slogdet_m_sign": raw(sign_m),
        "slogdet_m_logdet": raw(logdet_m),
        "norm_vec": raw(jnp.linalg.norm(vec)),
        "norm_vec_inf": raw(jnp.linalg.norm(vec, ord=jnp.inf)),
        "norm_vec_neg_inf": raw(jnp.linalg.norm(vec, ord=-jnp.inf)),
        "norm_vec_0": raw(jnp.linalg.norm(vec, ord=0)),
        "norm_vec_1": raw(jnp.linalg.norm(vec, ord=1)),
        "norm_vec_3": raw(jnp.linalg.norm(vec, ord=3)),
        "norm_m_fro": raw(jnp.linalg.norm(m)),
        "norm_m_1": raw(jnp.linalg.norm(m, ord=1)),
        "norm_m_neg_1": raw(jnp.linalg.norm(m, ord=-1)),
        "norm_m_inf": raw(jnp.linalg.norm(m, ord=jnp.inf)),
        "norm_m_neg_inf": raw(jnp.linalg.norm(m, ord=-jnp.inf)),
        "norm_m_2": raw(jnp.linalg.norm(m, ord=2)),
        "norm_m_neg_2": raw(jnp.linalg.norm(m, ord=-2)),
        "norm_m_nuc": raw(jnp.linalg.norm(m, ord="nuc")),
        "norm_tall_rows": raw(jnp.linalg.norm(tall, axis=1)),
        "norm_batch_keepdims": raw(jnp.linalg.norm(m_batch, ord=1, axis=(1, 2), keepdims=True)),
        **tridiagonal_vectors(np.random.default_rng(2), False),
        **product_vectors(np.random.default_rng(4)),
        **qdwh_vectors(np.random.default_rng(6), False),
        "jax_version": jax.__version__,
    }
    path = Path(__file__).resolve().parents[2] / "crates/ruxla-core/tests/data/jax_linalg.json"
    path.write_text(json.dumps(out))
    print(f"wrote {path}")


def complex_vectors() -> None:
    """The complex matrices: Hermitian positive definite, triangular, random,
    tall, wide, and Hermitian ones, and the results of JAX's functions."""
    rng = np.random.default_rng(1)

    def c(*shape: int) -> np.ndarray:
        return rng.uniform(-3, 3, shape) + 1j * rng.uniform(-3, 3, shape)

    m = c(4, 4)
    hpd = m @ m.conj().T / 4 + np.eye(4)
    hpd_batch = c(2, 3, 3).astype(np.complex64)
    hpd_batch = hpd_batch @ np.swapaxes(hpd_batch, -1, -2).conj() / 3 + np.eye(3, dtype=np.complex64)
    tri = np.tril(c(4, 4)) + 6 * np.eye(4)
    rhs = c(4, 3)
    rhs_right = c(3, 4)
    tall = c(5, 3)
    wide = c(3, 5)
    herm = (m + m.conj().T) / 2
    b = c(4, 2)

    def ts(**kw: Any) -> jax.Array:
        return lax.linalg.triangular_solve(tri, rhs if kw.get("left_side") else rhs_right, **kw)

    lu, piv, perm = lax.linalg.lu(m)
    q_t, r_t = jnp.linalg.qr(tall)
    qc_t, rc_t = jnp.linalg.qr(tall, mode="complete")
    q_w, r_w = jnp.linalg.qr(wide)
    qp_t, rp_t, pp_t = lax.linalg.qr(tall, pivoting=True, full_matrices=False)
    w_e, vl_e, vr_e = lax.linalg.eig(m)
    t_c, z_c = lax.linalg.schur(m)
    h_c, taus_c = lax.linalg.hessenberg(m)
    w, v = jnp.linalg.eigh(herm)
    v_l, w_l = lax.linalg.eigh(herm, lower=False, symmetrize_input=False)
    u_t, s_t, vt_t = jnp.linalg.svd(tall, full_matrices=False)
    u_w, s_w, vt_w = jnp.linalg.svd(wide, full_matrices=False)
    out = {
        "m": raw(m),
        "hpd": raw(hpd),
        "hpd_batch": raw(hpd_batch),
        "tri": raw(tri),
        "rhs": raw(rhs),
        "rhs_right": raw(rhs_right),
        "tall": raw(tall),
        "wide": raw(wide),
        "herm": raw(herm),
        "b": raw(b),
        "cholesky_hpd": raw(jnp.linalg.cholesky(hpd)),
        "cholesky_hpd_batch": raw(jnp.linalg.cholesky(hpd_batch)),
        "ts_left_lower": raw(ts(left_side=True, lower=True)),
        "ts_left_lower_conj": raw(ts(left_side=True, lower=True, conjugate_a=True)),
        "ts_left_lower_adjoint": raw(ts(left_side=True, lower=True, transpose_a=True, conjugate_a=True)),
        "ts_right_upper_trans_unit": raw(ts(left_side=False, lower=False, transpose_a=True, unit_diagonal=True)),
        "ts_right_lower_adjoint": raw(ts(left_side=False, lower=True, transpose_a=True, conjugate_a=True)),
        "lu_m": raw(lu),
        "lu_m_pivots": raw(piv),
        "lu_m_perm": raw(perm),
        "qr_tall_q": raw(q_t),
        "qr_tall_r": raw(r_t),
        "qr_tall_complete_q": raw(qc_t),
        "qr_tall_complete_r": raw(rc_t),
        "qr_wide_q": raw(q_w),
        "qr_wide_r": raw(r_w),
        "qrp_tall_q": raw(qp_t),
        "qrp_tall_r": raw(rp_t),
        "qrp_tall_p": raw(pp_t),
        "schur_t": raw(t_c),
        "schur_z": raw(z_c),
        "hessenberg_h": raw(h_c),
        "hessenberg_taus": raw(taus_c),
        "eig_w": raw(w_e),
        "eig_vl": raw(vl_e),
        "eig_vr": raw(vr_e),
        "eigh_w": raw(w),
        "eigh_v": raw(v),
        "eigh_upper_w": raw(w_l),
        "eigh_upper_v": raw(v_l),
        "svd_tall_u": raw(u_t),
        "svd_tall_s": raw(s_t),
        "svd_tall_vt": raw(vt_t),
        "svd_wide_u": raw(u_w),
        "svd_wide_s": raw(s_w),
        "svd_wide_vt": raw(vt_w),
        "solve": raw(jnp.linalg.solve(m, b)),
        "inv": raw(jnp.linalg.inv(m)),
        **tridiagonal_vectors(np.random.default_rng(3), True),
        **qdwh_vectors(np.random.default_rng(7), True),
        "jax_version": jax.__version__,
    }
    path = Path(__file__).resolve().parents[2] / "crates/ruxla-core/tests/data/jax_linalg_complex.json"
    path.write_text(json.dumps(out))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
    complex_vectors()
