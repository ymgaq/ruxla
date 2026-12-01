//! Traced programs, compared with JAX's jaxprs of the same programs (in the
//! comments) through snapshots. The structure is the same, except that the
//! IR broadcasts scalars explicitly where jaxprs use rank-polymorphic
//! operands, and reshapes where jaxprs squeeze.

use ruxla_core::random::{self, Key};
use ruxla_core::{Array, F32, I32, Native, Trace, jnp, lax, make_ir};

#[test]
fn scatter_update() {
    // jax.make_jaxpr(lambda x, i: x.at[i].set(0.0))(zeros((3, 4)), int32(1)):
    //   lt, add, select_n, broadcast_in_dim, broadcast_in_dim, scatter
    let x = Array::<Native, f32>::from_vec(vec![0.0; 12], [3, 4]);
    let ir = make_ir(
        |(x, i): (Array<Trace, f32>, I32<Trace>)| x.at(i).set(0.0f32),
        &(x, I32::new(1)),
    );
    insta::assert_snapshot!(ir.to_string());
}

#[test]
fn dynamic_read() {
    // jax.make_jaxpr(lambda x, i: x[i, 1:3])(zeros((3, 4)), int32(1)):
    //   lt, add, select_n (twice), dynamic_slice, squeeze
    let x = Array::<Native, f32>::from_vec(vec![0.0; 12], [3, 4]);
    let ir = make_ir(
        |(x, i): (Array<Trace, f32>, I32<Trace>)| x.i((i, 1..3)),
        &(x, I32::new(1)),
    );
    insta::assert_snapshot!(ir.to_string());
}

#[test]
fn uniform() {
    let ir = make_ir(
        |k: Key<Trace>| random::uniform(&k, [4], -0.05f32, 0.05f32),
        &random::key::<Native>(0),
    );
    insta::assert_snapshot!(ir.to_string());
}

#[test]
fn permutation() {
    let ir = make_ir(
        |k: Key<Trace>| random::permutation(&k, 5),
        &random::key::<Native>(0),
    );
    insta::assert_snapshot!(ir.to_string());
}

#[test]
fn branches_and_loops() {
    let ir = make_ir(
        |x: F32<Trace>| {
            let y = lax::cond(x.gt(0.0), |x| x.sqrt(), |x| -x, x);
            lax::fori_loop(0, 3, |i, acc: F32<Trace>| acc * 2.0 + i.cast::<f32>(), y)
        },
        &F32::new(1.0),
    );
    insta::assert_snapshot!(ir.to_string());
}

#[test]
fn numpy() {
    let m = Array::<Native, f32>::from_vec(vec![0.0; 6], [2, 3]);
    let ir = make_ir(
        |m: Array<Trace, f32>| {
            jnp::clip(jnp::mean(m.dot(&m.transpose(&[1, 0])), 0), 0.0f32, 1.0f32)
        },
        &m,
    );
    insta::assert_snapshot!(ir.to_string());
}

#[test]
fn cumulative_and_top_k() {
    // jax.make_jaxpr(lambda x: (lax.cumsum(x, 1, reverse=True),
    //     lax.cumlogsumexp(x, 0), lax.top_k(x, 2)))(zeros((2, 3))):
    //   b:f32[2,3] = cumsum[axis=1 reverse=True] a
    //   c:f32[2,3] = cumlogsumexp[axis=0 reverse=False] a
    //   d:f32[2,2] e:i32[2,2] = top_k[axis=1 is_stable=True k=2] a
    let x = Array::<Native, f32>::from_vec(vec![0.0; 6], [2, 3]);
    let ir = make_ir(
        |x: Array<Trace, f32>| {
            let sum = lax::cumsum(&x, 1, true);
            let lse = lax::cumlogsumexp(&x, 0, false);
            let (values, indices) = lax::top_k(&x, 2);
            (sum, lse, values, indices)
        },
        &x,
    );
    insta::assert_snapshot!(ir.to_string());
}

#[test]
fn conv_and_pooling() {
    // jax.make_jaxpr(lambda x, w: lax.reduce_window(lax.conv_general_dilated(
    //     x, w, (1, 1), 'SAME', dimension_numbers=('NHWC', 'HWIO', 'NHWC')),
    //     -inf, lax.max, (1, 2, 2, 1), (1, 2, 2, 1), 'VALID'))(
    //     zeros((1, 4, 4, 2)), zeros((3, 3, 2, 3))):
    //   conv_general_dilated[... padding=((1, 1), (1, 1)) ...], reduce_window_max
    let x = Array::<Native, f32>::from_vec(vec![0.0; 32], [1, 4, 4, 2]);
    let w = Array::<Native, f32>::from_vec(vec![0.0; 54], [3, 3, 2, 3]);
    let ir = make_ir(
        |(x, w): (Array<Trace, f32>, Array<Trace, f32>)| {
            let options = lax::ConvOptions {
                dimension_numbers: Some(lax::conv_dimension_numbers("NHWC", "HWIO", "NHWC")),
                ..Default::default()
            };
            let y = lax::conv_general_dilated(&x, &w, &[1, 1], lax::Padding::Same, &options);
            lax::reduce_window_max(&y, &[1, 2, 2, 1], &[1, 2, 2, 1], lax::Padding::Valid)
        },
        &(x, w),
    );
    insta::assert_snapshot!(ir.to_string());
}

#[test]
fn linalg() {
    // jax.make_jaxpr(lambda a, b: (lax.linalg.cholesky(a),
    //     lax.linalg.triangular_solve(a, b, left_side=True, lower=True),
    //     lax.linalg.lu(a), lax.linalg.qr(b, full_matrices=False),
    //     lax.linalg.eigh(a, symmetrize_input=False),
    //     lax.linalg.svd(b, full_matrices=False)))(zeros((3, 3)), zeros((3, 2))):
    //   c:f32[3,3] = transpose[permutation=(1, 0)] a
    //   d:f32[3,3] = add a c
    //   e:f32[3,3] = div d 2.0:f32[]
    //   f:f32[3,3] = cholesky e
    //   g:i64[3,3] = iota[dimension=0 dtype=int64 shape=(3, 3) sharding=None]
    //   h:i64[3,3] = add g 0:i64[]
    //   i:i64[3,3] = iota[dimension=1 dtype=int64 shape=(3, 3) sharding=None]
    //   j:bool[3,3] = ge h i
    //   k:f32[3,3] = broadcast_in_dim 0.0:f32[]
    //   l:f32[3,3] = select_n j k f
    //   m:f32[3,2] = triangular_solve[conjugate_a=False left_side=True lower=True
    //     transpose_a=False unit_diagonal=False] a b
    //   n:f32[3,3] o:i32[3] p:i32[3] = lu a
    //   q:f32[3,2] r:f32[2,2] = qr[full_matrices=False pivoting=False use_magma=None] b
    //   s:f32[3,3] t:f32[3] = eigh[algorithm=None lower=True sort_eigenvalues=True
    //     subset_by_index=None] a
    //   u:f32[2] v:f32[3,2] w:f32[2,2] = svd[algorithm=None compute_uv=True
    //     full_matrices=False subset_by_index=None] b
    use ruxla_core::lax::linalg::{self as la, TriangularSolveOptions};
    let a = Array::<Native, f32>::from_vec(vec![0.0; 9], [3, 3]);
    let b = Array::<Native, f32>::from_vec(vec![0.0; 6], [3, 2]);
    let ir = make_ir(
        |(a, b): (Array<Trace, f32>, Array<Trace, f32>)| {
            let l = la::cholesky(&a, true);
            let options = TriangularSolveOptions {
                left_side: true,
                lower: true,
                ..Default::default()
            };
            let x = la::triangular_solve(&a, &b, options);
            let (lu, pivots, perm) = la::lu(&a);
            let p = la::lu_pivots_to_permutation(&pivots, 5);
            let (q, r) = la::qr(&b, false);
            let (v, w) = la::eigh(&a, true, false, true, None, None);
            let (u, s, vt) = la::svd(&b, false, None, None);
            ((l, x, lu, perm), (p, q, r, v), (w, u, s, vt))
        },
        &(a, b),
    );
    insta::assert_snapshot!(ir.to_string());
    // The parameters survive serialization.
    let bytes = ruxla_ir::serialize::to_bytes(&ir);
    let back = ruxla_ir::serialize::from_bytes(&bytes, &|name| {
        ruxla_prims::all().into_iter().find(|p| p.name() == name)
    })
    .unwrap();
    assert_eq!(back.to_string(), ir.to_string());
}
