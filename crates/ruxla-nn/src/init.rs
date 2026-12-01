//! Initializers with the definitions of `jax.nn.initializers`, computed
//! natively (initialization runs once, so it is not traced).

use ruxla_core::{Array, Element, Float, Key, Native, random};
use ruxla_ir::Value;

/// An orthogonal matrix of shape `[rows, cols]` scaled by `scale`
/// (`jax.nn.initializers.orthogonal(scale)` for a matrix): the `Q` of the
/// QR decomposition of a matrix of standard normal values, with the signs
/// that make the diagonal of `R` positive (so `Q` does not depend on the QR
/// algorithm, up to rounding).
///
/// # Examples
///
/// ```
/// use ruxla_core::random;
/// use ruxla_nn::init::orthogonal;
///
/// let q = orthogonal::<f32>(&random::key(0), 4, 3, 1.0);
/// let v = q.to_vec();
/// // The columns are orthonormal.
/// let dot = |i: usize, j: usize| (0..4).map(|r| v[r * 3 + i] * v[r * 3 + j]).sum::<f32>();
/// assert!((dot(0, 0) - 1.0).abs() < 1e-5 && dot(0, 1).abs() < 1e-5);
/// ```
pub fn orthogonal<T: Float>(
    key: &Key<Native>,
    rows: usize,
    cols: usize,
    scale: f64,
) -> Array<Native, T> {
    // JAX draws the matrix with more rows than columns, and transposes Q.
    let (m, n) = if rows < cols {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let a: Vec<f64> = random::normal::<Native, T>(key, [m, n])
        .to_vec()
        .into_iter()
        .map(|x| match x.to_value() {
            Value::Float(f) => f,
            v => panic!("expected a float, got {v:?}"),
        })
        .collect();
    let q = reduced_q(&a, m, n);
    let mut out = vec![T::default(); rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let v = if rows < cols {
                q[c * n + r]
            } else {
                q[r * n + c]
            };
            out[r * cols + c] = T::from_value(Value::Float(scale * v));
        }
    }
    Array::from_vec(out, [rows, cols])
}

/// The `m x n` matrix `Q` (row-major) of the reduced QR decomposition of
/// `a` (`m >= n`), with the diagonal of `R` made nonnegative, by Householder
/// reflections.
fn reduced_q(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut r = a.to_vec();
    let mut vs: Vec<Vec<f64>> = Vec::with_capacity(n);
    for k in 0..n {
        let norm = (k..m)
            .map(|i| r[i * n + k] * r[i * n + k])
            .sum::<f64>()
            .sqrt();
        let mut v: Vec<f64> = (k..m).map(|i| r[i * n + k]).collect();
        let alpha = if v[0] >= 0.0 { -norm } else { norm };
        v[0] -= alpha;
        let vnorm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if vnorm > 0.0 {
            for x in &mut v {
                *x /= vnorm;
            }
            for j in 0..n {
                let d: f64 = (k..m).map(|i| v[i - k] * r[i * n + j]).sum();
                for i in k..m {
                    r[i * n + j] -= 2.0 * v[i - k] * d;
                }
            }
        }
        vs.push(v);
    }
    // Q = H_0 H_1 ... H_{n-1} applied to the first n columns of I.
    let mut q = vec![0.0; m * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
    for k in (0..n).rev() {
        let v = &vs[k];
        for j in 0..n {
            let d: f64 = (k..m).map(|i| v[i - k] * q[i * n + j]).sum();
            for i in k..m {
                q[i * n + j] -= 2.0 * v[i - k] * d;
            }
        }
    }
    // Signs: make diag(R) nonnegative (`Q *= sign(diag(R))`).
    for j in 0..n {
        if r[j * n + j] < 0.0 {
            for i in 0..m {
                q[i * n + j] = -q[i * n + j];
            }
        }
    }
    q
}

/// Zeros of a shape (`jax.nn.initializers.zeros`).
pub fn zeros<T: Element>(shape: &[usize]) -> Array<Native, T> {
    Array::from_vec(vec![T::default(); shape.iter().product()], shape.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q_times_r_gives_back_the_matrix() {
        let a = [
            2.0, -1.0, 0.5, 3.0, 1.0, 1.0, -2.0, 0.0, 4.0, 1.5, -0.5, 2.0,
        ];
        let (m, n) = (4, 3);
        let q = reduced_q(&a, m, n);
        // R = Q^T A is upper triangular with a nonnegative diagonal, and
        // Q R = A.
        let mut r = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                r[i * n + j] = (0..m).map(|k| q[k * n + i] * a[k * n + j]).sum();
            }
        }
        for i in 0..n {
            assert!(r[i * n + i] >= 0.0);
            for j in 0..i {
                assert!(r[i * n + j].abs() < 1e-12);
            }
        }
        for i in 0..m {
            for j in 0..n {
                let v: f64 = (0..n).map(|k| q[i * n + k] * r[k * n + j]).sum();
                assert!((v - a[i * n + j]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn wide_matrices_have_orthonormal_rows() {
        let q = orthogonal::<f64>(&random::key(3), 2, 5, 2.0).to_vec();
        for i in 0..2 {
            for j in 0..2 {
                let d: f64 = (0..5).map(|c| q[i * 5 + c] * q[j * 5 + c]).sum();
                let expected = if i == j { 4.0 } else { 0.0 };
                assert!((d - expected).abs() < 1e-12);
            }
        }
    }
}
