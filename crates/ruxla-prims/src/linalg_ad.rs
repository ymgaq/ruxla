//! Differentiation rules of the linear algebra primitives, ported from
//! `jax._src.lax.linalg`.
//!
//! The rules take batches of matrices, as the primitives do (JAX writes
//! some of them for one matrix and `vmap`s them). Where a primitive reads
//! only a triangle of its operand (`cholesky`, `eigh`), the tangent is
//! symmetrized from that triangle, so that the rule is the derivative of
//! the primitive for any tangent (JAX's `eigh` rule uses the tangent as it
//! is, which agrees for symmetric tangents, the only ones `jnp.linalg.eigh`
//! passes).
//!
//! Complex matrices follow JAX's rules: conjugate transposes (JAX's `_H`)
//! in place of transposes, the real parts of the diagonals that give real
//! eigenvalues and singular values, and Hermitian tangents built from the
//! triangle that a primitive reads (with the real part of its diagonal).
//! The conjugations are emitted only for complex matrices, so the rules of
//! real matrices are unchanged.

use ruxla_ir::ad::{AdCx, Tangent, TransposeInput};
use ruxla_ir::{AVal, Atom, DType, DotDims, Error, Params, Precision, Result, Value};

use crate::ad::{bind1, full, scalar, zeros};
use crate::complex::{COMPLEX, CONJ, IMAG, REAL};
use crate::elementwise::{ABS, ADD, CONVERT_ELEMENT_TYPE, DIV, EQ, GE, MUL, NEG, SELECT_N, SUB};
use crate::indexing::{ARGMAX, DOT_GENERAL, REDUCE_SUM};
use crate::linalg::{CHOLESKY, EIG, EIGH, LU, QR, SVD, TRIANGULAR_SOLVE, TRIDIAGONAL_SOLVE};
use crate::structural::{BROADCAST_IN_DIM, CONCATENATE, IOTA, PAD, SLICE, TRANSPOSE};

/// Operations on batches of matrices (`[..., rows, cols]`), emitted through
/// an [`AdCx`].
struct Mat<'a> {
    cx: &'a mut dyn AdCx,
}

impl Mat<'_> {
    fn bin(&mut self, prim: ruxla_ir::Prim, a: &Atom, b: &Atom) -> Result<Atom> {
        bind1(self.cx, prim, &[a.clone(), b.clone()], Params::None)
    }

    fn add(&mut self, a: &Atom, b: &Atom) -> Result<Atom> {
        self.bin(ADD, a, b)
    }

    fn sub(&mut self, a: &Atom, b: &Atom) -> Result<Atom> {
        self.bin(SUB, a, b)
    }

    fn mul(&mut self, a: &Atom, b: &Atom) -> Result<Atom> {
        self.bin(MUL, a, b)
    }

    fn div(&mut self, a: &Atom, b: &Atom) -> Result<Atom> {
        self.bin(DIV, a, b)
    }

    fn neg(&mut self, a: &Atom) -> Result<Atom> {
        bind1(self.cx, NEG, std::slice::from_ref(a), Params::None)
    }

    /// A scalar broadcast to `aval`.
    fn full(&mut self, aval: &AVal, v: f64) -> Result<Atom> {
        full(self.cx, aval, Value::Float(v))
    }

    /// Transposes the last two dimensions (JAX's `_T`).
    fn mt(&mut self, x: &Atom) -> Result<Atom> {
        let rank = x.aval().shape.rank();
        let mut permutation: Vec<usize> = (0..rank).collect();
        permutation.swap(rank - 2, rank - 1);
        bind1(
            self.cx,
            TRANSPOSE,
            std::slice::from_ref(x),
            Params::Transpose { permutation },
        )
    }

    /// The complex conjugate of a complex `x` (`x` itself otherwise).
    fn conj(&mut self, x: &Atom) -> Result<Atom> {
        if x.aval().dtype.is_complex() {
            bind1(self.cx, CONJ, std::slice::from_ref(x), Params::None)
        } else {
            Ok(x.clone())
        }
    }

    /// The conjugate transpose of the last two dimensions (JAX's `_H`; the
    /// transpose for real matrices).
    fn h(&mut self, x: &Atom) -> Result<Atom> {
        let t = self.mt(x)?;
        self.conj(&t)
    }

    /// The real part of a complex `x` (`x` itself otherwise).
    fn real(&mut self, x: &Atom) -> Result<Atom> {
        if x.aval().dtype.is_complex() {
            bind1(self.cx, REAL, std::slice::from_ref(x), Params::None)
        } else {
            Ok(x.clone())
        }
    }

    /// `x` converted to `dtype` (a real `x` to a complex type, as JAX's
    /// `astype`).
    fn astype(&mut self, x: &Atom, dtype: DType) -> Result<Atom> {
        if x.aval().dtype == dtype {
            return Ok(x.clone());
        }
        bind1(
            self.cx,
            CONVERT_ELEMENT_TYPE,
            std::slice::from_ref(x),
            Params::Convert { new_dtype: dtype },
        )
    }

    /// The batched matrix product `a @ b` (at the highest precision, as
    /// JAX's rules use).
    fn matmul(&mut self, a: &Atom, b: &Atom) -> Result<Atom> {
        let rank = a.aval().shape.rank();
        let batch: Vec<usize> = (0..rank - 2).collect();
        bind1(
            self.cx,
            DOT_GENERAL,
            &[a.clone(), b.clone()],
            Params::DotGeneral {
                dimension_numbers: DotDims {
                    lhs_contracting: vec![rank - 1],
                    rhs_contracting: vec![rank - 2],
                    lhs_batch: batch.clone(),
                    rhs_batch: batch,
                },
                precision: Precision::Highest,
                preferred_element_type: None,
            },
        )
    }

    /// A boolean mask of the shape of `aval` (batch dimensions first) that
    /// is true where `i + offset >= j` (JAX's `_tri`).
    fn tri(&mut self, aval: &AVal, offset: i64) -> Result<Atom> {
        let rank = aval.shape.rank();
        let (rows, cols) = (aval.shape[rank - 2], aval.shape[rank - 1]);
        let idx = |cx: &mut dyn AdCx, dimension: usize| {
            bind1(
                cx,
                IOTA,
                &[],
                Params::Iota {
                    dtype: DType::I32,
                    shape: [rows, cols].into(),
                    dimension,
                },
            )
        };
        let i = idx(self.cx, 0)?;
        let j = idx(self.cx, 1)?;
        let i = if offset == 0 {
            i
        } else {
            let k = full(
                self.cx,
                &AVal::new([rows, cols], DType::I32),
                Value::Int(offset),
            )?;
            bind1(self.cx, ADD, &[i, k], Params::None)?
        };
        let mask = bind1(self.cx, GE, &[i, j], Params::None)?;
        self.broadcast_matrix(&mask, &AVal::new(aval.shape.clone(), DType::Bool))
    }

    /// A `[rows, cols]` matrix broadcast to the batch shape of `aval`.
    fn broadcast_matrix(&mut self, x: &Atom, aval: &AVal) -> Result<Atom> {
        let rank = aval.shape.rank();
        if rank == 2 {
            return Ok(x.clone());
        }
        bind1(
            self.cx,
            BROADCAST_IN_DIM,
            std::slice::from_ref(x),
            Params::BroadcastInDim {
                shape: aval.shape.clone(),
                broadcast_dimensions: vec![rank - 2, rank - 1],
            },
        )
    }

    /// `tril(x, k)`: the elements with `j <= i + k`, zeros elsewhere.
    fn tril(&mut self, x: &Atom, k: i64) -> Result<Atom> {
        let aval = x.aval();
        let mask = self.tri(&aval, k)?;
        let z = zeros(self.cx, &aval)?;
        bind1(self.cx, SELECT_N, &[mask, z, x.clone()], Params::None)
    }

    /// `triu(x, k)`: the elements with `j >= i + k`, zeros elsewhere.
    fn triu(&mut self, x: &Atom, k: i64) -> Result<Atom> {
        let aval = x.aval();
        let mask = self.tri(&aval, k - 1)?;
        let z = zeros(self.cx, &aval)?;
        bind1(self.cx, SELECT_N, &[mask, x.clone(), z], Params::None)
    }

    /// The identity-like matrix of the shape of `aval`, in its type.
    fn eye(&mut self, aval: &AVal) -> Result<Atom> {
        let rank = aval.shape.rank();
        let (rows, cols) = (aval.shape[rank - 2], aval.shape[rank - 1]);
        let idx = |cx: &mut dyn AdCx, dimension: usize| {
            bind1(
                cx,
                IOTA,
                &[],
                Params::Iota {
                    dtype: DType::I32,
                    shape: [rows, cols].into(),
                    dimension,
                },
            )
        };
        let i = idx(self.cx, 0)?;
        let j = idx(self.cx, 1)?;
        let eq = bind1(self.cx, EQ, &[i, j], Params::None)?;
        let e = bind1(
            self.cx,
            CONVERT_ELEMENT_TYPE,
            &[eq],
            Params::Convert {
                new_dtype: aval.dtype,
            },
        )?;
        self.broadcast_matrix(&e, aval)
    }

    /// The diagonal of `[..., n, n]` as `[..., n]` (a sum of the masked
    /// matrix, which is linear).
    fn diag(&mut self, x: &Atom) -> Result<Atom> {
        let aval = x.aval();
        let rank = aval.shape.rank();
        let e = self.eye(&aval)?;
        let masked = self.mul(x, &e)?;
        bind1(
            self.cx,
            REDUCE_SUM,
            &[masked],
            Params::Reduce {
                axes: vec![rank - 1],
            },
        )
    }

    /// `v[..., j]` along the rows: `[..., n]` to `[..., rows, n]`
    /// (`v[..., None, :]` broadcast).
    fn rows_of(&mut self, v: &Atom, rows: usize) -> Result<Atom> {
        let aval = v.aval();
        let nb = aval.shape.rank() - 1;
        let mut shape = aval.shape.dims()[..nb].to_vec();
        shape.push(rows);
        shape.push(aval.shape[nb]);
        let mut dims: Vec<usize> = (0..nb).collect();
        dims.push(nb + 1);
        bind1(
            self.cx,
            BROADCAST_IN_DIM,
            std::slice::from_ref(v),
            Params::BroadcastInDim {
                shape: shape.into(),
                broadcast_dimensions: dims,
            },
        )
    }

    /// `v[..., i]` along the columns: `[..., n]` to `[..., n, cols]`.
    fn cols_of(&mut self, v: &Atom, cols: usize) -> Result<Atom> {
        let aval = v.aval();
        let nb = aval.shape.rank() - 1;
        let mut shape = aval.shape.dims()[..nb].to_vec();
        shape.push(aval.shape[nb]);
        shape.push(cols);
        let dims: Vec<usize> = (0..=nb).collect();
        bind1(
            self.cx,
            BROADCAST_IN_DIM,
            std::slice::from_ref(v),
            Params::BroadcastInDim {
                shape: shape.into(),
                broadcast_dimensions: dims,
            },
        )
    }

    /// `x[..., r0..r1, c0..c1]`.
    fn block(&mut self, x: &Atom, rows: (usize, usize), cols: (usize, usize)) -> Result<Atom> {
        let aval = x.aval();
        let rank = aval.shape.rank();
        let mut start = vec![0; rank];
        let mut limit = aval.shape.dims().to_vec();
        start[rank - 2] = rows.0;
        limit[rank - 2] = rows.1;
        start[rank - 1] = cols.0;
        limit[rank - 1] = cols.1;
        bind1(
            self.cx,
            SLICE,
            std::slice::from_ref(x),
            Params::Slice {
                start_indices: start,
                limit_indices: limit,
                strides: vec![1; rank],
            },
        )
    }

    /// `x` padded with zeros after its last rows and columns.
    fn pad_end(&mut self, x: &Atom, rows: usize, cols: usize) -> Result<Atom> {
        let aval = x.aval();
        let rank = aval.shape.rank();
        let mut padding_config = vec![(0i64, 0i64, 0usize); rank];
        padding_config[rank - 2].1 = rows as i64;
        padding_config[rank - 1].1 = cols as i64;
        bind1(
            self.cx,
            PAD,
            &[x.clone(), scalar(aval.dtype, Value::Int(0))],
            Params::Pad { padding_config },
        )
    }

    /// `x` padded with zeros before its first rows and columns.
    fn pad_start(&mut self, x: &Atom, rows: usize, cols: usize) -> Result<Atom> {
        let aval = x.aval();
        let rank = aval.shape.rank();
        let mut padding_config = vec![(0i64, 0i64, 0usize); rank];
        padding_config[rank - 2].0 = rows as i64;
        padding_config[rank - 1].0 = cols as i64;
        bind1(
            self.cx,
            PAD,
            &[x.clone(), scalar(aval.dtype, Value::Int(0))],
            Params::Pad { padding_config },
        )
    }

    /// Joins along the last dimension (`last`) or the one before.
    fn concat(&mut self, a: &Atom, b: &Atom, last: bool) -> Result<Atom> {
        let rank = a.aval().shape.rank();
        bind1(
            self.cx,
            CONCATENATE,
            &[a.clone(), b.clone()],
            Params::Concatenate {
                dimension: if last { rank - 1 } else { rank - 2 },
            },
        )
    }

    /// `triangular_solve` with JAX's keyword arguments (`conjugate_a`
    /// false).
    fn solve(
        &mut self,
        a: &Atom,
        b: &Atom,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> Result<Atom> {
        self.solve_conj(a, b, left_side, lower, transpose_a, false, unit_diagonal)
    }

    /// `triangular_solve` with all of JAX's keyword arguments.
    #[allow(clippy::too_many_arguments)] // The keyword arguments of JAX's function.
    fn solve_conj(
        &mut self,
        a: &Atom,
        b: &Atom,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        conjugate_a: bool,
        unit_diagonal: bool,
    ) -> Result<Atom> {
        bind1(
            self.cx,
            TRIANGULAR_SOLVE,
            &[a.clone(), b.clone()],
            Params::TriangularSolve {
                left_side,
                lower,
                transpose_a,
                conjugate_a,
                unit_diagonal,
            },
        )
    }

    /// `jnp.linalg.solve(a, b)` for square `a`, with `lu` (`P a = L U`).
    fn lu_solve(&mut self, a: &Atom, b: &Atom) -> Result<Atom> {
        let outs = self.cx.bind(LU, std::slice::from_ref(a), Params::None)?;
        let (lu, perm) = (&outs[0], &outs[2]);
        let p = self.permutation_matrix(perm, a.aval().dtype)?;
        let pb = self.matmul(&p, b)?;
        let y = self.solve(lu, &pb, true, true, false, true)?;
        self.solve(lu, &y, true, false, false, false)
    }

    /// The sum over `axis`.
    fn sum(&mut self, x: &Atom, axis: usize) -> Result<Atom> {
        bind1(
            self.cx,
            REDUCE_SUM,
            std::slice::from_ref(x),
            Params::Reduce { axes: vec![axis] },
        )
    }

    /// The one-hot matrix `P` of permutations (`i32[..., m]`), with
    /// `P[i, j] = 1` where `perm[i] == j`, so that `P @ x` permutes the rows
    /// of `x` as `x[perm]`.
    fn permutation_matrix(&mut self, perm: &Atom, dtype: DType) -> Result<Atom> {
        let aval = perm.aval();
        let nb = aval.shape.rank() - 1;
        let m = aval.shape[nb];
        let mut shape = aval.shape.dims().to_vec();
        shape.push(m);
        let j = bind1(
            self.cx,
            IOTA,
            &[],
            Params::Iota {
                dtype: DType::I32,
                shape: shape.clone().into(),
                dimension: nb + 1,
            },
        )?;
        let p = bind1(
            self.cx,
            BROADCAST_IN_DIM,
            std::slice::from_ref(perm),
            Params::BroadcastInDim {
                shape: shape.into(),
                broadcast_dimensions: (0..=nb).collect(),
            },
        )?;
        let eq = bind1(self.cx, EQ, &[p, j], Params::None)?;
        bind1(
            self.cx,
            CONVERT_ELEMENT_TYPE,
            &[eq],
            Params::Convert { new_dtype: dtype },
        )
    }

    /// `tril(x) + tril(x, -1)^T` (or the same with the upper triangle): the
    /// symmetric matrix of a triangle. For complex matrices, the Hermitian
    /// matrix of the triangle and the real part of the diagonal (JAX's
    /// `_cholesky_jvp_rule`): `real(tril(x)) + real(tril(x, -1))^T` plus `i`
    /// times `imag(tril(x, -1)) - imag(tril(x, -1))^T`.
    fn symmetrize_triangle(&mut self, x: &Atom, lower: bool) -> Result<Atom> {
        if !x.aval().dtype.is_complex() {
            let (t, strict) = if lower {
                (self.tril(x, 0)?, self.tril(x, -1)?)
            } else {
                (self.triu(x, 0)?, self.triu(x, 1)?)
            };
            let st = self.mt(&strict)?;
            return self.add(&t, &st);
        }
        let r = bind1(self.cx, REAL, std::slice::from_ref(x), Params::None)?;
        let i = bind1(self.cx, IMAG, std::slice::from_ref(x), Params::None)?;
        let (rt, rs, is) = if lower {
            (self.tril(&r, 0)?, self.tril(&r, -1)?, self.tril(&i, -1)?)
        } else {
            (self.triu(&r, 0)?, self.triu(&r, 1)?, self.triu(&i, 1)?)
        };
        let rst = self.mt(&rs)?;
        let re = self.add(&rt, &rst)?;
        let ist = self.mt(&is)?;
        let im = self.sub(&is, &ist)?;
        bind1(self.cx, COMPLEX, &[re, im], Params::None)
    }
}

/// The matrix size `(rows, cols)` of a batch of matrices.
fn dims2(a: &AVal) -> (usize, usize) {
    let r = a.shape.rank();
    (a.shape[r - 2], a.shape[r - 1])
}

/// The JVP of `cholesky` (JAX's `_cholesky_jvp_rule`, from Murray, 2016):
/// with `L = tril(cholesky(x))` and the symmetric tangent `s` of the lower
/// triangle of `dx`, `dL = L phi(L^-1 s L^-T)`, where `phi` takes the lower
/// triangle with half the diagonal. The strictly upper triangle of the
/// output is that of the input, so its tangent is that of `dx`.
pub(crate) fn cholesky_jvp(
    cx: &mut dyn AdCx,
    x: &Atom,
    dx: &Tangent,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let out = bind1(cx, CHOLESKY, std::slice::from_ref(x), Params::None)?;
    let Some(dx) = dx else {
        return Ok((vec![out], vec![None]));
    };
    let mut m = Mat { cx };
    let sigma = m.symmetrize_triangle(dx, true)?;
    let l = m.tril(&out, 0)?;
    let tmp = m.solve_conj(&l, &sigma, false, true, true, true, false)?;
    let inner = m.solve(&l, &tmp, true, true, false, false)?;
    let aval = x.aval();
    // phi: the lower triangle, with the diagonal halved (JAX divides by
    // `1 + eye`).
    let e = m.eye(&aval)?;
    let one = m.full(&aval, 1.0)?;
    let denom = m.add(&one, &e)?;
    let lower = m.tril(&inner, 0)?;
    let phi = m.div(&lower, &denom)?;
    let dl = m.matmul(&l, &phi)?;
    let upper = m.triu(dx, 1)?;
    let t = m.add(&dl, &upper)?;
    Ok((vec![out], vec![Some(t)]))
}

fn tri_params(params: &Params) -> Result<(bool, bool, bool, bool, bool)> {
    match *params {
        Params::TriangularSolve {
            left_side,
            lower,
            transpose_a,
            conjugate_a,
            unit_diagonal,
        } => Ok((left_side, lower, transpose_a, conjugate_a, unit_diagonal)),
        _ => Err(Error::Malformed(String::from(
            "triangular_solve parameters",
        ))),
    }
}

/// The JVP of `triangular_solve` (JAX's `_triangular_solve_jvp_rule_a` for
/// `a`; the solve itself, which is linear, for `b`).
pub(crate) fn triangular_solve_jvp(
    cx: &mut dyn AdCx,
    primals: &[Atom],
    tangents: &[Tangent],
    params: &Params,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let (left_side, lower, transpose_a, conjugate_a, unit_diagonal) = tri_params(params)?;
    let (a, b) = (&primals[0], &primals[1]);
    let ans = bind1(cx, TRIANGULAR_SOLVE, primals, params.clone())?;
    let mut m = Mat { cx };
    let ta = match &tangents[0] {
        None => None,
        Some(g_a) => {
            let (rows, cols) = dims2(&b.aval());
            let k = i64::from(unit_diagonal);
            let g = if lower {
                m.tril(g_a, -k)?
            } else {
                m.triu(g_a, k)?
            };
            let g = m.neg(&g)?;
            let g = if transpose_a { m.mt(&g)? } else { g };
            let g = if conjugate_a { m.conj(&g)? } else { g };
            let a_inverse = |m: &mut Mat<'_>, rhs: &Atom| {
                m.solve_conj(
                    a,
                    rhs,
                    left_side,
                    lower,
                    transpose_a,
                    conjugate_a,
                    unit_diagonal,
                )
            };
            Some(if left_side {
                if rows > cols {
                    let p = m.matmul(&g, &ans)?;
                    a_inverse(&mut m, &p)?
                } else {
                    let inv = a_inverse(&mut m, &g)?;
                    m.matmul(&inv, &ans)?
                }
            } else if rows < cols {
                let p = m.matmul(&ans, &g)?;
                a_inverse(&mut m, &p)?
            } else {
                let inv = a_inverse(&mut m, &g)?;
                m.matmul(&ans, &inv)?
            })
        }
    };
    let tb = tangents[1]
        .as_ref()
        .map(|g_b| {
            bind1(
                m.cx,
                TRIANGULAR_SOLVE,
                &[a.clone(), g_b.clone()],
                params.clone(),
            )
        })
        .transpose()?;
    let t = crate::ad::add_tangents(m.cx, ta, tb)?;
    Ok((vec![ans], vec![t]))
}

/// The transpose of `triangular_solve` in `b` (JAX's
/// `_triangular_solve_transpose_rule`): the solve with `a` transposed.
pub(crate) fn triangular_solve_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    inputs: &[TransposeInput],
    params: &Params,
) -> Result<Vec<Tangent>> {
    if inputs[0].is_linear() || !inputs[1].is_linear() {
        return Err(Error::unsupported(
            "triangular_solve",
            "the solve is linear in b only",
        ));
    }
    let Some(ct) = ct else {
        return Ok(vec![None, None]);
    };
    let Params::TriangularSolve {
        left_side,
        lower,
        transpose_a,
        conjugate_a,
        unit_diagonal,
    } = *params
    else {
        return Err(Error::Malformed(String::from(
            "triangular_solve parameters",
        )));
    };
    let a = inputs[0].constant().clone();
    let ct_b = bind1(
        cx,
        TRIANGULAR_SOLVE,
        &[a, ct.clone()],
        Params::TriangularSolve {
            left_side,
            lower,
            transpose_a: !transpose_a,
            conjugate_a,
            unit_diagonal,
        },
    )?;
    Ok(vec![None, Some(ct_b)])
}

/// `x` shifted by `shift` along its last dimension (`x[..., i - shift]`,
/// zeros where that is out of range).
fn shift_last(cx: &mut dyn AdCx, x: &Atom, shift: i64) -> Result<Atom> {
    let aval = x.aval();
    let rank = aval.shape.rank();
    let len = aval.shape[rank - 1] as i64;
    let mut padding_config = vec![(0i64, 0i64, 0usize); rank];
    // Negative padding drops entries.
    let s = shift.clamp(-len, len);
    padding_config[rank - 1] = (s, -s, 0);
    bind1(
        cx,
        PAD,
        &[x.clone(), scalar(aval.dtype, Value::Int(0))],
        Params::Pad { padding_config },
    )
}

/// The rows of `b` (`[..., m, n]`) scaled by the vector `v` (`[..., m]`).
fn scale_rows(m: &mut Mat<'_>, v: &Atom, b: &Atom) -> Result<Atom> {
    let (_, cols) = dims2(&b.aval());
    let v = m.cols_of(v, cols)?;
    m.mul(&v, b)
}

/// The product of the tridiagonal matrix of `dl`, `d`, and `du` with `b`
/// (JAX's `_tridiagonal_product`).
fn tridiagonal_product(m: &mut Mat<'_>, dl: &Atom, d: &Atom, du: &Atom, b: &Atom) -> Result<Atom> {
    let y = scale_rows(m, d, b)?;
    // Row `i` of `b` shifted down (`b[i - 1]`) and up (`b[i + 1]`).
    let shifted = |m: &mut Mat<'_>, shift: i64| -> Result<Atom> {
        let bt = m.mt(b)?;
        let s = shift_last(m.cx, &bt, shift)?;
        m.mt(&s)
    };
    let below = shifted(m, 1)?;
    let lower = scale_rows(m, dl, &below)?;
    let y = m.add(&y, &lower)?;
    let above = shifted(m, -1)?;
    let upper = scale_rows(m, du, &above)?;
    m.add(&y, &upper)
}

/// The JVP of `tridiagonal_solve` (JAX's `_tridiagonal_solve_jvp_rule`):
/// the solve of `db - dA x`, with `dA` the tridiagonal matrix of the
/// tangents of the diagonals.
pub(crate) fn tridiagonal_solve_jvp(
    cx: &mut dyn AdCx,
    primals: &[Atom],
    tangents: &[Tangent],
    params: &Params,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let ans = bind1(cx, TRIDIAGONAL_SOLVE, primals, params.clone())?;
    let mut m = Mat { cx };
    let rhs = if tangents[..3].iter().all(Option::is_none) {
        tangents[3].clone()
    } else {
        let mut diags = Vec::with_capacity(3);
        for (t, p) in tangents[..3].iter().zip(primals) {
            diags.push(match t {
                Some(t) => t.clone(),
                None => zeros(m.cx, &p.aval())?,
            });
        }
        let product = tridiagonal_product(&mut m, &diags[0], &diags[1], &diags[2], &ans)?;
        Some(match &tangents[3] {
            Some(db) => m.sub(db, &product)?,
            None => m.neg(&product)?,
        })
    };
    let t = rhs
        .map(|rhs| {
            let mut operands = primals[..3].to_vec();
            operands.push(rhs);
            bind1(m.cx, TRIDIAGONAL_SOLVE, &operands, params.clone())
        })
        .transpose()?;
    Ok((vec![ans], vec![t]))
}

/// The transpose of `tridiagonal_solve` in `b` (JAX's
/// `_tridiagonal_solve_transpose_rule`): the solve with the transposed
/// matrix, whose subdiagonal is `du` shifted down and whose superdiagonal
/// is `dl` shifted up.
pub(crate) fn tridiagonal_solve_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    inputs: &[TransposeInput],
    params: &Params,
) -> Result<Vec<Tangent>> {
    if inputs[..3].iter().any(TransposeInput::is_linear) || !inputs[3].is_linear() {
        return Err(Error::unsupported(
            "tridiagonal_solve",
            "the solve is linear in b only",
        ));
    }
    let Some(ct) = ct else {
        return Ok(vec![None, None, None, None]);
    };
    let (dl, d, du) = (
        inputs[0].constant().clone(),
        inputs[1].constant().clone(),
        inputs[2].constant().clone(),
    );
    let dl_t = shift_last(cx, &du, 1)?;
    let du_t = shift_last(cx, &dl, -1)?;
    let ct_b = bind1(
        cx,
        TRIDIAGONAL_SOLVE,
        &[dl_t, d, du_t, ct.clone()],
        params.clone(),
    )?;
    Ok(vec![None, None, None, Some(ct_b)])
}

/// The JVP of `lu` (JAX's `_lu_jvp_rule`, from de Hoog, Anderssen, and
/// Lukas): with `X = L^-1 P dA U^-1`, `dLU = L tril(X, -1) + triu(X) U`.
pub(crate) fn lu_jvp(
    cx: &mut dyn AdCx,
    a: &Atom,
    a_dot: &Tangent,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let outs = cx.bind(LU, std::slice::from_ref(a), Params::None)?;
    let Some(a_dot) = a_dot else {
        return Ok((outs, vec![None, None, None]));
    };
    let (lu, perm) = (&outs[0], &outs[2]);
    let aval = a.aval();
    let (rows, cols) = dims2(&aval);
    let k = rows.min(cols);
    let batch = &aval.shape.dims()[..aval.shape.rank() - 2];
    let shape = |r: usize, c: usize| {
        let mut d = batch.to_vec();
        d.push(r);
        d.push(c);
        AVal::new(d, aval.dtype)
    };
    let mut m = Mat { cx };
    // L (rows x rows) with a unit diagonal, U (cols x cols) with ones on
    // the diagonal past k.
    let lk = m.block(lu, (0, rows), (0, k))?;
    let lk = m.tril(&lk, -1)?;
    let l = m.pad_end(&lk, 0, rows - k)?;
    let e = m.eye(&shape(rows, rows))?;
    let l = m.add(&l, &e)?;
    let uk = m.block(lu, (0, k), (0, cols))?;
    let uk = m.triu(&uk, 0)?;
    let u = m.pad_end(&uk, cols - k, 0)?;
    let u = if cols > k {
        let e = m.eye(&shape(cols - k, cols - k))?;
        let u_eye = m.pad_start(&e, k, k)?;
        m.add(&u, &u_eye)?
    } else {
        u
    };
    let p = m.permutation_matrix(perm, aval.dtype)?;
    let pa = m.matmul(&p, a_dot)?;
    let la = m.solve(&l, &pa, true, true, false, true)?;
    let lau = m.solve(&u, &la, false, false, false, false)?;
    let lower = m.tril(&lau, -1)?;
    let l_dot = m.matmul(&l, &lower)?;
    let upper = m.triu(&lau, 0)?;
    let u_dot = m.matmul(&upper, &u)?;
    let t = m.add(&l_dot, &u_dot)?;
    Ok((outs, vec![Some(t), None, None]))
}

/// JAX's `_thin_qr_jvp` for `m >= n` (`q` is `m x n`, `r` is `n x n`).
fn thin_qr_jvp(m: &mut Mat<'_>, q: &Atom, r: &Atom, dx: &Atom) -> Result<(Atom, Atom)> {
    let dx_rinv = m.solve(r, dx, false, false, false, false)?;
    let qt = m.h(q)?;
    let qt_dx_rinv = m.matmul(&qt, &dx_rinv)?;
    let lower = m.tril(&qt_dx_rinv, -1)?;
    let lower_t = m.h(&lower)?;
    let d_o = m.sub(&lower, &lower_t)?;
    // For complex matrices, the imaginary part of the diagonal.
    let d_o = if qt_dx_rinv.aval().dtype.is_complex() {
        let re = m.real(&qt_dx_rinv)?;
        let re = m.astype(&re, qt_dx_rinv.aval().dtype)?;
        let im = m.sub(&qt_dx_rinv, &re)?;
        let e = m.eye(&qt_dx_rinv.aval())?;
        let diag = m.mul(&e, &im)?;
        m.add(&d_o, &diag)?
    } else {
        d_o
    };
    let a = m.sub(&d_o, &qt_dx_rinv)?;
    let qa = m.matmul(q, &a)?;
    let dq = m.add(&qa, &dx_rinv)?;
    let b = m.sub(&qt_dx_rinv, &d_o)?;
    let dr = m.matmul(&b, r)?;
    Ok((dq, dr))
}

/// The JVP of `qr` (JAX's `qr_jvp_rule`): the thin rule, extended to wide
/// matrices and to the square `q` of tall matrices. With `pivoting`, the
/// rule of the permuted columns `x[..., p]` (the permutation has no
/// tangent); unlike JAX's rule, which permutes only the tangent, the
/// second block of wide matrices is also taken from the permuted `x`.
pub(crate) fn qr_jvp(
    cx: &mut dyn AdCx,
    x: &Atom,
    dx: &Tangent,
    full_matrices: bool,
    pivoting: bool,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let params = Params::Qr {
        full_matrices,
        pivoting,
    };
    let outs = cx.bind(QR, std::slice::from_ref(x), params)?;
    let Some(dx) = dx else {
        let none = vec![None; outs.len()];
        return Ok((outs, none));
    };
    let (q, r) = (&outs[0], &outs[1]);
    let aval = x.aval();
    let (rows, cols) = dims2(&aval);
    let mut m = Mat { cx };
    // `x[..., p] = x P^T`, with the one-hot matrix of the permutation.
    let (x, dx) = if pivoting {
        let pm = m.permutation_matrix(&outs[2], aval.dtype)?;
        let pmt = m.mt(&pm)?;
        (m.matmul(x, &pmt)?, m.matmul(dx, &pmt)?)
    } else {
        (x.clone(), dx.clone())
    };
    let (x, dx) = (&x, &dx);
    let extra = if pivoting { vec![None] } else { Vec::new() };
    if rows < cols {
        let x2 = m.block(x, (0, rows), (rows, cols))?;
        let dx1 = m.block(dx, (0, rows), (0, rows))?;
        let dx2 = m.block(dx, (0, rows), (rows, cols))?;
        let r1 = m.block(r, (0, rows), (0, rows))?;
        let (dq, dr1) = thin_qr_jvp(&mut m, q, &r1, &dx1)?;
        let dqt = m.h(&dq)?;
        let a = m.matmul(&dqt, &x2)?;
        let qt = m.h(q)?;
        let b = m.matmul(&qt, &dx2)?;
        let dr2 = m.add(&a, &b)?;
        let dr = m.concat(&dr1, &dr2, true)?;
        let mut t = vec![Some(dq), Some(dr)];
        t.extend(extra);
        return Ok((outs.clone(), t));
    }
    let (q_mn, r_nn) = if full_matrices {
        (
            m.block(q, (0, rows), (0, cols))?,
            m.block(r, (0, cols), (0, cols))?,
        )
    } else {
        (q.clone(), r.clone())
    };
    let (dq_mn, dr_nn) = thin_qr_jvp(&mut m, &q_mn, &r_nn, dx)?;
    if !full_matrices || rows == cols {
        let mut t = vec![Some(dq_mn), Some(dr_nn)];
        t.extend(extra);
        return Ok((outs.clone(), t));
    }
    // The full Q of a tall matrix (Roberts and Roberts, 2024, eqs. 32-33).
    let (n, p) = (cols, rows - cols);
    let q_nn = m.block(&q_mn, (0, n), (0, n))?;
    let q_pn = m.block(&q_mn, (n, rows), (0, n))?;
    let q_mp = m.block(q, (0, rows), (n, rows))?;
    let dq_nn = m.block(&dq_mn, (0, n), (0, n))?;
    let dq_pn = m.block(&dq_mn, (n, rows), (0, n))?;
    let e = m.eye(&q_nn.aval())?;
    let q_nn_i = m.sub(&q_nn, &e)?;
    // Z_pn^H solves (Q_nn - I)^H Z^H = Q_pn^H, with LU (JAX's `lu_solve`
    // with `trans = 2`): A = P^T L U, so A^H = U^H L^H P.
    let lu_outs = m.cx.bind(LU, &[q_nn_i], Params::None)?;
    let (lu, perm) = (&lu_outs[0], &lu_outs[2]);
    let q_pn_t = m.h(&q_pn)?;
    let y = m.solve_conj(lu, &q_pn_t, true, false, true, true, false)?;
    let z = m.solve_conj(lu, &y, true, true, true, true, true)?;
    let pm = m.permutation_matrix(perm, aval.dtype)?;
    let pmt = m.mt(&pm)?;
    let z_pn_t = m.matmul(&pmt, &z)?;
    let z_pn = m.h(&z_pn_t)?;
    // dQ_mp = dQ_mn Z_pn^T - (Q_mn + Q_mp Z_pn) (dQ_pn - Z_pn dQ_nn)^T
    let a = m.matmul(&dq_mn, &z_pn_t)?;
    let qz = m.matmul(&q_mp, &z_pn)?;
    let left = m.add(&q_mn, &qz)?;
    let zd = m.matmul(&z_pn, &dq_nn)?;
    let right = m.sub(&dq_pn, &zd)?;
    let right_t = m.h(&right)?;
    let b = m.matmul(&left, &right_t)?;
    let dq_mp = m.sub(&a, &b)?;
    let dq = m.concat(&dq_mn, &dq_mp, true)?;
    let mut zshape = aval.shape.dims().to_vec();
    let rank = zshape.len();
    zshape[rank - 2] = p;
    zshape[rank - 1] = n;
    let zero_rows = zeros(m.cx, &AVal::new(zshape, aval.dtype))?;
    let dr = m.concat(&dr_nn, &zero_rows, false)?;
    let mut t = vec![Some(dq), Some(dr)];
    t.extend(extra);
    Ok((outs.clone(), t))
}

/// The JVP of `eigh` (JAX's `_eigh_jvp_rule`, for distinct eigenvalues):
/// with `S = V^T dA V`, `dw = diag(S)` and `dV = V (F * S)`, where
/// `F[i, j] = 1 / (w[j] - w[i])` off the diagonal and zero on it. `dA` is
/// symmetrized from the triangle the primitive reads.
pub(crate) fn eigh_jvp(
    cx: &mut dyn AdCx,
    a: &Atom,
    a_dot: &Tangent,
    params: &Params,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let Params::Eigh { lower, .. } = *params else {
        return Err(Error::Malformed(String::from("eigh parameters")));
    };
    let outs = cx.bind(EIGH, std::slice::from_ref(a), params.clone())?;
    let Some(a_dot) = a_dot else {
        return Ok((outs, vec![None, None]));
    };
    let (v, w) = (&outs[0], &outs[1]);
    let aval = a.aval();
    let (n, _) = dims2(&aval);
    let mut m = Mat { cx };
    let a_dot = m.symmetrize_triangle(a_dot, lower)?;
    // F in the real type of the eigenvalues, then in the matrix's type.
    let real_aval = AVal::new(aval.shape.clone(), aval.dtype.real_dtype());
    let e = m.eye(&real_aval)?;
    let wj = m.rows_of(w, n)?;
    let wi = m.cols_of(w, n)?;
    let delta = m.sub(&wj, &wi)?;
    let delta = m.add(&delta, &e)?;
    let one = m.full(&real_aval, 1.0)?;
    let f = m.div(&one, &delta)?;
    let f = m.sub(&f, &e)?;
    let f = m.astype(&f, aval.dtype)?;
    let vt = m.h(v)?;
    let vta = m.matmul(&vt, &a_dot)?;
    let s = m.matmul(&vta, v)?;
    let fs = m.mul(&f, &s)?;
    let dv = m.matmul(v, &fs)?;
    let s_re = m.real(&s)?;
    let dw = m.diag(&s_re)?;
    Ok((outs, vec![Some(dv), Some(dw)]))
}

/// The JVP of `svd` (JAX's `_svd_jvp_rule`, for distinct nonzero singular
/// values), which, like JAX's, does not support the full `u` and `vt` of
/// non-square matrices.
pub(crate) fn svd_jvp(
    cx: &mut dyn AdCx,
    a: &Atom,
    a_dot: &Tangent,
    full_matrices: bool,
    compute_uv: bool,
    subset_by_index: Option<(usize, usize)>,
    algorithm: Option<ruxla_ir::SvdAlgorithm>,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let aval = a.aval();
    let (rows, cols) = dims2(&aval);
    if compute_uv && full_matrices && rows != cols {
        return Err(Error::unsupported(
            "svd",
            "the JVP is not implemented for full matrices (as in JAX)",
        ));
    }
    let reduced = cx.bind(
        SVD,
        std::slice::from_ref(a),
        Params::Svd {
            full_matrices: false,
            compute_uv: true,
            subset_by_index,
            algorithm,
        },
    )?;
    let primals = if compute_uv {
        reduced.clone()
    } else {
        vec![reduced[0].clone()]
    };
    let Some(da) = a_dot else {
        let none = vec![None; primals.len()];
        return Ok((primals, none));
    };
    let (s, u, vt) = (&reduced[0], &reduced[1], &reduced[2]);
    let k = rows.min(cols);
    let mut m = Mat { cx };
    let dtype = aval.dtype;
    let ut = m.h(u)?;
    let v = m.h(vt)?;
    let uda = m.matmul(&ut, da)?;
    let ds_mat = m.matmul(&uda, &v)?;
    let ds_re = m.real(&ds_mat)?;
    let ds = m.diag(&ds_re)?;
    if !compute_uv {
        return Ok((primals, vec![Some(ds)]));
    }
    // The factors of the singular values in their real type, converted
    // to the matrix's type where they multiply matrices.
    let kk = ds_re.aval();
    let s_row = m.rows_of(s, k)?; // [i, j] = s[j]
    let s_col = m.cols_of(s, k)?; // [i, j] = s[i]
    let sum = m.add(&s_row, &s_col)?;
    let diff = m.sub(&s_row, &s_col)?;
    let s_diffs = m.mul(&sum, &diff)?;
    let e = m.eye(&kk)?;
    let one = m.full(&kk, 1.0)?;
    let denom = m.add(&s_diffs, &e)?;
    let f = m.div(&one, &denom)?;
    let f = m.sub(&f, &e)?;
    let f = m.astype(&f, dtype)?;
    let s_row_c = m.astype(&s_row, dtype)?;
    let s_col_c = m.astype(&s_col, dtype)?;
    let dss = m.mul(&s_row_c, &ds_mat)?;
    let sds = m.mul(&s_col_c, &ds_mat)?;
    // 1 / s, with zeros for zero singular values.
    let zero = zeros(m.cx, &s.aval())?;
    let is_zero = bind1(m.cx, EQ, &[s.clone(), zero], Params::None)?;
    let s_zeros = bind1(
        m.cx,
        CONVERT_ELEMENT_TYPE,
        &[is_zero],
        Params::Convert {
            new_dtype: s.aval().dtype,
        },
    )?;
    let ones = m.full(&s.aval(), 1.0)?;
    let s_safe = m.add(s, &s_zeros)?;
    let s_inv = m.div(&ones, &s_safe)?;
    let s_inv = m.sub(&s_inv, &s_zeros)?;
    let s_inv_rows = m.rows_of(&s_inv, k)?;
    let s_inv_mat = m.mul(&s_inv_rows, &e)?;
    let s_inv_mat = m.astype(&s_inv_mat, dtype)?;
    let ds_t = m.h(&ds_mat)?;
    let skew = m.sub(&ds_mat, &ds_t)?;
    let half = m.full(&ds_mat.aval(), 0.5)?;
    let skew = m.mul(&half, &skew)?;
    let dudv_diag = m.mul(&skew, &s_inv_mat)?;
    let dss_t = m.h(&dss)?;
    let sym_u = m.add(&dss, &dss_t)?;
    let fu = m.mul(&f, &sym_u)?;
    let inner_u = m.add(&fu, &dudv_diag)?;
    let mut du = m.matmul(u, &inner_u)?;
    let sds_t = m.h(&sds)?;
    let sym_v = m.add(&sds, &sds_t)?;
    let fv = m.mul(&f, &sym_v)?;
    let mut dv = m.matmul(&v, &fv)?;
    if rows > cols {
        let dav = m.matmul(da, &v)?;
        let utdav = m.matmul(&ut, &dav)?;
        let proj = m.matmul(u, &utdav)?;
        let resid = m.sub(&dav, &proj)?;
        let s_dim = m.rows_of(s, rows)?;
        let s_dim = m.astype(&s_dim, dtype)?;
        let corr = m.div(&resid, &s_dim)?;
        du = m.add(&du, &corr)?;
    }
    if cols > rows {
        let dat = m.h(da)?;
        let dahu = m.matmul(&dat, u)?;
        let vtdahu = m.matmul(vt, &dahu)?;
        let proj = m.matmul(&v, &vtdahu)?;
        let resid = m.sub(&dahu, &proj)?;
        let s_dim = m.rows_of(s, cols)?;
        let s_dim = m.astype(&s_dim, dtype)?;
        let corr = m.div(&resid, &s_dim)?;
        dv = m.add(&dv, &corr)?;
    }
    let dvt = m.h(&dv)?;
    Ok((primals, vec![Some(ds), Some(du), Some(dvt)]))
}

/// The JVP of `eig` (JAX's `eig_jvp_rule`): `dw = diag(V^-1 dA V)` for the
/// eigenvalues, and, with `enable_eigvec_derivs` (JAX's opt-in, valid for
/// distinct eigenvalues), the derivatives of the eigenvectors under
/// `geev`'s normalization (JAX's `_eig_vec_jvp`); without it, the
/// eigenvectors are not differentiable, as in JAX.
pub(crate) fn eig_jvp(
    cx: &mut dyn AdCx,
    a: &Atom,
    da: &Tangent,
    left: bool,
    right: bool,
    enable_eigvec_derivs: bool,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    if (left || right) && !enable_eigvec_derivs {
        return Err(Error::unsupported(
            "eig",
            "derivatives of non-symmetric eigenvectors need enable_eigvec_derivs (as in JAX)",
        ));
    }
    let outs = cx.bind(
        EIG,
        std::slice::from_ref(a),
        Params::Eig {
            compute_left_eigenvectors: left,
            compute_right_eigenvectors: true,
            enable_eigvec_derivs,
        },
    )?;
    let w = outs[0].clone();
    let vr = outs.last().expect("right eigenvectors").clone();
    let mut primals = vec![w.clone()];
    if left {
        primals.push(outs[1].clone());
    }
    if right {
        primals.push(vr.clone());
    }
    let Some(da) = da else {
        let none = vec![None; primals.len()];
        return Ok((primals, none));
    };
    let mut m = Mat { cx };
    let dtype = w.aval().dtype;
    let da = m.astype(da, dtype)?;
    if !(left || right) {
        let x = m.lu_solve(&vr, &da)?;
        let vrt = m.mt(&vr)?;
        let prod = m.mul(&x, &vrt)?;
        let rank = prod.aval().shape.rank();
        let dw = m.sum(&prod, rank - 1)?;
        return Ok((primals, vec![Some(dw)]));
    }
    let (dw, dvr) = eig_vec_jvp(&mut m, &w, &vr, &da)?;
    let mut tangents = vec![Some(dw)];
    if left {
        let wc = m.conj(&w)?;
        let dah = m.h(&da)?;
        let (_, dvl) = eig_vec_jvp(&mut m, &wc, &outs[1], &dah)?;
        tangents.push(Some(dvl));
    }
    if right {
        tangents.push(Some(dvr));
    }
    Ok((primals, tangents))
}

/// JAX's `_eig_vec_jvp`: the derivatives of the eigenvalues `w` and of the
/// eigenvectors `v` (columns, unit norm, largest component real).
fn eig_vec_jvp(m: &mut Mat<'_>, w: &Atom, v: &Atom, da: &Atom) -> Result<(Atom, Atom)> {
    let aval = v.aval();
    let rank = aval.shape.rank();
    let n = aval.shape[rank - 1];
    if n == 0 {
        return Ok((zeros(m.cx, &w.aval())?, zeros(m.cx, &aval)?));
    }
    let eye = m.eye(&aval)?;
    let w_row = m.rows_of(w, n)?; // [i, j] = w[j]
    let w_col = m.cols_of(w, n)?; // [i, j] = w[i]
    let delta = m.sub(&w_row, &w_col)?;
    let delta = m.add(&eye, &delta)?;
    let one = m.full(&aval, 1.0)?;
    let f = m.div(&one, &delta)?;
    let f = m.sub(&f, &eye)?;
    let x = m.lu_solve(v, da)?;
    let p = m.matmul(&x, v)?;
    let dw = m.diag(&p)?;
    let fp = m.mul(&f, &p)?;
    let u = m.matmul(v, &fp)?;
    // The row of the component of largest magnitude of each column.
    let abs = bind1(m.cx, ABS, std::slice::from_ref(v), Params::None)?;
    let k = bind1(
        m.cx,
        ARGMAX,
        &[abs],
        Params::ArgMinMax {
            axis: rank - 2,
            index_dtype: DType::I32,
        },
    )?;
    let rows = bind1(
        m.cx,
        IOTA,
        &[],
        Params::Iota {
            dtype: DType::I32,
            shape: aval.shape.clone(),
            dimension: rank - 2,
        },
    )?;
    let k_rows = m.rows_of(&k, n)?;
    let is_k = bind1(m.cx, EQ, &[rows, k_rows], Params::None)?;
    let mask = m.astype(&is_k, aval.dtype)?;
    let vc = m.conj(v)?;
    let vcu = m.mul(&vc, &u)?;
    let s1 = m.sum(&vcu, rank - 2)?;
    let mu = m.mul(&mask, &u)?;
    let s2 = m.sum(&mu, rank - 2)?;
    let mv = m.mul(&mask, v)?;
    let s3 = m.sum(&mv, rank - 2)?;
    let re1 = bind1(m.cx, REAL, &[s1], Params::None)?;
    let re1 = m.neg(&re1)?;
    let im2 = bind1(m.cx, IMAG, &[s2], Params::None)?;
    let re3 = bind1(m.cx, REAL, &[s3], Params::None)?;
    let q = m.div(&im2, &re3)?;
    let q = m.neg(&q)?;
    let c = bind1(m.cx, COMPLEX, &[re1, q], Params::None)?;
    let c_rows = m.rows_of(&c, n)?;
    let vc = m.mul(v, &c_rows)?;
    let dv = m.add(&u, &vc)?;
    Ok((dw, dv))
}
