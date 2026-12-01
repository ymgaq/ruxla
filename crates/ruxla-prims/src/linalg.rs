//! Linear algebra, following JAX's `jax._src.lax.linalg`: `cholesky`,
//! `triangular_solve`, `lu`, `lu_pivots_to_permutation`, `qr`, `eigh`,
//! `svd`, `eig`, `schur`, `hessenberg`, `householder_product`, `ormqr`,
//! `tridiagonal`, `tridiagonal_solve`, `cholesky_update`, and
//! `symmetric_product`.
//!
//! Every primitive takes batches of matrices (`[..., m, n]`, the batch
//! dimensions first) of `f32`, `f64`, `c64`, or `c128` (the eigenvalues of
//! `eigh` and the singular values of `svd` are real). The kernels are in
//! `ruxla_kernels::linalg`; the lowering is in `linalg_lower`, the
//! differentiation rules in `linalg_ad`.

use ruxla_ir::ad::{AdCx, Tangent, TransposeInput};
use ruxla_ir::batching::{BatchCx, Batched};
use ruxla_ir::lowering::{HloValue, LowerCx, Platform, Target, i64_array};
use ruxla_ir::{
    AVal, Atom, DType, EighImplementation, Error, EvalCx, HostArray, Params, Prim, Primitive,
    Result, SvdAlgorithm,
};
use ruxla_kernels::linalg::{self as k, TriangularSolveOptions};
use ruxla_kernels::{Buffer, Value};

use crate::batching::{self as b, bdim_at_front};
use crate::linalg_ad as lad;
use crate::linalg_lower::{
    Abi, FfiCall, abi, conj_hlo, eigh_phases, eye, ffi_call, info_aval, info_ok, lapack_target,
    lower_pivots_to_permutation, replace_not_ok_with_nan, slice_to, svd_phases, transpose_last,
    tri_mask, triu,
};
use crate::structural::RESHAPE;
use crate::util::{arity, no_params, wrong_params};

/// Evaluates `$body` with `$v` bound to the elements of a buffer of
/// linear algebra and `$t` to their type (`f32`, `f64`, `c64`, or `c128`).
macro_rules! with_float {
    ($prim:expr, $x:expr, |$v:ident: $t:ident| $body:expr) => {
        match $x.buffer() {
            Buffer::F32($v) => {
                type $t = f32;
                $body
            }
            Buffer::F64($v) => {
                type $t = f64;
                $body
            }
            Buffer::C64($v) => {
                type $t = ruxla_kernels::c64;
                $body
            }
            Buffer::C128($v) => {
                type $t = ruxla_kernels::c128;
                $body
            }
            _ => return Err(not_float($prim, &$x.aval())),
        }
    };
}

fn not_float(prim: &'static str, a: &AVal) -> Error {
    Error::type_error(
        prim,
        format!("expected f32, f64, c64, or c128 matrices, got {a}"),
    )
}

/// Checks a batch of `f32`, `f64`, `c64`, or `c128` matrices and returns
/// the batch dimensions and the matrix size.
fn matrices(prim: &'static str, a: &AVal) -> Result<(Vec<usize>, usize, usize)> {
    if !matches!(a.dtype, DType::F32 | DType::F64 | DType::C64 | DType::C128) {
        return Err(not_float(prim, a));
    }
    let rank = a.shape.rank();
    if rank < 2 {
        return Err(Error::type_error(
            prim,
            format!("expected a matrix or a batch of matrices, got {a}"),
        ));
    }
    let d = a.shape.dims();
    Ok((d[..rank - 2].to_vec(), d[rank - 2], d[rank - 1]))
}

/// The shape `batch + [rows, cols]`.
fn batched(batch: &[usize], rows: usize, cols: usize, dtype: DType) -> AVal {
    let mut d = batch.to_vec();
    d.push(rows);
    d.push(cols);
    AVal::new(d, dtype)
}

/// The shape `batch + [len]`.
fn batched_vec(batch: &[usize], len: usize, dtype: DType) -> AVal {
    let mut d = batch.to_vec();
    d.push(len);
    AVal::new(d, dtype)
}

/// JAX's `expand_dims_batcher`: every operand with its batch dimension
/// first (broadcast if unbatched), and every output batched there.
fn batch_leading(
    cx: &mut dyn BatchCx,
    prim: Prim,
    inputs: &[Batched],
    params: &Params,
) -> Result<Vec<Batched>> {
    let atoms = inputs
        .iter()
        .map(|x| bdim_at_front(cx, x))
        .collect::<Result<Vec<_>>>()?;
    let outs = cx.bind(prim, &atoms, params.clone())?;
    Ok(outs.into_iter().map(|a| Batched::mapped(a, 0)).collect())
}

/// Whether the call is compiled for a GPU by a PJRT plugin from Rust, where
/// XLA's own decompositions (`stablehlo.cholesky`, `stablehlo.triangular_solve`,
/// and the `Qr` and `ProductOfElementaryHouseholderReflectors` custom calls,
/// which XLA expands into operations) run on the device instead of ruxla's
/// handlers, which copy to the host.
fn xla_gpu(cx: &dyn LowerCx) -> bool {
    cx.target() == Target::Pjrt && cx.platform() == Platform::Gpu
}

/// A custom call that XLA implements itself (row-major, no attributes).
fn xla_call(
    cx: &mut dyn LowerCx,
    target: &str,
    operands: &[HloValue],
    results: &[AVal],
) -> Vec<HloValue> {
    ffi_call(
        cx,
        &FfiCall {
            target,
            operands,
            results,
            config: "",
            column_major: false,
            aliases: &[],
            num_non_batch_dims: None,
        },
    )
}

/// The arguments of a ruxla handler: row-major operands, no aliasing.
fn ruxla_call(
    cx: &mut dyn LowerCx,
    target: &str,
    operands: &[HloValue],
    results: &[AVal],
    config: &str,
) -> Vec<HloValue> {
    ffi_call(
        cx,
        &FfiCall {
            target,
            operands,
            results,
            config,
            column_major: false,
            aliases: &[],
            num_non_batch_dims: None,
        },
    )
}

/// A call of a LAPACK or cuSOLVER handler as JAX's `_linalg_ffi_lowering`
/// emits it: column-major matrices, the first operand aliased with the
/// first result unless `aliases` says otherwise.
fn jax_call(
    cx: &mut dyn LowerCx,
    target: &str,
    operands: &[HloValue],
    results: &[AVal],
    config: &str,
    aliases: &[(usize, usize)],
) -> Vec<HloValue> {
    ffi_call(
        cx,
        &FfiCall {
            target,
            operands,
            results,
            config,
            column_major: true,
            aliases,
            num_non_batch_dims: Some(2),
        },
    )
}

/// An attribute of a character for LAPACK (`uplo = 76 : ui8` for `'L'`).
fn char_attr(name: &str, c: char) -> String {
    format!("{name} = {} : ui8", u32::from(c))
}

// --- cholesky ---------------------------------------------------------

/// `cholesky`.
#[derive(Debug)]
pub(crate) struct Cholesky;
/// The Cholesky factor `L` (`A = L L^T`) of each symmetric positive
/// definite matrix, read from its lower triangle; the strictly upper
/// triangle of the result is that of the input, and matrices that are not
/// positive definite give NaNs (as JAX's `cholesky_p` on CPU and GPU).
pub static CHOLESKY: Prim = Prim::new(&Cholesky);

impl Primitive for Cholesky {
    fn name(&self) -> &'static str {
        "cholesky"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        no_params(self.name(), params)?;
        let (_, m, n) = matrices(self.name(), &inputs[0])?;
        if m != n {
            return Err(Error::type_error(
                self.name(),
                format!("the input must be square, got {}", inputs[0]),
            ));
        }
        Ok(vec![inputs[0].clone()])
    }

    fn eval(&self, _: &dyn EvalCx, inputs: &[HostArray], _: &Params) -> Result<Vec<HostArray>> {
        let x = &inputs[0];
        let (batch, n, _) = matrices(self.name(), &x.aval())?;
        let count = batch.iter().product();
        let out = with_float!(self.name(), x, |v: T| Buffer::from_vec(k::cholesky::<T>(
            v, count, n
        )));
        Ok(vec![HostArray::from_buffer(out, x.shape().clone())])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batch_leading(cx, CHOLESKY, inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let x = &inputs[0];
        let (batch, n, _) = matrices(self.name(), &x.aval)?;
        if xla_gpu(cx) && n > 0 {
            // XLA's Cholesky factorization on the device: NaNs everywhere
            // for matrices that are not positive definite. The strictly
            // upper triangle is the input's (NaN too on failure, through a
            // factor `1 + 0 l[0, 0]`).
            let aval = x.aval.clone();
            let l = cx.op1("stablehlo.cholesky", inputs, "lower = true", &aval);
            let rank = aval.shape.rank();
            let mut limits = aval.shape.dims().to_vec();
            limits[rank - 2] = 1;
            limits[rank - 1] = 1;
            let corner = slice_to(cx, l.clone(), &limits);
            let corner = cx.op1(
                "stablehlo.broadcast_in_dim",
                &[corner],
                &format!(
                    "broadcast_dimensions = {}",
                    i64_array(&(0..rank).collect::<Vec<_>>())
                ),
                &aval,
            );
            let zero = cx.splat(Value::Int(0), &aval);
            let one = cx.splat(Value::Int(1), &aval);
            let factor = cx.op1("stablehlo.multiply", &[zero, corner], "", &aval);
            let factor = cx.op1("stablehlo.add", &[one, factor], "", &aval);
            let upper = cx.op1("stablehlo.multiply", &[x.clone(), factor], "", &aval);
            let lower = tri_mask(cx, &aval.shape, 0);
            return Ok(vec![cx.op1(
                "stablehlo.select",
                &[lower, l, upper],
                "",
                &aval,
            )]);
        }
        let abi = abi(cx);
        let (target, config) = match abi {
            Abi::Ruxla => return Ok(ruxla_call(cx, "ruxla_cholesky", inputs, outputs, "")),
            Abi::Lapack => (lapack_target("potrf", x.aval.dtype), char_attr("uplo", 'L')),
            Abi::Cusolver => (
                String::from("cusolver_potrf_ffi"),
                String::from("lower = true"),
            ),
        };
        let results = [x.aval.clone(), info_aval(&batch)];
        let mut outs = jax_call(cx, &target, inputs, &results, &config, &[(0, 0)]);
        let info = outs.pop().expect("info");
        let ok = info_ok(cx, &info, false);
        Ok(vec![replace_not_ok_with_nan(cx, &ok, outs.remove(0))])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        _: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        lad::cholesky_jvp(cx, &primals[0], &tangents[0])
    }
}

// --- triangular_solve -------------------------------------------------

/// `triangular_solve`.
#[derive(Debug)]
pub(crate) struct TriangularSolve;
/// Solves `op(a) x = b` or `x op(a) = b` for a triangular `a`
/// ([`Params::TriangularSolve`]); only the triangle of `a` given by `lower`
/// is read (without the diagonal for `unit_diagonal`).
pub static TRIANGULAR_SOLVE: Prim = Prim::new(&TriangularSolve);

fn tri_options(prim: &'static str, params: &Params) -> Result<TriangularSolveOptions> {
    match *params {
        Params::TriangularSolve {
            left_side,
            lower,
            transpose_a,
            conjugate_a,
            unit_diagonal,
        } => Ok(TriangularSolveOptions {
            left_side,
            lower,
            transpose_a,
            conjugate_a,
            unit_diagonal,
        }),
        _ => Err(wrong_params(prim)),
    }
}

impl Primitive for TriangularSolve {
    fn name(&self) -> &'static str {
        "triangular_solve"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 2)?;
        let o = tri_options(self.name(), params)?;
        let (a, b) = (&inputs[0], &inputs[1]);
        let (a_batch, k1, k2) = matrices(self.name(), a)?;
        let (b_batch, m, n) = matrices(self.name(), b)?;
        if k1 != k2 {
            return Err(Error::type_error(
                self.name(),
                format!("the first input must be square, got {a}"),
            ));
        }
        if a.dtype != b.dtype || a_batch != b_batch {
            return Err(Error::type_error(
                self.name(),
                format!("the inputs must have the same type and batch dimensions, got {a} and {b}"),
            ));
        }
        let common = if o.left_side { m } else { n };
        if common != k1 {
            return Err(Error::type_error(
                self.name(),
                format!("incompatible shapes {a} and {b}"),
            ));
        }
        Ok(vec![b.clone()])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let o = tri_options(self.name(), params)?;
        let (a, b) = (&inputs[0], &inputs[1]);
        let (batch, m, n) = matrices(self.name(), &b.aval())?;
        let count = batch.iter().product();
        let out = with_float!(self.name(), a, |av: T| {
            let bv = b.as_slice::<T>()?;
            Buffer::from_vec(k::triangular_solve::<T>(av, bv, count, m, n, o))
        });
        Ok(vec![HostArray::from_buffer(out, b.shape().clone())])
    }

    /// JAX's `_triangular_solve_batching_rule`: an unbatched `a` solves
    /// for the batch of `b` folded into its columns (or rows); otherwise
    /// both are batched first.
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let o = tri_options(self.name(), params)?;
        let (a, y) = (&inputs[0], &inputs[1]);
        if a.bdim.is_some() || y.bdim.is_none() {
            return batch_leading(cx, TRIANGULAR_SOLVE, inputs, params);
        }
        let y_aval = y.atom.aval();
        let rank = y_aval.shape.rank();
        // Move the batch dimension next to the dimension it folds into.
        let to = if o.left_side { rank - 1 } else { rank - 2 };
        let moved = b::move_bdim(cx, y, to)?;
        let moved_shape = moved.aval().shape;
        let mut flat = moved_shape.dims().to_vec();
        if o.left_side {
            let last = flat.pop().expect("rank") * flat.pop().expect("rank");
            flat.push(last);
        } else {
            let cols = flat.pop().expect("rank");
            let rows = flat.pop().expect("rank") * flat.pop().expect("rank");
            flat.push(rows);
            flat.push(cols);
        }
        let y_flat = b::bind1(
            cx,
            RESHAPE,
            &[moved],
            Params::Reshape {
                new_sizes: flat.into(),
            },
        )?;
        let out = b::bind1(
            cx,
            TRIANGULAR_SOLVE,
            &[a.atom.clone(), y_flat],
            params.clone(),
        )?;
        let out = b::bind1(
            cx,
            RESHAPE,
            &[out],
            Params::Reshape {
                new_sizes: moved_shape,
            },
        )?;
        Ok(vec![Batched::mapped(out, to)])
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let o = tri_options(self.name(), params)?;
        // XLA's triangular solve on the device, as JAX's on GPU.
        let abi = if xla_gpu(cx) { Abi::Cusolver } else { abi(cx) };
        match abi {
            Abi::Ruxla => {
                let config = format!(
                    "conjugate_a = {}, left_side = {}, lower = {}, transpose_a = {}, \
                     unit_diagonal = {}",
                    o.conjugate_a, o.left_side, o.lower, o.transpose_a, o.unit_diagonal
                );
                Ok(ruxla_call(
                    cx,
                    "ruxla_triangular_solve",
                    inputs,
                    outputs,
                    &config,
                ))
            }
            Abi::Lapack => {
                let (inputs, conjugate) = conjugate_untransposed(cx, inputs, o);
                let target = lapack_target("trsm", inputs[0].aval.dtype);
                let trans = match (o.transpose_a, conjugate) {
                    (false, _) => 'N',
                    (true, false) => 'T',
                    (true, true) => 'C',
                };
                let config = [
                    char_attr("diag", if o.unit_diagonal { 'U' } else { 'N' }),
                    char_attr("side", if o.left_side { 'L' } else { 'R' }),
                    char_attr("trans_x", trans),
                    char_attr("uplo", if o.lower { 'L' } else { 'U' }),
                ]
                .join(", ");
                Ok(jax_call(cx, &target, &inputs, outputs, &config, &[(1, 0)]))
            }
            Abi::Cusolver => {
                let (inputs, conjugate) = conjugate_untransposed(cx, inputs, o);
                let inputs = &inputs[..];
                let transpose = match (o.transpose_a, conjugate) {
                    (false, _) => "NO_TRANSPOSE",
                    (true, false) => "TRANSPOSE",
                    (true, true) => "ADJOINT",
                };
                let attrs = format!(
                    "left_side = {}, lower = {}, transpose_a = #stablehlo<transpose {transpose}>, \
                     unit_diagonal = {}",
                    o.left_side, o.lower, o.unit_diagonal
                );
                Ok(vec![cx.op1(
                    "stablehlo.triangular_solve",
                    inputs,
                    &attrs,
                    &outputs[0],
                )])
            }
        }
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        lad::triangular_solve_jvp(cx, primals, tangents, params)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        lad::triangular_solve_transpose(cx, &cotangents[0], inputs, params)
    }
}

/// JAX's lowering of `conjugate_a` without `transpose_a`: `a` is
/// conjugated first (complex `a` only). Returns the inputs and whether the
/// solve still conjugates (with a transpose: the adjoint).
fn conjugate_untransposed(
    cx: &mut dyn LowerCx,
    inputs: &[HloValue],
    o: TriangularSolveOptions,
) -> (Vec<HloValue>, bool) {
    let complex = inputs[0].aval.dtype.is_complex();
    let mut inputs = inputs.to_vec();
    if complex && o.conjugate_a && !o.transpose_a {
        inputs[0] = conj_hlo(cx, &inputs[0]);
        return (inputs, false);
    }
    (inputs, complex && o.conjugate_a)
}

// --- lu -----------------------------------------------------------------

/// `lu`.
#[derive(Debug)]
pub(crate) struct Lu;
/// The LU factorization with partial pivoting of each matrix: the factors
/// (`L` below the diagonal with an implicit unit diagonal, `U` on and
/// above it), the pivots (`i32[..., min(m, n)]`, 0-based row swaps), and
/// the permutation (`i32[..., m]`), as JAX's `lu_p`.
pub static LU: Prim = Prim::new(&Lu);

impl Primitive for Lu {
    fn name(&self) -> &'static str {
        "lu"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        no_params(self.name(), params)?;
        let (batch, m, n) = matrices(self.name(), &inputs[0])?;
        if i32::try_from(m).is_err() {
            return Err(Error::type_error(
                self.name(),
                format!("{m} rows overflow i32 pivots"),
            ));
        }
        Ok(vec![
            inputs[0].clone(),
            batched_vec(&batch, m.min(n), DType::I32),
            batched_vec(&batch, m, DType::I32),
        ])
    }

    fn eval(&self, _: &dyn EvalCx, inputs: &[HostArray], _: &Params) -> Result<Vec<HostArray>> {
        let x = &inputs[0];
        let (batch, m, n) = matrices(self.name(), &x.aval())?;
        let count = batch.iter().product();
        let (lu, pivots, perm) = with_float!(self.name(), x, |v: T| {
            let (lu, pivots, perm) = k::lu::<T>(v, count, m, n);
            (Buffer::from_vec(lu), pivots, perm)
        });
        Ok(vec![
            HostArray::from_buffer(lu, x.shape().clone()),
            HostArray::from_vec(pivots, batched_vec(&batch, m.min(n), DType::I32).shape),
            HostArray::from_vec(perm, batched_vec(&batch, m, DType::I32).shape),
        ])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batch_leading(cx, LU, inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let x = &inputs[0];
        let (batch, _, _) = matrices(self.name(), &x.aval)?;
        let target = match abi(cx) {
            // cuSOLVER on the device, called by ruxla's handler.
            Abi::Ruxla if xla_gpu(cx) => String::from("ruxla_cusolver_getrf"),
            Abi::Ruxla => return Ok(ruxla_call(cx, "ruxla_lu", inputs, outputs, "")),
            Abi::Lapack => lapack_target("getrf", x.aval.dtype),
            Abi::Cusolver => String::from("cusolver_getrf_ffi"),
        };
        let results = [x.aval.clone(), outputs[1].clone(), info_aval(&batch)];
        let mut outs = jax_call(cx, &target, inputs, &results, "", &[(0, 0)]);
        let info = outs.pop().expect("info");
        let pivots = outs.pop().expect("pivots");
        // 1-based pivots to 0-based.
        let one = cx.splat(Value::Int(1), &pivots.aval);
        let pivots = cx.op1("stablehlo.subtract", &[pivots, one], "", &outputs[1]);
        let ok = info_ok(cx, &info, true);
        let lu = replace_not_ok_with_nan(cx, &ok, outs.remove(0));
        let perm = lower_pivots_to_permutation(cx, &pivots, &outputs[2])?;
        Ok(vec![lu, pivots, perm])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        _: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        lad::lu_jvp(cx, &primals[0], &tangents[0])
    }
}

// --- lu_pivots_to_permutation -------------------------------------------

/// `lu_pivots_to_permutation`.
#[derive(Debug)]
pub(crate) struct LuPivotsToPermutation;
/// Converts the pivots of `lu` (`i32[..., k]`) to permutations
/// (`i32[..., permutation_size]`): starting from the identity, swaps
/// element `i` with element `pivots[i]` for each `i` in order
/// ([`Params::LuPivotsToPermutation`]).
pub static LU_PIVOTS_TO_PERMUTATION: Prim = Prim::new(&LuPivotsToPermutation);

fn permutation_size(prim: &'static str, params: &Params) -> Result<usize> {
    match *params {
        Params::LuPivotsToPermutation { permutation_size } => Ok(permutation_size),
        _ => Err(wrong_params(prim)),
    }
}

impl Primitive for LuPivotsToPermutation {
    fn name(&self) -> &'static str {
        "lu_pivots_to_permutation"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let size = permutation_size(self.name(), params)?;
        let p = &inputs[0];
        if p.dtype != DType::I32 || p.shape.rank() == 0 {
            return Err(Error::type_error(
                self.name(),
                format!("expected i32 pivots of rank at least 1, got {p}"),
            ));
        }
        let rank = p.shape.rank();
        let k = p.shape[rank - 1];
        if size < k {
            return Err(Error::type_error(
                self.name(),
                format!("the permutation size {size} must be at least the number of pivots {k}"),
            ));
        }
        if i32::try_from(size).is_err() {
            return Err(Error::type_error(
                self.name(),
                format!("the permutation size {size} overflows i32"),
            ));
        }
        Ok(vec![batched_vec(
            &p.shape.dims()[..rank - 1],
            size,
            DType::I32,
        )])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let size = permutation_size(self.name(), params)?;
        let p = &inputs[0];
        let dims = p.shape().dims();
        let k = dims[dims.len() - 1];
        let batch = &dims[..dims.len() - 1];
        let count = batch.iter().product();
        let perm = k::lu_pivots_to_permutation(p.as_slice::<i32>()?, count, k, size);
        Ok(vec![HostArray::from_vec(
            perm,
            batched_vec(batch, size, DType::I32).shape,
        )])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batch_leading(cx, LU_PIVOTS_TO_PERMUTATION, inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        Ok(vec![lower_pivots_to_permutation(
            cx,
            &inputs[0],
            &outputs[0],
        )?])
    }
}

// --- qr -------------------------------------------------------------------

/// `qr`.
#[derive(Debug)]
pub(crate) struct Qr;
/// The QR decomposition of each matrix ([`Params::Qr`]): `q` with
/// orthonormal columns and an upper triangular `r`, with the signs of
/// LAPACK's Householder reflectors (as JAX's `qr_p`, which it computes with
/// `geqrf` and `orgqr`). With `pivoting`, the decomposition of the columns
/// permuted by LAPACK's `geqp3` (`x[..., p] = q r`) and the permutation `p`
/// (`i32[..., n]`) as a third output.
pub static QR: Prim = Prim::new(&Qr);

fn qr_params(prim: &'static str, params: &Params) -> Result<(bool, bool)> {
    match *params {
        Params::Qr {
            full_matrices,
            pivoting,
        } => Ok((full_matrices, pivoting)),
        _ => Err(wrong_params(prim)),
    }
}

impl Primitive for Qr {
    fn name(&self) -> &'static str {
        "qr"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let (full, pivoting) = qr_params(self.name(), params)?;
        let a = &inputs[0];
        let (batch, m, n) = matrices(self.name(), a)?;
        if pivoting && i32::try_from(n).is_err() {
            return Err(Error::type_error(
                self.name(),
                format!("{n} columns overflow i32 pivots"),
            ));
        }
        let kq = if full { m } else { m.min(n) };
        let mut out = vec![
            batched(&batch, m, kq, a.dtype),
            batched(&batch, kq, n, a.dtype),
        ];
        if pivoting {
            out.push(batched_vec(&batch, n, DType::I32));
        }
        Ok(out)
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let (full, pivoting) = qr_params(self.name(), params)?;
        let x = &inputs[0];
        let outs = self.abstract_eval(&[x.aval()], params)?;
        let (batch, m, n) = matrices(self.name(), &x.aval())?;
        let count = batch.iter().product();
        let (q, r, p) = with_float!(self.name(), x, |v: T| {
            let (q, r, p) = if pivoting {
                k::qr_pivoting::<T>(v, count, m, n, full)
            } else {
                let (q, r) = k::qr::<T>(v, count, m, n, full);
                (q, r, Vec::new())
            };
            (Buffer::from_vec(q), Buffer::from_vec(r), p)
        });
        let mut result = vec![
            HostArray::from_buffer(q, outs[0].shape.clone()),
            HostArray::from_buffer(r, outs[1].shape.clone()),
        ];
        if pivoting {
            result.push(HostArray::from_vec(p, outs[2].shape.clone()));
        }
        Ok(result)
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batch_leading(cx, QR, inputs, params)
    }

    /// JAX's `_qr_lowering`: `geqrf`, then `orgqr` (`householder_product`)
    /// on the reflectors, padded or sliced to the shape of `q`.
    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let (full, pivoting) = qr_params(self.name(), params)?;
        let a = &inputs[0];
        let (batch, m, n) = matrices(self.name(), &a.aval)?;
        let abi = abi(cx);
        // XLA's `Qr` and Householder product on the device (without
        // pivoting, which ruxla's handler computes on the host).
        let xla = xla_gpu(cx) && !pivoting;
        if abi == Abi::Ruxla && !xla {
            let config = format!("full_matrices = {full}, pivoting = {pivoting}");
            return Ok(ruxla_call(cx, "ruxla_qr", inputs, outputs, &config));
        }
        if m == 0 || n == 0 {
            let q = eye(cx, &outputs[0]);
            let r = cx.splat(Value::Int(0), &outputs[1]);
            let mut out = vec![q, r];
            if pivoting {
                out.push(cx.splat(Value::Int(0), &outputs[2]));
            }
            return Ok(out);
        }
        let dtype = a.aval.dtype;
        let (geqrf, orgqr) = match abi {
            Abi::Lapack => {
                // `ungqr` for complex numbers.
                let orgqr = if dtype.is_complex() { "ungqr" } else { "orgqr" };
                (lapack_target("geqrf", dtype), lapack_target(orgqr, dtype))
            }
            _ => (
                String::from("cusolver_geqrf_ffi"),
                String::from("cusolver_orgqr_ffi"),
            ),
        };
        let k = m.min(n);
        let (taus, mut r, p) = if pivoting {
            // `geqp3` with all columns free (`jpvt = 0`); it returns 1-based
            // pivots.
            let (geqp3, config) = match abi {
                Abi::Lapack => (lapack_target("geqp3", dtype), String::new()),
                _ => (
                    String::from("cuhybrid_geqp3"),
                    String::from("magma = \"auto\""),
                ),
            };
            let jpvt = cx.splat(Value::Int(0), &outputs[2]);
            let results = [
                a.aval.clone(),
                outputs[2].clone(),
                batched_vec(&batch, k, dtype),
            ];
            let mut outs = jax_call(
                cx,
                &geqp3,
                &[a.clone(), jpvt],
                &results,
                &config,
                &[(0, 0), (1, 1)],
            );
            let taus = outs.pop().expect("taus");
            let jpvt = outs.pop().expect("jpvt");
            let one = cx.splat(Value::Int(1), &jpvt.aval);
            let p = cx.op1("stablehlo.subtract", &[jpvt, one], "", &outputs[2]);
            (taus, outs.pop().expect("r"), Some(p))
        } else {
            let results = [a.aval.clone(), batched_vec(&batch, k, dtype)];
            let mut outs = if xla {
                xla_call(cx, "Qr", inputs, &results)
            } else {
                jax_call(cx, &geqrf, inputs, &results, "", &[(0, 0)])
            };
            let taus = outs.pop().expect("taus");
            (taus, outs.pop().expect("r"), None)
        };
        let householder = |cx: &mut dyn LowerCx, a: HloValue| {
            let aval = a.aval.clone();
            if xla {
                return xla_call(
                    cx,
                    "ProductOfElementaryHouseholderReflectors",
                    &[a, taus.clone()],
                    &[aval],
                )
                .remove(0);
            }
            jax_call(cx, &orgqr, &[a, taus.clone()], &[aval], "", &[(0, 0)]).remove(0)
        };
        let nb = batch.len();
        let limits = |rows: usize, cols: usize| {
            let mut d = batch.clone();
            d.push(rows);
            d.push(cols);
            d
        };
        let q = if m < n {
            let square = slice_to(cx, r.clone(), &limits(m, m));
            householder(cx, square)
        } else if full {
            let zero = cx.splat(Value::Int(0), &AVal::scalar(dtype));
            let mut high = vec![0; nb + 2];
            high[nb + 1] = m - n;
            let attrs = format!(
                "edge_padding_low = {}, edge_padding_high = {}, interior_padding = {}",
                i64_array(&vec![0; nb + 2]),
                i64_array(&high),
                i64_array(&vec![0; nb + 2])
            );
            let padded = cx.op1(
                "stablehlo.pad",
                &[r.clone(), zero],
                &attrs,
                &batched(&batch, m, m, dtype),
            );
            householder(cx, padded)
        } else {
            let q = householder(cx, r.clone());
            r = slice_to(cx, r, &limits(n, n));
            q
        };
        let mut out = vec![q, triu(cx, r)];
        out.extend(p);
        Ok(out)
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let (full, pivoting) = qr_params(self.name(), params)?;
        lad::qr_jvp(cx, &primals[0], &tangents[0], full, pivoting)
    }
}

// --- eigh -----------------------------------------------------------------

/// The range of `subset_by_index` out of `full` entries, or `None` for all
/// of them (`None` or `(0, full)`).
fn subset_range(
    prim: &'static str,
    subset: Option<(usize, usize)>,
    full: usize,
) -> Result<Option<(usize, usize)>> {
    match subset {
        None => Ok(None),
        Some((0, end)) if end == full => Ok(None),
        Some((start, end)) if start <= end && end <= full => Ok(Some((start, end))),
        Some((start, end)) => Err(Error::type_error(
            prim,
            format!("subset_by_index ({start}, {end}) out of {full}"),
        )),
    }
}

/// `x[..., start..end]` along `axis` (an evaluated result).
fn slice_host(
    cx: &dyn EvalCx,
    x: &HostArray,
    axis: usize,
    (start, end): (usize, usize),
) -> Result<HostArray> {
    let dims = x.shape().dims().to_vec();
    let mut start_indices = vec![0; dims.len()];
    let mut limit_indices = dims.clone();
    start_indices[axis] = start;
    limit_indices[axis] = end;
    let params = Params::Slice {
        start_indices,
        limit_indices,
        strides: vec![1; dims.len()],
    };
    Ok(crate::structural::SLICE
        .eval(cx, std::slice::from_ref(x), &params)?
        .remove(0))
}

/// `x[..., start..end]` along `axis` (a lowered result).
fn slice_hlo(
    cx: &mut dyn LowerCx,
    x: HloValue,
    axis: usize,
    (start, end): (usize, usize),
) -> HloValue {
    let dims = x.aval.shape.dims().to_vec();
    let mut start_indices = vec![0; dims.len()];
    let mut limit_indices = dims.clone();
    start_indices[axis] = start;
    limit_indices[axis] = end;
    let mut shape = dims;
    shape[axis] = end - start;
    let attrs = format!(
        "start_indices = {}, limit_indices = {}, strides = {}",
        i64_array(&start_indices),
        i64_array(&limit_indices),
        i64_array(&vec![1; shape.len()])
    );
    let aval = AVal::new(shape, x.aval.dtype);
    cx.op1("stablehlo.slice", &[x], &attrs, &aval)
}

/// `eigh`.
#[derive(Debug)]
pub(crate) struct Eigh;
/// The eigendecomposition of each symmetric matrix, read from the triangle
/// given by `lower` ([`Params::Eigh`]): the eigenvectors `v` (columns) and
/// the eigenvalues `w` in ascending order, as JAX's `eigh_p` (which returns
/// `v` first). With `subset_by_index`, the eigenvalues of that range of
/// indices and their eigenvectors (computed from the whole decomposition;
/// JAX supports it on TPU only).
pub static EIGH: Prim = Prim::new(&Eigh);

fn eigh_lower(prim: &'static str, params: &Params) -> Result<bool> {
    match *params {
        Params::Eigh { lower, .. } => Ok(lower),
        _ => Err(wrong_params(prim)),
    }
}

/// Whether `eigh` or `svd` uses Jacobi rotations (`algorithm = JACOBI`).
fn uses_jacobi(params: &Params) -> bool {
    matches!(
        params,
        Params::Eigh {
            algorithm: Some(EighImplementation::Jacobi),
            ..
        } | Params::Svd {
            algorithm: Some(SvdAlgorithm::Jacobi),
            ..
        }
    )
}

/// The range of `subset_by_index` of `eigh` or `svd` out of `full`
/// entries (`None` for all of them), and the parameters without it.
fn split_subset(
    prim: &'static str,
    params: &Params,
    full: usize,
) -> Result<(Option<(usize, usize)>, Params)> {
    let mut whole = params.clone();
    let subset = match &mut whole {
        Params::Eigh {
            subset_by_index, ..
        }
        | Params::Svd {
            subset_by_index, ..
        } => subset_by_index.take(),
        _ => return Err(wrong_params(prim)),
    };
    Ok((subset_range(prim, subset, full)?, whole))
}

impl Primitive for Eigh {
    fn name(&self) -> &'static str {
        "eigh"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        eigh_lower(self.name(), params)?;
        let a = &inputs[0];
        let (batch, m, n) = matrices(self.name(), a)?;
        if m != n {
            return Err(Error::type_error(
                self.name(),
                format!("the input must be square, got {a}"),
            ));
        }
        let (range, _) = split_subset(self.name(), params, n)?;
        let d = range.map_or(n, |(start, end)| end - start);
        Ok(vec![
            batched(&batch, n, d, a.dtype),
            batched_vec(&batch, d, a.dtype.real_dtype()),
        ])
    }

    fn eval(
        &self,
        cx: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let lower = eigh_lower(self.name(), params)?;
        let x = &inputs[0];
        let (batch, n, _) = matrices(self.name(), &x.aval())?;
        if let (Some(range), whole) = split_subset(self.name(), params, n)? {
            let outs = self.eval(cx, inputs, &whole)?;
            let rank = outs[0].shape().rank();
            return Ok(vec![
                slice_host(cx, &outs[0], rank - 1, range)?,
                slice_host(cx, &outs[1], rank - 2, range)?,
            ]);
        }
        let count = batch.iter().product();
        let (v, w) = with_float!(self.name(), x, |a: T| {
            let (v, w) = k::eigh::<T>(a, count, n, lower, uses_jacobi(params));
            (Buffer::from_vec(v), Buffer::from_vec(w))
        });
        Ok(vec![
            HostArray::from_buffer(v, x.shape().clone()),
            HostArray::from_buffer(w, batched_vec(&batch, n, x.dtype().real_dtype()).shape),
        ])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batch_leading(cx, EIGH, inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let lower = eigh_lower(self.name(), params)?;
        let x = &inputs[0];
        let (batch, n, _) = matrices(self.name(), &x.aval)?;
        if let (Some(range), whole) = split_subset(self.name(), params, n)? {
            let avals = self.abstract_eval(std::slice::from_ref(&x.aval), &whole)?;
            let mut outs = self.lower(cx, inputs, &whole, &avals)?;
            let rank = x.aval.shape.rank();
            let w = slice_hlo(cx, outs.pop().expect("w"), rank - 2, range);
            let v = slice_hlo(cx, outs.pop().expect("v"), rank - 1, range);
            return Ok(vec![v, w]);
        }
        let device = xla_gpu(cx);
        let (target, config) = match abi(cx) {
            // cuSOLVER on the device, called by ruxla's handler (the phases
            // set as natively below).
            Abi::Ruxla if device => (
                String::from("ruxla_cusolver_syevd"),
                format!("algorithm = 0 : ui8, lower = {lower}"),
            ),
            Abi::Ruxla => {
                let config = format!("jacobi = {}, lower = {lower}", uses_jacobi(params));
                return Ok(ruxla_call(cx, "ruxla_eigh", inputs, outputs, &config));
            }
            Abi::Lapack => (
                // `heevd` for complex numbers.
                lapack_target(
                    if x.aval.dtype.is_complex() {
                        "heevd"
                    } else {
                        "syevd"
                    },
                    x.aval.dtype,
                ),
                format!(
                    "{}, {}",
                    char_attr("mode", 'V'),
                    char_attr("uplo", if lower { 'L' } else { 'U' })
                ),
            ),
            Abi::Cusolver => (
                String::from("cusolver_syevd_ffi"),
                // JAX's choice: 0 by default, 2 for Jacobi, 1 otherwise.
                format!(
                    "algorithm = {} : ui8, lower = {lower}",
                    match params {
                        Params::Eigh {
                            algorithm: None, ..
                        } => 0,
                        _ if uses_jacobi(params) => 2,
                        _ => 1,
                    }
                ),
            ),
        };
        let results = [outputs[0].clone(), outputs[1].clone(), info_aval(&batch)];
        let mut outs = jax_call(cx, &target, inputs, &results, &config, &[(0, 0)]);
        let info = outs.pop().expect("info");
        let ok = info_ok(cx, &info, false);
        let w = outs.pop().expect("w");
        let mut v = replace_not_ok_with_nan(cx, &ok, outs.pop().expect("v"));
        let w = replace_not_ok_with_nan(cx, &ok, w);
        if device {
            v = eigh_phases(cx, v)?;
        }
        Ok(vec![v, w])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let n = primals[0].aval().shape.dims().last().copied().unwrap_or(0);
        if split_subset(self.name(), params, n)?.0.is_some() {
            return Err(Error::unsupported(
                self.name(),
                "derivatives are not defined for partial eigendecompositions (as in JAX)",
            ));
        }
        lad::eigh_jvp(cx, &primals[0], &tangents[0], params)
    }
}

// --- eig ------------------------------------------------------------------

/// `eig`.
#[derive(Debug)]
pub(crate) struct Eig;
/// The eigendecomposition of each general matrix ([`Params::Eig`]): the
/// complex eigenvalues (`[..., n]`), and the left and right eigenvectors
/// (`[..., n, n]`, one per column) that are requested, of the complex type
/// of the input, as JAX's `eig_p`, which it computes with LAPACK's `geev`
/// (see `ruxla_kernels::linalg::eig` for the conventions).
pub static EIG: Prim = Prim::new(&Eig);

fn eig_params(prim: &'static str, params: &Params) -> Result<(bool, bool, bool)> {
    match *params {
        Params::Eig {
            compute_left_eigenvectors,
            compute_right_eigenvectors,
            enable_eigvec_derivs,
        } => Ok((
            compute_left_eigenvectors,
            compute_right_eigenvectors,
            enable_eigvec_derivs,
        )),
        _ => Err(wrong_params(prim)),
    }
}

/// The complex type of a real or complex type.
fn complex_dtype(d: DType) -> DType {
    match d {
        DType::F32 | DType::C64 => DType::C64,
        _ => DType::C128,
    }
}

impl Primitive for Eig {
    fn name(&self) -> &'static str {
        "eig"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let (left, right, _) = eig_params(self.name(), params)?;
        let a = &inputs[0];
        let (batch, m, n) = matrices(self.name(), a)?;
        if m != n {
            return Err(Error::type_error(
                self.name(),
                format!("the input must be square, got {a}"),
            ));
        }
        let c = complex_dtype(a.dtype);
        let mut out = vec![batched_vec(&batch, n, c)];
        for _ in 0..usize::from(left) + usize::from(right) {
            out.push(batched(&batch, n, n, c));
        }
        Ok(out)
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let (left, right, _) = eig_params(self.name(), params)?;
        let x = &inputs[0];
        let outs = self.abstract_eval(&[x.aval()], params)?;
        let (batch, n, _) = matrices(self.name(), &x.aval())?;
        let count = batch.iter().product();
        let (w, vl, vr) = with_float!(self.name(), x, |a: T| {
            let (w, vl, vr) = k::eig::<T>(a, count, n, left, right);
            (
                Buffer::from_vec(w),
                Buffer::from_vec(vl),
                Buffer::from_vec(vr),
            )
        });
        let mut result = vec![HostArray::from_buffer(w, outs[0].shape.clone())];
        if left {
            result.push(HostArray::from_buffer(vl, outs[1].shape.clone()));
        }
        if right {
            result.push(HostArray::from_buffer(vr, outs[result.len()].shape.clone()));
        }
        Ok(result)
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batch_leading(cx, EIG, inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let (left, right, _) = eig_params(self.name(), params)?;
        let a = &inputs[0];
        let (batch, n, _) = matrices(self.name(), &a.aval)?;
        let abi = abi(cx);
        if abi == Abi::Ruxla {
            let config = format!("compute_left = {left}, compute_right = {right}");
            return Ok(ruxla_call(cx, "ruxla_eig", inputs, outputs, &config));
        }
        let dtype = a.aval.dtype;
        let real = !dtype.is_complex();
        let c = complex_dtype(dtype);
        let w_part = batched_vec(&batch, n, dtype);
        let vecs = batched(&batch, n, n, c);
        let mut results = vec![w_part.clone()];
        if real {
            results.push(w_part);
        }
        results.extend([vecs.clone(), vecs, info_aval(&batch)]);
        let (target, config) = match abi {
            Abi::Lapack => {
                let mode = |b: bool| if b { 'V' } else { 'N' };
                (
                    lapack_target("geev", dtype),
                    format!(
                        "{}, {}",
                        char_attr("compute_left", mode(left)),
                        char_attr("compute_right", mode(right))
                    ),
                )
            }
            _ => (
                String::from(if real {
                    "cuhybrid_eig_real"
                } else {
                    "cuhybrid_eig_comp"
                }),
                format!("left = {left}, magma = \"auto\", right = {right}"),
            ),
        };
        let mut outs = jax_call(cx, &target, inputs, &results, &config, &[]);
        let info = outs.pop().expect("info");
        let vr = outs.pop().expect("vr");
        let vl = outs.pop().expect("vl");
        let w = if real {
            let wi = outs.pop().expect("wi");
            let wr = outs.pop().expect("wr");
            crate::elementwise::make_complex(cx, &wr, &wi)
        } else {
            outs.pop().expect("w")
        };
        let ok = info_ok(cx, &info, false);
        let mut out = vec![replace_not_ok_with_nan(cx, &ok, w)];
        if left {
            out.push(replace_not_ok_with_nan(cx, &ok, vl));
        }
        if right {
            out.push(replace_not_ok_with_nan(cx, &ok, vr));
        }
        Ok(out)
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let (left, right, derivs) = eig_params(self.name(), params)?;
        lad::eig_jvp(cx, &primals[0], &tangents[0], left, right, derivs)
    }
}

// --- schur, hessenberg, householder_product, ormqr ------------------------

/// `schur`.
#[derive(Debug)]
pub(crate) struct Schur;
/// The Schur decomposition `x = z t z^H` of each square matrix
/// ([`Params::Schur`]): `t` (quasi-triangular with standardized 2 x 2 blocks
/// for real matrices, triangular for complex ones) and, if requested, the
/// Schur vectors `z`, as JAX's `schur_p` (LAPACK's `gees`, without sorting).
/// Not differentiable, as in JAX.
pub static SCHUR: Prim = Prim::new(&Schur);

fn schur_vectors(prim: &'static str, params: &Params) -> Result<bool> {
    match *params {
        Params::Schur {
            compute_schur_vectors,
        } => Ok(compute_schur_vectors),
        _ => Err(wrong_params(prim)),
    }
}

/// Checks a batch of square matrices and returns the batch dimensions and
/// the size.
fn square_matrices(prim: &'static str, a: &AVal) -> Result<(Vec<usize>, usize)> {
    let (batch, m, n) = matrices(prim, a)?;
    if m != n {
        return Err(Error::type_error(
            prim,
            format!("the input must be square, got {a}"),
        ));
    }
    Ok((batch, n))
}

/// `jax_call` for the primitives that JAX lowers on CPU only.
fn cpu_only(prim: &'static str, abi: Abi) -> Result<()> {
    if abi == Abi::Cusolver {
        return Err(Error::unsupported(
            prim,
            "JAX implements it on CPU only (there is no GPU lowering)",
        ));
    }
    Ok(())
}

impl Primitive for Schur {
    fn name(&self) -> &'static str {
        "schur"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let vectors = schur_vectors(self.name(), params)?;
        square_matrices(self.name(), &inputs[0])?;
        let mut out = vec![inputs[0].clone()];
        if vectors {
            out.push(inputs[0].clone());
        }
        Ok(out)
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let vectors = schur_vectors(self.name(), params)?;
        let x = &inputs[0];
        let (batch, n) = square_matrices(self.name(), &x.aval())?;
        let count = batch.iter().product();
        let (t, z) = with_float!(self.name(), x, |a: T| {
            let (t, z) = k::schur::<T>(a, count, n, vectors);
            (Buffer::from_vec(t), Buffer::from_vec(z))
        });
        let mut out = vec![HostArray::from_buffer(t, x.shape().clone())];
        if vectors {
            out.push(HostArray::from_buffer(z, x.shape().clone()));
        }
        Ok(out)
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batch_leading(cx, SCHUR, inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let vectors = schur_vectors(self.name(), params)?;
        let a = &inputs[0];
        let (batch, n) = square_matrices(self.name(), &a.aval)?;
        let abi = abi(cx);
        if abi == Abi::Ruxla {
            let config = format!("compute_schur_vectors = {vectors}");
            return Ok(ruxla_call(cx, "ruxla_schur", inputs, outputs, &config));
        }
        cpu_only(self.name(), abi)?;
        let dtype = a.aval.dtype;
        let w = batched_vec(&batch, n, dtype);
        let mut results = vec![a.aval.clone(), a.aval.clone(), w.clone()];
        if !dtype.is_complex() {
            results.push(w);
        }
        results.extend([info_aval(&batch), info_aval(&batch)]);
        let config = format!(
            "{}, {}",
            char_attr("mode", if vectors { 'V' } else { 'N' }),
            char_attr("sort", 'N')
        );
        let mut outs = jax_call(
            cx,
            &lapack_target("gees", dtype),
            inputs,
            &results,
            &config,
            &[(0, 0)],
        );
        let info = outs.pop().expect("info");
        let ok = info_ok(cx, &info, false);
        let t = outs.remove(0);
        let z = outs.remove(0);
        let mut out = vec![replace_not_ok_with_nan(cx, &ok, t)];
        if vectors {
            out.push(replace_not_ok_with_nan(cx, &ok, z));
        }
        Ok(out)
    }
}

/// `hessenberg`.
#[derive(Debug)]
pub(crate) struct Hessenberg;
/// The reduction of each square matrix to upper Hessenberg form, as JAX's
/// `hessenberg_p` (LAPACK's `gehrd`): the matrix with `h` on and above the
/// subdiagonal and the Householder reflectors below it, and the `n - 1`
/// factors `tau`. Not differentiable, as in JAX.
pub static HESSENBERG: Prim = Prim::new(&Hessenberg);

impl Primitive for Hessenberg {
    fn name(&self) -> &'static str {
        "hessenberg"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        no_params(self.name(), params)?;
        let (batch, n) = square_matrices(self.name(), &inputs[0])?;
        Ok(vec![
            inputs[0].clone(),
            batched_vec(&batch, n.saturating_sub(1), inputs[0].dtype),
        ])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let x = &inputs[0];
        let outs = self.abstract_eval(&[x.aval()], params)?;
        let (batch, n) = square_matrices(self.name(), &x.aval())?;
        let count = batch.iter().product();
        let (h, taus) = with_float!(self.name(), x, |a: T| {
            let (h, taus) = k::hessenberg::<T>(a, count, n);
            (Buffer::from_vec(h), Buffer::from_vec(taus))
        });
        Ok(vec![
            HostArray::from_buffer(h, outs[0].shape.clone()),
            HostArray::from_buffer(taus, outs[1].shape.clone()),
        ])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batch_leading(cx, HESSENBERG, inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let a = &inputs[0];
        let (batch, n) = square_matrices(self.name(), &a.aval)?;
        let abi = abi(cx);
        if abi == Abi::Ruxla {
            return Ok(ruxla_call(cx, "ruxla_hessenberg", inputs, outputs, ""));
        }
        cpu_only(self.name(), abi)?;
        let results = [outputs[0].clone(), outputs[1].clone(), info_aval(&batch)];
        let config = format!("high = {n} : i32, low = 1 : i32");
        let mut outs = jax_call(
            cx,
            &lapack_target("gehrd", a.aval.dtype),
            inputs,
            &results,
            &config,
            &[(0, 0)],
        );
        let info = outs.pop().expect("info");
        let ok = info_ok(cx, &info, false);
        let taus = outs.pop().expect("taus");
        let h = outs.pop().expect("h");
        Ok(vec![
            replace_not_ok_with_nan(cx, &ok, h),
            replace_not_ok_with_nan(cx, &ok, taus),
        ])
    }
}

/// `householder_product`.
#[derive(Debug)]
pub(crate) struct HouseholderProduct;
/// The first `n` columns of the product of the Householder reflectors below
/// the diagonal of `a` (`[..., m, n]`, `m >= n`) with the factors `taus`
/// (`[..., k]`, `k <= n`), as JAX's `householder_product_p` (LAPACK's
/// `orgqr`). Not differentiable, as in JAX.
pub static HOUSEHOLDER_PRODUCT: Prim = Prim::new(&HouseholderProduct);

/// Checks the reflectors `a` and the factors `taus` and returns the batch
/// dimensions, the shape of `a`, and the number of reflectors.
fn reflectors(
    prim: &'static str,
    a: &AVal,
    taus: &AVal,
) -> Result<(Vec<usize>, usize, usize, usize)> {
    let (batch, m, n) = matrices(prim, a)?;
    let r = taus.shape.rank();
    if taus.dtype != a.dtype || r == 0 || taus.shape.dims()[..r - 1] != batch[..] {
        return Err(Error::type_error(
            prim,
            format!("the factors {taus} do not match the reflectors {a}"),
        ));
    }
    let k = taus.shape[r - 1];
    if k > m.min(n) {
        return Err(Error::type_error(
            prim,
            format!("{k} factors for reflectors {a}"),
        ));
    }
    Ok((batch, m, n, k))
}

impl Primitive for HouseholderProduct {
    fn name(&self) -> &'static str {
        "householder_product"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 2)?;
        no_params(self.name(), params)?;
        let (_, m, n, _) = reflectors(self.name(), &inputs[0], &inputs[1])?;
        if m < n {
            return Err(Error::type_error(
                self.name(),
                format!(
                    "the reflectors need at least as many rows as columns, got {}",
                    inputs[0]
                ),
            ));
        }
        Ok(vec![inputs[0].clone()])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        self.abstract_eval(&[inputs[0].aval(), inputs[1].aval()], params)?;
        let (a, taus) = (&inputs[0], &inputs[1]);
        let (batch, m, n, k) = reflectors(self.name(), &a.aval(), &taus.aval())?;
        let count = batch.iter().product();
        let q = with_float!(self.name(), a, |av: T| {
            Buffer::from_vec(k::householder_product::<T>(
                av,
                taus.as_slice::<T>()?,
                count,
                m,
                n,
                k,
            ))
        });
        Ok(vec![HostArray::from_buffer(q, a.shape().clone())])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batch_leading(cx, HOUSEHOLDER_PRODUCT, inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        if xla_gpu(cx) {
            return Ok(xla_call(
                cx,
                "ProductOfElementaryHouseholderReflectors",
                inputs,
                outputs,
            ));
        }
        let target = match abi(cx) {
            Abi::Ruxla => {
                return Ok(ruxla_call(
                    cx,
                    "ruxla_householder_product",
                    inputs,
                    outputs,
                    "",
                ));
            }
            Abi::Lapack => {
                let dtype = inputs[0].aval.dtype;
                lapack_target(if dtype.is_complex() { "ungqr" } else { "orgqr" }, dtype)
            }
            Abi::Cusolver => String::from("cusolver_orgqr_ffi"),
        };
        Ok(jax_call(cx, &target, inputs, outputs, "", &[(0, 0)]))
    }
}

/// `ormqr`.
#[derive(Debug)]
pub(crate) struct Ormqr;
/// The product of `c` with `Q` (or `Q^H`) of the Householder reflectors of
/// `a` and the factors `taus`, from the left or the right
/// ([`Params::Ormqr`]), without forming `Q`, as JAX's `ormqr_p` (LAPACK's
/// `ormqr`). Not differentiable, as in JAX.
pub static ORMQR: Prim = Prim::new(&Ormqr);

fn ormqr_params(prim: &'static str, params: &Params) -> Result<(bool, bool)> {
    match *params {
        Params::Ormqr { left, transpose } => Ok((left, transpose)),
        _ => Err(wrong_params(prim)),
    }
}

impl Primitive for Ormqr {
    fn name(&self) -> &'static str {
        "ormqr"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 3)?;
        let (left, _) = ormqr_params(self.name(), params)?;
        let (batch, m, _, _) = reflectors(self.name(), &inputs[0], &inputs[1])?;
        let (cbatch, rows, cols) = matrices(self.name(), &inputs[2])?;
        let matching = if left { rows } else { cols };
        if cbatch != batch || inputs[2].dtype != inputs[0].dtype || matching != m {
            return Err(Error::type_error(
                self.name(),
                format!(
                    "incompatible reflectors {} and matrices {}",
                    inputs[0], inputs[2]
                ),
            ));
        }
        Ok(vec![inputs[2].clone()])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let (left, transpose) = ormqr_params(self.name(), params)?;
        let avals: Vec<AVal> = inputs.iter().map(HostArray::aval).collect();
        self.abstract_eval(&avals, params)?;
        let (a, taus, c) = (&inputs[0], &inputs[1], &inputs[2]);
        let (batch, m, n, kk) = reflectors(self.name(), &avals[0], &avals[1])?;
        let (_, rows, cols) = matrices(self.name(), &avals[2])?;
        let count = batch.iter().product();
        let out = with_float!(self.name(), a, |av: T| {
            Buffer::from_vec(k::ormqr::<T>(
                av,
                taus.as_slice::<T>()?,
                c.as_slice::<T>()?,
                count,
                (m, n, kk),
                (rows, cols),
                left,
                transpose,
            ))
        });
        Ok(vec![HostArray::from_buffer(out, c.shape().clone())])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batch_leading(cx, ORMQR, inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let (left, transpose) = ormqr_params(self.name(), params)?;
        let config = format!("left = {left}, transpose = {transpose}");
        let target = match abi(cx) {
            Abi::Ruxla => return Ok(ruxla_call(cx, "ruxla_ormqr", inputs, outputs, &config)),
            Abi::Lapack => {
                let dtype = inputs[0].aval.dtype;
                lapack_target(if dtype.is_complex() { "unmqr" } else { "ormqr" }, dtype)
            }
            Abi::Cusolver => String::from("cusolver_ormqr_ffi"),
        };
        Ok(jax_call(cx, &target, inputs, outputs, &config, &[(2, 0)]))
    }
}

// --- tridiagonal -----------------------------------------------------------

/// `tridiagonal`.
#[derive(Debug)]
pub(crate) struct Tridiagonal;
/// The reduction of each Hermitian (symmetric) matrix, read from its lower
/// (or upper) triangle ([`Params::Tridiagonal`]), to real tridiagonal form
/// by a unitary similarity, as JAX's `tridiagonal_p` (LAPACK's `sytrd` and
/// `hetrd`): the matrix with the tridiagonal form and the Householder
/// reflectors in that triangle (the other one untouched), the real
/// diagonal `d`, the real off-diagonal `e`, and the `n - 1` factors `taus`.
/// Not differentiable, as in JAX.
pub static TRIDIAGONAL: Prim = Prim::new(&Tridiagonal);

fn tridiagonal_params(prim: &'static str, params: &Params) -> Result<bool> {
    match *params {
        Params::Tridiagonal { lower } => Ok(lower),
        _ => Err(wrong_params(prim)),
    }
}

impl Primitive for Tridiagonal {
    fn name(&self) -> &'static str {
        "tridiagonal"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        tridiagonal_params(self.name(), params)?;
        let a = &inputs[0];
        let (batch, n) = square_matrices(self.name(), a)?;
        if n == 0 {
            return Err(Error::type_error(
                self.name(),
                format!("expected nonempty square matrices, got {a}"),
            ));
        }
        let real = a.dtype.real_dtype();
        Ok(vec![
            a.clone(),
            batched_vec(&batch, n, real),
            batched_vec(&batch, n - 1, real),
            batched_vec(&batch, n - 1, a.dtype),
        ])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let lower = tridiagonal_params(self.name(), params)?;
        let x = &inputs[0];
        let outs = self.abstract_eval(&[x.aval()], params)?;
        let (batch, n) = square_matrices(self.name(), &x.aval())?;
        let count = batch.iter().product();
        let results = with_float!(self.name(), x, |a: T| {
            let (a, d, e, taus) = k::tridiagonal::<T>(a, count, n, lower);
            [
                Buffer::from_vec(a),
                Buffer::from_vec(d),
                Buffer::from_vec(e),
                Buffer::from_vec(taus),
            ]
        });
        Ok(results
            .into_iter()
            .zip(&outs)
            .map(|(b, o)| HostArray::from_buffer(b, o.shape.clone()))
            .collect())
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batch_leading(cx, TRIDIAGONAL, inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let lower = tridiagonal_params(self.name(), params)?;
        let a = &inputs[0];
        let (batch, _) = square_matrices(self.name(), &a.aval)?;
        let (target, config) = match abi(cx) {
            Abi::Ruxla => {
                let config = format!("lower = {lower}");
                return Ok(ruxla_call(
                    cx,
                    "ruxla_tridiagonal",
                    inputs,
                    outputs,
                    &config,
                ));
            }
            Abi::Lapack => {
                let dtype = a.aval.dtype;
                let name = if dtype.is_complex() { "hetrd" } else { "sytrd" };
                (
                    lapack_target(name, dtype),
                    char_attr("uplo", if lower { 'L' } else { 'U' }),
                )
            }
            Abi::Cusolver => (
                String::from("cusolver_sytrd_ffi"),
                format!("lower = {lower}"),
            ),
        };
        let mut results = outputs.to_vec();
        results.push(info_aval(&batch));
        let mut outs = jax_call(cx, &target, inputs, &results, &config, &[(0, 0)]);
        let info = outs.pop().expect("info");
        let ok = info_ok(cx, &info, false);
        Ok(outs
            .into_iter()
            .map(|x| replace_not_ok_with_nan(cx, &ok, x))
            .collect())
    }
}

// --- tridiagonal_solve -----------------------------------------------------

/// `tridiagonal_solve`.
#[derive(Debug)]
pub(crate) struct TridiagonalSolve;
/// The solution `x` of `A x = b` for each tridiagonal matrix `A`, given by
/// its diagonals `dl` (`dl[..., i] = A[i, i - 1]`, `dl[..., 0]` ignored),
/// `d`, and `du` (`du[..., i] = A[i, i + 1]`, the last one ignored), each
/// `[..., m]`, and `b` (`[..., m, n]`), as JAX's `tridiagonal_solve_p`
/// ([`Params::TridiagonalSolve`]): Gaussian elimination with partial
/// pivoting, where singular systems give NaNs, or with `perturb_singular`,
/// tiny pivots perturbed so that numerically singular systems give finite
/// solutions. Differentiable in all inputs, linear in `b`.
pub static TRIDIAGONAL_SOLVE: Prim = Prim::new(&TridiagonalSolve);

fn tridiagonal_solve_params(prim: &'static str, params: &Params) -> Result<bool> {
    match *params {
        Params::TridiagonalSolve { perturb_singular } => Ok(perturb_singular),
        _ => Err(wrong_params(prim)),
    }
}

impl Primitive for TridiagonalSolve {
    fn name(&self) -> &'static str {
        "tridiagonal_solve"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 4)?;
        tridiagonal_solve_params(self.name(), params)?;
        let b = &inputs[3];
        let (batch, m, _) = matrices(self.name(), b)?;
        let diagonal = batched_vec(&batch, m, b.dtype);
        if inputs[..3].iter().any(|x| *x != diagonal) {
            return Err(Error::type_error(
                self.name(),
                format!(
                    "the diagonals must be {diagonal} for b of {b}, got {}, {}, and {}",
                    inputs[0], inputs[1], inputs[2]
                ),
            ));
        }
        Ok(vec![b.clone()])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let perturb = tridiagonal_solve_params(self.name(), params)?;
        let avals: Vec<AVal> = inputs.iter().map(HostArray::aval).collect();
        self.abstract_eval(&avals, params)?;
        let b = &inputs[3];
        let (batch, m, n) = matrices(self.name(), &avals[3])?;
        let count = batch.iter().product();
        let out = with_float!(self.name(), b, |bv: T| {
            Buffer::from_vec(k::tridiagonal_solve::<T>(
                inputs[0].as_slice::<T>()?,
                inputs[1].as_slice::<T>()?,
                inputs[2].as_slice::<T>()?,
                bv,
                count,
                m,
                n,
                perturb,
            ))
        });
        Ok(vec![HostArray::from_buffer(out, b.shape().clone())])
    }

    /// JAX's `_tridiagonal_solve_batching_rule`: with unbatched diagonals,
    /// the batch of `b` is folded into its columns; otherwise every
    /// operand is batched first.
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let y = &inputs[3];
        if inputs[..3].iter().any(|x| x.bdim.is_some()) || y.bdim.is_none() {
            return batch_leading(cx, TRIDIAGONAL_SOLVE, inputs, params);
        }
        // `[..., m, n]` with the batch dimension moved last, folded into
        // the columns.
        let rank = y.atom.aval().shape.rank();
        let moved = b::move_bdim(cx, y, rank - 1)?;
        let moved_shape = moved.aval().shape;
        let mut flat = moved_shape.dims().to_vec();
        let last = flat.pop().expect("rank") * flat.pop().expect("rank");
        flat.push(last);
        let y_flat = b::bind1(
            cx,
            RESHAPE,
            &[moved],
            Params::Reshape {
                new_sizes: flat.into(),
            },
        )?;
        let mut atoms: Vec<Atom> = inputs[..3].iter().map(|x| x.atom.clone()).collect();
        atoms.push(y_flat);
        let out = b::bind1(cx, TRIDIAGONAL_SOLVE, &atoms, params.clone())?;
        let out = b::bind1(
            cx,
            RESHAPE,
            &[out],
            Params::Reshape {
                new_sizes: moved_shape,
            },
        )?;
        Ok(vec![Batched::mapped(out, rank - 1)])
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let perturb = tridiagonal_solve_params(self.name(), params)?;
        let b_aval = &inputs[3].aval;
        let (batch, m, _) = matrices(self.name(), b_aval)?;
        match abi(cx) {
            Abi::Ruxla => {
                let config = format!("perturb_singular = {perturb}");
                Ok(ruxla_call(
                    cx,
                    "ruxla_tridiagonal_solve",
                    inputs,
                    outputs,
                    &config,
                ))
            }
            Abi::Lapack if perturb => Ok(jax_call(
                cx,
                "tridiagonal_solve_perturbed_ffi",
                inputs,
                outputs,
                "",
                &[],
            )),
            Abi::Lapack => {
                let target = lapack_target("gtsv", b_aval.dtype);
                let mut results: Vec<AVal> = inputs.iter().map(|x| x.aval.clone()).collect();
                results.push(info_aval(&batch));
                let aliases = [(0, 0), (1, 1), (2, 2), (3, 3)];
                let mut outs = jax_call(cx, &target, inputs, &results, "", &aliases);
                let info = outs.pop().expect("info");
                let ok = info_ok(cx, &info, false);
                let x = outs.pop().expect("b");
                Ok(vec![replace_not_ok_with_nan(cx, &ok, x)])
            }
            Abi::Cusolver if perturb => Ok(jax_call(
                cx,
                "cu_tridiagonal_solve_perturbed",
                inputs,
                outputs,
                "",
                &[],
            )),
            // cuSPARSE's `gtsv2` needs `m >= 3`; JAX solves smaller
            // systems with its own elimination without pivoting.
            Abi::Cusolver if m <= 2 => Ok(vec![thomas_small(cx, inputs, m)]),
            Abi::Cusolver => Ok(jax_call(
                cx,
                "cusparse_gtsv2_ffi",
                inputs,
                outputs,
                "",
                &[(3, 0)],
            )),
        }
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        lad::tridiagonal_solve_jvp(cx, primals, tangents, params)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        lad::tridiagonal_solve_transpose(cx, &cotangents[0], inputs, params)
    }
}

/// JAX's `_tridiagonal_solve_jax_impl` (the Thomas algorithm, without
/// pivoting) for `m <= 2`, which JAX lowers on GPU in place of cuSPARSE:
/// `x[0] = b[0] / d[0]` for `m = 1`; for `m = 2`, with `c = du[0] / d[0]`
/// and `p = b[0] / d[0]`, `x[1] = (b[1] - dl[1] p) / (d[1] - dl[1] c)` and
/// `x[0] = p - c x[1]`.
fn thomas_small(cx: &mut dyn LowerCx, inputs: &[HloValue], m: usize) -> HloValue {
    let b = &inputs[3];
    if m == 0 {
        return b.clone();
    }
    let dims = b.aval.shape.dims().to_vec();
    let rank = dims.len();
    let dtype = b.aval.dtype;
    let mut row_dims = dims.clone();
    row_dims[rank - 2] = 1;
    let row_aval = AVal::new(row_dims.clone(), dtype);
    // `x[..., i]` of a diagonal, broadcast to a row of `b` (`[..., 1, n]`).
    let entry = |cx: &mut dyn LowerCx, x: &HloValue, i: usize| {
        let mut start = vec![0; rank - 1];
        let mut limit = dims[..rank - 1].to_vec();
        start[rank - 2] = i;
        limit[rank - 2] = i + 1;
        let attrs = format!(
            "start_indices = {}, limit_indices = {}, strides = {}",
            i64_array(&start),
            i64_array(&limit),
            i64_array(&vec![1; rank - 1])
        );
        let sliced = cx.op1(
            "stablehlo.slice",
            std::slice::from_ref(x),
            &attrs,
            &AVal::new(
                limit
                    .iter()
                    .zip(&start)
                    .map(|(l, s)| l - s)
                    .collect::<Vec<_>>(),
                dtype,
            ),
        );
        let broadcast_dims: Vec<usize> = (0..rank - 1).collect();
        cx.op1(
            "stablehlo.broadcast_in_dim",
            &[sliced],
            &format!("broadcast_dimensions = {}", i64_array(&broadcast_dims)),
            &row_aval,
        )
    };
    // Row `i` of `b`.
    let row = |cx: &mut dyn LowerCx, i: usize| {
        let mut start = vec![0; rank];
        let mut limit = dims.clone();
        start[rank - 2] = i;
        limit[rank - 2] = i + 1;
        let attrs = format!(
            "start_indices = {}, limit_indices = {}, strides = {}",
            i64_array(&start),
            i64_array(&limit),
            i64_array(&vec![1; rank])
        );
        cx.op1(
            "stablehlo.slice",
            std::slice::from_ref(b),
            &attrs,
            &row_aval,
        )
    };
    let bin = |cx: &mut dyn LowerCx, op: &str, a: &HloValue, c: &HloValue| {
        cx.op1(op, &[a.clone(), c.clone()], "", &row_aval)
    };
    let d0 = entry(cx, &inputs[1], 0);
    let b0 = row(cx, 0);
    let p = bin(cx, "stablehlo.divide", &b0, &d0);
    if m == 1 {
        return p;
    }
    let du0 = entry(cx, &inputs[2], 0);
    let c = bin(cx, "stablehlo.divide", &du0, &d0);
    let dl1 = entry(cx, &inputs[0], 1);
    let d1 = entry(cx, &inputs[1], 1);
    let b1 = row(cx, 1);
    let t = bin(cx, "stablehlo.multiply", &dl1, &c);
    let denominator = bin(cx, "stablehlo.subtract", &d1, &t);
    let t = bin(cx, "stablehlo.multiply", &dl1, &p);
    let numerator = bin(cx, "stablehlo.subtract", &b1, &t);
    let x1 = bin(cx, "stablehlo.divide", &numerator, &denominator);
    let t = bin(cx, "stablehlo.multiply", &c, &x1);
    let x0 = bin(cx, "stablehlo.subtract", &p, &t);
    cx.op1(
        "stablehlo.concatenate",
        &[x0, x1],
        &format!("dimension = {} : i64", rank - 2),
        &b.aval,
    )
}

// --- cholesky_update and symmetric_product --------------------------------

/// Checks real (`f32` or `f64`) matrices.
fn real_matrices(prim: &'static str, a: &AVal) -> Result<(Vec<usize>, usize, usize)> {
    if !matches!(a.dtype, DType::F32 | DType::F64) {
        return Err(Error::type_error(
            prim,
            format!("expected f32 or f64 matrices, got {a}"),
        ));
    }
    matrices(prim, a)
}

/// `cholesky_update`.
#[derive(Debug)]
pub(crate) struct CholeskyUpdate;
/// The rank-1 update of each upper triangular Cholesky factor `r`
/// (`a = r^T r`) by the vector `w`: the factor of `a + w w^T`, as JAX's
/// `cholesky_update_p` (real matrices; Givens rotations, as JAX computes
/// it on CPU). Not differentiable, as in JAX.
pub static CHOLESKY_UPDATE: Prim = Prim::new(&CholeskyUpdate);

impl Primitive for CholeskyUpdate {
    fn name(&self) -> &'static str {
        "cholesky_update"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 2)?;
        no_params(self.name(), params)?;
        let (r, w) = (&inputs[0], &inputs[1]);
        let (batch, n, cols) = real_matrices(self.name(), r)?;
        if cols != n || *w != batched_vec(&batch, n, r.dtype) {
            return Err(Error::type_error(
                self.name(),
                format!("expected a square matrix and a vector of its size, got {r} and {w}"),
            ));
        }
        Ok(vec![r.clone()])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let avals: Vec<AVal> = inputs.iter().map(HostArray::aval).collect();
        self.abstract_eval(&avals, params)?;
        let (batch, n, _) = matrices(self.name(), &avals[0])?;
        let count = batch.iter().product();
        let (r, w) = (&inputs[0], &inputs[1]);
        let out = match (r.buffer(), w.buffer()) {
            (Buffer::F32(r), Buffer::F32(w)) => {
                Buffer::from_vec(k::cholesky_update(r, w, count, n))
            }
            (Buffer::F64(r), Buffer::F64(w)) => {
                Buffer::from_vec(k::cholesky_update(r, w, count, n))
            }
            _ => return Err(not_float(self.name(), &avals[0])),
        };
        Ok(vec![HostArray::from_buffer(out, r.shape().clone())])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batch_leading(cx, CHOLESKY_UPDATE, inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        _: &[AVal],
    ) -> Result<Vec<HloValue>> {
        // JAX calls its CUDA kernel for single matrices, and otherwise
        // lowers its Givens rotations, as here.
        if abi(cx) == Abi::Cusolver && inputs[0].aval.shape.rank() == 2 {
            let results = [inputs[0].aval.clone(), inputs[1].aval.clone()];
            let mut outs = ffi_call(
                cx,
                &FfiCall {
                    target: "cu_cholesky_update_ffi",
                    operands: inputs,
                    results: &results,
                    config: "",
                    column_major: false,
                    aliases: &[(0, 0), (1, 1)],
                    num_non_batch_dims: None,
                },
            );
            outs.truncate(1);
            return Ok(outs);
        }
        Ok(vec![givens_update(cx, &inputs[0], &inputs[1])])
    }
}

/// JAX's `_cholesky_update_jax_fn` in StableHLO: for each `k`, the Givens
/// rotation `(c, s)` of `_drotg(r[k, k], z[k])` (`(1, 0)` for `z[k] = 0`)
/// turns the row `r[k]` into `c r[k] - s z` and `z` into `c z + s r[k]`.
fn givens_update(cx: &mut dyn LowerCx, r: &HloValue, w: &HloValue) -> HloValue {
    let dims = r.aval.shape.dims().to_vec();
    let rank = dims.len();
    let n = dims[rank - 1];
    if n == 0 {
        return r.clone();
    }
    let dtype = r.aval.dtype;
    let batch = &dims[..rank - 2];
    let scalar_aval = AVal::new(batch.to_vec(), dtype);
    let row_aval = w.aval.clone();
    let mut row_dims = dims.clone();
    row_dims[rank - 2] = 1;
    let row1_aval = AVal::new(row_dims, dtype);
    let slice = |cx: &mut dyn LowerCx, x: &HloValue, start: &[usize], limit: &[usize]| {
        let attrs = format!(
            "start_indices = {}, limit_indices = {}, strides = {}",
            i64_array(start),
            i64_array(limit),
            i64_array(&vec![1; start.len()])
        );
        let shape: Vec<usize> = limit.iter().zip(start).map(|(l, s)| l - s).collect();
        cx.op1(
            "stablehlo.slice",
            std::slice::from_ref(x),
            &attrs,
            &AVal::new(shape, dtype),
        )
    };
    let reshape = |cx: &mut dyn LowerCx, x: HloValue, aval: &AVal| {
        cx.op1("stablehlo.reshape", &[x], "", aval)
    };
    let bin = |cx: &mut dyn LowerCx, op: &str, a: &HloValue, b: &HloValue, aval: &AVal| {
        cx.op1(op, &[a.clone(), b.clone()], "", aval)
    };
    let compare = |cx: &mut dyn LowerCx, dir: &str, a: &HloValue, b: &HloValue| {
        cx.op1(
            "stablehlo.compare",
            &[a.clone(), b.clone()],
            &format!(
                "comparison_direction = #stablehlo<comparison_direction {dir}>, \
                 compare_type = #stablehlo<comparison_type FLOAT>"
            ),
            &AVal::new(batch.to_vec(), DType::Bool),
        )
    };
    let broadcast_dims: Vec<usize> = (0..rank - 2).collect();
    let to_row = |cx: &mut dyn LowerCx, x: &HloValue| {
        cx.op1(
            "stablehlo.broadcast_in_dim",
            std::slice::from_ref(x),
            &format!("broadcast_dimensions = {}", i64_array(&broadcast_dims)),
            &row_aval,
        )
    };
    let zero = cx.splat(Value::Float(0.0), &scalar_aval);
    let one = cx.splat(Value::Float(1.0), &scalar_aval);
    let mut z = w.clone();
    let mut rows = Vec::with_capacity(n);
    for k in 0..n {
        let mut start = vec![0; rank];
        let mut limit = dims.clone();
        start[rank - 2] = k;
        limit[rank - 2] = k + 1;
        let row = slice(cx, r, &start, &limit);
        let row = reshape(cx, row, &row_aval);
        let mut start = vec![0; rank - 1];
        let mut limit = dims[..rank - 1].to_vec();
        start[rank - 2] = k;
        limit[rank - 2] = k + 1;
        let x = slice(cx, &row, &start, &limit);
        let x = reshape(cx, x, &scalar_aval);
        let y = slice(cx, &z, &start, &limit);
        let y = reshape(cx, y, &scalar_aval);
        // `_drotg`.
        let ax = cx.op1("stablehlo.abs", std::slice::from_ref(&x), "", &scalar_aval);
        let ay = cx.op1("stablehlo.abs", std::slice::from_ref(&y), "", &scalar_aval);
        let larger = compare(cx, "GT", &ax, &ay);
        let denominator = cx.op1("stablehlo.select", &[larger, ax, ay], "", &scalar_aval);
        let xs = bin(cx, "stablehlo.divide", &x, &denominator, &scalar_aval);
        let ys = bin(cx, "stablehlo.divide", &y, &denominator, &scalar_aval);
        let x2 = bin(cx, "stablehlo.multiply", &xs, &xs, &scalar_aval);
        let y2 = bin(cx, "stablehlo.multiply", &ys, &ys, &scalar_aval);
        let sum = bin(cx, "stablehlo.add", &x2, &y2, &scalar_aval);
        let root = cx.op1("stablehlo.sqrt", &[sum], "", &scalar_aval);
        let rh = bin(cx, "stablehlo.divide", &one, &root, &scalar_aval);
        let c = bin(cx, "stablehlo.multiply", &xs, &rh, &scalar_aval);
        let neg_y = cx.op1("stablehlo.negate", &[ys], "", &scalar_aval);
        let s = bin(cx, "stablehlo.multiply", &neg_y, &rh, &scalar_aval);
        let is_zero = compare(cx, "EQ", &y, &zero);
        let c = cx.op1(
            "stablehlo.select",
            &[is_zero.clone(), one.clone(), c],
            "",
            &scalar_aval,
        );
        let s = cx.op1(
            "stablehlo.select",
            &[is_zero, zero.clone(), s],
            "",
            &scalar_aval,
        );
        // `_drot`.
        let c = to_row(cx, &c);
        let s = to_row(cx, &s);
        let cr = bin(cx, "stablehlo.multiply", &c, &row, &row_aval);
        let sz = bin(cx, "stablehlo.multiply", &s, &z, &row_aval);
        let new_row = bin(cx, "stablehlo.subtract", &cr, &sz, &row_aval);
        let cz = bin(cx, "stablehlo.multiply", &c, &z, &row_aval);
        let sr = bin(cx, "stablehlo.multiply", &s, &row, &row_aval);
        z = bin(cx, "stablehlo.add", &cz, &sr, &row_aval);
        rows.push(reshape(cx, new_row, &row1_aval));
    }
    cx.op1(
        "stablehlo.concatenate",
        &rows,
        &format!("dimension = {} : i64", rank - 2),
        &r.aval,
    )
}

/// `symmetric_product`.
#[derive(Debug)]
pub(crate) struct SymmetricProduct;
/// `alpha a a^T + beta c` for each real `a` (`[..., m, n]`) and `c`
/// (`[..., m, m]`) ([`Params::SymmetricProduct`]), as JAX's
/// `symmetric_product_p`: the whole matrix, as JAX computes it on CPU (on
/// GPU, where JAX calls cuBLAS's `syrk`, only the lower triangle is
/// guaranteed, as in JAX).
/// Not differentiable, as in JAX.
pub static SYMMETRIC_PRODUCT: Prim = Prim::new(&SymmetricProduct);

fn symmetric_product_params(prim: &'static str, params: &Params) -> Result<(f64, f64)> {
    match *params {
        Params::SymmetricProduct { alpha, beta } => Ok((alpha, beta)),
        _ => Err(wrong_params(prim)),
    }
}

impl Primitive for SymmetricProduct {
    fn name(&self) -> &'static str {
        "symmetric_product"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 2)?;
        symmetric_product_params(self.name(), params)?;
        let (a, c) = (&inputs[0], &inputs[1]);
        let (batch, m, _) = real_matrices(self.name(), a)?;
        if *c != batched(&batch, m, m, a.dtype) {
            return Err(Error::type_error(
                self.name(),
                format!("expected c of [..., m, m] for a of [..., m, n], got {a} and {c}"),
            ));
        }
        Ok(vec![c.clone()])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let (alpha, beta) = symmetric_product_params(self.name(), params)?;
        let avals: Vec<AVal> = inputs.iter().map(HostArray::aval).collect();
        self.abstract_eval(&avals, params)?;
        let (batch, m, n) = matrices(self.name(), &avals[0])?;
        let count = batch.iter().product();
        let (a, c) = (&inputs[0], &inputs[1]);
        #[allow(clippy::cast_possible_truncation)] // f32 parameters, as JAX's
        let out = match (a.buffer(), c.buffer()) {
            (Buffer::F32(a), Buffer::F32(c)) => Buffer::from_vec(k::symmetric_product(
                a,
                c,
                count,
                m,
                n,
                alpha as f32,
                beta as f32,
            )),
            (Buffer::F64(a), Buffer::F64(c)) => {
                Buffer::from_vec(k::symmetric_product(a, c, count, m, n, alpha, beta))
            }
            _ => return Err(not_float(self.name(), &avals[0])),
        };
        Ok(vec![HostArray::from_buffer(out, c.shape().clone())])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batch_leading(cx, SYMMETRIC_PRODUCT, inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let (alpha, beta) = symmetric_product_params(self.name(), params)?;
        let (a, c) = (&inputs[0], &inputs[1]);
        if abi(cx) == Abi::Cusolver {
            let scalar = AVal::new(Vec::<usize>::new(), a.aval.dtype);
            let alpha = cx.splat(Value::Float(alpha), &scalar);
            let beta = cx.splat(Value::Float(beta), &scalar);
            let operands = [a.clone(), c.clone(), alpha, beta];
            return Ok(ffi_call(
                cx,
                &FfiCall {
                    target: "cusolver_syrk_ffi",
                    operands: &operands,
                    results: outputs,
                    config: "transpose = false",
                    column_major: false,
                    aliases: &[(1, 0)],
                    num_non_batch_dims: None,
                },
            ));
        }
        // JAX's `_symmetric_product_jax_fn`: `alpha (a a^T) + beta c`.
        let rank = a.aval.shape.rank();
        let batch: Vec<String> = (0..rank - 2).map(|d| d.to_string()).collect();
        let batch = batch.join(", ");
        let batching = if rank > 2 {
            format!("lhs_batching_dimensions = [{batch}], rhs_batching_dimensions = [{batch}], ")
        } else {
            String::new()
        };
        let attrs = format!(
            "dot_dimension_numbers = #stablehlo.dot<{batching}lhs_contracting_dimensions = \
             [{k}], rhs_contracting_dimensions = [{k}]>, precision_config = \
             [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]",
            k = rank - 1,
        );
        let product = cx.op1(
            "stablehlo.dot_general",
            &[a.clone(), a.clone()],
            &attrs,
            &outputs[0],
        );
        let alpha = cx.splat(Value::Float(alpha), &outputs[0]);
        let beta = cx.splat(Value::Float(beta), &outputs[0]);
        let scaled = cx.op1("stablehlo.multiply", &[alpha, product], "", &outputs[0]);
        let shifted = cx.op1("stablehlo.multiply", &[beta, c.clone()], "", &outputs[0]);
        Ok(vec![cx.op1(
            "stablehlo.add",
            &[scaled, shifted],
            "",
            &outputs[0],
        )])
    }
}

// --- svd ------------------------------------------------------------------

/// `svd`.
#[derive(Debug)]
pub(crate) struct Svd;
/// The singular value decomposition of each matrix ([`Params::Svd`]): the
/// singular values `s` in descending order, and with `compute_uv`, `u` and
/// `vt` (`a = u diag(s) vt`), as JAX's `svd_p`. With `subset_by_index`
/// (not with `full_matrices`), the singular values of that range of
/// indices and their vectors (computed from the whole decomposition; JAX
/// supports it on TPU only).
pub static SVD: Prim = Prim::new(&Svd);

fn svd_params(prim: &'static str, params: &Params) -> Result<(bool, bool)> {
    match *params {
        Params::Svd {
            full_matrices,
            compute_uv,
            ..
        } => Ok((full_matrices, compute_uv)),
        _ => Err(wrong_params(prim)),
    }
}

/// The types of `u` and `vt` (computed even without `compute_uv`).
fn svd_uv_avals(batch: &[usize], m: usize, n: usize, full: bool, dtype: DType) -> (AVal, AVal) {
    let k = m.min(n);
    if full {
        (batched(batch, m, m, dtype), batched(batch, n, n, dtype))
    } else {
        (batched(batch, m, k, dtype), batched(batch, k, n, dtype))
    }
}

impl Primitive for Svd {
    fn name(&self) -> &'static str {
        "svd"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let (full, compute_uv) = svd_params(self.name(), params)?;
        let a = &inputs[0];
        let (batch, m, n) = matrices(self.name(), a)?;
        let (range, _) = split_subset(self.name(), params, m.min(n))?;
        if let Some((start, end)) = range {
            if full {
                return Err(Error::type_error(
                    self.name(),
                    "full_matrices and subset_by_index cannot both be set",
                ));
            }
            let k = end - start;
            let s = batched_vec(&batch, k, a.dtype.real_dtype());
            if !compute_uv {
                return Ok(vec![s]);
            }
            return Ok(vec![
                s,
                batched(&batch, m, k, a.dtype),
                batched(&batch, k, n, a.dtype),
            ]);
        }
        let s = batched_vec(&batch, m.min(n), a.dtype.real_dtype());
        if !compute_uv {
            return Ok(vec![s]);
        }
        let (u, vt) = svd_uv_avals(&batch, m, n, full, a.dtype);
        Ok(vec![s, u, vt])
    }

    fn eval(
        &self,
        cx: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let (full, compute_uv) = svd_params(self.name(), params)?;
        let x = &inputs[0];
        let outs = self.abstract_eval(&[x.aval()], params)?;
        let (batch, m, n) = matrices(self.name(), &x.aval())?;
        if let (Some(range), whole) = split_subset(self.name(), params, m.min(n))? {
            let outs = self.eval(cx, inputs, &whole)?;
            let rank = x.shape().rank();
            let mut result = vec![slice_host(cx, &outs[0], rank - 2, range)?];
            if compute_uv {
                result.push(slice_host(cx, &outs[1], rank - 1, range)?);
                result.push(slice_host(cx, &outs[2], rank - 2, range)?);
            }
            return Ok(result);
        }
        let count = batch.iter().product();
        let (s, u, vt) = with_float!(self.name(), x, |a: T| {
            let (s, u, vt) = k::svd::<T>(a, count, m, n, full, compute_uv, uses_jacobi(params));
            (
                Buffer::from_vec(s),
                Buffer::from_vec(u),
                Buffer::from_vec(vt),
            )
        });
        let mut result = vec![HostArray::from_buffer(s, outs[0].shape.clone())];
        if compute_uv {
            result.push(HostArray::from_buffer(u, outs[1].shape.clone()));
            result.push(HostArray::from_buffer(vt, outs[2].shape.clone()));
        }
        Ok(result)
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batch_leading(cx, SVD, inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let (full, compute_uv) = svd_params(self.name(), params)?;
        let a = &inputs[0];
        let (batch, m, n) = matrices(self.name(), &a.aval)?;
        if let (Some(range), whole) = split_subset(self.name(), params, m.min(n))? {
            let avals = self.abstract_eval(std::slice::from_ref(&a.aval), &whole)?;
            let outs = self.lower(cx, inputs, &whole, &avals)?;
            let rank = a.aval.shape.rank();
            let axes = [rank - 2, rank - 1, rank - 2];
            return Ok(outs
                .into_iter()
                .zip(axes)
                .map(|(x, axis)| slice_hlo(cx, x, axis, range))
                .collect());
        }
        let abi = abi(cx);
        // On GPU from Rust: cuSOLVER's `gesvdj` on the device, called by
        // ruxla's handler, with the phases set as natively.
        let device = xla_gpu(cx);
        if abi == Abi::Ruxla && !device {
            let config = format!(
                "compute_uv = {compute_uv}, full_matrices = {full}, jacobi = {}",
                uses_jacobi(params)
            );
            return Ok(ruxla_call(cx, "ruxla_svd", inputs, outputs, &config));
        }
        let algorithm = match *params {
            Params::Svd { algorithm, .. } => algorithm,
            _ => None,
        };
        if m == 0 || n == 0 {
            return Ok(empty_svd(cx, outputs, full, compute_uv, m, n));
        }
        let dtype = a.aval.dtype;
        let (s, u, vt, info) = if abi == Abi::Lapack {
            let mode = match (compute_uv, full) {
                (false, _) => 'N',
                (true, true) => 'A',
                (true, false) => 'S',
            };
            let (u_aval, vt_aval) = svd_uv_avals(&batch, m, n, full, dtype);
            let results = [
                a.aval.clone(),
                outputs[0].clone(),
                u_aval,
                vt_aval,
                info_aval(&batch),
            ];
            let mut outs = jax_call(
                cx,
                // JAX: `gesvd` for the QR algorithm, `gesdd` otherwise (JAX
                // rejects Jacobi and polar on CPU).
                &lapack_target(
                    if algorithm == Some(SvdAlgorithm::Qr) {
                        "gesvd"
                    } else {
                        "gesdd"
                    },
                    dtype,
                ),
                inputs,
                &results,
                &char_attr("mode", mode),
                &[(0, 0)],
            );
            let info = outs.pop().expect("info");
            let vt = outs.pop().expect("vt");
            let u = outs.pop().expect("u");
            (outs.pop().expect("s"), u, vt, info)
        } else {
            gpu_svd(
                cx,
                a,
                outputs,
                &batch,
                (m, n),
                full,
                compute_uv,
                algorithm,
                device,
            )
        };
        let ok = info_ok(cx, &info, false);
        let mut result = vec![replace_not_ok_with_nan(cx, &ok, s)];
        if compute_uv {
            let u = replace_not_ok_with_nan(cx, &ok, u);
            let vt = replace_not_ok_with_nan(cx, &ok, vt);
            let (u, vt) = if device {
                svd_phases(cx, u, vt, m.min(n))?
            } else {
                (u, vt)
            };
            result.push(u);
            result.push(vt);
        }
        Ok(result)
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let (full, compute_uv) = svd_params(self.name(), params)?;
        let (_, m, n) = matrices(self.name(), &primals[0].aval())?;
        let (range, _) = split_subset(self.name(), params, m.min(n))?;
        if compute_uv && range.is_some() {
            return Err(Error::unsupported(
                self.name(),
                "the JVP is not implemented for subset_by_index with compute_uv (as in JAX)",
            ));
        }
        let algorithm = match *params {
            Params::Svd { algorithm, .. } => algorithm,
            _ => None,
        };
        lad::svd_jvp(
            cx,
            &primals[0],
            &tangents[0],
            full,
            compute_uv,
            range,
            algorithm,
        )
    }
}

/// JAX's `_empty_svd`, for matrices with no rows or no columns.
fn empty_svd(
    cx: &mut dyn LowerCx,
    outputs: &[AVal],
    full: bool,
    compute_uv: bool,
    m: usize,
    n: usize,
) -> Vec<HloValue> {
    let s = cx.splat(Value::Int(0), &outputs[0]);
    if !compute_uv {
        return vec![s];
    }
    // The square factor of the nonempty side is the identity; the others
    // are empty or zeros.
    let square = |cx: &mut dyn LowerCx, aval: &AVal| {
        if full {
            eye(cx, aval)
        } else {
            cx.splat(Value::Int(0), aval)
        }
    };
    let (u, vt) = if m >= n {
        (
            square(cx, &outputs[1]),
            cx.splat(Value::Int(0), &outputs[2]),
        )
    } else {
        (
            cx.splat(Value::Int(0), &outputs[1]),
            square(cx, &outputs[2]),
        )
    };
    vec![s, u, vt]
}

/// JAX's `_svd_gpu_sub_lowering` for CUDA: by default Jacobi (`gesvdj`)
/// for matrices of up to 1024 rows and columns, `gesvd` otherwise; `gesvd`
/// for the QR algorithm, `gesvdj` for Jacobi, `gesvdp` for polar. Returns
/// `s`, `u`, `vt`, and `info`.
#[allow(clippy::too_many_arguments)] // The shapes and parameters of the call.
fn gpu_svd(
    cx: &mut dyn LowerCx,
    a: &HloValue,
    outputs: &[AVal],
    batch: &[usize],
    (m, n): (usize, usize),
    full: bool,
    compute_uv: bool,
    algorithm: Option<SvdAlgorithm>,
    ruxla: bool,
) -> (HloValue, HloValue, HloValue, HloValue) {
    let dtype = a.aval.dtype;
    let k = m.min(n);
    let s_aval = outputs[0].clone();
    let info = info_aval(batch);
    // JAX's `_resolve_gpu_svd_implementation`: Jacobi (`gesvdj`) by default
    // up to 1024 x 1024, polar (`gesvdp`), or `gesvd` (for the QR
    // algorithm and larger matrices).
    let (jacobi_like, target) = match algorithm {
        // ruxla's handler of cuSOLVER's `gesvdj` (for every size).
        _ if ruxla => (true, "ruxla_cusolver_gesvdj"),
        Some(SvdAlgorithm::Qr) => (false, ""),
        Some(SvdAlgorithm::Jacobi) => (true, "cusolver_gesvdj_ffi"),
        Some(SvdAlgorithm::Polar) => (true, "cusolver_gesvdp_ffi"),
        _ if m <= 1024 && n <= 1024 => (true, "cusolver_gesvdj_ffi"),
        _ => (false, ""),
    };
    if jacobi_like {
        // `gesvdjBatched` has no economy mode; it is used up to 32 x 32.
        let econ = if target == "cusolver_gesvdj_ffi" {
            !full && m > 32 && n > 32
        } else {
            !full
        };
        let u_aval = batched(batch, m, if econ { k } else { m }, dtype);
        let v_aval = batched(batch, n, if econ { k } else { n }, dtype);
        let results = [a.aval.clone(), s_aval, u_aval, v_aval, info];
        let config = format!("compute_uv = {compute_uv}, full_matrices = {}", !econ);
        let mut outs = jax_call(
            cx,
            target,
            std::slice::from_ref(a),
            &results,
            &config,
            &[(0, 0)],
        );
        let info = outs.pop().expect("info");
        let mut vt = outs.pop().expect("v");
        let mut u = outs.pop().expect("u");
        let s = outs.pop().expect("s");
        if compute_uv {
            // `V^H` (JAX conjugates the transpose of complex `V`).
            vt = transpose_last(cx, vt);
            if dtype.is_complex() {
                vt = conj_hlo(cx, &vt);
            }
            if !full && !econ {
                let mut lu = batch.to_vec();
                lu.extend([m, k]);
                u = slice_to(cx, u, &lu);
                let mut lv = batch.to_vec();
                lv.extend([k, n]);
                vt = slice_to(cx, vt, &lv);
            }
        }
        return (s, u, vt, info);
    }
    let transposed = m < n;
    let (u_aval, vt_aval) = if compute_uv {
        (outputs[1].clone(), outputs[2].clone())
    } else {
        (AVal::scalar(dtype), AVal::scalar(dtype))
    };
    let results = if transposed {
        [a.aval.clone(), s_aval, vt_aval, u_aval, info]
    } else {
        [a.aval.clone(), s_aval, u_aval, vt_aval, info]
    };
    let config =
        format!("compute_uv = {compute_uv}, full_matrices = {full}, transposed = {transposed}");
    let mut outs = ffi_call(
        cx,
        &FfiCall {
            target: "cusolver_gesvd_ffi",
            operands: std::slice::from_ref(a),
            results: &results,
            config: &config,
            column_major: !transposed,
            aliases: &[(0, 0)],
            num_non_batch_dims: Some(2),
        },
    );
    let info = outs.pop().expect("info");
    let second = outs.pop().expect("vt");
    let first = outs.pop().expect("u");
    let s = outs.pop().expect("s");
    if transposed {
        (s, second, first, info)
    } else {
        (s, first, second, info)
    }
}
