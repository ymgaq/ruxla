//! ruxla's FFI handlers for linear algebra.
//!
//! The linear algebra primitives of `ruxla-prims` lower to
//! `stablehlo.custom_call @ruxla_<op>` when compiled by PJRT from Rust.
//! These handlers implement them with the kernels of `ruxla-kernels`, the
//! same functions that the native backend and the interpreter call, so XLA
//! computes the same bits. [`register_handlers`] registers them with a
//! plugin: for `"Host"` (CPU plugins), and for `"CUDA"`, where the buffers
//! are copied to the host and back around each call (see
//! [`Memory::Cuda`]).
//!
//! The operands are row-major batches of matrices (`f32`, `f64`, `c64`, or
//! `c128`), as the lowering passes them; the attributes are the primitives'
//! parameters.

use std::collections::HashSet;
use std::sync::{Mutex, OnceLock, PoisonError};

use ruxla_kernels::linalg::{self as k, LinalgScalar, TriangularSolveOptions};

use crate::error::Result;
use crate::ffi::{self, FfiAttrs, FfiBuffer, FfiDataType, FfiElement, Handler, Memory};
use crate::plugin::Plugin;
use crate::sys;

type BodyResult = std::result::Result<(), String>;

/// The batch size and matrix size of a buffer of matrices.
fn matrix_dims(b: &FfiBuffer) -> std::result::Result<(usize, usize, usize), String> {
    let d = b.dims();
    if d.len() < 2 {
        return Err(format!("expected a batch of matrices, got shape {d:?}"));
    }
    let n = d.len();
    let batch: i64 = d[..n - 2].iter().product();
    Ok((batch as usize, d[n - 2] as usize, d[n - 1] as usize))
}

/// Writes `values` to a result buffer.
fn write<T: FfiElement>(r: &mut FfiBuffer, values: &[T]) -> BodyResult {
    let out = r.as_mut_slice::<T>()?;
    if out.len() != values.len() {
        return Err(format!(
            "the result has {} elements, the kernel computed {}",
            out.len(),
            values.len()
        ));
    }
    out.copy_from_slice(values);
    Ok(())
}

/// Calls `f::<T>` by the type of the first argument (`f32`, `f64`, `c64`,
/// or `c128`).
macro_rules! by_type {
    ($args:expr, $f:ident($($a:expr),*)) => {
        match $args[0].dtype() {
            FfiDataType::F32 => $f::<f32>($($a),*),
            FfiDataType::F64 => $f::<f64>($($a),*),
            FfiDataType::C64 => $f::<ruxla_kernels::c64>($($a),*),
            FfiDataType::C128 => $f::<ruxla_kernels::c128>($($a),*),
            other => Err(format!("expected f32, f64, c64, or c128 matrices, got {other:?}")),
        }
    };
}

fn cholesky_impl<T: LinalgScalar<LinalgReal: FfiElement> + FfiElement>(
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
) -> BodyResult {
    let (batch, n, _) = matrix_dims(&args[0])?;
    let out = k::cholesky::<T>(args[0].as_slice()?, batch, n);
    write(&mut rets[0], &out)
}

fn triangular_solve_impl<T: LinalgScalar<LinalgReal: FfiElement> + FfiElement>(
    attrs: &FfiAttrs,
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
) -> BodyResult {
    let options = TriangularSolveOptions {
        left_side: attrs.bool("left_side")?,
        lower: attrs.bool("lower")?,
        transpose_a: attrs.bool("transpose_a")?,
        conjugate_a: attrs.bool("conjugate_a")?,
        unit_diagonal: attrs.bool("unit_diagonal")?,
    };
    let (batch, m, n) = matrix_dims(&args[1])?;
    let out = k::triangular_solve::<T>(
        args[0].as_slice()?,
        args[1].as_slice()?,
        batch,
        m,
        n,
        options,
    );
    write(&mut rets[0], &out)
}

fn lu_impl<T: LinalgScalar<LinalgReal: FfiElement> + FfiElement>(
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
) -> BodyResult {
    let (batch, m, n) = matrix_dims(&args[0])?;
    let (lu, pivots, perm) = k::lu::<T>(args[0].as_slice()?, batch, m, n);
    write(&mut rets[0], &lu)?;
    write(&mut rets[1], &pivots)?;
    write(&mut rets[2], &perm)
}

fn qr_impl<T: LinalgScalar<LinalgReal: FfiElement> + FfiElement>(
    attrs: &FfiAttrs,
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
) -> BodyResult {
    let (batch, m, n) = matrix_dims(&args[0])?;
    let full = attrs.bool("full_matrices")?;
    if attrs.bool("pivoting")? {
        let (q, r, p) = k::qr_pivoting::<T>(args[0].as_slice()?, batch, m, n, full);
        write(&mut rets[0], &q)?;
        write(&mut rets[1], &r)?;
        return write(&mut rets[2], &p);
    }
    let (q, r) = k::qr::<T>(args[0].as_slice()?, batch, m, n, full);
    write(&mut rets[0], &q)?;
    write(&mut rets[1], &r)
}

fn eigh_impl<T: LinalgScalar<LinalgReal: FfiElement> + FfiElement>(
    attrs: &FfiAttrs,
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
) -> BodyResult {
    let (batch, n, _) = matrix_dims(&args[0])?;
    let (v, w) = k::eigh::<T>(
        args[0].as_slice()?,
        batch,
        n,
        attrs.bool("lower")?,
        attrs.bool("jacobi")?,
    );
    write(&mut rets[0], &v)?;
    write(&mut rets[1], &w)
}

fn svd_impl<T: LinalgScalar<LinalgReal: FfiElement> + FfiElement>(
    attrs: &FfiAttrs,
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
) -> BodyResult {
    let (batch, m, n) = matrix_dims(&args[0])?;
    let compute_uv = attrs.bool("compute_uv")?;
    let (s, u, vt) = k::svd::<T>(
        args[0].as_slice()?,
        batch,
        m,
        n,
        attrs.bool("full_matrices")?,
        compute_uv,
        attrs.bool("jacobi")?,
    );
    write(&mut rets[0], &s)?;
    if compute_uv {
        write(&mut rets[1], &u)?;
        write(&mut rets[2], &vt)?;
    }
    Ok(())
}

fn eig_impl<T>(attrs: &FfiAttrs, args: &[FfiBuffer], rets: &mut [FfiBuffer]) -> BodyResult
where
    T: LinalgScalar<LinalgReal: FfiElement> + FfiElement,
    k::Cx<T>: FfiElement,
{
    let (batch, n, _) = matrix_dims(&args[0])?;
    let (left, right) = (attrs.bool("compute_left")?, attrs.bool("compute_right")?);
    let (w, vl, vr) = k::eig::<T>(args[0].as_slice()?, batch, n, left, right);
    write(&mut rets[0], &w)?;
    let mut i = 1;
    if left {
        write(&mut rets[i], &vl)?;
        i += 1;
    }
    if right {
        write(&mut rets[i], &vr)?;
    }
    Ok(())
}

fn schur_impl<T: LinalgScalar<LinalgReal: FfiElement> + FfiElement>(
    attrs: &FfiAttrs,
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
) -> BodyResult {
    let (batch, n, _) = matrix_dims(&args[0])?;
    let vectors = attrs.bool("compute_schur_vectors")?;
    let (t, z) = k::schur::<T>(args[0].as_slice()?, batch, n, vectors);
    write(&mut rets[0], &t)?;
    if vectors {
        write(&mut rets[1], &z)?;
    }
    Ok(())
}

fn hessenberg_impl<T: LinalgScalar<LinalgReal: FfiElement> + FfiElement>(
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
) -> BodyResult {
    let (batch, n, _) = matrix_dims(&args[0])?;
    let (h, taus) = k::hessenberg::<T>(args[0].as_slice()?, batch, n);
    write(&mut rets[0], &h)?;
    write(&mut rets[1], &taus)
}

fn householder_product_impl<T: LinalgScalar<LinalgReal: FfiElement> + FfiElement>(
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
) -> BodyResult {
    let (batch, m, n) = matrix_dims(&args[0])?;
    let k = *args[1].dims().last().unwrap_or(&0) as usize;
    let q = k::householder_product::<T>(args[0].as_slice()?, args[1].as_slice()?, batch, m, n, k);
    write(&mut rets[0], &q)
}

fn ormqr_impl<T: LinalgScalar<LinalgReal: FfiElement> + FfiElement>(
    attrs: &FfiAttrs,
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
) -> BodyResult {
    let (batch, m, n) = matrix_dims(&args[0])?;
    let k = *args[1].dims().last().unwrap_or(&0) as usize;
    let (_, rows, cols) = matrix_dims(&args[2])?;
    let out = k::ormqr::<T>(
        args[0].as_slice()?,
        args[1].as_slice()?,
        args[2].as_slice()?,
        batch,
        (m, n, k),
        (rows, cols),
        attrs.bool("left")?,
        attrs.bool("transpose")?,
    );
    write(&mut rets[0], &out)
}

fn tridiagonal_impl<T: LinalgScalar<LinalgReal: FfiElement> + FfiElement>(
    attrs: &FfiAttrs,
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
) -> BodyResult {
    let (batch, n, _) = matrix_dims(&args[0])?;
    let (a, d, e, taus) = k::tridiagonal::<T>(args[0].as_slice()?, batch, n, attrs.bool("lower")?);
    write(&mut rets[0], &a)?;
    write(&mut rets[1], &d)?;
    write(&mut rets[2], &e)?;
    write(&mut rets[3], &taus)
}

fn tridiagonal_solve_impl<T: LinalgScalar<LinalgReal: FfiElement> + FfiElement>(
    attrs: &FfiAttrs,
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
) -> BodyResult {
    let (batch, m, n) = matrix_dims(&args[3])?;
    let out = k::tridiagonal_solve::<T>(
        args[0].as_slice()?,
        args[1].as_slice()?,
        args[2].as_slice()?,
        args[3].as_slice()?,
        batch,
        m,
        n,
        attrs.bool("perturb_singular")?,
    );
    write(&mut rets[0], &out)
}

/// The memory of the buffers of handlers instantiated with `CUDA`.
const fn memory(cuda: bool) -> Memory {
    if cuda { Memory::Cuda } else { Memory::Host }
}

macro_rules! handlers {
    ($($name:ident => |$attrs:ident, $args:ident, $rets:ident| $body:expr;)*) => {
        mod raw {
            use super::*;
            $(
                pub(super) unsafe extern "C" fn $name<const CUDA: bool>(
                    frame: *mut sys::XLA_FFI_CallFrame,
                ) -> *mut sys::XLA_FFI_Error {
                    // SAFETY: XLA passes a valid call frame to the handler,
                    // registered for the platform whose memory `CUDA` gives.
                    unsafe {
                        ffi::handle_with(frame, memory(CUDA), |$attrs, $args, $rets| {
                            let _ = $attrs;
                            $body
                        })
                    }
                }
            )*
        }

        /// The names and handlers (for the host, and for CUDA devices).
        fn all() -> Vec<(&'static str, Handler, Handler)> {
            vec![$((
                concat!("ruxla_", stringify!($name)),
                raw::$name::<false> as Handler,
                raw::$name::<true> as Handler,
            )),*]
        }
    };
}

handlers! {
    cholesky => |attrs, args, rets| by_type!(args, cholesky_impl(args, rets));
    triangular_solve => |attrs, args, rets| by_type!(args, triangular_solve_impl(attrs, args, rets));
    lu => |attrs, args, rets| by_type!(args, lu_impl(args, rets));
    qr => |attrs, args, rets| by_type!(args, qr_impl(attrs, args, rets));
    eigh => |attrs, args, rets| by_type!(args, eigh_impl(attrs, args, rets));
    svd => |attrs, args, rets| by_type!(args, svd_impl(attrs, args, rets));
    eig => |attrs, args, rets| by_type!(args, eig_impl(attrs, args, rets));
    schur => |attrs, args, rets| by_type!(args, schur_impl(attrs, args, rets));
    hessenberg => |attrs, args, rets| by_type!(args, hessenberg_impl(args, rets));
    householder_product => |attrs, args, rets| by_type!(args, householder_product_impl(args, rets));
    ormqr => |attrs, args, rets| by_type!(args, ormqr_impl(attrs, args, rets));
    tridiagonal => |attrs, args, rets| by_type!(args, tridiagonal_impl(attrs, args, rets));
    tridiagonal_solve => |attrs, args, rets| by_type!(args, tridiagonal_solve_impl(attrs, args, rets));
}

/// The names of the custom calls that [`register_handlers`] registers
/// (`ruxla_cholesky`, ...).
pub fn handler_names() -> Vec<&'static str> {
    all().into_iter().map(|(name, _, _)| name).collect()
}

/// Registers ruxla's linear algebra handlers with a plugin for `platform`:
/// `"Host"` for CPU plugins, or `"CUDA"` (whose handlers copy the buffers
/// to the host and back, and the cuSOLVER handlers that compute on the
/// device, `ruxla_cusolver_*`). Registering again for the same plugin and
/// platform does nothing.
///
/// # Errors
///
/// Returns an error if the plugin has no FFI extension or rejects a
/// handler.
pub fn register_handlers(plugin: Plugin, platform: &str) -> Result<()> {
    static DONE: OnceLock<Mutex<HashSet<(usize, String)>>> = OnceLock::new();
    let mut done = DONE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let key = (plugin.api().addr(), platform.to_string());
    if done.contains(&key) {
        return Ok(());
    }
    let cuda = platform == "CUDA";
    for (name, host, device) in all() {
        plugin.register_ffi_handler(name, platform, if cuda { device } else { host })?;
    }
    let (name, host, device) = crate::callback::handlers();
    plugin.register_ffi_handler(name, platform, if cuda { device } else { host })?;
    if cuda {
        for (name, handler) in crate::cusolver::handlers() {
            plugin.register_ffi_handler(name, platform, handler)?;
        }
    }
    done.insert(key);
    Ok(())
}
