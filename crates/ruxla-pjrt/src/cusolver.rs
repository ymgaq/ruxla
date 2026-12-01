//! Linear algebra on CUDA devices with cuSOLVER: handlers that compute on
//! the device buffers of a call, on its stream, instead of copying them to
//! the host as ruxla's other handlers do on CUDA.
//!
//! The handlers take and return what jaxlib's handlers of the same names
//! (without the `ruxla_` prefix and `_ffi` suffix) do, so that the
//! lowering for JAX on GPU serves both: column-major matrices, LAPACK's
//! pivots and `info`.
//!
//! - `ruxla_cusolver_getrf`: `a` to `(lu, pivots, info)` (`getrf`, 1-based
//!   pivots);
//! - `ruxla_cusolver_syevd`: `a` to `(v, w, info)` (`syevd` or `heevd`;
//!   attribute `lower`);
//! - `ruxla_cusolver_gesvdj`: `a` to `(a, s, u, v, info)` (`gesvdj`, with
//!   `V`, not `V^H`; attributes `full_matrices` and `compute_uv`).
//!
//! cuSOLVER (`libcusolver.so.12`) is loaded on first use: from
//! `RUXLA_CUSOLVER_PATH` if set, else by its name (already loaded by the
//! CUDA plugin, or on the library path), else next to the loaded PJRT
//! plugins, where the JAX CUDA plugin finds the CUDA libraries
//! (`../../nvidia/cu13/lib` of its directory).

use std::ffi::{c_int, c_void};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use crate::cuda::Device;
use crate::ffi::{FfiAttrs, FfiBuffer, FfiDataType, Handler};
use crate::sys;

type Status = c_int;
type DnHandle = *mut c_void;
type GesvdjInfo = *mut c_void;

/// `getrf_bufferSize(handle, m, n, a, lda, lwork)`.
type GetrfBufferSize =
    unsafe extern "C" fn(DnHandle, c_int, c_int, *mut c_void, c_int, *mut c_int) -> Status;
/// `getrf(handle, m, n, a, lda, work, ipiv, info)`.
type Getrf = unsafe extern "C" fn(
    DnHandle,
    c_int,
    c_int,
    *mut c_void,
    c_int,
    *mut c_void,
    *mut c_int,
    *mut c_int,
) -> Status;
/// `syevd_bufferSize(handle, jobz, uplo, n, a, lda, w, lwork)`.
type SyevdBufferSize = unsafe extern "C" fn(
    DnHandle,
    c_int,
    c_int,
    c_int,
    *const c_void,
    c_int,
    *const c_void,
    *mut c_int,
) -> Status;
/// `syevd(handle, jobz, uplo, n, a, lda, w, work, lwork, info)`.
type Syevd = unsafe extern "C" fn(
    DnHandle,
    c_int,
    c_int,
    c_int,
    *mut c_void,
    c_int,
    *mut c_void,
    *mut c_void,
    c_int,
    *mut c_int,
) -> Status;
/// `gesvdj_bufferSize(handle, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv,
/// lwork, params)`.
type GesvdjBufferSize = unsafe extern "C" fn(
    DnHandle,
    c_int,
    c_int,
    c_int,
    c_int,
    *const c_void,
    c_int,
    *const c_void,
    *const c_void,
    c_int,
    *const c_void,
    c_int,
    *mut c_int,
    GesvdjInfo,
) -> Status;
/// `gesvdj(handle, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, work,
/// lwork, info, params)`.
type Gesvdj = unsafe extern "C" fn(
    DnHandle,
    c_int,
    c_int,
    c_int,
    c_int,
    *mut c_void,
    c_int,
    *mut c_void,
    *mut c_void,
    c_int,
    *mut c_void,
    c_int,
    *mut c_void,
    c_int,
    *mut c_int,
    GesvdjInfo,
) -> Status;

/// The routines of one element type (`S`, `D`, `C`, or `Z`).
struct Typed {
    getrf_buffer_size: GetrfBufferSize,
    getrf: Getrf,
    syevd_buffer_size: SyevdBufferSize,
    syevd: Syevd,
    gesvdj_buffer_size: GesvdjBufferSize,
    gesvdj: Gesvdj,
}

/// The functions of cuSOLVER that the handlers use.
struct Library {
    create: unsafe extern "C" fn(*mut DnHandle) -> Status,
    set_stream: unsafe extern "C" fn(DnHandle, *mut c_void) -> Status,
    create_gesvdj_info: unsafe extern "C" fn(*mut GesvdjInfo) -> Status,
    destroy_gesvdj_info: unsafe extern "C" fn(GesvdjInfo) -> Status,
    f32: Typed,
    f64: Typed,
    c64: Typed,
    c128: Typed,
}

/// The directories of the PJRT plugins loaded so far, where cuSOLVER may be.
pub(crate) fn note_plugin_path(path: PathBuf) {
    plugin_dirs()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(path);
}

fn plugin_dirs() -> &'static Mutex<Vec<PathBuf>> {
    static DIRS: OnceLock<Mutex<Vec<PathBuf>>> = OnceLock::new();
    DIRS.get_or_init(Default::default)
}

/// The places to load cuSOLVER from, in order.
fn candidates() -> Vec<PathBuf> {
    const NAME: &str = "libcusolver.so.12";
    let mut out = Vec::new();
    if let Some(p) = std::env::var_os("RUXLA_CUSOLVER_PATH") {
        out.push(PathBuf::from(p));
    }
    out.push(PathBuf::from(NAME));
    let dirs = plugin_dirs()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    for plugin in dirs {
        let real = plugin.canonicalize().unwrap_or(plugin);
        if let Some(dir) = real.parent() {
            for rel in ["", "../../nvidia/cu13/lib", "../nvidia/cu13/lib"] {
                out.push(dir.join(rel).join(NAME));
            }
        }
    }
    out
}

fn library() -> Result<&'static Library, String> {
    static LIBRARY: OnceLock<Result<Library, String>> = OnceLock::new();
    LIBRARY
        .get_or_init(|| {
            let mut errors = Vec::new();
            let lib = candidates().into_iter().find_map(|path| {
                // SAFETY: Loading cuSOLVER runs its initializers; it is the
                // library the CUDA plugin itself uses.
                match unsafe { libloading::Library::new(&path) } {
                    Ok(lib) => Some(lib),
                    Err(e) => {
                        errors.push(format!("{}: {e}", path.display()));
                        None
                    }
                }
            });
            let lib = lib.ok_or_else(|| {
                format!(
                    "cannot load cuSOLVER (set RUXLA_CUSOLVER_PATH): {}",
                    errors.join("; ")
                )
            })?;
            macro_rules! sym {
                ($name:expr) => {
                    // SAFETY: cuSOLVER exports the function with the
                    // signature of the field it is assigned to
                    // (`cusolverDn.h`).
                    *unsafe { lib.get(concat!($name, "\0").as_bytes()) }
                        .map_err(|e| format!("cuSOLVER has no {}: {e}", $name))?
                };
            }
            macro_rules! typed {
                ($p:literal, $sy:literal) => {
                    Typed {
                        getrf_buffer_size: sym!(concat!("cusolverDn", $p, "getrf_bufferSize")),
                        getrf: sym!(concat!("cusolverDn", $p, "getrf")),
                        syevd_buffer_size: sym!(concat!("cusolverDn", $p, $sy, "_bufferSize")),
                        syevd: sym!(concat!("cusolverDn", $p, $sy)),
                        gesvdj_buffer_size: sym!(concat!("cusolverDn", $p, "gesvdj_bufferSize")),
                        gesvdj: sym!(concat!("cusolverDn", $p, "gesvdj")),
                    }
                };
            }
            let l = Library {
                create: sym!("cusolverDnCreate"),
                set_stream: sym!("cusolverDnSetStream"),
                create_gesvdj_info: sym!("cusolverDnCreateGesvdjInfo"),
                destroy_gesvdj_info: sym!("cusolverDnDestroyGesvdjInfo"),
                f32: typed!("S", "syevd"),
                f64: typed!("D", "syevd"),
                c64: typed!("C", "heevd"),
                c128: typed!("Z", "heevd"),
            };
            // cuSOLVER stays loaded for the rest of the process, so that the
            // function pointers stay valid.
            std::mem::forget(lib);
            Ok(l)
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn check(what: &str, status: Status) -> Result<(), String> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("{what} failed with cuSOLVER status {status}"))
    }
}

/// A cuSOLVER handle of the calling thread (created on first use, for the
/// current context), set to the call's stream.
fn handle(lib: &Library, device: &Device) -> Result<DnHandle, String> {
    thread_local! {
        static HANDLE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    let mut h = HANDLE.with(std::cell::Cell::get) as DnHandle;
    if h.is_null() {
        // SAFETY: cuSOLVER writes a new handle.
        check("cusolverDnCreate", unsafe { (lib.create)(&mut h) })?;
        HANDLE.with(|c| c.set(h as usize));
    }
    // SAFETY: `h` is a live handle and the stream the call's.
    check("cusolverDnSetStream", unsafe {
        (lib.set_stream)(h, device.stream())
    })?;
    Ok(h)
}

/// The routines and the element size of a buffer's type.
fn typed(lib: &Library, dtype: FfiDataType) -> Result<(&Typed, usize), String> {
    match dtype {
        FfiDataType::F32 => Ok((&lib.f32, 4)),
        FfiDataType::F64 => Ok((&lib.f64, 8)),
        FfiDataType::C64 => Ok((&lib.c64, 8)),
        FfiDataType::C128 => Ok((&lib.c128, 16)),
        other => Err(format!("cuSOLVER handlers do not support {other:?}")),
    }
}

/// The batch size and the last two dimensions.
fn matrix_dims(b: &FfiBuffer) -> Result<(usize, usize, usize), String> {
    let d = b.dims();
    if d.len() < 2 {
        return Err(format!("expected a batch of matrices, got shape {d:?}"));
    }
    let n = d.len();
    let batch: i64 = d[..n - 2].iter().product();
    Ok((batch as usize, d[n - 2] as usize, d[n - 1] as usize))
}

/// `int` of a dimension.
fn int(x: usize) -> Result<c_int, String> {
    c_int::try_from(x).map_err(|_| format!("dimension {x} is too large for cuSOLVER"))
}

/// The device address of a buffer.
fn addr(b: &FfiBuffer) -> u64 {
    b.data() as u64
}

fn ptr(a: u64) -> *mut c_void {
    a as *mut c_void
}

/// Copies argument `a` into result `r` (unless they are the same buffer).
fn copy_into(device: &Device, r: &FfiBuffer, a: &FfiBuffer) -> Result<(), String> {
    let bytes = a.size_in_bytes().unwrap_or(0);
    // SAFETY: Both are device buffers of this call of `bytes` bytes.
    unsafe { device.copy(addr(r), addr(a), bytes) }
}

fn getrf(
    _: &FfiAttrs,
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
    device: &Device,
) -> Result<(), String> {
    let lib = library()?;
    let (t, size) = typed(lib, args[0].dtype())?;
    let (batch, m, n) = matrix_dims(&args[0])?;
    copy_into(device, &rets[0], &args[0])?;
    let k = m.min(n);
    if batch == 0 || k == 0 {
        return Ok(());
    }
    let h = handle(lib, device)?;
    // Column-major `m x n` (the lowering passes `[..., m, n]` with the
    // matrix dimensions minor to major reversed).
    let (mi, ni) = (int(m)?, int(n)?);
    let a = addr(&rets[0]);
    let mut lwork = 0;
    // SAFETY: The query only reads the sizes.
    check("getrf_bufferSize", unsafe {
        (t.getrf_buffer_size)(h, mi, ni, ptr(a), mi, &mut lwork)
    })?;
    let work = device.alloc(lwork as usize * size)?;
    for b in 0..batch {
        let mat = a + (b * m * n * size) as u64;
        let ipiv = addr(&rets[1]) + (b * k * 4) as u64;
        let info = addr(&rets[2]) + (b * 4) as u64;
        // SAFETY: The matrix, the pivots, and the status are device buffers
        // of this call of the sizes cuSOLVER writes; the work space has the
        // queried size; all on the handle's stream.
        check("getrf", unsafe {
            (t.getrf)(
                h,
                mi,
                ni,
                ptr(mat),
                mi,
                ptr(work.ptr()),
                ptr(ipiv).cast(),
                ptr(info).cast(),
            )
        })?;
    }
    Ok(())
}

fn syevd(
    attrs: &FfiAttrs,
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
    device: &Device,
) -> Result<(), String> {
    let lib = library()?;
    let (t, size) = typed(lib, args[0].dtype())?;
    let (batch, n, _) = matrix_dims(&args[0])?;
    copy_into(device, &rets[0], &args[0])?;
    if batch == 0 || n == 0 {
        return Ok(());
    }
    let real_size = match args[0].dtype() {
        FfiDataType::C64 => 4,
        FfiDataType::C128 => 8,
        _ => size,
    };
    // `CUSOLVER_EIG_MODE_VECTOR`, `CUBLAS_FILL_MODE_LOWER` or `_UPPER`.
    let (jobz, uplo) = (1, if attrs.bool("lower")? { 0 } else { 1 });
    let h = handle(lib, device)?;
    let ni = int(n)?;
    let (a, w) = (addr(&rets[0]), addr(&rets[1]));
    let mut lwork = 0;
    // SAFETY: The query only reads the sizes.
    check("syevd_bufferSize", unsafe {
        (t.syevd_buffer_size)(h, jobz, uplo, ni, ptr(a), ni, ptr(w), &mut lwork)
    })?;
    let work = device.alloc(lwork as usize * size)?;
    for b in 0..batch {
        let mat = a + (b * n * n * size) as u64;
        let wb = w + (b * n * real_size) as u64;
        let info = addr(&rets[2]) + (b * 4) as u64;
        // SAFETY: As in `getrf`.
        check("syevd", unsafe {
            (t.syevd)(
                h,
                jobz,
                uplo,
                ni,
                ptr(mat),
                ni,
                ptr(wb),
                ptr(work.ptr()),
                lwork,
                ptr(info).cast(),
            )
        })?;
    }
    Ok(())
}

fn gesvdj(
    attrs: &FfiAttrs,
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
    device: &Device,
) -> Result<(), String> {
    let lib = library()?;
    let (t, size) = typed(lib, args[0].dtype())?;
    let (batch, m, n) = matrix_dims(&args[0])?;
    copy_into(device, &rets[0], &args[0])?;
    let k = m.min(n);
    if batch == 0 || k == 0 {
        return Ok(());
    }
    let real_size = match args[0].dtype() {
        FfiDataType::C64 => 4,
        FfiDataType::C128 => 8,
        _ => size,
    };
    let full = attrs.bool("full_matrices")?;
    let jobz = c_int::from(attrs.bool("compute_uv")?);
    let econ = c_int::from(!full);
    let (ucols, vcols) = if full { (m, n) } else { (k, k) };
    let h = handle(lib, device)?;
    let (mi, ni) = (int(m)?, int(n)?);
    let (a, s, u, v) = (
        addr(&rets[0]),
        addr(&rets[1]),
        addr(&rets[2]),
        addr(&rets[3]),
    );
    let mut params: GesvdjInfo = std::ptr::null_mut();
    // SAFETY: cuSOLVER writes new parameters (the defaults: the machine
    // precision as tolerance, 100 sweeps).
    check("cusolverDnCreateGesvdjInfo", unsafe {
        (lib.create_gesvdj_info)(&mut params)
    })?;
    let result = (|| {
        let mut lwork = 0;
        // SAFETY: The query only reads the sizes.
        check("gesvdj_bufferSize", unsafe {
            (t.gesvdj_buffer_size)(
                h,
                jobz,
                econ,
                mi,
                ni,
                ptr(a),
                mi,
                ptr(s),
                ptr(u),
                mi,
                ptr(v),
                ni,
                &mut lwork,
                params,
            )
        })?;
        let work = device.alloc(lwork as usize * size)?;
        for b in 0..batch {
            let mat = a + (b * m * n * size) as u64;
            let sb = s + (b * k * real_size) as u64;
            let ub = u + (b * m * ucols * size) as u64;
            let vb = v + (b * n * vcols * size) as u64;
            let info = addr(&rets[4]) + (b * 4) as u64;
            // SAFETY: As in `getrf`; `u` and `v` have `ucols` and `vcols`
            // columns of `m` and `n` rows.
            check("gesvdj", unsafe {
                (t.gesvdj)(
                    h,
                    jobz,
                    econ,
                    mi,
                    ni,
                    ptr(mat),
                    mi,
                    ptr(sb),
                    ptr(ub),
                    mi,
                    ptr(vb),
                    ni,
                    ptr(work.ptr()),
                    lwork,
                    ptr(info).cast(),
                    params,
                )
            })?;
        }
        Ok(())
    })();
    // SAFETY: `params` was created above and is no longer used once the
    // calls are enqueued (cuSOLVER copies them).
    unsafe { (lib.destroy_gesvdj_info)(params) };
    result
}

macro_rules! device_handlers {
    ($($name:ident => $body:ident;)*) => {
        mod raw {
            use super::*;
            $(
                pub(super) unsafe extern "C" fn $name(
                    frame: *mut sys::XLA_FFI_CallFrame,
                ) -> *mut sys::XLA_FFI_Error {
                    // SAFETY: XLA passes a valid call frame to the handler,
                    // registered for CUDA.
                    unsafe { crate::ffi::handle_on_device(frame, super::$body) }
                }
            )*
        }

        /// The cuSOLVER handlers by name, for CUDA.
        pub(crate) fn handlers() -> Vec<(&'static str, Handler)> {
            vec![$((concat!("ruxla_cusolver_", stringify!($name)), raw::$name as Handler)),*]
        }
    };
}

device_handlers! {
    getrf => getrf;
    syevd => syevd;
    gesvdj => gesvdj;
}
