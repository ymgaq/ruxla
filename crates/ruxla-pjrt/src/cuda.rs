//! Copies between CUDA devices and the host for FFI handlers that compute
//! on the host ([`Memory::Cuda`](crate::ffi::Memory::Cuda)).
//!
//! The CUDA driver (`libcuda.so.1`, installed with the NVIDIA driver) is
//! loaded on first use. A handler gets device buffers and the stream of
//! the call; its arguments are copied to the host on that stream, the
//! stream is synchronized, the body runs on the host copies, and the
//! results are copied back (and the stream synchronized again, so that the
//! host copies can be freed).

use std::ffi::c_void;
use std::sync::OnceLock;

use crate::api::new_args;
use crate::ffi::FfiBuffer;
use crate::sys;

type CuResult = i32;
type MemcpyDtoH = unsafe extern "C" fn(*mut c_void, u64, usize, *mut c_void) -> CuResult;
type MemcpyHtoD = unsafe extern "C" fn(u64, *const c_void, usize, *mut c_void) -> CuResult;
type StreamSync = unsafe extern "C" fn(*mut c_void) -> CuResult;
type CtxGet = unsafe extern "C" fn(*mut *mut c_void) -> CuResult;
type StreamGetCtx = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> CuResult;
type CtxPush = unsafe extern "C" fn(*mut c_void) -> CuResult;
type CtxPop = unsafe extern "C" fn(*mut *mut c_void) -> CuResult;
type MemAllocAsync = unsafe extern "C" fn(*mut u64, usize, *mut c_void) -> CuResult;
type MemFreeAsync = unsafe extern "C" fn(u64, *mut c_void) -> CuResult;
type MemcpyDtoD = unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> CuResult;

/// The functions of the CUDA driver API that the copies use.
struct Driver {
    memcpy_dtoh: MemcpyDtoH,
    memcpy_htod: MemcpyHtoD,
    stream_sync: StreamSync,
    ctx_get_current: CtxGet,
    stream_get_ctx: StreamGetCtx,
    ctx_push: CtxPush,
    ctx_pop: CtxPop,
    mem_alloc_async: MemAllocAsync,
    mem_free_async: MemFreeAsync,
    memcpy_dtod: MemcpyDtoD,
}

fn driver() -> Result<&'static Driver, String> {
    static DRIVER: OnceLock<Result<Driver, String>> = OnceLock::new();
    DRIVER
        .get_or_init(|| {
            // SAFETY: Loading the CUDA driver runs its initializers; it is
            // the library the CUDA plugin itself uses.
            let lib = unsafe { libloading::Library::new("libcuda.so.1") }
                .map_err(|e| format!("cannot load the CUDA driver: {e}"))?;
            macro_rules! sym {
                ($name:literal, $ty:ty) => {
                    // SAFETY: The driver exports the function with this
                    // signature (CUDA driver API, `cuda.h`).
                    *unsafe { lib.get::<$ty>($name) }
                        .map_err(|e| format!("the CUDA driver has no {}: {e}", stringify!($name)))?
                };
            }
            let d = Driver {
                memcpy_dtoh: sym!(b"cuMemcpyDtoHAsync_v2\0", MemcpyDtoH),
                memcpy_htod: sym!(b"cuMemcpyHtoDAsync_v2\0", MemcpyHtoD),
                stream_sync: sym!(b"cuStreamSynchronize\0", StreamSync),
                ctx_get_current: sym!(b"cuCtxGetCurrent\0", CtxGet),
                stream_get_ctx: sym!(b"cuStreamGetCtx\0", StreamGetCtx),
                ctx_push: sym!(b"cuCtxPushCurrent_v2\0", CtxPush),
                ctx_pop: sym!(b"cuCtxPopCurrent_v2\0", CtxPop),
                mem_alloc_async: sym!(b"cuMemAllocAsync\0", MemAllocAsync),
                mem_free_async: sym!(b"cuMemFreeAsync\0", MemFreeAsync),
                memcpy_dtod: sym!(b"cuMemcpyDtoDAsync_v2\0", MemcpyDtoD),
            };
            // The driver stays loaded for the rest of the process, so that
            // the function pointers stay valid.
            std::mem::forget(lib);
            Ok(d)
        })
        .as_ref()
        .map_err(Clone::clone)
}

pub(crate) fn check(what: &str, r: CuResult) -> Result<(), String> {
    if r == 0 {
        Ok(())
    } else {
        Err(format!("{what} failed with CUDA error {r}"))
    }
}

/// The stream of a call (`XLA_FFI_Stream_Get`).
///
/// # Safety
///
/// `frame` must be a call frame XLA passed to a handler.
unsafe fn stream(frame: &sys::XLA_FFI_CallFrame) -> Result<*mut c_void, String> {
    // SAFETY: A non-null `api` is XLA's FFI table for this call.
    let api = unsafe { frame.api.as_ref() }.ok_or("the call has no FFI API table")?;
    let get = api
        .XLA_FFI_Stream_Get
        .ok_or("the FFI API has no XLA_FFI_Stream_Get")?;
    let mut args = new_args!(sys::XLA_FFI_Stream_Get_Args);
    args.ctx = frame.ctx;
    // SAFETY: `args` is initialized with the call's context.
    let err = unsafe { get(&mut args) };
    if !err.is_null() {
        return Err(String::from("XLA_FFI_Stream_Get failed"));
    }
    Ok(args.stream)
}

/// Host copies of buffers, aligned for any element type.
fn host_storage(b: &FfiBuffer) -> Result<Vec<u64>, String> {
    let bytes = b
        .size_in_bytes()
        .ok_or_else(|| format!("cannot copy a buffer of type {:?}", b.dtype()))?;
    Ok(vec![0u64; bytes.div_ceil(8)])
}

/// Copies the device buffers of a call to the host, runs `body` on the
/// copies, and copies the results back to the device.
///
/// # Safety
///
/// `frame` must be the call frame XLA passed to a handler registered for
/// CUDA, and `args` and `rets` its buffers (in device memory).
pub(crate) unsafe fn on_host(
    frame: &sys::XLA_FFI_CallFrame,
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
    body: impl FnOnce(&[FfiBuffer], &mut [FfiBuffer]) -> Result<(), String>,
) -> Result<(), String> {
    // SAFETY: Guaranteed by the caller.
    unsafe { with_context(frame, |d, stream| copy_around(d, stream, args, rets, body)) }
}

/// The stream of an FFI call on a CUDA device, for handlers that compute on
/// the device (`cuSOLVER`): stream-ordered allocations and copies.
pub(crate) struct Device {
    driver: &'static Driver,
    stream: *mut c_void,
}

impl Device {
    /// The call's stream (`cudaStream_t`).
    pub(crate) fn stream(&self) -> *mut c_void {
        self.stream
    }

    /// Allocates `bytes` of device memory, ordered on the stream.
    ///
    /// # Errors
    ///
    /// Returns an error message if the allocation fails.
    pub(crate) fn alloc(&self, bytes: usize) -> Result<DeviceMemory<'_>, String> {
        let mut ptr = 0u64;
        if bytes > 0 {
            // SAFETY: The driver writes the address of the new allocation.
            check("cuMemAllocAsync", unsafe {
                (self.driver.mem_alloc_async)(&mut ptr, bytes, self.stream)
            })?;
        }
        Ok(DeviceMemory { device: self, ptr })
    }

    /// Copies `bytes` from `src` to `dst` (device addresses), ordered on the
    /// stream.
    ///
    /// # Errors
    ///
    /// Returns an error message if the copy cannot be enqueued.
    ///
    /// # Safety
    ///
    /// Both ranges must be device memory of at least `bytes` bytes that the
    /// stream may access.
    pub(crate) unsafe fn copy(&self, dst: u64, src: u64, bytes: usize) -> Result<(), String> {
        if bytes == 0 || dst == src {
            return Ok(());
        }
        // SAFETY: Guaranteed by the caller.
        check("cuMemcpyDtoDAsync", unsafe {
            (self.driver.memcpy_dtod)(dst, src, bytes, self.stream)
        })
    }
}

/// Device memory allocated on a call's stream, freed (in stream order) on
/// drop.
pub(crate) struct DeviceMemory<'a> {
    device: &'a Device,
    ptr: u64,
}

impl DeviceMemory<'_> {
    /// The device address (0 for an empty allocation).
    pub(crate) fn ptr(&self) -> u64 {
        self.ptr
    }
}

impl Drop for DeviceMemory<'_> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // SAFETY: `ptr` was allocated on this stream; the work that uses
            // it was enqueued before, so the stream frees it after that.
            let _ = unsafe { (self.device.driver.mem_free_async)(self.ptr, self.device.stream) };
        }
    }
}

/// Runs `body` with the stream of a call on a CUDA device, the stream's
/// context current.
///
/// # Safety
///
/// `frame` must be the call frame XLA passed to a handler registered for
/// CUDA.
pub(crate) unsafe fn on_device(
    frame: &sys::XLA_FFI_CallFrame,
    body: impl FnOnce(&Device) -> Result<(), String>,
) -> Result<(), String> {
    // SAFETY: Guaranteed by the caller.
    unsafe { with_context(frame, |driver, stream| body(&Device { driver, stream })) }
}

/// Runs `body` with the driver and the call's stream, the stream's context
/// current (pushed and popped if the thread has none).
///
/// # Safety
///
/// `frame` must be the call frame XLA passed to a handler registered for
/// CUDA.
unsafe fn with_context(
    frame: &sys::XLA_FFI_CallFrame,
    body: impl FnOnce(&'static Driver, *mut c_void) -> Result<(), String>,
) -> Result<(), String> {
    let d = driver()?;
    // SAFETY: Guaranteed by the caller.
    let stream = unsafe { stream(frame) }?;
    // The driver calls need a current context; XLA's threads may not have
    // one.
    let mut current = std::ptr::null_mut();
    // SAFETY: The driver writes the current context (or null).
    check("cuCtxGetCurrent", unsafe {
        (d.ctx_get_current)(&mut current)
    })?;
    let pushed = if current.is_null() {
        let mut ctx = std::ptr::null_mut();
        // SAFETY: `stream` is the call's live stream.
        check("cuStreamGetCtx", unsafe {
            (d.stream_get_ctx)(stream, &mut ctx)
        })?;
        // SAFETY: `ctx` is the context of the stream.
        check("cuCtxPushCurrent", unsafe { (d.ctx_push)(ctx) })?;
        true
    } else {
        false
    };
    let result = body(d, stream);
    if pushed {
        let mut ctx = std::ptr::null_mut();
        // SAFETY: Pops the context pushed above.
        let popped = check("cuCtxPopCurrent", unsafe { (d.ctx_pop)(&mut ctx) });
        result.and(popped)
    } else {
        result
    }
}

/// The copies of [`on_host`] around `body`.
fn copy_around(
    d: &Driver,
    stream: *mut c_void,
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
    body: impl FnOnce(&[FfiBuffer], &mut [FfiBuffer]) -> Result<(), String>,
) -> Result<(), String> {
    {
        let mut arg_store = Vec::with_capacity(args.len());
        for a in args {
            let mut store = host_storage(a)?;
            let bytes = a.size_in_bytes().unwrap_or(0);
            if bytes > 0 {
                // SAFETY: `a` is a device buffer of `bytes` bytes, and `store`
                // has room for them; the stream is synchronized below before
                // the copy is read.
                check("cuMemcpyDtoHAsync", unsafe {
                    (d.memcpy_dtoh)(store.as_mut_ptr().cast(), a.data() as u64, bytes, stream)
                })?;
            }
            arg_store.push(store);
        }
        let mut ret_store = rets
            .iter()
            .map(host_storage)
            .collect::<Result<Vec<_>, _>>()?;
        // SAFETY: `stream` is the call's live stream.
        check("cuStreamSynchronize", unsafe { (d.stream_sync)(stream) })?;
        let host_args: Vec<FfiBuffer> = args
            .iter()
            .zip(&mut arg_store)
            .map(|(a, s)| a.with_data(s.as_mut_ptr().cast()))
            .collect();
        let mut host_rets: Vec<FfiBuffer> = rets
            .iter()
            .zip(&mut ret_store)
            .map(|(r, s)| r.with_data(s.as_mut_ptr().cast()))
            .collect();
        body(&host_args, &mut host_rets)?;
        for (r, s) in rets.iter().zip(&ret_store) {
            let bytes = r.size_in_bytes().unwrap_or(0);
            if bytes > 0 {
                // SAFETY: `r` is a device buffer of `bytes` bytes that only
                // this call writes, and `s` holds them; the stream is
                // synchronized below before `s` is freed.
                check("cuMemcpyHtoDAsync", unsafe {
                    (d.memcpy_htod)(r.data() as u64, s.as_ptr().cast(), bytes, stream)
                })?;
            }
        }
        // SAFETY: `stream` is the call's live stream.
        check("cuStreamSynchronize", unsafe { (d.stream_sync)(stream) })
    }
}
