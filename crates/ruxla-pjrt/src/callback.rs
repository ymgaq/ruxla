//! The FFI handler of `host_callback` (`ruxla_host_callback`): calls the
//! Rust function registered under the call's `id` attribute
//! ([`ruxla_ir::callback::HostCallback`]) on host copies of the buffers (on
//! CUDA, around copies to the host).

use ruxla_ir::HostArray;
use ruxla_ir::callback::HostCallback;

use crate::ffi::{self, FfiAttrs, FfiBuffer, Handler, Memory};
use crate::sys;

fn call(attrs: &FfiAttrs, args: &[FfiBuffer], rets: &mut [FfiBuffer]) -> Result<(), String> {
    let id = attrs.int("id")?;
    let callback = u64::try_from(id)
        .ok()
        .and_then(HostCallback::lookup)
        .ok_or_else(|| format!("no host callback with id {id}"))?;
    let inputs = args
        .iter()
        .map(|a| {
            let dtype = a
                .ir_dtype()
                .ok_or_else(|| format!("unsupported argument type {:?}", a.dtype()))?;
            let dims: Vec<usize> = a.dims().iter().map(|&d| d as usize).collect();
            HostArray::from_bytes(a.bytes(), dims, dtype).map_err(|e| e.to_string())
        })
        .collect::<Result<Vec<_>, String>>()?;
    let outputs = callback
        .call(&inputs)
        .map_err(|m| format!("the host callback `{}` failed: {m}", callback.name()))?;
    if outputs.len() != rets.len() {
        return Err(format!(
            "the host callback `{}` returned {} values, expected {}",
            callback.name(),
            outputs.len(),
            rets.len()
        ));
    }
    for (o, r) in outputs.iter().zip(rets.iter_mut()) {
        let dims: Vec<usize> = r.dims().iter().map(|&d| d as usize).collect();
        if Some(o.dtype()) != r.ir_dtype() || o.shape().dims() != dims.as_slice() {
            return Err(format!(
                "the host callback `{}` returned {}, expected {:?}{dims:?}",
                callback.name(),
                o.aval(),
                r.ir_dtype()
            ));
        }
        r.bytes_mut().copy_from_slice(&o.to_bytes());
    }
    Ok(())
}

unsafe extern "C" fn host<const CUDA: bool>(
    frame: *mut sys::XLA_FFI_CallFrame,
) -> *mut sys::XLA_FFI_Error {
    let memory = if CUDA { Memory::Cuda } else { Memory::Host };
    // SAFETY: XLA passes a valid call frame to the handler, registered for
    // the platform whose memory `CUDA` gives.
    unsafe { ffi::handle_with(frame, memory, call) }
}

/// The handler for `"Host"` and for `"CUDA"`.
pub(crate) fn handlers() -> (&'static str, Handler, Handler) {
    (
        "ruxla_host_callback",
        host::<false> as Handler,
        host::<true> as Handler,
    )
}
