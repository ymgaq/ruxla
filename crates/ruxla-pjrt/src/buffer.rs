//! Device buffers.

use std::fmt;

use crate::api::{call, new_args};
use crate::client::{Client, await_event};
use crate::element_type::ElementType;
use crate::error::{Error, Result};
use crate::sys;

/// A Rust type that can be copied to and from a [`Buffer`] as is.
///
/// # Safety
///
/// Implementors must be plain old data without padding whose in-memory
/// representation matches [`HostElement::ELEMENT_TYPE`], and every bit
/// pattern of that size must be a valid value.
pub unsafe trait HostElement: Copy + 'static {
    /// The matching element type.
    const ELEMENT_TYPE: ElementType;
}

macro_rules! host_element {
    ($($ty:ty => $elem:ident),* $(,)?) => {$(
        // SAFETY: Primitive numeric types are padding-free and every bit
        // pattern is valid.
        unsafe impl HostElement for $ty {
            const ELEMENT_TYPE: ElementType = ElementType::$elem;
        }
    )*};
}

host_element! {
    i8 => S8, i16 => S16, i32 => S32, i64 => S64,
    u8 => U8, u16 => U16, u32 => U32, u64 => U64,
    f32 => F32, f64 => F64,
}

/// An array stored on a device.
///
/// Buffers are created by [`Client::buffer_from_host`] and by executing a
/// [`LoadedExecutable`](crate::LoadedExecutable).
pub struct Buffer {
    client: Client,
    pub(crate) raw: *mut sys::PJRT_Buffer,
}

// SAFETY: PJRT buffers are thread-safe.
unsafe impl Send for Buffer {}
// SAFETY: See above.
unsafe impl Sync for Buffer {}

impl Drop for Buffer {
    fn drop(&mut self) {
        let mut args = new_args!(sys::PJRT_Buffer_Destroy_Args);
        args.buffer = self.raw;
        // SAFETY: `raw` is live and owned by `self`. Errors cannot be reported
        // from `drop`.
        let _ = call!(self.client.inner.api, PJRT_Buffer_Destroy, &mut args);
    }
}

impl Buffer {
    /// Wraps a raw buffer.
    ///
    /// # Safety
    ///
    /// `raw` must be a live buffer created by `client`, and ownership of it is
    /// transferred to the returned value.
    pub(crate) unsafe fn from_raw(client: Client, raw: *mut sys::PJRT_Buffer) -> Self {
        Self { client, raw }
    }

    /// Returns whether the buffer was created by `client`.
    pub(crate) fn belongs_to(&self, client: &Client) -> bool {
        std::sync::Arc::ptr_eq(&self.client.inner, &client.inner)
    }

    /// Returns whether the buffer was deleted (donated to an execution).
    ///
    /// # Errors
    ///
    /// Returns an error if the plugin fails to report it.
    pub fn is_deleted(&self) -> Result<bool> {
        let mut args = new_args!(sys::PJRT_Buffer_IsDeleted_Args);
        args.buffer = self.raw;
        // SAFETY: `args` is initialized and the buffer is alive.
        call!(self.client.inner.api, PJRT_Buffer_IsDeleted, &mut args)?;
        Ok(args.is_deleted)
    }

    /// Returns the element type.
    ///
    /// # Errors
    ///
    /// Returns an error if the plugin fails to report the type.
    pub fn element_type(&self) -> Result<ElementType> {
        let mut args = new_args!(sys::PJRT_Buffer_ElementType_Args);
        args.buffer = self.raw;
        // SAFETY: `args` is initialized and the buffer is alive.
        call!(self.client.inner.api, PJRT_Buffer_ElementType, &mut args)?;
        Ok(ElementType::from_raw(args.type_))
    }

    /// Returns the shape.
    ///
    /// # Errors
    ///
    /// Returns an error if the plugin fails to report the shape.
    pub fn dims(&self) -> Result<Vec<i64>> {
        let mut args = new_args!(sys::PJRT_Buffer_Dimensions_Args);
        args.buffer = self.raw;
        // SAFETY: `args` is initialized and the buffer is alive.
        call!(self.client.inner.api, PJRT_Buffer_Dimensions, &mut args)?;
        if args.num_dims == 0 {
            return Ok(Vec::new());
        }
        // SAFETY: The plugin returns `num_dims` sizes owned by the buffer.
        Ok(unsafe { std::slice::from_raw_parts(args.dims, args.num_dims) }.to_vec())
    }

    /// Copies the contents to the host as raw bytes in row-major order.
    ///
    /// # Errors
    ///
    /// Returns an error if the transfer fails.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let api = self.client.inner.api;
        // A first call without a destination returns the required size.
        let mut args = new_args!(sys::PJRT_Buffer_ToHostBuffer_Args);
        args.src = self.raw;
        // SAFETY: `args` is initialized and the buffer is alive.
        call!(api, PJRT_Buffer_ToHostBuffer, &mut args)?;

        let mut bytes = vec![0u8; args.dst_size];
        let mut args = new_args!(sys::PJRT_Buffer_ToHostBuffer_Args);
        args.src = self.raw;
        args.dst = bytes.as_mut_ptr().cast();
        args.dst_size = bytes.len();
        // SAFETY: `args` is initialized, the buffer is alive, and `bytes` is
        // large enough and outlives the transfer, which we wait for below.
        call!(api, PJRT_Buffer_ToHostBuffer, &mut args)?;
        // SAFETY: The event was just returned by this plugin.
        unsafe { await_event(api, args.event) }?;
        Ok(bytes)
    }

    /// Copies the contents to a host array.
    ///
    /// # Errors
    ///
    /// Returns an error if the element type has no ruxla dtype, or if the
    /// transfer fails.
    pub fn to_host_array(&self) -> Result<ruxla_ir::HostArray> {
        let ty = self.element_type()?;
        let dtype = ty
            .to_dtype()
            .ok_or_else(|| Error::HostBuffer(format!("unsupported element type {ty:?}")))?;
        let dims: Vec<usize> = self.dims()?.iter().map(|&d| d as usize).collect();
        ruxla_ir::HostArray::from_bytes(&self.to_bytes()?, dims, dtype)
            .map_err(|e| Error::HostBuffer(e.to_string()))
    }

    /// Copies the contents to the host as a vector of `T` in row-major order.
    ///
    /// # Errors
    ///
    /// Returns an error if `T` does not match the element type of the buffer,
    /// or if the transfer fails.
    pub fn to_vec<T: HostElement>(&self) -> Result<Vec<T>> {
        let ty = self.element_type()?;
        if ty != T::ELEMENT_TYPE {
            return Err(Error::HostBuffer(format!(
                "cannot read a buffer of {ty:?} as {:?}",
                T::ELEMENT_TYPE
            )));
        }
        let bytes = self.to_bytes()?;
        let elem_size = std::mem::size_of::<T>();
        Ok(bytes
            .chunks_exact(elem_size)
            // SAFETY: Each chunk has the size of `T`, and every bit pattern is
            // a valid `T` (`HostElement` contract). The read is unaligned
            // because `Vec<u8>` is only byte-aligned.
            .map(|chunk| unsafe { chunk.as_ptr().cast::<T>().read_unaligned() })
            .collect())
    }
}

impl fmt::Debug for Buffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Buffer")
            .field("element_type", &self.element_type().ok())
            .field("dims", &self.dims().ok())
            .finish_non_exhaustive()
    }
}
