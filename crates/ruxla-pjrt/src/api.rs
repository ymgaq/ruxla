//! A thin layer over the raw `PJRT_Api` function table.

use std::mem::{offset_of, size_of};

use crate::error::{Error, ErrorCode, Result};
use crate::sys;

/// Creates a zeroed argument struct with `struct_size` set.
///
/// Every argument struct of the PJRT C API starts with `struct_size`, which
/// tells the plugin which version of the struct the caller was built against.
/// All other fields are plain pointers, integers, and optional function
/// pointers, for which all-zero bytes are a valid value (null, zero, or
/// `None`).
macro_rules! new_args {
    ($ty:ty) => {{
        // SAFETY: PJRT argument structs consist of raw pointers, integers,
        // `bool`s, and `Option<fn>`s, all of which are valid when zeroed.
        let mut args: $ty = unsafe { ::std::mem::zeroed() };
        args.struct_size = ::std::mem::size_of::<$ty>();
        args
    }};
}
pub(crate) use new_args;

/// Calls a function of the PJRT C API and converts its error into [`Error`].
///
/// Expands to an expression of type `Result<()>`. The caller must uphold the
/// safety requirements of the called function, which are those of the C API:
/// the argument struct must be initialized with [`new_args!`] and all handles
/// in it must be alive.
macro_rules! call {
    ($api:expr, $name:ident, $args:expr) => {{
        let api: $crate::api::Api = $api;
        match api.function(
            ::std::mem::offset_of!($crate::sys::PJRT_Api, $name),
            stringify!($name),
            |raw| raw.$name,
        ) {
            // SAFETY: Guaranteed by the caller of `call!`.
            Ok(f) => unsafe { api.check(f($args)) },
            Err(e) => Err(e),
        }
    }};
}
pub(crate) use call;

/// A handle to the function table of a loaded plugin.
///
/// Plugins are never unloaded, so the table lives for the rest of the process.
#[derive(Clone, Copy)]
pub(crate) struct Api(&'static sys::PJRT_Api);

// SAFETY: The function table is immutable after `GetPjrtApi` returns, and the
// C API requires its functions to be callable from any thread.
unsafe impl Send for Api {}
// SAFETY: See above.
unsafe impl Sync for Api {}

impl Api {
    /// Wraps a function table returned by `GetPjrtApi`.
    pub(crate) fn new(raw: &'static sys::PJRT_Api) -> Self {
        Self(raw)
    }

    /// The address of the function table, which identifies the plugin.
    pub(crate) fn addr(self) -> usize {
        std::ptr::from_ref(self.0).addr()
    }

    /// Returns the plugin's extension of the given type, if it has one.
    pub(crate) fn extension(
        self,
        ty: sys::PJRT_Extension_Type,
    ) -> Option<*const sys::PJRT_Extension_Base> {
        let mut ext = self.0.extension_start.cast_const();
        while !ext.is_null() {
            // SAFETY: Extensions form a linked list of valid structs that
            // live as long as the plugin.
            let base = unsafe { &*ext };
            if base.type_ == ty {
                return Some(ext);
            }
            ext = base.next;
        }
        None
    }

    /// Returns the version of the PJRT C API the plugin implements.
    pub(crate) fn version(self) -> (i32, i32) {
        let v = &self.0.pjrt_api_version;
        (v.major_version, v.minor_version)
    }

    /// Returns a function of the table if the plugin provides it.
    ///
    /// `offset` is the offset of the field in `PJRT_Api`. A plugin built
    /// against an older header has a shorter table, in which case the field
    /// lies beyond `struct_size` and does not exist.
    /// The field is read through `field` only after checking that it exists.
    pub(crate) fn function<F>(
        self,
        offset: usize,
        name: &'static str,
        field: impl FnOnce(&sys::PJRT_Api) -> Option<F>,
    ) -> Result<F> {
        if offset + size_of::<Option<F>>() > self.0.struct_size {
            return Err(Error::MissingFunction(name));
        }
        field(self.0).ok_or(Error::MissingFunction(name))
    }

    /// Converts an error returned by a PJRT function, destroying it.
    ///
    /// # Safety
    ///
    /// `error` must be null or an error returned by this plugin that has not
    /// been destroyed.
    pub(crate) unsafe fn check(self, error: *mut sys::PJRT_Error) -> Result<()> {
        if error.is_null() {
            return Ok(());
        }
        // SAFETY: `error` is a live error of this plugin (caller's contract).
        let (code, message) = unsafe { (self.error_code(error), self.error_message(error)) };
        let mut args = new_args!(sys::PJRT_Error_Destroy_Args);
        args.error = error;
        if let Ok(destroy) = self.function(
            offset_of!(sys::PJRT_Api, PJRT_Error_Destroy),
            "PJRT_Error_Destroy",
            |raw| raw.PJRT_Error_Destroy,
        ) {
            // SAFETY: `error` is live and is not used after this call.
            unsafe { destroy(&mut args) };
        }
        Err(Error::Pjrt { code, message })
    }

    /// # Safety
    ///
    /// `error` must be a live error of this plugin.
    unsafe fn error_code(self, error: *mut sys::PJRT_Error) -> ErrorCode {
        let mut args = new_args!(sys::PJRT_Error_GetCode_Args);
        args.error = error;
        let Ok(get_code) = self.function(
            offset_of!(sys::PJRT_Api, PJRT_Error_GetCode),
            "PJRT_Error_GetCode",
            |raw| raw.PJRT_Error_GetCode,
        ) else {
            return ErrorCode::Unknown;
        };
        // SAFETY: `error` is live (caller's contract). `PJRT_Error_GetCode`
        // returns an error only for invalid arguments, which we ignore.
        let failed = unsafe { get_code(&mut args) };
        if failed.is_null() {
            ErrorCode::from_raw(args.code.0)
        } else {
            ErrorCode::Unknown
        }
    }

    /// # Safety
    ///
    /// `error` must be a live error of this plugin.
    unsafe fn error_message(self, error: *mut sys::PJRT_Error) -> String {
        let mut args = new_args!(sys::PJRT_Error_Message_Args);
        args.error = error;
        let Ok(message) = self.function(
            offset_of!(sys::PJRT_Api, PJRT_Error_Message),
            "PJRT_Error_Message",
            |raw| raw.PJRT_Error_Message,
        ) else {
            return String::from("(no message)");
        };
        // SAFETY: `error` is live (caller's contract). The message is owned by
        // the error and stays valid until it is destroyed, which happens
        // after we copy it.
        unsafe {
            message(&mut args);
            string_from_raw(args.message, args.message_size)
        }
    }
}

/// Copies a string that PJRT returned as a pointer and a length.
///
/// # Safety
///
/// `ptr` must be null or point to `len` readable bytes.
pub(crate) unsafe fn string_from_raw(ptr: *const std::ffi::c_char, len: usize) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: `ptr` points to `len` readable bytes (caller's contract).
    let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) };
    String::from_utf8_lossy(bytes).into_owned()
}
