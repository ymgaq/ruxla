//! XLA FFI: calling Rust functions from compiled programs.
//!
//! A program calls a handler with `stablehlo.custom_call @name(...)
//! {api_version = 4 : i32}`. The handler is registered with a plugin under
//! that name through the plugin's FFI extension
//! ([`Plugin::register_ffi_handler`]), and runs on the host with the device
//! buffers of the arguments and results.
//!
//! This is how ruxla runs operations that StableHLO has no operation for,
//! such as most of linear algebra. Handlers
//! are written with [`handle`], which takes care of XLA's metadata query and
//! of the execution stages.

use std::ffi::{CString, c_char};
use std::fmt;

use crate::api::new_args;
use crate::error::{Error, Result};
use crate::plugin::Plugin;
use crate::sys;

/// A typed XLA FFI handler (`XLA_FFI_Handler`).
pub type Handler = unsafe extern "C" fn(*mut sys::XLA_FFI_CallFrame) -> *mut sys::XLA_FFI_Error;

impl Plugin {
    /// Registers a handler for `stablehlo.custom_call @target_name` on
    /// `platform` (such as `"Host"` for CPUs or `"CUDA"`).
    ///
    /// # Errors
    ///
    /// Returns an error if the plugin has no FFI extension or rejects the
    /// handler.
    pub fn register_ffi_handler(
        self,
        target_name: &str,
        platform: &str,
        handler: Handler,
    ) -> Result<()> {
        let extension = self
            .api()
            .extension(sys::PJRT_Extension_Type::PJRT_Extension_Type_FFI)
            .ok_or(Error::MissingFunction("PJRT_FFI_Extension"))?;
        // SAFETY: An extension of type FFI is a `PJRT_FFI_Extension`.
        let ffi = unsafe { &*extension.cast::<sys::PJRT_FFI_Extension>() };
        let register = ffi
            .register_handler
            .ok_or(Error::MissingFunction("PJRT_FFI_Register_Handler"))?;
        let mut args = new_args!(sys::PJRT_FFI_Register_Handler_Args);
        args.target_name = target_name.as_ptr().cast::<c_char>();
        args.target_name_size = target_name.len();
        args.handler = handler as *mut std::ffi::c_void;
        args.platform_name = platform.as_ptr().cast::<c_char>();
        args.platform_name_size = platform.len();
        // SAFETY: `args` is initialized, and the names outlive the call (XLA
        // copies them).
        unsafe { self.api().check(register(&mut args)) }
    }
}

/// The element type of an FFI buffer, for the types handlers commonly use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FfiDataType {
    /// `f32`.
    F32,
    /// `f64`.
    F64,
    /// `i32`.
    I32,
    /// `c64` (`complex64`).
    C64,
    /// `c128` (`complex128`).
    C128,
    /// Any other type, with its raw `XLA_FFI_DataType` value.
    Other(u32),
}

impl FfiDataType {
    fn from_raw(raw: sys::XLA_FFI_DataType) -> Self {
        match raw {
            sys::XLA_FFI_DataType::XLA_FFI_DataType_F32 => Self::F32,
            sys::XLA_FFI_DataType::XLA_FFI_DataType_F64 => Self::F64,
            sys::XLA_FFI_DataType::XLA_FFI_DataType_S32 => Self::I32,
            sys::XLA_FFI_DataType::XLA_FFI_DataType_C64 => Self::C64,
            sys::XLA_FFI_DataType::XLA_FFI_DataType_C128 => Self::C128,
            other => Self::Other(other.0),
        }
    }
}

/// An argument or result buffer of an FFI call.
pub struct FfiBuffer {
    dtype: FfiDataType,
    raw_dtype: sys::XLA_FFI_DataType,
    data: *mut u8,
    dims: Vec<i64>,
}

impl FfiBuffer {
    /// Returns the element type.
    pub fn dtype(&self) -> FfiDataType {
        self.dtype
    }

    /// Returns the shape.
    pub fn dims(&self) -> &[i64] {
        &self.dims
    }

    fn len(&self) -> usize {
        self.dims.iter().product::<i64>() as usize
    }

    /// The bytes of the buffer, for the types of known size.
    fn byte_range(&self) -> Option<std::ops::Range<usize>> {
        let size = self.byte_len()?;
        let start = self.data as usize;
        (size > 0).then(|| start..start + size)
    }

    /// Views the elements as `T`s, in row-major order.
    ///
    /// # Errors
    ///
    /// Returns an error message if the buffer's type is not `T`.
    pub fn as_slice<T: FfiElement>(&self) -> std::result::Result<&[T], String> {
        if self.dtype != T::DTYPE {
            return Err(format!(
                "expected a {:?} buffer, got {:?}",
                T::DTYPE,
                self.dtype
            ));
        }
        // The data pointer may be null for empty buffers.
        if self.len() == 0 {
            return Ok(&[]);
        }
        // SAFETY: The buffer holds `len` elements of this type (XLA's, or
        // a host copy of a device buffer), which stay alive during the call;
        // `handle` checked that no result buffer overlaps it, so it is not
        // written.
        Ok(unsafe { std::slice::from_raw_parts(self.data.cast::<T>(), self.len()) })
    }

    /// Views the elements as mutable `T`s, in row-major order.
    ///
    /// # Errors
    ///
    /// Returns an error message if the buffer's type is not `T`.
    pub fn as_mut_slice<T: FfiElement>(&mut self) -> std::result::Result<&mut [T], String> {
        if self.dtype != T::DTYPE {
            return Err(format!(
                "expected a {:?} buffer, got {:?}",
                T::DTYPE,
                self.dtype
            ));
        }
        if self.len() == 0 {
            return Ok(&mut []);
        }
        // SAFETY: The result buffer holds `len` elements of this type that
        // only this handler uses during the call; `handle` checked that it
        // does not overlap another buffer, and `&mut self` makes the view
        // unique.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.data.cast::<T>(), self.len()) })
    }

    /// Views the elements as `f64`s, in row-major order.
    ///
    /// # Errors
    ///
    /// Returns an error message if the buffer is not `f64`.
    pub fn as_f64(&self) -> std::result::Result<&[f64], String> {
        self.as_slice()
    }

    /// Views the elements as mutable `f64`s, in row-major order.
    ///
    /// # Errors
    ///
    /// Returns an error message if the buffer is not `f64`.
    pub fn as_f64_mut(&mut self) -> std::result::Result<&mut [f64], String> {
        self.as_mut_slice()
    }

    /// The size of the buffer in bytes, if its element type is known.
    fn byte_len(&self) -> Option<usize> {
        Some(raw_element_size(self.raw_dtype)? * self.len())
    }

    /// The element type as ruxla's, for the types ruxla has.
    pub(crate) fn ir_dtype(&self) -> Option<ruxla_ir::DType> {
        use ruxla_ir::DType;
        use sys::XLA_FFI_DataType as T;
        Some(match self.raw_dtype {
            T::XLA_FFI_DataType_PRED => DType::Bool,
            T::XLA_FFI_DataType_S8 => DType::I8,
            T::XLA_FFI_DataType_S16 => DType::I16,
            T::XLA_FFI_DataType_S32 => DType::I32,
            T::XLA_FFI_DataType_S64 => DType::I64,
            T::XLA_FFI_DataType_U8 => DType::U8,
            T::XLA_FFI_DataType_U16 => DType::U16,
            T::XLA_FFI_DataType_U32 => DType::U32,
            T::XLA_FFI_DataType_U64 => DType::U64,
            T::XLA_FFI_DataType_F16 => DType::F16,
            T::XLA_FFI_DataType_BF16 => DType::BF16,
            T::XLA_FFI_DataType_F32 => DType::F32,
            T::XLA_FFI_DataType_F64 => DType::F64,
            T::XLA_FFI_DataType_C64 => DType::C64,
            T::XLA_FFI_DataType_C128 => DType::C128,
            _ => return None,
        })
    }

    /// The bytes of the buffer.
    pub(crate) fn bytes(&self) -> &[u8] {
        let len = self.byte_len().unwrap_or(0);
        if len == 0 {
            return &[];
        }
        // SAFETY: The buffer holds `len` bytes in (host) memory during the
        // call.
        unsafe { std::slice::from_raw_parts(self.data, len) }
    }

    /// The bytes of the buffer, mutably.
    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        let len = self.byte_len().unwrap_or(0);
        if len == 0 {
            return &mut [];
        }
        // SAFETY: The buffer holds `len` bytes in (host) memory during the
        // call, which only this call writes.
        unsafe { std::slice::from_raw_parts_mut(self.data, len) }
    }
}

/// The element types of [`FfiBuffer`] views.
pub trait FfiElement: Copy + sealed::Sealed + 'static {
    /// The FFI type of the elements.
    const DTYPE: FfiDataType;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for i32 {}
    impl Sealed for ruxla_kernels::c64 {}
    impl Sealed for ruxla_kernels::c128 {}
}

impl FfiElement for f32 {
    const DTYPE: FfiDataType = FfiDataType::F32;
}

impl FfiElement for f64 {
    const DTYPE: FfiDataType = FfiDataType::F64;
}

impl FfiElement for i32 {
    const DTYPE: FfiDataType = FfiDataType::I32;
}

// `Complex` is `#[repr(C)]`: the real part, then the imaginary part, as
// XLA lays out complex numbers.
impl FfiElement for ruxla_kernels::c64 {
    const DTYPE: FfiDataType = FfiDataType::C64;
}

impl FfiElement for ruxla_kernels::c128 {
    const DTYPE: FfiDataType = FfiDataType::C128;
}

/// The size in bytes of an element of an FFI type, for the array types.
fn raw_element_size(raw: sys::XLA_FFI_DataType) -> Option<usize> {
    use sys::XLA_FFI_DataType as D;
    Some(match raw {
        D::XLA_FFI_DataType_PRED | D::XLA_FFI_DataType_S8 | D::XLA_FFI_DataType_U8 => 1,
        D::XLA_FFI_DataType_S16
        | D::XLA_FFI_DataType_U16
        | D::XLA_FFI_DataType_F16
        | D::XLA_FFI_DataType_BF16 => 2,
        D::XLA_FFI_DataType_S32 | D::XLA_FFI_DataType_U32 | D::XLA_FFI_DataType_F32 => 4,
        D::XLA_FFI_DataType_S64
        | D::XLA_FFI_DataType_U64
        | D::XLA_FFI_DataType_F64
        | D::XLA_FFI_DataType_C64 => 8,
        D::XLA_FFI_DataType_C128 => 16,
        _ => return None,
    })
}

impl fmt::Debug for FfiBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FfiBuffer")
            .field("dtype", &self.dtype)
            .field("dims", &self.dims)
            .finish_non_exhaustive()
    }
}

/// Reads the buffers of an argument or result list, or returns an error if
/// an entry is not a buffer.
///
/// # Safety
///
/// `size`, `items`, and `is_buffer` must describe a list of entries that stay
/// alive during the call, where entry `i` is an `XLA_FFI_Buffer` pointer if
/// `is_buffer(i)`.
unsafe fn buffers(
    size: i64,
    items: *mut *mut std::ffi::c_void,
    is_buffer: impl Fn(usize) -> bool,
) -> std::result::Result<Vec<FfiBuffer>, String> {
    (0..size as usize)
        .map(|i| {
            if !is_buffer(i) {
                return Err(format!("entry {i} of an FFI call is not a buffer"));
            }
            // SAFETY: Guaranteed by the caller.
            let b = unsafe { &*(*items.add(i)).cast::<sys::XLA_FFI_Buffer>() };
            let dims = if b.rank == 0 {
                Vec::new()
            } else {
                // SAFETY: `dims` has `rank` entries.
                unsafe { std::slice::from_raw_parts(b.dims, b.rank as usize) }.to_vec()
            };
            Ok(FfiBuffer {
                dtype: FfiDataType::from_raw(b.dtype),
                raw_dtype: b.dtype,
                data: b.data.cast::<u8>(),
                dims,
            })
        })
        .collect()
}

/// Checks that no result buffer overlaps another buffer, which would make
/// the views of [`FfiBuffer`] alias.
fn check_no_overlap(args: &[FfiBuffer], rets: &[FfiBuffer]) -> std::result::Result<(), String> {
    for (i, r) in rets.iter().enumerate() {
        let Some(range) = r.byte_range() else {
            continue;
        };
        let others = args.iter().chain(rets.iter().take(i));
        for other in others.filter_map(FfiBuffer::byte_range) {
            if range.start < other.end && other.start < range.end {
                return Err(String::from(
                    "a result buffer of an FFI call overlaps another buffer; \
                     ruxla handlers do not support aliasing",
                ));
            }
        }
    }
    Ok(())
}

/// An attribute of an FFI call (`mhlo.backend_config` of the custom call).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum FfiAttr {
    /// A boolean.
    Bool(bool),
    /// An integer of any width.
    Int(i64),
    /// A float.
    Float(f64),
    /// A string.
    Str(String),
    /// An attribute of another kind (arrays and dictionaries).
    Other,
}

/// The attributes of an FFI call, by name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FfiAttrs {
    entries: Vec<(String, FfiAttr)>,
}

impl FfiAttrs {
    /// Returns the attribute named `name`.
    pub fn get(&self, name: &str) -> Option<&FfiAttr> {
        self.entries.iter().find(|(n, _)| n == name).map(|(_, a)| a)
    }

    /// Returns a boolean attribute (an integer is true if nonzero).
    ///
    /// # Errors
    ///
    /// Returns an error message if the attribute is missing or not a
    /// boolean or an integer.
    pub fn bool(&self, name: &str) -> std::result::Result<bool, String> {
        match self.get(name) {
            Some(FfiAttr::Bool(b)) => Ok(*b),
            Some(FfiAttr::Int(i)) => Ok(*i != 0),
            Some(other) => Err(format!("attribute `{name}` is not a boolean: {other:?}")),
            None => Err(format!("missing attribute `{name}`")),
        }
    }

    /// Returns an integer attribute.
    ///
    /// # Errors
    ///
    /// Returns an error message if the attribute is missing or not an
    /// integer.
    pub fn int(&self, name: &str) -> std::result::Result<i64, String> {
        match self.get(name) {
            Some(FfiAttr::Int(i)) => Ok(*i),
            Some(FfiAttr::Bool(b)) => Ok(i64::from(*b)),
            Some(other) => Err(format!("attribute `{name}` is not an integer: {other:?}")),
            None => Err(format!("missing attribute `{name}`")),
        }
    }
}

/// Reads a scalar attribute.
///
/// # Safety
///
/// `scalar` must point to a valid `XLA_FFI_Scalar` whose value has its
/// type.
unsafe fn scalar_attr(scalar: *const sys::XLA_FFI_Scalar) -> FfiAttr {
    use sys::XLA_FFI_DataType as D;
    // SAFETY: Guaranteed by the caller.
    let s = unsafe { &*scalar };
    let p = s.value;
    // SAFETY: The value has the scalar's type.
    unsafe {
        match s.dtype {
            D::XLA_FFI_DataType_PRED => FfiAttr::Bool(*p.cast::<u8>() != 0),
            D::XLA_FFI_DataType_S8 => FfiAttr::Int(i64::from(*p.cast::<i8>())),
            D::XLA_FFI_DataType_S16 => FfiAttr::Int(i64::from(*p.cast::<i16>())),
            D::XLA_FFI_DataType_S32 => FfiAttr::Int(i64::from(*p.cast::<i32>())),
            D::XLA_FFI_DataType_S64 => FfiAttr::Int(*p.cast::<i64>()),
            D::XLA_FFI_DataType_U8 => FfiAttr::Int(i64::from(*p.cast::<u8>())),
            D::XLA_FFI_DataType_U16 => FfiAttr::Int(i64::from(*p.cast::<u16>())),
            D::XLA_FFI_DataType_U32 => FfiAttr::Int(i64::from(*p.cast::<u32>())),
            D::XLA_FFI_DataType_U64 => FfiAttr::Int(*p.cast::<u64>() as i64),
            D::XLA_FFI_DataType_F32 => FfiAttr::Float(f64::from(*p.cast::<f32>())),
            D::XLA_FFI_DataType_F64 => FfiAttr::Float(*p.cast::<f64>()),
            _ => FfiAttr::Other,
        }
    }
}

/// Reads the attributes of a call.
///
/// # Safety
///
/// `attrs` must be the attributes of a call frame XLA passed.
unsafe fn read_attrs(attrs: &sys::XLA_FFI_Attrs) -> FfiAttrs {
    let entries = (0..attrs.size.max(0) as usize)
        .map(|i| {
            // SAFETY: The lists have `size` valid entries.
            unsafe {
                let name = &**attrs.names.add(i);
                let name = if name.len == 0 {
                    String::new()
                } else {
                    String::from_utf8_lossy(std::slice::from_raw_parts(
                        name.ptr.cast::<u8>(),
                        name.len,
                    ))
                    .into_owned()
                };
                let value = *attrs.attrs.add(i);
                let attr = match *attrs.types.add(i) {
                    sys::XLA_FFI_AttrType::XLA_FFI_AttrType_SCALAR => {
                        scalar_attr(value.cast::<sys::XLA_FFI_Scalar>())
                    }
                    sys::XLA_FFI_AttrType::XLA_FFI_AttrType_STRING => {
                        let span = &*value.cast::<sys::XLA_FFI_ByteSpan>();
                        let bytes = if span.len == 0 {
                            &[][..]
                        } else {
                            std::slice::from_raw_parts(span.ptr.cast::<u8>(), span.len)
                        };
                        FfiAttr::Str(String::from_utf8_lossy(bytes).into_owned())
                    }
                    _ => FfiAttr::Other,
                };
                (name, attr)
            }
        })
        .collect();
    FfiAttrs { entries }
}

/// Where the buffers of an FFI call live.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Memory {
    /// Host memory (handlers registered for `"Host"`).
    Host,
    /// The memory of a CUDA device (handlers registered for `"CUDA"`): the
    /// buffers are copied to the host before the body runs and the results
    /// back after it, on the call's stream.
    Cuda,
}

/// The body of a handler: the attributes, the arguments, and the results.
pub type Body<'a> =
    dyn FnOnce(&FfiAttrs, &[FfiBuffer], &mut [FfiBuffer]) -> std::result::Result<(), String> + 'a;

/// Runs `body`, turning panics into errors.
fn catch_panics(
    body: Box<Body<'_>>,
    attrs: &FfiAttrs,
    args: &[FfiBuffer],
    rets: &mut [FfiBuffer],
) -> std::result::Result<(), String> {
    // A panic must not unwind into XLA through the `extern "C"` handler,
    // which would abort the process.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(attrs, args, rets)))
        .unwrap_or_else(|panic| {
            let message = panic
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| String::from("unknown panic"));
            Err(format!("the FFI handler panicked: {message}"))
        })
}

/// Reads the buffers and attributes of a call and runs `body`.
///
/// # Safety
///
/// `frame` must be the call frame XLA passed to the handler, in the
/// execution stage, with buffers in `memory`.
unsafe fn run(
    frame: &sys::XLA_FFI_CallFrame,
    memory: Memory,
    body: Box<Body<'_>>,
) -> std::result::Result<(), String> {
    let (args, rets) = (&frame.args, &frame.rets);
    // SAFETY: The argument list and its types are valid during the call.
    let args = unsafe {
        buffers(args.size, args.args, |i| {
            *args.types.add(i) == sys::XLA_FFI_ArgType::XLA_FFI_ArgType_BUFFER
        })
    }?;
    // SAFETY: The result list and its types are valid during the call.
    let mut rets = unsafe {
        buffers(rets.size, rets.rets, |i| {
            *rets.types.add(i) == sys::XLA_FFI_RetType::XLA_FFI_RetType_BUFFER
        })
    }?;
    check_no_overlap(&args, &rets)?;
    // SAFETY: The attributes are valid during the call.
    let attrs = unsafe { read_attrs(&frame.attrs) };
    match memory {
        Memory::Host => catch_panics(body, &attrs, &args, &mut rets),
        // SAFETY: The buffers are device buffers of this call, whose stream
        // the frame gives.
        Memory::Cuda => unsafe {
            crate::cuda::on_host(frame, &args, &mut rets, |a, r| {
                catch_panics(body, &attrs, a, r)
            })
        },
    }
}

/// Runs the body of an FFI handler.
///
/// Answers XLA's metadata query (the FFI API version this crate was built
/// against), does nothing in the stages before execution, and calls `body`
/// with the argument and result buffers when the program runs. An error
/// returned by `body`, or a panic in it, fails the execution with its
/// message, as do arguments or results that are not buffers or that alias.
///
/// # Safety
///
/// `call_frame` must be the pointer XLA passed to the handler, registered
/// for the host.
///
/// # Examples
///
/// ```no_run
/// use ruxla_pjrt::ffi;
///
/// unsafe extern "C" fn double(frame: *mut ruxla_pjrt::sys::XLA_FFI_CallFrame) -> *mut ruxla_pjrt::sys::XLA_FFI_Error {
///     // SAFETY: XLA passes a valid call frame.
///     unsafe {
///         ffi::handle(frame, |args, rets| {
///             let x = args[0].as_f64()?;
///             let y = rets[0].as_f64_mut()?;
///             for (y, x) in y.iter_mut().zip(x) {
///                 *y = 2.0 * x;
///             }
///             Ok(())
///         })
///     }
/// }
/// ```
pub unsafe fn handle(
    call_frame: *mut sys::XLA_FFI_CallFrame,
    body: impl FnOnce(&[FfiBuffer], &mut [FfiBuffer]) -> std::result::Result<(), String>,
) -> *mut sys::XLA_FFI_Error {
    // SAFETY: Guaranteed by the caller.
    unsafe {
        handle_with(call_frame, Memory::Host, move |_, args, rets| {
            body(args, rets)
        })
    }
}

/// [`handle`] with the call's attributes, for buffers in `memory`.
///
/// With [`Memory::Cuda`], the body sees host copies of the device buffers,
/// so the same body serves handlers registered for the host and for CUDA
/// devices (at the cost of the copies and of a synchronization).
///
/// # Safety
///
/// `call_frame` must be the pointer XLA passed to the handler, whose
/// buffers are in `memory`.
pub unsafe fn handle_with(
    call_frame: *mut sys::XLA_FFI_CallFrame,
    memory: Memory,
    body: impl FnOnce(&FfiAttrs, &[FfiBuffer], &mut [FfiBuffer]) -> std::result::Result<(), String>,
) -> *mut sys::XLA_FFI_Error {
    // SAFETY: Guaranteed by the caller.
    let frame = unsafe { &mut *call_frame };
    // SAFETY: XLA passed this frame.
    if unsafe { answered_before_execution(frame) } {
        return std::ptr::null_mut();
    }
    // SAFETY: XLA passed this frame, in the execution stage.
    let result = unsafe { run(frame, memory, Box::new(body)) };
    // SAFETY: XLA passed this frame.
    unsafe { report(frame, result) }
}

/// A handler for buffers in the memory of a CUDA device that computes on the
/// device (`cuSOLVER`): `body` gets the device buffers and the call's
/// stream, on which it enqueues its work. A result may alias an argument
/// (the same buffer), which `body` handles. Otherwise as [`handle_with`].
///
/// # Safety
///
/// `call_frame` must be the pointer XLA passed to a handler registered for
/// CUDA.
pub(crate) unsafe fn handle_on_device(
    call_frame: *mut sys::XLA_FFI_CallFrame,
    body: impl FnOnce(
        &FfiAttrs,
        &[FfiBuffer],
        &mut [FfiBuffer],
        &crate::cuda::Device,
    ) -> std::result::Result<(), String>,
) -> *mut sys::XLA_FFI_Error {
    // SAFETY: Guaranteed by the caller.
    let frame = unsafe { &mut *call_frame };
    // SAFETY: XLA passed this frame.
    if unsafe { answered_before_execution(frame) } {
        return std::ptr::null_mut();
    }
    let result = (|| {
        let (args, rets) = (&frame.args, &frame.rets);
        // SAFETY: The argument list and its types are valid during the call.
        let args = unsafe {
            buffers(args.size, args.args, |i| {
                *args.types.add(i) == sys::XLA_FFI_ArgType::XLA_FFI_ArgType_BUFFER
            })
        }?;
        // SAFETY: The result list and its types are valid during the call.
        let mut rets = unsafe {
            buffers(rets.size, rets.rets, |i| {
                *rets.types.add(i) == sys::XLA_FFI_RetType::XLA_FFI_RetType_BUFFER
            })
        }?;
        // SAFETY: The attributes are valid during the call.
        let attrs = unsafe { read_attrs(&frame.attrs) };
        // SAFETY: The handler is registered for CUDA, so this is a call on
        // a CUDA device.
        unsafe {
            crate::cuda::on_device(frame, |device| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    body(&attrs, &args, &mut rets, device)
                }))
                .unwrap_or_else(|_| Err(String::from("the FFI handler panicked")))
            })
        }
    })();
    // SAFETY: XLA passed this frame.
    unsafe { report(frame, result) }
}

/// Answers XLA's metadata query and the stages before execution: true if
/// the handler has nothing more to do.
///
/// # Safety
///
/// `frame` must be a call frame XLA passed to a handler.
unsafe fn answered_before_execution(frame: &mut sys::XLA_FFI_CallFrame) -> bool {
    // XLA first calls the handler with a metadata extension to learn which
    // version of the FFI API it was built against.
    let mut ext = frame.extension_start;
    while !ext.is_null() {
        // SAFETY: Extensions form a linked list of valid structs.
        let base = unsafe { &*ext };
        if base.type_ == sys::XLA_FFI_InternalExtension_Type::XLA_FFI_Extension_Metadata {
            // SAFETY: An extension of this type is a metadata extension.
            let metadata =
                unsafe { &mut *(*ext.cast::<sys::XLA_FFI_Metadata_Extension>()).metadata };
            // Report the older of the version this crate was built against
            // and the plugin's: XLA silently drops handlers that claim a
            // newer version than its own (the CPU plugin ruxla uses has 0.3),
            // and handlers only use parts of the API that 0.3 already had.
            let ours = (sys::XLA_FFI_API_MAJOR as i32, sys::XLA_FFI_API_MINOR as i32);
            let version = if frame.api.is_null() {
                ours
            } else {
                // SAFETY: `api` is XLA's FFI table for this call.
                let v = unsafe { &(*frame.api).api_version };
                ours.min((v.major_version, v.minor_version))
            };
            metadata.api_version.major_version = version.0;
            metadata.api_version.minor_version = version.1;
            // No traits: in particular, the handlers are not compatible with
            // CUDA graphs (the device copies synchronize the stream).
            metadata.traits = 0;
            return true;
        }
        ext = base.next;
    }

    frame.stage != sys::XLA_FFI_ExecutionStage::XLA_FFI_ExecutionStage_EXECUTE
}

/// The error of a handler's result for XLA (null for success).
///
/// # Safety
///
/// `frame` must be a call frame XLA passed to a handler.
unsafe fn report(
    frame: &sys::XLA_FFI_CallFrame,
    result: std::result::Result<(), String>,
) -> *mut sys::XLA_FFI_Error {
    match result {
        Ok(()) => std::ptr::null_mut(),
        Err(message) => {
            // XLA always passes its API table; without it, the error cannot
            // be reported, and returning success would hide wrong results.
            // SAFETY: A non-null `api` is XLA's FFI table for this call.
            let Some(create) = (unsafe { frame.api.as_ref() }).and_then(|a| a.XLA_FFI_Error_Create)
            else {
                eprintln!("ruxla: cannot report an FFI error: {message}");
                std::process::abort();
            };
            let message = CString::new(message).unwrap_or_default();
            let mut args = new_args!(sys::XLA_FFI_Error_Create_Args);
            args.message = message.as_ptr();
            args.errc = sys::XLA_FFI_Error_Code::XLA_FFI_Error_Code_INTERNAL;
            // SAFETY: `args` is initialized; XLA copies the message.
            unsafe { create(&mut args) }
        }
    }
}

impl FfiBuffer {
    /// A buffer with the type and shape of `self` at `data`.
    pub(crate) fn with_data(&self, data: *mut u8) -> FfiBuffer {
        FfiBuffer {
            dtype: self.dtype,
            raw_dtype: self.raw_dtype,
            data,
            dims: self.dims.clone(),
        }
    }

    /// The address of the data (a device address for device buffers).
    pub(crate) fn data(&self) -> *mut u8 {
        self.data
    }

    /// The size in bytes, if the element type has a known size.
    pub(crate) fn size_in_bytes(&self) -> Option<usize> {
        self.byte_len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer(data: &mut [f64], offset: usize, len: usize) -> FfiBuffer {
        FfiBuffer {
            dtype: FfiDataType::F64,
            raw_dtype: sys::XLA_FFI_DataType::XLA_FFI_DataType_F64,
            data: data[offset..].as_mut_ptr().cast(),
            dims: vec![len as i64],
        }
    }

    #[test]
    fn overlapping_results_are_rejected() {
        let mut data = [0.0; 8];
        let a = buffer(&mut data, 0, 4);
        let disjoint = buffer(&mut data, 4, 4);
        let overlapping = buffer(&mut data, 2, 4);
        let empty = buffer(&mut data, 0, 0);
        assert!(check_no_overlap(std::slice::from_ref(&a), &[disjoint]).is_ok());
        assert!(check_no_overlap(&[], &[empty]).is_ok());
        assert!(check_no_overlap(std::slice::from_ref(&a), &[overlapping]).is_err());
        let (r1, r2) = (buffer(&mut data, 0, 4), buffer(&mut data, 3, 2));
        assert!(check_no_overlap(&[], &[r1, r2]).is_err());
    }

    #[test]
    fn typed_views() {
        let mut data = [1.0f64, 2.0];
        let b = buffer(&mut data, 0, 2);
        assert_eq!(b.as_slice::<f64>().unwrap(), [1.0, 2.0]);
        assert!(b.as_slice::<f32>().is_err());
        assert_eq!(b.size_in_bytes(), Some(16));
    }
}
