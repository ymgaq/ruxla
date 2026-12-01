//! Clients and devices.

use std::ffi::c_char;
use std::fmt;
use std::sync::Arc;

use crate::api::{Api, call, new_args, string_from_raw};
use crate::buffer::{Buffer, HostElement};
use crate::compile_options::CompileOptions;
use crate::error::{Error, Result};
use crate::executable::LoadedExecutable;
use crate::sys;

/// A client of one platform (CPU, CUDA, ...).
///
/// A client owns the devices of its platform, compiles programs, and creates
/// buffers. It is reference-counted, so clones are cheap and refer to the
/// same client.
#[derive(Clone)]
pub struct Client {
    pub(crate) inner: Arc<ClientInner>,
}

pub(crate) struct ClientInner {
    pub(crate) api: Api,
    pub(crate) raw: *mut sys::PJRT_Client,
}

// SAFETY: PJRT clients are thread-safe; the C API allows calling any client
// function from any thread.
unsafe impl Send for ClientInner {}
// SAFETY: See above.
unsafe impl Sync for ClientInner {}

impl Drop for ClientInner {
    fn drop(&mut self) {
        let mut args = new_args!(sys::PJRT_Client_Destroy_Args);
        args.client = self.raw;
        // SAFETY: `raw` is a live client, and nothing refers to it any more:
        // devices, buffers, and executables hold a reference to `ClientInner`.
        // Errors cannot be reported from `drop`.
        let _ = call!(self.api, PJRT_Client_Destroy, &mut args);
    }
}

impl Client {
    pub(crate) fn new(api: Api, options: &[ClientOption<'_>]) -> Result<Self> {
        let raw_options: Vec<sys::PJRT_NamedValue> =
            options.iter().copied().map(ClientOption::to_raw).collect();
        let mut args = new_args!(sys::PJRT_Client_Create_Args);
        args.create_options = raw_options.as_ptr();
        args.num_options = raw_options.len();
        // SAFETY: `args` is initialized, and the options borrow from `options`,
        // which outlives the call.
        call!(api, PJRT_Client_Create, &mut args)?;
        Ok(Self {
            inner: Arc::new(ClientInner {
                api,
                raw: args.client,
            }),
        })
    }

    fn api(&self) -> Api {
        self.inner.api
    }

    /// Returns the name of the platform, such as `"cpu"` or `"cuda"`.
    ///
    /// # Errors
    ///
    /// Returns an error if the plugin fails to report the name.
    pub fn platform_name(&self) -> Result<String> {
        let mut args = new_args!(sys::PJRT_Client_PlatformName_Args);
        args.client = self.inner.raw;
        // SAFETY: `args` is initialized and the client is alive.
        call!(self.api(), PJRT_Client_PlatformName, &mut args)?;
        // SAFETY: The name is owned by the client, which is alive.
        Ok(unsafe { string_from_raw(args.platform_name, args.platform_name_size) })
    }

    /// Returns the devices this client can use.
    ///
    /// # Errors
    ///
    /// Returns an error if the plugin fails to list the devices.
    pub fn devices(&self) -> Result<Vec<Device>> {
        let mut args = new_args!(sys::PJRT_Client_AddressableDevices_Args);
        args.client = self.inner.raw;
        // SAFETY: `args` is initialized and the client is alive.
        call!(self.api(), PJRT_Client_AddressableDevices, &mut args)?;
        if args.num_addressable_devices == 0 {
            return Ok(Vec::new());
        }
        // SAFETY: The plugin returns an array of `num_addressable_devices`
        // device pointers owned by the client.
        let raw = unsafe {
            std::slice::from_raw_parts(args.addressable_devices, args.num_addressable_devices)
        };
        Ok(raw
            .iter()
            .map(|&raw| Device {
                client: self.clone(),
                raw,
            })
            .collect())
    }

    /// Compiles a StableHLO program in the MLIR text format.
    ///
    /// The program must have a public function named `main`, which becomes
    /// the entry point of the executable.
    ///
    /// # Errors
    ///
    /// Returns an error if the program cannot be parsed or compiled.
    pub fn compile(&self, mlir: &str) -> Result<LoadedExecutable> {
        self.compile_with_options(mlir, &CompileOptions::new())
    }

    /// Compiles a StableHLO program with the given options.
    ///
    /// # Errors
    ///
    /// Returns an error if the program cannot be parsed or compiled.
    pub fn compile_with_options(
        &self,
        mlir: &str,
        options: &CompileOptions,
    ) -> Result<LoadedExecutable> {
        const FORMAT: &str = "mlir";
        let compile_options = options.encode();
        let mut program = new_args!(sys::PJRT_Program);
        // The C API takes `char*`, but does not modify the code.
        program.code = mlir.as_ptr().cast::<c_char>().cast_mut();
        program.code_size = mlir.len();
        program.format = FORMAT.as_ptr().cast::<c_char>();
        program.format_size = FORMAT.len();

        let mut args = new_args!(sys::PJRT_Client_Compile_Args);
        args.client = self.inner.raw;
        args.program = &program;
        args.compile_options = compile_options.as_ptr().cast::<c_char>();
        args.compile_options_size = compile_options.len();
        // SAFETY: `args` is initialized, the client is alive, and the program
        // and options outlive the call.
        call!(self.api(), PJRT_Client_Compile, &mut args)?;
        // SAFETY: `executable` was just created by this client.
        unsafe { LoadedExecutable::from_raw(self.clone(), args.executable) }
    }

    /// Copies host data to a new buffer on the first device.
    ///
    /// `dims` is the shape of the buffer in row-major order. Its product must
    /// equal `data.len()`.
    ///
    /// # Errors
    ///
    /// Returns an error if the shape does not match the data, if the client
    /// has no device, or if the transfer fails.
    pub fn buffer_from_host<T: HostElement>(&self, data: &[T], dims: &[i64]) -> Result<Buffer> {
        let device = self
            .devices()?
            .into_iter()
            .next()
            .ok_or_else(|| Error::HostBuffer(String::from("the client has no device")))?;
        self.buffer_from_host_bytes(as_bytes(data), T::ELEMENT_TYPE, dims, &device)
    }

    /// Copies a host array to a new buffer on the first device.
    ///
    /// # Errors
    ///
    /// Returns an error if the client has no device or the transfer fails.
    pub fn buffer_from_host_array(&self, array: &ruxla_ir::HostArray) -> Result<Buffer> {
        let device = self
            .devices()?
            .into_iter()
            .next()
            .ok_or_else(|| Error::HostBuffer(String::from("the client has no device")))?;
        let dims: Vec<i64> = array.shape().iter().map(|&d| d as i64).collect();
        self.buffer_from_host_bytes(
            &array.to_bytes(),
            crate::ElementType::from_dtype(array.dtype()),
            &dims,
            &device,
        )
    }

    /// Copies raw host bytes to a new buffer on `device`.
    ///
    /// `bytes` holds the elements in row-major order and native byte order.
    ///
    /// # Errors
    ///
    /// Returns an error if the size of `bytes` does not match `ty` and `dims`,
    /// if `device` belongs to another client, or if the transfer fails.
    pub fn buffer_from_host_bytes(
        &self,
        bytes: &[u8],
        ty: crate::ElementType,
        dims: &[i64],
        device: &Device,
    ) -> Result<Buffer> {
        if !Arc::ptr_eq(&device.client.inner, &self.inner) {
            return Err(Error::HostBuffer(String::from(
                "the device belongs to another client",
            )));
        }
        let elem_size = ty
            .size_in_bytes()
            .ok_or_else(|| Error::HostBuffer(format!("unsupported element type {ty:?}")))?;
        let num_elements = dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?));
        if num_elements.and_then(|n| n.checked_mul(elem_size)) != Some(bytes.len()) {
            return Err(Error::HostBuffer(format!(
                "{} bytes do not match shape {dims:?} of {ty:?}",
                bytes.len()
            )));
        }

        let mut args = new_args!(sys::PJRT_Client_BufferFromHostBuffer_Args);
        args.client = self.inner.raw;
        args.data = bytes.as_ptr().cast();
        args.type_ = ty.to_raw();
        args.dims = dims.as_ptr();
        args.num_dims = dims.len();
        // Copy the data during the call, so that `bytes` may be dropped as
        // soon as this function returns.
        args.host_buffer_semantics =
            sys::PJRT_HostBufferSemantics::PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
        args.device = device.raw;
        // SAFETY: `args` is initialized, the client and device are alive, and
        // `bytes` and `dims` outlive the call and match each other.
        call!(self.api(), PJRT_Client_BufferFromHostBuffer, &mut args)?;
        // SAFETY: The buffer was just created by this client.
        let buffer = unsafe { Buffer::from_raw(self.clone(), args.buffer) };
        // SAFETY: The event (if any) was just returned by this plugin.
        unsafe { await_event(self.api(), args.done_with_host_buffer) }?;
        Ok(buffer)
    }
}

impl fmt::Debug for Client {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Client")
            .field("platform", &self.platform_name().unwrap_or_default())
            .finish_non_exhaustive()
    }
}

/// A device of a [`Client`].
#[derive(Clone)]
pub struct Device {
    client: Client,
    raw: *mut sys::PJRT_Device,
}

// SAFETY: Device handles are owned by the client and may be used from any
// thread, like the client itself.
unsafe impl Send for Device {}
// SAFETY: See above.
unsafe impl Sync for Device {}

impl Device {
    /// Returns the kind of the device, such as `"cpu"` or
    /// `"NVIDIA GeForce RTX 5090"`.
    ///
    /// # Errors
    ///
    /// Returns an error if the plugin fails to describe the device.
    pub fn kind(&self) -> Result<String> {
        let api = self.client.api();
        let mut desc = new_args!(sys::PJRT_Device_GetDescription_Args);
        desc.device = self.raw;
        // SAFETY: `desc` is initialized and the device is alive.
        call!(api, PJRT_Device_GetDescription, &mut desc)?;
        let mut args = new_args!(sys::PJRT_DeviceDescription_Kind_Args);
        args.device_description = desc.device_description;
        // SAFETY: The description is owned by the device, which is alive.
        call!(api, PJRT_DeviceDescription_Kind, &mut args)?;
        // SAFETY: The kind is owned by the description.
        Ok(unsafe { string_from_raw(args.device_kind, args.device_kind_size) })
    }
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device")
            .field("kind", &self.kind().unwrap_or_default())
            .finish_non_exhaustive()
    }
}

/// An option passed to [`Plugin::client_with_options`](crate::Plugin::client_with_options).
#[derive(Clone, Copy, Debug)]
pub struct ClientOption<'a> {
    name: &'a str,
    value: OptionValue<'a>,
}

#[derive(Clone, Copy, Debug)]
enum OptionValue<'a> {
    String(&'a str),
    Int64(i64),
    Int64List(&'a [i64]),
    Float(f32),
    Bool(bool),
}

impl<'a> ClientOption<'a> {
    /// Creates a string option.
    pub fn string(name: &'a str, value: &'a str) -> Self {
        Self {
            name,
            value: OptionValue::String(value),
        }
    }

    /// Creates an integer option.
    pub fn int64(name: &'a str, value: i64) -> Self {
        Self {
            name,
            value: OptionValue::Int64(value),
        }
    }

    /// Creates an integer list option.
    pub fn int64_list(name: &'a str, value: &'a [i64]) -> Self {
        Self {
            name,
            value: OptionValue::Int64List(value),
        }
    }

    /// Creates a floating point option.
    pub fn float(name: &'a str, value: f32) -> Self {
        Self {
            name,
            value: OptionValue::Float(value),
        }
    }

    /// Creates a boolean option.
    pub fn bool(name: &'a str, value: bool) -> Self {
        Self {
            name,
            value: OptionValue::Bool(value),
        }
    }

    /// Converts the option to the C representation, which borrows the name and
    /// value of the option.
    fn to_raw(self) -> sys::PJRT_NamedValue {
        use sys::PJRT_NamedValue_Type as Ty;
        let mut raw = new_args!(sys::PJRT_NamedValue);
        raw.name = self.name.as_ptr().cast();
        raw.name_size = self.name.len();
        let (ty, size) = match self.value {
            OptionValue::String(s) => {
                raw.__bindgen_anon_1.string_value = s.as_ptr().cast();
                (Ty::PJRT_NamedValue_kString, s.len())
            }
            OptionValue::Int64(v) => {
                raw.__bindgen_anon_1.int64_value = v;
                (Ty::PJRT_NamedValue_kInt64, 1)
            }
            OptionValue::Int64List(v) => {
                raw.__bindgen_anon_1.int64_array_value = v.as_ptr();
                (Ty::PJRT_NamedValue_kInt64List, v.len())
            }
            OptionValue::Float(v) => {
                raw.__bindgen_anon_1.float_value = v;
                (Ty::PJRT_NamedValue_kFloat, 1)
            }
            OptionValue::Bool(v) => {
                raw.__bindgen_anon_1.bool_value = v;
                (Ty::PJRT_NamedValue_kBool, 1)
            }
        };
        raw.type_ = ty;
        raw.value_size = size;
        raw
    }
}

/// Waits for an event and destroys it, returning the error it carries.
///
/// # Safety
///
/// `event` must be null or a live event of the plugin behind `api`, and must
/// not be used after this call.
pub(crate) unsafe fn await_event(api: Api, event: *mut sys::PJRT_Event) -> Result<()> {
    if event.is_null() {
        return Ok(());
    }
    let mut args = new_args!(sys::PJRT_Event_Await_Args);
    args.event = event;
    // SAFETY: `event` is live (caller's contract).
    let result = call!(api, PJRT_Event_Await, &mut args);
    let mut destroy = new_args!(sys::PJRT_Event_Destroy_Args);
    destroy.event = event;
    // SAFETY: `event` is live and is not used after this call.
    let destroyed = call!(api, PJRT_Event_Destroy, &mut destroy);
    result.and(destroyed)
}

/// Views a slice of host elements as bytes.
pub(crate) fn as_bytes<T: HostElement>(data: &[T]) -> &[u8] {
    // SAFETY: `HostElement` types are plain old data without padding, so all
    // of their bytes are initialized.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data)) }
}
