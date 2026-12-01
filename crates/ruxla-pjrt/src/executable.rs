//! Compiled executables.

use std::fmt;

use crate::api::{call, new_args};
use crate::buffer::Buffer;
use crate::client::{Client, await_event};
use crate::error::{Error, Result};
use crate::sys;

/// A program compiled for and loaded on the devices of a [`Client`].
pub struct LoadedExecutable {
    client: Client,
    raw: *mut sys::PJRT_LoadedExecutable,
    num_outputs: usize,
}

// SAFETY: PJRT executables are thread-safe and may be executed concurrently.
unsafe impl Send for LoadedExecutable {}
// SAFETY: See above.
unsafe impl Sync for LoadedExecutable {}

impl Drop for LoadedExecutable {
    fn drop(&mut self) {
        let mut args = new_args!(sys::PJRT_LoadedExecutable_Destroy_Args);
        args.executable = self.raw;
        // SAFETY: `raw` is live and owned by `self`. Errors cannot be reported
        // from `drop`.
        let _ = call!(
            self.client.inner.api,
            PJRT_LoadedExecutable_Destroy,
            &mut args
        );
    }
}

impl LoadedExecutable {
    /// Wraps a raw executable and queries its number of outputs.
    ///
    /// # Safety
    ///
    /// `raw` must be a live executable created by `client`, and ownership of
    /// it is transferred to the returned value.
    pub(crate) unsafe fn from_raw(
        client: Client,
        raw: *mut sys::PJRT_LoadedExecutable,
    ) -> Result<Self> {
        let api = client.inner.api;
        // Construct `Self` first, so that `raw` is destroyed on error.
        let mut exe = Self {
            client,
            raw,
            num_outputs: 0,
        };

        let mut get = new_args!(sys::PJRT_LoadedExecutable_GetExecutable_Args);
        get.loaded_executable = raw;
        // SAFETY: `get` is initialized and `raw` is alive.
        call!(api, PJRT_LoadedExecutable_GetExecutable, &mut get)?;

        let mut num = new_args!(sys::PJRT_Executable_NumOutputs_Args);
        num.executable = get.executable;
        // SAFETY: `get.executable` was just returned and is alive.
        let result = call!(api, PJRT_Executable_NumOutputs, &mut num);

        // `GetExecutable` returns a new reference that the caller must destroy.
        let mut destroy = new_args!(sys::PJRT_Executable_Destroy_Args);
        destroy.executable = get.executable;
        // SAFETY: `get.executable` is alive and not used after this call.
        call!(api, PJRT_Executable_Destroy, &mut destroy)?;

        result?;
        exe.num_outputs = num.num_outputs;
        Ok(exe)
    }

    /// Returns the number of outputs of the program.
    pub fn num_outputs(&self) -> usize {
        self.num_outputs
    }

    /// Runs the program on the first device and waits for it to finish.
    ///
    /// The arguments must be on the device the program runs on, and must
    /// match the parameters of the program's `main` function.
    ///
    /// # Errors
    ///
    /// Returns an error if an argument belongs to another client or if the
    /// execution fails.
    pub fn execute(&self, args: &[&Buffer]) -> Result<Vec<Buffer>> {
        let (outputs, done) = self.execute_with(args, &ExecuteOptions::default())?;
        done.wait()?;
        Ok(outputs)
    }

    /// Starts the program on the first device and returns its outputs
    /// without waiting for it to finish, with an event that completes when
    /// it does. The outputs can be passed to further executions (which the
    /// device runs in order) or copied to the host (which waits for them).
    ///
    /// Arguments that the program aliases with outputs (donated, see
    /// [`ExecuteOptions`]) are consumed: their buffers are deleted.
    ///
    /// # Errors
    ///
    /// Returns an error if an argument belongs to another client or if the
    /// execution cannot start; errors during the execution are reported by
    /// the event and by the outputs.
    pub fn execute_with(
        &self,
        args: &[&Buffer],
        options: &ExecuteOptions,
    ) -> Result<(Vec<Buffer>, Event)> {
        let api = self.client.inner.api;
        if args.iter().any(|b| !b.belongs_to(&self.client)) {
            return Err(Error::HostBuffer(String::from(
                "an argument belongs to another client",
            )));
        }
        let arg_list: Vec<*mut sys::PJRT_Buffer> = args.iter().map(|b| b.raw).collect();
        let arg_lists = [arg_list.as_ptr()];
        let mut out_list: Vec<*mut sys::PJRT_Buffer> = vec![std::ptr::null_mut(); self.num_outputs];
        let out_lists = [out_list.as_mut_ptr()];
        let mut events = [std::ptr::null_mut::<sys::PJRT_Event>()];

        let mut raw_options = new_args!(sys::PJRT_ExecuteOptions);
        raw_options.non_donatable_input_indices = options.non_donatable.as_ptr();
        raw_options.num_non_donatable_input_indices = options.non_donatable.len();
        let mut exec = new_args!(sys::PJRT_LoadedExecutable_Execute_Args);
        exec.executable = self.raw;
        exec.options = &mut raw_options;
        exec.argument_lists = arg_lists.as_ptr();
        exec.num_devices = 1;
        exec.num_args = arg_list.len();
        exec.output_lists = out_lists.as_ptr();
        exec.device_complete_events = events.as_mut_ptr();
        // SAFETY: `exec` is initialized; the executable, the argument buffers,
        // the options (and the list of non-donatable indices they point to),
        // and the argument and output arrays are alive for the call, and the
        // output array has room for `num_outputs` buffers.
        call!(api, PJRT_LoadedExecutable_Execute, &mut exec)?;

        // Take ownership of the outputs and the event first, so that they
        // are destroyed even if the execution failed.
        let outputs: Vec<Buffer> = out_list
            .iter()
            .filter(|raw| !raw.is_null())
            // SAFETY: The outputs were just created by this client.
            .map(|&raw| unsafe { Buffer::from_raw(self.client.clone(), raw) })
            .collect();
        let event = Event {
            client: self.client.clone(),
            raw: events[0],
        };
        if outputs.len() != self.num_outputs {
            return Err(Error::Pjrt {
                code: crate::ErrorCode::Internal,
                message: String::from("execution returned a null buffer"),
            });
        }
        Ok((outputs, event))
    }
}

/// Options of [`LoadedExecutable::execute_with`].
#[derive(Clone, Debug, Default)]
pub struct ExecuteOptions {
    /// Arguments that must not be donated even if the program aliases them
    /// with outputs (their contents are then copied).
    pub non_donatable: Vec<i64>,
}

/// The completion of an execution ([`LoadedExecutable::execute_with`]).
pub struct Event {
    client: Client,
    raw: *mut sys::PJRT_Event,
}

// SAFETY: PJRT events may be awaited and destroyed from any thread.
unsafe impl Send for Event {}

impl Event {
    /// Waits for the execution to finish.
    ///
    /// # Errors
    ///
    /// Returns the error of the execution, if it failed.
    pub fn wait(mut self) -> Result<()> {
        let raw = std::mem::replace(&mut self.raw, std::ptr::null_mut());
        // SAFETY: The event was returned by this plugin and is awaited and
        // destroyed once (it is no longer owned by `self`).
        unsafe { await_event(self.client.inner.api, raw) }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if self.raw.is_null() {
            return;
        }
        let mut args = new_args!(sys::PJRT_Event_Destroy_Args);
        args.event = self.raw;
        // SAFETY: `raw` is live and owned by `self`. Errors cannot be reported
        // from `drop`.
        let _ = call!(self.client.inner.api, PJRT_Event_Destroy, &mut args);
    }
}

impl fmt::Debug for Event {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Event").finish_non_exhaustive()
    }
}

impl fmt::Debug for LoadedExecutable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedExecutable")
            .field("num_outputs", &self.num_outputs)
            .finish_non_exhaustive()
    }
}
