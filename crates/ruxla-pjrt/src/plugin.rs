//! Loading PJRT plugins.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::api::{Api, call, new_args};
use crate::client::{Client, ClientOption};
use crate::error::{Error, Result};
use crate::sys;

/// A loaded PJRT plugin.
///
/// A plugin is a shared library that implements the PJRT C API for one kind
/// of hardware, such as `libpjrt_cpu.so` for CPUs or `xla_cuda_plugin.so` for
/// NVIDIA GPUs.
///
/// Plugins stay loaded until the process exits, because PJRT plugins do not
/// support being unloaded. Loading the same path twice returns the same
/// plugin, so `Plugin` is a cheap, copyable handle.
#[derive(Clone, Copy)]
pub struct Plugin {
    api: Api,
}

impl Plugin {
    /// Loads the plugin at `path` and initializes it.
    ///
    /// # Errors
    ///
    /// Returns an error if the shared library cannot be loaded, if it does not
    /// export `GetPjrtApi`, or if the plugin fails to initialize.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        static LOADED: OnceLock<Mutex<HashMap<PathBuf, Plugin>>> = OnceLock::new();

        let path = path.as_ref();
        let key = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        // cuSOLVER may be next to it (the JAX CUDA plugin's libraries).
        crate::cusolver::note_plugin_path(key.clone());
        let mut loaded = LOADED
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(plugin) = loaded.get(&key) {
            return Ok(*plugin);
        }

        let load_error = |source| Error::Load {
            path: path.to_path_buf(),
            source,
        };
        // SAFETY: Loading a shared library runs its initializers. PJRT plugins
        // are trusted native code, and the caller chose to load this one.
        let library = unsafe { libloading::Library::new(path) }.map_err(load_error)?;
        // SAFETY: `GetPjrtApi` has this signature in every PJRT plugin.
        let get_api = unsafe {
            library.get::<unsafe extern "C" fn() -> *const sys::PJRT_Api>(b"GetPjrtApi\0")
        }
        .map_err(load_error)?;
        // SAFETY: `GetPjrtApi` takes no arguments and returns a pointer to a
        // static function table.
        let raw = unsafe { get_api() };
        // Keep the library loaded for the rest of the process, so that the
        // function table stays valid.
        std::mem::forget(library);
        // SAFETY: The plugin returns a pointer to a table that lives as long as
        // the library, which is never unloaded.
        let raw = unsafe { raw.as_ref() }.ok_or_else(|| Error::Pjrt {
            code: crate::ErrorCode::Internal,
            message: String::from("GetPjrtApi returned null"),
        })?;

        let plugin = Plugin { api: Api::new(raw) };
        plugin.initialize()?;
        loaded.insert(key, plugin);
        Ok(plugin)
    }

    fn initialize(self) -> Result<()> {
        let mut args = new_args!(sys::PJRT_Plugin_Initialize_Args);
        match call!(self.api, PJRT_Plugin_Initialize, &mut args) {
            // Old plugins do not need to be initialized.
            Err(Error::MissingFunction(_)) => Ok(()),
            result => result,
        }
    }

    pub(crate) fn api(self) -> Api {
        self.api
    }

    /// Returns the version of the PJRT C API the plugin implements, as
    /// `(major, minor)`.
    pub fn api_version(self) -> (i32, i32) {
        self.api.version()
    }

    /// Creates a client with the plugin's default options.
    ///
    /// # Errors
    ///
    /// Returns an error if the plugin fails to create a client, for example
    /// because no device is available.
    pub fn client(self) -> Result<Client> {
        Client::new(self.api, &[])
    }

    /// Creates a client with platform-specific options.
    ///
    /// The available options depend on the plugin. For example, the CUDA
    /// plugin accepts `preallocate` (a boolean) and `memory_fraction` (a
    /// float).
    ///
    /// # Errors
    ///
    /// Returns an error if the plugin rejects an option or fails to create a
    /// client.
    pub fn client_with_options(self, options: &[ClientOption<'_>]) -> Result<Client> {
        Client::new(self.api, options)
    }
}

impl fmt::Debug for Plugin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (major, minor) = self.api_version();
        f.debug_struct("Plugin")
            .field("api_version", &format_args!("{major}.{minor}"))
            .finish_non_exhaustive()
    }
}
