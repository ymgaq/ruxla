//! Compiled vector environments in shared libraries, behind a C ABI.
//!
//! A crate of environments compiled ahead of time (with `ruxla-build`) can
//! be built as a `cdylib` that exports them with [`export_vec_envs!`](crate::export_vec_envs); a
//! program built separately (with another compiler or other versions of the
//! ruxla crates, such as the Python extension) then loads the library with
//! [`Library::open`] and steps its environments through [`LibVecEnv`]. Only
//! the table of `extern "C"` functions of [`VTable`] crosses the boundary,
//! checked by [`ABI_VERSION`].
//!
//! ```ignore
//! // lib.rs of a crate with `crate-type = ["cdylib"]` and a build script that
//! // calls `ruxla_build::Builder::new(dir).compile()`:
//! ruxla_env::include_envs!();
//! ruxla_env::export_vec_envs!();
//! ```

use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use serde_json::{Value, json};

use crate::compiled::CompiledEnv;
use crate::{ActionSpace, Actions, CompiledVecEnv, StepBuffers};

/// The version of [`VTable`]; a library with another version is rejected.
///
/// Version 2 added [`VTable::step_without_final`].
pub const ABI_VERSION: u32 = 2;

/// The name of the function that a library exports: it returns the
/// library's [`VTable`].
pub const VTABLE_SYMBOL: &[u8] = b"ruxla_vec_env_vtable";

/// The functions of a library of compiled vector environments. The
/// environments are opaque pointers made by `create` and freed by
/// `destroy`; strings are UTF-8 bytes with their length.
#[repr(C)]
#[derive(Debug)]
pub struct VTable {
    /// [`ABI_VERSION`] of the library.
    pub abi_version: u32,
    /// The number of environments (modules) in the library.
    pub num_modules: extern "C" fn() -> usize,
    /// The name of module `i`, with its length in `len`.
    pub module_name: extern "C" fn(i: usize, len: *mut usize) -> *const u8,
    /// Creates `num_envs` environments of a module and resets them, or
    /// returns null for an unknown module.
    pub create: unsafe extern "C" fn(
        module: *const u8,
        len: usize,
        num_envs: usize,
        seed: i64,
    ) -> *mut c_void,
    /// Frees environments made by `create`.
    pub destroy: unsafe extern "C" fn(env: *mut c_void),
    /// A JSON description of the environments (`name`, `num_actions`,
    /// `obs_shape`, `action_space`), valid while they live.
    pub describe: unsafe extern "C" fn(env: *const c_void, len: *mut usize) -> *const u8,
    /// The number of environments.
    pub num_envs: unsafe extern "C" fn(env: *const c_void) -> usize,
    /// The number of threads that step them.
    pub num_threads: unsafe extern "C" fn(env: *const c_void) -> usize,
    /// Changes the number of threads.
    pub set_num_threads: unsafe extern "C" fn(env: *mut c_void, threads: usize),
    /// Starts new episodes (from `seed` if `has_seed`).
    pub reset: unsafe extern "C" fn(env: *mut c_void, has_seed: bool, seed: i64),
    /// Writes the observations (`len` floats).
    pub obs_into: unsafe extern "C" fn(env: *const c_void, out: *mut f32, len: usize),
    /// Steps every environment: the actions are `kind` 0 (discrete,
    /// `i32`), 1 (multi-discrete, `i32`, `dim` per environment), or 2
    /// (continuous, `f32`, `dim` per environment), `len` elements at
    /// `actions`; the outputs are `num_envs` rewards and flags and
    /// `obs_len` floats of observations and final observations.
    pub step: unsafe extern "C" fn(
        env: *mut c_void,
        kind: u32,
        actions: *const c_void,
        len: usize,
        dim: usize,
        obs: *mut f32,
        reward: *mut f32,
        terminated: *mut bool,
        truncated: *mut bool,
        final_obs: *mut f32,
        obs_len: usize,
    ),
    /// Writes the legal action masks (`len` flags) and returns `true`, or
    /// returns `false` if the environment has none.
    pub legal_action_masks:
        unsafe extern "C" fn(env: *const c_void, out: *mut bool, len: usize) -> bool,
    /// Steps every environment as `step` does, without the final
    /// observations (the environments do not compute them): the outputs are
    /// `num_envs` rewards and flags and `obs_len` floats of observations.
    pub step_without_final: unsafe extern "C" fn(
        env: *mut c_void,
        kind: u32,
        actions: *const c_void,
        len: usize,
        dim: usize,
        obs: *mut f32,
        reward: *mut f32,
        terminated: *mut bool,
        truncated: *mut bool,
        obs_len: usize,
    ),
}

/// A compiled vector environment behind a trait object, as the library
/// side keeps it.
pub trait DynVecEnv: Send + Sync {
    /// The environment.
    fn describe(&self) -> Value;
    /// The number of environments.
    fn num_envs(&self) -> usize;
    /// The number of threads.
    fn num_threads(&self) -> usize;
    /// Changes the number of threads.
    fn set_num_threads(&mut self, threads: usize);
    /// Starts new episodes.
    fn reset(&mut self, seed: Option<i64>);
    /// Writes the observations.
    fn obs_into(&self, out: &mut [f32]);
    /// Steps every environment.
    fn step_into(&mut self, actions: Actions<'_>, out: StepBuffers<'_>);
    /// Writes the legal action masks, if any.
    fn legal_action_masks(&self, out: &mut [bool]) -> bool;
    /// Steps every environment without the final observations.
    fn step_without_final(
        &mut self,
        actions: Actions<'_>,
        obs: &mut [f32],
        reward: &mut [f32],
        terminated: &mut [bool],
        truncated: &mut [bool],
    );
}

impl<C> DynVecEnv for CompiledVecEnv<C>
where
    C: CompiledEnv,
    C::State: Send,
    C::Obs: Send,
{
    fn describe(&self) -> Value {
        let env = self.env();
        json!({
            "name": env.name(),
            "num_actions": env.num_actions(),
            "obs_shape": env.obs_shape(),
            "action_space": action_space_json(&env.action_space()),
        })
    }
    fn num_envs(&self) -> usize {
        CompiledVecEnv::num_envs(self)
    }
    fn num_threads(&self) -> usize {
        CompiledVecEnv::num_threads(self)
    }
    fn set_num_threads(&mut self, threads: usize) {
        CompiledVecEnv::set_num_threads(self, threads);
    }
    fn reset(&mut self, seed: Option<i64>) {
        CompiledVecEnv::reset(self, seed);
    }
    fn obs_into(&self, out: &mut [f32]) {
        CompiledVecEnv::obs_into(self, out);
    }
    fn step_into(&mut self, actions: Actions<'_>, out: StepBuffers<'_>) {
        CompiledVecEnv::step_into_actions(self, actions, out);
    }
    fn legal_action_masks(&self, out: &mut [bool]) -> bool {
        CompiledVecEnv::legal_action_masks_into(self, out)
    }
    fn step_without_final(
        &mut self,
        actions: Actions<'_>,
        obs: &mut [f32],
        reward: &mut [f32],
        terminated: &mut [bool],
        truncated: &mut [bool],
    ) {
        CompiledVecEnv::step_into_without_final(self, actions, obs, reward, terminated, truncated);
    }
}

/// An action space as JSON (the form of the exported manifests).
fn action_space_json(space: &ActionSpace) -> Value {
    match space {
        ActionSpace::Discrete(n) => json!({"kind": "discrete", "n": n}),
        ActionSpace::MultiDiscrete(nvec) => json!({"kind": "multi_discrete", "nvec": nvec}),
        ActionSpace::Box { low, high, shape } => {
            json!({"kind": "box", "low": low, "high": high, "shape": shape})
        }
    }
}

/// The visitor of [`export_vec_envs!`](crate::export_vec_envs): makes the vector environment of a
/// compiled environment.
#[derive(Debug)]
pub struct Make {
    /// The number of environments.
    pub num_envs: usize,
    /// The seed.
    pub seed: i64,
}

impl crate::compiled::Visitor for Make {
    type Output = Box<dyn DynVecEnv>;
    fn visit<E: CompiledEnv + Clone + 'static>(&mut self, _module: &str, env: &E) -> Self::Output {
        Box::new(CompiledVecEnv::new(env.clone(), self.num_envs, self.seed))
    }
}

/// The modules and the factory of a library (set by [`vtable`]).
struct Registry {
    modules: &'static [&'static str],
    make: fn(&str, usize, i64) -> Option<Box<dyn DynVecEnv>>,
}

static REGISTRY: OnceLock<Registry> = OnceLock::new();

/// The environments behind a handle, with their description.
struct Handle {
    env: Box<dyn DynVecEnv>,
    description: String,
}

fn registry() -> &'static Registry {
    REGISTRY
        .get()
        .expect("ruxla_env::dylib::vtable was not called")
}

extern "C" fn num_modules() -> usize {
    registry().modules.len()
}

extern "C" fn module_name(i: usize, len: *mut usize) -> *const u8 {
    let name = registry().modules.get(i).copied().unwrap_or("");
    // SAFETY: the caller passes a valid pointer for the length (the ABI).
    unsafe { *len = name.len() };
    name.as_ptr()
}

unsafe extern "C" fn create(
    module: *const u8,
    len: usize,
    num_envs: usize,
    seed: i64,
) -> *mut c_void {
    // SAFETY: the caller passes `len` bytes at `module` (the ABI).
    let bytes = unsafe { std::slice::from_raw_parts(module, len) };
    let Ok(name) = std::str::from_utf8(bytes) else {
        return std::ptr::null_mut();
    };
    match (registry().make)(name, num_envs, seed) {
        Some(env) => {
            let description = env.describe().to_string();
            Box::into_raw(Box::new(Handle { env, description })).cast()
        }
        None => std::ptr::null_mut(),
    }
}

/// The handle behind a pointer of `create`.
///
/// # Safety
///
/// `env` must come from `create` and not be destroyed.
unsafe fn handle<'a>(env: *const c_void) -> &'a Handle {
    // SAFETY: guaranteed by the caller.
    unsafe { &*env.cast::<Handle>() }
}

/// The handle behind a pointer of `create`, mutably.
///
/// # Safety
///
/// `env` must come from `create`, not be destroyed, and not be used
/// elsewhere during the call.
unsafe fn handle_mut<'a>(env: *mut c_void) -> &'a mut Handle {
    // SAFETY: guaranteed by the caller.
    unsafe { &mut *env.cast::<Handle>() }
}

unsafe extern "C" fn destroy(env: *mut c_void) {
    if !env.is_null() {
        // SAFETY: `env` comes from `Box::into_raw` in `create` (the ABI).
        drop(unsafe { Box::from_raw(env.cast::<Handle>()) });
    }
}

unsafe extern "C" fn describe(env: *const c_void, len: *mut usize) -> *const u8 {
    // SAFETY: the caller passes a live handle and a valid pointer (the ABI).
    let h = unsafe { handle(env) };
    // SAFETY: as above.
    unsafe { *len = h.description.len() };
    h.description.as_ptr()
}

unsafe extern "C" fn num_envs(env: *const c_void) -> usize {
    // SAFETY: the caller passes a live handle (the ABI).
    unsafe { handle(env) }.env.num_envs()
}

unsafe extern "C" fn num_threads(env: *const c_void) -> usize {
    // SAFETY: the caller passes a live handle (the ABI).
    unsafe { handle(env) }.env.num_threads()
}

unsafe extern "C" fn set_num_threads(env: *mut c_void, threads: usize) {
    // SAFETY: the caller passes a live handle, used only here (the ABI).
    unsafe { handle_mut(env) }.env.set_num_threads(threads);
}

unsafe extern "C" fn reset(env: *mut c_void, has_seed: bool, seed: i64) {
    // SAFETY: the caller passes a live handle, used only here (the ABI).
    unsafe { handle_mut(env) }
        .env
        .reset(has_seed.then_some(seed));
}

unsafe extern "C" fn obs_into(env: *const c_void, out: *mut f32, len: usize) {
    // SAFETY: the caller passes a live handle and `len` writable floats.
    let (h, out) = unsafe { (handle(env), std::slice::from_raw_parts_mut(out, len)) };
    h.env.obs_into(out);
}

unsafe extern "C" fn step(
    env: *mut c_void,
    kind: u32,
    actions: *const c_void,
    len: usize,
    dim: usize,
    obs: *mut f32,
    reward: *mut f32,
    terminated: *mut bool,
    truncated: *mut bool,
    final_obs: *mut f32,
    obs_len: usize,
) {
    // SAFETY: the caller passes a live handle used only here, `len` actions
    // of the type of `kind`, and buffers of `num_envs` and `obs_len`
    // elements (the ABI).
    unsafe {
        let h = handle_mut(env);
        let n = h.env.num_envs();
        let actions = actions_from_raw(kind, actions, len, dim);
        let out = StepBuffers {
            obs: std::slice::from_raw_parts_mut(obs, obs_len),
            reward: std::slice::from_raw_parts_mut(reward, n),
            terminated: std::slice::from_raw_parts_mut(terminated, n),
            truncated: std::slice::from_raw_parts_mut(truncated, n),
            final_obs: std::slice::from_raw_parts_mut(final_obs, obs_len),
        };
        h.env.step_into(actions, out);
    }
}

unsafe extern "C" fn step_without_final(
    env: *mut c_void,
    kind: u32,
    actions: *const c_void,
    len: usize,
    dim: usize,
    obs: *mut f32,
    reward: *mut f32,
    terminated: *mut bool,
    truncated: *mut bool,
    obs_len: usize,
) {
    // SAFETY: as in `step`, without the final observations.
    unsafe {
        let h = handle_mut(env);
        let n = h.env.num_envs();
        h.env.step_without_final(
            actions_from_raw(kind, actions, len, dim),
            std::slice::from_raw_parts_mut(obs, obs_len),
            std::slice::from_raw_parts_mut(reward, n),
            std::slice::from_raw_parts_mut(terminated, n),
            std::slice::from_raw_parts_mut(truncated, n),
        );
    }
}

/// The actions of `step`: `len` elements at `actions` of the type of `kind`.
///
/// # Safety
///
/// `actions` must point to `len` readable elements of the type of `kind`
/// (`i32` for 0 and 1, `f32` otherwise) that outlive the result.
unsafe fn actions_from_raw<'a>(
    kind: u32,
    actions: *const c_void,
    len: usize,
    dim: usize,
) -> Actions<'a> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        match kind {
            0 => Actions::Discrete(std::slice::from_raw_parts(actions.cast::<i32>(), len)),
            1 => Actions::MultiDiscrete {
                data: std::slice::from_raw_parts(actions.cast::<i32>(), len),
                dim,
            },
            _ => Actions::Continuous {
                data: std::slice::from_raw_parts(actions.cast::<f32>(), len),
                dim,
            },
        }
    }
}

unsafe extern "C" fn legal_action_masks(env: *const c_void, out: *mut bool, len: usize) -> bool {
    // SAFETY: the caller passes a live handle and `len` writable flags.
    let (h, out) = unsafe { (handle(env), std::slice::from_raw_parts_mut(out, len)) };
    h.env.legal_action_masks(out)
}

static VTABLE: VTable = VTable {
    abi_version: ABI_VERSION,
    num_modules,
    module_name,
    create,
    destroy,
    describe,
    num_envs,
    num_threads,
    set_num_threads,
    reset,
    obs_into,
    step,
    legal_action_masks,
    step_without_final,
};

/// The table of a library with `modules`, made by `make` (called by
/// [`export_vec_envs!`](crate::export_vec_envs)).
pub fn vtable(
    modules: &'static [&'static str],
    make: fn(&str, usize, i64) -> Option<Box<dyn DynVecEnv>>,
) -> &'static VTable {
    REGISTRY.get_or_init(|| Registry { modules, make });
    &VTABLE
}

/// Exports the environments of the code of [`include_envs!`](crate::include_envs)
/// (`MODULES` and `visit` in scope) from a `cdylib` through the C ABI of this
/// module.
#[macro_export]
macro_rules! export_vec_envs {
    () => {
        /// The C ABI of the library's environments (`ruxla_env::dylib`).
        #[unsafe(no_mangle)]
        pub extern "C" fn ruxla_vec_env_vtable() -> *const $crate::dylib::VTable {
            fn make(
                module: &str,
                num_envs: usize,
                seed: i64,
            ) -> ::core::option::Option<::std::boxed::Box<dyn $crate::dylib::DynVecEnv>> {
                visit(module, &mut $crate::dylib::Make { num_envs, seed })
            }
            $crate::dylib::vtable(MODULES, make)
        }
    };
}

/// An error of [`Library::open`] or [`Library::create`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DylibError {
    /// The library could not be loaded or has no table.
    #[error("cannot load {path}: {message}")]
    Load {
        /// The library.
        path: String,
        /// The loader's message.
        message: String,
    },
    /// The library has another ABI version.
    #[error("{path} has ABI version {found}; this build reads version {ABI_VERSION}")]
    Version {
        /// The library.
        path: String,
        /// Its version.
        found: u32,
    },
    /// The library has no such module.
    #[error("no environment `{module}` in the library; it has {modules:?}")]
    UnknownModule {
        /// The requested module.
        module: String,
        /// The library's modules.
        modules: Vec<String>,
    },
}

/// A loaded library of compiled vector environments.
#[derive(Clone, Debug)]
pub struct Library {
    // Kept loaded while environments of the library live.
    _lib: Arc<libloading::Library>,
    vtable: &'static VTable,
}

impl Library {
    /// Loads a library that exports [`VTABLE_SYMBOL`].
    ///
    /// # Errors
    ///
    /// Returns an error if the library cannot be loaded, has no table, or
    /// has another ABI version.
    ///
    /// # Safety
    ///
    /// Loading runs the library's initialization code, and the library must
    /// implement the ABI of this module (one built with
    /// [`export_vec_envs!`](crate::export_vec_envs)).
    pub unsafe fn open(path: impl AsRef<Path>) -> Result<Self, DylibError> {
        let path = path.as_ref();
        let err = |e: libloading::Error| DylibError::Load {
            path: path.display().to_string(),
            message: e.to_string(),
        };
        // SAFETY: the caller accepts running the library's initializers.
        let lib = unsafe { libloading::Library::new(path) }.map_err(err)?;
        // SAFETY: the symbol has the type of `export_vec_envs!`, and the
        // table it returns is a static of the library, which stays loaded as
        // long as `lib` (kept in `Library`).
        let vtable: &'static VTable = unsafe {
            let f = lib
                .get::<extern "C" fn() -> *const VTable>(VTABLE_SYMBOL)
                .map_err(err)?;
            &*f()
        };
        if vtable.abi_version != ABI_VERSION {
            return Err(DylibError::Version {
                path: path.display().to_string(),
                found: vtable.abi_version,
            });
        }
        Ok(Self {
            _lib: Arc::new(lib),
            vtable,
        })
    }

    /// The modules of the library.
    pub fn modules(&self) -> Vec<String> {
        (0..(self.vtable.num_modules)())
            .map(|i| {
                let mut len = 0;
                let p = (self.vtable.module_name)(i, &mut len);
                // SAFETY: the library returns `len` bytes of a static string.
                String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(p, len) }).into_owned()
            })
            .collect()
    }

    /// Creates `num_envs` environments of `module` and resets them, with the
    /// keys of [`CompiledVecEnv::new`].
    ///
    /// # Errors
    ///
    /// Returns an error if the library has no such module.
    pub fn create(
        &self,
        module: &str,
        num_envs: usize,
        seed: i64,
    ) -> Result<LibVecEnv, DylibError> {
        // SAFETY: the ABI: `len` bytes at `module`.
        let ptr = unsafe { (self.vtable.create)(module.as_ptr(), module.len(), num_envs, seed) };
        if ptr.is_null() {
            return Err(DylibError::UnknownModule {
                module: module.to_string(),
                modules: self.modules(),
            });
        }
        let mut len = 0;
        // SAFETY: `ptr` is a live handle; the description lives with it.
        let description = unsafe {
            let p = (self.vtable.describe)(ptr, &mut len);
            String::from_utf8_lossy(std::slice::from_raw_parts(p, len)).into_owned()
        };
        let d: Value = serde_json::from_str(&description).unwrap_or(Value::Null);
        let obs_shape: Vec<usize> = d["obs_shape"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64().map(|x| x as usize))
                    .collect()
            })
            .unwrap_or_default();
        let action_space =
            crate::jax_env::action_space(&d["action_space"]).unwrap_or(ActionSpace::Discrete(0));
        Ok(LibVecEnv {
            lib: self.clone(),
            ptr,
            name: d["name"].as_str().unwrap_or(module).to_string(),
            num_actions: d["num_actions"].as_u64().unwrap_or(0) as usize,
            obs_len: obs_shape.iter().product(),
            obs_shape,
            action_space,
        })
    }
}

/// Vector environments of a [`Library`], with the operations of
/// [`CompiledVecEnv`].
#[derive(Debug)]
pub struct LibVecEnv {
    lib: Library,
    ptr: *mut c_void,
    name: String,
    num_actions: usize,
    obs_shape: Vec<usize>,
    obs_len: usize,
    action_space: ActionSpace,
}

// SAFETY: the handle owns a `Box<dyn DynVecEnv>` (`Send + Sync`) in the
// library; `&self` methods only read it and `&mut self` methods are
// exclusive, as for the boxed environment itself.
unsafe impl Send for LibVecEnv {}
// SAFETY: as above.
unsafe impl Sync for LibVecEnv {}

impl LibVecEnv {
    /// The environment's name.
    pub fn name(&self) -> &str {
        &self.name
    }
    /// The number of discrete actions (0 for continuous actions).
    pub fn num_actions(&self) -> usize {
        self.num_actions
    }
    /// The shape of one observation.
    pub fn obs_shape(&self) -> &[usize] {
        &self.obs_shape
    }
    /// The actions.
    pub fn action_space(&self) -> &ActionSpace {
        &self.action_space
    }
    /// The number of environments.
    pub fn num_envs(&self) -> usize {
        // SAFETY: `ptr` is live while `self` is.
        unsafe { (self.lib.vtable.num_envs)(self.ptr) }
    }
    /// The number of threads that step the environments.
    pub fn num_threads(&self) -> usize {
        // SAFETY: as above.
        unsafe { (self.lib.vtable.num_threads)(self.ptr) }
    }
    /// Changes the number of threads.
    pub fn set_num_threads(&mut self, threads: usize) {
        // SAFETY: as above, used only here (`&mut self`).
        unsafe { (self.lib.vtable.set_num_threads)(self.ptr, threads.max(1)) }
    }
    /// Starts new episodes (see [`CompiledVecEnv::reset`]).
    pub fn reset(&mut self, seed: Option<i64>) {
        // SAFETY: as above.
        unsafe { (self.lib.vtable.reset)(self.ptr, seed.is_some(), seed.unwrap_or(0)) }
    }
    /// Writes the observations.
    ///
    /// # Panics
    ///
    /// Panics if `out` does not hold `num_envs * obs_len` floats.
    pub fn obs_into(&self, out: &mut [f32]) {
        assert_eq!(
            out.len(),
            self.num_envs() * self.obs_len,
            "observation buffer"
        );
        // SAFETY: as above; `out` has the length checked above.
        unsafe { (self.lib.vtable.obs_into)(self.ptr, out.as_mut_ptr(), out.len()) }
    }
    /// Steps every environment (see [`CompiledVecEnv::step_into_actions`]).
    ///
    /// # Panics
    ///
    /// Panics if a buffer has the wrong length.
    pub fn step_into(&mut self, actions: Actions<'_>, out: StepBuffers<'_>) {
        let n = self.num_envs();
        assert!(
            out.reward.len() == n
                && out.terminated.len() == n
                && out.truncated.len() == n
                && out.obs.len() == n * self.obs_len
                && out.final_obs.len() == n * self.obs_len,
            "step buffers"
        );
        let (kind, ptr, len, dim) = self.raw_actions(actions, n);
        // SAFETY: `ptr` is live and used only here; the actions and the
        // buffers have the lengths checked above.
        unsafe {
            (self.lib.vtable.step)(
                self.ptr,
                kind,
                ptr,
                len,
                dim,
                out.obs.as_mut_ptr(),
                out.reward.as_mut_ptr(),
                out.terminated.as_mut_ptr(),
                out.truncated.as_mut_ptr(),
                out.final_obs.as_mut_ptr(),
                out.obs.len(),
            )
        }
    }
    /// Steps every environment without the final observations (see
    /// [`CompiledVecEnv::step_into_without_final`]).
    ///
    /// # Panics
    ///
    /// Panics if the number or kind of actions is wrong, or a buffer has the
    /// wrong length.
    pub fn step_into_without_final(
        &mut self,
        actions: Actions<'_>,
        obs: &mut [f32],
        reward: &mut [f32],
        terminated: &mut [bool],
        truncated: &mut [bool],
    ) {
        let n = self.num_envs();
        assert!(
            reward.len() == n
                && terminated.len() == n
                && truncated.len() == n
                && obs.len() == n * self.obs_len,
            "step buffers"
        );
        let (kind, ptr, len, dim) = self.raw_actions(actions, n);
        // SAFETY: `ptr` is live and used only here; the actions and the
        // buffers have the lengths checked above.
        unsafe {
            (self.lib.vtable.step_without_final)(
                self.ptr,
                kind,
                ptr,
                len,
                dim,
                obs.as_mut_ptr(),
                reward.as_mut_ptr(),
                terminated.as_mut_ptr(),
                truncated.as_mut_ptr(),
                obs.len(),
            )
        }
    }

    /// The actions as the ABI passes them, `(kind, ptr, len, dim)`, checked
    /// against the action space and the `n` environments.
    fn raw_actions(&self, actions: Actions<'_>, n: usize) -> (u32, *const c_void, usize, usize) {
        let (kind, ptr, len, dim): (u32, *const c_void, usize, usize) = match actions {
            Actions::Discrete(a) => (0, a.as_ptr().cast(), a.len(), 1),
            Actions::MultiDiscrete { data, dim } => (1, data.as_ptr().cast(), data.len(), dim),
            Actions::Continuous { data, dim } => (2, data.as_ptr().cast(), data.len(), dim),
        };
        assert_eq!(len, n * dim, "one action per environment");
        let matches = match (&self.action_space, kind) {
            (ActionSpace::Discrete(_), 0) => true,
            (ActionSpace::MultiDiscrete(nvec), 1) => nvec.len() == dim,
            (ActionSpace::Box { shape, .. }, 2) => shape.iter().product::<usize>() == dim,
            _ => false,
        };
        assert!(
            matches,
            "actions of the wrong kind for {:?}",
            self.action_space
        );
        (kind, ptr, len, dim)
    }

    /// Writes the legal action masks and returns `true`, or returns `false`
    /// if the environment has none.
    ///
    /// # Panics
    ///
    /// Panics if `out` does not hold `num_envs` masks over the joint actions.
    pub fn legal_action_masks_into(&self, out: &mut [bool]) -> bool {
        assert_eq!(
            out.len(),
            self.num_envs() * self.action_space.mask_len(),
            "a mask buffer of the wrong size"
        );
        // SAFETY: `ptr` is live; `out` is writable for its length.
        unsafe { (self.lib.vtable.legal_action_masks)(self.ptr, out.as_mut_ptr(), out.len()) }
    }
}

impl Drop for LibVecEnv {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `create` and is freed once, here.
        unsafe { (self.lib.vtable.destroy)(self.ptr) }
    }
}

/// Includes the environments that `ruxla-build` compiled in the build script
/// (`$OUT_DIR/ruxla_envs.rs`): a module per environment, `MODULES`,
/// `DATA_DIR`, and `visit`.
#[macro_export]
macro_rules! include_envs {
    () => {
        include!(concat!(env!("OUT_DIR"), "/ruxla_envs.rs"));
    };
}
