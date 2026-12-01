//! The native `VecEnv` with NumPy arrays.
//!
//! The environments run as native code on the worker pool of
//! `ruxla_env::VecEnv`, without JAX or XLA. Each step allocates the NumPy
//! arrays of the results, and the threads that step the environments write
//! the results straight into them, with the GIL released.

use numpy::{
    PyArray1, PyArrayDyn, PyArrayMethods, PyReadonlyArray1, PyReadwriteArray1, PyReadwriteArrayDyn,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use ruxla_core::Native;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};

use ruxla_env::compiled::CompiledEnv;
use ruxla_env::dylib::{LibVecEnv, Library};
use ruxla_env::{
    Acrobot, ActionSpace, Actions, Breakout, CartPole, CompiledVecEnv, Environment, FlatObs,
    Pendulum, StepBuffers, TicTacToe, VecEnv,
};

/// The arrays returned by a step: `(obs, reward, terminated, truncated,
/// final_obs)`.
type StepArrays<'py> = (
    Bound<'py, PyArrayDyn<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArrayDyn<f32>>,
);

/// A `VecEnv` of any environment, with the operations the Python class
/// needs.
trait AnyVecEnv: Send + Sync {
    fn name(&self) -> &str;
    fn num_actions(&self) -> usize;
    fn num_envs(&self) -> usize;
    fn obs_shape(&self) -> Vec<usize>;
    fn num_threads(&self) -> usize;
    fn set_num_threads(&mut self, threads: usize);
    fn reset(&mut self, seed: Option<i64>);
    fn obs_into(&self, out: &mut [f32]);
    fn action_space(&self) -> ActionSpace;
    fn step_into(&mut self, actions: Actions<'_>, out: StepBuffers<'_>);
    fn legal_action_masks(&self, out: &mut [bool]) -> bool;
    /// A step without the final observations (`scratch` takes them where
    /// the environments cannot skip them).
    fn step_without_final(
        &mut self,
        actions: Actions<'_>,
        obs: &mut [f32],
        reward: &mut [f32],
        terminated: &mut [bool],
        truncated: &mut [bool],
        scratch: &mut Vec<f32>,
    ) {
        scratch.resize(obs.len(), 0.0);
        self.step_into(
            actions,
            StepBuffers {
                obs,
                reward,
                terminated,
                truncated,
                final_obs: scratch,
            },
        );
    }
}

impl<E> AnyVecEnv for VecEnv<E>
where
    E: Environment,
    E::State<Native>: Send + Sync,
    E::Params<Native>: Send + Sync,
    E::Obs<Native>: Send + Sync + FlatObs,
{
    fn name(&self) -> &str {
        self.env().name()
    }
    fn num_actions(&self) -> usize {
        self.env().num_actions()
    }
    fn num_envs(&self) -> usize {
        VecEnv::num_envs(self)
    }
    fn obs_shape(&self) -> Vec<usize> {
        VecEnv::obs_shape(self).unwrap_or_default()
    }
    fn num_threads(&self) -> usize {
        VecEnv::num_threads(self)
    }
    fn set_num_threads(&mut self, threads: usize) {
        VecEnv::set_num_threads(self, threads);
    }
    fn reset(&mut self, seed: Option<i64>) {
        VecEnv::reset(self, seed);
    }
    fn obs_into(&self, out: &mut [f32]) {
        VecEnv::obs_into(self, out);
    }
    fn action_space(&self) -> ActionSpace {
        self.env().action_space()
    }
    fn step_into(&mut self, actions: Actions<'_>, out: StepBuffers<'_>) {
        VecEnv::step_into_actions(self, actions, out);
    }
    fn legal_action_masks(&self, out: &mut [bool]) -> bool {
        VecEnv::legal_action_masks_into(self, out)
    }
}

impl<C> AnyVecEnv for CompiledVecEnv<C>
where
    C: CompiledEnv,
    C::State: Send,
    C::Obs: Send,
{
    fn name(&self) -> &str {
        self.env().name()
    }
    fn num_actions(&self) -> usize {
        self.env().num_actions()
    }
    fn num_envs(&self) -> usize {
        CompiledVecEnv::num_envs(self)
    }
    fn obs_shape(&self) -> Vec<usize> {
        self.env().obs_shape()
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
    fn action_space(&self) -> ActionSpace {
        self.env().action_space()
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
        _scratch: &mut Vec<f32>,
    ) {
        CompiledVecEnv::step_into_without_final(self, actions, obs, reward, terminated, truncated);
    }
}

impl AnyVecEnv for ruxla_env::dylib::LibVecEnv {
    fn name(&self) -> &str {
        LibVecEnv::name(self)
    }
    fn num_actions(&self) -> usize {
        LibVecEnv::num_actions(self)
    }
    fn num_envs(&self) -> usize {
        LibVecEnv::num_envs(self)
    }
    fn obs_shape(&self) -> Vec<usize> {
        LibVecEnv::obs_shape(self).to_vec()
    }
    fn num_threads(&self) -> usize {
        LibVecEnv::num_threads(self)
    }
    fn set_num_threads(&mut self, threads: usize) {
        LibVecEnv::set_num_threads(self, threads);
    }
    fn reset(&mut self, seed: Option<i64>) {
        LibVecEnv::reset(self, seed);
    }
    fn obs_into(&self, out: &mut [f32]) {
        LibVecEnv::obs_into(self, out);
    }
    fn action_space(&self) -> ActionSpace {
        LibVecEnv::action_space(self).clone()
    }
    fn step_into(&mut self, actions: Actions<'_>, out: StepBuffers<'_>) {
        LibVecEnv::step_into(self, actions, out);
    }
    fn legal_action_masks(&self, out: &mut [bool]) -> bool {
        LibVecEnv::legal_action_masks_into(self, out)
    }
    fn step_without_final(
        &mut self,
        actions: Actions<'_>,
        obs: &mut [f32],
        reward: &mut [f32],
        terminated: &mut [bool],
        truncated: &mut [bool],
        _scratch: &mut Vec<f32>,
    ) {
        LibVecEnv::step_into_without_final(self, actions, obs, reward, terminated, truncated);
    }
}

/// The libraries of compiled environments loaded so far, by path (each is
/// loaded once and stays loaded).
fn library(path: &Path) -> PyResult<Library> {
    static LIBRARIES: OnceLock<Mutex<HashMap<PathBuf, Library>>> = OnceLock::new();
    let path = path
        .canonicalize()
        .map_err(|e| PyValueError::new_err(format!("{}: {e}", path.display())))?;
    let mut libs = LIBRARIES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(lib) = libs.get(&path) {
        return Ok(lib.clone());
    }
    // SAFETY: the library is one that `ruxla.compile_env` built with
    // `ruxla_env::export_vec_envs!` (the caller's choice of path); its ABI
    // version is checked.
    let lib = unsafe { Library::open(&path) }.map_err(|e| PyValueError::new_err(e.to_string()))?;
    libs.insert(path, lib.clone());
    Ok(lib)
}

/// The modules of a library of compiled environments.
#[pyfunction]
pub(crate) fn library_modules(path: PathBuf) -> PyResult<Vec<String>> {
    Ok(library(&path)?.modules())
}

/// The compiled `VecEnv` of a reference environment (its canonical name).
fn make_compiled(name: &str, num_envs: usize, seed: i64) -> Option<Box<dyn AnyVecEnv>> {
    use ruxla_env_aot as aot;
    fn boxed<C>(env: C, num_envs: usize, seed: i64) -> Option<Box<dyn AnyVecEnv>>
    where
        C: CompiledEnv + 'static,
        C::State: Send,
        C::Obs: Send,
    {
        Some(Box::new(CompiledVecEnv::new(env, num_envs, seed)))
    }
    match name {
        "CartPole-v1" => boxed(aot::cartpole::Env, num_envs, seed),
        "Acrobot-v1" => boxed(aot::acrobot::Env, num_envs, seed),
        "Pendulum-v1" => boxed(aot::pendulum::Env, num_envs, seed),
        "Breakout-MinAtar" => boxed(aot::breakout::Env, num_envs, seed),
        "tic_tac_toe" => boxed(aot::tic_tac_toe::Env, num_envs, seed),
        _ => None,
    }
}

/// The names of the reference environments, with their aliases.
const ENVS: &[(&str, &str)] = &[
    ("CartPole-v1", "cartpole"),
    ("Acrobot-v1", "acrobot"),
    ("Pendulum-v1", "pendulum"),
    ("Breakout-MinAtar", "breakout"),
    ("tic_tac_toe", "tic_tac_toe"),
];

/// Creates the `VecEnv` of a reference environment (compiled ahead of time,
/// or with the native backend) or, with the feature `jax-envs`, of an
/// environment imported from JAX (by its module name).
fn make(name: &str, num_envs: usize, seed: i64, compiled: bool) -> PyResult<Box<dyn AnyVecEnv>> {
    let canonical = ENVS
        .iter()
        .find(|(n, alias)| name == *n || name.eq_ignore_ascii_case(alias))
        .map(|(n, _)| *n);
    if compiled && let Some(env) = canonical.and_then(|n| make_compiled(n, num_envs, seed)) {
        return Ok(env);
    }
    match canonical {
        Some("CartPole-v1") => Ok(Box::new(VecEnv::new(CartPole, num_envs, seed))),
        Some("Acrobot-v1") => Ok(Box::new(VecEnv::new(Acrobot, num_envs, seed))),
        Some("Pendulum-v1") => Ok(Box::new(VecEnv::new(Pendulum, num_envs, seed))),
        Some("Breakout-MinAtar") => Ok(Box::new(VecEnv::new(Breakout, num_envs, seed))),
        Some("tic_tac_toe") => Ok(Box::new(VecEnv::new(TicTacToe, num_envs, seed))),
        _ => {
            #[cfg(feature = "jax-envs")]
            if let Some(env) = ruxla_env_jax::visit(name, &mut MakeImported { num_envs, seed }) {
                return Ok(env);
            }
            #[allow(unused_mut)] // Extended with the imported environments.
            let mut names: Vec<&str> = ENVS.iter().map(|(n, _)| *n).collect();
            #[cfg(feature = "jax-envs")]
            names.extend(ruxla_env_jax::MODULES);
            Err(PyValueError::new_err(format!(
                "unknown environment `{name}`; expected one of {}",
                names.join(", ")
            )))
        }
    }
}

/// The compiled `VecEnv` of an environment imported from JAX.
#[cfg(feature = "jax-envs")]
struct MakeImported {
    num_envs: usize,
    seed: i64,
}

#[cfg(feature = "jax-envs")]
impl ruxla_env::compiled::Visitor for MakeImported {
    type Output = Box<dyn AnyVecEnv>;
    fn visit<E: CompiledEnv + Clone + 'static>(&mut self, _module: &str, env: &E) -> Self::Output {
        Box::new(CompiledVecEnv::new(env.clone(), self.num_envs, self.seed))
    }
}

/// Native environments stepped in parallel on CPU threads, with NumPy
/// arrays (the Python package wraps it as `ruxla.VecEnv`).
#[pyclass(module = "ruxla._ruxla", name = "VecEnv")]
pub(crate) struct PyVecEnv {
    inner: Box<dyn AnyVecEnv>,
    obs_shape: Vec<usize>,
    /// The final observations of `step_into` where the environments cannot
    /// skip them (kept to avoid allocating them at every step).
    scratch: Vec<f32>,
}

impl PyVecEnv {
    /// Steps with `actions` into new arrays.
    fn step_with<'py>(
        &mut self,
        py: Python<'py>,
        actions: Actions<'_>,
    ) -> PyResult<StepArrays<'py>> {
        let n = self.inner.num_envs();
        let shape = self.batch_shape();
        let obs = PyArrayDyn::<f32>::zeros(py, shape.clone(), false);
        let final_obs = PyArrayDyn::<f32>::zeros(py, shape, false);
        let reward = PyArray1::<f32>::zeros(py, n, false);
        let terminated = PyArray1::<bool>::zeros(py, n, false);
        let truncated = PyArray1::<bool>::zeros(py, n, false);
        // SAFETY: the arrays were just created here, are contiguous, and no
        // other reference to them exists until they are returned, so the
        // slices are their only views while they live.
        let buffers = unsafe {
            StepBuffers {
                obs: obs.as_slice_mut()?,
                reward: reward.as_slice_mut()?,
                terminated: terminated.as_slice_mut()?,
                truncated: truncated.as_slice_mut()?,
                final_obs: final_obs.as_slice_mut()?,
            }
        };
        let inner = &mut self.inner;
        py.detach(|| inner.step_into(actions, buffers));
        Ok((obs, reward, terminated, truncated, final_obs))
    }

    /// The shape of a batch of observations.
    fn batch_shape(&self) -> Vec<usize> {
        let mut shape = vec![self.inner.num_envs()];
        shape.extend_from_slice(&self.obs_shape);
        shape
    }

    /// Checks discrete (or multi-discrete) actions, one per environment.
    fn discrete_actions<'a>(&self, actions: &'a [i32]) -> PyResult<Actions<'a>> {
        let n = self.inner.num_envs();
        // The bound of each component (one for discrete actions).
        let nvec = match self.inner.action_space() {
            ActionSpace::Discrete(k) => vec![k],
            ActionSpace::MultiDiscrete(nvec) => nvec,
            ActionSpace::Box { .. } => {
                return Err(PyValueError::new_err(
                    "the actions of this environment are continuous; use step_continuous",
                ));
            }
        };
        let dim = nvec.len();
        if actions.len() != n * dim {
            return Err(PyValueError::new_err(if dim == 1 {
                format!("expected {n} actions, got {}", actions.len())
            } else {
                format!(
                    "expected {} action components ({n} environments x {dim}), got {}",
                    n * dim,
                    actions.len()
                )
            }));
        }
        for (i, a) in actions.iter().enumerate() {
            let bound = nvec[i % dim];
            if usize::try_from(*a).map_or(true, |a| a >= bound) {
                return Err(PyValueError::new_err(format!(
                    "action {a} is out of range; expected 0 to {}",
                    bound - 1
                )));
            }
        }
        Ok(
            if dim == 1 && matches!(self.inner.action_space(), ActionSpace::Discrete(_)) {
                Actions::Discrete(actions)
            } else {
                Actions::MultiDiscrete { data: actions, dim }
            },
        )
    }

    /// Checks continuous actions, `prod(shape)` elements per environment.
    fn continuous_actions<'a>(&self, data: &'a [f32]) -> PyResult<Actions<'a>> {
        let n = self.inner.num_envs();
        let dim = match self.inner.action_space() {
            ActionSpace::Box { shape, .. } => shape.iter().product::<usize>(),
            ActionSpace::Discrete(_) | ActionSpace::MultiDiscrete(_) => {
                return Err(PyValueError::new_err(
                    "the actions of this environment are discrete; use step",
                ));
            }
        };
        if data.len() != n * dim {
            return Err(PyValueError::new_err(format!(
                "expected {} action elements ({n} environments x {dim}), got {}",
                n * dim,
                data.len()
            )));
        }
        Ok(Actions::Continuous { data, dim })
    }

    /// Steps with `actions` into the caller's arrays, without the final
    /// observations.
    fn step_into_with(
        &mut self,
        py: Python<'_>,
        actions: Actions<'_>,
        mut out: OutArrays<'_>,
    ) -> PyResult<()> {
        let n = self.inner.num_envs();
        let len: usize = self.obs_shape.iter().product();
        let (obs, reward, terminated, truncated) = (
            out.obs.as_slice_mut()?,
            out.reward.as_slice_mut()?,
            out.terminated.as_slice_mut()?,
            out.truncated.as_slice_mut()?,
        );
        if obs.len() != n * len {
            return Err(PyValueError::new_err(format!(
                "obs has {} elements; expected {} ({n} environments x {len})",
                obs.len(),
                n * len
            )));
        }
        if reward.len() != n || terminated.len() != n || truncated.len() != n {
            return Err(PyValueError::new_err(format!(
                "reward, terminated, and truncated must have {n} elements"
            )));
        }
        let (inner, scratch) = (&mut self.inner, &mut self.scratch);
        py.detach(|| {
            inner.step_without_final(actions, obs, reward, terminated, truncated, scratch)
        });
        Ok(())
    }
}

/// The caller's arrays of `step_into`: `(obs, reward, terminated,
/// truncated)`, borrowed writable (NumPy rejects arrays borrowed elsewhere).
struct OutArrays<'py> {
    obs: PyReadwriteArrayDyn<'py, f32>,
    reward: PyReadwriteArray1<'py, f32>,
    terminated: PyReadwriteArray1<'py, bool>,
    truncated: PyReadwriteArray1<'py, bool>,
}

#[pymethods]
impl PyVecEnv {
    /// Creates `num_envs` environments named `name` and resets them;
    /// environment `i` starts from the key `fold_in(key(seed), i)`.
    /// `num_threads` defaults to the number of available cores. With
    /// `compiled`, the reference environments are those compiled ahead of
    /// time (`ruxla-env-aot`), otherwise the generic ones on `Native`. With
    /// `library`, the environment is the module `name` of that shared library
    /// (built by `ruxla.compile_env`).
    #[new]
    #[pyo3(signature = (name, num_envs, seed = 0, num_threads = None, compiled = true, library = None))]
    fn new(
        py: Python<'_>,
        name: &str,
        num_envs: usize,
        seed: i64,
        num_threads: Option<usize>,
        compiled: bool,
        library: Option<PathBuf>,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be positive"));
        }
        if num_threads == Some(0) {
            return Err(PyValueError::new_err("num_threads must be positive"));
        }
        let mut inner: Box<dyn AnyVecEnv> = match library {
            Some(path) => {
                let lib = self::library(&path)?;
                Box::new(
                    py.detach(|| lib.create(name, num_envs, seed))
                        .map_err(|e| PyValueError::new_err(e.to_string()))?,
                )
            }
            None => py.detach(|| make(name, num_envs, seed, compiled))?,
        };
        if let Some(threads) = num_threads {
            inner.set_num_threads(threads);
        }
        let obs_shape = inner.obs_shape();
        Ok(Self {
            inner,
            obs_shape,
            scratch: Vec::new(),
        })
    }

    /// The name of the environment, such as `"CartPole-v1"`.
    #[getter]
    fn name(&self) -> &str {
        self.inner.name()
    }

    /// The number of environments.
    #[getter]
    fn num_envs(&self) -> usize {
        self.inner.num_envs()
    }

    /// The number of discrete actions (`0..num_actions`).
    #[getter]
    fn num_actions(&self) -> usize {
        self.inner.num_actions()
    }

    /// The shape of one observation.
    #[getter]
    fn obs_shape(&self) -> Vec<usize> {
        self.obs_shape.clone()
    }

    /// The number of threads that step the environments (the caller
    /// included).
    #[getter]
    fn num_threads(&self) -> usize {
        self.inner.num_threads()
    }

    /// Changes the number of threads.
    #[setter]
    fn set_num_threads(&mut self, threads: usize) -> PyResult<()> {
        if threads == 0 {
            return Err(PyValueError::new_err("num_threads must be positive"));
        }
        self.inner.set_num_threads(threads);
        Ok(())
    }

    /// Starts new episodes in every environment and returns the
    /// observations: with a seed, as when created with that seed; without
    /// one, from each environment's key.
    #[pyo3(signature = (seed = None))]
    fn reset<'py>(
        &mut self,
        py: Python<'py>,
        seed: Option<i64>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let inner = &mut self.inner;
        py.detach(|| inner.reset(seed));
        self.observations(py)
    }

    /// The current observations.
    fn observations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let obs = PyArrayDyn::<f32>::zeros(py, self.batch_shape(), false);
        // SAFETY: as in `step`, the array was just created and has no other
        // views.
        let out = unsafe { obs.as_slice_mut()? };
        let inner = &self.inner;
        py.detach(|| inner.obs_into(out));
        Ok(obs)
    }

    /// Steps every environment with its action (an `int32` array with one
    /// action per environment), resetting the episodes that end.
    ///
    /// Returns new arrays `(obs, reward, terminated, truncated, final_obs)`;
    /// `final_obs` holds the observations reached by the step, before any
    /// reset.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i32>,
    ) -> PyResult<StepArrays<'py>> {
        let actions = self.discrete_actions(actions.as_slice()?)?;
        self.step_with(py, actions)
    }

    /// [`step`](Self::step) into arrays the caller owns and reuses, without
    /// the final observations: `obs` of `num_envs * obs_len` floats and
    /// `reward`, `terminated`, and `truncated` of `num_envs` elements, all
    /// C-contiguous. The environments do not compute the observations
    /// reached before a reset, and nothing is allocated per step.
    fn step_into<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i32>,
        obs: PyReadwriteArrayDyn<'py, f32>,
        reward: PyReadwriteArray1<'py, f32>,
        terminated: PyReadwriteArray1<'py, bool>,
        truncated: PyReadwriteArray1<'py, bool>,
    ) -> PyResult<()> {
        let actions = self.discrete_actions(actions.as_slice()?)?;
        let out = OutArrays {
            obs,
            reward,
            terminated,
            truncated,
        };
        self.step_into_with(py, actions, out)
    }

    /// [`step_into`](Self::step_into) with continuous actions (as
    /// [`step_continuous`](Self::step_continuous)).
    fn step_into_continuous<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, f32>,
        obs: PyReadwriteArrayDyn<'py, f32>,
        reward: PyReadwriteArray1<'py, f32>,
        terminated: PyReadwriteArray1<'py, bool>,
        truncated: PyReadwriteArray1<'py, bool>,
    ) -> PyResult<()> {
        let actions = self.continuous_actions(actions.as_slice()?)?;
        let out = OutArrays {
            obs,
            reward,
            terminated,
            truncated,
        };
        self.step_into_with(py, actions, out)
    }

    /// The legal action masks of every environment (`bool[num_envs,
    /// num_joint_actions]`), or `None` if the environment has none.
    fn legal_action_mask<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArrayDyn<bool>>>> {
        let joint = self.inner.action_space().mask_len();
        let masks = PyArrayDyn::<bool>::zeros(py, vec![self.inner.num_envs(), joint], false);
        // SAFETY: the array was just created and has no other views.
        let out = unsafe { masks.as_slice_mut()? };
        let inner = &self.inner;
        let some = py.detach(|| inner.legal_action_masks(out));
        Ok(some.then_some(masks))
    }

    /// Steps every environment with a continuous action: a flat `float32`
    /// array of `num_envs * prod(shape)` elements (clipped by the
    /// environment as gymnax does).
    fn step_continuous<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<StepArrays<'py>> {
        let actions = self.continuous_actions(actions.as_slice()?)?;
        self.step_with(py, actions)
    }

    /// The actions: `("discrete", n)` or `("box", low, high, shape)`.
    #[getter]
    fn action_space<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        use pyo3::IntoPyObject;
        match self.inner.action_space() {
            ActionSpace::Discrete(n) => ("discrete", n).into_pyobject(py),
            ActionSpace::MultiDiscrete(nvec) => ("multi_discrete", nvec).into_pyobject(py),
            ActionSpace::Box { low, high, shape } => ("box", low, high, shape).into_pyobject(py),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "<ruxla VecEnv {} x {} on {} threads>",
            self.inner.name(),
            self.inner.num_envs(),
            self.inner.num_threads()
        )
    }
}
