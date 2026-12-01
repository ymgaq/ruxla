//! `VecEnv`: many native environments stepped in parallel.

use ruxla_core::random::{self, Key};
use ruxla_core::{Array, Backend, Element, Native, leaves};

use crate::compiled::{CompiledEnv, split_key};
use crate::pool::Pool;
use crate::{ActionValue, Actions, Environment};

/// The fewest environments in one chunk of a parallel step: a step takes a
/// fraction of a microsecond, so smaller chunks would cost more to hand out
/// than to run.
const MIN_ENVS_PER_CHUNK: usize = 8;

/// A raw pointer that may be shared between the threads of a step, which
/// access disjoint ranges of the buffer it points to.
#[derive(Clone, Copy)]
struct SharedPtr<T>(*mut T);

// SAFETY: the threads of a step only access disjoint ranges (one chunk
// each), and the step waits for all of them before the buffer is used again.
unsafe impl<T: Send> Send for SharedPtr<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for SharedPtr<T> {}

impl<T> SharedPtr<T> {
    /// The elements `range` of the buffer.
    ///
    /// # Safety
    ///
    /// The range must be in bounds, and no other thread may access it while
    /// the slice lives.
    #[allow(clippy::mut_from_ref)] // disjoint ranges per thread, see above
    unsafe fn slice(&self, range: std::ops::Range<usize>) -> &mut [T] {
        // SAFETY: guaranteed by the caller.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(range.start), range.len()) }
    }
}

/// The result of [`VecEnv::step`]: one entry per environment.
#[derive(Clone, Debug)]
pub struct VecStep<O> {
    /// The next observations (after a reset where an episode ended).
    pub obs: Vec<O>,
    /// The rewards.
    pub reward: Vec<f32>,
    /// Whether each episode ended in a terminal state.
    pub terminated: Vec<bool>,
    /// Whether each episode reached its time limit.
    pub truncated: Vec<bool>,
    /// The observations reached by the step, before any reset (the same as
    /// `obs` where the episode goes on).
    pub final_obs: Vec<O>,
}

/// A native observation that can be copied into a flat `f32` buffer, for
/// [`VecEnv::step_into`] (which the NumPy arrays of the Python package use).
pub trait FlatObs {
    /// The shape of the observation.
    fn shape(&self) -> Vec<usize>;

    /// Writes the elements, converted to `f32`, in row-major order.
    ///
    /// # Panics
    ///
    /// Panics if `out` does not have one element per element of the
    /// observation.
    fn write_f32(&self, out: &mut [f32]);
}

impl<T: Element> FlatObs for Array<Native, T> {
    fn shape(&self) -> Vec<usize> {
        self.native().shape().dims().to_vec()
    }

    #[inline]
    fn write_f32(&self, out: &mut [f32]) {
        let data = self.native().data();
        assert_eq!(
            out.len(),
            data.len(),
            "an observation buffer of the wrong size"
        );
        for (o, x) in out.iter_mut().zip(data) {
            *o = Native::cast::<T, f32>(*x);
        }
    }
}

impl<T: Element> FlatObs for ruxla_core::Scalar<Native, T> {
    fn shape(&self) -> Vec<usize> {
        Vec::new()
    }

    #[inline]
    fn write_f32(&self, out: &mut [f32]) {
        assert_eq!(out.len(), 1, "an observation buffer of the wrong size");
        out[0] = Native::cast::<T, f32>(self.value());
    }
}

/// Implements [`FlatObs`] for an observation struct of several fields (for
/// `Native`): the fields, in the order given, flattened one after another,
/// with the shape `[total size]`.
///
/// # Examples
///
/// ```
/// use ruxla_core::{Array, Backend, I32, Native, Tree};
/// use ruxla_env::FlatObs;
///
/// #[derive(Clone, Tree)]
/// struct Obs<B: Backend> {
///     grid: Array<B, f32>,
///     steps: I32<B>,
/// }
/// ruxla_env::flat_obs!(Obs { grid, steps });
///
/// let obs = Obs::<Native> { grid: Array::from_slice(&[1.0, 2.0], [2]), steps: I32::new(7) };
/// let mut out = [0.0; 3];
/// obs.write_f32(&mut out);
/// assert_eq!((obs.shape(), out), (vec![3], [1.0, 2.0, 7.0]));
/// ```
#[macro_export]
macro_rules! flat_obs {
    ($ty:ident { $($field:ident),+ $(,)? }) => {
        impl $crate::FlatObs for $ty<::ruxla_core::Native> {
            fn shape(&self) -> ::std::vec::Vec<usize> {
                let mut n = 0usize;
                $(n += $crate::FlatObs::shape(&self.$field).iter().product::<usize>();)+
                ::std::vec![n]
            }

            fn write_f32(&self, out: &mut [f32]) {
                let mut at = 0usize;
                $(
                    let len: usize = $crate::FlatObs::shape(&self.$field).iter().product();
                    $crate::FlatObs::write_f32(&self.$field, &mut out[at..at + len]);
                    at += len;
                )+
                assert_eq!(at, out.len(), "an observation buffer of the wrong size");
            }
        }
    };
}

/// Buffers that [`VecEnv::step_into`] writes the results of a step to, one
/// entry per environment; `obs` and `final_obs` hold the flat observations
/// ([`FlatObs`]) environment after environment.
#[derive(Debug)]
pub struct StepBuffers<'a> {
    /// The next observations (after a reset where an episode ended).
    pub obs: &'a mut [f32],
    /// The rewards.
    pub reward: &'a mut [f32],
    /// Whether each episode ended in a terminal state.
    pub terminated: &'a mut [bool],
    /// Whether each episode reached its time limit.
    pub truncated: &'a mut [bool],
    /// The observations reached by the step, before any reset.
    pub final_obs: &'a mut [f32],
}

/// The results of one environment's step, as `VecEnv::step_with` hands them
/// to its sink.
struct EnvStep<'a, O> {
    obs: &'a O,
    final_obs: &'a O,
    reward: f32,
    terminated: bool,
    truncated: bool,
}

/// A batch of native environments, stepped in parallel and reset
/// automatically ([`Environment::step`]).
///
/// The environments are split into chunks run by a pool of worker threads
/// (one per available core by default), which wait for the next step by
/// spinning briefly, so that a step costs little more than its computation.
///
/// Each environment has its own key, split at every step as PureJaxRL does
/// (`key, step_key = split(key)`).
///
/// # Examples
///
/// ```
/// use ruxla_env::{CartPole, VecEnv};
///
/// let mut envs = VecEnv::new(CartPole, 8, 0);
/// let step = envs.step(&[1; 8]);
/// assert_eq!(step.reward, [1.0; 8]);
/// assert_eq!(envs.obs_f32().len(), 8 * 4);
/// ```
#[derive(Debug)]
pub struct VecEnv<E: Environment> {
    env: E,
    params: E::Params<Native>,
    keys: Vec<Key<Native>>,
    states: Vec<E::State<Native>>,
    /// The results of the last step (or the reset observations), written in
    /// place by the parallel tasks.
    last: VecStep<E::Obs<Native>>,
    pool: Pool,
}

impl<E> VecEnv<E>
where
    E: Environment,
    E::State<Native>: Send + Sync,
    E::Params<Native>: Sync,
    E::Obs<Native>: Send + Sync,
{
    /// Creates `num_envs` environments with the default parameters and
    /// resets them; environment `i` starts from the key
    /// `fold_in(key(seed), i)`, which it splits into its key and the key of
    /// the reset.
    pub fn new(env: E, num_envs: usize, seed: i64) -> Self {
        let params = env.default_params::<Native>();
        Self::with_params(env, params, num_envs, seed)
    }

    /// Creates environments with the given parameters (see [`VecEnv::new`]).
    pub fn with_params(env: E, params: E::Params<Native>, num_envs: usize, seed: i64) -> Self {
        let threads = default_threads(num_envs);
        let mut envs = Self {
            env,
            params,
            keys: Vec::new(),
            states: Vec::new(),
            last: VecStep {
                obs: Vec::new(),
                reward: Vec::new(),
                terminated: Vec::new(),
                truncated: Vec::new(),
                final_obs: Vec::new(),
            },
            pool: Pool::new(threads - 1),
        };
        envs.keys = Self::seed_keys(num_envs, seed);
        envs.reset_from_keys();
        envs
    }

    /// The keys `fold_in(key(seed), i)`.
    fn seed_keys(num_envs: usize, seed: i64) -> Vec<Key<Native>> {
        let root = random::key::<Native>(seed);
        (0..num_envs)
            .map(|i| random::fold_in(&root, i as u32))
            .collect()
    }

    /// Starts new episodes in every environment.
    ///
    /// With a seed, the environments start over as in [`VecEnv::new`] with
    /// that seed. Without one, each environment splits its current key
    /// (`key, reset_key = split(key)`) and resets with the second half, so
    /// that the new episodes depend on the steps taken before.
    ///
    /// # Examples
    ///
    /// ```
    /// use ruxla_env::{CartPole, VecEnv};
    ///
    /// let mut envs = VecEnv::new(CartPole, 4, 7);
    /// let start = envs.obs_f32();
    /// envs.step(&[0; 4]);
    /// envs.reset(Some(7));
    /// assert_eq!(envs.obs_f32(), start);
    /// ```
    pub fn reset(&mut self, seed: Option<i64>) {
        if let Some(seed) = seed {
            self.keys = Self::seed_keys(self.num_envs(), seed);
        }
        self.reset_from_keys();
    }

    /// Splits every key and resets each environment with the second half.
    fn reset_from_keys(&mut self) {
        let n = self.keys.len();
        self.states.clear();
        self.last.obs.clear();
        self.last.final_obs.clear();
        for key in &mut self.keys {
            let (next, reset_key) = random::split2(key);
            *key = next;
            let (obs, state) = self.env.reset(reset_key, &self.params);
            self.states.push(state);
            self.last.final_obs.push(obs.clone());
            self.last.obs.push(obs);
        }
        self.last.reward = vec![0.0; n];
        self.last.terminated = vec![false; n];
        self.last.truncated = vec![false; n];
    }

    /// The number of environments.
    pub fn num_envs(&self) -> usize {
        self.states.len()
    }

    /// The environment.
    pub fn env(&self) -> &E {
        &self.env
    }

    /// The current states.
    pub fn states(&self) -> &[E::State<Native>] {
        &self.states
    }

    /// The current observations.
    pub fn obs(&self) -> &[E::Obs<Native>] {
        &self.last.obs
    }

    /// The current observations as one contiguous buffer: the leaves of each
    /// observation converted to `f32`, environment after environment.
    pub fn obs_f32(&self) -> Vec<f32> {
        let mut out = Vec::new();
        for o in &self.last.obs {
            for l in leaves(o) {
                out.extend(
                    l.convert(ruxla_core::DType::F32)
                        .as_slice::<f32>()
                        .expect("converted to f32"),
                );
            }
        }
        out
    }

    /// The shape of one observation (that of the first environment), or
    /// `None` if there are no environments.
    pub fn obs_shape(&self) -> Option<Vec<usize>>
    where
        E::Obs<Native>: FlatObs,
    {
        self.last.obs.first().map(FlatObs::shape)
    }

    /// The number of elements of one observation in the flat buffers of
    /// [`VecEnv::step_into`] and [`VecEnv::obs_into`].
    pub fn obs_len(&self) -> usize
    where
        E::Obs<Native>: FlatObs,
    {
        self.obs_shape().map_or(0, |s| s.iter().product())
    }

    /// Writes the current observations to a flat buffer, environment after
    /// environment.
    ///
    /// # Panics
    ///
    /// Panics if the buffer does not have [`VecEnv::obs_len`] elements per
    /// environment.
    pub fn obs_into(&self, out: &mut [f32])
    where
        E::Obs<Native>: FlatObs,
    {
        let len = self.obs_len();
        assert_eq!(
            out.len(),
            self.num_envs() * len,
            "an observation buffer of the wrong size"
        );
        for (i, o) in self.last.obs.iter().enumerate() {
            o.write_f32(&mut out[i * len..(i + 1) * len]);
        }
    }

    /// Uses `threads` threads (the caller included) for the steps.
    ///
    /// # Panics
    ///
    /// Panics if `threads` is zero.
    pub fn set_num_threads(&mut self, threads: usize) {
        assert!(threads > 0, "a VecEnv needs at least one thread");
        self.pool = Pool::new(threads - 1);
    }

    /// Writes the legal action mask of every environment
    /// ([`Environment::legal_action_mask`], flattened, environment after
    /// environment) to `out` and returns `true`, or returns `false` if the
    /// environment has none.
    ///
    /// # Panics
    ///
    /// Panics if `out` has the wrong size.
    pub fn legal_action_masks_into(&self, out: &mut [bool]) -> bool {
        let joint = self.env.action_space().mask_len();
        assert_eq!(
            out.len(),
            self.num_envs() * joint,
            "a mask buffer of the wrong size"
        );
        for (i, s) in self.states.iter().enumerate() {
            let Some(m) = self.env.legal_action_mask(s) else {
                return false;
            };
            out[i * joint..(i + 1) * joint].copy_from_slice(&m.to_vec());
        }
        true
    }

    /// The number of threads that step the environments.
    pub fn num_threads(&self) -> usize {
        self.pool.num_threads()
    }

    /// Steps every environment with its action, in parallel, resetting the
    /// episodes that end, and returns the results (kept until the next
    /// step).
    ///
    /// # Panics
    ///
    /// Panics if the number of actions differs from the number of
    /// environments.
    pub fn step(&mut self, actions: &[i32]) -> &VecStep<E::Obs<Native>> {
        self.step_actions(Actions::Discrete(actions))
    }

    /// [`VecEnv::step`] with actions of any kind (continuous actions as
    /// a flat buffer).
    ///
    /// # Panics
    ///
    /// Panics if the number or kind of actions is wrong.
    pub fn step_actions(&mut self, actions: Actions<'_>) -> &VecStep<E::Obs<Native>> {
        self.step_with(actions, |_, _| {});
        &self.last
    }

    /// Like [`VecEnv::step`], and also writes the results to flat buffers
    /// from the threads that step the environments, so that the copy runs in
    /// parallel too.
    ///
    /// # Panics
    ///
    /// Panics if the number of actions differs from the number of
    /// environments, or a buffer has the wrong size.
    ///
    /// # Examples
    ///
    /// ```
    /// use ruxla_env::{CartPole, StepBuffers, VecEnv};
    ///
    /// let mut envs = VecEnv::new(CartPole, 2, 0);
    /// let (mut obs, mut final_obs) = ([0.0; 8], [0.0; 8]);
    /// let (mut reward, mut terminated, mut truncated) = ([0.0; 2], [false; 2], [false; 2]);
    /// envs.step_into(
    ///     &[0, 1],
    ///     StepBuffers {
    ///         obs: &mut obs,
    ///         reward: &mut reward,
    ///         terminated: &mut terminated,
    ///         truncated: &mut truncated,
    ///         final_obs: &mut final_obs,
    ///     },
    /// );
    /// assert_eq!(reward, [1.0; 2]);
    /// assert_eq!(obs.to_vec(), envs.obs_f32());
    /// ```
    pub fn step_into(&mut self, actions: &[i32], out: StepBuffers<'_>)
    where
        E::Obs<Native>: FlatObs,
    {
        self.step_into_actions(Actions::Discrete(actions), out);
    }

    /// [`VecEnv::step_into`] with actions of any kind.
    ///
    /// # Panics
    ///
    /// Panics if the number or kind of actions is wrong, or a buffer has the
    /// wrong size.
    pub fn step_into_actions(&mut self, actions: Actions<'_>, out: StepBuffers<'_>)
    where
        E::Obs<Native>: FlatObs,
    {
        let n = self.num_envs();
        let len = self.obs_len();
        assert_eq!(
            out.obs.len(),
            n * len,
            "an observation buffer of the wrong size"
        );
        assert_eq!(
            out.final_obs.len(),
            n * len,
            "an observation buffer of the wrong size"
        );
        assert_eq!(out.reward.len(), n, "a reward buffer of the wrong size");
        assert_eq!(
            out.terminated.len(),
            n,
            "a termination buffer of the wrong size"
        );
        assert_eq!(
            out.truncated.len(),
            n,
            "a truncation buffer of the wrong size"
        );
        let obs = SharedPtr(out.obs.as_mut_ptr());
        let final_obs = SharedPtr(out.final_obs.as_mut_ptr());
        let reward = SharedPtr(out.reward.as_mut_ptr());
        let terminated = SharedPtr(out.terminated.as_mut_ptr());
        let truncated = SharedPtr(out.truncated.as_mut_ptr());
        self.step_with(actions, |i, st| {
            // SAFETY: entry `i < n` of each buffer (in bounds by the checks
            // above) is written only by the thread that stepped environment
            // `i`, and the buffers are borrowed mutably for the whole step.
            unsafe {
                st.obs.write_f32(obs.slice(i * len..(i + 1) * len));
                st.final_obs
                    .write_f32(final_obs.slice(i * len..(i + 1) * len));
                reward.slice(i..i + 1)[0] = st.reward;
                terminated.slice(i..i + 1)[0] = st.terminated;
                truncated.slice(i..i + 1)[0] = st.truncated;
            }
        });
    }

    /// Steps every environment in parallel, storing the results in
    /// `self.last`; `sink(i, results)` runs on the thread that stepped
    /// environment `i`, right after its step.
    fn step_with<F>(&mut self, actions: Actions<'_>, sink: F)
    where
        F: Fn(usize, EnvStep<'_, E::Obs<Native>>) + Sync,
    {
        let n = self.num_envs();
        assert_eq!(actions.len(), n, "one action per environment");
        let chunks = self
            .pool
            .num_threads()
            .min(n.div_ceil(MIN_ENVS_PER_CHUNK))
            .max(1);
        let per_chunk = n.div_ceil(chunks);
        let (env, params) = (&self.env, &self.params);
        let keys = SharedPtr(self.keys.as_mut_ptr());
        let states = SharedPtr(self.states.as_mut_ptr());
        let obs = SharedPtr(self.last.obs.as_mut_ptr());
        let final_obs = SharedPtr(self.last.final_obs.as_mut_ptr());
        let reward = SharedPtr(self.last.reward.as_mut_ptr());
        let terminated = SharedPtr(self.last.terminated.as_mut_ptr());
        let truncated = SharedPtr(self.last.truncated.as_mut_ptr());
        let sink = &sink;
        self.pool.run(chunks, &|c| {
            let range = c * per_chunk..((c + 1) * per_chunk).min(n);
            // SAFETY: the chunks are disjoint ranges of the buffers, which
            // have `n` elements and are not otherwise accessed during the
            // run; `Pool::run` returns after every chunk is done.
            let (keys, states, obs, final_obs, reward, terminated, truncated) = unsafe {
                (
                    keys.slice(range.clone()),
                    states.slice(range.clone()),
                    obs.slice(range.clone()),
                    final_obs.slice(range.clone()),
                    reward.slice(range.clone()),
                    terminated.slice(range.clone()),
                    truncated.slice(range.clone()),
                )
            };
            for i in 0..range.len() {
                let a =
                    <E::Action<Native> as ActionValue<Native>>::from_flat(actions, range.start + i);
                let (next, step_key) = random::split2(&keys[i]);
                keys[i] = next;
                let st = env.step(step_key, &states[i], a, params);
                states[i] = st.state;
                obs[i] = st.obs;
                final_obs[i] = st.final_observation;
                reward[i] = st.reward.value();
                terminated[i] = st.terminated.value();
                truncated[i] = st.truncated.value();
                sink(
                    range.start + i,
                    EnvStep {
                        obs: &obs[i],
                        final_obs: &final_obs[i],
                        reward: reward[i],
                        terminated: terminated[i],
                        truncated: truncated[i],
                    },
                );
            }
        });
    }
}

/// A batch of environments compiled ahead of time ([`CompiledEnv`]),
/// stepped in parallel and reset automatically, like [`VecEnv`] (the same
/// keys, so the same trajectories as a `VecEnv` of the environment).
///
/// # Examples
///
/// ```
/// use ruxla_env::compiled::{CompiledEnv, StepInfo};
/// use ruxla_env::{CompiledVecEnv, StepBuffers};
///
/// # fn run<C: CompiledEnv>(env: C) {
/// let mut envs = CompiledVecEnv::new(env, 8, 0);
/// let len = envs.obs_len();
/// let (mut obs, mut final_obs) = (vec![0.0; 8 * len], vec![0.0; 8 * len]);
/// let (mut reward, mut terminated, mut truncated) = ([0.0; 8], [false; 8], [false; 8]);
/// envs.step_into(
///     &[0; 8],
///     StepBuffers {
///         obs: &mut obs,
///         reward: &mut reward,
///         terminated: &mut terminated,
///         truncated: &mut truncated,
///         final_obs: &mut final_obs,
///     },
/// );
/// # }
/// ```
#[derive(Debug)]
pub struct CompiledVecEnv<C: CompiledEnv> {
    env: C,
    keys: Vec<[u32; 2]>,
    states: Vec<C::State>,
    obs: Vec<C::Obs>,
    pool: Pool,
}

impl<C: CompiledEnv> CompiledVecEnv<C>
where
    C::State: Send,
    C::Obs: Send,
{
    /// Creates `num_envs` environments and resets them, with the keys of
    /// [`VecEnv::new`].
    pub fn new(env: C, num_envs: usize, seed: i64) -> Self {
        let mut envs = Self {
            env,
            keys: Vec::new(),
            states: Vec::new(),
            obs: Vec::new(),
            pool: Pool::new(default_threads(num_envs) - 1),
        };
        envs.keys = Self::seed_keys(num_envs, seed);
        envs.reset_from_keys();
        envs
    }

    /// The keys `fold_in(key(seed), i)`.
    fn seed_keys(num_envs: usize, seed: i64) -> Vec<[u32; 2]> {
        let root = random::key::<Native>(seed);
        (0..num_envs)
            .map(|i| {
                let k = random::fold_in(&root, i as u32).data().to_vec();
                [k[0], k[1]]
            })
            .collect()
    }

    /// Starts new episodes in every environment (see [`VecEnv::reset`]).
    pub fn reset(&mut self, seed: Option<i64>) {
        if let Some(seed) = seed {
            self.keys = Self::seed_keys(self.num_envs(), seed);
        }
        self.reset_from_keys();
    }

    fn reset_from_keys(&mut self) {
        self.states.clear();
        self.obs.clear();
        for key in &mut self.keys {
            let (next, reset_key) = split_key(*key);
            *key = next;
            let (obs, state) = self.env.reset(reset_key);
            self.states.push(state);
            self.obs.push(obs);
        }
    }

    /// The number of environments.
    pub fn num_envs(&self) -> usize {
        self.states.len()
    }

    /// The environment.
    pub fn env(&self) -> &C {
        &self.env
    }

    /// The current states.
    pub fn states(&self) -> &[C::State] {
        &self.states
    }

    /// The number of elements of one observation.
    pub fn obs_len(&self) -> usize {
        self.env.obs_len()
    }

    /// Writes the current observations to a flat buffer, environment after
    /// environment.
    ///
    /// # Panics
    ///
    /// Panics if the buffer does not have [`CompiledVecEnv::obs_len`]
    /// elements per environment.
    pub fn obs_into(&self, out: &mut [f32]) {
        let len = self.obs_len();
        assert_eq!(
            out.len(),
            self.num_envs() * len,
            "an observation buffer of the wrong size"
        );
        for (i, o) in self.obs.iter().enumerate() {
            self.env.obs_into(o, &mut out[i * len..(i + 1) * len]);
        }
    }

    /// Uses `threads` threads (the caller included) for the steps.
    ///
    /// # Panics
    ///
    /// Panics if `threads` is zero.
    pub fn set_num_threads(&mut self, threads: usize) {
        assert!(threads > 0, "a VecEnv needs at least one thread");
        self.pool = Pool::new(threads - 1);
    }

    /// Writes the legal action mask of every environment to `out` (see
    /// [`VecEnv::legal_action_masks_into`]).
    ///
    /// # Panics
    ///
    /// Panics if `out` has the wrong size.
    pub fn legal_action_masks_into(&self, out: &mut [bool]) -> bool {
        let joint = self.env.action_space().mask_len();
        assert_eq!(
            out.len(),
            self.num_envs() * joint,
            "a mask buffer of the wrong size"
        );
        for (i, s) in self.states.iter().enumerate() {
            if !self
                .env
                .legal_action_mask(s, &mut out[i * joint..(i + 1) * joint])
            {
                return false;
            }
        }
        true
    }

    /// The number of threads that step the environments.
    pub fn num_threads(&self) -> usize {
        self.pool.num_threads()
    }

    /// Steps every environment with its action, in parallel, resetting the
    /// episodes that end, and writes the results to flat buffers (see
    /// [`VecEnv::step_into`]).
    ///
    /// # Panics
    ///
    /// Panics if the number of actions differs from the number of
    /// environments, or a buffer has the wrong size.
    pub fn step_into(&mut self, actions: &[i32], out: StepBuffers<'_>) {
        self.step_into_actions(Actions::Discrete(actions), out);
    }

    /// [`CompiledVecEnv::step_into_actions`] without the final observations:
    /// the step is the one without them ([`CompiledEnv::step_in_place`]), so
    /// the generated code does not compute the observation reached before a
    /// reset, and only the next observations are converted to `obs`.
    ///
    /// # Panics
    ///
    /// Panics if the number or kind of actions is wrong, or a buffer has the
    /// wrong size.
    pub fn step_into_without_final(
        &mut self,
        actions: Actions<'_>,
        obs_out: &mut [f32],
        reward: &mut [f32],
        terminated: &mut [bool],
        truncated: &mut [bool],
    ) {
        let n = self.num_envs();
        let len = self.obs_len();
        assert_eq!(actions.len(), n, "one action per environment");
        assert_eq!(
            obs_out.len(),
            n * len,
            "an observation buffer of the wrong size"
        );
        assert!(
            reward.len() == n && terminated.len() == n && truncated.len() == n,
            "a reward or end buffer of the wrong size"
        );
        let chunks = self
            .pool
            .num_threads()
            .min(n.div_ceil(MIN_ENVS_PER_CHUNK))
            .max(1);
        let per_chunk = n.div_ceil(chunks);
        let env = &self.env;
        let keys = SharedPtr(self.keys.as_mut_ptr());
        let states = SharedPtr(self.states.as_mut_ptr());
        let obs = SharedPtr(self.obs.as_mut_ptr());
        let obs_out = SharedPtr(obs_out.as_mut_ptr());
        let reward = SharedPtr(reward.as_mut_ptr());
        let terminated = SharedPtr(terminated.as_mut_ptr());
        let truncated = SharedPtr(truncated.as_mut_ptr());
        self.pool.run(chunks, &|c| {
            let range = c * per_chunk..((c + 1) * per_chunk).min(n);
            // SAFETY: the chunks are disjoint ranges of the buffers (of `n`
            // environments, checked above), not otherwise accessed during the
            // run; `Pool::run` returns after every chunk is done.
            let (keys, states, obs, obs_out, reward, terminated, truncated) = unsafe {
                (
                    keys.slice(range.clone()),
                    states.slice(range.clone()),
                    obs.slice(range.clone()),
                    obs_out.slice(range.start * len..range.end * len),
                    reward.slice(range.clone()),
                    terminated.slice(range.clone()),
                    truncated.slice(range.clone()),
                )
            };
            for i in 0..range.len() {
                let a = <C::Action as crate::compiled::CompiledAction>::from_flat(
                    actions,
                    range.start + i,
                );
                let (next, step_key) = split_key(keys[i]);
                keys[i] = next;
                let info = env.step_in_place(step_key, &mut states[i], a, &mut obs[i]);
                env.obs_into(&obs[i], &mut obs_out[i * len..(i + 1) * len]);
                reward[i] = info.reward;
                terminated[i] = info.terminated;
                truncated[i] = info.truncated;
            }
        });
    }

    /// [`CompiledVecEnv::step_into`] with actions of any kind.
    ///
    /// # Panics
    ///
    /// Panics if the number or kind of actions is wrong, or a buffer has the
    /// wrong size.
    pub fn step_into_actions(&mut self, actions: Actions<'_>, out: StepBuffers<'_>) {
        let n = self.num_envs();
        let len = self.obs_len();
        assert_eq!(actions.len(), n, "one action per environment");
        assert_eq!(
            out.obs.len(),
            n * len,
            "an observation buffer of the wrong size"
        );
        assert_eq!(
            out.final_obs.len(),
            n * len,
            "an observation buffer of the wrong size"
        );
        assert_eq!(out.reward.len(), n, "a reward buffer of the wrong size");
        assert_eq!(
            out.terminated.len(),
            n,
            "a termination buffer of the wrong size"
        );
        assert_eq!(
            out.truncated.len(),
            n,
            "a truncation buffer of the wrong size"
        );
        let chunks = self
            .pool
            .num_threads()
            .min(n.div_ceil(MIN_ENVS_PER_CHUNK))
            .max(1);
        let per_chunk = n.div_ceil(chunks);
        let env = &self.env;
        let keys = SharedPtr(self.keys.as_mut_ptr());
        let states = SharedPtr(self.states.as_mut_ptr());
        let obs = SharedPtr(self.obs.as_mut_ptr());
        let obs_out = SharedPtr(out.obs.as_mut_ptr());
        let final_out = SharedPtr(out.final_obs.as_mut_ptr());
        let reward = SharedPtr(out.reward.as_mut_ptr());
        let terminated = SharedPtr(out.terminated.as_mut_ptr());
        let truncated = SharedPtr(out.truncated.as_mut_ptr());
        self.pool.run(chunks, &|c| {
            let range = c * per_chunk..((c + 1) * per_chunk).min(n);
            // SAFETY: the chunks are disjoint ranges of the buffers (of `n`
            // environments, checked above), not otherwise accessed during the
            // run; `Pool::run` returns after every chunk is done.
            let (keys, states, obs, reward, terminated, truncated) = unsafe {
                (
                    keys.slice(range.clone()),
                    states.slice(range.clone()),
                    obs.slice(range.clone()),
                    reward.slice(range.clone()),
                    terminated.slice(range.clone()),
                    truncated.slice(range.clone()),
                )
            };
            // SAFETY: as above, the observation rows of this chunk.
            let (obs_out, final_out) = unsafe {
                (
                    obs_out.slice(range.start * len..range.end * len),
                    final_out.slice(range.start * len..range.end * len),
                )
            };
            let mut final_obs = obs.first().cloned();
            for i in 0..range.len() {
                let a = <C::Action as crate::compiled::CompiledAction>::from_flat(
                    actions,
                    range.start + i,
                );
                let (next, step_key) = split_key(keys[i]);
                keys[i] = next;
                let f = final_obs.as_mut().expect("a non-empty chunk");
                let info =
                    env.step_in_place_with_final(step_key, &mut states[i], a, &mut obs[i], f);
                env.obs_into(&obs[i], &mut obs_out[i * len..(i + 1) * len]);
                env.obs_into(f, &mut final_out[i * len..(i + 1) * len]);
                reward[i] = info.reward;
                terminated[i] = info.terminated;
                truncated[i] = info.truncated;
            }
        });
    }
}

/// The default number of threads for `num_envs` environments: one per
/// physical core (a second thread on a core shares its execution units and
/// slows the spinning workers), and at most one per 32 environments, below
/// which the work of a step does not pay for waking a thread.
fn default_threads(num_envs: usize) -> usize {
    let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
    let cores = physical_cores().unwrap_or(logical).clamp(1, logical);
    cores.min(num_envs.div_ceil(32)).max(1)
}

/// The number of physical cores, if known: on Linux, the distinct
/// `(physical id, core id)` pairs of `/proc/cpuinfo` (x86-64) or, where it has
/// none (AArch64), the distinct sibling sets of
/// `/sys/devices/system/cpu/cpu*/topology`; on macOS, the performance cores
/// (`hw.perflevel0.physicalcpu`, or `hw.physicalcpu` on Intel), since the
/// workers take equal chunks and an efficiency core would hold up the step.
fn physical_cores() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        linux_cpuinfo_cores().or_else(linux_sysfs_cores)
    }
    #[cfg(target_os = "macos")]
    {
        macos_sysctl("hw.perflevel0.physicalcpu").or_else(|| macos_sysctl("hw.physicalcpu"))
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

/// The distinct `(physical id, core id)` pairs of `/proc/cpuinfo`.
#[cfg(target_os = "linux")]
fn linux_cpuinfo_cores() -> Option<usize> {
    let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let mut cores = std::collections::HashSet::new();
    let mut physical = None;
    for line in info.lines() {
        let mut parts = line.splitn(2, ':');
        let (key, value) = (parts.next()?.trim(), parts.next().map(str::trim));
        match key {
            "physical id" => physical = value.map(String::from),
            "core id" => {
                cores.insert((physical.clone(), value.map(String::from)));
            }
            _ => {}
        }
    }
    (!cores.is_empty()).then_some(cores.len())
}

/// The distinct sets of hardware threads that share a core, from the
/// topology of every CPU in sysfs.
#[cfg(target_os = "linux")]
fn linux_sysfs_cores() -> Option<usize> {
    let mut cores = std::collections::HashSet::new();
    for entry in std::fs::read_dir("/sys/devices/system/cpu").ok()? {
        let path = entry.ok()?.path();
        let is_cpu = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_prefix("cpu"))
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
        if !is_cpu {
            continue;
        }
        let topology = path.join("topology");
        let siblings = std::fs::read_to_string(topology.join("core_cpus_list"))
            .or_else(|_| std::fs::read_to_string(topology.join("thread_siblings_list")));
        if let Ok(siblings) = siblings {
            cores.insert(siblings.trim().to_string());
        }
    }
    (!cores.is_empty()).then_some(cores.len())
}

/// An integer of `sysctlbyname`.
#[cfg(target_os = "macos")]
fn macos_sysctl(name: &str) -> Option<usize> {
    use std::ffi::{CString, c_char, c_int, c_void};
    unsafe extern "C" {
        // libSystem, linked into every macOS program.
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }
    let name = CString::new(name).ok()?;
    let mut value: i32 = 0;
    let mut len = std::mem::size_of::<i32>();
    // SAFETY: `name` is a NUL-terminated string, `value` is writable for
    // `len` bytes (sysctl writes at most `len` and updates it), and no new
    // value is set.
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&raw mut value).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && len == std::mem::size_of::<i32>() && value > 0).then_some(value as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_threads_follow_the_cores_and_the_environments() {
        let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
        assert_eq!(default_threads(1), 1);
        assert_eq!(default_threads(32), 1);
        assert!(default_threads(64) <= 2);
        let many = default_threads(1 << 20);
        assert!(many >= 1 && many <= logical);
        if let Some(cores) = physical_cores() {
            assert_eq!(many, cores.min(logical));
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn the_sysfs_topology_agrees_with_cpuinfo() {
        // Where both are known (x86-64), they count the same cores.
        if let (Some(a), Some(b)) = (linux_cpuinfo_cores(), linux_sysfs_cores()) {
            assert_eq!(a, b);
        }
    }
}
