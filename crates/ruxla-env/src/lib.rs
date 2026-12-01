//! Reinforcement learning environments with gymnax's API, which run as native
//! code and export to JAX.
//!
//! An environment implements [`Environment`] with code generic over the
//! backend: [`Environment::reset`] and [`Environment::step_env`] are pure
//! functions of a key, a state, an action, and parameters, and
//! [`Environment::step`] adds gymnax's automatic reset. The same code runs
//! natively (`B = Native`, also in parallel with [`VecEnv`]), with XLA
//! through [`jit`](ruxla_core::jit), compiled ahead of time to Rust
//! ([`compiled`]), and inside JAX programs after [`export`]ing it for the
//! Python package `ruxla`. Environments written in JAX can be imported
//! ([`jax_env`]) and compiled ahead of time too.
//!
//! The crate contains a few reference environments, which match the
//! originals bit for bit (or to rounding, for the floating-point physics)
//! and serve as examples: [`CartPole`], [`Acrobot`], and [`Pendulum`]
//! (gymnax's `CartPole-v1`, `Acrobot-v1`, and `Pendulum-v1`), [`Breakout`]
//! (gymnax's `Breakout-MinAtar`), and [`TicTacToe`] (Pgx's `tic_tac_toe`).
//!
//! # Examples
//!
//! ```
//! use ruxla_core::{I32, Native, random};
//! use ruxla_env::{CartPole, Environment};
//!
//! let env = CartPole;
//! let params = env.default_params::<Native>();
//! let (obs, state) = env.reset(random::key(0), &params);
//! let step = env.step(random::key(1), &state, I32::new(1), &params);
//! assert_eq!(obs.shape().to_vec(), [4]);
//! assert_eq!(step.reward.value(), 1.0);
//! ```

mod acrobot;
mod action;
mod breakout;
mod cartpole;
pub mod compiled;
pub mod dylib;
pub mod jax_env;
mod package;
mod pendulum;
mod pool;
pub mod testing;
mod tic_tac_toe;
mod vec_env;

use ruxla_core::random::{self, Key};
use ruxla_core::{Array, Backend, Bool, F32, Native, Trace, Tree, TreeDef, lax, select_tree};

pub use acrobot::{Acrobot, AcrobotParams, AcrobotState};
pub use action::{
    ActionSpace, ActionValue, Actions, MAX_MASK_ACTIONS, choose_legal, pattern_continuous,
    pattern_discrete, unravel_joint,
};
pub use breakout::{Breakout, BreakoutParams, BreakoutState};
pub use cartpole::{CartPole, CartPoleParams, CartPoleState};
pub use package::{ExportError, PackageWriter, SCHEMA_VERSION, export};
pub use pendulum::{Pendulum, PendulumParams, PendulumState};
pub use tic_tac_toe::{TicTacToe, TicTacToeState};
pub use vec_env::{CompiledVecEnv, FlatObs, StepBuffers, VecEnv, VecStep};

/// A reinforcement learning environment with gymnax's API.
///
/// The methods are generic over the backend and must be pure functions of
/// their arguments. Actions are discrete (`I32`) or continuous
/// (`Array<B, f32>`), as [`Environment::action_space`] says.
///
/// The bounds on the associated types say that a state on one backend
/// becomes the same structure on the other (`State<Native>` and
/// `State<Trace>`), which `#[derive(Tree)]` gives.
pub trait Environment: Send + Sync + 'static {
    /// The state of an episode.
    type State<B: Backend>: Tree<B, On<Native> = Self::State<Native>, On<Trace> = Self::State<Trace>>;
    /// The parameters of the environment.
    type Params<B: Backend>: Tree<B, On<Native> = Self::Params<Native>, On<Trace> = Self::Params<Trace>>;
    /// An observation.
    type Obs<B: Backend>: Tree<B, On<Native> = Self::Obs<Native>, On<Trace> = Self::Obs<Trace>>;
    /// An action: `I32<B>` for discrete actions, `Array<B, f32>` for
    /// continuous ones.
    type Action<B: Backend>: Tree<B, On<Native> = Self::Action<Native>, On<Trace> = Self::Action<Trace>>
        + ActionValue<B>
        + Clone;

    /// The name, such as `"CartPole-v1"`.
    fn name(&self) -> &str;

    /// The actions (gymnax's `action_space`).
    fn action_space(&self) -> ActionSpace;

    /// The number of discrete actions (0 for continuous actions).
    fn num_actions(&self) -> usize {
        self.action_space().num_actions()
    }

    /// The default parameters.
    fn default_params<B: Backend>(&self) -> Self::Params<B>;

    /// Starts an episode (gymnax's `reset_env`).
    fn reset<B: Backend>(
        &self,
        key: Key<B>,
        params: &Self::Params<B>,
    ) -> (Self::Obs<B>, Self::State<B>);

    /// Advances an episode by one step, without resetting.
    fn step_env<B: Backend>(
        &self,
        key: Key<B>,
        state: &Self::State<B>,
        action: Self::Action<B>,
        params: &Self::Params<B>,
    ) -> Transition<B, Self::State<B>, Self::Obs<B>>;

    /// Whether `step_env` uses its key (the default). An environment whose
    /// steps are deterministic returns `false`, so that `step` natively
    /// splits the key only when the episode ends and the reset needs it;
    /// the results are the same (`testing::check_backends` compares the
    /// native results with the traced ones, which always split).
    fn step_env_uses_key(&self) -> bool {
        true
    }

    /// Whether the episode reached its time limit.
    fn is_truncated<B: Backend>(&self, state: &Self::State<B>, params: &Self::Params<B>)
    -> Bool<B>;

    /// The legal actions in `state`, for environments that have them (board
    /// games, Jumanji): a mask over the joint actions (shape `[n]`, or
    /// `nvec` for multi-discrete actions); `None` (the default) if every
    /// action is legal. Tests and benchmarks take legal actions with
    /// [`choose_legal`]. Environments with more joint actions than
    /// [`MAX_MASK_ACTIONS`] have no mask ([`ActionSpace::mask_len`] is 0).
    fn legal_action_mask<B: Backend>(&self, state: &Self::State<B>) -> Option<Array<B, bool>> {
        let _ = state;
        None
    }

    /// Advances an episode by one step and starts a new one if it ended, as
    /// gymnax's `Environment.step` does: the key is split in two, both
    /// `step_env` and `reset` are computed, and the reset state and
    /// observation are selected where the episode ended. Natively, the reset
    /// is computed only when the episode ends ([`lax::select_with`]), with
    /// the same results.
    fn step<B: Backend>(
        &self,
        key: Key<B>,
        state: &Self::State<B>,
        action: Self::Action<B>,
        params: &Self::Params<B>,
    ) -> Step<B, Self::State<B>, Self::Obs<B>> {
        let lazy = B::FAST_PATHS && !self.step_env_uses_key();
        let (key_step, key_reset) = if lazy {
            // The key is split below if the reset needs it; `step_env`
            // ignores the key it gets.
            (key.clone(), None)
        } else {
            let (a, b) = random::split2(&key);
            (a, Some(b))
        };
        let t = self.step_env(key_step, state, action, params);
        let truncated = self.is_truncated(&t.state, params);
        let done = t.terminated | truncated;
        // gymnax's `discount`: `select(terminated, 0.0, 1.0)`.
        let discount = lax::select(t.terminated, F32::new(0.0), F32::new(1.0));
        let (obs, state) = match B::branch_value(done) {
            // Natively, the reset is computed only when the episode ends,
            // and otherwise the state of the step is moved, not copied.
            Some(true) => {
                let key_reset = key_reset.unwrap_or_else(|| random::split2(&key).1);
                self.reset(key_reset, params)
            }
            Some(false) => (t.obs.clone(), t.state),
            None => {
                let key_reset = key_reset.unwrap_or_else(|| random::split2(&key).1);
                let (obs_reset, state_reset) = self.reset(key_reset, params);
                (
                    select_tree(done, &obs_reset, &t.obs),
                    select_tree(done, &state_reset, &t.state),
                )
            }
        };
        Step {
            obs,
            state,
            reward: t.reward,
            terminated: t.terminated,
            truncated,
            final_observation: t.obs,
            discount,
        }
    }
}

/// The result of [`Environment::step_env`].
#[derive(Clone, Debug)]
pub struct Transition<B: Backend, S, O> {
    /// The observation after the step.
    pub obs: O,
    /// The state after the step.
    pub state: S,
    /// The reward of the step.
    pub reward: F32<B>,
    /// Whether the episode ended in a terminal state.
    pub terminated: Bool<B>,
}

/// The result of [`Environment::step`], with automatic reset (gymnax's
/// `(obs, state, reward, terminated, truncated, info)`).
#[derive(Clone, Debug)]
pub struct Step<B: Backend, S, O> {
    /// The next observation: after a reset if the episode ended.
    pub obs: O,
    /// The next state: a fresh one if the episode ended.
    pub state: S,
    /// The reward of the step.
    pub reward: F32<B>,
    /// Whether the episode ended in a terminal state.
    pub terminated: Bool<B>,
    /// Whether the episode reached its time limit.
    pub truncated: Bool<B>,
    /// The observation reached by the step, before any reset.
    pub final_observation: O,
    /// 0 if the step reached a terminal state, 1 otherwise.
    pub discount: F32<B>,
}

/// The arguments of [`Environment::step`] as one pytree: `(key, state,
/// action, params)`.
pub type StepInput<B, E> = (
    Key<B>,
    <E as Environment>::State<B>,
    <E as Environment>::Action<B>,
    <E as Environment>::Params<B>,
);

/// The [`Step`] of an environment.
pub type StepOf<B, E> = Step<B, <E as Environment>::State<B>, <E as Environment>::Obs<B>>;

impl<B: Backend, S: Tree<B>, O: Tree<B>> Tree<B> for Step<B, S, O> {
    type On<C: Backend> = Step<C, S::On<C>, O::On<C>>;

    fn flatten(&self, leaves: &mut Vec<B::Leaf>) {
        self.obs.flatten(leaves);
        self.state.flatten(leaves);
        self.reward.flatten(leaves);
        self.terminated.flatten(leaves);
        self.truncated.flatten(leaves);
        self.final_observation.flatten(leaves);
        self.discount.flatten(leaves);
    }

    fn unflatten_like(&self, leaves: &mut dyn Iterator<Item = B::Leaf>) -> Self {
        Step {
            obs: self.obs.unflatten_like(leaves),
            state: self.state.unflatten_like(leaves),
            reward: self.reward.unflatten_like(leaves),
            terminated: self.terminated.unflatten_like(leaves),
            truncated: self.truncated.unflatten_like(leaves),
            final_observation: self.final_observation.unflatten_like(leaves),
            discount: self.discount.unflatten_like(leaves),
        }
    }

    fn rebuild<C: Backend>(&self, leaves: &mut dyn Iterator<Item = C::Leaf>) -> Self::On<C> {
        Step {
            obs: self.obs.rebuild::<C>(leaves),
            state: self.state.rebuild::<C>(leaves),
            reward: self.reward.rebuild::<C>(leaves),
            terminated: self.terminated.rebuild::<C>(leaves),
            truncated: self.truncated.rebuild::<C>(leaves),
            final_observation: self.final_observation.rebuild::<C>(leaves),
            discount: self.discount.rebuild::<C>(leaves),
        }
    }

    fn def(&self) -> TreeDef {
        TreeDef::Struct {
            name: String::from("Step"),
            fields: [
                "obs",
                "state",
                "reward",
                "terminated",
                "truncated",
                "final_observation",
                "discount",
            ]
            .map(String::from)
            .to_vec(),
            children: vec![
                self.obs.def(),
                self.state.def(),
                self.reward.def(),
                self.terminated.def(),
                self.truncated.def(),
                self.final_observation.def(),
                self.discount.def(),
            ],
        }
    }

    fn select(pred: Bool<B>, on_true: &Self, on_false: &Self) -> Self {
        Step {
            obs: O::select(pred, &on_true.obs, &on_false.obs),
            state: S::select(pred, &on_true.state, &on_false.state),
            reward: Tree::select(pred, &on_true.reward, &on_false.reward),
            terminated: Tree::select(pred, &on_true.terminated, &on_false.terminated),
            truncated: Tree::select(pred, &on_true.truncated, &on_false.truncated),
            final_observation: O::select(
                pred,
                &on_true.final_observation,
                &on_false.final_observation,
            ),
            discount: Tree::select(pred, &on_true.discount, &on_false.discount),
        }
    }
}
