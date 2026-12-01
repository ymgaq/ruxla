//! Pendulum, following gymnax's `Pendulum-v1`.

use ruxla_core::random::{self, Key};
use ruxla_core::{Array, Backend, Bool, F32, I32, Tree, jnp};

use crate::{ActionSpace, Environment, Transition};

/// The state of a Pendulum episode. The fields are in the order of gymnax's
/// `EnvState` leaves.
#[derive(Clone, Debug, Tree)]
pub struct PendulumState<B: Backend> {
    /// Steps taken in the episode.
    pub time: I32<B>,
    /// The angle of the pendulum (0 is upright).
    pub theta: F32<B>,
    /// The angular velocity.
    pub theta_dot: F32<B>,
    /// The last torque applied (after clipping).
    pub last_u: F32<B>,
}

/// The parameters of Pendulum, in the order of gymnax's `EnvParams` leaves.
/// Defaults follow `Pendulum-v1`.
#[derive(Clone, Debug, Tree)]
pub struct PendulumParams<B: Backend> {
    /// The time limit.
    pub max_steps_in_episode: I32<B>,
    /// The largest angular velocity.
    pub max_speed: F32<B>,
    /// The largest torque.
    pub max_torque: F32<B>,
    /// The time step.
    pub dt: F32<B>,
    /// Gravity.
    pub g: F32<B>,
    /// The mass of the pendulum.
    pub m: F32<B>,
    /// The length of the pendulum.
    pub l: F32<B>,
}

/// gymnax's Pendulum (`Pendulum-v1`): swing up a pendulum and keep it
/// upright by applying a torque, an action of shape `[1]` in
/// `[-max_torque, max_torque]` (clipped as gymnax does).
///
/// It reproduces gymnax 1.0 with the same operations, so the same keys and
/// actions give the same trajectories. gymnax computes the step on the
/// action of shape `[1]` and squeezes the results; here the action is
/// reshaped to a scalar first (the same values).
#[derive(Clone, Copy, Debug, Default)]
pub struct Pendulum;

/// `pi` and `2 pi` as gymnax's `float32` constants.
const PI: f32 = std::f64::consts::PI as f32;
const TWO_PI: f32 = (2.0 * std::f64::consts::PI) as f32;

/// gymnax's `angle_normalize`: `((x + pi) % (2 pi)) - pi` with
/// `jnp.remainder`.
fn angle_normalize<B: Backend>(x: F32<B>) -> F32<B> {
    jnp::remainder(x + PI, F32::new(TWO_PI)).to_scalar() - PI
}

impl Pendulum {
    fn observation<B: Backend>(&self, s: &PendulumState<B>) -> Array<B, f32> {
        jnp::stack(&[s.theta.cos(), s.theta.sin(), s.theta_dot], 0)
    }
}

impl Environment for Pendulum {
    type State<B: Backend> = PendulumState<B>;
    type Params<B: Backend> = PendulumParams<B>;
    type Obs<B: Backend> = Array<B, f32>;
    type Action<B: Backend> = Array<B, f32>;

    fn name(&self) -> &str {
        "Pendulum-v1"
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::uniform_box(-2.0, 2.0, &[1])
    }

    fn default_params<B: Backend>(&self) -> PendulumParams<B> {
        PendulumParams {
            max_steps_in_episode: I32::new(200),
            max_speed: F32::new(8.0),
            max_torque: F32::new(2.0),
            dt: F32::new(0.05),
            g: F32::new(10.0),
            m: F32::new(1.0),
            l: F32::new(1.0),
        }
    }

    fn reset<B: Backend>(
        &self,
        key: Key<B>,
        _params: &PendulumParams<B>,
    ) -> (Array<B, f32>, PendulumState<B>) {
        let high = Array::from_slice(&[PI, 1.0], [2]);
        let init = random::uniform(&key, [2], -&high, high);
        let state = PendulumState {
            time: I32::new(0),
            theta: init.get(0),
            theta_dot: init.get(1),
            last_u: F32::new(0.0),
        };
        (self.observation(&state), state)
    }

    fn step_env<B: Backend>(
        &self,
        _key: Key<B>,
        s: &PendulumState<B>,
        action: Array<B, f32>,
        p: &PendulumParams<B>,
    ) -> Transition<B, PendulumState<B>, Array<B, f32>> {
        let u = action
            .reshape([])
            .to_scalar()
            .clamp(-p.max_torque, p.max_torque);
        let reward = -(angle_normalize(s.theta).integer_pow(2)
            + 0.1 * s.theta_dot.integer_pow(2)
            + 0.001 * u.integer_pow(2));
        let newthdot = s.theta_dot
            + (3.0 * p.g / (2.0 * p.l) * s.theta.sin() + 3.0 / (p.m * p.l.integer_pow(2)) * u)
                * p.dt;
        let newthdot = newthdot.clamp(-p.max_speed, p.max_speed);
        let newth = s.theta + newthdot * p.dt;
        let state = PendulumState {
            time: s.time + 1,
            theta: newth,
            theta_dot: newthdot,
            last_u: u,
        };
        Transition {
            obs: self.observation(&state),
            state,
            reward,
            terminated: Bool::new(false),
        }
    }

    fn step_env_uses_key(&self) -> bool {
        false
    }

    fn is_truncated<B: Backend>(&self, s: &PendulumState<B>, p: &PendulumParams<B>) -> Bool<B> {
        s.time.ge(p.max_steps_in_episode)
    }
}
