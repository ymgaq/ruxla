//! CartPole, following gymnax's `CartPole-v1`.

use ruxla_core::random::{self, Key};
use ruxla_core::{Array, Backend, Bool, F32, I32, Tree, jnp};

use crate::{ActionSpace, Environment, Transition};

/// The state of a CartPole episode. The fields are in the order of gymnax's
/// `EnvState` leaves.
#[derive(Clone, Debug, Tree)]
pub struct CartPoleState<B: Backend> {
    /// Steps taken in the episode.
    pub time: I32<B>,
    /// Cart position.
    pub x: F32<B>,
    /// Cart velocity.
    pub x_dot: F32<B>,
    /// Pole angle.
    pub theta: F32<B>,
    /// Pole angular velocity.
    pub theta_dot: F32<B>,
}

/// The parameters of CartPole. Defaults follow `CartPole-v1`.
#[derive(Clone, Debug, Tree)]
pub struct CartPoleParams<B: Backend> {
    /// Gravity.
    pub gravity: F32<B>,
    /// Mass of the cart.
    pub masscart: F32<B>,
    /// Mass of the pole.
    pub masspole: F32<B>,
    /// `masscart + masspole`.
    pub total_mass: F32<B>,
    /// Half the length of the pole.
    pub length: F32<B>,
    /// `masspole * length`.
    pub polemass_length: F32<B>,
    /// The force of an action.
    pub force_mag: F32<B>,
    /// The time step.
    pub tau: F32<B>,
    /// The angle at which the episode terminates.
    pub theta_threshold_radians: F32<B>,
    /// The position at which the episode terminates.
    pub x_threshold: F32<B>,
    /// The time limit.
    pub max_steps_in_episode: I32<B>,
}

/// gymnax's CartPole (`CartPole-v1`): balance a pole on a cart by pushing it
/// left (action 0) or right (action 1).
///
/// The dynamics, rewards, termination, and resets reproduce gymnax 1.0 with
/// the same operations, so the same keys and actions give the same
/// trajectories, and the traced IR has the form of gymnax's jaxpr.
#[derive(Clone, Copy, Debug, Default)]
pub struct CartPole;

impl CartPole {
    fn observation<B: Backend>(&self, s: &CartPoleState<B>) -> Array<B, f32> {
        jnp::stack(&[s.x, s.x_dot, s.theta, s.theta_dot], 0)
    }

    fn is_terminated<B: Backend>(&self, s: &CartPoleState<B>, p: &CartPoleParams<B>) -> Bool<B> {
        let done1 = s.x.lt(-p.x_threshold) | s.x.gt(p.x_threshold);
        let done2 = s.theta.lt(-p.theta_threshold_radians) | s.theta.gt(p.theta_threshold_radians);
        done1 | done2
    }
}

impl Environment for CartPole {
    type State<B: Backend> = CartPoleState<B>;
    type Params<B: Backend> = CartPoleParams<B>;
    type Obs<B: Backend> = Array<B, f32>;
    type Action<B: Backend> = I32<B>;

    fn name(&self) -> &str {
        "CartPole-v1"
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete(2)
    }

    fn default_params<B: Backend>(&self) -> CartPoleParams<B> {
        CartPoleParams {
            gravity: F32::new(9.8),
            masscart: F32::new(1.0),
            masspole: F32::new(0.1),
            total_mass: F32::new((1.0f64 + 0.1) as f32),
            length: F32::new(0.5),
            polemass_length: F32::new(0.05),
            force_mag: F32::new(10.0),
            tau: F32::new(0.02),
            theta_threshold_radians: F32::new((12.0 * 2.0 * std::f64::consts::PI / 360.0) as f32),
            x_threshold: F32::new(2.4),
            max_steps_in_episode: I32::new(500),
        }
    }

    fn reset<B: Backend>(
        &self,
        key: Key<B>,
        _params: &CartPoleParams<B>,
    ) -> (Array<B, f32>, CartPoleState<B>) {
        let init = random::uniform(&key, [4], -0.05f32, 0.05f32);
        let part = |i: i64| init.i(i).to_scalar();
        let state = CartPoleState {
            time: I32::new(0),
            x: part(0),
            x_dot: part(1),
            theta: part(2),
            theta_dot: part(3),
        };
        (self.observation(&state), state)
    }

    fn step_env<B: Backend>(
        &self,
        _key: Key<B>,
        s: &CartPoleState<B>,
        action: I32<B>,
        p: &CartPoleParams<B>,
    ) -> Transition<B, CartPoleState<B>, Array<B, f32>> {
        let prev_terminal = self.is_terminated(s, p);
        // As in gymnax, `1 - action` is computed on integers.
        let force = p.force_mag * action.cast::<f32>() - p.force_mag * (1 - action).cast::<f32>();
        let costheta = s.theta.cos();
        let sintheta = s.theta.sin();
        let temp =
            (force + p.polemass_length * s.theta_dot.integer_pow(2) * sintheta) / p.total_mass;
        let thetaacc = (p.gravity * sintheta - costheta * temp)
            / (p.length
                * ((4.0f64 / 3.0) as f32 - p.masspole * costheta.integer_pow(2) / p.total_mass));
        let xacc = temp - p.polemass_length * thetaacc * costheta / p.total_mass;
        let next = CartPoleState {
            time: s.time + 1,
            x: s.x + p.tau * s.x_dot,
            x_dot: s.x_dot + p.tau * xacc,
            theta: s.theta + p.tau * s.theta_dot,
            theta_dot: s.theta_dot + p.tau * thetaacc,
        };
        // The reward depends on whether the previous state was terminal.
        let reward = 1.0 - prev_terminal.cast::<f32>();
        let terminated = self.is_terminated(&next, p);
        Transition {
            obs: self.observation(&next),
            state: next,
            reward,
            terminated,
        }
    }

    fn step_env_uses_key(&self) -> bool {
        false
    }

    fn is_truncated<B: Backend>(&self, s: &CartPoleState<B>, p: &CartPoleParams<B>) -> Bool<B> {
        s.time.ge(p.max_steps_in_episode)
    }
}
