//! Acrobot, following gymnax's `Acrobot-v1`.

use ruxla_core::random::{self, Key};
use ruxla_core::{Array, Backend, Bool, F32, I32, Tree, jnp, lax};

use crate::{ActionSpace, Environment, Transition};

/// The state of an Acrobot episode. The fields are in the order of gymnax's
/// `EnvState` leaves.
#[derive(Clone, Debug, Tree)]
pub struct AcrobotState<B: Backend> {
    /// Steps taken in the episode.
    pub time: I32<B>,
    /// The angle of the first link.
    pub joint_angle1: F32<B>,
    /// The angle of the second link, relative to the first.
    pub joint_angle2: F32<B>,
    /// The angular velocity of the first link.
    pub velocity_1: F32<B>,
    /// The angular velocity of the second link.
    pub velocity_2: F32<B>,
}

/// The parameters of Acrobot, in the order of gymnax's `EnvParams` leaves.
/// Defaults follow `Acrobot-v1`.
#[derive(Clone, Debug, Tree)]
pub struct AcrobotParams<B: Backend> {
    /// The time limit.
    pub max_steps_in_episode: I32<B>,
    /// The torque of each action (`[-1, 0, 1]`).
    pub available_torque: Array<B, f32>,
    /// The time step.
    pub dt: F32<B>,
    /// The length of the first link.
    pub link_length_1: F32<B>,
    /// The length of the second link.
    pub link_length_2: F32<B>,
    /// The mass of the first link.
    pub link_mass_1: F32<B>,
    /// The mass of the second link.
    pub link_mass_2: F32<B>,
    /// The position of the center of mass of the first link.
    pub link_com_pos_1: F32<B>,
    /// The position of the center of mass of the second link.
    pub link_com_pos_2: F32<B>,
    /// The moment of inertia of both links.
    pub link_moi: F32<B>,
    /// The largest angular velocity of the first link.
    pub max_vel_1: F32<B>,
    /// The largest angular velocity of the second link.
    pub max_vel_2: F32<B>,
    /// The bound of the uniform noise added to the torque.
    pub torque_noise_max: F32<B>,
}

/// gymnax's Acrobot (`Acrobot-v1`): swing up a two-link pendulum by applying
/// a torque of -1 (action 0), 0 (1), or +1 (2) at the joint between the links.
///
/// It reproduces gymnax 1.0 with the same operations (one step of the
/// Runge-Kutta method, the same `wrap`, and the same noise draw), so the same
/// keys and actions give the same trajectories. gymnax integrates the state
/// augmented with the torque as an array of 5 elements; here each element is
/// a scalar, with the same operations on each.
#[derive(Clone, Copy, Debug, Default)]
pub struct Acrobot;

/// The state augmented with the torque: `[theta1, theta2, dtheta1, dtheta2,
/// torque]`.
type Augmented<B> = [F32<B>; 5];

/// `pi` and `pi / 2` as gymnax's `float32` constants.
const PI: f32 = std::f64::consts::PI as f32;
const HALF_PI: f32 = (std::f64::consts::PI / 2.0) as f32;

impl Acrobot {
    fn observation<B: Backend>(&self, s: &AcrobotState<B>) -> Array<B, f32> {
        jnp::stack(
            &[
                s.joint_angle1.cos(),
                s.joint_angle1.sin(),
                s.joint_angle2.cos(),
                s.joint_angle2.sin(),
                s.velocity_1,
                s.velocity_2,
            ],
            0,
        )
    }

    fn is_terminated<B: Backend>(&self, s: &AcrobotState<B>) -> Bool<B> {
        (-s.joint_angle1.cos() - (s.joint_angle2 + s.joint_angle1).cos()).gt(1.0)
    }

    /// gymnax's `dsdt`: the time derivative of the augmented state.
    fn dsdt<B: Backend>(&self, y: &Augmented<B>, p: &AcrobotParams<B>) -> Augmented<B> {
        let (m1, m2) = (p.link_mass_1, p.link_mass_2);
        let l1 = p.link_length_1;
        let (lc1, lc2) = (p.link_com_pos_1, p.link_com_pos_2);
        let (i1, i2) = (p.link_moi, p.link_moi);
        let g = 9.8f32;
        let [theta1, theta2, dtheta1, dtheta2, a] = *y;
        let d1 = m1 * lc1.integer_pow(2)
            + m2 * (l1.integer_pow(2) + lc2.integer_pow(2) + 2.0 * l1 * lc2 * theta2.cos())
            + i1
            + i2;
        let d2 = m2 * (lc2.integer_pow(2) + l1 * lc2 * theta2.cos()) + i2;
        let phi2 = m2 * lc2 * g * (theta1 + theta2 - HALF_PI).cos();
        let phi1 = -m2 * l1 * lc2 * dtheta2.integer_pow(2) * theta2.sin()
            - 2.0 * m2 * l1 * lc2 * dtheta2 * dtheta1 * theta2.sin()
            + (m1 * lc1 + m2 * l1) * g * (theta1 - HALF_PI).cos()
            + phi2;
        let ddtheta2 =
            (a + d2 / d1 * phi1 - m2 * l1 * lc2 * dtheta1.integer_pow(2) * theta2.sin() - phi2)
                / (m2 * lc2.integer_pow(2) + i2 - d2.integer_pow(2) / d1);
        let ddtheta1 = -(d2 * ddtheta2 + phi1) / d1;
        [dtheta1, dtheta2, ddtheta1, ddtheta2, F32::new(0.0)]
    }

    /// gymnax's `rk4`: one step of the Runge-Kutta method.
    fn rk4<B: Backend>(&self, y0: &Augmented<B>, p: &AcrobotParams<B>) -> Augmented<B> {
        let axpy = |h: F32<B>, k: &Augmented<B>| -> Augmented<B> {
            std::array::from_fn(|i| y0[i] + h * k[i])
        };
        let dt2 = p.dt / 2.0;
        let k1 = self.dsdt(y0, p);
        let k2 = self.dsdt(&axpy(dt2, &k1), p);
        let k3 = self.dsdt(&axpy(dt2, &k2), p);
        let k4 = self.dsdt(&axpy(p.dt, &k3), p);
        let h = p.dt / 6.0;
        std::array::from_fn(|i| y0[i] + h * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
    }
}

/// gymnax's `wrap(x, m, big_m)` for `[-pi, pi)`, with the same operations.
fn wrap<B: Backend>(x: F32<B>) -> F32<B> {
    let (m, big_m) = (-PI, PI);
    let diff = (std::f64::consts::PI - -std::f64::consts::PI) as f32;
    let go_up = x.lt(m).cast::<f32>();
    let go_down = x.ge(big_m).cast::<f32>();
    let how_often = go_up * ((m - x) / diff).ceil() + go_down * ((x - big_m) / diff + 1.0).floor();
    x - how_often * diff * go_down + how_often * diff * go_up
}

impl Environment for Acrobot {
    type State<B: Backend> = AcrobotState<B>;
    type Params<B: Backend> = AcrobotParams<B>;
    type Obs<B: Backend> = Array<B, f32>;
    type Action<B: Backend> = I32<B>;

    fn name(&self) -> &str {
        "Acrobot-v1"
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete(3)
    }

    fn default_params<B: Backend>(&self) -> AcrobotParams<B> {
        AcrobotParams {
            max_steps_in_episode: I32::new(500),
            available_torque: Array::from_vec(vec![-1.0, 0.0, 1.0], [3]),
            dt: F32::new(0.2),
            link_length_1: F32::new(1.0),
            link_length_2: F32::new(1.0),
            link_mass_1: F32::new(1.0),
            link_mass_2: F32::new(1.0),
            link_com_pos_1: F32::new(0.5),
            link_com_pos_2: F32::new(0.5),
            link_moi: F32::new(1.0),
            max_vel_1: F32::new((4.0 * std::f64::consts::PI) as f32),
            max_vel_2: F32::new((9.0 * std::f64::consts::PI) as f32),
            torque_noise_max: F32::new(0.0),
        }
    }

    fn reset<B: Backend>(
        &self,
        key: Key<B>,
        _params: &AcrobotParams<B>,
    ) -> (Array<B, f32>, AcrobotState<B>) {
        let init = random::uniform(&key, [4], -0.1f32, 0.1f32);
        let part = |i: i64| init.get(i);
        let state = AcrobotState {
            time: I32::new(0),
            joint_angle1: part(0),
            joint_angle2: part(1),
            velocity_1: part(2),
            velocity_2: part(3),
        };
        (self.observation(&state), state)
    }

    fn step_env<B: Backend>(
        &self,
        key: Key<B>,
        s: &AcrobotState<B>,
        action: I32<B>,
        p: &AcrobotParams<B>,
    ) -> Transition<B, AcrobotState<B>, Array<B, f32>> {
        let (lo, hi) = (-p.torque_noise_max, p.torque_noise_max);
        // gymnax always draws the noise. When the range is empty (by
        // default), `uniform` returns `max(lo, f * (hi - lo) + lo)` with
        // `f * (hi - lo)` equal to `hi - lo` (a zero) whatever the random
        // `f` in [0, 1) is, so natively the draw is skipped then.
        let noise = if B::FAST_PATHS {
            let range = hi - lo;
            lax::select_with(
                range.eq(0.0),
                || lo.max(range + lo),
                || random::uniform(&key, [], lo, hi).to_scalar(),
            )
        } else {
            random::uniform(&key, [], lo, hi).to_scalar()
        };
        let torque = p.available_torque.get(action) + noise;
        let y0 = [
            s.joint_angle1,
            s.joint_angle2,
            s.velocity_1,
            s.velocity_2,
            torque,
        ];
        let ns = self.rk4(&y0, p);
        let joint_angle1 = wrap(ns[0]);
        let joint_angle2 = wrap(ns[1]);
        let velocity_1 = ns[2].clamp(-p.max_vel_1, p.max_vel_1);
        let velocity_2 = ns[3].clamp(-p.max_vel_2, p.max_vel_2);
        let state = AcrobotState {
            time: s.time + 1,
            joint_angle1,
            joint_angle2,
            velocity_1,
            velocity_2,
        };
        let terminated = self.is_terminated(&state);
        // As in gymnax, `1 - done` is computed on integers.
        let reward = -1.0 * (1 - terminated.cast::<i32>()).cast::<f32>();
        Transition {
            obs: self.observation(&state),
            state,
            reward,
            terminated,
        }
    }

    fn is_truncated<B: Backend>(&self, s: &AcrobotState<B>, p: &AcrobotParams<B>) -> Bool<B> {
        s.time.ge(p.max_steps_in_episode)
    }
}
