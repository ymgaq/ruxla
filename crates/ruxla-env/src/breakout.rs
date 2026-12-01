//! Breakout, following gymnax's `Breakout-MinAtar`.

use ruxla_core::random::{self, Key};
use ruxla_core::{Array, Backend, Bool, F32, I32, Tree, jnp, lax};

use crate::{ActionSpace, Environment, Transition};

/// `jnp.array(table)[i]`: an element of a constant table at a run-time
/// index (JAX's indexing).
#[inline]
fn lookup<B: Backend, const N: usize>(table: [i32; N], i: I32<B>) -> I32<B> {
    Array::<B, i32>::from_slice(&table, [N]).get(i)
}

/// `jnp.count_nonzero(x)`: the number of nonzero elements, as `i32`.
fn count_nonzero<B: Backend>(x: &Array<B, f32>) -> I32<B> {
    jnp::sum(x.ne(0.0f32).cast::<i32>(), jnp::ALL).to_scalar()
}

/// The state of a Breakout episode. The fields are in the order of gymnax's
/// `EnvState` leaves.
#[derive(Clone, Debug, Tree)]
pub struct BreakoutState<B: Backend> {
    /// Steps taken in the episode.
    pub time: I32<B>,
    /// The row of the ball.
    pub ball_y: I32<B>,
    /// The column of the ball.
    pub ball_x: I32<B>,
    /// The direction of the ball: 0 up-left, 1 up-right, 2 down-right,
    /// 3 down-left.
    pub ball_dir: I32<B>,
    /// The column of the paddle.
    pub pos: I32<B>,
    /// The bricks (`f32[10, 10]`, ones where a brick is).
    pub brick_map: Array<B, f32>,
    /// Whether the ball hit a brick in the previous step.
    pub strike: Bool<B>,
    /// The previous row of the ball.
    pub last_y: I32<B>,
    /// The previous column of the ball.
    pub last_x: I32<B>,
    /// Whether the episode ended.
    pub terminal: Bool<B>,
}

/// The parameters of Breakout.
#[derive(Clone, Debug, Tree)]
pub struct BreakoutParams<B: Backend> {
    /// The time limit.
    pub max_steps_in_episode: I32<B>,
}

/// gymnax's Breakout (`Breakout-MinAtar`): move a paddle at the bottom of a
/// 10x10 grid to bounce a ball into three rows of bricks. Actions: no-op
/// (0), left (1), right (2). The observation is `f32[10, 10, 4]` with the
/// channels paddle, ball, trail, and bricks (gymnax converts its boolean
/// grid to `f32`).
///
/// It reproduces gymnax 1.0 with the same operations (with the minimal
/// action set), so the same keys and actions give the same trajectories.
#[derive(Clone, Copy, Debug, Default)]
pub struct Breakout;

/// The full action of each minimal action (`['n', 'l', 'r']`).
const ACTION_SET: [i32; 3] = [0, 1, 3];

impl Breakout {
    fn observation<B: Backend>(&self, s: &BreakoutState<B>) -> Array<B, f32> {
        let mut obs = jnp::zeros::<B, bool>([10, 10, 4]);
        obs.at_mut((9i64, s.pos, 0i64)).set(true);
        obs.at_mut((s.ball_y, s.ball_x, 1i64)).set(true);
        obs.at_mut((s.last_y, s.last_x, 2i64)).set(true);
        obs.at_mut((.., .., 3i64)).set(s.brick_map.cast::<bool>());
        obs.cast::<f32>()
    }

    /// `jnp.zeros((10, 10)).at[1:4, :].set(1)`.
    fn initial_bricks<B: Backend>(&self) -> Array<B, f32> {
        jnp::zeros::<B, f32>([10, 10])
            .into_at((1i64..4, ..))
            .set(1.0f32)
    }

    /// gymnax's `step_agent`: moves the paddle and the ball (in x), and
    /// returns the state with the new paddle, trail, and direction, and the
    /// new ball position.
    fn step_agent<B: Backend>(
        &self,
        s: &BreakoutState<B>,
        action: I32<B>,
    ) -> (BreakoutState<B>, I32<B>, I32<B>) {
        let int = |b: Bool<B>| b.cast::<i32>();
        let pos = (s.pos - 1).max(0) * int(action.eq(1))
            + (s.pos + 1).min(9) * int(action.eq(3))
            + s.pos * int(action.ne(1) & action.ne(3));
        let (x, y, d) = (s.ball_x, s.ball_y, s.ball_dir);
        let new_x = (x - 1) * int(d.eq(0))
            + (x + 1) * int(d.eq(1))
            + (x + 1) * int(d.eq(2))
            + (x - 1) * int(d.eq(3));
        let new_y = (y - 1) * int(d.eq(0))
            + (y - 1) * int(d.eq(1))
            + (y + 1) * int(d.eq(2))
            + (y + 1) * int(d.eq(3));
        let border_cond_x = new_x.lt(0) | new_x.gt(9);
        // gymnax's `0 * (new_x < 0) + 9 * (new_x > 9)`.
        let new_x = lax::select(border_cond_x, 9 * int(new_x.gt(9)), new_x);
        let ball_dir = lax::select(border_cond_x, lookup([1, 0, 3, 2], d), d);
        let state = BreakoutState {
            pos,
            last_x: x,
            last_y: y,
            ball_dir,
            ..s.clone()
        };
        (state, new_x, new_y)
    }

    /// gymnax's `step_ball_brick`: bounces the ball off the walls, bricks,
    /// and paddle, and returns the state and the reward.
    fn step_ball_brick<B: Backend>(
        &self,
        s: BreakoutState<B>,
        new_x: I32<B>,
        new_y: I32<B>,
    ) -> (BreakoutState<B>, F32<B>) {
        let reflect = |d: I32<B>| lookup([3, 2, 1, 0], d);
        let border_cond1_y = new_y.lt(0);
        let new_y = lax::select(border_cond1_y, 0, new_y);
        let ball_dir = lax::select(border_cond1_y, reflect(s.ball_dir), s.ball_dir);

        // Brick collision.
        let strike_toggle = !border_cond1_y & s.brick_map.get((new_y, new_x)).eq(1.0);
        let strike_bool = !s.strike & strike_toggle;
        let reward = strike_bool.cast::<f32>();
        let struck = s.brick_map.at((new_y, new_x)).set(0.0f32);
        let brick_map = lax::select_array(&strike_bool.to_array(), &struck, &s.brick_map);
        let new_y = lax::select(strike_bool, s.last_y, new_y);
        let ball_dir = lax::select(strike_bool, reflect(ball_dir), ball_dir);

        // Wall collision.
        let brick_cond = !strike_toggle & new_y.eq(9);
        // New bricks if every brick is gone.
        let spawn_bricks = brick_cond & count_nonzero(&brick_map).eq(0);
        let refilled = brick_map.at((1i64..4, ..)).set(1.0f32);
        let brick_map = lax::select_array(&spawn_bricks.to_array(), &refilled, &brick_map);
        // The ball hits the old paddle position.
        let redirect_ball1 = brick_cond & s.ball_x.eq(s.pos);
        let ball_dir = lax::select(redirect_ball1, reflect(ball_dir), ball_dir);
        let new_y = lax::select(redirect_ball1, s.last_y, new_y);
        // The ball hits the new paddle position.
        let redirect_ball2a = brick_cond & !redirect_ball1;
        let redirect_ball2 = redirect_ball2a & new_x.eq(s.pos);
        let ball_dir = lax::select(redirect_ball2, lookup([2, 3, 0, 1], ball_dir), ball_dir);
        let new_y = lax::select(redirect_ball2, s.last_y, new_y);
        let redirect_cond = !redirect_ball1 & !redirect_ball2;
        let terminal = brick_cond & redirect_cond;

        let state = BreakoutState {
            ball_dir,
            brick_map,
            strike: strike_toggle,
            ball_x: new_x,
            ball_y: new_y,
            terminal,
            ..s
        };
        (state, reward)
    }
}

impl Environment for Breakout {
    type State<B: Backend> = BreakoutState<B>;
    type Params<B: Backend> = BreakoutParams<B>;
    type Obs<B: Backend> = Array<B, f32>;
    type Action<B: Backend> = I32<B>;

    fn name(&self) -> &str {
        "Breakout-MinAtar"
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete(ACTION_SET.len())
    }

    fn default_params<B: Backend>(&self) -> BreakoutParams<B> {
        BreakoutParams {
            max_steps_in_episode: I32::new(1000),
        }
    }

    fn reset<B: Backend>(
        &self,
        key: Key<B>,
        _params: &BreakoutParams<B>,
    ) -> (Array<B, f32>, BreakoutState<B>) {
        // `jax.random.choice(key, jnp.array([0, 1]))` draws an index with
        // `randint` and takes it from the array, which is the index itself.
        let ball_start = random::randint(&key, [], 0i32, 2).to_scalar();
        let ball_x = lookup([0, 9], ball_start);
        let state = BreakoutState {
            time: I32::new(0),
            ball_y: I32::new(3),
            ball_x,
            ball_dir: lookup([2, 3], ball_start),
            pos: I32::new(4),
            brick_map: self.initial_bricks(),
            strike: Bool::new(false),
            last_y: I32::new(3),
            last_x: ball_x,
            terminal: Bool::new(false),
        };
        (self.observation(&state), state)
    }

    fn step_env<B: Backend>(
        &self,
        _key: Key<B>,
        s: &BreakoutState<B>,
        action: I32<B>,
        _params: &BreakoutParams<B>,
    ) -> Transition<B, BreakoutState<B>, Array<B, f32>> {
        let a = lookup(ACTION_SET, action);
        let (state, new_x, new_y) = self.step_agent(s, a);
        let (mut state, reward) = self.step_ball_brick(state, new_x, new_y);
        state.time = state.time + 1;
        let terminated = state.terminal;
        Transition {
            obs: self.observation(&state),
            state,
            reward,
            terminated,
        }
    }

    fn step_env_uses_key(&self) -> bool {
        false
    }

    fn is_truncated<B: Backend>(&self, s: &BreakoutState<B>, p: &BreakoutParams<B>) -> Bool<B> {
        s.time.ge(p.max_steps_in_episode)
    }
}
