//! Tic-tac-toe, following Pgx's `tic_tac_toe`.

use ruxla_core::random::{self, Key};
use ruxla_core::{Array, Backend, Bool, F32, I32, Tree, jnp, lax};

use crate::{ActionSpace, Environment, Transition};

/// Pgx's `Env.step` around the game's `_step`: the reward of the player who
/// acted (`current_player`), with Pgx's penalty of −1 for an illegal action,
/// and whether the episode ended. `rewards` is Pgx's reward vector after
/// `_step` (zeros unless `terminated`).
fn two_player_outcome<B: Backend>(
    is_illegal: Bool<B>,
    current_player: I32<B>,
    rewards: &Array<B, f32>,
    terminated: Bool<B>,
) -> (F32<B>, Bool<B>) {
    let reward = lax::select(is_illegal, F32::new(-1.0), rewards.get(current_player));
    (reward, terminated | is_illegal)
}

/// Pgx's `legal_action_mask` after a step: all ones where the episode
/// ended.
fn mask_after<B: Backend>(terminated: Bool<B>, mask: Array<B, bool>) -> Array<B, bool> {
    jnp::where_(terminated, true, mask)
}

/// The state of a game of tic-tac-toe: Pgx's `State` without the
/// observation and the rewards (which `step` returns), in the order of its
/// leaves.
#[derive(Clone, Debug, Tree)]
pub struct TicTacToeState<B: Backend> {
    /// The player to move (0 or 1).
    pub current_player: I32<B>,
    /// The empty cells (`bool[9]`; all ones after the game ended).
    pub legal_action_mask: Array<B, bool>,
    /// Steps taken in the game.
    pub step_count: I32<B>,
    /// The mark to place: 0 (X) or 1 (O).
    pub color: I32<B>,
    /// The cells in row-major order (`i32[9]`): -1 empty, 0 X, 1 O.
    pub board: Array<B, i32>,
    /// The mark that won, or -1.
    pub winner: I32<B>,
}

/// Pgx's tic-tac-toe (`tic_tac_toe`): two players place marks on a 3x3
/// board; three in a row wins (+1, and −1 for the other player). Action
/// `i` places a mark on cell `i` (row-major). The observation is
/// `bool[3, 3, 2]`: the current player's marks and the opponent's. The
/// first player is random.
///
/// It reproduces Pgx 2.6 with the same operations. Pgx's environments have
/// no automatic reset and give rewards to every player; this one is wrapped
/// as Pgx's `pgx.experimental.auto_reset` does: `step` splits the key into
/// `(key_step, key_reset)`, takes Pgx's `step(state, action, key_step)`,
/// and starts a new game with `init(key_reset)` where one ended. The
/// observation is Pgx's `observation` (the view of the current player), the
/// reward is the reward of the player who acted, and
/// [`legal_action_mask`](Environment::legal_action_mask) is Pgx's
/// `legal_action_mask`. An illegal action ends the game with Pgx's penalty:
/// −1 for the player who acted and +1 for the other.
#[derive(Clone, Copy, Debug, Default)]
pub struct TicTacToe;

/// The lines of three cells.
const LINES: [i32; 24] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 3, 6, 1, 4, 7, 2, 5, 8, 0, 4, 8, 2, 4, 6,
];

impl TicTacToe {
    fn observation<B: Backend>(&self, s: &TicTacToeState<B>) -> Array<B, bool> {
        // Pgx observes for the current player, whose mark is `color`.
        let mine = s.board.eq(s.color);
        let theirs = s.board.eq(1 - s.color);
        jnp::stack(&[mine, theirs], -1).reshape([3, 3, 2])
    }
}

impl Environment for TicTacToe {
    type State<B: Backend> = TicTacToeState<B>;
    type Params<B: Backend> = ();
    type Obs<B: Backend> = Array<B, bool>;
    type Action<B: Backend> = I32<B>;

    fn name(&self) -> &str {
        "tic_tac_toe"
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete(9)
    }

    fn default_params<B: Backend>(&self) {}

    fn step_env_uses_key(&self) -> bool {
        false
    }

    fn reset<B: Backend>(&self, key: Key<B>, _params: &()) -> (Array<B, bool>, TicTacToeState<B>) {
        let first = random::bernoulli::<B, f32>(&key, 0.5f32, []).cast::<i32>();
        let state = TicTacToeState {
            current_player: first.to_scalar(),
            legal_action_mask: jnp::full([9], true),
            step_count: I32::new(0),
            color: I32::new(0),
            board: jnp::full([9], -1),
            winner: I32::new(-1),
        };
        (self.observation(&state), state)
    }

    fn step_env<B: Backend>(
        &self,
        _key: Key<B>,
        s: &TicTacToeState<B>,
        action: I32<B>,
        _params: &(),
    ) -> Transition<B, TicTacToeState<B>, Array<B, bool>> {
        let is_illegal = !s.legal_action_mask.get(action);
        let board = s.board.at(action).set(s.color);
        let lines = Array::<B, i32>::from_slice(&LINES, [8, 3]);
        let won = jnp::any(
            jnp::all(jnp::take(&board, &lines, 0).eq(s.color), 1),
            jnp::ALL,
        )
        .to_scalar();
        let winner = lax::select(won, s.color, -1);
        let current_player = (s.current_player + 1) % 2;
        let color = (s.color + 1) % 2;
        let terminated = winner.ge(0) | jnp::all(board.ne(-1), jnp::ALL).to_scalar();
        // The rewards of the players (by player, not by mark), zeros unless
        // the game ended.
        let should_flip = current_player.ne(color);
        let by_mark = jnp::where_(jnp::arange::<B, i32>(2).eq(winner), 1.0f32, -1.0f32);
        let flipped = jnp::stack(&[by_mark.get(1i64), by_mark.get(0i64)], 0);
        let rewards = jnp::where_(should_flip, flipped, by_mark);
        let rewards = jnp::where_(winner.ge(0) & terminated, rewards, 0.0f32);
        let (reward, terminated) =
            two_player_outcome(is_illegal, s.current_player, &rewards, terminated);
        let state = TicTacToeState {
            current_player,
            legal_action_mask: mask_after(terminated, board.lt(0)),
            step_count: s.step_count + 1,
            color,
            board,
            winner,
        };
        Transition {
            obs: self.observation(&state),
            state,
            reward,
            terminated,
        }
    }

    fn is_truncated<B: Backend>(&self, _s: &TicTacToeState<B>, _p: &()) -> Bool<B> {
        Bool::new(false)
    }

    fn legal_action_mask<B: Backend>(&self, s: &TicTacToeState<B>) -> Option<Array<B, bool>> {
        Some(s.legal_action_mask.clone())
    }
}
