//! `CompiledVecEnv` gives the same buffers as `VecEnv` (the same keys, so
//! the same trajectories).

use ruxla_core::Native;
use ruxla_env::compiled::CompiledEnv;
use ruxla_env::{
    ActionSpace, Actions, CompiledVecEnv, Environment, FlatObs, StepBuffers, VecEnv, choose_legal,
    pattern_continuous, pattern_discrete, unravel_joint,
};

struct Buffers {
    obs: Vec<f32>,
    final_obs: Vec<f32>,
    reward: Vec<f32>,
    terminated: Vec<bool>,
    truncated: Vec<bool>,
}

impl Buffers {
    fn new(n: usize, len: usize) -> Self {
        Self {
            obs: vec![0.0; n * len],
            final_obs: vec![0.0; n * len],
            reward: vec![0.0; n],
            terminated: vec![false; n],
            truncated: vec![false; n],
        }
    }

    fn view(&mut self) -> StepBuffers<'_> {
        StepBuffers {
            obs: &mut self.obs,
            reward: &mut self.reward,
            terminated: &mut self.terminated,
            truncated: &mut self.truncated,
            final_obs: &mut self.final_obs,
        }
    }
}

fn check<E, C>(env: E, compiled: C, steps: usize)
where
    E: Environment,
    E::State<Native>: Send + Sync,
    E::Params<Native>: Sync,
    E::Obs<Native>: Send + Sync + FlatObs,
    C: CompiledEnv,
    C::State: Send,
    C::Obs: Send,
{
    let n = 37;
    let space = env.action_space();
    let mut native = VecEnv::new(env, n, 5);
    let mut compiled = CompiledVecEnv::new(compiled, n, 5);
    native.set_num_threads(3);
    compiled.set_num_threads(3);
    let len = native.obs_len();
    assert_eq!(compiled.obs_len(), len);
    let (mut a, mut b) = (vec![0.0; n * len], vec![0.0; n * len]);
    native.obs_into(&mut a);
    compiled.obs_into(&mut b);
    assert_eq!(a, b, "reset");
    let (mut x, mut y) = (Buffers::new(n, len), Buffers::new(n, len));
    let joint = space.mask_len();
    let (mut mask, mut cmask) = (vec![false; n * joint], vec![false; n * joint]);
    for t in 0..steps {
        let ai = |i: usize| (i * 7 + t * 3) as u64;
        // Environments with legal actions take the `choose_legal` ones.
        let has_mask = native.legal_action_masks_into(&mut mask);
        assert_eq!(compiled.legal_action_masks_into(&mut cmask), has_mask);
        assert_eq!(mask, cmask, "legal action masks at step {t}");
        let (ints, floats): (Vec<i32>, Vec<f32>) = match &space {
            ActionSpace::Discrete(_) if has_mask => (
                (0..n)
                    .map(|i| choose_legal(&mask[i * joint..(i + 1) * joint], ai(i)) as i32)
                    .collect(),
                Vec::new(),
            ),
            ActionSpace::Discrete(k) => (
                (0..n).map(|i| pattern_discrete(ai(i), *k)).collect(),
                Vec::new(),
            ),
            ActionSpace::MultiDiscrete(nvec) if has_mask => (
                (0..n)
                    .flat_map(|i| {
                        let j = choose_legal(&mask[i * joint..(i + 1) * joint], ai(i));
                        let mut a = vec![0; nvec.len()];
                        unravel_joint(j, nvec, &mut a);
                        a
                    })
                    .collect(),
                Vec::new(),
            ),
            ActionSpace::MultiDiscrete(nvec) => (
                (0..n)
                    .flat_map(|i| {
                        nvec.iter().enumerate().map(move |(k, &m)| {
                            pattern_discrete(ai(i).wrapping_add(k as u64 * 40_503), m)
                        })
                    })
                    .collect(),
                Vec::new(),
            ),
            ActionSpace::Box { low, high, .. } => (
                Vec::new(),
                (0..n)
                    .flat_map(|i| {
                        (0..low.len()).map(move |k| pattern_continuous(ai(i), k, low[k], high[k]))
                    })
                    .collect(),
            ),
        };
        let acts = match &space {
            ActionSpace::Discrete(_) => Actions::Discrete(&ints),
            ActionSpace::MultiDiscrete(nvec) => Actions::MultiDiscrete {
                data: &ints,
                dim: nvec.len(),
            },
            ActionSpace::Box { .. } => Actions::Continuous {
                data: &floats,
                dim: space.flat_len(),
            },
        };
        native.step_into_actions(acts, x.view());
        compiled.step_into_actions(acts, y.view());
        assert_eq!(x.obs, y.obs, "obs at step {t}");
        assert_eq!(x.final_obs, y.final_obs, "final obs at step {t}");
        assert_eq!(x.reward, y.reward, "reward at step {t}");
        assert_eq!(x.terminated, y.terminated, "terminated at step {t}");
        assert_eq!(x.truncated, y.truncated, "truncated at step {t}");
    }
}

#[test]
fn compiled_vec_envs_agree_with_native_ones() {
    check(ruxla_env::CartPole, ruxla_env_aot::cartpole::Env, 300);
    check(ruxla_env::Acrobot, ruxla_env_aot::acrobot::Env, 300);
    check(ruxla_env::Pendulum, ruxla_env_aot::pendulum::Env, 300);
    check(ruxla_env::Breakout, ruxla_env_aot::breakout::Env, 200);
    check(ruxla_env::TicTacToe, ruxla_env_aot::tic_tac_toe::Env, 100);
}

/// Discrete actions of a pattern for `n` environments at step `t`.
fn pattern_actions(space: &ActionSpace, n: usize, t: usize) -> Vec<i32> {
    let ActionSpace::Discrete(k) = space else {
        panic!("discrete actions only");
    };
    (0..n)
        .map(|i| pattern_discrete((i * 7 + t * 3) as u64, *k))
        .collect()
}

/// `step_into_without_final` from the same state as `step_into_actions`
/// gives the same next observations, rewards, and end flags.
fn check_without_final<C>(env: C, steps: usize)
where
    C: CompiledEnv + Clone,
    C::State: Send,
    C::Obs: Send,
{
    let n = 29;
    let space = env.action_space();
    let mut with = CompiledVecEnv::new(env.clone(), n, 11);
    let mut without = CompiledVecEnv::new(env, n, 11);
    without.set_num_threads(2);
    let len = with.obs_len();
    let (mut x, mut y) = (Buffers::new(n, len), Buffers::new(n, len));
    let mut ends = 0;
    for t in 0..steps {
        let actions = pattern_actions(&space, n, t);
        with.step_into_actions(Actions::Discrete(&actions), x.view());
        without.step_into_without_final(
            Actions::Discrete(&actions),
            &mut y.obs,
            &mut y.reward,
            &mut y.terminated,
            &mut y.truncated,
        );
        assert_eq!(x.obs, y.obs, "obs at step {t}");
        assert_eq!(x.reward, y.reward, "reward at step {t}");
        assert_eq!(x.terminated, y.terminated, "terminated at step {t}");
        assert_eq!(x.truncated, y.truncated, "truncated at step {t}");
        ends += x.terminated.iter().filter(|e| **e).count();
    }
    assert!(ends > 0, "no episode ended, so no reset was checked");
}

#[test]
fn steps_without_final_observations_agree() {
    check_without_final(ruxla_env_aot::cartpole::Env, 300);
    check_without_final(ruxla_env_aot::breakout::Env, 200);
    check_without_final(ruxla_env_aot::tic_tac_toe::Env, 50);
}

/// The C ABI of `ruxla_env::dylib` (the library side, as a shared library
/// built with `export_vec_envs!` exposes it): `step_without_final` agrees
/// with `step`.
#[test]
fn dylib_steps_without_final_observations() {
    use ruxla_env::dylib::{ABI_VERSION, DynVecEnv, vtable};
    use std::ffi::c_void;

    fn make(module: &str, num_envs: usize, seed: i64) -> Option<Box<dyn DynVecEnv>> {
        (module == "cartpole").then(|| {
            Box::new(CompiledVecEnv::new(
                ruxla_env_aot::cartpole::Env,
                num_envs,
                seed,
            )) as Box<dyn DynVecEnv>
        })
    }
    let vt = vtable(&["cartpole"], make);
    assert_eq!(vt.abi_version, ABI_VERSION);
    let (n, len) = (13, 4);
    let name = "cartpole";
    // SAFETY: the table's functions are called with live handles (from
    // `create`, destroyed at the end) and buffers of the lengths they take.
    unsafe {
        let a = (vt.create)(name.as_ptr(), name.len(), n, 3);
        let b = (vt.create)(name.as_ptr(), name.len(), n, 3);
        assert!(!a.is_null() && !b.is_null());
        let (mut x, mut y) = (Buffers::new(n, len), Buffers::new(n, len));
        let mut ends = 0;
        for t in 0..300 {
            let actions = pattern_actions(&ActionSpace::Discrete(2), n, t);
            let ptr = actions.as_ptr().cast::<c_void>();
            (vt.step)(
                a,
                0,
                ptr,
                n,
                1,
                x.obs.as_mut_ptr(),
                x.reward.as_mut_ptr(),
                x.terminated.as_mut_ptr(),
                x.truncated.as_mut_ptr(),
                x.final_obs.as_mut_ptr(),
                n * len,
            );
            (vt.step_without_final)(
                b,
                0,
                ptr,
                n,
                1,
                y.obs.as_mut_ptr(),
                y.reward.as_mut_ptr(),
                y.terminated.as_mut_ptr(),
                y.truncated.as_mut_ptr(),
                n * len,
            );
            assert_eq!(x.obs, y.obs, "obs at step {t}");
            assert_eq!(x.reward, y.reward, "reward at step {t}");
            assert_eq!(x.terminated, y.terminated, "terminated at step {t}");
            assert_eq!(x.truncated, y.truncated, "truncated at step {t}");
            ends += x.terminated.iter().filter(|e| **e).count();
        }
        assert!(ends > 0);
        (vt.destroy)(a);
        (vt.destroy)(b);
    }
}
