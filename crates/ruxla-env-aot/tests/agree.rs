//! The compiled environments give the same trajectories as the native
//! ones (`Environment::step` on `Native`), with the same keys and actions.

use ruxla_core::{Native, leaves, random};
use ruxla_env::Environment;
use ruxla_env::compiled::{CompiledAction, CompiledEnv, key, split_key};
use ruxla_env::{ActionValue, choose_legal};
use ruxla_ir::HostArray;

/// Bitwise equality of leaves (NaN equal to NaN).
fn same(a: &[HostArray], b: &[HostArray]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.shape() == y.shape() && x.to_bytes() == y.to_bytes())
}

/// The index of the action at step `t` of the episode from `seed`.
fn index(t: usize, seed: i64) -> u64 {
    t as u64 * 2_654_435_761 + seed as u64 * 7
}

/// Steps the native and the compiled environment from three seeds with the
/// same keys and actions (`choose_legal` or `pattern` of [`index`]) and
/// compares every output bit for bit.
fn check<E: Environment, C: CompiledEnv>(env: E, compiled: C, steps: usize) {
    let name = env.name().to_string();
    assert_eq!(compiled.name(), name);
    let params = env.default_params::<Native>();
    for seed in 0..3i64 {
        let (obs, mut state) = env.reset(random::key::<Native>(seed), &params);
        let (cobs, mut cstate) = compiled.reset(key(seed));
        assert!(
            same(&leaves(&obs), &compiled.obs_leaves(&cobs)),
            "{name}: reset obs"
        );
        assert!(
            same(&leaves(&state), &compiled.state_leaves(&cstate)),
            "{name}: reset state"
        );
        let mut k = random::key::<Native>(seed + 100);
        let mut ck = key(seed + 100);
        for t in 0..steps {
            let (next, sub) = random::split2(&k);
            k = next;
            let (cnext, csub) = split_key(ck);
            ck = cnext;
            let ai = index(t, seed);
            let space = env.action_space();
            // Environments with legal actions take the `choose_legal` one,
            // and the masks agree too.
            let mask = env.legal_action_mask(&state).map(|m| m.to_vec());
            let mut cmask = vec![false; space.mask_len()];
            let has_mask = compiled.legal_action_mask(&cstate, &mut cmask);
            assert_eq!(mask.is_some(), has_mask, "{name}: whether there is a mask");
            let (ea, a) = match &mask {
                Some(m) => {
                    assert_eq!(m, &cmask, "{name}: legal action mask at {t}");
                    let j = choose_legal(m, ai);
                    (
                        ActionValue::from_joint(&space, j),
                        <C::Action as CompiledAction>::from_joint(&space, j),
                    )
                }
                None => (
                    ActionValue::pattern(&space, ai),
                    <C::Action as CompiledAction>::pattern(&space, ai),
                ),
            };
            let s = env.step(sub, &state, ea, &params);
            let c = compiled.step(csub, &cstate, a);
            // The step in place gives the same state, observation, and
            // scalars.
            let mut s2 = cstate.clone();
            let mut o2 = c.obs.clone();
            let info = compiled.step_in_place(csub, &mut s2, a, &mut o2);
            let (mut s3, mut o3, mut f3) = (cstate.clone(), c.obs.clone(), c.obs.clone());
            let info3 = compiled.step_in_place_with_final(csub, &mut s3, a, &mut o3, &mut f3);
            assert!(
                same(
                    &compiled.state_leaves(&s3),
                    &compiled.state_leaves(&c.state)
                ),
                "{name}: with final: state at {t}"
            );
            assert!(
                same(&compiled.obs_leaves(&o3), &compiled.obs_leaves(&c.obs)),
                "{name}: with final: obs at {t}"
            );
            assert!(
                same(
                    &compiled.obs_leaves(&f3),
                    &compiled.obs_leaves(&c.final_observation)
                ),
                "{name}: with final: final obs at {t}"
            );
            assert_eq!(info3, info, "{name}: with final at {t}");
            assert!(
                same(
                    &compiled.state_leaves(&s2),
                    &compiled.state_leaves(&c.state)
                ),
                "{name}: step in place: state at {t}"
            );
            assert!(
                same(&compiled.obs_leaves(&o2), &compiled.obs_leaves(&c.obs)),
                "{name}: step in place: obs at {t}"
            );
            assert_eq!(
                (
                    info.reward.to_bits(),
                    info.terminated,
                    info.truncated,
                    info.discount.to_bits()
                ),
                (
                    c.reward.to_bits(),
                    c.terminated,
                    c.truncated,
                    c.discount.to_bits()
                ),
                "{name}: step in place at {t}"
            );
            let at = format!("{name}: seed {seed}, step {t}");
            assert!(
                same(&leaves(&s.state), &compiled.state_leaves(&c.state)),
                "{at}: state\n{:?}\n{:?}",
                leaves(&s.state),
                compiled.state_leaves(&c.state)
            );
            assert!(
                same(&leaves(&s.obs), &compiled.obs_leaves(&c.obs)),
                "{at}: obs"
            );
            assert!(
                same(
                    &leaves(&s.final_observation),
                    &compiled.obs_leaves(&c.final_observation)
                ),
                "{at}: final observation"
            );
            assert_eq!(
                s.reward.value().to_bits(),
                c.reward.to_bits(),
                "{at}: reward"
            );
            assert_eq!(s.terminated.value(), c.terminated, "{at}: terminated");
            assert_eq!(s.truncated.value(), c.truncated, "{at}: truncated");
            assert_eq!(
                s.discount.value().to_bits(),
                c.discount.to_bits(),
                "{at}: discount"
            );
            state = s.state;
            cstate = c.state;
        }
    }
}

macro_rules! agree {
    ($test:ident, $env:expr, $module:ident, $steps:expr) => {
        #[test]
        fn $test() {
            check($env, ruxla_env_aot::$module::Env, $steps);
        }
    };
}

agree!(cartpole, ruxla_env::CartPole, cartpole, 600);
agree!(acrobot, ruxla_env::Acrobot, acrobot, 600);
agree!(pendulum, ruxla_env::Pendulum, pendulum, 600);
agree!(breakout, ruxla_env::Breakout, breakout, 600);
agree!(tic_tac_toe, ruxla_env::TicTacToe, tic_tac_toe, 300);
