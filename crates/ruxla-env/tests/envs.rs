//! The environments give the same results natively, as IR, with XLA, in a
//! `VecEnv`, and after export.

use std::path::PathBuf;

use ruxla_core::runtime::{self, Platform};
use ruxla_core::{Native, Tree, leaves, random};
use ruxla_env::testing::{Xla, check_backends, check_vmap, trees_equal};
use ruxla_env::{
    Acrobot, ActionValue, Actions, Breakout, CartPole, Environment, FlatObs, Pendulum, StepBuffers,
    TicTacToe, VecEnv, export,
};

fn use_plugin() {
    let path = std::env::var_os("RUXLA_PJRT_CPU_PLUGIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../.cache/pjrt")
                .join(ruxla_core::runtime::Platform::Cpu.plugin_file())
        });
    runtime::set_plugin_path(Platform::Cpu, path);
}

/// Runs `check_backends` for every environment, long enough for episodes
/// to end.
fn check_all_backends(xla: Xla) {
    check_backends(&CartPole, 200, 0, xla).unwrap();
    check_backends(&Acrobot, 510, 2, xla).unwrap();
    check_backends(&Breakout, 300, 12, xla).unwrap();
    check_backends(&Pendulum, 210, 16, xla).unwrap();
    check_backends(&TicTacToe, 100, 21, xla).unwrap();
}

/// Runs `check_vmap` for every environment, long enough for episodes to
/// end.
fn check_all_vmap(xla: Xla) {
    check_vmap(&CartPole, 5, 30, xla).unwrap();
    check_vmap(&Acrobot, 3, 505, xla).unwrap();
    check_vmap(&Breakout, 5, 30, xla).unwrap();
    check_vmap(&Pendulum, 3, 205, xla).unwrap();
    check_vmap(&TicTacToe, 5, 30, xla).unwrap();
}

#[test]
fn native_and_interpreter_agree() {
    check_all_backends(Xla::Skip);
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn xla_agrees() {
    use_plugin();
    check_all_backends(Xla::Run);
    check_all_vmap(Xla::Run);
}

#[test]
fn vmap_agrees_with_native_loops() {
    check_all_vmap(Xla::Skip);
}

/// A `VecEnv` gives the same results as stepping each environment in turn.
fn vec_env_matches_sequential<E: Environment + Clone>(
    env: E,
    n: usize,
    threads: usize,
    steps: usize,
) where
    E::State<Native>: Send + Sync,
    E::Params<Native>: Send + Sync,
    E::Obs<Native>: Send + Sync,
{
    let seed = 3;
    let mut envs = VecEnv::new(env.clone(), n, seed);
    envs.set_num_threads(threads);
    assert_eq!(envs.num_threads(), threads);
    let params = env.default_params::<Native>();
    let root = random::key::<Native>(seed);
    let mut seq: Vec<_> = (0..n)
        .map(|i| {
            let (key, reset_key) = random::split2(&random::fold_in(&root, i as u32));
            let (_, state) = env.reset(reset_key, &params);
            (key, state)
        })
        .collect();
    for t in 0..steps {
        let actions: Vec<E::Action<Native>> = (0..n)
            .map(|i| ActionValue::pattern(&env.action_space(), (t * 7 + i * 3) as u64))
            .collect();
        let (ints, floats) = flat_actions(&actions);
        let step = if floats.is_empty() {
            envs.step_actions(Actions::Discrete(&ints)).clone()
        } else {
            let dim = floats.len() / n;
            envs.step_actions(Actions::Continuous { data: &floats, dim })
                .clone()
        };
        for (i, (key, state)) in seq.iter_mut().enumerate() {
            let (next, step_key) = random::split2(key);
            *key = next;
            let st = env.step(step_key, state, actions[i].clone(), &params);
            *state = st.state;
            assert!(trees_equal(&st.obs, &step.obs[i]), "step {t}, env {i}");
            assert_eq!(st.reward.value(), step.reward[i]);
            assert_eq!(st.terminated.value(), step.terminated[i]);
            assert_eq!(st.truncated.value(), step.truncated[i]);
            assert!(trees_equal(&st.final_observation, &step.final_obs[i]));
            assert!(trees_equal(state, &envs.states()[i]));
        }
    }
}

#[test]
fn vec_envs_match_sequential_steps() {
    // Chunks of different sizes, on one thread and on several.
    for (n, threads) in [(7, 1), (7, 3), (40, 4), (40, 16)] {
        vec_env_matches_sequential(CartPole, n, threads, 60);
        vec_env_matches_sequential(TicTacToe, n, threads, 60);
    }
    // Environments with longer episodes, with fewer environments.
    for (n, threads) in [(7, 1), (9, 3)] {
        vec_env_matches_sequential(Acrobot, n, threads, 505);
        vec_env_matches_sequential(Breakout, n, threads, 60);
        vec_env_matches_sequential(Pendulum, n, threads, 205);
    }
}

/// `step_into` writes the results of `step` to flat buffers for `steps`
/// steps, and `reset` with the seed starts over. `random_reset` says whether
/// resets with different keys give different observations.
fn step_into_matches_step<E: Environment + Clone>(
    env: E,
    n: usize,
    threads: usize,
    steps: usize,
    random_reset: bool,
) where
    E::State<Native>: Send + Sync,
    E::Params<Native>: Send + Sync,
    E::Obs<Native>: Send + Sync + FlatObs,
{
    let flat = |obs: &[E::Obs<Native>]| -> Vec<f32> {
        obs.iter()
            .flat_map(|o| leaves(o).into_iter())
            .flat_map(|l| l.convert(ruxla_core::DType::F32).to_vec::<f32>().unwrap())
            .collect()
    };
    let mut a = VecEnv::new(env.clone(), n, 11);
    let mut b = VecEnv::new(env.clone(), n, 11);
    a.set_num_threads(threads);
    let len = a.obs_len();
    assert_eq!(len, a.obs_shape().unwrap().iter().product::<usize>());
    let mut start = vec![0.0; n * len];
    a.obs_into(&mut start);
    assert_eq!(start, b.obs_f32());
    let mut obs = vec![f32::NAN; n * len];
    let mut final_obs = vec![f32::NAN; n * len];
    let mut reward = vec![f32::NAN; n];
    let mut terminated = vec![false; n];
    let mut truncated = vec![false; n];
    let mut ended = 0;
    for t in 0..steps {
        let actions: Vec<E::Action<Native>> = (0..n)
            .map(|i| ActionValue::pattern(&env.action_space(), (t * 5 + i) as u64))
            .collect();
        let (ints, floats) = flat_actions(&actions);
        let actions = if floats.is_empty() {
            Actions::Discrete(&ints)
        } else {
            Actions::Continuous {
                data: &floats,
                dim: floats.len() / n,
            }
        };
        a.step_into_actions(
            actions,
            StepBuffers {
                obs: &mut obs,
                reward: &mut reward,
                terminated: &mut terminated,
                truncated: &mut truncated,
                final_obs: &mut final_obs,
            },
        );
        let step = b.step_actions(actions);
        assert_eq!(obs, flat(&step.obs), "step {t}");
        assert_eq!(final_obs, flat(&step.final_obs), "step {t}");
        assert_eq!(reward, step.reward);
        assert_eq!(terminated, step.terminated);
        assert_eq!(truncated, step.truncated);
        ended += (0..n).filter(|&i| terminated[i] || truncated[i]).count();
    }
    assert!(ended > 0, "no episode ended");
    a.reset(Some(11));
    a.obs_into(&mut obs);
    assert_eq!(obs, start);
    // Without a seed, the new episodes come from the keys.
    if random_reset {
        a.reset(None);
        a.obs_into(&mut obs);
        assert_ne!(obs, start);
    }
}

#[test]
fn vec_envs_write_flat_buffers() {
    for (n, threads) in [(5, 1), (37, 4)] {
        step_into_matches_step(CartPole, n, threads, 80, true);
        step_into_matches_step(Acrobot, n, threads, 505, true);
        step_into_matches_step(Breakout, n, threads, 80, true);
        step_into_matches_step(Pendulum, n, threads, 205, true);
    }
}

/// The exported `step` runs with the interpreter like the native step.
fn exported_step_matches<E: Environment>(env: &E) {
    let dir = std::env::temp_dir().join(format!(
        "ruxla-export-{}-{}",
        env.name(),
        std::process::id()
    ));
    export(env, &dir).unwrap();
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["env"]["name"], env.name());
    assert_eq!(manifest["env"]["num_actions"], env.num_actions());
    let bytes = std::fs::read(dir.join("step.ruxlair")).unwrap();
    let f = ruxla_ir::serialize::from_bytes(&bytes, &ruxla_prims::by_name).unwrap();

    let params = env.default_params::<Native>();
    let (_, state) = env.reset(random::key(5), &params);
    let key = random::key::<Native>(6);
    let action: E::Action<Native> = ActionValue::pattern(&env.action_space(), 1);
    let mut args = leaves(&key);
    args.extend(leaves(&state));
    args.extend(leaves(&action));
    args.extend(leaves(&params));
    let outs = ruxla_interp::eval(&f, &args).unwrap();
    let st = env.step(key, &state, action.clone(), &params);
    let mut expected = leaves(&st.obs);
    expected.extend(leaves(&st.state));
    expected.extend(leaves(&st.reward));
    expected.extend(leaves(&st.terminated));
    expected.extend(leaves(&st.truncated));
    expected.extend(leaves(&st.final_observation));
    expected.extend(leaves(&st.discount));
    assert_eq!(outs.len(), expected.len());
    for (a, e) in outs.iter().zip(&expected) {
        assert_eq!(a.to_bytes(), e.to_bytes());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn exported_environments_run_as_ir() {
    exported_step_matches(&CartPole);
    exported_step_matches(&Acrobot);
    exported_step_matches(&Breakout);
    exported_step_matches(&Pendulum);
    exported_step_matches(&TicTacToe);
}

/// The actions as flat buffers: integers (discrete) or floats (continuous).
fn flat_actions<A: Tree<Native>>(actions: &[A]) -> (Vec<i32>, Vec<f32>) {
    let (mut ints, mut floats) = (Vec::new(), Vec::new());
    for a in actions {
        for l in leaves(a) {
            match l.dtype() {
                ruxla_core::DType::I32 => ints.extend(l.as_slice::<i32>().unwrap()),
                _ => floats.extend(l.as_slice::<f32>().unwrap()),
            }
        }
    }
    (ints, floats)
}
