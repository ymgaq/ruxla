//! Steps an imported environment natively: a batch of environments on all
//! cores (`CompiledVecEnv`) with the actions `ActionValue::pattern` (legal
//! ones where the environment has a mask), printing the steps per second and
//! the mean return of the episodes that ended.
//!
//! ```text
//! cargo run --release -p ruxla-env-jax --example run -- <module> [num_envs] [steps]
//! ```

use ruxla_env::compiled::{CompiledEnv, Visitor};
use ruxla_env::{
    ActionSpace, Actions, CompiledVecEnv, StepBuffers, choose_legal, pattern_continuous,
    pattern_discrete,
};

struct Run {
    num_envs: usize,
    steps: usize,
}

impl Visitor for Run {
    type Output = ();

    fn visit<E: CompiledEnv + Clone + 'static>(&mut self, module: &str, env: &E) {
        let n = self.num_envs;
        let space = env.action_space();
        let mut envs = CompiledVecEnv::new(env.clone(), n, 0);
        let len = envs.obs_len();
        let (mut obs, mut final_obs) = (vec![0.0; n * len], vec![0.0; n * len]);
        let (mut reward, mut terminated, mut truncated) =
            (vec![0.0; n], vec![false; n], vec![false; n]);
        let joint = space.mask_len();
        let mut mask = vec![false; n * joint];
        let (mut returns, mut ended, mut total) = (vec![0.0f64; n], 0usize, 0.0f64);
        let start = std::time::Instant::now();
        for t in 0..self.steps {
            let index = |i: usize| (t * n + i) as u64;
            let has_mask = envs.legal_action_masks_into(&mut mask);
            let ints: Vec<i32>;
            let floats: Vec<f32>;
            let actions = match &space {
                ActionSpace::Discrete(k) => {
                    ints = (0..n)
                        .map(|i| {
                            if has_mask {
                                choose_legal(&mask[i * joint..(i + 1) * joint], index(i)) as i32
                            } else {
                                pattern_discrete(index(i), *k)
                            }
                        })
                        .collect();
                    Actions::Discrete(&ints)
                }
                ActionSpace::MultiDiscrete(nvec) => {
                    ints = (0..n)
                        .flat_map(|i| {
                            nvec.iter().enumerate().map(move |(k, &m)| {
                                pattern_discrete(index(i).wrapping_add(k as u64 * 40_503), m)
                            })
                        })
                        .collect();
                    Actions::MultiDiscrete {
                        data: &ints,
                        dim: nvec.len(),
                    }
                }
                ActionSpace::Box { low, high, .. } => {
                    floats = (0..n)
                        .flat_map(|i| {
                            (0..low.len())
                                .map(move |k| pattern_continuous(index(i), k, low[k], high[k]))
                        })
                        .collect();
                    Actions::Continuous {
                        data: &floats,
                        dim: low.len(),
                    }
                }
            };
            envs.step_into_actions(
                actions,
                StepBuffers {
                    obs: &mut obs,
                    reward: &mut reward,
                    terminated: &mut terminated,
                    truncated: &mut truncated,
                    final_obs: &mut final_obs,
                },
            );
            for i in 0..n {
                returns[i] += f64::from(reward[i]);
                if terminated[i] || truncated[i] {
                    ended += 1;
                    total += returns[i];
                    returns[i] = 0.0;
                }
            }
        }
        let secs = start.elapsed().as_secs_f64();
        println!(
            "{module} ({}): {n} environments x {} steps on {} threads, {:.2e} steps per second, \
             {ended} episodes ended (mean return {:.3})",
            env.name(),
            self.steps,
            envs.num_threads(),
            (n * self.steps) as f64 / secs,
            if ended > 0 { total / ended as f64 } else { 0.0 },
        );
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(module) = args.next() else {
        eprintln!(
            "usage: run <module> [num_envs] [steps]; compiled modules: {:?}",
            ruxla_env_jax::MODULES
        );
        std::process::exit(2);
    };
    let mut run = Run {
        num_envs: args
            .next()
            .map_or(1024, |s| s.parse().expect("a number of environments")),
        steps: args
            .next()
            .map_or(1000, |s| s.parse().expect("a number of steps")),
    };
    // The compiled environments keep their arrays on the stack.
    std::thread::Builder::new()
        .stack_size(1 << 28)
        .spawn(move || {
            ruxla_env_jax::visit(&module, &mut run).unwrap_or_else(|| {
                panic!(
                    "`{module}` was not compiled; compiled modules: {:?}",
                    ruxla_env_jax::MODULES
                )
            });
        })
        .expect("a thread")
        .join()
        .expect("the run");
}
