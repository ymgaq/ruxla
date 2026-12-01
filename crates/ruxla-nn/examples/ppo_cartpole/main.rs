//! Trains PPO on CartPole in Rust only (a port of PureJaxRL's `ppo.py`) and
//! prints the learning curve as JSON: the mean return of the episodes that
//! ended in each update.
//!
//! The training is traced once and compiled with XLA, so it needs the PJRT
//! plugin (`scripts/fetch-pjrt-plugins.sh`):
//!
//! ```text
//! cargo run --release -p ruxla-nn --example ppo_cartpole -- --seed 0 --timesteps 500000 [--platform cuda]
//! ```

mod ppo;

use std::path::PathBuf;
use std::time::Instant;

use ruxla_core::runtime::{self, Platform};
use ruxla_core::{Key, Trace, jit, random};

use ppo::{ActorCritic, Config};

fn main() {
    let mut config = Config::default();
    let mut seed = 0i64;
    let mut platform = Platform::Cpu;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().expect("a value after the option");
        match a.as_str() {
            "--seed" => seed = value().parse().expect("an integer seed"),
            "--timesteps" => config.total_timesteps = value().parse().expect("an integer"),
            "--num-envs" => config.num_envs = value().parse().expect("an integer"),
            "--platform" => {
                platform = match value().as_str() {
                    "cpu" => Platform::Cpu,
                    "cuda" => Platform::Cuda,
                    other => panic!("unknown platform {other}; expected cpu or cuda"),
                }
            }
            other => panic!("unknown option {other}"),
        }
    }
    let cache = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.cache/pjrt");
    if std::env::var_os("RUXLA_PJRT_CPU_PLUGIN").is_none() {
        runtime::set_plugin_path(Platform::Cpu, cache.join(Platform::Cpu.plugin_file()));
    }
    if std::env::var_os("RUXLA_PJRT_CUDA_PLUGIN").is_none() {
        runtime::set_plugin_path(Platform::Cuda, cache.join(Platform::Cuda.plugin_file()));
    }
    runtime::set_platform(platform);
    let key = random::key(seed);
    let (key, init_key) = random::split2(&key);
    let (obs, actions) = ppo::sizes();
    let params = ActorCritic::init(&init_key, obs, actions);
    let train = jit(move |(key, params): (Key<Trace>, ActorCritic<Trace>)| {
        ppo::train(&config, key, params)
    });
    // The first call traces and compiles; the second runs the compiled
    // program again (with the same inputs, so with the same results).
    let start = Instant::now();
    let (returns, _params) = train.call(&(key.clone(), params.clone()));
    let first = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let _ = train.call(&(key, params));
    let seconds = start.elapsed().as_secs_f64();
    eprintln!("compile and run: {first:.3} s, run: {seconds:.3} s");
    let returns = returns.to_vec();
    println!(
        "{{\"seed\": {seed}, \"num_updates\": {}, \"seconds\": {seconds:.3}, \"returns\": {:?}}}",
        returns.len(),
        returns
    );
}
