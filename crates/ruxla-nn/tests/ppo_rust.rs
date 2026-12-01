//! PPO trained in Rust only (`examples/ppo_cartpole`) learns CartPole as
//! PureJaxRL does: the learning curves, averaged over seeds, are close to
//! those of `tests/data/purejaxrl_cartpole.json` (from
//! `python/tools/gen_ppo_curves.py`).
//!
//! The training is compiled with XLA, so the test needs the PJRT CPU plugin
//! (`scripts/fetch-pjrt-plugins.sh`); run it with `cargo test -- --ignored`.

// The test uses only part of the example's code.
#[path = "../examples/ppo_cartpole/ppo.rs"]
#[allow(dead_code)]
mod ppo;

use std::path::PathBuf;

use ruxla_core::runtime::{self, Platform};
use ruxla_core::{Key, Trace, jit, random};
use serde_json::Value;

use ppo::{ActorCritic, Config};

const SEEDS: i64 = 4;

/// The mean of each block of `block` updates.
fn block_means(returns: &[f32], block: usize) -> Vec<f64> {
    returns
        .chunks(block)
        .map(|c| c.iter().map(|&r| f64::from(r)).sum::<f64>() / c.len() as f64)
        .collect()
}

#[test]
#[ignore = "needs the PJRT CPU plugin"]
fn ppo_in_rust_learns_like_purejaxrl() {
    let path = std::env::var_os("RUXLA_PJRT_CPU_PLUGIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../.cache/pjrt")
                .join(ruxla_core::runtime::Platform::Cpu.plugin_file())
        });
    runtime::set_plugin_path(Platform::Cpu, path);
    let reference: Value =
        serde_json::from_str(include_str!("data/purejaxrl_cartpole.json")).expect("valid data");
    let block = reference["block"].as_u64().unwrap() as usize;
    let curves: Vec<Vec<f64>> = reference["curves"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            c["block_means"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect()
        })
        .collect();
    let n_blocks = curves[0].len();
    let mean_curve = |cs: &[Vec<f64>]| -> Vec<f64> {
        (0..n_blocks)
            .map(|b| cs.iter().map(|c| c[b]).sum::<f64>() / cs.len() as f64)
            .collect()
    };
    let expected = mean_curve(&curves);

    let config = Config::default();
    let train = jit(move |(key, params): (Key<Trace>, ActorCritic<Trace>)| {
        ppo::train(&config, key, params)
    });
    let (obs, actions) = ppo::sizes();
    let ours: Vec<Vec<f64>> = (0..SEEDS)
        .map(|seed| {
            let (key, init_key) = random::split2(&random::key(seed));
            let params = ActorCritic::init(&init_key, obs, actions);
            let (returns, _) = train.call(&(key, params));
            block_means(&returns.to_vec(), block)
        })
        .collect();
    let got = mean_curve(&ours);
    eprintln!("PureJaxRL: {expected:.1?}\nruxla:     {got:.1?}");

    // Over the whole training and over its second half, the mean returns
    // are within 15% of PureJaxRL's (the spread between seeds is larger).
    let avg = |c: &[f64]| c.iter().sum::<f64>() / c.len() as f64;
    let (e, g) = (avg(&expected), avg(&got));
    assert!(
        (g - e).abs() <= 0.15 * e,
        "mean return {g:.1}, PureJaxRL {e:.1}"
    );
    let half = n_blocks / 2;
    let (e2, g2) = (avg(&expected[half..]), avg(&got[half..]));
    assert!(
        (g2 - e2).abs() <= 0.15 * e2,
        "second half {g2:.1}, PureJaxRL {e2:.1}"
    );
}
