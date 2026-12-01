//! Runs a PPO policy trained in JAX (`python/tools/export_ppo_policy.py`) with
//! ruxla's CartPole, natively and, if a PJRT plugin is configured, with XLA.
//!
//! ```text
//! cargo run --release -p ruxla-nn --example cartpole_policy -- [weights.safetensors]
//! ```

use std::time::Instant;

use ruxla_core::random;
use ruxla_core::{Array, Backend, I32, Native, Trace, Tree, jit, jnp};
use ruxla_env::{CartPole, CartPoleParams, Environment};
use ruxla_nn::{Dense, Weights, tanh};

/// PureJaxRL's actor for CartPole (the critic is not needed to act).
#[derive(Clone, Debug, Tree)]
struct Actor<B: Backend> {
    layers: [Dense<B>; 3],
}

impl<B: Backend> Actor<B> {
    fn act(&self, obs: &Array<B, f32>) -> I32<B> {
        let x = tanh(self.layers[0].apply(obs));
        let x = tanh(self.layers[1].apply(&x));
        jnp::argmax(self.layers[2].apply(&x), 0).to_scalar()
    }
}

/// The return of one greedy episode of at most 500 steps, natively (with a
/// real loop that stops at the end of the episode).
fn episode(actor: &Actor<Native>, seed: i64, params: &CartPoleParams<Native>) -> f32 {
    let env = CartPole;
    let (mut key, reset_key) = random::split2(&random::key::<Native>(seed));
    let (mut obs, mut state) = env.reset(reset_key, params);
    let mut total = 0.0;
    for _ in 0..500 {
        let (next, step_key) = random::split2(&key);
        key = next;
        let st = env.step(step_key, &state, actor.act(&obs), params);
        total += st.reward.value();
        if st.terminated.value() || st.truncated.value() {
            break;
        }
        (obs, state) = (st.obs, st.state);
    }
    total
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        format!(
            "{}/tests/data/ppo_cartpole.safetensors",
            env!("CARGO_MANIFEST_DIR")
        )
    });
    let weights = Weights::from_safetensors(&std::fs::read(&path).expect("read the weights"))
        .expect("parse the weights");
    let actor = Actor::<Native> {
        layers: std::array::from_fn(|i| {
            Dense::load(&weights, &format!("params/Dense_{i}")).expect("load a layer")
        }),
    };
    let params = CartPole.default_params::<Native>();

    let start = Instant::now();
    let returns: Vec<f32> = (0..16).map(|s| episode(&actor, s, &params)).collect();
    let steps: f32 = returns.iter().sum();
    let secs = start.elapsed().as_secs_f64();
    println!(
        "native: returns {returns:?}, {steps} steps in {secs:.3} s ({:.0} steps/s, policy and environment)",
        f64::from(steps) / secs
    );

    // With XLA: the policy step is compiled once and called for each step.
    let act = jit(|(a, obs): (Actor<Trace>, Array<Trace, f32>)| a.act(&obs));
    let obs = CartPole.reset(random::key::<Native>(0), &params).0;
    match act.try_call(&(actor.clone(), obs.clone())) {
        Ok(a) => println!(
            "XLA: the action for the first observation is {} (natively {})",
            a.value(),
            actor.act(&obs).value()
        ),
        Err(e) => println!("XLA: skipped ({e})"),
    }
}
