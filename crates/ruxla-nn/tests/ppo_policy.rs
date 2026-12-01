//! A PPO policy trained in JAX (PureJaxRL on gymnax's CartPole) runs in Rust,
//! natively and with XLA, with the outputs of JAX and the same returns.
//!
//! The weights and the reference outputs were written by
//! `python/tools/export_ppo_policy.py`.

use std::path::PathBuf;

use ruxla_core::random::{self, Key};
use ruxla_core::runtime::{self, Platform};
use ruxla_core::{Array, Backend, F32, I32, Native, Shape, Trace, Tree, interpret, jit, jnp, lax};
use ruxla_env::{CartPole, CartPoleParams, CartPoleState, Environment};
use ruxla_nn::{Dense, Weights, tanh};
use serde_json::Value;

const SAFETENSORS: &[u8] = include_bytes!("data/ppo_cartpole.safetensors");
const MSGPACK: &[u8] = include_bytes!("data/ppo_cartpole.msgpack");

fn data() -> Value {
    serde_json::from_str(include_str!("data/ppo_cartpole.json")).unwrap()
}

fn f32s(v: &Value) -> Array<Native, f32> {
    let shape: Vec<usize> = v["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_u64().unwrap() as usize)
        .collect();
    let values = v["bits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| f32::from_bits(b.as_u64().unwrap() as u32))
        .collect();
    Array::from_vec(values, shape)
}

/// PureJaxRL's actor-critic for CartPole: two MLPs of 64 tanh units.
#[derive(Clone, Debug, Tree)]
struct ActorCritic<B: Backend> {
    layers: [Dense<B>; 6],
}

impl<B: Backend> ActorCritic<B> {
    /// The action logits and the value of observations `[..., 4]`.
    fn apply(&self, x: &Array<B, f32>) -> (Array<B, f32>, Array<B, f32>) {
        let l = &self.layers;
        let actor = tanh(l[0].apply(x));
        let actor = tanh(l[1].apply(&actor));
        let logits = l[2].apply(&actor);
        let critic = tanh(l[3].apply(x));
        let critic = tanh(l[4].apply(&critic));
        let value = l[5].apply(&critic);
        // `jnp.squeeze(critic, axis=-1)`.
        let mut shape = value.shape();
        shape.remove(shape.rank() - 1);
        (logits, value.reshape(shape))
    }

    /// The action with the largest logit, for one observation.
    fn greedy(&self, obs: &Array<B, f32>) -> I32<B> {
        let (logits, _) = self.apply(obs);
        jnp::argmax(&logits, 0).to_scalar()
    }
}

impl ActorCritic<Native> {
    fn load(w: &Weights) -> Self {
        Self {
            layers: std::array::from_fn(|i| Dense::load(w, &format!("params/Dense_{i}")).unwrap()),
        }
    }
}

fn policy() -> ActorCritic<Native> {
    ActorCritic::load(&Weights::from_safetensors(SAFETENSORS).unwrap())
}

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

/// Checks outputs against JAX's: the dot products are summed in another
/// order (and with fused multiply-adds) by XLA.
#[track_caller]
fn assert_close(what: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{what}");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= 1e-5 + 1e-5 * e.abs(),
            "{what}: element {i}: {a} vs {e}"
        );
    }
}

#[test]
fn safetensors_and_flax_msgpack_hold_the_same_weights() {
    let a = Weights::from_safetensors(SAFETENSORS).unwrap();
    let b = Weights::from_flax_msgpack(MSGPACK).unwrap();
    let names: Vec<&str> = a.names().collect();
    assert_eq!(names, b.names().collect::<Vec<_>>());
    assert_eq!(names.len(), 12);
    for n in names {
        assert_eq!(a.get(n).unwrap(), b.get(n).unwrap(), "{n}");
    }
}

#[test]
fn outputs_match_jax_natively_and_as_ir() {
    let d = data();
    let obs = f32s(&d["obs"]);
    let (logits, values) = (f32s(&d["logits"]), f32s(&d["values"]));
    let p = policy();
    let (l, v) = p.apply(&obs);
    assert_close("logits natively", &l.to_vec(), &logits.to_vec());
    assert_close("values natively", &v.to_vec(), &values.to_vec());
    let (li, vi) = interpret(
        |(p, x): (ActorCritic<Trace>, Array<Trace, f32>)| p.apply(&x),
        &(p.clone(), obs.clone()),
    );
    assert_eq!(
        li.to_vec(),
        l.to_vec(),
        "the interpreter agrees with native"
    );
    assert_eq!(vi.to_vec(), v.to_vec());
}

/// One greedy episode as JAX runs it in `python/tools/export_ppo_policy.py`: the
/// sum of rewards over at most 500 steps.
fn greedy_episode<B: Backend>(
    p: &ActorCritic<B>,
    key: Key<B>,
    params: &CartPoleParams<B>,
) -> F32<B> {
    let env = CartPole;
    let (key, reset_key) = random::split2(&key);
    let (obs, state) = env.reset(reset_key, params);
    type Carry<B> = (
        Array<B, f32>,
        CartPoleState<B>,
        Key<B>,
        F32<B>,
        ruxla_core::Bool<B>,
    );
    let (_, _, _, total, _) = lax::fori_loop(
        0,
        500,
        |_, (obs, state, key, total, done): Carry<B>| {
            let action = p.greedy(&obs);
            let (key, step_key) = random::split2(&key);
            let st = env.step(step_key, &state, action, params);
            let total = total + lax::select(done, F32::new(0.0), st.reward);
            let done = done | st.terminated | st.truncated;
            (st.obs, st.state, key, total, done)
        },
        (obs, state, key, F32::new(0.0), ruxla_core::Bool::new(false)),
    );
    total
}

#[test]
fn greedy_returns_match_jax_natively() {
    let d = data();
    let p = policy();
    let params = CartPole.default_params::<Native>();
    for (seed, expected) in d["greedy_seeds"]
        .as_array()
        .unwrap()
        .iter()
        .zip(d["greedy_returns"].as_array().unwrap())
    {
        let key = random::key::<Native>(seed.as_i64().unwrap());
        let total = greedy_episode(&p, key, &params).value();
        assert_eq!(f64::from(total), expected.as_f64().unwrap(), "seed {seed}");
    }
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn policy_and_rollouts_match_jax_with_xla() {
    use_plugin();
    let d = data();
    let obs = f32s(&d["obs"]);
    let p = policy();
    let apply = jit(|(p, x): (ActorCritic<Trace>, Array<Trace, f32>)| p.apply(&x));
    let (l, v) = apply.call(&(p.clone(), obs));
    assert_close("logits with XLA", &l.to_vec(), &f32s(&d["logits"]).to_vec());
    assert_close("values with XLA", &v.to_vec(), &f32s(&d["values"]).to_vec());

    let episode = jit(
        |(p, key, params): (ActorCritic<Trace>, Key<Trace>, CartPoleParams<Trace>)| {
            greedy_episode(&p, key, &params)
        },
    );
    let params = CartPole.default_params::<Native>();
    for (seed, expected) in d["greedy_seeds"]
        .as_array()
        .unwrap()
        .iter()
        .zip(d["greedy_returns"].as_array().unwrap())
    {
        let key = random::key::<Native>(seed.as_i64().unwrap());
        let total = episode.call(&(p.clone(), key, params.clone())).value();
        assert_eq!(f64::from(total), expected.as_f64().unwrap(), "seed {seed}");
    }
}

/// The policy written by `ruxla.export_model` (`jax.export` and the
/// weights), called from ruxla's IR (`extern_call`).
fn exported_policy() -> (ruxla_nn::ExportedModel, Vec<Array<Native, f32>>) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/ppo_cartpole_model");
    let model = ruxla_nn::ExportedModel::load(dir).unwrap();
    let params = model.params::<f32>().unwrap();
    assert_eq!(model.num_args(), 1);
    assert_eq!(model.param_names()[0], "params/Dense_0/bias");
    // The same weights as the safetensors file of the Rust layers.
    let w = Weights::from_safetensors(SAFETENSORS).unwrap();
    for n in model.param_names() {
        assert_eq!(model.weights.get(n).unwrap(), w.get(n).unwrap());
    }
    (model, params)
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn exported_jax_policy_runs_with_ruxla_environments() {
    use_plugin();
    let d = data();
    let (model, weights) = exported_policy();
    let like = (
        Array::<Native, f32>::from_vec(vec![0.0; 2], [2]),
        Array::<Native, f32>::from_vec(vec![0.0], Shape::scalar()),
    );
    // Batched over observations: ruxla's vmap turns the call into a loop.
    let obs = f32s(&d["obs"]);
    let examples: Vec<_> = (0..obs.shape()[0])
        .map(|i| (weights.clone(), obs.i(i as i64)))
        .collect();
    let policy = ruxla_core::vmap(|(w, x): (Vec<Array<Trace, f32>>, Array<Trace, f32>)| {
        model.call(&w, &x, &like)
    });
    let outs = policy.call_xla(&examples).unwrap();
    let logits: Vec<f32> = outs.iter().flat_map(|(l, _)| l.to_vec()).collect();
    let values: Vec<f32> = outs.iter().flat_map(|(_, v)| v.to_vec()).collect();
    assert_close(
        "logits of the exported policy",
        &logits,
        &f32s(&d["logits"]).to_vec(),
    );
    assert_close(
        "values of the exported policy",
        &values,
        &f32s(&d["values"]).to_vec(),
    );

    // The exported policy and a ruxla environment in one program.
    let episode = jit(
        |(w, key, params): (Vec<Array<Trace, f32>>, Key<Trace>, CartPoleParams<Trace>)| {
            let env = CartPole;
            let (key, reset_key) = random::split2(&key);
            let (obs, state) = env.reset(reset_key, &params);
            type Carry = (
                Array<Trace, f32>,
                CartPoleState<Trace>,
                Key<Trace>,
                F32<Trace>,
                ruxla_core::Bool<Trace>,
            );
            let (_, _, _, total, _) = lax::fori_loop(
                0,
                500,
                |_, (obs, state, key, total, done): Carry| {
                    let (logits, _) = model.call(&w, &obs, &like);
                    let action: I32<Trace> = jnp::argmax(&logits, 0).to_scalar();
                    let (key, step_key) = random::split2(&key);
                    let st = env.step(step_key, &state, action, &params);
                    let total = total + lax::select(done, F32::new(0.0), st.reward);
                    let done = done | st.terminated | st.truncated;
                    (st.obs, st.state, key, total, done)
                },
                (obs, state, key, F32::new(0.0), ruxla_core::Bool::new(false)),
            );
            total
        },
    );
    let params = CartPole.default_params::<Native>();
    for (seed, expected) in d["greedy_seeds"]
        .as_array()
        .unwrap()
        .iter()
        .zip(d["greedy_returns"].as_array().unwrap())
    {
        let key = random::key::<Native>(seed.as_i64().unwrap());
        let total = episode
            .call(&(weights.clone(), key, params.clone()))
            .value();
        assert_eq!(f64::from(total), expected.as_f64().unwrap(), "seed {seed}");
    }
}
