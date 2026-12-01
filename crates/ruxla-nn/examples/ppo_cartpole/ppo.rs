//! PPO on CartPole, written in Rust only: a port of PureJaxRL's `ppo.py`
//! (https://github.com/luchris429/purejaxrl), the same algorithm as
//! `python/examples/ppo_cartpole.py`.
//!
//! The whole training (rollouts with the environments batched by `vmap`,
//! the advantages, and the updates with `value_and_grad` and Adam) is one
//! traced program, which `jit` compiles with XLA.

use ruxla_core::{
    Array, Backend, I32, Key, Native, Scalar, Trace, Tree, jnp, lax, random, value_and_grad, vmap,
};
use ruxla_env::{CartPole, Environment};
use ruxla_nn::Dense;
use ruxla_nn::init::{orthogonal, zeros};
use ruxla_nn::optim::{
    Chain, ClipByGlobalNorm, GradientTransformation, ScaleByAdam, ScaleBySchedule, Schedule,
    apply_updates,
};

/// The hyperparameters (PureJaxRL's defaults for CartPole).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Config {
    pub(crate) lr: f64,
    pub(crate) num_envs: usize,
    pub(crate) num_steps: usize,
    pub(crate) total_timesteps: usize,
    pub(crate) update_epochs: usize,
    pub(crate) num_minibatches: usize,
    pub(crate) gamma: f32,
    pub(crate) gae_lambda: f32,
    pub(crate) clip_eps: f32,
    pub(crate) ent_coef: f32,
    pub(crate) vf_coef: f32,
    pub(crate) max_grad_norm: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            lr: 2.5e-4,
            num_envs: 4,
            num_steps: 128,
            total_timesteps: 500_000,
            update_epochs: 4,
            num_minibatches: 4,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_eps: 0.2,
            ent_coef: 0.01,
            vf_coef: 0.5,
            max_grad_norm: 0.5,
        }
    }
}

impl Config {
    pub(crate) fn num_updates(&self) -> usize {
        self.total_timesteps / self.num_steps / self.num_envs
    }

    fn batch_size(&self) -> usize {
        self.num_envs * self.num_steps
    }
}

/// The actor and the critic, two separate MLPs with 64 tanh units in two
/// layers (PureJaxRL's `ActorCritic`).
#[derive(Clone, Debug, Tree)]
pub(crate) struct ActorCritic<B: Backend> {
    pub(crate) actor0: Dense<B>,
    pub(crate) actor1: Dense<B>,
    pub(crate) actor2: Dense<B>,
    pub(crate) critic0: Dense<B>,
    pub(crate) critic1: Dense<B>,
    pub(crate) critic2: Dense<B>,
}

fn dense(key: &Key<Native>, inputs: usize, outputs: usize, scale: f64) -> Dense<Native> {
    Dense {
        kernel: orthogonal(key, inputs, outputs, scale),
        bias: zeros(&[outputs]),
    }
}

impl ActorCritic<Native> {
    /// Orthogonal weights with PureJaxRL's scales and zero biases.
    pub(crate) fn init(key: &Key<Native>, obs: usize, actions: usize) -> Self {
        let k = random::split(key, 6);
        let s = 2f64.sqrt();
        Self {
            actor0: dense(&k.get(0), obs, 64, s),
            actor1: dense(&k.get(1), 64, 64, s),
            actor2: dense(&k.get(2), 64, actions, 0.01),
            critic0: dense(&k.get(3), obs, 64, s),
            critic1: dense(&k.get(4), 64, 64, s),
            critic2: dense(&k.get(5), 64, 1, 1.0),
        }
    }
}

impl<B: Backend> ActorCritic<B> {
    /// The logits of the policy and the value.
    pub(crate) fn apply(&self, x: &Array<B, f32>) -> (Array<B, f32>, Array<B, f32>) {
        let a = jnp::tanh(self.actor0.apply(x));
        let a = jnp::tanh(self.actor1.apply(&a));
        let logits = self.actor2.apply(&a);
        let c = jnp::tanh(self.critic0.apply(x));
        let c = jnp::tanh(self.critic1.apply(&c));
        let v = self.critic2.apply(&c);
        let shape = v.shape();
        let value = v.reshape(shape[..shape.rank() - 1].to_vec());
        (logits, value)
    }
}

/// `jax.nn.log_softmax` over the last axis.
fn log_softmax<B: Backend>(logits: &Array<B, f32>) -> Array<B, f32> {
    let m = jnp::expand_dims(jnp::max(logits, -1), -1);
    let shifted = logits - m;
    let lse = jnp::expand_dims(jnp::log(jnp::sum(jnp::exp(&shifted), -1)), -1);
    shifted - lse
}

/// The log-probability of `action` (distrax's `Categorical.log_prob`).
fn log_prob<B: Backend>(logits: &Array<B, f32>, action: &Array<B, i32>) -> Array<B, f32> {
    let n = logits.shape()[logits.ndim() - 1];
    let one_hot = jnp::equal(jnp::expand_dims(action, -1), jnp::arange::<B, i32>(n)).cast::<f32>();
    jnp::sum(log_softmax(logits) * one_hot, -1)
}

/// The entropy (distrax's `Categorical.entropy`).
fn entropy<B: Backend>(logits: &Array<B, f32>) -> Array<B, f32> {
    let ls = log_softmax(logits);
    -jnp::sum(jnp::exp(&ls) * ls, -1)
}

/// PureJaxRL's learning rate: decreased linearly once per update (of
/// `steps_per_update` optimizer steps).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PpoSchedule {
    lr: f64,
    steps_per_update: i32,
    num_updates: i32,
}

impl Schedule for PpoSchedule {
    fn at<B: Backend, T: ruxla_core::Float>(&self, count: I32<B>) -> Scalar<B, T> {
        let c = |v: f64| Scalar::<B, T>::from(T::from_value(ruxla_ir::Value::Float(v)));
        let k = count / self.steps_per_update;
        let frac = c(1.0) - k.cast::<T>() / c(f64::from(self.num_updates));
        c(self.lr) * frac
    }
}

type Optimizer = Chain<ClipByGlobalNorm, Chain<ScaleByAdam, ScaleBySchedule<PpoSchedule>>>;

pub(crate) fn optimizer(config: &Config) -> Optimizer {
    let adam = ScaleByAdam {
        eps: 1e-5,
        ..ScaleByAdam::default()
    };
    let schedule = PpoSchedule {
        lr: config.lr,
        steps_per_update: (config.num_minibatches * config.update_epochs) as i32,
        num_updates: config.num_updates() as i32,
    };
    Chain(
        ClipByGlobalNorm(config.max_grad_norm),
        Chain(adam, ScaleBySchedule(schedule)),
    )
}

type OptState<B> = <Optimizer as GradientTransformation>::State<B, f32>;
type EnvState<B> = <CartPole as Environment>::State<B>;

/// A minibatch: observations, actions, values, log-probabilities,
/// advantages, and targets.
type Batch<B> = (
    Array<B, f32>,
    Array<B, i32>,
    Array<B, f32>,
    Array<B, f32>,
    Array<B, f32>,
    Array<B, f32>,
);

/// The value loss, the actor loss, and the entropy.
type LossParts = (Array<Trace, f32>, Array<Trace, f32>, Array<Trace, f32>);

/// The carry of a rollout: the states of the environments, the
/// observations, the returns of the episodes so far, and the key.
type Rollout = (
    EnvState<Trace>,
    Array<Trace, f32>,
    Array<Trace, f32>,
    Key<Trace>,
);

/// PPO's loss and its parts (value loss, actor loss, entropy).
fn loss(
    config: &Config,
    params: &ActorCritic<Trace>,
    (obs, action, value_old, log_prob_old, gae, targets): &Batch<Trace>,
) -> (Array<Trace, f32>, LossParts) {
    let eps = config.clip_eps;
    let (logits, value) = params.apply(obs);
    let lp = log_prob(&logits, action);
    let clipped = value_old + jnp::clip(&value - value_old, -eps, eps);
    let losses = jnp::square(&value - targets);
    let losses_clipped = jnp::square(&clipped - targets);
    let value_loss = jnp::mean(jnp::maximum(losses, losses_clipped), jnp::ALL) * 0.5;
    let ratio = jnp::exp(lp - log_prob_old);
    let mean = jnp::mean(gae, jnp::ALL);
    let centered = gae - &mean;
    let std = jnp::sqrt(jnp::mean(jnp::square(&centered), jnp::ALL));
    let gae = centered / (std + 1e-8);
    let a1 = &ratio * &gae;
    let a2 = jnp::clip(&ratio, 1.0 - eps, 1.0 + eps) * &gae;
    let loss_actor = -jnp::mean(jnp::minimum(a1, a2), jnp::ALL);
    let ent = jnp::mean(entropy(&logits), jnp::ALL);
    let total = &loss_actor + &value_loss * config.vf_coef - &ent * config.ent_coef;
    (total, (value_loss, loss_actor, ent))
}

/// `jnp.take(x, indices, axis=0)` for indices in bounds.
fn take0<T: ruxla_core::Element>(
    x: &Array<Trace, T>,
    indices: &Array<Trace, i32>,
) -> Array<Trace, T> {
    let rank = x.ndim();
    let dims = ruxla_ir::GatherDims {
        offset_dims: (1..rank).collect(),
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        operand_batching_dims: Vec::new(),
        start_indices_batching_dims: Vec::new(),
    };
    let mut sizes = vec![1];
    sizes.extend_from_slice(&x.shape()[1..]);
    let idx = jnp::expand_dims(indices, -1);
    lax::gather(
        x,
        &idx,
        &dims,
        &sizes,
        ruxla_ir::GatherScatterMode::PromiseInBounds,
    )
}

/// Flattens the leading `[steps, envs]` dimensions, permutes, and splits
/// into minibatches: `[num_minibatches, minibatch_size, ...]`.
fn minibatches<T: ruxla_core::Element>(
    config: &Config,
    x: &Array<Trace, T>,
    perm: &Array<Trace, i32>,
) -> Array<Trace, T> {
    let shape = x.shape();
    let mut flat = vec![config.batch_size()];
    flat.extend_from_slice(&shape[2..]);
    let x = take0(&x.reshape(flat), perm);
    let mut split = vec![
        config.num_minibatches,
        config.batch_size() / config.num_minibatches,
    ];
    split.extend_from_slice(&shape[2..]);
    x.reshape(split)
}

/// Trains from `params` and returns the mean return of the episodes that
/// ended in each update, and the final parameters.
pub(crate) fn train(
    config: &Config,
    key: Key<Trace>,
    params: ActorCritic<Trace>,
) -> (Array<Trace, f32>, ActorCritic<Trace>) {
    let env = CartPole;
    let env_params = env.default_params::<Trace>();
    let tx = optimizer(config);
    let opt_state: OptState<Trace> = tx.init_tree::<Trace, f32, _>(&params);
    let n = config.num_envs;

    let (key, k) = random::split2(&key);
    let (obs, env_state) =
        vmap(|k: Key<Trace>| env.reset(k, &env_params)).call_traced(random::split(&k, n));
    let episode_return = jnp::zeros::<Trace, f32>([n]);
    let (_, key) = random::split2(&key);

    type Runner = (
        ActorCritic<Trace>,
        OptState<Trace>,
        EnvState<Trace>,
        Array<Trace, f32>,
        Array<Trace, f32>,
        Key<Trace>,
    );
    let update_step = |(params, opt_state, env_state, obs, episode_return, key): Runner, (): ()| {
        // Rollout.
        let env_step = |(env_state, obs, episode_return, key): Rollout, (): ()| {
            let (key, k) = random::split2(&key);
            let (logits, value) = params.apply(&obs);
            let action = random::categorical(&k, &logits, -1);
            let lp = log_prob(&logits, &action);
            let (key, k) = random::split2(&key);
            let (next_obs, env_state, reward, done) = vmap(
                |(k, s, a): (Key<Trace>, EnvState<Trace>, Array<Trace, i32>)| {
                    let t = env.step(k, &s, a.to_scalar(), &env_params);
                    let done = t.terminated | t.truncated;
                    (
                        t.obs,
                        t.state,
                        t.reward.to_array(),
                        done.cast::<f32>().to_array(),
                    )
                },
            )
            .call_traced((random::split(&k, n), env_state, action.clone()));
            let new_return = &episode_return + &reward;
            let episode_return = jnp::where_(done.cast::<bool>(), 0.0f32, &new_return);
            let transition = (done.clone(), action, value, reward, lp, obs, new_return);
            ((env_state, next_obs, episode_return, key), transition)
        };
        let ((env_state, last_obs, episode_return, key), traj) = lax::scan(
            env_step,
            (env_state, obs, episode_return, key),
            (),
            config.num_steps,
        );
        let (done, action, value, reward, lp, traj_obs, ep_returns) = traj;
        let (_, last_val) = params.apply(&last_obs);

        // Generalized advantage estimation, from the end.
        let (gamma, lambda) = (config.gamma, config.gae_lambda);
        let (_, advantages) = lax::scan_reverse(
            |(gae, next_value): (Array<Trace, f32>, Array<Trace, f32>),
             (d, v, r): (Array<Trace, f32>, Array<Trace, f32>, Array<Trace, f32>)| {
                let not_done = 1.0f32 - d;
                let delta = r + next_value * gamma * &not_done - &v;
                let gae = delta + not_done * (gamma * lambda) * gae;
                ((gae.clone(), v), gae)
            },
            (jnp::zeros::<Trace, f32>([n]), last_val),
            (done.clone(), value.clone(), reward),
            config.num_steps,
        );
        let targets = &advantages + &value;

        // Epochs of minibatch updates.
        let update_epoch =
            |(params, opt_state, key): (ActorCritic<Trace>, OptState<Trace>, Key<Trace>),
             (): ()| {
                let (key, k) = random::split2(&key);
                let perm = random::permutation(&k, config.batch_size());
                let batch: Batch<Trace> = (
                    minibatches(config, &traj_obs, &perm),
                    minibatches(config, &action, &perm),
                    minibatches(config, &value, &perm),
                    minibatches(config, &lp, &perm),
                    minibatches(config, &advantages, &perm),
                    minibatches(config, &targets, &perm),
                );
                let update_minibatch =
                    |(params, opt_state): (ActorCritic<Trace>, OptState<Trace>),
                     mb: Batch<Trace>| {
                        let ((total, _aux), grads) =
                            value_and_grad(|p: ActorCritic<Trace>, mb: Batch<Trace>| {
                                loss(config, &p, &mb)
                            })
                            .call_traced(params.clone(), mb);
                        let (updates, opt_state) =
                            tx.update_tree::<Trace, f32, _>(&grads, opt_state);
                        (
                            (apply_updates::<Trace, f32, _>(&params, &updates), opt_state),
                            total,
                        )
                    };
                let ((params, opt_state), _losses) = lax::scan(
                    update_minibatch,
                    (params, opt_state),
                    batch,
                    config.num_minibatches,
                );
                ((params, opt_state, key), ())
            };
        let ((params, opt_state, key), ()) = lax::scan(
            update_epoch,
            (params, opt_state, key),
            (),
            config.update_epochs,
        );

        // The mean return of the episodes that ended in this update.
        let finished = jnp::sum(&done, jnp::ALL);
        let mean_return = jnp::sum(ep_returns * done, jnp::ALL) / jnp::maximum(finished, 1.0f32);
        (
            (params, opt_state, env_state, last_obs, episode_return, key),
            mean_return,
        )
    };
    let ((params, ..), returns) = lax::scan(
        update_step,
        (params, opt_state, env_state, obs, episode_return, key),
        (),
        config.num_updates(),
    );
    (returns, params)
}

/// The observation size and the number of actions of CartPole.
pub(crate) fn sizes() -> (usize, usize) {
    (4, CartPole.num_actions())
}
