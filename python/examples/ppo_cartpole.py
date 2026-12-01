"""PureJaxRL's PPO on CartPole, with gymnax's environment or the ruxla one.

A port of PureJaxRL's ppo.py (https://github.com/luchris429/purejaxrl) to
gymnax 1.0's API (``step`` returns ``obs, state, reward, terminated,
truncated, info``). The whole training, from the rollouts to the updates, is
one ``jax.jit``; the environments are batched with ``jax.vmap``. The ruxla
CartPole, written in Rust and exported into JAX as the primitive
``ruxla_call``, gives the same learning curve as gymnax's, bit for bit.

Usage::

    cargo run --release -p ruxla-env --example export_env -- cartpole cartpole.ruxlapkg
    python python/examples/ppo_cartpole.py --env gymnax
    python python/examples/ppo_cartpole.py --env ruxla --package cartpole.ruxlapkg

Needs ``flax``, ``optax``, ``distrax``, and (for ``--env gymnax``) ``gymnax``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from typing import Any, NamedTuple

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState


class ActorCritic(nn.Module):
    action_dim: int

    @nn.compact
    def __call__(self, x: jax.Array) -> tuple[distrax.Categorical, jax.Array]:
        actor = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        actor = nn.tanh(actor)
        actor = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(actor)
        actor = nn.tanh(actor)
        actor = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(actor)
        pi = distrax.Categorical(logits=actor)

        critic = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        critic = nn.tanh(critic)
        critic = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(critic)
        critic = nn.tanh(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)
        return pi, jnp.squeeze(critic, axis=-1)


class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    episode_return: jnp.ndarray
    episode_done: jnp.ndarray


CONFIG: dict[str, Any] = {
    "LR": 2.5e-4,
    "NUM_ENVS": 4,
    "NUM_STEPS": 128,
    "TOTAL_TIMESTEPS": 5e5,
    "UPDATE_EPOCHS": 4,
    "NUM_MINIBATCHES": 4,
    "GAMMA": 0.99,
    "GAE_LAMBDA": 0.95,
    "CLIP_EPS": 0.2,
    "ENT_COEF": 0.01,
    "VF_COEF": 0.5,
    "MAX_GRAD_NORM": 0.5,
    "ANNEAL_LR": True,
}


def make_train(config: dict[str, Any], env: Any, env_params: Any) -> Callable[[jax.Array], dict[str, Any]]:
    config = dict(config)
    config["NUM_UPDATES"] = int(config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"])
    config["MINIBATCH_SIZE"] = config["NUM_ENVS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]

    def linear_schedule(count: jax.Array) -> jax.Array:
        frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / config["NUM_UPDATES"]
        return config["LR"] * frac

    def train(rng: jax.Array) -> dict[str, Any]:
        network = ActorCritic(env.num_actions)
        rng, _rng = jax.random.split(rng)
        init_x = jnp.zeros(env.obs_shape)
        network_params = network.init(_rng, init_x)
        tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate=linear_schedule, eps=1e-5),
        )
        train_state = TrainState.create(apply_fn=network.apply, params=network_params, tx=tx)

        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])
        obsv, env_state = jax.vmap(env.reset, in_axes=(0, None))(reset_rng, env_params)
        episode_return = jnp.zeros(config["NUM_ENVS"])

        def _update_step(runner_state: tuple[Any, ...], unused: None) -> tuple[tuple[Any, ...], jax.Array]:
            def _env_step(runner_state: tuple[Any, ...], unused: None) -> tuple[tuple[Any, ...], Transition]:
                train_state, env_state, last_obs, episode_return, rng = runner_state
                rng, _rng = jax.random.split(rng)
                pi, value = network.apply(train_state.params, last_obs)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)

                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config["NUM_ENVS"])
                obsv, env_state, reward, terminated, truncated, info = jax.vmap(
                    env.step, in_axes=(0, 0, 0, None)
                )(rng_step, env_state, action, env_params)
                done = jnp.logical_or(terminated, truncated)
                new_return = episode_return + reward
                transition = Transition(
                    done, action, value, reward, log_prob, last_obs, new_return, done
                )
                episode_return = jnp.where(done, 0.0, new_return)
                runner_state = (train_state, env_state, obsv, episode_return, rng)
                return runner_state, transition

            runner_state, traj_batch = jax.lax.scan(_env_step, runner_state, None, config["NUM_STEPS"])

            train_state, env_state, last_obs, episode_return, rng = runner_state
            _, last_val = network.apply(train_state.params, last_obs)

            def _calculate_gae(traj_batch: Transition, last_val: jax.Array) -> tuple[jax.Array, jax.Array]:
                def _get_advantages(
                    gae_and_next_value: tuple[jax.Array, jax.Array], transition: Transition
                ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
                    gae, next_value = gae_and_next_value
                    done, value, reward = transition.done, transition.value, transition.reward
                    delta = reward + config["GAMMA"] * next_value * (1 - done) - value
                    gae = delta + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
                    return (gae, value), gae

                _, advantages = jax.lax.scan(
                    _get_advantages, (jnp.zeros_like(last_val), last_val), traj_batch,
                    reverse=True, unroll=16,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _calculate_gae(traj_batch, last_val)

            def _update_epoch(update_state: tuple[Any, ...], unused: None) -> tuple[tuple[Any, ...], Any]:
                def _update_minbatch(train_state: TrainState, batch_info: tuple[Any, ...]) -> tuple[TrainState, Any]:
                    traj_batch, advantages, targets = batch_info

                    def _loss_fn(
                        params: Any, traj_batch: Transition, gae: jax.Array, targets: jax.Array
                    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
                        pi, value = network.apply(params, traj_batch.obs)
                        log_prob = pi.log_prob(traj_batch.action)
                        value_pred_clipped = traj_batch.value + (value - traj_batch.value).clip(
                            -config["CLIP_EPS"], config["CLIP_EPS"]
                        )
                        value_losses = jnp.square(value - targets)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets)
                        value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
                        ratio = jnp.exp(log_prob - traj_batch.log_prob)
                        gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                        loss_actor1 = ratio * gae
                        loss_actor2 = jnp.clip(ratio, 1.0 - config["CLIP_EPS"], 1.0 + config["CLIP_EPS"]) * gae
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2).mean()
                        entropy = pi.entropy().mean()
                        total_loss = loss_actor + config["VF_COEF"] * value_loss - config["ENT_COEF"] * entropy
                        return total_loss, (value_loss, loss_actor, entropy)

                    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                    total_loss, grads = grad_fn(train_state.params, traj_batch, advantages, targets)
                    train_state = train_state.apply_gradients(grads=grads)
                    return train_state, total_loss

                train_state, traj_batch, advantages, targets, rng = update_state
                rng, _rng = jax.random.split(rng)
                batch_size = config["MINIBATCH_SIZE"] * config["NUM_MINIBATCHES"]
                permutation = jax.random.permutation(_rng, batch_size)
                batch = (traj_batch, advantages, targets)
                batch = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]), batch)
                shuffled = jax.tree.map(lambda x: jnp.take(x, permutation, axis=0), batch)
                minibatches = jax.tree.map(
                    lambda x: jnp.reshape(x, [config["NUM_MINIBATCHES"], -1] + list(x.shape[1:])), shuffled
                )
                train_state, total_loss = jax.lax.scan(_update_minbatch, train_state, minibatches)
                update_state = (train_state, traj_batch, advantages, targets, rng)
                return update_state, total_loss

            update_state = (train_state, traj_batch, advantages, targets, rng)
            update_state, loss_info = jax.lax.scan(_update_epoch, update_state, None, config["UPDATE_EPOCHS"])
            train_state = update_state[0]
            rng = update_state[-1]
            # The mean return of the episodes that ended in this update.
            finished = traj_batch.episode_done
            mean_return = jnp.sum(traj_batch.episode_return * finished) / jnp.maximum(jnp.sum(finished), 1)
            runner_state = (train_state, env_state, last_obs, episode_return, rng)
            return runner_state, mean_return

        rng, _rng = jax.random.split(rng)
        runner_state = (train_state, env_state, obsv, episode_return, _rng)
        runner_state, returns = jax.lax.scan(_update_step, runner_state, None, config["NUM_UPDATES"])
        return {"runner_state": runner_state, "returns": returns}

    return train


def load_env(kind: str, package: str | None) -> tuple[Any, Any]:
    if kind == "gymnax":
        import gymnax

        env, params = gymnax.make("CartPole-v1")
        return env, params
    import ruxla

    env = ruxla.load_env(package)  # type: ignore[arg-type]  # given with `--env ruxla`
    return env, env.default_params


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", choices=["gymnax", "ruxla"], default="gymnax")
    parser.add_argument("--package", default="cartpole.ruxlapkg")
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument("--num-envs", type=int, default=CONFIG["NUM_ENVS"])
    parser.add_argument("--timesteps", type=float, default=CONFIG["TOTAL_TIMESTEPS"])
    args = parser.parse_args()

    config = dict(CONFIG, NUM_ENVS=args.num_envs, TOTAL_TIMESTEPS=args.timesteps)
    env, env_params = load_env(args.env, args.package)
    train = jax.jit(make_train(config, env, env_params))
    rng = jax.random.key(args.seed)

    start = time.perf_counter()
    compiled = train.lower(rng).compile()
    compile_time = time.perf_counter() - start

    start = time.perf_counter()
    out = jax.block_until_ready(compiled(rng))
    run_time = time.perf_counter() - start

    returns = np.asarray(out["returns"])
    steps = int(config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]) * config["NUM_STEPS"] * config["NUM_ENVS"]
    result = {
        "env": args.env,
        "backend": jax.default_backend(),
        "num_envs": config["NUM_ENVS"],
        "steps": steps,
        "compile_seconds": compile_time,
        "run_seconds": run_time,
        "steps_per_second": steps / run_time,
        "final_return": float(returns[-10:].mean()),
        "returns": returns.tolist(),
    }
    print(json.dumps({k: v for k, v in result.items() if k != "returns"}, indent=2))


if __name__ == "__main__":
    main()
