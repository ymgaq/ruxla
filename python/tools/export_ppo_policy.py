"""Trains a CartPole policy with PureJaxRL's PPO and writes the files that run
it in Rust to ``crates/ruxla-nn/tests/data/`` (small, committed as test data):

- ``ppo_cartpole.safetensors``: the weights, named by joining the paths of
  Flax's parameter tree with ``/`` (``params/Dense_0/kernel``).
- ``ppo_cartpole.msgpack``: the same weights in Flax's format
  (``flax.serialization.to_bytes``).
- ``ppo_cartpole_model/``: the policy ``apply(params, obs) -> (logits, value)``
  written by ``ruxla.export_model`` (for Rust's ``ExportedModel`` and the
  ``extern_call`` tests).
- ``ppo_cartpole.json``: the outputs of the policy for some observations
  (logits and value, as bits), and the returns of episodes of CartPole with
  the greedy policy (the action of the largest logit).

Needs the Python package ``ruxla`` built with maturin.

Usage::

    JAX_PLATFORMS=cpu python python/tools/export_ppo_policy.py
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import flax.linen as nn
import flax.serialization
import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import ruxla
from flax.linen.initializers import constant, orthogonal
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/examples"))
from ppo_cartpole import CONFIG, make_train  # noqa: E402

OUT = ROOT / "crates/ruxla-nn/tests/data"


class RawActorCritic(nn.Module):
    """The layers of ``ppo_cartpole.ActorCritic`` (the same parameter names),
    returning the raw logits instead of a distribution."""

    action_dim: int

    @nn.compact
    def __call__(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        actor = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        actor = nn.tanh(actor)
        actor = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(actor)
        actor = nn.tanh(actor)
        actor = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(actor)
        critic = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        critic = nn.tanh(critic)
        critic = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(critic)
        critic = nn.tanh(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)
        return actor, jnp.squeeze(critic, axis=-1)


def bits(x: Any) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float32)
    return {"shape": list(x.shape), "bits": [int(b) for b in x.view(np.uint32).ravel()]}


def flatten(tree: dict[str, Any], prefix: str = "") -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k, v in tree.items():
        name = f"{prefix}/{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten(v, name))
        else:
            out[name] = np.asarray(v)
    return out


def greedy_returns(network: nn.Module, params: Any, env: Any, env_params: Any, seeds: Sequence[int]) -> list[float]:
    """The return of one episode with the greedy policy for each seed."""

    def episode(key: jax.Array) -> Any:
        key, reset_key = jax.random.split(key)
        obs, state = env.reset(reset_key, env_params)

        def body(carry: tuple[Any, ...], _: None) -> tuple[tuple[Any, ...], None]:
            obs, state, key, total, done = carry
            logits, _ = network.apply(params, obs)
            action = jnp.argmax(logits)
            key, step_key = jax.random.split(key)
            obs, state, reward, terminated, truncated, _ = env.step(step_key, state, action, env_params)
            total = total + jnp.where(done, 0.0, reward)
            done = done | terminated | truncated
            return (obs, state, key, total, done), None

        (_, _, _, total, _), _ = jax.lax.scan(body, (obs, state, key, 0.0, False), None, 500)
        return total

    return [float(r) for r in jax.jit(jax.vmap(episode))(jnp.array([jax.random.PRNGKey(s) for s in seeds]))]


def main() -> None:
    env, env_params = gymnax.make("CartPole-v1")
    train = jax.jit(make_train(CONFIG, env, env_params))
    out = train(jax.random.key(30))
    params = out["runner_state"][0].params
    print("final mean return during training:", float(np.asarray(out["returns"])[-10:].mean()))

    OUT.mkdir(parents=True, exist_ok=True)
    save_file(flatten(params), str(OUT / "ppo_cartpole.safetensors"))
    (OUT / "ppo_cartpole.msgpack").write_bytes(flax.serialization.to_bytes(params))

    network = RawActorCritic(env.num_actions)
    ruxla.export_model(
        network.apply, params, jax.ShapeDtypeStruct((4,), jnp.float32), path=OUT / "ppo_cartpole_model"
    )

    # Observations from random rollouts.
    rng = np.random.default_rng(0)
    keys = jax.random.split(jax.random.key(1), 64)
    obs, state = jax.vmap(env.reset, in_axes=(0, None))(keys, env_params)
    samples = []
    for t in range(8):
        actions = jnp.asarray(rng.integers(0, 2, size=64), jnp.int32)
        keys = jax.vmap(lambda k: jax.random.split(k)[0])(keys)
        obs, state, *_ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(keys, state, actions, env_params)
        samples.append(np.asarray(obs))
    obs = np.concatenate(samples)[:256]
    logits, values = jax.jit(jax.vmap(network.apply, in_axes=(None, 0)))(params, obs)

    seeds = list(range(16))
    returns = greedy_returns(network, params, env, env_params, seeds)
    print("greedy returns:", returns)
    data = {
        "jax_version": jax.__version__,
        "obs": bits(obs),
        "logits": bits(logits),
        "values": bits(values),
        "greedy_seeds": seeds,
        "greedy_returns": returns,
    }
    (OUT / "ppo_cartpole.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print(f"wrote {f} ({f.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
