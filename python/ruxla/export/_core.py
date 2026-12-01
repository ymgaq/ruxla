"""Exports environments written in JAX (gymnax, Pgx, Jumanji, and on request
Craftax, Brax, MuJoCo Playground, NAVIX, XLand-MiniGrid, JaxMARL, and Waymax)
for ruxla to import and compile ahead of time to Rust.

For each environment, the script writes a directory ``<out>/<module>/``
(``.cache/jax-envs`` in the working directory by default; large):

- ``manifest.json``, ``reset.json``, ``step.json``, and
  ``legal_action_mask.json`` (for environments with legal actions): the output
  of ``ruxla.export_env``. ``ruxla_env::jax_env::load_functions`` reads them,
  and the build script of ``ruxla-env-jax`` compiles them ahead of time.
- ``trajectory.json``: a trajectory of the original environment under
  ``jax.jit``: the key, the action, the leaves of the state, and the outputs of
  ``step`` at every step. ``ruxla-env-jax``'s ``tests/agree.rs`` replays it
  step by step with the imported functions (interpreted and compiled).
- ``rollout.json`` (``--rollout N``, 1000 steps by default): summaries of a
  long trajectory with the same keys and actions (the action, the reward, the
  end flags, the sum of the integer leaves of the state, and the sum of the
  observation), which the compiled environment must follow across resets.

Every environment is wrapped into the shape of ruxla's ``Environment::step``
(automatic reset, ``f32`` rewards):

- gymnax: ``env.step(key, state, action, params)`` (gymnax's step with the
  automatic reset); the discount is ``info["discount"]``.
- Pgx: as ``pgx.experimental.auto_reset``: the state is Pgx's whole state, the
  observation ``observation``, the reward the reward of the player who acted,
  and the legal actions ``legal_action_mask``.
- Jumanji: the timestep's observation, with the rewards and discounts of
  several agents summed and maxed (as Jumanji's ``MultiToSingleWrapper``).

The other libraries are wrapped the same way in ``ruxla.export.extra``
(Craftax, Brax, MuJoCo Playground), ``ruxla.export.suites`` (NAVIX,
XLand-MiniGrid, JaxMARL), and ``ruxla.export.waymax`` (Waymax). They are exported only when named, and need
their own packages (see those modules and the documentation's "Importing JAX
environments").

Other libraries follow the same pattern: write ``reset(key) -> (obs, state)``
and ``step(key, state, action) -> (obs, state, reward, terminated, truncated,
final_obs, discount)`` and pass them to ``ruxla.export_env`` (see ``Spec``).

The actions of the recorded trajectories are ``choose_legal`` (the legal action
``(i * 2654435761) % count`` at step ``i``) for environments with a legal
action mask, otherwise the same formula as ruxla's ``ActionValue::pattern``;
continuous actions are drawn uniformly in their box with NumPy (seed 0).

Usage::

    JAX_PLATFORMS=cpu python -m ruxla.export [--steps N] [--rollout N] [--out DIR] [ENV ...]

or, from Python, ``ruxla.export.export_envs(["gymnax:CartPole-v1"])``.

An environment is ``gymnax:CartPole-v1``, ``pgx:tic_tac_toe``,
``jumanji:Snake-v1``, ``craftax:Craftax-Symbolic-v1``, ``brax:ant``, and so
on; a library name alone selects all of its environments. Without arguments,
``gymnax:CartPole-v1`` is exported.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .. import _jaxpr

# The default output directory, relative to the working directory.
DEFAULT_OUT = Path(".cache/jax-envs")

# `reset(key) -> (obs, state)`.
Reset = Callable[[jax.Array], tuple[Any, Any]]
# `step(key, state, action) -> (obs, state, reward, terminated, truncated,
# final_obs, discount)`.
Step = Callable[[jax.Array, Any, Any], tuple[Any, Any, Any, Any, Any, Any, Any]]

GYMNAX = [
    "CartPole-v1",
    "Acrobot-v1",
    "MountainCar-v0",
    "Pendulum-v1",
    "MountainCarContinuous-v0",
    "Catch-bsuite",
    "DeepSea-bsuite",
    "UmbrellaChain-bsuite",
    "DiscountingChain-bsuite",
    "MemoryChain-bsuite",
    "SimpleBandit-bsuite",
    "FourRooms-misc",
    "MetaMaze-misc",
    "BernoulliBandit-misc",
    "GaussianBandit-misc",
    "FrozenLake-misc",
    "PointRobot-misc",
    "Reacher-misc",
    "Swimmer-misc",
    "Pong-misc",
    "Asterix-MinAtar",
    "Breakout-MinAtar",
    "Freeway-MinAtar",
    "Seaquest-MinAtar",
    "SpaceInvaders-MinAtar",
]

JUMANJI = [
    "Snake-v1",
    "Game2048-v1",
    "GraphColoring-v1",
    "Minesweeper-v0",
    "RubiksCube-v0",
    "RubiksCube-partly-scrambled-v0",
    "SlidingTilePuzzle-v0",
    "Sudoku-v0",
    "Sudoku-very-easy-v0",
    "Knapsack-v1",
    "TSP-v1",
    "CVRP-v1",
    "MultiCVRP-v0",
    "BinPack-v2",
    "Tetris-v0",
    "JobShop-v0",
    "FlatPack-v0",
    "Maze-v0",
    "Cleaner-v0",
    "LevelBasedForaging-v0",
    "RobotWarehouse-v0",
    "Connector-v3",
    "MMST-v0",
    "PacMan-v1",
    "Sokoban-v0",
    "SearchAndRescue-v0",
]


def module_name(lib: str, name: str) -> str:
    """The Rust module of an environment, such as ``gymnax_cartpole_v1``."""
    return f"{lib}_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def pattern_discrete(i: int, n: Any) -> int:
    return (i * 2654435761) % max(int(n), 1)


def choose_legal(mask: Any, i: int) -> int:
    legal = np.flatnonzero(np.asarray(mask))
    if len(legal) == 0:
        return 0
    return int(legal[(i * 2654435761) % len(legal)])


def box(low: Any, high: Any, shape: Sequence[int]) -> dict[str, Any]:
    """The action space of a box of floats."""
    shape = list(shape)
    n = int(np.prod(shape))
    return {
        "kind": "box",
        "low": np.broadcast_to(np.asarray(low, np.float32), shape).reshape(n).tolist(),
        "high": np.broadcast_to(np.asarray(high, np.float32), shape).reshape(n).tolist(),
        "shape": shape,
    }


class Spec:
    """An environment wrapped as ruxla's ``Environment``: ``reset(key) -> (obs,
    state)``, ``step(key, state, action)`` with the automatic reset, the action
    space, and ``legal(state)``, the legal action mask, if any."""

    def __init__(
        self,
        lib: str,
        name: str,
        reset: Reset,
        step: Step,
        action_space: dict[str, Any],
        legal: Callable[[Any], Any] | None = None,
        tolerance: float | None = None,
        steps: int | None = None,
        rollout: bool = True,
        ignore: Sequence[str] = (),
        unverifiable: str | None = None,
    ) -> None:
        self.lib, self.name = lib, name
        self.reset, self.step = reset, step
        self.action_space = action_space
        self.legal = legal
        # The relative tolerance of floats in `tests/agree.rs` (1e-5 if None).
        self.tolerance = tolerance
        # The steps of the trajectory (`--steps` if None).
        self.steps = steps
        # Whether a long trajectory (`rollout.json`) can be followed: not for
        # physics, whose differences of rounding grow along the trajectory.
        self.rollout = rollout
        # The leaves of the observation and the state (by a part of their
        # path) that `tests/agree.rs` does not compare.
        self.ignore = ignore
        # Why the trajectory cannot be compared step by step (`tests/agree.rs`
        # skips it), if so.
        self.unverifiable = unverifiable

    def action(self, state: Any, i: int, rng: np.random.Generator) -> np.ndarray | np.int32:
        space = self.action_space
        if space["kind"] == "discrete":
            if self.legal is not None:
                return np.int32(choose_legal(jax.jit(self.legal)(state), i))
            return np.int32(pattern_discrete(i, space["n"]))
        if space["kind"] == "multi_discrete":
            return np.array([pattern_discrete(i + 40503 * k, n) for k, n in enumerate(space["nvec"])], np.int32)
        low = np.asarray(space["low"], np.float32).reshape(space["shape"])
        high = np.asarray(space["high"], np.float32).reshape(space["shape"])
        return rng.uniform(low, high).astype(np.float32)


def gymnax_spec(name: str) -> Spec:
    import gymnax
    from gymnax.environments import spaces

    env, params = gymnax.make(name)

    def reset(key: jax.Array) -> tuple[Any, Any]:
        return env.reset(key, params)

    def step(key: jax.Array, state: Any, action: Any) -> tuple[Any, ...]:
        obs, s, reward, terminated, truncated, info = env.step(key, state, action, params)
        discount = info.get("discount", 1 - jnp.asarray(terminated, jnp.int32))
        return obs, s, reward, terminated, truncated, info["final_observation"], discount

    space = env.action_space(params)
    if isinstance(space, spaces.Discrete):
        action_space = {"kind": "discrete", "n": int(space.n)}
    else:
        action_space = box(space.low, space.high, space.shape)
    return Spec("gymnax", name, reset, step, action_space)


def pgx_spec(name: str) -> Spec:
    import pgx

    env = pgx.make(name)

    def reset(key: jax.Array) -> tuple[Any, Any]:
        s = env.init(key)
        return s.observation, s

    def step(key: jax.Array, state: Any, action: Any) -> tuple[Any, ...]:
        key_step, key_reset = jax.random.split(key)
        s = env.step(state, action, key_step)
        done = s.terminated | s.truncated
        reward = s.rewards[state.current_player]
        r = env.init(key_reset)
        new = jax.tree.map(lambda a, b: jnp.where(done, a, b), r, s)
        discount = jnp.where(s.terminated, jnp.float32(0), jnp.float32(1))
        return new.observation, new, reward, s.terminated, s.truncated, s.observation, discount

    return Spec(
        "pgx",
        name,
        reset,
        step,
        {"kind": "discrete", "n": int(env.num_actions)},
        legal=lambda s: s.legal_action_mask,
    )


def jumanji_spec(name: str) -> Spec:
    import jumanji

    if name == "Sokoban-v0":
        # The two levels of Jumanji's `ToyGenerator`: the default draws from
        # 900,000 Boxoban levels, a constant too large to compile.
        from jumanji.environments import Sokoban
        from jumanji.environments.routing.sokoban.generator import ToyGenerator

        env = Sokoban(generator=ToyGenerator())
    else:
        env = jumanji.make(name)

    def aggregate(t: Any) -> tuple[jax.Array, jax.Array]:
        # Several agents' rewards and discounts, summed and maxed as Jumanji's
        # `MultiToSingleWrapper` does by default.
        reward = t.reward.astype(jnp.float32)
        discount = t.discount
        if reward.ndim > 0:
            reward = jnp.sum(reward)
        if discount.ndim > 0:
            discount = jnp.max(discount)
        return reward, discount

    def reset(key: jax.Array) -> tuple[Any, Any]:
        s, t = env.reset(key)
        return t.observation, s

    def step(key: jax.Array, state: Any, action: Any) -> tuple[Any, ...]:
        _, key_reset = jax.random.split(key)
        s, t = env.step(state, action)
        last = t.last()
        reward, discount = aggregate(t)
        terminated = last & (discount == 0)
        truncated = last & (discount != 0)
        r, rt = env.reset(key_reset)
        new = jax.tree.map(lambda a, b: jnp.where(last, a, b), r, s)
        obs = jax.tree.map(lambda a, b: jnp.where(last, a, b), rt.observation, t.observation)
        discount = jnp.where(terminated, jnp.float32(0), jnp.float32(1))
        return obs, new, reward, terminated, truncated, t.observation, discount

    spec = env.action_spec
    if jnp.issubdtype(spec.dtype, jnp.floating):
        action_space = box(spec.minimum, spec.maximum, spec.shape)
    else:
        if hasattr(spec, "num_values"):
            nvec = np.asarray(spec.num_values)
        else:
            # MultiCVRP's `BoundedArray`: the nodes of each row of the action mask.
            nvec = np.full(spec.shape, env.observation_spec.action_mask.shape[-1])
        if np.ndim(nvec) == 0:
            action_space = {"kind": "discrete", "n": int(nvec)}
        else:
            action_space = {"kind": "multi_discrete", "nvec": [int(n) for n in nvec.reshape(-1)]}
    return Spec("jumanji", name, reset, step, action_space)


def raw(x: Any) -> dict[str, Any]:
    a = np.asarray(x)
    return {"dtype": _jaxpr._dtype_name(a.dtype), "shape": list(a.shape), "data": _jaxpr._b64(a)}


def record(spec: Spec, steps: int, seed: int = 0) -> dict[str, Any]:
    """The trajectory of ``steps`` steps with the jitted JAX functions."""
    reset = jax.jit(spec.reset)
    step = jax.jit(spec.step)
    key = jax.random.PRNGKey(seed)
    key, reset_key = jax.random.split(key)
    _, state = reset(reset_key)
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for i in range(steps):
        key, step_key = jax.random.split(key)
        action = spec.action(state, i, rng)
        obs, nxt, reward, term, trunc, final, disc = step(step_key, state, action)
        out.append(
            {
                "key": raw(step_key),
                "action": raw(action),
                "state": [raw(x) for x in jax.tree.leaves(state)],
                "outputs": [
                    raw(x)
                    for x in [
                        *jax.tree.leaves(obs),
                        *jax.tree.leaves(nxt),
                        jnp.asarray(reward, jnp.float32),
                        jnp.asarray(term, jnp.bool_),
                        jnp.asarray(trunc, jnp.bool_),
                        *jax.tree.leaves(final),
                        jnp.asarray(disc, jnp.float32),
                    ]
                ],
            }
        )
        state = nxt
    reset_out = reset(reset_key)
    traj: dict[str, Any] = {
        "reset": {"key": raw(reset_key), "outputs": [raw(x) for x in jax.tree.leaves(reset_out)]},
        "steps": out,
    }
    if spec.tolerance is not None:
        traj["tolerance"] = spec.tolerance
    if spec.unverifiable:
        traj["unverifiable"] = spec.unverifiable
    if spec.ignore:
        paths = [jax.tree_util.keystr(p) for p, _ in jax.tree_util.tree_flatten_with_path(reset_out)[0]]
        traj["ignore"] = [k for k, p in enumerate(paths) if any(part in p for part in spec.ignore)]
    return traj


def rollout(spec: Spec, steps: int, seed: int = 0) -> dict[str, list[Any]]:
    """Summaries of ``steps`` steps from the reset with the jitted JAX
    functions (the keys and actions of ``record``): the action, the reward, the
    end flags, the wrapping ``int64`` sum of the integer and boolean leaves of
    the next state, and the sum of the observation."""
    reset = jax.jit(spec.reset)
    step = jax.jit(spec.step)
    key = jax.random.PRNGKey(seed)
    key, reset_key = jax.random.split(key)
    _, state = reset(reset_key)
    rng = np.random.default_rng(seed)
    out: dict[str, list[Any]] = {
        "actions": [],
        "reward": [],
        "terminated": [],
        "truncated": [],
        "int_sum": [],
        "obs_sum": [],
    }
    for i in range(steps):
        key, step_key = jax.random.split(key)
        action = spec.action(state, i, rng)
        obs, nxt, reward, term, trunc, _, _ = step(step_key, state, action)
        ints = np.int64(0)
        for x in jax.tree.leaves(nxt):
            a = np.asarray(x)
            if a.dtype.kind in "biu":
                with np.errstate(over="ignore"):
                    ints = ints + a.astype(np.int64).sum(dtype=np.int64)
        out["actions"].append(raw(action))
        out["reward"].append(float(np.float32(reward)))
        out["terminated"].append(bool(term))
        out["truncated"].append(bool(trunc))
        out["int_sum"].append(int(ints))
        out["obs_sum"].append(float(sum(np.asarray(x, np.float64).sum() for x in jax.tree.leaves(obs))))
        state = nxt
    return out


# The libraries exported only on request, by the module that wraps them.
OPTIONAL = {
    "craftax": "ruxla.export.extra",
    "brax": "ruxla.export.extra",
    "playground": "ruxla.export.extra",
    "navix": "ruxla.export.suites",
    "xminigrid": "ruxla.export.suites",
    "jaxmarl": "ruxla.export.suites",
    "waymax": "ruxla.export.waymax",
}

LIBRARIES = ["gymnax", "pgx", "jumanji", *OPTIONAL]


def library(lib: str) -> tuple[Callable[[], list[str]], Callable[[str], Spec]]:
    """``(names, spec)`` of a library: a function listing its environments and
    one making the spec of an environment."""
    if lib == "gymnax":
        return (lambda: GYMNAX), gymnax_spec
    if lib == "pgx":
        import pgx

        return (lambda: list(pgx.available_envs())), pgx_spec
    if lib == "jumanji":
        return (lambda: JUMANJI), jumanji_spec
    import importlib

    return importlib.import_module(OPTIONAL[lib]).LIBRARIES[lib]


def specs(selection: list[str] | None) -> Iterator[tuple[str, str, Callable[[str], Spec]]]:
    for item in selection or ["gymnax:CartPole-v1"]:
        lib, _, name = item.partition(":")
        if lib not in LIBRARIES:
            raise ValueError(f"unknown library {lib!r} (expected one of {', '.join(LIBRARIES)})")
        names, make = library(lib)
        for n in [name] if name else names():
            yield lib, n, make


def export_one(spec: Spec, out: Path | str, steps: int = 40, rollout_steps: int = 1000) -> Path:
    """Exports one environment to ``out/<module>/`` (see the module
    documentation) and returns that directory."""
    module_dir = Path(out) / module_name(spec.lib, spec.name)
    key = jax.random.PRNGKey(0)
    _, state = jax.jit(spec.reset)(key)
    action = spec.action(state, 0, np.random.default_rng(0))
    _jaxpr.export_env(
        module_dir,
        name=spec.name,
        reset=spec.reset,
        step=spec.step,
        key=key,
        action=action,
        action_space=spec.action_space,
        legal_action_mask=spec.legal,
    )
    traj = record(spec, spec.steps or steps)
    (module_dir / "trajectory.json").write_text(json.dumps(traj, separators=(",", ":")))
    (module_dir / "rollout.json").unlink(missing_ok=True)
    if rollout_steps > 0 and spec.rollout:
        roll = rollout(spec, rollout_steps)
        (module_dir / "rollout.json").write_text(json.dumps(roll, separators=(",", ":")))
    return module_dir


def export_envs(
    envs: Sequence[str] | None = None,
    out: Path | str = DEFAULT_OUT,
    steps: int = 40,
    rollout_steps: int = 1000,
    verbose: bool = True,
) -> list[Path]:
    """Exports environments named ``library:name`` (or a library for all of
    its environments; ``gymnax:CartPole-v1`` if none) to ``out`` and returns
    their directories, ready for ``ruxla.compile_env`` or ``ruxla-build``.

    Raises:
        RuntimeError: if an environment fails to export (after trying the
            others).
    """
    done: list[Path] = []
    failed: list[str] = []
    for lib, name, make in specs(list(envs) if envs else None):
        module = module_name(lib, name)
        t0 = time.time()
        try:
            module_dir = export_one(make(name), out, steps, rollout_steps)
            done.append(module_dir)
            if verbose:
                size = sum(f.stat().st_size for f in module_dir.iterdir())
                print(f"{module}: {size / 1e6:.1f} MB, {time.time() - t0:.1f} s", flush=True)
        except Exception as e:  # noqa: BLE001
            failed.append(module)
            print(f"{module}: FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
            traceback.print_exc(limit=-4)
    if failed:
        raise RuntimeError(f"failed to export: {' '.join(failed)}")
    return done


def main(argv: Sequence[str] | None = None) -> None:
    """The command line of ``python -m ruxla.export``."""
    parser = argparse.ArgumentParser(prog="python -m ruxla.export", description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=40, help="steps of trajectory.json")
    parser.add_argument("--rollout", type=int, default=1000, help="steps of rollout.json (0: none)")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="output directory (default: .cache/jax-envs)")
    parser.add_argument("envs", nargs="*", help="library:name, or a library for all of its environments")
    args = parser.parse_args(argv)
    try:
        export_envs(args.envs, Path(args.out), args.steps, args.rollout)
    except (RuntimeError, ValueError) as e:
        print(e, file=sys.stderr)
        sys.exit(1)
