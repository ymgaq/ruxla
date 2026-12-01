"""Waymax's closed-loop planning environment wrapped for ``ruxla.export``
(a minimal example: one scenario, the self-driving car as the agent).

Setup (Waymax is not on PyPI; its data loader uses TensorFlow):

    uv pip install tensorflow dm-tree immutabledict mediapy dm-env
    uv pip install --no-deps "git+https://github.com/waymo-research/waymax.git"

The scenarios come from the Waymo Open Motion Dataset, which cannot be
redistributed: accept its terms at https://waymo.com/open/ and either point
``RUXLA_WAYMAX_DATA`` at TFRecord files of the dataset with routes, or use
the 20 scenarios in Waymax's repository
(``waymax/dataloader/testdata/tfrecord_with_routes``), which the export reads
from ``.cache/waymax/tfrecord_with_routes`` by default:

    mkdir -p .cache/waymax
    curl -L -o .cache/waymax/tfrecord_with_routes \\
      https://github.com/waymo-research/waymax/raw/main/waymax/dataloader/testdata/tfrecord_with_routes
    JAX_PLATFORMS=cpu python -m ruxla.export waymax

The environment is ``PlanningAgentEnvironment``: the self-driving car moves by
the invertible bicycle model (normalized acceleration and steering), the other
objects follow their routes with IDM, and the observation is the car's
(``sdc_observation_from_state``). The reset is the first scenario of the data;
the automatic reset starts the scenario of the state again, and the end of the
log (91 steps) is a truncation. To train on many scenarios, put another
scenario into the state from the host between episodes.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from .extra import _spec

if TYPE_CHECKING:
    from ._core import Spec

# The scenarios: `RUXLA_WAYMAX_DATA`, or relative to the working directory.
DATA = Path(os.environ.get("RUXLA_WAYMAX_DATA", ".cache/waymax/tfrecord_with_routes"))


def _solver_before_tensorflow() -> None:
    """After TensorFlow is imported (Waymax's data loader), JAX can no longer
    create a cuSolver handle on the GPU (TensorFlow loads its own CUDA
    libraries). A handle created before the import keeps working: a small
    solve on the GPU first."""
    if "tensorflow" in sys.modules or jax.default_backend() != "gpu":
        return
    jax.block_until_ready(jax.jit(jnp.linalg.solve)(jnp.eye(3), jnp.ones(3)))


def _cross_2d_compatible() -> None:
    """Waymax takes ``jnp.cross`` of 2-D vectors, which JAX 0.12 no longer
    accepts: the old result (the z component) for 2-D vectors."""
    if getattr(jnp.cross, "_ruxla_2d", False):
        return
    cross = jnp.cross

    def cross_2d(a: Any, b: Any, *args: Any, **kwargs: Any) -> jax.Array:
        if not args and not kwargs and jnp.shape(a)[-1:] == (2,) and jnp.shape(b)[-1:] == (2,):
            return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        return cross(a, b, *args, **kwargs)

    cross_2d._ruxla_2d = True  # type: ignore[attr-defined]
    jnp.cross = cross_2d


def scenario() -> Any:
    """The first scenario of ``DATA`` (a Waymax ``SimulatorState``)."""
    if not DATA.exists():
        raise FileNotFoundError(f"no Waymax scenarios at {DATA} (see ruxla.export.waymax)")
    _solver_before_tensorflow()
    from waymax import config as wconfig
    from waymax import dataloader

    cfg = wconfig.DatasetConfig(
        path=str(DATA),
        data_format=wconfig.DataFormat.TFRECORD,
        max_num_objects=128,
        include_sdc_paths=True,
        num_paths=30,
        num_points_per_path=200,
        repeat=1,
    )
    return next(iter(dataloader.simulator_state_generator(cfg)))


def waymax_spec(name: str) -> Spec:
    if name != "PlanningAgent-IDM-v0":
        raise ValueError(f"unknown Waymax environment {name!r} (expected PlanningAgent-IDM-v0)")
    _solver_before_tensorflow()
    _cross_2d_compatible()
    from waymax import agents, datatypes, dynamics
    from waymax import config as wconfig
    from waymax import env as wenv

    env = wenv.PlanningAgentEnvironment(
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        config=wconfig.EnvironmentConfig(max_num_objects=128, controlled_object=wconfig.ObjectType.SDC),
        sim_agent_actors=[agents.IDMRoutePolicy(is_controlled_func=lambda state: ~state.object_metadata.is_sdc)],
        sim_agent_params=[{}],
    )
    first = scenario()

    def observe(state: Any) -> Any:
        return datatypes.sdc_observation_from_state(state, roadgraph_top_k=1000)

    def reset(key: jax.Array) -> tuple[Any, Any]:
        state = env.reset(first)
        return observe(state), state

    def step(key: jax.Array, state: Any, action: Any) -> tuple[Any, ...]:
        a = datatypes.Action(data=action, valid=jnp.ones((1,), bool))
        nxt = env.step(state, a)
        reward = env.reward(nxt, a)
        done = nxt.is_done
        r = env.reset(nxt)
        new = jax.tree.map(lambda x, y: jnp.where(done, x, y), r, nxt)
        obs = jax.tree.map(lambda x, y: jnp.where(done, x, y), observe(r), observe(nxt))
        terminated = jnp.zeros((), bool)
        return obs, new, reward, terminated, done, observe(nxt), jnp.float32(1)

    spec = env.action_spec().data
    action_space: dict[str, Any] = {
        "kind": "box",
        "low": np.broadcast_to(np.asarray(spec.minimum, np.float32), spec.shape).tolist(),
        "high": np.broadcast_to(np.asarray(spec.maximum, np.float32), spec.shape).tolist(),
        "shape": list(spec.shape),
    }
    # Positions are world coordinates of thousands of meters: the observation
    # subtracts the car's position, which keeps their rounding (about 1e-4),
    # and XLA fuses the operations in another order.
    return _spec("waymax", name, reset, step, action_space, tolerance=1e-3)


LIBRARIES: dict[str, tuple[Callable[[], list[str]], Callable[[str], Spec]]] = {
    "waymax": ((lambda: ["PlanningAgent-IDM-v0"]), waymax_spec)
}
