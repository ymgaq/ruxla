"""Export environments written in JAX for ruxla to compile ahead of time.

``python -m ruxla.export gymnax:CartPole-v1`` (or :func:`export_envs`) wraps
an environment of gymnax, Pgx, or Jumanji (and on request Craftax, Brax,
MuJoCo Playground, NAVIX, XLand-MiniGrid, JaxMARL, or Waymax, whose packages
are installed separately) in the shape of ruxla's ``Environment`` and writes
its ``reset`` and ``step`` (and a trajectory recorded with JAX) to
``.cache/jax-envs/<module>/``. ``ruxla.compile_env`` or a crate with
``ruxla-build`` then compiles it to native code.

Other libraries: write a :class:`Spec` (``reset(key) -> (obs, state)`` and
``step(key, state, action)`` with the automatic reset) and pass it to
:func:`export_one`.
"""

from ._core import (
    DEFAULT_OUT,
    LIBRARIES,
    Spec,
    export_envs,
    export_one,
    library,
    module_name,
    record,
    rollout,
    specs,
)

__all__ = [
    "DEFAULT_OUT",
    "LIBRARIES",
    "Spec",
    "export_envs",
    "export_one",
    "library",
    "module_name",
    "record",
    "rollout",
    "specs",
]
