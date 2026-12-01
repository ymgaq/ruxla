"""Use functions and environments written in Rust with ruxla inside JAX, or
run the native environments in parallel on the CPU with NumPy.

Functions written with ruxla are registered with JAX as the primitive
``ruxla_call``, so they work inside ``jax.jit``, ``jax.vmap``, ``jax.pmap``,
``jax.shard_map``, and ``jax.lax.scan``, and XLA compiles them together with
the rest of the JAX program.

Example::

    import jax, ruxla

    env = ruxla.load_env("cartpole.ruxlapkg")
    obs, state = env.reset(jax.random.key(0))
    obs, state, reward, terminated, truncated, info = env.step(
        jax.random.key(1), state, 1
    )

``ruxla.export_jaxpr`` and ``ruxla.export_env`` go the other way: they write
functions and environments written in JAX for ruxla to import into its IR
and compile ahead of time to Rust (``ruxla-import``).

``ruxla.VecEnv`` runs the built-in environments as native code on CPU
threads, with NumPy arrays and without JAX (``ruxla.gymnasium.VectorEnv``
wraps it for Gymnasium). JAX is imported only when the JAX parts of the
package are used.
"""

from typing import TYPE_CHECKING, Any

__all__ = [
    "CompiledEnvs",
    "Environment",
    "Function",
    "Package",
    "VecEnv",
    "compile_env",
    "export_env",
    "export_jaxpr",
    "export_model",
    "load",
    "load_env",
    "ruxla_call_p",
]

if TYPE_CHECKING:
    from ._compile import CompiledEnvs, compile_env
    from ._env import Environment, load_env
    from ._jaxpr import export_env, export_jaxpr
    from ._model import export_model
    from ._package import Function, Package, load
    from ._primitive import ruxla_call_p
    from ._vec_env import VecEnv

# Imported on first use: `VecEnv` works without importing JAX, and the
# exporters (`export_jaxpr`, `export_env`) work without the extension module.
_LAZY = {
    "VecEnv": "._vec_env",
    "compile_env": "._compile",
    "CompiledEnvs": "._compile",
    "Environment": "._env",
    "load_env": "._env",
    "export_model": "._model",
    "export_jaxpr": "._jaxpr",
    "export_env": "._jaxpr",
    "Function": "._package",
    "Package": "._package",
    "load": "._package",
    "ruxla_call_p": "._primitive",
}


def __getattr__(name: str) -> Any:
    if name == "export":  # the subpackage `ruxla.export` (imports JAX)
        import importlib

        return importlib.import_module(".export", __name__)
    if name in _LAZY:
        import importlib

        value = getattr(importlib.import_module(_LAZY[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
