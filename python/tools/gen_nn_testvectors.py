"""Writes the reference data of Flax's layers (``Conv``, ``max_pool``,
``avg_pool``, ``LayerNorm``) to ``crates/ruxla-nn/tests/data/`` (small,
committed):

- ``layers.json``: examples of each layer: the settings, the parameters, the
  input, the output, and the gradients of ``sum(output * ct)`` with respect to
  the parameters and the input (``jax.grad``). Values are the bits of ``f32``.
- ``cnn.safetensors``, ``cnn.msgpack``: the weights of a small CNN (``Conv``,
  ``relu``, ``max_pool``, a grouped ``Conv``, ``avg_pool``, ``LayerNorm``,
  ``Dense``), named by joining the paths of Flax's parameter tree with ``/``
  (``params/Conv_0/kernel``); the msgpack is ``flax.serialization.to_bytes``.
- ``cnn.json``: the CNN's input, output, and the gradients of
  ``sum(output * ct)``.

Usage::

    JAX_PLATFORMS=cpu python python/tools/gen_nn_testvectors.py
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import flax.linen as nn
import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
from safetensors.numpy import save_file

OUT = Path(__file__).resolve().parents[2] / "crates/ruxla-nn/tests/data"

CONV_CASES: list[dict[str, Any]] = [
    dict(name="2-D SAME with strides", x=(2, 6, 5, 3), features=4, kernel_size=(3, 3),
         strides=(2, 1), padding="SAME"),
    dict(name="2-D VALID with kernel dilation", x=(2, 7, 7, 2), features=3, kernel_size=(2, 3),
         kernel_dilation=(2, 1), padding="VALID"),
    dict(name="explicit padding and input dilation", x=(1, 4, 5, 2), features=2,
         kernel_size=(3, 2), padding=[(1, 2), (0, 1)], input_dilation=(2, 1)),
    dict(name="depthwise", x=(2, 5, 5, 4), features=8, kernel_size=(3, 3),
         feature_group_count=4, padding="SAME"),
    dict(name="1-D unbatched without bias", x=(9, 3), features=2, kernel_size=(4,), strides=(2,),
         padding="VALID", use_bias=False),
    dict(name="two batch dimensions", x=(2, 3, 6, 2), features=3, kernel_size=(3,),
         padding="SAME"),
]

POOL_CASES: list[dict[str, Any]] = [
    dict(name="max 2x2", fn="max", x=(2, 6, 5, 3), window=(2, 2), strides=(2, 2),
         padding="VALID"),
    dict(name="max SAME", fn="max", x=(2, 5, 5, 2), window=(3, 3), strides=(2, 2),
         padding="SAME"),
    dict(name="max 1-D explicit", fn="max", x=(3, 8, 2), window=(3,), strides=(2,),
         padding=[(1, 0)]),
    dict(name="avg counting padding", fn="avg", x=(2, 5, 6, 2), window=(2, 3), strides=(1, 2),
         padding="SAME", count_include_pad=True),
    dict(name="avg not counting padding", fn="avg", x=(2, 5, 6, 2), window=(2, 3),
         strides=(1, 2), padding="SAME", count_include_pad=False),
    dict(name="avg unbatched explicit", fn="avg", x=(6, 5, 2), window=(3, 2), strides=None,
         padding=[(1, 1), (0, 1)], count_include_pad=False),
    dict(name="avg VALID", fn="avg", x=(2, 4, 4, 1), window=(2, 2), strides=None,
         padding="VALID", count_include_pad=True),
]

LAYER_NORM_CASES: list[dict[str, Any]] = [
    dict(name="default", x=(3, 6)),
    dict(name="exact variance", x=(2, 3, 5), use_fast_variance=False),
    dict(name="without scale and bias", x=(4, 5), use_scale=False, use_bias=False,
         epsilon=1e-3),
    dict(name="vector", x=(7,)),
]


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


def randomize(params: Any, key: jax.Array) -> Any:
    """Replaces every parameter with normal values (biases are zeros and
    scales ones after init)."""
    leaves, tree = jax.tree.flatten(params)
    keys = jax.random.split(key, len(leaves))
    leaves = [0.5 * jax.random.normal(k, l.shape, l.dtype) + (1.0 if l.ndim == 1 else 0.0)
              for k, l in zip(keys, leaves)]
    return jax.tree.unflatten(tree, leaves)


def example(apply: Callable[[Any, jax.Array], jax.Array], params: Any, x: jax.Array, key: jax.Array) -> dict[str, Any]:
    """The output of `apply(params, x)` and the gradients of
    `sum(apply(params, x) * ct)` for a random `ct`."""
    y = apply(params, x)
    ct = jax.random.normal(key, y.shape, y.dtype)
    gp, gx = jax.grad(lambda p, x: jnp.sum(apply(p, x) * ct), argnums=(0, 1))(params, x)
    return {
        "params": {k: bits(v) for k, v in flatten(params).items()},
        "x": bits(x),
        "y": bits(y),
        "ct": bits(ct),
        "grad_params": {k: bits(v) for k, v in flatten(gp).items()},
        "grad_x": bits(gx),
    }


def pads(p: str | list[tuple[int, int]]) -> str | list[list[int]]:
    return p if isinstance(p, str) else [list(q) for q in p]


def conv_case(case: dict[str, Any], key: jax.Array) -> dict[str, Any]:
    kx, kp, kr, kc = jax.random.split(key, 4)
    x = jax.random.normal(kx, case["x"])
    conv = nn.Conv(
        case["features"], case["kernel_size"], strides=case.get("strides", 1),
        padding=case["padding"], input_dilation=case.get("input_dilation", 1),
        kernel_dilation=case.get("kernel_dilation", 1),
        feature_group_count=case.get("feature_group_count", 1),
        use_bias=case.get("use_bias", True))
    params = randomize(conv.init(kp, x), kr)
    out = example(conv.apply, params, x, kc)
    n = len(case["kernel_size"])
    out["config"] = {
        "strides": list(case.get("strides", (1,) * n)),
        "padding": pads(case["padding"]),
        "input_dilation": list(case.get("input_dilation", (1,) * n)),
        "kernel_dilation": list(case.get("kernel_dilation", (1,) * n)),
        "feature_group_count": case.get("feature_group_count", 1),
    }
    return out


def pool_case(case: dict[str, Any], key: jax.Array) -> dict[str, Any]:
    kx, kc = jax.random.split(key)
    x = jax.random.normal(kx, case["x"])
    window = case["window"]
    strides = case["strides"]
    padding = case["padding"]
    if case["fn"] == "max":
        f = lambda p, x: nn.max_pool(x, window, strides, padding)  # noqa: E731
    else:
        cip = case["count_include_pad"]
        f = lambda p, x: nn.avg_pool(x, window, strides, padding, count_include_pad=cip)  # noqa: E731
    out = example(f, {}, x, kc)
    out["config"] = {
        "fn": case["fn"],
        "window": list(window),
        "strides": None if strides is None else list(strides),
        "padding": pads(padding),
        "count_include_pad": case.get("count_include_pad", True),
    }
    return out


def layer_norm_case(case: dict[str, Any], key: jax.Array) -> dict[str, Any]:
    kx, kp, kr, kc = jax.random.split(key, 4)
    # Not centered, so that the variance is not just the mean of squares.
    x = 2.0 * jax.random.normal(kx, case["x"]) + 3.0
    ln = nn.LayerNorm(epsilon=case.get("epsilon", 1e-6), use_bias=case.get("use_bias", True),
                      use_scale=case.get("use_scale", True),
                      use_fast_variance=case.get("use_fast_variance", True))
    params = randomize(ln.init(kp, x), kr)
    out = example(ln.apply, params, x, kc)
    out["config"] = {
        "epsilon": case.get("epsilon", 1e-6),
        "use_fast_variance": case.get("use_fast_variance", True),
    }
    return out


class CNN(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        x = nn.Conv(4, (3, 3), padding="SAME")(x)
        x = nn.relu(x)
        x = nn.max_pool(x, (2, 2), (2, 2))
        x = nn.Conv(4, (3, 3), feature_group_count=2, padding=[(1, 1), (1, 1)])(x)
        x = nn.avg_pool(x, (2, 2), padding="SAME", count_include_pad=False)
        x = x.reshape((x.shape[0], -1))
        x = nn.LayerNorm()(x)
        return nn.Dense(3)(x)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    key = jax.random.key(0)
    data: dict[str, list[dict[str, Any]]] = {"conv": [], "pool": [], "layer_norm": []}
    for kind, cases, make in [("conv", CONV_CASES, conv_case), ("pool", POOL_CASES, pool_case),
                              ("layer_norm", LAYER_NORM_CASES, layer_norm_case)]:
        for case in cases:
            key, sub = jax.random.split(key)
            out = make(case, sub)
            out["name"] = case["name"]
            data[kind].append(out)
    (OUT / "layers.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")

    kx, kp, kr, kc = jax.random.split(key, 4)
    model = CNN()
    x = jax.random.normal(kx, (2, 8, 8, 3))
    params = randomize(model.init(kp, x), kr)
    save_file(flatten(params), str(OUT / "cnn.safetensors"))
    (OUT / "cnn.msgpack").write_bytes(flax.serialization.to_bytes(params))
    out = example(model.apply, params, x, kc)
    del out["params"]
    (OUT / "cnn.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
