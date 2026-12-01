"""Writes the learning curves of PureJaxRL's PPO (CartPole, gymnax) that the
PPO written in Rust only (``crates/ruxla-nn/examples/ppo_cartpole``) is compared
with: ``crates/ruxla-nn/tests/data/purejaxrl_cartpole.json`` (small, committed).
For each seed, it records the mean return (of the episodes that ended) of
every block of 100 updates.

Usage::

    JAX_PLATFORMS=cpu python python/tools/gen_ppo_curves.py
"""

from __future__ import annotations

import importlib.metadata
import json
import sys
from pathlib import Path
from typing import Any

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from ppo_cartpole import CONFIG, load_env, make_train  # noqa: E402

SEEDS = range(8)
BLOCK = 100


def main() -> None:
    env, env_params = load_env("gymnax", None)
    train = jax.jit(make_train(CONFIG, env, env_params))
    curves: list[dict[str, Any]] = []
    for seed in SEEDS:
        returns = np.asarray(train(jax.random.key(seed))["returns"])
        blocks = [float(returns[i : i + BLOCK].mean()) for i in range(0, len(returns), BLOCK)]
        curves.append({"seed": seed, "block_means": blocks})
        print(seed, [round(b, 1) for b in blocks])
    data = {
        "jax": jax.__version__,
        "gymnax": importlib.metadata.version("gymnax"),
        "config": CONFIG,
        "block": BLOCK,
        "curves": curves,
    }
    path = Path(__file__).resolve().parents[2] / "crates/ruxla-nn/tests/data/purejaxrl_cartpole.json"
    path.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
