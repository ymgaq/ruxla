"""Writes the reference data that checks ruxla's indexing (``x.i(..)`` and
``x.at(..)``) against JAX: ``crates/ruxla-core/tests/data/jax_indexing.json``
(small, committed). Indices are strings: ``"3"`` (an integer), slices such as
``"1:3"`` and ``"::-2"``, ``"None"`` (a new axis), ``"..."`` (an ellipsis), and
``"d2"`` (a run-time index, a scalar ``int32`` array).

Usage::

    JAX_PLATFORMS=cpu python python/tools/gen_indexing_testvectors.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

SHAPE = (3, 4, 5)

CASES = [
    "1", "-1", "0,2", "1,-2,3", ":", "1:3", ":2", "-2:", "::2", "::-1", "3:0:-1", "1:-1,::-2",
    "...", "...,1", "1,...", "None", "None,1", "1,None,:", ":,None", "...,None",
    "d1", "d-1", "d5", "d-9", "d1,2", "0,d3", "d2,1:3", "d1,::-1", ":,d2,None",
    "1:3,:,4", "10:20", "-10:2",
]

UPDATES = ["0", "1", "1,2", "d1", "d-1,2", "1:3", "::2", "None,1", "...,d3", ":,::-2,1", "d7", "9"]


def parse(spec: str) -> tuple[Any, ...]:
    out: list[Any] = []
    for part in spec.split(","):
        if part == "None":
            out.append(None)
        elif part == "...":
            out.append(Ellipsis)
        elif part.startswith("d"):
            out.append(jnp.int32(int(part[1:])))
        elif ":" in part:
            out.append(slice(*[int(p) if p else None for p in part.split(":")]))
        else:
            out.append(int(part))
    return tuple(out)


def main() -> None:
    x = jnp.arange(np.prod(SHAPE), dtype=jnp.int32).reshape(SHAPE)
    out: dict[str, Any] = {"shape": list(SHAPE), "get": {}, "set": {}, "add": {}, "max": {}}
    for spec in CASES:
        try:
            y = np.asarray(x[parse(spec)])
        except IndexError:
            out["get"][spec] = "IndexError"
            continue
        out["get"][spec] = {"shape": list(y.shape), "values": y.ravel().tolist()}
    for spec in UPDATES:
        idx = parse(spec)
        out["set"][spec] = np.asarray(x.at[idx].set(-7)).ravel().tolist()
        out["add"][spec] = np.asarray(x.at[idx].add(100)).ravel().tolist()
        out["max"][spec] = np.asarray(x.at[idx].max(30)).ravel().tolist()
    path = Path(__file__).resolve().parents[2] / "crates/ruxla-core/tests/data/jax_indexing.json"
    path.write_text(json.dumps(out) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
