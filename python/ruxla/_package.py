"""Reading ``.ruxlapkg`` packages written by ruxla.

A package is a directory (or, later, an uncompressed zip with the same
layout) with a ``manifest.json`` and one ``.ruxlair`` file per function. The
manifest records the pytree structure of each function's inputs and outputs,
so that functions can be called with and return pytrees.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import jax

from ._primitive import _Fn, ruxla_call
from ._ruxla import RuxlaFunction

SCHEMA_VERSION = 1

_STRUCT_TYPES: dict[tuple[str, tuple[str, ...]], type] = {}


def _struct_type(name: str, fields: tuple[str, ...]) -> type:
    """Returns a frozen dataclass for a Rust struct, registered as a pytree."""
    key = (name, fields)
    if key not in _STRUCT_TYPES:
        cls = dataclasses.make_dataclass(name, [(f, Any) for f in fields], frozen=True)
        jax.tree_util.register_dataclass(cls, data_fields=list(fields), meta_fields=[])
        _STRUCT_TYPES[key] = cls
    return _STRUCT_TYPES[key]


def _unflatten(tree: dict[str, Any], leaves: list[Any]) -> Any:
    """Rebuilds a pytree from its JSON structure, consuming leaves in order."""
    kind = tree["kind"]
    if kind == "leaf":
        return leaves.pop(0)
    children = [_unflatten(c, leaves) for c in tree.get("children", [])]
    if kind == "tuple":
        return tuple(children)
    if kind == "list":
        return list(children)
    if kind == "none":
        return None
    if kind == "some":
        return children[0]
    if kind == "map":
        return dict(zip(tree["keys"], children))
    if kind == "struct":
        fields = tuple(tree["fields"])
        if tree["name"] == "Key":
            # ruxla keys travel as their raw u32[..., 2] data.
            return children[0]
        return _struct_type(tree["name"], fields)(*children)
    raise ValueError(f"unknown pytree node kind {kind!r}")


class Function:
    """A function of a package, called with and returning pytrees."""

    def __init__(self, name: str, function: RuxlaFunction, inputs: dict[str, Any], outputs: dict[str, Any]) -> None:
        self.name = name
        self._fn = _Fn(function, name)
        self._inputs = inputs
        self._outputs = outputs

    def __call__(self, *args: Any) -> Any:
        leaves = jax.tree.leaves(args)
        expected = len(self._fn.function.in_avals())
        if len(leaves) != expected:
            raise TypeError(f"{self.name} takes {expected} arrays, got {len(leaves)}")
        outs = ruxla_call(self._fn, *leaves)
        return _unflatten(self._outputs, list(outs))

    def __repr__(self) -> str:
        return f"<ruxla function {self.name}>"


class Package:
    """A loaded ``.ruxlapkg`` package."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        manifest = json.loads((self.path / "manifest.json").read_text())
        version = manifest.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"{self.path}: package schema version {version} is not supported "
                f"(this ruxla reads version {SCHEMA_VERSION})"
            )
        self.manifest: dict[str, Any] = manifest
        self.functions = {
            name: Function(
                name,
                RuxlaFunction.from_bytes((self.path / spec["file"]).read_bytes()),
                spec["inputs"],
                spec["outputs"],
            )
            for name, spec in manifest["functions"].items()
        }

    def __getitem__(self, name: str) -> Function:
        return self.functions[name]


def load(path: str | Path) -> Package:
    """Loads a ``.ruxlapkg`` package."""
    return Package(path)
