"""Type stubs of the extension module (``crates/ruxla-python``)."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray

# `(obs, reward, terminated, truncated, final_obs)`.
_StepArrays = tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.float32],
]

# `("discrete", n)`, `("multi_discrete", nvec)`, or `("box", low, high, shape)`.
ActionSpace = (
    tuple[Literal["discrete"], int]
    | tuple[Literal["multi_discrete"], list[int]]
    | tuple[Literal["box"], list[float], list[float], list[int]]
)

class RuxlaFunction:
    """A function of the ruxla IR."""

    @staticmethod
    def from_bytes(bytes: bytes) -> RuxlaFunction: ...
    def to_bytes(self) -> bytes: ...
    def in_avals(self) -> list[tuple[list[int], str]]: ...
    def out_avals(self) -> list[tuple[list[int], str]]: ...
    def vmap(self, in_axes: list[int | None], axis_size: int) -> tuple[RuxlaFunction, list[int | None]]: ...
    def linearize(self, nonzero: list[bool]) -> tuple[RuxlaFunction, RuxlaFunction, int, list[bool]]: ...
    def transpose(self, linear: list[bool]) -> RuxlaFunction: ...
    def stablehlo(self, target: str = "jax", platform: str = "cpu") -> str: ...

class VecEnv:
    """Native environments stepped in parallel on CPU threads."""

    def __init__(
        self,
        name: str,
        num_envs: int,
        seed: int = 0,
        num_threads: int | None = None,
        compiled: bool = True,
        library: str | None = None,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def num_envs(self) -> int: ...
    @property
    def num_actions(self) -> int: ...
    @property
    def obs_shape(self) -> list[int]: ...
    @property
    def num_threads(self) -> int: ...
    @num_threads.setter
    def num_threads(self, threads: int) -> None: ...
    @property
    def action_space(self) -> ActionSpace: ...
    def reset(self, seed: int | None = None) -> NDArray[np.float32]: ...
    def observations(self) -> NDArray[np.float32]: ...
    def step(self, actions: NDArray[np.int32]) -> _StepArrays: ...
    def step_continuous(self, actions: NDArray[np.float32]) -> _StepArrays: ...
    def step_into(
        self,
        actions: NDArray[np.int32],
        obs: NDArray[np.float32],
        reward: NDArray[np.float32],
        terminated: NDArray[np.bool_],
        truncated: NDArray[np.bool_],
    ) -> None:
        """``step`` into the caller's C-contiguous arrays, without the final
        observations."""
    def step_into_continuous(
        self,
        actions: NDArray[np.float32],
        obs: NDArray[np.float32],
        reward: NDArray[np.float32],
        terminated: NDArray[np.bool_],
        truncated: NDArray[np.bool_],
    ) -> None:
        """``step_continuous`` into the caller's C-contiguous arrays, without
        the final observations."""
    def legal_action_mask(self) -> NDArray[np.bool_] | None: ...

def library_modules(path: str) -> list[str]:
    """The modules of a shared library of compiled environments."""
