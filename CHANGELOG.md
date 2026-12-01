# Changelog

All notable changes to ruxla are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (before 1.0, a minor version may change the API). The
Python package and the Rust crates share one version.

## [Unreleased]

## [0.1.0] - 2026-12-01

The first public release.

### Added

- **One IR between Rust and JAX.** Environments and models are written once in Rust, generic over a
  backend, in the style of JAX (`jnp`, `lax`, `random`, control flow, `vmap`, `jvp`, `grad`), on an IR
  whose 128 primitives follow the semantics and transformation rules of JAX.
- **Environments imported from JAX.** `ruxla.export` writes the jaxprs of existing JAX environments
  (gymnax, Pgx, Jumanji, and on request Craftax, Brax, MuJoCo Playground, NAVIX, XLand-MiniGrid,
  JaxMARL, Waymax), and ruxla compiles them ahead of time to native Rust that matches the originals'
  trajectories.
- **Compiling them from Python or a build script.** `ruxla.compile_env` builds exported environments
  into a shared library on the spot (with `cargo`); the crate `ruxla-build` does the same from a
  `build.rs`.
- **Native vector environments.** `VecEnv` and `CompiledVecEnv` step batches of environments on CPU
  threads with automatic resets; the Python `ruxla.VecEnv` exchanges NumPy arrays without importing
  JAX, `VecEnv.step_into` writes into arrays the caller owns, and `ruxla.gymnasium.VectorEnv` wraps it
  for Gymnasium.
- **Use from PyTorch.** A CleanRL-style PPO example (`python/examples/ppo_torch.py`) steps a `VecEnv`
  into pinned buffers for an agent on the GPU, with an optional compiled (LeanRL-style) agent.
- **Rust environments inside JAX.** Environments and functions written with ruxla are exported as
  packages and run in JAX as the primitive `ruxla_call`, under `jit`, `vmap`, `grad`, `pmap`, and
  `shard_map`; `ruxla.load_env` gives them gymnax's interface. JAX models can be exported to Rust
  (`ruxla.export_model`).
- **XLA from Rust.** `jit` lowers the IR to StableHLO and runs it through PJRT plugins (CPU, CUDA);
  the CPU plugin is downloaded on first use where a prebuilt one exists.
- **Neural networks and training in Rust.** Layers, initializers, optimizers, and weight loading
  (`ruxla-nn`), with a PPO written in Rust only.
- **Platforms.** Python wheels for Linux x86-64 and AArch64 (manylinux_2_28) and macOS on Apple
  silicon (11 or later), for Python 3.10 and later; the crates on crates.io (Rust 1.94 or later).
  Windows builds from source and is untested.

[Unreleased]: https://github.com/ymgaq/ruxla/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ymgaq/ruxla/releases/tag/v0.1.0
