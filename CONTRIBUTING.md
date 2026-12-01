# Contributing to ruxla

Thank you for your interest in ruxla. This page explains how the repository is laid out, how to build
and test it, and the rules that keep the code base consistent. The architecture is described in the
[developer guide](site/docs/development.md).

## Repository layout

| Path | Contents |
|---|---|
| `crates/ruxla` | The facade crate: re-exports `ruxla-core`, `ruxla::env`, and `ruxla::nn` |
| `crates/ruxla-core` | Values, backends (`Native`, `Trace`), `jnp`, `lax`, `random`, control flow, transformations, `jit` |
| `crates/ruxla-ir` | The IR, abstract values, the `Primitive` trait, lowering and batching interfaces, serialization |
| `crates/ruxla-prims` | The primitives: shape inference, evaluation, lowering, batching, and differentiation rules |
| `crates/ruxla-kernels` | The semantics of the operations on typed slices (no dependencies) |
| `crates/ruxla-interp` | The IR interpreter |
| `crates/ruxla-transforms` | `vmap`, `jvp`, partial evaluation, transposition, `vjp` |
| `crates/ruxla-stablehlo` | Lowering to StableHLO and module linking |
| `crates/ruxla-pjrt` | PJRT bindings, execution, and FFI handlers |
| `crates/ruxla-codegen` | IR optimization and Rust code generation (ahead-of-time compilation) |
| `crates/ruxla-import` | Reading jaxprs exported from JAX into the IR |
| `crates/ruxla-macros` | `#[derive(Tree)]` |
| `crates/ruxla-env` | `Environment`, `VecEnv`, export to JAX, compiled and imported environments, and five reference environments |
| `crates/ruxla-env-aot` | The reference environments compiled ahead of time (the template for compiling your own) |
| `crates/ruxla-env-jax` | Environments imported from JAX and compiled ahead of time (the template of the import workflow) |
| `crates/ruxla-nn` | Layers, initializers, optimizers, and weight loading |
| `crates/ruxla-python` | The Python extension module (PyO3) |
| `crates/ruxla-testing` | OpInfo tests, backend agreement, XLA differential tests, fuzzing (development only) |
| `python/ruxla` | The Python package: `ruxla_call`, `load_env`, `VecEnv`, `export_jaxpr`, `export_env`, `export_model` |
| `python/tools` | The generators of the JAX reference data used by the tests |
| `python/examples` | PureJaxRL's PPO with the ruxla CartPole, and a PyTorch PPO that steps `ruxla.VecEnv` |
| `site` | The documentation site (MkDocs) and the project page |
| `scripts` | Fetching the PJRT plugins and regenerating the PJRT bindings |

## Building and testing

ruxla needs Rust 1.94 or later. Heavy builds can use several GB of memory per process; limit the jobs
(`-j`) on small machines.

```bash
cargo fmt --all
```

```bash
RUXLA_JAX_ENVS=none cargo clippy --workspace --all-targets
```

```bash
cargo test
```

`cargo test` runs the default members of the workspace (about two minutes). It leaves out
`ruxla-env-jax` (its build script compiles every environment exported to `.cache/jax-envs`) and the
Python extension (built by maturin). `RUXLA_JAX_ENVS=none` points `ruxla-env-jax` to a missing directory,
so that clippy does not check generated code.

```bash
RUSTDOCFLAGS="-D warnings" RUXLA_JAX_ENVS=none cargo doc --workspace --no-deps
```

### Tests that need PJRT

Tests that run XLA (the OpInfo comparison with XLA, `jit`, the PJRT bindings) are `#[ignore]`d. Fetch
the CPU plugin into `.cache/pjrt/` and run them:

```bash
scripts/fetch-pjrt-plugins.sh
cargo test --workspace -- --ignored --skip cuda
```

`RUXLA_PJRT_CPU_PLUGIN` and `RUXLA_PJRT_CUDA_PLUGIN` override the plugin paths.

### Imported JAX environments

```bash
JAX_PLATFORMS=cpu python -m ruxla.export gymnax:CartPole-v1 pgx:tic_tac_toe
cargo test --release -p ruxla-env-jax -- --nocapture
```

The export writes `.cache/jax-envs/<module>/` (large; not committed). `RUXLA_JAX_ENVS` selects another
directory and `RUXLA_JAX_ENVS_ONLY` (module names separated by commas) compiles only some of them.
Without exports, the tests of `ruxla-env-jax` skip. Run them when you change the code generator, the
importer, or the export.

### Python

The Python package needs JAX 0.12. With [uv](https://docs.astral.sh/uv/):

```bash
uv venv .venv --python 3.13
uv pip install --python .venv "jax==0.12.*" maturin pytest flax optax distrax gymnasium
uv pip install --python .venv --no-deps "gymnax==1.0.*"
cd python && VIRTUAL_ENV=$PWD/../.venv ../.venv/bin/maturin develop --release && cd ..
.venv/bin/python -m pytest python/tests
```

gymnax 1.0 pins an older JAX, so its dependencies are installed first and gymnax itself with
`--no-deps`. Use `jax[cuda13]` instead of `jax` for the GPU. Rebuild the extension after changing the
Rust code. The tests that compare with Pgx need `pgx`; they skip without it.

### Reference data

The JSON files under `tests/data/` were computed with JAX and must stay reproducible by the scripts in
`python/tools/` (`gen_*_testvectors.py`, `export_ppo_policy.py`, `gen_ppo_curves.py`). Keep committed
test data small (a few hundred KB per file at most); larger data needs a generator script instead.

## Code style

- Format with `cargo fmt --all` (rustfmt's defaults).
- Keep `cargo clippy --workspace --all-targets` free of warnings. When a lint is silenced on purpose,
  give the `#[allow(...)]` a comment with the reason.
- Write code comments and documentation in English.
- Document every public item (`missing_docs` is checked), with `# Examples`, `# Errors`, `# Panics`,
  and `# Safety` sections where they apply. Documentation examples run as tests.
- Every `unsafe` block has a `// SAFETY:` comment that explains why it is sound.
- Put unit tests in a `#[cfg(test)] mod tests` in the same file, and tests across crates in `tests/`.
- When the printed form of the IR changes, update the snapshots with `INSTA_UPDATE=always cargo test`
  and review the differences before committing.

### Adding a primitive

A new primitive needs shape inference (`abstract_eval`), a kernel in `ruxla-kernels`, `eval`, lowering,
and batching rules (and differentiation rules where they apply). Add it to `ruxla_prims::all()` and
declare an OpInfo in `ruxla-testing` (the tests fail without one). The native backend, the interpreter,
and XLA must agree (the OpInfo tests; the comparison with XLA runs with `--ignored`).

## Commits and pull requests

- Keep each commit to one purpose, with a summary on its first line and the reasons below it.
- Make sure the build and the tests pass at every commit.
- Do not commit build outputs, large files (PJRT plugins, model weights, `.ruxlapkg` packages,
  exported StableHLO or environments, datasets, profiles), or secrets. Add new kinds of generated files to
  `.gitignore`.

## Releases

Releases are published to PyPI and crates.io, and their GitHub Releases created, by
`.github/workflows/release.yml` when a version tag is pushed; [RELEASING.md](RELEASING.md) lists the
steps and the one-time setup. Record user-visible changes under *Unreleased* in
[CHANGELOG.md](CHANGELOG.md).

## License

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE).
