//! Environments written in JAX, imported into ruxla's IR and compiled ahead
//! of time to Rust: the template of the import workflow.
//!
//! 1. `python -m ruxla.export` exports environments (the jaxprs of
//!    their `reset` and `step`, rewritten into ruxla's primitives, and
//!    trajectories recorded with JAX) to `.cache/jax-envs` (or the directory
//!    of `RUXLA_JAX_ENVS`).
//! 2. The build script (`ruxla_build::compile_envs`) imports each exported
//!    directory ([`ruxla_env::jax_env::load_functions`]) and generates a module with a
//!    unit struct `Env` that implements
//!    [`CompiledEnv`](ruxla_env::compiled::CompiledEnv), named after the
//!    environment (`gymnax_cartpole_v1`, `pgx_tic_tac_toe`, ...).
//! 3. Programs step the environments natively ([`ruxla_env::CompiledVecEnv`]),
//!    by module name with [`visit`], and the Python package `ruxla` can
//!    include them in `ruxla.VecEnv` (the feature `jax-envs` of
//!    `ruxla-python`).
//!
//! Without exported files, the crate has no environment ([`MODULES`] is
//! empty) and its tests skip.
//!
//! ```text
//! JAX_PLATFORMS=cpu python -m ruxla.export gymnax:CartPole-v1
//! cargo test --release -p ruxla-env-jax
//! cargo run --release -p ruxla-env-jax --example run -- gymnax_cartpole_v1
//! ```

pub use ruxla_env::compiled::Visitor;

ruxla_env::include_envs!();
