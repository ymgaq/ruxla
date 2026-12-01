//! Generates the Rust code of the environments written in JAX that
//! `python -m ruxla.export` exported, with `ruxla-build`.
//!
//! The directory is `RUXLA_JAX_ENVS`, or `.cache/jax-envs` at the root of the
//! workspace; without it, no environment is compiled. `RUXLA_JAX_ENVS_ONLY`
//! (module names separated by commas) compiles only those.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    ruxla_build::compile_envs("../../.cache/jax-envs");
}
