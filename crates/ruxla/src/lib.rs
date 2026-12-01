//! Native-speed reinforcement learning environments that stay compatible with
//! JAX.
//!
//! Environments are written once in Rust with code generic over a backend:
//! they run as native code (`Native`), compiled ahead of time to Rust, or as
//! IR (`Trace`) exported into JAX programs. Environments written in JAX can be
//! imported from their jaxprs and compiled to Rust as well.
//!
//! The frontend, the backends, and the transformations are re-exported at the
//! root (`ruxla-core`); the environments are `ruxla::env` (`ruxla-env`) and the
//! models `ruxla::nn` (`ruxla-nn`). The guides are in the repository's
//! `site/docs` (<https://github.com/ymgaq/ruxla>).

pub use ruxla_core::*;
/// Environments (`ruxla-env`): the `Environment` trait, `VecEnv`, the export
/// to JAX, and ahead-of-time compilation.
pub use ruxla_env as env;
/// Models (`ruxla-nn`): layers, initializers, optimizers, and loading weights.
pub use ruxla_nn as nn;
