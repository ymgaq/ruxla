//! Neural network layers, initializers, optimizers, and weight loading.
//!
//! The layers follow `flax.linen`, so that a model trained in JAX can be
//! written again in Rust, load its weights ([`Weights`]), and run natively or
//! with XLA, with the same results and, when traced, the same IR as Flax.

pub mod init;
mod layers;
mod model;
mod msgpack;
pub mod optim;
mod weights;

pub use layers::{Conv, Dense, LayerNorm, avg_pool, max_pool, min_pool, relu, tanh};
pub use model::{ExportedModel, ModelError};
pub use weights::{Weights, WeightsError};
