//! Transformations of the IR: `vmap`, `jvp`, partial evaluation,
//! transposition, `vjp`, and `grad`.
//!
//! [`vmap`] batches a function with each primitive's batching rule. [`jvp`]
//! differentiates in forward mode with each primitive's JVP rule; [`vjp`]
//! linearizes ([`jvp`] and [`partial_eval`]) and [`transpose`]s the linear
//! part, as JAX does; [`value_and_grad`] builds a gradient function.

mod ad;
mod batching;

pub use ad::{PartialEval, Vjp, jvp, partial_eval, transpose, value_and_grad, vjp};
pub use batching::{vmap, vmap_with_out_axes};
