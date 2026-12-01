//! The test harness of ruxla.
//!
//! Following PyTorch's OpInfo, each primitive declares test samples
//! ([`OpInfo`]): parameters and arguments for the element types to test. A
//! shared harness then runs the same checks on every primitive:
//!
//! - [`check_op`] evaluates each sample with the interpreter and with the
//!   native backend's operations ([`ruxla_core::eval_native`]), which must
//!   agree bit for bit (both use `ruxla-kernels`);
//! - [`check_op_xla`] lowers each sample to StableHLO, runs it with XLA
//!   through a PJRT plugin, and compares it with the interpreter, for every
//!   element type the primitive accepts. XLA is the independent reference;
//! - [`check_op_vmap`] batches each sample with `vmap` and compares the
//!   batched function with a loop over examples ([`check_vmap`]);
//! - [`random_function`] makes random well-typed programs, to compare the
//!   three on combinations of primitives.
//!
//! # Examples
//!
//! ```
//! use ruxla_testing::{check_op, op_infos};
//!
//! let add = op_infos().into_iter().find(|info| info.name() == "add").unwrap();
//! assert!(check_op(&add, 0).is_empty());
//! ```

mod ad;
mod fuzz;
mod opinfo;
mod ops;
mod ops_linalg;
mod rng;
mod vmap;

pub use ad::{AdReport, check_function_ad, check_op_ad};
pub use fuzz::random_function;
pub use opinfo::{
    Failure, OpInfo, Sample, SamplesFn, XlaReport, check_op, check_op_xla, compare,
    pjrt_cpu_client, run_with_xla, single_equation, tolerance, values_close, xla_tolerance,
};
pub use ops::op_infos;
pub use rng::{Domain, Rng, edge_values, from_values};
pub use vmap::{
    check_op_vmap, check_op_vmap_xla, check_vmap, check_vmap_xla, check_vmap_xla_only, stack,
};
