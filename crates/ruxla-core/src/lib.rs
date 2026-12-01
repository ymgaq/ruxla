//! The frontend of ruxla: programs written once, generic over a [`Backend`],
//! run as native code ([`Native`]) or become IR ([`Trace`]).

// Lets `#[derive(Tree)]` refer to `::ruxla_core` from inside this crate.
#[allow(unused_extern_crates)]
extern crate self as ruxla_core;

mod backend;
mod callback;
mod control;
mod extern_fn;
mod grad;
pub mod indexing;
mod jit;
pub mod jnp;
pub mod lax;
mod native_eval;
pub mod nn;
pub mod prelude;
pub mod random;
pub mod runtime;
pub mod scipy;
mod shared;
mod trace;
mod transform;
mod tree;
mod value;
mod vmap;

pub use backend::{Backend, Native, NativeArray, ToReal, Trace};
pub use callback::pure_callback;
pub use extern_fn::{ExternError, ExternFn};
pub use grad::{Grad, Jvp, ValueAndGrad, VjpFn, grad, jvp, value_and_grad, vjp};
pub use jit::{Jit, OnDevice, device_put, jit};
pub use jnp::{ALL, Axes};
pub use native_eval::eval_native;
pub use random::Key;
pub use ruxla_ir::{DType, Shape};
pub use ruxla_kernels::{Complex, Element, bf16, c64, c128, f16};
pub use ruxla_macros::Tree;
pub use trace::{TraceRef, is_tracing};
pub use transform::{Traced, interpret, make_ir, trace};
pub use tree::{Tree, TreeDef, leaves, leaves_as, select_tree, unflatten_arrays};
pub use value::{
    Array, ArrayLike, Bool, C64, C128, ComplexFloat, F32, F64, Float, I32, I64, Inexact, Int,
    LinalgFloat, LinalgScalar, Num, Numeric, RealFloat, Scalar, U8, U32,
};
pub use vmap::{Vmap, vmap};
