//! The items most programs use: `use ruxla_core::prelude::*;` (or
//! `ruxla::prelude::*`).
//!
//! # Examples
//!
//! ```
//! use ruxla_core::prelude::*;
//!
//! fn energy<B: Backend>(x: &Array<B, f32>) -> F32<B> {
//!     jnp::sum(x.square(), ALL).to_scalar() * 0.5
//! }
//! let x = Array::<Native, f32>::from_vec(vec![1.0, 2.0], [2]);
//! assert_eq!(energy(&x).value(), 2.5);
//! ```

pub use crate::{
    ALL, Array, ArrayLike, Backend, Bool, C64, C128, ComplexFloat, Element, F32, F64, Float, I32,
    I64, Inexact, Int, Key, Native, Num, Numeric, OnDevice, RealFloat, Scalar, Trace, Tree, U8,
    U32, c64, c128, device_put, jit, jnp, lax, random, vmap,
};
