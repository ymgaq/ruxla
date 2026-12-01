//! The intermediate representation (IR) of ruxla: a static SSA form like
//! JAX's jaxpr, with typed abstract values.
//!
//! # Examples
//!
//! ```
//! use ruxla_ir::{AVal, DType, Function, Var};
//!
//! let x = Var::new(AVal::new([2], DType::F32));
//! let f = Function { invars: vec![x.clone()], outvars: vec![x.into()], ..Function::default() };
//! f.check().unwrap();
//! assert_eq!(f.to_string(), "{ lambda ; a:f32[2]. let\n  in (a,) }");
//! ```

pub mod ad;
pub mod batching;
pub mod callback;
mod error;
mod function;
mod host;
pub mod lowering;
mod primitive;
mod print;
pub mod serialize;
mod shape;

pub use error::{Error, Result};
pub use function::{
    Atom, EighImplementation, Eqn, Function, Literal, Params, Precision, RoundingMethod,
    SelectPrim, SrcLoc, SvdAlgorithm, Var,
};
pub use host::HostArray;
pub use primitive::{EvalCx, Prim, Primitive};
pub use ruxla_kernels::array::{DotDims, GatherDims, GatherScatterMode, ScatterDims};
pub use ruxla_kernels::fft::FftType;
pub use ruxla_kernels::window::ConvDims;
pub use ruxla_kernels::{DType, DTypeKind, Element, Value};
pub use shape::{AVal, Shape};
