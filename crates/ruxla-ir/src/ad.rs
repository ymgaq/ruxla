//! The interface for automatic differentiation.
//!
//! Differentiation follows JAX: forward mode applies each primitive's JVP
//! rule ([`Primitive::jvp`]), which computes the tangents of the outputs with
//! operations that are linear in the tangents of the inputs; reverse mode
//! linearizes (JVP followed by partial evaluation, which separates the
//! primal computation from the linear tangent computation) and transposes
//! the linear part with each primitive's transpose rule
//! ([`Primitive::transpose`]). Rules emit operations through [`AdCx`]; the
//! drivers live in `ruxla-transforms`.
//!
//! [`Primitive::jvp`]: crate::Primitive::jvp
//! [`Primitive::transpose`]: crate::Primitive::transpose

use crate::error::Result;
use crate::function::{Atom, Function, Params};
use crate::host::HostArray;
use crate::primitive::Prim;
use crate::shape::AVal;

/// A tangent or a cotangent: `None` is a symbolic zero, which rules skip
/// instead of computing with zeros.
pub type Tangent = Option<Atom>;

/// The body given to [`AdCx::build_function`].
pub type AdBuildBody<'a> = dyn FnMut(&mut dyn AdCx, &[Atom]) -> Result<Vec<Atom>> + 'a;

/// An input of a primitive being transposed.
#[derive(Clone, Debug, PartialEq)]
pub enum TransposeInput {
    /// An input that depends linearly on the variables being transposed:
    /// its value is not known, only its type.
    Linear(AVal),
    /// An input that does not depend on them (a residual or a constant).
    Const(Atom),
}

impl TransposeInput {
    /// The abstract value of the input.
    pub fn aval(&self) -> AVal {
        match self {
            TransposeInput::Linear(a) => a.clone(),
            TransposeInput::Const(x) => x.aval(),
        }
    }

    /// Whether the input is linear.
    pub fn is_linear(&self) -> bool {
        matches!(self, TransposeInput::Linear(_))
    }

    /// The value of a constant input.
    ///
    /// # Panics
    ///
    /// Panics if the input is linear.
    #[track_caller]
    pub fn constant(&self) -> &Atom {
        match self {
            TransposeInput::Const(x) => x,
            TransposeInput::Linear(_) => panic!("a linear input has no value"),
        }
    }
}

/// A context that emits the operations of a differentiated function.
pub trait AdCx {
    /// Applies a primitive and returns its outputs.
    ///
    /// # Errors
    ///
    /// Returns an error if the primitive rejects the inputs.
    fn bind(&mut self, prim: Prim, inputs: &[Atom], params: Params) -> Result<Vec<Atom>>;

    /// Returns an atom holding a constant array.
    fn constant(&mut self, value: HostArray) -> Atom;

    /// Builds a new function with inputs `in_avals` from the operations that
    /// `body` emits through the context it receives. Atoms of this context
    /// must not be used inside `body`.
    ///
    /// # Errors
    ///
    /// Returns an error from `body`.
    fn build_function(&mut self, in_avals: &[AVal], body: &mut AdBuildBody<'_>)
    -> Result<Function>;

    /// Differentiates a nested function (the body of `cond`, `scan`, ...)
    /// in forward mode.
    ///
    /// The result takes the primal inputs, then the tangents of the inputs
    /// marked `nonzero`, and returns the primal outputs, then the tangents
    /// of the outputs it reports as nonzero. `instantiate[i]` makes the
    /// tangent of output `i` nonzero (with zeros if needed).
    ///
    /// # Errors
    ///
    /// Returns an error if a primitive of `f` has no JVP rule.
    fn jvp_function(
        &mut self,
        f: &Function,
        nonzero: &[bool],
        instantiate: &[bool],
    ) -> Result<(Function, Vec<bool>)>;

    /// Transposes a nested function that is linear in the inputs marked
    /// `linear`.
    ///
    /// The result takes the other inputs, then a cotangent for every output,
    /// and returns the cotangents of the linear inputs (zeros where they do
    /// not depend on the outputs).
    ///
    /// # Errors
    ///
    /// Returns an error if a primitive of `f` that the linear inputs reach
    /// has no transpose rule.
    fn transpose_function(&mut self, f: &Function, linear: &[bool]) -> Result<Function>;
}

/// Whether values of an abstract value have (nonzero) tangents: only floats
/// and complex numbers do; tangents of integers and booleans are always
/// zero.
pub fn is_differentiable(aval: &AVal) -> bool {
    aval.dtype.is_inexact()
}
