//! The interface of primitives.

use std::fmt;

use crate::Atom;
use crate::ad::{AdCx, Tangent, TransposeInput};
use crate::batching::{BatchCx, Batched};
use crate::error::Error;
use crate::error::Result;
use crate::function::{Function, Params};
use crate::host::HostArray;
use crate::lowering::{HloValue, LowerCx};
use crate::shape::AVal;

/// Evaluates nested functions, for primitives that contain functions.
pub trait EvalCx {
    /// Evaluates `f` on `args`.
    ///
    /// # Errors
    ///
    /// Returns an error from a primitive of `f`.
    fn eval_function(&self, f: &Function, args: &[HostArray]) -> Result<Vec<HostArray>>;
}

/// A primitive: the smallest unit that carries rules for every
/// transformation and backend.
///
/// It has the rules for shape inference, evaluation, lowering to StableHLO,
/// batching (`vmap`), and differentiation (`jvp` and `transpose`).
pub trait Primitive: Send + Sync + 'static {
    /// The name, as in JAX (`add`, `reduce_sum`, ...).
    fn name(&self) -> &'static str;

    /// Returns the abstract values of the outputs.
    ///
    /// # Errors
    ///
    /// Returns an error if the inputs or parameters are not accepted.
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>>;

    /// Evaluates the primitive on host arrays, with `ruxla-kernels`.
    ///
    /// # Errors
    ///
    /// Returns an error if the inputs are not accepted.
    fn eval(
        &self,
        cx: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>>;

    /// Emits the StableHLO operations of the primitive.
    ///
    /// # Errors
    ///
    /// Returns an error if the primitive cannot be lowered for these inputs.
    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let _ = (cx, inputs, params, outputs);
        Err(Error::unsupported(self.name(), "no lowering to StableHLO"))
    }

    /// Emits the batched version of the primitive (`vmap`).
    ///
    /// `inputs` carry their batch dimensions, at least one of which is not
    /// `None`. The rule returns the outputs with their batch dimensions. It
    /// follows JAX's batching rule of the primitive, so that the batched IR
    /// has the same form as JAX's (see [`crate::batching`]).
    ///
    /// # Errors
    ///
    /// Returns an error if the primitive cannot be batched for these inputs.
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let _ = (cx, inputs, params);
        Err(Error::unsupported(self.name(), "no batching rule"))
    }

    /// The JVP rule: returns the outputs for `primals` and their tangents
    /// for the input `tangents` (`None` for symbolic zeros; not all are
    /// zero), computed with operations linear in the tangents.
    ///
    /// # Errors
    ///
    /// Returns an error if the primitive cannot be differentiated.
    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let _ = (cx, primals, tangents, params);
        Err(Error::unsupported(self.name(), "no differentiation rule"))
    }

    /// The transpose rule of a primitive that is linear in its
    /// [`TransposeInput::Linear`] inputs: returns the cotangent of each
    /// input (`None` for constant inputs and symbolic zeros) for the output
    /// `cotangents` (not all zero).
    ///
    /// # Errors
    ///
    /// Returns an error if the primitive is not linear in those inputs.
    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        let _ = (cx, cotangents, inputs, params);
        Err(Error::unsupported(self.name(), "no transpose rule"))
    }
}

/// A handle to a primitive, compared by name.
#[derive(Clone, Copy)]
pub struct Prim(&'static dyn Primitive);

impl Prim {
    /// Creates a handle.
    pub const fn new(p: &'static dyn Primitive) -> Self {
        Self(p)
    }

    /// Returns the name.
    pub fn name(self) -> &'static str {
        self.0.name()
    }

    /// Calls [`Primitive::abstract_eval`].
    ///
    /// # Errors
    ///
    /// See [`Primitive::abstract_eval`].
    pub fn abstract_eval(self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        self.0.abstract_eval(inputs, params)
    }

    /// Calls [`Primitive::eval`].
    ///
    /// # Errors
    ///
    /// See [`Primitive::eval`].
    pub fn eval(
        self,
        cx: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        self.0.eval(cx, inputs, params)
    }
}

impl Prim {
    /// Calls [`Primitive::lower`].
    ///
    /// # Errors
    ///
    /// See [`Primitive::lower`].
    pub fn lower(
        self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        self.0.lower(cx, inputs, params, outputs)
    }

    /// Calls [`Primitive::batch`].
    ///
    /// # Errors
    ///
    /// See [`Primitive::batch`].
    pub fn batch(
        self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        self.0.batch(cx, inputs, params)
    }

    /// Applies the JVP rule.
    ///
    /// # Errors
    ///
    /// See [`Primitive::jvp`].
    pub fn jvp(
        self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        self.0.jvp(cx, primals, tangents, params)
    }

    /// Applies the transpose rule.
    ///
    /// # Errors
    ///
    /// See [`Primitive::transpose`].
    pub fn transpose(
        self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        self.0.transpose(cx, cotangents, inputs, params)
    }
}

impl PartialEq for Prim {
    fn eq(&self, other: &Self) -> bool {
        self.name() == other.name()
    }
}

impl Eq for Prim {}

impl fmt::Debug for Prim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl fmt::Display for Prim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
