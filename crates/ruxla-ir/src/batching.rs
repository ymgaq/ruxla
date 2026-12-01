//! The interface for batching primitives (`vmap`).
//!
//! `vmap` turns a function of single examples into a function of batches by
//! applying each primitive's batching rule ([`Primitive::batch`]). A rule
//! receives its operands with their batch dimensions ([`Batched`]) and emits
//! batched operations through [`BatchCx`]. The driver, which walks the
//! equations of a function, lives in `ruxla-transforms`.
//!
//! [`Primitive::batch`]: crate::Primitive::batch

use std::collections::HashMap;

use crate::error::Result;
use crate::function::{Atom, Function, Params};
use crate::host::HostArray;
use crate::primitive::Prim;
use crate::shape::AVal;

/// A value of the batched function and the position of its batch dimension,
/// or `None` if it is the same for every example of the batch.
#[derive(Clone, Debug, PartialEq)]
pub struct Batched {
    /// The value.
    pub atom: Atom,
    /// The batch dimension, if the value is batched.
    pub bdim: Option<usize>,
}

impl Batched {
    /// A batched value.
    pub fn mapped(atom: Atom, bdim: usize) -> Self {
        Self {
            atom,
            bdim: Some(bdim),
        }
    }

    /// A value that is the same for every example.
    pub fn unmapped(atom: Atom) -> Self {
        Self { atom, bdim: None }
    }

    /// Returns the abstract value of one example: the value's abstract value
    /// without the batch dimension.
    pub fn example_aval(&self) -> AVal {
        let aval = self.atom.aval();
        match self.bdim {
            None => aval,
            Some(d) => {
                let mut dims = aval.shape.dims().to_vec();
                dims.remove(d);
                AVal::new(dims, aval.dtype)
            }
        }
    }
}

/// The body given to [`BatchCx::build_function`]: emits operations through
/// the context it receives, from the inputs of the new function, and returns
/// its outputs.
pub type BuildBody<'a> = dyn FnMut(&mut dyn BatchCx, &[Atom]) -> Result<Vec<Atom>> + 'a;

/// A context that emits the operations of a batched function.
pub trait BatchCx {
    /// Returns the size of the batch.
    fn axis_size(&self) -> usize;

    /// Applies a primitive to atoms of the batched function and returns its
    /// outputs.
    ///
    /// # Errors
    ///
    /// Returns an error if the primitive rejects the inputs.
    fn bind(&mut self, prim: Prim, inputs: &[Atom], params: Params) -> Result<Vec<Atom>>;

    /// Returns an atom holding a constant array.
    fn constant(&mut self, value: HostArray) -> Atom;

    /// Batches a nested function (the body of `jit`, `scan`, ...) whose
    /// inputs have the batch dimensions `in_axes`.
    ///
    /// In the result, batched outputs have their batch dimension first.
    /// `force[i]` requires output `i` to be batched (`Some(true)`, by
    /// broadcasting it if needed) or unbatched (`Some(false)`); `None` leaves
    /// it as it comes. Returns the function and which outputs are batched.
    ///
    /// # Errors
    ///
    /// Returns an error if a primitive of `f` cannot be batched, or if an
    /// output that must be unbatched is batched.
    fn batch_function(
        &mut self,
        f: &Function,
        in_axes: &[Option<usize>],
        force: &[Option<bool>],
    ) -> Result<(Function, Vec<bool>)>;

    /// Builds a new function with inputs `in_avals` from the operations that
    /// `body` emits through the context it receives (with the same batch
    /// size). Atoms of this context must not be used inside `body`.
    ///
    /// # Errors
    ///
    /// Returns an error from `body`.
    fn build_function(&mut self, in_avals: &[AVal], body: &mut BuildBody<'_>) -> Result<Function>;
}

/// Emits the equations of `f` applied to `args` into `cx`, and returns the
/// outputs.
///
/// # Errors
///
/// Returns an error if a primitive rejects its inputs, or if `args` do not
/// match the inputs of `f`.
pub fn inline(cx: &mut dyn BatchCx, f: &Function, args: &[Atom]) -> Result<Vec<Atom>> {
    if args.len() != f.invars.len() {
        return Err(crate::Error::Malformed(format!(
            "a function of {} inputs was applied to {} arguments",
            f.invars.len(),
            args.len()
        )));
    }
    let mut env: HashMap<u64, Atom> = HashMap::new();
    for (v, value) in &f.constvars {
        env.insert(v.id(), cx.constant(value.clone()));
    }
    for (v, a) in f.invars.iter().zip(args) {
        env.insert(v.id(), a.clone());
    }
    let read = |env: &HashMap<u64, Atom>, a: &Atom| match a {
        Atom::Var(v) => env
            .get(&v.id())
            .cloned()
            .ok_or_else(|| crate::Error::Malformed(format!("undefined variable {v:?}"))),
        Atom::Lit(_) => Ok(a.clone()),
    };
    for eqn in &f.eqns {
        let inputs = eqn
            .inputs
            .iter()
            .map(|a| read(&env, a))
            .collect::<Result<Vec<_>>>()?;
        let outputs = cx.bind(eqn.prim, &inputs, eqn.params.clone())?;
        for (v, a) in eqn.outputs.iter().zip(outputs) {
            env.insert(v.id(), a);
        }
    }
    f.outvars.iter().map(|a| read(&env, a)).collect()
}
