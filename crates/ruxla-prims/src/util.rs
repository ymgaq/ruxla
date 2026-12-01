//! Helpers shared by the primitives.

use ruxla_ir::{AVal, Atom, Eqn, Error, HostArray, Params, Prim, Result, Var};
use ruxla_kernels::Value;

/// Checks the number of inputs.
pub(crate) fn arity(prim: &'static str, inputs: &[AVal], n: usize) -> Result<()> {
    if inputs.len() == n {
        Ok(())
    } else {
        Err(Error::type_error(
            prim,
            format!("expected {n} operands, got {}", inputs.len()),
        ))
    }
}

/// The error for parameters of the wrong kind.
pub(crate) fn wrong_params(prim: &'static str) -> Error {
    Error::type_error(prim, "unexpected parameters")
}

/// Checks that parameters are `Params::None`.
pub(crate) fn no_params(prim: &'static str, params: &Params) -> Result<()> {
    if *params == Params::None {
        Ok(())
    } else {
        Err(wrong_params(prim))
    }
}

/// Checks that `axes` are distinct and less than `rank`.
pub(crate) fn check_axes(prim: &'static str, axes: &[usize], rank: usize) -> Result<()> {
    for (i, &a) in axes.iter().enumerate() {
        if a >= rank {
            return Err(Error::type_error(
                prim,
                format!("axis {a} is out of bounds for rank {rank}"),
            ));
        }
        if axes[..i].contains(&a) {
            return Err(Error::type_error(prim, format!("axis {a} is repeated")));
        }
    }
    Ok(())
}

/// Checks that two abstract values have the same shape and type.
pub(crate) fn same(prim: &'static str, a: &AVal, b: &AVal) -> Result<()> {
    if a == b {
        Ok(())
    } else {
        Err(Error::type_error(
            prim,
            format!("operands must have the same shape and type, got {a} and {b}"),
        ))
    }
}

/// Checks that the type is an integer type.
pub(crate) fn integer(prim: &'static str, a: &AVal) -> Result<()> {
    if a.dtype.is_int() {
        Ok(())
    } else {
        Err(Error::type_error(
            prim,
            format!("expected integers, got {a}"),
        ))
    }
}

/// Reads integer arrays (indices) as `i64`s.
pub(crate) fn indices(x: &HostArray) -> Vec<i64> {
    (0..x.size())
        .map(|i| match x.get(i) {
            Value::Int(v) => v,
            Value::UInt(v) => v as i64,
            other => panic!("expected integer indices, got {other:?}"),
        })
        .collect()
}

/// Builds the equations of a function (for primitives lowered by calling a
/// function of other primitives).
pub(crate) struct Emit {
    pub(crate) eqns: Vec<Eqn>,
}

impl Emit {
    /// Applies a primitive and returns its outputs.
    pub(crate) fn apply(
        &mut self,
        prim: Prim,
        inputs: &[Atom],
        params: Params,
    ) -> Result<Vec<Atom>> {
        let avals: Vec<AVal> = inputs.iter().map(Atom::aval).collect();
        let outputs: Vec<Var> = prim
            .abstract_eval(&avals, &params)?
            .into_iter()
            .map(Var::new)
            .collect();
        self.eqns.push(Eqn {
            prim,
            inputs: inputs.to_vec(),
            params,
            outputs: outputs.clone(),
            loc: None,
        });
        Ok(outputs.into_iter().map(Atom::Var).collect())
    }

    /// Applies a primitive without parameters and with one output.
    pub(crate) fn op(&mut self, prim: Prim, inputs: &[Atom]) -> Result<Atom> {
        Ok(self.apply(prim, inputs, Params::None)?.remove(0))
    }

    /// Applies a primitive with one output.
    pub(crate) fn op_with(&mut self, prim: Prim, inputs: &[Atom], params: Params) -> Result<Atom> {
        Ok(self.apply(prim, inputs, params)?.remove(0))
    }
}
