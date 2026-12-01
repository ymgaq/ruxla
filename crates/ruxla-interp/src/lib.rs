//! The IR interpreter: evaluates functions of the IR equation by equation,
//! with each primitive's `eval` (which uses `ruxla-kernels`).
//!
//! # Examples
//!
//! ```
//! use ruxla_ir::{AVal, Atom, DType, Eqn, Function, HostArray, Params, Var};
//!
//! let x = Var::new(AVal::new([2], DType::F32));
//! let y = Var::new(AVal::new([2], DType::F32));
//! let f = Function {
//!     invars: vec![x.clone()],
//!     eqns: vec![Eqn { prim: ruxla_prims::NEG, inputs: vec![x.into()], params: Params::None, outputs: vec![y.clone()], loc: None }],
//!     outvars: vec![y.into()],
//!     ..Function::default()
//! };
//! let out = ruxla_interp::eval(&f, &[HostArray::from_vec(vec![1.0f32, -2.0], [2])]).unwrap();
//! assert_eq!(out[0].to_vec::<f32>().unwrap(), [-1.0, 2.0]);
//! ```

use std::collections::HashMap;

use ruxla_ir::{Atom, Error, EvalCx, Function, HostArray, Result};

/// Evaluates `f` on `args`.
///
/// # Errors
///
/// Returns an error if the arguments do not match the inputs of `f`, or if a
/// primitive rejects its inputs.
pub fn eval(f: &Function, args: &[HostArray]) -> Result<Vec<HostArray>> {
    Interp.eval_function(f, args)
}

/// The interpreter, as the evaluation context of nested functions.
#[derive(Debug, Clone, Copy, Default)]
pub struct Interp;

impl EvalCx for Interp {
    fn eval_function(&self, f: &Function, args: &[HostArray]) -> Result<Vec<HostArray>> {
        if args.len() != f.invars.len() {
            return Err(Error::Malformed(format!(
                "{} arguments for {} inputs",
                args.len(),
                f.invars.len()
            )));
        }
        let mut env: HashMap<u64, HostArray> = HashMap::new();
        for (v, value) in &f.constvars {
            env.insert(v.id(), value.clone());
        }
        for (v, a) in f.invars.iter().zip(args) {
            if a.aval() != *v.aval() {
                return Err(Error::Malformed(format!(
                    "argument {:?} for an input {}",
                    a.aval(),
                    v.aval()
                )));
            }
            env.insert(v.id(), a.clone());
        }
        let read = |env: &HashMap<u64, HostArray>, a: &Atom| match a {
            Atom::Var(v) => env
                .get(&v.id())
                .cloned()
                .ok_or_else(|| Error::Malformed(format!("undefined {v:?}"))),
            Atom::Lit(l) => Ok(l.value().clone()),
        };
        for eqn in &f.eqns {
            let inputs = eqn
                .inputs
                .iter()
                .map(|a| read(&env, a))
                .collect::<Result<Vec<_>>>()?;
            let outputs = eqn.prim.eval(self, &inputs, &eqn.params)?;
            for (v, x) in eqn.outputs.iter().zip(outputs) {
                env.insert(v.id(), x);
            }
        }
        f.outvars.iter().map(|a| read(&env, a)).collect()
    }
}
