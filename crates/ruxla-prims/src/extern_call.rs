//! `extern_call`: calling a StableHLO module written by another program.

use std::sync::Arc;

use ruxla_ir::batching::{BatchCx, Batched};
use ruxla_ir::lowering::{HloValue, LowerCx};
use ruxla_ir::{AVal, Atom, Error, EvalCx, HostArray, Params, Prim, Primitive, Result};

use crate::batching::bdim_at_front;
use crate::util::wrong_params;

/// `extern_call`.
#[derive(Debug)]
pub(crate) struct ExternCall;

/// Calls the public `main` of a StableHLO module written by another
/// program, such as a JAX model exported with `jax.export`
/// ([`Params::Extern`]). XLA links the module with the caller and compiles
/// them together; the interpreter and the native backend cannot run it.
pub static EXTERN_CALL: Prim = Prim::new(&ExternCall);

impl Primitive for ExternCall {
    fn name(&self) -> &'static str {
        "extern_call"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        let Params::Extern {
            name,
            inputs: expected,
            outputs,
            ..
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        if inputs != expected.as_slice() {
            return Err(Error::type_error(
                self.name(),
                format!("`{name}` takes {expected:?}, got {inputs:?}"),
            ));
        }
        Ok(outputs.clone())
    }

    fn eval(&self, _: &dyn EvalCx, _: &[HostArray], params: &Params) -> Result<Vec<HostArray>> {
        let name = match params {
            Params::Extern { name, .. } => name.as_str(),
            _ => "?",
        };
        Err(Error::unsupported(
            self.name(),
            format!("`{name}` is a StableHLO module, which only XLA runs (use jit)"),
        ))
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::Extern { name, module, .. } = params else {
            return Err(wrong_params(self.name()));
        };
        let symbol = cx.import(module, name)?;
        Ok(cx.op("func.call", inputs, &format!("callee = @{symbol}"), outputs))
    }

    /// The module is opaque, so the batched call is a loop over the
    /// examples (`scan`), as `jax.lax.map` would do.
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::Extern {
            inputs: in_avals,
            outputs,
            ..
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let n = cx.axis_size();
        // Unbatched inputs are the constants of the scan, batched ones (with
        // the batch dimension first) the scanned operands.
        let mut consts = Vec::new();
        let mut xs = Vec::new();
        for x in inputs {
            if x.bdim.is_some() {
                xs.push(bdim_at_front(cx, x)?);
            } else {
                consts.push(x.atom.clone());
            }
        }
        let batched: Vec<bool> = inputs.iter().map(|x| x.bdim.is_some()).collect();
        let body_avals: Vec<AVal> = in_avals
            .iter()
            .zip(&batched)
            .filter(|(_, b)| !**b)
            .chain(in_avals.iter().zip(&batched).filter(|(_, b)| **b))
            .map(|(a, _)| a.clone())
            .collect();
        let num_consts = consts.len();
        let p = params.clone();
        let body = cx.build_function(&body_avals, &mut |cx, args| {
            // Put the arguments back in the order of the module's inputs.
            let (c, x) = args.split_at(num_consts);
            let (mut c, mut x) = (c.iter(), x.iter());
            let ordered: Vec<Atom> = batched
                .iter()
                .map(|&b| {
                    if b { x.next() } else { c.next() }
                        .expect("one argument per input")
                        .clone()
                })
                .collect();
            cx.bind(EXTERN_CALL, &ordered, p.clone())
        })?;
        let mut scan_inputs = consts;
        scan_inputs.extend(xs);
        let outs = cx.bind(
            crate::SCAN,
            &scan_inputs,
            Params::Scan {
                body: Arc::new(body),
                length: n,
                reverse: false,
                num_consts,
                num_carry: 0,
            },
        )?;
        debug_assert_eq!(outs.len(), outputs.len());
        Ok(outs.into_iter().map(|a| Batched::mapped(a, 0)).collect())
    }
}
