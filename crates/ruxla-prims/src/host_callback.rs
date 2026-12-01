//! `host_callback`: a Rust function on host arrays called by a program, as
//! JAX's `pure_callback`.

use std::sync::Arc;

use ruxla_ir::batching::{BatchCx, Batched};
use ruxla_ir::lowering::{HloValue, LowerCx, Target};
use ruxla_ir::{AVal, Atom, Error, EvalCx, HostArray, Params, Prim, Primitive, Result};

use crate::batching::bdim_at_front;
use crate::linalg_lower::{FfiCall, ffi_call};
use crate::util::wrong_params;

/// `host_callback`.
#[derive(Debug)]
pub(crate) struct HostCallbackPrim;

/// Calls a Rust function on host arrays ([`Params::HostCallback`]): the
/// interpreter calls it directly, XLA through the FFI handler
/// `ruxla_host_callback` of `ruxla-pjrt` (on CUDA, around copies to the
/// host), which finds it by its id. The function must be pure (it may run
/// any number of times). Not differentiable; batched by a loop over the
/// examples (`scan`, as `pure_callback` with `vmap_method="sequential"`).
/// Programs with host callbacks cannot be serialized, embedded in JAX, or
/// compiled to Rust.
pub static HOST_CALLBACK: Prim = Prim::new(&HostCallbackPrim);

fn outputs_of<'a>(prim: &'static str, params: &'a Params) -> Result<&'a [AVal]> {
    match params {
        Params::HostCallback { outputs, .. } => Ok(outputs),
        _ => Err(wrong_params(prim)),
    }
}

impl Primitive for HostCallbackPrim {
    fn name(&self) -> &'static str {
        "host_callback"
    }

    fn abstract_eval(&self, _: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        Ok(outputs_of(self.name(), params)?.to_vec())
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::HostCallback { callback, outputs } = params else {
            return Err(wrong_params(self.name()));
        };
        let results = callback.call(inputs).map_err(|m| {
            Error::unsupported(self.name(), format!("`{}` failed: {m}", callback.name()))
        })?;
        let got: Vec<AVal> = results.iter().map(HostArray::aval).collect();
        if &got != outputs {
            return Err(Error::type_error(
                self.name(),
                format!(
                    "`{}` returned {got:?}, expected {outputs:?}",
                    callback.name()
                ),
            ));
        }
        Ok(results)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::HostCallback { callback, .. } = params else {
            return Err(wrong_params(self.name()));
        };
        if cx.target() != Target::Pjrt {
            return Err(Error::unsupported(
                self.name(),
                format!(
                    "`{}` is a Rust function, which only ruxla's XLA runtime calls",
                    callback.name()
                ),
            ));
        }
        let config = format!("id = {} : i64", callback.id());
        Ok(ffi_call(
            cx,
            &FfiCall {
                target: "ruxla_host_callback",
                operands: inputs,
                results: outputs,
                config: &config,
                column_major: false,
                aliases: &[],
                num_non_batch_dims: None,
            },
        ))
    }

    /// A loop over the examples (`scan`): the function sees one example at
    /// a time.
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let outputs = outputs_of(self.name(), params)?.to_vec();
        let n = cx.axis_size();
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
        // The types of one example of each input, constants first.
        let example = |x: &Batched| {
            let aval = x.atom.aval();
            match x.bdim {
                Some(d) => {
                    let mut dims = aval.shape.dims().to_vec();
                    dims.remove(d);
                    AVal::new(dims, aval.dtype)
                }
                None => aval,
            }
        };
        let body_avals: Vec<AVal> = inputs
            .iter()
            .filter(|x| x.bdim.is_none())
            .chain(inputs.iter().filter(|x| x.bdim.is_some()))
            .map(example)
            .collect();
        let num_consts = consts.len();
        let p = params.clone();
        let body = cx.build_function(&body_avals, &mut |cx, args| {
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
            cx.bind(HOST_CALLBACK, &ordered, p.clone())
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
