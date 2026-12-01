//! Functions with differentiation rules written by the user
//! (`custom_jvp_call`, `custom_vjp_call`, and `custom_lin`, as in JAX) and
//! `checkpoint`. They compute their function; only differentiation treats
//! them differently.

use std::sync::Arc;

use ruxla_ir::ad::{AdCx, Tangent, TransposeInput};
use ruxla_ir::batching::{BatchCx, Batched};
use ruxla_ir::lowering::{HloValue, LowerCx};
use ruxla_ir::{AVal, Atom, Error, EvalCx, Function, HostArray, Params, Prim, Primitive, Result};

use crate::ad::instantiate;
use crate::batching::bdim_at_front;
use crate::control::JIT;
use crate::util::wrong_params;

/// The function that the primitive computes.
fn called<'a>(prim: &'static str, params: &'a Params) -> Result<&'a Arc<Function>> {
    match params {
        Params::CustomJvp { call, .. } | Params::CustomVjp { call, .. } => Ok(call),
        Params::Checkpoint { body } => Ok(body),
        _ => Err(wrong_params(prim)),
    }
}

fn check_inputs(prim: &'static str, inputs: &[AVal], f: &Function) -> Result<()> {
    if inputs != f.in_avals().as_slice() {
        return Err(Error::type_error(
            prim,
            format!(
                "the arguments do not match the function's inputs {:?}",
                f.in_avals()
            ),
        ));
    }
    Ok(())
}

/// Lowers a call to `f`.
fn lower_call(
    cx: &mut dyn LowerCx,
    f: &Function,
    hint: &str,
    inputs: &[HloValue],
    outputs: &[AVal],
) -> Result<Vec<HloValue>> {
    let symbol = cx.function(f, hint)?;
    Ok(cx.op("func.call", inputs, &format!("callee = @{symbol}"), outputs))
}

/// Moves the batch dimensions of all inputs to the front (broadcasting the
/// unbatched ones), so that every function of the primitive is batched the
/// same way.
fn batched_inputs(cx: &mut dyn BatchCx, inputs: &[Batched]) -> Result<Vec<Atom>> {
    inputs.iter().map(|x| bdim_at_front(cx, x)).collect()
}

/// Batches `f` with all inputs and outputs batched at dimension 0.
fn batch_all(cx: &mut dyn BatchCx, f: &Function) -> Result<Arc<Function>> {
    let in_axes = vec![Some(0); f.invars.len()];
    let force = vec![Some(true); f.outvars.len()];
    Ok(Arc::new(cx.batch_function(f, &in_axes, &force)?.0))
}

fn all_batched(outs: Vec<Atom>) -> Vec<Batched> {
    outs.into_iter()
        .map(|atom| Batched {
            atom,
            bdim: Some(0),
        })
        .collect()
}

/// `custom_jvp_call`.
#[derive(Debug)]
pub(crate) struct CustomJvpCall;
/// Calls a function with a JVP rule written by the user
/// ([`Params::CustomJvp`]).
pub static CUSTOM_JVP_CALL: Prim = Prim::new(&CustomJvpCall);

impl Primitive for CustomJvpCall {
    fn name(&self) -> &'static str {
        "custom_jvp_call"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        let Params::CustomJvp { call, jvp, .. } = params else {
            return Err(wrong_params(self.name()));
        };
        check_inputs(self.name(), inputs, call)?;
        let mut jvp_in = inputs.to_vec();
        jvp_in.extend(inputs.iter().cloned());
        jvp_in.drain(inputs.len()..inputs.len() + num_consts(params));
        let mut jvp_out = call.out_avals();
        jvp_out.extend(call.out_avals());
        if jvp.in_avals() != jvp_in || jvp.out_avals() != jvp_out {
            return Err(Error::type_error(
                self.name(),
                "the JVP function does not match the function",
            ));
        }
        Ok(call.out_avals())
    }
    fn eval(
        &self,
        cx: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        cx.eval_function(called(self.name(), params)?, inputs)
    }
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::CustomJvp {
            call,
            jvp,
            num_consts,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let atoms = batched_inputs(cx, inputs)?;
        let params = Params::CustomJvp {
            call: batch_all(cx, call)?,
            jvp: batch_all(cx, jvp)?,
            num_consts: *num_consts,
        };
        Ok(all_batched(cx.bind(CUSTOM_JVP_CALL, &atoms, params)?))
    }
    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        lower_call(
            cx,
            called(self.name(), params)?,
            "custom_jvp_call",
            inputs,
            outputs,
        )
    }
    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let Params::CustomJvp {
            call,
            jvp,
            num_consts,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        if tangents[..*num_consts].iter().any(Option::is_some) {
            return Err(Error::unsupported(
                self.name(),
                "differentiating a value that a custom_jvp function captured (pass it as an argument)",
            ));
        }
        // The rule takes a tangent for every argument (zeros where there is
        // none) and returns a tangent for every output.
        let mut args = primals.to_vec();
        for (t, p) in tangents.iter().zip(primals).skip(*num_consts) {
            args.push(instantiate(cx, t, &p.aval())?);
        }
        let mut outs = cx.bind(
            JIT,
            &args,
            Params::Jit {
                name: String::from("custom_jvp"),
                body: jvp.clone(),
            },
        )?;
        let touts = outs
            .split_off(call.outvars.len())
            .into_iter()
            .map(Some)
            .collect();
        Ok((outs, touts))
    }
}

fn num_consts(params: &Params) -> usize {
    match params {
        Params::CustomJvp { num_consts, .. } | Params::CustomVjp { num_consts, .. } => *num_consts,
        _ => 0,
    }
}

/// `custom_vjp_call`.
#[derive(Debug)]
pub(crate) struct CustomVjpCall;
/// Calls a function with a VJP rule written by the user
/// ([`Params::CustomVjp`]).
pub static CUSTOM_VJP_CALL: Prim = Prim::new(&CustomVjpCall);

impl Primitive for CustomVjpCall {
    fn name(&self) -> &'static str {
        "custom_vjp_call"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        let Params::CustomVjp {
            call,
            fwd,
            bwd,
            num_consts,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        check_inputs(self.name(), inputs, call)?;
        check_inputs(self.name(), inputs, fwd)?;
        let outs = call.out_avals();
        let fwd_out = fwd.out_avals();
        if fwd_out.len() < outs.len() || fwd_out[..outs.len()] != outs[..] {
            return Err(Error::type_error(
                self.name(),
                "the forward function does not return the outputs first",
            ));
        }
        let mut bwd_in = fwd_out[outs.len()..].to_vec();
        bwd_in.extend(outs.iter().cloned());
        if bwd.in_avals() != bwd_in || bwd.out_avals() != inputs[*num_consts..] {
            return Err(Error::type_error(
                self.name(),
                "the backward function does not match",
            ));
        }
        Ok(outs)
    }
    fn eval(
        &self,
        cx: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        cx.eval_function(called(self.name(), params)?, inputs)
    }
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::CustomVjp {
            call,
            fwd,
            bwd,
            num_consts,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let atoms = batched_inputs(cx, inputs)?;
        let params = Params::CustomVjp {
            call: batch_all(cx, call)?,
            fwd: batch_all(cx, fwd)?,
            bwd: batch_all(cx, bwd)?,
            num_consts: *num_consts,
        };
        Ok(all_batched(cx.bind(CUSTOM_VJP_CALL, &atoms, params)?))
    }
    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        lower_call(
            cx,
            called(self.name(), params)?,
            "custom_vjp_call",
            inputs,
            outputs,
        )
    }
    /// The forward function computes the outputs and the residuals; the
    /// tangents of the outputs are a `custom_lin`, whose transpose is the
    /// backward function (JAX's `_custom_vjp_call_jvp`).
    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let Params::CustomVjp {
            call,
            fwd,
            bwd,
            num_consts,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        if tangents[..*num_consts].iter().any(Option::is_some) {
            return Err(Error::unsupported(
                self.name(),
                "differentiating a value that a custom_vjp function captured (pass it as an argument)",
            ));
        }
        let mut outs = cx.bind(
            JIT,
            primals,
            Params::Jit {
                name: String::from("custom_vjp_fwd"),
                body: fwd.clone(),
            },
        )?;
        let res = outs.split_off(call.outvars.len());
        let num_res = res.len();
        let mut args = res;
        for (t, p) in tangents.iter().zip(primals).skip(*num_consts) {
            args.push(instantiate(cx, t, &p.aval())?);
        }
        let touts = cx
            .bind(
                CUSTOM_LIN,
                &args,
                Params::CustomLin {
                    bwd: bwd.clone(),
                    num_res,
                },
            )?
            .into_iter()
            .map(Some)
            .collect();
        Ok((outs, touts))
    }
}

/// `custom_lin`.
#[derive(Debug)]
pub(crate) struct CustomLin;
/// The tangents of the outputs of a `custom_vjp_call` ([`Params::CustomLin`]):
/// linear in the tangents of the arguments, and defined only by its
/// transpose, the backward function. It cannot be evaluated: forward-mode
/// differentiation of a `custom_vjp` function is not supported, as in JAX.
pub static CUSTOM_LIN: Prim = Prim::new(&CustomLin);

impl Primitive for CustomLin {
    fn name(&self) -> &'static str {
        "custom_lin"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        let Params::CustomLin { bwd, num_res } = params else {
            return Err(wrong_params(self.name()));
        };
        let bwd_in = bwd.in_avals();
        if inputs.len() < *num_res
            || inputs[..*num_res] != bwd_in[..*num_res]
            || inputs[*num_res..] != bwd.out_avals()[..]
        {
            return Err(Error::type_error(
                self.name(),
                "the inputs do not match the backward function",
            ));
        }
        Ok(bwd_in[*num_res..].to_vec())
    }
    fn eval(&self, _: &dyn EvalCx, _: &[HostArray], _: &Params) -> Result<Vec<HostArray>> {
        Err(Error::unsupported(
            self.name(),
            "forward-mode differentiation of a custom_vjp function",
        ))
    }
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::CustomLin { bwd, num_res } = params else {
            return Err(wrong_params(self.name()));
        };
        let atoms = batched_inputs(cx, inputs)?;
        let params = Params::CustomLin {
            bwd: batch_all(cx, bwd)?,
            num_res: *num_res,
        };
        Ok(all_batched(cx.bind(CUSTOM_LIN, &atoms, params)?))
    }
    fn lower(
        &self,
        _: &mut dyn LowerCx,
        _: &[HloValue],
        _: &Params,
        _: &[AVal],
    ) -> Result<Vec<HloValue>> {
        Err(Error::unsupported(
            self.name(),
            "forward-mode differentiation of a custom_vjp function",
        ))
    }
    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        let Params::CustomLin { bwd, num_res } = params else {
            return Err(wrong_params(self.name()));
        };
        if inputs[..*num_res].iter().any(TransposeInput::is_linear) {
            return Err(Error::Malformed(String::from(
                "custom_lin: a residual is linear",
            )));
        }
        let mut args: Vec<Atom> = inputs[..*num_res]
            .iter()
            .map(|x| x.constant().clone())
            .collect();
        for (ct, a) in cotangents.iter().zip(bwd.in_avals()[*num_res..].iter()) {
            args.push(instantiate(cx, ct, a)?);
        }
        let cts = cx.bind(
            JIT,
            &args,
            Params::Jit {
                name: String::from("custom_vjp_bwd"),
                body: bwd.clone(),
            },
        )?;
        let mut result = vec![None; *num_res];
        result.extend(
            cts.into_iter()
                .zip(&inputs[*num_res..])
                .map(|(c, x)| x.is_linear().then_some(c)),
        );
        Ok(result)
    }
}

/// `checkpoint`.
#[derive(Debug)]
pub(crate) struct Checkpoint;
/// Calls a function whose intermediate values reverse mode recomputes
/// instead of storing ([`Params::Checkpoint`], `jax.checkpoint`).
pub static CHECKPOINT: Prim = Prim::new(&Checkpoint);

impl Primitive for Checkpoint {
    fn name(&self) -> &'static str {
        "checkpoint"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        let body = called(self.name(), params)?;
        check_inputs(self.name(), inputs, body)?;
        Ok(body.out_avals())
    }
    fn eval(
        &self,
        cx: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        cx.eval_function(called(self.name(), params)?, inputs)
    }
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let body = called(self.name(), params)?;
        let in_axes: Vec<Option<usize>> = inputs.iter().map(|x| x.bdim).collect();
        let force = vec![None; body.outvars.len()];
        let (body, batched) = cx.batch_function(body, &in_axes, &force)?;
        let atoms: Vec<Atom> = inputs.iter().map(|x| x.atom.clone()).collect();
        let outs = cx.bind(
            CHECKPOINT,
            &atoms,
            Params::Checkpoint {
                body: Arc::new(body),
            },
        )?;
        Ok(outs
            .into_iter()
            .zip(batched)
            .map(|(atom, b)| Batched {
                atom,
                bdim: b.then_some(0),
            })
            .collect())
    }
    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        lower_call(
            cx,
            called(self.name(), params)?,
            "checkpoint",
            inputs,
            outputs,
        )
    }
    /// A checkpoint of the JVP of the body.
    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let body = called(self.name(), params)?;
        let nonzero: Vec<bool> = tangents.iter().map(Option::is_some).collect();
        let n = body.outvars.len();
        let (g, out_nz) = cx.jvp_function(body, &nonzero, &vec![false; n])?;
        let mut args = primals.to_vec();
        args.extend(tangents.iter().flatten().cloned());
        let mut outs = cx.bind(CHECKPOINT, &args, Params::Checkpoint { body: Arc::new(g) })?;
        let mut ts = outs.split_off(n).into_iter();
        let touts = out_nz
            .iter()
            .map(|&nz| if nz { ts.next() } else { None })
            .collect();
        Ok((outs, touts))
    }
    /// The transpose of the body, which recomputes its non-linear part.
    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        let body = called(self.name(), params)?;
        if cotangents.iter().all(Option::is_none) {
            return Ok(vec![None; inputs.len()]);
        }
        let linear: Vec<bool> = inputs.iter().map(TransposeInput::is_linear).collect();
        let t = cx.transpose_function(body, &linear)?;
        let mut args: Vec<Atom> = inputs
            .iter()
            .filter(|x| !x.is_linear())
            .map(|x| x.constant().clone())
            .collect();
        for (ct, a) in cotangents.iter().zip(body.out_avals()) {
            args.push(instantiate(cx, ct, &a)?);
        }
        let mut cts = cx
            .bind(CHECKPOINT, &args, Params::Checkpoint { body: Arc::new(t) })?
            .into_iter();
        Ok(linear
            .iter()
            .map(|&l| if l { cts.next() } else { None })
            .collect())
    }
}
