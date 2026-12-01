//! Automatic differentiation of functions of the IR: `jvp`, partial
//! evaluation, `transpose`, `vjp`, and `grad`, following JAX's design.

use std::collections::{HashMap, HashSet};

use ruxla_ir::ad::{AdBuildBody, AdCx, Tangent, TransposeInput, is_differentiable};
use ruxla_ir::{
    AVal, Atom, Eqn, Error, Function, HostArray, Literal, Params, Prim, Result, Value, Var,
};
use ruxla_prims::ad::{add_tangents, full, zeros};

/// Emits the equations of a function being built.
struct Builder {
    constvars: Vec<(Var, HostArray)>,
    eqns: Vec<Eqn>,
    loc: Option<ruxla_ir::SrcLoc>,
}

impl Builder {
    fn new() -> Self {
        Self {
            constvars: Vec::new(),
            eqns: Vec::new(),
            loc: None,
        }
    }

    fn finish(self, invars: Vec<Var>, outvars: Vec<Atom>) -> Function {
        Function {
            constvars: self.constvars,
            invars,
            eqns: self.eqns,
            outvars,
        }
    }
}

impl AdCx for Builder {
    fn bind(&mut self, prim: Prim, inputs: &[Atom], params: Params) -> Result<Vec<Atom>> {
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
            loc: self.loc,
        });
        Ok(outputs.into_iter().map(Atom::Var).collect())
    }

    fn constant(&mut self, value: HostArray) -> Atom {
        if value.shape().rank() == 0 {
            return Atom::Lit(Literal::new(value));
        }
        let var = Var::new(AVal::new(value.shape().clone(), value.dtype()));
        self.constvars.push((var.clone(), value));
        Atom::Var(var)
    }

    fn build_function(
        &mut self,
        in_avals: &[AVal],
        body: &mut AdBuildBody<'_>,
    ) -> Result<Function> {
        let mut b = Builder::new();
        b.loc = self.loc;
        let invars: Vec<Var> = in_avals.iter().cloned().map(Var::new).collect();
        let args: Vec<Atom> = invars.iter().cloned().map(Atom::Var).collect();
        let outs = body(&mut b, &args)?;
        Ok(b.finish(invars, outs))
    }

    fn jvp_function(
        &mut self,
        f: &Function,
        nonzero: &[bool],
        instantiate: &[bool],
    ) -> Result<(Function, Vec<bool>)> {
        jvp(f, nonzero, instantiate)
    }

    fn transpose_function(&mut self, f: &Function, linear: &[bool]) -> Result<Function> {
        transpose(f, linear)
    }
}

/// Emits the equations of `f` applied to `args` into `cx`, inlining the
/// bodies of `jit`, and returns the outputs.
fn inline(cx: &mut Builder, f: &Function, args: &[Atom]) -> Result<Vec<Atom>> {
    let mut env: HashMap<u64, Atom> = HashMap::new();
    for (v, value) in &f.constvars {
        let a = cx.constant(value.clone());
        env.insert(v.id(), a);
    }
    for (v, a) in f.invars.iter().zip(args) {
        env.insert(v.id(), a.clone());
    }
    for eqn in &f.eqns {
        let inputs: Vec<Atom> = eqn
            .inputs
            .iter()
            .map(|a| read(&env, a))
            .collect::<Result<_>>()?;
        cx.loc = eqn.loc;
        let outs = match &eqn.params {
            Params::Jit { body, .. } => inline(cx, body, &inputs)?,
            _ => cx.bind(eqn.prim, &inputs, eqn.params.clone())?,
        };
        for (v, o) in eqn.outputs.iter().zip(outs) {
            env.insert(v.id(), o);
        }
    }
    f.outvars.iter().map(|a| read(&env, a)).collect()
}

/// Returns `f` with the bodies of `jit` inlined (differentiation works on
/// flat functions; XLA inlines calls anyway).
fn flatten_jits(f: &Function) -> Result<Function> {
    if !f
        .eqns
        .iter()
        .any(|e| matches!(e.params, Params::Jit { .. }))
    {
        return Ok(f.clone());
    }
    let mut b = Builder::new();
    let invars: Vec<Var> = f
        .invars
        .iter()
        .map(|v| Var::new(v.aval().clone()))
        .collect();
    let args: Vec<Atom> = invars.iter().cloned().map(Atom::Var).collect();
    let outs = inline(&mut b, f, &args)?;
    Ok(b.finish(invars, outs))
}

fn read(env: &HashMap<u64, Atom>, a: &Atom) -> Result<Atom> {
    match a {
        Atom::Var(v) => env
            .get(&v.id())
            .cloned()
            .ok_or_else(|| Error::Malformed(format!("undefined variable {v:?}"))),
        Atom::Lit(_) => Ok(a.clone()),
    }
}

/// Differentiates `f` in forward mode.
///
/// The result takes the inputs of `f`, then a tangent for each input marked
/// `nonzero`, and returns the outputs of `f`, then the tangents of the
/// outputs it reports as nonzero (the second result). `instantiate[i]`
/// makes the tangent of output `i` nonzero (zeros if it does not depend on
/// the input tangents). Only floats have tangents.
///
/// # Errors
///
/// Returns an error if a primitive that the tangents reach has no JVP rule,
/// or if a non-float input is marked `nonzero`.
///
/// # Examples
///
/// ```
/// use ruxla_ir::{AVal, Atom, DType, Eqn, Function, HostArray, Params, Var};
///
/// // f(x) = sin(x); its JVP is (sin(x), cos(x) * t).
/// let x = Var::new(AVal::scalar(DType::F32));
/// let y = Var::new(AVal::scalar(DType::F32));
/// let f = Function {
///     invars: vec![x.clone()],
///     eqns: vec![Eqn { prim: ruxla_prims::SIN, inputs: vec![Atom::Var(x)], params: Params::None, outputs: vec![y.clone()], loc: None }],
///     outvars: vec![Atom::Var(y)],
///     ..Function::default()
/// };
/// let (g, nonzero) = ruxla_transforms::jvp(&f, &[true], &[true]).unwrap();
/// assert_eq!(nonzero, [true]);
/// let out = ruxla_interp::eval(&g, &[HostArray::scalar(0.5f32), HostArray::scalar(2.0f32)]).unwrap();
/// assert_eq!(out[1].as_slice::<f32>().unwrap()[0], 0.5f32.cos() * 2.0);
/// ```
pub fn jvp(f: &Function, nonzero: &[bool], instantiate: &[bool]) -> Result<(Function, Vec<bool>)> {
    if nonzero.len() != f.invars.len() || instantiate.len() != f.outvars.len() {
        return Err(Error::Malformed(String::from(
            "jvp: the masks do not match the inputs and outputs",
        )));
    }
    let mut b = Builder::new();
    let primal_vars: Vec<Var> = f
        .invars
        .iter()
        .map(|v| Var::new(v.aval().clone()))
        .collect();
    let mut tangent_vars = Vec::new();
    let mut tangents: Vec<Tangent> = Vec::new();
    for (v, &nz) in f.invars.iter().zip(nonzero) {
        if nz {
            if !is_differentiable(v.aval()) {
                return Err(Error::Malformed(format!(
                    "jvp: an input of type {} has no tangent",
                    v.aval()
                )));
            }
            let t = Var::new(v.aval().clone());
            tangents.push(Some(Atom::Var(t.clone())));
            tangent_vars.push(t);
        } else {
            tangents.push(None);
        }
    }
    let primals: Vec<Atom> = primal_vars.iter().cloned().map(Atom::Var).collect();
    let (outs, touts) = jvp_into(&mut b, f, &primals, &tangents)?;
    let mut outvars = outs;
    let mut out_nonzero = Vec::new();
    for ((t, &inst), a) in touts.into_iter().zip(instantiate).zip(&f.outvars) {
        let aval = a.aval();
        match t {
            Some(t) => {
                outvars.push(t);
                out_nonzero.push(true);
            }
            None if inst && is_differentiable(&aval) => {
                outvars.push(zeros(&mut b, &aval)?);
                out_nonzero.push(true);
            }
            None => out_nonzero.push(false),
        }
    }
    let mut invars = primal_vars;
    invars.extend(tangent_vars);
    Ok((b.finish(invars, outvars), out_nonzero))
}

/// Emits the JVP of `f` applied to `primals` and `tangents` into `b`.
fn jvp_into(
    b: &mut Builder,
    f: &Function,
    primals: &[Atom],
    tangents: &[Tangent],
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let mut env: HashMap<u64, (Atom, Tangent)> = HashMap::new();
    for (v, value) in &f.constvars {
        let a = b.constant(value.clone());
        env.insert(v.id(), (a, None));
    }
    for ((v, p), t) in f.invars.iter().zip(primals).zip(tangents) {
        env.insert(v.id(), (p.clone(), t.clone()));
    }
    let get = |env: &HashMap<u64, (Atom, Tangent)>, a: &Atom| -> Result<(Atom, Tangent)> {
        match a {
            Atom::Var(v) => env
                .get(&v.id())
                .cloned()
                .ok_or_else(|| Error::Malformed(format!("undefined variable {v:?}"))),
            Atom::Lit(_) => Ok((a.clone(), None)),
        }
    };
    for eqn in &f.eqns {
        let (ps, ts): (Vec<Atom>, Vec<Tangent>) = eqn
            .inputs
            .iter()
            .map(|a| get(&env, a))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        b.loc = eqn.loc;
        let (outs, touts) = if let Params::Jit { body, .. } = &eqn.params {
            jvp_into(b, body, &ps, &ts)?
        } else if ts.iter().all(Option::is_none) {
            let outs = b.bind(eqn.prim, &ps, eqn.params.clone())?;
            let n = outs.len();
            (outs, vec![None; n])
        } else {
            eqn.prim.jvp(b, &ps, &ts, &eqn.params)?
        };
        if outs.len() != eqn.outputs.len() || touts.len() != eqn.outputs.len() {
            return Err(Error::Malformed(format!(
                "the JVP rule of {} returned {} outputs and {} tangents, expected {}",
                eqn.prim.name(),
                outs.len(),
                touts.len(),
                eqn.outputs.len()
            )));
        }
        for ((v, o), t) in eqn.outputs.iter().zip(outs).zip(touts) {
            // Integers and booleans have zero tangents.
            let t = t.filter(|_| is_differentiable(v.aval()));
            env.insert(v.id(), (o, t));
        }
    }
    let (outs, touts) = f
        .outvars
        .iter()
        .map(|a| get(&env, a))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();
    Ok((outs, touts))
}

/// The two parts of a function split by [`partial_eval`].
#[derive(Clone, Debug)]
pub struct PartialEval {
    /// Takes the known inputs and returns the known outputs, then the
    /// residuals.
    pub known: Function,
    /// Takes the residuals, then the unknown inputs, and returns the unknown
    /// outputs.
    pub unknown: Function,
    /// Which outputs are known.
    pub out_known: Vec<bool>,
    /// The number of residuals.
    pub num_residuals: usize,
}

/// Splits `f` into the computation of what depends only on the inputs
/// marked `known`, and the rest, as JAX's partial evaluation does. Outputs
/// marked `instantiate` are made unknown (passed through as residuals if
/// they are known). Equations whose inputs are all known are known.
///
/// # Errors
///
/// Returns an error if the masks do not match `f`.
pub fn partial_eval(f: &Function, known_in: &[bool], instantiate: &[bool]) -> Result<PartialEval> {
    if known_in.len() != f.invars.len() || instantiate.len() != f.outvars.len() {
        return Err(Error::Malformed(String::from(
            "partial_eval: the masks do not match the inputs and outputs",
        )));
    }
    let f = flatten_jits(f)?;
    let mut known: HashSet<u64> = HashSet::new();
    for (v, _) in &f.constvars {
        known.insert(v.id());
    }
    for (v, &k) in f.invars.iter().zip(known_in) {
        if k {
            known.insert(v.id());
        }
    }
    let is_known = |known: &HashSet<u64>, a: &Atom| match a {
        Atom::Var(v) => known.contains(&v.id()),
        Atom::Lit(_) => true,
    };
    let mut known_eqns = Vec::new();
    let mut unknown_eqns = Vec::new();
    for eqn in &f.eqns {
        let ks: Vec<bool> = eqn.inputs.iter().map(|a| is_known(&known, a)).collect();
        if ks.iter().all(|k| *k) {
            for v in &eqn.outputs {
                known.insert(v.id());
            }
            known_eqns.push(eqn.clone());
        } else if let Some((k, u)) = partial_eval_eqn(eqn, &ks)? {
            for v in &k.outputs {
                known.insert(v.id());
            }
            known_eqns.push(k);
            unknown_eqns.push(u);
        } else {
            unknown_eqns.push(eqn.clone());
        }
    }
    let out_known: Vec<bool> = f
        .outvars
        .iter()
        .zip(instantiate)
        .map(|(a, &inst)| is_known(&known, a) && !inst)
        .collect();
    // Residuals: known variables that the unknown part uses.
    let mut residuals: Vec<Var> = Vec::new();
    let mut seen: HashSet<u64> = HashSet::new();
    let mut use_var = |a: &Atom, residuals: &mut Vec<Var>| {
        if let Atom::Var(v) = a
            && known.contains(&v.id())
            && seen.insert(v.id())
        {
            residuals.push(v.clone());
        }
    };
    for eqn in &unknown_eqns {
        for a in &eqn.inputs {
            use_var(a, &mut residuals);
        }
    }
    for (a, &k) in f.outvars.iter().zip(&out_known) {
        if !k {
            use_var(a, &mut residuals);
        }
    }
    let known_fn = Function {
        constvars: f.constvars.clone(),
        invars: f
            .invars
            .iter()
            .zip(known_in)
            .filter(|(_, k)| **k)
            .map(|(v, _)| v.clone())
            .collect(),
        eqns: known_eqns,
        outvars: f
            .outvars
            .iter()
            .zip(&out_known)
            .filter(|(_, k)| **k)
            .map(|(a, _)| a.clone())
            .chain(residuals.iter().cloned().map(Atom::Var))
            .collect(),
    };
    let mut unknown_invars = residuals.clone();
    unknown_invars.extend(
        f.invars
            .iter()
            .zip(known_in)
            .filter(|(_, k)| !**k)
            .map(|(v, _)| v.clone()),
    );
    let unknown_fn = Function {
        constvars: Vec::new(),
        invars: unknown_invars,
        eqns: unknown_eqns,
        outvars: f
            .outvars
            .iter()
            .zip(&out_known)
            .filter(|(_, k)| !**k)
            .map(|(a, _)| a.clone())
            .collect(),
    };
    // Variables are shared between the parts; give them fresh names so
    // that each part is a function on its own.
    Ok(PartialEval {
        known: refresh(&known_fn)?,
        unknown: refresh(&unknown_fn)?,
        out_known,
        num_residuals: residuals.len(),
    })
}

/// Splits an equation of a higher-order primitive whose inputs are partly
/// known into a known and an unknown equation, as JAX's partial evaluation
/// rules of `cond` and `scan` do; `None` leaves the whole equation unknown.
/// The known equation also returns residuals, which the unknown one takes.
fn partial_eval_eqn(eqn: &Eqn, ks: &[bool]) -> Result<Option<(Eqn, Eqn)>> {
    if !ks.contains(&true) {
        return Ok(None);
    }
    match &eqn.params {
        Params::Cond { branches } if ks[0] => partial_eval_cond(eqn, branches, ks).map(Some),
        Params::Scan {
            body,
            length,
            reverse,
            num_consts,
            num_carry,
        } => partial_eval_scan(eqn, body, *length, *reverse, *num_consts, *num_carry, ks).map(Some),
        Params::While {
            cond,
            body,
            cond_nconsts,
            body_nconsts,
        } => partial_eval_while(eqn, cond, body, *cond_nconsts, *body_nconsts, ks),
        Params::Checkpoint { body } => partial_eval_checkpoint(eqn, body, ks),
        _ => Ok(None),
    }
}

fn select<T: Clone>(xs: &[T], mask: &[bool], want: bool) -> Vec<T> {
    xs.iter()
        .zip(mask)
        .filter(|(_, m)| **m == want)
        .map(|(x, _)| x.clone())
        .collect()
}

/// `cond` with a known index (JAX's `_cond_partial_eval`): each branch is
/// split, and the residuals of all branches are returned by every known
/// branch (zeros for those of the other branches).
fn partial_eval_cond(
    eqn: &Eqn,
    branches: &[std::sync::Arc<Function>],
    ks: &[bool],
) -> Result<(Eqn, Eqn)> {
    let ops_known = &ks[1..];
    let n_out = eqn.outputs.len();
    let mut out_unknown = vec![false; n_out];
    for b in branches {
        let pe = partial_eval(b, ops_known, &vec![false; n_out])?;
        for (u, k) in out_unknown.iter_mut().zip(&pe.out_known) {
            *u |= !k;
        }
    }
    let pes: Vec<PartialEval> = branches
        .iter()
        .map(|b| partial_eval(b, ops_known, &out_unknown))
        .collect::<Result<_>>()?;
    let n_known_out = out_unknown.iter().filter(|u| !**u).count();
    let res_avals: Vec<Vec<AVal>> = pes
        .iter()
        .map(|pe| {
            pe.known.outvars[n_known_out..]
                .iter()
                .map(Atom::aval)
                .collect()
        })
        .collect();
    let mut known_branches = Vec::new();
    let mut unknown_branches = Vec::new();
    for (i, pe) in pes.iter().enumerate() {
        let mut b = Builder::new();
        let invars: Vec<Var> = pe
            .known
            .invars
            .iter()
            .map(|v| Var::new(v.aval().clone()))
            .collect();
        let args: Vec<Atom> = invars.iter().cloned().map(Atom::Var).collect();
        let outs = inline(&mut b, &pe.known, &args)?;
        let mut outvars = outs[..n_known_out].to_vec();
        for (j, avals) in res_avals.iter().enumerate() {
            if j == i {
                outvars.extend_from_slice(&outs[n_known_out..]);
            } else {
                for a in avals {
                    outvars.push(zeros(&mut b, a)?);
                }
            }
        }
        known_branches.push(std::sync::Arc::new(b.finish(invars, outvars)));
        let mut u = pe.unknown.clone();
        let own = u.invars[..pe.num_residuals].to_vec();
        let rest = u.invars[pe.num_residuals..].to_vec();
        u.invars = Vec::new();
        for (j, avals) in res_avals.iter().enumerate() {
            if j == i {
                u.invars.extend(own.iter().cloned());
            } else {
                u.invars.extend(avals.iter().cloned().map(Var::new));
            }
        }
        u.invars.extend(rest);
        unknown_branches.push(std::sync::Arc::new(u));
    }
    let residuals: Vec<Var> = res_avals.iter().flatten().cloned().map(Var::new).collect();
    let ops = &eqn.inputs[1..];
    let mut known_inputs = vec![eqn.inputs[0].clone()];
    known_inputs.extend(select(ops, ops_known, true));
    let mut known_outputs = select(&eqn.outputs, &out_unknown, false);
    known_outputs.extend(residuals.iter().cloned());
    let mut unknown_inputs = vec![eqn.inputs[0].clone()];
    unknown_inputs.extend(residuals.iter().cloned().map(Atom::Var));
    unknown_inputs.extend(select(ops, ops_known, false));
    Ok((
        Eqn {
            prim: eqn.prim,
            inputs: known_inputs,
            params: Params::Cond {
                branches: known_branches,
            },
            outputs: known_outputs,
            loc: eqn.loc,
        },
        Eqn {
            prim: eqn.prim,
            inputs: unknown_inputs,
            params: Params::Cond {
                branches: unknown_branches,
            },
            outputs: select(&eqn.outputs, &out_unknown, true),
            loc: eqn.loc,
        },
    ))
}

/// `scan` (JAX's `_scan_partial_eval`): the known carry is found by
/// iterating to a fixed point; the known scan returns the residuals of each
/// iteration stacked, except those that are known constants, which the
/// unknown scan takes as constants.
#[allow(clippy::too_many_arguments)] // The fields of `Params::Scan`.
fn partial_eval_scan(
    eqn: &Eqn,
    body: &Function,
    length: usize,
    reverse: bool,
    nc: usize,
    nk: usize,
    ks: &[bool],
) -> Result<(Eqn, Eqn)> {
    let ny = body.outvars.len() - nk;
    let mut carry_known = ks[nc..nc + nk].to_vec();
    let pe = loop {
        let mut known_in = ks[..nc].to_vec();
        known_in.extend(&carry_known);
        known_in.extend(&ks[nc + nk..]);
        let mut inst: Vec<bool> = carry_known.iter().map(|k| !k).collect();
        inst.extend(vec![false; ny]);
        let pe = partial_eval(body, &known_in, &inst)?;
        let next: Vec<bool> = carry_known
            .iter()
            .zip(&pe.out_known)
            .map(|(a, b)| *a && *b)
            .collect();
        if next == carry_known {
            break pe;
        }
        carry_known = next;
    };
    let consts_known = &ks[..nc];
    let xs_known = &ks[nc + nk..];
    let ys_known = &pe.out_known[nk..];
    let (kc, kk) = (count(consts_known), count(&carry_known));
    let n_known_out = count(&pe.out_known);
    // Residuals that are known constants of the body are hoisted.
    let hoisted: Vec<Option<usize>> = pe.known.outvars[n_known_out..]
        .iter()
        .map(|a| match a {
            Atom::Var(v) => pe.known.invars[..kc].iter().position(|x| x.id() == v.id()),
            Atom::Lit(_) => None,
        })
        .collect();
    let known_consts = select(&eqn.inputs[..nc], consts_known, true);
    let mut known_body = pe.known.clone();
    known_body.outvars = pe.known.outvars[..n_known_out].to_vec();
    let mut stacked = Vec::new();
    for (a, h) in pe.known.outvars[n_known_out..].iter().zip(&hoisted) {
        if h.is_none() {
            known_body.outvars.push(a.clone());
            let aval = a.aval();
            let mut shape = vec![length];
            shape.extend_from_slice(&aval.shape);
            stacked.push(Var::new(AVal::new(shape, aval.dtype)));
        }
    }
    let mut known_inputs = known_consts.clone();
    known_inputs.extend(select(&eqn.inputs[nc..nc + nk], &carry_known, true));
    known_inputs.extend(select(&eqn.inputs[nc + nk..], xs_known, true));
    let mut known_outputs = select(&eqn.outputs[..nk], &carry_known, true);
    known_outputs.extend(select(&eqn.outputs[nk..], ys_known, true));
    known_outputs.extend(stacked.iter().cloned());

    // The unknown body takes [residuals, unknown consts, carry, xs]; scan
    // needs [hoisted residuals, consts, carry, stacked residuals, xs].
    let res_vars = &pe.unknown.invars[..pe.num_residuals];
    let rest = &pe.unknown.invars[pe.num_residuals..];
    let (uc, uk) = (nc - kc, nk - kk);
    let mut invars: Vec<Var> = res_vars
        .iter()
        .zip(&hoisted)
        .filter(|(_, h)| h.is_some())
        .map(|(v, _)| v.clone())
        .collect();
    invars.extend_from_slice(&rest[..uc + uk]);
    invars.extend(
        res_vars
            .iter()
            .zip(&hoisted)
            .filter(|(_, h)| h.is_none())
            .map(|(v, _)| v.clone()),
    );
    invars.extend_from_slice(&rest[uc + uk..]);
    let unknown_body = Function {
        invars,
        ..pe.unknown.clone()
    };
    let mut unknown_inputs: Vec<Atom> = hoisted
        .iter()
        .flatten()
        .map(|&j| known_consts[j].clone())
        .collect();
    let n_hoisted = unknown_inputs.len();
    unknown_inputs.extend(select(&eqn.inputs[..nc], consts_known, false));
    unknown_inputs.extend(select(&eqn.inputs[nc..nc + nk], &carry_known, false));
    unknown_inputs.extend(stacked.iter().cloned().map(Atom::Var));
    unknown_inputs.extend(select(&eqn.inputs[nc + nk..], xs_known, false));
    let mut unknown_outputs = select(&eqn.outputs[..nk], &carry_known, false);
    unknown_outputs.extend(select(&eqn.outputs[nk..], ys_known, false));
    Ok((
        Eqn {
            prim: eqn.prim,
            inputs: known_inputs,
            params: Params::Scan {
                body: std::sync::Arc::new(known_body),
                length,
                reverse,
                num_consts: kc,
                num_carry: kk,
            },
            outputs: known_outputs,
            loc: eqn.loc,
        },
        Eqn {
            prim: eqn.prim,
            inputs: unknown_inputs,
            params: Params::Scan {
                body: std::sync::Arc::new(unknown_body),
                length,
                reverse,
                num_consts: n_hoisted + uc,
                num_carry: uk,
            },
            outputs: unknown_outputs,
            loc: eqn.loc,
        },
    ))
}

/// `while` (JAX's `_while_partial_eval`): a loop over the known part of the
/// carry, if the predicate and the known carry do not depend on the rest;
/// the unknown equation is the whole loop again (no residuals are saved,
/// since the number of iterations is not known).
fn partial_eval_while(
    eqn: &Eqn,
    cond: &Function,
    body: &Function,
    cn: usize,
    bn: usize,
    ks: &[bool],
) -> Result<Option<(Eqn, Eqn)>> {
    let nk = eqn.outputs.len();
    let cond_consts_known = &ks[..cn];
    let body_consts_known = &ks[cn..cn + bn];
    let mut carry_known = ks[cn + bn..].to_vec();
    let pe = loop {
        let mut known_in = body_consts_known.to_vec();
        known_in.extend(&carry_known);
        let inst: Vec<bool> = carry_known.iter().map(|k| !k).collect();
        let pe = partial_eval(body, &known_in, &inst)?;
        let next: Vec<bool> = carry_known
            .iter()
            .zip(&pe.out_known)
            .map(|(a, b)| *a && *b)
            .collect();
        if next == carry_known {
            break pe;
        }
        carry_known = next;
    };
    let mut cond_known_in = cond_consts_known.to_vec();
    cond_known_in.extend(&carry_known);
    let cpe = partial_eval(cond, &cond_known_in, &[false])?;
    if !cpe.out_known[0] || !carry_known.contains(&true) {
        return Ok(None);
    }
    let n_known_out = count(&pe.out_known);
    let mut known_body = pe.known.clone();
    known_body.outvars.truncate(n_known_out);
    let mut known_cond = cpe.known.clone();
    known_cond.outvars.truncate(1);
    let mut known_inputs = select(&eqn.inputs[..cn], cond_consts_known, true);
    known_inputs.extend(select(&eqn.inputs[cn..cn + bn], body_consts_known, true));
    known_inputs.extend(select(&eqn.inputs[cn + bn..], &carry_known, true));
    let known = Eqn {
        prim: eqn.prim,
        inputs: known_inputs,
        params: Params::While {
            cond: std::sync::Arc::new(known_cond),
            body: std::sync::Arc::new(known_body),
            cond_nconsts: count(cond_consts_known),
            body_nconsts: count(body_consts_known),
        },
        outputs: select(&eqn.outputs, &carry_known, true),
        loc: eqn.loc,
    };
    // The unknown loop recomputes the known carry, into unused variables.
    let mut unknown = eqn.clone();
    for (v, &k) in unknown.outputs.iter_mut().zip(&carry_known) {
        if k {
            *v = Var::new(v.aval().clone());
        }
    }
    debug_assert_eq!(unknown.outputs.len(), nk);
    Ok(Some((known, unknown)))
}

/// `checkpoint` (JAX's `remat_partial_eval`): the known equation computes
/// the known outputs without saving residuals, and the unknown equation is
/// the whole function again, which recomputes what it needs from the known
/// inputs.
fn partial_eval_checkpoint(eqn: &Eqn, body: &Function, ks: &[bool]) -> Result<Option<(Eqn, Eqn)>> {
    let pe = partial_eval(body, ks, &vec![false; body.outvars.len()])?;
    if !pe.out_known.contains(&true) {
        return Ok(None);
    }
    let mut known_body = pe.known.clone();
    known_body.outvars.truncate(count(&pe.out_known));
    let known = Eqn {
        prim: eqn.prim,
        inputs: select(&eqn.inputs, ks, true),
        params: Params::Checkpoint {
            body: std::sync::Arc::new(known_body),
        },
        outputs: select(&eqn.outputs, &pe.out_known, true),
        loc: eqn.loc,
    };
    let mut unknown = eqn.clone();
    for (v, &k) in unknown.outputs.iter_mut().zip(&pe.out_known) {
        if k {
            *v = Var::new(v.aval().clone());
        }
    }
    Ok(Some((known, unknown)))
}

fn count(mask: &[bool]) -> usize {
    mask.iter().filter(|b| **b).count()
}

/// A copy of `f` with fresh variables.
fn refresh(f: &Function) -> Result<Function> {
    let mut b = Builder::new();
    let invars: Vec<Var> = f
        .invars
        .iter()
        .map(|v| Var::new(v.aval().clone()))
        .collect();
    let args: Vec<Atom> = invars.iter().cloned().map(Atom::Var).collect();
    let outs = inline(&mut b, f, &args)?;
    Ok(b.finish(invars, outs))
}

/// Transposes `f`, which must be linear in the inputs marked `linear`.
///
/// The result takes the other inputs of `f`, then a cotangent for each
/// output, and returns the cotangents of the linear inputs (zeros where they
/// do not depend on the outputs).
///
/// # Errors
///
/// Returns an error if an equation that the linear inputs reach has no
/// transpose rule (it is not linear).
pub fn transpose(f: &Function, linear: &[bool]) -> Result<Function> {
    if linear.len() != f.invars.len() {
        return Err(Error::Malformed(String::from(
            "transpose: the mask does not match the inputs",
        )));
    }
    let f = flatten_jits(f)?;
    let mut b = Builder::new();
    let mut env: HashMap<u64, Atom> = HashMap::new();
    let mut lin: HashSet<u64> = HashSet::new();
    let mut invars = Vec::new();
    for (v, value) in &f.constvars {
        let a = b.constant(value.clone());
        env.insert(v.id(), a);
    }
    for (v, &l) in f.invars.iter().zip(linear) {
        if l {
            lin.insert(v.id());
        } else {
            let nv = Var::new(v.aval().clone());
            env.insert(v.id(), Atom::Var(nv.clone()));
            invars.push(nv);
        }
    }
    let ct_vars: Vec<Var> = f.outvars.iter().map(|a| Var::new(a.aval())).collect();
    invars.extend(ct_vars.iter().cloned());

    // Forward: the non-linear equations, which compute constants of the
    // linear ones.
    let is_lin = |lin: &HashSet<u64>, a: &Atom| matches!(a, Atom::Var(v) if lin.contains(&v.id()));
    let mut linear_eqns = Vec::new();
    for eqn in &f.eqns {
        if eqn.inputs.iter().any(|a| is_lin(&lin, a)) {
            for v in &eqn.outputs {
                lin.insert(v.id());
            }
            linear_eqns.push(eqn);
        } else {
            let inputs: Vec<Atom> = eqn
                .inputs
                .iter()
                .map(|a| read(&env, a))
                .collect::<Result<_>>()?;
            b.loc = eqn.loc;
            let outs = b.bind(eqn.prim, &inputs, eqn.params.clone())?;
            for (v, o) in eqn.outputs.iter().zip(outs) {
                env.insert(v.id(), o);
            }
        }
    }

    // Backward: cotangents, accumulated per variable.
    let mut ct: HashMap<u64, Atom> = HashMap::new();
    for (a, c) in f.outvars.iter().zip(&ct_vars) {
        if let Atom::Var(v) = a
            && lin.contains(&v.id())
        {
            let prev = ct.remove(&v.id());
            if let Some(sum) = add_tangents(&mut b, prev, Some(Atom::Var(c.clone())))? {
                ct.insert(v.id(), sum);
            }
        }
    }
    for eqn in linear_eqns.into_iter().rev() {
        let cts_out: Vec<Tangent> = eqn.outputs.iter().map(|v| ct.remove(&v.id())).collect();
        if cts_out.iter().all(Option::is_none) {
            continue;
        }
        let inputs: Vec<TransposeInput> = eqn
            .inputs
            .iter()
            .map(|a| {
                if is_lin(&lin, a) {
                    Ok(TransposeInput::Linear(a.aval()))
                } else {
                    read(&env, a).map(TransposeInput::Const)
                }
            })
            .collect::<Result<_>>()?;
        b.loc = eqn.loc;
        let cts_in = eqn.prim.transpose(&mut b, &cts_out, &inputs, &eqn.params)?;
        if cts_in.len() != eqn.inputs.len() {
            return Err(Error::Malformed(format!(
                "the transpose rule of {} returned {} cotangents, expected {}",
                eqn.prim.name(),
                cts_in.len(),
                eqn.inputs.len()
            )));
        }
        for (a, c) in eqn.inputs.iter().zip(cts_in) {
            if let (Atom::Var(v), Some(c)) = (a, c)
                && lin.contains(&v.id())
            {
                let prev = ct.remove(&v.id());
                if let Some(sum) = add_tangents(&mut b, prev, Some(c))? {
                    ct.insert(v.id(), sum);
                }
            }
        }
    }
    let mut outvars = Vec::new();
    for (v, &l) in f.invars.iter().zip(linear) {
        if l {
            outvars.push(match ct.remove(&v.id()) {
                Some(c) => c,
                None => zeros(&mut b, v.aval())?,
            });
        }
    }
    Ok(b.finish(invars, outvars))
}

/// The two halves of reverse-mode differentiation, from [`vjp`].
#[derive(Clone, Debug)]
pub struct Vjp {
    /// Takes the inputs of `f` and returns its outputs, then the residuals.
    pub forward: Function,
    /// Takes the residuals, then a cotangent for each differentiable output
    /// of `f`, and returns the cotangents of the inputs marked `wrt`.
    pub backward: Function,
    /// The number of residuals.
    pub num_residuals: usize,
    /// Which outputs of `f` are differentiable (have a cotangent input).
    pub differentiable_outputs: Vec<bool>,
}

/// Linearizes `f` and transposes it: reverse-mode differentiation with
/// respect to the inputs marked `wrt` (which must be floats).
///
/// # Errors
///
/// Returns an error if a primitive has no JVP or transpose rule, or if a
/// `wrt` input is not a float.
pub fn vjp(f: &Function, wrt: &[bool]) -> Result<Vjp> {
    let n = f.invars.len();
    let differentiable_outputs: Vec<bool> = f
        .outvars
        .iter()
        .map(|a| is_differentiable(&a.aval()))
        .collect();
    let (g, out_nonzero) = jvp(f, wrt, &differentiable_outputs)?;
    let num_tangents = wrt.iter().filter(|w| **w).count();
    let num_outs = f.outvars.len();
    // Known: the primal inputs; unknown: the tangents. The tangent outputs
    // are made unknown, so that the linear part returns all of them.
    let known_in: Vec<bool> = (0..n + num_tangents).map(|i| i < n).collect();
    let instantiate: Vec<bool> = (0..num_outs + out_nonzero.iter().filter(|b| **b).count())
        .map(|i| i >= num_outs)
        .collect();
    let pe = partial_eval(&g, &known_in, &instantiate)?;
    if pe.out_known[..num_outs].iter().any(|k| !k) {
        return Err(Error::Malformed(String::from(
            "vjp: an output of the function depends on the tangents",
        )));
    }
    let linear: Vec<bool> = (0..pe.num_residuals + num_tangents)
        .map(|i| i >= pe.num_residuals)
        .collect();
    let backward = transpose(&pe.unknown, &linear)?;
    Ok(Vjp {
        forward: pe.known,
        backward,
        num_residuals: pe.num_residuals,
        differentiable_outputs,
    })
}

/// A function that returns the outputs of `f` and the gradient of its first
/// output (a float scalar, the loss) with respect to the inputs marked
/// `wrt`: `value_and_grad`. The other outputs are auxiliary values, as with
/// JAX's `has_aux`, and are not differentiated.
///
/// # Errors
///
/// Returns an error if the first output of `f` is not a float scalar, or as
/// [`vjp`].
pub fn value_and_grad(f: &Function, wrt: &[bool]) -> Result<Function> {
    let Some(loss) = f.outvars.first() else {
        return Err(Error::Malformed(String::from(
            "grad needs an output to differentiate",
        )));
    };
    let out_aval = loss.aval();
    // As in JAX, the loss must be real (`holomorphic` is not supported).
    if !out_aval.dtype.is_float() || out_aval.shape.rank() != 0 {
        return Err(Error::Malformed(format!(
            "grad needs a float scalar output, got {out_aval}"
        )));
    }
    let v = vjp(f, wrt)?;
    let mut b = Builder::new();
    let invars: Vec<Var> = f
        .invars
        .iter()
        .map(|x| Var::new(x.aval().clone()))
        .collect();
    let args: Vec<Atom> = invars.iter().cloned().map(Atom::Var).collect();
    let fwd = inline(&mut b, &v.forward, &args)?;
    let (outs, res) = fwd.split_at(f.outvars.len());
    let mut back_args: Vec<Atom> = res.to_vec();
    back_args.push(full(&mut b, &out_aval, Value::Int(1))?);
    for (a, &d) in f.outvars.iter().zip(&v.differentiable_outputs).skip(1) {
        if d {
            back_args.push(zeros(&mut b, &a.aval())?);
        }
    }
    let grads = inline(&mut b, &v.backward, &back_args)?;
    let mut outvars = outs.to_vec();
    outvars.extend(grads);
    Ok(b.finish(invars, outvars))
}
