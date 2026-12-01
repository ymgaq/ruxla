//! Differentiation rules of the control-flow primitives, following JAX's
//! (`jax._src.lax.control_flow`). Partial evaluation of `cond` and `scan`
//! lives with the driver in `ruxla-transforms`.

use std::sync::Arc;

use ruxla_ir::ad::{AdCx, Tangent, TransposeInput};
use ruxla_ir::{AVal, Atom, Error, Function, Params, Result, Var};

use crate::ad::{bind1, instantiate, zeros};
use crate::control::{COND, JIT, SCAN};
use crate::elementwise::ADD;
use crate::util::wrong_params;

fn nonzero(tangents: &[Tangent]) -> Vec<bool> {
    tangents.iter().map(Option::is_some).collect()
}

fn present(tangents: &[Tangent]) -> impl Iterator<Item = Atom> + '_ {
    tangents.iter().flatten().cloned()
}

/// Splits the outputs of a primitive applied to a JVP function: the first
/// `n` are the primal outputs, then come the tangents of the outputs marked
/// `out_nz`.
fn split_jvp_outputs(mut outs: Vec<Atom>, n: usize, out_nz: &[bool]) -> (Vec<Atom>, Vec<Tangent>) {
    let mut tangents = outs.split_off(n).into_iter();
    let ts = out_nz
        .iter()
        .map(|&nz| if nz { tangents.next() } else { None })
        .collect();
    (outs, ts)
}

/// Reorders the inputs or outputs of a function: `groups` are ranges of the
/// current order, listed in the new order.
fn reorder<T: Clone>(xs: &[T], groups: &[std::ops::Range<usize>]) -> Vec<T> {
    groups
        .iter()
        .flat_map(|r| xs[r.clone()].iter().cloned())
        .collect()
}

/// The ranges of consecutive groups with the lengths of `lens`.
fn ranges(lens: &[usize]) -> Vec<std::ops::Range<usize>> {
    let mut start = 0;
    lens.iter()
        .map(|&n| {
            start += n;
            start - n..start
        })
        .collect()
}

fn count(mask: &[bool]) -> usize {
    mask.iter().filter(|b| **b).count()
}

/// The JVP of `cond`: the JVPs of the branches, with the tangents of the
/// outputs that any branch makes nonzero.
pub(crate) fn cond_jvp(
    cx: &mut dyn AdCx,
    primals: &[Atom],
    tangents: &[Tangent],
    params: &Params,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let Params::Cond { branches } = params else {
        return Err(wrong_params("cond"));
    };
    let nz = nonzero(&tangents[1..]);
    let n_out = branches[0].outvars.len();
    let mut out_nz = vec![false; n_out];
    for b in branches {
        let (_, o) = cx.jvp_function(b, &nz, &vec![false; n_out])?;
        for (a, o) in out_nz.iter_mut().zip(o) {
            *a |= o;
        }
    }
    let new = branches
        .iter()
        .map(|b| Ok(Arc::new(cx.jvp_function(b, &nz, &out_nz)?.0)))
        .collect::<Result<_>>()?;
    let mut inputs = primals.to_vec();
    inputs.extend(present(&tangents[1..]));
    let outs = cx.bind(COND, &inputs, Params::Cond { branches: new })?;
    Ok(split_jvp_outputs(outs, n_out, &out_nz))
}

/// The transpose of `cond`: the transposes of the branches.
pub(crate) fn cond_transpose(
    cx: &mut dyn AdCx,
    cotangents: &[Tangent],
    inputs: &[TransposeInput],
    params: &Params,
) -> Result<Vec<Tangent>> {
    let Params::Cond { branches } = params else {
        return Err(wrong_params("cond"));
    };
    let ops = &inputs[1..];
    if inputs[0].is_linear() {
        return Err(Error::Malformed(String::from(
            "cond: the index of a transposed cond is linear",
        )));
    }
    if cotangents.iter().all(Option::is_none) {
        return Ok(vec![None; inputs.len()]);
    }
    let linear: Vec<bool> = ops.iter().map(TransposeInput::is_linear).collect();
    let transposed = branches
        .iter()
        .map(|b| Ok(Arc::new(cx.transpose_function(b, &linear)?)))
        .collect::<Result<_>>()?;
    let mut args = vec![inputs[0].constant().clone()];
    args.extend(
        ops.iter()
            .filter(|x| !x.is_linear())
            .map(|x| x.constant().clone()),
    );
    for (ct, aval) in cotangents.iter().zip(branches[0].out_avals()) {
        args.push(instantiate(cx, ct, &aval)?);
    }
    let mut cts = cx
        .bind(
            COND,
            &args,
            Params::Cond {
                branches: transposed,
            },
        )?
        .into_iter();
    let mut result = vec![None];
    result.extend(linear.iter().map(|&l| if l { cts.next() } else { None }));
    Ok(result)
}

/// The JVP of `scan`: a scan of the JVP of the body, whose carried tangents
/// are found by iterating to a fixed point (JAX's `_scan_jvp`).
pub(crate) fn scan_jvp(
    cx: &mut dyn AdCx,
    primals: &[Atom],
    tangents: &[Tangent],
    params: &Params,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let Params::Scan {
        body,
        length,
        reverse,
        num_consts: nc,
        num_carry: nk,
    } = params
    else {
        return Err(wrong_params("scan"));
    };
    let (nc, nk) = (*nc, *nk);
    let nx = primals.len() - nc - nk;
    let ny = body.outvars.len() - nk;
    let nz = nonzero(tangents);
    let mut carry_nz = nz[nc..nc + nk].to_vec();
    let (g, out_nz) = loop {
        let mut mask = nz[..nc].to_vec();
        mask.extend(&carry_nz);
        mask.extend(&nz[nc + nk..]);
        let mut inst = carry_nz.clone();
        inst.extend(vec![false; ny]);
        let (g, out_nz) = cx.jvp_function(body, &mask, &inst)?;
        let next: Vec<bool> = carry_nz
            .iter()
            .zip(&out_nz)
            .map(|(a, b)| *a || *b)
            .collect();
        if next == carry_nz {
            break (g, out_nz);
        }
        carry_nz = next;
    };
    // The JVP of the body takes [consts, carry, xs, tangents of each] and
    // returns [carry, ys, tangents of each]; scan needs each tangent next to
    // its primal.
    let (tc, tk, tx) = (count(&nz[..nc]), count(&carry_nz), count(&nz[nc + nk..]));
    let ty = count(&out_nz[nk..]);
    let r = ranges(&[nc, nk, nx, tc, tk, tx]);
    let invars = reorder(
        &g.invars,
        &[
            r[0].clone(),
            r[3].clone(),
            r[1].clone(),
            r[4].clone(),
            r[2].clone(),
            r[5].clone(),
        ],
    );
    let r = ranges(&[nk, ny, tk, ty]);
    let outvars = reorder(
        &g.outvars,
        &[r[0].clone(), r[2].clone(), r[1].clone(), r[3].clone()],
    );
    let g = Function {
        invars,
        outvars,
        ..g
    };
    let mut inputs = primals[..nc].to_vec();
    inputs.extend(present(&tangents[..nc]));
    inputs.extend_from_slice(&primals[nc..nc + nk]);
    for (i, &knz) in carry_nz.iter().enumerate() {
        if knz {
            let p = &primals[nc + i];
            inputs.push(instantiate(cx, &tangents[nc + i], &p.aval())?);
        }
    }
    inputs.extend_from_slice(&primals[nc + nk..]);
    inputs.extend(present(&tangents[nc + nk..]));
    let outs = cx.bind(
        SCAN,
        &inputs,
        Params::Scan {
            body: Arc::new(g),
            length: *length,
            reverse: *reverse,
            num_consts: nc + tc,
            num_carry: nk + tk,
        },
    )?;
    let r = ranges(&[nk, tk, ny, ty]);
    let mut primal_outs = outs[r[0].clone()].to_vec();
    primal_outs.extend_from_slice(&outs[r[2].clone()]);
    let mut tks = outs[r[1].clone()].iter().cloned();
    let mut tys = outs[r[3].clone()].iter().cloned();
    let mut touts: Vec<Tangent> = carry_nz
        .iter()
        .map(|&nz| if nz { tks.next() } else { None })
        .collect();
    touts.extend(
        out_nz[nk..]
            .iter()
            .map(|&nz| if nz { tys.next() } else { None }),
    );
    Ok((primal_outs, touts))
}

/// The transpose of `scan` (JAX's `_scan_transpose`): a scan in the other
/// direction that carries the cotangents of the carry and accumulates
/// those of the linear constants.
pub(crate) fn scan_transpose(
    cx: &mut dyn AdCx,
    cotangents: &[Tangent],
    inputs: &[TransposeInput],
    params: &Params,
) -> Result<Vec<Tangent>> {
    let Params::Scan {
        body,
        length,
        reverse,
        num_consts: nc,
        num_carry: nk,
    } = params
    else {
        return Err(wrong_params("scan"));
    };
    let (nc, nk, length) = (*nc, *nk, *length);
    if cotangents.iter().all(Option::is_none) {
        return Ok(vec![None; inputs.len()]);
    }
    let consts = &inputs[..nc];
    let carry = &inputs[nc..nc + nk];
    let xs = &inputs[nc + nk..];
    // The body is linear in the carry even where the initial value is a
    // constant (such as instantiated zero tangents); as JAX does, such
    // inputs get no cotangent.
    let mut linear: Vec<bool> = inputs.iter().map(TransposeInput::is_linear).collect();
    linear[nc..nc + nk].fill(true);

    let tb = Arc::new(cx.transpose_function(body, &linear)?);
    let res_consts: Vec<Atom> = consts
        .iter()
        .filter(|x| !x.is_linear())
        .map(|x| x.constant().clone())
        .collect();
    let res_xs: Vec<Atom> = xs
        .iter()
        .filter(|x| !x.is_linear())
        .map(|x| x.constant().clone())
        .collect();
    let b_avals: Vec<AVal> = consts
        .iter()
        .filter(|x| x.is_linear())
        .map(TransposeInput::aval)
        .collect();
    let carry_avals: Vec<AVal> = carry.iter().map(TransposeInput::aval).collect();
    let body_out = body.out_avals();
    let y_avals = &body_out[nk..];
    let slice = |a: AVal| AVal::new(a.shape[1..].to_vec(), a.dtype);
    let res_x_avals: Vec<AVal> = res_xs.iter().map(|x| slice(x.aval())).collect();
    let (nr, nb, nrx) = (res_consts.len(), b_avals.len(), res_xs.len());

    // The body: [res consts, ct of b (accumulated), ct of carry, res xs,
    // ct of ys] -> [ct of b, ct of carry, ct of linear xs].
    let mut in_avals: Vec<AVal> = res_consts.iter().map(Atom::aval).collect();
    in_avals.extend(b_avals.iter().cloned());
    in_avals.extend(carry_avals.iter().cloned());
    in_avals.extend(res_x_avals);
    in_avals.extend(y_avals.iter().cloned());
    let mut build = |cx: &mut dyn AdCx, a: &[Atom]| -> Result<Vec<Atom>> {
        let r = ranges(&[nr, nb, nk, nrx, y_avals.len()]);
        let args = reorder(a, &[r[0].clone(), r[3].clone(), r[2].clone(), r[4].clone()]);
        let outs = cx.bind(
            JIT,
            &args,
            Params::Jit {
                name: String::from("scan_transpose"),
                body: tb.clone(),
            },
        )?;
        let mut result = Vec::with_capacity(outs.len());
        for (acc, ct) in a[r[1].clone()].iter().zip(&outs[..nb]) {
            result.push(bind1(cx, ADD, &[acc.clone(), ct.clone()], Params::None)?);
        }
        result.extend_from_slice(&outs[nb..]);
        Ok(result)
    };
    let tbody = cx.build_function(&in_avals, &mut build)?;
    let mut args = res_consts;
    for a in &b_avals {
        args.push(zeros(cx, a)?);
    }
    for (ct, a) in cotangents[..nk].iter().zip(&carry_avals) {
        args.push(instantiate(cx, ct, a)?);
    }
    args.extend(res_xs);
    for (ct, a) in cotangents[nk..].iter().zip(y_avals) {
        let mut shape = vec![length];
        shape.extend_from_slice(&a.shape);
        args.push(instantiate(cx, ct, &AVal::new(shape, a.dtype))?);
    }
    let outs = cx.bind(
        SCAN,
        &args,
        Params::Scan {
            body: Arc::new(tbody),
            length,
            reverse: !reverse,
            num_consts: nr,
            num_carry: nb + nk,
        },
    )?;
    let mut b_cts = outs[..nb].iter().cloned();
    let mut carry_cts = outs[nb..nb + nk].iter().cloned();
    let mut x_cts = outs[nb + nk..].iter().cloned();
    let mut result: Vec<Tangent> = consts
        .iter()
        .map(|x| if x.is_linear() { b_cts.next() } else { None })
        .collect();
    result.extend(
        carry
            .iter()
            .map(|x| carry_cts.next().filter(|_| x.is_linear())),
    );
    result.extend(
        xs.iter()
            .map(|x| if x.is_linear() { x_cts.next() } else { None }),
    );
    Ok(result)
}

/// The JVP of `while`: a loop over the JVP of the body (JAX's
/// `_while_loop_jvp`). The predicate ignores the tangents.
pub(crate) fn while_jvp(
    cx: &mut dyn AdCx,
    primals: &[Atom],
    tangents: &[Tangent],
    params: &Params,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let Params::While {
        cond,
        body,
        cond_nconsts: cn,
        body_nconsts: bn,
    } = params
    else {
        return Err(wrong_params("while"));
    };
    let (cn, bn) = (*cn, *bn);
    let nk = primals.len() - cn - bn;
    let nz = nonzero(tangents);
    let bc_nz = &nz[cn..cn + bn];
    let mut carry_nz = nz[cn + bn..].to_vec();
    let (g, _) = loop {
        let mut mask = bc_nz.to_vec();
        mask.extend(&carry_nz);
        let (g, out_nz) = cx.jvp_function(body, &mask, &carry_nz)?;
        let next: Vec<bool> = carry_nz
            .iter()
            .zip(&out_nz)
            .map(|(a, b)| *a || *b)
            .collect();
        if next == carry_nz {
            break (g, out_nz);
        }
        carry_nz = next;
    };
    let (tb, tk) = (count(bc_nz), count(&carry_nz));
    // [body consts, carry, their tangents] -> [consts, tangents, carry,
    // tangents].
    let r = ranges(&[bn, nk, tb, tk]);
    let invars = reorder(
        &g.invars,
        &[r[0].clone(), r[2].clone(), r[1].clone(), r[3].clone()],
    );
    let g = Function { invars, ..g };
    let mut c = (**cond).clone();
    for (i, &knz) in carry_nz.iter().enumerate() {
        if knz {
            c.invars.push(Var::new(primals[cn + bn + i].aval()));
        }
    }
    let mut inputs = primals[..cn + bn].to_vec();
    inputs.extend(present(&tangents[cn..cn + bn]));
    inputs.extend_from_slice(&primals[cn + bn..]);
    for (i, &knz) in carry_nz.iter().enumerate() {
        if knz {
            let p = &primals[cn + bn + i];
            inputs.push(instantiate(cx, &tangents[cn + bn + i], &p.aval())?);
        }
    }
    let outs = cx.bind(
        crate::control::WHILE,
        &inputs,
        Params::While {
            cond: Arc::new(c),
            body: Arc::new(g),
            cond_nconsts: cn,
            body_nconsts: bn + tb,
        },
    )?;
    Ok(split_jvp_outputs(outs, nk, &carry_nz))
}

/// `while` has no transpose: JAX does not differentiate `while_loop` in
/// reverse mode either, since the number of iterations is not known.
pub(crate) fn while_transpose() -> Result<Vec<Tangent>> {
    Err(Error::unsupported(
        "while",
        "reverse-mode differentiation of a while loop (use scan, whose length is known)",
    ))
}
