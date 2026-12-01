//! Higher-order primitives, which contain functions.

use std::sync::Arc;

use ruxla_ir::ad::{AdCx, Tangent, TransposeInput};
use ruxla_ir::batching::{BatchCx, Batched, inline};
use ruxla_ir::lowering::{HloValue, LowerCx, Region, i64_array};
use ruxla_ir::{
    AVal, Atom, DType, Error, EvalCx, Function, HostArray, Params, Prim, Primitive, Result, Shape,
    Value,
};
use ruxla_kernels::{Buffer, with_buffer};

use crate::batching;
use crate::control_ad as cad;
use crate::util::{indices, wrong_params};

/// Pairs the outputs of a batched primitive with their batch dimensions:
/// `bdim` for those that are batched.
fn with_bdims(outs: Vec<Atom>, batched: &[bool], bdim: usize) -> Vec<Batched> {
    outs.into_iter()
        .zip(batched)
        .map(|(a, &b)| Batched {
            atom: a,
            bdim: b.then_some(bdim),
        })
        .collect()
}

fn check_avals(prim: &'static str, what: &str, actual: &[AVal], expected: &[AVal]) -> Result<()> {
    if actual == expected {
        Ok(())
    } else {
        Err(Error::type_error(
            prim,
            format!("{what}: got {actual:?}, expected {expected:?}"),
        ))
    }
}

/// Lowers `f` as a function of the module and emits a call to it.
pub(crate) fn call(
    cx: &mut dyn LowerCx,
    f: &Function,
    hint: &str,
    args: &[HloValue],
) -> Result<Vec<HloValue>> {
    let symbol = cx.function(f, hint)?;
    Ok(cx.op(
        "func.call",
        args,
        &format!("callee = @{symbol}"),
        &f.out_avals(),
    ))
}

/// `jit`.
#[derive(Debug)]
pub(crate) struct Jit;
/// Calls a function compiled as a unit ([`Params::Jit`]).
pub static JIT: Prim = Prim::new(&Jit);

impl Primitive for Jit {
    fn name(&self) -> &'static str {
        "jit"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        let Params::Jit { body, .. } = params else {
            return Err(wrong_params(self.name()));
        };
        check_avals(self.name(), "arguments", inputs, &body.in_avals())?;
        Ok(body.out_avals())
    }
    fn eval(
        &self,
        cx: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::Jit { body, .. } = params else {
            return Err(wrong_params(self.name()));
        };
        cx.eval_function(body, inputs)
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::Jit { name, body } = params else {
            return Err(wrong_params(self.name()));
        };
        let in_axes: Vec<Option<usize>> = inputs.iter().map(|x| x.bdim).collect();
        let force = vec![None; body.outvars.len()];
        let (body, batched) = cx.batch_function(body, &in_axes, &force)?;
        let atoms: Vec<Atom> = inputs.iter().map(|x| x.atom.clone()).collect();
        let outs = cx.bind(
            JIT,
            &atoms,
            Params::Jit {
                name: name.clone(),
                body: Arc::new(body),
            },
        )?;
        Ok(with_bdims(outs, &batched, 0))
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::Jit { body, name } = params else {
            return Err(wrong_params(self.name()));
        };
        let symbol = cx.function(body, name)?;
        let attrs = format!("callee = @{symbol}");
        Ok(cx.op("func.call", inputs, &attrs, outputs))
    }
}

/// `cond`.
#[derive(Debug)]
pub(crate) struct Cond;
/// Calls the branch chosen by an `i32` index, passing the other operands
/// ([`Params::Cond`]). An index out of range calls the last branch, as
/// `stablehlo.case` does.
pub static COND: Prim = Prim::new(&Cond);

impl Primitive for Cond {
    fn name(&self) -> &'static str {
        "cond"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        let name = self.name();
        let Params::Cond { branches } = params else {
            return Err(wrong_params(name));
        };
        let Some((index, ops)) = inputs.split_first() else {
            return Err(Error::type_error(name, "expected an index"));
        };
        if *index != AVal::scalar(DType::I32) {
            return Err(Error::type_error(
                name,
                format!("the index must be an i32 scalar, got {index}"),
            ));
        }
        let Some(first) = branches.first() else {
            return Err(Error::type_error(name, "expected a branch"));
        };
        let outs = first.out_avals();
        for b in branches {
            check_avals(name, "branch inputs", ops, &b.in_avals())?;
            check_avals(name, "branch outputs", &b.out_avals(), &outs)?;
        }
        Ok(outs)
    }
    fn eval(
        &self,
        cx: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::Cond { branches } = params else {
            return Err(wrong_params(self.name()));
        };
        let n = branches.len();
        let i = usize::try_from(indices(&inputs[0])[0])
            .ok()
            .filter(|&i| i < n)
            .unwrap_or(n - 1);
        cx.eval_function(&branches[i], &inputs[1..])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::Cond { branches } = params else {
            return Err(wrong_params(self.name()));
        };
        let (index, operands) = (&inputs[0], &inputs[1..]);
        let nout = branches.first().map_or(0, |b| b.outvars.len());
        if index.bdim.is_none() {
            // Batch every branch, then again so that all branches batch the
            // same outputs.
            let in_axes: Vec<Option<usize>> = operands.iter().map(|x| x.bdim).collect();
            let mut batched = vec![false; nout];
            for b in branches {
                let (_, out) = cx.batch_function(b, &in_axes, &vec![None; nout])?;
                batched.iter_mut().zip(out).for_each(|(x, o)| *x |= o);
            }
            let force: Vec<Option<bool>> = batched.iter().map(|&b| Some(b)).collect();
            let branches = branches
                .iter()
                .map(|b| Ok(Arc::new(cx.batch_function(b, &in_axes, &force)?.0)))
                .collect::<Result<Vec<_>>>()?;
            let atoms: Vec<Atom> = inputs.iter().map(|x| x.atom.clone()).collect();
            let outs = cx.bind(COND, &atoms, Params::Cond { branches })?;
            return Ok(with_bdims(outs, &batched, 0));
        }
        // An index that differs between examples: compute every branch and
        // select the results, as JAX does.
        let index = batching::bdim_at_front(cx, index)?;
        // `cond` calls the last branch for an index out of range (negative
        // ones too), but `select_n` takes the first case for negative
        // indices. Reinterpreted as `u32`, negative indices are large, so
        // clamping them picks the last case. (JAX's `switch` clamps the index
        // before `cond`, so its batching rule does not need this.)
        let last = u32::try_from(branches.len().saturating_sub(1))
            .map_err(|_| Error::unsupported(self.name(), "too many branches"))?;
        let unsigned = batching::bind1(
            cx,
            crate::elementwise::BITCAST_CONVERT_TYPE,
            &[index],
            Params::Convert {
                new_dtype: DType::U32,
            },
        )?;
        let clamped = batching::bind1(
            cx,
            crate::elementwise::CLAMP,
            &[
                batching::literal(DType::U32, Value::UInt(0)),
                unsigned,
                batching::literal(DType::U32, Value::UInt(u64::from(last))),
            ],
            Params::None,
        )?;
        let index = batching::bind1(
            cx,
            crate::elementwise::BITCAST_CONVERT_TYPE,
            &[clamped],
            Params::Convert {
                new_dtype: DType::I32,
            },
        )?;
        let ops = operands
            .iter()
            .map(|x| batching::bdim_at_front(cx, x))
            .collect::<Result<Vec<_>>>()?;
        let in_axes = vec![Some(0); ops.len()];
        let force = vec![Some(true); nout];
        let mut results = Vec::new();
        for b in branches {
            let (f, _) = cx.batch_function(b, &in_axes, &force)?;
            results.push(inline(cx, &f, &ops)?);
        }
        let mut outs = Vec::new();
        for i in 0..nout {
            let example: Shape = results[0][i].aval().shape.dims()[1..].to_vec().into();
            let which = batching::broadcast_example_scalar(cx, &index, &example)?;
            let mut atoms = vec![which];
            atoms.extend(results.iter().map(|r| r[i].clone()));
            let out = batching::bind1(cx, crate::elementwise::SELECT_N, &atoms, Params::None)?;
            outs.push(Batched::mapped(out, 0));
        }
        Ok(outs)
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        cad::cond_jvp(cx, primals, tangents, params)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        cad::cond_transpose(cx, cotangents, inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::Cond { branches } = params else {
            return Err(wrong_params(self.name()));
        };
        let operands = &inputs[1..];
        let mut bodies: Vec<_> = branches
            .iter()
            .map(|b| move |cx: &mut dyn LowerCx, _: &[HloValue]| call(cx, b, "branch", operands))
            .collect();
        let mut regions: Vec<Region<'_>> = bodies
            .iter_mut()
            .map(|body| Region {
                args: Vec::new(),
                body,
            })
            .collect();
        cx.op_with_regions("stablehlo.case", &inputs[..1], "", &mut regions, outputs)
    }
}

/// `while`.
#[derive(Debug)]
pub(crate) struct While;
/// Repeats the body while the predicate holds ([`Params::While`]).
pub static WHILE: Prim = Prim::new(&While);

impl Primitive for While {
    fn name(&self) -> &'static str {
        "while"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        let name = self.name();
        let Params::While {
            cond,
            body,
            cond_nconsts: nc,
            body_nconsts: nb,
        } = params
        else {
            return Err(wrong_params(name));
        };
        if inputs.len() < nc + nb {
            return Err(Error::type_error(
                name,
                "too few operands for the constants",
            ));
        }
        let carry = &inputs[nc + nb..];
        let cond_in: Vec<AVal> = inputs[..*nc].iter().chain(carry).cloned().collect();
        let body_in: Vec<AVal> = inputs[*nc..nc + nb].iter().chain(carry).cloned().collect();
        check_avals(name, "predicate inputs", &cond_in, &cond.in_avals())?;
        check_avals(
            name,
            "predicate output",
            &cond.out_avals(),
            &[AVal::scalar(DType::Bool)],
        )?;
        check_avals(name, "body inputs", &body_in, &body.in_avals())?;
        check_avals(name, "body outputs", &body.out_avals(), carry)?;
        Ok(carry.to_vec())
    }
    fn eval(
        &self,
        cx: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::While {
            cond,
            body,
            cond_nconsts: nc,
            body_nconsts: nb,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let (cc, bc) = (&inputs[..*nc], &inputs[*nc..nc + nb]);
        let mut carry = inputs[nc + nb..].to_vec();
        loop {
            let args: Vec<HostArray> = cc.iter().chain(&carry).cloned().collect();
            if !cx.eval_function(cond, &args)?[0].as_slice::<bool>()?[0] {
                return Ok(carry);
            }
            let args: Vec<HostArray> = bc.iter().chain(&carry).cloned().collect();
            carry = cx.eval_function(body, &args)?;
        }
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::While {
            cond,
            body,
            cond_nconsts: nc,
            body_nconsts: nb,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let (nc, nb) = (*nc, *nb);
        let axes = |xs: &[Batched]| xs.iter().map(|x| x.bdim).collect::<Vec<_>>();
        let (cc, bc, init) = (&inputs[..nc], &inputs[nc..nc + nb], &inputs[nc + nb..]);
        let k = init.len();
        let carry_axes =
            |batched: &[bool]| batched.iter().map(|&b| b.then_some(0)).collect::<Vec<_>>();

        // The carries that are batched: those batched initially, and those
        // that the body makes batched, until nothing changes.
        let mut batched: Vec<bool> = init.iter().map(|x| x.bdim.is_some()).collect();
        loop {
            let in_axes = [axes(bc), carry_axes(&batched)].concat();
            let (_, out) = cx.batch_function(body, &in_axes, &vec![None; k])?;
            let next: Vec<bool> = batched.iter().zip(&out).map(|(&a, &b)| a || b).collect();
            if next == batched {
                break;
            }
            batched = next;
        }
        let cond_axes = [axes(cc), carry_axes(&batched)].concat();
        let (_, pred) = cx.batch_function(cond, &cond_axes, &[None])?;

        if !pred[0] {
            let force: Vec<Option<bool>> = batched.iter().map(|&b| Some(b)).collect();
            let (cond_f, _) = cx.batch_function(cond, &cond_axes, &[Some(false)])?;
            let body_axes = [axes(bc), carry_axes(&batched)].concat();
            let (body_f, _) = cx.batch_function(body, &body_axes, &force)?;
            let mut atoms: Vec<Atom> = inputs[..nc + nb].iter().map(|x| x.atom.clone()).collect();
            for (x, &b) in init.iter().zip(&batched) {
                atoms.push(if b {
                    batching::bdim_at_front(cx, x)?
                } else {
                    x.atom.clone()
                });
            }
            let outs = cx.bind(
                WHILE,
                &atoms,
                Params::While {
                    cond: Arc::new(cond_f),
                    body: Arc::new(body_f),
                    cond_nconsts: nc,
                    body_nconsts: nb,
                },
            )?;
            return Ok(with_bdims(outs, &batched, 0));
        }

        // A predicate that differs between examples: every carry is batched,
        // the loop runs while any example's predicate holds, and examples
        // whose predicate fails keep their carry, as in JAX.
        let all = vec![true; k];
        let cond_axes = [axes(cc), carry_axes(&all)].concat();
        let (cond_f, _) = cx.batch_function(cond, &cond_axes, &[Some(true)])?;
        let body_axes = [axes(bc), carry_axes(&all)].concat();
        let (body_f, _) = cx.batch_function(body, &body_axes, &vec![Some(true); k])?;
        let any_cond = cx.build_function(&cond_f.in_avals(), &mut |cx, args| {
            let pred = inline(cx, &cond_f, args)?.remove(0);
            Ok(vec![batching::bind1(
                cx,
                crate::indexing::REDUCE_MAX,
                &[pred],
                Params::Reduce { axes: vec![0] },
            )?])
        })?;
        let cond_in = cond_f.in_avals();
        let body_in = body_f.in_avals();
        let mut new_in: Vec<AVal> = cond_in[..nc].to_vec();
        new_in.extend(body_in.iter().cloned());
        let select_body = cx.build_function(&new_in, &mut |cx, args| {
            let (c, rest) = args.split_at(nc);
            let (b, carry) = rest.split_at(nb);
            let pred = inline(cx, &cond_f, &[c, carry].concat())?.remove(0);
            let next = inline(cx, &body_f, &[b, carry].concat())?;
            carry
                .iter()
                .zip(next)
                .map(|(old, new)| {
                    let example: Shape = old.aval().shape.dims()[1..].to_vec().into();
                    let which = batching::broadcast_example_scalar(cx, &pred, &example)?;
                    batching::bind1(
                        cx,
                        crate::elementwise::SELECT_N,
                        &[which, old.clone(), new],
                        Params::None,
                    )
                })
                .collect()
        })?;
        let mut atoms: Vec<Atom> = cc.iter().map(|x| x.atom.clone()).collect();
        atoms.extend(inputs[..nc + nb].iter().map(|x| x.atom.clone()));
        for x in init {
            atoms.push(batching::bdim_at_front(cx, x)?);
        }
        let outs = cx.bind(
            WHILE,
            &atoms,
            Params::While {
                cond: Arc::new(any_cond),
                body: Arc::new(select_body),
                cond_nconsts: nc,
                body_nconsts: nc + nb,
            },
        )?;
        Ok(with_bdims(outs, &all, 0))
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        cad::while_jvp(cx, primals, tangents, params)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        let _ = (cx, cotangents, inputs, params);
        cad::while_transpose()
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::While {
            cond,
            body,
            cond_nconsts,
            body_nconsts,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let (nc, nb) = (*cond_nconsts, *body_nconsts);
        // Every operand, constants included, is carried through the loop, so
        // that the regions only refer to their own arguments.
        let avals: Vec<AVal> = inputs.iter().map(|v| v.aval.clone()).collect();
        let mut cond_body = |cx: &mut dyn LowerCx, args: &[HloValue]| {
            let call_args: Vec<HloValue> =
                args[..nc].iter().chain(&args[nc + nb..]).cloned().collect();
            call(cx, cond, "cond", &call_args)
        };
        let mut body_body = |cx: &mut dyn LowerCx, args: &[HloValue]| {
            let next = call(cx, body, "body", &args[nc..])?;
            Ok(args[..nc + nb].iter().cloned().chain(next).collect())
        };
        let mut regions = [
            Region {
                args: avals.clone(),
                body: &mut cond_body,
            },
            Region {
                args: avals.clone(),
                body: &mut body_body,
            },
        ];
        let results = cx.op_with_regions("stablehlo.while", inputs, "", &mut regions, &avals)?;
        debug_assert_eq!(results.len() - nc - nb, outputs.len());
        Ok(results[nc + nb..].to_vec())
    }
}

/// `scan`.
#[derive(Debug)]
pub(crate) struct Scan;
/// A loop over the leading dimension of the scanned inputs ([`Params::Scan`]).
pub static SCAN: Prim = Prim::new(&Scan);

fn drop_leading(a: &AVal) -> AVal {
    AVal::new(a.shape.dims()[1..].to_vec(), a.dtype)
}

fn index_leading(x: &HostArray, i: usize) -> HostArray {
    let inner: usize = x.shape().dims()[1..].iter().product();
    let b = with_buffer!(x.buffer(), |v| Buffer::from_vec(
        v[i * inner..(i + 1) * inner].to_vec()
    ));
    HostArray::from_buffer(b, x.shape().dims()[1..].to_vec())
}

fn stack(xs: &[HostArray], aval: &AVal, n: usize) -> HostArray {
    let mut shape = vec![n];
    shape.extend_from_slice(&aval.shape);
    if xs.is_empty() {
        return HostArray::zeros(shape, aval.dtype);
    }
    let b = with_buffer!(xs[0].buffer(), |first| {
        let mut all = first.clone();
        for x in &xs[1..] {
            all.extend_from_slice(x.as_slice().expect("same types"));
        }
        Buffer::from_vec(all)
    });
    HostArray::from_buffer(b, shape)
}

impl Primitive for Scan {
    fn name(&self) -> &'static str {
        "scan"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        let name = self.name();
        let Params::Scan {
            body,
            length,
            num_consts,
            num_carry,
            ..
        } = params
        else {
            return Err(wrong_params(name));
        };
        if inputs.len() < num_consts + num_carry {
            return Err(Error::type_error(name, "too few operands"));
        }
        let xs = &inputs[num_consts + num_carry..];
        if xs.iter().any(|x| x.shape.first() != Some(length)) {
            return Err(Error::type_error(
                name,
                format!("scanned inputs must have leading dimension {length}"),
            ));
        }
        let mut body_in: Vec<AVal> = inputs[..num_consts + num_carry].to_vec();
        body_in.extend(xs.iter().map(drop_leading));
        check_avals(name, "body inputs", &body_in, &body.in_avals())?;
        let outs = body.out_avals();
        if outs.len() < *num_carry {
            return Err(Error::type_error(name, "the body returns too few values"));
        }
        check_avals(
            name,
            "carry",
            &outs[..*num_carry],
            &inputs[*num_consts..num_consts + num_carry],
        )?;
        let mut result = outs[..*num_carry].to_vec();
        result.extend(outs[*num_carry..].iter().map(|a| {
            let mut s = vec![*length];
            s.extend_from_slice(&a.shape);
            AVal::new(s, a.dtype)
        }));
        Ok(result)
    }
    fn eval(
        &self,
        cx: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::Scan {
            body,
            length,
            reverse,
            num_consts,
            num_carry,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let consts = &inputs[..*num_consts];
        let mut carry = inputs[*num_consts..num_consts + num_carry].to_vec();
        let xs = &inputs[num_consts + num_carry..];
        let out_avals = body.out_avals();
        let mut ys: Vec<Vec<HostArray>> =
            vec![Vec::with_capacity(*length); out_avals.len() - num_carry];
        let order: Vec<usize> = if *reverse {
            (0..*length).rev().collect()
        } else {
            (0..*length).collect()
        };
        for &i in &order {
            let mut args: Vec<HostArray> = consts.to_vec();
            args.extend(carry.iter().cloned());
            args.extend(xs.iter().map(|x| index_leading(x, i)));
            let mut outs = cx.eval_function(body, &args)?;
            let rest = outs.split_off(*num_carry);
            carry = outs;
            for (y, v) in ys.iter_mut().zip(rest) {
                y.push(v);
            }
        }
        if *reverse {
            ys.iter_mut().for_each(|y| y.reverse());
        }
        let mut result = carry;
        result.extend(
            ys.iter()
                .zip(&out_avals[*num_carry..])
                .map(|(y, a)| stack(y, a, *length)),
        );
        Ok(result)
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::Scan {
            body,
            length,
            reverse,
            num_consts,
            num_carry,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let (nconsts, k) = (*num_consts, *num_carry);
        let (consts, rest) = inputs.split_at(nconsts);
        let (init, xs) = rest.split_at(k);
        let nys = body.outvars.len() - k;
        let const_axes: Vec<Option<usize>> = consts.iter().map(|x| x.bdim).collect();
        // Scanned inputs are sliced along their first dimension, so their
        // batch dimension moves to the second; slices have it first.
        let x_axes: Vec<Option<usize>> = xs.iter().map(|x| x.bdim.map(|_| 0)).collect();
        let in_axes = |batched: &[bool]| {
            let mut a = const_axes.clone();
            a.extend(batched.iter().map(|&b| b.then_some(0)));
            a.extend(x_axes.iter().copied());
            a
        };
        // The carries that are batched, widened to a fixed point.
        let mut batched: Vec<bool> = init.iter().map(|x| x.bdim.is_some()).collect();
        loop {
            let (_, out) = cx.batch_function(body, &in_axes(&batched), &vec![None; k + nys])?;
            let next: Vec<bool> = batched.iter().zip(&out).map(|(&a, &b)| a || b).collect();
            if next == batched {
                break;
            }
            batched = next;
        }
        let mut force: Vec<Option<bool>> = batched.iter().map(|&b| Some(b)).collect();
        force.extend(std::iter::repeat_n(None, nys));
        let (body_f, out) = cx.batch_function(body, &in_axes(&batched), &force)?;

        let mut atoms: Vec<Atom> = consts.iter().map(|x| x.atom.clone()).collect();
        for (x, &b) in init.iter().zip(&batched) {
            atoms.push(if b {
                batching::bdim_at_front(cx, x)?
            } else {
                x.atom.clone()
            });
        }
        for x in xs {
            atoms.push(match x.bdim {
                Some(_) => batching::move_bdim(cx, x, 1)?,
                None => x.atom.clone(),
            });
        }
        let outs = cx.bind(
            SCAN,
            &atoms,
            Params::Scan {
                body: Arc::new(body_f),
                length: *length,
                reverse: *reverse,
                num_consts: nconsts,
                num_carry: k,
            },
        )?;
        let (carry, ys) = outs.split_at(k);
        let mut result = with_bdims(carry.to_vec(), &batched, 0);
        result.extend(with_bdims(ys.to_vec(), &out[k..], 1));
        Ok(result)
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        cad::scan_jvp(cx, primals, tangents, params)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        cad::scan_transpose(cx, cotangents, inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::Scan {
            body,
            length,
            reverse,
            num_consts,
            num_carry,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let (nk, nc, n) = (*num_consts, *num_carry, *length);
        let nx = inputs.len() - nk - nc;
        let ny = outputs.len() - nc;
        let i32_scalar = AVal::scalar(DType::I32);
        // Without iterations, the carry is unchanged and the outputs are
        // empty (a loop would slice the empty scanned operands).
        if n == 0 {
            let mut outs = inputs[nk..nk + nc].to_vec();
            for y in &outputs[nc..] {
                outs.push(cx.splat(Value::Int(0), y));
            }
            return Ok(outs);
        }

        // Loop variables: the counter, the constants, the carry, the scanned
        // operands, and the stacked outputs (initially zeros).
        let zero = cx.splat(Value::Int(0), &i32_scalar);
        let mut init = vec![zero];
        init.extend_from_slice(inputs);
        for y in &outputs[nc..] {
            init.push(cx.splat(Value::Int(0), y));
        }
        let avals: Vec<AVal> = init.iter().map(|v| v.aval.clone()).collect();

        let mut cond_body = |cx: &mut dyn LowerCx, args: &[HloValue]| {
            let limit = cx.splat(Value::Int(n as i64), &i32_scalar);
            Ok(vec![crate::elementwise::compare(
                cx,
                "LT",
                &args[0],
                &limit,
                &AVal::scalar(DType::Bool),
            )])
        };
        let mut body_body = |cx: &mut dyn LowerCx, args: &[HloValue]| {
            let counter = &args[0];
            let consts = &args[1..1 + nk];
            let carry = &args[1 + nk..1 + nk + nc];
            let xs = &args[1 + nk + nc..1 + nk + nc + nx];
            let ys = &args[1 + nk + nc + nx..];
            let index = if *reverse {
                let last = cx.splat(Value::Int(n as i64 - 1), &i32_scalar);
                cx.op1(
                    "stablehlo.subtract",
                    &[last, counter.clone()],
                    "",
                    &i32_scalar,
                )
            } else {
                counter.clone()
            };
            let zero = cx.splat(Value::Int(0), &i32_scalar);
            let starts = |rank: usize| -> Vec<HloValue> {
                std::iter::once(index.clone())
                    .chain(std::iter::repeat_n(zero.clone(), rank - 1))
                    .collect()
            };

            let mut call_args: Vec<HloValue> = consts.iter().chain(carry).cloned().collect();
            for x in xs {
                let mut sizes = x.aval.shape.to_vec();
                sizes[0] = 1;
                let mut operands = vec![x.clone()];
                operands.extend(starts(sizes.len()));
                let slice_aval = AVal::new(sizes.clone(), x.aval.dtype);
                let slice = cx.op1(
                    "stablehlo.dynamic_slice",
                    &operands,
                    &format!("slice_sizes = {}", i64_array(&sizes)),
                    &slice_aval,
                );
                let item = AVal::new(x.aval.shape[1..].to_vec(), x.aval.dtype);
                call_args.push(cx.op1("stablehlo.reshape", &[slice], "", &item));
            }
            let outs = call(cx, body, "scan_body", &call_args)?;
            let (new_carry, y_slices) = outs.split_at(nc);

            let mut new_ys = Vec::with_capacity(ny);
            for (stack, y) in ys.iter().zip(y_slices) {
                let mut dims = vec![1];
                dims.extend_from_slice(&y.aval.shape);
                let update = cx.op1(
                    "stablehlo.reshape",
                    std::slice::from_ref(y),
                    "",
                    &AVal::new(dims, y.aval.dtype),
                );
                let mut operands = vec![stack.clone(), update];
                operands.extend(starts(stack.aval.shape.rank()));
                new_ys.push(cx.op1("stablehlo.dynamic_update_slice", &operands, "", &stack.aval));
            }
            let one = cx.splat(Value::Int(1), &i32_scalar);
            let next = cx.op1("stablehlo.add", &[counter.clone(), one], "", &i32_scalar);
            Ok(std::iter::once(next)
                .chain(consts.iter().cloned())
                .chain(new_carry.iter().cloned())
                .chain(xs.iter().cloned())
                .chain(new_ys)
                .collect())
        };
        let mut regions = [
            Region {
                args: avals.clone(),
                body: &mut cond_body,
            },
            Region {
                args: avals.clone(),
                body: &mut body_body,
            },
        ];
        let results = cx.op_with_regions("stablehlo.while", &init, "", &mut regions, &avals)?;
        let carry = &results[1 + nk..1 + nk + nc];
        let ys = &results[1 + nk + nc + nx..];
        Ok(carry.iter().chain(ys).cloned().collect())
    }
}
