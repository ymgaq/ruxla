//! Lowering of the special functions that JAX lowers by tracing JAX code
//! (`mlir.lower_fun`): `igamma`, `igammac`, `igamma_grad_a`,
//! `random_gamma_grad`, `bessel_i0e`, and `regularized_incomplete_beta`.
//!
//! The algorithms of `ruxla_kernels::special` run on [`IrBuilder`], which
//! records them as a function of the IR; the function is lowered and
//! called. 16-bit floats are computed in `f32`, as JAX does.

use std::collections::HashSet;
use std::sync::Arc;

use ruxla_ir::lowering::{HloValue, LowerCx};
use ruxla_ir::{
    AVal, Atom, DType, Eqn, Function, HostArray, Literal, Params, Prim, Result, Shape, Value, Var,
};
use ruxla_kernels::special::{Builder, Carry};
use ruxla_kernels::{BinaryOp, CompareOp, UnaryOp};

use crate::control::{WHILE, call};
use crate::elementwise::{
    AND, CONVERT_ELEMENT_TYPE, IS_FINITE, NOT, OR, SELECT_N, binary_prim, compare_prim, unary_prim,
};
use crate::indexing::REDUCE_MAX;
use crate::structural::BROADCAST_IN_DIM;

/// Records operations as equations of a function of the IR. Every value has
/// the same shape; floats have the type `dtype`.
pub(crate) struct IrBuilder {
    shape: Shape,
    dtype: DType,
    eqns: Vec<Eqn>,
    defined: HashSet<u64>,
    /// Variables of an enclosing function used here, which become leading
    /// inputs of the function.
    captures: Vec<Var>,
}

impl IrBuilder {
    fn new(shape: Shape, dtype: DType) -> Self {
        Self {
            shape,
            dtype,
            eqns: Vec::new(),
            defined: HashSet::new(),
            captures: Vec::new(),
        }
    }

    fn input(&mut self, aval: AVal) -> Var {
        let v = Var::new(aval);
        self.defined.insert(v.id());
        v
    }

    fn bind(&mut self, prim: Prim, inputs: &[Atom], params: Params) -> Atom {
        for a in inputs {
            if let Atom::Var(v) = a
                && !self.defined.contains(&v.id())
                && !self.captures.contains(v)
            {
                self.captures.push(v.clone());
            }
        }
        let in_avals: Vec<AVal> = inputs.iter().map(Atom::aval).collect();
        let out = prim
            .abstract_eval(&in_avals, &params)
            .expect("the special functions are well typed");
        let outputs: Vec<Var> = out.into_iter().map(Var::new).collect();
        for v in &outputs {
            self.defined.insert(v.id());
        }
        self.eqns.push(Eqn {
            prim,
            inputs: inputs.to_vec(),
            params,
            outputs: outputs.clone(),
            loc: None,
        });
        Atom::Var(outputs[0].clone())
    }

    fn bind_all(&mut self, prim: Prim, inputs: &[Atom], params: Params) -> Vec<Atom> {
        self.bind(prim, inputs, params);
        let eqn = self.eqns.last().expect("just pushed");
        eqn.outputs.iter().cloned().map(Atom::Var).collect()
    }

    /// A scalar broadcast to the shape.
    fn splat(&mut self, dtype: DType, value: Value) -> Atom {
        let lit = Atom::Lit(Literal::new(HostArray::full(Shape::scalar(), dtype, value)));
        self.broadcast(lit)
    }

    fn broadcast(&mut self, scalar: Atom) -> Atom {
        if self.shape.rank() == 0 {
            return scalar;
        }
        let shape = self.shape.clone();
        self.bind(
            BROADCAST_IN_DIM,
            &[scalar],
            Params::BroadcastInDim {
                shape,
                broadcast_dimensions: Vec::new(),
            },
        )
    }

    /// Broadcasts a scalar mask (from [`Builder::any`]) to the shape.
    fn full_mask(&mut self, x: &Atom) -> Atom {
        if x.aval().shape == self.shape {
            x.clone()
        } else {
            self.broadcast(x.clone())
        }
    }

    /// Builds a nested function of the carry, returning it and its captured
    /// variables.
    fn nested(
        &self,
        carry: &Carry<Self>,
        f: &mut dyn FnMut(&mut Self, &Carry<Self>) -> Vec<Atom>,
    ) -> (Function, Vec<Var>) {
        let mut sub = IrBuilder::new(self.shape.clone(), self.dtype);
        let bools: Vec<Var> = carry.bools.iter().map(|a| sub.input(a.aval())).collect();
        let floats: Vec<Var> = carry.floats.iter().map(|a| sub.input(a.aval())).collect();
        let args = Carry {
            bools: bools.iter().cloned().map(Atom::Var).collect(),
            floats: floats.iter().cloned().map(Atom::Var).collect(),
        };
        let outvars = f(&mut sub, &args);
        let captures = sub.captures.clone();
        let invars = captures
            .iter()
            .cloned()
            .chain(bools)
            .chain(floats)
            .collect();
        let function = Function {
            constvars: Vec::new(),
            invars,
            eqns: sub.eqns,
            outvars,
        };
        (function, captures)
    }
}

impl Builder for IrBuilder {
    type F = Atom;
    type B = Atom;

    fn is_f64(&self) -> bool {
        self.dtype == DType::F64
    }
    fn constant(&mut self, v: f64) -> Atom {
        self.splat(self.dtype, Value::Float(v))
    }
    fn mask(&mut self, v: bool) -> Atom {
        self.splat(DType::Bool, Value::Bool(v))
    }
    fn unary(&mut self, op: UnaryOp, x: &Atom) -> Atom {
        let (prim, params) = unary_prim(op);
        self.bind(prim, std::slice::from_ref(x), params)
    }
    fn binary(&mut self, op: BinaryOp, x: &Atom, y: &Atom) -> Atom {
        self.bind(binary_prim(op), &[x.clone(), y.clone()], Params::None)
    }
    fn compare(&mut self, op: CompareOp, x: &Atom, y: &Atom) -> Atom {
        self.bind(compare_prim(op), &[x.clone(), y.clone()], Params::None)
    }
    fn logical(&mut self, op: BinaryOp, x: &Atom, y: &Atom) -> Atom {
        let prim = match op {
            BinaryOp::And => AND,
            BinaryOp::Or => OR,
            _ => unreachable!("not a logical operation"),
        };
        // Scalar masks from `any` combine directly; otherwise both are
        // broadcast to the shape.
        let (x, y) = if x.aval().shape == y.aval().shape {
            (x.clone(), y.clone())
        } else {
            (self.full_mask(x), self.full_mask(y))
        };
        self.bind(prim, &[x, y], Params::None)
    }
    fn not(&mut self, x: &Atom) -> Atom {
        self.bind(NOT, std::slice::from_ref(x), Params::None)
    }
    fn select(&mut self, pred: &Atom, on_true: &Atom, on_false: &Atom) -> Atom {
        let pred = self.full_mask(pred);
        self.bind(
            SELECT_N,
            &[pred, on_false.clone(), on_true.clone()],
            Params::None,
        )
    }
    fn is_finite(&mut self, x: &Atom) -> Atom {
        self.bind(IS_FINITE, std::slice::from_ref(x), Params::None)
    }
    fn any(&mut self, x: &Atom) -> Atom {
        let rank = x.aval().shape.rank();
        if rank == 0 {
            return x.clone();
        }
        self.bind(
            REDUCE_MAX,
            std::slice::from_ref(x),
            Params::Reduce {
                axes: (0..rank).collect(),
            },
        )
    }
    fn while_loop(
        &mut self,
        init: Carry<Self>,
        cond: &mut dyn FnMut(&mut Self, &Carry<Self>) -> Atom,
        body: &mut dyn FnMut(&mut Self, &Carry<Self>) -> Carry<Self>,
    ) -> Carry<Self> {
        let (cond_f, cond_captures) = self.nested(&init, &mut |b, c| {
            let pred = cond(b, c);
            vec![b.any(&pred)]
        });
        let (body_f, body_captures) = self.nested(&init, &mut |b, c| {
            let next = body(b, c);
            next.bools.into_iter().chain(next.floats).collect()
        });
        let inputs: Vec<Atom> = cond_captures
            .iter()
            .chain(&body_captures)
            .cloned()
            .map(Atom::Var)
            .chain(init.bools.iter().cloned())
            .chain(init.floats.iter().cloned())
            .collect();
        let mut outs = self.bind_all(
            WHILE,
            &inputs,
            Params::While {
                cond: Arc::new(cond_f),
                body: Arc::new(body_f),
                cond_nconsts: cond_captures.len(),
                body_nconsts: body_captures.len(),
            },
        );
        let floats = outs.split_off(init.bools.len());
        Carry {
            bools: outs,
            floats,
        }
    }
    fn lgamma(&mut self, x: &Atom) -> Atom {
        self.unary(UnaryOp::Lgamma, x)
    }
    fn digamma(&mut self, x: &Atom) -> Atom {
        self.unary(UnaryOp::Digamma, x)
    }
}

/// Lowers a special function of the inputs by recording `f` as a function
/// of the IR and calling it.
pub(crate) fn lower_traced(
    cx: &mut dyn LowerCx,
    name: &str,
    inputs: &[HloValue],
    out: &AVal,
    f: impl FnOnce(&mut IrBuilder, &[Atom]) -> Atom,
) -> Result<Vec<HloValue>> {
    let dtype = out.dtype;
    if out.shape.size() == 0 {
        // Nothing to compute (and XLA rejects loops over empty arrays).
        return Ok(vec![cx.constant(&HostArray::full(
            out.shape.clone(),
            dtype,
            Value::Float(0.0),
        ))]);
    }
    let compute = if dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    let mut b = IrBuilder::new(out.shape.clone(), compute);
    let invars: Vec<Var> = inputs.iter().map(|v| b.input(v.aval.clone())).collect();
    let convert = |b: &mut IrBuilder, a: Atom, to: DType| {
        if a.aval().dtype == to {
            a
        } else {
            b.bind(
                CONVERT_ELEMENT_TYPE,
                &[a],
                Params::Convert { new_dtype: to },
            )
        }
    };
    let args: Vec<Atom> = invars
        .iter()
        .map(|v| convert(&mut b, Atom::Var(v.clone()), compute))
        .collect();
    let result = f(&mut b, &args);
    let result = convert(&mut b, result, dtype);
    debug_assert!(b.captures.is_empty());
    let function = Function {
        constvars: Vec::new(),
        invars,
        eqns: b.eqns,
        outvars: vec![result],
    };
    call(cx, &function, name, inputs)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use ruxla_ir::EvalCx;

    use super::*;

    /// Evaluates functions with the primitives' own `eval`.
    struct Cx;

    impl EvalCx for Cx {
        fn eval_function(&self, f: &Function, args: &[HostArray]) -> Result<Vec<HostArray>> {
            let mut env = HashMap::new();
            for (v, a) in f.invars.iter().zip(args) {
                env.insert(v.id(), a.clone());
            }
            let read = |env: &HashMap<u64, HostArray>, a: &Atom| match a {
                Atom::Var(v) => env[&v.id()].clone(),
                Atom::Lit(l) => l.value().clone(),
            };
            for eqn in &f.eqns {
                let inputs: Vec<HostArray> = eqn.inputs.iter().map(|a| read(&env, a)).collect();
                let outs = eqn.prim.eval(self, &inputs, &eqn.params)?;
                for (v, o) in eqn.outputs.iter().zip(outs) {
                    env.insert(v.id(), o);
                }
            }
            Ok(f.outvars.iter().map(|a| read(&env, a)).collect())
        }
    }

    /// The recorded functions are well typed, and evaluating them gives the
    /// kernels' results bit for bit.
    #[test]
    fn recorded_functions_match_the_kernels() {
        for dtype in [DType::F32, DType::F64] {
            let a = HostArray::from_vec(vec![0.5f64, 2.0, 7.0, 3.0], [4]).convert(dtype);
            let x = HostArray::from_vec(vec![0.3f64, 1.5, 9.0, 3.0], [4]).convert(dtype);
            for op in [
                BinaryOp::Igamma,
                BinaryOp::Igammac,
                BinaryOp::IgammaGradA,
                BinaryOp::RandomGammaGrad,
            ] {
                let mut b = IrBuilder::new(a.shape().clone(), dtype);
                let va = b.input(a.aval());
                let vx = b.input(x.aval());
                let out = ruxla_kernels::special::eval_binary(
                    &mut b,
                    op,
                    &Atom::Var(va.clone()),
                    &Atom::Var(vx.clone()),
                );
                let f = Function {
                    constvars: Vec::new(),
                    invars: vec![va, vx],
                    eqns: b.eqns,
                    outvars: vec![out],
                };
                f.check().unwrap();
                let args = [a.clone(), x.clone()];
                let got = Cx.eval_function(&f, &args).unwrap().remove(0);
                let expected = binary_prim(op).eval(&Cx, &args, &Params::None).unwrap();
                assert_eq!(got.to_bytes(), expected[0].to_bytes(), "{op:?} {dtype}");
            }
        }
    }
}
