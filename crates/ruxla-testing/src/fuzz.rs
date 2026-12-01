//! Random well-typed programs, to compare the interpreter, the native
//! backend, and XLA on combinations of primitives.
//!
//! The programs avoid operations whose results are discontinuous in their
//! inputs (comparisons and rounding of floats, conversions from floats to
//! integers), since XLA's floats differ from the interpreter's in the last
//! bits and a discontinuity would turn that into a large difference.

use ruxla_ir::{AVal, Atom, DType, Eqn, Function, HostArray, Params, Prim, Var};
use ruxla_prims as p;

use crate::rng::{Domain, Rng};

/// The shape of every input; intermediate values keep it or its transpose.
const SHAPE: [usize; 2] = [3, 4];

struct Gen<'a> {
    rng: &'a mut Rng,
    vars: Vec<Var>,
    eqns: Vec<Eqn>,
}

impl Gen<'_> {
    fn pick(&mut self, pred: impl Fn(&AVal) -> bool) -> Option<Var> {
        let candidates: Vec<&Var> = self.vars.iter().filter(|v| pred(v.aval())).collect();
        if candidates.is_empty() {
            return None;
        }
        let i = self.rng.int(0, candidates.len() as i64 - 1) as usize;
        Some(candidates[i].clone())
    }

    fn emit(&mut self, prim: Prim, inputs: Vec<Var>, params: Params) {
        let avals: Vec<AVal> = inputs.iter().map(|v| v.aval().clone()).collect();
        let outs = prim
            .abstract_eval(&avals, &params)
            .expect("the generator builds well-typed equations");
        let outputs: Vec<Var> = outs.into_iter().map(Var::new).collect();
        self.vars.extend(outputs.iter().cloned());
        self.eqns.push(Eqn {
            prim,
            inputs: inputs.into_iter().map(Atom::Var).collect(),
            params,
            outputs,
            loc: None,
        });
    }

    /// Adds one random equation, or nothing if the chosen kind has no
    /// suitable operands.
    fn step(&mut self) {
        let float = |a: &AVal| a.dtype == DType::F32;
        let int = |a: &AVal| a.dtype == DType::I32;
        match self.rng.int(0, 9) {
            0 | 1 => {
                let Some(x) = self.pick(float) else { return };
                let prims = [p::SIN, p::COS, p::TANH, p::LOGISTIC, p::NEG, p::ABS];
                let prim = prims[self.rng.int(0, prims.len() as i64 - 1) as usize];
                self.emit(prim, vec![x], Params::None);
            }
            2 | 3 => {
                let Some(x) = self.pick(|a| float(a) || int(a)) else {
                    return;
                };
                let aval = x.aval().clone();
                let Some(y) = self.pick(|a| *a == aval) else {
                    return;
                };
                let prims = [p::ADD, p::SUB, p::MUL, p::MAX, p::MIN];
                let prim = prims[self.rng.int(0, prims.len() as i64 - 1) as usize];
                self.emit(prim, vec![x, y], Params::None);
            }
            4 => {
                // select_n on integer comparisons.
                let Some(a) = self.pick(int) else { return };
                let shape = a.aval().shape.clone();
                let Some(b) = self.pick(|v| int(v) && v.shape == shape) else {
                    return;
                };
                let Some(x) = self.pick(|v| v.shape == shape) else {
                    return;
                };
                let aval = x.aval().clone();
                let Some(y) = self.pick(|v| *v == aval) else {
                    return;
                };
                self.emit(p::LT, vec![a, b], Params::None);
                let pred = self.vars.last().expect("just emitted").clone();
                self.emit(p::SELECT_N, vec![pred, x, y], Params::None);
            }
            5 => {
                let Some(x) = self.pick(|a| a.shape.rank() == 2) else {
                    return;
                };
                self.emit(
                    p::TRANSPOSE,
                    vec![x],
                    Params::Transpose {
                        permutation: vec![1, 0],
                    },
                );
            }
            6 => {
                // Reduce over an axis and broadcast back.
                let Some(x) = self.pick(|a| a.shape.rank() == 2 && a.dtype != DType::Bool) else {
                    return;
                };
                let shape = x.aval().shape.clone();
                let axis = self.rng.int(0, 1) as usize;
                let prims = [p::REDUCE_SUM, p::REDUCE_MAX, p::REDUCE_MIN];
                let prim = prims[self.rng.int(0, 2) as usize];
                self.emit(prim, vec![x], Params::Reduce { axes: vec![axis] });
                let r = self.vars.last().expect("just emitted").clone();
                self.emit(
                    p::BROADCAST_IN_DIM,
                    vec![r],
                    Params::BroadcastInDim {
                        shape,
                        broadcast_dimensions: vec![1 - axis],
                    },
                );
            }
            7 => {
                let Some(x) = self.pick(int) else { return };
                self.emit(
                    p::CONVERT_ELEMENT_TYPE,
                    vec![x],
                    Params::Convert {
                        new_dtype: DType::F32,
                    },
                );
            }
            8 => {
                let Some(x) = self.pick(|a| a.shape.rank() == 2) else {
                    return;
                };
                let dims = vec![self.rng.int(0, 1) as usize];
                self.emit(p::REV, vec![x], Params::Rev { dimensions: dims });
            }
            _ => {
                // A product with a transposed value: [m, k] x [k, m].
                let Some(x) = self.pick(|a| float(a) && a.shape.rank() == 2) else {
                    return;
                };
                let k = x.aval().shape[1];
                let Some(y) = self.pick(|a| float(a) && a.shape.rank() == 2 && a.shape[0] == k)
                else {
                    return;
                };
                self.emit(
                    p::DOT_GENERAL,
                    vec![x, y],
                    Params::DotGeneral {
                        dimension_numbers: ruxla_ir::DotDims {
                            lhs_contracting: vec![1],
                            rhs_contracting: vec![0],
                            ..Default::default()
                        },
                        precision: ruxla_ir::Precision::Highest,
                        preferred_element_type: None,
                    },
                );
            }
        }
    }
}

/// Returns a random well-typed function of about `size` equations with
/// `f32` and `i32` inputs of shape `[3, 4]`, and arguments for it. The
/// function returns its last three values.
pub fn random_function(rng: &mut Rng, size: usize) -> (Function, Vec<HostArray>) {
    let invars = vec![
        Var::new(AVal::new(SHAPE, DType::F32)),
        Var::new(AVal::new(SHAPE, DType::F32)),
        Var::new(AVal::new(SHAPE, DType::I32)),
        Var::new(AVal::new(SHAPE, DType::I32)),
    ];
    let args = invars
        .iter()
        .map(|v| rng.array(SHAPE, v.aval().dtype, Domain::Any))
        .collect();
    let mut g = Gen {
        rng,
        vars: invars.clone(),
        eqns: Vec::new(),
    };
    while g.eqns.len() < size {
        g.step();
    }
    let n = g.vars.len();
    let outvars = g.vars[n - 3..].iter().cloned().map(Atom::Var).collect();
    let f = Function {
        invars,
        eqns: g.eqns,
        outvars,
        ..Function::default()
    };
    (f, args)
}
