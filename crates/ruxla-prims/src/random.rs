//! `threefry2x32`, the hash of JAX's random numbers (`jax.random`), as a
//! primitive: JAX lowers it with rolled loops on CPU and unrolled on GPU,
//! where a loop of 5 iterations would launch kernels in every iteration.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use ruxla_ir::batching::{BatchCx, Batched};
use ruxla_ir::lowering::{HloValue, LowerCx, Platform};
use ruxla_ir::{
    AVal, Atom, DType, Error, EvalCx, Function, HostArray, Literal, Params, Prim, Primitive,
    Result, Shape, Var,
};

use crate::batching::bdim_at_front;
use crate::control::SCAN;
use crate::elementwise::{
    ADD, CONVERT_ELEMENT_TYPE, OR, SHIFT_LEFT, SHIFT_RIGHT_LOGICAL, SUB, XOR,
};
use crate::structural::{BROADCAST_IN_DIM, RESHAPE, SLICE};
use crate::util::{Emit, wrong_params};

/// `threefry2x32`.
#[derive(Debug)]
pub(crate) struct Threefry2x32;
/// The threefry2x32 hash of the counters `(x1, x2)` with the key
/// `(k1, k2)`, elementwise; operands of rank 0 are broadcast to the shape
/// of the others, as in JAX.
pub static THREEFRY2X32: Prim = Prim::new(&Threefry2x32);

use ruxla_kernels::random::{ROTATIONS, threefry2x32 as hash};

/// The shape of the result: that of the operands of nonzero rank, which
/// must agree.
fn result_shape(name: &'static str, inputs: &[AVal]) -> Result<Shape> {
    let mut shape: Option<&Shape> = None;
    for a in inputs {
        if a.dtype != DType::U32 {
            return Err(Error::type_error(
                name,
                format!("the operands must be u32, got {a}"),
            ));
        }
        if a.shape.rank() == 0 {
            continue;
        }
        match shape {
            Some(s) if *s != a.shape => {
                return Err(Error::type_error(
                    name,
                    format!("incompatible shapes [{s}] and [{}]", a.shape),
                ));
            }
            _ => shape = Some(&a.shape),
        }
    }
    Ok(shape.cloned().unwrap_or_else(Shape::scalar))
}

impl Primitive for Threefry2x32 {
    fn name(&self) -> &'static str {
        "threefry2x32"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        if !matches!(params, Params::None) {
            return Err(wrong_params(self.name()));
        }
        if inputs.len() != 4 {
            return Err(Error::type_error(self.name(), "expected 4 operands"));
        }
        let shape = result_shape(self.name(), inputs)?;
        let aval = AVal::new(shape, DType::U32);
        Ok(vec![aval.clone(), aval])
    }
    fn eval(&self, _: &dyn EvalCx, inputs: &[HostArray], _: &Params) -> Result<Vec<HostArray>> {
        let avals: Vec<AVal> = inputs.iter().map(HostArray::aval).collect();
        let shape = result_shape(self.name(), &avals)?;
        let n = shape.size();
        let values: Vec<Vec<u32>> = inputs
            .iter()
            .map(|x| {
                x.to_vec::<u32>()
                    .map_err(|e| Error::Malformed(e.to_string()))
            })
            .collect::<Result<_>>()?;
        let at = |v: &[u32], i: usize| if v.len() == 1 { v[0] } else { v[i] };
        let (mut a, mut b) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let (y1, y2) = hash(
                at(&values[0], i),
                at(&values[1], i),
                at(&values[2], i),
                at(&values[3], i),
            );
            a.push(y1);
            b.push(y2);
        }
        Ok(vec![
            HostArray::from_vec(a, shape.clone()),
            HostArray::from_vec(b, shape),
        ])
    }
    /// Elementwise with broadcasting: every operand gets the batch dimension
    /// first and the full shape.
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let avals: Vec<AVal> = inputs
            .iter()
            .map(|x| {
                let mut a = x.atom.aval();
                if let Some(d) = x.bdim {
                    a.shape.remove(d);
                }
                a
            })
            .collect();
        let example = result_shape(self.name(), &avals)?;
        let mut full = vec![cx.axis_size()];
        full.extend_from_slice(&example);
        let mut atoms = Vec::new();
        for x in inputs {
            let front = bdim_at_front(cx, x)?;
            let a = front.aval();
            atoms.push(if a.shape.dims() == &full[..] {
                front
            } else {
                // `[n]` (an example of rank 0) to `[n, example...]`.
                cx.bind(
                    BROADCAST_IN_DIM,
                    &[front],
                    Params::BroadcastInDim {
                        shape: full.clone().into(),
                        broadcast_dimensions: vec![0],
                    },
                )?
                .remove(0)
            });
        }
        let outs = cx.bind(THREEFRY2X32, &atoms, params.clone())?;
        Ok(outs
            .into_iter()
            .map(|atom| Batched {
                atom,
                bdim: Some(0),
            })
            .collect())
    }
    /// An out-of-line function, as JAX emits it: with rolled loops on CPU,
    /// unrolled elsewhere.
    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let in_avals: Vec<AVal> = inputs.iter().map(|x| x.aval.clone()).collect();
        // The functions are kept for the life of the process: the lowering
        // emits a function once per function object, so they must not be
        // dropped and their addresses reused.
        type Cache = HashMap<(Platform, Vec<AVal>), Arc<Function>>;
        static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
        let key = (cx.platform(), in_avals);
        let cached = CACHE
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned();
        let f = match cached {
            Some(f) => f,
            None => {
                let f = Arc::new(lowering_function(key.0, &key.1)?);
                CACHE
                    .get_or_init(Default::default)
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .entry(key)
                    .or_insert(f)
                    .clone()
            }
        };
        let symbol = cx.function(&f, "threefry2x32")?;
        Ok(cx.op("func.call", inputs, &format!("callee = @{symbol}"), outputs))
    }
}

/// The function that the lowering calls for operands of types `in_avals`:
/// the hash with rolled loops on CPU, unrolled on GPU (exposed for tests,
/// which evaluate both).
///
/// # Errors
///
/// Returns an error if the operands are not `u32` of compatible shapes.
#[doc(hidden)]
pub fn lowering_function(platform: Platform, in_avals: &[AVal]) -> Result<Function> {
    match platform {
        Platform::Cpu => rolled(in_avals),
        Platform::Gpu => unrolled(in_avals),
    }
}

impl Emit {
    /// `x` broadcast to `shape` (if it has rank 0 and `shape` does not).
    fn broadcast(&mut self, x: &Atom, shape: &Shape) -> Result<Atom> {
        if x.aval().shape == *shape {
            return Ok(x.clone());
        }
        Ok(self
            .apply(
                BROADCAST_IN_DIM,
                std::slice::from_ref(x),
                Params::BroadcastInDim {
                    shape: shape.clone(),
                    broadcast_dimensions: Vec::new(),
                },
            )?
            .remove(0))
    }

    /// The keys with the same shape (one of rank 0 broadcast to the shape
    /// of the other), and the third key `k1 ^ k2 ^ 0x1BD11BDA`.
    fn keys(&mut self, k1: &Atom, k2: &Atom) -> Result<(Atom, Atom, Atom)> {
        let shape = if k1.aval().shape.rank() > 0 {
            k1.aval().shape
        } else {
            k2.aval().shape
        };
        let k1 = self.broadcast(k1, &shape)?;
        let k2 = self.broadcast(k2, &shape)?;
        let k = self.op(XOR, &[k1.clone(), k2.clone()])?;
        let c = self.broadcast(&u32_lit(0x1BD1_1BDA), &shape)?;
        let ks2 = self.op(XOR, &[k, c])?;
        Ok((k1, k2, ks2))
    }

    /// `x + y` with `y` broadcast to the shape of `x`.
    fn add(&mut self, x: &Atom, y: &Atom) -> Result<Atom> {
        let shape = x.aval().shape;
        let y = self.broadcast(y, &shape)?;
        self.op(ADD, &[x.clone(), y])
    }

    /// One round: `x0 += x1; x1 = rotl(x1, r) ^ x0`, with the rotation `r`
    /// and `32 - r` as scalars broadcast to the shape (as JAX's
    /// `rotate_left` computes it).
    fn round(
        &mut self,
        x: [Atom; 2],
        r: &Atom,
        r_complement: &Atom,
        shape: &Shape,
    ) -> Result<[Atom; 2]> {
        let [x0, x1] = x;
        let x0 = self.op(ADD, &[x0, x1.clone()])?;
        let rb = self.broadcast(r, shape)?;
        let left = self.op(SHIFT_LEFT, &[x1.clone(), rb])?;
        let cb = self.broadcast(r_complement, shape)?;
        let right = self.op(SHIFT_RIGHT_LOGICAL, &[x1, cb])?;
        let rotated = self.op(OR, &[left, right])?;
        let x1 = self.op(XOR, &[x0.clone(), rotated])?;
        Ok([x0, x1])
    }
}

fn u32_lit(v: u32) -> Atom {
    Atom::Lit(Literal::new(HostArray::scalar(v)))
}

fn i32_lit(v: i32) -> Atom {
    Atom::Lit(Literal::new(HostArray::scalar(v)))
}

/// The inputs of a lowering function and the shape of the result.
fn inputs(in_avals: &[AVal]) -> Result<(Vec<Var>, Vec<Atom>, Shape)> {
    let shape = result_shape("threefry2x32", in_avals)?;
    let vars: Vec<Var> = in_avals.iter().cloned().map(Var::new).collect();
    let atoms = vars.iter().cloned().map(Atom::Var).collect();
    Ok((vars, atoms, shape))
}

/// The hash with JAX's rolled loops (`fori_loop` over the 5 groups of 4
/// rounds, carrying the rotations), the same equations as the generic
/// implementation traces.
fn rolled(in_avals: &[AVal]) -> Result<Function> {
    let (invars, args, shape) = inputs(in_avals)?;
    let (k1, k2, c1, c2) = (&args[0], &args[1], &args[2], &args[3]);
    let mut e = Emit { eqns: Vec::new() };
    let (k1, k2, ks2) = &e.keys(k1, k2)?;
    let x0 = e.add(c1, k1)?;
    let x1 = e.add(c2, k2)?;
    let rot = |v: [u32; 4]| HostArray::from_vec(v.to_vec(), [4]);
    let rot_vars = [
        Var::new(AVal::new([4], DType::U32)),
        Var::new(AVal::new([4], DType::U32)),
    ];

    // The body: (i, x0, x1, ks0, ks1, ks2, rot0, rot1) -> the next state.
    let key_aval = |a: &Atom| a.aval();
    let carry_avals = [
        AVal::scalar(DType::I32),
        x0.aval(),
        x1.aval(),
        key_aval(k2),
        ks2.aval(),
        key_aval(k1),
        AVal::new([4], DType::U32),
        AVal::new([4], DType::U32),
    ];
    let bvars: Vec<Var> = carry_avals.iter().cloned().map(Var::new).collect();
    let b: Vec<Atom> = bvars.iter().cloned().map(Atom::Var).collect();
    let mut be = Emit { eqns: Vec::new() };
    let next_i = be.op(ADD, &[b[0].clone(), i32_lit(1)])?;
    let mut x = [b[1].clone(), b[2].clone()];
    for j in 0..4 {
        let s = be
            .apply(
                SLICE,
                std::slice::from_ref(&b[6]),
                Params::Slice {
                    start_indices: vec![j],
                    limit_indices: vec![j + 1],
                    strides: vec![1],
                },
            )?
            .remove(0);
        let r = be
            .apply(
                RESHAPE,
                &[s],
                Params::Reshape {
                    new_sizes: Shape::scalar(),
                },
            )?
            .remove(0);
        let rc = be.op(SUB, &[u32_lit(32), r.clone()])?;
        x = be.round(x, &r, &rc, &shape)?;
    }
    let step_i = be.op(ADD, &[b[0].clone(), i32_lit(1)])?;
    let step = be
        .apply(
            CONVERT_ELEMENT_TYPE,
            &[step_i],
            Params::Convert {
                new_dtype: DType::U32,
            },
        )?
        .remove(0);
    let [x0n, x1n] = x;
    let x0n = be.add(&x0n, &b[3])?;
    let x1n = be.add(&x1n, &b[4])?;
    let x1n = be.add(&x1n, &step)?;
    let body = Function {
        constvars: Vec::new(),
        invars: bvars,
        eqns: be.eqns,
        outvars: vec![
            next_i,
            x0n,
            x1n,
            b[4].clone(),
            b[5].clone(),
            b[3].clone(),
            b[7].clone(),
            b[6].clone(),
        ],
    };
    let outs = e.apply(
        SCAN,
        &[
            i32_lit(0),
            x0,
            x1,
            k2.clone(),
            ks2.clone(),
            k1.clone(),
            Atom::Var(rot_vars[0].clone()),
            Atom::Var(rot_vars[1].clone()),
        ],
        Params::Scan {
            body: Arc::new(body),
            length: 5,
            reverse: false,
            num_consts: 0,
            num_carry: 8,
        },
    )?;
    let [rv0, rv1] = rot_vars;
    Ok(Function {
        constvars: vec![(rv0, rot(ROTATIONS[0])), (rv1, rot(ROTATIONS[1]))],
        invars,
        eqns: e.eqns,
        outvars: vec![outs[1].clone(), outs[2].clone()],
    })
}

/// The hash with the 20 rounds unrolled, as JAX lowers it on GPU.
fn unrolled(in_avals: &[AVal]) -> Result<Function> {
    let (invars, args, shape) = inputs(in_avals)?;
    let (k1, k2, c1, c2) = (&args[0], &args[1], &args[2], &args[3]);
    let mut e = Emit { eqns: Vec::new() };
    let (k1, k2, ks2) = &e.keys(k1, k2)?;
    let ks = [k1.clone(), k2.clone(), ks2.clone()];
    let mut x = [e.add(c1, &ks[0])?, e.add(c2, &ks[1])?];
    for i in 0..5 {
        for &r in &ROTATIONS[i % 2] {
            x = e.round(x, &u32_lit(r), &u32_lit(32 - r), &shape)?;
        }
        let [x0, x1] = x;
        let x0 = e.add(&x0, &ks[(i + 1) % 3])?;
        let x1 = e.add(&x1, &ks[(i + 2) % 3])?;
        let x1 = e.add(&x1, &u32_lit(i as u32 + 1))?;
        x = [x0, x1];
    }
    let [x0, x1] = x;
    Ok(Function {
        constvars: Vec::new(),
        invars,
        eqns: e.eqns,
        outvars: vec![x0, x1],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The known-answer test of the Threefry paper (Random123), which JAX
    /// also checks.
    #[test]
    fn known_answers() {
        assert_eq!(hash(0, 0, 0, 0), (0x6b20_0159, 0x99ba_4efe));
        assert_eq!(
            hash(0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff),
            (0x1cb9_96fc, 0xbb00_2be7)
        );
        assert_eq!(
            hash(0x1319_8a2e, 0x0370_7344, 0x243f_6a88, 0x85a3_08d3),
            (0xc492_3a9c, 0x483d_f7a0)
        );
    }

    #[test]
    fn the_lowering_functions_are_well_typed() {
        let avals = [
            AVal::scalar(DType::U32),
            AVal::scalar(DType::U32),
            AVal::new([3], DType::U32),
            AVal::new([3], DType::U32),
        ];
        for platform in [Platform::Cpu, Platform::Gpu] {
            let f = lowering_function(platform, &avals).unwrap();
            f.check().unwrap();
            assert_eq!(f.out_avals(), [avals[2].clone(), avals[2].clone()]);
        }
    }
}
