//! `vmap`: batching a function by applying each primitive's batching rule.

use std::collections::HashMap;

use ruxla_ir::batching::{BatchCx, Batched, BuildBody};
use ruxla_ir::{AVal, Atom, Eqn, Error, Function, HostArray, Literal, Params, Prim, Result, Var};
use ruxla_prims::batching::{insert_dim, move_bdim};

/// What the batched function must do with an output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutSpec {
    /// Batched at dimension 0 if batched, unbatched otherwise.
    Free,
    /// Unbatched; an error if it is batched.
    Unbatched,
    /// Batched at this dimension, broadcast if needed.
    At(usize),
}

/// Emits the equations of a batched function.
struct Builder {
    axis_size: usize,
    constvars: Vec<(Var, HostArray)>,
    eqns: Vec<Eqn>,
    /// The source location of the equation being batched.
    loc: Option<ruxla_ir::SrcLoc>,
}

impl Builder {
    fn new(axis_size: usize) -> Self {
        Self {
            axis_size,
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

impl BatchCx for Builder {
    fn axis_size(&self) -> usize {
        self.axis_size
    }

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

    fn batch_function(
        &mut self,
        f: &Function,
        in_axes: &[Option<usize>],
        force: &[Option<bool>],
    ) -> Result<(Function, Vec<bool>)> {
        let specs: Vec<OutSpec> = force
            .iter()
            .map(|f| match f {
                None => OutSpec::Free,
                Some(false) => OutSpec::Unbatched,
                Some(true) => OutSpec::At(0),
            })
            .collect();
        let (g, out_axes) = batch(f, in_axes, &specs, self.axis_size)?;
        Ok((g, out_axes.iter().map(Option::is_some).collect()))
    }

    fn build_function(&mut self, in_avals: &[AVal], body: &mut BuildBody<'_>) -> Result<Function> {
        let mut builder = Builder::new(self.axis_size);
        builder.loc = self.loc;
        let invars: Vec<Var> = in_avals.iter().cloned().map(Var::new).collect();
        let args: Vec<Atom> = invars.iter().cloned().map(Atom::Var).collect();
        let outs = body(&mut builder, &args)?;
        Ok(builder.finish(invars, outs))
    }
}

fn read(env: &HashMap<u64, Batched>, a: &Atom) -> Result<Batched> {
    match a {
        Atom::Var(v) => env
            .get(&v.id())
            .cloned()
            .ok_or_else(|| Error::Malformed(format!("undefined variable {v:?}"))),
        Atom::Lit(_) => Ok(Batched::unmapped(a.clone())),
    }
}

/// Batches `f` and returns the batched function with the batch dimension
/// of each output (`None` if unbatched).
fn batch(
    f: &Function,
    in_axes: &[Option<usize>],
    out_specs: &[OutSpec],
    axis_size: usize,
) -> Result<(Function, Vec<Option<usize>>)> {
    if in_axes.len() != f.invars.len() {
        return Err(Error::Malformed(format!(
            "vmap: {} input axes for a function of {} inputs",
            in_axes.len(),
            f.invars.len()
        )));
    }
    if out_specs.len() != f.outvars.len() {
        return Err(Error::Malformed(format!(
            "vmap: {} output axes for a function of {} outputs",
            out_specs.len(),
            f.outvars.len()
        )));
    }
    let mut b = Builder::new(axis_size);
    let mut env: HashMap<u64, Batched> = HashMap::new();
    for (v, value) in &f.constvars {
        let atom = b.constant(value.clone());
        env.insert(v.id(), Batched::unmapped(atom));
    }
    let mut invars = Vec::new();
    for (v, &axis) in f.invars.iter().zip(in_axes) {
        let aval = v.aval();
        let aval = match axis {
            None => aval.clone(),
            Some(d) if d <= aval.shape.rank() => AVal {
                shape: insert_dim(aval.shape.dims(), d, axis_size).into(),
                ..aval.clone()
            },
            Some(d) => {
                return Err(Error::Malformed(format!(
                    "vmap: axis {d} is out of range for an input {aval}"
                )));
            }
        };
        let var = Var::new(aval);
        invars.push(var.clone());
        env.insert(
            v.id(),
            Batched {
                atom: Atom::Var(var),
                bdim: axis,
            },
        );
    }

    for eqn in &f.eqns {
        let inputs = eqn
            .inputs
            .iter()
            .map(|a| read(&env, a))
            .collect::<Result<Vec<_>>>()?;
        b.loc = eqn.loc;
        let outs = if inputs.iter().all(|x| x.bdim.is_none()) {
            // Unbatched equations are kept as they are.
            let atoms: Vec<Atom> = inputs.into_iter().map(|x| x.atom).collect();
            b.bind(eqn.prim, &atoms, eqn.params.clone())?
                .into_iter()
                .map(Batched::unmapped)
                .collect()
        } else {
            eqn.prim.batch(&mut b, &inputs, &eqn.params)?
        };
        if outs.len() != eqn.outputs.len() {
            return Err(Error::Malformed(format!(
                "the batching rule of {} returned {} outputs, expected {}",
                eqn.prim.name(),
                outs.len(),
                eqn.outputs.len()
            )));
        }
        for (v, out) in eqn.outputs.iter().zip(outs) {
            let in_range = out.bdim.is_none_or(|d| d < out.atom.aval().shape.rank());
            if !in_range || out.example_aval() != *v.aval() {
                return Err(Error::Malformed(format!(
                    "the batching rule of {} returned {} at {:?} for an output {}",
                    eqn.prim.name(),
                    out.atom.aval(),
                    out.bdim,
                    v.aval()
                )));
            }
            env.insert(v.id(), out);
        }
    }

    let mut outvars = Vec::new();
    let mut out_axes = Vec::new();
    for (a, &spec) in f.outvars.iter().zip(out_specs) {
        let x = read(&env, a)?;
        let (atom, axis) = match (x.bdim, spec) {
            (None, OutSpec::Free | OutSpec::Unbatched) => (x.atom, None),
            (Some(_), OutSpec::Unbatched) => {
                return Err(Error::Malformed(format!(
                    "vmap: an output ({}) that must be the same for every example depends on \
                     the batched inputs",
                    x.example_aval()
                )));
            }
            (Some(_), OutSpec::Free) => (move_bdim(&mut b, &x, 0)?, Some(0)),
            (_, OutSpec::At(d)) => {
                let rank = x.example_aval().shape.rank();
                if d > rank {
                    return Err(Error::Malformed(format!(
                        "vmap: output axis {d} is out of range for an output of rank {rank}"
                    )));
                }
                (move_bdim(&mut b, &x, d)?, Some(d))
            }
        };
        outvars.push(atom);
        out_axes.push(axis);
    }
    Ok((b.finish(invars, outvars), out_axes))
}

/// Batches `f` over a batch of `axis_size` examples.
///
/// `in_axes[i]` is the dimension of input `i` that indexes the examples, or
/// `None` if the input is the same for every example. Returns the batched
/// function and, for each output, its batch dimension: `Some(0)` if it
/// depends on the batched inputs and `None` otherwise.
///
/// The batched function computes the same values as applying `f` to each
/// example and stacking the results, without a loop: each primitive is
/// replaced by its batched form, following JAX's batching rules.
///
/// # Errors
///
/// Returns an error if `in_axes` does not match the inputs of `f`, or if a
/// primitive cannot be batched ([`Error::Unsupported`]).
///
/// # Examples
///
/// ```
/// use ruxla_ir::{AVal, Atom, DType, Eqn, Function, Params, Var};
///
/// // f(x) = sin(x) for x: f32[3]
/// let x = Var::new(AVal::new([3], DType::F32));
/// let y = Var::new(AVal::new([3], DType::F32));
/// let f = Function {
///     invars: vec![x.clone()],
///     eqns: vec![Eqn {
///         prim: ruxla_prims::SIN,
///         inputs: vec![Atom::Var(x)],
///         params: Params::None,
///         outputs: vec![y.clone()],
///         loc: None,
///     }],
///     outvars: vec![Atom::Var(y)],
///     ..Function::default()
/// };
/// let (g, out_axes) = ruxla_transforms::vmap(&f, &[Some(1)], 5).unwrap();
/// assert_eq!(g.in_avals()[0], AVal::new([3, 5], DType::F32));
/// assert_eq!(g.out_avals()[0], AVal::new([5, 3], DType::F32));
/// assert_eq!(out_axes, [Some(0)]);
/// ```
pub fn vmap(
    f: &Function,
    in_axes: &[Option<usize>],
    axis_size: usize,
) -> Result<(Function, Vec<Option<usize>>)> {
    batch(f, in_axes, &vec![OutSpec::Free; f.outvars.len()], axis_size)
}

/// [`vmap`] with the batch dimension of each output: `Some(d)` puts it at
/// dimension `d` (broadcasting outputs that do not depend on the batched
/// inputs), and `None` requires the output to be the same for every example.
///
/// # Errors
///
/// Returns the errors of [`vmap`], and an error if an output with `None`
/// depends on the batched inputs.
pub fn vmap_with_out_axes(
    f: &Function,
    in_axes: &[Option<usize>],
    out_axes: &[Option<usize>],
    axis_size: usize,
) -> Result<Function> {
    let specs: Vec<OutSpec> = out_axes
        .iter()
        .map(|a| a.map_or(OutSpec::Unbatched, OutSpec::At))
        .collect();
    Ok(batch(f, in_axes, &specs, axis_size)?.0)
}
