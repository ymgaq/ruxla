//! Tools for testing environments: agreement of the native backend, the
//! interpreter, and XLA, and of `vmap` with native loops.

use ruxla_core::random;
use ruxla_core::{Native, Trace, Tree, interpret, jit, leaves};
use ruxla_ir::{HostArray, Value};

use crate::{ActionValue, Environment, StepInput, StepOf};

/// Where [`check_backends`] runs the traced environment besides the
/// interpreter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Xla {
    /// Only the native backend and the interpreter.
    Skip,
    /// Also XLA, through [`jit`] (needs a PJRT plugin).
    Run,
}

/// Compares leaves: integers and booleans exactly, floats within a relative
/// tolerance (NaN equals NaN).
fn compare_leaves(what: &str, a: &[HostArray], b: &[HostArray], rtol: f64) -> Result<(), String> {
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        if x.aval() != y.aval() {
            return Err(format!("{what}: leaf {k} is {} and {}", x.aval(), y.aval()));
        }
        for i in 0..x.size() {
            let ok = match (x.get(i), y.get(i)) {
                (Value::Float(p), Value::Float(q)) => {
                    (p.is_nan() && q.is_nan()) || (p - q).abs() <= rtol * q.abs().max(1.0)
                }
                (p, q) => p == q,
            };
            if !ok {
                return Err(format!(
                    "{what}: leaf {k}, element {i}: {:?} vs {:?}",
                    x.get(i),
                    y.get(i)
                ));
            }
        }
    }
    Ok(())
}

/// Runs `steps` steps of `env` with the same keys and actions natively, as
/// IR with the interpreter, and optionally with XLA, comparing the results
/// of every step.
///
/// The native backend and the interpreter share their kernels, so they must
/// agree bit for bit; XLA must agree on integers and booleans and within a
/// small tolerance on floats. Each step starts from the native state, so
/// that differences in the last bits do not accumulate. Actions cycle
/// through the action space with a pseudo-random pattern.
///
/// # Errors
///
/// Returns a description of the first difference.
pub fn check_backends<E: Environment>(
    env: &E,
    steps: usize,
    seed: i64,
    xla: Xla,
) -> Result<(), String>
where
    E::State<Native>: Send + Sync,
    E::Params<Native>: Send + Sync,
    E::Obs<Native>: Send + Sync,
    E::State<Trace>: Send + Sync,
    E::Obs<Trace>: Send + Sync,
{
    let params = env.default_params::<Native>();
    let root = random::key::<Native>(seed);
    let (_, mut state) = env.reset(random::fold_in(&root, u32::MAX), &params);
    let step = |(k, s, a, p): StepInput<Trace, E>| env.step(k, &s, a, &p);
    let jitted = jit(step);
    let space = env.action_space();
    for i in 0..steps {
        let key = random::fold_in(&root, i as u32);
        let action = <E::Action<Native> as ActionValue<Native>>::pattern(&space, i as u64);
        let input = (key.clone(), state.clone(), action.clone(), params.clone());
        let native: StepOf<Native, E> = env.step(key, &state, action, &params);
        let expected = leaves(&native);
        let ir = interpret(step, &input);
        compare_leaves(
            &format!("step {i}, interpreter"),
            &leaves(&ir),
            &expected,
            0.0,
        )?;
        if xla == Xla::Run {
            let out = jitted.try_call(&input).map_err(|e| e.to_string())?;
            compare_leaves(&format!("step {i}, XLA"), &leaves(&out), &expected, 1e-5)?;
        }
        state = native.state;
    }
    Ok(())
}

/// Returns whether two pytrees of native values are equal bit for bit.
pub fn trees_equal<T: Tree<Native>>(a: &T, b: &T) -> bool {
    leaves(a)
        .iter()
        .zip(leaves(b).iter())
        .all(|(x, y)| x.aval() == y.aval() && x.to_bytes() == y.to_bytes())
}

/// Checks that the batched IR of `reset` and `step` (ruxla's `vmap`, which
/// JAX's `vmap` uses) gives the same results as running each of `n`
/// environments natively: bit for bit with the interpreter, and within a
/// small tolerance with XLA.
///
/// The environments start from different keys and take different actions
/// for `steps` steps, so that some episodes end and reset.
///
/// # Errors
///
/// Returns a description of the first difference.
pub fn check_vmap<E: Environment>(env: &E, n: usize, steps: usize, xla: Xla) -> Result<(), String>
where
    E::State<Native>: Send + Sync,
    E::Params<Native>: Send + Sync,
    E::Obs<Native>: Send + Sync,
{
    let params = env.default_params::<Native>();
    let root = random::key::<Native>(17);
    let keys: Vec<_> = (0..n).map(|i| random::fold_in(&root, i as u32)).collect();
    let reset = ruxla_core::vmap(
        |(k, p): (ruxla_core::random::Key<Trace>, E::Params<Trace>)| env.reset(k, &p),
    );
    let step = ruxla_core::vmap(|(k, s, a, p): crate::StepInput<Trace, E>| env.step(k, &s, a, &p));

    let inputs: Vec<_> = keys.iter().map(|k| (k.clone(), params.clone())).collect();
    let batched = reset.call(&inputs);
    let mut states = Vec::with_capacity(n);
    for (i, (b, k)) in batched.iter().zip(&keys).enumerate() {
        let native = env.reset(k.clone(), &params);
        compare_leaves(&format!("reset {i}"), &leaves(b), &leaves(&native), 0.0)?;
        states.push(native.1);
    }
    let space = env.action_space();
    for t in 0..steps {
        let inputs: Vec<_> = (0..n)
            .map(|i| {
                let key = random::fold_in(&keys[i], t as u32);
                let action = <E::Action<Native> as ActionValue<Native>>::pattern(
                    &space,
                    (t * 7 + i * 3) as u64,
                );
                (key, states[i].clone(), action, params.clone())
            })
            .collect();
        let batched = step.call(&inputs);
        let on_xla = match xla {
            Xla::Run => Some(step.call_xla(&inputs).map_err(|e| e.to_string())?),
            Xla::Skip => None,
        };
        for (i, (k, s, a, p)) in inputs.into_iter().enumerate() {
            let native = env.step(k, &s, a, &p);
            let expected = leaves(&native);
            compare_leaves(
                &format!("step {t}, env {i}, vmap"),
                &leaves(&batched[i]),
                &expected,
                0.0,
            )?;
            if let Some(out) = &on_xla {
                compare_leaves(
                    &format!("step {t}, env {i}, vmap on XLA"),
                    &leaves(&out[i]),
                    &expected,
                    1e-5,
                )?;
            }
            states[i] = native.state;
        }
    }
    Ok(())
}
