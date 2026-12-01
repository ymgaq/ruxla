//! Checks of `vmap` against a loop: batching a function must give the same
//! results as applying it to each example and stacking the results.

use ruxla_ir::{Function, HostArray};
use ruxla_pjrt::Client;

use crate::opinfo::{
    Failure, OpInfo, Sample, catch, compare, compare_bits, run_with_xla, sample_function,
    xla_tolerance,
};
use crate::rng::Rng;

/// Stacks arrays of the same type and shape along a new dimension `axis`.
///
/// # Panics
///
/// Panics if `xs` is empty, if the arrays differ in type or shape, or if
/// `axis` is greater than their rank.
pub fn stack(xs: &[HostArray], axis: usize) -> HostArray {
    let first = &xs[0];
    let dims = first.shape().dims();
    assert!(axis <= dims.len(), "axis {axis} is out of range");
    let size = first.dtype().size_in_bytes();
    let outer: usize = dims[..axis].iter().product();
    let inner: usize = dims[axis..].iter().product::<usize>() * size;
    let bytes: Vec<Vec<u8>> = xs
        .iter()
        .map(|x| {
            assert_eq!(x.aval(), first.aval(), "stacked arrays must agree");
            x.to_bytes()
        })
        .collect();
    let mut out = Vec::with_capacity(outer * inner * xs.len());
    for o in 0..outer {
        for b in &bytes {
            out.extend_from_slice(&b[o * inner..(o + 1) * inner]);
        }
    }
    let mut shape = dims.to_vec();
    shape.insert(axis, xs.len());
    HostArray::from_bytes(&out, shape, first.dtype()).expect("the bytes of the stacked arrays")
}

/// Checks that `vmap(f)` agrees with a loop over examples, for a function
/// `f` and the arguments of each example (all with the same types).
///
/// `in_axes[i]` batches argument `i` along that dimension, or, if `None`,
/// uses the argument of the first example for every example. The batched
/// function must be well typed, and its results with the interpreter must
/// equal, bit for bit, the stacked results of the interpreter on each
/// example; the native backend ([`ruxla_core::eval_native`]) must give the
/// same bits as the interpreter on the batched function.
///
/// # Errors
///
/// Returns a description of the first disagreement.
pub fn check_vmap(
    f: &Function,
    examples: &[Vec<HostArray>],
    in_axes: &[Option<usize>],
) -> Result<(), String> {
    run_vmap(f, examples, in_axes, None, false)
}

/// [`check_vmap`], and also runs the batched function with XLA, which must
/// agree with the interpreter within [`xla_tolerance`] (or `tolerance` for
/// floats, if it is looser).
///
/// # Errors
///
/// Returns a description of the first disagreement.
pub fn check_vmap_xla(
    client: &Client,
    f: &Function,
    examples: &[Vec<HostArray>],
    in_axes: &[Option<usize>],
    tolerance: Option<(f64, f64)>,
) -> Result<(), String> {
    run_vmap(f, examples, in_axes, Some((client, tolerance)), false)
}

/// [`check_vmap`] for a function that only XLA runs (`extern_call`): the
/// batched function and the loop both run with XLA.
///
/// # Errors
///
/// Returns a description of the first disagreement.
pub fn check_vmap_xla_only(
    client: &Client,
    f: &Function,
    examples: &[Vec<HostArray>],
    in_axes: &[Option<usize>],
    tolerance: Option<(f64, f64)>,
) -> Result<(), String> {
    run_vmap(f, examples, in_axes, Some((client, tolerance)), true)
}

fn run_vmap(
    f: &Function,
    examples: &[Vec<HostArray>],
    in_axes: &[Option<usize>],
    xla: Option<(&Client, Option<(f64, f64)>)>,
    xla_only: bool,
) -> Result<(), String> {
    let n = examples.len();
    let (g, out_axes) =
        ruxla_transforms::vmap(f, in_axes, n).map_err(|e| format!("vmap failed: {e}"))?;
    g.check()
        .map_err(|e| format!("vmap made an ill-typed function: {e}\n{g}"))?;

    // Each example, with unbatched arguments taken from the first example.
    let example_args = |i: usize| -> Vec<HostArray> {
        examples[i]
            .iter()
            .zip(in_axes)
            .enumerate()
            .map(|(j, (x, axis))| match axis {
                Some(_) => x.clone(),
                None => examples[0][j].clone(),
            })
            .collect()
    };
    // The reference: the interpreter, or XLA for XLA-only functions.
    let run = |f: &Function, args: &[HostArray]| -> Result<Vec<HostArray>, String> {
        match xla {
            Some((client, _)) if xla_only => run_with_xla(client, f, args),
            _ => catch(|| ruxla_interp::eval(f, args))?.map_err(|e| e.to_string()),
        }
    };
    let expected: Vec<Vec<HostArray>> = (0..n)
        .map(|i| run(f, &example_args(i)))
        .collect::<Result<_, _>>()
        .map_err(|e| format!("the function fails on an example: {e}"))?;
    let args: Vec<HostArray> = in_axes
        .iter()
        .enumerate()
        .map(|(j, axis)| match axis {
            Some(d) => {
                let column: Vec<HostArray> = examples.iter().map(|e| e[j].clone()).collect();
                stack(&column, *d)
            }
            None => examples[0][j].clone(),
        })
        .collect();
    let actual = run(&g, &args).map_err(|e| format!("the batched function fails: {e}\n{g}"))?;

    for (k, (out, axis)) in actual.iter().zip(&out_axes).enumerate() {
        let wanted: Vec<HostArray> = match axis {
            Some(d) => {
                let column: Vec<HostArray> = expected.iter().map(|e| e[k].clone()).collect();
                vec![stack(&column, *d)]
            }
            None => expected.iter().map(|e| e[k].clone()).collect(),
        };
        for want in &wanted {
            compare_bits(out, want)
                .map_err(|e| format!("output {k} differs from the loop: {e}\n{g}"))?;
        }
    }

    if xla_only {
        return Ok(());
    }
    let native = catch(|| ruxla_core::eval_native(&g, &args))?
        .map_err(|e| format!("native backend: {e}\n{g}"))?;
    for (k, (a, i)) in native.iter().zip(&actual).enumerate() {
        compare_bits(a, i).map_err(|e| {
            format!("output {k}: the native backend differs from the interpreter: {e}\n{g}")
        })?;
    }

    if let Some((client, tolerance)) = xla {
        let outs = run_with_xla(client, &g, &args)?;
        for (k, (a, e)) in outs.iter().zip(&actual).enumerate() {
            let (rtol, atol) = xla_tolerance(e.dtype());
            let (rtol, atol) = match tolerance {
                Some((r, a)) if e.dtype().is_inexact() => (rtol.max(r), atol.max(a)),
                _ => (rtol, atol),
            };
            compare(a, e, rtol, atol)
                .map_err(|e| format!("output {k}: XLA differs from the interpreter: {e}\n{g}"))?;
        }
    }
    Ok(())
}

/// The choices of input axes for arguments of the given ranks: all batched
/// at dimension 0, all batched at their last dimension, and two mixes with
/// unbatched arguments (alternating `None` and a batched dimension).
fn in_axes_choices(ranks: &[usize]) -> Vec<Vec<Option<usize>>> {
    let mut choices: Vec<Vec<Option<usize>>> = vec![
        ranks.iter().map(|_| Some(0)).collect(),
        ranks.iter().map(|&r| Some(r)).collect(),
        ranks
            .iter()
            .enumerate()
            .map(|(i, _)| (i % 2 == 1).then_some(0))
            .collect(),
        ranks
            .iter()
            .enumerate()
            .map(|(i, &r)| (i % 2 == 0).then_some(r))
            .collect(),
    ];
    choices.retain(|c| c.iter().any(Option::is_some));
    let mut unique: Vec<Vec<Option<usize>>> = Vec::new();
    for c in choices {
        if !unique.contains(&c) {
            unique.push(c);
        }
    }
    unique
}

/// Whether two samples can be examples of one batch: the same parameters
/// and argument types.
fn compatible(a: &Sample, b: &Sample) -> bool {
    a.params == b.params
        && a.args.len() == b.args.len()
        && a.args
            .iter()
            .zip(&b.args)
            .all(|(x, y)| x.aval() == y.aval())
}

/// Runs [`check_vmap`] (and [`check_vmap_xla`] with a client) on the samples
/// of `info` for its declared element types, and returns the failures.
///
/// The `axis_size` examples of a sample are made from samples drawn with
/// different seeds, so that random arguments differ between examples.
/// Example `i` takes, if they are compatible (the same parameters and
/// argument types), the next `i`-th sample (so that, for instance, `cond`
/// gets different indices and `while` different trip counts), or else the
/// same sample. Index arguments stay valid because each example is a sample.
fn check_samples(
    info: &OpInfo,
    seed: u64,
    axis_size: usize,
    client: Option<&Client>,
) -> Vec<Failure> {
    let mut failures = Vec::new();
    // XLA-only primitives are checked only with XLA.
    if info.xla_only && client.is_none() {
        return failures;
    }
    for &dtype in &info.dtypes {
        let mut fail = |sample: String, message: String| {
            failures.push(Failure {
                op: info.name(),
                dtype,
                sample,
                message,
            });
        };
        let draws = catch(|| {
            (0..axis_size as u64)
                .map(|i| (info.samples)(&mut Rng::new(seed.wrapping_add(i * 7919)), dtype))
                .collect::<Vec<_>>()
        });
        let draws = match draws {
            Ok(d) if !d.is_empty() => d,
            Ok(_) => continue,
            Err(message) => {
                fail(String::from("(creating samples)"), message);
                continue;
            }
        };
        let count = draws[0].len();
        for (s, sample) in draws[0].iter().enumerate() {
            // XLA's fused loops divide by multiplying with the reciprocal and
            // flush subnormals to zero, so `x / y` near the ends of the range
            // (such as `inf / 3e38`) differs once a transpose or broadcast is
            // fused with it. `check_op_xla` covers these values unbatched.
            if client.is_some() && sample.name == "edge values" {
                continue;
            }
            let f = match sample_function(info, sample) {
                Ok(f) => f,
                Err(message) => {
                    fail(format!("{sample:?}"), message);
                    continue;
                }
            };
            let examples: Vec<Vec<HostArray>> = draws
                .iter()
                .enumerate()
                .map(|(i, samples)| {
                    let candidates = [samples.get((s + i) % count), samples.get(s)];
                    candidates
                        .into_iter()
                        .flatten()
                        .find(|c| samples.len() == count && compatible(c, sample))
                        .unwrap_or(sample)
                        .args
                        .clone()
                })
                .collect();
            let ranks: Vec<usize> = sample.args.iter().map(|x| x.shape().rank()).collect();
            for in_axes in in_axes_choices(&ranks) {
                let result = match client {
                    None => check_vmap(&f, &examples, &in_axes),
                    Some(c) if info.xla_only => {
                        check_vmap_xla_only(c, &f, &examples, &in_axes, info.xla_tolerance)
                    }
                    Some(c) => check_vmap_xla(c, &f, &examples, &in_axes, info.xla_tolerance),
                };
                if let Err(message) = result {
                    fail(format!("{sample:?} with in_axes {in_axes:?}"), message);
                }
            }
        }
    }
    failures
}

/// Checks `vmap` of every sample of `info` for its declared element types
/// against a loop over `axis_size` examples, with the interpreter and the
/// native backend, for several choices of input axes. Returns the failures.
pub fn check_op_vmap(info: &OpInfo, seed: u64, axis_size: usize) -> Vec<Failure> {
    check_samples(info, seed, axis_size, None)
}

/// [`check_op_vmap`], also running the batched functions with XLA.
///
/// Samples named `edge values` are left out: XLA computes the extremes of
/// the range differently once the batching transposes or broadcasts are
/// fused with the operation (see the source).
pub fn check_op_vmap_xla(
    info: &OpInfo,
    seed: u64,
    axis_size: usize,
    client: &Client,
) -> Vec<Failure> {
    check_samples(info, seed, axis_size, Some(client))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stack_inserts_a_dimension() {
        let a = HostArray::from_vec(vec![1i32, 2, 3, 4], [2, 2]);
        let b = HostArray::from_vec(vec![5i32, 6, 7, 8], [2, 2]);
        let s = stack(&[a.clone(), b.clone()], 0);
        assert_eq!(s.to_vec::<i32>().unwrap(), [1, 2, 3, 4, 5, 6, 7, 8]);
        let s = stack(&[a.clone(), b.clone()], 1);
        assert_eq!(s.shape().dims(), [2, 2, 2]);
        assert_eq!(s.to_vec::<i32>().unwrap(), [1, 2, 5, 6, 3, 4, 7, 8]);
        let s = stack(&[a, b], 2);
        assert_eq!(s.to_vec::<i32>().unwrap(), [1, 5, 2, 6, 3, 7, 4, 8]);
        let s = stack(&[HostArray::scalar(1.5f32), HostArray::scalar(2.5f32)], 0);
        assert_eq!(s.to_vec::<f32>().unwrap(), [1.5, 2.5]);
    }

    #[test]
    fn in_axes_include_unbatched_arguments() {
        assert_eq!(
            in_axes_choices(&[1, 0]),
            [
                vec![Some(0), Some(0)],
                vec![Some(1), Some(0)],
                vec![None, Some(0)],
                vec![Some(1), None],
            ]
        );
        assert_eq!(in_axes_choices(&[0]), [vec![Some(0)]]);
    }
}
