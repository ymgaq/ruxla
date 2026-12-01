//! Checks of differentiation rules on the OpInfo samples: forward mode against
//! finite differences, and reverse mode against forward mode with the
//! inner-product test `<ct, J t> = <J^T ct, t>`.

use ruxla_ir::{
    AVal, Atom, DType, Eqn, Error, Function, GatherScatterMode, HostArray, Params, Var,
};
use ruxla_kernels::c128;

use crate::opinfo::{Failure, OpInfo, catch, sample_function};
use crate::rng::{Domain, Rng};

/// The result of [`check_op_ad`].
#[derive(Clone, Debug, Default)]
pub struct AdReport {
    /// The failures.
    pub failures: Vec<Failure>,
    /// The number of samples checked.
    pub checked: usize,
    /// Whether a rule was missing (the primitive is not differentiable yet).
    pub unsupported: bool,
    /// Whether only forward mode is supported (a transpose rule was
    /// missing; the samples were checked in forward mode only).
    pub forward_only: bool,
    /// Whether only reverse mode is supported (forward-mode evaluation was
    /// rejected, as for `custom_vjp_call`; reverse mode was checked against
    /// finite differences).
    pub reverse_only: bool,
}

/// What [`check_sample`] did.
enum Outcome {
    /// Nothing to differentiate.
    Skipped,
    /// Checked in both modes.
    Checked,
    /// Checked in forward mode; reverse mode is not supported.
    ForwardOnly,
    /// Checked in reverse mode against finite differences; forward mode is
    /// not supported.
    ReverseOnly,
}

/// The elements as complex numbers (the imaginary parts of real numbers
/// are 0).
fn c128s(x: &HostArray) -> Vec<c128> {
    x.convert(DType::C128)
        .to_vec::<c128>()
        .expect("converted to c128")
}

/// The bilinear pairing `sum(re(a * b))` under which JAX's transposes are
/// transposes (the dot product for real numbers; complex numbers are not
/// conjugated).
fn dot(a: &[HostArray], b: &[HostArray]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            c128s(x)
                .iter()
                .zip(c128s(y))
                .map(|(p, q)| p.re * q.re - p.im * q.im)
                .sum::<f64>()
        })
        .sum()
}

/// `x + s * t` for float or complex arrays.
fn axpy(x: &HostArray, s: f64, t: &HostArray) -> HostArray {
    let v: Vec<c128> = c128s(x)
        .iter()
        .zip(c128s(t))
        .map(|(a, b)| c128::new(a.re + s * b.re, a.im + s * b.im))
        .collect();
    HostArray::from_vec(v, x.shape().clone()).convert(x.dtype())
}

fn is_unsupported(e: &Error) -> bool {
    matches!(e, Error::Unsupported { .. })
}

/// Checks the derivatives of the `f64` and `c128` samples of `info` (those
/// that the primitive accepts, except `edge values`, which include points
/// where functions are not differentiable).
///
/// Complex derivatives are checked as JAX defines them: forward mode
/// against finite differences along complex tangents (the derivative as a
/// map of the real and imaginary parts), and reverse mode with the pairing
/// `sum(re(a * b))`.
pub fn check_op_ad(info: &OpInfo, seed: u64) -> AdReport {
    let mut report = AdReport::default();
    if info.xla_only {
        return report;
    }
    let mut rng = Rng::new(seed);
    for dtype in [DType::F64, DType::C128] {
        check_op_ad_dtype(info, dtype, &mut rng, &mut report);
        if report.unsupported {
            break;
        }
    }
    report
}

fn check_op_ad_dtype(info: &OpInfo, dtype: DType, rng: &mut Rng, report: &mut AdReport) {
    let Ok(samples) = catch(|| (info.samples)(rng, dtype)) else {
        return;
    };
    for sample in samples {
        // Points where functions are not differentiable, or where finite
        // differences are meaningless.
        let finite = sample.args.iter().all(|a| {
            !a.dtype().is_inexact()
                || c128s(a)
                    .iter()
                    .all(|v| v.re.is_finite() && v.im.is_finite())
        });
        // `lo > hi` in `clamp`, where JAX's rules differ from the function.
        let unordered = info.prim == ruxla_prims::CLAMP && sample.name == "array bounds";
        // Samples with `PromiseInBounds` have out-of-bounds indices on
        // purpose (to check XLA's native behavior), which break the promise
        // that JAX's rules rely on: gather clamps them but its transpose,
        // a scatter, drops them, so the two are not transposes of each
        // other (in JAX as well).
        let broken_promise = matches!(
            sample.params,
            Params::Gather {
                mode: GatherScatterMode::PromiseInBounds,
                ..
            } | Params::Scatter {
                mode: GatherScatterMode::PromiseInBounds,
                ..
            }
        );
        // JAX has no VJP of max or min pooling with a window dilation
        // (`_select_and_gather_add_transpose`); these samples are checked
        // in forward mode by `windows_with_window_dilation_are_forward_only`.
        let dilated_chooser = info.prim != ruxla_prims::REDUCE_WINDOW_SUM
            && matches!(
                &sample.params,
                Params::ReduceWindow { window_dilation, .. }
                    | Params::SelectAndGatherAdd { window_dilation, .. }
                    if window_dilation.iter().any(|&d| d != 1)
            );
        // JAX does not differentiate the full `u` and `vt` of non-square
        // matrices either.
        let full_svd = matches!(
            sample.params,
            Params::Svd {
                full_matrices: true,
                compute_uv: true,
                ..
            }
        ) && {
            let d = sample.args[0].shape().dims();
            d[d.len() - 2] != d[d.len() - 1]
        };
        // Nor partial eigendecompositions, nor the vectors of partial
        // singular value decompositions.
        let partial = matches!(
            sample.params,
            Params::Eigh {
                subset_by_index: Some(_),
                ..
            } | Params::Svd {
                compute_uv: true,
                subset_by_index: Some(_),
                ..
            }
        );
        if sample.name.contains("edge")
            || !finite
            || unordered
            || broken_promise
            || dilated_chooser
            || full_svd
            || partial
        {
            continue;
        }
        let Ok(f) = sample_function(info, &sample) else {
            continue;
        };
        let f = gauge_invariant(f);
        match check_sample(&f, &sample.args, rng) {
            Ok(Outcome::Checked) => report.checked += 1,
            Ok(Outcome::ForwardOnly) => {
                report.checked += 1;
                report.forward_only = true;
            }
            Ok(Outcome::ReverseOnly) => {
                report.checked += 1;
                report.reverse_only = true;
            }
            Ok(Outcome::Skipped) => {}
            Err(Err(e)) if is_unsupported(&e) => {
                report.unsupported = true;
                return;
            }
            Err(e) => report.failures.push(Failure {
                op: info.name(),
                dtype,
                sample: format!("{sample:?}"),
                message: match e {
                    Ok(m) => m,
                    Err(e) => e.to_string(),
                },
            }),
        }
    }
}

/// The eigenvectors and singular vectors of complex matrices are defined up
/// to a phase per column, which the kernels fix one way (the component of
/// largest magnitude real and positive) and JAX's differentiation rules
/// another (`V^H dV` with a zero diagonal), as in JAX. Their derivatives are
/// checked through quantities that do not depend on the phases: for
/// `eigh`, the projectors `v_c v_c^H` of the columns (`[..., n, n, n]`) in
/// place of `v`; for `svd`, the products `u_c v_c^H` (`[..., k, m, n]`) in
/// place of `u` and `vt`. Other functions are returned as they are.
fn gauge_invariant(mut f: Function) -> Function {
    let [eqn] = &f.eqns[..] else {
        return f;
    };
    let complex = eqn
        .inputs
        .first()
        .is_some_and(|a| a.aval().dtype.is_complex());
    let prim = eqn.prim;
    if !complex || !(prim == ruxla_prims::EIGH || prim == ruxla_prims::SVD) {
        return f;
    }
    if prim == ruxla_prims::SVD && eqn.outputs.len() < 3 {
        return f;
    }
    let outs: Vec<Var> = eqn.outputs.clone();
    let rank = outs[0].aval().shape.rank();
    let product = |f: &mut Function, l: Atom, r: Atom, lb: usize, rb: usize| {
        // `out[..., c, i, j] = l[..., i, c] * r[..., c or j, ...]`: a batch of
        // outer products over the column `c`.
        let nb = l.aval().shape.rank() - 2;
        let batch: Vec<usize> = (0..nb).collect();
        let mut lhs_batch = batch.clone();
        lhs_batch.push(lb);
        let mut rhs_batch = batch;
        rhs_batch.push(rb);
        let params = Params::DotGeneral {
            dimension_numbers: ruxla_ir::DotDims {
                lhs_contracting: Vec::new(),
                rhs_contracting: Vec::new(),
                lhs_batch,
                rhs_batch,
            },
            precision: ruxla_ir::Precision::Highest,
            preferred_element_type: None,
        };
        let aval = ruxla_prims::DOT_GENERAL
            .abstract_eval(&[l.aval(), r.aval()], &params)
            .expect("an outer product")
            .remove(0);
        let out = Var::new(aval);
        f.eqns.push(Eqn {
            prim: ruxla_prims::DOT_GENERAL,
            inputs: vec![l, r],
            params,
            outputs: vec![out.clone()],
            loc: None,
        });
        out
    };
    if prim == ruxla_prims::EIGH {
        let (v, w) = (&outs[0], &outs[1]);
        let conj = Var::new(v.aval().clone());
        f.eqns.push(Eqn {
            prim: ruxla_prims::CONJ,
            inputs: vec![v.clone().into()],
            params: Params::None,
            outputs: vec![conj.clone()],
            loc: None,
        });
        let nb = rank - 2;
        let p = product(&mut f, v.clone().into(), conj.into(), nb + 1, nb + 1);
        f.outvars = vec![p.into(), w.clone().into()];
    } else {
        let (s, u, vt) = (&outs[0], &outs[1], &outs[2]);
        let nb = rank - 1;
        let q = product(&mut f, u.clone().into(), vt.clone().into(), nb + 1, nb);
        f.outvars = vec![s.clone().into(), q.into()];
    }
    f
}

/// Checks the derivatives of `f` at `args` (forward mode against finite
/// differences, reverse mode with the inner-product test) with random
/// tangents and cotangents from `seed`. Only outputs of type `f64` are
/// compared with finite differences.
///
/// # Errors
///
/// Returns a message describing the mismatch, or the error of the
/// transformations.
pub fn check_function_ad(f: &Function, args: &[HostArray], seed: u64) -> Result<(), String> {
    match check_sample(f, args, &mut Rng::new(seed)) {
        Ok(Outcome::Checked) => Ok(()),
        Ok(Outcome::Skipped) => Err(String::from("nothing to differentiate")),
        Ok(Outcome::ForwardOnly) => Err(String::from("reverse mode is not supported")),
        Ok(Outcome::ReverseOnly) => Err(String::from("forward mode is not supported")),
        Err(Ok(m)) => Err(m),
        Err(Err(e)) => Err(e.to_string()),
    }
}

/// The error is a message, or an error of the transformations
/// (`Unsupported` for a missing rule).
fn check_sample(
    f: &Function,
    args: &[HostArray],
    rng: &mut Rng,
) -> Result<Outcome, Result<String, Error>> {
    let diff: Vec<bool> = f
        .invars
        .iter()
        .map(|v| v.aval().dtype.is_inexact())
        .collect();
    let out_diff: Vec<bool> = f
        .outvars
        .iter()
        .map(|a| a.aval().dtype.is_inexact())
        .collect();
    if !diff.contains(&true) || !out_diff.contains(&true) {
        return Ok(Outcome::Skipped);
    }
    let tangents: Vec<HostArray> = f
        .invars
        .iter()
        .zip(&diff)
        .filter(|(_, d)| **d)
        .map(|(v, _)| {
            let a: &AVal = v.aval();
            rng.array(a.shape.clone(), a.dtype, Domain::Any)
        })
        .collect();
    let eval = |g: &Function, a: &[HostArray]| ruxla_interp::eval(g, a).map_err(Err);

    let n_out = f.outvars.len();
    let eps = 1e-6;
    let shifted = |s: f64| -> Vec<HostArray> {
        let mut k = 0;
        args.iter()
            .zip(&diff)
            .map(|(x, &d)| {
                if d {
                    k += 1;
                    axpy(x, s, &tangents[k - 1])
                } else {
                    x.clone()
                }
            })
            .collect()
    };
    let plus = eval(f, &shifted(eps))?;
    let minus = eval(f, &shifted(-eps))?;
    let fd = |i: usize| -> Vec<c128> {
        c128s(&plus[i])
            .iter()
            .zip(c128s(&minus[i]))
            .map(|(p, m)| c128::new((p.re - m.re) / (2.0 * eps), (p.im - m.im) / (2.0 * eps)))
            .collect()
    };

    // Forward mode against central differences. A primitive that only
    // reverse mode supports rejects the evaluation; its reverse mode is
    // then checked against the finite differences.
    let (g, nonzero) = ruxla_transforms::jvp(f, &diff, &out_diff).map_err(Err)?;
    let mut jvp_args = args.to_vec();
    jvp_args.extend(tangents.iter().cloned());
    let (jt, nonzero, reverse_only) = match ruxla_interp::eval(&g, &jvp_args) {
        Ok(out) => (out[n_out..].to_vec(), nonzero, false),
        Err(e) if is_unsupported(&e) => {
            let jt = (0..n_out)
                .filter(|&i| out_diff[i])
                .map(|i| {
                    let a = f.outvars[i].aval();
                    HostArray::from_vec(fd(i), a.shape.clone()).convert(a.dtype)
                })
                .collect();
            (jt, out_diff.clone(), true)
        }
        Err(e) => return Err(Err(e)),
    };
    let mut k = 0;
    for (i, &d) in out_diff.iter().enumerate() {
        if reverse_only || !d || !nonzero[i] {
            continue;
        }
        // Lower-precision outputs round away differences of `eps`.
        if !matches!(f.outvars[i].aval().dtype, DType::F64 | DType::C128) {
            k += 1;
            continue;
        }
        let fd = fd(i);
        let got = c128s(&jt[k]);
        k += 1;
        for (j, (a, e)) in got.iter().zip(&fd).enumerate() {
            for (a, e) in [(a.re, e.re), (a.im, e.im)] {
                let scale = e.abs().max(a.abs()).max(1.0);
                if !((a - e).abs() <= 1e-5 * scale || (a.is_nan() && e.is_nan())) {
                    return Err(Ok(format!(
                        "output {i}, element {j}: JVP gives {a}, finite differences {e}"
                    )));
                }
            }
        }
    }

    // Reverse mode: <ct, J t> = <J^T ct, t>.
    let v = match ruxla_transforms::vjp(f, &diff) {
        Ok(v) => v,
        Err(e) if is_unsupported(&e) && !reverse_only => return Ok(Outcome::ForwardOnly),
        Err(e) => return Err(Err(e)),
    };
    let fwd = eval(&v.forward, args)?;
    let residuals = fwd[n_out..].to_vec();
    let cts: Vec<HostArray> = f
        .outvars
        .iter()
        .zip(&out_diff)
        .filter(|(_, d)| **d)
        .map(|(a, _)| {
            let a = a.aval();
            rng.array(a.shape.clone(), a.dtype, Domain::Any)
        })
        .collect();
    let mut back_args = residuals;
    back_args.extend(cts.iter().cloned());
    let jtct = eval(&v.backward, &back_args)?;
    // J t for every float output (zeros where the tangent is zero).
    let mut jt_all = Vec::new();
    let mut k = 0;
    for (i, &d) in out_diff.iter().enumerate() {
        if d {
            if nonzero[i] {
                jt_all.push(jt[k].clone());
                k += 1;
            } else {
                let a = f.outvars[i].aval();
                jt_all.push(HostArray::zeros(a.shape.clone(), a.dtype));
            }
        }
    }
    let lhs = dot(&cts, &jt_all);
    let rhs = dot(&jtct, &tangents);
    // Lower-precision intermediate values round the two sides differently.
    let tol = f
        .outvars
        .iter()
        .map(|a| match a.aval().dtype {
            DType::F16 => 1e-2,
            DType::BF16 => 1e-1,
            DType::F32 | DType::C64 => 1e-6,
            _ => 1e-9,
        })
        .fold(if reverse_only { 1e-5 } else { 1e-9 }, f64::max);
    if (lhs - rhs).abs() > tol * lhs.abs().max(rhs.abs()).max(1.0) {
        return Err(Ok(format!(
            "inner-product test: <ct, J t> = {lhs}, <J^T ct, t> = {rhs}"
        )));
    }
    Ok(if reverse_only {
        Outcome::ReverseOnly
    } else {
        Outcome::Checked
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ruxla_ir::{Atom, Literal, Params, Prim};
    use ruxla_prims as p;

    use super::*;
    use crate::ops::Builder;

    fn un(b: &mut Builder, prim: Prim, x: &Atom) -> Atom {
        b.apply(prim, std::slice::from_ref(x), Params::None)
            .remove(0)
    }

    fn bin(b: &mut Builder, prim: Prim, x: &Atom, y: &Atom) -> Atom {
        b.apply(prim, &[x.clone(), y.clone()], Params::None)
            .remove(0)
    }

    fn lit_i32(v: i32) -> Atom {
        Atom::Lit(Literal::new(HostArray::scalar(v)))
    }

    /// A function that applies one equation to its inputs.
    fn single(prim: Prim, in_avals: &[AVal], params: Params) -> Function {
        let f = Builder::function(in_avals, |b, ins| b.apply(prim, ins, params));
        Arc::unwrap_or_clone(f)
    }

    fn vec3() -> AVal {
        AVal::new([3], DType::F64)
    }

    fn branches() -> Vec<Arc<Function>> {
        let x = vec3();
        vec![
            Builder::function(&[x.clone(), x.clone()], |b, ins| {
                let s = un(b, p::SIN, &ins[0]);
                vec![bin(b, p::MUL, &s, &ins[1]), ins[0].clone()]
            }),
            Builder::function(&[x.clone(), x.clone()], |b, ins| {
                let sq = bin(b, p::MUL, &ins[0], &ins[0]);
                vec![bin(b, p::ADD, &sq, &ins[1]), ins[1].clone()]
            }),
            // The tangent of output 0 depends on other inputs here.
            Builder::function(&[x.clone(), x], |b, ins| {
                let e = un(b, p::EXP, &ins[0]);
                vec![ins[1].clone(), e]
            }),
        ]
    }

    #[test]
    fn cond_with_nonlinear_branches() {
        let mut rng = Rng::new(1);
        let f = single(
            p::COND,
            &[AVal::scalar(DType::I32), vec3(), vec3()],
            Params::Cond {
                branches: branches(),
            },
        );
        for i in [0, 1, 2] {
            let args = vec![
                HostArray::scalar(i),
                rng.array([3], DType::F64, Domain::Any),
                rng.array([3], DType::F64, Domain::Any),
            ];
            check_function_ad(&f, &args, 2).unwrap_or_else(|e| panic!("index {i}: {e}"));
        }
    }

    /// `h' = tanh(h * w + x)`, outputs `h' * h'` and `w`.
    fn rnn_body() -> Arc<Function> {
        let x = vec3();
        Builder::function(&[x.clone(), x.clone(), x], |b, ins| {
            let (w, h, x) = (&ins[0], &ins[1], &ins[2]);
            let hw = bin(b, p::MUL, h, w);
            let a = bin(b, p::ADD, &hw, x);
            let h2 = un(b, p::TANH, &a);
            let y = bin(b, p::MUL, &h2, &h2);
            vec![h2, y, w.clone()]
        })
    }

    #[test]
    fn scan_with_a_nonlinear_body() {
        let mut rng = Rng::new(3);
        for (length, reverse) in [(4, false), (4, true), (1, false), (0, false)] {
            let f = single(
                p::SCAN,
                &[vec3(), vec3(), AVal::new([length, 3], DType::F64)],
                Params::Scan {
                    body: rnn_body(),
                    length,
                    reverse,
                    num_consts: 1,
                    num_carry: 1,
                },
            );
            let args = vec![
                rng.array([3], DType::F64, Domain::Any),
                rng.array([3], DType::F64, Domain::Any),
                rng.array([length, 3], DType::F64, Domain::Any),
            ];
            check_function_ad(&f, &args, 4)
                .unwrap_or_else(|e| panic!("length {length}, reverse {reverse}: {e}"));
        }
    }

    #[test]
    fn scan_containing_cond_with_an_integer_carry() {
        // carry (i, h): h' = cond(i % 3, h, x), i' = i + 1; ys = h'.
        let x = vec3();
        let i = AVal::scalar(DType::I32);
        let body = Builder::function(&[i.clone(), x.clone(), x.clone()], |b, ins| {
            let (i, h, x) = (&ins[0], &ins[1], &ins[2]);
            let k = bin(b, p::REM, i, &lit_i32(3));
            let outs = b.apply(
                p::COND,
                &[k, h.clone(), x.clone()],
                Params::Cond {
                    branches: branches(),
                },
            );
            let next = bin(b, p::ADD, i, &lit_i32(1));
            vec![next, outs[0].clone(), outs[1].clone()]
        });
        let f = single(
            p::SCAN,
            &[i, x, AVal::new([5, 3], DType::F64)],
            Params::Scan {
                body,
                length: 5,
                reverse: false,
                num_consts: 0,
                num_carry: 2,
            },
        );
        let mut rng = Rng::new(5);
        let args = vec![
            HostArray::scalar(0i32),
            rng.array([3], DType::F64, Domain::Any),
            rng.array([5, 3], DType::F64, Domain::Any),
        ];
        check_function_ad(&f, &args, 6).unwrap();
    }

    #[test]
    fn while_is_differentiable_in_forward_mode() {
        let i = AVal::scalar(DType::I32);
        let x = vec3();
        let cond = Builder::function(&[i.clone(), x.clone()], |b, ins| {
            vec![bin(b, p::LT, &ins[0], &lit_i32(3))]
        });
        // x' = sin(x) * c
        let body = Builder::function(&[x.clone(), i.clone(), x.clone()], |b, ins| {
            let s = un(b, p::SIN, &ins[2]);
            vec![
                bin(b, p::ADD, &ins[1], &lit_i32(1)),
                bin(b, p::MUL, &s, &ins[0]),
            ]
        });
        let f = single(
            p::WHILE,
            &[x.clone(), i, x],
            Params::While {
                cond,
                body,
                cond_nconsts: 0,
                body_nconsts: 1,
            },
        );
        let mut rng = Rng::new(7);
        let args = vec![
            rng.array([3], DType::F64, Domain::Any),
            HostArray::scalar(0i32),
            rng.array([3], DType::F64, Domain::Any),
        ];
        assert_eq!(
            check_function_ad(&f, &args, 8),
            Err(String::from("reverse mode is not supported"))
        );
    }
}
