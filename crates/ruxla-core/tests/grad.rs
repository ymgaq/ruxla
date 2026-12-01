//! `grad`, `value_and_grad`, `jvp`, and `vjp` on generic programs: the
//! derivatives match finite differences of the same programs run natively.

use std::path::PathBuf;

use ruxla_core::runtime::{self, Platform};
use ruxla_core::{
    Array, Backend, F64, I32, Native, Trace, grad, interpret, jit, jnp, jvp, lax, make_ir,
    value_and_grad, vjp,
};

type Params<B> = (Array<B, f64>, Array<B, f64>, Array<B, f64>, F64<B>);

/// The mean squared error of a two-layer network.
fn loss<B: Backend>(
    (w1, b1, w2, b2): &Params<B>,
    x: &Array<B, f64>,
    y: &Array<B, f64>,
) -> Array<B, f64> {
    let h = jnp::tanh(&(jnp::matmul(x, w1) + b1.clone()));
    let pred = jnp::matmul(&h, w2) + *b2;
    let d = pred - y.clone();
    jnp::mean(&(d.clone() * d), jnp::ALL)
}

fn array(seed: u64, shape: &[usize]) -> Array<Native, f64> {
    let n: usize = shape.iter().product();
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let data = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 2000) as f64 / 1000.0 - 1.0
        })
        .collect();
    Array::from_vec(data, shape.to_vec())
}

fn params() -> Params<Native> {
    (
        array(1, &[3, 4]),
        array(2, &[4]),
        array(3, &[4]),
        F64::new(0.3),
    )
}

fn data() -> (Array<Native, f64>, Array<Native, f64>) {
    (array(4, &[5, 3]), array(5, &[5]))
}

/// Central differences of `f` with respect to every element of `p`.
fn finite_differences(p: &Params<Native>, f: impl Fn(&Params<Native>) -> f64) -> Vec<f64> {
    let eps = 1e-6;
    let leaves = ruxla_core::leaves(p);
    let mut out = Vec::new();
    for (i, l) in leaves.iter().enumerate() {
        let v = l.to_vec::<f64>().expect("f64");
        for j in 0..v.len() {
            let at = |d: f64| {
                let mut ls = leaves.clone();
                let mut w = v.clone();
                w[j] += d;
                ls[i] = ruxla_ir::HostArray::from_vec(w, l.shape().clone());
                f(&ruxla_core::Tree::unflatten_like(p, &mut ls.into_iter()))
            };
            out.push((at(eps) - at(-eps)) / (2.0 * eps));
        }
    }
    out
}

fn flat(p: &Params<Native>) -> Vec<f64> {
    ruxla_core::leaves(p)
        .iter()
        .flat_map(|l| l.to_vec::<f64>().expect("f64"))
        .collect()
}

fn assert_close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tol * x.abs().max(y.abs()).max(1.0),
            "element {i}: {x} vs {y}"
        );
    }
}

#[test]
fn grad_of_an_mlp_matches_finite_differences() {
    let (x, y) = data();
    let p = params();
    let f = value_and_grad(
        |p: Params<Trace>, (x, y): (Array<Trace, f64>, Array<Trace, f64>)| loss(&p, &x, &y),
    );
    let (value, g) = f.call(&p, &(x.clone(), y.clone()));
    assert_eq!(value.to_vec(), loss(&p, &x, &y).to_vec());
    let fd = finite_differences(&p, |p| loss(p, &x, &y).to_vec()[0]);
    assert_close(&flat(&g), &fd, 1e-6);
}

#[test]
fn grad_through_scan_and_cond() {
    // A recurrent network unrolled by scan, with a branch per step.
    fn rnn<B: Backend>(w: &Array<B, f64>, xs: &Array<B, f64>) -> Array<B, f64> {
        let h0 = jnp::zeros::<B, f64>([3]);
        let (h, ys) = lax::scan(
            |(i, h): (I32<B>, Array<B, f64>), x: Array<B, f64>| {
                let a = jnp::matmul(w, &h) + x;
                let h = lax::cond(
                    (i % 2).eq(0),
                    |a: Array<B, f64>| jnp::tanh(&a),
                    |a| a.sin(),
                    a,
                );
                ((i + 1, h.clone()), jnp::sum(&(h.clone() * h), jnp::ALL))
            },
            (I32::<B>::new(0), h0),
            xs.clone(),
            4,
        );
        jnp::sum(&h.1, jnp::ALL) + jnp::mean(&ys, jnp::ALL)
    }
    let w = array(6, &[3, 3]);
    let xs = array(7, &[4, 3]);
    let g = grad(|w: Array<Trace, f64>, xs: Array<Trace, f64>| rnn(&w, &xs)).call(&w, &xs);
    let p: Params<Native> = (w.clone(), array(8, &[0]), array(9, &[0]), F64::new(0.0));
    let fd = finite_differences(&p, |p| rnn(&p.0, &xs).to_vec()[0]);
    assert_close(&g.to_vec(), &fd[..9], 1e-6);
}

#[test]
fn auxiliary_outputs_are_returned_and_not_differentiated() {
    let f = value_and_grad(|x: F64<Trace>, (): ()| (x * x, x.sin()));
    let ((v, aux), g) = f.call(&F64::new(2.0), &());
    assert_eq!(
        (v.value(), aux.value(), g.value()),
        (4.0, 2.0f64.sin(), 4.0)
    );
}

#[test]
fn jvp_and_vjp_agree() {
    let f = |(a, b): (Array<Trace, f64>, F64<Trace>)| {
        (
            jnp::sin(&a) * b,
            jnp::sum(&(a.clone() * a), jnp::ALL).to_scalar(),
        )
    };
    let a = array(10, &[4]);
    let b = F64::new(1.5);
    let (ta, tb) = (array(11, &[4]), F64::new(-0.5));
    let (out, t) = jvp(f).call(&(a.clone(), b), &(ta.clone(), tb));
    let (out2, (ca, cb)) = vjp(f).call(&(a.clone(), b), &(array(12, &[4]), F64::new(0.7)));
    assert_eq!(out.0.to_vec(), out2.0.to_vec());
    // <ct, J t> = <J^T ct, t>
    let ct = (array(12, &[4]).to_vec(), 0.7);
    let lhs: f64 =
        ct.0.iter()
            .zip(t.0.to_vec())
            .map(|(c, v)| c * v)
            .sum::<f64>()
            + ct.1 * t.1.value();
    let rhs: f64 = ca
        .to_vec()
        .iter()
        .zip(ta.to_vec())
        .map(|(c, v)| c * v)
        .sum::<f64>()
        + cb.value() * tb.value();
    assert!((lhs - rhs).abs() < 1e-12, "{lhs} vs {rhs}");
}

#[test]
fn grad_inside_a_trace_captures_values() {
    // The gradient step of gradient descent, traced: `y` is captured by the
    // differentiated function and not differentiated.
    let (x, y) = data();
    let p = params();
    let step = |(p, x, y): (Params<Trace>, Array<Trace, f64>, Array<Trace, f64>)| {
        let g = grad(|p: Params<Trace>, x: Array<Trace, f64>| loss(&p, &x, &y))
            .call_traced(p.clone(), x);
        (
            p.0 - g.0 * 0.1,
            p.1 - g.1 * 0.1,
            p.2 - g.2 * 0.1,
            p.3 - g.3 * 0.1,
        )
    };
    let ir = make_ir(step, &(p.clone(), x.clone(), y.clone()));
    assert!(ir.to_string().contains("value_and_grad"));
    let out = interpret(step, &(p.clone(), x.clone(), y.clone()));
    let g =
        grad(|p: Params<Trace>, (x, y): (Array<Trace, f64>, Array<Trace, f64>)| loss(&p, &x, &y))
            .call(&p, &(x, y));
    let expected: Vec<f64> = flat(&p)
        .iter()
        .zip(flat(&g))
        .map(|(a, b)| a - b * 0.1)
        .collect();
    assert_close(&flat(&out), &expected, 1e-12);
}

fn setup() {
    let path = std::env::var_os("RUXLA_PJRT_CPU_PLUGIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../.cache/pjrt")
                .join(ruxla_core::runtime::Platform::Cpu.plugin_file())
        });
    runtime::set_plugin_path(Platform::Cpu, path);
}

#[test]
#[ignore = "needs the PJRT CPU plugin"]
fn grad_with_xla_matches_the_interpreter() {
    setup();
    let (x, y) = data();
    let p = params();
    let f = value_and_grad(
        |p: Params<Trace>, (x, y): (Array<Trace, f64>, Array<Trace, f64>)| loss(&p, &x, &y),
    );
    let (v1, g1) = f.call(&p, &(x.clone(), y.clone()));
    let (v2, g2) = f.call_xla(&p, &(x.clone(), y.clone())).unwrap();
    assert_close(&v1.to_vec(), &v2.to_vec(), 1e-12);
    assert_close(&flat(&g1), &flat(&g2), 1e-12);
    // A jitted step with the gradient inside.
    let step = jit(
        |(p, x, y): (Params<Trace>, Array<Trace, f64>, Array<Trace, f64>)| {
            grad(
                |p: Params<Trace>, (x, y): (Array<Trace, f64>, Array<Trace, f64>)| loss(&p, &x, &y),
            )
            .call_traced(p, (x, y))
        },
    );
    let g3 = step.call(&(p, x, y));
    assert_close(&flat(&g1), &flat(&g3), 1e-12);
}

/// `sin` whose JVP rule deliberately gives `2 t`, to see that the rule is
/// used.
fn odd_sin<B: Backend>(x: Array<B, f64>) -> Array<B, f64> {
    lax::custom_jvp(
        |x: Array<B, f64>| jnp::sin(&x),
        |x: Array<B, f64>, t: Array<B, f64>| (jnp::sin(&x), t * 2.0),
        x,
    )
}

#[test]
fn custom_jvp_rules_are_used_in_both_modes() {
    let x = array(13, &[3]);
    assert_eq!(odd_sin(x.clone()).to_vec(), jnp::sin(&x).to_vec());
    let f = |x: Array<Trace, f64>| odd_sin(x);
    let (_, t) = jvp(f).call(&x, &array(14, &[3]));
    assert_eq!(t.to_vec(), (array(14, &[3]) * 2.0).to_vec());
    let g = grad(|x: Array<Trace, f64>, (): ()| jnp::sum(odd_sin(x), jnp::ALL)).call(&x, &());
    assert_eq!(g.to_vec(), [2.0; 3]);
    // Under vmap, in either order.
    let per_example = |x: Array<Trace, f64>| {
        ruxla_core::vmap(|x: Array<Trace, f64>| {
            grad(|x: Array<Trace, f64>, (): ()| odd_sin(x)).call_traced(x, ())
        })
        .call_traced(x)
    };
    assert_eq!(interpret(per_example, &x).to_vec(), [2.0; 3]);
    let g = grad(|x: Array<Trace, f64>, (): ()| {
        jnp::sum(
            ruxla_core::vmap(|x: Array<Trace, f64>| odd_sin(x)).call_traced(x),
            jnp::ALL,
        )
    })
    .call(&x, &());
    assert_eq!(g.to_vec(), [2.0; 3]);
}

#[test]
fn custom_jvp_functions_can_capture_values() {
    // `c * x` with the rule `c * t`; `c` is captured and not differentiated.
    let f = |(x, c): (F64<Trace>, F64<Trace>)| {
        lax::custom_jvp(
            |x: F64<Trace>| x * c,
            |x: F64<Trace>, t: F64<Trace>| (x * c, t * c),
            x,
        )
    };
    let g = grad(|x: F64<Trace>, c: F64<Trace>| f((x, c))).call(&F64::new(2.0), &F64::new(3.0));
    assert_eq!(g.value(), 3.0);
}

#[test]
fn custom_vjp_rules_are_used_in_reverse_mode() {
    // The identity, with the cotangent scaled by 10.
    fn scaled<B: Backend>(x: Array<B, f64>) -> Array<B, f64> {
        lax::custom_vjp(
            |x| x,
            |x: Array<B, f64>| (x, ()),
            |(), g: Array<B, f64>| g * 10.0,
            x,
        )
    }
    let x = array(15, &[4]);
    assert_eq!(scaled(x.clone()).to_vec(), x.to_vec());
    let g =
        grad(|x: Array<Trace, f64>, (): ()| jnp::sum(jnp::sin(scaled(x)), jnp::ALL)).call(&x, &());
    let expected: Vec<f64> = x.to_vec().iter().map(|v| 10.0 * v.cos()).collect();
    assert_close(&g.to_vec(), &expected, 1e-12);
    // Residuals from the forward pass: d/dx x^3 computed as 3 r with r = x^2.
    fn cube<B: Backend>(x: F64<B>) -> F64<B> {
        lax::custom_vjp(
            |x: F64<B>| x * x * x,
            |x: F64<B>| (x * x * x, x * x),
            |r: F64<B>, g: F64<B>| g * r * 3.0,
            x,
        )
    }
    let g = grad(|x: F64<Trace>, (): ()| cube(x)).call(&F64::new(2.0), &());
    assert_eq!(g.value(), 12.0);
}

#[test]
fn checkpoint_recomputes_and_gives_the_same_gradient() {
    let x = array(16, &[5]);
    let f = |x: Array<Trace, f64>, (): ()| {
        let y = lax::checkpoint(|x: Array<Trace, f64>| jnp::sin(jnp::sin(&x)), x);
        jnp::sum(y.clone() * y, jnp::ALL)
    };
    let plain = |x: Array<Trace, f64>, (): ()| {
        let y = jnp::sin(jnp::sin(&x));
        jnp::sum(y.clone() * y, jnp::ALL)
    };
    let g1 = grad(f).call(&x, &());
    let g2 = grad(plain).call(&x, &());
    assert_close(&g1.to_vec(), &g2.to_vec(), 1e-15);
    // The backward pass recomputes `sin(x)` inside a checkpoint.
    let ir = value_and_grad(f).make_ir(&x, &()).to_string();
    assert!(ir.matches("checkpoint").count() >= 2, "{ir}");
}

#[test]
#[ignore = "needs the PJRT CPU plugin"]
fn custom_rules_and_checkpoint_run_on_xla() {
    setup();
    let x = array(17, &[3]);
    let f = |x: Array<Trace, f64>, (): ()| {
        let y = lax::checkpoint(|x: Array<Trace, f64>| odd_sin(x) * 3.0, x);
        let z = lax::custom_vjp(
            |y| y,
            |y: Array<Trace, f64>| (y, ()),
            |(), g: Array<Trace, f64>| g * 10.0,
            y,
        );
        jnp::sum(z, jnp::ALL)
    };
    let (v1, g1) = value_and_grad(f).call(&x, &());
    let (v2, g2) = value_and_grad(f).call_xla(&x, &()).unwrap();
    assert_eq!(g1.to_vec(), [60.0; 3]);
    assert_close(&v1.to_vec(), &v2.to_vec(), 1e-12);
    assert_eq!(g2.to_vec(), [60.0; 3]);
}
