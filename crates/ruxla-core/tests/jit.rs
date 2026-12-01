//! `jit`: the same generic programs give the same results natively and with
//! XLA.
//!
//! These tests need the PJRT CPU plugin, which `scripts/fetch-pjrt-plugins.sh`
//! puts in `.cache/pjrt/`. Run them with `cargo test -- --ignored`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use ruxla_core::runtime::{self, Platform};
use ruxla_core::{
    Array, Backend, F32, I32, Native, Trace, device_put, jit, jnp, lax, make_ir, random,
};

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

#[derive(Clone, Debug, ruxla_core::Tree)]
struct Particle<B: Backend> {
    x: Array<B, f32>,
    v: Array<B, f32>,
    steps: I32<B>,
    #[tree(static)]
    name: &'static str,
}

fn step<B: Backend>(p: Particle<B>, dt: F32<B>) -> Particle<B> {
    let v = jnp::where_(p.x.lt(0.0), &-&p.v, &p.v);
    Particle {
        x: &p.x + &(&v * dt),
        v,
        steps: p.steps + 1,
        name: p.name,
    }
}

fn simulate<B: Backend>(p: Particle<B>, dt: F32<B>) -> Particle<B> {
    lax::fori_loop(0, 10, |_, p| step(p, dt), p)
}

fn particle() -> Particle<Native> {
    Particle {
        x: Array::from_vec(vec![0.5, -1.0, 2.0], [3]),
        v: Array::from_vec(vec![-1.0, 0.5, 0.25], [3]),
        steps: I32::new(0),
        name: "p",
    }
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn pytrees_with_loops_agree_with_native() {
    setup();
    let f = jit(|(p, dt): (Particle<Trace>, F32<Trace>)| simulate(p, dt));
    let out = f.call(&(particle(), F32::new(0.1)));
    let native = simulate(particle(), F32::new(0.1));
    assert_eq!(out.x.to_vec(), native.x.to_vec());
    assert_eq!(out.v.to_vec(), native.v.to_vec());
    assert_eq!(out.steps.value(), 10);
    assert_eq!(out.name, "p");
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn random_numbers_agree_bit_for_bit() {
    setup();
    fn sample<B: Backend>(seed: I32<B>) -> (Array<B, f32>, Array<B, f32>, Array<B, i32>) {
        let key = random::fold_in(&random::key::<B>(0), seed.cast::<u32>());
        let (a, b) = random::split2(&key);
        (
            random::uniform(&a, [5], 0.0f32, 1.0f32),
            random::normal(&b, [2, 3]),
            random::randint(&key, [4], -3, 7),
        )
    }
    let f = jit(sample::<Trace>);
    for seed in [0, 1, 42] {
        let (u, n, i) = f.call(&I32::new(seed));
        let (nu, nn, ni) = sample::<Native>(I32::new(seed));
        assert_eq!(u.to_vec(), nu.to_vec());
        assert_eq!(i.to_vec(), ni.to_vec());
        // XLA computes the inverse error function with its own polynomial.
        for (a, b) in n.to_vec().iter().zip(nn.to_vec()) {
            assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "{a} vs {b}");
        }
    }
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn traces_once_per_input_type() {
    setup();
    static TRACES: AtomicUsize = AtomicUsize::new(0);
    let f = jit(|x: Array<Trace, f32>| {
        TRACES.fetch_add(1, Ordering::Relaxed);
        jnp::sum(jnp::sin(&x), jnp::ALL)
    });
    let a = Array::from_vec(vec![1.0f32, 2.0], [2]);
    let b = Array::from_vec(vec![3.0f32, 4.0], [2]);
    let c = Array::from_vec(vec![1.0f32, 2.0, 3.0], [3]);
    let ra = f.call(&a).to_scalar().value();
    let rb = f.call(&b).to_scalar().value();
    let rc = f.call(&c).to_scalar().value();
    assert_eq!(TRACES.load(Ordering::Relaxed), 2);
    assert!((ra - (1f32.sin() + 2f32.sin())).abs() < 1e-6);
    assert!((rb - (3f32.sin() + 4f32.sin())).abs() < 1e-6);
    assert!((rc - (ra + 3f32.sin())).abs() < 1e-6);
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn values_stay_on_the_device() {
    setup();
    let f = jit(|(p, dt): (Particle<Trace>, F32<Trace>)| (step(p, dt), dt));
    let mut state = device_put(&(particle(), F32::new(0.1)));
    let mut native = particle();
    for _ in 0..5 {
        state = f.call_on_device(&state);
        native = step(native, F32::new(0.1));
    }
    let (p, dt) = state.to_native();
    assert_eq!(p.x.to_vec(), native.x.to_vec());
    assert_eq!(p.steps.value(), 5);
    assert_eq!(dt.value(), 0.1);
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn donated_values_are_reused_and_shared_ones_are_kept() {
    setup();
    let f = jit(|(p, dt): (Particle<Trace>, F32<Trace>)| (step(p, dt), dt));
    let mut state = device_put(&(particle(), F32::new(0.1)));
    let kept = state.clone();
    let mut native = particle();
    // Many steps without waiting: the device runs them in order. The first
    // input is shared with `kept`, so it is not donated; the later ones are.
    for _ in 0..200 {
        state = f.call_on_device_donating(state);
        native = step(native, F32::new(0.1));
    }
    let (p, dt) = state.to_native();
    assert_eq!(p.x.to_vec(), native.x.to_vec());
    assert_eq!(p.steps.value(), 200);
    assert_eq!(dt.value(), 0.1);
    let (p0, _) = kept.to_native();
    assert_eq!(p0.x.to_vec(), particle().x.to_vec());
    assert_eq!(p0.steps.value(), 0);
}

#[test]
fn jit_inside_a_trace_is_an_equation() {
    let inner = jit(|x: F32<Trace>| x.sin() * 2.0).with_name("inner");
    let ir = make_ir(|x: F32<Trace>| inner.call_traced(x) + 1.0, &F32::new(0.5));
    let text = ir.to_string();
    assert!(
        text.contains("= jit[") && text.contains("name=inner"),
        "{text}"
    );
    let out = ruxla_core::interpret(|x: F32<Trace>| inner.call_traced(x) + 1.0, &F32::new(0.5));
    assert_eq!(out.value(), 0.5f32.sin() * 2.0 + 1.0);
}

#[test]
fn jit_inside_a_trace_captures_outer_values() {
    let f = |(x, y): (F32<Trace>, F32<Trace>)| {
        let inner = jit(move |z: F32<Trace>| z * x);
        inner.call_traced(y) + x
    };
    let ir = make_ir(f, &(F32::new(2.0), F32::new(3.0)));
    ir.check().unwrap();
    let out = ruxla_core::interpret(f, &(F32::new(2.0), F32::new(3.0)));
    assert_eq!(out.value(), 8.0);
}

const SQUARE: &str = r#"module @jit_square {
  func.func public @main(%x: tensor<3xf32>) -> (tensor<3xf32>) {
    %0 = call @helper(%x) : (tensor<3xf32>) -> tensor<3xf32>
    return %0 : tensor<3xf32>
  }
  func.func private @helper(%x: tensor<3xf32>) -> tensor<3xf32> {
    %0 = stablehlo.multiply %x, %x : tensor<3xf32>
    return %0 : tensor<3xf32>
  }
}"#;

const PLUS_ONE: &str = r#"module @jit_plus_one {
  func.func public @main(%x: tensor<3xf32>) -> (tensor<3xf32>) {
    %0 = call @helper(%x) : (tensor<3xf32>) -> tensor<3xf32>
    return %0 : tensor<3xf32>
  }
  func.func private @helper(%x: tensor<3xf32>) -> tensor<3xf32> {
    %c = stablehlo.constant dense<1.0> : tensor<3xf32>
    %0 = stablehlo.add %x, %c : tensor<3xf32>
    return %0 : tensor<3xf32>
  }
}"#;

/// `(x * x)^2 + 1` with two calls of one module and one of another: each
/// module is linked once, with its helpers renamed apart.
fn two_modules(x: Array<Trace, f32>) -> Array<Trace, f32> {
    let like = Array::<Native, f32>::from_vec(vec![0.0; 3], [3]);
    let square = ruxla_core::ExternFn::from_mlir("square", SQUARE).unwrap();
    let plus_one = ruxla_core::ExternFn::from_mlir("plus_one", PLUS_ONE).unwrap();
    let y = square.call(&x, &like);
    let y = square.call(&y, &like);
    plus_one.call(&y, &like)
}

#[test]
fn extern_modules_are_linked_once_each() {
    let x = Array::<Native, f32>::from_vec(vec![1.0, 2.0, 3.0], [3]);
    let ir = make_ir(two_modules, &x);
    let module = ruxla_stablehlo::lower(&ir, ruxla_ir::lowering::Target::Pjrt).unwrap();
    assert_eq!(
        module.matches("func.func private @square_main").count(),
        1,
        "{module}"
    );
    assert_eq!(
        module.matches("func.func private @plus_one_main").count(),
        1,
        "{module}"
    );
    assert_eq!(
        module.matches("func.func private @square_helper").count(),
        1,
        "{module}"
    );
    assert_eq!(
        module.matches("func.func private @plus_one_helper").count(),
        1,
        "{module}"
    );
    assert_eq!(
        module.matches("callee = @square_main").count(),
        2,
        "{module}"
    );
    // Extern calls need XLA: the interpreter reports it.
    let err = ruxla_interp::eval(&ir, &ruxla_core::leaves(&x)).unwrap_err();
    assert!(err.to_string().contains("only XLA"), "{err}");
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn extern_modules_run_with_xla() {
    setup();
    let x = Array::<Native, f32>::from_vec(vec![1.0, 2.0, 3.0], [3]);
    let out = jit(two_modules).call(&x);
    assert_eq!(out.to_vec(), [2.0, 17.0, 82.0]);
}

/// An array from the bits in the test data.
fn f32_array(v: &serde_json::Value) -> Array<Native, f32> {
    let shape: Vec<usize> = v["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_u64().unwrap() as usize)
        .collect();
    let data = v["bits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| f32::from_bits(b.as_u64().unwrap() as u32))
        .collect();
    Array::from_vec(data, shape)
}

/// A function exported with `jax.export` and its VJP (`Exported.vjp()`)
/// make an `ExternFn` that `grad` differentiates, with JAX's gradient
/// (`tests/data/jax_extern.json`, from `python/tools/gen_extern_testvectors.py`).
#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn extern_functions_with_a_vjp_are_differentiable() {
    setup();
    let data: serde_json::Value =
        serde_json::from_str(include_str!("data/jax_extern.json")).unwrap();
    let f = ruxla_core::ExternFn::from_mlir("tanh_dense", data["module"].as_str().unwrap())
        .unwrap()
        .with_vjp(
            ruxla_core::ExternFn::from_mlir("tanh_dense_vjp", data["vjp_module"].as_str().unwrap())
                .unwrap(),
        )
        .unwrap();
    let (w, x) = (f32_array(&data["w"]), f32_array(&data["x"]));
    let like = Array::<Native, f32>::from_vec(vec![0.0; 8], [4, 2]);
    let loss =
        |w: Array<Trace, f32>, x: Array<Trace, f32>| jnp::sum(f.call(&(w, x), &like), jnp::ALL);
    let (value, (gw, gx)) =
        ruxla_core::value_and_grad(|(w, x): (Array<Trace, f32>, Array<Trace, f32>), (): ()| {
            loss(w, x)
        })
        .call_xla(&(w, x), &())
        .unwrap();
    let close = |a: Vec<f32>, b: Vec<f32>| {
        for (a, b) in a.iter().zip(&b) {
            assert!((a - b).abs() <= 1e-5 * a.abs().max(1.0), "{a} vs {b}");
        }
    };
    close(value.to_vec(), f32_array(&data["value"]).to_vec());
    close(gw.to_vec(), f32_array(&data["grad_w"]).to_vec());
    close(gx.to_vec(), f32_array(&data["grad_x"]).to_vec());
}

/// Native code called with `pure_callback` runs inside `jit` (XLA calls it
/// through ruxla's FFI handler) and `vmap` (a loop over the examples), with
/// the native results.
#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn native_callbacks_run_with_xla() {
    use ruxla_core::{pure_callback, vmap};
    setup();
    fn sorted(x: Array<Native, f32>) -> Array<Native, f32> {
        let mut v = x.to_vec();
        v.sort_by(f32::total_cmp);
        Array::from_vec(v, [4])
    }
    let like = Array::<Native, f32>::from_vec(vec![0.0; 4], [4]);
    let f = move |x: Array<Trace, f32>| pure_callback("sorted", sorted, &like, &x) + 1.0;
    let x = Array::<Native, f32>::from_vec(vec![3.0, -1.0, 2.0, 0.5], [4]);
    let y = jit(f.clone()).call(&x);
    assert_eq!(y.to_vec(), [0.0, 1.5, 3.0, 4.0]);
    let xs = Array::<Native, f32>::from_vec(vec![4.0, 3.0, 2.0, 1.0, 1.0, 3.0, 2.0, 4.0], [2, 4]);
    let ys = jit(move |xs: Array<Trace, f32>| vmap(f.clone()).call_traced(xs)).call(&xs);
    assert_eq!(ys.to_vec(), [2.0, 3.0, 4.0, 5.0, 2.0, 3.0, 4.0, 5.0]);
}
