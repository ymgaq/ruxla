//! `Conv`, `max_pool`, `avg_pool`, and `LayerNorm` compute what Flax's
//! layers compute, natively, with the interpreter, and with XLA, and their
//! gradients (`ruxla_core::grad`) match `jax.grad` of the Flax layers.
//!
//! The reference data was written by `python/tools/gen_nn_testvectors.py`.

use std::path::PathBuf;

use ruxla_core::lax::Padding;
use ruxla_core::runtime::{self, Platform};
use ruxla_core::{Array, Backend, Native, Trace, Tree, grad, interpret, jit, jnp, value_and_grad};
use ruxla_ir::HostArray;
use ruxla_nn::{Conv, Dense, LayerNorm, Weights, avg_pool, max_pool, relu};
use serde_json::Value;

const SAFETENSORS: &[u8] = include_bytes!("data/cnn.safetensors");
const MSGPACK: &[u8] = include_bytes!("data/cnn.msgpack");

fn layers() -> Value {
    serde_json::from_str(include_str!("data/layers.json")).unwrap()
}

fn cnn_data() -> Value {
    serde_json::from_str(include_str!("data/cnn.json")).unwrap()
}

fn f32s(v: &Value) -> Array<Native, f32> {
    let shape: Vec<usize> = v["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_u64().unwrap() as usize)
        .collect();
    let values = v["bits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| f32::from_bits(b.as_u64().unwrap() as u32))
        .collect();
    Array::from_vec(values, shape)
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_u64().unwrap() as usize)
        .collect()
}

fn padding(v: &Value) -> Padding {
    match v {
        Value::String(s) if s == "SAME" => Padding::Same,
        Value::String(s) if s == "VALID" => Padding::Valid,
        Value::Array(pairs) => Padding::Explicit(
            pairs
                .iter()
                .map(|p| (p[0].as_i64().unwrap(), p[1].as_i64().unwrap()))
                .collect(),
        ),
        other => panic!("unknown padding {other}"),
    }
}

fn param(case: &Value, name: &str) -> Option<Array<Native, f32>> {
    case["params"].get(name).map(f32s)
}

fn use_plugin() {
    let path = std::env::var_os("RUXLA_PJRT_CPU_PLUGIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../.cache/pjrt")
                .join(ruxla_core::runtime::Platform::Cpu.plugin_file())
        });
    runtime::set_plugin_path(Platform::Cpu, path);
}

/// Checks values against JAX's: XLA sums convolutions and windows in
/// another order (and fuses multiply-adds).
#[track_caller]
fn assert_close(what: &str, actual: &Array<Native, f32>, expected: &Array<Native, f32>) {
    assert_eq!(actual.shape(), expected.shape(), "{what}");
    for (i, (a, e)) in actual.to_vec().iter().zip(expected.to_vec()).enumerate() {
        assert!(
            (a - e).abs() <= 2e-5 + 2e-5 * e.abs(),
            "{what}: element {i}: {a} vs {e}"
        );
    }
}

#[track_caller]
fn assert_same_bits(what: &str, actual: &[HostArray], expected: &[HostArray]) {
    assert_eq!(actual.len(), expected.len(), "{what}");
    for (a, e) in actual.iter().zip(expected) {
        assert_eq!(a.to_bytes(), e.to_bytes(), "{what}");
    }
}

fn conv_layer(case: &Value) -> Conv<Native> {
    let c = &case["config"];
    Conv::new(
        param(case, "params/kernel").unwrap(),
        param(case, "params/bias"),
    )
    .strides(&usizes(&c["strides"]))
    .padding(padding(&c["padding"]))
    .input_dilation(&usizes(&c["input_dilation"]))
    .kernel_dilation(&usizes(&c["kernel_dilation"]))
    .feature_group_count(c["feature_group_count"].as_u64().unwrap() as usize)
}

fn layer_norm_layer(case: &Value) -> LayerNorm<Native> {
    let c = &case["config"];
    LayerNorm::new(param(case, "params/scale"), param(case, "params/bias"))
        .epsilon(c["epsilon"].as_f64().unwrap())
        .use_fast_variance(c["use_fast_variance"].as_bool().unwrap())
}

/// A pooling layer of the test data, as a closure over its configuration.
#[derive(Clone)]
struct Pool {
    max: bool,
    window: Vec<usize>,
    strides: Option<Vec<usize>>,
    padding: Padding,
    count_include_pad: bool,
}

impl Pool {
    fn new(case: &Value) -> Self {
        let c = &case["config"];
        Self {
            max: c["fn"] == "max",
            window: usizes(&c["window"]),
            strides: (!c["strides"].is_null()).then(|| usizes(&c["strides"])),
            padding: padding(&c["padding"]),
            count_include_pad: c["count_include_pad"].as_bool().unwrap(),
        }
    }

    fn apply<B: Backend>(&self, x: &Array<B, f32>) -> Array<B, f32> {
        let strides = self.strides.as_deref();
        if self.max {
            max_pool(x, &self.window, strides, self.padding.clone())
        } else {
            avg_pool(
                x,
                &self.window,
                strides,
                self.padding.clone(),
                self.count_include_pad,
            )
        }
    }
}

/// Applies a traced layer.
type ApplyTraced<L> = fn(&<L as Tree<Native>>::On<Trace>, &Array<Trace, f32>) -> Array<Trace, f32>;

/// Checks a layer: its output natively against JAX's, the interpreter
/// against native bit for bit, and the gradients of `sum(y * ct)` with
/// respect to the layer and the input (with the interpreter and natively,
/// bit for bit) against `jax.grad`, matched by name (`names` lists the
/// layer's leaves).
fn check_layer<L>(
    case: &Value,
    layer: &L,
    names: &[&str],
    apply: ApplyTraced<L>,
    native: impl Fn(&L, &Array<Native, f32>) -> Array<Native, f32>,
) where
    L: Tree<Native> + Clone,
{
    let name = case["name"].as_str().unwrap();
    let x = f32s(&case["x"]);
    let ct = f32s(&case["ct"]);
    let y = native(layer, &x);
    assert_close(&format!("{name}: output"), &y, &f32s(&case["y"]));
    let yi: Array<Native, f32> = interpret(
        |(l, x): (L::On<Trace>, Array<Trace, f32>)| apply(&l, &x),
        &(layer.clone(), x.clone()),
    );
    assert_eq!(yi.to_vec(), y.to_vec(), "{name}: the interpreter agrees");

    let loss = |(l, x): (L::On<Trace>, Array<Trace, f32>), ct: Array<Trace, f32>| {
        jnp::sum(apply(&l, &x) * ct, jnp::ALL)
    };
    let p = (layer.clone(), x.clone());
    let (gl, gx) = grad(&loss).call(&p, &ct);
    let leaves = ruxla_core::leaves(&gl);
    assert_eq!(leaves.len(), names.len(), "{name}");
    for (leaf, n) in leaves.iter().zip(names) {
        let a = Array::<Native, f32>::from_vec(leaf.to_vec::<f32>().unwrap(), leaf.shape().clone());
        assert_close(
            &format!("{name}: gradient of {n}"),
            &a,
            &f32s(&case["grad_params"][*n]),
        );
    }
    assert_close(
        &format!("{name}: gradient of x"),
        &gx,
        &f32s(&case["grad_x"]),
    );

    let f = value_and_grad(&loss).make_ir(&p, &ct);
    let mut inputs = ruxla_core::leaves(&p);
    inputs.extend(ruxla_core::leaves(&ct));
    let outs = ruxla_core::eval_native(&f, &inputs).unwrap();
    let mut expected = ruxla_core::leaves(&gl);
    expected.extend(ruxla_core::leaves(&gx));
    assert_same_bits(&format!("{name}: native gradients"), &outs[1..], &expected);
}

fn conv_names(case: &Value) -> Vec<&'static str> {
    if case["params"].get("params/bias").is_some() {
        vec!["params/kernel", "params/bias"]
    } else {
        vec!["params/kernel"]
    }
}

fn layer_norm_names(case: &Value) -> Vec<&'static str> {
    let mut names = Vec::new();
    if case["params"].get("params/scale").is_some() {
        names.push("params/scale");
    }
    if case["params"].get("params/bias").is_some() {
        names.push("params/bias");
    }
    names
}

#[test]
fn conv_matches_flax() {
    let d = layers();
    for case in d["conv"].as_array().unwrap() {
        check_layer(
            case,
            &conv_layer(case),
            &conv_names(case),
            |l, x| l.apply(x),
            |l, x| l.apply(x),
        );
    }
}

#[test]
fn pooling_matches_flax() {
    let d = layers();
    for case in d["pool"].as_array().unwrap() {
        let pool = Pool::new(case);
        let name = case["name"].as_str().unwrap();
        let x = f32s(&case["x"]);
        let ct = f32s(&case["ct"]);
        let y = pool.apply(&x);
        assert_close(&format!("{name}: output"), &y, &f32s(&case["y"]));
        let p2 = pool.clone();
        let yi: Array<Native, f32> = interpret(move |x: Array<Trace, f32>| p2.apply(&x), &x);
        assert_eq!(yi.to_vec(), y.to_vec(), "{name}: the interpreter agrees");
        let loss =
            |x: Array<Trace, f32>, ct: Array<Trace, f32>| jnp::sum(pool.apply(&x) * ct, jnp::ALL);
        let gx = grad(&loss).call(&x, &ct);
        assert_close(&format!("{name}: gradient"), &gx, &f32s(&case["grad_x"]));
        let f = value_and_grad(&loss).make_ir(&x, &ct);
        let mut inputs = ruxla_core::leaves(&x);
        inputs.extend(ruxla_core::leaves(&ct));
        let outs = ruxla_core::eval_native(&f, &inputs).unwrap();
        assert_same_bits(
            &format!("{name}: native gradient"),
            &outs[1..],
            &ruxla_core::leaves(&gx),
        );
    }
}

#[test]
fn layer_norm_matches_flax() {
    let d = layers();
    for case in d["layer_norm"].as_array().unwrap() {
        check_layer(
            case,
            &layer_norm_layer(case),
            &layer_norm_names(case),
            |l, x| l.apply(x),
            |l, x| l.apply(x),
        );
    }
}

/// The CNN of `python/tools/gen_nn_testvectors.py`.
#[derive(Clone, Debug, Tree)]
struct Cnn<B: Backend> {
    conv0: Conv<B>,
    conv1: Conv<B>,
    norm: LayerNorm<B>,
    dense: Dense<B>,
}

impl<B: Backend> Cnn<B> {
    fn apply(&self, x: &Array<B, f32>) -> Array<B, f32> {
        let x = relu(&self.conv0.apply(x));
        let x = max_pool(&x, &[2, 2], Some(&[2, 2]), Padding::Valid);
        let x = self.conv1.apply(&x);
        let x = avg_pool(&x, &[2, 2], None, Padding::Same, false);
        let n = x.shape()[0];
        let x = x.reshape([n, x.size() / n]);
        self.dense.apply(&self.norm.apply(&x))
    }
}

/// The names of the leaves of [`Cnn`] in Flax's parameter tree.
const CNN_NAMES: [&str; 8] = [
    "params/Conv_0/kernel",
    "params/Conv_0/bias",
    "params/Conv_1/kernel",
    "params/Conv_1/bias",
    "params/LayerNorm_0/scale",
    "params/LayerNorm_0/bias",
    "params/Dense_0/kernel",
    "params/Dense_0/bias",
];

impl Cnn<Native> {
    fn load(w: &Weights) -> Self {
        Self {
            conv0: Conv::load(w, "params/Conv_0").unwrap(),
            conv1: Conv::load(w, "params/Conv_1")
                .unwrap()
                .feature_group_count(2)
                .padding([(1, 1), (1, 1)]),
            norm: LayerNorm::load(w, "params/LayerNorm_0").unwrap(),
            dense: Dense::load(w, "params/Dense_0").unwrap(),
        }
    }
}

fn cnn() -> Cnn<Native> {
    Cnn::load(&Weights::from_safetensors(SAFETENSORS).unwrap())
}

#[test]
fn cnn_weights_load_from_safetensors_and_flax_msgpack() {
    let a = Weights::from_safetensors(SAFETENSORS).unwrap();
    let b = Weights::from_flax_msgpack(MSGPACK).unwrap();
    let names: Vec<&str> = a.names().collect();
    assert_eq!(names, b.names().collect::<Vec<_>>());
    let mut sorted = CNN_NAMES.to_vec();
    sorted.sort_unstable();
    assert_eq!(names, sorted);
    for n in names {
        assert_eq!(a.get(n).unwrap(), b.get(n).unwrap(), "{n}");
    }
    let from_msgpack = Cnn::load(&b);
    assert_same_bits(
        "the loaded weights",
        &ruxla_core::leaves(&from_msgpack),
        &ruxla_core::leaves(&cnn()),
    );
}

#[test]
fn cnn_output_and_gradients_match_flax() {
    let d = cnn_data();
    let model = cnn();
    let x = f32s(&d["x"]);
    let ct = f32s(&d["ct"]);
    let y = model.apply(&x);
    assert_close("output natively", &y, &f32s(&d["y"]));
    let yi = interpret(
        |(m, x): (Cnn<Trace>, Array<Trace, f32>)| m.apply(&x),
        &(model.clone(), x.clone()),
    );
    assert_eq!(yi.to_vec(), y.to_vec(), "the interpreter agrees");

    let loss = |(m, x): (Cnn<Trace>, Array<Trace, f32>), ct: Array<Trace, f32>| {
        jnp::sum(m.apply(&x) * ct, jnp::ALL)
    };
    let p = (model.clone(), x.clone());
    let (gm, gx) = grad(&loss).call(&p, &ct);
    for (leaf, n) in ruxla_core::leaves(&gm).iter().zip(CNN_NAMES) {
        let a = Array::<Native, f32>::from_vec(leaf.to_vec::<f32>().unwrap(), leaf.shape().clone());
        assert_close(&format!("gradient of {n}"), &a, &f32s(&d["grad_params"][n]));
    }
    assert_close("gradient of x", &gx, &f32s(&d["grad_x"]));
    let f = value_and_grad(&loss).make_ir(&p, &ct);
    let mut inputs = ruxla_core::leaves(&p);
    inputs.extend(ruxla_core::leaves(&ct));
    let outs = ruxla_core::eval_native(&f, &inputs).unwrap();
    let mut expected = ruxla_core::leaves(&gm);
    expected.extend(ruxla_core::leaves(&gx));
    assert_same_bits("native gradients", &outs[1..], &expected);
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn layers_and_gradients_match_flax_with_xla() {
    use_plugin();
    let d = layers();
    for case in d["conv"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let layer = conv_layer(case);
        let x = f32s(&case["x"]);
        let f = jit(|(l, x): (Conv<Trace>, Array<Trace, f32>)| l.apply(&x));
        assert_close(
            name,
            &f.call(&(layer.clone(), x.clone())),
            &f32s(&case["y"]),
        );
        let g = grad(
            |(l, x): (Conv<Trace>, Array<Trace, f32>), ct: Array<Trace, f32>| {
                jnp::sum(l.apply(&x) * ct, jnp::ALL)
            },
        );
        let (gl, gx) = g.call_xla(&(layer, x), &f32s(&case["ct"])).unwrap();
        for (leaf, n) in ruxla_core::leaves(&gl).iter().zip(conv_names(case)) {
            let a =
                Array::<Native, f32>::from_vec(leaf.to_vec::<f32>().unwrap(), leaf.shape().clone());
            assert_close(&format!("{name}: {n}"), &a, &f32s(&case["grad_params"][n]));
        }
        assert_close(&format!("{name}: x"), &gx, &f32s(&case["grad_x"]));
    }
    for case in d["pool"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let pool = Pool::new(case);
        let x = f32s(&case["x"]);
        let p2 = pool.clone();
        let f = jit(move |x: Array<Trace, f32>| p2.apply(&x));
        assert_close(name, &f.call(&x), &f32s(&case["y"]));
        let g = grad(move |x: Array<Trace, f32>, ct: Array<Trace, f32>| {
            jnp::sum(pool.apply(&x) * ct, jnp::ALL)
        });
        let gx = g.call_xla(&x, &f32s(&case["ct"])).unwrap();
        assert_close(&format!("{name}: x"), &gx, &f32s(&case["grad_x"]));
    }
    for case in d["layer_norm"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let layer = layer_norm_layer(case);
        let x = f32s(&case["x"]);
        let f = jit(|(l, x): (LayerNorm<Trace>, Array<Trace, f32>)| l.apply(&x));
        assert_close(
            name,
            &f.call(&(layer.clone(), x.clone())),
            &f32s(&case["y"]),
        );
        let g = grad(
            |(l, x): (LayerNorm<Trace>, Array<Trace, f32>), ct: Array<Trace, f32>| {
                jnp::sum(l.apply(&x) * ct, jnp::ALL)
            },
        );
        let (gl, gx) = g.call_xla(&(layer, x), &f32s(&case["ct"])).unwrap();
        for (leaf, n) in ruxla_core::leaves(&gl).iter().zip(layer_norm_names(case)) {
            let a =
                Array::<Native, f32>::from_vec(leaf.to_vec::<f32>().unwrap(), leaf.shape().clone());
            assert_close(&format!("{name}: {n}"), &a, &f32s(&case["grad_params"][n]));
        }
        assert_close(&format!("{name}: x"), &gx, &f32s(&case["grad_x"]));
    }

    let dc = cnn_data();
    let model = cnn();
    let x = f32s(&dc["x"]);
    let f = jit(|(m, x): (Cnn<Trace>, Array<Trace, f32>)| m.apply(&x));
    assert_close("CNN", &f.call(&(model.clone(), x.clone())), &f32s(&dc["y"]));
    let g = grad(
        |(m, x): (Cnn<Trace>, Array<Trace, f32>), ct: Array<Trace, f32>| {
            jnp::sum(m.apply(&x) * ct, jnp::ALL)
        },
    );
    let (gm, gx) = g.call_xla(&(model, x), &f32s(&dc["ct"])).unwrap();
    for (leaf, n) in ruxla_core::leaves(&gm).iter().zip(CNN_NAMES) {
        let a = Array::<Native, f32>::from_vec(leaf.to_vec::<f32>().unwrap(), leaf.shape().clone());
        assert_close(&format!("CNN: {n}"), &a, &f32s(&dc["grad_params"][n]));
    }
    assert_close("CNN: x", &gx, &f32s(&dc["grad_x"]));
}
