//! The optimizers compute the same bits as Optax, natively and with the
//! interpreter (`tests/data/optax.json`, from
//! `python/tools/gen_optim_testvectors.py`).

use ruxla_core::{Array, Backend, F32, Native, Trace, Tree, interpret};
use ruxla_nn::optim::{
    GradientTransformation, adam, adam_with_schedule, apply_updates, chain, clip_by_global_norm,
    linear_schedule, sgd,
};
use serde_json::Value;

type Params<B> = (Array<B, f32>, Array<B, f32>, F32<B>);

fn array(v: &Value) -> Array<Native, f32> {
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

fn params(v: &Value) -> Params<Native> {
    let a = v.as_array().unwrap();
    (array(&a[0]), array(&a[1]), array(&a[2]).to_scalar())
}

fn bits(p: &Params<Native>) -> Vec<u32> {
    ruxla_core::leaves(p)
        .iter()
        .flat_map(|l| l.to_vec::<f32>().unwrap())
        .map(f32::to_bits)
        .collect()
}

/// One step: transforms the gradient and applies the updates.
fn step<B: Backend, O: GradientTransformation>(
    opt: &O,
    params: &Params<B>,
    grads: &Params<B>,
    state: O::State<B, f32>,
) -> (Params<B>, O::State<B, f32>) {
    let (updates, state) = opt.update_tree::<B, f32, _>(grads, state);
    (apply_updates::<B, f32, _>(params, &updates), state)
}

fn check<O: GradientTransformation>(case: &Value, opt: &O)
where
    O::State<Native, f32>: Tree<Native, On<Trace> = O::State<Trace, f32>>,
{
    let name = case["name"].as_str().unwrap();
    let mut p = params(&case["params"]);
    let mut state = opt.init_tree::<Native, f32, _>(&p);
    for (i, s) in case["steps"].as_array().unwrap().iter().enumerate() {
        let g = params(&s["grads"]);
        let expected = params(&s["params"]);
        // The same step traced and run with the interpreter.
        let (pi, si) = interpret(
            |(p, g, st): (Params<Trace>, Params<Trace>, O::State<Trace, f32>)| {
                step(opt, &p, &g, st)
            },
            &(p.clone(), g.clone(), state.clone()),
        );
        let (pn, sn) = step(opt, &p, &g, state);
        assert_eq!(bits(&pn), bits(&expected), "{name}: step {i}, natively");
        assert_eq!(bits(&pi), bits(&expected), "{name}: step {i}, interpreted");
        assert_eq!(ruxla_core::leaves(&si), ruxla_core::leaves(&sn));
        (p, state) = (pn, sn);
    }
}

#[test]
fn optimizers_match_optax() {
    let data: Value =
        serde_json::from_str(include_str!("data/optax.json")).expect("valid test data");
    let cases = data["cases"].as_array().unwrap();
    let case = |name: &str| cases.iter().find(|c| c["name"] == name).unwrap();
    check(case("sgd"), &sgd(0.1));
    check(case("adam"), &adam(1e-3));
    let mut opt = adam_with_schedule(linear_schedule(2.5e-4, 0.0, 4));
    opt.0.eps = 1e-5;
    check(
        case("clip_adam_schedule"),
        &chain(clip_by_global_norm(0.5), opt),
    );
}
