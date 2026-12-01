//! Indexing matches JAX, natively and as IR run by the interpreter (or by XLA, with
//! `--ignored`).
//!
//! The reference data was generated with JAX by
//! `python/tools/gen_indexing_testvectors.py` and is stored in `tests/data/`.

mod common;

use ruxla_core::indexing::{Ellipsis, Indices, NewAxis, Slice};
use ruxla_core::{Array, Backend, I32, Native, Trace};
use serde_json::Value;

fn data() -> Value {
    serde_json::from_str(include_str!("data/jax_indexing.json")).unwrap()
}

/// Parses an index written as in the generator: "3", "1:3", "::-1",
/// "None", "...", or "d2" (a run-time index).
fn parse<B: Backend>(spec: &str) -> Indices<B> {
    spec.split(',')
        .map(|part| match part {
            "None" => NewAxis.into(),
            "..." => Ellipsis.into(),
            p if p.starts_with('d') => I32::<B>::new(p[1..].parse().unwrap()).into(),
            p if p.contains(':') => {
                let v: Vec<Option<i64>> = p
                    .split(':')
                    .map(|s| (!s.is_empty()).then(|| s.parse().unwrap()))
                    .collect();
                Slice::new(v[0], v[1])
                    .step(v.get(2).copied().flatten().unwrap_or(1))
                    .into()
            }
            p => p.parse::<i64>().unwrap().into(),
        })
        .collect::<Indices<B>>()
}

fn operand<B: Backend>(d: &Value) -> Array<B, i32> {
    let shape: Vec<usize> = d["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let n: usize = shape.iter().product();
    Array::from_vec((0..n as i32).collect(), shape)
}

fn ints(v: &Value) -> Vec<i32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap() as i32)
        .collect()
}

#[test]
fn reading_matches_jax() {
    let d = data();
    for (spec, expected) in d["get"].as_object().unwrap() {
        let shape: Vec<usize> = expected["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let values = ints(&expected["values"]);
        let native = operand::<Native>(&d).i(parse(spec));
        assert_eq!(native.shape().dims(), shape, "x[{spec}]");
        assert_eq!(native.to_vec(), values, "x[{spec}] natively");
        let ir = common::run_ir(
            |x: Array<Trace, i32>| x.i(parse(spec)),
            &operand::<Native>(&d),
        );
        assert_eq!(ir.to_vec(), values, "x[{spec}] as IR");
    }
}

#[test]
fn updates_match_jax() {
    let d = data();
    for op in ["set", "add", "max"] {
        for (spec, expected) in d[op].as_object().unwrap() {
            let expected = ints(expected);
            fn update<B: Backend>(x: Array<B, i32>, spec: &str, op: &str) -> Array<B, i32> {
                let at = x.at(parse(spec));
                match op {
                    "set" => at.set(-7),
                    "add" => at.add(100),
                    _ => at.max(30),
                }
            }
            assert_eq!(
                update(operand::<Native>(&d), spec, op).to_vec(),
                expected,
                "x.at[{spec}].{op} natively"
            );
            let ir = common::run_ir(|x| update::<Trace>(x, spec, op), &operand::<Native>(&d));
            assert_eq!(ir.to_vec(), expected, "x.at[{spec}].{op} as IR");
        }
    }
}

#[test]
#[should_panic(expected = "index 5 is out of bounds for axis 0 with size 3")]
fn static_indices_out_of_bounds_panic() {
    Array::<Native, i32>::from_vec(vec![1, 2, 3], [3]).i(5);
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn traced_programs_match_jax_with_xla() {
    common::with_xla(|| {
        reading_matches_jax();
        updates_match_jax();
    });
}
