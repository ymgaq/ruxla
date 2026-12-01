//! The OpInfo declarations of the primitives.

use std::sync::Arc;

use ruxla_ir::{
    AVal, Atom, ConvDims, DType, DotDims, Eqn, FftType, Function, GatherDims, GatherScatterMode,
    HostArray, Literal, Params, Precision, Prim, RoundingMethod, ScatterDims, SelectPrim, Shape,
    Value, Var,
};
use ruxla_prims as p;

use crate::opinfo::{OpInfo, Sample};
use crate::rng::{Domain, Rng, edge_values, from_values};

/// Shapes of elementwise samples, including a scalar and an empty array.
const SHAPES: [&[usize]; 4] = [&[], &[5], &[2, 3], &[0, 2]];

const FLOATS: [DType; 4] = [DType::F16, DType::BF16, DType::F32, DType::F64];
const NUMERIC: [DType; 8] = [
    DType::I8,
    DType::I32,
    DType::U8,
    DType::U32,
    DType::F16,
    DType::BF16,
    DType::F32,
    DType::F64,
];
const INTS: [DType; 4] = [DType::I8, DType::I32, DType::U8, DType::U32];
const LOGICAL: [DType; 4] = [DType::Bool, DType::I32, DType::U8, DType::I64];
const ORDERED: [DType; 6] = [
    DType::Bool,
    DType::I32,
    DType::U16,
    DType::BF16,
    DType::F32,
    DType::F64,
];
const ORDERED_NUMBERS: [DType; 5] = [DType::I32, DType::U16, DType::BF16, DType::F32, DType::F64];
const LAYOUT: [DType; 5] = [DType::Bool, DType::I32, DType::BF16, DType::F32, DType::C64];
/// Numbers, including complex numbers.
const NUMBERS: [DType; 10] = [
    DType::I8,
    DType::I32,
    DType::U8,
    DType::U32,
    DType::F16,
    DType::BF16,
    DType::F32,
    DType::F64,
    DType::C64,
    DType::C128,
];
/// Signed numbers, including complex numbers.
const SIGNED_NUMBERS: [DType; 8] = [
    DType::I8,
    DType::I32,
    DType::I64,
    DType::F16,
    DType::F32,
    DType::F64,
    DType::C64,
    DType::C128,
];
const COMPLEX: [DType; 2] = [DType::C64, DType::C128];
/// Floats and complex numbers.
const INEXACT: [DType; 6] = [
    DType::F16,
    DType::BF16,
    DType::F32,
    DType::F64,
    DType::C64,
    DType::C128,
];
/// Types with equality (and `max` and `min`, lexicographic for complex
/// numbers).
const EQUALITY: [DType; 8] = [
    DType::Bool,
    DType::I32,
    DType::U16,
    DType::BF16,
    DType::F32,
    DType::F64,
    DType::C64,
    DType::C128,
];

/// Returns the OpInfo declarations of every primitive.
pub fn op_infos() -> Vec<OpInfo> {
    let mut infos = vec![
        unary(p::NEG, &NUMBERS, Domain::Any),
        unary(p::ABS, &SIGNED_NUMBERS, Domain::Any),
        unary(p::SIGN, &SIGNED_NUMBERS, Domain::Any),
        unary(p::NOT, &LOGICAL, Domain::Any),
        unary(p::FLOOR, &FLOATS, Domain::Any),
        unary(p::CEIL, &FLOATS, Domain::Any),
        unary(p::EXP, &INEXACT, Domain::Any),
        unary(p::EXPM1, &INEXACT, Domain::Any),
        unary(p::LOG, &INEXACT, Domain::Positive),
        unary(p::LOG1P, &INEXACT, Domain::Positive),
        unary(p::SQRT, &INEXACT, Domain::Positive),
        unary(p::RSQRT, &INEXACT, Domain::Positive),
        unary(p::CBRT, &FLOATS, Domain::Any),
        unary(p::SIN, &INEXACT, Domain::Any),
        unary(p::COS, &INEXACT, Domain::Any),
        unary(p::TAN, &INEXACT, Domain::Any),
        unary(p::TANH, &INEXACT, Domain::Any),
        unary(p::LOGISTIC, &INEXACT, Domain::Any),
        unary(p::SQUARE, &NUMBERS, Domain::Any),
        unary(p::ERF_INV, &FLOATS, Domain::Unit),
        unary(p::LGAMMA, &FLOATS, Domain::Any),
        digamma(),
        unary(p::ERF, &FLOATS, Domain::Any),
        unary(p::ERFC, &FLOATS, Domain::Any),
        unary(p::BESSEL_I0E, &FLOATS, Domain::Any),
        unary(p::BESSEL_I1E, &FLOATS, Domain::Any),
        unary(p::IS_FINITE, &FLOATS, Domain::Any),
        round(),
        integer_pow(),
        binary(p::ADD, &NUMBERS, Domain::Any),
        binary(p::SUB, &NUMBERS, Domain::Any),
        binary(p::MUL, &NUMBERS, Domain::Any),
        binary(p::DIV, &NUMBERS, Domain::NonZero),
        binary(p::REM, &NUMERIC, Domain::NonZero),
        binary(p::POW, &INEXACT, Domain::Positive),
        binary(p::MAX, &EQUALITY, Domain::Any),
        binary(p::MIN, &EQUALITY, Domain::Any),
        binary(p::ATAN2, &FLOATS, Domain::Any),
        incomplete_gamma(p::IGAMMA),
        incomplete_gamma(p::IGAMMAC),
        incomplete_gamma(p::IGAMMA_GRAD_A),
        incomplete_gamma(p::RANDOM_GAMMA_GRAD),
        polygamma(),
        zeta(),
        betainc(),
        binary(p::AND, &LOGICAL, Domain::Any),
        binary(p::OR, &LOGICAL, Domain::Any),
        binary(p::XOR, &LOGICAL, Domain::Any),
        binary(p::SHIFT_LEFT, &INTS, Domain::Any),
        binary(p::SHIFT_RIGHT_LOGICAL, &INTS, Domain::Any),
        binary(p::SHIFT_RIGHT_ARITHMETIC, &INTS, Domain::Any),
        binary(p::EQ, &EQUALITY, Domain::Any),
        binary(p::NE, &EQUALITY, Domain::Any),
        binary(p::LT, &ORDERED, Domain::Any),
        binary(p::LE, &ORDERED, Domain::Any),
        binary(p::GT, &ORDERED, Domain::Any),
        binary(p::GE, &ORDERED, Domain::Any),
        convert(),
        bitcast(),
        select_n(),
        clamp(),
        unary(p::REAL, &COMPLEX, Domain::Any),
        unary(p::IMAG, &COMPLEX, Domain::Any),
        binary(p::COMPLEX, &[DType::F32, DType::F64], Domain::Any),
        unary(
            p::CONJ,
            &[DType::F32, DType::F64, DType::C64, DType::C128],
            Domain::Any,
        ),
    ];
    infos.extend(structural());
    infos.extend(reductions());
    infos.push(sort());
    infos.push(threefry2x32());
    infos.extend(cumulative());
    infos.push(top_k());
    infos.push(fft());
    infos.push(dot_general());
    infos.push(conv_general_dilated());
    infos.extend(windows());
    infos.extend(crate::ops_linalg::linalg());
    infos.push(gather());
    infos.extend(scatters());
    infos.extend(control());
    infos.extend(custom());
    infos.push(extern_call());
    infos.push(host_callback());
    infos
}

/// A module like one written by `jax.export`: `main(x, y) = (x * y + x,
/// max(x, y))` on `f32[3]`, with a location alias and module attributes.
const EXTERN_MODULE: &str = r#"#loc1 = loc("x")
module @jit_f attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<3xf32> loc("x"), %arg1: tensor<3xf32> loc("y")) -> (tensor<3xf32> {jax.result_info = "result[0]"}, tensor<3xf32> {jax.result_info = "result[1]"}) {
    %0 = stablehlo.multiply %arg0, %arg1 : tensor<3xf32>
    %1 = call @helper(%0, %arg0) : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
    %2 = stablehlo.maximum %arg0, %arg1 : tensor<3xf32>
    return %1, %2 : tensor<3xf32>, tensor<3xf32>
  }
  func.func private @helper(%a: tensor<3xf32>, %b: tensor<3xf32>) -> tensor<3xf32> {
    %0 = stablehlo.add %a, %b : tensor<3xf32>
    return %0 : tensor<3xf32>
  }
}
"#;

fn extern_call() -> OpInfo {
    OpInfo::new(p::EXTERN_CALL, &[DType::F32], |rng, d| {
        if d != DType::F32 {
            return Vec::new();
        }
        let f32s = AVal::new([3], DType::F32);
        let params = Params::Extern {
            name: String::from("f"),
            module: EXTERN_MODULE.into(),
            inputs: vec![f32s.clone(), f32s.clone()],
            outputs: vec![f32s.clone(), f32s],
        };
        (0..3)
            .map(|i| {
                let (x, y) = (
                    rng.array([3], d, Domain::Any),
                    rng.array([3], d, Domain::Any),
                );
                let (xv, yv) = (x.to_vec::<f32>().unwrap(), y.to_vec::<f32>().unwrap());
                let first: Vec<f32> = xv.iter().zip(&yv).map(|(a, b)| a * b + a).collect();
                let second: Vec<f32> = xv.iter().zip(&yv).map(|(a, b)| a.max(*b)).collect();
                Sample::new(format!("call {i}"), params.clone(), vec![x, y]).expect(vec![
                    HostArray::from_vec(first, [3]),
                    HostArray::from_vec(second, [3]),
                ])
            })
            .collect()
    })
    .xla_only()
}

/// `host_callback` with a Rust function of two results: `2 x + y` and the
/// sum of `x` (in `f64`, rounded to the type).
fn host_callback() -> OpInfo {
    use ruxla_ir::callback::HostCallback;
    OpInfo::new(p::HOST_CALLBACK, &[DType::F32, DType::F64], |rng, d| {
        if !matches!(d, DType::F32 | DType::F64) {
            return Vec::new();
        }
        let callback = HostCallback::new("affine_and_sum", move |args: &[HostArray]| {
            let x = args[0]
                .convert(DType::F64)
                .to_vec::<f64>()
                .map_err(|e| e.to_string())?;
            let y = args[1]
                .convert(DType::F64)
                .to_vec::<f64>()
                .map_err(|e| e.to_string())?;
            let z: Vec<f64> = x.iter().zip(&y).map(|(a, b)| 2.0 * a + b).collect();
            let s: f64 = x.iter().sum();
            let dtype = args[0].dtype();
            Ok(vec![
                HostArray::from_vec(z, args[0].shape().clone()).convert(dtype),
                HostArray::from_vec(vec![s], []).convert(dtype),
            ])
        });
        [vec![3], vec![2, 4]]
            .into_iter()
            .map(|shape: Vec<usize>| {
                let params = Params::HostCallback {
                    callback: callback.clone(),
                    outputs: vec![AVal::new(shape.clone(), d), AVal::new([], d)],
                };
                let (x, y) = (
                    rng.array(shape.clone(), d, Domain::Any),
                    rng.array(shape.clone(), d, Domain::Any),
                );
                Sample::new(format!("{shape:?}"), params, vec![x, y])
            })
            .collect()
    })
}

/// Elementwise samples: random arguments of each shape in [`SHAPES`], and
/// the edge values of the type (every pair of them for two operands).
fn elementwise_samples(
    rng: &mut Rng,
    d: DType,
    arity: usize,
    domain: Domain,
    params: &Params,
) -> Vec<Sample> {
    let mut samples: Vec<Sample> = SHAPES
        .iter()
        .map(|&shape| {
            let args = (0..arity).map(|_| rng.array(shape, d, domain)).collect();
            Sample::new(format!("{shape:?}"), params.clone(), args)
        })
        .collect();
    let edge = edge_values(d);
    let n = edge.size();
    let values: Vec<Value> = (0..n).map(|i| edge.get(i)).collect();
    let args = match arity {
        1 => vec![edge],
        _ => {
            let x: Vec<Value> = values.iter().flat_map(|&v| vec![v; n]).collect();
            let y: Vec<Value> = (0..n).flat_map(|_| values.iter().copied()).collect();
            vec![from_values(&x, [n * n], d), from_values(&y, [n * n], d)]
        }
    };
    samples.push(Sample::new("edge values", params.clone(), args));
    samples
}

fn unary(prim: Prim, dtypes: &[DType], domain: Domain) -> OpInfo {
    OpInfo::new(prim, dtypes, move |rng, d| {
        elementwise_samples(rng, d, 1, domain, &Params::None)
    })
}

fn binary(prim: Prim, dtypes: &[DType], domain: Domain) -> OpInfo {
    OpInfo::new(prim, dtypes, move |rng, d| {
        elementwise_samples(rng, d, 2, domain, &Params::None)
    })
}

/// Samples of a special function: random arguments of each shape in
/// [`SHAPES`], and every combination of the given edge values.
fn special_samples(
    rng: &mut Rng,
    d: DType,
    arity: usize,
    domain: Domain,
    edges: &[f64],
) -> Vec<Sample> {
    let mut samples: Vec<Sample> = SHAPES
        .iter()
        .map(|&shape| {
            let args = (0..arity).map(|_| rng.array(shape, d, domain)).collect();
            Sample::new(format!("{shape:?}"), Params::None, args)
        })
        .collect();
    let n = edges.len();
    let size = n.pow(arity as u32);
    let args = (0..arity)
        .map(|k| {
            let stride = n.pow((arity - 1 - k) as u32);
            let values: Vec<Value> = (0..size)
                .map(|i| Value::Float(edges[(i / stride) % n]))
                .collect();
            from_values(&values, [size], d)
        })
        .collect();
    samples.push(Sample::new("edge values", Params::None, args));
    samples
}

/// The incomplete gamma functions. The edge values exclude huge pairs such
/// as `(3e38, 3e38)`, for which the series converges only after about
/// `1 / eps` iterations (as in JAX).
fn incomplete_gamma(prim: Prim) -> OpInfo {
    OpInfo::new(prim, &FLOATS, |rng, d| {
        let edges = [
            f64::NAN,
            0.0,
            -1.0,
            1e-30,
            0.5,
            1.0,
            2.5,
            30.0,
            f64::INFINITY,
        ];
        special_samples(rng, d, 2, Domain::Positive, &edges)
    })
}

/// `digamma`. The edge values exclude zero (and values that round to zero),
/// where the PJRT CPU plugin's XLA gives NaN instead of `-inf` (JAX's XLA
/// gives `-inf`).
fn digamma() -> OpInfo {
    OpInfo::new(p::DIGAMMA, &FLOATS, |rng, d| {
        let edges = [
            f64::NAN,
            f64::NEG_INFINITY,
            f64::INFINITY,
            -1.0,
            -2.5,
            1e-4,
            0.5,
            1.5,
            30.0,
            3.0e38,
        ];
        special_samples(rng, d, 1, Domain::Any, &edges)
    })
}

/// The edge values of `polygamma` and `zeta`: not zero (see [`digamma`]),
/// and not infinite exponents, for which XLA's results depend on flushing
/// subnormal numbers to zero.
const POLYGAMMA_EDGES: [f64; 8] = [f64::NAN, -1.0, -2.5, 0.5, 1.0, 2.0, 3.5, 30.0];

/// `polygamma(n, x)`: natural numbers `n` (and one that is not).
fn polygamma() -> OpInfo {
    OpInfo::new(p::POLYGAMMA, &FLOATS, |rng, d| {
        let mut samples = special_samples(rng, d, 2, Domain::Positive, &POLYGAMMA_EDGES);
        for (i, shape) in [&[5][..], &[2, 3]].into_iter().enumerate() {
            let size: usize = shape.iter().product();
            let n: Vec<Value> = (0..size)
                .map(|k| Value::Float(((k + i) % 4) as f64))
                .collect();
            samples.push(Sample::new(
                format!("orders {shape:?}"),
                Params::None,
                vec![
                    from_values(&n, shape, d),
                    rng.array(shape, d, Domain::Positive),
                ],
            ));
        }
        samples
    })
}

/// `zeta(x, q)`: mostly `x > 1`.
fn zeta() -> OpInfo {
    OpInfo::new(p::ZETA, &FLOATS, |rng, d| {
        let mut samples = special_samples(rng, d, 2, Domain::Positive, &POLYGAMMA_EDGES);
        for shape in [&[5][..], &[2, 3]] {
            let x = rng.array(shape, d, Domain::Positive);
            let x = from_values(
                &(0..x.size())
                    .map(|i| match x.get(i) {
                        Value::Float(v) => Value::Float(v + 1.5),
                        v => v,
                    })
                    .collect::<Vec<_>>(),
                shape,
                d,
            );
            samples.push(Sample::new(
                format!("x > 1 {shape:?}"),
                Params::None,
                vec![x, rng.array(shape, d, Domain::Positive)],
            ));
        }
        samples
    })
}

/// `regularized_incomplete_beta(a, b, x)` with `x` in `(0, 1)`, and the
/// edge values for each operand.
fn betainc() -> OpInfo {
    OpInfo::new(p::REGULARIZED_INCOMPLETE_BETA, &FLOATS, |rng, d| {
        let mut samples: Vec<Sample> = SHAPES
            .iter()
            .map(|&shape| {
                Sample::new(
                    format!("{shape:?}"),
                    Params::None,
                    vec![
                        rng.array(shape, d, Domain::Positive),
                        rng.array(shape, d, Domain::Positive),
                        rng.array(shape, d, Domain::Probability),
                    ],
                )
            })
            .collect();
        let edge = edge_values(d);
        let n = edge.size();
        for k in 0..3 {
            let mut args: Vec<HostArray> = vec![
                rng.array([n], d, Domain::Positive),
                rng.array([n], d, Domain::Positive),
                rng.array([n], d, Domain::Probability),
            ];
            args[k] = edge.clone();
            samples.push(Sample::new(format!("edge values {k}"), Params::None, args));
        }
        samples
    })
}

fn round() -> OpInfo {
    OpInfo::new(p::ROUND, &FLOATS, |rng, d| {
        [RoundingMethod::AwayFromZero, RoundingMethod::ToNearestEven]
            .into_iter()
            .flat_map(|method| {
                elementwise_samples(rng, d, 1, Domain::Any, &Params::Round { method })
            })
            .collect()
    })
}

fn integer_pow() -> OpInfo {
    OpInfo::new(p::INTEGER_POW, &NUMBERS, |rng, d| {
        let mut ys = vec![0, 1, 2, 3, 5];
        if d.is_float() {
            ys.extend([-1, -2]);
        }
        ys.into_iter()
            .flat_map(|y| elementwise_samples(rng, d, 1, Domain::Any, &Params::IntegerPow { y }))
            .collect()
    })
}

fn convert() -> OpInfo {
    OpInfo::new(p::CONVERT_ELEMENT_TYPE, &DType::ALL, |rng, d| {
        DType::ALL
            .into_iter()
            .flat_map(|to| {
                let params = Params::Convert { new_dtype: to };
                [
                    Sample::new(
                        format!("to {to}"),
                        params.clone(),
                        vec![rng.array([2, 3], d, Domain::Any)],
                    ),
                    Sample::new(format!("edge values to {to}"), params, vec![edge_values(d)]),
                ]
            })
            .collect()
    })
}

fn bitcast() -> OpInfo {
    // As in JAX, booleans and complex numbers cannot be reinterpreted.
    let bits = |d: DType| d != DType::Bool && !d.is_complex();
    let dtypes: Vec<DType> = DType::ALL.into_iter().filter(|&d| bits(d)).collect();
    OpInfo::new(p::BITCAST_CONVERT_TYPE, &dtypes, move |_, d| {
        DType::ALL
            .into_iter()
            .filter(|&to| bits(to) && to.size_in_bytes() == d.size_in_bytes())
            .map(|to| {
                Sample::new(
                    format!("to {to}"),
                    Params::Convert { new_dtype: to },
                    vec![edge_values(d)],
                )
            })
            .collect()
    })
}

fn select_n() -> OpInfo {
    OpInfo::new(p::SELECT_N, &LAYOUT, |rng, d| {
        let case = |rng: &mut Rng, shape: &[usize]| rng.array(shape, d, Domain::Any);
        let which_i32 = from_values(&[-1, 0, 1, 2, 3, 7].map(Value::Int), [2, 3], DType::I32);
        vec![
            Sample::new(
                "bool",
                Params::None,
                vec![
                    rng.array([2, 3], DType::Bool, Domain::Any),
                    case(rng, &[2, 3]),
                    case(rng, &[2, 3]),
                ],
            ),
            Sample::new(
                "scalar bool",
                Params::None,
                vec![HostArray::scalar(true), case(rng, &[4]), case(rng, &[4])],
            ),
            Sample::new(
                "scalars",
                Params::None,
                vec![HostArray::scalar(false), case(rng, &[]), case(rng, &[])],
            ),
            Sample::new(
                "one case",
                Params::None,
                vec![rng.array([3], DType::Bool, Domain::Any), case(rng, &[3])],
            ),
            Sample::new(
                "i32, three cases",
                Params::None,
                vec![
                    which_i32,
                    case(rng, &[2, 3]),
                    case(rng, &[2, 3]),
                    case(rng, &[2, 3]),
                ],
            ),
            Sample::new(
                "scalar i32",
                Params::None,
                vec![
                    HostArray::scalar(1i32),
                    case(rng, &[2]),
                    case(rng, &[2]),
                    case(rng, &[2]),
                ],
            ),
        ]
    })
}

fn clamp() -> OpInfo {
    OpInfo::new(p::CLAMP, &NUMERIC, |rng, d| {
        let scalar = |v: f64| from_values(&[Value::Float(v)], Shape::scalar(), d);
        let edge = edge_values(d);
        let n = edge.size();
        vec![
            Sample::new(
                "scalar bounds",
                Params::None,
                vec![scalar(1.0), rng.array([2, 3], d, Domain::Any), scalar(5.0)],
            ),
            Sample::new(
                "array bounds",
                Params::None,
                vec![
                    rng.array([4], d, Domain::Any),
                    rng.array([4], d, Domain::Any),
                    rng.array([4], d, Domain::Any),
                ],
            ),
            {
                // `lo <= hi`, where JAX's derivative rules hold.
                let a = rng
                    .array([4], d, Domain::Any)
                    .convert(DType::F64)
                    .to_vec::<f64>()
                    .expect("f64");
                let b = rng
                    .array([4], d, Domain::Any)
                    .convert(DType::F64)
                    .to_vec::<f64>()
                    .expect("f64");
                let lo: Vec<Value> = a
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| Value::Float(x.min(*y)))
                    .collect();
                let hi: Vec<Value> = a
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| Value::Float(x.max(*y)))
                    .collect();
                Sample::new(
                    "ordered array bounds",
                    Params::None,
                    vec![
                        from_values(&lo, Shape::from([4]), d),
                        rng.array([4], d, Domain::Any),
                        from_values(&hi, Shape::from([4]), d),
                    ],
                )
            },
            Sample::new(
                "edge values",
                Params::None,
                vec![scalar(0.0), edge.clone(), scalar(2.0)],
            ),
            Sample::new(
                "edge bounds",
                Params::None,
                vec![edge.clone(), rng.array([n], d, Domain::Any), edge],
            ),
        ]
    })
}

fn structural() -> Vec<OpInfo> {
    let s = |name: &str, params: Params, args: Vec<HostArray>| Sample::new(name, params, args);
    vec![
        OpInfo::new(p::BROADCAST_IN_DIM, &LAYOUT, move |rng, d| {
            let bcast = |shape: &[usize], dims: &[usize]| Params::BroadcastInDim {
                shape: Shape::from(shape.to_vec()),
                broadcast_dimensions: dims.to_vec(),
            };
            vec![
                s(
                    "rows",
                    bcast(&[2, 3], &[1]),
                    vec![rng.array([3], d, Domain::Any)],
                ),
                s(
                    "scalar",
                    bcast(&[2, 2], &[]),
                    vec![rng.array([], d, Domain::Any)],
                ),
                s(
                    "size 1",
                    bcast(&[2, 3, 4], &[0, 2]),
                    vec![rng.array([2, 1], d, Domain::Any)],
                ),
                s(
                    "empty",
                    bcast(&[0, 3], &[1]),
                    vec![rng.array([3], d, Domain::Any)],
                ),
            ]
        }),
        OpInfo::new(p::RESHAPE, &LAYOUT, move |rng, d| {
            let reshape = |shape: &[usize]| Params::Reshape {
                new_sizes: Shape::from(shape.to_vec()),
            };
            vec![
                s(
                    "2x3 to 3x2",
                    reshape(&[3, 2]),
                    vec![rng.array([2, 3], d, Domain::Any)],
                ),
                s(
                    "6 to 1x2x3",
                    reshape(&[1, 2, 3]),
                    vec![rng.array([6], d, Domain::Any)],
                ),
                s("scalar", reshape(&[1]), vec![rng.array([], d, Domain::Any)]),
                s(
                    "empty",
                    reshape(&[2, 0]),
                    vec![rng.array([0, 2], d, Domain::Any)],
                ),
            ]
        }),
        OpInfo::new(p::TRANSPOSE, &LAYOUT, move |rng, d| {
            let perm = |p: &[usize]| Params::Transpose {
                permutation: p.to_vec(),
            };
            vec![
                s("2d", perm(&[1, 0]), vec![rng.array([2, 3], d, Domain::Any)]),
                s(
                    "3d",
                    perm(&[2, 0, 1]),
                    vec![rng.array([2, 3, 4], d, Domain::Any)],
                ),
                s("scalar", perm(&[]), vec![rng.array([], d, Domain::Any)]),
            ]
        }),
        OpInfo::new(p::SLICE, &LAYOUT, move |rng, d| {
            let slice = |start: &[usize], limit: &[usize], strides: &[usize]| Params::Slice {
                start_indices: start.to_vec(),
                limit_indices: limit.to_vec(),
                strides: strides.to_vec(),
            };
            vec![
                s(
                    "1d",
                    slice(&[1], &[4], &[1]),
                    vec![rng.array([5], d, Domain::Any)],
                ),
                s(
                    "strided",
                    slice(&[1, 0], &[6, 4], &[2, 3]),
                    vec![rng.array([6, 4], d, Domain::Any)],
                ),
                s(
                    "empty",
                    slice(&[2], &[2], &[1]),
                    vec![rng.array([5], d, Domain::Any)],
                ),
            ]
        }),
        OpInfo::new(p::DYNAMIC_SLICE, &LAYOUT, move |rng, d| {
            let sizes = |s: &[usize]| Params::DynamicSlice {
                slice_sizes: s.to_vec(),
            };
            let mut samples = Vec::new();
            for start in [1i32, 4, -2] {
                samples.push(s(
                    &format!("start {start}"),
                    sizes(&[2]),
                    vec![rng.array([5], d, Domain::Any), HostArray::scalar(start)],
                ));
            }
            samples.push(s(
                "2d, i64 starts",
                sizes(&[2, 2]),
                vec![
                    rng.array([3, 4], d, Domain::Any),
                    HostArray::scalar(2i64),
                    HostArray::scalar(1i64),
                ],
            ));
            samples.push(s(
                "u32 starts",
                sizes(&[1, 3]),
                vec![
                    rng.array([3, 4], d, Domain::Any),
                    HostArray::scalar(7u32),
                    HostArray::scalar(0u32),
                ],
            ));
            samples
        }),
        OpInfo::new(p::DYNAMIC_UPDATE_SLICE, &LAYOUT, move |rng, d| {
            let mut samples = Vec::new();
            for start in [1i32, 4, -2] {
                samples.push(s(
                    &format!("start {start}"),
                    Params::None,
                    vec![
                        rng.array([5], d, Domain::Any),
                        rng.array([2], d, Domain::Any),
                        HostArray::scalar(start),
                    ],
                ));
            }
            samples.push(s(
                "2d",
                Params::None,
                vec![
                    rng.array([3, 4], d, Domain::Any),
                    rng.array([2, 2], d, Domain::Any),
                    HostArray::scalar(2i64),
                    HostArray::scalar(-1i64),
                ],
            ));
            samples
        }),
        OpInfo::new(p::CONCATENATE, &LAYOUT, move |rng, d| {
            vec![
                s(
                    "dim 1",
                    Params::Concatenate { dimension: 1 },
                    vec![
                        rng.array([2, 1], d, Domain::Any),
                        rng.array([2, 3], d, Domain::Any),
                        rng.array([2, 0], d, Domain::Any),
                    ],
                ),
                s(
                    "dim 0",
                    Params::Concatenate { dimension: 0 },
                    vec![
                        rng.array([2], d, Domain::Any),
                        rng.array([3], d, Domain::Any),
                    ],
                ),
            ]
        }),
        OpInfo::new(p::PAD, &LAYOUT, move |rng, d| {
            let pad = |c: &[(i64, i64, usize)]| Params::Pad {
                padding_config: c.to_vec(),
            };
            vec![
                s(
                    "edges",
                    pad(&[(1, 2, 0)]),
                    vec![
                        rng.array([3], d, Domain::Any),
                        rng.array([], d, Domain::Any),
                    ],
                ),
                s(
                    "negative and interior",
                    pad(&[(-1, 1, 1)]),
                    vec![
                        rng.array([4], d, Domain::Any),
                        rng.array([], d, Domain::Any),
                    ],
                ),
                s(
                    "2d",
                    pad(&[(0, 1, 1), (2, -1, 0)]),
                    vec![
                        rng.array([2, 3], d, Domain::Any),
                        rng.array([], d, Domain::Any),
                    ],
                ),
            ]
        }),
        OpInfo::new(p::REV, &LAYOUT, move |rng, d| {
            let rev = |dims: &[usize]| Params::Rev {
                dimensions: dims.to_vec(),
            };
            vec![
                s("1d", rev(&[0]), vec![rng.array([5], d, Domain::Any)]),
                s("2d", rev(&[0, 1]), vec![rng.array([2, 3], d, Domain::Any)]),
                s(
                    "one of two",
                    rev(&[1]),
                    vec![rng.array([2, 3], d, Domain::Any)],
                ),
            ]
        }),
        OpInfo::new(p::IOTA, &NUMERIC, move |_, d| {
            let iota = |shape: &[usize], dimension: usize| Params::Iota {
                dtype: d,
                shape: Shape::from(shape.to_vec()),
                dimension,
            };
            vec![
                s("1d", iota(&[5], 0), vec![]),
                s("2d", iota(&[2, 3], 1), vec![]),
                s("empty", iota(&[0, 3], 0), vec![]),
            ]
        }),
    ]
}

const SORTED: [DType; 8] = [
    DType::Bool,
    DType::I8,
    DType::I32,
    DType::U32,
    DType::F16,
    DType::BF16,
    DType::F32,
    DType::F64,
];

/// Samples of `sort`: one operand, keys with values, two keys, along each
/// dimension. Samples with equal keys (ties, `-0.0` and `0.0`, NaNs) are
/// named `edge`: their derivatives are not defined.
fn sort() -> OpInfo {
    OpInfo::new(p::SORT, &SORTED, |rng, d| {
        let s = |dimension: usize, num_keys: usize| Params::Sort {
            dimension,
            is_stable: true,
            num_keys,
        };
        let iota = |n: usize| HostArray::from_vec((0..n as i32).collect::<Vec<_>>(), [n]);
        let mut samples = vec![
            Sample::new("1-D", s(0, 1), vec![rng.array([7], d, Domain::Any)]),
            Sample::new(
                "2-D along 0",
                s(0, 1),
                vec![rng.array([3, 4], d, Domain::Any)],
            ),
            Sample::new(
                "2-D along 1",
                s(1, 1),
                vec![rng.array([3, 4], d, Domain::Any)],
            ),
            Sample::new(
                "3-D along 1",
                s(1, 1),
                vec![rng.array([2, 3, 2], d, Domain::Any)],
            ),
            Sample::new("empty", s(1, 1), vec![rng.array([0, 3], d, Domain::Any)]),
            Sample::new(
                "unstable",
                Params::Sort {
                    dimension: 0,
                    is_stable: false,
                    num_keys: 1,
                },
                vec![rng.array([6], d, Domain::Any)],
            ),
            Sample::new(
                "key and value",
                s(0, 1),
                vec![
                    rng.array([5], d, Domain::Any),
                    rng.array([5], DType::F64, Domain::Any),
                ],
            ),
            Sample::new(
                "key and indices along 1",
                s(1, 1),
                vec![
                    rng.array([2, 4], d, Domain::Any),
                    rng.array([2, 4], DType::I32, Domain::Any),
                ],
            ),
            Sample::new(
                "two keys along 0",
                s(0, 2),
                vec![
                    rng.array([4, 2], d, Domain::Any),
                    rng.array([4, 2], d, Domain::Any),
                    rng.array([4, 2], d, Domain::Any),
                ],
            ),
            Sample::new(
                "two keys along 1",
                s(1, 2),
                vec![
                    rng.array([2, 5], d, Domain::Any),
                    rng.array([2, 5], DType::I32, Domain::Any),
                ],
            ),
        ];
        // Ties keep their order; the second key breaks them.
        let ties = from_values(&[1, 0, 1, 0, 1, 0].map(Value::Int), [6], d);
        samples.push(Sample::new(
            "edge: ties",
            s(0, 1),
            vec![ties.clone(), iota(6)],
        ));
        let second = from_values(&[3, 1, 2, 2, 0, 1].map(Value::Int), [6], DType::I32);
        samples.push(Sample::new(
            "edge: ties broken by a second key",
            s(0, 2),
            vec![ties, second, iota(6)],
        ));
        let edge = edge_values(d);
        let n = edge.size();
        samples.push(Sample::new("edge values", s(0, 1), vec![edge, iota(n)]));
        if d.is_float() {
            let (nan, inf) = (f64::NAN, f64::INFINITY);
            let v = [
                1.0, -nan, 0.0, -0.0, -inf, nan, inf, -0.0, 0.0, nan, -1.0, -nan,
            ];
            let x = HostArray::from_vec(v.to_vec(), [12]).convert(d);
            samples.push(Sample::new(
                "edge: NaN and zeros",
                s(0, 1),
                vec![x, iota(12)],
            ));
        }
        samples
    })
}

/// Values for products of many elements: near 1 for floats (so that
/// products neither overflow nor vanish), in `[-1, 1]` for integers.
fn near_one(rng: &mut Rng, shape: &[usize], d: DType) -> HostArray {
    if !d.is_float() {
        return rng.array(shape.to_vec(), d, Domain::Unit);
    }
    let n: usize = shape.iter().product();
    let v: Vec<Value> = (0..n)
        .map(|_| Value::Float(rng.uniform(0.9, 1.1)))
        .collect();
    from_values(&v, shape.to_vec(), d)
}

/// Samples of the cumulative reductions: along each dimension, forward and
/// in reverse, empty, and lines longer than the blocks (16) into which XLA
/// rewrites long scans on CPU, in one and two levels. Samples with NaN and
/// infinities (and ties, whose derivatives are not defined) are named
/// `edge`.
fn cumulative() -> Vec<OpInfo> {
    let info = |prim: Prim, dtypes: &[DType]| {
        let prod = prim == p::CUMPROD;
        OpInfo::new(prim, dtypes, move |rng, d| {
            let c = |axis: usize, reverse: bool| Params::Cumulative { axis, reverse };
            let arr = |rng: &mut Rng, shape: &[usize]| {
                if prod && shape.iter().product::<usize>() > 16 {
                    near_one(rng, shape, d)
                } else {
                    rng.array(shape.to_vec(), d, Domain::Any)
                }
            };
            let mut samples = vec![
                Sample::new("1-D", c(0, false), vec![arr(rng, &[7])]),
                Sample::new("1-D reverse", c(0, true), vec![arr(rng, &[7])]),
                Sample::new("2-D along 0", c(0, false), vec![arr(rng, &[3, 4])]),
                Sample::new("2-D along 1 reverse", c(1, true), vec![arr(rng, &[3, 4])]),
                Sample::new("3-D along 1", c(1, false), vec![arr(rng, &[2, 3, 2])]),
                Sample::new("empty axis", c(1, false), vec![arr(rng, &[2, 0])]),
                Sample::new("empty", c(1, true), vec![arr(rng, &[0, 3])]),
                Sample::new("blocks", c(0, false), vec![arr(rng, &[40])]),
                Sample::new("blocks reverse", c(0, true), vec![arr(rng, &[37])]),
                Sample::new(
                    "nested blocks along 0 reverse",
                    c(0, true),
                    vec![arr(rng, &[300, 2])],
                ),
                Sample::new(
                    "nested blocks along 1",
                    c(1, false),
                    vec![arr(rng, &[2, 300])],
                ),
            ];
            if d.is_float() {
                let (nan, inf) = (f64::NAN, f64::INFINITY);
                let v = [1.0, -0.0, 0.5, nan, 2.0, -1.0, -inf, 3.0, inf, -2.0];
                let x = from_values(&v.map(Value::Float), [10], d);
                samples.push(Sample::new("edge: NaN", c(0, false), vec![x.clone()]));
                samples.push(Sample::new("edge: NaN reverse", c(0, true), vec![x]));
                for v in [inf, -inf] {
                    let x = from_values(&[1.0, v, -2.0, 0.5, v].map(Value::Float), [5], d);
                    samples.push(Sample::new(format!("edge: {v}"), c(0, false), vec![x]));
                }
                let x = from_values(&[-0.0, 0.0, -0.0, 1.0, 1.0].map(Value::Float), [5], d);
                samples.push(Sample::new("edge: zeros and ties", c(0, true), vec![x]));
            } else {
                samples.push(Sample::new(
                    "edge values",
                    c(0, false),
                    vec![edge_values(d)],
                ));
                samples.push(Sample::new(
                    "edge values reverse",
                    c(0, true),
                    vec![edge_values(d)],
                ));
            }
            samples
        })
        // XLA computes exponentials and logarithms with its own
        // approximations, and 16-bit floats in `f32`.
        .xla_tolerance(4e-3, 1e-5)
    };
    vec![
        info(p::CUMSUM, &NUMBERS),
        info(p::CUMPROD, &NUMBERS),
        info(p::CUMMAX, &NUMERIC),
        info(p::CUMMIN, &NUMERIC),
        info(p::CUMLOGSUMEXP, &FLOATS),
    ]
}

/// Samples of `top_k`: along the last and other dimensions, `k` from 0 to
/// the size, empty, ties (which keep their order), and floats with NaNs of
/// both signs and zeros of both signs (ordered by their bits).
/// Samples of `fft`: complex transforms of complex operands, real
/// transforms of `f32` and `f64`, and inverse real transforms of complex
/// operands, of one to three axes, of lengths that are powers of two and
/// not, including an empty batch.
fn fft() -> OpInfo {
    OpInfo::new(
        p::FFT,
        &[DType::F32, DType::F64, DType::C64, DType::C128],
        |rng, d| {
            let p = |fft_type: FftType, fft_lengths: &[usize]| Params::Fft {
                fft_type,
                fft_lengths: fft_lengths.to_vec(),
            };
            // (operand shape, lengths) of the forward transforms.
            let forward: [(&[usize], &[usize]); 7] = [
                (&[8], &[8]),
                (&[7], &[7]),
                (&[1], &[1]),
                (&[3, 5], &[5]),
                (&[2, 4, 6], &[4, 6]),
                (&[2, 3, 4, 5], &[3, 4, 5]),
                (&[0, 4], &[4]),
            ];
            // (operand shape, lengths) of the inverse real transforms.
            let inverse_real: [(&[usize], &[usize]); 5] = [
                (&[5], &[8]),
                (&[3, 4], &[6]),
                (&[4], &[7]),
                (&[2, 3, 4], &[3, 6]),
                (&[2, 3, 2, 3], &[3, 2, 5]),
            ];
            let mut samples = Vec::new();
            let types: &[FftType] = if d.is_complex() {
                &[FftType::Fft, FftType::Ifft]
            } else {
                &[FftType::Rfft]
            };
            for &t in types {
                for (shape, lengths) in forward {
                    samples.push(Sample::new(
                        format!("{} {lengths:?}", t.name()),
                        p(t, lengths),
                        vec![rng.array(shape, d, Domain::Any)],
                    ));
                }
            }
            if d.is_complex() {
                for (shape, lengths) in inverse_real {
                    samples.push(Sample::new(
                        format!("IRFFT {lengths:?}"),
                        p(FftType::Irfft, lengths),
                        vec![rng.array(shape, d, Domain::Any)],
                    ));
                }
            }
            samples
        },
    )
    // XLA computes `complex64` transforms in `f32`, and ruxla in `f64`.
    .xla_tolerance(1e-4, 1e-4)
}

fn top_k() -> OpInfo {
    OpInfo::new(p::TOP_K, &SORTED, |rng, d| {
        let t = |k: usize, axis: usize| Params::TopK {
            k,
            axis,
            is_stable: true,
        };
        let mut samples = vec![
            Sample::new("1-D", t(3, 0), vec![rng.array([7], d, Domain::Any)]),
            Sample::new("k = 1", t(1, 0), vec![rng.array([5], d, Domain::Any)]),
            Sample::new("k = size", t(6, 0), vec![rng.array([6], d, Domain::Any)]),
            Sample::new("k = 0", t(0, 0), vec![rng.array([4], d, Domain::Any)]),
            Sample::new("2-D", t(2, 1), vec![rng.array([3, 5], d, Domain::Any)]),
            Sample::new("along 0", t(2, 0), vec![rng.array([5, 3], d, Domain::Any)]),
            Sample::new(
                "3-D along 1",
                t(3, 1),
                vec![rng.array([2, 4, 3], d, Domain::Any)],
            ),
            Sample::new("empty", t(2, 1), vec![rng.array([0, 4], d, Domain::Any)]),
        ];
        if matches!(d, DType::F32 | DType::F64) {
            // Distinct values, whose order does not depend on stability.
            samples.push(Sample::new(
                "unstable",
                Params::TopK {
                    k: 4,
                    axis: 0,
                    is_stable: false,
                },
                vec![rng.array([6], d, Domain::Any)],
            ));
        }
        let ties = from_values(&[1, 0, 1, 0, 1, 0].map(Value::Int), [6], d);
        samples.push(Sample::new("edge: ties", t(4, 0), vec![ties]));
        let edge = edge_values(d);
        let n = edge.size();
        samples.push(Sample::new("edge values", t(n, 0), vec![edge]));
        if d.is_float() {
            let (nan, inf) = (f64::NAN, f64::INFINITY);
            let v = [
                1.0, -nan, 0.0, -0.0, -inf, nan, inf, -0.0, 0.0, nan, -1.0, -nan,
            ];
            let x = from_values(&v.map(Value::Float), [12], d);
            samples.push(Sample::new(
                "edge: NaN and zeros",
                t(12, 0),
                vec![x.clone()],
            ));
            samples.push(Sample::new("edge: NaN and zeros, k = 5", t(5, 0), vec![x]));
        }
        samples
    })
}

fn reductions() -> Vec<OpInfo> {
    let reduce = |prim: Prim, dtypes: &[DType]| {
        OpInfo::new(prim, dtypes, |rng, d| {
            let r = |axes: &[usize]| Params::Reduce {
                axes: axes.to_vec(),
            };
            let mut samples = vec![
                Sample::new("axis 0", r(&[0]), vec![rng.array([2, 3], d, Domain::Any)]),
                Sample::new("axis 1", r(&[1]), vec![rng.array([2, 3], d, Domain::Any)]),
                Sample::new("all", r(&[0, 1]), vec![rng.array([2, 3], d, Domain::Any)]),
                Sample::new("none", r(&[]), vec![rng.array([], d, Domain::Any)]),
                Sample::new("empty", r(&[0]), vec![rng.array([0, 2], d, Domain::Any)]),
            ];
            if d.is_float() {
                // Each NaN or infinity separately, among ordinary values.
                for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    let x = from_values(&[1.0, v, -2.0, 0.5].map(Value::Float), [2, 2], d);
                    samples.push(Sample::new(format!("with {v}"), r(&[1]), vec![x]));
                }
            } else {
                samples.push(Sample::new("edge values", r(&[0]), vec![edge_values(d)]));
            }
            samples
        })
        // Sums are accumulated in a different order.
        .xla_tolerance(2e-3, 1e-5)
    };
    let arg = |prim: Prim| {
        OpInfo::new(prim, &ORDERED_NUMBERS, |rng, d| {
            let a = |axis: usize, index_dtype: DType| Params::ArgMinMax { axis, index_dtype };
            let mut samples = vec![
                Sample::new(
                    "axis 0",
                    a(0, DType::I32),
                    vec![rng.array([2, 3], d, Domain::Any)],
                ),
                Sample::new(
                    "axis 1",
                    a(1, DType::I64),
                    vec![rng.array([2, 3], d, Domain::Any)],
                ),
                Sample::new(
                    "ties",
                    a(0, DType::I32),
                    vec![from_values(&[1, 3, 3, 1].map(Value::Int), [4], d)],
                ),
                Sample::new("edge values", a(0, DType::I32), vec![edge_values(d)]),
            ];
            if d.is_float() {
                let x = from_values(&[1.0, f64::NAN, 5.0, f64::NAN].map(Value::Float), [4], d);
                samples.push(Sample::new("NaN", a(0, DType::I32), vec![x]));
            }
            samples
        })
    };
    let sums: Vec<DType> = NUMBERS.to_vec();
    vec![
        reduce(p::REDUCE_SUM, &sums),
        reduce(p::REDUCE_MAX, &ORDERED),
        reduce(p::REDUCE_MIN, &ORDERED),
        arg(p::ARGMAX),
        arg(p::ARGMIN),
    ]
}

fn dot_general() -> OpInfo {
    OpInfo::new(p::DOT_GENERAL, &NUMBERS, |rng, d| {
        let dot = |lc: &[usize], rc: &[usize], lb: &[usize], rb: &[usize], pref: Option<DType>| {
            Params::DotGeneral {
                dimension_numbers: DotDims {
                    lhs_contracting: lc.to_vec(),
                    rhs_contracting: rc.to_vec(),
                    lhs_batch: lb.to_vec(),
                    rhs_batch: rb.to_vec(),
                },
                precision: Precision::Highest,
                preferred_element_type: pref,
            }
        };
        let a = |rng: &mut Rng, shape: &[usize]| rng.array(shape, d, Domain::Any);
        let mut samples = vec![
            Sample::new(
                "matmul",
                dot(&[1], &[0], &[], &[], None),
                vec![a(rng, &[2, 3]), a(rng, &[3, 4])],
            ),
            Sample::new(
                "batched",
                dot(&[2], &[1], &[0], &[0], None),
                vec![a(rng, &[2, 2, 3]), a(rng, &[2, 3, 2])],
            ),
            Sample::new(
                "vectors",
                dot(&[0], &[0], &[], &[], None),
                vec![a(rng, &[3]), a(rng, &[3])],
            ),
            Sample::new(
                "outer",
                dot(&[], &[], &[], &[], None),
                vec![a(rng, &[2]), a(rng, &[3])],
            ),
            Sample::new(
                "empty",
                dot(&[1], &[0], &[], &[], None),
                vec![a(rng, &[2, 0]), a(rng, &[0, 3])],
            ),
        ];
        let wider = match d {
            DType::I8 | DType::U8 => Some(DType::I32),
            DType::F16 | DType::BF16 => Some(DType::F32),
            _ => None,
        };
        if let Some(to) = wider {
            samples.push(Sample::new(
                format!("as {to}"),
                dot(&[1], &[0], &[], &[], Some(to)),
                vec![a(rng, &[2, 3]), a(rng, &[3, 4])],
            ));
        }
        samples
    })
    // Products are accumulated in a different order.
    .xla_tolerance(2e-3, 1e-5)
}

/// The element types of convolutions.
const CONV: [DType; 6] = [
    DType::I8,
    DType::I32,
    DType::F16,
    DType::BF16,
    DType::F32,
    DType::F64,
];

fn conv_general_dilated() -> OpInfo {
    OpInfo::new(p::CONV_GENERAL_DILATED, &CONV, |rng, d| {
        /// The window, layout, and groups of a sample.
        struct C<'a> {
            strides: &'a [usize],
            padding: &'a [(i64, i64)],
            lhs_dilation: &'a [usize],
            rhs_dilation: &'a [usize],
            dims: ConvDims,
            groups: (usize, usize),
            preferred: Option<DType>,
        }
        let conv = |c: C<'_>| Params::ConvGeneralDilated {
            window_strides: c.strides.to_vec(),
            padding: c.padding.to_vec(),
            lhs_dilation: c.lhs_dilation.to_vec(),
            rhs_dilation: c.rhs_dilation.to_vec(),
            dimension_numbers: c.dims,
            feature_group_count: c.groups.0,
            batch_group_count: c.groups.1,
            precision: Precision::Highest,
            preferred_element_type: c.preferred,
        };
        let simple = |strides: &'static [usize], padding: &'static [(i64, i64)]| C {
            strides,
            padding,
            lhs_dilation: &[1, 1][..strides.len()],
            rhs_dilation: &[1, 1][..strides.len()],
            dims: ConvDims::canonical(strides.len() + 2),
            groups: (1, 1),
            preferred: None,
        };
        // NHWC, HWIO, NHWC (as Flax lays them out).
        let nhwc = ConvDims {
            lhs_spec: vec![0, 3, 1, 2],
            rhs_spec: vec![3, 2, 0, 1],
            out_spec: vec![0, 3, 1, 2],
        };
        let a = |rng: &mut Rng, shape: &[usize]| rng.array(shape, d, Domain::Any);
        let mut samples = vec![
            Sample::new(
                "1-D",
                conv(simple(&[1], &[(0, 0)])),
                vec![a(rng, &[2, 3, 5]), a(rng, &[4, 3, 2])],
            ),
            Sample::new(
                "1-D strides and padding",
                conv(simple(&[2], &[(1, 2)])),
                vec![a(rng, &[2, 3, 5]), a(rng, &[4, 3, 3])],
            ),
            Sample::new(
                "2-D NCHW",
                conv(simple(&[2, 1], &[(1, 1), (0, 1)])),
                vec![a(rng, &[2, 3, 5, 4]), a(rng, &[4, 3, 3, 2])],
            ),
            Sample::new(
                "2-D NHWC same",
                conv(C {
                    dims: nhwc.clone(),
                    ..simple(&[1, 1], &[(1, 1), (0, 1)])
                }),
                vec![a(rng, &[2, 4, 3, 3]), a(rng, &[3, 2, 3, 2])],
            ),
            Sample::new(
                "dilations and negative padding",
                conv(C {
                    lhs_dilation: &[2, 1],
                    rhs_dilation: &[1, 2],
                    ..simple(&[1, 2], &[(1, -1), (2, 0)])
                }),
                vec![a(rng, &[1, 2, 4, 5]), a(rng, &[3, 2, 2, 2])],
            ),
            Sample::new(
                "feature groups",
                conv(C {
                    groups: (2, 1),
                    ..simple(&[1, 1], &[(0, 0), (1, 0)])
                }),
                vec![a(rng, &[2, 4, 3, 3]), a(rng, &[6, 2, 2, 2])],
            ),
            Sample::new(
                "depthwise NHWC",
                conv(C {
                    dims: nhwc.clone(),
                    groups: (3, 1),
                    ..simple(&[2, 1], &[(1, 1), (1, 1)])
                }),
                vec![a(rng, &[1, 4, 4, 3]), a(rng, &[3, 3, 1, 6])],
            ),
            Sample::new(
                "batch groups",
                conv(C {
                    groups: (1, 2),
                    ..simple(&[1], &[(1, 0)])
                }),
                vec![a(rng, &[4, 2, 4]), a(rng, &[6, 2, 2])],
            ),
            Sample::new(
                "no spatial dimensions",
                conv(simple(&[], &[])),
                vec![a(rng, &[2, 3]), a(rng, &[4, 3])],
            ),
            Sample::new(
                "empty",
                conv(simple(&[1], &[(0, 0)])),
                vec![a(rng, &[2, 3, 2]), a(rng, &[4, 3, 3])],
            ),
        ];
        let wider = match d {
            DType::I8 => Some(DType::I32),
            DType::F16 | DType::BF16 => Some(DType::F32),
            _ => None,
        };
        if let Some(to) = wider {
            samples.push(Sample::new(
                format!("as {to}"),
                conv(C {
                    preferred: Some(to),
                    ..simple(&[1], &[(1, 1)])
                }),
                vec![a(rng, &[2, 3, 5]), a(rng, &[4, 3, 2])],
            ));
        }
        if d.is_float() {
            // NaN and infinities in the input (an infinite kernel would
            // multiply padding, which XLA's CPU backend computes as `0 * w`
            // in some cases and skips in others).
            let x = from_values(
                &[1.0, f64::NAN, -2.0, f64::INFINITY, 0.5, f64::NEG_INFINITY].map(Value::Float),
                [1, 1, 6],
                d,
            );
            samples.push(Sample::new(
                "edge values",
                conv(simple(&[1], &[(1, 1)])),
                vec![x, a(rng, &[2, 1, 2])],
            ));
        }
        samples
    })
    // Products are accumulated in a different order.
    .xla_tolerance(2e-3, 1e-5)
}

/// The parameters of a windowed reduction.
fn window(
    dimensions: &[usize],
    strides: &[usize],
    padding: &[(i64, i64)],
    base_dilation: &[usize],
    window_dilation: &[usize],
) -> Params {
    Params::ReduceWindow {
        window_dimensions: dimensions.to_vec(),
        window_strides: strides.to_vec(),
        padding: padding.to_vec(),
        base_dilation: base_dilation.to_vec(),
        window_dilation: window_dilation.to_vec(),
    }
}

/// Each NaN or infinity among ordinary values (`[2, 3]`), or the edge
/// values of an integer type.
fn window_edge_values(d: DType) -> HostArray {
    if d.is_float() {
        from_values(
            &[1.0, f64::NAN, -2.0, f64::INFINITY, 0.5, f64::NEG_INFINITY].map(Value::Float),
            [2, 3],
            d,
        )
    } else {
        let e = edge_values(d);
        let n = e.size();
        e.reshape([1, n])
    }
}

fn windows() -> Vec<OpInfo> {
    let reduce = |prim: Prim, dtypes: &[DType]| {
        OpInfo::new(prim, dtypes, |rng, d| {
            let a = |rng: &mut Rng, shape: &[usize]| rng.array(shape, d, Domain::Any);
            let edge = window_edge_values(d);
            let edge_len = edge.shape()[1];
            vec![
                Sample::new(
                    "1-D",
                    window(&[2], &[1], &[(0, 0)], &[1], &[1]),
                    vec![a(rng, &[6])],
                ),
                Sample::new(
                    "2-D strides and padding",
                    window(&[2, 2], &[1, 2], &[(0, 1), (0, 0)], &[1, 1], &[1, 1]),
                    vec![a(rng, &[4, 6])],
                ),
                Sample::new(
                    "pooling NHWC",
                    window(
                        &[1, 2, 2, 1],
                        &[1, 2, 2, 1],
                        &[(0, 0), (0, 1), (1, 0), (0, 0)],
                        &[1; 4],
                        &[1; 4],
                    ),
                    vec![a(rng, &[2, 4, 3, 2])],
                ),
                Sample::new(
                    "base dilation",
                    window(&[2, 3], &[1, 2], &[(1, 0), (0, 1)], &[2, 1], &[1, 1]),
                    vec![a(rng, &[3, 5])],
                ),
                Sample::new(
                    "window dilation",
                    window(&[2, 2], &[1, 1], &[(0, 0), (1, 1)], &[1, 2], &[2, 1]),
                    vec![a(rng, &[4, 4])],
                ),
                Sample::new("scalar", window(&[], &[], &[], &[], &[]), vec![a(rng, &[])]),
                Sample::new(
                    "empty",
                    window(&[1, 2], &[1, 1], &[(0, 0), (0, 0)], &[1, 1], &[1, 1]),
                    vec![a(rng, &[0, 3])],
                ),
                Sample::new(
                    "edge values",
                    window(&[1, 2], &[1, 1], &[(0, 0), (1, 0)], &[1, 1], &[1, 1]),
                    vec![edge],
                ),
                Sample::new(
                    "edge values, window over all",
                    window(&[2, edge_len], &[1, 1], &[(0, 0), (0, 0)], &[1, 1], &[1, 1]),
                    vec![window_edge_values(d)],
                ),
            ]
        })
        // Sums are accumulated in a different order.
        .xla_tolerance(2e-3, 1e-5)
    };
    let scatter = OpInfo::new(
        p::SELECT_AND_SCATTER_ADD,
        &[DType::I32, DType::F16, DType::F32, DType::F64],
        |rng, d| {
            let a = |rng: &mut Rng, shape: &[usize]| rng.array(shape, d, Domain::Any);
            let s = |select_prim, dims: &[usize], strides: &[usize], padding: &[(i64, i64)]| {
                Params::SelectAndScatterAdd {
                    select_prim,
                    window_dimensions: dims.to_vec(),
                    window_strides: strides.to_vec(),
                    padding: padding.to_vec(),
                }
            };
            let edge = window_edge_values(d);
            let (rows, cols) = (edge.shape()[0], edge.shape()[1]);
            vec![
                Sample::new(
                    "1-D",
                    s(SelectPrim::Ge, &[2], &[2], &[(0, 0)]),
                    vec![a(rng, &[3]), a(rng, &[6])],
                ),
                Sample::new(
                    "2-D padded",
                    s(SelectPrim::Ge, &[2, 2], &[1, 2], &[(0, 1), (0, 0)]),
                    vec![a(rng, &[4, 3]), a(rng, &[4, 6])],
                ),
                Sample::new(
                    "overlapping minima",
                    s(SelectPrim::Le, &[3], &[1], &[(1, 1)]),
                    vec![a(rng, &[5]), a(rng, &[5])],
                ),
                Sample::new(
                    "edge values",
                    s(SelectPrim::Ge, &[1, 2], &[1, 1], &[(0, 0), (1, 1)]),
                    vec![a(rng, &[rows, cols + 1]), edge],
                ),
            ]
        },
    );
    let gather = OpInfo::new(p::SELECT_AND_GATHER_ADD, &FLOATS, |rng, d| {
        let a = |rng: &mut Rng, shape: &[usize]| rng.array(shape, d, Domain::Any);
        let g = |select_prim, w: Params| {
            let Params::ReduceWindow {
                window_dimensions,
                window_strides,
                padding,
                base_dilation,
                window_dilation,
            } = w
            else {
                unreachable!()
            };
            Params::SelectAndGatherAdd {
                select_prim,
                window_dimensions,
                window_strides,
                padding,
                base_dilation,
                window_dilation,
            }
        };
        vec![
            Sample::new(
                "1-D",
                g(SelectPrim::Ge, window(&[2], &[1], &[(0, 0)], &[1], &[1])),
                vec![a(rng, &[6]), a(rng, &[6])],
            ),
            Sample::new(
                "2-D padded minima",
                g(
                    SelectPrim::Le,
                    window(&[2, 2], &[1, 2], &[(0, 1), (0, 0)], &[1, 1], &[1, 1]),
                ),
                vec![a(rng, &[4, 6]), a(rng, &[4, 6])],
            ),
            Sample::new(
                "base dilation",
                g(
                    SelectPrim::Ge,
                    window(&[2, 3], &[1, 2], &[(1, 0), (0, 1)], &[2, 1], &[1, 1]),
                ),
                vec![a(rng, &[3, 5]), a(rng, &[3, 5])],
            ),
            Sample::new(
                "window dilation",
                g(
                    SelectPrim::Ge,
                    window(&[2, 2], &[1, 1], &[(0, 0), (1, 1)], &[1, 1], &[2, 1]),
                ),
                vec![a(rng, &[4, 4]), a(rng, &[4, 4])],
            ),
            Sample::new(
                "edge values",
                g(
                    SelectPrim::Ge,
                    window(&[1, 2], &[1, 1], &[(0, 0), (1, 0)], &[1, 1], &[1, 1]),
                ),
                vec![a(rng, &[2, 3]), window_edge_values(d)],
            ),
        ]
    });
    vec![
        reduce(p::REDUCE_WINDOW_SUM, &NUMBERS),
        reduce(p::REDUCE_WINDOW_MAX, &ORDERED_NUMBERS),
        reduce(p::REDUCE_WINDOW_MIN, &ORDERED_NUMBERS),
        scatter,
        gather,
    ]
}

fn gather() -> OpInfo {
    OpInfo::new(p::GATHER, &LAYOUT, |rng, d| {
        let rows = GatherDims {
            offset_dims: vec![1],
            collapsed_slice_dims: vec![0],
            start_index_map: vec![0],
            ..GatherDims::default()
        };
        let batched = GatherDims {
            collapsed_slice_dims: vec![1],
            start_index_map: vec![1],
            operand_batching_dims: vec![0],
            start_indices_batching_dims: vec![0],
            ..GatherDims::default()
        };
        let params = |dims: &GatherDims, sizes: &[usize], mode| Params::Gather {
            dimension_numbers: dims.clone(),
            slice_sizes: sizes.to_vec(),
            mode,
            indices_are_sorted: false,
            unique_indices: false,
        };
        let idx = |v: &[i64], shape: &[usize], t: DType| {
            from_values(
                &v.iter().map(|&i| Value::Int(i)).collect::<Vec<_>>(),
                shape.to_vec(),
                t,
            )
        };
        let mut samples = Vec::new();
        for mode in [GatherScatterMode::Clip, GatherScatterMode::PromiseInBounds] {
            samples.push(Sample::new(
                format!("rows {mode:?}"),
                params(&rows, &[1, 3], mode),
                vec![
                    rng.array([5, 3], d, Domain::Any),
                    idx(&[0, 4, -1, 7], &[4, 1], DType::I32),
                ],
            ));
        }
        samples.push(Sample::new(
            "batched",
            params(&batched, &[1, 1], GatherScatterMode::Clip),
            vec![
                rng.array([2, 5], d, Domain::Any),
                idx(&[3, 9], &[2, 1], DType::U8),
            ],
        ));
        samples.push(Sample::new(
            "window",
            params(&rows, &[1, 2], GatherScatterMode::Clip),
            vec![
                rng.array([5, 3], d, Domain::Any),
                idx(&[1, 2], &[2, 1], DType::I64),
            ],
        ));
        samples.push(Sample::new(
            "empty",
            params(&rows, &[1, 3], GatherScatterMode::Clip),
            vec![
                rng.array([5, 3], d, Domain::Any),
                idx(&[], &[0, 1], DType::I32),
            ],
        ));
        samples
    })
}

fn scatters() -> Vec<OpInfo> {
    let info = |prim: Prim, dtypes: &[DType], replace: bool| {
        OpInfo::new(prim, dtypes, move |rng, d| {
            let dims = ScatterDims {
                update_window_dims: vec![1],
                inserted_window_dims: vec![0],
                scatter_dims_to_operand_dims: vec![0],
                ..ScatterDims::default()
            };
            let params = |mode| Params::Scatter {
                dimension_numbers: dims.clone(),
                mode,
                indices_are_sorted: false,
                unique_indices: false,
            };
            let idx = |v: &[i64]| {
                from_values(
                    &v.iter().map(|&i| Value::Int(i)).collect::<Vec<_>>(),
                    [v.len(), 1],
                    DType::I32,
                )
            };
            // Replacing with repeated indices is unspecified, so those
            // samples have unique indices (after clamping).
            let (drop, clip): (&[i64], &[i64]) = if replace {
                (&[0, 2, 3, 7], &[0, 2, 9])
            } else {
                (&[0, 2, 2, 7], &[4, 0, 9, -3])
            };
            vec![
                Sample::new(
                    "drop",
                    params(GatherScatterMode::FillOrDrop),
                    vec![
                        rng.array([5, 3], d, Domain::Any),
                        idx(drop),
                        rng.array([drop.len(), 3], d, Domain::Any),
                    ],
                ),
                Sample::new(
                    "clip",
                    params(GatherScatterMode::Clip),
                    vec![
                        rng.array([5, 3], d, Domain::Any),
                        idx(clip),
                        rng.array([clip.len(), 3], d, Domain::Any),
                    ],
                ),
            ]
        })
        // Repeated indices combine in a different order.
        .xla_tolerance(2e-3, 1e-5)
    };
    vec![
        info(p::SCATTER, &LAYOUT, true),
        info(p::SCATTER_ADD, &NUMBERS, false),
        info(p::SCATTER_MUL, &NUMBERS, false),
        info(p::SCATTER_MIN, &ORDERED_NUMBERS, false),
        info(p::SCATTER_MAX, &ORDERED_NUMBERS, false),
    ]
}

/// Builds functions of the IR for the samples of higher-order primitives.
pub(crate) struct Builder {
    eqns: Vec<Eqn>,
}

impl Builder {
    /// Builds a function from the types of its inputs and a body.
    pub(crate) fn function(
        in_avals: &[AVal],
        body: impl FnOnce(&mut Builder, &[Atom]) -> Vec<Atom>,
    ) -> Arc<Function> {
        let invars: Vec<Var> = in_avals.iter().cloned().map(Var::new).collect();
        let inputs: Vec<Atom> = invars.iter().cloned().map(Atom::Var).collect();
        let mut b = Builder { eqns: Vec::new() };
        let outvars = body(&mut b, &inputs);
        let f = Function {
            invars,
            eqns: b.eqns,
            outvars,
            ..Function::default()
        };
        f.check().expect("a well-typed sample function");
        Arc::new(f)
    }

    /// Applies a primitive.
    pub(crate) fn apply(&mut self, prim: Prim, inputs: &[Atom], params: Params) -> Vec<Atom> {
        let avals: Vec<AVal> = inputs.iter().map(Atom::aval).collect();
        let outputs: Vec<Var> = prim
            .abstract_eval(&avals, &params)
            .expect("a well-typed sample")
            .into_iter()
            .map(Var::new)
            .collect();
        self.eqns.push(Eqn {
            prim,
            inputs: inputs.to_vec(),
            params,
            outputs: outputs.clone(),
            loc: None,
        });
        outputs.into_iter().map(Atom::Var).collect()
    }

    fn rev(&mut self, x: &Atom) -> Atom {
        self.apply(
            p::REV,
            std::slice::from_ref(x),
            Params::Rev {
                dimensions: vec![0],
            },
        )
        .remove(0)
    }
}

fn lit_i32(v: i32) -> Atom {
    Atom::Lit(Literal::new(HostArray::scalar(v)))
}

fn control() -> Vec<OpInfo> {
    vec![
        OpInfo::new(p::JIT, &LAYOUT, |rng, d| {
            let x = AVal::new([3], d);
            let body = Builder::function(&[x.clone(), x], |b, ins| {
                let r = b.rev(&ins[0]);
                vec![r, ins[1].clone(), ins[0].clone()]
            });
            vec![Sample::new(
                "rev",
                Params::Jit {
                    name: String::from("f"),
                    body,
                },
                vec![
                    rng.array([3], d, Domain::Any),
                    rng.array([3], d, Domain::Any),
                ],
            )]
        }),
        OpInfo::new(p::COND, &LAYOUT, |rng, d| {
            let x = AVal::new([3], d);
            let branches = vec![
                Builder::function(&[x.clone(), x.clone()], |_, ins| vec![ins[0].clone()]),
                Builder::function(&[x.clone(), x.clone()], |b, ins| vec![b.rev(&ins[0])]),
                Builder::function(&[x.clone(), x], |_, ins| vec![ins[1].clone()]),
            ];
            [0, 1, 2, -1, 7]
                .into_iter()
                .map(|i| {
                    Sample::new(
                        format!("index {i}"),
                        Params::Cond {
                            branches: branches.clone(),
                        },
                        vec![
                            HostArray::scalar(i),
                            rng.array([3], d, Domain::Any),
                            rng.array([3], d, Domain::Any),
                        ],
                    )
                })
                .collect()
        }),
        OpInfo::new(p::WHILE, &LAYOUT, |rng, d| {
            let i = AVal::scalar(DType::I32);
            let x = AVal::new([3], d);
            // while i < limit: i, x = i + 1, (c if i == 1 else rev(x))
            let cond = Builder::function(&[i.clone(), i.clone(), x.clone()], |b, ins| {
                b.apply(p::LT, &[ins[1].clone(), ins[0].clone()], Params::None)
            });
            let body = Builder::function(&[x.clone(), i.clone(), x.clone()], |b, ins| {
                let (c, i, x) = (&ins[0], &ins[1], &ins[2]);
                let next = b
                    .apply(p::ADD, &[i.clone(), lit_i32(1)], Params::None)
                    .remove(0);
                let is_one = b
                    .apply(p::EQ, &[i.clone(), lit_i32(1)], Params::None)
                    .remove(0);
                let r = b.rev(x);
                let x = b
                    .apply(p::SELECT_N, &[is_one, r, c.clone()], Params::None)
                    .remove(0);
                vec![next, x]
            });
            [0, 3]
                .into_iter()
                .map(|limit| {
                    Sample::new(
                        format!("limit {limit}"),
                        Params::While {
                            cond: cond.clone(),
                            body: body.clone(),
                            cond_nconsts: 1,
                            body_nconsts: 1,
                        },
                        vec![
                            HostArray::scalar(limit),
                            rng.array([3], d, Domain::Any),
                            HostArray::scalar(0i32),
                            rng.array([3], d, Domain::Any),
                        ],
                    )
                })
                .collect()
        }),
        OpInfo::new(p::SCAN, &LAYOUT, |rng, d| {
            let x = AVal::new([3], d);
            // carry' = y; outputs rev(carry) and c.
            let body = Builder::function(&[x.clone(), x.clone(), x], |b, ins| {
                let (c, carry, y) = (&ins[0], &ins[1], &ins[2]);
                vec![y.clone(), b.rev(carry), c.clone()]
            });
            let mut samples = Vec::new();
            for (length, reverse) in [(4, false), (4, true), (0, false)] {
                samples.push(Sample::new(
                    format!("length {length}{}", if reverse { ", reverse" } else { "" }),
                    Params::Scan {
                        body: body.clone(),
                        length,
                        reverse,
                        num_consts: 1,
                        num_carry: 1,
                    },
                    vec![
                        rng.array([3], d, Domain::Any),
                        rng.array([3], d, Domain::Any),
                        rng.array([length, 3], d, Domain::Any),
                    ],
                ));
            }
            samples
        }),
    ]
}

fn un(b: &mut Builder, prim: Prim, x: &Atom) -> Atom {
    b.apply(prim, std::slice::from_ref(x), Params::None)
        .remove(0)
}

fn bin(b: &mut Builder, prim: Prim, x: &Atom, y: &Atom) -> Atom {
    b.apply(prim, &[x.clone(), y.clone()], Params::None)
        .remove(0)
}

/// Functions with differentiation rules written by the user, and
/// `checkpoint`. The rules are the true derivatives, so that the AD check
/// (finite differences and the inner-product test) also checks that they
/// are used correctly.
fn custom() -> Vec<OpInfo> {
    vec![
        OpInfo::new(p::CUSTOM_JVP_CALL, &FLOATS, |rng, d| {
            let x = AVal::new([3], d);
            // `sin(x) * y`.
            let call = Builder::function(&[x.clone(), x.clone()], |b, ins| {
                let s = un(b, p::SIN, &ins[0]);
                vec![bin(b, p::MUL, &s, &ins[1])]
            });
            let jvp = Builder::function(&[x.clone(), x.clone(), x.clone(), x], |b, ins| {
                let (x, y, tx, ty) = (&ins[0], &ins[1], &ins[2], &ins[3]);
                let s = un(b, p::SIN, x);
                let out = bin(b, p::MUL, &s, y);
                let cs = un(b, p::COS, x);
                let a = bin(b, p::MUL, &cs, y);
                let a = bin(b, p::MUL, &a, tx);
                let c2 = bin(b, p::MUL, &s, ty);
                vec![out, bin(b, p::ADD, &a, &c2)]
            });
            vec![Sample::new(
                "sin(x) * y",
                Params::CustomJvp {
                    call,
                    jvp,
                    num_consts: 0,
                },
                vec![
                    rng.array([3], d, Domain::Any),
                    rng.array([3], d, Domain::Any),
                ],
            )]
        }),
        OpInfo::new(p::CUSTOM_VJP_CALL, &FLOATS, |rng, d| {
            let x = AVal::new([3], d);
            // `x * y`, with the residuals `x` and `y`.
            let call = Builder::function(&[x.clone(), x.clone()], |b, ins| {
                vec![bin(b, p::MUL, &ins[0], &ins[1])]
            });
            let fwd = Builder::function(&[x.clone(), x.clone()], |b, ins| {
                vec![
                    bin(b, p::MUL, &ins[0], &ins[1]),
                    ins[0].clone(),
                    ins[1].clone(),
                ]
            });
            let bwd = Builder::function(&[x.clone(), x.clone(), x], |b, ins| {
                let (x, y, g) = (&ins[0], &ins[1], &ins[2]);
                vec![bin(b, p::MUL, g, y), bin(b, p::MUL, g, x)]
            });
            vec![Sample::new(
                "x * y",
                Params::CustomVjp {
                    call,
                    fwd,
                    bwd,
                    num_consts: 0,
                },
                vec![
                    rng.array([3], d, Domain::Any),
                    rng.array([3], d, Domain::Any),
                ],
            )]
        }),
        // `custom_lin` only appears inside linearized functions, which are
        // transposed and never evaluated; the reverse mode of
        // `custom_vjp_call` checks it.
        OpInfo::new(p::CUSTOM_LIN, &[], |_, _| Vec::new()),
        OpInfo::new(p::CHECKPOINT, &FLOATS, |rng, d| {
            let x = AVal::new([2, 3], d);
            let body = Builder::function(&[x.clone(), x], |b, ins| {
                let e = un(b, p::TANH, &ins[0]);
                let m = bin(b, p::MUL, &e, &ins[1]);
                vec![un(b, p::SIN, &m), e]
            });
            vec![Sample::new(
                "sin(tanh(x) * y)",
                Params::Checkpoint { body },
                vec![
                    rng.array([2, 3], d, Domain::Any),
                    rng.array([2, 3], d, Domain::Any),
                ],
            )]
        }),
    ]
}

/// `threefry2x32`: keys of rank 0 with arrays of counters (as `jax.random`
/// uses it), all operands of the same shape (as after `vmap`), and empty.
fn threefry2x32() -> OpInfo {
    OpInfo::new(p::THREEFRY2X32, &[DType::U32], |rng, d| {
        let a = |rng: &mut Rng, shape: &[usize]| rng.array(shape.to_vec(), d, Domain::Any);
        vec![
            Sample::new(
                "scalar keys",
                Params::None,
                vec![a(rng, &[]), a(rng, &[]), a(rng, &[5]), a(rng, &[5])],
            ),
            Sample::new(
                "arrays",
                Params::None,
                vec![
                    a(rng, &[2, 3]),
                    a(rng, &[2, 3]),
                    a(rng, &[2, 3]),
                    a(rng, &[2, 3]),
                ],
            ),
            Sample::new(
                "all scalars",
                Params::None,
                vec![a(rng, &[]), a(rng, &[]), a(rng, &[]), a(rng, &[])],
            ),
            Sample::new(
                "empty",
                Params::None,
                vec![a(rng, &[]), a(rng, &[]), a(rng, &[0]), a(rng, &[0])],
            ),
        ]
    })
}
