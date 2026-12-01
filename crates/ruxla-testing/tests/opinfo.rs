//! Runs the OpInfo checks on every primitive.

use std::collections::HashSet;

use ruxla_ir::{DType, GatherScatterMode, Params, ScatterDims, Value};
use ruxla_testing::{
    Domain, OpInfo, Rng, Sample, check_function_ad, check_op, check_op_ad, check_op_vmap,
    check_op_vmap_xla, check_op_xla, from_values, op_infos, pjrt_cpu_client, single_equation,
};

#[test]
fn every_primitive_has_an_opinfo() {
    let declared: HashSet<&str> = op_infos().iter().map(|info| info.name()).collect();
    let missing: Vec<&str> = ruxla_prims::all()
        .iter()
        .map(|p| p.name())
        .filter(|name| !declared.contains(name))
        .collect();
    assert!(
        missing.is_empty(),
        "primitives without an OpInfo: {missing:?}"
    );
    assert_eq!(declared.len(), op_infos().len(), "repeated OpInfo");
}

#[test]
fn native_and_interpreter_agree() {
    let failures: Vec<String> = op_infos()
        .iter()
        .flat_map(|info| check_op(info, 0))
        .map(|f| f.to_string())
        .collect();
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn xla_agrees_with_the_interpreter() {
    let client = pjrt_cpu_client().expect("the PJRT CPU plugin (scripts/fetch-pjrt-plugins.sh)");
    let mut failures = Vec::new();
    let mut samples = 0;
    for info in op_infos() {
        let report = check_op_xla(&info, 0, &client);
        for d in &info.dtypes {
            assert!(
                report.dtypes.contains(d),
                "{} [{d}] was not checked",
                info.name()
            );
        }
        samples += report.samples;
        failures.extend(report.failures.iter().map(ToString::to_string));
    }
    eprintln!("{samples} samples checked against XLA");
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The number of examples in the batches of the `vmap` checks.
const AXIS_SIZE: usize = 3;

#[test]
fn vmap_agrees_with_a_loop() {
    let failures: Vec<String> = op_infos()
        .iter()
        .flat_map(|info| check_op_vmap(info, 0, AXIS_SIZE))
        .map(|f| f.to_string())
        .collect();
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn vmap_agrees_with_a_loop_on_xla() {
    let client = pjrt_cpu_client().expect("the PJRT CPU plugin (scripts/fetch-pjrt-plugins.sh)");
    let failures: Vec<String> = op_infos()
        .iter()
        .flat_map(|info| check_op_vmap_xla(info, 0, AXIS_SIZE, &client))
        .map(|f| f.to_string())
        .collect();
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Primitives without differentiation rules yet. Integer, boolean, and
/// index primitives are differentiable in the sense that their outputs have
/// zero tangents, so they are not listed.
///
/// `scatter-mul` differentiates with respect to the updates only with
/// unique indices, as in JAX, which its OpInfo samples do not promise (see
/// `scatters_with_unique_indices_are_differentiable`).
///
/// As in JAX, `igamma_grad_a`, `random_gamma_grad`, and `zeta` have no
/// derivatives, `polygamma` none with respect to the order, and
/// `regularized_incomplete_beta` none with respect to `a` and `b`; their
/// samples differentiate with respect to every operand. `schur`,
/// `hessenberg`, `householder_product`, and `ormqr` have no derivatives in
/// JAX either.
const NOT_YET_DIFFERENTIABLE: &[&str] = &[
    "igamma_grad_a",
    "random_gamma_grad",
    "polygamma",
    "zeta",
    "regularized_incomplete_beta",
    "schur",
    "hessenberg",
    "householder_product",
    "ormqr",
    "tridiagonal",
    "cholesky_update",
    "symmetric_product",
    "scatter-mul",
    "host_callback",
];

/// Primitives differentiable in forward mode only, as in JAX: `while`, whose
/// number of iterations is not known in advance.
const FORWARD_MODE_ONLY: &[&str] = &["while"];

/// Primitives differentiable in reverse mode only, as in JAX:
/// `custom_vjp_call`, whose rule is a VJP.
const REVERSE_MODE_ONLY: &[&str] = &["custom_vjp_call"];

#[test]
fn derivatives_match_finite_differences_and_transpose() {
    let mut failures = Vec::new();
    let mut unsupported = Vec::new();
    let mut forward_only = Vec::new();
    let mut reverse_only = Vec::new();
    let mut checked = 0;
    for info in op_infos() {
        let r = ruxla_testing::check_op_ad(&info, 0);
        checked += r.checked;
        if r.unsupported {
            unsupported.push(info.name());
        }
        if r.forward_only {
            forward_only.push(info.name());
        }
        if r.reverse_only {
            reverse_only.push(info.name());
        }
        failures.extend(r.failures.iter().map(ToString::to_string));
    }
    eprintln!("{checked} samples differentiated");
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert_eq!(
        unsupported, NOT_YET_DIFFERENTIABLE,
        "the primitives without rules changed"
    );
    assert_eq!(
        forward_only, FORWARD_MODE_ONLY,
        "the primitives without transpose rules changed"
    );
    assert_eq!(
        reverse_only, REVERSE_MODE_ONLY,
        "the primitives differentiable in reverse mode only changed"
    );
}

/// `scatter-mul` (with respect to the updates) and the transpose of
/// `scatter` have rules only for unique indices, as in JAX, which the OpInfo
/// samples do not promise; these samples do.
#[test]
fn scatters_with_unique_indices_are_differentiable() {
    for prim in [ruxla_prims::SCATTER, ruxla_prims::SCATTER_MUL] {
        let info = OpInfo::new(prim, &[DType::F64], |rng, d| {
            let dims = ScatterDims {
                update_window_dims: vec![1],
                inserted_window_dims: vec![0],
                scatter_dims_to_operand_dims: vec![0],
                ..ScatterDims::default()
            };
            // Unique after clamping too (7 becomes 4).
            let idx = from_values(&[3, 0, 7].map(Value::Int), [3, 1], DType::I32);
            [GatherScatterMode::Clip, GatherScatterMode::FillOrDrop]
                .into_iter()
                .map(|mode| {
                    Sample::new(
                        format!("{mode:?}"),
                        Params::Scatter {
                            dimension_numbers: dims.clone(),
                            mode,
                            indices_are_sorted: false,
                            unique_indices: true,
                        },
                        vec![
                            rng.array([5, 3], d, Domain::Any),
                            idx.clone(),
                            rng.array([3, 3], d, Domain::Any),
                        ],
                    )
                })
                .collect()
        });
        let r = check_op_ad(&info, 0);
        let failures: Vec<String> = r.failures.iter().map(ToString::to_string).collect();
        assert!(!r.unsupported, "{} has no rule", prim.name());
        assert!(failures.is_empty(), "{}", failures.join("\n"));
        // Two samples each of `f64` and `c128`.
        assert_eq!(r.checked, 4);
    }
}

/// The functions that `threefry2x32` lowers to (rolled loops on CPU,
/// unrolled on GPU) compute the same hash as the primitive.
#[test]
fn threefry_lowerings_compute_the_hash() {
    use ruxla_ir::lowering::Platform;
    use ruxla_ir::{AVal, HostArray};
    let args = [
        HostArray::scalar(0x1319_8a2eu32),
        HostArray::scalar(0x0370_7344u32),
        HostArray::from_vec(vec![0u32, 1, 0x243f_6a88, u32::MAX], [4]),
        HostArray::from_vec(vec![0u32, 7, 0x85a3_08d3, u32::MAX], [4]),
    ];
    let avals: Vec<AVal> = args.iter().map(HostArray::aval).collect();
    let expected = ruxla_interp::eval(
        &ruxla_testing::single_equation(ruxla_prims::THREEFRY2X32, &ruxla_ir::Params::None, &avals)
            .unwrap(),
        &args,
    )
    .unwrap();
    assert_eq!(expected[0].to_vec::<u32>().unwrap()[2], 0xc492_3a9c);
    for platform in [Platform::Cpu, Platform::Gpu] {
        let f = ruxla_prims::threefry2x32_lowering_function(platform, &avals).unwrap();
        assert_eq!(
            ruxla_interp::eval(&f, &args).unwrap(),
            expected,
            "{platform:?}"
        );
    }
}

/// Max and min pooling with a window dilation are differentiable in forward
/// mode only, as in JAX (`_select_and_gather_add_transpose` raises), so
/// `check_op_ad` skips those samples; they are checked here.
#[test]
fn windows_with_window_dilation_are_forward_only() {
    let mut checked = 0;
    for info in op_infos() {
        let name = info.name();
        if ![
            "reduce_window_max",
            "reduce_window_min",
            "select_and_gather_add",
        ]
        .contains(&name)
        {
            continue;
        }
        let mut rng = Rng::new(0);
        for s in (info.samples)(&mut rng, DType::F64) {
            if s.name != "window dilation" {
                continue;
            }
            let avals: Vec<_> = s.args.iter().map(|a| a.aval()).collect();
            let f = single_equation(info.prim, &s.params, &avals).unwrap();
            assert_eq!(
                check_function_ad(&f, &s.args, 0),
                Err(String::from("reverse mode is not supported")),
                "{name}"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 3);
}
