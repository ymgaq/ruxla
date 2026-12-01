//! The lowering of the linear algebra primitives for each target: ruxla's
//! handlers for PJRT, and the custom calls JAX itself emits when embedded
//! in JAX (jaxlib's LAPACK handlers on CPU, cuSOLVER on GPU). The JAX
//! lowerings run in JAX in the tests of the Python package.

use ruxla_ir::lowering::{Platform, Target};
use ruxla_ir::{AVal, DType, Params, Prim};
use ruxla_prims as p;
use ruxla_stablehlo::{LowerOptions, lower_with};
use ruxla_testing::{op_infos, single_equation};

fn lower(prim: Prim, params: Params, avals: &[AVal], target: Target, platform: Platform) -> String {
    let f = single_equation(prim, &params, avals).unwrap();
    let options = LowerOptions {
        target,
        platform,
        ..LowerOptions::default()
    };
    lower_with(&f, &options).unwrap_or_else(|e| panic!("{}: {e}", prim.name()))
}

#[test]
fn every_sample_lowers_for_every_target() {
    let names = [
        "cholesky",
        "triangular_solve",
        "lu",
        "lu_pivots_to_permutation",
        "qr",
        "eigh",
        "svd",
    ];
    let mut count = 0;
    for info in op_infos().iter().filter(|i| names.contains(&i.name())) {
        for &dtype in &info.dtypes {
            let samples = (info.samples)(&mut ruxla_testing::Rng::new(0), dtype);
            for sample in samples {
                let avals: Vec<AVal> = sample.args.iter().map(|a| a.aval()).collect();
                for target in [Target::Pjrt, Target::Jax] {
                    for platform in [Platform::Cpu, Platform::Gpu] {
                        lower(info.prim, sample.params.clone(), &avals, target, platform);
                        count += 1;
                    }
                }
            }
        }
    }
    assert!(count > 100, "{count}");
}

#[test]
fn targets_choose_the_handlers() {
    let x = [AVal::new([2, 3, 3], DType::F32)];
    let cpu = lower(p::CHOLESKY, Params::None, &x, Target::Jax, Platform::Cpu);
    // The same attributes and layouts as JAX's lowering.
    assert!(
        cpu.contains("call_target_name = \"lapack_spotrf_ffi\"")
            && cpu.contains("operand_layouts = [dense<[1, 2, 0]> : tensor<3xindex>]")
            && cpu.contains("mhlo.backend_config = {uplo = 76 : ui8}")
            && cpu.contains("operand_index = 0"),
        "{cpu}"
    );
    let gpu = lower(p::CHOLESKY, Params::None, &x, Target::Jax, Platform::Gpu);
    assert!(
        gpu.contains("\"cusolver_potrf_ffi\"") && gpu.contains("{lower = true}"),
        "{gpu}"
    );
    // From Rust: ruxla's handler on CPU, XLA's own factorization on GPU
    // (on the device).
    let ruxla = lower(p::CHOLESKY, Params::None, &x, Target::Pjrt, Platform::Cpu);
    assert!(
        ruxla.contains("\"ruxla_cholesky\"")
            && ruxla.contains("dense<[2, 1, 0]> : tensor<3xindex>"),
        "{ruxla}"
    );
    let device = lower(p::CHOLESKY, Params::None, &x, Target::Pjrt, Platform::Gpu);
    assert!(device.contains("stablehlo.cholesky"), "{device}");
    let m = [AVal::new([3, 3], DType::F32)];
    let device = lower(p::LU, Params::None, &m, Target::Pjrt, Platform::Gpu);
    assert!(device.contains("\"ruxla_cusolver_getrf\""), "{device}");
    let eigh = Params::Eigh {
        lower: true,
        sort_eigenvalues: true,
        subset_by_index: None,
        algorithm: None,
    };
    let device = lower(p::EIGH, eigh, &m, Target::Pjrt, Platform::Gpu);
    assert!(device.contains("\"ruxla_cusolver_syevd\""), "{device}");
    let svd = Params::Svd {
        full_matrices: false,
        compute_uv: true,
        subset_by_index: None,
        algorithm: None,
    };
    let device = lower(p::SVD, svd, &m, Target::Pjrt, Platform::Gpu);
    assert!(device.contains("\"ruxla_cusolver_gesvdj\""), "{device}");
    let qr = Params::Qr {
        full_matrices: false,
        pivoting: false,
    };
    let device = lower(
        p::QR,
        qr,
        &[AVal::new([4, 3], DType::F32)],
        Target::Pjrt,
        Platform::Gpu,
    );
    assert!(
        device.contains("\"Qr\"")
            && device.contains("\"ProductOfElementaryHouseholderReflectors\""),
        "{device}"
    );
    let d = [AVal::new([4, 3], DType::F64)];
    let svd = Params::Svd {
        full_matrices: false,
        compute_uv: true,
        subset_by_index: None,
        algorithm: None,
    };
    let text = lower(p::SVD, svd.clone(), &d, Target::Jax, Platform::Cpu);
    assert!(
        text.contains("\"lapack_dgesdd_ffi\"") && text.contains("mode = 83 : ui8"),
        "{text}"
    );
    let text = lower(p::SVD, svd, &d, Target::Jax, Platform::Gpu);
    assert!(text.contains("\"cusolver_gesvdj_ffi\""), "{text}");
    let tri = Params::TriangularSolve {
        left_side: false,
        lower: false,
        transpose_a: true,
        conjugate_a: false,
        unit_diagonal: true,
    };
    let ab = [AVal::new([3, 3], DType::F32), AVal::new([2, 3], DType::F32)];
    let text = lower(
        p::TRIANGULAR_SOLVE,
        tri.clone(),
        &ab,
        Target::Jax,
        Platform::Cpu,
    );
    assert!(
        text.contains("{diag = 85 : ui8, side = 82 : ui8, trans_x = 84 : ui8, uplo = 85 : ui8}"),
        "{text}"
    );
    let text = lower(p::TRIANGULAR_SOLVE, tri, &ab, Target::Jax, Platform::Gpu);
    assert!(text.contains("stablehlo.triangular_solve"), "{text}");
    let text = lower(p::LU, Params::None, &d, Target::Jax, Platform::Gpu);
    assert!(
        text.contains("\"cusolver_getrf_ffi\"") && text.contains("\"cu_lu_pivots_to_permutation\""),
        "{text}"
    );
}
