//! M2 technical check: a linear algebra routine written in Rust, registered
//! as an XLA FFI handler and called from StableHLO.
//!
//! Run with `cargo test -p ruxla-pjrt --test ffi -- --ignored`.

mod common;

use ruxla_pjrt::{Plugin, ffi, sys};

/// Cholesky factorization of a symmetric positive definite matrix, stored
/// in row-major order: returns the lower triangular `L` with `A = L L^T`.
fn cholesky(a: &[f64], n: usize, l: &mut [f64]) -> Result<(), String> {
    l.fill(0.0);
    for i in 0..n {
        for j in 0..=i {
            let dot: f64 = (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum();
            if i == j {
                let d = a[i * n + i] - dot;
                if d <= 0.0 {
                    return Err(String::from("the matrix is not positive definite"));
                }
                l[i * n + i] = d.sqrt();
            } else {
                l[i * n + j] = (a[i * n + j] - dot) / l[j * n + j];
            }
        }
    }
    Ok(())
}

unsafe extern "C" fn cholesky_handler(
    frame: *mut sys::XLA_FFI_CallFrame,
) -> *mut sys::XLA_FFI_Error {
    // SAFETY: XLA passes a valid call frame.
    unsafe {
        ffi::handle(frame, |args, rets| {
            let n = args[0].dims()[0] as usize;
            let a = args[0].as_f64()?.to_vec();
            cholesky(&a, n, rets[0].as_f64_mut()?)
        })
    }
}

const MATRIX: [f64; 9] = [4.0, 12.0, -16.0, 12.0, 37.0, -43.0, -16.0, -43.0, 98.0];

fn plugin() -> Plugin {
    let path = std::env::var_os("RUXLA_PJRT_CPU_PLUGIN")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            common::workspace_root()
                .join(".cache/pjrt")
                .join(ruxla_pjrt::CPU_PLUGIN_FILE)
        });
    Plugin::load(path).unwrap()
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn rust_cholesky_runs_as_a_custom_call() {
    let plugin = plugin();
    plugin
        .register_ffi_handler("ruxla_test_cholesky", "Host", cholesky_handler)
        .unwrap();
    let client = common::cpu_client();
    let program = r#"
func.func public @main(%a: tensor<3x3xf64>) -> (tensor<3x3xf64>, tensor<3x3xf64>) {
  %0 = stablehlo.custom_call @ruxla_test_cholesky(%a) {api_version = 4 : i32} : (tensor<3x3xf64>) -> tensor<3x3xf64>
  %1 = "stablehlo.cholesky"(%a) {lower = true} : (tensor<3x3xf64>) -> tensor<3x3xf64>
  return %0, %1 : tensor<3x3xf64>, tensor<3x3xf64>
}
"#;
    let exe = client.compile(program).unwrap();
    let a = client.buffer_from_host(&MATRIX, &[3, 3]).unwrap();
    let out = exe.execute(&[&a]).unwrap();
    let ours = out[0].to_vec::<f64>().unwrap();
    let xla = out[1].to_vec::<f64>().unwrap();
    // The textbook factorization of this matrix.
    let expected = [2.0, 0.0, 0.0, 6.0, 1.0, 0.0, -8.0, 5.0, 3.0];
    assert_eq!(ours, expected);
    // XLA's built-in leaves the upper triangle unspecified; compare the lower.
    for i in 0..3 {
        for j in 0..=i {
            assert!((xla[i * 3 + j] - expected[i * 3 + j]).abs() < 1e-12);
        }
    }
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn handler_errors_fail_the_execution() {
    let plugin = plugin();
    plugin
        .register_ffi_handler("ruxla_test_cholesky_err", "Host", cholesky_handler)
        .unwrap();
    let client = common::cpu_client();
    let program = r#"
func.func public @main(%a: tensor<2x2xf64>) -> tensor<2x2xf64> {
  %0 = stablehlo.custom_call @ruxla_test_cholesky_err(%a) {api_version = 4 : i32} : (tensor<2x2xf64>) -> tensor<2x2xf64>
  return %0 : tensor<2x2xf64>
}
"#;
    let exe = client.compile(program).unwrap();
    let a = client
        .buffer_from_host(&[-1.0f64, 0.0, 0.0, 1.0], &[2, 2])
        .unwrap();
    let err = exe.execute(&[&a]).unwrap_err();
    assert!(err.to_string().contains("not positive definite"), "{err}");
}

unsafe extern "C" fn panicking_handler(
    frame: *mut sys::XLA_FFI_CallFrame,
) -> *mut sys::XLA_FFI_Error {
    // SAFETY: XLA passes a valid call frame.
    unsafe {
        ffi::handle(frame, |args, rets| {
            let x = args[0].as_f64()?;
            let y = rets[0].as_f64_mut()?;
            if x.is_empty() {
                // Empty buffers give empty views.
                assert!(y.is_empty());
                return Ok(());
            }
            panic!("deliberate panic with {} elements", x.len());
        })
    }
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn handler_panics_fail_the_execution_and_empty_buffers_work() {
    let plugin = plugin();
    plugin
        .register_ffi_handler("ruxla_test_panic", "Host", panicking_handler)
        .unwrap();
    let client = common::cpu_client();
    let program = |n: usize| {
        format!(
            r#"
func.func public @main(%a: tensor<{n}xf64>) -> tensor<{n}xf64> {{
  %0 = stablehlo.custom_call @ruxla_test_panic(%a) {{api_version = 4 : i32}} : (tensor<{n}xf64>) -> tensor<{n}xf64>
  return %0 : tensor<{n}xf64>
}}
"#
        )
    };
    let exe = client.compile(&program(2)).unwrap();
    let a = client.buffer_from_host(&[1.0f64, 2.0], &[2]).unwrap();
    let err = exe.execute(&[&a]).unwrap_err();
    assert!(
        err.to_string().contains("deliberate panic with 2 elements"),
        "{err}"
    );

    let exe = client.compile(&program(0)).unwrap();
    let a = client.buffer_from_host::<f64>(&[], &[0]).unwrap();
    let out = exe.execute(&[&a]).unwrap();
    assert!(out[0].to_vec::<f64>().unwrap().is_empty());
}
