//! M0 ①: using the PJRT CPU and CUDA plugins from Rust.
//!
//! These tests need the plugins, which `scripts/fetch-pjrt-plugins.sh` puts in
//! `.cache/pjrt/`. Run them with `cargo test -p ruxla-pjrt -- --ignored`.

mod common;

use ruxla_pjrt::{Client, ElementType, Error};

const ADD_MUL: &str = r#"
module @add_mul {
  func.func public @main(%x: tensor<2x3xf32>, %y: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>) {
    %0 = stablehlo.add %x, %y : tensor<2x3xf32>
    %1 = stablehlo.multiply %x, %y : tensor<2x3xf32>
    return %0, %1 : tensor<2x3xf32>, tensor<2x3xf32>
  }
}
"#;

fn check_add_mul(client: &Client) {
    let exe = client.compile(ADD_MUL).unwrap();
    assert_eq!(exe.num_outputs(), 2);

    let x = client
        .buffer_from_host(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
        .unwrap();
    let y = client.buffer_from_host(&[10.0f32; 6], &[2, 3]).unwrap();
    let out = exe.execute(&[&x, &y]).unwrap();

    assert_eq!(out.len(), 2);
    assert_eq!(out[0].element_type().unwrap(), ElementType::F32);
    assert_eq!(out[0].dims().unwrap(), [2, 3]);
    assert_eq!(
        out[0].to_vec::<f32>().unwrap(),
        [11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
    );
    assert_eq!(
        out[1].to_vec::<f32>().unwrap(),
        [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    );
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn cpu_runs_a_program() {
    let client = common::cpu_client();
    assert_eq!(client.platform_name().unwrap(), "cpu");
    assert!(!client.devices().unwrap().is_empty());
    check_add_mul(&client);
}

#[test]
#[ignore = "requires the PJRT CUDA plugin and a GPU"]
fn cuda_runs_a_program() {
    let client = common::cuda_client();
    assert_eq!(client.platform_name().unwrap(), "cuda");
    let devices = client.devices().unwrap();
    assert!(!devices.is_empty());
    eprintln!("CUDA device: {}", devices[0].kind().unwrap());
    check_add_mul(&client);
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn compile_error_is_reported() {
    let client = common::cpu_client();
    let err = client.compile("this is not MLIR").unwrap_err();
    assert!(matches!(err, Error::Pjrt { .. }), "{err:?}");
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn host_buffer_shape_is_checked() {
    let client = common::cpu_client();
    let err = client.buffer_from_host(&[1.0f32; 5], &[2, 3]).unwrap_err();
    assert!(matches!(err, Error::HostBuffer(_)), "{err:?}");

    let x = client.buffer_from_host(&[1i32, 2], &[2]).unwrap();
    assert!(matches!(x.to_vec::<f32>(), Err(Error::HostBuffer(_))));
    assert_eq!(x.to_vec::<i32>().unwrap(), [1, 2]);
}
