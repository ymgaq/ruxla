//! Generates the Rust modules of the reference environments
//! (`ruxla_env::compiled::generate`), one per environment, into
//! `$OUT_DIR/envs.rs`.
//!
//! This is the template for compiling an environment of your own: a crate
//! whose build script depends on the environment and writes the generated
//! code, which `src/lib.rs` includes.

use std::fmt::Write;

use ruxla_codegen::Options;
use ruxla_env::compiled::generate;
use ruxla_env::{Acrobot, Breakout, CartPole, Pendulum, TicTacToe};

fn main() {
    // `fast_math` lets the optimizer use `x * 0 = 0` and `x + 0 = x`; the
    // tests check that the results stay bit for bit those of `Native`.
    let options = Options {
        fast_math: true,
        ..Options::default()
    };
    let modules = [
        generate(&CartPole, "cartpole", &options),
        generate(&Acrobot, "acrobot", &options),
        generate(&Pendulum, "pendulum", &options),
        generate(&Breakout, "breakout", &options),
        generate(&TicTacToe, "tic_tac_toe", &options),
    ];
    let mut code = String::new();
    for module in modules {
        let module = module.expect("generate a compiled environment");
        writeln!(code, "{module}").expect("write to a string");
    }
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR")).join("envs.rs");
    std::fs::write(out, code).expect("write the generated code");
    println!("cargo::rerun-if-changed=build.rs");
}
