//! Helpers shared by the tests that compare with JAX: the traced program runs
//! with the interpreter, or with XLA inside [`with_xla`].

// Each test binary uses only some of the helpers.
#![allow(dead_code, unreachable_pub)]

use std::cell::Cell;
use std::path::PathBuf;

use ruxla_core::runtime::{self, Platform};
use ruxla_core::{Native, Trace, Tree, interpret, jit};

thread_local! {
    static XLA: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` with traced programs compiled by XLA instead of interpreted.
pub fn with_xla(f: impl FnOnce()) {
    let path = std::env::var_os("RUXLA_PJRT_CPU_PLUGIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../.cache/pjrt")
                .join(ruxla_core::runtime::Platform::Cpu.plugin_file())
        });
    runtime::set_plugin_path(Platform::Cpu, path);
    XLA.with(|x| x.set(true));
    f();
    XLA.with(|x| x.set(false));
}

/// How traced programs run: `"interpreter"` or `"XLA"`.
pub fn ir_backend() -> &'static str {
    if XLA.with(Cell::get) {
        "XLA"
    } else {
        "interpreter"
    }
}

/// Traces `f` and runs it on `input` with the interpreter, or with XLA
/// inside [`with_xla`].
pub fn run_ir<I, O>(f: impl Fn(I::On<Trace>) -> O, input: &I) -> O::On<Native>
where
    I: Tree<Native>,
    O: Tree<Trace> + Send + Sync + 'static,
{
    if XLA.with(Cell::get) {
        jit(f).call(input)
    } else {
        interpret(f, input)
    }
}
