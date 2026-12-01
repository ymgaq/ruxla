//! Compiles environments exported from JAX into the Rust modules of a
//! crate, from its build script.
//!
//! `ruxla.export_env` (or `python -m ruxla.export`) writes each environment
//! to a directory (`manifest.json`, `reset.json`, `step.json`, ...). A build
//! script imports every such directory under one root and generates, in
//! `$OUT_DIR/ruxla_envs.rs`, a module per environment with a unit struct
//! `Env` that implements [`CompiledEnv`](ruxla_env::compiled::CompiledEnv),
//! plus `MODULES` (the module names) and `visit` (an environment by name,
//! through a [`Visitor`](ruxla_env::compiled::Visitor)).
//!
//! ```toml
//! [dependencies]
//! ruxla-env = "..."
//! ruxla-codegen = "..."   # the generated code refers to these three crates
//! ruxla-ir = "..."
//!
//! [build-dependencies]
//! ruxla-build = "..."
//!
//! # The code generator runs in the build script: optimize it.
//! [profile.dev.build-override]
//! opt-level = 3
//! [profile.release.build-override]
//! opt-level = 3
//! ```
//!
//! ```ignore
//! // build.rs
//! fn main() {
//!     ruxla_build::compile_envs("envs");
//! }
//! ```
//!
//! ```ignore
//! // lib.rs
//! ruxla_env::include_envs!();
//!
//! // gymnax_cartpole_v1::Env, MODULES, visit(...)
//! ```
//!
//! A `cdylib` that also has `ruxla_env::export_vec_envs!();` can be loaded by
//! programs built separately, such as `ruxla.compile_env` in Python
//! (`ruxla_env::dylib`).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

pub use ruxla_codegen::Options;
use ruxla_env::compiled::generate_from_functions;
use ruxla_env::jax_env::load_functions;

/// The file that [`Builder::compile`] writes in `$OUT_DIR`.
pub const OUT_FILE: &str = "ruxla_envs.rs";

/// Compiles every exported environment under `dir` (see [`Builder`]):
/// `RUXLA_JAX_ENVS` replaces `dir` and `RUXLA_JAX_ENVS_ONLY` selects modules.
/// Returns the compiled modules.
///
/// # Panics
///
/// Panics outside a build script (without `OUT_DIR`).
pub fn compile_envs(dir: impl AsRef<Path>) -> Vec<String> {
    Builder::from_env(dir).compile()
}

/// The compilation of a directory of exported environments.
#[derive(Clone, Debug)]
pub struct Builder {
    dir: PathBuf,
    only: Option<Vec<String>>,
    options: Options,
}

impl Builder {
    /// The environments under `dir` (each subdirectory with a
    /// `manifest.json`), compiled with fast math.
    pub fn new(dir: impl AsRef<Path>) -> Self {
        Self {
            dir: dir.as_ref().to_path_buf(),
            only: None,
            options: Options {
                fast_math: true,
                ..Options::default()
            },
        }
    }

    /// [`Builder::new`] with `RUXLA_JAX_ENVS` in place of `dir` if it is set,
    /// and the modules of `RUXLA_JAX_ENVS_ONLY` (separated by commas) only.
    /// A relative `dir` is taken from `CARGO_MANIFEST_DIR`.
    pub fn from_env(dir: impl AsRef<Path>) -> Self {
        println!("cargo::rerun-if-env-changed=RUXLA_JAX_ENVS");
        println!("cargo::rerun-if-env-changed=RUXLA_JAX_ENVS_ONLY");
        let dir = match std::env::var_os("RUXLA_JAX_ENVS") {
            Some(d) => PathBuf::from(d),
            None => match std::env::var_os("CARGO_MANIFEST_DIR") {
                Some(m) if dir.as_ref().is_relative() => PathBuf::from(m).join(dir),
                _ => dir.as_ref().to_path_buf(),
            },
        };
        let mut builder = Self::new(dir);
        if let Ok(only) = std::env::var("RUXLA_JAX_ENVS_ONLY") {
            builder = builder.only(only.split(',').map(str::trim));
        }
        builder
    }

    /// Compiles only these modules.
    pub fn only<S: Into<String>>(mut self, modules: impl IntoIterator<Item = S>) -> Self {
        self.only = Some(modules.into_iter().map(Into::into).collect());
        self
    }

    /// The options of the code generator.
    pub fn options(mut self, options: Options) -> Self {
        self.options = options;
        self
    }

    /// The modules to compile: the subdirectories with a manifest, sorted.
    pub fn modules(&self) -> Vec<String> {
        let Ok(entries) = std::fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut out: Vec<String> = entries
            .filter_map(Result::ok)
            .filter(|e| e.path().join("manifest.json").is_file())
            .filter_map(|e| e.file_name().to_str().map(str::to_string))
            .filter(|m| self.only.as_ref().is_none_or(|o| o.contains(m)))
            .collect();
        out.sort();
        out
    }

    /// Generates the code of every module: `(code, compiled modules,
    /// failures)`. A module that fails to import or generate is left out,
    /// with its error among the failures.
    pub fn generate(&self) -> (String, Vec<String>, Vec<(String, String)>) {
        let mut modules = Vec::new();
        let mut failures = Vec::new();
        let mut code = String::new();
        for module in self.modules() {
            let generated = load_functions(&self.dir.join(&module))
                .map_err(|e| e.to_string())
                .and_then(|f| {
                    generate_from_functions(&f, &module, &self.options).map_err(|e| e.to_string())
                });
            match generated {
                Ok(g) => {
                    writeln!(code, "{g}").expect("write to a string");
                    modules.push(module);
                }
                Err(e) => failures.push((module, e)),
            }
        }
        code.push_str(&footer(&modules, &self.dir));
        (code, modules, failures)
    }

    /// Generates the code (see [`Builder::generate`]) into
    /// `$OUT_DIR/ruxla_envs.rs` for `ruxla_env::include_envs!`, tells Cargo to rerun
    /// when the exports change, and warns about modules that failed. Returns
    /// the compiled modules.
    ///
    /// # Panics
    ///
    /// Panics outside a build script (without `OUT_DIR`) or if the file
    /// cannot be written.
    pub fn compile(&self) -> Vec<String> {
        println!("cargo::rerun-if-changed={}", self.dir.display());
        for module in self.modules() {
            for f in [
                "manifest.json",
                "reset.json",
                "step.json",
                "legal_action_mask.json",
            ] {
                let path = self.dir.join(&module).join(f);
                println!("cargo::rerun-if-changed={}", path.display());
            }
        }
        let (code, modules, failures) = self.generate();
        for (module, e) in failures {
            println!("cargo::warning={module}: not compiled: {e}");
        }
        let out =
            PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR (run from a build script)"))
                .join(OUT_FILE);
        std::fs::write(&out, code)
            .unwrap_or_else(|e| panic!("cannot write {}: {e}", out.display()));
        modules
    }
}

/// `MODULES`, `DATA_DIR`, and `visit` of the generated code.
fn footer(modules: &[String], dir: &Path) -> String {
    let mut code = String::new();
    let w = &mut code;
    writeln!(w, "/// The modules of the compiled environments, sorted.").unwrap();
    writeln!(w, "pub const MODULES: &[&str] = &{modules:?};").unwrap();
    writeln!(
        w,
        "/// The directory of the exported environments at build time."
    )
    .unwrap();
    writeln!(
        w,
        "pub const DATA_DIR: &str = {:?};",
        dir.display().to_string()
    )
    .unwrap();
    writeln!(
        w,
        "/// Calls `visitor` with the environment of `module`, if it was compiled."
    )
    .unwrap();
    writeln!(
        w,
        "pub fn visit<V: ::ruxla_env::compiled::Visitor>(module: &str, visitor: &mut V) -> Option<V::Output> {{"
    )
    .unwrap();
    if modules.is_empty() {
        writeln!(w, "    let _ = (module, visitor);\n    None").unwrap();
    } else {
        writeln!(w, "    match module {{").unwrap();
        for m in modules {
            writeln!(
                w,
                "        {m:?} => Some(visitor.visit(module, &{m}::Env)),"
            )
            .unwrap();
        }
        writeln!(w, "        _ => None,\n    }}").unwrap();
    }
    writeln!(w, "}}").unwrap();
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_exports_give_an_empty_crate() {
        let b = Builder::new("/nonexistent/ruxla-build-test");
        assert!(b.modules().is_empty());
        let (code, modules, failures) = b.generate();
        assert!(modules.is_empty() && failures.is_empty());
        assert!(code.contains("pub const MODULES: &[&str] = &[];"));
        assert!(code.contains("None"));
    }

    #[test]
    fn only_filters_modules() {
        let dir = std::env::temp_dir().join(format!("ruxla-build-test-{}", std::process::id()));
        for m in ["a_env", "b_env"] {
            std::fs::create_dir_all(dir.join(m)).unwrap();
            std::fs::write(dir.join(m).join("manifest.json"), "{}").unwrap();
        }
        std::fs::create_dir_all(dir.join("not_an_env")).unwrap();
        assert_eq!(Builder::new(&dir).modules(), ["a_env", "b_env"]);
        assert_eq!(Builder::new(&dir).only(["b_env"]).modules(), ["b_env"]);
        // An invalid manifest is a failure, not a panic.
        let (_, modules, failures) = Builder::new(&dir).generate();
        assert!(modules.is_empty());
        assert_eq!(failures.len(), 2);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
