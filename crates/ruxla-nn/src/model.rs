//! Models written by `ruxla.export_model` in Python.

use std::path::Path;

use ruxla_core::{Array, Element, ExternError, ExternFn, Native, Trace, Tree};
use serde_json::Value;

use crate::weights::{Weights, WeightsError};

/// An error from loading an [`ExportedModel`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ModelError {
    /// A file could not be read.
    #[error("cannot read `{path}`: {source}")]
    Io {
        /// The file.
        path: String,
        /// The error.
        source: std::io::Error,
    },
    /// The manifest is not what `ruxla.export_model` writes.
    #[error("invalid manifest: {0}")]
    Manifest(String),
    /// The weights could not be read.
    #[error(transparent)]
    Weights(#[from] WeightsError),
    /// The module could not be read.
    #[error(transparent)]
    Extern(#[from] ExternError),
}

/// A JAX model written by `ruxla.export_model(fn, params, *args, path=...)`:
/// its parameters ([`Weights`], for Rust layers written like the model) and
/// the function exported with `jax.export` ([`ExternFn`], called with the
/// parameters and then the other arguments, with XLA).
#[derive(Clone, Debug)]
pub struct ExportedModel {
    /// The exported function.
    pub function: ExternFn,
    /// The parameters, named by their path in the parameter tree.
    pub weights: Weights,
    param_names: Vec<String>,
    num_args: usize,
}

impl ExportedModel {
    /// Reads the directory written by `ruxla.export_model`.
    ///
    /// # Errors
    ///
    /// Returns an error if a file cannot be read or does not match the
    /// others.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self, ModelError> {
        let dir = dir.as_ref();
        let read = |name: &str| {
            let path = dir.join(name);
            std::fs::read(&path).map_err(|source| ModelError::Io {
                path: path.display().to_string(),
                source,
            })
        };
        let manifest: Value = serde_json::from_slice(&read("manifest.json")?)
            .map_err(|e| ModelError::Manifest(e.to_string()))?;
        if manifest["kind"] != "model" || manifest["schema_version"] != 1 {
            return Err(ModelError::Manifest(String::from(
                "not a model of schema version 1",
            )));
        }
        let param_names: Vec<String> = manifest["param_names"]
            .as_array()
            .ok_or_else(|| ModelError::Manifest(String::from("no parameter names")))?
            .iter()
            .map(|v| v.as_str().map(String::from))
            .collect::<Option<_>>()
            .ok_or_else(|| {
                ModelError::Manifest(String::from("a parameter name is not a string"))
            })?;
        let num_args = manifest["num_args"]
            .as_u64()
            .ok_or_else(|| ModelError::Manifest(String::from("no number of arguments")))?
            as usize;
        let weights = Weights::from_safetensors(&read("weights.safetensors")?)?;
        let module = String::from_utf8(read("model.mlir")?)
            .map_err(|_| ModelError::Manifest(String::from("model.mlir is not UTF-8")))?;
        let name = dir.file_name().map_or_else(
            || String::from("model"),
            |n| n.to_string_lossy().into_owned(),
        );
        let mut function = ExternFn::from_mlir(name.clone(), module)?;
        // The VJP written by `export_model`, if any: the model is then
        // differentiable in reverse mode.
        if let Ok(vjp) = std::fs::read(dir.join("model_vjp.mlir")) {
            let vjp = String::from_utf8(vjp)
                .map_err(|_| ModelError::Manifest(String::from("model_vjp.mlir is not UTF-8")))?;
            function = function.with_vjp(ExternFn::from_mlir(format!("{name}_vjp"), vjp)?)?;
        }
        if function.inputs().len() != param_names.len() + num_args {
            return Err(ModelError::Manifest(format!(
                "the function takes {} arrays, but there are {} parameters and {num_args} arguments",
                function.inputs().len(),
                param_names.len()
            )));
        }
        for (i, n) in param_names.iter().enumerate() {
            let w = weights.get(n)?;
            if w.aval() != function.inputs()[i] {
                return Err(ModelError::Manifest(format!(
                    "the parameter `{n}` is {}, but the function takes {}",
                    w.aval(),
                    function.inputs()[i]
                )));
            }
        }
        Ok(Self {
            function,
            weights,
            param_names,
            num_args,
        })
    }

    /// The names of the parameters, in the order the function takes them.
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// The number of arguments after the parameters.
    pub fn num_args(&self) -> usize {
        self.num_args
    }

    /// The parameters in the order the function takes them, as native arrays
    /// of type `T`.
    ///
    /// # Errors
    ///
    /// Returns an error if a parameter has another type.
    pub fn params<T: Element>(&self) -> Result<Vec<Array<Native, T>>, WeightsError> {
        self.param_names
            .iter()
            .map(|n| self.weights.array(n, self.weights.get(n)?.shape()))
            .collect()
    }

    /// Calls the function on `params` (in the order of
    /// [`ExportedModel::param_names`]) and the leaves of `args`, inside a
    /// trace, returning the outputs in the structure of `like` (see
    /// [`ExternFn::call`]).
    ///
    /// # Panics
    ///
    /// Panics if the arguments or `like` do not have the function's types.
    #[track_caller]
    pub fn call<T: Element, A: Tree<Trace>, O: Tree<Native>>(
        &self,
        params: &[Array<Trace, T>],
        args: &A,
        like: &O,
    ) -> O::On<Trace> {
        self.function.call(&(params.to_vec(), args.clone()), like)
    }
}
