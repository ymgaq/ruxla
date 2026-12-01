//! The Python extension module `ruxla._ruxla`.
//!
//! It exposes ruxla functions (serialized IR) to the Python package `ruxla`,
//! which registers them with JAX as the primitive `ruxla_call`. Python asks this module for:
//!
//! - the shapes and types of a function's inputs and outputs (for
//!   `abstract_eval`),
//! - a batched version of a function (for JAX's `vmap`),
//! - the linearization and the transpose of a function (for JAX's `jvp` and
//!   reverse-mode differentiation), and
//! - the StableHLO of a function (for lowering into the module JAX compiles).
//!
//! It also exposes the native `VecEnv` with NumPy arrays (`ruxla.VecEnv`),
//! which does not use JAX.

mod vec_env;

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use ruxla_ir::lowering::Target;
use ruxla_ir::{AVal, Function};

/// Describes an abstract value as `(shape, dtype name)`, with dtype names
/// that NumPy understands (`float32`, `int32`, `bool`, ...).
fn describe(aval: &AVal) -> (Vec<usize>, &'static str) {
    use ruxla_ir::DType::*;
    let name = match aval.dtype {
        Bool => "bool",
        I8 => "int8",
        I16 => "int16",
        I32 => "int32",
        I64 => "int64",
        U8 => "uint8",
        U16 => "uint16",
        U32 => "uint32",
        U64 => "uint64",
        F16 => "float16",
        BF16 => "bfloat16",
        F32 => "float32",
        F64 => "float64",
        C64 => "complex64",
        C128 => "complex128",
    };
    (aval.shape.dims().to_vec(), name)
}

/// A function of the ruxla IR.
#[pyclass(frozen, module = "ruxla._ruxla")]
struct RuxlaFunction {
    function: Arc<Function>,
}

#[pymethods]
impl RuxlaFunction {
    /// Reads a function serialized by `ruxla_ir::serialize::to_bytes`.
    #[staticmethod]
    fn from_bytes(bytes: &[u8]) -> PyResult<Self> {
        let function = ruxla_ir::serialize::from_bytes(bytes, &ruxla_prims::by_name)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        function
            .check()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            function: Arc::new(function),
        })
    }

    /// Serializes the function.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &ruxla_ir::serialize::to_bytes(&self.function))
    }

    /// The inputs, as a list of `(shape, dtype)`.
    fn in_avals(&self) -> Vec<(Vec<usize>, &'static str)> {
        self.function.in_avals().iter().map(describe).collect()
    }

    /// The outputs, as a list of `(shape, dtype)`.
    fn out_avals(&self) -> Vec<(Vec<usize>, &'static str)> {
        self.function.out_avals().iter().map(describe).collect()
    }

    /// The function batched over `axis_size` examples (ruxla's `vmap`).
    ///
    /// `in_axes[i]` is the batch dimension of input `i`, or `None` if it is
    /// the same for every example. Returns the batched function and the
    /// batch dimension of each output (`None` for outputs that do not depend
    /// on the batched inputs).
    fn vmap(
        &self,
        py: Python<'_>,
        in_axes: Vec<Option<usize>>,
        axis_size: usize,
    ) -> PyResult<(Self, Vec<Option<usize>>)> {
        let (function, out_axes) = py
            .detach(|| ruxla_transforms::vmap(&self.function, &in_axes, axis_size))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            Self {
                function: Arc::new(function),
            },
            out_axes,
        ))
    }

    /// Linearizes the function: forward-mode differentiation with respect to
    /// the inputs marked `nonzero` (which must be floats), split into a
    /// primal part and a linear part (ruxla's `jvp` and `partial_eval`).
    ///
    /// Returns `(forward, linear, num_residuals, out_nonzero)`: `forward`
    /// takes the inputs and returns the outputs, then the residuals;
    /// `linear` takes the residuals, then a tangent for each input marked
    /// `nonzero`, and returns the tangents of the outputs marked
    /// `out_nonzero` (every float output).
    fn linearize(
        &self,
        py: Python<'_>,
        nonzero: Vec<bool>,
    ) -> PyResult<(Self, Self, usize, Vec<bool>)> {
        let f = &self.function;
        let pe = py
            .detach(|| {
                let floats: Vec<bool> = f
                    .out_avals()
                    .iter()
                    .map(ruxla_ir::ad::is_differentiable)
                    .collect();
                let (g, out_nonzero) = ruxla_transforms::jvp(f, &nonzero, &floats)?;
                let num_ins = f.invars.len();
                let num_outs = f.outvars.len();
                let num_tangents = nonzero.iter().filter(|b| **b).count();
                let num_tangent_outs = out_nonzero.iter().filter(|b| **b).count();
                // Known: the primal inputs. The tangent outputs are made
                // unknown, so that the linear part returns all of them.
                let known_in: Vec<bool> =
                    (0..num_ins + num_tangents).map(|i| i < num_ins).collect();
                let instantiate: Vec<bool> = (0..num_outs + num_tangent_outs)
                    .map(|i| i >= num_outs)
                    .collect();
                let pe = ruxla_transforms::partial_eval(&g, &known_in, &instantiate)?;
                if pe.out_known[..num_outs].iter().any(|k| !k) {
                    return Err(ruxla_ir::Error::Malformed(String::from(
                        "linearize: an output of the function depends on the tangents",
                    )));
                }
                Ok((pe, out_nonzero))
            })
            .map_err(|e: ruxla_ir::Error| PyValueError::new_err(e.to_string()))?;
        let (pe, out_nonzero) = pe;
        Ok((
            Self {
                function: Arc::new(pe.known),
            },
            Self {
                function: Arc::new(pe.unknown),
            },
            pe.num_residuals,
            out_nonzero,
        ))
    }

    /// The transpose of the function, which must be linear in the inputs
    /// marked `linear` (ruxla's `transpose`).
    ///
    /// The result takes the other inputs, then a cotangent for each output,
    /// and returns the cotangents of the linear inputs.
    fn transpose(&self, py: Python<'_>, linear: Vec<bool>) -> PyResult<Self> {
        let function = py
            .detach(|| ruxla_transforms::transpose(&self.function, &linear))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            function: Arc::new(function),
        })
    }

    /// The StableHLO module of the function, for `target` `"jax"` (embedded
    /// in a JAX program) or `"pjrt"`, and the JAX platform it is compiled
    /// for (`"cpu"`, or `"cuda"` and `"rocm"` for GPUs).
    #[pyo3(signature = (target = "jax", platform = "cpu"))]
    fn stablehlo(&self, target: &str, platform: &str) -> PyResult<String> {
        let platform = match platform {
            "cuda" | "rocm" | "gpu" => ruxla_ir::lowering::Platform::Gpu,
            _ => ruxla_ir::lowering::Platform::Cpu,
        };
        let target = match target {
            "jax" => Target::Jax,
            "pjrt" => Target::Pjrt,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown target `{other}`; expected jax or pjrt"
                )));
            }
        };
        let options = ruxla_stablehlo::LowerOptions {
            target,
            platform,
            donated: Vec::new(),
        };
        ruxla_stablehlo::lower_with(&self.function, &options)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// The function in the jaxpr-like text format.
    fn __str__(&self) -> String {
        self.function.to_string()
    }
}

/// The extension module.
#[pymodule]
fn _ruxla(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RuxlaFunction>()?;
    m.add_class::<vec_env::PyVecEnv>()?;
    m.add_function(wrap_pyfunction!(vec_env::library_modules, m)?)?;
    Ok(())
}
