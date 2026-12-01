//! The interface for lowering primitives to StableHLO.
//!
//! Each primitive lowers itself through [`LowerCx`], which emits StableHLO
//! operations in the MLIR generic form, such as
//! `%2 = "stablehlo.add"(%0, %1) : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>`.
//! The `ruxla-stablehlo` crate implements the context and assembles the
//! operations into functions and modules.

use std::fmt::Write as _;

use crate::error::Result;
use crate::function::Function;
use crate::host::HostArray;
use crate::shape::AVal;
use ruxla_kernels::{DType, Value};

/// A value in the StableHLO being emitted: an SSA name and its type.
#[derive(Clone, Debug, PartialEq)]
pub struct HloValue {
    /// The SSA name, such as `%3`.
    pub name: String,
    /// The abstract value.
    pub aval: AVal,
}

/// The body of a region, called with the region's arguments and returning
/// the values passed to its `stablehlo.return`.
pub type RegionBody<'a> = dyn FnMut(&mut dyn LowerCx, &[HloValue]) -> Result<Vec<HloValue>> + 'a;

/// A region of an operation such as `stablehlo.reduce` or `stablehlo.while`.
pub struct Region<'a> {
    /// The types of the region's block arguments.
    pub args: Vec<AVal>,
    /// Emits the region's operations.
    pub body: &'a mut RegionBody<'a>,
}

impl std::fmt::Debug for Region<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Region")
            .field("args", &self.args)
            .finish_non_exhaustive()
    }
}

/// Where the emitted StableHLO will be compiled.
///
/// The output is the same for both targets except where a PJRT plugin's
/// defaults differ from the semantics ruxla guarantees.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Target {
    /// Compiled by a PJRT plugin from Rust (the default).
    ///
    /// Some CPU plugins enable XLA's fast min/max, under which `maximum` and
    /// `minimum` do not propagate NaN, and XLA's debug options cannot be
    /// overridden one by one. NaN propagation is therefore made explicit.
    #[default]
    Pjrt,
    /// Embedded in a module that JAX compiles. The output follows JAX's own
    /// lowering, so that the optimized HLO matches a JAX implementation.
    Jax,
}

/// The kind of device the StableHLO is compiled for, where JAX lowers a
/// primitive differently by platform (such as `threefry2x32`, with rolled
/// loops on CPU and unrolled on GPU).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Platform {
    /// CPUs (the default).
    #[default]
    Cpu,
    /// GPUs (CUDA or ROCm).
    Gpu,
}

/// A context that emits StableHLO operations.
pub trait LowerCx {
    /// Returns where the StableHLO will be compiled.
    fn target(&self) -> Target;

    /// Returns the kind of device the StableHLO is compiled for.
    fn platform(&self) -> Platform {
        Platform::Cpu
    }

    /// Emits an operation and returns its results.
    ///
    /// `attributes` is the attribute dictionary without braces, such as
    /// `broadcast_dimensions = array<i64: 1>`, or empty.
    fn op(
        &mut self,
        name: &str,
        operands: &[HloValue],
        attributes: &str,
        results: &[AVal],
    ) -> Vec<HloValue>;

    /// Emits an operation with regions and returns its results.
    ///
    /// # Errors
    ///
    /// Returns an error from lowering a region's body.
    fn op_with_regions(
        &mut self,
        name: &str,
        operands: &[HloValue],
        attributes: &str,
        regions: &mut [Region<'_>],
        results: &[AVal],
    ) -> Result<Vec<HloValue>>;

    /// Emits a constant.
    fn constant(&mut self, value: &HostArray) -> HloValue;

    /// Adds the functions of another StableHLO module (such as one written
    /// by `jax.export`) to the module, renamed after `name_hint`, and
    /// returns the new symbol name of its public `main` (without `@`).
    ///
    /// # Errors
    ///
    /// Returns an error if the module cannot be parsed or has no `main`.
    fn import(&mut self, module: &str, name_hint: &str) -> Result<String>;

    /// Lowers a function as a private function of the module and returns
    /// its symbol name (without `@`).
    ///
    /// # Errors
    ///
    /// Returns an error from lowering the function.
    fn function(&mut self, f: &Function, name_hint: &str) -> Result<String>;
}

impl dyn LowerCx + '_ {
    /// Emits an operation with one result.
    pub fn op1(
        &mut self,
        name: &str,
        operands: &[HloValue],
        attributes: &str,
        result: &AVal,
    ) -> HloValue {
        self.op(name, operands, attributes, std::slice::from_ref(result))
            .pop()
            .expect("one result")
    }

    /// Emits `stablehlo.maximum` or `stablehlo.minimum` (given as `op`) with
    /// NaN propagation, which StableHLO specifies but some PJRT plugins
    /// disable by default (see [`Target::Pjrt`]).
    pub fn min_max(&mut self, op: &str, a: &HloValue, b: &HloValue, aval: &AVal) -> HloValue {
        let result = self.op1(op, &[a.clone(), b.clone()], "", aval);
        if self.target() == Target::Jax || !aval.dtype.is_float() {
            return result;
        }
        let pred_aval = AVal::new(aval.shape.clone(), DType::Bool);
        let is_nan = |cx: &mut Self, x: &HloValue| {
            cx.op1(
                "stablehlo.compare",
                &[x.clone(), x.clone()],
                "comparison_direction = #stablehlo<comparison_direction NE>, \
                 compare_type = #stablehlo<comparison_type FLOAT>",
                &pred_aval,
            )
        };
        let a_nan = is_nan(self, a);
        let result = self.op1("stablehlo.select", &[a_nan, a.clone(), result], "", aval);
        let b_nan = is_nan(self, b);
        self.op1("stablehlo.select", &[b_nan, b.clone(), result], "", aval)
    }

    /// Emits a scalar constant broadcast to `aval`.
    pub fn splat(&mut self, value: Value, aval: &AVal) -> HloValue {
        let scalar = self.constant(&HostArray::full(crate::Shape::scalar(), aval.dtype, value));
        if aval.shape.rank() == 0 {
            return scalar;
        }
        self.op1(
            "stablehlo.broadcast_in_dim",
            &[scalar],
            "broadcast_dimensions = array<i64>",
            aval,
        )
    }
}

/// Returns the MLIR element type of a dtype, such as `f32` or `ui8`.
pub fn element_type(dtype: DType) -> &'static str {
    match dtype {
        DType::Bool => "i1",
        DType::I8 => "i8",
        DType::I16 => "i16",
        DType::I32 => "i32",
        DType::I64 => "i64",
        DType::U8 => "ui8",
        DType::U16 => "ui16",
        DType::U32 => "ui32",
        DType::U64 => "ui64",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        DType::F32 => "f32",
        DType::F64 => "f64",
        DType::C64 => "complex<f32>",
        DType::C128 => "complex<f64>",
    }
}

/// Returns the MLIR tensor type of an abstract value, such as
/// `tensor<2x3xf32>`.
pub fn tensor_type(aval: &AVal) -> String {
    let mut s = String::from("tensor<");
    for d in aval.shape.iter() {
        let _ = write!(s, "{d}x");
    }
    s.push_str(element_type(aval.dtype));
    s.push('>');
    s
}

/// Formats a list of integers as a dense array attribute, such as
/// `array<i64: 0, 2>`.
pub fn i64_array(values: &[usize]) -> String {
    if values.is_empty() {
        return String::from("array<i64>");
    }
    let items: Vec<String> = values.iter().map(ToString::to_string).collect();
    format!("array<i64: {}>", items.join(", "))
}

/// Formats a host array as a dense elements attribute with its type, such
/// as `dense<"0x0000803F"> : tensor<f32>`.
///
/// Elements are written as little-endian hexadecimal bytes, which is exact
/// for every type; booleans are written as `true` and `false`.
pub fn dense_attr(value: &HostArray) -> String {
    let ty = tensor_type(&AVal::new(value.shape().clone(), value.dtype()));
    if value.size() == 0 {
        return format!("dense<> : {ty}");
    }
    if value.dtype() == DType::Bool {
        let bytes = value.to_bytes();
        let bits: Vec<&str> = bytes
            .iter()
            .map(|&b| if b != 0 { "true" } else { "false" })
            .collect();
        let body = if value.shape().rank() == 0 {
            bits[0].to_string()
        } else {
            nested_list(&bits, value.shape())
        };
        return format!("dense<{body}> : {ty}");
    }
    let bytes = value.to_bytes();
    let mut hex = String::with_capacity(2 + bytes.len() * 2);
    hex.push_str("0x");
    // Each part of a complex number is a little-endian float.
    let part = value.dtype().real_dtype().size_in_bytes();
    for chunk in bytes.chunks_exact(part) {
        let mut le = chunk.to_vec();
        if cfg!(target_endian = "big") {
            le.reverse();
        }
        for b in le {
            let _ = write!(hex, "{b:02X}");
        }
    }
    format!("dense<\"{hex}\"> : {ty}")
}

/// Formats elements as nested lists, such as `[[true, false], [false, true]]`.
fn nested_list(items: &[&str], dims: &[usize]) -> String {
    match dims {
        [] => items[0].to_string(),
        [_] => format!("[{}]", items.join(", ")),
        [d, rest @ ..] => {
            let step = rest.iter().product::<usize>();
            let parts: Vec<String> = (0..*d)
                .map(|i| nested_list(&items[i * step..(i + 1) * step], rest))
                .collect();
            format!("[{}]", parts.join(", "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn types() {
        assert_eq!(
            tensor_type(&AVal::new([2, 3], DType::F32)),
            "tensor<2x3xf32>"
        );
        assert_eq!(tensor_type(&AVal::scalar(DType::U8)), "tensor<ui8>");
        assert_eq!(
            tensor_type(&AVal::new([2], DType::C64)),
            "tensor<2xcomplex<f32>>"
        );
        assert_eq!(i64_array(&[]), "array<i64>");
        assert_eq!(i64_array(&[1, 0]), "array<i64: 1, 0>");
    }

    #[test]
    fn dense_attributes() {
        assert_eq!(
            dense_attr(&HostArray::scalar(1.0f32)),
            "dense<\"0x0000803F\"> : tensor<f32>"
        );
        assert_eq!(
            dense_attr(&HostArray::from_vec(vec![1i32, -1], [2])),
            "dense<\"0x01000000FFFFFFFF\"> : tensor<2xi32>"
        );
        assert_eq!(
            dense_attr(&HostArray::from_vec(vec![true, false, false, true], [2, 2])),
            "dense<[[true, false], [false, true]]> : tensor<2x2xi1>"
        );
        assert_eq!(
            dense_attr(&HostArray::scalar(ruxla_kernels::c64::new(1.0, -2.0))),
            "dense<\"0x0000803F000000C0\"> : tensor<complex<f32>>"
        );
        assert_eq!(
            dense_attr(&HostArray::scalar(true)),
            "dense<true> : tensor<i1>"
        );
        assert_eq!(
            dense_attr(&HostArray::zeros([0, 2], DType::F32)),
            "dense<> : tensor<0x2xf32>"
        );
    }
}
