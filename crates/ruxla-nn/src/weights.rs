//! Loading weights saved by JAX programs: safetensors files and Flax's
//! MessagePack format.

use std::collections::BTreeMap;

use ruxla_core::{Array, Element, Native, NativeArray};
use ruxla_ir::{DType, HostArray, Shape};

use crate::msgpack::{MsgValue, decode};

/// An error from loading weights.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum WeightsError {
    /// The file is not valid safetensors.
    #[error("invalid safetensors data: {0}")]
    Safetensors(String),
    /// The file is not valid Flax MessagePack data.
    #[error("invalid Flax MessagePack data: {0}")]
    Msgpack(String),
    /// An element type that ruxla does not have.
    #[error("unsupported element type `{0}` of `{1}`")]
    UnsupportedType(String, String),
    /// No weight has the name.
    #[error("no weight named `{0}`")]
    Missing(String),
    /// The weight has another type or shape than expected.
    #[error("the weight `{name}` is {actual}, expected {expected}")]
    Mismatch {
        /// The name of the weight.
        name: String,
        /// Its type and shape.
        actual: String,
        /// The expected type and shape.
        expected: String,
    },
}

/// Named weights, such as the parameters of a Flax model with names like
/// `params/Dense_0/kernel` (the keys of the parameter tree joined by `/`).
///
/// # Examples
///
/// ```
/// use ruxla_ir::HostArray;
/// use ruxla_nn::Weights;
///
/// let mut w = Weights::default();
/// w.insert("params/Dense_0/bias", HostArray::from_vec(vec![0.5f32, -1.0], [2]));
/// let bias = w.array::<f32>("params/Dense_0/bias", &[2]).unwrap();
/// assert_eq!(bias.to_vec(), [0.5, -1.0]);
/// ```
#[derive(Clone, Debug, Default)]
pub struct Weights {
    arrays: BTreeMap<String, HostArray>,
}

impl Weights {
    /// Reads a safetensors file (little-endian, as written by
    /// `safetensors.numpy.save_file` or `safetensors.flax.save_file`).
    ///
    /// # Errors
    ///
    /// Returns an error if the data is not valid safetensors or has an
    /// element type that ruxla does not have.
    pub fn from_safetensors(bytes: &[u8]) -> Result<Self, WeightsError> {
        use safetensors::Dtype as D;
        let file = safetensors::SafeTensors::deserialize(bytes)
            .map_err(|e| WeightsError::Safetensors(e.to_string()))?;
        let mut arrays = BTreeMap::new();
        for (name, view) in file.tensors() {
            let dtype = match view.dtype() {
                D::BOOL => DType::Bool,
                D::I8 => DType::I8,
                D::I16 => DType::I16,
                D::I32 => DType::I32,
                D::I64 => DType::I64,
                D::U8 => DType::U8,
                D::U16 => DType::U16,
                D::U32 => DType::U32,
                D::U64 => DType::U64,
                D::F16 => DType::F16,
                D::BF16 => DType::BF16,
                D::F32 => DType::F32,
                D::F64 => DType::F64,
                other => {
                    return Err(WeightsError::UnsupportedType(format!("{other:?}"), name));
                }
            };
            let array = from_le_bytes(view.data(), view.shape(), dtype)
                .map_err(|e| WeightsError::Safetensors(format!("{name}: {e}")))?;
            arrays.insert(name, array);
        }
        Ok(Self { arrays })
    }

    /// Reads weights serialized by Flax (`flax.serialization.to_bytes` of a
    /// parameter tree): nested maps whose leaves are arrays.
    ///
    /// # Errors
    ///
    /// Returns an error if the data is not valid MessagePack, is not a tree
    /// of maps and arrays, or has an element type that ruxla does not have.
    pub fn from_flax_msgpack(bytes: &[u8]) -> Result<Self, WeightsError> {
        let (value, _) = decode(bytes).map_err(WeightsError::Msgpack)?;
        let mut arrays = BTreeMap::new();
        walk(&value, String::new(), &mut arrays)?;
        Ok(Self { arrays })
    }

    /// Adds or replaces a weight.
    pub fn insert(&mut self, name: impl Into<String>, array: HostArray) {
        self.arrays.insert(name.into(), array);
    }

    /// The names of the weights, in sorted order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.arrays.keys().map(String::as_str)
    }

    /// Whether there is a weight with a name.
    pub fn contains(&self, name: &str) -> bool {
        self.arrays.contains_key(name)
    }

    /// The weight with a name.
    ///
    /// # Errors
    ///
    /// Returns an error if there is no such weight.
    pub fn get(&self, name: &str) -> Result<&HostArray, WeightsError> {
        self.arrays
            .get(name)
            .ok_or_else(|| WeightsError::Missing(name.to_string()))
    }

    /// The weight with a name as a native array of type `T` and the given
    /// shape.
    ///
    /// # Errors
    ///
    /// Returns an error if there is no such weight or it has another type or
    /// shape.
    pub fn array<T: Element>(
        &self,
        name: &str,
        shape: &[usize],
    ) -> Result<Array<Native, T>, WeightsError> {
        let h = self.get(name)?;
        if h.dtype() != T::DTYPE || h.shape().dims() != shape {
            return Err(WeightsError::Mismatch {
                name: name.to_string(),
                actual: h.aval().to_string(),
                expected: format!("{}[{}]", T::DTYPE, Shape::from(shape)),
            });
        }
        Ok(Array::from_repr(NativeArray::from_host(h)))
    }
}

/// Builds an array from little-endian bytes.
fn from_le_bytes(bytes: &[u8], shape: &[usize], dtype: DType) -> Result<HostArray, String> {
    let size = dtype.size_in_bytes();
    if cfg!(target_endian = "little") {
        return HostArray::from_bytes(bytes, shape.to_vec(), dtype).map_err(|e| e.to_string());
    }
    let swapped: Vec<u8> = bytes
        .chunks_exact(size)
        .flat_map(|c| c.iter().rev().copied())
        .collect();
    HostArray::from_bytes(&swapped, shape.to_vec(), dtype).map_err(|e| e.to_string())
}

/// Collects the arrays of a Flax tree, naming them by their path.
fn walk(
    value: &MsgValue,
    path: String,
    out: &mut BTreeMap<String, HostArray>,
) -> Result<(), WeightsError> {
    match value {
        MsgValue::Map(entries) => {
            for (k, v) in entries {
                let MsgValue::Str(k) = k else {
                    return Err(WeightsError::Msgpack(format!(
                        "a key of `{path}` is not a string"
                    )));
                };
                let child = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}/{k}")
                };
                walk(v, child, out)?;
            }
            Ok(())
        }
        // Flax's extension types: 1 is an ndarray `(shape, dtype, bytes)`,
        // 3 is a NumPy scalar `(dtype, bytes)`.
        MsgValue::Ext(code @ (1 | 3), data) => {
            let (inner, _) = decode(data).map_err(WeightsError::Msgpack)?;
            let MsgValue::Array(items) = inner else {
                return Err(WeightsError::Msgpack(format!("`{path}` is not an array")));
            };
            let (shape, dtype, buffer) = match (code, items.as_slice()) {
                (1, [MsgValue::Array(shape), dtype, MsgValue::Bin(buffer)]) => (
                    shape
                        .iter()
                        .map(|d| match d {
                            MsgValue::Int(d) if *d >= 0 => Ok(*d as usize),
                            _ => Err(WeightsError::Msgpack(format!("bad shape of `{path}`"))),
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                    dtype,
                    buffer,
                ),
                (3, [dtype, MsgValue::Bin(buffer)]) => (Vec::new(), dtype, buffer),
                _ => return Err(WeightsError::Msgpack(format!("bad array `{path}`"))),
            };
            let name = match dtype {
                MsgValue::Str(s) => s.clone(),
                MsgValue::Bin(b) => String::from_utf8_lossy(b).into_owned(),
                _ => return Err(WeightsError::Msgpack(format!("bad dtype of `{path}`"))),
            };
            let dtype = DType::from_name(&numpy_dtype(&name))
                .ok_or_else(|| WeightsError::UnsupportedType(name.clone(), path.clone()))?;
            let array = from_le_bytes(buffer, &shape, dtype).map_err(WeightsError::Msgpack)?;
            out.insert(path, array);
            Ok(())
        }
        other => Err(WeightsError::Msgpack(format!(
            "unexpected value at `{path}`: {other:?}"
        ))),
    }
}

/// The ruxla name of a NumPy dtype name.
fn numpy_dtype(name: &str) -> String {
    match name {
        "float16" => "f16",
        "bfloat16" => "bf16",
        "float32" => "f32",
        "float64" => "f64",
        "int8" => "i8",
        "int16" => "i16",
        "int32" => "i32",
        "int64" => "i64",
        "uint8" => "u8",
        "uint16" => "u16",
        "uint32" => "u32",
        "uint64" => "u64",
        "bool" => "bool",
        other => other,
    }
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_name_the_weight() {
        let mut w = Weights::default();
        w.insert("a/kernel", HostArray::from_vec(vec![1.0f32; 6], [2, 3]));
        assert!(matches!(w.get("b"), Err(WeightsError::Missing(n)) if n == "b"));
        let e = w.array::<f32>("a/kernel", &[3, 2]).unwrap_err();
        assert!(
            e.to_string().contains("a/kernel") && e.to_string().contains("f32[2,3]"),
            "{e}"
        );
        assert!(w.array::<f64>("a/kernel", &[2, 3]).is_err());
        assert!(Weights::from_safetensors(b"not safetensors").is_err());
        assert!(Weights::from_flax_msgpack(&[0xc1]).is_err());
        // A map whose leaf is not an array.
        assert!(Weights::from_flax_msgpack(&[0x81, 0xa1, b'a', 0x01]).is_err());
    }
}
