//! Arrays in host memory.

use std::fmt;

use ruxla_kernels::{Buffer, DType, Element, Value, with_buffer, with_dtype};

use crate::error::{Error, Result};
use crate::shape::{AVal, Shape};

/// An array in host memory: a typed buffer and a shape.
#[derive(Clone, PartialEq)]
pub struct HostArray {
    shape: Shape,
    buffer: Buffer,
}

impl HostArray {
    /// Creates an array from its elements in row-major order.
    ///
    /// # Panics
    ///
    /// Panics if the number of elements does not match the shape.
    #[track_caller]
    pub fn from_vec<T: Element>(data: Vec<T>, shape: impl Into<Shape>) -> Self {
        Self::from_buffer(Buffer::from_vec(data), shape)
    }

    /// Creates an array from a buffer.
    ///
    /// # Panics
    ///
    /// Panics if the number of elements does not match the shape.
    #[track_caller]
    pub fn from_buffer(buffer: Buffer, shape: impl Into<Shape>) -> Self {
        let shape = shape.into();
        assert_eq!(
            buffer.len(),
            shape.size(),
            "{} elements for shape [{shape}]",
            buffer.len()
        );
        Self { shape, buffer }
    }

    /// Creates a scalar.
    pub fn scalar<T: Element>(v: T) -> Self {
        Self::from_vec(vec![v], Shape::scalar())
    }

    /// An array filled with `value`, converted to `dtype`.
    pub fn full(shape: impl Into<Shape>, dtype: DType, value: Value) -> Self {
        let shape = shape.into();
        let n = shape.size();
        with_dtype!(dtype, |T| Self::from_vec(
            vec![T::from_value(value); n],
            shape
        ))
    }

    /// An array of zeros.
    pub fn zeros(shape: impl Into<Shape>, dtype: DType) -> Self {
        Self::full(shape, dtype, Value::Int(0))
    }

    /// Returns the element type.
    pub fn dtype(&self) -> DType {
        self.buffer.dtype()
    }

    /// Returns the shape.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the abstract value.
    pub fn aval(&self) -> AVal {
        AVal::new(self.shape.clone(), self.dtype())
    }

    /// Returns the number of elements.
    pub fn size(&self) -> usize {
        self.shape.size()
    }

    /// Returns the buffer.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Returns the buffer, consuming the array.
    pub fn into_buffer(self) -> Buffer {
        self.buffer
    }

    /// Views the elements as `T`.
    ///
    /// # Errors
    ///
    /// Returns an error if the elements have another type.
    pub fn as_slice<T: Element>(&self) -> Result<&[T]> {
        self.buffer.as_slice().ok_or_else(|| {
            Error::Malformed(format!(
                "cannot read {} elements as {}",
                self.dtype(),
                T::DTYPE
            ))
        })
    }

    /// Copies the elements as `T`.
    ///
    /// # Errors
    ///
    /// Returns an error if the elements have another type.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        self.as_slice().map(<[T]>::to_vec)
    }

    /// Returns element `i` (in row-major order), widened.
    pub fn get(&self, i: usize) -> Value {
        with_buffer!(&self.buffer, |v| v[i].to_value())
    }

    /// Returns the array with its elements converted to `dtype`.
    pub fn convert(&self, dtype: DType) -> Self {
        Self {
            shape: self.shape.clone(),
            buffer: self.buffer.convert(dtype),
        }
    }

    /// Returns the array with another shape of the same size.
    ///
    /// # Panics
    ///
    /// Panics if the sizes differ.
    #[track_caller]
    pub fn reshape(self, shape: impl Into<Shape>) -> Self {
        Self::from_buffer(self.buffer, shape)
    }

    /// Returns the native-endian bytes of the elements.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.size() * self.dtype().size_in_bytes());
        with_buffer!(&self.buffer, |v| v
            .iter()
            .for_each(|x| x.write_bytes(&mut out)));
        out
    }

    /// Creates an array from native-endian bytes.
    ///
    /// # Errors
    ///
    /// Returns an error if the number of bytes does not match.
    pub fn from_bytes(bytes: &[u8], shape: impl Into<Shape>, dtype: DType) -> Result<Self> {
        let shape = shape.into();
        let size = dtype.size_in_bytes();
        let n = shape
            .checked_size()
            .ok_or_else(|| Error::Malformed(format!("shape [{shape}] is too large")))?;
        if bytes.len() != n * size {
            return Err(Error::Malformed(format!(
                "{} bytes for {dtype}[{shape}]",
                bytes.len()
            )));
        }
        Ok(with_dtype!(dtype, |T| Self::from_vec(
            bytes
                .chunks_exact(size)
                .map(T::read_bytes)
                .collect::<Vec<T>>(),
            shape
        )))
    }
}

impl fmt::Debug for HostArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}[{}] ", self.dtype(), self.shape)?;
        with_buffer!(&self.buffer, |v| write!(f, "{v:?}"))
    }
}
