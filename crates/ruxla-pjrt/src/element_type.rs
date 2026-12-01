//! Element types of device buffers.

use ruxla_ir::DType;

use crate::sys::PJRT_Buffer_Type;

/// The element type of a [`Buffer`](crate::Buffer).
///
/// This covers the types ruxla uses. Buffers of other types (for example
/// 4-bit or 8-bit floating point) are reported as [`ElementType::Other`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ElementType {
    /// Boolean (`pred` in XLA), stored as one byte.
    Pred,
    /// Signed 8-bit integer.
    S8,
    /// Signed 16-bit integer.
    S16,
    /// Signed 32-bit integer.
    S32,
    /// Signed 64-bit integer.
    S64,
    /// Unsigned 8-bit integer.
    U8,
    /// Unsigned 16-bit integer.
    U16,
    /// Unsigned 32-bit integer.
    U32,
    /// Unsigned 64-bit integer.
    U64,
    /// IEEE 754 half precision.
    F16,
    /// bfloat16.
    BF16,
    /// IEEE 754 single precision.
    F32,
    /// IEEE 754 double precision.
    F64,
    /// Complex number made of two `F32`s.
    C64,
    /// Complex number made of two `F64`s.
    C128,
    /// A type this crate does not know, with its raw `PJRT_Buffer_Type` value.
    Other(u32),
}

impl ElementType {
    /// Returns the size of one element in bytes, or `None` for
    /// [`ElementType::Other`].
    pub fn size_in_bytes(self) -> Option<usize> {
        Some(match self {
            Self::Pred | Self::S8 | Self::U8 => 1,
            Self::S16 | Self::U16 | Self::F16 | Self::BF16 => 2,
            Self::S32 | Self::U32 | Self::F32 => 4,
            Self::S64 | Self::U64 | Self::F64 | Self::C64 => 8,
            Self::C128 => 16,
            Self::Other(_) => return None,
        })
    }

    /// Returns the element type of a ruxla dtype.
    pub fn from_dtype(dtype: DType) -> Self {
        match dtype {
            DType::Bool => Self::Pred,
            DType::I8 => Self::S8,
            DType::I16 => Self::S16,
            DType::I32 => Self::S32,
            DType::I64 => Self::S64,
            DType::U8 => Self::U8,
            DType::U16 => Self::U16,
            DType::U32 => Self::U32,
            DType::U64 => Self::U64,
            DType::F16 => Self::F16,
            DType::BF16 => Self::BF16,
            DType::F32 => Self::F32,
            DType::F64 => Self::F64,
            DType::C64 => Self::C64,
            DType::C128 => Self::C128,
        }
    }

    /// Returns the ruxla dtype, or `None` for types ruxla does not have.
    pub fn to_dtype(self) -> Option<DType> {
        DType::ALL
            .into_iter()
            .find(|&d| Self::from_dtype(d) == self)
    }

    pub(crate) fn to_raw(self) -> PJRT_Buffer_Type {
        match self {
            Self::Pred => PJRT_Buffer_Type::PJRT_Buffer_Type_PRED,
            Self::S8 => PJRT_Buffer_Type::PJRT_Buffer_Type_S8,
            Self::S16 => PJRT_Buffer_Type::PJRT_Buffer_Type_S16,
            Self::S32 => PJRT_Buffer_Type::PJRT_Buffer_Type_S32,
            Self::S64 => PJRT_Buffer_Type::PJRT_Buffer_Type_S64,
            Self::U8 => PJRT_Buffer_Type::PJRT_Buffer_Type_U8,
            Self::U16 => PJRT_Buffer_Type::PJRT_Buffer_Type_U16,
            Self::U32 => PJRT_Buffer_Type::PJRT_Buffer_Type_U32,
            Self::U64 => PJRT_Buffer_Type::PJRT_Buffer_Type_U64,
            Self::F16 => PJRT_Buffer_Type::PJRT_Buffer_Type_F16,
            Self::BF16 => PJRT_Buffer_Type::PJRT_Buffer_Type_BF16,
            Self::F32 => PJRT_Buffer_Type::PJRT_Buffer_Type_F32,
            Self::F64 => PJRT_Buffer_Type::PJRT_Buffer_Type_F64,
            Self::C64 => PJRT_Buffer_Type::PJRT_Buffer_Type_C64,
            Self::C128 => PJRT_Buffer_Type::PJRT_Buffer_Type_C128,
            Self::Other(raw) => PJRT_Buffer_Type(raw),
        }
    }

    pub(crate) fn from_raw(raw: PJRT_Buffer_Type) -> Self {
        const ALL: [ElementType; 15] = [
            ElementType::Pred,
            ElementType::S8,
            ElementType::S16,
            ElementType::S32,
            ElementType::S64,
            ElementType::U8,
            ElementType::U16,
            ElementType::U32,
            ElementType::U64,
            ElementType::F16,
            ElementType::BF16,
            ElementType::F32,
            ElementType::F64,
            ElementType::C64,
            ElementType::C128,
        ];
        ALL.into_iter()
            .find(|ty| ty.to_raw() == raw)
            .unwrap_or(Self::Other(raw.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_round_trip() {
        for dtype in DType::ALL {
            let ty = ElementType::from_dtype(dtype);
            assert_eq!(ty.to_dtype(), Some(dtype));
            assert_eq!(ty.size_in_bytes(), Some(dtype.size_in_bytes()));
        }
        assert_eq!(ElementType::Other(99).to_dtype(), None);
    }

    #[test]
    fn raw_round_trip() {
        for ty in [ElementType::Pred, ElementType::BF16, ElementType::C128] {
            assert_eq!(ElementType::from_raw(ty.to_raw()), ty);
        }
        assert_eq!(
            ElementType::from_raw(PJRT_Buffer_Type(1000)),
            ElementType::Other(1000)
        );
    }
}
