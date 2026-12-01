//! Shapes and abstract values.

use std::fmt;

use ruxla_kernels::DType;

/// The number of dimensions a [`Shape`] stores without allocating.
const INLINE: usize = 6;

/// The dimension sizes of an array, in row-major order.
///
/// Shapes of up to six dimensions are stored inline, without allocating,
/// since the native backend creates many of them.
#[derive(Clone)]
pub struct Shape(Dims);

#[derive(Clone)]
enum Dims {
    Inline { len: u8, dims: [usize; INLINE] },
    Heap(Vec<usize>),
}

impl Shape {
    /// The shape of a scalar.
    #[inline]
    pub fn scalar() -> Self {
        Shape(Dims::Inline {
            len: 0,
            dims: [0; INLINE],
        })
    }

    /// Creates a shape from dimension sizes.
    #[inline]
    pub fn new(dims: impl AsRef<[usize]>) -> Self {
        let dims = dims.as_ref();
        if dims.len() <= INLINE {
            let mut inline = [0; INLINE];
            inline[..dims.len()].copy_from_slice(dims);
            Shape(Dims::Inline {
                len: dims.len() as u8,
                dims: inline,
            })
        } else {
            Shape(Dims::Heap(dims.to_vec()))
        }
    }

    /// Returns the dimension sizes.
    #[inline]
    pub fn dims(&self) -> &[usize] {
        match &self.0 {
            Dims::Inline { len, dims } => &dims[..usize::from(*len)],
            Dims::Heap(v) => v,
        }
    }

    /// Returns the number of dimensions.
    #[inline]
    pub fn rank(&self) -> usize {
        self.dims().len()
    }

    /// Returns the number of elements.
    #[inline]
    pub fn size(&self) -> usize {
        self.dims().iter().product()
    }

    /// Returns the number of elements, or `None` if it overflows `usize`.
    #[inline]
    pub fn checked_size(&self) -> Option<usize> {
        self.dims()
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
    }

    fn dims_mut(&mut self) -> &mut [usize] {
        match &mut self.0 {
            Dims::Inline { len, dims } => &mut dims[..usize::from(*len)],
            Dims::Heap(v) => v,
        }
    }

    /// Sets dimension `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i` is out of range.
    #[inline]
    pub fn set(&mut self, i: usize, d: usize) {
        self.dims_mut()[i] = d;
    }

    /// Inserts a dimension at `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i` is greater than the rank.
    #[inline]
    pub fn insert(&mut self, i: usize, d: usize) {
        if let Dims::Inline { len, dims } = &mut self.0 {
            let n = usize::from(*len);
            assert!(i <= n, "insertion index {i} is out of range for rank {n}");
            if n < INLINE {
                dims.copy_within(i..n, i + 1);
                dims[i] = d;
                *len += 1;
                return;
            }
        }
        let mut v = self.dims().to_vec();
        v.insert(i, d);
        *self = Shape(Dims::Heap(v));
    }

    /// Appends a dimension.
    #[inline]
    pub fn push(&mut self, d: usize) {
        let n = self.rank();
        self.insert(n, d);
    }

    /// Removes dimension `i` and returns its size.
    ///
    /// # Panics
    ///
    /// Panics if `i` is out of range.
    #[inline]
    pub fn remove(&mut self, i: usize) -> usize {
        match &mut self.0 {
            Dims::Inline { len, dims } => {
                let n = usize::from(*len);
                assert!(i < n, "removal index {i} is out of range for rank {n}");
                let d = dims[i];
                dims.copy_within(i + 1..n, i);
                // Inline dimensions past the rank stay zero (`eq` compares
                // them all).
                dims[n - 1] = 0;
                *len -= 1;
                d
            }
            Dims::Heap(v) => {
                let d = v.remove(i);
                if v.len() <= INLINE {
                    *self = Shape::new(&v[..]);
                }
                d
            }
        }
    }
}

impl Default for Shape {
    #[inline]
    fn default() -> Self {
        Shape::scalar()
    }
}

impl PartialEq for Shape {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            // The dimensions past the rank are zero: all six are compared
            // without a call to `memcmp` (shapes are compared by every
            // operation of the native backend).
            (Dims::Inline { len: a, dims: x }, Dims::Inline { len: b, dims: y }) => {
                a == b && x.iter().zip(y).fold(true, |eq, (p, q)| eq & (p == q))
            }
            _ => self.dims() == other.dims(),
        }
    }
}

impl Eq for Shape {}

impl std::hash::Hash for Shape {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.dims().hash(state);
    }
}

impl PartialOrd for Shape {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Shape {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.dims().cmp(other.dims())
    }
}

impl fmt::Debug for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Shape").field(&self.dims()).finish()
    }
}

impl std::ops::Deref for Shape {
    type Target = [usize];
    #[inline]
    fn deref(&self) -> &[usize] {
        self.dims()
    }
}

impl From<Vec<usize>> for Shape {
    #[inline]
    fn from(v: Vec<usize>) -> Self {
        if v.len() <= INLINE {
            Shape::new(v)
        } else {
            Shape(Dims::Heap(v))
        }
    }
}

impl From<&[usize]> for Shape {
    #[inline]
    fn from(v: &[usize]) -> Self {
        Shape::new(v)
    }
}

impl From<&Vec<usize>> for Shape {
    #[inline]
    fn from(v: &Vec<usize>) -> Self {
        Shape::new(v)
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    #[inline]
    fn from(v: [usize; N]) -> Self {
        Shape::new(v)
    }
}

impl<const N: usize> From<&[usize; N]> for Shape {
    #[inline]
    fn from(v: &[usize; N]) -> Self {
        Shape::new(v)
    }
}

impl FromIterator<usize> for Shape {
    fn from_iter<I: IntoIterator<Item = usize>>(iter: I) -> Self {
        let mut dims = [0; INLINE];
        let mut len = 0;
        let mut iter = iter.into_iter();
        for d in iter.by_ref() {
            if len == INLINE {
                let mut v = dims.to_vec();
                v.push(d);
                v.extend(iter);
                return Shape(Dims::Heap(v));
            }
            dims[len] = d;
            len += 1;
        }
        Shape(Dims::Inline {
            len: len as u8,
            dims,
        })
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let dims: Vec<String> = self.dims().iter().map(ToString::to_string).collect();
        write!(f, "{}", dims.join(","))
    }
}

/// An abstract value: the element type and shape of an array.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct AVal {
    /// The element type.
    pub dtype: DType,
    /// The shape.
    pub shape: Shape,
}

impl AVal {
    /// Creates an abstract value.
    #[inline]
    pub fn new(shape: impl Into<Shape>, dtype: DType) -> Self {
        Self {
            dtype,
            shape: shape.into(),
        }
    }

    /// The abstract value of a scalar.
    #[inline]
    pub fn scalar(dtype: DType) -> Self {
        Self::new(Shape::scalar(), dtype)
    }
}

impl fmt::Display for AVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}[{}]", self.dtype, self.shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn editing() {
        let mut s = Shape::from([2, 3]);
        s.insert(1, 5);
        assert_eq!(s.dims(), [2, 5, 3]);
        s.push(7);
        s.set(0, 1);
        assert_eq!(s.dims(), [1, 5, 3, 7]);
        assert_eq!(s.remove(1), 5);
        assert_eq!(s.dims(), [1, 3, 7]);
        let mut big = Shape::from(vec![1; 6]);
        big.push(2);
        assert_eq!(big.rank(), 7);
        assert_eq!(big.remove(6), 2);
        assert_eq!(big, Shape::from(vec![1; 6]));
    }
}
