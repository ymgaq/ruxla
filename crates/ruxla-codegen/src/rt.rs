//! Helpers that generated code calls (not meant to be used directly).

use std::sync::OnceLock;

pub use ruxla_ir::{Function, HostArray};
pub use ruxla_kernels::array::{CumulativeOp, sort_order};
pub use ruxla_kernels::random::threefry2x32;
pub use ruxla_kernels::window::{ConvDims, ConvWindow};
pub use ruxla_kernels::{
    BinaryOp, CompareOp, Element, Ops, UnaryOp, bf16, cast, compare, f16, integer_pow,
};

/// `[f(0), f(1), ..., f(N - 1)]`.
#[inline(always)]
pub fn build<T: Copy + Default, const N: usize>(mut f: impl FnMut(usize) -> T) -> [T; N] {
    let mut out = [T::default(); N];
    for (i, o) in out.iter_mut().enumerate() {
        *o = f(i);
    }
    out
}

/// A cumulative reduction of `x` (of shape `shape`) along `axis`, in the
/// order XLA combines the elements on CPU (`ruxla_kernels::array::cumulative`).
///
/// # Panics
///
/// Panics if `x` does not have `N` elements or `shape` does not fit it.
pub fn cumulative<T: Element, const N: usize>(
    x: &[T],
    shape: &[usize],
    axis: usize,
    reverse: bool,
    op: CumulativeOp,
) -> [T; N] {
    let mut out = [T::default(); N];
    ruxla_kernels::array::cumulative_into(x, shape, axis, reverse, op, &mut out);
    out
}

/// `conv_general_dilated` of operands of the result's type
/// (`ruxla_kernels::window::conv_general_dilated`).
///
/// # Panics
///
/// Panics if the result does not have `N` elements.
#[allow(clippy::too_many_arguments)] // The parameters of the primitive.
pub fn conv<T: Element, const N: usize>(
    lhs: &[T],
    lshape: &[usize],
    rhs: &[T],
    rshape: &[usize],
    window: &ConvWindow<'_>,
    dims: &ConvDims,
    feature_group_count: usize,
    batch_group_count: usize,
) -> [T; N] {
    ruxla_kernels::window::conv_general_dilated(
        lhs,
        lshape,
        rhs,
        rshape,
        window,
        dims,
        feature_group_count,
        batch_group_count,
    )
    .try_into()
    .unwrap_or_else(|_| panic!("a convolution of {N} elements"))
}

/// An array of `N` elements on the heap whose buffer goes back to a pool of
/// the thread when dropped, for the next array of the same layout: the
/// large arrays of a step are allocated again at every step, and fresh
/// allocations of that size are mapped pages that fault and are zeroed by
/// the system at every first touch.
pub struct Heap<T: Copy + 'static, const N: usize> {
    ptr: std::ptr::NonNull<[T; N]>,
}

// SAFETY: `Heap` owns its buffer exclusively (like `Box<[T; N]>`), so it is
// `Send` and `Sync` exactly when `T` is.
unsafe impl<T: Copy + Send + 'static, const N: usize> Send for Heap<T, N> {}
// SAFETY: as above; shared references give only shared access.
unsafe impl<T: Copy + Sync + 'static, const N: usize> Sync for Heap<T, N> {}

thread_local! {
    /// The free buffers of the thread, by element type and number: each
    /// holds the values of a former array of that type, so a buffer taken
    /// from the pool is initialized.
    static POOL: std::cell::RefCell<std::collections::HashMap<(std::any::TypeId, usize), Vec<usize>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// The most free buffers kept for one layout.
const POOL_PER_LAYOUT: usize = 64;

impl<T: Copy + 'static, const N: usize> Heap<T, N> {
    fn layout() -> std::alloc::Layout {
        std::alloc::Layout::new::<[T; N]>()
    }

    fn key() -> (std::any::TypeId, usize) {
        (std::any::TypeId::of::<T>(), N)
    }

    /// A buffer of the pool (holding the values of a former array of `N`
    /// elements of `T`).
    fn take() -> Option<Self> {
        let addr = POOL.with(|p| p.borrow_mut().get_mut(&Self::key()).and_then(Vec::pop))?;
        Some(Heap {
            // SAFETY: the pool holds only buffers allocated (not null) with
            // this layout for arrays of `N` elements of `T`, which stay
            // initialized.
            ptr: unsafe { std::ptr::NonNull::new_unchecked(addr as *mut [T; N]) },
        })
    }

    /// An array whose elements the caller overwrites before reading them:
    /// a buffer of the pool as it is (the values of a former array), or a
    /// new array of `N` copies of `x`.
    pub fn reused(x: T) -> Self {
        Self::take().unwrap_or_else(|| Self::filled(x))
    }

    /// An array of `N` copies of `x`.
    pub fn filled(x: T) -> Self {
        let layout = Self::layout();
        assert!(layout.size() > 0, "a heap array of no bytes");
        if let Some(mut h) = Self::take() {
            h.fill(x);
            return h;
        }
        // SAFETY: the layout has a nonzero size (checked above).
        let raw = unsafe { std::alloc::alloc(layout) } as *mut [T; N];
        if raw.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        let elems = raw as *mut T;
        for i in 0..N {
            // SAFETY: the buffer holds `N` elements of `T` (its layout is
            // that of `[T; N]`); writing initializes each element.
            unsafe { elems.add(i).write(x) };
        }
        Heap {
            // SAFETY: `raw` is not null (checked above).
            ptr: unsafe { std::ptr::NonNull::new_unchecked(raw) },
        }
    }
}

impl<T: Copy + 'static, const N: usize> Drop for Heap<T, N> {
    fn drop(&mut self) {
        let layout = Self::layout();
        let addr = self.ptr.as_ptr() as usize;
        let kept = POOL
            .try_with(|p| {
                let mut p = p.borrow_mut();
                let free = p.entry(Self::key()).or_default();
                if free.len() < POOL_PER_LAYOUT {
                    free.push(addr);
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);
        if !kept {
            // SAFETY: the buffer was allocated with this layout and is not
            // used after the drop.
            unsafe { std::alloc::dealloc(self.ptr.as_ptr() as *mut u8, layout) };
        }
    }
}

impl<T: Copy + 'static, const N: usize> std::ops::Deref for Heap<T, N> {
    type Target = [T; N];
    fn deref(&self) -> &[T; N] {
        // SAFETY: the buffer is initialized (by `filled`) and owned by `self`.
        unsafe { self.ptr.as_ref() }
    }
}

impl<T: Copy + 'static, const N: usize> std::ops::DerefMut for Heap<T, N> {
    fn deref_mut(&mut self) -> &mut [T; N] {
        // SAFETY: as above, and `&mut self` gives exclusive access.
        unsafe { self.ptr.as_mut() }
    }
}

impl<T: Copy + std::fmt::Debug + 'static, const N: usize> std::fmt::Debug for Heap<T, N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// An array of `N` copies of `x` on the heap (without a copy on the stack).
pub fn filled<T: Copy + 'static, const N: usize>(x: T) -> Heap<T, N> {
    Heap::filled(x)
}

/// An array of `N` elements on the heap that the caller overwrites before
/// reading ([`Heap::reused`]).
pub fn reused<T: Copy + 'static, const N: usize>(x: T) -> Heap<T, N> {
    Heap::reused(x)
}

/// An array (on the stack) that the caller overwrites before reading; the
/// generated code writes it so for [`reused`] on the heap.
#[inline(always)]
pub fn overwritten<T: Copy, const N: usize>(x: [T; N]) -> [T; N] {
    x
}

/// [`build`] on the heap.
#[inline(always)]
pub fn build_boxed<T: Copy + Default + 'static, const N: usize>(
    mut f: impl FnMut(usize) -> T,
) -> Heap<T, N> {
    let mut out = Heap::<T, N>::reused(T::default());
    for (i, o) in out.iter_mut().enumerate() {
        *o = f(i);
    }
    out
}

/// A copy of `x` on the heap.
pub fn boxed_copy<T: Copy + Default + 'static, const N: usize>(x: &[T; N]) -> Heap<T, N> {
    let mut out = Heap::<T, N>::reused(T::default());
    out.copy_from_slice(x);
    out
}

/// `top_k` along `axis` (`ruxla_kernels::array::top_k`): the values and their
/// indices.
///
/// # Panics
///
/// Panics if the results do not have `N` elements.
pub fn top_k<T: Element, const N: usize>(
    x: &[T],
    shape: &[usize],
    k: usize,
    axis: usize,
) -> ([T; N], [i32; N]) {
    let (values, indices) = ruxla_kernels::array::top_k(x, shape, k, axis);
    (
        values
            .try_into()
            .unwrap_or_else(|_| panic!("top_k of {N} elements")),
        indices
            .try_into()
            .unwrap_or_else(|_| panic!("top_k of {N} elements")),
    )
}

/// The Cholesky factors (lower) of `batch` matrices `n x n`
/// (`ruxla_kernels::linalg::cholesky`: NaN where a matrix is not positive
/// definite).
///
/// # Panics
///
/// Panics if `a` or the result does not have `N` elements.
pub fn cholesky<T: ruxla_kernels::linalg::LinalgScalar, const N: usize>(
    a: &[T],
    batch: usize,
    n: usize,
) -> [T; N] {
    ruxla_kernels::linalg::cholesky(a, batch, n)
        .try_into()
        .unwrap_or_else(|_| panic!("cholesky of {N} elements"))
}

/// `triangular_solve` of `batch` systems with right-hand sides `m x n`
/// (`ruxla_kernels::linalg::triangular_solve`; the flags as its options:
/// left side, lower, transpose, conjugate, unit diagonal).
///
/// # Panics
///
/// Panics if the operands or the result do not have those sizes.
pub fn triangular_solve<T: ruxla_kernels::linalg::LinalgScalar, const N: usize>(
    a: &[T],
    b: &[T],
    (batch, m, n): (usize, usize, usize),
    [left_side, lower, transpose_a, conjugate_a, unit_diagonal]: [bool; 5],
) -> [T; N] {
    let options = ruxla_kernels::linalg::TriangularSolveOptions {
        left_side,
        lower,
        transpose_a,
        conjugate_a,
        unit_diagonal,
    };
    ruxla_kernels::linalg::triangular_solve(a, b, batch, m, n, options)
        .try_into()
        .unwrap_or_else(|_| panic!("triangular_solve of {N} elements"))
}

/// A host array of `data` with shape `dims`.
pub fn host<T: Element>(data: &[T], dims: &[usize]) -> HostArray {
    HostArray::from_vec(data.to_vec(), dims)
}

/// The elements of a host array of `N` elements of type `T`.
///
/// # Panics
///
/// Panics if the array does not have `N` elements of type `T`.
pub fn from_host<T: Element, const N: usize>(h: &HostArray) -> [T; N] {
    let v = h.as_slice::<T>().expect("the element type of the result");
    v.try_into().expect("the size of the result")
}

/// The element of a host array of one element of type `T`.
///
/// # Panics
///
/// Panics if the array does not have one element of type `T`.
pub fn from_host_scalar<T: Element>(h: &HostArray) -> T {
    h.as_slice::<T>().expect("the element type of the result")[0]
}

/// Evaluates a serialized function (deserialized once into `cell`) with
/// the interpreter: the equations that generated code does not specialize.
///
/// # Panics
///
/// Panics if `bytes` is not a function of ruxla's primitives or the
/// evaluation fails (the inputs are those that the function was generated
/// for).
pub fn eval(cell: &OnceLock<Function>, bytes: &[u8], inputs: Vec<HostArray>) -> Vec<HostArray> {
    let f = cell.get_or_init(|| {
        ruxla_ir::serialize::from_bytes(bytes, &ruxla_prims::by_name)
            .expect("a function serialized by ruxla-codegen")
    });
    ruxla_interp::eval(f, &inputs).expect("the evaluation of a generated fallback")
}
