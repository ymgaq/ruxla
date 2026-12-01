//! Functions of `jax.nn` that environments and models use.

use ruxla_kernels::CompareOp;

use crate::backend::Backend;
use crate::jnp;
use crate::lax;
use crate::value::{Array, ArrayLike, Float, Int};

/// `jax.nn.one_hot(x, num_classes)`: a new last dimension of `num_classes`
/// elements, one where it equals `x` and zero elsewhere (all zero for `x`
/// out of range).
///
/// # Examples
///
/// ```
/// use ruxla_core::{I32, Native, nn};
///
/// let v = nn::one_hot::<Native, i32, f32>(I32::new(2), 4);
/// assert_eq!(v.to_vec(), [0.0, 0.0, 1.0, 0.0]);
/// ```
pub fn one_hot<B: Backend, I: Int, T: Float>(
    x: impl ArrayLike<B, I>,
    num_classes: usize,
) -> Array<B, T> {
    if B::FAST_PATHS
        && let Some(i) = x.as_scalar()
        && let Some(v) = B::int_value(i.cast::<i32>().0)
    {
        let one = ruxla_kernels::cast::<u8, T>(1);
        let r = B::stack_scalars::<T>(num_classes, |k| {
            B::lit(if k as i64 == v { one } else { T::default() })
        });
        if let Some(r) = r {
            return Array(r);
        }
    }
    let x = jnp::expand_dims(x, -1);
    let mut shape = x.shape();
    let last = shape.rank() - 1;
    shape.set(last, num_classes);
    let classes = lax::iota::<B, I>(shape.clone(), last);
    crate::value::broadcast_compare(CompareOp::Eq, &x.broadcast_to(shape), &classes).cast::<T>()
}
