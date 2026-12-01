//! Layers with the computations of Flax's (`flax.linen`), so that weights
//! trained in JAX give the same results and the traced IR has the form of
//! Flax's jaxpr.

use ruxla_core::lax::{ConvOptions, Padding};
use ruxla_core::{Array, Backend, Float, Native, Scalar, Tree, jnp, lax};

pub use ruxla_core::jnp::tanh;
use ruxla_ir::{ConvDims, DotDims, Value};

use crate::weights::{Weights, WeightsError};

/// A fully connected layer, `x @ kernel + bias` (`flax.linen.Dense`).
///
/// # Examples
///
/// ```
/// use ruxla_core::{Array, Native};
/// use ruxla_nn::Dense;
///
/// let layer = Dense::<Native> {
///     kernel: Array::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2]),
///     bias: Array::from_vec(vec![0.5, -0.5], [2]),
/// };
/// let y = layer.apply(&Array::from_vec(vec![1.0, 0.0, 1.0], [3]));
/// assert_eq!(y.to_vec(), [6.5, 7.5]);
/// ```
#[derive(Clone, Debug, Tree)]
pub struct Dense<B: Backend, T: Float = f32> {
    /// `[in, out]`.
    pub kernel: Array<B, T>,
    /// `[out]`.
    pub bias: Array<B, T>,
}

impl<B: Backend, T: Float> Dense<B, T> {
    /// Applies the layer to the last dimension of `x`.
    ///
    /// # Panics
    ///
    /// Panics if the last dimension of `x` is not the input size.
    #[track_caller]
    pub fn apply(&self, x: &Array<B, T>) -> Array<B, T> {
        let n = x.ndim();
        assert!(n >= 1, "Dense needs an input of rank 1 or more");
        let dims = DotDims {
            lhs_contracting: vec![n - 1],
            rhs_contracting: vec![0],
            ..DotDims::default()
        };
        let y = lax::dot_general(x, &self.kernel, &dims);
        // `y + reshape(bias, (1,) * (ndim - 1) + (-1,))`, as Flax computes it
        // (the reshape is left out for rank 1, as `jnp.reshape` does).
        if n == 1 {
            return y + &self.bias;
        }
        let mut shape = vec![1; n - 1];
        shape.extend(self.bias.shape().iter().copied());
        y + self.bias.reshape(shape)
    }

    /// The number of inputs.
    pub fn in_features(&self) -> usize {
        self.kernel.shape()[0]
    }

    /// The number of outputs.
    pub fn out_features(&self) -> usize {
        self.kernel.shape()[1]
    }
}

impl<T: Float> Dense<Native, T> {
    /// Loads `{prefix}/kernel` (`[in, out]`) and `{prefix}/bias` (`[out]`),
    /// such as the weights of `params/Dense_0` of a Flax model.
    ///
    /// # Errors
    ///
    /// Returns an error if a weight is missing or has another type, or if
    /// the shapes do not fit together.
    pub fn load(weights: &Weights, prefix: &str) -> Result<Self, WeightsError> {
        let kernel_name = format!("{prefix}/kernel");
        let k = weights.get(&kernel_name)?;
        let dims = k.shape().dims().to_vec();
        let [n_in, n_out] = dims[..] else {
            return Err(WeightsError::Mismatch {
                name: kernel_name,
                actual: k.aval().to_string(),
                expected: String::from("a matrix"),
            });
        };
        Ok(Self {
            kernel: weights.array(&kernel_name, &[n_in, n_out])?,
            bias: weights.array(&format!("{prefix}/bias"), &[n_out])?,
        })
    }
}

/// A scalar of a float type from an `f64` (as JAX converts Python floats).
fn float<B: Backend, T: Float>(v: f64) -> Scalar<B, T> {
    Scalar::new(T::from_value(Value::Float(v)))
}

/// A convolution of channels-last inputs with an `HWIO` kernel, and a bias
/// (`flax.linen.Conv`).
///
/// The input has dimensions `(*batch, spatial..., features)`: one batch
/// dimension is used as it is, several are flattened into one and restored,
/// and none is allowed (a batch of one is added and removed), as in Flax.
/// The configuration ([`Conv::strides`], ...) is not part of the weights.
///
/// # Examples
///
/// ```
/// use ruxla_core::lax::Padding;
/// use ruxla_core::{Array, Native};
/// use ruxla_nn::Conv;
///
/// // One input and one output feature, a kernel of width 2.
/// let conv = Conv::<Native>::new(Array::from_vec(vec![1.0, 10.0], [2, 1, 1]), None)
///     .padding(Padding::Valid);
/// let y = conv.apply(&Array::from_vec(vec![1.0, 2.0, 3.0], [3, 1]));
/// assert_eq!(y.to_vec(), [21.0, 32.0]);
/// ```
#[derive(Clone, Debug, Tree)]
pub struct Conv<B: Backend, T: Float = f32> {
    /// `[*kernel_size, in_features / feature_group_count, features]`.
    pub kernel: Array<B, T>,
    /// `[features]`, if the layer has a bias (`use_bias`).
    pub bias: Option<Array<B, T>>,
    /// The step between windows in each spatial dimension.
    #[tree(static)]
    pub strides: Vec<usize>,
    /// The padding (`'SAME'` by default, as in Flax).
    #[tree(static)]
    pub padding: Padding,
    /// The dilation of the input in each spatial dimension.
    #[tree(static)]
    pub input_dilation: Vec<usize>,
    /// The dilation of the kernel in each spatial dimension.
    #[tree(static)]
    pub kernel_dilation: Vec<usize>,
    /// The number of groups of features.
    #[tree(static)]
    pub feature_group_count: usize,
}

impl<B: Backend, T: Float> Conv<B, T> {
    /// A layer with Flax's defaults: unit strides and dilations, `'SAME'`
    /// padding, and one group.
    ///
    /// # Panics
    ///
    /// Panics if the kernel has rank less than 3.
    #[track_caller]
    pub fn new(kernel: Array<B, T>, bias: Option<Array<B, T>>) -> Self {
        let rank = kernel.ndim();
        assert!(
            rank >= 3,
            "a Conv kernel has the kernel size, the input features, and the features"
        );
        let n = rank - 2;
        Self {
            kernel,
            bias,
            strides: vec![1; n],
            padding: Padding::Same,
            input_dilation: vec![1; n],
            kernel_dilation: vec![1; n],
            feature_group_count: 1,
        }
    }

    /// Sets the strides.
    #[must_use]
    pub fn strides(mut self, strides: &[usize]) -> Self {
        self.strides = strides.to_vec();
        self
    }

    /// Sets the padding.
    #[must_use]
    pub fn padding(mut self, padding: impl Into<Padding>) -> Self {
        self.padding = padding.into();
        self
    }

    /// Sets the dilation of the input.
    #[must_use]
    pub fn input_dilation(mut self, dilation: &[usize]) -> Self {
        self.input_dilation = dilation.to_vec();
        self
    }

    /// Sets the dilation of the kernel.
    #[must_use]
    pub fn kernel_dilation(mut self, dilation: &[usize]) -> Self {
        self.kernel_dilation = dilation.to_vec();
        self
    }

    /// Sets the number of feature groups.
    #[must_use]
    pub fn feature_group_count(mut self, groups: usize) -> Self {
        self.feature_group_count = groups;
        self
    }

    /// The number of outputs.
    pub fn features(&self) -> usize {
        let shape = self.kernel.shape();
        shape[shape.rank() - 1]
    }

    /// Applies the layer.
    ///
    /// # Panics
    ///
    /// Panics if the input does not fit the kernel.
    #[track_caller]
    pub fn apply(&self, x: &Array<B, T>) -> Array<B, T> {
        let n = self.kernel.ndim() - 2;
        let shape = x.shape();
        assert!(
            shape.rank() > n,
            "Conv needs an input with {n} spatial dimensions and features"
        );
        let num_batch = shape.rank() - (n + 1);
        let batch_shape = shape.dims()[..num_batch].to_vec();
        let mut x = x.clone();
        if num_batch != 1 {
            let mut flat = vec![batch_shape.iter().product()];
            flat.extend_from_slice(&shape.dims()[num_batch..]);
            x = x.reshape(flat);
        }
        // Flax's `_conv_dimension_numbers`: `(N, C, spatial)` of a
        // channels-last input, and `(O, I, spatial)` of an `HWIO` kernel.
        let rank = n + 2;
        let mut lhs_spec = vec![0, rank - 1];
        lhs_spec.extend(1..rank - 1);
        let mut rhs_spec = vec![rank - 1, rank - 2];
        rhs_spec.extend(0..rank - 2);
        let options = ConvOptions {
            lhs_dilation: Some(self.input_dilation.clone()),
            rhs_dilation: Some(self.kernel_dilation.clone()),
            dimension_numbers: Some(ConvDims {
                lhs_spec: lhs_spec.clone(),
                rhs_spec,
                out_spec: lhs_spec,
            }),
            feature_group_count: self.feature_group_count,
            ..ConvOptions::default()
        };
        let mut y = lax::conv_general_dilated(
            &x,
            &self.kernel,
            &self.strides,
            self.padding.clone(),
            &options,
        );
        if let Some(bias) = &self.bias {
            let mut b_shape = vec![1; rank - 1];
            b_shape.extend(bias.shape().iter().copied());
            y = y + bias.reshape(b_shape);
        }
        if num_batch != 1 {
            let mut out = batch_shape;
            out.extend_from_slice(&y.shape().dims()[1..]);
            y = y.reshape(out);
        }
        y
    }
}

impl<T: Float> Conv<Native, T> {
    /// Loads `{prefix}/kernel` and, if there is one, `{prefix}/bias`, such
    /// as the weights of `params/Conv_0` of a Flax model, with Flax's
    /// default configuration (see [`Conv::new`]; set the rest with
    /// [`Conv::strides`], ...).
    ///
    /// # Errors
    ///
    /// Returns an error if the kernel is missing or a weight has another
    /// type, or if the shapes do not fit together.
    pub fn load(weights: &Weights, prefix: &str) -> Result<Self, WeightsError> {
        let kernel_name = format!("{prefix}/kernel");
        let k = weights.get(&kernel_name)?;
        let dims = k.shape().dims().to_vec();
        if dims.len() < 3 {
            return Err(WeightsError::Mismatch {
                name: kernel_name,
                actual: k.aval().to_string(),
                expected: String::from("a kernel of rank 3 or more"),
            });
        }
        let kernel = weights.array(&kernel_name, &dims)?;
        let bias_name = format!("{prefix}/bias");
        let bias = if weights.contains(&bias_name) {
            Some(weights.array(&bias_name, &dims[dims.len() - 1..])?)
        } else {
            None
        };
        Ok(Self::new(kernel, bias))
    }
}

/// Flax's `pool`: a windowed reduction over the spatial dimensions of an
/// input `(*batch, spatial..., features)` (or without a batch dimension).
#[track_caller]
fn pool<B: Backend, T: Float>(
    x: &Array<B, T>,
    op: lax::ReduceOp,
    window_shape: &[usize],
    strides: Option<&[usize]>,
    padding: &Padding,
) -> Array<B, T> {
    let n = window_shape.len();
    let rank = x.ndim();
    assert!(
        rank > n,
        "pooling needs an input with {n} spatial dimensions and features"
    );
    let num_batch = rank - (n + 1);
    let ones = vec![1; n];
    let strides = strides.unwrap_or(&ones);
    assert_eq!(strides.len(), n, "one stride per window dimension");
    let mut full_strides = vec![1; num_batch];
    full_strides.extend_from_slice(strides);
    full_strides.push(1);
    let mut dims = vec![1; num_batch];
    dims.extend_from_slice(window_shape);
    dims.push(1);
    let mut x = x.clone();
    let single = num_batch == 0;
    if single {
        x = jnp::expand_dims(&x, 0);
        full_strides.insert(0, 1);
        dims.insert(0, 1);
    }
    let padding = match padding {
        Padding::Explicit(pads) => {
            assert_eq!(pads.len(), n, "one (low, high) pair per window dimension");
            let mut full = vec![(0, 0); x.ndim() - n - 1];
            full.extend_from_slice(pads);
            full.push((0, 0));
            Padding::Explicit(full)
        }
        p => p.clone(),
    };
    let y = lax::reduce_window(&x, op, &dims, &full_strides, padding, None, None);
    if single {
        let shape = y.shape().dims()[1..].to_vec();
        return y.reshape(shape);
    }
    y
}

/// The maximum over windows of the spatial dimensions of an input
/// `(*batch, spatial..., features)` (`flax.linen.max_pool`; strides of 1
/// for `None`).
///
/// # Examples
///
/// ```
/// use ruxla_core::lax::Padding;
/// use ruxla_core::{Array, Native};
///
/// let x = Array::<Native, f32>::from_vec(vec![1.0, 5.0, 2.0, 4.0], [1, 4, 1]);
/// let y = ruxla_nn::max_pool(&x, &[2], Some(&[2]), Padding::Valid);
/// assert_eq!(y.to_vec(), [5.0, 4.0]);
/// ```
///
/// # Panics
///
/// Panics if the window does not fit the input.
#[track_caller]
pub fn max_pool<B: Backend, T: Float>(
    x: &Array<B, T>,
    window_shape: &[usize],
    strides: Option<&[usize]>,
    padding: impl Into<Padding>,
) -> Array<B, T> {
    pool(
        x,
        lax::ReduceOp::Max,
        window_shape,
        strides,
        &padding.into(),
    )
}

/// The minimum over windows (`flax.linen.min_pool`); see [`max_pool`].
///
/// # Panics
///
/// Panics if the window does not fit the input.
#[track_caller]
pub fn min_pool<B: Backend, T: Float>(
    x: &Array<B, T>,
    window_shape: &[usize],
    strides: Option<&[usize]>,
    padding: impl Into<Padding>,
) -> Array<B, T> {
    pool(
        x,
        lax::ReduceOp::Min,
        window_shape,
        strides,
        &padding.into(),
    )
}

/// The average over windows of the spatial dimensions of an input
/// `(*batch, spatial..., features)` (`flax.linen.avg_pool`). With
/// `count_include_pad`, padding counts as zeros; otherwise each window is
/// divided by the number of elements it covers.
///
/// # Examples
///
/// ```
/// use ruxla_core::lax::Padding;
/// use ruxla_core::{Array, Native};
///
/// let x = Array::<Native, f32>::from_vec(vec![1.0, 3.0, 5.0], [1, 3, 1]);
/// let y = ruxla_nn::avg_pool(&x, &[2], None, Padding::Same, false);
/// assert_eq!(y.to_vec(), [2.0, 4.0, 5.0]);
/// let y = ruxla_nn::avg_pool(&x, &[2], None, Padding::Same, true);
/// assert_eq!(y.to_vec(), [2.0, 4.0, 2.5]);
/// ```
///
/// # Panics
///
/// Panics if the window does not fit the input.
#[track_caller]
pub fn avg_pool<B: Backend, T: Float>(
    x: &Array<B, T>,
    window_shape: &[usize],
    strides: Option<&[usize]>,
    padding: impl Into<Padding>,
    count_include_pad: bool,
) -> Array<B, T> {
    let padding = padding.into();
    let y = pool(x, lax::ReduceOp::Sum, window_shape, strides, &padding);
    if count_include_pad {
        let n: usize = window_shape.iter().product();
        return y / float::<B, T>(n as f64);
    }
    // The number of elements of each window, from an array of ones with
    // one feature (and one example, if batched).
    let shape = x.shape();
    let mut div_shape = shape.dims()[..shape.rank() - 1].to_vec();
    div_shape.push(1);
    if div_shape.len() - 2 == window_shape.len() {
        div_shape[0] = 1;
    }
    let ones = jnp::ones::<B, T>(div_shape);
    y / pool(&ones, lax::ReduceOp::Sum, window_shape, strides, &padding)
}

/// Layer normalization over the last dimension, with a learned scale and
/// bias (`flax.linen.LayerNorm`).
///
/// The mean and the variance are computed as Flax's `_compute_stats` does:
/// by default (`use_fast_variance`) as `E[x^2] - E[x]^2`, clipped at zero;
/// otherwise as `E[(x - E[x])^2]`. Then `y = (x - mean) * (rsqrt(var +
/// epsilon) * scale) + bias`, as in Flax's `_normalize`. Statistics are
/// computed in the input type (Flax computes them in `f32` for 16-bit
/// inputs).
///
/// # Examples
///
/// ```
/// use ruxla_core::{Array, Native};
/// use ruxla_nn::LayerNorm;
///
/// let ln = LayerNorm::<Native>::new(None, None);
/// let y = ln.apply(&Array::from_vec(vec![1.0, 3.0], [2])).to_vec();
/// assert!((y[0] + 1.0).abs() < 1e-5 && (y[1] - 1.0).abs() < 1e-5);
/// ```
#[derive(Clone, Debug, Tree)]
pub struct LayerNorm<B: Backend, T: Float = f32> {
    /// `[features]`, if the layer has a scale (`use_scale`).
    pub scale: Option<Array<B, T>>,
    /// `[features]`, if the layer has a bias (`use_bias`).
    pub bias: Option<Array<B, T>>,
    /// Added to the variance (`1e-6` by default, as in Flax).
    #[tree(static)]
    pub epsilon: f64,
    /// Whether the variance is computed as `E[x^2] - E[x]^2` (Flax's
    /// default).
    #[tree(static)]
    pub use_fast_variance: bool,
}

impl<B: Backend, T: Float> LayerNorm<B, T> {
    /// A layer with Flax's defaults (`epsilon = 1e-6`, fast variance).
    pub fn new(scale: Option<Array<B, T>>, bias: Option<Array<B, T>>) -> Self {
        Self {
            scale,
            bias,
            epsilon: 1e-6,
            use_fast_variance: true,
        }
    }

    /// Sets `epsilon`.
    #[must_use]
    pub fn epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Sets whether the variance is computed as `E[x^2] - E[x]^2`.
    #[must_use]
    pub fn use_fast_variance(mut self, fast: bool) -> Self {
        self.use_fast_variance = fast;
        self
    }

    /// Normalizes the last dimension of `x`.
    ///
    /// # Panics
    ///
    /// Panics if `x` is a scalar or its last dimension does not fit the
    /// scale or the bias.
    #[track_caller]
    pub fn apply(&self, x: &Array<B, T>) -> Array<B, T> {
        let rank = x.ndim();
        assert!(rank >= 1, "LayerNorm needs an input of rank 1 or more");
        let axis = rank - 1;
        let last = [axis as i64];
        // `_compute_stats`.
        let mu = jnp::mean(x, last);
        let var = if self.use_fast_variance {
            let mu2 = jnp::mean(x.square(), last);
            jnp::maximum(float::<B, T>(0.0), mu2 - mu.square())
        } else {
            let d = x - jnp::expand_dims(&mu, axis as i64);
            jnp::mean(d.square(), last)
        };
        // `_normalize`.
        let mean = jnp::expand_dims(&mu, axis as i64);
        let var = jnp::expand_dims(&var, axis as i64);
        let mut feature_shape = vec![1; rank];
        feature_shape[axis] = x.shape()[axis];
        let y = x - mean;
        let mut mul = lax::rsqrt(&(var + float::<B, T>(self.epsilon)));
        if let Some(scale) = &self.scale {
            mul = mul * scale.reshape(feature_shape.clone());
        }
        let mut y = y * mul;
        if let Some(bias) = &self.bias {
            y = y + bias.reshape(feature_shape);
        }
        y
    }
}

impl<T: Float> LayerNorm<Native, T> {
    /// Loads `{prefix}/scale` and `{prefix}/bias`, each if there is one,
    /// such as the weights of `params/LayerNorm_0` of a Flax model, with
    /// Flax's default configuration (see [`LayerNorm::new`]).
    ///
    /// # Errors
    ///
    /// Returns an error if a weight has another type or is not a vector.
    pub fn load(weights: &Weights, prefix: &str) -> Result<Self, WeightsError> {
        let vector = |name: String| -> Result<Option<Array<Native, T>>, WeightsError> {
            if !weights.contains(&name) {
                return Ok(None);
            }
            let h = weights.get(&name)?;
            match h.shape().dims() {
                &[n] => Ok(Some(weights.array(&name, &[n])?)),
                _ => Err(WeightsError::Mismatch {
                    name,
                    actual: h.aval().to_string(),
                    expected: String::from("a vector"),
                }),
            }
        };
        let scale = vector(format!("{prefix}/scale"))?;
        let bias = vector(format!("{prefix}/bias"))?;
        Ok(Self::new(scale, bias))
    }
}

/// `max(x, 0)` (`flax.linen.relu`, `jax.nn.relu`).
pub fn relu<B: Backend, T: Float>(x: &Array<B, T>) -> Array<B, T> {
    jnp::maximum(x, T::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruxla_core::{Trace, make_ir};

    /// The traced layer has the equations of Flax's `Dense`: `dot_general`
    /// and `add`, with a reshape of the bias for batched inputs.
    #[test]
    fn traces_like_flax() {
        let layer = Dense::<Native> {
            kernel: Array::from_vec(vec![0.0; 6], [3, 2]),
            bias: Array::from_vec(vec![0.0; 2], [2]),
        };
        let prims = |x: Array<Native, f32>| {
            let ir = make_ir(
                |(l, x): (Dense<Trace>, Array<Trace, f32>)| l.apply(&x),
                &(layer.clone(), x),
            );
            ir.eqns.iter().map(|e| e.prim.name()).collect::<Vec<_>>()
        };
        assert_eq!(
            prims(Array::from_vec(vec![0.0; 3], [3])),
            ["dot_general", "add"]
        );
        assert_eq!(
            prims(Array::from_vec(vec![0.0; 12], [4, 3])),
            ["dot_general", "reshape", "broadcast_in_dim", "add"]
        );
        let relu_ir = make_ir(
            |x: Array<Trace, f32>| relu(&x),
            &Array::<Native, f32>::from_vec(vec![0.0; 2], [2]),
        );
        assert_eq!(relu_ir.eqns.last().unwrap().prim.name(), "max");
    }

    /// `Conv` traces like Flax's (a convolution and the bias), and pooling
    /// like `reduce_window`.
    #[test]
    fn conv_and_pooling_trace_like_flax() {
        let conv = Conv::<Native>::new(
            Array::from_vec(vec![0.0; 18], [3, 3, 2, 1]),
            Some(Array::from_vec(vec![0.0], [1])),
        );
        let x = Array::<Native, f32>::from_vec(vec![0.0; 32], [1, 4, 4, 2]);
        let ir = make_ir(
            |(l, x): (Conv<Trace>, Array<Trace, f32>)| {
                max_pool(&l.apply(&x), &[2, 2], Some(&[2, 2]), Padding::Valid)
            },
            &(conv, x),
        );
        let prims: Vec<&str> = ir.eqns.iter().map(|e| e.prim.name()).collect();
        assert_eq!(
            prims,
            [
                "conv_general_dilated",
                "reshape",
                "broadcast_in_dim",
                "add",
                "reduce_window_max"
            ]
        );
    }
}
