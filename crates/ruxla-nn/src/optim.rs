//! Optimizers with the computations of Optax's: gradient transformations that
//! are chained, applied to the gradient, and whose result is added to the
//! parameters.
//!
//! The transformations are generic over the backend, so a training step runs
//! natively or is traced (and compiled with XLA, inside `jit`). They follow
//! the operations of Optax 0.2, so that with the same inputs they compute
//! the same values.

use ruxla_core::{Array, Backend, Float, I32, Scalar, Tree, jnp, lax, leaves_as, unflatten_arrays};
use ruxla_ir::Value;

/// A constant of type `T`.
fn constant<B: Backend, T: Float>(v: f64) -> Scalar<B, T> {
    Scalar::from(T::from_value(Value::Float(v)))
}

/// `count + 1`, staying at the maximum instead of overflowing
/// (`optax.safe_increment`).
fn safe_increment<B: Backend>(count: I32<B>) -> I32<B> {
    lax::select(count.lt(i32::MAX), count + 1, I32::new(i32::MAX))
}

/// A transformation of updates (`optax.GradientTransformation`), applied
/// to the leaves of the parameters, all of type `T`.
pub trait GradientTransformation {
    /// The state, for leaves of type `T` on backend `B`.
    type State<B: Backend, T: Float>: Tree<B> + Clone;

    /// The initial state for parameters with the leaves `params`.
    fn init<B: Backend, T: Float>(&self, params: &[Array<B, T>]) -> Self::State<B, T>;

    /// Transforms the updates (one per leaf of the parameters) and returns
    /// the new state.
    fn update<B: Backend, T: Float>(
        &self,
        updates: Vec<Array<B, T>>,
        state: Self::State<B, T>,
    ) -> (Vec<Array<B, T>>, Self::State<B, T>);

    /// The initial state for the parameters `params` (any pytree whose
    /// leaves are of type `T`).
    ///
    /// # Panics
    ///
    /// Panics if a leaf has another type.
    fn init_tree<B: Backend, T: Float, P: Tree<B>>(&self, params: &P) -> Self::State<B, T> {
        self.init(&leaves_as::<B, T, P>(params))
    }

    /// Transforms the gradient `grads` (a pytree like the parameters) and
    /// returns the updates, to add to the parameters with
    /// [`apply_updates`], and the new state.
    ///
    /// # Panics
    ///
    /// Panics if a leaf has another type.
    fn update_tree<B: Backend, T: Float, P: Tree<B>>(
        &self,
        grads: &P,
        state: Self::State<B, T>,
    ) -> (P, Self::State<B, T>) {
        let (u, s) = self.update(leaves_as::<B, T, P>(grads), state);
        (unflatten_arrays(grads, u), s)
    }
}

/// `params + updates` for each leaf (`optax.apply_updates`).
///
/// # Panics
///
/// Panics if the pytrees differ in structure or a leaf is not of type `T`.
pub fn apply_updates<B: Backend, T: Float, P: Tree<B>>(params: &P, updates: &P) -> P {
    let p = leaves_as::<B, T, P>(params);
    let u = leaves_as::<B, T, P>(updates);
    assert_eq!(
        p.len(),
        u.len(),
        "the updates must have the structure of the parameters"
    );
    unflatten_arrays(params, p.into_iter().zip(u).map(|(p, u)| p + u).collect())
}

/// Two transformations applied one after the other (`optax.chain`).
#[derive(Clone, Debug)]
pub struct Chain<A, C>(pub A, pub C);

/// Applies `a`, then `c` (`optax.chain(a, c)`).
pub fn chain<A: GradientTransformation, C: GradientTransformation>(a: A, c: C) -> Chain<A, C> {
    Chain(a, c)
}

impl<A: GradientTransformation, C: GradientTransformation> GradientTransformation for Chain<A, C> {
    type State<B: Backend, T: Float> = (A::State<B, T>, C::State<B, T>);

    fn init<B: Backend, T: Float>(&self, params: &[Array<B, T>]) -> Self::State<B, T> {
        (self.0.init(params), self.1.init(params))
    }

    fn update<B: Backend, T: Float>(
        &self,
        updates: Vec<Array<B, T>>,
        (s0, s1): Self::State<B, T>,
    ) -> (Vec<Array<B, T>>, Self::State<B, T>) {
        let (u, s0) = self.0.update(updates, s0);
        let (u, s1) = self.1.update(u, s1);
        (u, (s0, s1))
    }
}

/// Multiplies the updates by a constant (`optax.scale`).
#[derive(Clone, Copy, Debug)]
pub struct Scale(pub f64);

impl GradientTransformation for Scale {
    type State<B: Backend, T: Float> = ();

    fn init<B: Backend, T: Float>(&self, _: &[Array<B, T>]) {}

    fn update<B: Backend, T: Float>(
        &self,
        updates: Vec<Array<B, T>>,
        (): (),
    ) -> (Vec<Array<B, T>>, ()) {
        let s = constant::<B, T>(self.0);
        (updates.into_iter().map(|u| s * u).collect(), ())
    }
}

/// A learning rate that depends on the number of updates so far
/// (`optax.Schedule`).
pub trait Schedule {
    /// The learning rate at update `count` (counted from 0).
    fn at<B: Backend, T: Float>(&self, count: I32<B>) -> Scalar<B, T>;
}

/// `init` decreasing (or increasing) linearly to `end` over
/// `transition_steps` updates, then constant (`optax.linear_schedule`).
#[derive(Clone, Copy, Debug)]
pub struct LinearSchedule {
    /// The initial value.
    pub init: f64,
    /// The final value.
    pub end: f64,
    /// The number of updates over which the value changes.
    pub transition_steps: i32,
}

/// See [`LinearSchedule`].
pub fn linear_schedule(init: f64, end: f64, transition_steps: i32) -> LinearSchedule {
    LinearSchedule {
        init,
        end,
        transition_steps,
    }
}

impl Schedule for LinearSchedule {
    fn at<B: Backend, T: Float>(&self, count: I32<B>) -> Scalar<B, T> {
        if self.transition_steps <= 0 {
            return constant(self.init);
        }
        // `optax.polynomial_schedule` with power 1.
        let c = count.max(0).min(self.transition_steps);
        let frac = constant::<B, T>(1.0)
            - c.cast::<T>() / constant::<B, T>(f64::from(self.transition_steps));
        constant::<B, T>(self.init - self.end) * frac + constant::<B, T>(self.end)
    }
}

/// Multiplies the updates by minus the learning rate of the schedule
/// (`optax.scale_by_learning_rate` with a schedule).
#[derive(Clone, Debug)]
pub struct ScaleBySchedule<S>(pub S);

impl<S: Schedule> GradientTransformation for ScaleBySchedule<S> {
    type State<B: Backend, T: Float> = I32<B>;

    fn init<B: Backend, T: Float>(&self, _: &[Array<B, T>]) -> I32<B> {
        I32::new(0)
    }

    fn update<B: Backend, T: Float>(
        &self,
        updates: Vec<Array<B, T>>,
        count: I32<B>,
    ) -> (Vec<Array<B, T>>, I32<B>) {
        let step = constant::<B, T>(-1.0) * self.0.at::<B, T>(count);
        (
            updates.into_iter().map(|u| step * u).collect(),
            safe_increment(count),
        )
    }
}

/// The state of [`ScaleByAdam`] (`optax.ScaleByAdamState`).
#[derive(Clone, Debug, Tree)]
pub struct AdamState<B: Backend, T: Float> {
    /// The number of updates.
    pub count: I32<B>,
    /// The first moments.
    pub mu: Vec<Array<B, T>>,
    /// The second moments.
    pub nu: Vec<Array<B, T>>,
}

/// Adam's rescaling of the updates (`optax.scale_by_adam`).
#[derive(Clone, Copy, Debug)]
pub struct ScaleByAdam {
    /// The decay of the first moments.
    pub b1: f64,
    /// The decay of the second moments.
    pub b2: f64,
    /// Added to the denominator.
    pub eps: f64,
    /// Added to the second moments inside the square root.
    pub eps_root: f64,
}

impl Default for ScaleByAdam {
    fn default() -> Self {
        Self {
            b1: 0.9,
            b2: 0.999,
            eps: 1e-8,
            eps_root: 0.0,
        }
    }
}

impl GradientTransformation for ScaleByAdam {
    type State<B: Backend, T: Float> = AdamState<B, T>;

    fn init<B: Backend, T: Float>(&self, params: &[Array<B, T>]) -> AdamState<B, T> {
        let zeros: Vec<Array<B, T>> = params
            .iter()
            .map(|p| jnp::zeros::<B, T>(p.shape()))
            .collect();
        AdamState {
            count: I32::new(0),
            mu: zeros.clone(),
            nu: zeros,
        }
    }

    fn update<B: Backend, T: Float>(
        &self,
        updates: Vec<Array<B, T>>,
        state: AdamState<B, T>,
    ) -> (Vec<Array<B, T>>, AdamState<B, T>) {
        let c = constant::<B, T>;
        let (b1, b2) = (c(self.b1), c(self.b2));
        // `optax.tree.update_moment` and `update_moment_per_elem_norm`.
        let mu: Vec<Array<B, T>> = updates
            .iter()
            .zip(&state.mu)
            .map(|(g, m)| c(1.0 - self.b1) * g + b1 * m)
            .collect();
        let nu: Vec<Array<B, T>> = updates
            .iter()
            .zip(&state.nu)
            .map(|(g, v)| c(1.0 - self.b2) * g.integer_pow(2) + b2 * v)
            .collect();
        let count = safe_increment(state.count);
        // `optax.tree.bias_correction`: `t / (1 - decay ** count)`, where
        // XLA computes the power in floating point.
        let n = count.cast::<T>();
        let bc1 = c(1.0) - b1.pow(n);
        let bc2 = c(1.0) - b2.pow(n);
        let out = mu
            .iter()
            .zip(&nu)
            .map(|(m, v)| {
                let m_hat = m / bc1;
                let v_hat = v / bc2;
                m_hat / (jnp::sqrt(&(v_hat + c(self.eps_root))) + c(self.eps))
            })
            .collect();
        (out, AdamState { count, mu, nu })
    }
}

/// Scales the updates so that their global norm is at most `max_norm`
/// (`optax.clip_by_global_norm`).
#[derive(Clone, Copy, Debug)]
pub struct ClipByGlobalNorm(pub f64);

/// See [`ClipByGlobalNorm`].
pub fn clip_by_global_norm(max_norm: f64) -> ClipByGlobalNorm {
    ClipByGlobalNorm(max_norm)
}

/// The L2 norm of all the leaves together (`optax.tree.norm`).
pub fn global_norm<B: Backend, T: Float>(leaves: &[Array<B, T>]) -> Scalar<B, T> {
    let mut sq = constant::<B, T>(0.0);
    for l in leaves {
        sq = sq + jnp::sum(l.integer_pow(2), jnp::ALL).to_scalar();
    }
    sq.sqrt()
}

impl GradientTransformation for ClipByGlobalNorm {
    type State<B: Backend, T: Float> = ();

    fn init<B: Backend, T: Float>(&self, _: &[Array<B, T>]) {}

    fn update<B: Backend, T: Float>(
        &self,
        updates: Vec<Array<B, T>>,
        (): (),
    ) -> (Vec<Array<B, T>>, ()) {
        let norm = global_norm(&updates);
        let max = constant::<B, T>(self.0);
        let trigger = norm.lt(max);
        let out = updates
            .into_iter()
            .map(|t| {
                let clipped = t.clone() / norm * max;
                jnp::where_(trigger, t, clipped)
            })
            .collect();
        (out, ())
    }
}

/// Stochastic gradient descent with a constant learning rate (`optax.sgd`
/// without momentum).
pub fn sgd(learning_rate: f64) -> Scale {
    Scale(-learning_rate)
}

/// Adam with a constant learning rate (`optax.adam`); set the other
/// hyperparameters on the result's first part.
///
/// # Examples
///
/// ```
/// use ruxla_core::{Array, Native};
/// use ruxla_nn::optim::{GradientTransformation, adam, apply_updates};
///
/// let params = (Array::<Native, f32>::from_vec(vec![1.0, 2.0], [2]),);
/// let opt = adam(0.1);
/// let state = opt.init_tree::<Native, f32, _>(&params);
/// let grads = (Array::<Native, f32>::from_vec(vec![0.5, -0.5], [2]),);
/// let (updates, _state) = opt.update_tree(&grads, state);
/// let params = apply_updates::<Native, f32, _>(&params, &updates);
/// // The first step of Adam moves each parameter by about the learning
/// // rate; the values are those of Optax.
/// assert_eq!(params.0.to_vec(), [0.9000007, 2.0999994]);
/// ```
pub fn adam(learning_rate: f64) -> Chain<ScaleByAdam, Scale> {
    Chain(ScaleByAdam::default(), Scale(-learning_rate))
}

/// Adam with a learning rate schedule (`optax.adam` with a schedule).
pub fn adam_with_schedule<S: Schedule>(schedule: S) -> Chain<ScaleByAdam, ScaleBySchedule<S>> {
    Chain(ScaleByAdam::default(), ScaleBySchedule(schedule))
}
