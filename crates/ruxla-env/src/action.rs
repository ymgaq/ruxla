//! Actions: discrete ([`I32`]), several discrete components
//! (`Array<B, i32>`), or continuous (`Array<B, f32>` in a box), and their
//! spaces (gymnax's `action_space`); and the choice of a legal action from a
//! mask, for tests and benchmarks.

use ruxla_core::{Array, Backend, I32};

/// The most joint actions that a legal action mask covers (see
/// [`ActionSpace::mask_len`]).
pub const MAX_MASK_ACTIONS: usize = 1 << 20;

/// The actions of an environment (gymnax's `action_space`).
#[derive(Clone, Debug, PartialEq)]
pub enum ActionSpace {
    /// Integers `0..n` (`I32`).
    Discrete(usize),
    /// Arrays of `i32` of shape `[nvec.len()]`, component `k` in
    /// `0..nvec[k]` (Jumanji's `MultiDiscreteArray`).
    MultiDiscrete(Vec<usize>),
    /// Arrays of `f32` of `shape`, each element between `low` and `high`
    /// (one bound per element, in row-major order).
    Box {
        /// The lower bounds.
        low: Vec<f32>,
        /// The upper bounds.
        high: Vec<f32>,
        /// The shape of an action.
        shape: Vec<usize>,
    },
}

impl ActionSpace {
    /// A box with the same bounds for every element.
    pub fn uniform_box(low: f32, high: f32, shape: &[usize]) -> Self {
        let n = shape.iter().product();
        ActionSpace::Box {
            low: vec![low; n],
            high: vec![high; n],
            shape: shape.to_vec(),
        }
    }

    /// The number of discrete actions (0 for a box).
    pub fn num_actions(&self) -> usize {
        match self {
            ActionSpace::Discrete(n) => *n,
            ActionSpace::MultiDiscrete(_) | ActionSpace::Box { .. } => 0,
        }
    }

    /// The number of joint discrete actions (the size of a legal action
    /// mask): `n`, or the product of `nvec`; 0 for a box.
    pub fn num_joint_actions(&self) -> usize {
        match self {
            ActionSpace::Discrete(n) => *n,
            ActionSpace::MultiDiscrete(nvec) => nvec.iter().product(),
            ActionSpace::Box { .. } => 0,
        }
    }

    /// The size of a legal action mask: the number of joint actions, or 0
    /// when there are more than [`MAX_MASK_ACTIONS`] (an environment with
    /// that many joint actions, such as Jumanji's JobShop with 21^10, has no
    /// mask: [`crate::Environment::legal_action_mask`] gives `None`).
    ///
    /// # Examples
    ///
    /// ```
    /// use ruxla_env::ActionSpace;
    ///
    /// assert_eq!(ActionSpace::MultiDiscrete(vec![40, 20]).mask_len(), 800);
    /// assert_eq!(ActionSpace::MultiDiscrete(vec![21; 10]).mask_len(), 0);
    /// ```
    pub fn mask_len(&self) -> usize {
        let n = match self {
            ActionSpace::Discrete(n) => Some(*n),
            ActionSpace::MultiDiscrete(nvec) => {
                nvec.iter().try_fold(1usize, |a, &n| a.checked_mul(n))
            }
            ActionSpace::Box { .. } => Some(0),
        };
        n.filter(|&n| n <= MAX_MASK_ACTIONS).unwrap_or(0)
    }

    /// The number of elements of an action in a flat buffer (1 for a
    /// discrete action).
    pub fn flat_len(&self) -> usize {
        match self {
            ActionSpace::Discrete(_) => 1,
            ActionSpace::MultiDiscrete(nvec) => nvec.len(),
            ActionSpace::Box { shape, .. } => shape.iter().product(),
        }
    }
}

/// The actions of a batch of environments in a flat buffer: one integer
/// per environment, or [`ActionSpace::flat_len`] floats per environment.
#[derive(Clone, Copy, Debug)]
pub enum Actions<'a> {
    /// Discrete actions.
    Discrete(&'a [i32]),
    /// Actions of several discrete components, `dim` each.
    MultiDiscrete {
        /// The components, environment after environment.
        data: &'a [i32],
        /// The components of one action.
        dim: usize,
    },
    /// Continuous actions, `dim` elements each.
    Continuous {
        /// The elements, environment after environment.
        data: &'a [f32],
        /// The elements of one action.
        dim: usize,
    },
}

impl Actions<'_> {
    /// The number of actions.
    pub fn len(&self) -> usize {
        match self {
            Actions::Discrete(a) => a.len(),
            Actions::MultiDiscrete { data, dim } => data.len() / (*dim).max(1),
            Actions::Continuous { data, dim } => data.len() / (*dim).max(1),
        }
    }

    /// Whether there are no actions.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A type of actions ([`crate::Environment::Action`]).
pub trait ActionValue<B: Backend>: Sized {
    /// Action `i` of a fixed pseudo-random sequence in `space`, for tests
    /// and benchmarks.
    fn pattern(space: &ActionSpace, i: u64) -> Self;

    /// The action of environment `i` in a flat buffer.
    ///
    /// # Panics
    ///
    /// Panics if the buffer has the other kind of actions.
    fn from_flat(actions: Actions<'_>, i: usize) -> Self;

    /// The joint action `index` (see [`choose_legal`]): the index itself,
    /// or its components in row-major order of `nvec`.
    ///
    /// # Panics
    ///
    /// Panics for continuous actions.
    fn from_joint(space: &ActionSpace, index: usize) -> Self;
}

/// The joint action that tests and benchmarks take where the environment
/// gives a legal action mask (row-major over the joint actions): the
/// [`pattern_discrete`]`(i, count)`-th legal one (0 if none is legal), the
/// same in every implementation.
pub fn choose_legal(mask: &[bool], i: u64) -> usize {
    let count = mask.iter().filter(|&&m| m).count();
    if count == 0 {
        return 0;
    }
    let k = pattern_discrete(i, count) as usize;
    mask.iter()
        .enumerate()
        .filter(|(_, m)| **m)
        .nth(k)
        .map_or(0, |(j, _)| j)
}

/// The components of joint action `index` over `nvec` (row-major).
pub fn unravel_joint(index: usize, nvec: &[usize], out: &mut [i32]) {
    let mut rest = index;
    for k in (0..nvec.len()).rev() {
        out[k] = (rest % nvec[k].max(1)) as i32;
        rest /= nvec[k].max(1);
    }
}

/// The `i`th of the pseudo-random sequence of discrete actions in `0..n`.
pub fn pattern_discrete(i: u64, n: usize) -> i32 {
    (i.wrapping_mul(2_654_435_761) % n.max(1) as u64) as i32
}

/// Element `k` of the `i`th of the pseudo-random sequence of continuous
/// actions between `low` and `high`.
pub fn pattern_continuous(i: u64, k: usize, low: f32, high: f32) -> f32 {
    let h = i
        .wrapping_mul(2_654_435_761)
        .wrapping_add(k as u64 * 40_503)
        % 1001;
    low + (high - low) * (h as f32 / 1000.0)
}

impl<B: Backend> ActionValue<B> for I32<B> {
    fn pattern(space: &ActionSpace, i: u64) -> Self {
        I32::new(pattern_discrete(i, space.num_actions()))
    }

    #[inline]
    fn from_flat(actions: Actions<'_>, i: usize) -> Self {
        match actions {
            Actions::Discrete(a) => I32::new(a[i]),
            _ => panic!("discrete actions expected"),
        }
    }

    fn from_joint(_: &ActionSpace, index: usize) -> Self {
        I32::new(index as i32)
    }
}

impl<B: Backend> ActionValue<B> for Array<B, i32> {
    fn pattern(space: &ActionSpace, i: u64) -> Self {
        let ActionSpace::MultiDiscrete(nvec) = space else {
            panic!("multi-discrete actions expected");
        };
        let v: Vec<i32> = nvec
            .iter()
            .enumerate()
            .map(|(k, &n)| pattern_discrete(i.wrapping_add(k as u64 * 40_503), n))
            .collect();
        Array::from_vec(v, [nvec.len()])
    }

    #[inline]
    fn from_flat(actions: Actions<'_>, i: usize) -> Self {
        match actions {
            Actions::MultiDiscrete { data, dim } => {
                Array::from_slice(&data[i * dim..(i + 1) * dim], [dim])
            }
            _ => panic!("multi-discrete actions expected"),
        }
    }

    fn from_joint(space: &ActionSpace, index: usize) -> Self {
        let ActionSpace::MultiDiscrete(nvec) = space else {
            panic!("multi-discrete actions expected");
        };
        let mut v = vec![0i32; nvec.len()];
        unravel_joint(index, nvec, &mut v);
        Array::from_vec(v, [nvec.len()])
    }
}

impl<B: Backend> ActionValue<B> for Array<B, f32> {
    fn pattern(space: &ActionSpace, i: u64) -> Self {
        let ActionSpace::Box { low, high, shape } = space else {
            panic!("a box of actions expected");
        };
        let n = low.len();
        let element = |k: usize| pattern_continuous(i, k, low[k], high[k]);
        if n <= 8 {
            // `from_slice` copies a small array without allocating, so that
            // benchmarks do not time an allocation for every action.
            let mut v = [0.0; 8];
            for (k, e) in v.iter_mut().take(n).enumerate() {
                *e = element(k);
            }
            Array::from_slice(&v[..n], shape.as_slice())
        } else {
            Array::from_vec((0..n).map(element).collect(), shape.as_slice())
        }
    }

    #[inline]
    fn from_flat(actions: Actions<'_>, i: usize) -> Self {
        match actions {
            Actions::Continuous { data, dim } => {
                Array::from_slice(&data[i * dim..(i + 1) * dim], [dim])
            }
            _ => panic!("continuous actions expected"),
        }
    }

    fn from_joint(_: &ActionSpace, _: usize) -> Self {
        panic!("continuous actions have no joint index")
    }
}
