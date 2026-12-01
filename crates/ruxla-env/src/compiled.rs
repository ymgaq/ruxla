//! Environments compiled ahead of time to Rust: [`generate`] traces an
//! environment's `reset` and `step` (with the automatic reset), optimizes the
//! IR, and writes a Rust module whose functions work on fixed-size arrays; a
//! build script includes the module, and `rustc` compiles it like handwritten
//! code. The module implements
//! [`CompiledEnv`].

use std::fmt::Write;

use ruxla_codegen::{Options, emit::elem_ty};
use ruxla_core::random::Key;
use ruxla_core::{Native, Trace, leaves, make_ir, random};
use ruxla_ir::{AVal, Function, HostArray};

use crate::{ActionSpace, ActionValue, Actions, Environment};

/// One step of a compiled environment (the fields of [`crate::Step`]).
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledStep<O, S> {
    /// The next observation: after a reset if the episode ended.
    pub obs: O,
    /// The next state: a fresh one if the episode ended.
    pub state: S,
    /// The reward of the step.
    pub reward: f32,
    /// Whether the episode ended in a terminal state.
    pub terminated: bool,
    /// Whether the episode reached its time limit.
    pub truncated: bool,
    /// The observation reached by the step, before any reset.
    pub final_observation: O,
    /// 0 if the step reached a terminal state, 1 otherwise.
    pub discount: f32,
}

/// The scalars of a step of [`CompiledEnv::step_in_place`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepInfo {
    /// The reward of the step.
    pub reward: f32,
    /// Whether the episode ended in a terminal state.
    pub terminated: bool,
    /// Whether the episode reached its time limit.
    pub truncated: bool,
    /// 0 if the step reached a terminal state, 1 otherwise.
    pub discount: f32,
}

/// A computation on a compiled environment, called with the environment's
/// type (by `ruxla_env_jax::visit` for an environment chosen by name).
pub trait Visitor {
    /// The result.
    type Output;
    /// Runs on the environment of `module` (a generated `Env`, a unit
    /// struct that can be copied and kept, as `CompiledVecEnv::new` keeps
    /// it).
    fn visit<E: CompiledEnv + Clone + 'static>(&mut self, module: &str, env: &E) -> Self::Output;
}

/// An environment compiled by [`generate`]: `reset` and `step` (with the
/// automatic reset of [`Environment::step`]) with the parameters fixed at
/// generation, on states of fixed-size arrays. Keys are the two words of a
/// JAX key (see [`key`] and [`split_key`]).
pub trait CompiledEnv: Send + Sync {
    /// The state: a tuple struct of the state's leaves.
    type State: Clone + Send + Sync + std::fmt::Debug;
    /// The observation: a tuple struct of the observation's leaves.
    type Obs: Clone + Send + Sync + std::fmt::Debug;
    /// An action: `i32` (discrete), `f32` (one element), or `[f32; N]`.
    type Action: CompiledAction;

    /// The environment's name ([`Environment::name`]).
    fn name(&self) -> &'static str;
    /// The actions ([`Environment::action_space`]).
    fn action_space(&self) -> ActionSpace;
    /// The number of discrete actions (0 for continuous actions).
    fn num_actions(&self) -> usize {
        self.action_space().num_actions()
    }
    /// The number of elements of an observation.
    fn obs_len(&self) -> usize;
    /// A new episode.
    fn reset(&self, key: [u32; 2]) -> (Self::Obs, Self::State);
    /// One step, with the automatic reset.
    fn step(
        &self,
        key: [u32; 2],
        state: &Self::State,
        action: Self::Action,
    ) -> CompiledStep<Self::Obs, Self::State>;
    /// One step, with the automatic reset, in place: the state is updated
    /// and the observation written to `obs` (without the final
    /// observation, which [`CompiledEnv::step`] also gives).
    fn step_in_place(
        &self,
        key: [u32; 2],
        state: &mut Self::State,
        action: Self::Action,
        obs: &mut Self::Obs,
    ) -> StepInfo;
    /// [`CompiledEnv::step_in_place`] that also writes the observation
    /// reached by the step, before any reset, to `final_obs`.
    fn step_in_place_with_final(
        &self,
        key: [u32; 2],
        state: &mut Self::State,
        action: Self::Action,
        obs: &mut Self::Obs,
        final_obs: &mut Self::Obs,
    ) -> StepInfo;
    /// The shape of an observation (of its only leaf, or `[obs_len]` for
    /// several leaves).
    fn obs_shape(&self) -> Vec<usize>;
    /// Writes the legal action mask of `state` (over the joint actions,
    /// [`Environment::legal_action_mask`]) to `out` and returns `true`, or
    /// returns `false` if the environment has none.
    fn legal_action_mask(&self, state: &Self::State, out: &mut [bool]) -> bool {
        let _ = (state, out);
        false
    }
    /// Writes the observation's elements (converted to `f32`) to `out`.
    fn obs_into(&self, obs: &Self::Obs, out: &mut [f32]);
    /// The leaves of a state (those of the environment's state pytree).
    fn state_leaves(&self, state: &Self::State) -> Vec<HostArray>;
    /// The leaves of an observation.
    fn obs_leaves(&self, obs: &Self::Obs) -> Vec<HostArray>;
    /// A state from its leaves.
    fn state_from_leaves(&self, leaves: &[HostArray]) -> Self::State;
}

/// An action of a compiled environment.
pub trait CompiledAction: Copy + Send + Sync + std::fmt::Debug {
    /// Action `i` of the fixed pseudo-random sequence of
    /// [`ActionValue::pattern`].
    fn pattern(space: &ActionSpace, i: u64) -> Self;
    /// The action of environment `i` in a flat buffer.
    fn from_flat(actions: Actions<'_>, i: usize) -> Self;
    /// The joint action `index` ([`ActionValue::from_joint`]).
    fn from_joint(space: &ActionSpace, index: usize) -> Self;
}

impl CompiledAction for i32 {
    fn pattern(space: &ActionSpace, i: u64) -> Self {
        match space {
            ActionSpace::MultiDiscrete(nvec) => crate::pattern_discrete(i, nvec[0]),
            _ => crate::pattern_discrete(i, space.num_actions()),
        }
    }
    #[inline]
    fn from_flat(actions: Actions<'_>, i: usize) -> Self {
        match actions {
            Actions::Discrete(a) | Actions::MultiDiscrete { data: a, .. } => a[i],
            Actions::Continuous { .. } => panic!("discrete actions expected"),
        }
    }
    fn from_joint(_: &ActionSpace, index: usize) -> Self {
        index as i32
    }
}

impl<const N: usize> CompiledAction for [i32; N] {
    fn pattern(space: &ActionSpace, i: u64) -> Self {
        let ActionSpace::MultiDiscrete(nvec) = space else {
            panic!("multi-discrete actions expected");
        };
        std::array::from_fn(|k| crate::pattern_discrete(i.wrapping_add(k as u64 * 40_503), nvec[k]))
    }
    #[inline]
    fn from_flat(actions: Actions<'_>, i: usize) -> Self {
        match actions {
            Actions::MultiDiscrete { data, .. } => {
                data[i * N..(i + 1) * N].try_into().expect("N components")
            }
            _ => panic!("multi-discrete actions expected"),
        }
    }
    fn from_joint(space: &ActionSpace, index: usize) -> Self {
        let ActionSpace::MultiDiscrete(nvec) = space else {
            panic!("multi-discrete actions expected");
        };
        let mut out = [0i32; N];
        crate::unravel_joint(index, nvec, &mut out);
        out
    }
}

impl CompiledAction for f32 {
    fn pattern(space: &ActionSpace, i: u64) -> Self {
        let ActionSpace::Box { low, high, .. } = space else {
            panic!("a box of actions expected");
        };
        crate::pattern_continuous(i, 0, low[0], high[0])
    }
    #[inline]
    fn from_flat(actions: Actions<'_>, i: usize) -> Self {
        match actions {
            Actions::Continuous { data, .. } => data[i],
            _ => panic!("continuous actions expected"),
        }
    }
    fn from_joint(_: &ActionSpace, _: usize) -> Self {
        panic!("continuous actions have no joint index")
    }
}

impl<const N: usize> CompiledAction for [f32; N] {
    fn pattern(space: &ActionSpace, i: u64) -> Self {
        let ActionSpace::Box { low, high, .. } = space else {
            panic!("a box of actions expected");
        };
        std::array::from_fn(|k| crate::pattern_continuous(i, k, low[k], high[k]))
    }
    #[inline]
    fn from_flat(actions: Actions<'_>, i: usize) -> Self {
        match actions {
            Actions::Continuous { data, .. } => {
                data[i * N..(i + 1) * N].try_into().expect("N elements")
            }
            _ => panic!("continuous actions expected"),
        }
    }
    fn from_joint(_: &ActionSpace, _: usize) -> Self {
        panic!("continuous actions have no joint index")
    }
}

/// The key of `jax.random.key(seed)` (as [`random::key`]).
pub fn key(seed: i64) -> [u32; 2] {
    if i32::try_from(seed).is_ok() {
        [0, seed as u32]
    } else {
        [(seed >> 32) as u32, seed as u32]
    }
}

/// `jax.random.split(key)`, unpacked (as [`random::split2`]).
///
/// # Examples
///
/// ```
/// use ruxla_core::{Native, random};
/// use ruxla_env::compiled::{key, split_key};
///
/// let (a, b) = random::split2(&random::key::<Native>(3));
/// let words = |k: &ruxla_core::Key<Native>| k.data().to_vec();
/// let (c, d) = split_key(key(3));
/// assert_eq!((words(&a), words(&b)), (c.to_vec(), d.to_vec()));
/// ```
#[inline]
pub fn split_key(key: [u32; 2]) -> ([u32; 2], [u32; 2]) {
    let (a0, b0) = ruxla_kernels::random::threefry2x32(key[0], key[1], 0, 0);
    let (a1, b1) = ruxla_kernels::random::threefry2x32(key[0], key[1], 0, 1);
    ([a0, b0], [a1, b1])
}

fn size(a: &AVal) -> usize {
    a.shape.size()
}

fn rust_ty(a: &AVal) -> Result<String, ruxla_codegen::Error> {
    let t = elem_ty(a.dtype)?;
    Ok(if size(a) == 1 {
        t.to_string()
    } else {
        format!("[{t}; {}]", size(a))
    })
}

/// Generates the Rust module `module` of `env` compiled ahead of time with
/// its default parameters: a unit struct `Env` that implements
/// [`CompiledEnv`], with `State` and `Obs` structs. The code refers to the
/// crates `ruxla_env`, `ruxla_codegen`, and `ruxla_ir`.
///
/// # Errors
///
/// Returns an error if the environment uses element types or operations
/// that cannot be generated.
pub fn generate<E: Environment>(
    env: &E,
    module: &str,
    options: &Options,
) -> Result<String, ruxla_codegen::Error> {
    let params = env.default_params::<Native>();
    let key0 = random::key::<Native>(0);
    let (obs, state) = env.reset(key0.clone(), &params);
    let space = env.action_space();
    let action0 = <E::Action<Native> as ActionValue<Native>>::pattern(&space, 0);
    let reset: Function = make_ir(
        |k: Key<Trace>| env.reset(k, &env.default_params::<Trace>()),
        &key0,
    );
    let step: Function = make_ir(
        |(k, s, a): (Key<Trace>, E::State<Trace>, E::Action<Trace>)| {
            let st = env.step(k, &s, a, &env.default_params::<Trace>());
            (
                st.obs,
                st.state,
                st.reward,
                st.terminated,
                st.truncated,
                st.final_observation,
                st.discount,
            )
        },
        &(key0, state.clone(), action0),
    );
    let legal_action_mask = env.legal_action_mask(&state).map(|_| {
        make_ir(
            |s: E::State<Trace>| env.legal_action_mask(&s).expect("a legal action mask"),
            &state,
        )
    });
    let functions = EnvFunctions {
        name: env.name().to_string(),
        action_space: space,
        num_obs: leaves(&obs).len(),
        reset,
        step,
        legal_action_mask,
    };
    generate_from_functions(&functions, module, options)
}

/// The functions of an environment, from which [`generate_from_functions`]
/// generates a [`CompiledEnv`]: traced from an [`Environment`] (as
/// [`generate`] does) or imported from JAX (`ruxla-import`, [`crate::jax_env`]).
/// The parameters are fixed (constants of the
/// functions); keys are `u32[2]`, and states and observations are tuples of
/// leaves.
#[derive(Clone, Debug)]
pub struct EnvFunctions {
    /// The environment's name.
    pub name: String,
    /// The actions.
    pub action_space: ActionSpace,
    /// The number of leaves of an observation.
    pub num_obs: usize,
    /// `reset(key) -> (obs..., state...)`.
    pub reset: Function,
    /// The step with the automatic reset: `step(key, state..., action) ->
    /// (obs..., state..., reward: f32, terminated: bool, truncated: bool,
    /// final_obs..., discount: f32)`.
    pub step: Function,
    /// `legal_action_mask(state...) -> bool[n]` over the joint actions, if
    /// the environment has one.
    pub legal_action_mask: Option<Function>,
}

/// Generates the Rust module `module` of an environment given by its
/// functions, as [`generate`] does for an [`Environment`].
///
/// # Errors
///
/// Returns an error if the functions do not have the form of
/// [`EnvFunctions`], or use element types or operations that cannot be
/// generated.
pub fn generate_from_functions(
    functions: &EnvFunctions,
    module: &str,
    options: &Options,
) -> Result<String, ruxla_codegen::Error> {
    let EnvFunctions {
        name,
        action_space: space,
        num_obs: no,
        reset: reset_ir,
        step: step_ir,
        legal_action_mask,
    } = functions;
    let no = *no;
    let bad = |m: String| ruxla_codegen::Error(format!("{name}: {m}"));
    let reset_out = reset_ir.out_avals();
    if reset_out.len() < no {
        return Err(bad(format!("reset gives {} outputs", reset_out.len())));
    }
    let obs_avals = reset_out[..no].to_vec();
    let state_avals = reset_out[no..].to_vec();
    let ns = state_avals.len();
    let step_in = step_ir.in_avals();
    if step_in.len() != ns + 2 || step_in[1..=ns] != state_avals[..] {
        return Err(bad(String::from(
            "step's inputs are not (key, state..., action)",
        )));
    }
    let action_aval = step_in[ns + 1].clone();
    let step_out = step_ir.out_avals();
    if step_out.len() != 2 * no + ns + 4
        || step_out[..no] != obs_avals[..]
        || step_out[no..no + ns] != state_avals[..]
    {
        return Err(bad(String::from(
            "step's outputs are not (obs..., state..., reward, terminated, truncated, final_obs..., discount)",
        )));
    }
    let action_ty = rust_ty(&action_aval)?;
    let action_arg = if size(&action_aval) == 1 {
        "action"
    } else {
        "&action"
    };
    // The step in place: the state leaves are read and written back, the
    // observation written out, and the final observation not computed.
    let mut fast_ir = step_ir.clone();
    fast_ir.outvars.drain(no + ns + 3..2 * no + ns + 3);
    // The constant arrays of all the functions, defined once in the module.
    let mut pool = ruxla_codegen::ConstPool::new();
    // The legal action mask, if the environment has one.
    let legal_fn = match legal_action_mask {
        Some(f) => {
            let n = f.out_avals().first().map_or(0, size);
            let code = ruxla_codegen::compile_pooled(
                "legal_ir",
                f,
                options,
                &ruxla_codegen::Signature {
                    inputs: Vec::new(),
                    outputs: vec![ruxla_codegen::Output::Write],
                },
                &mut pool,
            )?;
            Some((n, code))
        }
        None => None,
    };
    let default = ruxla_codegen::Signature::default();
    let reset_fn =
        ruxla_codegen::compile_pooled("reset_ir", reset_ir, options, &default, &mut pool)?;
    // `step` is the step in place with the final observation on a copy of the
    // state (no function of its own: the generated code is a quarter smaller).
    let ns0 = state_avals.len();
    let mut inputs = vec![ruxla_codegen::Input::Default];
    inputs.extend(std::iter::repeat_n(ruxla_codegen::Input::Mut, ns0));
    let mut outputs = vec![ruxla_codegen::Output::Write; obs_avals.len()];
    outputs.extend((0..ns0).map(|k| ruxla_codegen::Output::Into(1 + k)));
    let fast_fn = ruxla_codegen::compile_pooled(
        "step_in_place_ir",
        &fast_ir,
        options,
        &ruxla_codegen::Signature {
            inputs: inputs.clone(),
            outputs: outputs.clone(),
        },
        &mut pool,
    )?;
    // The same with the final observation, written out too (`step_ir`'s
    // outputs).
    let mut final_outputs = outputs;
    final_outputs.extend([ruxla_codegen::Output::Return; 3]);
    final_outputs.extend(std::iter::repeat_n(
        ruxla_codegen::Output::Write,
        obs_avals.len(),
    ));
    final_outputs.push(ruxla_codegen::Output::Return);
    let final_fn = ruxla_codegen::compile_pooled(
        "step_in_place_final_ir",
        step_ir,
        options,
        &ruxla_codegen::Signature {
            inputs,
            outputs: final_outputs,
        },
        &mut pool,
    )?;

    let obs_tys: Vec<String> = obs_avals.iter().map(rust_ty).collect::<Result<_, _>>()?;
    let state_tys: Vec<String> = state_avals.iter().map(rust_ty).collect::<Result<_, _>>()?;
    let obs_len: usize = obs_avals.iter().map(size).sum();
    let arg = |k: usize, a: &AVal, owner: &str| {
        if size(a) == 1 {
            format!("{owner}.{k}")
        } else {
            format!("&{owner}.{k}")
        }
    };
    let tuple = |r: &str, from: usize, n: usize| -> String {
        (from..from + n)
            .map(|i| format!("{r}.{i}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut s = String::new();
    let w = &mut s;
    writeln!(
        w,
        "/// `{name}` compiled ahead of time by `ruxla_env::compiled::generate`."
    )
    .ok();
    writeln!(w, "pub mod {module} {{").ok();
    // `unused_comparisons`: `randint` with a runtime bound compares an `i32`
    // with `i32::MAX`, as JAX does.
    writeln!(
        w,
        "    #![allow(clippy::all, missing_docs, unused, unused_parens, unused_comparisons, \
         unreachable_pub)]"
    )
    .ok();
    writeln!(w, "    use ruxla_codegen::rt;").ok();
    writeln!(
        w,
        "    use ruxla_env::compiled::{{CompiledEnv, CompiledStep}};"
    )
    .ok();
    writeln!(w, "    use ruxla_ir::HostArray;").ok();
    writeln!(w).ok();
    writeln!(w, "    /// The environment.").ok();
    writeln!(w, "    #[derive(Clone, Copy, Debug, Default)]").ok();
    writeln!(w, "    pub struct Env;").ok();
    writeln!(w, "    /// The state's leaves.").ok();
    writeln!(w, "    #[derive(Clone, Copy, Debug, PartialEq)]").ok();
    writeln!(
        w,
        "    pub struct State({});",
        state_tys
            .iter()
            .map(|t| format!("pub {t}"))
            .collect::<Vec<_>>()
            .join(", ")
    )
    .ok();
    writeln!(w, "    /// The observation's leaves.").ok();
    writeln!(w, "    #[derive(Clone, Copy, Debug, PartialEq)]").ok();
    writeln!(
        w,
        "    pub struct Obs({});",
        obs_tys
            .iter()
            .map(|t| format!("pub {t}"))
            .collect::<Vec<_>>()
            .join(", ")
    )
    .ok();
    writeln!(w).ok();
    for line in pool
        .code()
        .lines()
        .chain(reset_fn.lines())
        .chain(fast_fn.lines())
        .chain(final_fn.lines())
        .chain(legal_fn.iter().flat_map(|(_, c)| c.lines()))
    {
        writeln!(w, "    {line}").ok();
    }
    writeln!(w).ok();
    writeln!(w, "    impl CompiledEnv for Env {{").ok();
    writeln!(w, "        type State = State;").ok();
    writeln!(w, "        type Obs = Obs;").ok();
    writeln!(w, "        fn name(&self) -> &'static str {{ {name:?} }}").ok();
    writeln!(w, "        type Action = {action_ty};").ok();
    let space_code = match &space {
        ActionSpace::Discrete(n) => format!("ruxla_env::ActionSpace::Discrete({n})"),
        ActionSpace::MultiDiscrete(nvec) => {
            format!("ruxla_env::ActionSpace::MultiDiscrete(vec!{nvec:?})")
        }
        ActionSpace::Box { low, high, shape } => format!(
            "ruxla_env::ActionSpace::Box {{ low: vec!{low:?}, high: vec!{high:?}, shape: vec!{shape:?} }}"
        ),
    };
    writeln!(
        w,
        "        fn action_space(&self) -> ruxla_env::ActionSpace {{ {space_code} }}"
    )
    .ok();
    writeln!(w, "        fn obs_len(&self) -> usize {{ {obs_len} }}").ok();
    writeln!(w, "        #[inline]").ok();
    writeln!(
        w,
        "        fn reset(&self, key: [u32; 2]) -> (Obs, State) {{"
    )
    .ok();
    writeln!(w, "            let r = reset_ir(&key);").ok();
    writeln!(
        w,
        "            (Obs({}), State({}))",
        tuple("r", 0, no),
        tuple("r", no, ns)
    )
    .ok();
    writeln!(w, "        }}").ok();
    writeln!(w, "        #[inline]").ok();
    writeln!(w, "        fn step(&self, key: [u32; 2], state: &State, action: {action_ty}) -> CompiledStep<Obs, State> {{").ok();
    let zeros = obs_avals
        .iter()
        .map(|a| {
            if size(a) == 1 {
                "Default::default()".to_string()
            } else {
                format!("[Default::default(); {}]", size(a))
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(w, "            let mut state = *state;").ok();
    writeln!(w, "            let mut obs = Obs({zeros});").ok();
    writeln!(w, "            let mut final_obs = Obs({zeros});").ok();
    writeln!(w, "            let info = self.step_in_place_with_final(key, &mut state, action, &mut obs, &mut final_obs);").ok();
    writeln!(w, "            CompiledStep {{ obs, state, reward: info.reward, terminated: info.terminated, truncated: info.truncated, final_observation: final_obs, discount: info.discount }}").ok();
    writeln!(w, "        }}").ok();
    writeln!(w, "        #[inline]").ok();
    writeln!(w, "        fn step_in_place(&self, key: [u32; 2], state: &mut State, action: {action_ty}, obs: &mut Obs) -> ruxla_env::compiled::StepInfo {{").ok();
    let mut fast_args = vec!["&key".to_string()];
    fast_args.extend((0..ns).map(|k| format!("&mut state.{k}")));
    fast_args.push(action_arg.into());
    fast_args.extend((0..no).map(|k| format!("&mut obs.{k}")));
    writeln!(
        w,
        "            let r = step_in_place_ir({});",
        fast_args.join(", ")
    )
    .ok();
    writeln!(w, "            ruxla_env::compiled::StepInfo {{ reward: r.0, terminated: r.1, truncated: r.2, discount: r.3 }}").ok();
    writeln!(w, "        }}").ok();
    writeln!(w, "        #[inline]").ok();
    writeln!(w, "        fn step_in_place_with_final(&self, key: [u32; 2], state: &mut State, action: {action_ty}, obs: &mut Obs, final_obs: &mut Obs) -> ruxla_env::compiled::StepInfo {{").ok();
    let mut final_args = vec!["&key".to_string()];
    final_args.extend((0..ns).map(|k| format!("&mut state.{k}")));
    final_args.push(action_arg.into());
    final_args.extend((0..no).map(|k| format!("&mut obs.{k}")));
    final_args.extend((0..no).map(|k| format!("&mut final_obs.{k}")));
    writeln!(
        w,
        "            let r = step_in_place_final_ir({});",
        final_args.join(", ")
    )
    .ok();
    writeln!(w, "            ruxla_env::compiled::StepInfo {{ reward: r.0, terminated: r.1, truncated: r.2, discount: r.3 }}").ok();
    writeln!(w, "        }}").ok();
    let shape = match obs_avals.as_slice() {
        [one] => format!("{:?}", one.shape.dims()),
        _ => format!("[{obs_len}]"),
    };
    writeln!(
        w,
        "        fn obs_shape(&self) -> Vec<usize> {{ vec!{shape} }}"
    )
    .ok();
    if let Some((n, _)) = &legal_fn {
        let args: Vec<String> = state_avals
            .iter()
            .enumerate()
            .map(|(k, a)| arg(k, a, "state"))
            .collect();
        writeln!(
            w,
            "        fn legal_action_mask(&self, state: &State, out: &mut [bool]) -> bool {{"
        )
        .ok();
        if *n == 1 {
            writeln!(w, "            let mut m = false;").ok();
        } else {
            writeln!(w, "            let mut m = [false; {n}];").ok();
        }
        writeln!(w, "            legal_ir({}, &mut m);", args.join(", ")).ok();
        if *n == 1 {
            writeln!(w, "            out[0] = m;").ok();
        } else {
            writeln!(w, "            out.copy_from_slice(&m);").ok();
        }
        writeln!(w, "            true").ok();
        writeln!(w, "        }}").ok();
    }
    // Observations as f32.
    writeln!(
        w,
        "        fn obs_into(&self, obs: &Obs, out: &mut [f32]) {{"
    )
    .ok();
    let mut off = 0;
    for (k, a) in obs_avals.iter().enumerate() {
        let conv = |x: &str| match a.dtype {
            ruxla_ir::DType::Bool => format!("({x} as u8 as f32)"),
            ruxla_ir::DType::F16 | ruxla_ir::DType::BF16 => format!("{x}.to_f32()"),
            _ => format!("({x} as f32)"),
        };
        if size(a) == 1 {
            writeln!(w, "            out[{off}] = {};", conv(&format!("obs.{k}"))).ok();
        } else {
            writeln!(w, "            for (o, &x) in out[{off}..{}].iter_mut().zip(obs.{k}.iter()) {{ *o = {}; }}", off + size(a), conv("x")).ok();
        }
        off += size(a);
    }
    writeln!(w, "        }}").ok();
    // Leaves.
    let to_leaves = |avals: &[AVal], owner: &str| -> String {
        avals
            .iter()
            .enumerate()
            .map(|(k, a)| {
                let dims = format!("{:?}", a.shape.dims());
                if size(a) == 1 {
                    format!("HostArray::from_vec(vec![{owner}.{k}], {dims}.to_vec())")
                } else {
                    format!("HostArray::from_vec({owner}.{k}.to_vec(), {dims}.to_vec())")
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    writeln!(
        w,
        "        fn state_leaves(&self, state: &State) -> Vec<HostArray> {{ vec![{}] }}",
        to_leaves(&state_avals, "state")
    )
    .ok();
    writeln!(
        w,
        "        fn obs_leaves(&self, obs: &Obs) -> Vec<HostArray> {{ vec![{}] }}",
        to_leaves(&obs_avals, "obs")
    )
    .ok();
    let from_leaves: Vec<String> = state_avals
        .iter()
        .enumerate()
        .map(|(k, a)| {
            let t = elem_ty(a.dtype).unwrap_or("?");
            if size(a) == 1 {
                format!("rt::from_host_scalar::<{t}>(&leaves[{k}])")
            } else {
                format!("rt::from_host::<{t}, {}>(&leaves[{k}])", size(a))
            }
        })
        .collect();
    writeln!(
        w,
        "        fn state_from_leaves(&self, leaves: &[HostArray]) -> State {{ State({}) }}",
        from_leaves.join(", ")
    )
    .ok();
    writeln!(w, "    }}").ok();
    writeln!(w, "}}").ok();
    Ok(s)
}
