//! `vmap` of traced programs agrees with a loop over examples, and the
//! errors and options of `vmap`.

use ruxla_core::{Array, Backend, Bool, F32, I32, Native, Trace, Tree, jnp, lax, leaves, make_ir};
use ruxla_ir::{AVal, Atom, DType, Error, Function, HostArray};
use ruxla_testing::{check_vmap, check_vmap_xla, pjrt_cpu_client, single_equation};
use ruxla_transforms::{vmap, vmap_with_out_axes};

/// The input of [`step`]: the physical state `[x, x_dot, theta,
/// theta_dot]`, a grid of visits, the position on the grid, and an action.
type Input<B> = (Array<B, f32>, Array<B, f32>, I32<B>, I32<B>);

/// The output of [`step`]: the next state, grid, and position, a reward,
/// and whether the episode is over.
type Output<B> = (Array<B, f32>, Array<B, f32>, I32<B>, F32<B>, Bool<B>);

/// A CartPole-like step with branches, a loop with a data-dependent trip
/// count, and run-time indexing.
fn step<B: Backend>((state, grid, pos, action): Input<B>) -> Output<B> {
    let force = lax::select(action.eq(1), F32::new(10.0), F32::new(-10.0));
    let (x, x_dot) = (state.get(0), state.get(1));
    let (theta, theta_dot) = (state.get(2), state.get(3));
    let (cos, sin) = (theta.cos(), theta.sin());
    let temp = (force + theta_dot * theta_dot * sin * 0.05) / 1.1;
    let theta_acc =
        (sin * 9.8 - cos * temp) / ((F32::new(4.0 / 3.0) - cos * cos * (0.1 / 1.1)) * 0.5);
    let x_acc = temp - theta_acc * cos * (0.05 / 1.1);
    let next = jnp::stack(
        &[
            x + x_dot * 0.02,
            x_dot + x_acc * 0.02,
            theta + theta_dot * 0.02,
            theta_dot + theta_acc * 0.02,
        ],
        0,
    );
    let done = x.abs().gt(2.4) | theta.abs().gt(0.21);
    // A reward that takes a different branch per example.
    let reward = lax::cond(done, |_| F32::new(0.0), |t: F32<B>| 1.0 - t.abs(), theta);
    // Moves along the grid by the action, reads the row, and marks it.
    let pos = lax::switch(
        action,
        &[&|p: I32<B>| p - 1, &|p: I32<B>| p + 1, &|p: I32<B>| p],
        pos,
    )
    .clamp(0, 4);
    let row = grid.i(pos);
    let grid = grid.at(pos).set(&row + 1.0);
    // Halves the row sum until it is below 1: the trip count differs
    // between examples.
    let (total, _) = lax::while_loop(
        |(t, _): &(F32<B>, I32<B>)| t.gt(1.0),
        |(t, n)| (t * 0.5, n + 1),
        (jnp::sum(&row, ruxla_core::ALL).to_scalar(), I32::new(0)),
    );
    (next, grid, pos, reward + total, done)
}

fn input(seed: i32) -> Input<Native> {
    let s = seed as f32;
    (
        Array::from_vec(vec![0.3 * s - 0.6, 0.1 * s, 0.07 * s - 0.1, -0.2 * s], [4]),
        Array::from_vec(
            (0..20).map(|i| ((i + seed) % 7) as f32 * 0.5).collect(),
            [5, 4],
        ),
        I32::new(seed % 5),
        I32::new(seed % 3),
    )
}

fn examples<I: Tree<Native>>(inputs: &[I]) -> Vec<Vec<HostArray>> {
    inputs.iter().map(leaves).collect()
}

/// The input axes used for programs: every argument batched at 0, at its
/// last dimension, and some unbatched.
fn in_axes_choices(f: &Function) -> Vec<Vec<Option<usize>>> {
    let ranks: Vec<usize> = f.in_avals().iter().map(|a| a.shape.rank()).collect();
    vec![
        ranks.iter().map(|_| Some(0)).collect(),
        ranks.iter().map(|&r| Some(r)).collect(),
        ranks
            .iter()
            .enumerate()
            .map(|(i, _)| (i % 2 == 1).then_some(0))
            .collect(),
        ranks
            .iter()
            .enumerate()
            .map(|(i, &r)| (i % 2 == 0).then_some(r))
            .collect(),
    ]
}

#[test]
fn a_cartpole_like_step_agrees_with_a_loop() {
    let f = make_ir(step::<Trace>, &input(0));
    let inputs: Vec<Input<Native>> = (0..5).map(input).collect();
    for in_axes in in_axes_choices(&f) {
        check_vmap(&f, &examples(&inputs), &in_axes)
            .unwrap_or_else(|e| panic!("in_axes {in_axes:?}: {e}"));
    }
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn a_cartpole_like_step_agrees_with_a_loop_on_xla() {
    let client = pjrt_cpu_client().expect("the PJRT CPU plugin (scripts/fetch-pjrt-plugins.sh)");
    let f = make_ir(step::<Trace>, &input(0));
    let inputs: Vec<Input<Native>> = (0..5).map(input).collect();
    for in_axes in in_axes_choices(&f) {
        check_vmap_xla(&client, &f, &examples(&inputs), &in_axes, None)
            .unwrap_or_else(|e| panic!("in_axes {in_axes:?}: {e}"));
    }
}

fn collatz_steps<B: Backend>(n: I32<B>) -> I32<B> {
    let (_, steps) = lax::while_loop(
        |(n, _): &(I32<B>, I32<B>)| n.gt(1),
        |(n, s)| (lax::select((n % 2).eq(0), n / 2, n * 3 + 1), s + 1),
        (n, I32::new(0)),
    );
    steps
}

#[test]
fn while_loops_with_batched_predicates() {
    let f = make_ir(collatz_steps::<Trace>, &I32::new(1));
    let ns = [1, 2, 3, 6, 7, 27].map(I32::<Native>::new);
    check_vmap(&f, &examples(&ns), &[Some(0)]).unwrap();
    // The batched loop runs while any example's predicate holds.
    let (g, _) = vmap(&f, &[Some(0)], ns.len()).unwrap();
    let args = [HostArray::from_vec(vec![1i32, 2, 3, 6, 7, 27], [6])];
    let out = ruxla_interp::eval(&g, &args).unwrap();
    assert_eq!(out[0].to_vec::<i32>().unwrap(), [0, 1, 7, 8, 16, 111]);
    assert!(
        g.eqns
            .iter()
            .flat_map(|e| e.params.functions())
            .flat_map(|f| &f.eqns)
            .any(|e| e.prim.name() == "reduce_max"),
        "{g}"
    );
}

#[test]
fn branches_with_batched_indices_select_results() {
    let f = make_ir(
        |(x, k): (F32<Trace>, I32<Trace>)| {
            let neg = |x: F32<Trace>| -x;
            let sq = |x: F32<Trace>| x * x;
            let half = |x: F32<Trace>| x * 0.5;
            lax::switch(k, &[&neg, &sq, &half], x)
        },
        &(F32::new(1.0), I32::new(0)),
    );
    let inputs: Vec<(F32<Native>, I32<Native>)> =
        [(-3.0, -1), (0.5, 0), (2.0, 1), (4.0, 2), (5.0, 9)]
            .into_iter()
            .map(|(x, k)| (F32::new(x), I32::new(k)))
            .collect();
    for in_axes in [[Some(0), Some(0)], [None, Some(0)], [Some(0), None]] {
        check_vmap(&f, &examples(&inputs), &in_axes)
            .unwrap_or_else(|e| panic!("in_axes {in_axes:?}: {e}"));
    }
    let (g, _) = vmap(&f, &[Some(0), Some(0)], inputs.len()).unwrap();
    assert!(g.eqns.iter().all(|e| e.prim.name() != "cond"), "{g}");
    assert!(g.eqns.iter().any(|e| e.prim.name() == "select_n"), "{g}");
}

#[test]
fn runtime_indices_become_gather_and_scatter() {
    let f = make_ir(
        |(g, p): (Array<Trace, f32>, I32<Trace>)| {
            let read = g.i((p, 3));
            let written = g.at((p, 0)).set(-1.0);
            (read, written)
        },
        &(
            Array::<Native, f32>::from_vec(vec![0.0; 12], [3, 4]),
            I32::new(0),
        ),
    );
    let grid =
        |s: f32| Array::<Native, f32>::from_vec((0..12).map(|i| i as f32 + s).collect(), [3, 4]);
    let inputs: Vec<(Array<Native, f32>, I32<Native>)> =
        [(0.0, 2), (10.0, 0), (20.0, 1), (30.0, 7)]
            .into_iter()
            .map(|(s, p)| (grid(s), I32::new(p)))
            .collect();
    for in_axes in [
        [Some(0), Some(0)],
        [None, Some(0)],
        [Some(2), None],
        [Some(1), Some(0)],
    ] {
        check_vmap(&f, &examples(&inputs), &in_axes)
            .unwrap_or_else(|e| panic!("in_axes {in_axes:?}: {e}"));
    }
    // As in JAX, `dynamic_slice` with batched indices is a gather.
    let (g, _) = vmap(&f, &[Some(0), Some(0)], inputs.len()).unwrap();
    assert!(g.eqns.iter().any(|e| e.prim.name() == "gather"), "{g}");
    assert!(
        g.eqns.iter().all(|e| e.prim.name() != "dynamic_slice"),
        "{g}"
    );
}

#[test]
fn scans_widen_the_carry() {
    // The carry starts unbatched and becomes batched through `xs`.
    let f = make_ir(
        |(c, xs): (F32<Trace>, Array<Trace, f32>)| {
            lax::scan(
                |c: F32<Trace>, x: Array<Trace, f32>| {
                    let x = x.to_scalar();
                    (c + x, c * x)
                },
                c,
                xs,
                4,
            )
        },
        &(
            F32::new(0.0),
            Array::<Native, f32>::from_vec(vec![0.0; 4], [4]),
        ),
    );
    let inputs: Vec<(F32<Native>, Array<Native, f32>)> = (0..3)
        .map(|i| {
            let s = i as f32;
            (F32::new(s), Array::from_vec(vec![s, 1.0, -s, 2.0 * s], [4]))
        })
        .collect();
    for in_axes in [
        [None, Some(0)],
        [None, Some(1)],
        [Some(0), None],
        [Some(0), Some(1)],
    ] {
        check_vmap(&f, &examples(&inputs), &in_axes)
            .unwrap_or_else(|e| panic!("in_axes {in_axes:?}: {e}"));
    }
}

fn sin_function(shape: &[usize]) -> Function {
    single_equation(
        ruxla_prims::SIN,
        &ruxla_ir::Params::None,
        &[AVal::new(shape.to_vec(), DType::F32)],
    )
    .unwrap()
}

#[test]
fn out_axes_place_or_forbid_the_batch_dimension() {
    let f = sin_function(&[3]);
    let g = vmap_with_out_axes(&f, &[Some(0)], &[Some(1)], 5).unwrap();
    assert_eq!(g.out_avals()[0], AVal::new([3, 5], DType::F32));
    let err = vmap_with_out_axes(&f, &[Some(0)], &[None], 5).unwrap_err();
    assert!(
        err.to_string().contains("depends on the batched inputs"),
        "{err}"
    );
    // An output that does not depend on the batch is broadcast, or kept.
    let id = Function {
        invars: f.invars.clone(),
        outvars: vec![Atom::Var(f.invars[0].clone())],
        ..Function::default()
    };
    let g = vmap_with_out_axes(&id, &[None], &[Some(0)], 4).unwrap();
    assert_eq!(g.out_avals()[0], AVal::new([4, 3], DType::F32));
    let (g, out_axes) = vmap(&id, &[None], 4).unwrap();
    assert_eq!(out_axes, [None]);
    assert_eq!(g.out_avals()[0], AVal::new([3], DType::F32));
}

#[test]
fn invalid_axes_are_rejected() {
    let f = sin_function(&[3]);
    assert!(matches!(vmap(&f, &[], 2), Err(Error::Malformed(_))));
    assert!(matches!(vmap(&f, &[Some(2)], 2), Err(Error::Malformed(_))));
    assert!(matches!(
        vmap_with_out_axes(&f, &[Some(0)], &[Some(2)], 2),
        Err(Error::Malformed(_))
    ));
}
