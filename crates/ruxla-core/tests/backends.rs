//! The same generic programs give the same results natively and as IR run
//! by the interpreter.

use ruxla_core::{Backend, Bool, F32, I32, Native, Trace, interpret, lax, make_ir};

fn collatz_steps<B: Backend>(n: I32<B>) -> I32<B> {
    let (_, steps) = lax::while_loop(
        |(n, _): &(I32<B>, I32<B>)| n.gt(1),
        |(n, s)| (lax::select((n % 2).eq(0), n / 2, n * 3 + 1), s + 1),
        (n, I32::new(0)),
    );
    steps
}

fn piecewise<B: Backend>(x: F32<B>, k: I32<B>) -> F32<B> {
    let neg = |x: F32<B>| -x;
    let sq = |x: F32<B>| x * x;
    let half = |x: F32<B>| x * 0.5;
    let y = lax::switch(k, &[&neg, &sq, &half], x);
    lax::cond(y.gt(1.0), |y| y.ln(), |y| y, y)
}

fn sum_of_squares<B: Backend>(n: i32, scale: F32<B>) -> F32<B> {
    lax::fori_loop(
        0,
        n,
        |i, acc: F32<B>| acc + i.cast::<f32>().square() * scale,
        F32::new(0.0),
    )
}

#[test]
fn while_loops_agree() {
    for n in [1, 2, 7, 27, 97] {
        let native = collatz_steps::<Native>(I32::new(n)).value();
        let ir = interpret(collatz_steps::<Trace>, &I32::new(n)).value();
        assert_eq!(native, ir, "n = {n}");
    }
}

#[test]
fn branches_agree() {
    for k in [-1, 0, 1, 2, 5] {
        for x in [-3.0f32, 0.5, 2.0] {
            let native = piecewise::<Native>(F32::new(x), I32::new(k)).value();
            let ir = interpret(
                |(x, k)| piecewise::<Trace>(x, k),
                &(F32::new(x), I32::new(k)),
            )
            .value();
            assert_eq!(native.to_bits(), ir.to_bits(), "x = {x}, k = {k}");
        }
    }
}

#[test]
fn loops_agree_and_capture_outer_values() {
    let native = sum_of_squares::<Native>(5, F32::new(2.0)).value();
    let ir = interpret(|s| sum_of_squares::<Trace>(5, s), &F32::new(2.0)).value();
    assert_eq!(native, 60.0);
    assert_eq!(native, ir);
}

#[test]
fn traced_programs_check() {
    let ir = make_ir(
        |(x, k)| piecewise::<Trace>(x, k),
        &(F32::new(1.0), I32::new(0)),
    );
    ir.check().unwrap();
    let ir = make_ir(|s| sum_of_squares::<Trace>(3, s), &F32::new(1.0));
    ir.check().unwrap();
    assert_eq!(
        ir.eqns.iter().filter(|e| e.prim.name() == "scan").count(),
        1,
        "{ir}"
    );
}

#[test]
fn booleans() {
    fn xor_all<B: Backend>(a: Bool<B>, b: Bool<B>) -> Bool<B> {
        (a ^ b) | (!a & b)
    }
    for (a, b) in [(false, false), (true, false), (false, true), (true, true)] {
        let n = xor_all::<Native>(Bool::new(a), Bool::new(b)).value();
        let t = interpret(
            |(a, b)| xor_all::<Trace>(a, b),
            &(Bool::new(a), Bool::new(b)),
        )
        .value();
        assert_eq!(n, t);
    }
}

#[derive(Clone, Debug, ruxla_core::Tree)]
struct Particle<B: Backend> {
    x: F32<B>,
    v: F32<B>,
    #[tree(static)]
    name: &'static str,
}

fn step<B: Backend>(p: &Particle<B>, dt: F32<B>) -> Particle<B> {
    let bounce = p.x.lt(0.0);
    let moved = Particle {
        x: p.x + p.v * dt,
        v: p.v,
        name: p.name,
    };
    let bounced = Particle {
        x: -p.x,
        v: -p.v,
        name: p.name,
    };
    ruxla_core::select_tree(bounce, &bounced, &moved)
}

#[test]
fn derived_trees() {
    let p = Particle::<Native> {
        x: F32::new(-1.0),
        v: F32::new(2.0),
        name: "a",
    };
    let n = step(&p, F32::new(0.5));
    let t = interpret(|(p, dt)| step::<Trace>(&p, dt), &(p.clone(), F32::new(0.5)));
    assert_eq!((n.x.value(), n.v.value()), (1.0, -2.0));
    assert_eq!((t.x.value(), t.v.value(), t.name), (1.0, -2.0, "a"));
    assert_eq!(
        ruxla_core::Tree::<Native>::def(&p).to_string(),
        "Particle(x=*, v=*)"
    );
}

fn triangle<B: Backend>(lo: I32<B>, hi: I32<B>, x: F32<B>) -> F32<B> {
    lax::fori_loop(
        lo,
        hi,
        |i, acc: F32<B>| acc + i.cast::<f32>() * x,
        F32::new(0.0),
    )
}

#[test]
fn loops_with_run_time_bounds_agree() {
    for (lo, hi) in [(0, 5), (2, 4), (3, 3), (5, -1)] {
        let args = (I32::new(lo), I32::new(hi), F32::new(0.5));
        let native = triangle::<Native>(args.0, args.1, args.2).value();
        let ir = interpret(|(lo, hi, x)| triangle::<Trace>(lo, hi, x), &args).value();
        assert_eq!(native, ir, "{lo}..{hi}");
        assert_eq!(native, (lo.max(0)..hi).map(|i| i as f32 * 0.5).sum::<f32>());
    }
    // Run-time bounds give a `while`, as in JAX.
    let ir = make_ir(
        |(lo, hi, x)| triangle::<Trace>(lo, hi, x),
        &(I32::new(0), I32::new(1), F32::new(1.0)),
    );
    assert!(ir.eqns.iter().any(|e| e.prim.name() == "while"), "{ir}");
}

#[test]
fn options_are_pytrees() {
    fn scale<B: Backend>((x, k): (F32<B>, Option<F32<B>>)) -> Option<F32<B>> {
        k.map(|k| x * k)
    }
    let some = (F32::new(2.0), Some(F32::new(3.0)));
    assert_eq!(scale::<Native>(some).map(|v| v.value()), Some(6.0));
    assert_eq!(
        interpret(scale::<Trace>, &some).map(|v| v.value()),
        Some(6.0)
    );
    let none = (F32::<Native>::new(2.0), None::<F32<Native>>);
    assert!(interpret(scale::<Trace>, &none).is_none());
    assert_eq!(make_ir(scale::<Trace>, &none).invars.len(), 1);
}

#[test]
fn array_methods_agree() {
    fn f<B: Backend>(x: ruxla_core::Array<B, f32>) -> ruxla_core::Array<B, f32> {
        &(&x.sin() * &x.abs()) + &(&x.square().sqrt() - &x.integer_pow(3).tanh())
    }
    let x = ruxla_core::Array::from_vec(vec![-1.5f32, 0.0, 0.25, 2.0], [4]);
    let native = f::<Native>(x.clone()).to_vec();
    let ir = interpret(f::<Trace>, &x).to_vec();
    assert_eq!(native, ir);
    assert_eq!(
        native[0],
        (-1.5f32).sin() * 1.5 + (1.5 - (-3.375f32).tanh())
    );
}

#[test]
#[should_panic(expected = "after its trace ended")]
fn traced_values_cannot_outlive_their_trace() {
    let mut leaked = None;
    let _ = make_ir(
        |x: F32<Trace>| {
            leaked = Some(x);
            x
        },
        &F32::new(1.0),
    );
    let _ = make_ir(|y: F32<Trace>| y + leaked.unwrap(), &F32::new(1.0));
}

#[test]
fn empty_scans_have_empty_outputs() {
    fn cumsum<B: Backend>(xs: ruxla_core::Array<B, f32>) -> (F32<B>, ruxla_core::Array<B, f32>) {
        let n = xs.shape()[0];
        lax::scan(
            |c: F32<B>, x: ruxla_core::Array<B, f32>| (c + x.to_scalar(), (c * 2.0).to_array()),
            F32::new(1.0),
            xs,
            n,
        )
    }
    for n in [0, 3] {
        let xs = ruxla_core::Array::from_vec(vec![1.0f32; n], [n]);
        let (c, ys) = cumsum::<Native>(xs.clone());
        let (ci, ysi) = interpret(cumsum::<Trace>, &xs);
        assert_eq!(c.value(), ci.value());
        assert_eq!(ys.shape(), ysi.shape());
        assert_eq!(ys.to_vec(), ysi.to_vec());
    }
}

/// The native fast path of single-element updates agrees with the generic
/// scatter (run as IR), including negative and out-of-bounds indices.
#[test]
fn point_updates_agree() {
    fn update<B: Backend>(
        (x, i, j): (ruxla_core::Array<B, f32>, I32<B>, I32<B>),
    ) -> (
        ruxla_core::Array<B, f32>,
        ruxla_core::Array<B, f32>,
        ruxla_core::Array<B, f32>,
    ) {
        (
            x.at((i, j)).set(9.0f32),
            x.at((i, j)).add(F32::new(0.5)),
            x.at((1i64, j)).max(2.5f32),
        )
    }
    let x = ruxla_core::Array::from_vec((0..12).map(|v| v as f32).collect(), [3, 4]);
    for (i, j) in [
        (0, 0),
        (2, 3),
        (-1, -2),
        (-3, 1),
        (3, 0),
        (0, 4),
        (-4, 0),
        (7, -9),
    ] {
        let args = (x.clone(), I32::new(i), I32::new(j));
        let n = update::<Native>(args.clone());
        let t = interpret(update::<Trace>, &args);
        assert_eq!(n.0.to_vec(), t.0.to_vec(), "set at ({i}, {j})");
        assert_eq!(n.1.to_vec(), t.1.to_vec(), "add at ({i}, {j})");
        assert_eq!(n.2.to_vec(), t.2.to_vec(), "max at (1, {j})");
    }
}

/// `into_at` gives the same results as `at`, writes in place only when the
/// elements are not shared, and leaves other arrays that share them
/// unchanged.
#[test]
fn into_at_updates_in_place_without_changing_shared_arrays() {
    fn update<B: Backend>(
        (x, i, j): (ruxla_core::Array<B, f32>, I32<B>, I32<B>),
    ) -> (ruxla_core::Array<B, f32>, ruxla_core::Array<B, f32>) {
        let kept = x.clone();
        let a = x
            .into_at((i, j))
            .set(9.0f32)
            .into_at((0i64, j))
            .add(F32::new(0.5));
        (a, kept)
    }
    // Small (inline) and large (shared buffer) arrays.
    for shape in [[2, 3], [5, 7]] {
        let n: usize = shape.iter().product();
        let x = ruxla_core::Array::from_vec((0..n).map(|v| v as f32).collect(), shape);
        for (i, j) in [(0, 0), (1, 2), (-1, -1), (9, 0)] {
            let args = (x.clone(), I32::new(i), I32::new(j));
            let native = update::<Native>(args.clone());
            let traced = interpret(update::<Trace>, &args);
            assert_eq!(
                native.0.to_vec(),
                traced.0.to_vec(),
                "{shape:?} at ({i}, {j})"
            );
            assert_eq!(native.1.to_vec(), x.to_vec(), "the shared array changed");
        }
    }
}

/// `at_mut` gives the same results as `at` and leaves arrays that share the
/// elements unchanged.
#[test]
fn at_mut_replaces_the_array_like_at() {
    fn update<B: Backend>(
        (x, i, j): (ruxla_core::Array<B, f32>, I32<B>, I32<B>),
    ) -> (
        ruxla_core::Array<B, f32>,
        ruxla_core::Array<B, f32>,
        ruxla_core::Array<B, f32>,
    ) {
        let kept = x.clone();
        let mut a = x.clone();
        a.at_mut((i, j)).set(9.0f32);
        a.at_mut((0i64, j)).add(F32::new(0.5));
        a.at_mut((i, 0i64)).max(100.0f32);
        let b = x
            .at((i, j))
            .set(9.0f32)
            .at((0i64, j))
            .add(F32::new(0.5))
            .at((i, 0i64))
            .max(100.0f32);
        (a, b, kept)
    }
    for shape in [[2, 3], [5, 7]] {
        let n: usize = shape.iter().product();
        let x = ruxla_core::Array::from_vec((0..n).map(|v| v as f32).collect(), shape);
        for (i, j) in [(0, 0), (1, 2), (-1, -1), (9, 0)] {
            let args = (x.clone(), I32::new(i), I32::new(j));
            let native = update::<Native>(args.clone());
            let traced = interpret(update::<Trace>, &args);
            assert_eq!(
                native.0.to_vec(),
                native.1.to_vec(),
                "{shape:?} at ({i}, {j})"
            );
            assert_eq!(
                native.0.to_vec(),
                traced.0.to_vec(),
                "{shape:?} at ({i}, {j})"
            );
            assert_eq!(native.2.to_vec(), x.to_vec(), "the shared array changed");
        }
    }
}

/// Updates of boxes selected by static integers and slices (the native
/// fast path) agree with the generic scatter, for `at`, `into_at`, and
/// `at_mut`, with scalar, array, and broadcast values.
#[test]
fn box_updates_agree() {
    use ruxla_core::indexing::Slice;
    type A<B> = ruxla_core::Array<B, f32>;
    type Six<B> = (A<B>, A<B>, A<B>, A<B>, A<B>, A<B>);
    fn update<B: Backend>((x, row): (A<B>, A<B>)) -> Six<B> {
        let a = x.at((.., .., 3i64)).set(row.reshape([2, 3]));
        let b = x.at((1i64, Slice::new(Some(1), Some(3)))).add(2.5f32);
        let c = x
            .clone()
            .into_at((.., -1i64))
            .max(row.i(Slice::new(None, Some(4))));
        let mut d = x.clone();
        d.at_mut((0i64, .., Slice::new(Some(2), None))).set(7.0f32);
        d.at_mut((.., 2i64, 0i64)).mul(-1.0f32);
        let e = x.at(..).set(1.0f32);
        let f = x.at((.., .., Slice::new(Some(1), Some(1)))).set(9.0f32);
        (a, b, c, d, e, f)
    }
    let x = ruxla_core::Array::from_vec((0..24).map(|v| v as f32).collect(), [2, 3, 4]);
    let row = ruxla_core::Array::from_vec((0..6).map(|v| 100.0 + v as f32).collect(), [6]);
    let n = update::<Native>((x.clone(), row.clone()));
    let t = interpret(update::<Trace>, &(x.clone(), row));
    assert_eq!(n.0.to_vec(), t.0.to_vec());
    assert_eq!(n.1.to_vec(), t.1.to_vec());
    assert_eq!(n.2.to_vec(), t.2.to_vec());
    assert_eq!(n.3.to_vec(), t.3.to_vec());
    assert_eq!(n.4.to_vec(), t.4.to_vec());
    assert_eq!(n.5.to_vec(), t.5.to_vec());
    assert_eq!(x.to_vec(), (0..24).map(|v| v as f32).collect::<Vec<_>>());
}

/// Box updates whose dimensions merge (whole rows, and strided runs of
/// several dimensions) and `select_with_operand` agree natively and traced.
#[test]
fn merged_box_updates_and_select_with_operand_agree() {
    use ruxla_core::{Bool, lax};
    type A<B> = ruxla_core::Array<B, f32>;
    type Four<B> = (A<B>, A<B>, A<B>, A<B>);
    fn update<B: Backend>((x, v, p): (A<B>, A<B>, Bool<B>)) -> Four<B> {
        let a = x.at((.., 1i64..3, ..)).set(v.i(..16).reshape([2, 2, 4]));
        let b = x.at((.., .., 1i64..3)).add(v.i(..12).reshape([2, 3, 2]));
        let c = x.at((1i64, .., 3i64)).set(5.0f32);
        let d = lax::select_with_operand(
            p,
            x.clone(),
            |x| x.into_at((.., 0i64)).set(-1.0f32),
            |x| x.into_at((.., 2i64)).mul(3.0f32),
        );
        (a, b, c, d)
    }
    let x = ruxla_core::Array::from_vec((0..24).map(|v| v as f32).collect(), [2, 3, 4]);
    let v = ruxla_core::Array::from_vec((0..16).map(|v| 100.0 + v as f32).collect(), [16]);
    for p in [true, false] {
        let args = (x.clone(), v.clone(), Bool::new(p));
        let n = update::<Native>(args.clone());
        let t = interpret(update::<Trace>, &args);
        assert_eq!(n.0.to_vec(), t.0.to_vec());
        assert_eq!(n.1.to_vec(), t.1.to_vec());
        assert_eq!(n.2.to_vec(), t.2.to_vec());
        assert_eq!(n.3.to_vec(), t.3.to_vec());
    }
    assert_eq!(x.to_vec(), (0..24).map(|v| v as f32).collect::<Vec<_>>());
}

/// Static indexing with integers and unit-step slices (read natively as a
/// box) agrees with the general path traced.
#[test]
fn static_box_reads_agree() {
    use ruxla_core::indexing::Slice;
    type A<B> = ruxla_core::Array<B, f32>;
    type Six<B> = (A<B>, A<B>, A<B>, A<B>, A<B>, A<B>);
    fn read<B: Backend>(x: A<B>) -> Six<B> {
        (
            x.i((.., 1i64)),
            x.i((.., .., -1i64)),
            x.i((1i64, 1i64..3)),
            x.i((.., Slice::new(Some(1), None), 1i64..3)),
            x.i((-1i64, .., 2i64)),
            x.i((.., 2i64..2)),
        )
    }
    let x = ruxla_core::Array::from_vec((0..24).map(|v| v as f32).collect(), [2, 3, 4]);
    let n = read::<Native>(x.clone());
    let t = interpret(read::<Trace>, &x);
    for (a, b) in [
        (n.0, t.0),
        (n.1, t.1),
        (n.2, t.2),
        (n.3, t.3),
        (n.4, t.4),
        (n.5, t.5),
    ] {
        assert_eq!(a.shape(), b.shape());
        assert_eq!(a.to_vec(), b.to_vec());
    }
}

/// `jnp::remainder` and `nn::one_hot` give the same values natively (with
/// the scalar fast paths) and traced, and Python's `%` semantics.
#[test]
fn remainder_and_one_hot_agree() {
    use ruxla_core::{jnp, nn};
    for (a, b, expected) in [(-7, 3, 2), (7, -3, -2), (-7, -3, -1), (6, 3, 0), (5, 0, 0)] {
        let f = |(a, b): (I32<Trace>, I32<Trace>)| jnp::remainder(a, b);
        let n = jnp::remainder(I32::<Native>::new(a), I32::new(b)).to_vec();
        let t = interpret(f, &(I32::new(a), I32::new(b))).to_vec();
        assert_eq!((n[0], t[0]), (expected, expected), "{a} % {b}");
    }
    for (a, b) in [(-7.5f32, 2.0f32), (7.5, -2.0), (-0.5, 1.0), (3.0, 1.5)] {
        let f = |(a, b): (F32<Trace>, F32<Trace>)| jnp::remainder(a, b);
        let n = jnp::remainder(F32::<Native>::new(a), F32::new(b)).to_vec();
        let t = interpret(f, &(F32::new(a), F32::new(b))).to_vec();
        let expected = a - (a / b).floor() * b;
        assert_eq!((n[0], t[0]), (expected, expected), "{a} % {b}");
    }
    for i in [-1, 0, 2, 3, 4] {
        let f = |i: I32<Trace>| nn::one_hot::<Trace, i32, f32>(i, 4);
        let n = nn::one_hot::<Native, i32, f32>(I32::new(i), 4).to_vec();
        let t = interpret(f, &I32::new(i)).to_vec();
        let expected: Vec<f32> = (0..4).map(|k| if k == i { 1.0 } else { 0.0 }).collect();
        assert_eq!((n.clone(), t), (expected.clone(), expected), "one_hot({i})");
    }
    let v = ruxla_core::Array::<Native, i32>::from_vec(vec![1, 0, 3], [3]);
    let n = nn::one_hot::<Native, i32, f32>(&v, 3).to_vec();
    assert_eq!(n, [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
}

/// The native fast path of `jnp::roll` agrees with the slices and the
/// concatenation (run as IR), for every axis and shifts of any sign.
#[test]
fn rolls_agree() {
    for shape in [vec![5], vec![64], vec![3, 4], vec![2, 3, 4]] {
        let n: usize = shape.iter().product();
        let x = ruxla_core::Array::<Native, i32>::from_vec((0..n as i32).collect(), &shape[..]);
        for axis in 0..shape.len() as i64 {
            for shift in [-9, -1, 0, 1, 2, 3, 7, 64] {
                let f =
                    move |x: ruxla_core::Array<Trace, i32>| ruxla_core::jnp::roll(&x, shift, axis);
                let native = ruxla_core::jnp::roll(&x, shift, axis).to_vec();
                assert_eq!(
                    native,
                    interpret(f, &x).to_vec(),
                    "{shape:?} by {shift} along {axis}"
                );
            }
        }
    }
}

/// The native fast path of a single draw of `random::choice_with_p` agrees
/// with the general computation (run as IR).
#[test]
fn single_weighted_choices_agree() {
    use ruxla_core::{Array, random};
    let weights: [&[f32]; 3] = [
        &[0.9, 0.1],
        &[
            0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0,
        ],
        &[0.1, 0.0, 0.3, 0.2, 0.15, 0.25],
    ];
    for w in weights {
        let p = Array::<Native, f32>::from_slice(w, [w.len()]);
        for seed in 0..50 {
            let key = random::key::<Native>(seed);
            let f = |(k, p): (random::Key<Trace>, Array<Trace, f32>)| {
                let n = p.shape()[0];
                random::choice_with_p(&k, &ruxla_core::jnp::arange::<Trace, i32>(n), [], true, &p)
            };
            let n = w.len();
            let native = random::choice_with_p(
                &key,
                &ruxla_core::jnp::arange::<Native, i32>(n),
                [],
                true,
                &p,
            );
            assert_eq!(
                native.to_vec(),
                interpret(f, &(key, p.clone())).to_vec(),
                "{w:?} with seed {seed}"
            );
        }
    }
}

/// Natively, operands that are both broadcast (`[n, 1]` with `[1, m]`) are
/// combined without materializing the broadcast operands.
#[test]
fn outer_broadcasts() {
    use ruxla_core::{Array, jnp};
    let x = Array::<Native, i32>::from_slice(&[1, 2, 3], [3, 1]);
    let y = Array::<Native, i32>::from_slice(&[10, 20], [1, 2]);
    assert_eq!((&x + &y).to_vec(), [11, 21, 12, 22, 13, 23]);
    let row = Array::<Native, i32>::from_slice(&[2, 3], [2]);
    assert_eq!(
        jnp::equal(&x, &row).to_vec(),
        [false, false, true, false, false, true]
    );
    let a = Array::<Native, i32>::from_slice(&[1, 2, 3, 4], [2, 1, 2]);
    let b = Array::<Native, i32>::from_slice(&[0, 10, 20], [1, 3, 1]);
    assert_eq!(
        (&a + &b).to_vec(),
        [1, 2, 11, 12, 21, 22, 3, 4, 13, 14, 23, 24]
    );
}
