//! The imported environments agree with their original JAX implementations:
//! the trajectories that `python -m ruxla.export` recorded with JAX
//! (`jit` on the CPU) are replayed step by step from the recorded states,
//! with the imported functions in the interpreter and with the compiled
//! environments (`step` and `step_in_place`).
//!
//! Integers and booleans must be equal. Floats may differ in the last bits
//! (XLA fuses multiplications and additions, and multiplies by reciprocals),
//! so they are compared with a relative tolerance (1e-5, or the trajectory's
//! `tolerance`), and the number of floats whose bits differ is printed.
//!
//! With `rollout.json` (`--rollout`), the compiled environments also follow
//! the long trajectories of JAX from the reset, across the ends of episodes,
//! comparing summaries of each step (the reward, the end flags, the sum of
//! the integer leaves of the state, and the sum of the observation).
//!
//! Without exported environments, the tests have nothing to check and pass
//! (they print that they skipped).

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use ruxla_env::compiled::{CompiledAction, CompiledEnv};
use ruxla_env::{ActionSpace, Actions};
use ruxla_env_jax::{DATA_DIR, MODULES, Visitor, visit};
use ruxla_ir::{DType, HostArray};
use serde_json::Value;

fn data_dir() -> PathBuf {
    PathBuf::from(DATA_DIR)
}

fn trajectory(module: &str) -> Value {
    let path = data_dir().join(module).join("trajectory.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).expect("JSON")
}

fn raw(v: &Value) -> HostArray {
    let dtype = DType::from_name(v["dtype"].as_str().expect("dtype")).expect("element type");
    let shape: Vec<usize> = v["shape"]
        .as_array()
        .expect("shape")
        .iter()
        .map(|d| d.as_u64().expect("dimension") as usize)
        .collect();
    let bytes = ruxla_import::base64(v["data"].as_str().expect("data")).expect("base64");
    HostArray::from_bytes(&bytes, shape, dtype).expect("array")
}

fn raws(v: &Value) -> Vec<HostArray> {
    v.as_array().expect("list").iter().map(raw).collect()
}

/// Counts of the compared elements.
#[derive(Default, Debug)]
struct Report {
    elements: usize,
    inexact_floats: usize,
    /// The largest relative difference of floats (as `tolerance`).
    max_error: f64,
    /// Where the largest relative difference is.
    max_at: String,
    /// The relative tolerance of floats (`tolerance` of the trajectory, 1e-5
    /// by default).
    tolerance: f64,
    /// The leaves of the observation and the state not compared (`ignore` of
    /// the trajectory: MJX's contacts and constraints, whose points are not
    /// unique where flat surfaces touch).
    ignore: std::collections::HashSet<usize>,
}

impl Report {
    fn for_trajectory(traj: &Value) -> Self {
        Report {
            tolerance: traj["tolerance"].as_f64().unwrap_or(1e-5),
            ignore: traj["ignore"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|k| k.as_u64())
                        .map(|k| k as usize)
                        .collect()
                })
                .unwrap_or_default(),
            ..Report::default()
        }
    }
}

/// Compares `got` with `want` (exactly, or with a tolerance for floats).
fn compare(
    what: &str,
    got: &HostArray,
    want: &HostArray,
    report: &mut Report,
) -> Result<(), String> {
    if got.aval() != want.aval() {
        return Err(format!(
            "{what}: {:?}, expected {:?}",
            got.aval(),
            want.aval()
        ));
    }
    report.elements += got.size();
    let close = |a: f64, b: f64| {
        a == b || (a.is_nan() && b.is_nan()) || (a - b).abs() <= report.tolerance * b.abs().max(1.0)
    };
    match got.dtype() {
        DType::F32 | DType::F64 | DType::F16 | DType::BF16 => {
            let g = got.convert(DType::F64).to_vec::<f64>().expect("f64");
            let w = want.convert(DType::F64).to_vec::<f64>().expect("f64");
            for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
                if a.to_bits() != b.to_bits() && !(a == b) {
                    report.inexact_floats += 1;
                    if !a.is_nan() && !b.is_nan() {
                        let e = (a - b).abs() / b.abs().max(1.0);
                        if e > report.max_error {
                            report.max_error = e;
                            report.max_at = format!("{what}[{i}]: {a}, expected {b}");
                        }
                    }
                }
                if !close(a, b) {
                    return Err(format!("{what}[{i}]: {a}, expected {b}"));
                }
            }
        }
        _ => {
            if got.to_bytes() != want.to_bytes() {
                let i = (0..got.size())
                    .find(|&i| got.get(i) != want.get(i))
                    .unwrap_or(0);
                return Err(format!(
                    "{what}[{i}]: {:?}, expected {:?}",
                    got.get(i),
                    want.get(i)
                ));
            }
        }
    }
    Ok(())
}

fn compare_all(
    what: &str,
    got: &[HostArray],
    want: &[HostArray],
    report: &mut Report,
) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!(
            "{what}: {} leaves, expected {}",
            got.len(),
            want.len()
        ));
    }
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        if !report.ignore.contains(&k) {
            compare(&format!("{what} {k}"), g, w, report)?;
        }
    }
    Ok(())
}

fn key_of(a: &HostArray) -> [u32; 2] {
    a.to_vec::<u32>()
        .expect("u32 key")
        .try_into()
        .expect("two words")
}

fn action_of<A: CompiledAction>(space: &ActionSpace, a: &HostArray) -> A {
    match space {
        ActionSpace::Discrete(_) => {
            A::from_flat(Actions::Discrete(&a.to_vec::<i32>().expect("i32")), 0)
        }
        ActionSpace::MultiDiscrete(nvec) => {
            let data = a.to_vec::<i32>().expect("i32");
            A::from_flat(
                Actions::MultiDiscrete {
                    data: &data,
                    dim: nvec.len(),
                },
                0,
            )
        }
        ActionSpace::Box { .. } => {
            let data = a.to_vec::<f32>().expect("f32");
            A::from_flat(
                Actions::Continuous {
                    data: &data,
                    dim: a.size(),
                },
                0,
            )
        }
    }
}

fn scalar<T: ruxla_ir::Element>(v: T) -> HostArray {
    HostArray::scalar(v)
}

/// Replays a trajectory with a compiled environment.
struct Compiled<'a> {
    traj: &'a Value,
    report: Report,
}

impl Visitor for Compiled<'_> {
    type Output = Result<(), String>;

    fn visit<E: CompiledEnv>(&mut self, _: &str, env: &E) -> Self::Output {
        let space = env.action_space();
        let reset = &self.traj["reset"];
        let (obs, state) = env.reset(key_of(&raw(&reset["key"])));
        let mut got = env.obs_leaves(&obs);
        got.extend(env.state_leaves(&state));
        compare_all("reset", &got, &raws(&reset["outputs"]), &mut self.report)?;
        let no = got.len() - env.state_leaves(&state).len();
        for (i, step) in self.traj["steps"]
            .as_array()
            .expect("steps")
            .iter()
            .enumerate()
        {
            let key = key_of(&raw(&step["key"]));
            let state = env.state_from_leaves(&raws(&step["state"]));
            let action: E::Action = action_of(&space, &raw(&step["action"]));
            let want = raws(&step["outputs"]);
            let s = env.step(key, &state, action);
            let mut got = env.obs_leaves(&s.obs);
            got.extend(env.state_leaves(&s.state));
            got.extend([scalar(s.reward), scalar(s.terminated), scalar(s.truncated)]);
            got.extend(env.obs_leaves(&s.final_observation));
            got.push(scalar(s.discount));
            compare_all(&format!("step {i}"), &got, &want, &mut self.report)?;
            // The step in place gives the same observation, state, and
            // scalars.
            let mut st = state.clone();
            let mut o = s.obs.clone();
            let info = env.step_in_place(key, &mut st, action, &mut o);
            let mut got = env.obs_leaves(&o);
            got.extend(env.state_leaves(&st));
            got.extend([
                scalar(info.reward),
                scalar(info.terminated),
                scalar(info.truncated),
            ]);
            let ns = env.state_leaves(&st).len();
            compare_all(
                &format!("step {i} in place"),
                &got,
                &want[..no + ns + 3],
                &mut self.report,
            )?;
        }
        Ok(())
    }
}

/// The steps of each trajectory that the interpreter replays: the first of
/// them, which run the same code as the rest (the compiled environments
/// replay all of them); the interpreter is slow on large environments.
const INTERPRETED_STEPS: usize = 20;

/// Replays the first [`INTERPRETED_STEPS`] steps of a trajectory with the
/// imported functions in the interpreter.
fn interpret(dir: &Path, traj: &Value, report: &mut Report) -> Result<(), String> {
    let f = ruxla_env::jax_env::load_functions(dir).map_err(|e| e.to_string())?;
    let reset = &traj["reset"];
    let out = ruxla_interp::eval(&f.reset, &[raw(&reset["key"])]).map_err(|e| e.to_string())?;
    compare_all("reset", &out, &raws(&reset["outputs"]), report)?;
    let steps = traj["steps"].as_array().expect("steps");
    for (i, step) in steps.iter().take(INTERPRETED_STEPS).enumerate() {
        let mut args = vec![raw(&step["key"])];
        args.extend(raws(&step["state"]));
        args.push(raw(&step["action"]));
        let out = ruxla_interp::eval(&f.step, &args).map_err(|e| format!("step {i}: {e}"))?;
        compare_all(&format!("step {i}"), &out, &raws(&step["outputs"]), report)?;
    }
    Ok(())
}

/// Runs `check` on every module (`None`: nothing to check), a few modules at
/// a time on threads with large stacks (the compiled environments keep their
/// arrays on the stack, which the large ones overflow in debug builds), and
/// prints the results in the order of the modules.
///
/// # Panics
///
/// Panics if a check fails.
fn check_modules(check: impl Fn(&'static str) -> Option<Result<String, String>> + Sync) {
    let modules = MODULES;
    if modules.is_empty() {
        println!(
            "skipped: no exported environments in {} (see python -m ruxla.export)",
            data_dir().display()
        );
        return;
    }
    // The largest exports first (the longest checks start early).
    let size =
        |m: &str| std::fs::metadata(data_dir().join(m).join("step.json")).map_or(0, |x| x.len());
    let mut order: Vec<usize> = (0..modules.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(size(modules[i])));
    let next = AtomicUsize::new(0);
    let results = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    std::thread::scope(|s| {
        for _ in 0..threads {
            std::thread::Builder::new()
                .stack_size(1 << 30)
                .spawn_scoped(s, || {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&i) = order.get(i) else {
                            break;
                        };
                        let module = modules[i];
                        let start = std::time::Instant::now();
                        if let Some(r) = check(module) {
                            let secs = start.elapsed().as_secs_f64();
                            results.lock().expect("results").push((i, module, r, secs));
                        }
                    }
                })
                .expect("a thread");
        }
    });
    let mut results = results.into_inner().expect("results");
    results.sort_by_key(|&(i, ..)| i);
    let mut failed = Vec::new();
    for (_, module, r, secs) in results {
        match r {
            Ok(summary) => println!("{module}: {summary} [{secs:.1}s]"),
            Err(e) => {
                println!("{module}: FAILED: {e} [{secs:.1}s]");
                failed.push(module);
            }
        }
    }
    assert!(failed.is_empty(), "failed: {failed:?}");
}

#[test]
fn compiled_environments_agree_with_jax() {
    check_modules(|module| {
        let traj = trajectory(module);
        if let Some(why) = traj["unverifiable"].as_str() {
            return Some(Ok(format!("not compared: {why}")));
        }
        let mut c = Compiled {
            traj: &traj,
            report: Report::for_trajectory(&traj),
        };
        let result = visit(module, &mut c).expect("a compiled module");
        Some(result.map(|()| {
            format!(
                "{} elements, {} floats with other bits (largest relative difference {:.1e} at {})",
                c.report.elements, c.report.inexact_floats, c.report.max_error, c.report.max_at
            )
        }))
    });
}

#[test]
fn interpreted_environments_agree_with_jax() {
    check_modules(|module| {
        let traj = trajectory(module);
        if let Some(why) = traj["unverifiable"].as_str() {
            return Some(Ok(format!("not compared: {why}")));
        }
        let mut report = Report::for_trajectory(&traj);
        let result = interpret(&data_dir().join(module), &traj, &mut report);
        Some(result.map(|()| {
            format!(
                "{} elements, {} floats with other bits (largest relative difference {:.1e} at {})",
                report.elements, report.inexact_floats, report.max_error, report.max_at
            )
        }))
    });
}

/// The wrapping `i64` sum of the integer and boolean leaves.
fn int_sum(leaves: &[HostArray]) -> i64 {
    let mut sum = 0i64;
    for a in leaves {
        let dtype = a.dtype();
        if dtype.is_float() || dtype.is_complex() {
            continue;
        }
        let v = a.convert(DType::I64).to_vec::<i64>().expect("i64");
        for x in v {
            sum = sum.wrapping_add(x);
        }
    }
    sum
}

/// The sum of the elements of the leaves, as `f64`.
fn f64_sum(leaves: &[HostArray]) -> f64 {
    leaves
        .iter()
        .map(|a| {
            a.convert(DType::F64)
                .to_vec::<f64>()
                .expect("f64")
                .iter()
                .sum::<f64>()
        })
        .sum()
}

/// Follows a long trajectory of JAX (`rollout.json`) with a compiled
/// environment: the same keys (from `key(0)`) and actions, comparing the
/// summaries of each step. Returns the steps and the ended episodes.
struct Rollout<'a>(&'a Value);

impl Visitor for Rollout<'_> {
    type Output = Result<(usize, usize), String>;

    fn visit<E: CompiledEnv>(&mut self, _: &str, env: &E) -> Self::Output {
        let r = self.0;
        let list = |k: &str| r[k].as_array().unwrap_or_else(|| panic!("{k}")).clone();
        let (actions, rewards) = (list("actions"), list("reward"));
        let (terms, truncs) = (list("terminated"), list("truncated"));
        let (ints, obs_sums) = (list("int_sum"), list("obs_sum"));
        let space = env.action_space();
        let (key, reset_key) = ruxla_env::compiled::split_key(ruxla_env::compiled::key(0));
        let mut key = key;
        let (_, mut state) = env.reset(reset_key);
        let mut ended = 0;
        for i in 0..actions.len() {
            let (next, sub) = ruxla_env::compiled::split_key(key);
            key = next;
            let action: E::Action = action_of(&space, &raw(&actions[i]));
            let s = env.step(sub, &state, action);
            let want_reward = rewards[i].as_f64().expect("reward") as f32;
            let want_term = terms[i].as_bool().expect("terminated");
            let want_trunc = truncs[i].as_bool().expect("truncated");
            let want_int = ints[i].as_i64().expect("int_sum");
            let want_obs = obs_sums[i].as_f64().expect("obs_sum");
            let got_int = int_sum(&env.state_leaves(&s.state));
            let got_obs = f64_sum(&env.obs_leaves(&s.obs));
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-4 * a.abs().max(b.abs()) + 1e-3;
            if s.terminated != want_term
                || s.truncated != want_trunc
                || got_int != want_int
                || !close(f64::from(s.reward), f64::from(want_reward))
                || !close(got_obs, want_obs)
            {
                return Err(format!(
                    "step {i}: (reward, terminated, truncated, int sum, obs sum) = ({}, {}, {}, {got_int}, {got_obs}), expected ({want_reward}, {want_term}, {want_trunc}, {want_int}, {want_obs})",
                    s.reward, s.terminated, s.truncated
                ));
            }
            ended += usize::from(want_term || want_trunc);
            state = s.state;
        }
        Ok((actions.len(), ended))
    }
}

#[test]
fn compiled_environments_follow_long_jax_trajectories() {
    check_modules(|module| {
        let path = data_dir().join(module).join("rollout.json");
        let text = std::fs::read_to_string(&path).ok()?;
        let r: Value = serde_json::from_str(&text).expect("JSON");
        let result = visit(module, &mut Rollout(&r)).expect("a compiled module");
        Some(result.map(|(steps, ended)| format!("{steps} steps, {ended} episodes ended")))
    });
}
