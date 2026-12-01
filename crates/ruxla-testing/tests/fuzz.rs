//! Random well-typed programs give the same results with the interpreter,
//! the native backend, and XLA.

use ruxla_testing::{Rng, compare, pjrt_cpu_client, random_function, run_with_xla};

const PROGRAMS: u64 = 200;
const SIZE: usize = 16;

#[test]
fn native_and_interpreter_agree_on_random_programs() {
    for seed in 0..PROGRAMS {
        let (f, args) = random_function(&mut Rng::new(seed), SIZE);
        f.check().unwrap();
        let interp = ruxla_interp::eval(&f, &args).unwrap();
        let native = ruxla_core::eval_native(&f, &args).unwrap();
        for (n, i) in native.iter().zip(&interp) {
            assert_eq!(n.to_bytes(), i.to_bytes(), "seed {seed}:\n{f}");
        }
    }
}

#[test]
#[ignore = "requires the PJRT CPU plugin"]
fn xla_agrees_on_random_programs() {
    let client = pjrt_cpu_client().expect("the PJRT CPU plugin (scripts/fetch-pjrt-plugins.sh)");
    for seed in 0..PROGRAMS {
        let (f, args) = random_function(&mut Rng::new(seed), SIZE);
        let expected = ruxla_interp::eval(&f, &args).unwrap();
        let actual =
            run_with_xla(&client, &f, &args).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        for (a, e) in actual.iter().zip(&expected) {
            // Differences in the last bits accumulate through the program.
            if let Err(msg) = compare(a, e, 1e-4, 1e-4) {
                panic!("seed {seed}: {msg}\n{f}");
            }
        }
    }
}
