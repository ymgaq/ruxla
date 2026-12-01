//! OpInfo: declarative test samples for primitives, and the checks that run
//! on all of them.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use ruxla_ir::lowering::Target;
use ruxla_ir::{AVal, Atom, DType, Eqn, Function, HostArray, Params, Prim, Value, Var};
use ruxla_pjrt::{Client, Plugin};

use crate::rng::Rng;

/// One test case of a primitive: parameters and arguments.
#[derive(Clone)]
pub struct Sample {
    /// A short description, shown in failure reports.
    pub name: String,
    /// The parameters.
    pub params: Params,
    /// The arguments.
    pub args: Vec<HostArray>,
    /// The expected results, if the sample knows them.
    pub expected: Option<Vec<HostArray>>,
}

impl Sample {
    /// Creates a sample without expected results.
    pub fn new(name: impl Into<String>, params: Params, args: Vec<HostArray>) -> Self {
        Self {
            name: name.into(),
            params,
            args,
            expected: None,
        }
    }

    /// Sets the expected results.
    pub fn expect(mut self, expected: Vec<HostArray>) -> Self {
        self.expected = Some(expected);
        self
    }
}

impl fmt::Debug for Sample {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let avals: Vec<String> = self.args.iter().map(|a| a.aval().to_string()).collect();
        write!(f, "{}({})", self.name, avals.join(", "))
    }
}

/// Creates the samples of a primitive for one element type.
pub type SamplesFn = Arc<dyn Fn(&mut Rng, DType) -> Vec<Sample> + Send + Sync>;

/// The test declaration of one primitive.
#[derive(Clone)]
pub struct OpInfo {
    /// The primitive.
    pub prim: Prim,
    /// The element types whose samples must be accepted. Other types are
    /// tried as well, and checked against XLA when the primitive accepts
    /// them.
    pub dtypes: Vec<DType>,
    /// Creates the samples for one element type.
    pub samples: SamplesFn,
    /// A looser tolerance `(rtol, atol)` for floats against XLA than
    /// [`xla_tolerance`], if needed.
    pub xla_tolerance: Option<(f64, f64)>,
    /// Whether only XLA runs the primitive (`extern_call`): the samples
    /// then carry expected values, against which XLA is checked, and the
    /// interpreter and the native backend are not checked.
    pub xla_only: bool,
}

impl OpInfo {
    /// Creates a declaration.
    pub fn new(
        prim: Prim,
        dtypes: &[DType],
        samples: impl Fn(&mut Rng, DType) -> Vec<Sample> + Send + Sync + 'static,
    ) -> Self {
        Self {
            prim,
            dtypes: dtypes.to_vec(),
            samples: Arc::new(samples),
            xla_tolerance: None,
            xla_only: false,
        }
    }

    /// Sets the tolerance for floats against XLA.
    pub fn xla_tolerance(mut self, rtol: f64, atol: f64) -> Self {
        self.xla_tolerance = Some((rtol, atol));
        self
    }

    /// Marks the primitive as run only by XLA (see [`OpInfo::xla_only`]).
    pub fn xla_only(mut self) -> Self {
        self.xla_only = true;
        self
    }

    /// The name of the primitive.
    pub fn name(&self) -> &'static str {
        self.prim.name()
    }
}

impl fmt::Debug for OpInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpInfo")
            .field("prim", &self.prim.name())
            .field("dtypes", &self.dtypes)
            .finish_non_exhaustive()
    }
}

/// Returns the tolerance `(rtol, atol)` for comparing results of a type
/// with expected values.
pub fn tolerance(dtype: DType) -> (f64, f64) {
    match dtype.real_dtype() {
        DType::F16 => (1e-3, 1e-3),
        DType::BF16 => (1e-2, 1e-2),
        DType::F32 => (1e-6, 1e-6),
        DType::F64 => (1e-12, 1e-12),
        _ => (0.0, 0.0),
    }
}

/// Returns the tolerance `(rtol, atol)` for comparing XLA with the
/// interpreter.
///
/// XLA computes transcendental functions with its own approximations, fuses
/// multiplications and additions, and may reorder sums, so the last bits
/// differ.
pub fn xla_tolerance(dtype: DType) -> (f64, f64) {
    match dtype.real_dtype() {
        DType::F16 => (2e-3, 2e-3),
        DType::BF16 => (2e-2, 2e-2),
        DType::F32 => (1e-5, 1e-6),
        DType::F64 => (1e-12, 1e-12),
        _ => (0.0, 0.0),
    }
}

/// Returns whether two values are equal within a tolerance. NaN equals NaN.
///
/// The parts of complex numbers are compared separately, relative to the
/// larger part of the expected value.
pub fn values_close(actual: Value, expected: Value, rtol: f64, atol: f64) -> bool {
    let close = |a: f64, e: f64, scale: f64| {
        (a.is_nan() && e.is_nan()) || a == e || (a - e).abs() <= atol + rtol * scale
    };
    match (actual, expected) {
        (Value::Float(a), Value::Float(e)) => close(a, e, e.abs()),
        (Value::Complex(ar, ai), Value::Complex(er, ei)) => {
            // The larger finite part.
            let finite = |x: f64| if x.is_finite() { x.abs() } else { 0.0 };
            let scale = finite(er).max(finite(ei));
            close(ar, er, scale) && close(ai, ei, scale)
        }
        (a, e) => a == e,
    }
}

/// Compares two host arrays within a tolerance, describing the first
/// difference.
///
/// # Errors
///
/// Returns a description of the first mismatch in shape, type, or value.
pub fn compare(
    actual: &HostArray,
    expected: &HostArray,
    rtol: f64,
    atol: f64,
) -> Result<(), String> {
    if actual.aval() != expected.aval() {
        return Err(format!(
            "expected {}, got {}",
            expected.aval(),
            actual.aval()
        ));
    }
    for i in 0..actual.size() {
        let (a, e) = (actual.get(i), expected.get(i));
        if !values_close(a, e, rtol, atol) {
            return Err(format!("element {i}: expected {e:?}, got {a:?}"));
        }
    }
    Ok(())
}

/// Compares two host arrays bit for bit.
pub(crate) fn compare_bits(actual: &HostArray, expected: &HostArray) -> Result<(), String> {
    if actual.aval() != expected.aval() {
        return Err(format!(
            "expected {}, got {}",
            expected.aval(),
            actual.aval()
        ));
    }
    let size = actual.dtype().size_in_bytes();
    let (a, e) = (actual.to_bytes(), expected.to_bytes());
    // A NaN matches any NaN (the bits of a NaN that an operation makes are
    // not specified, and depend on how the generic kernels are optimized in
    // the crate that instantiates them).
    let both_nan = |i: usize| match (actual.get(i), expected.get(i)) {
        (Value::Float(x), Value::Float(y)) => x.is_nan() && y.is_nan(),
        (Value::Complex(xr, xi), Value::Complex(yr, yi)) => {
            (xr.to_bits() == yr.to_bits() || (xr.is_nan() && yr.is_nan()))
                && (xi.to_bits() == yi.to_bits() || (xi.is_nan() && yi.is_nan()))
        }
        _ => false,
    };
    match (0..actual.size())
        .find(|&i| a[i * size..(i + 1) * size] != e[i * size..(i + 1) * size] && !both_nan(i))
    {
        None => Ok(()),
        Some(i) => Err(format!(
            "element {i}: expected {:?}, got {:?}",
            expected.get(i),
            actual.get(i)
        )),
    }
}

/// A failed check.
#[derive(Clone, Debug)]
pub struct Failure {
    /// The primitive.
    pub op: &'static str,
    /// The element type of the samples.
    pub dtype: DType,
    /// The sample.
    pub sample: String,
    /// What went wrong.
    pub message: String,
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} [{}] {}: {}",
            self.op, self.dtype, self.sample, self.message
        )
    }
}

/// Runs a closure, turning a panic into an error message.
pub(crate) fn catch<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|e| {
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_else(|| String::from("panic"))
    })
}

/// Builds a function that applies `prim` to arguments of the given types.
///
/// # Errors
///
/// Returns the error of `abstract_eval` if the primitive rejects them.
pub fn single_equation(
    prim: Prim,
    params: &Params,
    in_avals: &[AVal],
) -> ruxla_ir::Result<Function> {
    let out_avals = prim.abstract_eval(in_avals, params)?;
    let invars: Vec<Var> = in_avals.iter().cloned().map(Var::new).collect();
    let outputs: Vec<Var> = out_avals.into_iter().map(Var::new).collect();
    Ok(Function {
        eqns: vec![Eqn {
            prim,
            inputs: invars.iter().cloned().map(Atom::Var).collect(),
            params: params.clone(),
            outputs: outputs.clone(),
            loc: None,
        }],
        invars,
        outvars: outputs.into_iter().map(Atom::Var).collect(),
        ..Function::default()
    })
}

pub(crate) fn sample_function(info: &OpInfo, sample: &Sample) -> Result<Function, String> {
    let avals: Vec<AVal> = sample.args.iter().map(HostArray::aval).collect();
    let f =
        single_equation(info.prim, &sample.params, &avals).map_err(|e| format!("rejected: {e}"))?;
    f.check().map_err(|e| format!("ill-typed IR: {e}"))?;
    Ok(f)
}

/// Checks every sample of `info` for its declared element types with the
/// interpreter and the native backend, and returns the failures.
///
/// For each sample, it checks that:
///
/// 1. the primitive accepts the arguments, and the IR is well typed,
/// 2. the interpreter's results have the types `abstract_eval` predicts,
/// 3. the native backend gives the same results bit for bit,
/// 4. the results match the sample's expected values, if any.
pub fn check_op(info: &OpInfo, seed: u64) -> Vec<Failure> {
    let mut failures = Vec::new();
    let mut rng = Rng::new(seed);
    for &dtype in &info.dtypes {
        let mut fail = |sample: String, message: String| {
            failures.push(Failure {
                op: info.name(),
                dtype,
                sample,
                message,
            });
        };
        let samples = match catch(|| (info.samples)(&mut rng, dtype)) {
            Ok(samples) => samples,
            Err(message) => {
                fail(String::from("(creating samples)"), message);
                continue;
            }
        };
        if samples.is_empty() {
            fail(String::new(), String::from("no samples"));
        }
        for sample in samples {
            if let Err(message) = check_sample(info, &sample) {
                fail(format!("{sample:?}"), message);
            }
        }
    }
    failures
}

fn check_sample(info: &OpInfo, sample: &Sample) -> Result<(), String> {
    let f = sample_function(info, sample)?;
    if info.xla_only {
        if sample.expected.is_none() {
            return Err(String::from(
                "samples of XLA-only primitives need expected values",
            ));
        }
        return match ruxla_interp::eval(&f, &sample.args) {
            Err(_) => Ok(()),
            Ok(_) => Err(String::from("the interpreter runs an XLA-only primitive")),
        };
    }
    let interp =
        catch(|| ruxla_interp::eval(&f, &sample.args))?.map_err(|e| format!("interpreter: {e}"))?;
    for (x, v) in interp.iter().zip(&f.outvars) {
        if x.aval() != v.aval() {
            return Err(format!(
                "the interpreter gives {}, but abstract_eval predicts {}",
                x.aval(),
                v.aval()
            ));
        }
    }
    let native =
        catch(|| ruxla_core::eval_native(&f, &sample.args))?.map_err(|e| format!("native: {e}"))?;
    for (n, i) in native.iter().zip(&interp) {
        compare_bits(n, i).map_err(|e| format!("native differs from the interpreter: {e}"))?;
    }
    if let Some(expected) = &sample.expected {
        for (x, e) in interp.iter().zip(expected) {
            let (rtol, atol) = tolerance(e.dtype());
            compare(x, e, rtol, atol).map_err(|e| format!("wrong result: {e}"))?;
        }
    }
    Ok(())
}

/// Returns a client of the PJRT CPU plugin, or `None` if the plugin is not
/// available.
///
/// The plugin is taken from `RUXLA_PJRT_CPU_PLUGIN`, or from `.cache/pjrt/`
/// in the workspace, where `scripts/fetch-pjrt-plugins.sh` puts it.
pub fn pjrt_cpu_client() -> Option<Client> {
    let path = std::env::var_os("RUXLA_PJRT_CPU_PLUGIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../.cache/pjrt")
                .join(ruxla_core::runtime::Platform::Cpu.plugin_file())
        });
    if !path.exists() {
        return None;
    }
    let plugin = Plugin::load(&path).ok()?;
    // The handlers of the custom calls of linear algebra.
    ruxla_pjrt::linalg::register_handlers(plugin, "Host").ok()?;
    plugin.client().ok()
}

/// Compiles a function with XLA, runs it on `args`, and returns its outputs.
///
/// # Errors
///
/// Returns a description of the failure, including the StableHLO module if
/// it does not compile.
pub fn run_with_xla(
    client: &Client,
    f: &Function,
    args: &[HostArray],
) -> Result<Vec<HostArray>, String> {
    let module =
        ruxla_stablehlo::lower(f, Target::Pjrt).map_err(|e| format!("lowering failed: {e}"))?;
    let exe = client
        .compile(&module)
        .map_err(|e| format!("XLA rejected the module: {e}\n{module}"))?;
    let buffers = args
        .iter()
        .map(|a| client.buffer_from_host_array(a))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    let outputs = exe
        .execute(&buffers.iter().collect::<Vec<_>>())
        .map_err(|e| e.to_string())?;
    outputs
        .iter()
        .map(|b| b.to_host_array().map_err(|e| e.to_string()))
        .collect()
}

/// The result of [`check_op_xla`].
#[derive(Clone, Debug, Default)]
pub struct XlaReport {
    /// The failures.
    pub failures: Vec<Failure>,
    /// The element types that were checked (declared, or accepted by the
    /// primitive).
    pub dtypes: Vec<DType>,
    /// The number of samples run.
    pub samples: usize,
}

/// Checks the samples of `info` against XLA for every element type: the
/// declared ones, and the others that the primitive accepts.
pub fn check_op_xla(info: &OpInfo, seed: u64, client: &Client) -> XlaReport {
    let mut report = XlaReport::default();
    let mut rng = Rng::new(seed);
    for dtype in DType::ALL {
        let declared = info.dtypes.contains(&dtype);
        let Ok(samples) = catch(|| (info.samples)(&mut rng, dtype)) else {
            continue;
        };
        let mut checked = false;
        for sample in samples {
            let f = match sample_function(info, &sample) {
                Ok(f) => f,
                // Undeclared types may be rejected; `check_op` reports
                // declared ones.
                Err(_) => continue,
            };
            checked = true;
            report.samples += 1;
            let result = (|| {
                let expected = if info.xla_only {
                    sample.expected.clone().ok_or("no expected values")?
                } else {
                    catch(|| ruxla_interp::eval(&f, &sample.args))?
                        .map_err(|e| format!("interpreter: {e}"))?
                };
                let actual = run_with_xla(client, &f, &sample.args)?;
                for (a, e) in actual.iter().zip(&expected) {
                    let (rtol, atol) = xla_tolerance(e.dtype());
                    let (rtol, atol) = match info.xla_tolerance {
                        Some((r, a)) if e.dtype().is_inexact() => (rtol.max(r), atol.max(a)),
                        _ => (rtol, atol),
                    };
                    compare(a, e, rtol, atol)
                        .map_err(|e| format!("XLA differs from the interpreter: {e}"))?;
                }
                Ok::<_, String>(())
            })();
            if let Err(message) = result {
                report.failures.push(Failure {
                    op: info.name(),
                    dtype,
                    sample: format!("{sample:?}"),
                    message,
                });
            }
        }
        if checked || declared {
            report.dtypes.push(dtype);
        }
    }
    report
}
