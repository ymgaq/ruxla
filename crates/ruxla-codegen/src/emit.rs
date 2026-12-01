//! Rust code from the IR: a function of fixed-size arrays and scalars.
//!
//! Values of one element are Rust scalars, other arrays are `[T; N]` in
//! row-major order (inputs by reference, results by value). Elementwise
//! operations call the scalar operations of `ruxla-kernels` (or the Rust
//! operators with the same semantics), so the results are those of the
//! interpreter. Data movement (broadcasts, slices, concatenation, gathers
//! and scatters with constant or single start indices, ...) is compiled to
//! copies: the positions are found by evaluating the operation on arrays
//! of position codes ("probes") at generation time. Operations without a
//! specialized emission call the interpreter on the equation.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;

use ruxla_interp::Interp;
use ruxla_ir::{
    AVal, Atom, DType, DTypeKind, Eqn, Function, GatherScatterMode, HostArray, Params, Var,
};
use ruxla_kernels::{BinaryOp, CompareOp, UnaryOp};

/// An error of code generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

type Result<T> = std::result::Result<T, Error>;

fn err<T>(m: impl Into<String>) -> Result<T> {
    Err(Error(m.into()))
}

/// The largest array (in elements) that generated code keeps on the stack.
const MAX_ARRAY: usize = 1 << 24;

/// The size in bytes from which a local array is on the heap (`rt::Heap`)
/// instead of the stack: the large intermediate arrays (Waymax's pairs of
/// objects) would overflow a thread's stack.
const HEAP_BYTES: usize = 256 * 1024;

/// The largest convolution (the result's elements times the kernel's)
/// compiled as a table of its products instead of a call of the kernel
/// (Jumanji's Connector convolves its 10 x 10 grid with a 3 x 3 kernel for
/// each agent at every reset, which the kernel's general loops and
/// allocations made slow).
const CONV_TABLE_TERMS: usize = 4096;

/// The largest generated body (in bytes of source) marked `#[inline]`.
const INLINE_BYTES: usize = 16 * 1024;

/// The size (in bytes) from which a constant array is written to a binary
/// file and read with `include_bytes!` instead of a list of literals, when
/// the code is generated in a build script ([`blob_dir`]): rustc parses and
/// checks a literal of every element, and Waymax's scenario (61 MB of
/// literals) took 20 minutes to compile.
const BLOB_BYTES: usize = 16 * 1024;

/// The directory of the binary files of large constant arrays: a directory
/// in the build script's `OUT_DIR` (the generated code is compiled in the
/// same crate), or `None` outside a build script (the arrays are literals).
fn blob_dir() -> Option<std::path::PathBuf> {
    let dir = std::path::PathBuf::from(std::env::var_os("OUT_DIR")?).join("ruxla-consts");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

/// How a variable is referred to in the generated code.
#[derive(Clone, Debug)]
struct Name {
    expr: String,
    /// A reference to an array (an input of the function).
    is_ref: bool,
}

/// How a generated function takes an input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input {
    /// Scalars by value, arrays by reference (`&[T; N]`).
    Default,
    /// By mutable reference (`&mut T` or `&mut [T; N]`), so that an output
    /// can be written back into it ([`Output::Into`]).
    Mut,
}

/// How a generated function gives an output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    /// In the returned tuple.
    Return,
    /// Written to an argument `&mut T` (after the inputs, in the order of
    /// the outputs).
    Write,
    /// Written into the input of this index (which must be [`Input::Mut`]).
    Into(usize),
}

/// The arguments and results of a generated function: by default, inputs
/// by value or reference and outputs in the returned tuple.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Signature {
    /// How each input is taken (missing ones: [`Input::Default`]).
    pub inputs: Vec<Input>,
    /// How each output is given (missing ones: [`Output::Return`]).
    pub outputs: Vec<Output>,
}

/// Generates a Rust function `name` that computes `f`: arguments are the
/// inputs of `f` (scalars by value, arrays as `&[T; N]`), and the result is
/// the tuple of its outputs.
///
/// # Errors
///
/// Returns an error for element types or operations that cannot be
/// generated (complex numbers, arrays of more than 2^20 elements).
pub fn emit_function(name: &str, f: &Function) -> Result<String> {
    emit_function_with(name, f, &Signature::default())
}

/// [`emit_function`] with the arguments and results of `sig`.
///
/// # Errors
///
/// As [`emit_function`], and for a signature that writes into an input
/// that is not taken by mutable reference.
pub fn emit_function_with(name: &str, f: &Function, sig: &Signature) -> Result<String> {
    emit(name, f, sig, None)
}

/// The constant arrays of generated functions, shared by the functions of a
/// module: each distinct array becomes one `static` (named by a hash of its
/// type and elements), which [`ConstPool::code`] defines for the module
/// instead of each function defining its own copies.
#[derive(Clone, Debug, Default)]
pub struct ConstPool {
    defs: BTreeMap<String, String>,
    /// The outlined functions of the module, by their code (with the name
    /// left out): the same body in several functions (`step` and the step
    /// with the final observation) is one function.
    outlined: HashMap<String, String>,
    /// The definitions of the outlined functions, in the order made.
    outlined_code: Vec<String>,
}

impl ConstPool {
    /// An empty pool.
    pub fn new() -> Self {
        Self::default()
    }

    /// The definitions of the arrays (`static` items, one per line), to put
    /// in the module of the functions.
    pub fn code(&self) -> String {
        let mut s = String::new();
        for d in self.defs.values() {
            s.push_str(d);
            s.push('\n');
        }
        // Each outlined function in a module of its own: rustc forms the
        // codegen units of a crate by modules, so the large outlined bodies
        // of one environment are optimized by LLVM in parallel instead of in
        // one unit.
        for f in &self.outlined_code {
            let name = f
                .split("pub fn ")
                .nth(1)
                .and_then(|r| r.split('(').next())
                .unwrap_or_default();
            if name.is_empty() {
                s.push_str(f);
                continue;
            }
            s.push_str(&format!(
                "mod {name}_m {{\nuse super::*;\n{f}}}\nuse {name}_m::{name};\n"
            ));
        }
        s
    }

    /// Whether the pool has no arrays.
    pub fn is_empty(&self) -> bool {
        self.defs.is_empty()
    }
}

/// [`emit_function_with`] whose constant arrays go to `pool` (defined once
/// by [`ConstPool::code`] for all the functions that share it).
///
/// # Errors
///
/// As [`emit_function_with`].
pub fn emit_function_pooled(
    name: &str,
    f: &Function,
    sig: &Signature,
    pool: &mut ConstPool,
) -> Result<String> {
    emit(name, f, sig, Some(pool))
}

thread_local! {
    /// The emitter's optimizations to skip (ablation; set by
    /// [`crate::compile`] and its variants from [`crate::Options::skip`]).
    static SKIP: std::cell::Cell<crate::Skip> = const { std::cell::Cell::new(crate::Skip {
        select_branches: false,
        masked_scatters: false,
        scalarize: false,
        passthrough: false,
        fusion: false,
        views: false,
        in_place: false,
    }) };
}

/// Runs `f` with the emitter's optimizations of `skip` skipped.
pub(crate) fn with_skip<T>(skip: crate::Skip, f: impl FnOnce() -> T) -> T {
    let old = SKIP.with(|s| s.replace(skip));
    let r = f();
    SKIP.with(|s| s.set(old));
    r
}

fn skip() -> crate::Skip {
    SKIP.with(std::cell::Cell::get)
}

fn emit(name: &str, f: &Function, sig: &Signature, pool: Option<&mut ConstPool>) -> Result<String> {
    let split = split_straight_line(f);
    let f = &split;
    let mut e = Emitter {
        pooled: pool.is_some(),
        known_outlined: pool
            .as_ref()
            .map(|p| p.outlined.clone())
            .unwrap_or_default(),
        ..Emitter::default()
    };
    let mut args = Vec::new();
    let input = |k: usize| sig.inputs.get(k).copied().unwrap_or(Input::Default);
    let output = |k: usize| sig.outputs.get(k).copied().unwrap_or(Output::Return);
    for (k, v) in f.invars.iter().enumerate() {
        let ty = e.ty(v.aval())?;
        let arg = format!("a{k}");
        let (decl, is_ref) = match input(k) {
            Input::Mut => (format!("{arg}: &mut {ty}"), true),
            Input::Default if size(v.aval()) == 1 => (format!("{arg}: {ty}"), false),
            Input::Default => (format!("{arg}: &{ty}"), true),
        };
        args.push(decl);
        if input(k) == Input::Mut {
            e.mut_inputs.insert(v.id());
        }
        e.names.insert(v.id(), Name { expr: arg, is_ref });
    }
    let mut returns = Vec::new();
    for (k, a) in f.outvars.iter().enumerate() {
        match output(k) {
            Output::Return => returns.push(e.ty(&a.aval())?),
            Output::Write => args.push(format!("o{k}: &mut {}", e.ty(&a.aval())?)),
            Output::Into(j) if input(j) == Input::Mut => {}
            Output::Into(j) => {
                return err(format!("output {k} into input {j}, which is not mutable"));
            }
        }
    }
    // Outputs written to arguments and used for nothing else are computed
    // directly into them.
    let mut uses: HashMap<u64, usize> = HashMap::new();
    for eq in &f.eqns {
        for a in &eq.inputs {
            if let Atom::Var(v) = a {
                *uses.entry(v.id()).or_default() += 1;
            }
        }
    }
    for a in &f.outvars {
        if let Atom::Var(v) = a {
            *uses.entry(v.id()).or_default() += 1;
        }
    }
    let defined: HashSet<u64> = f
        .eqns
        .iter()
        .flat_map(|eq| eq.outputs.iter().map(Var::id))
        .collect();
    for (k, a) in f.outvars.iter().enumerate() {
        if output(k) == Output::Write
            && let Atom::Var(v) = a
            && defined.contains(&v.id())
            && uses.get(&v.id()) == Some(&1)
        {
            e.targets
                .insert(reshape_source(f, v.id(), &uses), format!("o{k}"));
        }
    }
    // An output written back into an input whose old value nothing reads
    // after the output's equation: computed directly into the input.
    let mut root: HashMap<u64, u64> = HashMap::new();
    for eq in &f.eqns {
        if eq.prim.name() == "reshape"
            && let Atom::Var(v) = &eq.inputs[0]
        {
            let r = *root.get(&v.id()).unwrap_or(&v.id());
            root.insert(eq.outputs[0].id(), r);
        }
    }
    let mut last_read: HashMap<u64, usize> = HashMap::new();
    let mut def_pos: HashMap<u64, usize> = HashMap::new();
    for (p, eq) in f.eqns.iter().enumerate() {
        for a in &eq.inputs {
            if let Atom::Var(v) = a {
                last_read.insert(*root.get(&v.id()).unwrap_or(&v.id()), p);
            }
        }
        for o in &eq.outputs {
            def_pos.insert(o.id(), p);
        }
    }
    let output_ids: HashSet<u64> = f
        .outvars
        .iter()
        .filter_map(|a| match a {
            Atom::Var(v) => Some(*root.get(&v.id()).unwrap_or(&v.id())),
            Atom::Lit(_) => None,
        })
        .collect();
    for (k, a) in f.outvars.iter().enumerate() {
        if let Output::Into(j) = output(k)
            && let Atom::Var(v) = a
            && uses.get(&v.id()) == Some(&1)
            && let Some(&p) = def_pos.get(&v.id())
        {
            let iv = f.invars[j].id();
            if !skip().in_place
                && last_read.get(&iv).is_none_or(|&r| r <= p)
                && !output_ids.contains(&iv)
            {
                e.targets.insert(v.id(), format!("a{j}"));
                e.into_targets.insert(v.id());
            }
        }
    }
    e.indent = 1;
    e.function_body(f)?;
    // The outputs written into inputs that other outputs still read are
    // copied first: the inputs themselves, and values that live in an
    // input's storage (updated in place).
    let written: HashMap<u64, usize> = (0..f.outvars.len())
        .filter_map(|k| match output(k) {
            Output::Into(j) => Some((f.invars[j].id(), k)),
            _ => None,
        })
        .collect();
    // An output whose storage is an input (an input updated in place, a
    // scatter into it for example) is read through the input's name, so it
    // is copied first too where another output overwrites that input.
    let overwritten: HashMap<String, usize> = (0..f.outvars.len())
        .filter_map(|k| match (output(k), &f.outvars[k]) {
            (Output::Into(j), Atom::Var(var))
                if var.id() == f.invars[j].id()
                    || e.names
                        .get(&var.id())
                        .is_some_and(|n| n.expr == format!("a{j}")) =>
            {
                None
            }
            (Output::Into(j), _) => Some((format!("a{j}"), k)),
            _ => None,
        })
        .collect();
    let mut results = Vec::new();
    let mut writes = Vec::new();
    for (k, a) in f.outvars.iter().enumerate() {
        let mut v = e.val(a)?;
        if let Atom::Var(var) = a
            && let Some(w) = written.get(&var.id()).copied().or_else(|| {
                e.names
                    .get(&var.id())
                    .and_then(|n| overwritten.get(&n.expr).copied())
            })
            && w != k
        {
            let t = format!("t{k}");
            e.line(format!("let {t} = {v};"));
            v = t;
        }
        match output(k) {
            Output::Return => results.push(v),
            Output::Write => {
                let done = matches!(a, Atom::Var(var)
                    if e.names.get(&var.id()).is_some_and(|n| n.expr == format!("o{k}")));
                if !done {
                    writes.push(format!("*o{k} = {v};"));
                }
            }
            Output::Into(j) => {
                // Unchanged (or updated in place): nothing to write.
                let same = matches!(a, Atom::Var(var)
                    if var.id() == f.invars[j].id()
                        || e.names.get(&var.id()).is_some_and(|n| n.expr == format!("a{j}")));
                if !same {
                    writes.push(format!("*a{j} = {v};"));
                }
            }
        }
    }
    for w in writes {
        e.line(w);
    }
    let mut s = String::new();
    writeln!(
        s,
        "#[allow(unused, unused_comparisons, clippy::all, non_snake_case, unused_parens, unused_mut, unused_variables)]"
    )
    .ok();
    // Small functions may be inlined into their callers in other crates (a
    // call costs about as much as CartPole's step); large ones are compiled
    // once, in their own crate, not again in every crate that calls them.
    if e.out.len() <= INLINE_BYTES {
        writeln!(s, "#[inline]").ok();
    }
    writeln!(
        s,
        "pub fn {name}({}) -> ({}) {{",
        args.join(", "),
        tuple_types(&returns)
    )
    .ok();
    match pool {
        Some(pool) => {
            for (k, d) in std::mem::take(&mut e.pool) {
                pool.defs.entry(k).or_insert(d);
            }
            pool.outlined.extend(std::mem::take(&mut e.known_outlined));
            pool.outlined_code.extend(std::mem::take(&mut e.outlined));
        }
        None => {
            // The function's own constant arrays, at the top of its body.
            for d in e.pool.values() {
                writeln!(s, "    {d}").ok();
            }
        }
    }
    s.push_str(&e.out);
    writeln!(s, "    ({})", tuple_values(&results)).ok();
    writeln!(s, "}}").ok();
    for o in &e.outlined {
        s.push_str(o);
    }
    Ok(s)
}

/// The size (in equations, with those of nested bodies) from which a loop
/// body or a branch is a function of its own: rustc's time grows faster than
/// the size of a function (Brax's Humanoid made one function of 33,000
/// lines), and a call costs little next to such a body.
pub(crate) const OUTLINE_EQNS: usize = 1500;

/// The number of equations (not counting those of nested bodies) from which
/// the equations of a function are split into pieces
/// ([`split_straight_line`]): long straight code, not a few equations with
/// large bodies (Craftax's step, whose arrays would be copied between
/// pieces at every step).
const SPLIT_EQNS: usize = 8000;

/// The number of equations of each piece of a split function.
const CHUNK_EQNS: usize = 4000;

/// A large function (from [`SPLIT_EQNS`]) with its equations in pieces of
/// about [`CHUNK_EQNS`], each the one branch of a conditional on the index 0
/// (which [`Emitter::body_results`] makes a function of its own): Brax's and
/// Playground's resets and physics steps are tens of thousands of equations
/// without loops. A piece takes the variables it uses (its constants copied)
/// and gives those that later equations use. The last piece stays in place.
fn split_straight_line(f: &Function) -> Function {
    if f.eqns.len() < SPLIT_EQNS {
        return f.clone();
    }
    // The pieces: [start, end) of CHUNK_EQNS equations, the rest left in place.
    let mut pieces = Vec::new();
    let (mut start, mut acc) = (0, 0);
    for i in 0..f.eqns.len() {
        acc += 1;
        if acc >= CHUNK_EQNS && i + 1 < f.eqns.len() {
            pieces.push((start, i + 1));
            start = i + 1;
            acc = 0;
        }
    }
    if pieces.is_empty() {
        return f.clone();
    }
    // The last equation that uses each variable (outputs count as after all).
    let n = f.eqns.len();
    let mut last_use: HashMap<u64, usize> = HashMap::new();
    for (i, e) in f.eqns.iter().enumerate() {
        for a in &e.inputs {
            if let Atom::Var(v) = a {
                last_use.insert(v.id(), i);
            }
        }
    }
    for a in &f.outvars {
        if let Atom::Var(v) = a {
            last_use.insert(v.id(), n);
        }
    }
    let consts: HashMap<u64, HostArray> = f
        .constvars
        .iter()
        .map(|(v, x)| (v.id(), x.clone()))
        .collect();
    let mut subst: HashMap<u64, Atom> = HashMap::new();
    let sub = |a: &Atom, subst: &HashMap<u64, Atom>| match a {
        Atom::Var(v) => subst.get(&v.id()).cloned().unwrap_or_else(|| a.clone()),
        Atom::Lit(_) => a.clone(),
    };
    let mut eqns = Vec::new();
    let mut next = 0;
    for &(a, b) in &pieces {
        let piece = &f.eqns[a..b];
        let defined: HashSet<u64> = piece
            .iter()
            .flat_map(|e| e.outputs.iter().map(Var::id))
            .collect();
        let mut inputs: Vec<Var> = Vec::new();
        let mut piece_consts: Vec<(Var, HostArray)> = Vec::new();
        let mut seen = HashSet::new();
        for e in piece {
            for x in &e.inputs {
                if let Atom::Var(v) = x
                    && !defined.contains(&v.id())
                    && seen.insert(v.id())
                {
                    match consts.get(&v.id()) {
                        Some(c) => piece_consts.push((v.clone(), c.clone())),
                        None => inputs.push(v.clone()),
                    }
                }
            }
        }
        let outputs: Vec<Var> = piece
            .iter()
            .flat_map(|e| e.outputs.iter())
            .filter(|o| last_use.get(&o.id()).is_some_and(|&u| u >= b))
            .cloned()
            .collect();
        let branch = Function {
            constvars: piece_consts,
            invars: inputs.clone(),
            eqns: piece.to_vec(),
            outvars: outputs.iter().cloned().map(Atom::from).collect(),
        };
        let fresh: Vec<Var> = outputs.iter().map(|o| Var::new(o.aval().clone())).collect();
        let mut operands = vec![Atom::Lit(ruxla_ir::Literal::new(HostArray::scalar(0i32)))];
        operands.extend(inputs.iter().map(|v| sub(&Atom::from(v.clone()), &subst)));
        eqns.push(Eqn {
            prim: ruxla_prims::COND,
            inputs: operands,
            params: Params::Cond {
                branches: vec![std::sync::Arc::new(branch)],
            },
            outputs: fresh.clone(),
            loc: None,
        });
        for (o, v) in outputs.iter().zip(fresh) {
            subst.insert(o.id(), v.into());
        }
        next = b;
    }
    for e in &f.eqns[next..] {
        let mut e = e.clone();
        e.inputs = e.inputs.iter().map(|a| sub(a, &subst)).collect();
        eqns.push(e);
    }
    Function {
        constvars: f.constvars.clone(),
        invars: f.invars.clone(),
        eqns,
        outvars: f.outvars.iter().map(|a| sub(a, &subst)).collect(),
    }
}

/// The equations of `f` and of the bodies and branches it contains.
fn count_eqns(f: &Function) -> usize {
    f.eqns
        .iter()
        .map(|e| {
            1 + match &e.params {
                Params::Cond { branches } => branches.iter().map(|b| count_eqns(b)).sum(),
                Params::While { cond, body, .. } => count_eqns(cond) + count_eqns(body),
                Params::Scan { body, .. } => count_eqns(body),
                _ => 0,
            }
        })
        .sum()
}

/// `code` with its variables (`v` and the variable's number) renumbered in
/// the order they appear, so that the same body optimized in two functions
/// (with other variable numbers) gives the same code.
fn canonical_vars(code: &str) -> String {
    let b = code.as_bytes();
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut map: HashMap<&str, usize> = HashMap::new();
    let mut out = String::with_capacity(code.len());
    let mut i = 0;
    let mut last = 0;
    while i < b.len() {
        if b[i] == b'v'
            && (i == 0 || !ident(b[i - 1]))
            && i + 1 < b.len()
            && b[i + 1].is_ascii_digit()
        {
            let mut j = i + 1;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            let n = map.len();
            let k = *map.entry(&code[i + 1..j]).or_insert(n);
            out.push_str(&code[last..i]);
            write!(out, "v{k}").ok();
            last = j;
            i = j;
        } else {
            i += 1;
        }
    }
    out.push_str(&code[last..]);
    out
}

/// A unique name of an outlined function in the generated code.
fn outlined_name() -> String {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    format!(
        "outlined_{}",
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    )
}

/// The variable whose elements `id` has through `reshape`s of variables
/// that nothing else uses (`id` itself if none): a destination of `id` is
/// also that variable's, since a `reshape` names the same storage.
fn reshape_source(f: &Function, mut id: u64, uses: &HashMap<u64, usize>) -> u64 {
    loop {
        let source = f
            .eqns
            .iter()
            .find_map(|e| match (&e.inputs[..], e.prim.name()) {
                ([Atom::Var(u)], "reshape")
                    if e.outputs[0].id() == id
                        && uses.get(&u.id()) == Some(&1)
                        && f.eqns
                            .iter()
                            .any(|d| d.outputs.iter().any(|o| o.id() == u.id())) =>
                {
                    Some(u.id())
                }
                _ => None,
            });
        match source {
            Some(u) => id = u,
            None => return id,
        }
    }
}

fn tuple_types(ts: &[String]) -> String {
    if ts.is_empty() {
        String::new()
    } else if ts.len() == 1 {
        format!("{},", ts[0])
    } else {
        ts.join(", ")
    }
}

fn tuple_values(vs: &[String]) -> String {
    tuple_types(vs)
}

fn size(aval: &AVal) -> usize {
    aval.shape.size()
}

fn strides(dims: &[usize]) -> Vec<usize> {
    let mut st = vec![1; dims.len()];
    for d in (0..dims.len().saturating_sub(1)).rev() {
        st[d] = st[d + 1] * dims[d + 1];
    }
    st
}

/// The Rust type of elements of `dtype`.
pub fn elem_ty(dtype: DType) -> Result<&'static str> {
    Ok(match dtype {
        DType::Bool => "bool",
        DType::I8 => "i8",
        DType::I16 => "i16",
        DType::I32 => "i32",
        DType::I64 => "i64",
        DType::U8 => "u8",
        DType::U16 => "u16",
        DType::U32 => "u32",
        DType::U64 => "u64",
        DType::F16 => "rt::f16",
        DType::BF16 => "rt::bf16",
        DType::F32 => "f32",
        DType::F64 => "f64",
        other => return err(format!("element type {other} is not supported")),
    })
}

/// Whether the element type is a Rust primitive (with its operators).
fn primitive(dtype: DType) -> bool {
    !matches!(dtype, DType::F16 | DType::BF16) && !dtype.is_complex()
}

fn is_float(dtype: DType) -> bool {
    dtype.kind() == DTypeKind::Float
}

fn is_int(dtype: DType) -> bool {
    dtype.is_int()
}

/// A Rust expression of element `i` of `x`.
/// Whether an expression is a literal of [`elem_lit`] (which may be
/// repeated freely).
fn is_literal(x: &str) -> bool {
    let body = x.trim_start_matches(['(', '-']);
    x == "true"
        || x == "false"
        || body.starts_with(|c: char| c.is_ascii_digit())
        || ((x.starts_with("f32::from_bits(") || x.starts_with("f64::from_bits("))
            && !x[15..].contains(['(', ' ']))
}

fn elem_lit(x: &HostArray, i: usize) -> Result<String> {
    macro_rules! int {
        ($t:ty, $s:literal) => {{
            let v = x.as_slice::<$t>().map_err(|e| Error(e.to_string()))?[i];
            // Unsigned types expand the macro too, where the test is always false.
            #[allow(unused_comparisons)]
            let neg = v < 0;
            if neg {
                format!(concat!("({}", $s, ")"), v)
            } else {
                format!(concat!("{}", $s), v)
            }
        }};
    }
    Ok(match x.dtype() {
        DType::Bool => {
            let v = x.as_slice::<bool>().map_err(|e| Error(e.to_string()))?[i];
            v.to_string()
        }
        DType::I8 => int!(i8, "i8"),
        DType::I16 => int!(i16, "i16"),
        DType::I32 => int!(i32, "i32"),
        DType::I64 => int!(i64, "i64"),
        DType::U8 => int!(u8, "u8"),
        DType::U16 => int!(u16, "u16"),
        DType::U32 => int!(u32, "u32"),
        DType::U64 => int!(u64, "u64"),
        DType::F32 => {
            let v = x.as_slice::<f32>().map_err(|e| Error(e.to_string()))?[i];
            if v.is_finite() {
                if v.is_sign_negative() {
                    format!("({v:?}f32)")
                } else {
                    format!("{v:?}f32")
                }
            } else {
                format!("f32::from_bits({:#x})", v.to_bits())
            }
        }
        DType::F64 => {
            let v = x.as_slice::<f64>().map_err(|e| Error(e.to_string()))?[i];
            if v.is_finite() {
                if v.is_sign_negative() {
                    format!("({v:?}f64)")
                } else {
                    format!("{v:?}f64")
                }
            } else {
                format!("f64::from_bits({:#x})", v.to_bits())
            }
        }
        DType::F16 => {
            let v = x
                .as_slice::<ruxla_kernels::f16>()
                .map_err(|e| Error(e.to_string()))?[i];
            format!("rt::f16::from_bits({:#x})", v.to_bits())
        }
        DType::BF16 => {
            let v = x
                .as_slice::<ruxla_kernels::bf16>()
                .map_err(|e| Error(e.to_string()))?[i];
            format!("rt::bf16::from_bits({:#x})", v.to_bits())
        }
        other => return err(format!("element type {other} is not supported")),
    })
}

/// A source of a copied element: an operand's element, the padding value,
/// or zero.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Src {
    In(usize, i64),
    Pad,
    Zero,
}

/// The code of element `idx` of operand `k` in a probe.
fn code(k: usize, idx: usize) -> i64 {
    (((k + 1) as i64) << 32) | idx as i64
}

fn decode(m: i64) -> Src {
    if m == 0 {
        Src::Zero
    } else if m < 0 {
        Src::Pad
    } else {
        Src::In(((m >> 32) - 1) as usize, m & 0xffff_ffff)
    }
}

/// An array of the codes of operand `k`'s elements, of shape `aval`.
fn probe(k: usize, aval: &AVal) -> HostArray {
    let n = size(aval);
    HostArray::from_vec(
        (0..n).map(|i| code(k, i)).collect::<Vec<i64>>(),
        aval.shape.clone(),
    )
}

/// A run of copies: `len` destinations from `out` (consecutive), from
/// `src`'s elements `start + j * stride`.
#[derive(Clone, Copy, Debug)]
struct Run {
    out: usize,
    src: Src,
    stride: i64,
    len: usize,
}

/// A run repeated in nested loops: `levels` (innermost first) are
/// `(reps, dout, dstart)`, each repetition `dout` destinations and `dstart`
/// source elements after the previous.
#[derive(Clone, Debug)]
struct Pattern {
    run: Run,
    levels: Vec<(usize, usize, i64)>,
}

/// The largest number of nested loops of a pattern.
const MAX_LEVELS: usize = 6;

/// Compresses (destination, source) pairs (destinations increasing) into
/// runs, and runs into patterns of nested loops.
fn patterns(pairs: &[(usize, Src)]) -> Vec<Pattern> {
    let mut runs: Vec<Run> = Vec::new();
    for &(o, s) in pairs {
        if let Some(r) = runs.last_mut()
            && r.out + r.len == o
        {
            match (r.src, s) {
                (Src::Pad, Src::Pad) | (Src::Zero, Src::Zero) => {
                    r.len += 1;
                    continue;
                }
                (Src::In(k0, s0), Src::In(k, s1)) if k0 == k => {
                    if r.len == 1 {
                        r.stride = s1 - s0;
                        r.len = 2;
                        continue;
                    }
                    if s1 == s0 + r.stride * r.len as i64 {
                        r.len += 1;
                        continue;
                    }
                }
                _ => {}
            }
        }
        runs.push(Run {
            out: o,
            src: s,
            stride: 0,
            len: 1,
        });
    }
    let start = |r: &Run| match r.src {
        Src::In(_, s) => s,
        _ => 0,
    };
    let operand = |r: &Run| match r.src {
        Src::In(k, _) => Some(k),
        _ => None,
    };
    let mut pats: Vec<Pattern> = runs
        .into_iter()
        .map(|run| Pattern {
            run,
            levels: Vec::new(),
        })
        .collect();
    // Groups of consecutive patterns of the same form, at constant distances,
    // become one more level, until nothing merges.
    for _ in 0..MAX_LEVELS {
        let mut merged: Vec<Pattern> = Vec::new();
        let mut k = 0;
        while k < pats.len() {
            let p = &pats[k];
            let same = |q: &Pattern| {
                operand(&q.run) == operand(&p.run)
                    && std::mem::discriminant(&q.run.src) == std::mem::discriminant(&p.run.src)
                    && q.run.stride == p.run.stride
                    && q.run.len == p.run.len
                    && q.levels == p.levels
            };
            let mut end = k + 1;
            if end < pats.len() && same(&pats[end]) && pats[end].run.out > p.run.out {
                let dout = pats[end].run.out - p.run.out;
                let dstart = start(&pats[end].run) - start(&p.run);
                while end < pats.len()
                    && same(&pats[end])
                    && pats[end].run.out == p.run.out + (end - k) * dout
                    && start(&pats[end].run) == start(&p.run) + (end - k) as i64 * dstart
                {
                    end += 1;
                }
                if end - k > 1 {
                    let mut levels = p.levels.clone();
                    levels.push((end - k, dout, dstart));
                    merged.push(Pattern { run: p.run, levels });
                    k = end;
                    continue;
                }
            }
            merged.push(p.clone());
            k += 1;
        }
        let done = merged.len() == pats.len();
        pats = merged;
        if done {
            break;
        }
    }
    pats
}

/// [`patterns`] of the copies of each source (operand, padding, or zero)
/// separately, for destinations that are all different (so that the order
/// of the copies does not matter); the patterns of every source, or all of
/// [`patterns`] if some destination repeats.
fn patterns_by_source(pairs: &[(usize, Src)]) -> Vec<Pattern> {
    let mut seen = HashSet::new();
    if !pairs.iter().all(|&(o, _)| seen.insert(o)) {
        return patterns(pairs);
    }
    let key = |s: &Src| match *s {
        Src::In(k, _) => k as i64,
        Src::Pad => -1,
        Src::Zero => -2,
    };
    let mut keys: Vec<i64> = pairs.iter().map(|(_, s)| key(s)).collect();
    keys.sort_unstable();
    keys.dedup();
    keys.into_iter()
        .flat_map(|k| {
            let part: Vec<(usize, Src)> =
                pairs.iter().copied().filter(|(_, s)| key(s) == k).collect();
            patterns(&part)
        })
        .collect()
}

#[derive(Default)]
struct Emitter {
    out: String,
    indent: usize,
    names: HashMap<u64, Name>,
    counter: usize,
    /// The analyses of the functions being emitted (innermost last).
    scopes: Vec<Scope>,
    /// The expressions of fused arrays, with `@I@` for the element index.
    fused: HashMap<u64, String>,
    /// Inputs taken by mutable reference (updated in place where dead).
    mut_inputs: HashSet<u64>,
    /// The parent's variables that the next branch's inputs stand for.
    pending_inherit: HashMap<u64, u64>,
    /// The inputs of the next loop body that are its carries: mutable
    /// locals of the loop, reassigned after each iteration, so the body may
    /// update them in place where it no longer uses them.
    pending_owned: HashSet<u64>,
    /// Outputs computed directly into the argument they are written to.
    targets: HashMap<u64, String>,
    /// The targets that are inputs (`Output::Into`), whose old value other
    /// code may still read.
    into_targets: HashSet<u64>,
    /// Constant arrays of one repeated value: the value.
    uniform_consts: HashMap<u64, String>,
    /// The arrays that are references into others (never updated in place).
    views: HashSet<u64>,
    /// The local arrays on the heap ([`HEAP_BYTES`]): written and read as
    /// references (`*v = ...`, `(*v)`).
    heap_names: HashSet<String>,
    /// Data movement results that are not built: their sources, and the
    /// source of each element.
    moves: HashMap<u64, (Vec<Atom>, Vec<Src>)>,
    /// The constant arrays (`static` items) by name.
    pool: BTreeMap<String, String>,
    /// Whether the constant arrays go to a pool of the module (else into the
    /// function's body, where other functions cannot see them).
    pooled: bool,
    /// The outlined functions of the module so far (see
    /// [`ConstPool::outlined`]).
    known_outlined: HashMap<String, String>,
    /// The functions of large loop bodies and branches (see
    /// [`OUTLINE_EQNS`]), defined after the function.
    outlined: Vec<String>,
}

/// What the emission of a function knows about its variables.
#[derive(Default)]
struct Scope {
    /// Arrays computed as expressions inside their only (elementwise) use
    /// instead of variables.
    fused: HashSet<u64>,
    /// The position of the last use of each variable (by its root), where
    /// fused expressions count as used at their evaluation.
    last_use: HashMap<u64, usize>,
    /// The variable whose storage a variable shares (`reshape`).
    root: HashMap<u64, u64>,
    /// Arrays that are mutable locals of this function.
    owned: HashSet<u64>,
    /// Arrays that broadcast one value: the value.
    uniform: HashMap<u64, Atom>,
    /// The position of the equation being emitted.
    pos: usize,
    /// Data movement results used only by other data movement: not built,
    /// but followed to their sources by the copies that use them.
    virtual_moves: HashSet<u64>,
    /// For a branch of a conditional: the parent's variable that each input
    /// stands for (it may be updated in place where the parent no longer
    /// uses it, since only one branch runs).
    inherited: HashMap<u64, u64>,
    /// Scalar `sin` and `cos` of the same float: computed together
    /// (`sin_cos`), by output: the outputs `(sin, cos)`.
    sin_cos: HashMap<u64, (u64, u64)>,
    /// `dynamic_slice`s of contiguous windows of a built array: references
    /// into it (`Emitter::dynamic_slice`), which keep it alive (`root`).
    views: HashSet<u64>,
    /// For an array with references into it ([`Scope::views`]): the last
    /// equation that reads a reference (the array is not updated in place
    /// there, which would write what the equation reads).
    view_last: HashMap<u64, usize>,
}

impl Scope {
    fn root(&self, id: u64) -> u64 {
        *self.root.get(&id).unwrap_or(&id)
    }
}

/// Whether an equation is emitted as an elementwise loop (`rt::build`).
fn is_elementwise(e: &Eqn, uniform: &HashMap<u64, Atom>) -> bool {
    if e.outputs.len() != 1 || size(e.outputs[0].aval()) == 1 {
        return false;
    }
    let name = e.prim.name();
    if UnaryOp::ALL.iter().any(|o| o.name() == name) {
        return e.inputs.len() == 1
            && !e.inputs[0].aval().dtype.is_complex()
            && e.inputs[0].aval().dtype == e.outputs[0].aval().dtype;
    }
    if BinaryOp::ALL.iter().any(|o| o.name() == name) {
        return e.inputs.len() == 2;
    }
    if CompareOp::ALL.iter().any(|o| o.name() == name) {
        return true;
    }
    match name {
        "convert_element_type" | "clamp" | "integer_pow" | "round" | "is_finite" => true,
        "bitcast_convert_type" => {
            bitcast_expr(e.inputs[0].aval().dtype, e.outputs[0].aval().dtype, "x").is_some()
        }
        "select_n" => {
            !(e.inputs.len() == 3
                && (size(&e.inputs[0].aval()) == 1
                    || matches!(&e.inputs[0], Atom::Var(p) if uniform.contains_key(&p.id()))))
        }
        _ => false,
    }
}

/// The size from which a reduction evaluates an elementwise operand (and
/// the data movement it reads) in its loops instead of reading it built:
/// smaller ones are faster built by one loop that vectorizes.
const FUSE_INTO_REDUCE: usize = 512;

/// Whether an equation is a gather that [`Emitter::gather_groups`] emits:
/// several index vectors given at run time.
fn is_group_gather(e: &Eqn, constvars: &HashSet<u64>) -> bool {
    if e.prim.name() != "gather" || e.inputs.len() != 2 || e.outputs.len() != 1 {
        return false;
    }
    let (x, idx) = (&e.inputs[0], &e.inputs[1]);
    let ia = idx.aval();
    let q = ia.shape.rank();
    let groups: usize = ia.shape.dims()[..q.saturating_sub(1)].iter().product();
    matches!(idx, Atom::Var(v) if !constvars.contains(&v.id()))
        && size(&x.aval()) > 1
        && groups > 1
        && size(e.outputs[0].aval()) > 1
}

/// Whether an equation is a reduction ([`Emitter::reduce`]), which reads
/// its operand element by element and may evaluate a fused one.
fn is_reduce(e: &Eqn) -> bool {
    matches!(
        e.prim.name(),
        "reduce_sum" | "reduce_max" | "reduce_min" | "reduce_and" | "reduce_or"
    ) && e.inputs.len() == 1
        && size(&e.inputs[0].aval()) > 1
}

/// A reduction over trailing axes of at most 8 elements in all (as the sum
/// of the squares of the coordinates of points): the number of reduced
/// elements of each output element. Such a reduction can be an expression
/// of its output element (fused into its consumer, as elementwise
/// operations are).
fn small_reduce(e: &Eqn) -> Option<usize> {
    if !matches!(e.prim.name(), "reduce_sum" | "reduce_max" | "reduce_min")
        || e.inputs.len() != 1
        || size(e.outputs[0].aval()) <= 1
    {
        return None;
    }
    let Params::Reduce { axes } = &e.params else {
        return None;
    };
    let xa = e.inputs[0].aval();
    if xa.dtype.is_complex() || xa.dtype == DType::Bool {
        return None;
    }
    let dims = xa.shape.dims();
    let mut sorted = axes.clone();
    sorted.sort_unstable();
    let r = dims.len().checked_sub(sorted.len())?;
    if sorted != (r..dims.len()).collect::<Vec<_>>() {
        return None;
    }
    let m: usize = dims[r..].iter().product();
    (2..=8).contains(&m).then_some(m)
}

/// `argmax` or `argmin` of an operand that its loops can evaluate
/// (fused elementwise operations, data movement read in place).
fn is_arg(e: &Eqn) -> bool {
    matches!(e.prim.name(), "argmax" | "argmin")
        && size(&e.inputs[0].aval()) > 1
        && !e.inputs[0].aval().dtype.is_complex()
        && e.inputs[0].aval().dtype != DType::Bool
}

/// A template with its element index `@I@` replaced by `i`, and the tokens
/// `@D{s}:{n}@` (the index along a dimension of stride `s` and size `n` of
/// the element) by `i / s % n`. With `i` = `@I@`, the template itself.
fn subst_index(template: &str, i: &str) -> String {
    if i == "@I@" {
        return template.to_string();
    }
    // Templates use the index in arithmetic (`idx[@I@ * 2 + 1]`), so an
    // index that is an expression (`25 + i`, a loop over part of the
    // elements) is parenthesized.
    let simple = i.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    let wrapped;
    let i = if simple {
        i
    } else {
        wrapped = format!("({i})");
        wrapped.as_str()
    };
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    // One pass: `i` may itself contain `@I@`.
    while let Some(p) = rest.find("@D") {
        out.push_str(&rest[..p].replace("@I@", i));
        let tail = &rest[p + 2..];
        let end = tail.find('@').expect("a closed token");
        let (s, n) = tail[..end].split_once(':').expect("a dimension token");
        if s == "1" {
            out.push_str(&format!("(({i}) % {n})"));
        } else {
            out.push_str(&format!("(({i}) / {s} % {n})"));
        }
        rest = &tail[end + 1..];
    }
    out.push_str(&rest.replace("@I@", i));
    out
}

/// The index `base + sum(i{d} * strides[d])` over dimensions `dims` (the
/// loop variables `i{d}`; dimensions of one element are skipped).
fn affine_index(dims: &[usize], strides: &[i64], base: i64) -> String {
    let mut terms: Vec<String> = Vec::new();
    if base != 0 {
        terms.push(format!("{base}"));
    }
    for (d, &st) in strides.iter().enumerate() {
        if dims[d] <= 1 {
            continue;
        }
        match st {
            0 => {}
            1 => terms.push(format!("i{d}")),
            _ => terms.push(format!("i{d} * {st}")),
        }
    }
    if terms.is_empty() {
        "0".to_string()
    } else {
        terms.join(" + ")
    }
}

/// The fusion and liveness analysis of a function.
fn analyze(f: &Function) -> Scope {
    let sk = skip();
    let mut scope = Scope::default();
    let constvars: HashSet<u64> = f.constvars.iter().map(|(v, _)| v.id()).collect();
    let n = f.eqns.len();
    for e in &f.eqns {
        if e.prim.name() == "broadcast_in_dim" && size(&e.inputs[0].aval()) == 1 {
            scope.uniform.insert(e.outputs[0].id(), e.inputs[0].clone());
        }
        if e.prim.name() == "reshape"
            && let Atom::Var(v) = &e.inputs[0]
        {
            let r = scope.root(v.id());
            scope.root.insert(e.outputs[0].id(), r);
        }
    }
    // Pairs of scalar `sin` and `cos` of the same argument.
    let mut trig: HashMap<String, (Option<u64>, Option<u64>)> = HashMap::new();
    for e in &f.eqns {
        let name = e.prim.name();
        if (name == "sin" || name == "cos")
            && e.inputs.len() == 1
            && size(e.outputs[0].aval()) == 1
            && matches!(e.outputs[0].aval().dtype, DType::F32 | DType::F64)
        {
            let key = format!("{:?}", e.inputs[0]);
            let entry = trig.entry(key).or_default();
            if name == "sin" {
                entry.0.get_or_insert(e.outputs[0].id());
            } else {
                entry.1.get_or_insert(e.outputs[0].id());
            }
        }
    }
    for (sv, cv) in trig.into_values() {
        if let (Some(sv), Some(cv)) = (sv, cv) {
            scope.sin_cos.insert(sv, (sv, cv));
            scope.sin_cos.insert(cv, (sv, cv));
        }
    }
    let ew: Vec<bool> = f
        .eqns
        .iter()
        .map(|e| is_elementwise(e, &scope.uniform) || small_reduce(e).is_some())
        .collect();
    let mut uses: HashMap<u64, Vec<usize>> = HashMap::new();
    for (i, e) in f.eqns.iter().enumerate() {
        for a in &e.inputs {
            if let Atom::Var(v) = a {
                uses.entry(v.id()).or_default().push(i);
            }
        }
    }
    for a in &f.outvars {
        if let Atom::Var(v) = a {
            uses.entry(v.id()).or_default().push(n);
        }
    }
    let mut consumer: HashMap<usize, usize> = HashMap::new();
    let movement = |name: &str| {
        matches!(
            name,
            "broadcast_in_dim"
                | "transpose"
                | "slice"
                | "concatenate"
                | "rev"
                | "squeeze"
                | "expand_dims"
                | "copy"
        )
    };
    for (i, e) in f.eqns.iter().enumerate() {
        if sk.views
            || !movement(e.prim.name())
            || e.outputs.len() != 1
            || size(e.outputs[0].aval()) == 1
        {
            continue;
        }
        let o = &e.outputs[0];
        if let Some(&[j]) = uses.get(&o.id()).map(Vec::as_slice)
            && j < n
        {
            let c = &f.eqns[j];
            let pos = c
                .inputs
                .iter()
                .position(|a| matches!(a, Atom::Var(v) if v.id() == o.id()));
            let ok = (movement(c.prim.name()) || c.prim.name() == "pad") && pos.is_some()
                || (c.prim.name() == "dynamic_update_slice"
                    && pos == Some(1)
                    && size(&c.inputs[0].aval()) > 1);
            if ok {
                scope.virtual_moves.insert(o.id());
                scope.fused.insert(o.id());
                consumer.insert(i, j);
            }
        }
    }
    // A pad used only as the operand of a dynamic_slice: not built, but read
    // through a table by the window (`Emitter::dynamic_slice_of_move`).
    for (i, e) in f.eqns.iter().enumerate() {
        if sk.views || e.prim.name() != "pad" || size(e.outputs[0].aval()) <= 1 {
            continue;
        }
        let o = &e.outputs[0];
        if let Some(&[j]) = uses.get(&o.id()).map(Vec::as_slice)
            && j < n
            && f.eqns[j].prim.name() == "dynamic_slice"
            && matches!(&f.eqns[j].inputs[0], Atom::Var(v) if v.id() == o.id())
            && size(f.eqns[j].outputs[0].aval()) > 1
        {
            scope.virtual_moves.insert(o.id());
            scope.fused.insert(o.id());
            consumer.insert(i, j);
        }
    }
    for (i, e) in f.eqns.iter().enumerate() {
        if sk.fusion || !ew[i] {
            continue;
        }
        let o = &e.outputs[0];
        let copies_from = |j: usize| {
            let c = &f.eqns[j];
            let pos = c
                .inputs
                .iter()
                .position(|a| matches!(a, Atom::Var(v) if v.id() == o.id()));
            // The indices of a gather with several index vectors, read once
            // per group (`group_bases`).
            if pos == Some(1) && is_group_gather(c, &constvars) {
                return true;
            }
            matches!(
                (c.prim.name(), pos),
                (
                    "scatter"
                        | "scatter-add"
                        | "scatter_add"
                        | "scatter-mul"
                        | "scatter_mul"
                        | "scatter-min"
                        | "scatter_min"
                        | "scatter-max"
                        | "scatter_max",
                    Some(2),
                ) | ("dynamic_update_slice", Some(1))
                    | (
                        "broadcast_in_dim"
                            | "transpose"
                            | "slice"
                            | "concatenate"
                            | "rev"
                            | "pad"
                            | "squeeze"
                            | "expand_dims"
                            | "copy",
                        Some(_),
                    )
            )
        };
        if let Some(&[j]) = uses.get(&o.id()).map(Vec::as_slice)
            && j < n
            && ((ew[j] && size(f.eqns[j].outputs[0].aval()) == size(o.aval()))
                || copies_from(j)
                || ((is_reduce(&f.eqns[j]) || is_arg(&f.eqns[j]))
                    && size(o.aval()) >= FUSE_INTO_REDUCE))
        {
            scope.fused.insert(o.id());
            consumer.insert(i, j);
        }
    }
    // Gathers with several index vectors used only by an elementwise
    // operation of their size or by a (large) reduction: expressions of the
    // element (their groups' starts and the offsets in the window), not
    // built (`Emitter::gather_groups`).
    for (i, e) in f.eqns.iter().enumerate() {
        if sk.fusion || !is_group_gather(e, &constvars) {
            continue;
        }
        let o = &e.outputs[0];
        if let Some(&[j]) = uses.get(&o.id()).map(Vec::as_slice)
            && j < n
            && ((ew[j] && size(f.eqns[j].outputs[0].aval()) == size(o.aval()))
                || (is_reduce(&f.eqns[j]) && size(o.aval()) >= FUSE_INTO_REDUCE))
        {
            scope.fused.insert(o.id());
            consumer.insert(i, j);
        }
    }
    // Data movement used only by an elementwise operation that is a loop of
    // its own (not fused further): not built, but read from its sources by
    // runs of that loop (`Emitter::elementwise_moved`).
    for (i, e) in f.eqns.iter().enumerate() {
        let name = e.prim.name();
        if sk.views
            || !movement(name)
            || e.outputs.len() != 1
            || size(e.outputs[0].aval()) == 1
            || scope.virtual_moves.contains(&e.outputs[0].id())
        {
            continue;
        }
        let o = &e.outputs[0];
        // The loop that evaluates the consumer: the consumer itself, or the
        // elementwise operation its fused expression ends in.
        let root_is_loop = |mut j: usize| loop {
            // A reduction (or an argmax) evaluates its (large) operand in
            // its own loops.
            if is_reduce(&f.eqns[j]) || is_arg(&f.eqns[j]) {
                return size(o.aval()) >= FUSE_INTO_REDUCE;
            }
            if !ew[j] || size(f.eqns[j].outputs[0].aval()) != size(o.aval()) {
                return false;
            }
            if !scope.fused.contains(&f.eqns[j].outputs[0].id()) {
                return true;
            }
            match consumer.get(&j) {
                Some(&k) => j = k,
                None => return false,
            }
        };
        if let Some(&[j]) = uses.get(&o.id()).map(Vec::as_slice)
            && j < n
            && root_is_loop(j)
        {
            scope.virtual_moves.insert(o.id());
            scope.fused.insert(o.id());
            consumer.insert(i, j);
        }
    }
    // A small reduction is computed again wherever its fused expression is
    // read: not fused when the expression reaches its loop through a
    // broadcast that repeats its elements (Pgx's Go counts the liberties
    // with an 81 x 81 comparison of a sum of 4 neighbors, which was summed
    // again for every pair).
    for (i, e) in f.eqns.iter().enumerate() {
        if small_reduce(e).is_none() || !scope.fused.contains(&e.outputs[0].id()) {
            continue;
        }
        let mut j = i;
        let mut repeated = false;
        while let Some(&k) = consumer.get(&j) {
            let c = &f.eqns[k];
            if c.prim.name() == "broadcast_in_dim"
                && size(c.outputs[0].aval()) > size(&c.inputs[0].aval())
            {
                repeated = true;
                break;
            }
            if !scope.fused.contains(&c.outputs[0].id()) {
                break;
            }
            j = k;
        }
        if repeated {
            scope.fused.remove(&e.outputs[0].id());
            consumer.remove(&i);
        }
    }
    // Contiguous windows of built arrays: references, not copies. The array
    // stays alive (and is not updated in place) while the reference is used.
    for e in &f.eqns {
        if sk.views || e.prim.name() != "dynamic_slice" || size(e.outputs[0].aval()) <= 1 {
            continue;
        }
        let Atom::Var(x) = &e.inputs[0] else {
            continue;
        };
        if size(x.aval()) <= 1 || scope.fused.contains(&x.id()) {
            continue;
        }
        let (dims, sizes) = (
            x.aval().shape.dims().to_vec(),
            e.outputs[0].aval().shape.dims().to_vec(),
        );
        let k = sizes.iter().position(|&s| s != 1).unwrap_or(sizes.len());
        if (k + 1..sizes.len()).all(|j| sizes[j] == dims[j]) {
            let o = e.outputs[0].id();
            scope.views.insert(o);
            let r = scope.root(x.id());
            scope.root.insert(o, r);
        }
    }
    // Empty arrays are never fused: they are bound as empty arrays.
    for (i, e) in f.eqns.iter().enumerate() {
        if e.outputs.iter().all(|o| size(o.aval()) == 0) {
            for o in &e.outputs {
                scope.fused.remove(&o.id());
                scope.virtual_moves.remove(&o.id());
            }
            consumer.remove(&i);
        }
    }
    // Where each equation's result is computed: fused ones at their use.
    let mut at = vec![0; n];
    for i in (0..n).rev() {
        at[i] = consumer.get(&i).map_or(i, |&j| at[j]);
    }
    for (id, us) in &uses {
        let last = us
            .iter()
            .map(|&u| if u == n { n } else { at[u] })
            .max()
            .unwrap_or(0);
        let r = scope.root(*id);
        let e = scope.last_use.entry(r).or_insert(0);
        *e = (*e).max(last);
        if scope.views.contains(id) {
            let v = scope.view_last.entry(r).or_insert(0);
            *v = (*v).max(last);
        }
    }
    scope
}

impl Emitter {
    fn line(&mut self, s: impl AsRef<str>) {
        let s = self.heapify(s.as_ref());
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
        self.out.push_str(&s);
        self.out.push('\n');
    }

    /// A declaration `let [mut] v: [T; N] = init;` of an array of more than
    /// [`HEAP_BYTES`], on the heap (`rt::Heap<T, N>`, recorded in `heap_names`);
    /// other lines unchanged.
    fn heapify(&mut self, s: &str) -> String {
        let Some(rest) = s.strip_prefix("let ") else {
            return s.to_string();
        };
        let rest = rest.strip_prefix("mut ").unwrap_or(rest);
        let Some((name, rest)) = rest.split_once(": [") else {
            return s.to_string();
        };
        if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return s.to_string();
        }
        let Some((t, rest)) = rest.split_once("; ") else {
            return s.to_string();
        };
        let Some((n, rest)) = rest.split_once("] = ") else {
            return s.to_string();
        };
        let (Ok(n), Some(init)) = (n.parse::<usize>(), rest.strip_suffix(';')) else {
            return s.to_string();
        };
        let bytes = match t {
            "bool" | "u8" | "i8" => 1,
            "u16" | "i16" | "f16" | "bf16" => 2,
            "u32" | "i32" | "f32" => 4,
            "u64" | "i64" | "f64" | "usize" => 8,
            _ => return s.to_string(),
        };
        if n * bytes <= HEAP_BYTES {
            return s.to_string();
        }
        let fill_suffix = format!("; {n}]");
        let init = if let Some(x) = init
            .strip_prefix("rt::overwritten([")
            .and_then(|x| x.strip_suffix(&format!("{fill_suffix})")))
        {
            format!("rt::reused::<{t}, {n}>({x})")
        } else if let Some(f) = init.strip_prefix("rt::build(") {
            format!("rt::build_boxed::<{t}, {n}>({f}")
        } else if let Some(f) = init.strip_prefix(&format!("rt::build::<{t}, {n}>(")) {
            format!("rt::build_boxed::<{t}, {n}>({f}")
        } else if let Some(x) = init
            .strip_prefix('[')
            .and_then(|x| x.strip_suffix(fill_suffix.as_str()))
            .filter(|x| x.matches('[').count() == x.matches(']').count())
        {
            format!("rt::filled::<{t}, {n}>({x})")
        } else {
            format!("rt::boxed_copy::<{t}, {n}>(&{init})")
        };
        self.heap_names.insert(name.to_string());
        // Used through a reference taken once (a pointer the loops keep in a
        // register, not a `Deref` at every element).
        format!(
            "let mut {name}_h: rt::Heap<{t}, {n}> = {init}; let {name}: &mut [{t}; {n}] = &mut {name}_h;"
        )
    }

    /// Whether a name is written and read as a reference.
    fn by_ref(&self, n: &Name) -> bool {
        n.is_ref || self.heap_names.contains(&n.expr)
    }

    /// The name of a constant array of type `ty` with the elements `elems`
    /// (a comma-separated list): a `static` of the pool, shared by every use
    /// of the same array.
    fn static_array(&mut self, ty: &str, elems: &str) -> String {
        // Numbers without their type suffixes (and parentheses), which the
        // type of the array gives: large tables are half as long.
        let elem = ty.trim_start_matches('[').split(';').next().unwrap_or("");
        let numeric = [
            "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32", "f64", "usize",
        ]
        .contains(&elem);
        let short: String;
        let elems = if numeric {
            short = elems
                .split(", ")
                .map(|e| {
                    let e = e
                        .strip_prefix('(')
                        .and_then(|e| e.strip_suffix(')'))
                        .unwrap_or(e);
                    if e.contains("::") {
                        e
                    } else {
                        e.strip_suffix(elem).unwrap_or(e)
                    }
                })
                .collect::<Vec<_>>()
                .join(",");
            short.as_str()
        } else {
            elems
        };
        let def = |name: &str| format!("static {name}: {ty} = [{elems}];");
        // FNV-1a of the type and the elements.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in ty.bytes().chain([0]).chain(elems.bytes()) {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        loop {
            let name = format!("K{h:016X}");
            match self.pool.get(&name) {
                None => {
                    self.pool.insert(name.clone(), def(&name));
                    return name;
                }
                Some(d) if *d == def(&name) => return name,
                // A collision: another name.
                Some(_) => h = h.wrapping_add(1),
            }
        }
    }

    /// A large constant array (of a primitive element type, not all equal)
    /// as a `static` read from a binary file ([`BLOB_BYTES`], [`blob_dir`]),
    /// or `None` to write it as literals.
    fn blob_const(&mut self, x: &HostArray) -> Result<Option<String>> {
        let width = x.dtype().size_in_bytes();
        if !primitive(x.dtype()) || x.size() * width < BLOB_BYTES {
            return Ok(None);
        }
        let Some(dir) = blob_dir() else {
            return Ok(None);
        };
        let bytes = x.to_bytes();
        if bytes.chunks_exact(width).all(|c| c == &bytes[..width]) {
            // One repeated value: a fill (`[v; N]`), as for the literals.
            return Ok(None);
        }
        let ty = self.ty(&x.aval())?;
        self.blob_static(&ty, &bytes, &dir).map(Some)
    }

    /// A table of pairs (`[[elem; 2]; N]`, `elem` is `usize` or `i64`): a
    /// `static` from a binary file if it is large ([`Self::blob_const`]),
    /// else of literals.
    fn pair_table(&mut self, elem: &str, rows: &[[i64; 2]]) -> Result<String> {
        let ty = format!("[[{elem}; 2]; {}]", rows.len());
        if rows.len() * 16 >= BLOB_BYTES
            && let Some(dir) = blob_dir()
        {
            let mut bytes = Vec::with_capacity(rows.len() * 16);
            for x in rows.iter().flatten() {
                if elem == "usize" {
                    let x = usize::try_from(*x)
                        .map_err(|_| Error(format!("a negative position {x}")))?;
                    bytes.extend_from_slice(&x.to_ne_bytes());
                } else {
                    bytes.extend_from_slice(&x.to_ne_bytes());
                }
            }
            return self.blob_static(&ty, &bytes, &dir);
        }
        let elems: Vec<String> = rows.iter().map(|[a, b]| format!("[{a}, {b}]")).collect();
        Ok(self.static_array(&ty, &elems.join(", ")))
    }

    /// A table of rows of `width` positions (`[[usize; width]; N]`, `flat`
    /// row-major): a `static` from a binary file if it is large, else of
    /// literals.
    fn usize_table(&mut self, width: usize, flat: &[usize]) -> Result<String> {
        let rows = flat.len() / width;
        let ty = format!("[[usize; {width}]; {rows}]");
        if flat.len() * 8 >= BLOB_BYTES
            && let Some(dir) = blob_dir()
        {
            let bytes: Vec<u8> = flat.iter().flat_map(|x| x.to_ne_bytes()).collect();
            return self.blob_static(&ty, &bytes, &dir);
        }
        let elems: Vec<String> = flat
            .chunks(width)
            .map(|r| {
                let r: Vec<String> = r.iter().map(ToString::to_string).collect();
                format!("[{}]", r.join(", "))
            })
            .collect();
        Ok(self.static_array(&ty, &elems.join(", ")))
    }

    /// A `static` of type `ty` read from a binary file of `bytes` in `dir`.
    fn blob_static(&mut self, ty: &str, bytes: &[u8], dir: &std::path::Path) -> Result<String> {
        // FNV-1a of the type and the bytes.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in ty.bytes().chain([0]).chain(bytes.iter().copied()) {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        loop {
            let name = format!("K{h:016X}");
            let path = dir.join(format!("{name}.bin"));
            // The bytes are native-endian (the build script runs on the
            // target's byte order) and of a primitive type, valid for every
            // bit pattern except `bool`, whose bytes come from `bool`s.
            let def = format!(
                "// SAFETY: the file holds the native-endian bytes of the elements.\nstatic {name}: {ty} = unsafe {{ ::core::mem::transmute::<[u8; {}], {ty}>(*include_bytes!({:?})) }};",
                bytes.len(),
                path.display().to_string()
            );
            match self.pool.get(&name) {
                None => {
                    let same = std::fs::read(&path).is_ok_and(|b| b == bytes);
                    if !same && path.exists() {
                        // A file of another array under this name.
                        h = h.wrapping_add(1);
                        continue;
                    }
                    if !same {
                        std::fs::write(&path, bytes)
                            .map_err(|e| Error(format!("{}: {e}", path.display())))?;
                    }
                    self.pool.insert(name.clone(), def);
                    return Ok(name);
                }
                Some(d) if *d == def => return Ok(name),
                Some(_) => h = h.wrapping_add(1),
            }
        }
    }

    fn fresh(&mut self, prefix: &str) -> String {
        self.counter += 1;
        format!("{prefix}{}", self.counter)
    }

    fn ty(&self, aval: &AVal) -> Result<String> {
        let t = elem_ty(aval.dtype)?;
        let n = size(aval);
        if n > MAX_ARRAY {
            return err(format!("an array of {n} elements is too large"));
        }
        Ok(if n == 1 {
            t.to_string()
        } else {
            format!("[{t}; {n}]")
        })
    }

    fn name(&self, v: &Var) -> Result<&Name> {
        self.names
            .get(&v.id())
            .ok_or_else(|| Error(format!("undefined variable {v:?}")))
    }

    /// The value of an atom (an owned array is copied).
    fn val(&self, a: &Atom) -> Result<String> {
        match a {
            Atom::Lit(l) => elem_lit(l.value(), 0),
            Atom::Var(v) if self.fused.contains_key(&v.id()) => {
                let t = elem_ty(v.aval().dtype)?;
                let x = subst_index(&self.fused[&v.id()], "i");
                Ok(format!("rt::build::<{t}, {}>(|i| {x})", size(v.aval())))
            }
            Atom::Var(v) => {
                let n = self.name(v)?;
                Ok(if self.by_ref(n) {
                    format!("(*{})", n.expr)
                } else {
                    n.expr.clone()
                })
            }
        }
    }

    /// The expression of element `i` of an atom (the value itself for one
    /// element).
    fn at(&self, a: &Atom, i: &str) -> Result<String> {
        if size(&a.aval()) == 1 {
            return self.val(a);
        }
        let Atom::Var(v) = a else {
            return err("an array literal");
        };
        if let Some(x) = self.fused.get(&v.id()) {
            return Ok(format!("({})", subst_index(x, i)));
        }
        if self.moves.contains_key(&v.id()) {
            // Read from its sources by the loop that evaluates it
            // (`elementwise_moved`).
            return Ok(format!("@M{}@", v.id()));
        }
        if let Some(x) = self.uniform_consts.get(&v.id()) {
            return Ok(x.clone());
        }
        Ok(format!("{}[{i}]", self.name(v)?.expr))
    }

    /// Whether an atom is a fused array (an expression, not a variable).
    fn is_fused(&self, a: &Atom) -> bool {
        matches!(a, Atom::Var(v) if self.fused.contains_key(&v.id()))
    }

    /// The expression of the slice `lo..hi` of an array atom.
    fn slice(&self, a: &Atom, lo: &str, hi: &str) -> Result<String> {
        let Atom::Var(v) = a else {
            return err("an array literal");
        };
        if self.fused.contains_key(&v.id()) {
            return Ok(format!("{}[{lo}..{hi}]", self.val(a)?));
        }
        Ok(format!("{}[{lo}..{hi}]", self.name(v)?.expr))
    }

    /// A slice (`&[T]`) of all the elements of an atom.
    fn slice_of(&self, a: &Atom) -> Result<String> {
        let v = self.val(a)?;
        Ok(if size(&a.aval()) == 1 {
            format!("&[{v}]")
        } else {
            format!("&{v}[..]")
        })
    }

    fn bind(&mut self, v: &Var, expr: &str) -> Result<()> {
        let ty = self.ty(v.aval())?;
        let name = format!("v{}", v.id());
        if let Some(t) = self.targets.get(&v.id()).cloned() {
            self.line(format!("*{t} = {expr};"));
            self.names.insert(
                v.id(),
                Name {
                    expr: t,
                    is_ref: true,
                },
            );
            self.own(v);
            return Ok(());
        }
        if size(v.aval()) == 1 {
            self.line(format!("let {name}: {ty} = {expr};"));
        } else {
            self.line(format!("let mut {name}: {ty} = {expr};"));
            self.own(v);
        }
        self.names.insert(
            v.id(),
            Name {
                expr: name,
                is_ref: false,
            },
        );
        Ok(())
    }

    /// Whether `v` is (a name of) an input that the function updates in
    /// place ([`Input::Mut`]).
    fn is_mut_input(&self, v: &Var) -> bool {
        let Some(name) = self.names.get(&v.id()) else {
            return false;
        };
        self.mut_inputs
            .iter()
            .any(|id| self.names.get(id).is_some_and(|n| n.expr == name.expr))
    }

    fn alias(&mut self, v: &Var, name: Name) {
        self.names.insert(v.id(), name);
    }

    fn scope(&self) -> &Scope {
        self.scopes.last().expect("a function is being emitted")
    }

    /// Marks an array as a mutable local of the current function.
    fn own(&mut self, v: &Var) {
        if let Some(s) = self.scopes.last_mut() {
            s.owned.insert(v.id());
        }
    }

    /// Whether the array `a` may be updated in place by the current
    /// equation: a mutable local of this function, not used afterwards.
    fn reusable(&self, a: &Atom) -> bool {
        let Atom::Var(v) = a else {
            return false;
        };
        !skip().in_place
            && size(v.aval()) > 1
            && !self.scope().fused.contains(&v.id())
            && !self.views.contains(&v.id())
            && self.reusable_at(self.scopes.len() - 1, v.id())
    }

    /// Whether the variable `id` is not used after the current equation of
    /// scope `d`, and is a mutable local there (or a branch input that
    /// stands for such a variable of the parent).
    fn reusable_at(&self, d: usize, id: u64) -> bool {
        if self.views.contains(&id) {
            return false;
        }
        let s = &self.scopes[d];
        let r = s.root(id);
        if s.last_use.get(&r) != Some(&s.pos) || s.view_last.get(&r) == Some(&s.pos) {
            return false;
        }
        if s.owned.contains(&r) {
            return true;
        }
        match s.inherited.get(&r) {
            Some(&p) if d > 0 => self.reusable_at(d - 1, p),
            _ => false,
        }
    }

    /// Emits the constants and equations of `f` (its inputs already named).
    fn function_body(&mut self, f: &Function) -> Result<()> {
        for (v, x) in &f.constvars {
            if size(v.aval()) == 1 {
                let lit = elem_lit(x, 0)?;
                self.bind(v, &lit)?;
            } else if let Some(name) = self.blob_const(x)? {
                self.names.insert(
                    v.id(),
                    Name {
                        expr: name,
                        is_ref: false,
                    },
                );
            } else {
                let elems: Vec<String> = (0..x.size())
                    .map(|i| elem_lit(x, i))
                    .collect::<Result<_>>()?;
                // An empty array is a static `[]`.
                if !elems.is_empty() && elems.iter().all(|e| *e == elems[0]) {
                    // `[v; N]` (a fill, which needs no static).
                    self.uniform_consts.insert(v.id(), elems[0].clone());
                    self.names.insert(
                        v.id(),
                        Name {
                            expr: format!("[{}; {}]", elems[0], elems.len()),
                            is_ref: false,
                        },
                    );
                    continue;
                }
                let ty = self.ty(v.aval())?;
                let name = self.static_array(&ty, &elems.join(", "));
                self.names.insert(
                    v.id(),
                    Name {
                        expr: name,
                        is_ref: false,
                    },
                );
            }
        }
        let consts: HashMap<u64, HostArray> = f
            .constvars
            .iter()
            .map(|(v, x)| (v.id(), x.clone()))
            .collect();
        let mut scope = analyze(f);
        if self.scopes.is_empty() && !skip().in_place {
            scope.owned.extend(self.mut_inputs.iter().copied());
        }
        scope.inherited = std::mem::take(&mut self.pending_inherit);
        scope.owned.extend(std::mem::take(&mut self.pending_owned));
        self.scopes.push(scope);
        let mut result = Ok(());
        for (i, e) in f.eqns.iter().enumerate() {
            self.scopes.last_mut().expect("pushed above").pos = i;
            result = self
                .eqn(e, &consts)
                .map_err(|m| Error(format!("{} ({}): {}", e.prim.name(), loc(e), m.0)));
            if result.is_err() {
                break;
            }
        }
        self.scopes.pop();
        result
    }

    fn eqn(&mut self, e: &Eqn, consts: &HashMap<u64, HostArray>) -> Result<()> {
        let name = e.prim.name();
        // Operations whose results are all empty (as MJX's unused fields):
        // empty arrays, nothing to compute.
        if !e.outputs.is_empty() && e.outputs.iter().all(|o| size(o.aval()) == 0) {
            for o in &e.outputs {
                let name = match self.targets.get(&o.id()) {
                    Some(t) => t.clone(),
                    None => {
                        let ty = self.ty(o.aval())?;
                        self.line(format!("let v{}: {ty} = [];", o.id()));
                        format!("v{}", o.id())
                    }
                };
                let is_ref = self.targets.contains_key(&o.id());
                self.names.insert(o.id(), Name { expr: name, is_ref });
            }
            return Ok(());
        }
        if let Some(&(sv, cv)) = self.scope().sin_cos.get(&e.outputs[0].id()) {
            // The pair is computed at the first of the two.
            if !self.names.contains_key(&sv) {
                let x = self.val(&e.inputs[0])?;
                // Through the kernels, as every other `sin` and `cos`, so
                // that the results match the native backend and the
                // interpreter on every target (`rt::Ops` keeps Apple's
                // `sincos` out; elsewhere LLVM still merges the two calls).
                let ty = elem_ty(e.outputs[0].aval().dtype).unwrap_or("?");
                self.line(format!(
                    "let (v{sv}, v{cv}) = (<{ty} as rt::Ops>::unary(rt::UnaryOp::Sin, {x}), \
                     <{ty} as rt::Ops>::unary(rt::UnaryOp::Cos, {x}));"
                ));
                for id in [sv, cv] {
                    self.names.insert(
                        id,
                        Name {
                            expr: format!("v{id}"),
                            is_ref: false,
                        },
                    );
                }
            }
            return Ok(());
        }
        // `round` has a rounding method (handled below); the unary operation
        // of the same name rounds halfway cases away from zero only.
        if let Some(op) = UnaryOp::ALL.into_iter().find(|o| o.name() == name)
            && name != "round"
            && e.inputs.len() == 1
            && !e.inputs[0].aval().dtype.is_complex()
            && e.inputs[0].aval().dtype == e.outputs[0].aval().dtype
        {
            let t = e.outputs[0].aval().dtype;
            return self.elementwise(e, |a| unary_expr(op, t, &a[0]));
        }
        if let Some(op) = BinaryOp::ALL.into_iter().find(|o| o.name() == name)
            && e.inputs.len() == 2
        {
            let t = e.outputs[0].aval().dtype;
            return self.elementwise(e, |a| binary_expr(op, t, &a[0], &a[1]));
        }
        if let Some(op) = CompareOp::ALL.into_iter().find(|o| o.name() == name) {
            let t = e.inputs[0].aval().dtype;
            return self.elementwise(e, |a| compare_expr(op, t, &a[0], &a[1]));
        }
        match name {
            "convert_element_type" => {
                let (from, to) = (e.inputs[0].aval().dtype, e.outputs[0].aval().dtype);
                self.elementwise(e, |a| convert_expr(from, to, &a[0]))
            }
            "bitcast_convert_type" => {
                let (from, to) = (e.inputs[0].aval().dtype, e.outputs[0].aval().dtype);
                match bitcast_expr(from, to, "X") {
                    Some(_) => self
                        .elementwise(e, |a| bitcast_expr(from, to, &a[0]).expect("checked above")),
                    None => self.fallback(e),
                }
            }
            "select_n"
                if e.inputs.len() == 3
                    && size(e.outputs[0].aval()) > 1
                    && (size(&e.inputs[0].aval()) == 1
                        || matches!(&e.inputs[0], Atom::Var(p) if self.scope().uniform.contains_key(&p.id()))) =>
            {
                self.uniform_select(e)
            }
            "select_n" => {
                let pred_bool = e.inputs[0].aval().dtype == DType::Bool;
                self.elementwise(e, |a| {
                    if pred_bool {
                        format!("if {} {{ {} }} else {{ {} }}", a[0], a[2], a[1])
                    } else {
                        let mut arms: Vec<String> = a[1..a.len() - 1]
                            .iter()
                            .enumerate()
                            .map(|(k, c)| format!("{k} => {c}"))
                            .collect();
                        arms.push(format!("_ => {}", a[a.len() - 1]));
                        format!("match {} {{ {} }}", a[0], arms.join(", "))
                    }
                })
            }
            "clamp" => {
                let t = e.outputs[0].aval().dtype;
                self.elementwise(e, |a| {
                    let inner = binary_expr(BinaryOp::Max, t, &a[1], &a[0]);
                    binary_expr(BinaryOp::Min, t, &inner, &a[2])
                })
            }
            "integer_pow" => {
                let Params::IntegerPow { y } = e.params else {
                    return err("parameters");
                };
                let t = e.outputs[0].aval().dtype;
                if matches!(t, DType::F32 | DType::F64) && y != 0 && y.unsigned_abs() <= 16 {
                    return self
                        .elementwise(e, |a| float_pow_expr(&a[0], y, elem_ty(t).unwrap_or("?")));
                }
                self.elementwise(e, |a| format!("rt::integer_pow({}, {y})", a[0]))
            }
            "round" => {
                let op = match e.params {
                    Params::Round {
                        method: ruxla_ir::RoundingMethod::ToNearestEven,
                    } => UnaryOp::RoundEven,
                    _ => UnaryOp::Round,
                };
                let t = e.outputs[0].aval().dtype;
                self.elementwise(e, |a| unary_expr(op, t, &a[0]))
            }
            "is_finite" => {
                let t = elem_ty(e.inputs[0].aval().dtype)?;
                self.elementwise(e, |a| format!("<{t} as rt::Ops>::is_finite({})", a[0]))
            }
            "reshape" => {
                // The same elements in the same order.
                let a = &e.inputs[0];
                match a {
                    Atom::Var(v) => {
                        let n = self.name(v)?.clone();
                        self.alias(&e.outputs[0], n);
                        Ok(())
                    }
                    Atom::Lit(_) => {
                        let x = self.val(a)?;
                        self.bind(&e.outputs[0], &x)
                    }
                }
            }
            "broadcast_in_dim" | "transpose" | "slice" | "concatenate" | "rev" | "pad"
            | "squeeze" | "expand_dims" | "copy" => self.movement(e),
            "iota" => self.movement(e),
            "dynamic_slice" => self.dynamic_slice(e),
            "dynamic_update_slice" => self.dynamic_update_slice(e),
            "gather" => self.gather(e, consts),
            "scatter" | "scatter-add" | "scatter_add" | "scatter-mul" | "scatter_mul"
            | "scatter-min" | "scatter_min" | "scatter-max" | "scatter_max" => {
                self.scatter(e, consts)
            }
            "reduce_sum" | "reduce_max" | "reduce_min" | "reduce_and" | "reduce_or" => {
                self.reduce(e)
            }
            "threefry2x32" => self.threefry(e),
            "cumsum" | "cumprod" | "cummax" | "cummin" => self.cumulative(e),
            "argmax" | "argmin" => self.arg_min_max(e),
            "sort" => self.sort(e),
            "conv_general_dilated" => self.conv(e),
            "dot_general" => self.dot_general(e),
            "top_k" => self.top_k(e),
            "cholesky" => self.cholesky(e),
            "triangular_solve" => self.triangular_solve(e),
            "cond" => self.cond(e),
            "while" => self.while_loop(e),
            "scan" => self.scan(e),
            _ => self.fallback(e),
        }
    }

    /// An elementwise operation: `expr` of the operands' elements.
    fn elementwise(&mut self, e: &Eqn, expr: impl Fn(&[String]) -> String) -> Result<()> {
        let out = &e.outputs[0];
        let n = size(out.aval());
        if n == 1 {
            let args: Vec<String> = e
                .inputs
                .iter()
                .map(|a| self.val(a))
                .collect::<Result<_>>()?;
            return self.bind(out, &expr(&args));
        }
        if self.scope().fused.contains(&out.id()) {
            let args: Vec<String> = e
                .inputs
                .iter()
                .map(|a| self.at(a, "@I@"))
                .collect::<Result<_>>()?;
            self.fused.insert(out.id(), expr(&args));
            return Ok(());
        }
        let probe_args: Vec<String> = e
            .inputs
            .iter()
            .map(|a| self.at(a, "i"))
            .collect::<Result<_>>()?;
        let moved_ids = moved_ids(&probe_args);
        if !moved_ids.is_empty() {
            return self.elementwise_moved(e, &expr, &moved_ids);
        }
        let args: Vec<String> = e
            .inputs
            .iter()
            .map(|a| self.at(a, "i"))
            .collect::<Result<_>>()?;
        // An operand of the same type that is no longer used: in place.
        let target = e.inputs.iter().find(|a| {
            a.aval().dtype == out.aval().dtype && size(&a.aval()) == n && self.reusable(a)
        });
        if let Some(Atom::Var(v)) = target {
            let name = self.name(v)?.clone();
            self.line(format!(
                "for i in 0..{n}usize {{ let t = {}; {}[i] = t; }}",
                expr(&args),
                name.expr
            ));
            self.names.insert(out.id(), name);
            self.own(out);
            return Ok(());
        }
        self.bind(out, &format!("rt::build(|i| {})", expr(&args)))
    }

    /// An elementwise operation some of whose operands are data movement
    /// that was not built ([`Scope::virtual_moves`]): the loop is split into
    /// runs over which each such operand reads one source at a fixed stride,
    /// so the moved arrays are never built (a `roll`, a concatenation of two
    /// slices, makes two runs). With too many runs, the operands are built.
    fn elementwise_moved(
        &mut self,
        e: &Eqn,
        expr: &dyn Fn(&[String]) -> String,
        ids: &[u64],
    ) -> Result<()> {
        const MAX_RUNS: usize = 8;
        let out = &e.outputs[0];
        let n = size(out.aval());
        let moved: Vec<Option<(Vec<Atom>, Vec<Src>)>> =
            ids.iter().map(|id| self.moves.get(id).cloned()).collect();
        // Each run: its start, its length, and for each moved operand its
        // source, first index, and stride.
        let mut runs: Vec<(usize, usize, Vec<RunPart>)> = Vec::new();
        let mut ok = true;
        let mut o = 0;
        while o < n && ok {
            let mut parts: Vec<Option<(usize, i64, i64)>> = Vec::new();
            for m in &moved {
                parts.push(match m {
                    Some((_, map)) => match map[o] {
                        Src::In(k, i) => Some((k, i, 0)),
                        _ => {
                            ok = false;
                            None
                        }
                    },
                    None => None,
                });
            }
            let mut len = 1;
            'grow: while o + len < n {
                let mut next = parts.clone();
                for (p, m) in next.iter_mut().zip(&moved) {
                    let (Some((k, base, stride)), Some((_, map))) = (p.as_mut(), m) else {
                        continue;
                    };
                    let Src::In(k2, i2) = map[o + len] else {
                        break 'grow;
                    };
                    if k2 != *k {
                        break 'grow;
                    }
                    if len == 1 {
                        *stride = i2 - *base;
                    } else if i2 != *base + *stride * len as i64 {
                        break 'grow;
                    }
                }
                parts = next;
                len += 1;
            }
            runs.push((o, len, parts));
            o += len;
            if runs.len() > MAX_RUNS {
                ok = false;
            }
        }
        // Short runs of a small array make loops that vectorize worse than
        // a copy and one loop (a `roll` by one of 64 booleans makes runs of
        // 1 and 63): the operands are built then.
        const MIN_RUN: usize = 16;
        const LARGE: usize = 512;
        if ok && n < LARGE && runs.len() > 1 && runs.iter().any(|r| r.1 < MIN_RUN) {
            ok = false;
        }
        if !ok && n >= LARGE {
            // Moves of large arrays whose elements are an affine function of
            // the output's multi-index (broadcasts, transposes, slices, and
            // their compositions) are read through index arithmetic instead
            // (small ones are faster built by copies).
            let dims = out.aval().shape.dims().to_vec();
            let affine: Option<Vec<(usize, i64, Vec<i64>)>> = moved
                .iter()
                .map(|m| m.as_ref().and_then(|(_, map)| affine_offset(map, &dims)))
                .collect();
            if let Some(affine) = affine {
                return self.elementwise_affine(e, expr, ids, &moved, &affine);
            }
        }
        if !ok {
            for &id in ids {
                self.materialize_move(id)?;
            }
            return self.elementwise(e, expr);
        }
        // The source names of the moved operands (an in-place target must
        // not be one of them: the runs read them out of order).
        let mut sources: HashSet<String> = HashSet::new();
        // A fused source is an expression that may read any array.
        let mut fused_source = false;
        for (srcs, _) in moved.iter().flatten() {
            for a in srcs {
                if let Atom::Var(v) = a {
                    fused_source |= self.fused.contains_key(&v.id());
                    if let Some(nm) = self.names.get(&v.id()) {
                        sources.insert(nm.expr.clone());
                    }
                }
            }
        }
        let target = e.inputs.iter().find(|a| {
            !fused_source
                && a.aval().dtype == out.aval().dtype
                && size(&a.aval()) == n
                && self.reusable(a)
                && !matches!(a, Atom::Var(v) if self.names.get(&v.id()).is_some_and(|nm| sources.contains(&nm.expr)))
        });
        let (name, _) = match target {
            Some(Atom::Var(v)) => (self.name(v)?.clone(), false),
            _ => {
                let ty = self.ty(out.aval())?;
                let zero = format!("<{} as Default>::default()", elem_ty(out.aval().dtype)?);
                let name = format!("v{}", out.id());
                self.line(format!("let mut {name}: {ty} = [{zero}; {n}];"));
                (
                    Name {
                        expr: name,
                        is_ref: false,
                    },
                    true,
                )
            }
        };
        for (start, len, parts) in &runs {
            let i = if *start == 0 {
                "i".to_string()
            } else {
                format!("{start} + i")
            };
            let mut reads = Vec::new();
            for (k, &id) in ids.iter().enumerate() {
                let (Some((src, base, stride)), Some((srcs, _))) = (&parts[k], &moved[k]) else {
                    continue;
                };
                let idx = match (*base, *stride) {
                    (b, 0) => format!("{b}"),
                    (0, 1) => "i".to_string(),
                    (b, 1) => format!("{b} + i"),
                    // Negative strides (`rev`) go down from the base.
                    (b, st) if st < 0 => format!("{b} - {} * i", -st),
                    (b, st) => format!("{b} + {st} * i"),
                };
                reads.push((format!("@M{id}@"), self.at(&srcs[*src], &idx)?));
            }
            let mut args = Vec::new();
            for a in &e.inputs {
                let mut x = self.at(a, &i)?;
                for (p, r) in &reads {
                    x = x.replace(p, r);
                }
                args.push(x);
            }
            self.line(format!(
                "for i in 0..{len}usize {{ let t = {}; {}[{i}] = t; }}",
                expr(&args),
                name.expr
            ));
        }
        self.names.insert(out.id(), name);
        self.own(out);
        Ok(())
    }

    /// [`Self::elementwise_moved`] when every moved operand reads one source
    /// at an affine offset of the output's multi-index (`affine`: the
    /// source, the base, and the stride of each dimension): nested loops
    /// over the output's dimensions (adjacent ones merged where every
    /// operand reads them contiguously) that read the sources directly.
    fn elementwise_affine(
        &mut self,
        e: &Eqn,
        expr: &dyn Fn(&[String]) -> String,
        ids: &[u64],
        moved: &[Option<(Vec<Atom>, Vec<Src>)>],
        affine: &[(usize, i64, Vec<i64>)],
    ) -> Result<()> {
        let out = &e.outputs[0];
        let n = size(out.aval());
        // The dimensions, with each operand's strides and the output's.
        let mut dims: Vec<usize> = out.aval().shape.dims().to_vec();
        let mut ostrides: Vec<i64> = strides(&dims).iter().map(|&x| x as i64).collect();
        let mut sstrides: Vec<Vec<i64>> = affine.iter().map(|a| a.2.clone()).collect();
        // Drop dimensions of size 1, then merge `d` into `d - 1` where every
        // stride of `d - 1` is that of `d` times its size.
        let keep: Vec<usize> = (0..dims.len()).filter(|&d| dims[d] > 1).collect();
        dims = keep.iter().map(|&d| dims[d]).collect();
        ostrides = keep.iter().map(|&d| ostrides[d]).collect();
        for st in &mut sstrides {
            *st = keep.iter().map(|&d| st[d]).collect();
        }
        let mut d = dims.len();
        while d > 1 {
            d -= 1;
            let size = dims[d] as i64;
            let mergeable = ostrides[d - 1] == ostrides[d] * size
                && sstrides.iter().all(|st| st[d - 1] == st[d] * size);
            if mergeable {
                dims[d - 1] *= dims[d];
                dims.remove(d);
                ostrides.remove(d - 1);
                for st in &mut sstrides {
                    st.remove(d - 1);
                }
            }
        }
        let rank = dims.len();
        let index = |strides: &[i64], base: i64| {
            let mut terms: Vec<String> = Vec::new();
            if base != 0 {
                terms.push(format!("{base}"));
            }
            for (d, &st) in strides.iter().enumerate() {
                match st {
                    0 => {}
                    1 => terms.push(format!("i{d}")),
                    _ => terms.push(format!("i{d} * {st}")),
                }
            }
            if terms.is_empty() {
                "0".to_string()
            } else {
                terms.join(" + ")
            }
        };
        let mut reads = Vec::new();
        for (k, ((&id, m), (src, base, _))) in ids.iter().zip(moved).zip(affine).enumerate() {
            let (srcs, _) = m.as_ref().expect("affine moves have sources");
            let at = index(&sstrides[k], *base);
            reads.push((format!("@M{id}@"), self.at(&srcs[*src], &at)?));
        }
        let mut args = Vec::new();
        for a in &e.inputs {
            let mut x = self.at(a, "i")?;
            for (p, r) in &reads {
                x = x.replace(p, r);
            }
            args.push(x);
        }
        let ty = self.ty(out.aval())?;
        let zero = format!("<{} as Default>::default()", elem_ty(out.aval().dtype)?);
        let name = format!("v{}", out.id());
        self.line(format!("let mut {name}: {ty} = [{zero}; {n}];"));
        for (d, &size) in dims.iter().enumerate() {
            self.line(format!("for i{d} in 0..{size}usize {{"));
            self.indent += 1;
        }
        self.line(format!("let i = {};", index(&ostrides, 0)));
        self.line(format!("let t = {}; {name}[i] = t;", expr(&args)));
        for _ in 0..rank {
            self.indent -= 1;
            self.line("}");
        }
        self.names.insert(
            out.id(),
            Name {
                expr: name,
                is_ref: false,
            },
        );
        self.own(out);
        Ok(())
    }

    /// Builds a data movement result that was not built
    /// ([`Scope::virtual_moves`]).
    fn materialize_move(&mut self, id: u64) -> Result<()> {
        let Some((srcs, map)) = self.moves.remove(&id) else {
            return Ok(());
        };
        let n = map.len();
        let dtype = srcs
            .iter()
            .map(|a| a.aval().dtype)
            .next()
            .ok_or_else(|| Error("a data movement without sources".into()))?;
        let pairs: Vec<(usize, Src)> = map.into_iter().enumerate().collect();
        let t = elem_ty(dtype)?;
        let zero = format!("<{t} as Default>::default()");
        let name = format!("v{id}");
        self.line(format!("let mut {name}: [{t}; {n}] = [{zero}; {n}];"));
        self.copies(&name, false, &pairs, &srcs, None, &zero, "", "", None)?;
        self.names.insert(
            id,
            Name {
                expr: name.clone(),
                is_ref: false,
            },
        );
        // A mutable local: the operation that reads it may write in place.
        if let Some(s) = self.scopes.last_mut() {
            s.owned.insert(id);
            s.fused.remove(&id);
        }
        // Fused expressions that read it: from the array now.
        let p = format!("@M{id}@");
        for x in self.fused.values_mut() {
            if x.contains(&p) {
                *x = x.replace(&p, &format!("{name}[@I@]"));
            }
        }
        Ok(())
    }

    /// A select whose predicate is one value broadcast: one branch for the
    /// whole array, writing into a case that is not used afterwards.
    fn uniform_select(&mut self, e: &Eqn) -> Result<()> {
        let p = match &e.inputs[0] {
            Atom::Var(pv) if size(pv.aval()) > 1 => self.scope().uniform[&pv.id()].clone(),
            a => a.clone(),
        };
        let p = self.val(&p)?;
        let p = if e.inputs[0].aval().dtype == DType::Bool {
            p
        } else {
            format!("({p} != 0)")
        };
        let (c0, c1) = (&e.inputs[1], &e.inputs[2]);
        let out = &e.outputs[0];
        for (keep, other, cond) in [(c0, c1, p.clone()), (c1, c0, format!("!{p}"))] {
            if self.reusable(keep)
                && let Atom::Var(v) = keep
            {
                let n = self.name(v)?.clone();
                let o = self.val(other)?;
                let target = if self.by_ref(&n) {
                    format!("*{}", n.expr)
                } else {
                    n.expr.clone()
                };
                self.line(format!("if {cond} {{ {target} = {o}; }}"));
                self.names.insert(out.id(), n);
                self.own(out);
                return Ok(());
            }
        }
        let (a, b) = (self.val(c1)?, self.val(c0)?);
        self.bind(out, &format!("if {p} {{ {a} }} else {{ {b} }}"))
    }

    /// The expression of a copied element.
    fn src_expr(
        &self,
        srcs: &[Atom],
        s: Src,
        pad: Option<&str>,
        zero: &str,
        base: &str,
        idx: &str,
    ) -> Result<String> {
        Ok(match s {
            Src::In(k, _) => {
                let a = &srcs[k];
                if size(&a.aval()) == 1 {
                    self.val(a)?
                } else {
                    let i = if base.is_empty() {
                        idx.to_string()
                    } else {
                        format!("{base} + {idx}")
                    };
                    self.at(a, &i)?
                }
            }
            Src::Pad => pad
                .ok_or_else(|| Error("padding without a value".into()))?
                .to_string(),
            Src::Zero => zero.to_string(),
        })
    }

    /// Writes into `dst` (a mutable array, or a scalar variable when the
    /// destination has one element) the copies of `pairs` (destination,
    /// source), destinations offset by `dst_base`, sources by `src_base`.
    /// The pairs with the elements of data movement results that were not
    /// built ([`Scope::virtual_moves`]) replaced by their sources.
    fn resolve(&self, srcs: &[Atom], pairs: &[(usize, Src)]) -> (Vec<Atom>, Vec<(usize, Src)>) {
        let mut out: Vec<Atom> = Vec::new();
        let mut add = |a: &Atom| match out.iter().position(|b| b == a) {
            Some(k) => k,
            None => {
                out.push(a.clone());
                out.len() - 1
            }
        };
        let resolved = pairs
            .iter()
            .map(|&(o, s)| {
                let s = match s {
                    Src::In(k, i) => match &srcs[k] {
                        Atom::Var(v) if self.moves.contains_key(&v.id()) => {
                            let (vs, map) = &self.moves[&v.id()];
                            match map[i as usize] {
                                Src::In(k2, i2) => Src::In(add(&vs[k2]), i2),
                                other => other,
                            }
                        }
                        a => Src::In(add(a), i),
                    },
                    other => other,
                };
                (o, s)
            })
            .collect();
        (out, resolved)
    }

    /// [`Self::copies`] of `pairs` (grouped by source, without combining)
    /// as a table of positions for each source, so that each loop reads
    /// one source (a table with a `match` on the source per element makes
    /// an indirect jump per element).
    #[allow(clippy::too_many_arguments)]
    fn copies_by_source(
        &mut self,
        dst: &str,
        pairs: &[(usize, Src)],
        srcs: &[Atom],
        pad: Option<&str>,
        zero: &str,
        at: &dyn Fn(String) -> String,
        src_base: &str,
    ) -> Result<()> {
        let mut start = 0;
        while start < pairs.len() {
            let same = |s: Src| match (pairs[start].1, s) {
                (Src::In(a, _), Src::In(b, _)) => a == b,
                (a, b) => std::mem::discriminant(&a) == std::mem::discriminant(&b),
            };
            let end = start + pairs[start..].iter().take_while(|&&(_, s)| same(s)).count();
            let group = &pairs[start..end];
            let entries: Vec<[i64; 2]> = group
                .iter()
                .map(|&(o, s)| match s {
                    Src::In(_, i) => [o as i64, i],
                    _ => [o as i64, 0],
                })
                .collect();
            let table = self.pair_table("usize", &entries)?;
            let v = match group[0].1 {
                Src::In(k, _) => {
                    let a = &srcs[k];
                    if size(&a.aval()) == 1 {
                        self.val(a)?
                    } else if src_base.is_empty() {
                        self.at(a, "i")?
                    } else {
                        self.at(a, &format!("{src_base} + i"))?
                    }
                }
                Src::Pad => pad
                    .ok_or_else(|| Error("padding without a value".into()))?
                    .to_string(),
                Src::Zero => zero.to_string(),
            };
            self.line(format!("for &[o, i] in {table}.iter() {{"));
            self.indent += 1;
            self.line("let _ = i;");
            self.line(format!("{dst}[{}] = {v};", at("o".into())));
            self.indent -= 1;
            self.line("}");
            start = end;
        }
        Ok(())
    }

    // The source and destination each need a buffer, an offset, and strides.
    #[allow(clippy::too_many_arguments)]
    fn copies(
        &mut self,
        dst: &str,
        dst_scalar: bool,
        pairs: &[(usize, Src)],
        srcs: &[Atom],
        pad: Option<&str>,
        zero: &str,
        dst_base: &str,
        src_base: &str,
        combine: Option<(BinaryOp, DType)>,
    ) -> Result<()> {
        let (srcs, pairs) = if src_base.is_empty() {
            self.resolve(srcs, pairs)
        } else {
            (srcs.to_vec(), pairs.to_vec())
        };
        let (srcs, pairs) = (&srcs[..], &pairs[..]);
        let at = |o: String| {
            if dst_base.is_empty() {
                o
            } else {
                format!("{dst_base} + {o}")
            }
        };
        let assign = |target: String, value: String| match combine {
            None => format!("{target} = {value};"),
            Some((op, t)) => format!("{target} = {};", binary_expr(op, t, &target, &value)),
        };
        if dst_scalar {
            for &(_, s) in pairs {
                let v = self.src_expr(
                    srcs,
                    s,
                    pad,
                    zero,
                    src_base,
                    &match s {
                        Src::In(_, i) => i.to_string(),
                        _ => "0".into(),
                    },
                )?;
                self.line(assign(dst.to_string(), v));
            }
            return Ok(());
        }
        let mut pats = patterns(pairs);
        if pats.len() > 8 {
            // Interleaved sources (a `stack` along the last axis, say) make
            // runs of one element; the copies of each source alone may
            // still form a few patterns.
            let by_source = patterns_by_source(pairs);
            if by_source.len() < pats.len() {
                pats = by_source;
            }
        }
        let grouped;
        let mut pairs = pairs;
        if pats.len() > 64 && combine.is_none() {
            // Elements of several sources interleaved (a concatenation then
            // a transpose, say): each element is written once, so the
            // copies can go source by source, which often makes a few
            // strided loops.
            let mut g = pairs.to_vec();
            g.sort_by_key(|&(o, s)| {
                let k = match s {
                    Src::Pad => 0,
                    Src::Zero => 1,
                    Src::In(k, _) => k + 2,
                };
                (k, o)
            });
            let gp = patterns(&g);
            if gp.len() <= 64 {
                grouped = g;
                pairs = &grouped;
                pats = gp;
            } else {
                return self.copies_by_source(dst, &g, srcs, pad, zero, &at, src_base);
            }
        }
        if pats.len() > 64 {
            // A table of sources.
            let codes: Vec<[i64; 2]> = pairs
                .iter()
                .map(|&(o, s)| {
                    let c = match s {
                        Src::In(k, i) => code(k, i as usize),
                        Src::Pad => -1,
                        Src::Zero => 0,
                    };
                    [o as i64, c]
                })
                .collect();
            let table = self.pair_table("i64", &codes)?;
            self.line(format!("for &[o, m] in {table}.iter() {{"));
            self.indent += 1;
            self.line("let o = o as usize;");
            let mut arms = Vec::new();
            for (k, a) in srcs.iter().enumerate() {
                let i = if src_base.is_empty() {
                    "(m & 0xffff_ffff) as usize".to_string()
                } else {
                    format!("{src_base} + (m & 0xffff_ffff) as usize")
                };
                let v = if size(&a.aval()) == 1 {
                    self.val(a)?
                } else {
                    self.at(a, &i)?
                };
                arms.push(format!("{} => {v}", k + 1));
            }
            arms.push(format!("0 => {zero}"));
            arms.push(format!("_ => {}", pad.unwrap_or(zero)));
            self.line(assign(
                format!("{dst}[{}]", at("o".into())),
                format!("match m >> 32 {{ {} }}", arms.join(", ")),
            ));
            self.indent -= 1;
            self.line("}");
            return Ok(());
        }
        for p in pats {
            let r = p.run;
            let start = match r.src {
                Src::In(_, s) => s,
                _ => 0,
            };
            // The loops, outermost first.
            let depth = p.levels.len();
            for (l, &(reps, _, _)) in p.levels.iter().enumerate().rev() {
                self.line(format!("for r{l} in 0..{reps}usize {{"));
                self.indent += 1;
            }
            let mut o0 = r.out.to_string();
            let mut s_terms: Vec<(String, i64)> = Vec::new();
            for (l, &(_, dout, dstart)) in p.levels.iter().enumerate() {
                o0 = format!("{o0} + r{l} * {dout}");
                if dstart != 0 {
                    s_terms.push((format!("r{l}"), dstart));
                }
            }
            let s0 = if s_terms.iter().any(|(_, d)| *d < 0) {
                let terms: Vec<String> = s_terms
                    .iter()
                    .map(|(v, d)| format!(" + ({v} as i64) * {d}"))
                    .collect();
                format!("(({start}i64){}) as usize", terms.concat())
            } else {
                let terms: Vec<String> = s_terms
                    .iter()
                    .map(|(v, d)| format!(" + {v} * {d}"))
                    .collect();
                format!("{start}{}", terms.concat())
            };
            let scalar_src = match r.src {
                Src::In(k, _) => size(&srcs[k].aval()) == 1,
                _ => true,
            };
            if r.len == 1 {
                let v = self.src_expr(srcs, r.src, pad, zero, src_base, &s0)?;
                self.line(assign(format!("{dst}[{}]", at(o0.clone())), v));
            } else if (scalar_src || r.stride == 0) && combine.is_none() {
                let v = self.src_expr(srcs, r.src, pad, zero, src_base, &s0)?;
                self.line(format!(
                    "{dst}[{}..{}].fill({v});",
                    at(o0.clone()),
                    at(format!("{o0} + {}", r.len))
                ));
            } else if r.stride == 1
                && combine.is_none()
                && !matches!(r.src, Src::In(k, _) if self.is_fused(&srcs[k]))
            {
                let Src::In(k, _) = r.src else { unreachable!() };
                let s_lo = if src_base.is_empty() {
                    s0.clone()
                } else {
                    format!("{src_base} + {s0}")
                };
                let src = self.slice(&srcs[k], &s_lo, &format!("{s_lo} + {}", r.len))?;
                self.line(format!(
                    "{dst}[{}..{}].copy_from_slice(&{src});",
                    at(o0.clone()),
                    at(format!("{o0} + {}", r.len))
                ));
            } else {
                self.line(format!("for j in 0..{}usize {{", r.len));
                self.indent += 1;
                let idx = if r.stride >= 0 {
                    format!("{s0} + j * {}", r.stride)
                } else {
                    format!("{s0} - j * {}", -r.stride)
                };
                let v = self.src_expr(srcs, r.src, pad, zero, src_base, &idx)?;
                self.line(assign(format!("{dst}[{}]", at(format!("{o0} + j"))), v));
                self.indent -= 1;
                self.line("}");
            }
            for _ in 0..depth {
                self.indent -= 1;
                self.line("}");
            }
        }
        Ok(())
    }

    /// Binds `out` to an array built from copies (every element written).
    fn build_from(
        &mut self,
        out: &Var,
        pairs: &[(usize, Src)],
        srcs: &[Atom],
        pad: Option<&str>,
        src_base: &str,
    ) -> Result<()> {
        let (srcs, pairs) = if src_base.is_empty() {
            self.resolve(srcs, pairs)
        } else {
            (srcs.to_vec(), pairs.to_vec())
        };
        let (srcs, pairs) = (&srcs[..], &pairs[..]);
        // Used only by other data movement: not built.
        if self.scope().virtual_moves.contains(&out.id()) && pad.is_none() {
            let mut map = vec![Src::Zero; size(out.aval())];
            for &(o, s) in pairs {
                map[o] = s;
            }
            self.moves.insert(out.id(), (srcs.to_vec(), map));
            return Ok(());
        }
        let t = out.aval().dtype;
        let zero = format!("<{} as Default>::default()", elem_ty(t)?);
        if size(out.aval()) == 1 {
            let (_, s) = pairs[0];
            let idx = match s {
                Src::In(_, i) => i.to_string(),
                _ => "0".into(),
            };
            let v = self.src_expr(srcs, s, pad, &zero, src_base, &idx)?;
            return self.bind(out, &v);
        }
        let ty = self.ty(out.aval())?;
        let name = format!("v{}", out.id());
        // A broadcast of one value.
        let same = |s: Src| match s {
            Src::In(k, i) => {
                if size(&srcs[k].aval()) == 1 {
                    Src::In(k, 0)
                } else {
                    Src::In(k, i)
                }
            }
            s => s,
        };
        let first = same(pairs[0].1);
        if pairs.len() == size(out.aval()) && pairs.iter().all(|&(_, s)| same(s) == first) {
            let idx = match first {
                Src::In(_, i) => i.to_string(),
                _ => "0".into(),
            };
            let v = self.src_expr(srcs, first, pad, &zero, src_base, &idx)?;
            if self.targets.contains_key(&out.id()) {
                return self.bind(out, &format!("[{v}; {}]", size(out.aval())));
            }
            // Not built: a fill `[s; N]` where a whole array is needed, and
            // the value itself where an element is read (`at`). The value is
            // kept in a local of its own, which nothing updates.
            let s = if is_literal(&v) {
                v
            } else {
                let s = self.fresh("u");
                self.line(format!("let {s}: {} = {v};", elem_ty(t)?));
                s
            };
            self.uniform_consts.insert(out.id(), s.clone());
            self.names.insert(
                out.id(),
                Name {
                    expr: format!("[{s}; {}]", size(out.aval())),
                    is_ref: false,
                },
            );
            return Ok(());
        }
        let target = self.targets.get(&out.id()).cloned().filter(|t| {
            !self.into_targets.contains(&out.id())
                || !srcs
                    .iter()
                    .any(|a| matches!(a, Atom::Var(v) if self.names.get(&v.id()).is_some_and(|n| &n.expr == t)))
        });
        let (name, is_ref) = match target {
            Some(t) => {
                // The destination holds initialized elements: cleared only if
                // the copies leave some of them.
                let mut covered = vec![false; size(out.aval())];
                for &(o, _) in pairs {
                    covered[o] = true;
                }
                if !covered.iter().all(|&c| c) {
                    self.line(format!("*{t} = [{zero}; {}];", size(out.aval())));
                }
                (t, true)
            }
            None => {
                // Every element copied: no need to clear the array first.
                let mut covered = vec![false; size(out.aval())];
                for &(o, _) in pairs {
                    covered[o] = true;
                }
                let init = format!("[{zero}; {}]", size(out.aval()));
                let init = if covered.iter().all(|&c| c) {
                    format!("rt::overwritten({init})")
                } else {
                    init
                };
                self.line(format!("let mut {name}: {ty} = {init};"));
                (name, false)
            }
        };
        self.copies(&name, false, pairs, srcs, pad, &zero, "", src_base, None)?;
        self.names.insert(out.id(), Name { expr: name, is_ref });
        self.own(out);
        Ok(())
    }

    /// Data movement with static positions, found with a probe.
    fn movement(&mut self, e: &Eqn) -> Result<()> {
        let out = &e.outputs[0];
        let data: Vec<usize> = match e.prim.name() {
            "pad" => vec![0],
            _ => (0..e.inputs.len()).collect(),
        };
        let probes: Vec<HostArray> = e
            .inputs
            .iter()
            .enumerate()
            .map(|(k, a)| {
                if data.contains(&k) {
                    probe(k, &a.aval())
                } else {
                    HostArray::from_vec(vec![-1i64], a.aval().shape.clone())
                }
            })
            .collect();
        let params = match &e.params {
            Params::Iota {
                shape, dimension, ..
            } => Params::Iota {
                dtype: DType::I64,
                shape: shape.clone(),
                dimension: *dimension,
            },
            p => p.clone(),
        };
        if e.prim.name() == "iota" {
            // Not folded (a large iota): computed directly.
            let r = e
                .prim
                .eval(&Interp, &[], &e.params)
                .map_err(|x| Error(x.to_string()))?;
            let elems: Vec<String> = (0..r[0].size())
                .map(|i| elem_lit(&r[0], i))
                .collect::<Result<_>>()?;
            let ty = self.ty(out.aval())?;
            let name = self.static_array(&ty, &elems.join(", "));
            self.names.insert(
                out.id(),
                Name {
                    expr: name,
                    is_ref: false,
                },
            );
            return Ok(());
        }
        let r = e
            .prim
            .eval(&Interp, &probes, &params)
            .map_err(|x| Error(format!("probe: {x}")))?;
        let map = r[0].to_vec::<i64>().map_err(|x| Error(x.to_string()))?;
        let pairs: Vec<(usize, Src)> = map
            .iter()
            .enumerate()
            .map(|(o, &m)| (o, decode(m)))
            .collect();
        if e.prim.name() == "pad" && self.scope().virtual_moves.contains(&out.id()) {
            // Not built: the padding is element 0 of the padding value (the
            // second source), which `resolve` keeps with the move.
            let pairs: Vec<(usize, Src)> = pairs
                .into_iter()
                .map(|(o, s)| (o, if s == Src::Pad { Src::In(1, 0) } else { s }))
                .collect();
            return self.build_from(out, &pairs, &e.inputs, None, "");
        }
        let pad = if e.prim.name() == "pad" {
            Some(self.val(&e.inputs[1])?)
        } else {
            None
        };
        self.build_from(out, &pairs, &e.inputs, pad.as_deref(), "")
    }

    /// The flat offset of a window whose start indices are `starts` (scalar
    /// expressions), clamped so that a window of `sizes` fits in `dims` (or,
    /// with `check`, also an expression of whether they were in bounds).
    fn window_base(
        &mut self,
        dims: &[usize],
        sizes: &[usize],
        starts: &[(usize, String)],
        check: bool,
    ) -> (String, Option<String>) {
        let st = strides(dims);
        let base = self.fresh("b");
        let mut terms = Vec::new();
        let mut checks = Vec::new();
        for (d, s) in starts {
            let hi = (dims[*d] - sizes[*d]) as i64;
            let sv = format!("({s} as i64)");
            if check {
                checks.push(format!("(0..={hi}).contains(&{sv})"));
            }
            if hi == 0 {
                continue;
            }
            terms.push(format!("({sv}.clamp(0, {hi}) as usize) * {}", st[*d]));
        }
        let expr = if terms.is_empty() {
            "0usize".to_string()
        } else {
            terms.join(" + ")
        };
        self.line(format!("let {base}: usize = {expr};"));
        let ok = if check {
            let name = self.fresh("ok");
            let expr = if checks.is_empty() {
                "true".to_string()
            } else {
                checks.join(" && ")
            };
            self.line(format!("let {name}: bool = {expr};"));
            Some(name)
        } else {
            None
        };
        (base, ok)
    }

    fn dynamic_slice(&mut self, e: &Eqn) -> Result<()> {
        let x = &e.inputs[0];
        let out = &e.outputs[0];
        let xa = x.aval();
        if size(&xa) == 1 {
            let v = self.val(x)?;
            return self.bind(out, &v);
        }
        let dims = xa.shape.dims().to_vec();
        let sizes = out.aval().shape.dims().to_vec();
        let starts: Vec<(usize, String)> = e.inputs[1..]
            .iter()
            .enumerate()
            .map(|(d, a)| Ok((d, self.val(a)?)))
            .collect::<Result<_>>()?;
        let (base, _) = self.window_base(&dims, &sizes, &starts, false);
        if self.scope().views.contains(&out.id())
            && !self.targets.contains_key(&out.id())
            && let Atom::Var(xv) = x
            && !self.moves.contains_key(&xv.id())
            && !self.uniform_consts.contains_key(&xv.id())
            && !self.name(xv)?.expr.starts_with('[')
            && !self.is_mut_input(xv)
        {
            // A reference to the window (contiguous in `x`; not of an input
            // updated in place, whose buffer an output may overwrite while
            // the reference is read).
            let n = size(out.aval());
            let src = self.val(x)?;
            let name = format!("v{}", out.id());
            self.line(format!(
                "let {name}: &[{}; {n}] = (&{src}[{base}..{base} + {n}]).try_into().expect(\"a window\");",
                elem_ty(xa.dtype)?
            ));
            self.views.insert(out.id());
            self.names.insert(
                out.id(),
                Name {
                    expr: name,
                    is_ref: true,
                },
            );
            return Ok(());
        }
        // The offsets relative to the window's start.
        let mut probes = vec![probe(0, &xa)];
        for a in &e.inputs[1..] {
            probes.push(HostArray::zeros(a.aval().shape.clone(), a.aval().dtype));
        }
        let r = e
            .prim
            .eval(&Interp, &probes, &e.params)
            .map_err(|x| Error(x.to_string()))?;
        let map = r[0].to_vec::<i64>().map_err(|x| Error(x.to_string()))?;
        let pairs: Vec<(usize, Src)> = map
            .iter()
            .enumerate()
            .map(|(o, &m)| (o, decode(m)))
            .collect();
        if let Atom::Var(xv) = x
            && let Some((vs, xmap)) = self.moves.get(&xv.id()).cloned()
        {
            return self.dynamic_slice_of_move(out, &pairs, &base, &vs, &xmap);
        }
        self.build_from(out, &pairs, std::slice::from_ref(x), None, &base)
    }

    /// A window (at `base`, element `o` at the offset of `pairs[o]`) of an
    /// array that is not built (a move of the sources `vs` by `xmap`: one
    /// array and scalars), each element read through a table of the move's
    /// positions.
    fn dynamic_slice_of_move(
        &mut self,
        out: &Var,
        pairs: &[(usize, Src)],
        base: &str,
        vs: &[Atom],
        xmap: &[Src],
    ) -> Result<()> {
        let arrays: Vec<usize> = (0..vs.len()).filter(|&k| size(&vs[k].aval()) > 1).collect();
        if arrays.len() > 1 {
            return err("a window of a move of several arrays");
        }
        let kd = arrays.first().copied();
        // The table: the array's position, `-1 - k` for scalar source `k`,
        // or `i32::MIN` for zero.
        let table: Vec<String> = xmap
            .iter()
            .map(|s| match *s {
                Src::In(k, i) if Some(k) == kd => i.to_string(),
                Src::In(k, _) => (-1 - k as i64).to_string(),
                _ => i32::MIN.to_string(),
            })
            .collect();
        let tname = self.static_array(&format!("[i32; {}]", table.len()), &table.join(", "));
        let rel: Vec<String> = pairs
            .iter()
            .map(|&(_, s)| match s {
                Src::In(_, i) => i.to_string(),
                _ => "0".into(),
            })
            .collect();
        let rname = self.static_array(&format!("[usize; {}]", rel.len()), &rel.join(", "));
        let t = out.aval().dtype;
        let mut expr = format!("<{} as Default>::default()", elem_ty(t)?);
        for k in (0..vs.len()).rev() {
            if Some(k) == kd {
                continue;
            }
            let v = self.val(&vs[k])?;
            expr = format!("if t == {} {{ {v} }} else {{ {expr} }}", -1 - k as i64);
        }
        if let Some(kd) = kd {
            let a = self.at(&vs[kd], "t as usize")?;
            expr = format!("if t >= 0 {{ {a} }} else {{ {expr} }}");
        }
        let name = format!("v{}", out.id());
        let ty = self.ty(out.aval())?;
        self.line(format!(
            "let mut {name}: {ty} = rt::build(|o| {{ let t = {tname}[{base} + {rname}[o]]; {expr} }});"
        ));
        self.names.insert(
            out.id(),
            Name {
                expr: name,
                is_ref: false,
            },
        );
        self.own(out);
        Ok(())
    }

    /// Copies `x` into a new mutable array (or scalar) for `out`, and
    /// returns its name.
    fn copy_for_update(&mut self, out: &Var, x: &Atom) -> Result<String> {
        if self.reusable(x)
            && let Atom::Var(v) = x
        {
            let n = self.name(v)?.clone();
            self.names.insert(out.id(), n.clone());
            self.own(out);
            return Ok(n.expr);
        }
        if let Some(t) = self.targets.get(&out.id()).cloned()
            && !self.into_targets.contains(&out.id())
        {
            let v = self.val(x)?;
            self.line(format!("*{t} = {v};"));
            self.names.insert(
                out.id(),
                Name {
                    expr: t.clone(),
                    is_ref: true,
                },
            );
            self.own(out);
            return Ok(t);
        }
        let ty = self.ty(out.aval())?;
        let name = format!("v{}", out.id());
        let v = self.val(x)?;
        self.line(format!("let mut {name}: {ty} = {v};"));
        if size(out.aval()) > 1 {
            self.own(out);
        }
        self.names.insert(
            out.id(),
            Name {
                expr: name.clone(),
                is_ref: false,
            },
        );
        Ok(name)
    }

    fn dynamic_update_slice(&mut self, e: &Eqn) -> Result<()> {
        let (x, u) = (&e.inputs[0], &e.inputs[1]);
        let out = &e.outputs[0];
        let xa = x.aval();
        if size(&xa) == 1 {
            let v = self.val(u)?;
            return self.bind(out, &v);
        }
        let dims = xa.shape.dims().to_vec();
        let sizes = u.aval().shape.dims().to_vec();
        let starts: Vec<(usize, String)> = e.inputs[2..]
            .iter()
            .enumerate()
            .map(|(d, a)| Ok((d, self.val(a)?)))
            .collect::<Result<_>>()?;
        let name = self.copy_for_update(out, x)?;
        let (base, _) = self.window_base(&dims, &sizes, &starts, false);
        let mut probes = vec![
            HostArray::from_vec(vec![-1i64; size(&xa)], xa.shape.clone()),
            probe(0, &u.aval()),
        ];
        for a in &e.inputs[2..] {
            probes.push(HostArray::zeros(a.aval().shape.clone(), a.aval().dtype));
        }
        let r = e
            .prim
            .eval(&Interp, &probes, &e.params)
            .map_err(|x| Error(x.to_string()))?;
        let map = r[0].to_vec::<i64>().map_err(|x| Error(x.to_string()))?;
        let pairs: Vec<(usize, Src)> = map
            .iter()
            .enumerate()
            .filter(|(_, m)| **m > 0)
            .map(|(o, &m)| (o, decode(m)))
            .collect();
        let zero = "Default::default()".to_string();
        self.copies(
            &name,
            false,
            &pairs,
            std::slice::from_ref(u),
            None,
            &zero,
            &base,
            "",
            None,
        )
    }

    fn gather(&mut self, e: &Eqn, consts: &HashMap<u64, HostArray>) -> Result<()> {
        let Params::Gather {
            dimension_numbers: d,
            slice_sizes,
            mode,
            ..
        } = &e.params
        else {
            return err("parameters");
        };
        let (x, idx) = (&e.inputs[0], &e.inputs[1]);
        let out = &e.outputs[0];
        let xa = x.aval();
        let ia = idx.aval();
        // From one element, every (clamped) slice is that element.
        if size(&xa) == 1 && *mode != GatherScatterMode::FillOrDrop {
            let v = self.val(x)?;
            let n = size(out.aval());
            return self.bind(out, &if n == 1 { v } else { format!("[{v}; {n}]") });
        }
        if let Some(indices) = constant(idx, consts) {
            let r = e
                .prim
                .eval(&Interp, &[probe(0, &xa), indices], &e.params)
                .map_err(|x| Error(x.to_string()))?;
            let map = r[0].to_vec::<i64>().map_err(|x| Error(x.to_string()))?;
            let pairs: Vec<(usize, Src)> = map
                .iter()
                .enumerate()
                .map(|(o, &m)| (o, decode(m)))
                .collect();
            return self.build_from(out, &pairs, std::slice::from_ref(x), None, "");
        }
        let q = ia.shape.rank();
        let groups: usize = ia.shape.dims()[..q.saturating_sub(1)].iter().product();
        // Batching dimensions (a `vmap` of a gather) need no index: the
        // group's position in them is part of the offsets that the gather
        // with all starts at zero gives (`gather_groups`).
        if size(&xa) == 1 || (!d.operand_batching_dims.is_empty() && groups == 1) {
            return self.fallback(e);
        }
        if groups != 1 {
            return self.gather_groups(e, slice_sizes);
        }
        let starts: Vec<(usize, String)> = d
            .start_index_map
            .iter()
            .enumerate()
            .map(|(k, &od)| Ok((od, self.at(idx, &k.to_string())?)))
            .collect::<Result<_>>()?;
        let (base, _) = self.window_base(xa.shape.dims(), slice_sizes, &starts, false);
        let zeros = HostArray::zeros(ia.shape.clone(), ia.dtype);
        let r = e
            .prim
            .eval(&Interp, &[probe(0, &xa), zeros], &e.params)
            .map_err(|x| Error(x.to_string()))?;
        let map = r[0].to_vec::<i64>().map_err(|x| Error(x.to_string()))?;
        let pairs: Vec<(usize, Src)> = map
            .iter()
            .enumerate()
            .map(|(o, &m)| (o, decode(m)))
            .collect();
        self.build_from(out, &pairs, std::slice::from_ref(x), None, &base)
    }

    fn scatter(&mut self, e: &Eqn, consts: &HashMap<u64, HostArray>) -> Result<()> {
        let Params::Scatter {
            dimension_numbers: d,
            mode,
            ..
        } = &e.params
        else {
            return err("parameters");
        };
        let (x, idx, u) = (&e.inputs[0], &e.inputs[1], &e.inputs[2]);
        let out = &e.outputs[0];
        let t = out.aval().dtype;
        let combine = match e.prim.name() {
            "scatter" => None,
            "scatter-add" | "scatter_add" => Some((BinaryOp::Add, t)),
            "scatter-mul" | "scatter_mul" => Some((BinaryOp::Mul, t)),
            "scatter-min" | "scatter_min" => Some((BinaryOp::Min, t)),
            _ => Some((BinaryOp::Max, t)),
        };
        let xa = x.aval();
        let ua = u.aval();
        let ia = idx.aval();
        let replace = |indices: HostArray| -> Result<Vec<i64>> {
            let r = ruxla_prims::SCATTER
                .eval(
                    &Interp,
                    &[
                        HostArray::from_vec(vec![-1i64; size(&xa)], xa.shape.clone()),
                        indices,
                        probe(0, &ua),
                    ],
                    &e.params,
                )
                .map_err(|x| Error(x.to_string()))?;
            r[0].to_vec::<i64>().map_err(|x| Error(x.to_string()))
        };
        let counts = |indices: HostArray| -> Result<bool> {
            let r = ruxla_prims::SCATTER_ADD
                .eval(
                    &Interp,
                    &[
                        HostArray::zeros(xa.shape.clone(), DType::I64),
                        indices,
                        HostArray::from_vec(vec![1i64; size(&ua)], ua.shape.clone()),
                    ],
                    &e.params,
                )
                .map_err(|x| Error(x.to_string()))?;
            Ok(r[0]
                .to_vec::<i64>()
                .map_err(|x| Error(x.to_string()))?
                .iter()
                .all(|&c| c <= 1))
        };
        if let Some(indices) = constant(idx, consts) {
            if !counts(indices.clone())? {
                return self.fallback(e);
            }
            let map = replace(indices)?;
            let pairs: Vec<(usize, Src)> = map
                .iter()
                .enumerate()
                .filter(|(_, m)| **m > 0)
                .map(|(o, &m)| (o, decode(m)))
                .collect();
            let name = self.copy_for_update(out, x)?;
            let zero = "Default::default()".to_string();
            return self.copies(
                &name,
                size(&xa) == 1,
                &pairs,
                std::slice::from_ref(u),
                None,
                &zero,
                "",
                "",
                combine,
            );
        }
        let q = ia.shape.rank();
        let scatter_dims: Vec<usize> = (0..ua.shape.rank())
            .filter(|i| !d.update_window_dims.contains(i))
            .collect();
        let groups: usize = scatter_dims.iter().map(|&i| ua.shape.dims()[i]).product();
        let index_groups: usize = ia.shape.dims()[..q.saturating_sub(1)].iter().product();
        if groups == index_groups && groups > 1 && size(&xa) > 1 {
            return self.scatter_groups(e, combine);
        }
        if groups != 1 || index_groups != 1 || !d.operand_batching_dims.is_empty() || size(&xa) == 1
        {
            return self.fallback(e);
        }
        let window = ruxla_kernels::array::scatter_window(xa.shape.rank(), ua.shape.dims(), d);
        let starts: Vec<(usize, String)> = d
            .scatter_dims_to_operand_dims
            .iter()
            .enumerate()
            .map(|(k, &od)| Ok((od, self.at(idx, &k.to_string())?)))
            .collect::<Result<_>>()?;
        let name = self.copy_for_update(out, x)?;
        let check = *mode != GatherScatterMode::Clip;
        let (base, ok) = self.window_base(xa.shape.dims(), &window, &starts, check);
        let zeros = HostArray::zeros(ia.shape.clone(), ia.dtype);
        let map = replace(zeros)?;
        let pairs: Vec<(usize, Src)> = map
            .iter()
            .enumerate()
            .filter(|(_, m)| **m > 0)
            .map(|(o, &m)| (o, decode(m)))
            .collect();
        if let Some(ok) = &ok {
            self.line(format!("if {ok} {{"));
            self.indent += 1;
        }
        let zero = "Default::default()".to_string();
        self.copies(
            &name,
            false,
            &pairs,
            std::slice::from_ref(u),
            None,
            &zero,
            &base,
            "",
            combine,
        )?;
        if ok.is_some() {
            self.indent -= 1;
            self.line("}");
        }
        Ok(())
    }

    /// The flat offsets of the windows of `groups` index vectors (the rows
    /// of `idx`, whose component `k` starts operand dimension `map[k]`),
    /// clamped so that a window of `sizes` fits, and with `check`, whether
    /// each was in bounds.
    fn group_bases(
        &mut self,
        idx: &Atom,
        groups: usize,
        map: &[usize],
        dims: &[usize],
        sizes: &[usize],
        check: bool,
    ) -> Result<(String, Option<String>)> {
        let st = strides(dims);
        let q = map.len();
        let mut terms = Vec::new();
        let mut checks = Vec::new();
        for (k, &od) in map.iter().enumerate() {
            let hi = (dims[od] - sizes[od]) as i64;
            let x = self.at(idx, &format!("g * {q} + {k}"))?;
            let sv = format!("({x} as i64)");
            checks.push(format!("(0..={hi}).contains(&{sv})"));
            if hi > 0 {
                terms.push(format!("({sv}.clamp(0, {hi}) as usize) * {}", st[od]));
            }
        }
        let bases = self.fresh("bases");
        let expr = if terms.is_empty() {
            "0usize".to_string()
        } else {
            terms.join(" + ")
        };
        self.line(format!(
            "let {bases}: [usize; {groups}] = rt::build(|g| {expr});"
        ));
        let oks = if check {
            let name = self.fresh("oks");
            let expr = if checks.is_empty() {
                "true".to_string()
            } else {
                checks.join(" && ")
            };
            self.line(format!(
                "let {name}: [bool; {groups}] = rt::build(|g| {expr});"
            ));
            Some(name)
        } else {
            None
        };
        Ok((bases, oks))
    }

    /// The start of group `group` (an expression) of a gather in its
    /// operand: [`Self::group_bases`] as an expression.
    fn group_base_expr(
        &self,
        idx: &Atom,
        group: &str,
        map: &[usize],
        dims: &[usize],
        sizes: &[usize],
    ) -> Result<String> {
        let st = strides(dims);
        let q = map.len();
        let mut terms = Vec::new();
        for (k, &od) in map.iter().enumerate() {
            let hi = (dims[od] - sizes[od]) as i64;
            if hi > 0 {
                let x = self.at(idx, &format!("{group} * {q} + {k}"))?;
                terms.push(format!(
                    "((({x}) as i64).clamp(0, {hi}) as usize) * {}",
                    st[od]
                ));
            }
        }
        Ok(if terms.is_empty() {
            "0usize".to_string()
        } else {
            format!("({})", terms.join(" + "))
        })
    }

    /// A static table of `usize`s.
    fn table(&mut self, values: &[usize]) -> String {
        let list: Vec<String> = values.iter().map(usize::to_string).collect();
        self.static_array(&format!("[usize; {}]", values.len()), &list.join(", "))
    }

    /// A gather with several run-time index vectors: each element of the
    /// result reads its group's window at its offset.
    fn gather_groups(&mut self, e: &Eqn, slice_sizes: &[usize]) -> Result<()> {
        let Params::Gather {
            dimension_numbers: d,
            ..
        } = &e.params
        else {
            return err("parameters");
        };
        let (x, idx) = (&e.inputs[0], &e.inputs[1]);
        let out = &e.outputs[0];
        let xa = x.aval();
        let ia = idx.aval();
        let q = ia.shape.rank();
        let groups: usize = ia.shape.dims()[..q - 1].iter().product();
        let out_dims = out.aval().shape.dims().to_vec();
        let batch_dims: Vec<usize> = (0..out_dims.len())
            .filter(|i| !d.offset_dims.contains(i))
            .collect();
        let batch_shape = &ia.shape.dims()[..q - 1];
        let bst = strides(batch_shape);
        // The group of each element of the result.
        let ost = strides(&out_dims);
        let grp: Vec<usize> = (0..size(out.aval()))
            .map(|o| {
                batch_dims
                    .iter()
                    .zip(&bst)
                    .map(|(&bd, &s)| (o / ost[bd]) % out_dims[bd] * s)
                    .sum()
            })
            .collect();
        // The offsets in the window: the gather with all starts at zero.
        let zeros = HostArray::zeros(ia.shape.clone(), ia.dtype);
        let r = e
            .prim
            .eval(&Interp, &[probe(0, &xa), zeros], &e.params)
            .map_err(|x| Error(x.to_string()))?;
        let rel: Vec<usize> = r[0]
            .to_vec::<i64>()
            .map_err(|x| Error(x.to_string()))?
            .iter()
            .map(|&m| match decode(m) {
                Src::In(_, i) => i as usize,
                _ => 0,
            })
            .collect();
        let identity = grp.iter().enumerate().all(|(o, &g)| g == o) && rel.iter().all(|&r| r == 0);
        if self.scope().fused.contains(&out.id()) {
            // An expression of the element `@I@`: its group's start (from the
            // group's index vector) plus its offset in the window. Data
            // movement that was not built is built first, since the
            // expression reads it at computed positions.
            for a in [x, idx] {
                if let Atom::Var(v) = a
                    && self.moves.contains_key(&v.id())
                {
                    self.materialize_move(v.id())?;
                }
            }
            let (group, offset) = if identity {
                ("@I@".to_string(), String::new())
            } else {
                let (tg, tr) = (self.table(&grp), self.table(&rel));
                (format!("{tg}[@I@]"), format!(" + {tr}[@I@]"))
            };
            let base = self.group_base_expr(
                idx,
                &group,
                &d.start_index_map,
                xa.shape.dims(),
                slice_sizes,
            )?;
            let x0 = self.at(x, &format!("{base}{offset}"))?;
            self.fused.insert(out.id(), x0);
            return Ok(());
        }
        let (bases, _) = self.group_bases(
            idx,
            groups,
            &d.start_index_map,
            xa.shape.dims(),
            slice_sizes,
            false,
        )?;
        let x0 = if identity {
            self.at(x, &format!("{bases}[o]"))?
        } else {
            let (tg, tr) = (self.table(&grp), self.table(&rel));
            self.at(x, &format!("{bases}[{tg}[o]] + {tr}[o]"))?
        };
        self.bind(out, &format!("rt::build(|o| {x0})"))
    }

    /// A scatter with several run-time index vectors: the updates in
    /// row-major order, each into its group's window (dropped where the
    /// window is out of bounds, except with `Clip`).
    fn scatter_groups(&mut self, e: &Eqn, combine: Option<(BinaryOp, DType)>) -> Result<()> {
        let Params::Scatter {
            dimension_numbers: d,
            mode,
            ..
        } = &e.params
        else {
            return err("parameters");
        };
        let (x, idx, u) = (&e.inputs[0], &e.inputs[1], &e.inputs[2]);
        let out = &e.outputs[0];
        let xa = x.aval();
        let ia = idx.aval();
        let ua = u.aval();
        let q = ia.shape.rank();
        let groups: usize = ia.shape.dims()[..q - 1].iter().product();
        let udims = ua.shape.dims().to_vec();
        let ust = strides(&udims);
        let scatter_dims: Vec<usize> = (0..udims.len())
            .filter(|i| !d.update_window_dims.contains(i))
            .collect();
        let bst = strides(&ia.shape.dims()[..q - 1]);
        let window = ruxla_kernels::array::scatter_window(xa.shape.rank(), &udims, d);
        let window_operand: Vec<usize> = (0..xa.shape.rank())
            .filter(|i| !d.inserted_window_dims.contains(i) && !d.operand_batching_dims.contains(i))
            .collect();
        let xst = strides(xa.shape.dims());
        let n = size(&ua);
        let mut grp = Vec::with_capacity(n);
        let mut rel = Vec::with_capacity(n);
        for up in 0..n {
            let coord = |dim: usize| (up / ust[dim]) % udims[dim];
            grp.push(
                scatter_dims
                    .iter()
                    .zip(&bst)
                    .map(|(&sd, &s)| coord(sd) * s)
                    .sum::<usize>(),
            );
            // Batching dimensions (a `vmap` of a scatter): the operand's
            // position is the update's in the paired dimension of the
            // indices (the scatter dimensions of the updates are those of
            // the indices, in order).
            let batch: usize = d
                .scatter_indices_batching_dims
                .iter()
                .zip(&d.operand_batching_dims)
                .map(|(&ib, &ob)| coord(scatter_dims[ib]) * xst[ob])
                .sum();
            rel.push(
                batch
                    + window_operand
                        .iter()
                        .zip(&d.update_window_dims)
                        .map(|(&od, &ud)| coord(ud) * xst[od])
                        .sum::<usize>(),
            );
        }
        let name = self.copy_for_update(out, x)?;
        let check = *mode != GatherScatterMode::Clip;
        let (bases, oks) = self.group_bases(
            idx,
            groups,
            &d.scatter_dims_to_operand_dims,
            xa.shape.dims(),
            &window,
            check,
        )?;
        let uv = self.at(u, "j")?;
        // Windows of `w` updates in order (the update `j` is element `j % w`
        // of the window of group `j / w`, at the same offset in every
        // window): loops over the groups and the window, without tables
        // (Gymnax's Seaquest compacts its buffers of 100 entities of 3 to 5
        // fields with such scatters a dozen times a step).
        let w = n / groups.max(1);
        if groups > 1 && w * groups == n && (0..n).all(|j| grp[j] == j / w && rel[j] == rel[j % w])
        {
            let offsets: Vec<usize> = rel[..w].to_vec();
            let contiguous = offsets
                .iter()
                .enumerate()
                .all(|(k, &r)| r == offsets[0] + k);
            self.line(format!("for g in 0..{groups}usize {{"));
            self.indent += 1;
            if let Some(oks) = &oks {
                self.line(format!("if !{oks}[g] {{ continue; }}"));
            }
            self.line(format!("let b = {bases}[g];"));
            let off = if contiguous {
                format!("b + {} + k", offsets[0])
            } else {
                let tr = self.table(&offsets);
                format!("b + {tr}[k]")
            };
            self.line(format!("for k in 0..{w}usize {{"));
            self.indent += 1;
            self.line(format!("let j = g * {w} + k;"));
            self.line(format!("let o = {off};"));
            let target = format!("{name}[o]");
            let value = match combine {
                None => uv,
                Some((op, t)) => binary_expr(op, t, &target, &uv),
            };
            self.line(format!("{target} = {value};"));
            self.indent -= 1;
            self.line("}");
            self.indent -= 1;
            self.line("}");
            return Ok(());
        }
        let (tg, tr) = (self.table(&grp), self.table(&rel));
        self.line(format!("for j in 0..{n}usize {{"));
        self.indent += 1;
        self.line(format!("let g = {tg}[j];"));
        if let Some(oks) = &oks {
            self.line(format!("if !{oks}[g] {{ continue; }}"));
        }
        self.line(format!("let o = {bases}[g] + {tr}[j];"));
        let target = format!("{name}[o]");
        let value = match combine {
            None => uv,
            Some((op, t)) => binary_expr(op, t, &target, &uv),
        };
        self.line(format!("{target} = {value};"));
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn reduce(&mut self, e: &Eqn) -> Result<()> {
        let Params::Reduce { axes } = &e.params else {
            return err("parameters");
        };
        let x = &e.inputs[0];
        let out = &e.outputs[0];
        let xa = x.aval();
        let t = xa.dtype;
        let ty = elem_ty(t)?;
        let op = match e.prim.name() {
            "reduce_sum" => BinaryOp::Add,
            "reduce_max" | "reduce_or" => BinaryOp::Max,
            _ => BinaryOp::Min,
        };
        let identity = match op {
            BinaryOp::Add => format!("<{ty} as Default>::default()"),
            BinaryOp::Max => format!("<{ty} as rt::Ops>::lowest()"),
            _ => format!("<{ty} as rt::Ops>::highest()"),
        };
        if self.scope().fused.contains(&out.id())
            && let Some(m) = small_reduce(e)
        {
            return self.reduce_fused(e, op, &identity, m);
        }
        let mut sorted = axes.clone();
        sorted.sort_unstable();
        let dims = xa.shape.dims();
        // A fused operand that reads data movement that was not built: read
        // through affine offsets in loops over the operand's dimensions, or
        // with the movement built first.
        if size(&xa) > 1
            && (self.is_fused(x) || matches!(x, Atom::Var(v) if self.moves.contains_key(&v.id())))
        {
            let template = self.at(x, "@I@")?;
            let ids = moved_ids(std::slice::from_ref(&template));
            if !ids.is_empty() {
                let affine: Option<Vec<(usize, i64, Vec<i64>)>> = ids
                    .iter()
                    .map(|id| {
                        self.moves
                            .get(id)
                            .and_then(|(_, map)| affine_offset(map, dims))
                    })
                    .collect();
                match affine {
                    Some(affine) => {
                        return self.reduce_affine(e, op, &identity, &template, &ids, &affine);
                    }
                    None => {
                        for &id in &ids {
                            self.materialize_move(id)?;
                        }
                    }
                }
            }
        }
        if !sorted.windows(2).all(|w| w[1] == w[0] + 1) {
            // Axes that are not adjacent: each element of the operand, in
            // order, into its output element (through a table of the output
            // elements), which reduces each output element over its
            // elements in order.
            let mut targets = Vec::with_capacity(size(&xa));
            let mut index = vec![0usize; dims.len()];
            for _ in 0..size(&xa) {
                let mut o = 0;
                for (d, &i) in index.iter().enumerate() {
                    if !sorted.contains(&d) {
                        o = o * dims[d] + i;
                    }
                }
                targets.push(o);
                for d in (0..dims.len()).rev() {
                    index[d] += 1;
                    if index[d] < dims[d] {
                        break;
                    }
                    index[d] = 0;
                }
            }
            let table = self.table(&targets);
            let name = format!("v{}", out.id());
            let oty = self.ty(out.aval())?;
            let n_out = size(out.aval());
            if n_out == 1 {
                self.line(format!("let mut {name}: {oty} = {identity};"));
            } else {
                self.line(format!("let mut {name}: {oty} = [{identity}; {n_out}];"));
            }
            self.line(format!("for i in 0..{}usize {{", size(&xa)));
            let xi = self.at(x, "i")?;
            let o = if n_out == 1 {
                name.clone()
            } else {
                format!("{name}[{table}[i]]")
            };
            self.line(format!("    {o} = {};", binary_expr(op, t, &o, &xi)));
            self.line("}");
            self.names.insert(
                out.id(),
                Name {
                    expr: name,
                    is_ref: false,
                },
            );
            return Ok(());
        }
        if sorted.is_empty() {
            let v = self.val(x)?;
            return self.bind(out, &v);
        }
        let (a, b) = (sorted[0], sorted[sorted.len() - 1] + 1);
        let pre: usize = dims[..a].iter().product();
        let n: usize = dims[a..b].iter().product();
        let post: usize = dims[b..].iter().product();
        if size(&xa) == 1 {
            let v = self.val(x)?;
            let v = binary_expr(op, t, &identity, &v);
            return self.bind(out, &v);
        }
        let name = format!("v{}", out.id());
        if pre * post == 1 {
            self.line(format!("let mut {name}: {ty} = {identity};"));
            self.line(format!("for j in 0..{n}usize {{"));
            let xi = self.at(x, "j")?;
            self.line(format!("    {name} = {};", binary_expr(op, t, &name, &xi)));
            self.line("}");
        } else if n <= 16 || post == 1 {
            // Each output element reduced in a register over its elements in
            // order (the same order as the loops below).
            let xi = self.at(x, &format!("(p * {n} + k) * {post} + q"))?;
            let acc = binary_expr(op, t, "acc", &xi);
            self.line(format!(
                "let mut {name}: {} = rt::build(|o| {{ let (p, q) = (o / {post}, o % {post}); let mut acc = {identity}; for k in 0..{n}usize {{ acc = {acc}; }} acc }});",
                self.ty(out.aval())?
            ));
        } else {
            let oty = self.ty(out.aval())?;
            self.line(format!(
                "let mut {name}: {oty} = [{identity}; {}];",
                pre * post
            ));
            self.line(format!(
                "for p in 0..{pre}usize {{ for k in 0..{n}usize {{ for q in 0..{post}usize {{"
            ));
            let xi = self.at(x, &format!("(p * {n} + k) * {post} + q"))?;
            let o = format!("{name}[p * {post} + q]");
            self.line(format!("    {o} = {};", binary_expr(op, t, &o, &xi)));
            self.line("} } }");
        }
        self.names.insert(
            out.id(),
            Name {
                expr: name,
                is_ref: false,
            },
        );
        Ok(())
    }

    /// A reduction over `m` trailing elements ([`small_reduce`]) fused into
    /// its consumer: the expression of output element `@I@`, its elements
    /// combined in order from the identity (as the loops of
    /// [`Self::reduce`]). Data movement that the operand reads in place is
    /// read at affine offsets of the output element's index and the reduced
    /// element (or built first).
    fn reduce_fused(&mut self, e: &Eqn, op: BinaryOp, identity: &str, m: usize) -> Result<()> {
        let (x, out) = (&e.inputs[0], &e.outputs[0]);
        let xa = x.aval();
        let t = xa.dtype;
        let dims = xa.shape.dims().to_vec();
        let Params::Reduce { axes } = &e.params else {
            return err("parameters");
        };
        // The reduced axes are the trailing ones.
        let r = dims.len() - axes.len();
        let odims = &dims[..r];
        let ostrides = strides(odims);
        let mut template = self.at(x, "@I@")?;
        let mut affine = Vec::new();
        for id in moved_ids(std::slice::from_ref(&template)) {
            match self
                .moves
                .get(&id)
                .and_then(|(_, map)| affine_offset(map, &dims))
            {
                Some(a) => affine.push((id, a)),
                None => self.materialize_move(id)?,
            }
        }
        if affine.len() != moved_ids(std::slice::from_ref(&template)).len() {
            template = self.at(x, "@I@")?;
        }
        // The index of output dimension d of element `@I@` (a token that
        // the loops of the consumer resolve, [`subst_index`]).
        let coord = |d: usize| format!("@D{}:{}@", ostrides[d], odims[d]);
        let rstrides = strides(&dims[r..]);
        let mut acc = identity.to_string();
        for k in 0..m {
            let mut body = subst_index(&template, &format!("((@I@) * {m} + {k})"));
            for (id, (src, base, st)) in &affine {
                let mut terms = vec![base.to_string()];
                for (d, &sd) in st.iter().enumerate() {
                    if sd == 0 || dims[d] <= 1 {
                        continue;
                    }
                    let i = if d < r {
                        coord(d)
                    } else {
                        ((k / rstrides[d - r]) % dims[d]).to_string()
                    };
                    terms.push(format!("{i} * {sd}"));
                }
                let (srcs, _) = self.moves.get(id).cloned().expect("moved");
                let read = self.at(&srcs[*src], &terms.join(" + "))?;
                body = body.replace(&format!("@M{id}@"), &read);
            }
            acc = binary_expr(op, t, &acc, &format!("({body})"));
        }
        self.fused.insert(out.id(), acc);
        Ok(())
    }

    /// [`Self::reduce`] of an operand given by `template` (its element
    /// `@I@`) that reads the moved arrays `ids` at affine offsets
    /// (`affine`): loops over the operand's dimensions in order, each
    /// element combined into its output element, so that every output
    /// element is reduced over its elements in the same order as the plain
    /// loops.
    fn reduce_affine(
        &mut self,
        e: &Eqn,
        op: BinaryOp,
        identity: &str,
        template: &str,
        ids: &[u64],
        affine: &[(usize, i64, Vec<i64>)],
    ) -> Result<()> {
        let Params::Reduce { axes } = &e.params else {
            return err("parameters");
        };
        let x = &e.inputs[0];
        let out = &e.outputs[0];
        let xa = x.aval();
        let t = xa.dtype;
        let dims = xa.shape.dims().to_vec();
        let xstrides = strides(&dims);
        // The output's stride of each operand dimension (0 if reduced).
        let kept: Vec<usize> = (0..dims.len()).filter(|d| !axes.contains(d)).collect();
        let kept_dims: Vec<usize> = kept.iter().map(|&d| dims[d]).collect();
        let kept_strides = strides(&kept_dims);
        let mut ostrides = vec![0usize; dims.len()];
        for (k, &d) in kept.iter().enumerate() {
            ostrides[d] = kept_strides[k];
        }
        let index = |strides: &[i64], base: i64| {
            let mut terms: Vec<String> = Vec::new();
            if base != 0 {
                terms.push(format!("{base}"));
            }
            for (d, &st) in strides.iter().enumerate() {
                if dims[d] <= 1 {
                    continue;
                }
                match st {
                    0 => {}
                    1 => terms.push(format!("i{d}")),
                    _ => terms.push(format!("i{d} * {st}")),
                }
            }
            if terms.is_empty() {
                "0".to_string()
            } else {
                terms.join(" + ")
            }
        };
        let mut body = template.to_string();
        for (&id, (src, base, st)) in ids.iter().zip(affine) {
            let (srcs, _) = self.moves.get(&id).cloned().expect("moved");
            let read = self.at(&srcs[*src], &index(st, *base))?;
            body = body.replace(&format!("@M{id}@"), &read);
        }
        let name = format!("v{}", out.id());
        let oty = self.ty(out.aval())?;
        let n_out = size(out.aval());
        if n_out == 1 {
            self.line(format!("let mut {name}: {oty} = {identity};"));
        } else {
            self.line(format!("let mut {name}: {oty} = [{identity}; {n_out}];"));
        }
        let mut open = 0;
        for (d, &size) in dims.iter().enumerate() {
            if size > 1 {
                self.line(format!("for i{d} in 0..{size}usize {{"));
                self.indent += 1;
                open += 1;
            }
        }
        if body.contains("@I@") {
            let flat: Vec<i64> = xstrides.iter().map(|&x| x as i64).collect();
            self.line(format!("let i = {};", index(&flat, 0)));
            body = subst_index(&body, "i");
        }
        let o = if n_out == 1 {
            name.clone()
        } else {
            let os: Vec<i64> = ostrides.iter().map(|&x| x as i64).collect();
            format!("{name}[{}]", index(&os, 0))
        };
        self.line(format!("{o} = {};", binary_expr(op, t, &o, &body)));
        for _ in 0..open {
            self.indent -= 1;
            self.line("}");
        }
        self.names.insert(
            out.id(),
            Name {
                expr: name,
                is_ref: false,
            },
        );
        Ok(())
    }

    /// `sort`: a stable sort of index lines by the keys, then the operands
    /// permuted.
    fn sort(&mut self, e: &Eqn) -> Result<()> {
        let Params::Sort {
            dimension,
            num_keys,
            ..
        } = e.params
        else {
            return err("parameters");
        };
        let aval = e.inputs[0].aval();
        let total = size(&aval);
        if total == 1 || e.inputs.iter().any(|a| matches!(a, Atom::Lit(_))) {
            for (o, a) in e.outputs.iter().zip(&e.inputs) {
                let v = self.val(a)?;
                self.bind(o, &v)?;
            }
            return Ok(());
        }
        let dims = aval.shape.dims();
        let n = dims[dimension];
        let inner: usize = dims[dimension + 1..].iter().product();
        let outer: usize = dims[..dimension].iter().product();
        let perm = self.fresh("perm");
        self.line(format!("let mut {perm}: [usize; {total}] = [0; {total}];"));
        self.line(format!(
            "for o in 0..{outer}usize {{ for i in 0..{inner}usize {{"
        ));
        self.indent += 1;
        self.line(format!("let base = o * {} + i;", n * inner));
        self.line(format!(
            "let mut line: [usize; {n}] = rt::build(|k| base + k * {inner});"
        ));
        let cmps: Vec<String> = e.inputs[..num_keys]
            .iter()
            .map(|a| {
                Ok(format!(
                    "rt::sort_order({}, {})",
                    self.at(a, "a")?,
                    self.at(a, "b")?
                ))
            })
            .collect::<Result<_>>()?;
        let cmp = cmps
            .iter()
            .skip(1)
            .fold(cmps[0].clone(), |acc, c| format!("{acc}.then_with(|| {c})"));
        self.line(format!("line.sort_by(|&a, &b| {cmp});"));
        self.line(format!(
            "for k in 0..{n}usize {{ {perm}[base + k * {inner}] = line[k]; }}"
        ));
        self.indent -= 1;
        self.line("} }");
        for (o, a) in e.outputs.iter().zip(&e.inputs) {
            let x = self.at(a, &format!("{perm}[i]"))?;
            self.bind(o, &format!("rt::build(|i| {x})"))?;
        }
        Ok(())
    }

    /// A cumulative operation along an axis, in order (the kernel's order
    /// for integers and booleans, and for floats along at most 16 elements;
    /// longer float axes follow XLA's blocks and are evaluated by the
    /// interpreter).
    fn cumulative(&mut self, e: &Eqn) -> Result<()> {
        let Params::Cumulative { axis, reverse } = e.params else {
            return err("parameters");
        };
        let x = &e.inputs[0];
        let out = &e.outputs[0];
        let xa = x.aval();
        let t = xa.dtype;
        let dims = xa.shape.dims();
        let n = dims[axis];
        if t.is_complex() {
            return self.fallback(e);
        }
        if size(&xa) == 1 {
            let v = self.val(x)?;
            return self.bind(out, &v);
        }
        if is_float(t) && n > 16 {
            // Longer float lines combine their elements in XLA's order (blocks
            // of a scan): the kernel's.
            let kop = match e.prim.name() {
                "cumsum" => "Sum",
                "cumprod" => "Prod",
                "cummax" => "Max",
                _ => "Min",
            };
            let xs = self.slice_of(x)?;
            let expr = format!(
                "rt::cumulative::<{}, {}>({xs}, &{dims:?}, {axis}, {reverse}, rt::CumulativeOp::{kop})",
                elem_ty(t)?,
                size(out.aval())
            );
            return self.bind(out, &expr);
        }
        let op = match e.prim.name() {
            "cumsum" => BinaryOp::Add,
            "cumprod" => BinaryOp::Mul,
            "cummax" => BinaryOp::Max,
            _ => BinaryOp::Min,
        };
        let pre: usize = dims[..axis].iter().product();
        let post: usize = dims[axis + 1..].iter().product();
        let ty = self.ty(out.aval())?;
        let name = format!("v{}", out.id());
        let zero = format!("<{} as Default>::default()", elem_ty(t)?);
        self.line(format!(
            "let mut {name}: {ty} = [{zero}; {}];",
            size(out.aval())
        ));
        self.line(format!(
            "for p in 0..{pre}usize {{ for q in 0..{post}usize {{"
        ));
        self.indent += 1;
        let ks = if reverse {
            format!("(0..{n}usize).rev()")
        } else {
            format!("0..{n}usize")
        };
        self.line("let mut first = true;");
        self.line(format!("let mut acc = {zero};"));
        self.line(format!("for k in {ks} {{"));
        self.indent += 1;
        self.line(format!("let i = (p * {n} + k) * {post} + q;"));
        let xi = self.at(x, "i")?;
        let combined = binary_expr(op, t, "acc", "v");
        self.line(format!("let v = {xi};"));
        self.line(format!("acc = if first {{ v }} else {{ {combined} }};"));
        self.line("first = false;");
        self.line(format!("{name}[i] = acc;"));
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("} }");
        self.names.insert(
            out.id(),
            Name {
                expr: name,
                is_ref: false,
            },
        );
        self.own(out);
        Ok(())
    }

    /// `argmax` and `argmin` along an axis: NaN counts as the extreme, and
    /// ties take the first index (the kernel's rule).
    fn arg_min_max(&mut self, e: &Eqn) -> Result<()> {
        let Params::ArgMinMax { axis, .. } = e.params else {
            return err("parameters");
        };
        let x = &e.inputs[0];
        let out = &e.outputs[0];
        let xa = x.aval();
        if xa.dtype.is_complex() || xa.dtype == DType::Bool {
            return self.fallback(e);
        }
        let dims = xa.shape.dims();
        let n = dims[axis];
        let pre: usize = dims[..axis].iter().product();
        let post: usize = dims[axis + 1..].iter().product();
        let it = elem_ty(out.aval().dtype)?;
        let cmp = if e.prim.name() == "argmax" { ">" } else { "<" };
        // An operand that reads data movement in place: loops over its
        // dimensions that read the moved arrays at affine offsets (or the
        // movement built first).
        let template = self.at(x, "@I@")?;
        let ids = moved_ids(std::slice::from_ref(&template));
        if !ids.is_empty() {
            let affine: Option<Vec<(usize, i64, Vec<i64>)>> = ids
                .iter()
                .map(|id| {
                    self.moves
                        .get(id)
                        .and_then(|(_, map)| affine_offset(map, dims))
                })
                .collect();
            match affine {
                Some(affine) => {
                    return self.arg_affine(e, axis, cmp, &template, &ids, &affine);
                }
                None => {
                    for &id in &ids {
                        self.materialize_move(id)?;
                    }
                }
            }
        }
        let body = |me: &mut Self, target: &str| -> Result<()> {
            me.line("let mut bi = 0usize;");
            let x0 = me.at(x, &format!("p * {} + q", n * post))?;
            me.line(format!("let mut bv = {x0};"));
            me.line(format!("for k in 1..{n}usize {{"));
            me.indent += 1;
            let xk = me.at(x, &format!("(p * {n} + k) * {post} + q"))?;
            me.line(format!("let v = {xk};"));
            me.line(format!(
                "#[allow(clippy::eq_op)] let better = if bv != bv {{ false }} else if v != v {{ true }} else {{ v {cmp} bv }};"
            ));
            me.line("if better { bi = k; bv = v; }");
            me.indent -= 1;
            me.line("}");
            me.line(format!("{target} = bi as {it};"));
            Ok(())
        };
        let name = format!("v{}", out.id());
        if size(out.aval()) == 1 {
            self.line(format!("let mut {name}: {it} = 0 as {it};"));
            self.line("{ let (p, q) = (0usize, 0usize);");
            self.indent += 1;
            body(self, &name)?;
            self.indent -= 1;
            self.line("}");
            self.names.insert(
                out.id(),
                Name {
                    expr: name,
                    is_ref: false,
                },
            );
            return Ok(());
        }
        let ty = self.ty(out.aval())?;
        self.line(format!(
            "let mut {name}: {ty} = [0 as {it}; {}];",
            size(out.aval())
        ));
        self.line(format!(
            "for p in 0..{pre}usize {{ for q in 0..{post}usize {{"
        ));
        self.indent += 1;
        body(self, &format!("{name}[p * {post} + q]"))?;
        self.indent -= 1;
        self.line("} }");
        self.names.insert(
            out.id(),
            Name {
                expr: name,
                is_ref: false,
            },
        );
        self.own(out);
        Ok(())
    }

    /// [`Self::arg_min_max`] of an operand given by `template` (its element
    /// `@I@`) that reads the moved arrays `ids` at affine offsets: loops
    /// over the other dimensions, each with the loop along `axis` inside
    /// (the same comparisons in the same order).
    fn arg_affine(
        &mut self,
        e: &Eqn,
        axis: usize,
        cmp: &str,
        template: &str,
        ids: &[u64],
        affine: &[(usize, i64, Vec<i64>)],
    ) -> Result<()> {
        let (x, out) = (&e.inputs[0], &e.outputs[0]);
        let dims = x.aval().shape.dims().to_vec();
        let n = dims[axis];
        let it = elem_ty(out.aval().dtype)?;
        let mut body = template.to_string();
        for (&id, (src, base, st)) in ids.iter().zip(affine) {
            let (srcs, _) = self.moves.get(&id).cloned().expect("moved");
            let read = self.at(&srcs[*src], &affine_index(&dims, st, *base))?;
            body = body.replace(&format!("@M{id}@"), &read);
        }
        let xstrides = strides(&dims);
        // Indices along the operand's dimensions: its loop variables.
        for (d, (&st, &size)) in xstrides.iter().zip(&dims).enumerate() {
            let var = if size <= 1 {
                "0".to_string()
            } else {
                format!("i{d}")
            };
            body = body.replace(&format!("@D{st}:{size}@"), &var);
        }
        let flat: Vec<i64> = xstrides.iter().map(|&s| s as i64).collect();
        let flat = affine_index(&dims, &flat, 0);
        let body = subst_index(&body, &format!("({flat})"));
        let xt = elem_ty(x.aval().dtype)?;
        // The output's stride of each operand dimension (0 along `axis`).
        let kept: Vec<usize> = (0..dims.len()).filter(|&d| d != axis).collect();
        let kept_dims: Vec<usize> = kept.iter().map(|&d| dims[d]).collect();
        let kept_strides = strides(&kept_dims);
        let mut ostrides = vec![0i64; dims.len()];
        for (k, &d) in kept.iter().enumerate() {
            ostrides[d] = kept_strides[k] as i64;
        }
        let name = format!("v{}", out.id());
        let n_out = size(out.aval());
        let target = if n_out == 1 {
            self.line(format!("let mut {name}: {it} = 0 as {it};"));
            name.clone()
        } else {
            let ty = self.ty(out.aval())?;
            self.line(format!("let mut {name}: {ty} = [0 as {it}; {n_out}];"));
            format!("{name}[{}]", affine_index(&dims, &ostrides, 0))
        };
        let mut open = 0;
        for (d, &size) in dims.iter().enumerate() {
            if d != axis && size > 1 {
                self.line(format!("for i{d} in 0..{size}usize {{"));
                self.indent += 1;
                open += 1;
            }
        }
        // The values in blocks (a loop the compiler can vectorize), each
        // block then compared in order.
        const BLOCK: usize = 64;
        self.line(format!(
            "let mut bv: {xt} = {{ let i{axis} = 0usize; {body} }};"
        ));
        self.line("let mut bi = 0usize;");
        self.line("let mut start = 1usize;");
        self.line(format!("while start < {n}usize {{"));
        self.indent += 1;
        self.line(format!("let len = ({n}usize - start).min({BLOCK});"));
        self.line(format!("let mut block = [bv; {BLOCK}];"));
        self.line(format!(
            "for (j, b) in block[..len].iter_mut().enumerate() {{ let i{axis} = start + j; *b = {body}; }}"
        ));
        // The block compared only if it may have a better element (a NaN, or
        // an element beyond `bv`).
        self.line("let (mut ext, mut nan) = (block[0], false);");
        self.line(format!(
            "#[allow(clippy::eq_op)] for &v in &block[..len] {{ nan |= v != v; ext = if v {cmp} ext {{ v }} else {{ ext }}; }}"
        ));
        self.line(format!(
            "#[allow(clippy::eq_op)] if bv == bv && (nan || ext {cmp} bv) {{"
        ));
        self.indent += 1;
        self.line("for (j, &v) in block[..len].iter().enumerate() {");
        self.indent += 1;
        self.line(format!(
            "#[allow(clippy::eq_op)] let better = if bv != bv {{ false }} else if v != v {{ true }} else {{ v {cmp} bv }};"
        ));
        self.line("if better { bi = start + j; bv = v; }");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.line("start += len;");
        self.indent -= 1;
        self.line("}");
        self.line(format!("{target} = bi as {it};"));
        for _ in 0..open {
            self.indent -= 1;
            self.line("}");
        }
        self.names.insert(
            out.id(),
            Name {
                expr: name,
                is_ref: false,
            },
        );
        if n_out > 1 {
            self.own(out);
        }
        Ok(())
    }

    fn threefry(&mut self, e: &Eqn) -> Result<()> {
        let n = size(e.outputs[0].aval());
        let (a, b) = (
            format!("v{}", e.outputs[0].id()),
            format!("v{}", e.outputs[1].id()),
        );
        if n == 1 {
            let args: Vec<String> = e
                .inputs
                .iter()
                .map(|x| self.val(x))
                .collect::<Result<_>>()?;
            self.line(format!(
                "let ({a}, {b}): (u32, u32) = rt::threefry2x32({});",
                args.join(", ")
            ));
        } else {
            let args: Vec<String> = e
                .inputs
                .iter()
                .map(|x| self.at(x, "i"))
                .collect::<Result<_>>()?;
            self.line(format!("let mut {a}: [u32; {n}] = [0; {n}];"));
            self.line(format!("let mut {b}: [u32; {n}] = [0; {n}];"));
            self.line(format!("for i in 0..{n}usize {{"));
            self.line(format!(
                "    ({a}[i], {b}[i]) = rt::threefry2x32({});",
                args.join(", ")
            ));
            self.line("}");
        }
        for (o, name) in e.outputs.iter().zip([a, b]) {
            self.names.insert(
                o.id(),
                Name {
                    expr: name,
                    is_ref: false,
                },
            );
        }
        Ok(())
    }

    /// Emits a block computing `f` from `inputs` and ending with the tuple
    /// of its outputs (without the closing brace's line terminator).
    fn block(&mut self, f: &Function, inputs: &[Name]) -> Result<String> {
        let results = self.block_results(f, inputs, &[])?;
        Ok(format!("({})", tuple_values(&results)))
    }

    /// Emits the body of `f` on `inputs`, writes the outputs that have a
    /// destination in `writes` (`Some(target)`), and returns the
    /// expressions of the others.
    fn block_results(
        &mut self,
        f: &Function,
        inputs: &[Name],
        writes: &[Option<String>],
    ) -> Result<Vec<String>> {
        for (v, n) in f.invars.iter().zip(inputs) {
            self.alias(v, n.clone());
        }
        // An output written to a destination and computed in this block for
        // nothing else is computed directly into the destination.
        let mut uses: HashMap<u64, usize> = HashMap::new();
        for e in &f.eqns {
            for a in &e.inputs {
                if let Atom::Var(v) = a {
                    *uses.entry(v.id()).or_default() += 1;
                }
            }
        }
        for a in &f.outvars {
            if let Atom::Var(v) = a {
                *uses.entry(v.id()).or_default() += 1;
            }
        }
        let defined: HashSet<u64> = f
            .eqns
            .iter()
            .flat_map(|e| e.outputs.iter().map(Var::id))
            .collect();
        for (k, a) in f.outvars.iter().enumerate() {
            if let (Some(Some(t)), Atom::Var(v)) = (writes.get(k), a)
                && defined.contains(&v.id())
                && uses.get(&v.id()) == Some(&1)
                && !t.starts_with('a')
            {
                self.targets
                    .insert(reshape_source(f, v.id(), &uses), t.clone());
            }
        }
        self.indent += 1;
        self.function_body(f)?;
        // The values first (those that read an input written here are
        // copied before the writes), then the writes.
        let mut values: Vec<(Option<String>, String)> = Vec::new();
        for (k, a) in f.outvars.iter().enumerate() {
            let t = writes.get(k).cloned().flatten();
            let done = matches!((&t, a), (Some(t), Atom::Var(v))
                if self.names.get(&v.id()).is_some_and(|n| &n.expr == t));
            if done {
                continue;
            }
            values.push((t, self.val(a)?));
        }
        let written: Vec<String> = values
            .iter()
            .filter_map(|(t, _)| t.clone().filter(|t| t.starts_with('a')))
            .collect();
        let reads =
            |v: &str, t: &str| v.contains(&format!("(*{t})")) || v.contains(&format!("{t}["));
        let mut results = Vec::new();
        let mut pending = Vec::new();
        for (t, v) in values {
            let v = if written
                .iter()
                .any(|w| reads(&v, w) && t.as_deref() != Some(w.as_str()))
            {
                let name = self.fresh("r");
                self.line(format!("let {name} = {v};"));
                name
            } else {
                v
            };
            match t {
                Some(t) => pending.push(format!("*{t} = {v};")),
                None => results.push(v),
            }
        }
        for w in pending {
            self.line(w);
        }
        self.indent -= 1;
        Ok(results)
    }

    /// [`Self::block_results`], or a call of a function of its own for a
    /// large body ([`OUTLINE_EQNS`]): the inputs passed by reference (one
    /// element by value), the outputs returned, those with a destination
    /// written to it through a mutable reference (not returned and copied:
    /// the arrays of Craftax's branches are hundreds of kilobytes).
    /// `into` gives, for each output `k`, the position of the input that it
    /// updates in place, if any (a loop body's carries, or a branch's
    /// operands that the parent no longer uses): that input is passed by
    /// mutable reference and the output is its storage.
    fn body_results(
        &mut self,
        f: &Function,
        inputs: &[Name],
        writes: &[Option<String>],
        into: &[Option<usize>],
    ) -> Result<Vec<String>> {
        if count_eqns(f) < OUTLINE_EQNS {
            return self.block_results(f, inputs, writes);
        }
        self.pending_inherit.clear();
        // An output whose destination is the storage of one of the inputs
        // (a state updated in place, read by the body) updates that input in
        // place, as a carry does.
        let mut into: Vec<Option<usize>> = (0..f.outvars.len())
            .map(|k| into.get(k).copied().flatten())
            .collect();
        for k in 0..f.outvars.len() {
            let Some(t) = writes.get(k).cloned().flatten() else {
                continue;
            };
            let same: Vec<usize> = (0..inputs.len()).filter(|&j| inputs[j].expr == t).collect();
            if into[k].is_none()
                && let [j] = same[..]
                && *f.invars[j].aval() == f.outvars[k].aval()
                && !into.contains(&Some(j))
            {
                into[k] = Some(j);
            }
        }
        let into_of = |k: usize| into[k];
        // A destination that is also another input is written after the
        // call (a mutable reference to it could not be passed with it).
        let write_of = |k: usize| {
            writes
                .get(k)
                .cloned()
                .flatten()
                .filter(|t| !inputs.iter().any(|n| &n.expr == t))
        };
        let sig = Signature {
            inputs: (0..f.invars.len())
                .map(|j| {
                    if (0..f.outvars.len()).any(|k| into_of(k) == Some(j)) {
                        Input::Mut
                    } else {
                        Input::Default
                    }
                })
                .collect(),
            outputs: (0..f.outvars.len())
                .map(|k| match (into_of(k), write_of(k)) {
                    (Some(j), _) => Output::Into(j),
                    (None, Some(_)) => Output::Write,
                    (None, None) => Output::Return,
                })
                .collect(),
        };
        let name = if self.pooled {
            // The module's function of the same code, or a new one.
            let mut pool = ConstPool {
                outlined: std::mem::take(&mut self.known_outlined),
                ..ConstPool::default()
            };
            let code = canonical_vars(&emit("@OUTLINED@", f, &sig, Some(&mut pool))?);
            for (k, d) in pool.defs {
                self.pool.entry(k).or_insert(d);
            }
            self.known_outlined = pool.outlined;
            self.outlined.extend(pool.outlined_code);
            match self.known_outlined.get(&code) {
                Some(name) => name.clone(),
                None => {
                    let name = outlined_name();
                    self.outlined.push(code.replacen("@OUTLINED@", &name, 1));
                    self.known_outlined.insert(code, name.clone());
                    name
                }
            }
        } else {
            let name = outlined_name();
            let code = emit(&name, f, &sig, None)?;
            self.outlined.push(code);
            name
        };
        let mut args = Vec::new();
        for (k, (v, n)) in f.invars.iter().zip(inputs).enumerate() {
            let by_ref = self.by_ref(n);
            if sig.inputs[k] == Input::Mut {
                args.push(if by_ref {
                    format!("&mut *{}", n.expr)
                } else {
                    format!("&mut {}", n.expr)
                });
                continue;
            }
            args.push(match (size(v.aval()) == 1, by_ref) {
                (true, true) => format!("*{}", n.expr),
                (true, false) => n.expr.clone(),
                (false, true) => format!("&*{}", n.expr),
                (false, false) => format!("&{}", n.expr),
            });
        }
        for (k, out) in sig.outputs.iter().enumerate() {
            if *out == Output::Write
                && let Some(t) = write_of(k)
            {
                args.push(format!("&mut *{t}"));
            }
        }
        let o = self.fresh("o");
        self.indent += 1;
        self.line(format!("let {o} = {name}({});", args.join(", ")));
        let mut results = Vec::new();
        // The position of the next output in the returned tuple (without the
        // outputs updated in place or written to their destinations).
        let mut r = 0;
        for (k, output) in sig.outputs.iter().enumerate().take(f.outvars.len()) {
            if *output == Output::Write {
                continue;
            }
            if let Some(j) = into_of(k) {
                // Written in place into its destination: no result.
                if writes.get(k).cloned().flatten().is_some() {
                    continue;
                }
                // Updated in place: the carry's storage.
                let n = &inputs[j];
                results.push(if self.by_ref(n) {
                    format!("(*{})", n.expr)
                } else {
                    n.expr.clone()
                });
                continue;
            }
            match writes.get(k).cloned().flatten() {
                Some(t) => self.line(format!("*{t} = {o}.{r};")),
                None => results.push(format!("{o}.{r}")),
            }
            r += 1;
        }
        self.indent -= 1;
        Ok(results)
    }

    fn atom_name(&mut self, a: &Atom) -> Result<Name> {
        match a {
            Atom::Var(v) => Ok(self.name(v)?.clone()),
            Atom::Lit(_) => {
                let n = self.fresh("l");
                let v = self.val(a)?;
                self.line(format!("let {n} = {v};"));
                Ok(Name {
                    expr: n,
                    is_ref: false,
                })
            }
        }
    }

    fn cond(&mut self, e: &Eqn) -> Result<()> {
        let Params::Cond { branches } = &e.params else {
            return err("parameters");
        };
        let index = self.val(&e.inputs[0])?;
        let inputs: Vec<Name> = e.inputs[1..]
            .iter()
            .map(|a| self.atom_name(a))
            .collect::<Result<_>>()?;
        // Outputs computed directly into their destinations.
        let writes: Vec<Option<String>> = e
            .outputs
            .iter()
            .map(|o| self.targets.get(&o.id()).cloned())
            .collect();
        // Operands passed once may be updated in place by the branches.
        let mut counts: HashMap<u64, usize> = HashMap::new();
        for a in &e.inputs[1..] {
            if let Atom::Var(v) = a {
                *counts.entry(v.id()).or_default() += 1;
            }
        }
        // For the arms that are functions of their own (large bodies), each
        // output without a destination updates in place an operand of its
        // type that the parent no longer uses, if there is one: the arm then
        // writes it in its storage instead of copying the operand in and the
        // result out (Craftax's step copied its maps several times).
        let outlined = branches.iter().any(|b| count_eqns(b) >= OUTLINE_EQNS);
        let mut into: Vec<Option<usize>> = vec![None; e.outputs.len()];
        if outlined {
            for (k, o) in e.outputs.iter().enumerate() {
                if writes[k].is_some() || size(o.aval()) == 1 {
                    continue;
                }
                into[k] = e.inputs[1..].iter().enumerate().position(|(j, a)| {
                    matches!(a, Atom::Var(v) if counts[&v.id()] == 1 && v.aval() == o.aval())
                        && !into.contains(&Some(j))
                        && self.reusable(a)
                });
            }
        }
        // The arms, emitted aside to choose the results afterwards.
        let saved = std::mem::take(&mut self.out);
        let mut arms: Vec<(String, Vec<String>)> = Vec::new();
        for b in branches.iter() {
            self.pending_inherit = b
                .invars
                .iter()
                .zip(&e.inputs[1..])
                .filter_map(|(iv, a)| match a {
                    Atom::Var(v) if counts[&v.id()] == 1 => Some((iv.id(), v.id())),
                    _ => None,
                })
                .collect();
            self.indent += 1;
            let r = self.body_results(b, &inputs, &writes, &into);
            self.indent -= 1;
            let code = std::mem::take(&mut self.out);
            arms.push((code, r?));
        }
        self.out = saved;
        // A result that some arm gives in the storage of an operand (updated
        // in place, or unchanged), which the parent no longer uses: the
        // output is that storage, and the other arms write their result to
        // it (one copy, in the arm that makes a new array, instead of
        // copying the operand in every arm).
        let kept_idx: Vec<usize> = (0..e.outputs.len())
            .filter(|&k| writes[k].is_none())
            .collect();
        let mut aliased: HashMap<usize, Name> = HashMap::new();
        // The value of each aliased storage (`(*a3)` for a reference).
        let mut alias_val: HashMap<usize, String> = HashMap::new();
        // The outputs that the outlined arms update in place are that storage
        // (no other output may take it).
        for (k, j) in into.iter().enumerate() {
            if let Some(j) = *j
                && let Atom::Var(v) = &e.inputs[1 + j]
            {
                aliased.insert(k, self.names[&v.id()].clone());
                alias_val.insert(k, self.val(&e.inputs[1 + j])?);
            }
        }
        for (r, &k) in kept_idx.iter().enumerate() {
            if aliased.contains_key(&k) {
                continue;
            }
            let out_aval = e.outputs[k].aval();
            let operand = e.inputs[1..].iter().find_map(|a| match a {
                Atom::Var(v)
                    if counts[&v.id()] == 1
                        && size(v.aval()) > 1
                        && v.aval() == out_aval
                        && !aliased.values().any(|n| n.expr == self.names[&v.id()].expr)
                        && self
                            .val(a)
                            .is_ok_and(|x| arms.iter().any(|(_, res)| res[r] == x))
                        && self.reusable(a) =>
                {
                    Some((self.names[&v.id()].clone(), self.val(a).ok()?))
                }
                _ => None,
            });
            if let Some((n, x)) = operand {
                aliased.insert(k, n);
                alias_val.insert(k, x);
            }
        }
        // In an arm that writes a result to the storage of an output, no
        // other result may read that storage, and the result may not read
        // the storage of another output (the writes are in sequence).
        let conflicts: Vec<usize> = kept_idx
            .iter()
            .enumerate()
            .filter(|&(r, k)| {
                aliased.get(k).is_some_and(|n| {
                    arms.iter().any(|(_, res)| {
                        res[r] != alias_val[k]
                            && (res
                                .iter()
                                .enumerate()
                                .any(|(r2, v)| r2 != r && v.contains(n.expr.as_str()))
                                || aliased
                                    .iter()
                                    .any(|(k2, n2)| k2 != k && res[r].contains(n2.expr.as_str())))
                    })
                })
            })
            .map(|(_, &k)| k)
            .collect();
        for k in conflicts {
            aliased.remove(&k);
        }
        let rest: Vec<usize> = kept_idx
            .iter()
            .copied()
            .filter(|k| !aliased.contains_key(k))
            .collect();
        let names: Vec<String> = rest
            .iter()
            .map(|&k| {
                let o = &e.outputs[k];
                if size(o.aval()) > 1 {
                    format!("mut v{}", o.id())
                } else {
                    format!("v{}", o.id())
                }
            })
            .collect();
        let tys: Vec<String> = rest
            .iter()
            .map(|&k| self.ty(e.outputs[k].aval()))
            .collect::<Result<_>>()?;
        let last = branches.len() - 1;
        self.line(format!(
            "let ({}): ({}) = match ({index} as i64).clamp(0, {last}) {{",
            tuple_values(&names),
            tuple_types(&tys)
        ));
        for (a, (code, results)) in arms.into_iter().enumerate() {
            let arm = if a == last {
                "_".to_string()
            } else {
                a.to_string()
            };
            self.line(format!("    {arm} => {{"));
            self.out.push_str(&code);
            for (k, v) in kept_idx.iter().zip(&results) {
                if let Some(x) = alias_val.get(k)
                    && aliased.contains_key(k)
                    && v != x
                {
                    self.line(format!("        {x} = {v};"));
                }
            }
            let vals: Vec<String> = kept_idx
                .iter()
                .zip(&results)
                .filter(|(k, _)| !aliased.contains_key(k))
                .map(|(_, v)| v.clone())
                .collect();
            self.line(format!("        ({})", tuple_values(&vals)));
            self.line("    }");
        }
        self.line("};");
        for (k, o) in e.outputs.iter().enumerate() {
            let name = if let Some(t) = &writes[k] {
                Name {
                    expr: t.clone(),
                    is_ref: true,
                }
            } else if let Some(n) = aliased.get(&k) {
                n.clone()
            } else {
                Name {
                    expr: format!("v{}", o.id()),
                    is_ref: false,
                }
            };
            self.names.insert(o.id(), name);
            if size(o.aval()) > 1 {
                self.own(o);
            }
        }
        Ok(())
    }

    /// The storage of a loop's carries (`init`, among the loop's operands
    /// `operands`): the storage of an array that the parent no longer uses
    /// after the loop (the loop updates it in place), or a new mutable
    /// local `{prefix}{k}`.
    fn loop_carries(
        &mut self,
        prefix: &str,
        init: &[Atom],
        operands: &[Atom],
    ) -> Result<Vec<Name>> {
        let mut counts: HashMap<u64, usize> = HashMap::new();
        for a in operands {
            if let Atom::Var(v) = a {
                *counts.entry(v.id()).or_default() += 1;
            }
        }
        let mut carries = Vec::new();
        for (k, a) in init.iter().enumerate() {
            if let Atom::Var(v) = a
                && counts[&v.id()] == 1
                && self.reusable(a)
            {
                carries.push(self.name(v)?.clone());
                continue;
            }
            let name = format!("{prefix}{k}");
            let ty = self.ty(&a.aval())?;
            let v = self.val(a)?;
            self.line(format!("let mut {name}: {ty} = {v};"));
            carries.push(Name {
                expr: name,
                is_ref: false,
            });
        }
        Ok(carries)
    }

    /// Emits a loop body `f` on `inputs`, whose inputs `carry_vars` stand
    /// for the storage `carries` (mutable, overwritten after each iteration,
    /// so the body may update them in place), as `let t = { ... };` followed
    /// by the assignments of the new carries. The other results (from
    /// `carries.len()` on) are `t.{k}` with `k` from the returned list
    /// (`None` for an output that is the carry's storage itself).
    fn loop_body(
        &mut self,
        f: &Function,
        inputs: &[Name],
        carry_vars: &[Var],
        carries: &[Name],
    ) -> Result<Vec<usize>> {
        self.pending_owned = carry_vars
            .iter()
            .filter(|v| size(v.aval()) > 1)
            .map(Var::id)
            .collect();
        self.line("let t = {");
        // The carries' positions among the body's inputs.
        let carry_pos: Vec<usize> = carry_vars
            .iter()
            .filter_map(|c| f.invars.iter().position(|v| v.id() == c.id()))
            .collect();
        let carry_pos = if carry_pos.len() == carries.len() {
            carry_pos
        } else {
            Vec::new()
        };
        let into: Vec<Option<usize>> = carry_pos.iter().map(|&j| Some(j)).collect();
        let results = self.body_results(f, inputs, &[], &into);
        self.pending_owned.clear();
        let results = results?;
        let heap = self.heap_names.clone();
        let by_ref = |c: &Name| c.is_ref || heap.contains(&c.expr);
        let storage = |c: &Name| {
            if by_ref(c) {
                format!("(*{})", c.expr)
            } else {
                c.expr.clone()
            }
        };
        // A carry that the body updated in place (or left unchanged) is not
        // copied out and back.
        let mut tuple = Vec::new();
        let mut assigns = Vec::new();
        for (k, c) in carries.iter().enumerate() {
            if results[k] != storage(c) {
                assigns.push(format!(
                    "{}{} = t.{};",
                    if by_ref(c) { "*" } else { "" },
                    c.expr,
                    tuple.len()
                ));
                tuple.push(results[k].clone());
            }
        }
        let mut others = Vec::new();
        for r in &results[carries.len()..] {
            others.push(tuple.len());
            tuple.push(r.clone());
        }
        self.line(format!("    ({})", tuple_values(&tuple)));
        self.line("};");
        for a in assigns {
            self.line(a);
        }
        Ok(others)
    }

    fn while_loop(&mut self, e: &Eqn) -> Result<()> {
        let Params::While {
            cond,
            body,
            cond_nconsts,
            body_nconsts,
        } = &e.params
        else {
            return err("parameters");
        };
        let (cn, bn) = (*cond_nconsts, *body_nconsts);
        let consts_c: Vec<Name> = e.inputs[..cn]
            .iter()
            .map(|a| self.atom_name(a))
            .collect::<Result<_>>()?;
        let consts_b: Vec<Name> = e.inputs[cn..cn + bn]
            .iter()
            .map(|a| self.atom_name(a))
            .collect::<Result<_>>()?;
        let init = &e.inputs[cn + bn..];
        let w = self.fresh("w");
        let carries = self.loop_carries(&format!("{w}_"), init, &e.inputs)?;
        self.line("loop {");
        self.indent += 1;
        let mut cin = consts_c.clone();
        cin.extend(carries.iter().cloned());
        self.line("let p: (bool,) = {");
        let r = self.block(cond, &cin)?;
        self.line(format!("    {r}"));
        self.line("};");
        self.line("if !p.0 { break; }");
        let mut bin = consts_b.clone();
        bin.extend(carries.iter().cloned());
        self.loop_body(body, &bin, &body.invars[bn..], &carries)?;
        self.indent -= 1;
        self.line("}");
        for (o, c) in e.outputs.iter().zip(carries) {
            self.names.insert(o.id(), c);
            if size(o.aval()) > 1 {
                self.own(o);
            }
        }
        Ok(())
    }

    fn scan(&mut self, e: &Eqn) -> Result<()> {
        let Params::Scan {
            body,
            length,
            reverse,
            num_consts,
            num_carry,
        } = &e.params
        else {
            return err("parameters");
        };
        let (nc, nk, len) = (*num_consts, *num_carry, *length);
        let consts: Vec<Name> = e.inputs[..nc]
            .iter()
            .map(|a| self.atom_name(a))
            .collect::<Result<_>>()?;
        let s = self.fresh("s");
        let carries = self.loop_carries(&format!("{s}_c"), &e.inputs[nc..nc + nk], &e.inputs)?;
        let ys_vars = &e.outputs[nk..];
        let mut ys = Vec::new();
        for (k, o) in ys_vars.iter().enumerate() {
            let name = format!("{s}_y{k}");
            let ty = self.ty(o.aval())?;
            let zero = format!("<{} as Default>::default()", elem_ty(o.aval().dtype)?);
            if size(o.aval()) == 1 {
                self.line(format!("let mut {name}: {ty} = {zero};"));
            } else {
                self.line(format!(
                    "let mut {name}: {ty} = [{zero}; {}];",
                    size(o.aval())
                ));
            }
            ys.push(name);
        }
        self.line(format!("for it in 0..{len}usize {{"));
        self.indent += 1;
        let j = if *reverse {
            format!("{} - it", len - 1)
        } else {
            "it".to_string()
        };
        self.line(format!("let j: usize = {j};"));
        let mut inputs = consts;
        inputs.extend(carries.iter().cloned());
        for (k, a) in e.inputs[nc + nk..].iter().enumerate() {
            let m = size(&a.aval()) / len.max(1);
            let name = format!("{s}_x{k}");
            let ty = self.ty(&AVal::new(
                a.aval().shape.dims()[1..].to_vec(),
                a.aval().dtype,
            ))?;
            let v = if size(&a.aval()) == 1 {
                self.val(a)?
            } else if m == 1 {
                self.at(a, "j")?
            } else {
                let sl = self.slice(a, &format!("j * {m}"), &format!("(j + 1) * {m}"))?;
                format!("<{ty}>::try_from(&{sl}).unwrap()")
            };
            self.line(format!("let {name}: {ty} = {v};"));
            inputs.push(Name {
                expr: name,
                is_ref: false,
            });
        }
        let others = self.loop_body(body, &inputs, &body.invars[nc..nc + nk], &carries)?;
        for ((y, o), t) in ys.iter().zip(ys_vars).zip(others) {
            let m = size(o.aval()) / len.max(1);
            if size(o.aval()) == 1 {
                self.line(format!("{y} = t.{t};"));
            } else if m == 1 {
                self.line(format!("{y}[j] = t.{t};"));
            } else {
                self.line(format!(
                    "{y}[j * {m}..(j + 1) * {m}].copy_from_slice(&t.{t});"
                ));
            }
        }
        self.indent -= 1;
        self.line("}");
        for (o, c) in e.outputs[..nk].iter().zip(carries) {
            self.names.insert(o.id(), c);
            if size(o.aval()) > 1 {
                self.own(o);
            }
        }
        for (o, y) in ys_vars.iter().zip(ys) {
            self.names.insert(
                o.id(),
                Name {
                    expr: y,
                    is_ref: false,
                },
            );
            if size(o.aval()) > 1 {
                self.own(o);
            }
        }
        Ok(())
    }
    /// `top_k` by the kernel (the same order of ties).
    fn top_k(&mut self, e: &Eqn) -> Result<()> {
        let Params::TopK { k, axis, .. } = e.params else {
            return err("parameters");
        };
        let x = &e.inputs[0];
        let (vo, io) = (&e.outputs[0], &e.outputs[1]);
        let t = x.aval().dtype;
        if t.is_complex() || size(&x.aval()) <= 1 {
            return self.fallback(e);
        }
        let n = size(vo.aval());
        let xs = self.slice_of(x)?;
        let tk = self.fresh("tk");
        self.line(format!(
            "let ({tk}_v, {tk}_i): ([{}; {n}], [i32; {n}]) = rt::top_k::<{}, {n}>({xs}, &{:?}, {k}, {axis});",
            elem_ty(t)?,
            elem_ty(t)?,
            x.aval().shape.dims()
        ));
        let at = |a: &str| {
            if n == 1 {
                format!("{a}[0]")
            } else {
                a.to_string()
            }
        };
        self.bind(vo, &at(&format!("{tk}_v")))?;
        self.bind(io, &at(&format!("{tk}_i")))
    }

    /// `cholesky` of real matrices by the kernel.
    fn cholesky(&mut self, e: &Eqn) -> Result<()> {
        let (x, out) = (&e.inputs[0], &e.outputs[0]);
        let t = x.aval().dtype;
        let dims = x.aval().shape.dims().to_vec();
        if !matches!(t, DType::F32 | DType::F64) || dims.len() < 2 || size(&x.aval()) <= 1 {
            return self.fallback(e);
        }
        let n = dims[dims.len() - 1];
        let total = size(&x.aval());
        let xs = self.slice_of(x)?;
        let ty = elem_ty(t)?;
        self.bind(
            out,
            &format!(
                "rt::cholesky::<{ty}, {total}>({xs}, {}, {n})",
                total / (n * n)
            ),
        )
    }

    /// `triangular_solve` of real matrices by the kernel.
    fn triangular_solve(&mut self, e: &Eqn) -> Result<()> {
        let Params::TriangularSolve {
            left_side,
            lower,
            transpose_a,
            conjugate_a,
            unit_diagonal,
        } = e.params
        else {
            return err("parameters");
        };
        let (a, b, out) = (&e.inputs[0], &e.inputs[1], &e.outputs[0]);
        let t = b.aval().dtype;
        let bd = b.aval().shape.dims().to_vec();
        if !matches!(t, DType::F32 | DType::F64)
            || a.aval().dtype != t
            || bd.len() < 2
            || size(&b.aval()) <= 1
            || size(&a.aval()) <= 1
        {
            return self.fallback(e);
        }
        let (m, n) = (bd[bd.len() - 2], bd[bd.len() - 1]);
        let total = size(&b.aval());
        let (asl, bsl) = (self.slice_of(a)?, self.slice_of(b)?);
        let ty = elem_ty(t)?;
        self.bind(
            out,
            &format!(
                "rt::triangular_solve::<{ty}, {total}>({asl}, {bsl}, ({}, {m}, {n}), [{left_side}, {lower}, {transpose_a}, {conjugate_a}, {unit_diagonal}])",
                total / (m * n)
            ),
        )
    }

    /// `dot_general` as loops over the result (batch, then the free
    /// dimensions of `lhs` and of `rhs`), each element summed over the
    /// contracting dimensions in order from zero, as the kernel does (16-bit
    /// floats, which the kernel accumulates in `f32`, and complex numbers by
    /// the interpreter).
    fn dot_general(&mut self, e: &Eqn) -> Result<()> {
        let Params::DotGeneral {
            dimension_numbers: d,
            ..
        } = &e.params
        else {
            return err("parameters");
        };
        let (l, r, out) = (&e.inputs[0], &e.inputs[1], &e.outputs[0]);
        let t = out.aval().dtype;
        if l.aval().dtype != t
            || r.aval().dtype != t
            || t.is_complex()
            || matches!(t, DType::F16 | DType::BF16)
        {
            return self.fallback(e);
        }
        let (ls, rs) = (
            l.aval().shape.dims().to_vec(),
            r.aval().shape.dims().to_vec(),
        );
        let (lst, rst) = (strides(&ls), strides(&rs));
        let lfree = ruxla_kernels::array::free_dims(ls.len(), &d.lhs_contracting, &d.lhs_batch);
        let rfree = ruxla_kernels::array::free_dims(rs.len(), &d.rhs_contracting, &d.rhs_batch);
        // The result's dimensions with their strides in `lhs` and `rhs`.
        let mut outer: Vec<(usize, usize, usize)> = Vec::new();
        for (&a, &b) in d.lhs_batch.iter().zip(&d.rhs_batch) {
            outer.push((ls[a], lst[a], rst[b]));
        }
        outer.extend(lfree.iter().map(|&a| (ls[a], lst[a], 0)));
        outer.extend(rfree.iter().map(|&b| (rs[b], 0, rst[b])));
        let inner: Vec<(usize, usize, usize)> = d
            .lhs_contracting
            .iter()
            .zip(&d.rhs_contracting)
            .map(|(&a, &b)| (ls[a], lst[a], rst[b]))
            .collect();
        let n = size(out.aval());
        let zero = format!("<{} as Default>::default()", elem_ty(t)?);
        if n == 1 {
            // A scalar result: the sum alone.
            let mut li = Vec::new();
            let mut ri = Vec::new();
            let mut loops = String::new();
            let mut close = String::new();
            for (k, &(dim, sl, sr)) in inner.iter().enumerate() {
                loops.push_str(&format!("for c{k} in 0..{dim}usize {{ "));
                close.push_str(" }");
                li.push(format!("c{k} * {sl}"));
                ri.push(format!("c{k} * {sr}"));
            }
            let join = |v: &[String]| {
                if v.is_empty() {
                    "0".to_string()
                } else {
                    v.join(" + ")
                }
            };
            let a = self.at(l, &join(&li))?;
            let b = self.at(r, &join(&ri))?;
            let sum = binary_expr(
                BinaryOp::Add,
                t,
                "acc",
                &binary_expr(BinaryOp::Mul, t, &a, &b),
            );
            let expr = format!("{{ let mut acc = {zero}; {loops}acc = {sum};{close} acc }}");
            return self.bind(out, &expr);
        }
        let (name, dst) = match self.targets.get(&out.id()).cloned() {
            Some(tg) => (tg.clone(), tg),
            None => {
                let name = format!("v{}", out.id());
                let ty = self.ty(out.aval())?;
                // Every element written by the loops below.
                self.line(format!(
                    "let mut {name}: {ty} = rt::overwritten([{zero}; {n}]);"
                ));
                (name.clone(), name)
            }
        };
        let is_target = self.targets.contains_key(&out.id());
        // When the free dimensions of `rhs` are its last ones, a row of the
        // result is contiguous in `rhs` for each contracting index: the
        // loops are interchanged so that the innermost loop runs over that
        // row (vectorized), accumulating into a local row. Each element is
        // still summed over the contracting dimensions in order from zero,
        // so the result is bitwise the same.
        let q = rfree.len();
        let trailing = q > 0 && rfree.iter().copied().eq(rs.len() - q..rs.len());
        let nr: usize = rfree.iter().map(|&b| rs[b]).product();
        let plain_r = match r {
            Atom::Var(v) => {
                size(&r.aval()) > 1
                    && !self.fused.contains_key(&v.id())
                    && !self.moves.contains_key(&v.id())
                    && !self.uniform_consts.contains_key(&v.id())
            }
            Atom::Lit(_) => false,
        };
        if trailing && plain_r && (4..=1024).contains(&nr) {
            let rname = match r {
                Atom::Var(v) => self.name(v)?.expr.clone(),
                Atom::Lit(_) => unreachable!("checked above"),
            };
            self.line("{");
            self.indent += 1;
            self.line("let mut o = 0usize;");
            let rows = &outer[..outer.len() - q];
            let mut lterms = Vec::new();
            let mut rterms = Vec::new();
            for (k, &(dim, sl, sr)) in rows.iter().enumerate() {
                self.line(format!("for i{k} in 0..{dim}usize {{"));
                self.indent += 1;
                if sl > 0 {
                    lterms.push(format!("i{k} * {sl}"));
                }
                if sr > 0 {
                    rterms.push(format!("i{k} * {sr}"));
                }
            }
            let join = |v: &[String]| {
                if v.is_empty() {
                    "0".to_string()
                } else {
                    v.join(" + ")
                }
            };
            self.line(format!("let lb: usize = {};", join(&lterms)));
            self.line(format!("let rb: usize = {};", join(&rterms)));
            self.line(format!("let mut row = [{zero}; {nr}];"));
            let mut li = vec!["lb".to_string()];
            let mut ri = vec!["rb".to_string()];
            for (k, &(dim, sl, sr)) in inner.iter().enumerate() {
                self.line(format!("for c{k} in 0..{dim}usize {{"));
                self.indent += 1;
                li.push(format!("c{k} * {sl}"));
                ri.push(format!("c{k} * {sr}"));
            }
            let a = self.at(l, &li.join(" + "))?;
            self.line(format!("let a = {a};"));
            self.line(format!("let ro: usize = {};", ri.join(" + ")));
            self.line(format!(
                "for (x, &b) in row.iter_mut().zip({rname}[ro..ro + {nr}].iter()) {{"
            ));
            self.indent += 1;
            let prod = binary_expr(BinaryOp::Mul, t, "a", "b");
            let sum = binary_expr(BinaryOp::Add, t, "(*x)", &prod);
            self.line(format!("*x = {sum};"));
            self.indent -= 1;
            self.line("}");
            for _ in &inner {
                self.indent -= 1;
                self.line("}");
            }
            self.line(format!("{dst}[o..o + {nr}].copy_from_slice(&row);"));
            self.line(format!("o += {nr};"));
            for _ in rows {
                self.indent -= 1;
                self.line("}");
            }
            self.indent -= 1;
            self.line("}");
            self.names.insert(
                out.id(),
                Name {
                    expr: name,
                    is_ref: is_target,
                },
            );
            self.own(out);
            return Ok(());
        }
        self.line("{");
        self.indent += 1;
        self.line("let mut o = 0usize;");
        let mut lterms = Vec::new();
        let mut rterms = Vec::new();
        for (k, &(dim, sl, sr)) in outer.iter().enumerate() {
            self.line(format!("for i{k} in 0..{dim}usize {{"));
            self.indent += 1;
            if sl > 0 {
                lterms.push(format!("i{k} * {sl}"));
            }
            if sr > 0 {
                rterms.push(format!("i{k} * {sr}"));
            }
        }
        let join = |v: &[String]| {
            if v.is_empty() {
                "0".to_string()
            } else {
                v.join(" + ")
            }
        };
        self.line(format!("let lb: usize = {};", join(&lterms)));
        self.line(format!("let rb: usize = {};", join(&rterms)));
        self.line(format!("let mut acc = {zero};"));
        let mut li = vec!["lb".to_string()];
        let mut ri = vec!["rb".to_string()];
        for (k, &(dim, sl, sr)) in inner.iter().enumerate() {
            self.line(format!("for c{k} in 0..{dim}usize {{"));
            self.indent += 1;
            li.push(format!("c{k} * {sl}"));
            ri.push(format!("c{k} * {sr}"));
        }
        let a = self.at(l, &li.join(" + "))?;
        let b = self.at(r, &ri.join(" + "))?;
        let prod = binary_expr(BinaryOp::Mul, t, &a, &b);
        let sum = binary_expr(BinaryOp::Add, t, "acc", &prod);
        self.line(format!("acc = {sum};"));
        for _ in &inner {
            self.indent -= 1;
            self.line("}");
        }
        self.line(format!("{dst}[o] = acc;"));
        self.line("o += 1;");
        for _ in &outer {
            self.indent -= 1;
            self.line("}");
        }
        self.indent -= 1;
        self.line("}");
        self.names.insert(
            out.id(),
            Name {
                expr: name,
                is_ref: is_target,
            },
        );
        self.own(out);
        Ok(())
    }

    /// `conv_general_dilated` by the kernel, when both operands have the
    /// result's type (otherwise the interpreter converts them).
    fn conv(&mut self, e: &Eqn) -> Result<()> {
        let Params::ConvGeneralDilated {
            window_strides,
            padding,
            lhs_dilation,
            rhs_dilation,
            dimension_numbers: d,
            feature_group_count,
            batch_group_count,
            ..
        } = &e.params
        else {
            return err("parameters");
        };
        let (l, r, out) = (&e.inputs[0], &e.inputs[1], &e.outputs[0]);
        let t = out.aval().dtype;
        if l.aval().dtype != t || r.aval().dtype != t || t.is_complex() {
            return self.fallback(e);
        }
        let window = ruxla_kernels::window::ConvWindow {
            strides: window_strides,
            padding,
            lhs_dilation,
            rhs_dilation,
        };
        // A small convolution: a table of the products that the kernel sums
        // (in its order, so the same sums), read by one loop.
        if !matches!(t, DType::F64 | DType::F16 | DType::BF16)
            && size(out.aval()) > 1
            && size(out.aval()) * size(&r.aval()) <= CONV_TABLE_TERMS
        {
            let terms = ruxla_kernels::window::conv_terms(
                l.aval().shape.dims(),
                r.aval().shape.dims(),
                &window,
                d,
                *feature_group_count,
                *batch_group_count,
            );
            let flat: Vec<usize> = terms.iter().flatten().copied().collect();
            let table = self.usize_table(3, &flat)?;
            let ty = elem_ty(t)?;
            let n = size(out.aval());
            let zero = format!("<{ty} as Default>::default()");
            let (name, dst) = match self.targets.get(&out.id()).cloned() {
                Some(tg) => {
                    self.line(format!("{tg}.fill({zero});"));
                    (tg.clone(), tg)
                }
                None => {
                    let name = format!("v{}", out.id());
                    self.line(format!("let mut {name}: [{ty}; {n}] = [{zero}; {n}];"));
                    (name.clone(), name)
                }
            };
            let a = self.at(l, "li")?;
            let b = self.at(r, "ri")?;
            let sum = binary_expr(
                BinaryOp::Add,
                t,
                &format!("{dst}[o]"),
                &binary_expr(BinaryOp::Mul, t, &a, &b),
            );
            self.line(format!(
                "for &[o, li, ri] in {table}.iter() {{ {dst}[o] = {sum}; }}"
            ));
            let is_target = self.targets.contains_key(&out.id());
            self.names.insert(
                out.id(),
                Name {
                    expr: name,
                    is_ref: is_target,
                },
            );
            self.own(out);
            return Ok(());
        }
        let (ls, rs) = (self.slice_of(l)?, self.slice_of(r)?);
        let expr = format!(
            "rt::conv::<{}, {}>({ls}, &{:?}, {rs}, &{:?}, &rt::ConvWindow {{ strides: &{window_strides:?}, padding: &{padding:?}, lhs_dilation: &{lhs_dilation:?}, rhs_dilation: &{rhs_dilation:?} }}, &rt::ConvDims {{ lhs_spec: vec!{:?}, rhs_spec: vec!{:?}, out_spec: vec!{:?} }}, {feature_group_count}, {batch_group_count})",
            elem_ty(t)?,
            size(out.aval()),
            l.aval().shape.dims(),
            r.aval().shape.dims(),
            d.lhs_spec,
            d.rhs_spec,
            d.out_spec,
        );
        if size(out.aval()) == 1 {
            return self.bind(out, &format!("{expr}[0]"));
        }
        self.bind(out, &expr)
    }

    fn fallback(&mut self, e: &Eqn) -> Result<()> {
        // The primitive, for whoever reads the code (these calls are slow).
        self.line(format!("// The interpreter: `{}`.", e.prim.name()));
        let mut invars = Vec::new();
        let mut inputs = Vec::new();
        let mut host = Vec::new();
        for a in &e.inputs {
            match a {
                Atom::Lit(_) => inputs.push(a.clone()),
                Atom::Var(v) => {
                    let nv = Var::new(v.aval().clone());
                    invars.push(nv.clone());
                    inputs.push(nv.into());
                    let t = elem_ty(v.aval().dtype)?;
                    let dims = format!("{:?}", v.aval().shape.dims());
                    let data = if size(v.aval()) == 1 {
                        format!("&[{}]", self.val(a)?)
                    } else {
                        if self.is_fused(a) {
                            format!("&{}[..]", self.val(a)?)
                        } else {
                            format!("&{}[..]", self.name(v)?.expr)
                        }
                    };
                    host.push(format!("rt::host::<{t}>({data}, &{dims})"));
                }
            }
        }
        let outputs: Vec<Var> = e
            .outputs
            .iter()
            .map(|o| Var::new(o.aval().clone()))
            .collect();
        let f = Function {
            constvars: Vec::new(),
            invars,
            eqns: vec![Eqn {
                prim: e.prim,
                inputs,
                params: e.params.clone(),
                outputs: outputs.clone(),
                loc: None,
            }],
            outvars: outputs.into_iter().map(Atom::Var).collect(),
        };
        let bytes = ruxla_ir::serialize::to_bytes(&f);
        let r = self.fresh("f");
        self.line(format!("let {r} = {{"));
        self.line("    static F: std::sync::OnceLock<rt::Function> = std::sync::OnceLock::new();");
        self.line(format!(
            "    static B: [u8; {}] = {:?};",
            bytes.len(),
            bytes
        ));
        self.line(format!("    rt::eval(&F, &B, vec![{}])", host.join(", ")));
        self.line("};");
        for (k, o) in e.outputs.iter().enumerate() {
            let t = elem_ty(o.aval().dtype)?;
            if size(o.aval()) == 1 {
                self.bind(o, &format!("rt::from_host_scalar::<{t}>(&{r}[{k}])"))?;
            } else {
                self.bind(
                    o,
                    &format!("rt::from_host::<{t}, {}>(&{r}[{k}])", size(o.aval())),
                )?;
            }
        }
        Ok(())
    }
}

/// A moved operand over a run of `elementwise_moved`: its source, first
/// index, and stride.
type RunPart = Option<(usize, i64, i64)>;

/// If every element of a move (`map`, of an array of shape `dims`) comes
/// from one source at `base + sum_d idx_d * stride_d` (non-negative
/// strides), that source, the base, and the strides.
fn affine_offset(map: &[Src], dims: &[usize]) -> Option<(usize, i64, Vec<i64>)> {
    let n = map.len();
    if n == 0 || dims.iter().product::<usize>() != n {
        return None;
    }
    let Src::In(k, base) = map[0] else {
        return None;
    };
    let ostrides = strides(dims);
    let mut sstrides = Vec::with_capacity(dims.len());
    for (d, &size) in dims.iter().enumerate() {
        if size <= 1 {
            sstrides.push(0);
            continue;
        }
        let Src::In(k2, i) = map[ostrides[d]] else {
            return None;
        };
        if k2 != k || i < base {
            return None;
        }
        sstrides.push(i - base);
    }
    // Check every element.
    let mut idx = vec![0usize; dims.len()];
    for s in map {
        let expected = base
            + idx
                .iter()
                .zip(&sstrides)
                .map(|(&x, &st)| x as i64 * st)
                .sum::<i64>();
        if *s != Src::In(k, expected) {
            return None;
        }
        for d in (0..dims.len()).rev() {
            idx[d] += 1;
            if idx[d] < dims[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Some((k, base, sstrides))
}

/// The data movement results that were not built
/// ([`Scope::virtual_moves`]) that expressions read (`@M<id>@`).
fn moved_ids(exprs: &[String]) -> Vec<u64> {
    let mut ids = Vec::new();
    for x in exprs {
        let mut rest = x.as_str();
        while let Some(p) = rest.find("@M") {
            rest = &rest[p + 2..];
            let end = rest.find('@').unwrap_or(rest.len());
            if let Ok(id) = rest[..end].parse::<u64>()
                && !ids.contains(&id)
            {
                ids.push(id);
            }
            rest = &rest[end.min(rest.len())..];
            rest = rest.strip_prefix('@').unwrap_or(rest);
        }
    }
    ids
}

fn loc(e: &Eqn) -> String {
    e.loc
        .map(|l| l.to_string())
        .unwrap_or_else(|| "unknown location".into())
}

/// The value of an atom known at generation time.
fn constant(a: &Atom, consts: &HashMap<u64, HostArray>) -> Option<HostArray> {
    match a {
        Atom::Lit(l) => Some(l.value().clone()),
        Atom::Var(v) => consts.get(&v.id()).cloned(),
    }
}

fn unary_expr(op: UnaryOp, t: DType, a: &str) -> String {
    let ty = elem_ty(t).unwrap_or("?");
    match op {
        UnaryOp::Neg if primitive(t) && is_float(t) => format!("(-{a})"),
        UnaryOp::Neg if is_int(t) => format!("{a}.wrapping_neg()"),
        UnaryOp::Not if primitive(t) => format!("(!{a})"),
        _ => format!("<{ty} as rt::Ops>::unary(rt::UnaryOp::{op:?}, {a})"),
    }
}

/// `integer_pow` of a float by multiplications in the kernel's order
/// (`ruxla_kernels::integer_pow`: squaring, the set bits of `y` from the
/// lowest, and the reciprocal for a negative `y`).
fn float_pow_expr(x: &str, y: i32, ty: &str) -> String {
    let mut lines = vec![format!("let b = {x};")];
    let mut n = y.unsigned_abs();
    let mut acc: Option<String> = None;
    let mut base = "b".to_string();
    let mut k = 0;
    while n > 0 {
        if n & 1 == 1 {
            acc = Some(match acc {
                None => base.clone(),
                Some(a) => format!("({a} * {base})"),
            });
        }
        n >>= 1;
        if n > 0 {
            k += 1;
            lines.push(format!("let b{k} = {base} * {base};"));
            base = format!("b{k}");
        }
    }
    let acc = acc.expect("a nonzero exponent");
    let acc = if y < 0 {
        format!("(1.0 as {ty}) / {acc}")
    } else {
        acc
    };
    format!("{{ {} {acc} }}", lines.join(" "))
}

fn binary_expr(op: BinaryOp, t: DType, a: &str, b: &str) -> String {
    let ty = elem_ty(t).unwrap_or("?");
    let p = primitive(t);
    match op {
        BinaryOp::Add if p && is_float(t) => format!("({a} + {b})"),
        BinaryOp::Sub if p && is_float(t) => format!("({a} - {b})"),
        BinaryOp::Mul if p && is_float(t) => format!("({a} * {b})"),
        BinaryOp::Div if p && is_float(t) => format!("({a} / {b})"),
        BinaryOp::Add if is_int(t) => format!("{a}.wrapping_add({b})"),
        BinaryOp::Sub if is_int(t) => format!("{a}.wrapping_sub({b})"),
        BinaryOp::Mul if is_int(t) => format!("{a}.wrapping_mul({b})"),
        BinaryOp::And if p && !is_float(t) => format!("({a} & {b})"),
        BinaryOp::Or if p && !is_float(t) => format!("({a} | {b})"),
        BinaryOp::Xor if p && !is_float(t) => format!("({a} ^ {b})"),
        BinaryOp::Max | BinaryOp::Min if is_int(t) => {
            let m = if op == BinaryOp::Max { "max" } else { "min" };
            format!("{a}.{m}({b})")
        }
        _ => format!("<{ty} as rt::Ops>::binary(rt::BinaryOp::{op:?}, {a}, {b})"),
    }
}

fn compare_expr(op: CompareOp, t: DType, a: &str, b: &str) -> String {
    if !primitive(t) {
        return format!("rt::compare(rt::CompareOp::{op:?}, {a}, {b})");
    }
    let o = match op {
        CompareOp::Eq => "==",
        CompareOp::Ne => "!=",
        CompareOp::Lt => "<",
        CompareOp::Le => "<=",
        CompareOp::Gt => ">",
        CompareOp::Ge => ">=",
    };
    format!("({a} {o} {b})")
}

fn convert_expr(from: DType, to: DType, a: &str) -> String {
    if from == to {
        return a.to_string();
    }
    let (f, t) = (elem_ty(from).unwrap_or("?"), elem_ty(to).unwrap_or("?"));
    if !primitive(from) || !primitive(to) {
        return format!("rt::cast::<{f}, {t}>({a})");
    }
    match (from.kind(), to.kind()) {
        (DTypeKind::Bool, DTypeKind::Float) => format!("({a} as u8 as {t})"),
        (_, DTypeKind::Bool) if is_float(from) => format!("({a} != 0.0)"),
        (_, DTypeKind::Bool) => format!("({a} != 0)"),
        _ => format!("({a} as {t})"),
    }
}

fn bitcast_expr(from: DType, to: DType, a: &str) -> Option<String> {
    if from == to {
        return Some(a.to_string());
    }
    if !primitive(from)
        || !primitive(to)
        || from.size_in_bytes() != to.size_in_bytes()
        || from == DType::Bool
        || to == DType::Bool
    {
        return None;
    }
    let t = elem_ty(to).ok()?;
    Some(match (is_float(from), is_float(to)) {
        (false, false) => format!("({a} as {t})"),
        (true, false) => format!("({a}.to_bits() as {t})"),
        (false, true) => {
            let u = if to == DType::F32 { "u32" } else { "u64" };
            format!("{t}::from_bits({a} as {u})")
        }
        (true, true) => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::subst_index;

    /// An index that is an expression is parenthesized where a template uses
    /// it in arithmetic (a gather fused into an elementwise loop that is
    /// split into parts: JaxMARL's STORM with n players read the index
    /// vectors of the second part at `25 + i * 2`).
    #[test]
    fn subst_index_parenthesizes_expressions() {
        assert_eq!(subst_index("x[@I@ * 2 + 1]", "i"), "x[i * 2 + 1]");
        assert_eq!(
            subst_index("x[@I@ * 2 + 1]", "25 + i"),
            "x[(25 + i) * 2 + 1]"
        );
        assert_eq!(
            subst_index("x[@D5:2@]", "25 + i"),
            "x[(((25 + i)) / 5 % 2)]"
        );
    }
}
