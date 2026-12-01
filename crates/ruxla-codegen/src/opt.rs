//! Optimizations of the IR before code generation: inlining of calls,
//! constant folding and algebraic simplification, common subexpression
//! elimination, dead code elimination, and the conversion of selects on a
//! scalar predicate into conditionals (so that only the chosen side is
//! computed).
//!
//! Every pass keeps the values of the function (they are checked against
//! the interpreter in the tests), except the simplifications of
//! [`Options::fast_math`].

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::Arc;

use ruxla_interp::Interp;
use ruxla_ir::{AVal, Atom, DType, DTypeKind, Eqn, Function, HostArray, Literal, Params, Var};

/// The options of the optimizations.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Simplifications that hold for finite floats but not for NaN,
    /// infinities, or the sign of zero: `x * 0 = 0`, `x + 0 = x`, `x - 0 =
    /// x`.
    pub fast_math: bool,
    /// The largest constant (in elements) that folding creates.
    pub max_constant: usize,
    /// Passes to skip, to measure what each contributes (all enabled by
    /// default).
    pub skip: Skip,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            fast_math: false,
            max_constant: 1 << 16,
            skip: Skip::default(),
        }
    }
}

/// Passes of [`optimize`] that can be skipped (ablation). Skipping a pass
/// keeps the values of the function; only the generated code changes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Skip {
    /// The conversion of selects on a scalar predicate into conditionals.
    pub select_branches: bool,
    /// The rewriting of scatter chains into masked selects.
    pub masked_scatters: bool,
    /// The splitting of small arrays into scalars.
    pub scalarize: bool,
    /// The hoisting of outputs that every branch passes through unchanged.
    pub passthrough: bool,
    /// The emitter's fusion of elementwise operations into their consumers
    /// (every elementwise result is then built as an array).
    pub fusion: bool,
    /// The emitter's views: data movement read from its sources instead of
    /// built, and windows that are references instead of copies.
    pub views: bool,
    /// The emitter's in-place updates: arrays updated in place when nothing
    /// reads them afterwards, and outputs computed directly into the state
    /// (every update then copies its array).
    pub in_place: bool,
}

impl Skip {
    /// Parses a comma-separated list of `selects`, `scatters`, `scalars`,
    /// `passthrough`, `all` (these four passes), `fusion`, `views` and
    /// `inplace` (unknown names are ignored).
    ///
    /// # Examples
    ///
    /// ```
    /// use ruxla_codegen::opt::Skip;
    ///
    /// let s = Skip::parse("selects, scalars");
    /// assert!(s.select_branches && s.scalarize && !s.masked_scatters);
    /// ```
    pub fn parse(list: &str) -> Self {
        let mut s = Self::default();
        for name in list.split(',').map(str::trim) {
            let all = name == "all";
            s.select_branches |= all || name == "selects";
            s.masked_scatters |= all || name == "scatters";
            s.scalarize |= all || name == "scalars";
            s.passthrough |= all || name == "passthrough";
            s.fusion |= name == "fusion";
            s.views |= name == "views";
            s.in_place |= name == "inplace";
        }
        s
    }
}

/// Optimizes `f` for code generation.
///
/// # Examples
///
/// ```
/// use ruxla_ir::{AVal, Atom, DType, Eqn, Function, HostArray, Literal, Params, Var};
///
/// // `x + (2 * 3)`: the product is folded.
/// let x = Var::new(AVal::scalar(DType::I32));
/// let (t, y) = (Var::new(AVal::scalar(DType::I32)), Var::new(AVal::scalar(DType::I32)));
/// let lit = |v: i32| Atom::Lit(Literal::new(HostArray::scalar(v)));
/// let eqn = |p, inputs, out: &Var| Eqn {
///     prim: p,
///     inputs,
///     params: Params::None,
///     outputs: vec![out.clone()],
///     loc: None,
/// };
/// let f = Function {
///     invars: vec![x.clone()],
///     eqns: vec![
///         eqn(ruxla_prims::MUL, vec![lit(2), lit(3)], &t),
///         eqn(ruxla_prims::ADD, vec![x.into(), t.into()], &y),
///     ],
///     outvars: vec![y.into()],
///     ..Function::default()
/// };
/// let g = ruxla_codegen::opt::optimize(&f, &Default::default());
/// assert_eq!(g.eqns.len(), 1);
/// ```
pub fn optimize(f: &Function, options: &Options) -> Function {
    let f = inline_calls(f);
    optimize_inlined(&f, options)
}

/// [`optimize`] of a function without calls to inline.
fn optimize_inlined(f: &Function, options: &Options) -> Function {
    let skip = options.skip;
    let f = simplify(f, options);
    let f = simplify(&sink_broadcasts(&f), options);
    let f = if skip.scalarize {
        f
    } else {
        simplify(&scalarize(&f), options)
    };
    let f = simplify(&collapse_nested_selects(&f), options);
    let f = if skip.masked_scatters {
        f
    } else {
        simplify(&mask_scatters(&f), options)
    };
    let f = if skip.select_branches {
        f
    } else {
        sink_selects(&f, options)
    };
    let f = if skip.passthrough {
        f
    } else {
        hoist_passthrough(&f)
    };
    // Selects turned into conditionals may leave dead code and constant
    // operands of branches.
    simplify(&f, options)
}

/// Folding, CSE, and DCE until the function no longer shrinks.
fn simplify(f: &Function, options: &Options) -> Function {
    let mut f = f.clone();
    for _ in 0..8 {
        let n = count_eqns(&f);
        f = dce(&cse(&fold(&f, options)));
        if count_eqns(&f) == n {
            break;
        }
    }
    f
}

fn count_eqns(f: &Function) -> usize {
    f.eqns
        .iter()
        .map(|e| {
            1 + e
                .params
                .functions()
                .iter()
                .map(|g| count_eqns(g))
                .sum::<usize>()
        })
        .sum()
}

/// Substitutions of variables.
#[derive(Default)]
struct Subst(HashMap<u64, Atom>);

impl Subst {
    fn atom(&self, a: &Atom) -> Atom {
        match a {
            Atom::Var(v) => self.0.get(&v.id()).cloned().unwrap_or_else(|| a.clone()),
            Atom::Lit(_) => a.clone(),
        }
    }

    fn set(&mut self, v: &Var, a: Atom) {
        self.0.insert(v.id(), a);
    }
}

/// `params` with its functions replaced by `g` of them.
fn map_functions(params: &Params, g: &dyn Fn(&Function) -> Function) -> Params {
    let m = |f: &Arc<Function>| Arc::new(g(f));
    match params {
        Params::Cond { branches } => Params::Cond {
            branches: branches.iter().map(m).collect(),
        },
        Params::While {
            cond,
            body,
            cond_nconsts,
            body_nconsts,
        } => Params::While {
            cond: m(cond),
            body: m(body),
            cond_nconsts: *cond_nconsts,
            body_nconsts: *body_nconsts,
        },
        Params::Scan {
            body,
            length,
            reverse,
            num_consts,
            num_carry,
        } => Params::Scan {
            body: m(body),
            length: *length,
            reverse: *reverse,
            num_consts: *num_consts,
            num_carry: *num_carry,
        },
        p => p.clone(),
    }
}

/// The function that a call equation (`jit`, `checkpoint`, `custom_jvp_call`,
/// `custom_vjp_call`) computes from its inputs.
fn call_body(p: &Params) -> Option<&Function> {
    match p {
        Params::Jit { body, .. } | Params::Checkpoint { body } => Some(body),
        Params::CustomJvp { call, .. } | Params::CustomVjp { call, .. } => Some(call),
        _ => None,
    }
}

/// Appends the equations of `body` applied to `inputs` to `out` (with fresh
/// variables, and its constants added to `consts`), and returns its outputs.
fn inline_function(
    body: &Function,
    inputs: &[Atom],
    out: &mut Vec<Eqn>,
    consts: &mut Vec<(Var, HostArray)>,
) -> Vec<Atom> {
    let mut s = Subst::default();
    for (v, a) in body.invars.iter().zip(inputs) {
        s.set(v, a.clone());
    }
    for (v, c) in &body.constvars {
        let nv = Var::new(v.aval().clone());
        consts.push((nv.clone(), c.clone()));
        s.set(v, nv.into());
    }
    inline_into(&body.eqns, &mut s, out, consts);
    body.outvars.iter().map(|a| s.atom(a)).collect()
}

/// Copies `eqns` to `out` with fresh output variables, inlining calls.
fn inline_into(
    eqns: &[Eqn],
    s: &mut Subst,
    out: &mut Vec<Eqn>,
    consts: &mut Vec<(Var, HostArray)>,
) {
    for e in eqns {
        let inputs: Vec<Atom> = e.inputs.iter().map(|a| s.atom(a)).collect();
        if let Some(body) = call_body(&e.params) {
            let results = inline_function(body, &inputs, out, consts);
            for (o, a) in e.outputs.iter().zip(results) {
                s.set(o, a);
            }
            continue;
        }
        let outputs = e
            .outputs
            .iter()
            .map(|o| {
                let n = Var::new(o.aval().clone());
                s.set(o, n.clone().into());
                n
            })
            .collect();
        out.push(Eqn {
            prim: e.prim,
            inputs,
            params: map_functions(&e.params, &inline_calls),
            outputs,
            loc: e.loc,
        });
    }
}

/// Inlines the calls of `f` (and of its nested functions).
pub(crate) fn inline_calls(f: &Function) -> Function {
    let mut s = Subst::default();
    let mut eqns = Vec::new();
    let mut consts = f.constvars.clone();
    inline_into(&f.eqns, &mut s, &mut eqns, &mut consts);
    Function {
        constvars: consts,
        invars: f.invars.clone(),
        eqns,
        outvars: f.outvars.iter().map(|a| s.atom(a)).collect(),
    }
}

fn lit(x: HostArray) -> Atom {
    Atom::Lit(Literal::new(x))
}

fn is_scalar(aval: &AVal) -> bool {
    aval.shape.rank() == 0
}

/// Whether every element of `x` has the value `v` (compared as `f64`; for
/// integers and booleans exactly).
fn all_equal(x: &HostArray, v: f64) -> bool {
    (0..x.size()).all(|i| match x.get(i) {
        ruxla_ir::Value::Bool(b) => f64::from(u8::from(b)) == v,
        ruxla_ir::Value::Int(n) => n as f64 == v,
        ruxla_ir::Value::UInt(n) => n as f64 == v,
        ruxla_ir::Value::Float(f) => f == v && (v != 0.0 || f.is_sign_positive()),
        ruxla_ir::Value::Complex(..) => false,
    })
}

/// The value of `a` if it is constant.
fn value_of(a: &Atom, known: &HashMap<u64, HostArray>) -> Option<HostArray> {
    match a {
        Atom::Lit(l) => Some(l.value().clone()),
        Atom::Var(v) => known.get(&v.id()).cloned(),
    }
}

/// Whether equations of this primitive may be evaluated at compile time.
fn foldable(e: &Eqn) -> bool {
    !matches!(
        e.prim.name(),
        "extern_call" | "while" | "scan" | "cond" | "custom_lin"
    )
}

/// Constant folding and algebraic simplification.
fn fold(f: &Function, options: &Options) -> Function {
    fold_with(f, options, Subst::default(), HashMap::new())
}

fn fold_with(
    f: &Function,
    options: &Options,
    mut s: Subst,
    mut known: HashMap<u64, HostArray>,
) -> Function {
    for (v, c) in &f.constvars {
        if is_scalar(v.aval()) {
            s.set(v, lit(c.clone()));
        } else {
            known.insert(v.id(), c.clone());
        }
    }
    let mut eqns: Vec<Eqn> = Vec::new();
    let mut new_consts: Vec<(Var, HostArray)> = Vec::new();
    for e in &f.eqns {
        let inputs: Vec<Atom> = e.inputs.iter().map(|a| s.atom(a)).collect();
        let values: Vec<Option<HostArray>> = inputs.iter().map(|a| value_of(a, &known)).collect();
        // Every input constant: evaluate.
        if foldable(e)
            && values.iter().all(Option::is_some)
            && e.outputs
                .iter()
                .map(|o| o.aval().shape.size())
                .sum::<usize>()
                <= options.max_constant
        {
            let vals: Vec<HostArray> = values.iter().flatten().cloned().collect();
            if let Ok(outs) = e.prim.eval(&Interp, &vals, &e.params) {
                for (o, x) in e.outputs.iter().zip(outs) {
                    if is_scalar(o.aval()) {
                        s.set(o, lit(x));
                    } else {
                        known.insert(o.id(), x);
                    }
                }
                continue;
            }
        }
        if let Some(a) = simplify_eqn(e, &inputs, &values, options) {
            s.set(&e.outputs[0], a);
            continue;
        }
        // A conditional on a constant index: inline the branch.
        if let (Params::Cond { branches }, Some(Some(index))) = (&e.params, values.first()) {
            let i = match index.get(0) {
                ruxla_ir::Value::Int(i) => i,
                ruxla_ir::Value::UInt(i) => i as i64,
                ruxla_ir::Value::Bool(b) => i64::from(b),
                _ => 0,
            };
            let branch = &branches[i.clamp(0, branches.len() as i64 - 1) as usize];
            let results = inline_function(branch, &inputs[1..], &mut eqns, &mut new_consts);
            for (o, a) in e.outputs.iter().zip(results) {
                s.set(o, a);
            }
            continue;
        }
        // Scalar constants become literals.
        let inputs: Vec<Atom> = inputs
            .into_iter()
            .zip(&values)
            .map(|(a, v)| match (v, &a) {
                (Some(x), Atom::Var(var)) if is_scalar(var.aval()) => lit(x.clone()),
                _ => a,
            })
            .collect();
        let (inputs, params) = match &e.params {
            Params::Cond { branches } => fold_cond_operands(inputs, branches, &known, options),
            Params::Scan {
                body,
                length,
                reverse,
                num_consts,
                num_carry,
            } => {
                // Constant operands of the body become its constants (which the
                // code generator emits as `static` arrays the compiler knows,
                // also in a body that is a function of its own).
                let moved = if count_eqns(body) >= crate::emit::OUTLINE_EQNS {
                    constant_positions(&inputs[..*num_consts], &known)
                } else {
                    Vec::new()
                };
                let inputs = drop_positions(inputs, &moved, 0);
                let body = with_const_inputs(body, &moved, options);
                let params = Params::Scan {
                    body: Arc::new(body),
                    length: *length,
                    reverse: *reverse,
                    num_consts: num_consts - moved.len(),
                    num_carry: *num_carry,
                };
                (inputs, params)
            }
            Params::While {
                cond,
                body,
                cond_nconsts,
                body_nconsts,
            } => {
                let (cn, bn) = (*cond_nconsts, *body_nconsts);
                // Only for a body that is a function of its own: an inline body
                // reads the parent's constants anyway (and a loop of known
                // values in place may be evaluated by LLVM at length).
                let outlined = count_eqns(body) >= crate::emit::OUTLINE_EQNS;
                let moved_c = if outlined {
                    constant_positions(&inputs[..cn], &known)
                } else {
                    Vec::new()
                };
                let moved_b = if outlined {
                    constant_positions(&inputs[cn..cn + bn], &known)
                } else {
                    Vec::new()
                };
                let inputs = drop_positions(inputs, &moved_b, cn);
                let inputs = drop_positions(inputs, &moved_c, 0);
                let params = Params::While {
                    cond: Arc::new(with_const_inputs(cond, &moved_c, options)),
                    body: Arc::new(with_const_inputs(body, &moved_b, options)),
                    cond_nconsts: cn - moved_c.len(),
                    body_nconsts: bn - moved_b.len(),
                };
                (inputs, params)
            }
            p => (inputs, map_functions(p, &|g: &Function| fold(g, options))),
        };
        eqns.push(Eqn {
            prim: e.prim,
            inputs,
            params,
            outputs: e.outputs.clone(),
            loc: e.loc,
        });
    }
    let outvars: Vec<Atom> = f.outvars.iter().map(|a| s.atom(a)).collect();
    // The constants that remain in use.
    let mut used = HashSet::new();
    for e in &eqns {
        for a in &e.inputs {
            if let Atom::Var(v) = a {
                used.insert(v.id());
            }
        }
    }
    for a in &outvars {
        if let Atom::Var(v) = a {
            used.insert(v.id());
        }
    }
    let invar_ids: HashSet<u64> = f.invars.iter().map(Var::id).collect();
    let mut constvars: Vec<(Var, HostArray)> = Vec::new();
    let mut seen = HashSet::new();
    let mut add = |v: &Var, x: &HostArray| {
        if used.contains(&v.id()) && !invar_ids.contains(&v.id()) && seen.insert(v.id()) {
            constvars.push((v.clone(), x.clone()));
        }
    };
    for (v, x) in f.constvars.iter().chain(&new_consts) {
        if !is_scalar(v.aval()) {
            add(v, x);
        }
    }
    for e in &f.eqns {
        for o in &e.outputs {
            if let Some(x) = known.get(&o.id()) {
                add(o, x);
            }
        }
    }
    Function {
        constvars,
        invars: f.invars.clone(),
        eqns,
        outvars,
    }
}

/// The positions of the constant operands among `inputs`, with their values.
fn constant_positions(inputs: &[Atom], known: &HashMap<u64, HostArray>) -> Vec<(usize, HostArray)> {
    inputs
        .iter()
        .enumerate()
        .filter_map(|(k, a)| value_of(a, known).map(|x| (k, x)))
        .collect()
}

/// `inputs` without those at `offset` plus the positions of `moved`.
fn drop_positions(inputs: Vec<Atom>, moved: &[(usize, HostArray)], offset: usize) -> Vec<Atom> {
    let drop: HashSet<usize> = moved.iter().map(|(k, _)| offset + k).collect();
    inputs
        .into_iter()
        .enumerate()
        .filter(|(k, _)| !drop.contains(k))
        .map(|(_, a)| a)
        .collect()
}

/// `f` with its inputs at the positions of `moved` made constants (scalars
/// as literals), folded.
fn with_const_inputs(f: &Function, moved: &[(usize, HostArray)], options: &Options) -> Function {
    let mut s = Subst::default();
    let drop: HashSet<usize> = moved.iter().map(|(k, _)| *k).collect();
    let mut g = Function {
        constvars: f.constvars.clone(),
        invars: f
            .invars
            .iter()
            .enumerate()
            .filter(|(k, _)| !drop.contains(k))
            .map(|(_, v)| v.clone())
            .collect(),
        eqns: f.eqns.clone(),
        outvars: f.outvars.clone(),
    };
    for (k, x) in moved {
        let v = &f.invars[*k];
        if is_scalar(v.aval()) {
            s.set(v, lit(x.clone()));
        } else {
            g.constvars.push((v.clone(), x.clone()));
        }
    }
    fold_with(&g, options, s, HashMap::new())
}

/// Moves the constant operands of a conditional into its branches, and
/// folds the branches.
fn fold_cond_operands(
    inputs: Vec<Atom>,
    branches: &[Arc<Function>],
    known: &HashMap<u64, HostArray>,
    options: &Options,
) -> (Vec<Atom>, Params) {
    let mut kept = vec![inputs[0].clone()];
    let mut moved: Vec<(usize, HostArray)> = Vec::new();
    for (k, a) in inputs[1..].iter().enumerate() {
        match value_of(a, known) {
            Some(x) => moved.push((k, x)),
            None => kept.push(a.clone()),
        }
    }
    let branches = branches
        .iter()
        .map(|b| {
            let mut s = Subst::default();
            let mut consts = HashMap::new();
            let moved_ids: HashSet<usize> = moved.iter().map(|(k, _)| *k).collect();
            for (k, x) in &moved {
                let v = &b.invars[*k];
                if is_scalar(v.aval()) {
                    s.set(v, lit(x.clone()));
                } else {
                    consts.insert(v.id(), x.clone());
                }
            }
            let g = Function {
                constvars: b.constvars.clone(),
                invars: b
                    .invars
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| !moved_ids.contains(k))
                    .map(|(_, v)| v.clone())
                    .collect(),
                eqns: b.eqns.clone(),
                outvars: b.outvars.clone(),
            };
            // The moved non-scalar operands become constants of the branch.
            let mut g = g;
            for (k, x) in &moved {
                let v = &b.invars[*k];
                if !is_scalar(v.aval()) {
                    g.constvars.push((v.clone(), x.clone()));
                }
            }
            Arc::new(fold_with(&g, options, s, HashMap::new()))
        })
        .collect();
    (kept, Params::Cond { branches })
}

/// Algebraic simplifications that replace the output of `e` by an atom.
fn simplify_eqn(
    e: &Eqn,
    inputs: &[Atom],
    values: &[Option<HostArray>],
    options: &Options,
) -> Option<Atom> {
    if e.outputs.len() != 1 {
        return None;
    }
    let out = e.outputs[0].aval();
    let same = |a: &Atom| a.aval() == *out;
    let is = |k: usize, v: f64| values[k].as_ref().is_some_and(|x| all_equal(x, v));
    let float = matches!(out.dtype.kind(), DTypeKind::Float);
    match e.prim.name() {
        "select_n" => {
            // A constant predicate: the chosen case (for every element; an
            // empty predicate chooses nothing to simplify).
            if let Some(p) = values[0].as_ref().filter(|p| p.size() > 0) {
                let first = p.get(0);
                let uniform = (0..p.size()).all(|i| p.get(i) == first);
                if uniform {
                    let i = match first {
                        ruxla_ir::Value::Bool(b) => usize::from(b),
                        ruxla_ir::Value::Int(i) => i as usize,
                        ruxla_ir::Value::UInt(i) => i as usize,
                        _ => return None,
                    };
                    let a = &inputs[1 + i.min(inputs.len() - 2)];
                    return same(a).then(|| a.clone());
                }
            }
            // Every case the same.
            if inputs[1..].iter().all(|a| *a == inputs[1]) && same(&inputs[1]) {
                return Some(inputs[1].clone());
            }
            None
        }
        "and" if out.dtype == DType::Bool => {
            for (k, other) in [(0, 1), (1, 0)] {
                if is(k, 1.0) && same(&inputs[other]) {
                    return Some(inputs[other].clone());
                }
                if is(k, 0.0) && same(&inputs[k]) {
                    return Some(inputs[k].clone());
                }
            }
            None
        }
        "or" if out.dtype == DType::Bool => {
            for (k, other) in [(0, 1), (1, 0)] {
                if is(k, 0.0) && same(&inputs[other]) {
                    return Some(inputs[other].clone());
                }
                if is(k, 1.0) && same(&inputs[k]) {
                    return Some(inputs[k].clone());
                }
            }
            None
        }
        "add" if !float || options.fast_math => {
            for (k, other) in [(0, 1), (1, 0)] {
                if is(k, 0.0) && same(&inputs[other]) {
                    return Some(inputs[other].clone());
                }
            }
            None
        }
        "sub" if (!float || options.fast_math) && is(1, 0.0) && same(&inputs[0]) => {
            Some(inputs[0].clone())
        }
        "mul" => {
            for (k, other) in [(0, 1), (1, 0)] {
                if is(k, 1.0) && same(&inputs[other]) {
                    return Some(inputs[other].clone());
                }
                if (!float || options.fast_math) && is(k, 0.0) && same(&inputs[k]) {
                    return Some(inputs[k].clone());
                }
            }
            None
        }
        "convert_element_type" | "reshape" if same(&inputs[0]) => Some(inputs[0].clone()),
        "broadcast_in_dim" if same(&inputs[0]) => Some(inputs[0].clone()),
        _ => None,
    }
}

/// The largest array that [`scalarize`] splits into its elements.
const SCALARIZE_MAX: usize = 8;

/// The primitives that [`scalarize`] computes element by element.
fn elementwise_prim(name: &str) -> bool {
    ruxla_kernels::UnaryOp::ALL.iter().any(|o| o.name() == name)
        || ruxla_kernels::BinaryOp::ALL
            .iter()
            .any(|o| o.name() == name)
        || ruxla_kernels::CompareOp::ALL
            .iter()
            .any(|o| o.name() == name)
        || matches!(
            name,
            "convert_element_type"
                | "select_n"
                | "clamp"
                | "integer_pow"
                | "round"
                | "threefry2x32"
        )
}

/// The primitives that [`scalarize`] follows element by element (data
/// movement with static positions).
fn movement_prim(name: &str) -> bool {
    matches!(
        name,
        "broadcast_in_dim"
            | "reshape"
            | "slice"
            | "concatenate"
            | "transpose"
            | "rev"
            | "squeeze"
            | "expand_dims"
    )
}

/// A variable that broadcasts `src` (`broadcast_in_dim` with these
/// dimensions) to its shape.
#[derive(Clone)]
struct Broadcast {
    src: Atom,
    dims: Vec<usize>,
}

/// Moves `broadcast_in_dim` after the operations that commute with it, so
/// that they compute on the smaller operand: elementwise operations whose
/// array operands broadcast the same shape in the same way (and scalars),
/// slices, and reshapes that only insert or remove dimensions of size one.
/// Waymax's pairwise overlaps broadcast the boxes of 1408 objects to their
/// 180,224 pairs and then computed the corners of every pair's boxes. The
/// results are bit for bit the same (the same operations on the same
/// values).
fn sink_broadcasts(f: &Function) -> Function {
    let mut bcast: HashMap<u64, Broadcast> = HashMap::new();
    // Broadcasts of one value: the value.
    let mut uniform: HashMap<u64, Atom> = HashMap::new();
    let mut eqns: Vec<Eqn> = Vec::new();
    let new_eqn = |prim, inputs: Vec<Atom>, params: Params, outputs: Vec<Var>| Eqn {
        prim,
        inputs,
        params,
        outputs,
        loc: None,
    };
    let broadcast_to = |src: Atom, dims: Vec<usize>, out: Var, eqns: &mut Vec<Eqn>| {
        eqns.push(new_eqn(
            ruxla_prims::BROADCAST_IN_DIM,
            vec![src],
            Params::BroadcastInDim {
                shape: out.aval().shape.clone(),
                broadcast_dimensions: dims,
            },
            vec![out],
        ));
    };
    for e in &f.eqns {
        let inputs = e.inputs.clone();
        let params = map_functions(&e.params, &sink_broadcasts);
        let name = e.prim.name();
        let of = |a: &Atom| match a {
            Atom::Var(v) => bcast.get(&v.id()).cloned(),
            Atom::Lit(_) => None,
        };
        let mut done = false;
        let mut composed = false;
        if e.outputs.len() == 1 {
            let out = &e.outputs[0];
            let oshape = out.aval().shape.dims().to_vec();
            match (name, &params) {
                (
                    "slice",
                    Params::Slice {
                        start_indices,
                        limit_indices,
                        strides,
                    },
                ) => {
                    if let Some(b) = of(&inputs[0]) {
                        // The source sliced along the dimensions it keeps.
                        let sdims = b.src.aval().shape.dims().to_vec();
                        let mut starts = vec![0; sdims.len()];
                        let mut limits = sdims.clone();
                        let mut steps = vec![1; sdims.len()];
                        for (sd, &d) in b.dims.iter().enumerate() {
                            if sdims[sd] != 1 {
                                starts[sd] = start_indices[d];
                                limits[sd] = limit_indices[d];
                                steps[sd] = strides.get(d).copied().unwrap_or(1);
                            }
                        }
                        let src = if starts.iter().all(|&x| x == 0)
                            && limits == sdims
                            && steps.iter().all(|&x| x == 1)
                        {
                            b.src.clone()
                        } else {
                            let shape: Vec<usize> = (0..sdims.len())
                                .map(|k| (limits[k] - starts[k]).div_ceil(steps[k]))
                                .collect();
                            let v = Var::new(AVal::new(shape, b.src.aval().dtype));
                            eqns.push(new_eqn(
                                ruxla_prims::SLICE,
                                vec![b.src.clone()],
                                Params::Slice {
                                    start_indices: starts,
                                    limit_indices: limits,
                                    strides: steps,
                                },
                                vec![v.clone()],
                            ));
                            v.into()
                        };
                        broadcast_to(src.clone(), b.dims.clone(), out.clone(), &mut eqns);
                        bcast.insert(out.id(), Broadcast { src, dims: b.dims });
                        done = true;
                    }
                }
                ("concatenate", Params::Concatenate { dimension }) => {
                    // Broadcasts of the same shape the same way, concatenated along a
                    // dimension that each source has (not broadcast): the sources
                    // concatenated, broadcast.
                    let mut bs: Option<Vec<Broadcast>> = inputs.iter().map(of).collect();
                    // A concatenation along a dimension of size one in every operand
                    // that the sources do not have: the sources with that dimension.
                    if let Some(list) = &bs
                        && list.iter().all(|b| !b.dims.contains(dimension))
                        && inputs
                            .iter()
                            .all(|a| a.aval().shape.dims()[*dimension] == 1)
                    {
                        let mut expanded = Vec::new();
                        for b in list {
                            let at = b.dims.iter().filter(|&&d| d < *dimension).count();
                            let mut shape = b.src.aval().shape.dims().to_vec();
                            shape.insert(at, 1);
                            let v = Var::new(AVal::new(shape.clone(), b.src.aval().dtype));
                            eqns.push(new_eqn(
                                ruxla_prims::RESHAPE,
                                vec![b.src.clone()],
                                Params::Reshape {
                                    new_sizes: ruxla_ir::Shape::from(shape),
                                },
                                vec![v.clone()],
                            ));
                            let mut dims = b.dims.clone();
                            dims.insert(at, *dimension);
                            expanded.push(Broadcast {
                                src: v.into(),
                                dims,
                            });
                        }
                        bs = Some(expanded);
                    }
                    let same = bs.as_ref().and_then(|bs| {
                        let first = bs.first()?;
                        let sd = first.dims.iter().position(|&d| d == *dimension)?;
                        let ok = bs.iter().zip(&inputs).all(|(b, a)| {
                            let (sdims, fdims) = (
                                b.src.aval().shape.dims().to_vec(),
                                first.src.aval().shape.dims().to_vec(),
                            );
                            b.dims == first.dims
                                && sdims.len() == fdims.len()
                                && (0..sdims.len()).all(|k| k == sd || sdims[k] == fdims[k])
                                && sdims[sd] == a.aval().shape.dims()[*dimension]
                        });
                        ok.then_some(sd)
                    });
                    if let (Some(bs), Some(sd)) = (bs, same) {
                        let mut shape = bs[0].src.aval().shape.dims().to_vec();
                        shape[sd] = bs.iter().map(|b| b.src.aval().shape.dims()[sd]).sum();
                        let v = Var::new(AVal::new(shape, out.aval().dtype));
                        eqns.push(new_eqn(
                            ruxla_prims::CONCATENATE,
                            bs.iter().map(|b| b.src.clone()).collect(),
                            Params::Concatenate { dimension: sd },
                            vec![v.clone()],
                        ));
                        let dims = bs[0].dims.clone();
                        broadcast_to(v.clone().into(), dims.clone(), out.clone(), &mut eqns);
                        bcast.insert(
                            out.id(),
                            Broadcast {
                                src: v.into(),
                                dims,
                            },
                        );
                        done = true;
                    }
                }
                ("reshape", _) => {
                    let ishape = inputs[0].aval().shape.dims().to_vec();
                    let nonone =
                        |x: &[usize]| x.iter().copied().filter(|&n| n != 1).collect::<Vec<_>>();
                    if let Some(b) = of(&inputs[0])
                        && nonone(&ishape) == nonone(&oshape)
                    {
                        // Each operand dimension (not of size one) to its result dimension.
                        let mut to = HashMap::new();
                        let mut j = 0;
                        for (i, &n) in ishape.iter().enumerate() {
                            if n == 1 {
                                continue;
                            }
                            while oshape[j] == 1 {
                                j += 1;
                            }
                            to.insert(i, j);
                            j += 1;
                        }
                        let sdims = b.src.aval().shape.dims().to_vec();
                        let kept: Vec<usize> = (0..sdims.len())
                            .filter(|&sd| ishape[b.dims[sd]] != 1)
                            .collect();
                        let src = if kept.len() == sdims.len() {
                            b.src.clone()
                        } else {
                            let shape: Vec<usize> = kept.iter().map(|&sd| sdims[sd]).collect();
                            let v = Var::new(AVal::new(shape.clone(), b.src.aval().dtype));
                            eqns.push(new_eqn(
                                ruxla_prims::RESHAPE,
                                vec![b.src.clone()],
                                Params::Reshape {
                                    new_sizes: ruxla_ir::Shape::from(shape),
                                },
                                vec![v.clone()],
                            ));
                            v.into()
                        };
                        let dims: Vec<usize> = kept.iter().map(|&sd| to[&b.dims[sd]]).collect();
                        broadcast_to(src.clone(), dims.clone(), out.clone(), &mut eqns);
                        bcast.insert(out.id(), Broadcast { src, dims });
                        done = true;
                    }
                }
                _ if elementwise_prim(name)
                    && name != "threefry2x32"
                    && oshape.iter().product::<usize>() > 1 =>
                {
                    // The array operands broadcast one shape the same way; the others are scalars.
                    let mut common: Option<Broadcast> = None;
                    let mut ok = true;
                    let scalar = |a: &Atom| -> Option<Atom> {
                        if a.aval().shape.rank() == 0 {
                            return Some(a.clone());
                        }
                        match a {
                            Atom::Var(v) => uniform.get(&v.id()).cloned(),
                            Atom::Lit(_) => None,
                        }
                    };
                    for a in &inputs {
                        if scalar(a).is_some() {
                            continue;
                        }
                        match of(a) {
                            Some(b) if a.aval().shape.dims() == oshape.as_slice() => {
                                match &common {
                                    None => common = Some(b),
                                    Some(c)
                                        if c.dims == b.dims
                                            && c.src.aval().shape == b.src.aval().shape => {}
                                    _ => ok = false,
                                }
                            }
                            _ => ok = false,
                        }
                    }
                    if ok
                        && let Some(c) = common
                        && c.src.aval().shape.size() < out.aval().shape.size()
                    {
                        let srcs: Vec<Atom> = inputs
                            .iter()
                            .map(|a| scalar(a).unwrap_or_else(|| of(a).expect("a broadcast").src))
                            .collect();
                        let t = Var::new(AVal::new(
                            c.src.aval().shape.dims().to_vec(),
                            out.aval().dtype,
                        ));
                        eqns.push(new_eqn(e.prim, srcs, params.clone(), vec![t.clone()]));
                        broadcast_to(t.clone().into(), c.dims.clone(), out.clone(), &mut eqns);
                        bcast.insert(
                            out.id(),
                            Broadcast {
                                src: t.into(),
                                dims: c.dims,
                            },
                        );
                        done = true;
                    }
                }
                (
                    "broadcast_in_dim",
                    Params::BroadcastInDim {
                        broadcast_dimensions,
                        ..
                    },
                ) => {
                    if inputs[0].aval().shape.rank() == 0 {
                        uniform.insert(out.id(), inputs[0].clone());
                    }
                    // A broadcast of a broadcast: one broadcast of the inner source.
                    if let Some(inner) = of(&inputs[0]) {
                        let dims = inner
                            .dims
                            .iter()
                            .map(|&d| broadcast_dimensions[d])
                            .collect();
                        bcast.insert(
                            out.id(),
                            Broadcast {
                                src: inner.src,
                                dims,
                            },
                        );
                        composed = true;
                    }
                    if !composed {
                        bcast.insert(
                            out.id(),
                            Broadcast {
                                src: inputs[0].clone(),
                                dims: broadcast_dimensions.clone(),
                            },
                        );
                    }
                }
                _ => {}
            }
        }
        if !done {
            eqns.push(new_eqn(e.prim, inputs, params, e.outputs.clone()));
        }
    }
    Function {
        constvars: f.constvars.clone(),
        invars: f.invars.clone(),
        eqns,
        outvars: f.outvars.clone(),
    }
}

/// The element `k` of `x` as a literal.
fn element_lit(x: &HostArray, k: usize) -> Atom {
    let all = x.clone().reshape([x.size()]);
    let r = ruxla_prims::SLICE
        .eval(
            &Interp,
            &[all],
            &Params::Slice {
                start_indices: vec![k],
                limit_indices: vec![k + 1],
                strides: vec![1],
            },
        )
        .expect("a slice of a constant");
    lit(r[0].clone().reshape(ruxla_ir::Shape::scalar()))
}

/// Splits operations on small arrays (of at most [`SCALARIZE_MAX`]
/// elements) into operations on their elements, and forwards elements
/// through data movement, so that the elements are separate scalars: a
/// key split computes two keys with one `threefry2x32` of two lanes, and
/// once split, each key's lane is computed only where that key is used.
/// The arrays are still built (from the elements) for the operations that
/// need them; dead code elimination removes them otherwise.
fn scalarize(f: &Function) -> Function {
    let mut elems: HashMap<u64, Vec<Atom>> = HashMap::new();
    let consts: HashMap<u64, HostArray> = f
        .constvars
        .iter()
        .map(|(v, x)| (v.id(), x.clone()))
        .collect();
    let mut s = Subst::default();
    let mut eqns: Vec<Eqn> = Vec::new();
    let new_eqn = |prim, inputs: Vec<Atom>, params: Params, outputs: Vec<Var>| Eqn {
        prim,
        inputs,
        params,
        outputs,
        loc: None,
    };
    // The elements of an atom (rank-0 atoms), extracting them if needed.
    let elements =
        |a: &Atom, eqns: &mut Vec<Eqn>, elems: &mut HashMap<u64, Vec<Atom>>| -> Option<Vec<Atom>> {
            let aval = a.aval();
            let n = aval.shape.size();
            if is_scalar(&aval) {
                return Some(vec![a.clone()]);
            }
            let Atom::Var(v) = a else {
                return None;
            };
            if let Some(es) = elems.get(&v.id()) {
                return Some(es.clone());
            }
            if let Some(x) = consts.get(&v.id()) {
                if n > SCALARIZE_MAX {
                    return None;
                }
                let es: Vec<Atom> = (0..n).map(|k| element_lit(x, k)).collect();
                elems.insert(v.id(), es.clone());
                return Some(es);
            }
            if n > SCALARIZE_MAX {
                return None;
            }
            // Slices of the flattened array, reshaped to scalars.
            let flat = if aval.shape.rank() == 1 {
                a.clone()
            } else {
                let fv = Var::new(AVal::new([n], aval.dtype));
                eqns.push(new_eqn(
                    ruxla_prims::RESHAPE,
                    vec![a.clone()],
                    Params::Reshape {
                        new_sizes: ruxla_ir::Shape::from(vec![n]),
                    },
                    vec![fv.clone()],
                ));
                fv.into()
            };
            let mut es = Vec::new();
            for k in 0..n {
                let sv = Var::new(AVal::new([1], aval.dtype));
                eqns.push(new_eqn(
                    ruxla_prims::SLICE,
                    vec![flat.clone()],
                    Params::Slice {
                        start_indices: vec![k],
                        limit_indices: vec![k + 1],
                        strides: vec![1],
                    },
                    vec![sv.clone()],
                ));
                let ev = Var::new(AVal::scalar(aval.dtype));
                eqns.push(new_eqn(
                    ruxla_prims::RESHAPE,
                    vec![sv.into()],
                    Params::Reshape {
                        new_sizes: ruxla_ir::Shape::scalar(),
                    },
                    vec![ev.clone()],
                ));
                es.push(ev.into());
            }
            elems.insert(v.id(), es.clone());
            Some(es)
        };
    // Builds `out` from its elements.
    let rebuild = |out: &Var, es: &[Atom], eqns: &mut Vec<Eqn>| {
        let aval = out.aval();
        let n = es.len();
        let pieces: Vec<Atom> = es
            .iter()
            .map(|e| {
                let b = Var::new(AVal::new([1], aval.dtype));
                eqns.push(new_eqn(
                    ruxla_prims::BROADCAST_IN_DIM,
                    vec![e.clone()],
                    Params::BroadcastInDim {
                        shape: ruxla_ir::Shape::from(vec![1]),
                        broadcast_dimensions: vec![],
                    },
                    vec![b.clone()],
                ));
                b.into()
            })
            .collect();
        if aval.shape.rank() == 1 {
            eqns.push(new_eqn(
                ruxla_prims::CONCATENATE,
                pieces,
                Params::Concatenate { dimension: 0 },
                vec![out.clone()],
            ));
        } else {
            let c = Var::new(AVal::new([n], aval.dtype));
            eqns.push(new_eqn(
                ruxla_prims::CONCATENATE,
                pieces,
                Params::Concatenate { dimension: 0 },
                vec![c.clone()],
            ));
            eqns.push(new_eqn(
                ruxla_prims::RESHAPE,
                vec![c.into()],
                Params::Reshape {
                    new_sizes: aval.shape.clone(),
                },
                vec![out.clone()],
            ));
        }
    };
    for e in &f.eqns {
        let inputs: Vec<Atom> = e.inputs.iter().map(|a| s.atom(a)).collect();
        let name = e.prim.name();
        let out_size = e.outputs.first().map_or(0, |o| o.aval().shape.size());
        let small_inputs = inputs
            .iter()
            .all(|a| a.aval().shape.size() <= 4 * SCALARIZE_MAX);
        // Empty arrays stay arrays (there are no elements to rebuild them
        // from).
        let candidate = (1..=SCALARIZE_MAX).contains(&out_size)
            && small_inputs
            && e.outputs.iter().all(|o| o.aval().shape.size() == out_size)
            && (elementwise_prim(name) || movement_prim(name))
            && e.params.functions().is_empty();
        if !candidate {
            eqns.push(Eqn {
                inputs,
                params: map_functions(&e.params, &scalarize),
                ..e.clone()
            });
            continue;
        }
        if movement_prim(name) {
            // The positions, with a probe: input `k`'s element `i` is coded
            // `(k + 1) << 32 | i`.
            let mut srcs: Vec<Vec<Atom>> = Vec::new();
            let mut ok = true;
            for a in &inputs {
                match elements(a, &mut eqns, &mut elems) {
                    Some(es) => srcs.push(es),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            let probes: Vec<HostArray> = inputs
                .iter()
                .enumerate()
                .map(|(k, a)| {
                    let n = a.aval().shape.size();
                    HostArray::from_vec(
                        (0..n)
                            .map(|i| (((k + 1) as i64) << 32) | i as i64)
                            .collect::<Vec<i64>>(),
                        a.aval().shape.clone(),
                    )
                })
                .collect();
            let map = ok
                .then(|| e.prim.eval(&Interp, &probes, &e.params).ok())
                .flatten()
                .and_then(|r| r[0].to_vec::<i64>().ok());
            let Some(map) = map else {
                eqns.push(Eqn {
                    inputs,
                    ..e.clone()
                });
                continue;
            };
            let es: Vec<Atom> = map
                .iter()
                .map(|&m| srcs[((m >> 32) - 1) as usize][(m & 0xffff_ffff) as usize].clone())
                .collect();
            let out = &e.outputs[0];
            if is_scalar(out.aval()) {
                s.set(out, es[0].clone());
            } else {
                elems.insert(out.id(), es.clone());
                rebuild(out, &es, &mut eqns);
            }
            continue;
        }
        // Elementwise: one equation per element.
        if out_size <= 1 {
            eqns.push(Eqn {
                inputs,
                ..e.clone()
            });
            continue;
        }
        let mut srcs: Vec<Vec<Atom>> = Vec::new();
        let mut ok = true;
        for a in &inputs {
            match elements(a, &mut eqns, &mut elems) {
                Some(es) => srcs.push(es),
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            eqns.push(Eqn {
                inputs,
                ..e.clone()
            });
            continue;
        }
        let mut outs: Vec<Vec<Atom>> = vec![Vec::new(); e.outputs.len()];
        for k in 0..out_size {
            let ins: Vec<Atom> = srcs
                .iter()
                .map(|es| {
                    if es.len() == 1 {
                        es[0].clone()
                    } else {
                        es[k].clone()
                    }
                })
                .collect();
            let os: Vec<Var> = e
                .outputs
                .iter()
                .map(|o| Var::new(AVal::scalar(o.aval().dtype)))
                .collect();
            for (j, o) in os.iter().enumerate() {
                outs[j].push(o.clone().into());
            }
            eqns.push(Eqn {
                prim: e.prim,
                inputs: ins,
                params: e.params.clone(),
                outputs: os,
                loc: e.loc,
            });
        }
        for (o, es) in e.outputs.iter().zip(outs) {
            elems.insert(o.id(), es.clone());
            rebuild(o, &es, &mut eqns);
        }
    }
    Function {
        constvars: f.constvars.clone(),
        invars: f.invars.clone(),
        eqns,
        outvars: f.outvars.iter().map(|a| s.atom(a)).collect(),
    }
}

/// Common subexpression elimination.
fn cse(f: &Function) -> Function {
    let mut s = Subst::default();
    let mut seen: HashMap<String, Vec<Var>> = HashMap::new();
    let mut eqns = Vec::new();
    for e in &f.eqns {
        let inputs: Vec<Atom> = e.inputs.iter().map(|a| s.atom(a)).collect();
        let params = map_functions(&e.params, &cse);
        let has_functions = !params.functions().is_empty();
        if !has_functions {
            let key = format!("{}|{:?}|{:?}", e.prim.name(), inputs, params);
            if let Some(outs) = seen.get(&key) {
                for (o, p) in e.outputs.iter().zip(outs) {
                    s.set(o, p.clone().into());
                }
                continue;
            }
            seen.insert(key, e.outputs.clone());
        }
        eqns.push(Eqn {
            prim: e.prim,
            inputs,
            params,
            outputs: e.outputs.clone(),
            loc: e.loc,
        });
    }
    Function {
        constvars: f.constvars.clone(),
        invars: f.invars.clone(),
        eqns,
        outvars: f.outvars.iter().map(|a| s.atom(a)).collect(),
    }
}

fn mark(a: &Atom, live: &mut HashSet<u64>) {
    if let Atom::Var(v) = a {
        live.insert(v.id());
    }
}

/// The variables that `f` reads from outside (its free variables, not
/// counting its inputs), and those it reads at all.
fn used_vars(f: &Function) -> HashSet<u64> {
    let mut used = HashSet::new();
    for e in &f.eqns {
        for a in &e.inputs {
            mark(a, &mut used);
        }
    }
    for a in &f.outvars {
        mark(a, &mut used);
    }
    used
}

/// Dead code elimination (also of the unused outputs and operands of
/// conditionals).
fn dce(f: &Function) -> Function {
    let mut live = HashSet::new();
    for a in &f.outvars {
        mark(a, &mut live);
    }
    let mut eqns: Vec<Eqn> = Vec::new();
    for e in f.eqns.iter().rev() {
        let used: Vec<bool> = e.outputs.iter().map(|o| live.contains(&o.id())).collect();
        if !used.iter().any(|&u| u) {
            continue;
        }
        let e = match &e.params {
            Params::Cond { branches } => prune_cond(e, branches, &used),
            p => Eqn {
                params: map_functions(p, &dce),
                ..e.clone()
            },
        };
        for a in &e.inputs {
            mark(a, &mut live);
        }
        eqns.push(e);
    }
    eqns.reverse();
    Function {
        constvars: f
            .constvars
            .iter()
            .filter(|(v, _)| live.contains(&v.id()))
            .cloned()
            .collect(),
        invars: f.invars.clone(),
        eqns,
        outvars: f.outvars.clone(),
    }
}

/// A conditional without the outputs that are not `used`, and without the
/// operands that no branch reads.
fn prune_cond(e: &Eqn, branches: &[Arc<Function>], used: &[bool]) -> Eqn {
    let branches: Vec<Function> = branches
        .iter()
        .map(|b| {
            dce(&Function {
                outvars: b
                    .outvars
                    .iter()
                    .zip(used)
                    .filter(|(_, u)| **u)
                    .map(|(a, _)| a.clone())
                    .collect(),
                ..(**b).clone()
            })
        })
        .collect();
    let n = e.inputs.len() - 1;
    let reads: Vec<HashSet<u64>> = branches.iter().map(used_vars).collect();
    let read: Vec<bool> = (0..n)
        .map(|k| {
            branches
                .iter()
                .zip(&reads)
                .any(|(b, r)| r.contains(&b.invars[k].id()))
        })
        .collect();
    let branches = branches
        .into_iter()
        .map(|b| {
            Arc::new(Function {
                invars: b
                    .invars
                    .iter()
                    .zip(&read)
                    .filter(|(_, r)| **r)
                    .map(|(v, _)| v.clone())
                    .collect(),
                ..b
            })
        })
        .collect();
    let mut inputs = vec![e.inputs[0].clone()];
    inputs.extend(
        e.inputs[1..]
            .iter()
            .zip(&read)
            .filter(|(_, r)| **r)
            .map(|(a, _)| a.clone()),
    );
    Eqn {
        prim: e.prim,
        inputs,
        params: Params::Cond { branches },
        outputs: e
            .outputs
            .iter()
            .zip(used)
            .filter(|(_, u)| **u)
            .map(|(o, _)| o.clone())
            .collect(),
        loc: e.loc,
    }
}

/// The scalar boolean predicate of a two-way `select_n` (also when the
/// predicate is a scalar broadcast to the shape of the cases).
fn scalar_predicate(e: &Eqn, defs: &HashMap<u64, usize>, eqns: &[Eqn]) -> Option<Var> {
    if e.prim.name() != "select_n" || e.inputs.len() != 3 {
        return None;
    }
    let Atom::Var(p) = &e.inputs[0] else {
        return None;
    };
    if p.aval().dtype != DType::Bool {
        return None;
    }
    if p.aval().shape.size() == 1 && p.aval().shape.rank() == 0 {
        return Some(p.clone());
    }
    let d = &eqns[*defs.get(&p.id())?];
    if d.prim.name() == "broadcast_in_dim"
        && let Atom::Var(q) = &d.inputs[0]
        && is_scalar(q.aval())
    {
        return Some(q.clone());
    }
    None
}

/// Replaces a case of a select that is itself a select on the same scalar
/// predicate by that select's case: `select_n(p, select_n(p, a, b), c)` is
/// `select_n(p, a, c)`, and likewise for the other case, at this level and
/// in nested functions. Otherwise the outer select depends on the inner
/// one, cannot join the group of selects on `p` that becomes a conditional,
/// and keeps what its other case computes out of the conditional (Pgx's
/// legal action mask, all true where the episode ended, then selected
/// against the reset's).
fn collapse_nested_selects(f: &Function) -> Function {
    let mut eqns: Vec<Eqn> = Vec::with_capacity(f.eqns.len());
    let mut defs: HashMap<u64, usize> = HashMap::new();
    for e in &f.eqns {
        let mut e = Eqn {
            params: map_functions(&e.params, &collapse_nested_selects),
            ..e.clone()
        };
        if e.inputs.len() == 3
            && let Some(p) = scalar_predicate(&e, &defs, &eqns)
        {
            for k in 1..3 {
                if let Atom::Var(v) = &e.inputs[k]
                    && let Some(&d) = defs.get(&v.id())
                    && eqns[d].inputs.len() == 3
                    && scalar_predicate(&eqns[d], &defs, &eqns).is_some_and(|q| q.id() == p.id())
                {
                    e.inputs[k] = eqns[d].inputs[k].clone();
                }
            }
        }
        for o in &e.outputs {
            defs.insert(o.id(), eqns.len());
        }
        eqns.push(e);
    }
    Function { eqns, ..f.clone() }
}

/// Replaces a select between an array and scatters into it by the scatters
/// with selected updates, at this level and in nested functions:
/// `select_n(p, scatter(x, i, u), x)` is `scatter(x, i, select_n(p[i], u,
/// x[i]))` (the positions that the scatter writes, read with a `gather` of
/// the same dimension numbers; a chain of scatters into `x` likewise). JAX's
/// batching of `cond` (Jumanji's robots, each updating its observation in a
/// `scan` under `vmap`) gives such selects with an array predicate, which
/// otherwise copy the array, write the copy, and select every element.
fn mask_scatters(f: &Function) -> Function {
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
    let defs: HashMap<u64, usize> = f
        .eqns
        .iter()
        .enumerate()
        .flat_map(|(k, e)| e.outputs.iter().map(move |o| (o.id(), k)))
        .collect();
    let mut eqns = Vec::with_capacity(f.eqns.len());
    for e in &f.eqns {
        let e = Eqn {
            params: map_functions(&e.params, &mask_scatters),
            ..e.clone()
        };
        match masked_scatter(&e, &f.eqns, &defs, &uses) {
            Some(new) => eqns.extend(new),
            None => eqns.push(e),
        }
    }
    Function { eqns, ..f.clone() }
}

/// The equations of [`mask_scatters`] that replace the select `e`, if it is
/// one between `x` and a chain of `scatter`s into `x` used only by it.
fn masked_scatter(
    e: &Eqn,
    eqns: &[Eqn],
    defs: &HashMap<u64, usize>,
    uses: &HashMap<u64, usize>,
) -> Option<Vec<Eqn>> {
    if e.prim.name() != "select_n" || e.inputs.len() != 3 {
        return None;
    }
    let out = &e.outputs[0];
    let Atom::Var(p) = &e.inputs[0] else {
        return None;
    };
    // A boolean predicate, or an integer one (the index of a batched `cond`).
    if matches!(p.aval().dtype.kind(), DTypeKind::Float | DTypeKind::Complex)
        || p.aval().shape != out.aval().shape
    {
        return None;
    }
    for k in 0..2 {
        let (Atom::Var(chain), Atom::Var(x)) = (&e.inputs[1 + k], &e.inputs[2 - k]) else {
            continue;
        };
        // The scatters from the select back to `x` (outermost first).
        let mut scatters: Vec<&Eqn> = Vec::new();
        let mut cur = chain.clone();
        let found = loop {
            if cur.id() == x.id() {
                break !scatters.is_empty();
            }
            let Some(&d) = defs.get(&cur.id()) else {
                break false;
            };
            let s = &eqns[d];
            if s.prim.name() != "scatter"
                || uses.get(&cur.id()).copied() != Some(1)
                || scatters.len() >= 16
            {
                break false;
            }
            let Atom::Var(operand) = &s.inputs[0] else {
                break false;
            };
            scatters.push(s);
            cur = operand.clone();
        };
        if !found {
            continue;
        }
        let mut new = Vec::new();
        let mut operand = Atom::Var(x.clone());
        for (j, s) in scatters.iter().rev().enumerate() {
            let Params::Scatter {
                dimension_numbers: d,
                mode,
                indices_are_sorted,
                unique_indices,
            } = &s.params
            else {
                return None;
            };
            let (idx, u) = (&s.inputs[1], &s.inputs[2]);
            let rank = out.aval().shape.rank();
            let mut slice_sizes = vec![1usize; rank];
            let window: Vec<usize> = (0..rank)
                .filter(|i| {
                    !d.inserted_window_dims.contains(i) && !d.operand_batching_dims.contains(i)
                })
                .collect();
            if window.len() != d.update_window_dims.len() {
                return None;
            }
            for (&o, &w) in window.iter().zip(&d.update_window_dims) {
                slice_sizes[o] = u.aval().shape.dims()[w];
            }
            let gather = Params::Gather {
                dimension_numbers: ruxla_ir::GatherDims {
                    offset_dims: d.update_window_dims.clone(),
                    collapsed_slice_dims: d.inserted_window_dims.clone(),
                    start_index_map: d.scatter_dims_to_operand_dims.clone(),
                    operand_batching_dims: d.operand_batching_dims.clone(),
                    start_indices_batching_dims: d.scatter_indices_batching_dims.clone(),
                },
                slice_sizes,
                mode: *mode,
                indices_are_sorted: *indices_are_sorted,
                unique_indices: *unique_indices,
            };
            let eqn = |prim, inputs, params: Params, out: &Var| Eqn {
                prim,
                inputs,
                params,
                outputs: vec![out.clone()],
                loc: e.loc,
            };
            let gp = Var::new(AVal::new(u.aval().shape.clone(), p.aval().dtype));
            new.push(eqn(
                ruxla_prims::GATHER,
                vec![Atom::Var(p.clone()), idx.clone()],
                gather.clone(),
                &gp,
            ));
            let gx = Var::new(u.aval());
            new.push(eqn(
                ruxla_prims::GATHER,
                vec![operand.clone(), idx.clone()],
                gather,
                &gx,
            ));
            let selected = Var::new(u.aval());
            let cases = if k == 0 {
                vec![Atom::Var(gp), u.clone(), Atom::Var(gx)]
            } else {
                vec![Atom::Var(gp), Atom::Var(gx), u.clone()]
            };
            new.push(eqn(ruxla_prims::SELECT_N, cases, Params::None, &selected));
            let result = if j + 1 == scatters.len() {
                out.clone()
            } else {
                Var::new(s.outputs[0].aval().clone())
            };
            new.push(eqn(
                ruxla_prims::SCATTER,
                vec![operand, idx.clone(), Atom::Var(selected)],
                s.params.clone(),
                &result,
            ));
            operand = Atom::Var(result);
        }
        return Some(new);
    }
    None
}

/// Turns groups of selects on the same scalar predicate into conditionals
/// whose branches compute what only that side of the selects uses, at this
/// level and in nested functions.
fn sink_selects(f: &Function, options: &Options) -> Function {
    let mut f = f.clone();
    while let Some(g) = sink_one_group(&f) {
        f = g;
    }
    // Nested functions (the new branches among them).
    let eqns = f
        .eqns
        .iter()
        .map(|e| Eqn {
            params: map_functions(&e.params, &|g: &Function| {
                let g = simplify(g, options);
                sink_selects(&g, options)
            }),
            ..e.clone()
        })
        .collect();
    Function { eqns, ..f }
}

/// Takes the outputs of two-way conditionals that every branch gives
/// without computing them (an operand, a literal, or a constant) out of
/// the conditional as selects, which code generation turns into a write
/// only where the value changes (an unchanged state, for example, is not
/// copied through the conditional).
fn hoist_passthrough(f: &Function) -> Function {
    let mut defs: HashMap<u64, &Eqn> = HashMap::new();
    for e in &f.eqns {
        for o in &e.outputs {
            defs.insert(o.id(), e);
        }
    }
    let mut constvars = f.constvars.clone();
    let mut eqns = Vec::new();
    for e in &f.eqns {
        let params = map_functions(&e.params, &hoist_passthrough);
        let e = Eqn {
            params,
            ..e.clone()
        };
        let Params::Cond { branches } = &e.params else {
            eqns.push(e);
            continue;
        };
        // The boolean predicate of the index.
        let pred = match &e.inputs[0] {
            Atom::Var(i) => defs.get(&i.id()).and_then(|d| {
                (d.prim.name() == "convert_element_type"
                    && d.inputs[0].aval().dtype == DType::Bool
                    && is_scalar(&d.inputs[0].aval()))
                .then(|| d.inputs[0].clone())
            }),
            Atom::Lit(_) => None,
        };
        let (Some(pred), 2) = (pred, branches.len()) else {
            eqns.push(e);
            continue;
        };
        // The atom outside that a branch output is, if any.
        let outside =
            |b: &Function, a: &Atom, consts: &mut Vec<(Var, HostArray)>| -> Option<Atom> {
                match a {
                    Atom::Lit(_) => Some(a.clone()),
                    Atom::Var(v) => {
                        if let Some(k) = b.invars.iter().position(|x| x.id() == v.id()) {
                            return Some(e.inputs[1 + k].clone());
                        }
                        let (cv, cx) = b.constvars.iter().find(|(c, _)| c.id() == v.id())?;
                        if !consts.iter().any(|(c, _)| c.id() == cv.id()) {
                            consts.push((cv.clone(), cx.clone()));
                        }
                        Some(Atom::Var(cv.clone()))
                    }
                }
            };
        let mut hoisted: Vec<(usize, Atom, Atom)> = Vec::new();
        let mut new_consts = Vec::new();
        for k in 0..e.outputs.len() {
            let mut tmp = Vec::new();
            let a0 = outside(&branches[0], &branches[0].outvars[k], &mut tmp);
            let a1 = outside(&branches[1], &branches[1].outvars[k], &mut tmp);
            if let (Some(a0), Some(a1)) = (a0, a1) {
                new_consts.extend(tmp);
                hoisted.push((k, a0, a1));
            }
        }
        if hoisted.is_empty() {
            eqns.push(e);
            continue;
        }
        for c in new_consts {
            if !constvars.iter().any(|(v, _)| v.id() == c.0.id()) {
                constvars.push(c);
            }
        }
        let keep: Vec<bool> = (0..e.outputs.len())
            .map(|k| !hoisted.iter().any(|(h, _, _)| *h == k))
            .collect();
        let branches: Vec<Arc<Function>> = branches
            .iter()
            .map(|b| {
                Arc::new(Function {
                    outvars: b
                        .outvars
                        .iter()
                        .zip(&keep)
                        .filter(|(_, k)| **k)
                        .map(|(a, _)| a.clone())
                        .collect(),
                    ..(**b).clone()
                })
            })
            .collect();
        let outputs: Vec<Var> = e
            .outputs
            .iter()
            .zip(&keep)
            .filter(|(_, k)| **k)
            .map(|(o, _)| o.clone())
            .collect();
        if !outputs.is_empty() {
            eqns.push(Eqn {
                prim: e.prim,
                inputs: e.inputs.clone(),
                params: Params::Cond { branches },
                outputs,
                loc: e.loc,
            });
        }
        for (k, a0, a1) in hoisted {
            eqns.push(Eqn {
                prim: ruxla_prims::SELECT_N,
                inputs: vec![pred.clone(), a0, a1],
                params: Params::None,
                outputs: vec![e.outputs[k].clone()],
                loc: e.loc,
            });
        }
    }
    Function {
        constvars,
        eqns,
        ..f.clone()
    }
}

const OUTVAR: usize = usize::MAX;

/// Sinks the first group of selects that has code to sink.
fn sink_one_group(f: &Function) -> Option<Function> {
    let eqns = &f.eqns;
    let mut defs: HashMap<u64, usize> = HashMap::new();
    for (i, e) in eqns.iter().enumerate() {
        for o in &e.outputs {
            defs.insert(o.id(), i);
        }
    }
    let mut groups: Vec<(Var, Vec<usize>)> = Vec::new();
    for (i, e) in eqns.iter().enumerate() {
        if let Some(p) = scalar_predicate(e, &defs, eqns) {
            match groups.iter_mut().find(|(q, _)| q.id() == p.id()) {
                Some((_, sel)) => sel.push(i),
                None => groups.push((p, vec![i])),
            }
        }
    }
    let mut uses: HashMap<u64, Vec<(usize, usize)>> = HashMap::new();
    for (i, e) in eqns.iter().enumerate() {
        for (k, a) in e.inputs.iter().enumerate() {
            if let Atom::Var(v) = a {
                uses.entry(v.id()).or_default().push((i, k));
            }
        }
    }
    for a in &f.outvars {
        if let Atom::Var(v) = a {
            uses.entry(v.id()).or_default().push((OUTVAR, 0));
        }
    }
    groups.iter().find_map(|(p, sel)| {
        let sel = independent_selects(eqns, &defs, sel);
        sink_group(f, p, &sel, &uses)
    })
}

/// The selects of a group, in order, without those that depend on an
/// earlier one (one conditional cannot compute both).
fn independent_selects(eqns: &[Eqn], defs: &HashMap<u64, usize>, sel: &[usize]) -> Vec<usize> {
    let mut chosen: Vec<usize> = Vec::new();
    for &j in sel {
        // The equations that select `j` depends on.
        let mut seen = HashSet::new();
        let mut stack = vec![j];
        let mut depends = false;
        while let Some(i) = stack.pop() {
            if i != j && chosen.contains(&i) {
                depends = true;
                break;
            }
            for a in &eqns[i].inputs {
                if let Atom::Var(v) = a
                    && let Some(&d) = defs.get(&v.id())
                    && seen.insert(d)
                {
                    stack.push(d);
                }
            }
        }
        if !depends {
            chosen.push(j);
        }
    }
    chosen
}

/// A rough cost of computing an equation: the elements it writes, weighted
/// for expensive operations.
fn cost(e: &Eqn) -> usize {
    let out: usize = e.outputs.iter().map(|o| o.aval().shape.size()).sum();
    let weight = match e.prim.name() {
        "reshape" => 0,
        "threefry2x32" => 30,
        "exp" | "log" | "log1p" | "expm1" | "sin" | "cos" | "tan" | "tanh" | "logistic"
        | "erf_inv" | "erf" | "erfc" | "pow" | "atan2" | "sqrt" | "rsqrt" | "cbrt" | "lgamma"
        | "digamma" => 10,
        _ => 1,
    };
    out * weight
        + e.params
            .functions()
            .iter()
            .map(|g| g.eqns.iter().map(cost).sum::<usize>())
            .sum::<usize>()
}

/// The least cost of the code that a conditional moves out of the way.
const MIN_SINK_COST: usize = 12;

fn sink_group(
    f: &Function,
    p: &Var,
    sel: &[usize],
    uses: &HashMap<u64, Vec<(usize, usize)>>,
) -> Option<Function> {
    let eqns = &f.eqns;
    let n = eqns.len();
    let selset: HashSet<usize> = sel.iter().copied().collect();
    // The equations that only one side of the selects uses (directly or
    // through other such equations), found from the last equation back.
    let mut excl = [vec![false; n], vec![false; n]];
    for (side, ex) in excl.iter_mut().enumerate() {
        for i in (0..n).rev() {
            if selset.contains(&i) {
                continue;
            }
            // Every use of the outputs is on this side (outputs without uses
            // do not count, but one output must be used).
            let mut used = false;
            ex[i] = eqns[i].outputs.iter().all(|o| {
                let us = uses.get(&o.id()).map_or(&[][..], Vec::as_slice);
                used |= !us.is_empty();
                us.iter()
                    .all(|&(j, k)| j != OUTVAR && (ex[j] || (selset.contains(&j) && k == 1 + side)))
            }) && used;
        }
    }
    let moved: usize = (0..n)
        .filter(|&i| excl[0][i] || excl[1][i])
        .map(|i| cost(&eqns[i]))
        .sum();
    if sel.is_empty() || moved < MIN_SINK_COST {
        return None;
    }
    // The branches.
    let mut operands: Vec<Var> = Vec::new();
    let mut operand_ids = HashSet::new();
    let mut bodies: Vec<(Vec<Eqn>, Vec<Atom>)> = Vec::new();
    for ex in &excl {
        let body: Vec<Eqn> = (0..n).filter(|&i| ex[i]).map(|i| eqns[i].clone()).collect();
        let outvars: Vec<Atom> = sel
            .iter()
            .map(|&j| eqns[j].inputs[1 + bodies.len()].clone())
            .collect();
        let defined: HashSet<u64> = body
            .iter()
            .flat_map(|e| e.outputs.iter().map(Var::id))
            .collect();
        let reads = body
            .iter()
            .flat_map(|e| e.inputs.iter())
            .chain(outvars.iter());
        for a in reads {
            if let Atom::Var(v) = a
                && !defined.contains(&v.id())
                && operand_ids.insert(v.id())
            {
                operands.push(v.clone());
            }
        }
        bodies.push((body, outvars));
    }
    let branches: Vec<Arc<Function>> = bodies
        .into_iter()
        .map(|(eqns, outvars)| {
            Arc::new(Function {
                constvars: Vec::new(),
                invars: operands.clone(),
                eqns,
                outvars,
            })
        })
        .collect();
    let index = Var::new(AVal::scalar(DType::I32));
    let convert = Eqn {
        prim: ruxla_prims::CONVERT_ELEMENT_TYPE,
        inputs: vec![p.clone().into()],
        params: Params::Convert {
            new_dtype: DType::I32,
        },
        outputs: vec![index.clone()],
        loc: None,
    };
    let mut cond_inputs: Vec<Atom> = vec![index.into()];
    cond_inputs.extend(operands.iter().cloned().map(Atom::Var));
    let cond = Eqn {
        prim: ruxla_prims::COND,
        inputs: cond_inputs,
        params: Params::Cond { branches },
        outputs: sel.iter().map(|&j| eqns[j].outputs[0].clone()).collect(),
        loc: eqns[sel[0]].loc,
    };
    // Schedules the remaining equations and the conditional (as one node)
    // in dependency order, keeping the original order where possible.
    let mut nodes: Vec<(usize, Vec<Eqn>)> = Vec::new();
    for (i, e) in eqns.iter().enumerate() {
        if !selset.contains(&i) && !excl[0][i] && !excl[1][i] {
            nodes.push((i, vec![e.clone()]));
        }
    }
    nodes.push((sel[0], vec![convert, cond]));
    schedule(f, nodes)
}

/// Orders nodes of equations so that every variable is defined before it
/// is used, preferring the nodes' priorities; `None` if they depend on each
/// other in a cycle.
fn schedule(f: &Function, mut nodes: Vec<(usize, Vec<Eqn>)>) -> Option<Function> {
    nodes.sort_by_key(|(p, _)| *p);
    let mut producer: HashMap<u64, usize> = HashMap::new();
    for (k, (_, es)) in nodes.iter().enumerate() {
        for e in es {
            for o in &e.outputs {
                producer.insert(o.id(), k);
            }
        }
    }
    let mut deps: Vec<HashSet<usize>> = vec![HashSet::new(); nodes.len()];
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    for (k, (_, es)) in nodes.iter().enumerate() {
        let inner: HashSet<u64> = es
            .iter()
            .flat_map(|e| e.outputs.iter().map(Var::id))
            .collect();
        for e in es {
            for a in &e.inputs {
                if let Atom::Var(v) = a
                    && !inner.contains(&v.id())
                    && let Some(&q) = producer.get(&v.id())
                    && deps[k].insert(q)
                {
                    users[q].push(k);
                }
            }
        }
    }
    let mut indegree: Vec<usize> = deps.iter().map(HashSet::len).collect();
    let mut ready: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();
    for (k, (p, _)) in nodes.iter().enumerate() {
        if indegree[k] == 0 {
            ready.push(Reverse((*p, k)));
        }
    }
    let mut order = Vec::new();
    while let Some(Reverse((_, k))) = ready.pop() {
        order.push(k);
        for &u in &users[k] {
            indegree[u] -= 1;
            if indegree[u] == 0 {
                ready.push(Reverse((nodes[u].0, u)));
            }
        }
    }
    if order.len() != nodes.len() {
        return None;
    }
    let eqns = order
        .into_iter()
        .flat_map(|k| std::mem::take(&mut nodes[k].1))
        .collect();
    Some(Function {
        constvars: f.constvars.clone(),
        invars: f.invars.clone(),
        eqns,
        outvars: f.outvars.clone(),
    })
}

#[cfg(test)]
mod tests {
    use ruxla_ir::{
        AVal, Atom, DType, Eqn, Function, GatherScatterMode, HostArray, Params, ScatterDims, Var,
    };

    /// A small generator of test inputs.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self, n: i64) -> i64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695041);
            ((self.0 >> 33) as i64).rem_euclid(n)
        }
    }

    fn eqn(prim: ruxla_ir::Prim, inputs: Vec<Atom>, params: Params, out: &Var) -> Eqn {
        Eqn {
            prim,
            inputs,
            params,
            outputs: vec![out.clone()],
            loc: None,
        }
    }

    /// `select_n(p, x, scatter(scatter(x, i, u), j, w))` (or one scatter)
    /// over an operand of shape `shape`, updated by windows of `window`
    /// elements along the last dimension (1: elements) at row-major
    /// positions given by one index per update.
    fn masked(
        shape: &[usize],
        window: usize,
        updates: usize,
        chain: usize,
        mode: GatherScatterMode,
        pred: DType,
        on_true: bool,
    ) -> Function {
        let rank = shape.len();
        let x = Var::new(AVal::new(shape.to_vec(), DType::I32));
        let p = Var::new(AVal::new(shape.to_vec(), pred));
        // The index vectors give every dimension; the last one is a window
        // of `window` elements (an inserted dimension when it is 1).
        let ia = AVal::new(vec![updates, rank], DType::I32);
        let mut ushape = vec![updates];
        if window > 1 {
            ushape.push(window);
        }
        let ua = AVal::new(ushape, DType::I32);
        let dims = ScatterDims {
            update_window_dims: if window > 1 { vec![1] } else { vec![] },
            inserted_window_dims: if window > 1 {
                (0..rank - 1).collect()
            } else {
                (0..rank).collect()
            },
            scatter_dims_to_operand_dims: (0..rank).collect(),
            operand_batching_dims: vec![],
            scatter_indices_batching_dims: vec![],
        };
        let params = Params::Scatter {
            dimension_numbers: dims,
            mode,
            indices_are_sorted: false,
            unique_indices: false,
        };
        let mut invars = vec![x.clone(), p.clone()];
        let mut eqns = Vec::new();
        let mut cur = x.clone();
        for _ in 0..chain {
            let (i, u) = (Var::new(ia.clone()), Var::new(ua.clone()));
            invars.push(i.clone());
            invars.push(u.clone());
            let s = Var::new(x.aval().clone());
            eqns.push(eqn(
                ruxla_prims::SCATTER,
                vec![cur.into(), i.into(), u.into()],
                params.clone(),
                &s,
            ));
            cur = s;
        }
        let y = Var::new(x.aval().clone());
        let cases = if on_true {
            vec![p.into(), x.into(), cur.into()]
        } else {
            vec![p.into(), cur.into(), x.into()]
        };
        eqns.push(eqn(ruxla_prims::SELECT_N, cases, Params::None, &y));
        Function {
            constvars: vec![],
            invars,
            eqns,
            outvars: vec![y.into()],
        }
    }

    fn inputs(f: &Function, rng: &mut Lcg, shape: &[usize]) -> Vec<HostArray> {
        f.invars
            .iter()
            .enumerate()
            .map(|(k, v)| {
                let a = v.aval();
                let n: usize = a.shape.dims().iter().product();
                match (k, a.dtype) {
                    (1, DType::Bool) => HostArray::from_vec(
                        (0..n).map(|_| rng.next(2) == 1).collect::<Vec<_>>(),
                        a.shape.clone(),
                    ),
                    (1, _) => HostArray::from_vec(
                        (0..n).map(|_| rng.next(2) as i32).collect::<Vec<_>>(),
                        a.shape.clone(),
                    ),
                    // Indices: in bounds, repeated, negative and past the end.
                    (k, _) if k >= 2 && k % 2 == 0 => {
                        let rank = a.shape.dims()[1];
                        let data: Vec<i32> = (0..n)
                            .map(|e| {
                                let d = shape[e % rank] as i64;
                                (rng.next(d + 4) - 2) as i32
                            })
                            .collect();
                        HostArray::from_vec(data, a.shape.clone())
                    }
                    _ => HostArray::from_vec(
                        (0..n).map(|_| rng.next(100) as i32 + 1).collect::<Vec<_>>(),
                        a.shape.clone(),
                    ),
                }
            })
            .collect()
    }

    /// The masked-scatter rewrite keeps the values of the function for
    /// out-of-bounds indices in both modes, windows partly out of bounds,
    /// repeated indices, integer predicates, either side of the select, and
    /// chains of scatters.
    #[test]
    fn masked_scatters_keep_values() {
        let mut rng = Lcg(7);
        let mut rewritten = 0;
        for shape in [vec![6], vec![4, 5]] {
            for window in [1, 2, 3] {
                for mode in [GatherScatterMode::FillOrDrop, GatherScatterMode::Clip] {
                    for pred in [DType::Bool, DType::I32] {
                        for chain in [1, 2] {
                            for on_true in [true, false] {
                                let f = masked(&shape, window, 5, chain, mode, pred, on_true);
                                let g = super::mask_scatters(&f);
                                if g.eqns.iter().any(|e| e.prim.name() == "gather") {
                                    rewritten += 1;
                                }
                                for _ in 0..20 {
                                    let args = inputs(&f, &mut rng, &shape);
                                    let a = ruxla_interp::eval(&f, &args).unwrap();
                                    let b = ruxla_interp::eval(&g, &args).unwrap();
                                    assert_eq!(
                                        a[0].to_bytes(),
                                        b[0].to_bytes(),
                                        "shape {shape:?}, window {window}, {mode:?}, {pred:?}, chain {chain}, on_true {on_true}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        // Every case is rewritten (the test exercises the rewrite).
        assert_eq!(rewritten, 2 * 3 * 2 * 2 * 2 * 2);
    }
}
