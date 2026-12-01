//! Lowering of the ruxla IR to StableHLO.
//!
//! [`lower`] turns a [`Function`] into a StableHLO module in the MLIR text
//! format, with the function as the public `@main`. Each primitive emits its
//! own operations through [`LowerCx`]; this crate provides the context,
//! assigns SSA names, emits constants, and places nested functions (such as
//! the bodies of `jit`) in the same module.
//!
//! The text is consumed in two places: the PJRT runtime compiles it with
//! XLA, and the Python package embeds it in the modules JAX compiles. The
//! [`link`] module merges modules exported from JAX into ruxla's modules.
//!
//! # Examples
//!
//! ```
//! use ruxla_ir::{AVal, Atom, DType, Eqn, Function, Params, Var};
//!
//! let x = Var::new(AVal::new([2], DType::F32));
//! let y = Var::new(AVal::new([2], DType::F32));
//! let eqn = Eqn {
//!     prim: ruxla_prims::MUL,
//!     inputs: vec![Atom::Var(x.clone()), Atom::Var(x.clone())],
//!     params: Params::None,
//!     outputs: vec![y.clone()],
//!     loc: None,
//! };
//! let f = Function { invars: vec![x], eqns: vec![eqn], outvars: vec![y.into()], ..Function::default() };
//! let module = ruxla_stablehlo::lower(&f, ruxla_ir::lowering::Target::Pjrt).unwrap();
//! assert!(module.contains("func.func public @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>)"));
//! assert!(module.contains("\"stablehlo.multiply\"(%arg0, %arg0)"));
//! ```

pub mod link;

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use ruxla_ir::lowering::{HloValue, LowerCx, Platform, Region, Target, dense_attr, tensor_type};
use ruxla_ir::{AVal, Atom, Function, HostArray, Result};

/// Lowers a function to a StableHLO module whose public `@main` is the
/// function, for the given target.
///
/// # Errors
///
/// Returns an error if a primitive cannot be lowered.
pub fn lower(f: &Function, target: Target) -> Result<String> {
    lower_with(
        f,
        &LowerOptions {
            target,
            ..LowerOptions::default()
        },
    )
}

/// How [`lower_with`] lowers a function.
#[derive(Clone, Debug, Default)]
pub struct LowerOptions {
    /// Where the StableHLO will be compiled.
    pub target: Target,
    /// The kind of device it is compiled for.
    pub platform: Platform,
    /// The inputs given to the program for reuse as outputs, as JAX's
    /// `donate_argnums` does: an input is aliased with the first unused
    /// output of the same type (`tf.aliasing_output`), or else marked as a
    /// buffer donor (`jax.buffer_donor`). Empty donates nothing.
    pub donated: Vec<bool>,
}

/// [`lower`] with options (the platform and donated inputs).
///
/// # Errors
///
/// Returns an error if a primitive cannot be lowered.
pub fn lower_with(f: &Function, options: &LowerOptions) -> Result<String> {
    let (target, donated) = (options.target, &options.donated[..]);
    let mut main_arg_attrs = vec![String::new(); f.invars.len()];
    let outs = f.out_avals();
    let mut used = vec![false; outs.len()];
    for (i, v) in f.invars.iter().enumerate() {
        if !donated.get(i).copied().unwrap_or(false) {
            continue;
        }
        let aval = v.aval();
        main_arg_attrs[i] = match (0..outs.len()).find(|&j| !used[j] && outs[j] == *aval) {
            Some(j) => {
                used[j] = true;
                format!(" {{tf.aliasing_output = {j} : i32}}")
            }
            None => String::from(" {jax.buffer_donor = true}"),
        };
    }
    let mut module = ModuleState {
        target,
        functions: Vec::new(),
        symbols: HashSet::new(),
        lowered: HashMap::new(),
        imports: Vec::new(),
        main_arg_attrs,
        platform: options.platform,
    };
    module.symbols.insert(String::from("main"));
    module.lower_function(f, "main", true)?;
    if !module.imports.is_empty() {
        let imports: Vec<link::Imported> = module.imports.into_iter().map(|(_, i, _)| i).collect();
        return Ok(link::link(&module.functions.concat(), &imports));
    }
    let mut out = String::from("module @ruxla {\n");
    for func in &module.functions {
        out.push_str(func);
    }
    out.push_str("}\n");
    Ok(out)
}

/// The functions of the module being built.
struct ModuleState {
    target: Target,
    /// Function definitions, in the order they were finished.
    functions: Vec<String>,
    /// Symbol names in use.
    symbols: HashSet<String>,
    /// Functions already lowered, by address, so that a function called from
    /// several places is emitted once.
    lowered: HashMap<usize, String>,
    /// Imported modules: the text, the renamed functions, and the symbol of
    /// their `main`.
    imports: Vec<(String, link::Imported, String)>,
    /// The attributes of the parameters of `main` (donation).
    main_arg_attrs: Vec<String>,
    /// The kind of device the module is compiled for.
    platform: Platform,
}

impl ModuleState {
    /// Returns a fresh symbol name based on `hint`.
    fn fresh_symbol(&mut self, hint: &str) -> String {
        let base: String = hint
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect::<String>()
            .trim_matches('_')
            .to_string();
        let base = if base.is_empty() {
            String::from("fn")
        } else {
            base
        };
        let mut name = base.clone();
        let mut i = 1;
        while !self.symbols.insert(name.clone()) {
            name = format!("{base}_{i}");
            i += 1;
        }
        name
    }

    fn lower_function(&mut self, f: &Function, symbol: &str, public: bool) -> Result<()> {
        let mut emitter = FnEmitter {
            module: self,
            body: String::new(),
            indent: 2,
            next_value: 0,
        };
        let mut env: HashMap<u64, HloValue> = HashMap::new();

        let params: Vec<String> = f
            .invars
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let value = HloValue {
                    name: format!("%arg{i}"),
                    aval: v.aval().clone(),
                };
                let attrs = if public && symbol == "main" {
                    emitter
                        .module
                        .main_arg_attrs
                        .get(i)
                        .cloned()
                        .unwrap_or_default()
                } else {
                    String::new()
                };
                let param = format!("{}: {}{attrs}", value.name, tensor_type(&value.aval));
                env.insert(v.id(), value);
                param
            })
            .collect();
        for (v, value) in &f.constvars {
            let c = emitter.constant(value);
            env.insert(v.id(), c);
        }

        for eqn in &f.eqns {
            let inputs: Vec<HloValue> = eqn
                .inputs
                .iter()
                .map(|a| emitter.atom(&env, a))
                .collect::<Result<_>>()?;
            let out_avals: Vec<AVal> = eqn.outputs.iter().map(|v| v.aval().clone()).collect();
            let outputs = eqn
                .prim
                .lower(&mut emitter, &inputs, &eqn.params, &out_avals)?;
            for (v, value) in eqn.outputs.iter().zip(outputs) {
                env.insert(v.id(), value);
            }
        }

        let results: Vec<HloValue> = f
            .outvars
            .iter()
            .map(|a| emitter.atom(&env, a))
            .collect::<Result<_>>()?;
        let names: Vec<&str> = results.iter().map(|r| r.name.as_str()).collect();
        let types: Vec<String> = results.iter().map(|r| tensor_type(&r.aval)).collect();
        let _ = writeln!(
            emitter.body,
            "    \"func.return\"({}) : ({}) -> ()",
            names.join(", "),
            types.join(", ")
        );
        let body = emitter.body;

        let visibility = if public { "public" } else { "private" };
        let mut text = format!(
            "  func.func {visibility} @{symbol}({}) -> ({}) {{\n",
            params.join(", "),
            types.join(", ")
        );
        text.push_str(&body);
        text.push_str("  }\n");
        self.functions.push(text);
        Ok(())
    }
}

/// Emits the operations of one function.
struct FnEmitter<'m> {
    module: &'m mut ModuleState,
    body: String,
    /// The indentation of the current block, in units of two spaces.
    indent: usize,
    next_value: usize,
}

impl FnEmitter<'_> {
    fn fresh(&mut self) -> String {
        let name = format!("%{}", self.next_value);
        self.next_value += 1;
        name
    }

    fn line(&mut self, text: &str) {
        let _ = writeln!(self.body, "{:width$}{text}", "", width = self.indent * 2);
    }

    fn atom(&mut self, env: &HashMap<u64, HloValue>, atom: &Atom) -> Result<HloValue> {
        match atom {
            Atom::Var(v) => env
                .get(&v.id())
                .cloned()
                .ok_or_else(|| ruxla_ir::Error::Malformed(format!("{v:?} is not defined"))),
            Atom::Lit(l) => Ok(self.constant(l.value())),
        }
    }

    /// Names the results of an operation and returns the left-hand side.
    fn results(&mut self, results: &[AVal]) -> (String, Vec<HloValue>) {
        match results.len() {
            0 => (String::new(), Vec::new()),
            1 => {
                let name = self.fresh();
                (
                    format!("{name} = "),
                    vec![HloValue {
                        name,
                        aval: results[0].clone(),
                    }],
                )
            }
            n => {
                let name = self.fresh();
                let values = results
                    .iter()
                    .enumerate()
                    .map(|(i, aval)| HloValue {
                        name: format!("{name}#{i}"),
                        aval: aval.clone(),
                    })
                    .collect();
                (format!("{name}:{n} = "), values)
            }
        }
    }
}

/// Formats the operands and the function type of an operation.
fn signature(operands: &[HloValue], results: &[AVal]) -> (String, String) {
    let names: Vec<&str> = operands.iter().map(|o| o.name.as_str()).collect();
    let in_types: Vec<String> = operands.iter().map(|o| tensor_type(&o.aval)).collect();
    let out_types: Vec<String> = results.iter().map(tensor_type).collect();
    let out = if out_types.len() == 1 {
        out_types[0].clone()
    } else {
        format!("({})", out_types.join(", "))
    };
    (
        names.join(", "),
        format!("({}) -> {out}", in_types.join(", ")),
    )
}

fn attribute_dict(attributes: &str) -> String {
    if attributes.is_empty() {
        String::new()
    } else {
        format!(" {{{attributes}}}")
    }
}

impl LowerCx for FnEmitter<'_> {
    fn platform(&self) -> Platform {
        self.module.platform
    }
    fn target(&self) -> Target {
        self.module.target
    }

    fn op(
        &mut self,
        name: &str,
        operands: &[HloValue],
        attributes: &str,
        results: &[AVal],
    ) -> Vec<HloValue> {
        let (lhs, values) = self.results(results);
        let (args, ty) = signature(operands, results);
        let line = format!(
            "{lhs}\"{name}\"({args}){} : {ty}",
            attribute_dict(attributes)
        );
        self.line(&line);
        values
    }

    fn op_with_regions(
        &mut self,
        name: &str,
        operands: &[HloValue],
        attributes: &str,
        regions: &mut [Region<'_>],
        results: &[AVal],
    ) -> Result<Vec<HloValue>> {
        // Emit each region into its own buffer, then the operation around them.
        let saved = std::mem::take(&mut self.body);
        let saved_indent = self.indent;
        let mut region_texts = Vec::new();
        for region in regions.iter_mut() {
            self.indent = saved_indent + 1;
            let args: Vec<HloValue> = region
                .args
                .iter()
                .map(|aval| HloValue {
                    name: self.fresh(),
                    aval: aval.clone(),
                })
                .collect();
            let header: Vec<String> = args
                .iter()
                .map(|a| format!("{}: {}", a.name, tensor_type(&a.aval)))
                .collect();
            if !header.is_empty() {
                let _ = writeln!(
                    self.body,
                    "{:width$}^bb0({}):",
                    "",
                    header.join(", "),
                    width = saved_indent * 2
                );
            }
            let returned = (region.body)(self, &args)?;
            let names: Vec<&str> = returned.iter().map(|r| r.name.as_str()).collect();
            let types: Vec<String> = returned.iter().map(|r| tensor_type(&r.aval)).collect();
            let ret = format!(
                "\"stablehlo.return\"({}) : ({}) -> ()",
                names.join(", "),
                types.join(", ")
            );
            self.line(&ret);
            region_texts.push(std::mem::take(&mut self.body));
        }
        self.body = saved;
        self.indent = saved_indent;

        let (lhs, values) = self.results(results);
        let (args, ty) = signature(operands, results);
        let pad = " ".repeat(saved_indent * 2);
        let regions_text: Vec<String> = region_texts
            .iter()
            .map(|body| format!("{{\n{body}{pad}}}"))
            .collect();
        let line = format!(
            "{lhs}\"{name}\"({args}) ({}){} : {ty}",
            regions_text.join(", "),
            attribute_dict(attributes)
        );
        self.line(&line);
        Ok(values)
    }

    fn constant(&mut self, value: &HostArray) -> HloValue {
        let aval = AVal::new(value.shape().clone(), value.dtype());
        let attrs = format!("value = {}", dense_attr(value));
        self.op(
            "stablehlo.constant",
            &[],
            &attrs,
            std::slice::from_ref(&aval),
        )
        .pop()
        .expect("one result")
    }

    fn import(&mut self, module: &str, name_hint: &str) -> Result<String> {
        if let Some((_, _, symbol)) = self.module.imports.iter().find(|(m, _, _)| m == module) {
            return Ok(symbol.clone());
        }
        let prefix = self.module.fresh_symbol(name_hint);
        let imported = link::import(module, &prefix)
            .map_err(|e| ruxla_ir::Error::Malformed(format!("cannot import `{name_hint}`: {e}")))?;
        let symbol = imported
            .symbol("main")
            .ok_or_else(|| ruxla_ir::Error::Malformed(format!("`{name_hint}` has no `main`")))?
            .to_string();
        self.module.symbols.insert(symbol.clone());
        self.module
            .imports
            .push((module.to_string(), imported, symbol.clone()));
        Ok(symbol)
    }

    fn function(&mut self, f: &Function, name_hint: &str) -> Result<String> {
        let key = std::ptr::from_ref(f).addr();
        if let Some(symbol) = self.module.lowered.get(&key) {
            return Ok(symbol.clone());
        }
        let symbol = self.module.fresh_symbol(name_hint);
        self.module.lower_function(f, &symbol, false)?;
        self.module.lowered.insert(key, symbol.clone());
        Ok(symbol)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn donated_inputs_alias_outputs_of_the_same_type() {
        use ruxla_ir::{AVal, Atom, DType, Var};
        let x = Var::new(AVal::new([3], DType::F32));
        let y = Var::new(AVal::scalar(DType::I32));
        let f = Function {
            invars: vec![x.clone(), y],
            outvars: vec![Atom::Var(x)],
            ..Function::default()
        };
        let options = LowerOptions {
            target: Target::Pjrt,
            donated: vec![true, true],
            ..LowerOptions::default()
        };
        let text = lower_with(&f, &options).unwrap();
        assert!(
            text.contains("%arg0: tensor<3xf32> {tf.aliasing_output = 0 : i32}"),
            "{text}"
        );
        assert!(
            text.contains("%arg1: tensor<i32> {jax.buffer_donor = true}"),
            "{text}"
        );
        let plain = lower(&f, Target::Pjrt).unwrap();
        assert!(
            !plain.contains("aliasing") && !plain.contains("donor"),
            "{plain}"
        );
    }

    use super::*;

    #[test]
    fn symbols_are_sanitized_and_unique() {
        let mut m = ModuleState {
            target: Target::Pjrt,
            functions: Vec::new(),
            symbols: HashSet::new(),
            lowered: HashMap::new(),
            imports: Vec::new(),
            main_arg_attrs: Vec::new(),
            platform: Platform::Cpu,
        };
        assert_eq!(m.fresh_symbol("<lambda>"), "lambda");
        assert_eq!(m.fresh_symbol("<lambda>"), "lambda_1");
        assert_eq!(m.fresh_symbol("!!!"), "fn");
    }
}
