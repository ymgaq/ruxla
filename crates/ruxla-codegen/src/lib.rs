//! Ahead-of-time compilation of the IR to Rust: a traced function is optimized
//! ([`opt`]) and turned into a Rust function of fixed-size arrays and scalars
//! ([`emit`]) that `rustc` compiles with the rest of the program. Generated
//! code calls [`rt`].
//!
//! # Examples
//!
//! ```
//! use ruxla_ir::{AVal, DType, Eqn, Function, Params, Var};
//!
//! let x = Var::new(AVal::new([3], DType::F32));
//! let y = Var::new(AVal::new([3], DType::F32));
//! let f = Function {
//!     invars: vec![x.clone()],
//!     eqns: vec![Eqn {
//!         prim: ruxla_prims::MUL,
//!         inputs: vec![x.clone().into(), x.into()],
//!         params: Params::None,
//!         outputs: vec![y.clone()],
//!         loc: None,
//!     }],
//!     outvars: vec![y.into()],
//!     ..Function::default()
//! };
//! let code = ruxla_codegen::compile("square", &f, &Default::default()).unwrap();
//! assert!(code.contains("pub fn square(a0: &[f32; 3]) -> ([f32; 3],)"));
//! ```

pub mod emit;
pub mod opt;
pub mod rt;

pub use emit::{
    ConstPool, Error, Input, Output, Signature, emit_function, emit_function_pooled,
    emit_function_with,
};
pub use opt::{Options, Skip, optimize};

/// Optimizes `f` and generates the Rust function `name` that computes it
/// (see [`emit_function`]).
///
/// # Errors
///
/// Returns an error if the function uses element types or operations that
/// cannot be generated.
pub fn compile(name: &str, f: &ruxla_ir::Function, options: &Options) -> Result<String, Error> {
    let g = optimize(f, options);
    emit::with_skip(options.skip, || emit_function(name, &g))
}

/// [`compile`] with the arguments and results of `sig`.
///
/// # Errors
///
/// As [`compile`] and [`emit_function_with`].
pub fn compile_with(
    name: &str,
    f: &ruxla_ir::Function,
    options: &Options,
    sig: &Signature,
) -> Result<String, Error> {
    let g = optimize(f, options);
    emit::with_skip(options.skip, || emit_function_with(name, &g, sig))
}

/// [`compile_with`] whose constant arrays go to `pool`, shared by the
/// functions of a module (see [`ConstPool`]).
///
/// # Errors
///
/// As [`compile`] and [`emit_function_with`].
pub fn compile_pooled(
    name: &str,
    f: &ruxla_ir::Function,
    options: &Options,
    sig: &Signature,
    pool: &mut ConstPool,
) -> Result<String, Error> {
    let g = optimize(f, options);
    emit::with_skip(options.skip, || emit_function_pooled(name, &g, sig, pool))
}

#[cfg(test)]
mod tests {
    use ruxla_ir::{AVal, DType, Eqn, Function, HostArray, Params, Var};

    /// Empty arrays (a constant, an input, and an element-wise result) are
    /// generated as `[T; 0]`.
    #[test]
    fn empty_arrays() {
        let c = Var::new(AVal::new([0], DType::I32));
        let x = Var::new(AVal::new([0], DType::I32));
        let y = Var::new(AVal::new([0], DType::I32));
        let f = Function {
            constvars: vec![(c.clone(), HostArray::from_vec(Vec::<i32>::new(), [0]))],
            invars: vec![x.clone()],
            eqns: vec![Eqn {
                prim: ruxla_prims::ADD,
                inputs: vec![x.into(), c.clone().into()],
                params: Params::None,
                outputs: vec![y.clone()],
                loc: None,
            }],
            outvars: vec![y.into(), c.into()],
        };
        let code = crate::compile("empty", &f, &Default::default()).unwrap();
        assert!(
            code.contains("pub fn empty(a0: &[i32; 0]) -> ([i32; 0], [i32; 0])"),
            "{code}"
        );
    }

    /// A select on a constant empty predicate (JaxMARL's MPE with no
    /// adversaries) is generated, not simplified by looking at its first
    /// element.
    #[test]
    fn select_on_empty_constant_predicate() {
        let p = Var::new(AVal::new([0], DType::Bool));
        let x = Var::new(AVal::new([0], DType::F32));
        let y = Var::new(AVal::new([0], DType::F32));
        let z = Var::new(AVal::new([0], DType::F32));
        let f = Function {
            constvars: vec![(p.clone(), HostArray::from_vec(Vec::<bool>::new(), [0]))],
            invars: vec![x.clone(), y.clone()],
            eqns: vec![Eqn {
                prim: ruxla_prims::SELECT_N,
                inputs: vec![p.into(), x.into(), y.into()],
                params: Params::None,
                outputs: vec![z.clone()],
                loc: None,
            }],
            outvars: vec![z.into()],
        };
        crate::compile("select_empty", &f, &Default::default()).unwrap();
    }

    /// A reduction over axes that are not adjacent is generated as a loop
    /// (through a table of the output elements), not evaluated by the
    /// interpreter.
    #[test]
    fn reduce_over_axes_apart() {
        let x = Var::new(AVal::new([2, 3, 2, 3], DType::I32));
        let y = Var::new(AVal::new([2, 2], DType::I32));
        let f = Function {
            constvars: Vec::new(),
            invars: vec![x.clone()],
            eqns: vec![Eqn {
                prim: ruxla_prims::REDUCE_SUM,
                inputs: vec![x.into()],
                params: Params::Reduce { axes: vec![1, 3] },
                outputs: vec![y.clone()],
                loc: None,
            }],
            outvars: vec![y.into()],
        };
        let code = crate::compile("sum13", &f, &Default::default()).unwrap();
        assert!(!code.contains("rt::eval"), "{code}");
        assert!(code.contains("for i in 0..36usize"), "{code}");
    }
}
