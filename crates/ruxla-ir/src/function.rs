//! Functions of the IR: variables, equations, and parameters.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ruxla_kernels::DType;
use ruxla_kernels::array::{DotDims, GatherDims, GatherScatterMode, ScatterDims};
use ruxla_kernels::fft::FftType;
use ruxla_kernels::window::ConvDims;

use crate::error::{Error, Result};
use crate::host::HostArray;
use crate::primitive::Prim;
use crate::shape::{AVal, Shape};

/// Where in the user's code an equation was created.
pub type SrcLoc = &'static std::panic::Location<'static>;

/// A variable: a unique id and an abstract value.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Var {
    id: u64,
    aval: AVal,
}

impl Var {
    /// Creates a variable with a fresh id.
    pub fn new(aval: AVal) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            aval,
        }
    }

    /// Returns the id.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Returns the abstract value.
    pub fn aval(&self) -> &AVal {
        &self.aval
    }
}

/// A scalar constant used directly as an operand.
#[derive(Clone, PartialEq, Debug)]
pub struct Literal(HostArray);

impl Literal {
    /// Creates a literal.
    ///
    /// # Panics
    ///
    /// Panics if `value` is not a scalar.
    #[track_caller]
    pub fn new(value: HostArray) -> Self {
        assert_eq!(value.shape().rank(), 0, "literals must be scalars");
        Self(value)
    }

    /// Returns the value.
    pub fn value(&self) -> &HostArray {
        &self.0
    }
}

/// An operand: a variable or a literal.
#[derive(Clone, PartialEq, Debug)]
pub enum Atom {
    /// A variable.
    Var(Var),
    /// A literal.
    Lit(Literal),
}

impl Atom {
    /// Returns the abstract value.
    pub fn aval(&self) -> AVal {
        match self {
            Atom::Var(v) => v.aval().clone(),
            Atom::Lit(l) => l.value().aval(),
        }
    }
}

impl From<Var> for Atom {
    fn from(v: Var) -> Self {
        Atom::Var(v)
    }
}

/// The precision of matrix multiplication on accelerators.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Precision {
    /// The backend's default (TensorFloat-32 for `f32` on recent GPUs).
    #[default]
    Default,
    /// Higher than the default.
    High,
    /// Full precision of the operand type.
    Highest,
}

/// How `round` rounds halfway cases.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum RoundingMethod {
    /// Away from zero (`lax.round`'s default).
    #[default]
    AwayFromZero,
    /// To even (`jnp.round`).
    ToNearestEven,
}

/// The algorithm of `eigh` (JAX's `EighImplementation`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum EighImplementation {
    /// The QR algorithm on the tridiagonal form (LAPACK's).
    Qr,
    /// Cyclic Jacobi rotations.
    Jacobi,
    /// The spectral divide and conquer by the polar decomposition (JAX on
    /// TPU; ruxla uses the QR algorithm).
    Qdwh,
}

impl EighImplementation {
    /// JAX's name of the variant (`JACOBI`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Qr => "QR",
            Self::Jacobi => "JACOBI",
            Self::Qdwh => "QDWH",
        }
    }

    /// The variant of JAX's name.
    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Qr, Self::Jacobi, Self::Qdwh]
            .into_iter()
            .find(|v| v.name() == name)
    }
}

/// The algorithm of `svd` (JAX's `SvdAlgorithm`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SvdAlgorithm {
    /// The platform's default.
    Default,
    /// The QR algorithm on the bidiagonal form.
    Qr,
    /// One-sided Jacobi rotations.
    Jacobi,
    /// By the polar decomposition (JAX on GPU; ruxla uses the QR
    /// algorithm natively).
    Polar,
    /// Divide and conquer (LAPACK's `gesdd`; ruxla uses the QR algorithm
    /// natively).
    DivideAndConquer,
}

impl SvdAlgorithm {
    /// JAX's name of the variant (`QR`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Default => "DEFAULT",
            Self::Qr => "QR",
            Self::Jacobi => "JACOBI",
            Self::Polar => "POLAR",
            Self::DivideAndConquer => "DIVIDE_AND_CONQUER",
        }
    }

    /// The variant of JAX's name.
    pub fn from_name(name: &str) -> Option<Self> {
        [
            Self::Default,
            Self::Qr,
            Self::Jacobi,
            Self::Polar,
            Self::DivideAndConquer,
        ]
        .into_iter()
        .find(|v| v.name() == name)
    }
}

/// The comparison that `select_and_scatter_add` and `select_and_gather_add`
/// select elements with (JAX's `select_prim`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SelectPrim {
    /// `ge`: the maximum (for `reduce_window_max`).
    Ge,
    /// `le`: the minimum (for `reduce_window_min`).
    Le,
}

/// The parameters of an equation, one variant per family of primitives.
#[derive(Clone, PartialEq, Debug)]
#[non_exhaustive]
pub enum Params {
    /// No parameters.
    None,
    /// `convert_element_type` and `bitcast_convert_type`.
    Convert {
        /// The type to convert to.
        new_dtype: DType,
    },
    /// `round`.
    Round {
        /// How halfway cases are rounded.
        method: RoundingMethod,
    },
    /// `integer_pow`.
    IntegerPow {
        /// The exponent.
        y: i32,
    },
    /// `broadcast_in_dim`.
    BroadcastInDim {
        /// The shape of the result.
        shape: Shape,
        /// For each operand dimension, the result dimension it becomes.
        broadcast_dimensions: Vec<usize>,
    },
    /// `reshape`.
    Reshape {
        /// The shape of the result.
        new_sizes: Shape,
    },
    /// `transpose`.
    Transpose {
        /// The operand dimension of each result dimension.
        permutation: Vec<usize>,
    },
    /// `reduce_sum`, `reduce_max`, `reduce_min`.
    Reduce {
        /// The dimensions to reduce.
        axes: Vec<usize>,
    },
    /// `argmax`, `argmin`.
    ArgMinMax {
        /// The dimension to reduce.
        axis: usize,
        /// The type of the indices.
        index_dtype: DType,
    },
    /// `dot_general`.
    DotGeneral {
        /// The contracting and batch dimensions.
        dimension_numbers: DotDims,
        /// The precision on accelerators.
        precision: Precision,
        /// The type of the result, if it differs from the operands.
        preferred_element_type: Option<DType>,
    },
    /// `conv_general_dilated`.
    ConvGeneralDilated {
        /// The step between windows in each spatial dimension.
        window_strides: Vec<usize>,
        /// `(low, high)` padding of each spatial dimension of the (dilated)
        /// input; negative padding removes elements.
        padding: Vec<(i64, i64)>,
        /// The dilation of each spatial dimension of the input.
        lhs_dilation: Vec<usize>,
        /// The dilation of each spatial dimension of the kernel.
        rhs_dilation: Vec<usize>,
        /// The layout of the operands and the result.
        dimension_numbers: ConvDims,
        /// The number of groups of input and output features.
        feature_group_count: usize,
        /// The number of groups of the batch (as output feature groups).
        batch_group_count: usize,
        /// The precision on accelerators.
        precision: Precision,
        /// The type of the result, if it differs from the operands.
        preferred_element_type: Option<DType>,
    },
    /// `reduce_window_sum`, `reduce_window_max`, `reduce_window_min`.
    ReduceWindow {
        /// The size of the window in each dimension.
        window_dimensions: Vec<usize>,
        /// The step between windows in each dimension.
        window_strides: Vec<usize>,
        /// `(low, high)` padding of each dimension of the (dilated) operand.
        padding: Vec<(i64, i64)>,
        /// The dilation of the operand.
        base_dilation: Vec<usize>,
        /// The dilation of the window.
        window_dilation: Vec<usize>,
    },
    /// `select_and_scatter_add`.
    SelectAndScatterAdd {
        /// How elements are selected in each window.
        select_prim: SelectPrim,
        /// The size of the window in each dimension.
        window_dimensions: Vec<usize>,
        /// The step between windows in each dimension.
        window_strides: Vec<usize>,
        /// `(low, high)` padding of each dimension of the operand.
        padding: Vec<(i64, i64)>,
    },
    /// `select_and_gather_add`.
    SelectAndGatherAdd {
        /// How elements are selected in each window.
        select_prim: SelectPrim,
        /// The size of the window in each dimension.
        window_dimensions: Vec<usize>,
        /// The step between windows in each dimension.
        window_strides: Vec<usize>,
        /// `(low, high)` padding of each dimension of the (dilated) operand.
        padding: Vec<(i64, i64)>,
        /// The dilation of the operand.
        base_dilation: Vec<usize>,
        /// The dilation of the window.
        window_dilation: Vec<usize>,
    },
    /// `iota`.
    Iota {
        /// The type of the result.
        dtype: DType,
        /// The shape of the result.
        shape: Shape,
        /// The dimension along which values increase.
        dimension: usize,
    },
    /// `slice`.
    Slice {
        /// The first index of each dimension.
        start_indices: Vec<usize>,
        /// One past the last index of each dimension.
        limit_indices: Vec<usize>,
        /// The step of each dimension.
        strides: Vec<usize>,
    },
    /// `dynamic_slice`.
    DynamicSlice {
        /// The size of the slice in each dimension.
        slice_sizes: Vec<usize>,
    },
    /// `concatenate`.
    Concatenate {
        /// The dimension to join along.
        dimension: usize,
    },
    /// `pad`.
    Pad {
        /// `(low, high, interior)` padding of each dimension.
        padding_config: Vec<(i64, i64, usize)>,
    },
    /// `rev`.
    Rev {
        /// The dimensions to reverse.
        dimensions: Vec<usize>,
    },
    /// `sort`.
    Sort {
        /// The dimension to sort along.
        dimension: usize,
        /// Whether equal keys keep their order.
        is_stable: bool,
        /// The number of leading operands that are keys, compared
        /// lexicographically.
        num_keys: usize,
    },
    /// `cumsum`, `cumprod`, `cummax`, `cummin`, and `cumlogsumexp`.
    Cumulative {
        /// The dimension to accumulate along.
        axis: usize,
        /// Whether to accumulate from the end.
        reverse: bool,
    },
    /// `fft`.
    Fft {
        /// The kind of transform.
        fft_type: FftType,
        /// The lengths of the transformed (trailing) axes of the result
        /// (of the operand, except the last for `Irfft`).
        fft_lengths: Vec<usize>,
    },
    /// `top_k`.
    TopK {
        /// The number of largest elements to return.
        k: usize,
        /// The dimension to search along.
        axis: usize,
        /// Whether equal elements keep their order.
        is_stable: bool,
    },
    /// `triangular_solve`.
    TriangularSolve {
        /// Solve `op(a) x = b` if true, `x op(a) = b` if false.
        left_side: bool,
        /// Use the lower triangle of `a` if true, the upper if false.
        lower: bool,
        /// `op(a)` transposes `a`.
        transpose_a: bool,
        /// `op(a)` conjugates `a` (no effect for real numbers).
        conjugate_a: bool,
        /// The diagonal of `a` is taken to be ones (and not read).
        unit_diagonal: bool,
    },
    /// `lu_pivots_to_permutation`.
    LuPivotsToPermutation {
        /// The size of the permutation (at least the number of pivots).
        permutation_size: usize,
    },
    /// `qr`.
    Qr {
        /// `q` is square (`m x m`) if true, `m x min(m, n)` if false.
        full_matrices: bool,
        /// Column pivoting (not supported yet; always false).
        pivoting: bool,
    },
    /// `eigh`.
    Eigh {
        /// Read the lower triangle of the operand if true, the upper if
        /// false.
        lower: bool,
        /// Whether the eigenvalues must be sorted in ascending order (they
        /// always are).
        sort_eigenvalues: bool,
        /// The range `[start, end)` of the (ascending) eigenvalues and
        /// their eigenvectors that are returned (all if `None`).
        subset_by_index: Option<(usize, usize)>,
        /// The algorithm (the platform's default if `None`).
        algorithm: Option<EighImplementation>,
    },
    /// `schur`: the Schur decomposition.
    Schur {
        /// Whether the Schur vectors are computed.
        compute_schur_vectors: bool,
    },
    /// `ormqr`: the product with `Q` of Householder reflectors.
    Ormqr {
        /// `Q c` if true, `c Q` if false.
        left: bool,
        /// `Q^H` in place of `Q`.
        transpose: bool,
    },
    /// `symmetric_product`: `alpha a a^T + beta c`.
    SymmetricProduct {
        /// The factor of `a a^T`.
        alpha: f64,
        /// The factor of `c`.
        beta: f64,
    },
    /// `tridiagonal`: the reduction of Hermitian matrices to tridiagonal
    /// form.
    Tridiagonal {
        /// Whether the lower triangle is read (otherwise the upper one).
        lower: bool,
    },
    /// `host_callback`: a Rust function on host arrays.
    HostCallback {
        /// The function.
        callback: crate::callback::HostCallback,
        /// The types of the results.
        outputs: Vec<AVal>,
    },
    /// `tridiagonal_solve`: the solution of tridiagonal systems.
    TridiagonalSolve {
        /// Whether tiny pivots are perturbed so that numerically singular
        /// systems give finite solutions.
        perturb_singular: bool,
    },
    /// `eig`: the eigendecomposition of general matrices.
    Eig {
        /// Whether the left eigenvectors are computed.
        compute_left_eigenvectors: bool,
        /// Whether the right eigenvectors are computed.
        compute_right_eigenvectors: bool,
        /// Whether the eigenvectors are differentiable (JAX's opt-in: the
        /// derivatives hold for distinct eigenvalues only).
        enable_eigvec_derivs: bool,
    },
    /// `svd`.
    Svd {
        /// `u` and `vt` are square if true, `m x k` and `k x n` if false.
        full_matrices: bool,
        /// Whether `u` and `vt` are computed (otherwise only the singular
        /// values are returned).
        compute_uv: bool,
        /// The range `[start, end)` of the (descending) singular values and
        /// their vectors that are returned (all if `None`).
        subset_by_index: Option<(usize, usize)>,
        /// The algorithm (the platform's default if `None`).
        algorithm: Option<SvdAlgorithm>,
    },
    /// `gather`.
    Gather {
        /// How indices and slices map to the result.
        dimension_numbers: GatherDims,
        /// The size of the slice in each operand dimension.
        slice_sizes: Vec<usize>,
        /// How out-of-bounds indices are treated.
        mode: GatherScatterMode,
        /// Whether the indices are sorted (a hint).
        indices_are_sorted: bool,
        /// Whether the indices are unique (a hint).
        unique_indices: bool,
    },
    /// The scatter family.
    Scatter {
        /// How indices and updates map to the operand.
        dimension_numbers: ScatterDims,
        /// How out-of-bounds indices are treated.
        mode: GatherScatterMode,
        /// Whether the indices are sorted (a hint).
        indices_are_sorted: bool,
        /// Whether the indices are unique (a hint).
        unique_indices: bool,
    },
    /// `cond`: calls the branch chosen by an index.
    Cond {
        /// The branches, which take and return the same types.
        branches: Vec<Arc<Function>>,
    },
    /// `while`: repeats the body while the predicate holds.
    While {
        /// Takes `cond_nconsts` constants and the carry; returns a bool.
        cond: Arc<Function>,
        /// Takes `body_nconsts` constants and the carry; returns the carry.
        body: Arc<Function>,
        /// The number of constants of the predicate.
        cond_nconsts: usize,
        /// The number of constants of the body.
        body_nconsts: usize,
    },
    /// `scan`: a loop over the leading dimension of some inputs.
    Scan {
        /// Takes constants, the carry, and slices of the scanned inputs;
        /// returns the carry and slices of the outputs.
        body: Arc<Function>,
        /// The number of iterations.
        length: usize,
        /// Whether to iterate from the end.
        reverse: bool,
        /// The number of constants.
        num_consts: usize,
        /// The number of carried values.
        num_carry: usize,
    },
    /// `jit`: a call to a function compiled as a unit.
    Jit {
        /// The name, for display.
        name: String,
        /// The function.
        body: Arc<Function>,
    },
    /// `custom_jvp_call`: a function with a JVP rule written by the user
    /// (`jax.custom_jvp`).
    CustomJvp {
        /// Takes the constants and the arguments; returns the outputs.
        call: Arc<Function>,
        /// Takes the constants, the arguments, and a tangent for each
        /// argument; returns the outputs and a tangent for each output.
        jvp: Arc<Function>,
        /// The number of constants (values the function captured, which are
        /// not differentiated).
        num_consts: usize,
    },
    /// `custom_vjp_call`: a function with a VJP rule written by the user
    /// (`jax.custom_vjp`).
    CustomVjp {
        /// Takes the constants and the arguments; returns the outputs.
        call: Arc<Function>,
        /// Takes the constants and the arguments; returns the outputs and
        /// the residuals.
        fwd: Arc<Function>,
        /// Takes the residuals and a cotangent for each output; returns a
        /// cotangent for each argument.
        bwd: Arc<Function>,
        /// The number of constants (not differentiated).
        num_consts: usize,
    },
    /// `custom_lin`: the linear part of a `custom_vjp_call` in forward mode,
    /// which only reverse mode can use (it is transposed into `bwd`).
    CustomLin {
        /// The backward function of the `custom_vjp_call`.
        bwd: Arc<Function>,
        /// The number of residuals (the first inputs).
        num_res: usize,
    },
    /// `checkpoint`: a function whose intermediate values are recomputed in
    /// reverse mode instead of stored (`jax.checkpoint`).
    Checkpoint {
        /// The function.
        body: Arc<Function>,
    },
    /// `extern_call`: a call to the public `main` of a StableHLO module
    /// written by another program (such as `jax.export`), which XLA links
    /// with the caller.
    Extern {
        /// The name, for display and for the symbols of the linked module.
        name: String,
        /// The module, in the MLIR text format.
        module: Arc<str>,
        /// The types of the inputs of `main`.
        inputs: Vec<AVal>,
        /// The types of the outputs of `main`.
        outputs: Vec<AVal>,
    },
}

impl Params {
    /// Returns the functions nested in the parameters.
    pub fn functions(&self) -> Vec<&Function> {
        match self {
            Params::Jit { body, .. } | Params::Scan { body, .. } => vec![body],
            Params::Cond { branches } => branches.iter().map(AsRef::as_ref).collect(),
            Params::While { cond, body, .. } => vec![cond, body],
            Params::CustomJvp { call, jvp, .. } => vec![call, jvp],
            Params::CustomVjp { call, fwd, bwd, .. } => vec![call, fwd, bwd],
            Params::CustomLin { bwd, .. } => vec![bwd],
            Params::Checkpoint { body } => vec![body],
            _ => Vec::new(),
        }
    }
}

/// An equation: applies a primitive to operands and defines variables.
#[derive(Clone, PartialEq, Debug)]
pub struct Eqn {
    /// The primitive.
    pub prim: Prim,
    /// The operands.
    pub inputs: Vec<Atom>,
    /// The parameters.
    pub params: Params,
    /// The variables defined by the equation.
    pub outputs: Vec<Var>,
    /// Where the equation was created, if known.
    pub loc: Option<SrcLoc>,
}

/// A function of the IR (a closed jaxpr).
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Function {
    /// Variables bound to constant arrays.
    pub constvars: Vec<(Var, HostArray)>,
    /// The inputs.
    pub invars: Vec<Var>,
    /// The equations, in order of evaluation.
    pub eqns: Vec<Eqn>,
    /// The outputs.
    pub outvars: Vec<Atom>,
}

impl Function {
    /// Returns the abstract values of the inputs.
    pub fn in_avals(&self) -> Vec<AVal> {
        self.invars.iter().map(|v| v.aval().clone()).collect()
    }

    /// Returns the abstract values of the outputs.
    pub fn out_avals(&self) -> Vec<AVal> {
        self.outvars.iter().map(Atom::aval).collect()
    }

    /// Checks that the function is well formed and well typed: every
    /// variable is defined once before it is used, and the outputs of every
    /// equation match the abstract evaluation of its primitive (recursively).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Malformed`] describing the first problem.
    pub fn check(&self) -> Result<()> {
        let mut defined = HashSet::new();
        for (v, value) in &self.constvars {
            if value.aval() != *v.aval() {
                return Err(Error::Malformed(format!(
                    "constant {:?} bound to {v:?}",
                    value.aval()
                )));
            }
            if !defined.insert(v.id()) {
                return Err(Error::Malformed(format!("{v:?} is defined twice")));
            }
        }
        for v in &self.invars {
            if !defined.insert(v.id()) {
                return Err(Error::Malformed(format!("{v:?} is defined twice")));
            }
        }
        for (i, eqn) in self.eqns.iter().enumerate() {
            let context = |m: String| Error::Malformed(format!("equation {i} ({}): {m}", eqn.prim));
            for a in &eqn.inputs {
                if let Atom::Var(v) = a
                    && !defined.contains(&v.id())
                {
                    return Err(context(format!("{v:?} is used before it is defined")));
                }
            }
            let in_avals: Vec<AVal> = eqn.inputs.iter().map(Atom::aval).collect();
            let out = eqn
                .prim
                .abstract_eval(&in_avals, &eqn.params)
                .map_err(|e| context(e.to_string()))?;
            let actual: Vec<AVal> = eqn.outputs.iter().map(|v| v.aval().clone()).collect();
            if out != actual {
                return Err(context(format!(
                    "outputs are {actual:?}, but abstract evaluation gives {out:?}"
                )));
            }
            for f in eqn.params.functions() {
                f.check().map_err(|e| context(e.to_string()))?;
            }
            for v in &eqn.outputs {
                if !defined.insert(v.id()) {
                    return Err(context(format!("{v:?} is defined twice")));
                }
            }
        }
        for a in &self.outvars {
            if let Atom::Var(v) = a
                && !defined.contains(&v.id())
            {
                return Err(Error::Malformed(format!("output {v:?} is not defined")));
            }
        }
        Ok(())
    }
}
