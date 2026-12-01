//! Lowering of the linear algebra primitives.
//!
//! StableHLO has no operations for most of linear algebra, so the
//! primitives lower to `stablehlo.custom_call`s of typed XLA FFI handlers:
//!
//! - compiled by PJRT from Rust ([`Target::Pjrt`]), to ruxla's own handlers
//!   (`ruxla_cholesky`, ...), which `ruxla-pjrt` registers with the plugin
//!   and which run the kernels of `ruxla-kernels` (row-major operands);
//! - embedded in JAX ([`Target::Jax`]), to the handlers JAX itself calls,
//!   with the same operands, layouts, and attributes as JAX's lowering:
//!   jaxlib's LAPACK handlers on CPU (`lapack_spotrf_ffi`, ...) and its
//!   cuSOLVER handlers on GPU (`cusolver_potrf_ffi`, ...).
//!
//! The custom calls are written as JAX writes them: `api_version = 1` with
//! the attributes in `mhlo.backend_config`, which XLA turns into a typed
//! FFI call.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use ruxla_ir::lowering::{HloValue, LowerCx, Platform, Target, i64_array};
use ruxla_ir::{
    AVal, Atom, DType, Function, HostArray, Literal, Params, Result, Shape, Value, Var,
};

use crate::complex::CONJ;
use crate::control::SCAN;
use crate::elementwise::{ABS, ADD, AND, CONVERT_ELEMENT_TYPE, DIV, EQ, GE, LT, MUL, SELECT_N};
use crate::indexing::{REDUCE_MAX, REDUCE_MIN, REDUCE_SUM};
use crate::structural::{
    BROADCAST_IN_DIM, CONCATENATE, DYNAMIC_SLICE, DYNAMIC_UPDATE_SLICE, IOTA, RESHAPE, SLICE,
    TRANSPOSE,
};
use crate::util::Emit;

/// Which handlers a lowering calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Abi {
    /// ruxla's handlers (`ruxla_*`), registered by `ruxla-pjrt`.
    Ruxla,
    /// jaxlib's LAPACK handlers (JAX on CPU).
    Lapack,
    /// jaxlib's cuSOLVER handlers (JAX on GPU).
    Cusolver,
}

/// The handlers to call for the target and platform of `cx`.
pub(crate) fn abi(cx: &dyn LowerCx) -> Abi {
    match (cx.target(), cx.platform()) {
        (Target::Pjrt, _) => Abi::Ruxla,
        (Target::Jax, Platform::Cpu) => Abi::Lapack,
        (Target::Jax, Platform::Gpu) => Abi::Cusolver,
    }
}

/// The name of jaxlib's LAPACK handler of a routine for a type, such as
/// `lapack_spotrf_ffi`.
pub(crate) fn lapack_target(routine: &str, dtype: DType) -> String {
    let prefix = match dtype {
        DType::F64 => "d",
        DType::C64 => "c",
        DType::C128 => "z",
        _ => "s",
    };
    format!("lapack_{prefix}{routine}_ffi")
}

/// A custom call of a typed FFI handler.
pub(crate) struct FfiCall<'a> {
    /// The name of the handler.
    pub(crate) target: &'a str,
    /// The operands.
    pub(crate) operands: &'a [HloValue],
    /// The types of the results.
    pub(crate) results: &'a [AVal],
    /// The attributes passed to the handler (the body of a dictionary, such
    /// as `uplo = 76 : ui8`).
    pub(crate) config: &'a str,
    /// Whether the operands and results of the highest rank are passed in
    /// column-major order (LAPACK's), as JAX's `_linalg_ffi_lowering` does.
    pub(crate) column_major: bool,
    /// `(operand, result)` pairs whose buffers alias.
    pub(crate) aliases: &'a [(usize, usize)],
    /// The number of trailing dimensions that are not batch dimensions (2
    /// for matrices), for JAX's `num_batch_dims` attribute; `None` leaves
    /// it out.
    pub(crate) num_non_batch_dims: Option<usize>,
}

/// The layout attribute of a type: column-major for the matrices, or
/// row-major (`minor_to_major` of `[rank - 1, ..., 0]`).
fn layout(rank: usize, column_major: bool) -> String {
    let dims: Vec<usize> = if column_major && rank >= 2 {
        [rank - 2, rank - 1]
            .into_iter()
            .chain((0..rank - 2).rev())
            .collect()
    } else {
        (0..rank).rev().collect()
    };
    match dims.as_slice() {
        [] => String::from("dense<> : tensor<0xindex>"),
        [d] => format!("dense<{d}> : tensor<1xindex>"),
        _ => {
            let items: Vec<String> = dims.iter().map(ToString::to_string).collect();
            format!(
                "dense<[{}]> : tensor<{}xindex>",
                items.join(", "),
                dims.len()
            )
        }
    }
}

/// Emits a custom call of a typed FFI handler and returns its results.
pub(crate) fn ffi_call(cx: &mut dyn LowerCx, call: &FfiCall<'_>) -> Vec<HloValue> {
    let max_rank = call
        .operands
        .iter()
        .map(|o| o.aval.shape.rank())
        .max()
        .unwrap_or(0);
    let layouts = |ranks: &mut dyn Iterator<Item = usize>| {
        let items: Vec<String> = ranks
            .map(|r| layout(r, call.column_major && r == max_rank))
            .collect();
        format!("[{}]", items.join(", "))
    };
    let mut attrs = format!(
        "api_version = 1 : i32, backend_config = \"\", call_target_name = \"{}\", \
         called_computations = [], has_side_effect = false, operand_layouts = {}",
        call.target,
        layouts(&mut call.operands.iter().map(|o| o.aval.shape.rank())),
    );
    if !call.aliases.is_empty() {
        let items: Vec<String> = call
            .aliases
            .iter()
            .map(|&(operand, result)| {
                let tuple = if call.results.len() > 1 {
                    format!("[{result}]")
                } else {
                    String::from("[]")
                };
                format!(
                    "#stablehlo.output_operand_alias<output_tuple_indices = {tuple}, \
                     operand_index = {operand}, operand_tuple_indices = []>"
                )
            })
            .collect();
        let _ = write!(attrs, ", output_operand_aliases = [{}]", items.join(", "));
    }
    let _ = write!(
        attrs,
        ", result_layouts = {}, mhlo.backend_config = {{{}}}",
        layouts(&mut call.results.iter().map(|a| a.shape.rank())),
        call.config
    );
    if let Some(non_batch) = call.num_non_batch_dims {
        let _ = write!(
            attrs,
            ", mhlo.frontend_attributes = {{num_batch_dims = \"{}\"}}",
            max_rank.saturating_sub(non_batch)
        );
    }
    cx.op("stablehlo.custom_call", call.operands, &attrs, call.results)
}

/// The abstract value of an `i32` status per batch element (LAPACK's
/// `info`).
pub(crate) fn info_aval(batch: &[usize]) -> AVal {
    AVal::new(batch.to_vec(), DType::I32)
}

/// `info == 0` (or `info >= 0` with `ge`), per batch element.
pub(crate) fn info_ok(cx: &mut dyn LowerCx, info: &HloValue, ge: bool) -> HloValue {
    let zero = cx.splat(Value::Int(0), &info.aval);
    let direction = if ge { "GE" } else { "EQ" };
    cx.op1(
        "stablehlo.compare",
        &[info.clone(), zero],
        &format!(
            "comparison_direction = #stablehlo<comparison_direction {direction}>, \
             compare_type = #stablehlo<comparison_type SIGNED>"
        ),
        &AVal::new(info.aval.shape.clone(), DType::Bool),
    )
}

/// JAX's `_replace_not_ok_with_nan`: NaNs in the batch elements of `x`
/// where `ok` (of the batch shape) is false.
pub(crate) fn replace_not_ok_with_nan(
    cx: &mut dyn LowerCx,
    ok: &HloValue,
    x: HloValue,
) -> HloValue {
    let nb = ok.aval.shape.rank();
    let rank = x.aval.shape.rank();
    let mut which_dims = ok.aval.shape.dims().to_vec();
    which_dims.extend(std::iter::repeat_n(1, rank - nb));
    let which_aval = AVal::new(which_dims, DType::Bool);
    let batch: Vec<usize> = (0..nb).collect();
    let which = cx.op1(
        "stablehlo.broadcast_in_dim",
        std::slice::from_ref(ok),
        &format!("broadcast_dimensions = {}", i64_array(&batch)),
        &which_aval,
    );
    let nan = cx.splat(Value::Float(f64::NAN), &x.aval);
    let all: Vec<usize> = (0..rank).collect();
    let which = cx.op1(
        "stablehlo.broadcast_in_dim",
        &[which],
        &format!("broadcast_dimensions = {}", i64_array(&all)),
        &AVal::new(x.aval.shape.clone(), DType::Bool),
    );
    let aval = x.aval.clone();
    cx.op1("stablehlo.select", &[which, x, nan], "", &aval)
}

/// A boolean `[rows, cols]` mask broadcast to `shape` (batch dimensions
/// first): `i + offset >= j` (JAX's `_tri` with `k = offset`, `i64`
/// indices as JAX computes them).
pub(crate) fn tri_mask(cx: &mut dyn LowerCx, shape: &Shape, offset: i64) -> HloValue {
    let rank = shape.rank();
    let (rows, cols) = (shape[rank - 2], shape[rank - 1]);
    let idx = AVal::new([rows, cols], DType::I64);
    let i = cx.op1("stablehlo.iota", &[], "iota_dimension = 0 : i64", &idx);
    let k = cx.splat(Value::Int(offset), &idx);
    let i = cx.op1("stablehlo.add", &[i, k], "", &idx);
    let j = cx.op1("stablehlo.iota", &[], "iota_dimension = 1 : i64", &idx);
    let mask_aval = AVal::new([rows, cols], DType::Bool);
    let mask = cx.op1(
        "stablehlo.compare",
        &[i, j],
        "comparison_direction = #stablehlo<comparison_direction GE>, \
         compare_type = #stablehlo<comparison_type SIGNED>",
        &mask_aval,
    );
    if rank == 2 {
        return mask;
    }
    cx.op1(
        "stablehlo.broadcast_in_dim",
        &[mask],
        &format!(
            "broadcast_dimensions = {}",
            i64_array(&[rank - 2, rank - 1])
        ),
        &AVal::new(shape.clone(), DType::Bool),
    )
}

/// JAX's `_triu(x)`: zeros below the diagonal.
pub(crate) fn triu(cx: &mut dyn LowerCx, x: HloValue) -> HloValue {
    let aval = x.aval.clone();
    let below = tri_mask(cx, &aval.shape, -1);
    let zeros = cx.splat(Value::Int(0), &aval);
    cx.op1("stablehlo.select", &[below, zeros, x], "", &aval)
}

/// An identity-like `[rows, cols]` matrix broadcast to `shape` (JAX's
/// `_eye` with `i32` indices, broadcast with `broadcast_in_dim`).
pub(crate) fn eye(cx: &mut dyn LowerCx, aval: &AVal) -> HloValue {
    let rank = aval.shape.rank();
    let (rows, cols) = (aval.shape[rank - 2], aval.shape[rank - 1]);
    let idx = AVal::new([rows, cols], DType::I32);
    let i = cx.op1("stablehlo.iota", &[], "iota_dimension = 0 : i64", &idx);
    let zero = cx.splat(Value::Int(0), &idx);
    let i = cx.op1("stablehlo.add", &[i, zero], "", &idx);
    let j = cx.op1("stablehlo.iota", &[], "iota_dimension = 1 : i64", &idx);
    let eq = cx.op1(
        "stablehlo.compare",
        &[i, j],
        "comparison_direction = #stablehlo<comparison_direction EQ>, \
         compare_type = #stablehlo<comparison_type SIGNED>",
        &AVal::new([rows, cols], DType::Bool),
    );
    let matrix = AVal::new([rows, cols], aval.dtype);
    let e = cx.op1("stablehlo.convert", &[eq], "", &matrix);
    if rank == 2 {
        return e;
    }
    cx.op1(
        "stablehlo.broadcast_in_dim",
        &[e],
        &format!(
            "broadcast_dimensions = {}",
            i64_array(&[rank - 2, rank - 1])
        ),
        aval,
    )
}

/// `stablehlo.slice` of the leading `limits` of each dimension.
pub(crate) fn slice_to(cx: &mut dyn LowerCx, x: HloValue, limits: &[usize]) -> HloValue {
    let rank = limits.len();
    let attrs = format!(
        "start_indices = {}, limit_indices = {}, strides = {}",
        i64_array(&vec![0; rank]),
        i64_array(limits),
        i64_array(&vec![1; rank])
    );
    let aval = AVal::new(limits.to_vec(), x.aval.dtype);
    cx.op1("stablehlo.slice", &[x], &attrs, &aval)
}

/// Transposes the last two dimensions.
/// The complex conjugate of a complex value, as JAX's `chlo.conj`
/// (`complex(real(x), -imag(x))`).
pub(crate) fn conj_hlo(cx: &mut dyn LowerCx, x: &HloValue) -> HloValue {
    let re = crate::elementwise::complex_part(cx, x, false);
    let im = crate::elementwise::complex_part(cx, x, true);
    let im = cx.op1("stablehlo.negate", &[im], "", &re.aval);
    crate::elementwise::make_complex(cx, &re, &im)
}

pub(crate) fn transpose_last(cx: &mut dyn LowerCx, x: HloValue) -> HloValue {
    let rank = x.aval.shape.rank();
    let mut perm: Vec<usize> = (0..rank).collect();
    perm.swap(rank - 2, rank - 1);
    let dims: Vec<usize> = perm.iter().map(|&d| x.aval.shape[d]).collect();
    let aval = AVal::new(dims, x.aval.dtype);
    cx.op1(
        "stablehlo.transpose",
        &[x],
        &format!("permutation = {}", i64_array(&perm)),
        &aval,
    )
}

fn i32_lit(v: i32) -> Atom {
    Atom::Lit(Literal::new(HostArray::scalar(v)))
}

/// The function that converts pivots (`i32[..., k]`) to permutations
/// (`i32[..., size]`): a loop over the pivots that swaps two elements of
/// the permutation per iteration (as JAX's generic lowering does), written
/// with ruxla's primitives so that it lowers on any platform. Pivots out of
/// range leave the permutation unchanged at their step, as the kernel does.
///
/// # Errors
///
/// Returns an error if the pivots are not `i32` of rank at least 1.
pub fn pivots_to_permutation_function(pivots: &AVal, size: usize) -> Result<Function> {
    let rank = pivots.shape.rank();
    let nb = rank - 1;
    let k = pivots.shape[nb];
    let batch = &pivots.shape.dims()[..nb];
    let mut perm_shape = batch.to_vec();
    perm_shape.push(size);
    let perm_shape = Shape::from(perm_shape);
    let iota = |e: &mut Emit| {
        e.op_with(
            IOTA,
            &[],
            Params::Iota {
                dtype: DType::I32,
                shape: perm_shape.clone(),
                dimension: nb,
            },
        )
    };
    let input = Var::new(pivots.clone());
    let mut e = Emit { eqns: Vec::new() };
    let init = iota(&mut e)?;
    if k == 0 || size == 0 {
        return Ok(Function {
            constvars: Vec::new(),
            invars: vec![input],
            eqns: e.eqns,
            outvars: vec![init],
        });
    }

    // The body: (pivots; i, perm) -> (i + 1, perm with the swap).
    let bvars = [
        Var::new(pivots.clone()),
        Var::new(AVal::scalar(DType::I32)),
        Var::new(AVal::new(perm_shape.clone(), DType::I32)),
    ];
    let b: Vec<Atom> = bvars.iter().cloned().map(Atom::Var).collect();
    let (piv, i, perm) = (&b[0], &b[1], &b[2]);
    let mut be = Emit { eqns: Vec::new() };
    let mut starts: Vec<Atom> = vec![i32_lit(0); nb];
    starts.push(i.clone());
    let mut column = batch.to_vec();
    column.push(1);
    let element = |be: &mut Emit, x: &Atom| -> Result<Atom> {
        let mut operands = vec![x.clone()];
        operands.extend(starts.iter().cloned());
        let s = be.op_with(
            DYNAMIC_SLICE,
            &operands,
            Params::DynamicSlice {
                slice_sizes: column.clone(),
            },
        )?;
        be.op_with(
            RESHAPE,
            &[s],
            Params::Reshape {
                new_sizes: batch.to_vec().into(),
            },
        )
    };
    let spread = |be: &mut Emit, x: &Atom| -> Result<Atom> {
        be.op_with(
            BROADCAST_IN_DIM,
            std::slice::from_ref(x),
            Params::BroadcastInDim {
                shape: perm_shape.clone(),
                broadcast_dimensions: (0..nb).collect(),
            },
        )
    };
    let j = element(&mut be, piv)?;
    let x = element(&mut be, perm)?;
    let positions = iota(&mut be)?;
    let jb = spread(&mut be, &j)?;
    let at_j = be.op(EQ, &[positions, jb])?;
    let zeros = be.op_with(
        BROADCAST_IN_DIM,
        &[i32_lit(0)],
        Params::BroadcastInDim {
            shape: perm_shape.clone(),
            broadcast_dimensions: Vec::new(),
        },
    )?;
    let picked = be.op(SELECT_N, &[at_j.clone(), zeros, perm.clone()])?;
    let y = be.op_with(REDUCE_SUM, &[picked], Params::Reduce { axes: vec![nb] })?;
    let y = be.op_with(
        RESHAPE,
        &[y],
        Params::Reshape {
            new_sizes: column.clone().into(),
        },
    )?;
    let mut operands = vec![perm.clone(), y];
    operands.extend(starts.iter().cloned());
    let swapped = be.op(DYNAMIC_UPDATE_SLICE, &operands)?;
    let xb = spread(&mut be, &x)?;
    let swapped = be.op(SELECT_N, &[at_j, swapped, xb])?;
    let size_lit = i32_lit(i32::try_from(size).unwrap_or(i32::MAX));
    let (lo, hi) = if nb == 0 {
        (i32_lit(0), size_lit)
    } else {
        let full = |be: &mut Emit, v: Atom| {
            be.op_with(
                BROADCAST_IN_DIM,
                &[v],
                Params::BroadcastInDim {
                    shape: batch.to_vec().into(),
                    broadcast_dimensions: Vec::new(),
                },
            )
        };
        (full(&mut be, i32_lit(0))?, full(&mut be, size_lit)?)
    };
    let ge = be.op(GE, &[j.clone(), lo])?;
    let lt = be.op(LT, &[j, hi])?;
    let valid = be.op(AND, &[ge, lt])?;
    let valid = spread(&mut be, &valid)?;
    let next = be.op(SELECT_N, &[valid, perm.clone(), swapped])?;
    let next_i = be.op(ADD, &[i.clone(), i32_lit(1)])?;
    let body = Function {
        constvars: Vec::new(),
        invars: bvars.to_vec(),
        eqns: be.eqns,
        outvars: vec![next_i, next],
    };
    let outs = e.apply(
        SCAN,
        &[Atom::Var(input.clone()), i32_lit(0), init],
        Params::Scan {
            body: Arc::new(body),
            length: k,
            reverse: false,
            num_consts: 1,
            num_carry: 2,
        },
    )?;
    Ok(Function {
        constvars: Vec::new(),
        invars: vec![input],
        eqns: e.eqns,
        outvars: vec![outs[1].clone()],
    })
}

/// Lowers the conversion of pivots to permutations by calling
/// [`pivots_to_permutation_function`] (or, in JAX on GPU, jaxlib's
/// `cu_lu_pivots_to_permutation`).
pub(crate) fn lower_pivots_to_permutation(
    cx: &mut dyn LowerCx,
    pivots: &HloValue,
    out: &AVal,
) -> Result<HloValue> {
    if abi(cx) == Abi::Cusolver {
        return Ok(ffi_call(
            cx,
            &FfiCall {
                target: "cu_lu_pivots_to_permutation",
                operands: std::slice::from_ref(pivots),
                results: std::slice::from_ref(out),
                config: "",
                column_major: false,
                aliases: &[],
                num_non_batch_dims: Some(1),
            },
        )
        .remove(0));
    }
    let size = out.shape[out.shape.rank() - 1];
    // The functions are kept for the life of the process: the lowering
    // emits a function once per function object, so they must not be
    // dropped and their addresses reused.
    type Cache = HashMap<(AVal, usize), Arc<Function>>;
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    let key = (pivots.aval.clone(), size);
    let cached = CACHE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&key)
        .cloned();
    let f = match cached {
        Some(f) => f,
        None => {
            let f = Arc::new(pivots_to_permutation_function(&key.0, size)?);
            CACHE
                .get_or_init(Default::default)
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(key)
                .or_insert(f)
                .clone()
        }
    };
    let symbol = cx.function(&f, "lu_pivots_to_permutation")?;
    Ok(cx.op1(
        "func.call",
        std::slice::from_ref(pivots),
        &format!("callee = @{symbol}"),
        out,
    ))
}

/// A scalar literal of `dtype`.
fn literal(dtype: DType, v: f64) -> Atom {
    Atom::Lit(Literal::new(HostArray::full(
        Shape::scalar(),
        dtype,
        Value::Float(v),
    )))
}

/// A constant array of `v`.
fn filled(e: &mut Emit, dtype: DType, v: f64, shape: &Shape) -> Result<Atom> {
    e.op_with(
        BROADCAST_IN_DIM,
        &[literal(dtype, v)],
        Params::BroadcastInDim {
            shape: shape.clone(),
            broadcast_dimensions: Vec::new(),
        },
    )
}

/// `x[..., i]` broadcast along the rows of `[..., rows, cols]` (`x` without
/// the row dimension).
fn along_rows(e: &mut Emit, x: &Atom, shape: &Shape) -> Result<Atom> {
    let rank = shape.rank();
    let dims: Vec<usize> = (0..rank).filter(|&d| d != rank - 2).collect();
    e.op_with(
        BROADCAST_IN_DIM,
        std::slice::from_ref(x),
        Params::BroadcastInDim {
            shape: shape.clone(),
            broadcast_dimensions: dims,
        },
    )
}

/// The complex conjugate (the value for real types).
fn conj_any(e: &mut Emit, x: &Atom) -> Result<Atom> {
    if x.aval().dtype.is_complex() {
        e.op(CONJ, std::slice::from_ref(x))
    } else {
        Ok(x.clone())
    }
}

/// The conjugate transpose of the last two dimensions.
fn adjoint_any(e: &mut Emit, x: &Atom) -> Result<Atom> {
    let rank = x.aval().shape.rank();
    let mut permutation: Vec<usize> = (0..rank).collect();
    permutation.swap(rank - 2, rank - 1);
    let t = e.op_with(
        TRANSPOSE,
        std::slice::from_ref(x),
        Params::Transpose { permutation },
    )?;
    conj_any(e, &t)
}

/// The rows `lo..hi` of `[..., rows, cols]`.
fn rows(e: &mut Emit, x: &Atom, lo: usize, hi: usize) -> Result<Atom> {
    let shape = x.aval().shape;
    let rank = shape.rank();
    let mut start = vec![0; rank];
    let mut limit = shape.dims().to_vec();
    start[rank - 2] = lo;
    limit[rank - 2] = hi;
    e.op_with(
        SLICE,
        std::slice::from_ref(x),
        Params::Slice {
            start_indices: start,
            limit_indices: limit,
            strides: vec![1; rank],
        },
    )
}

/// The phases of the native kernels' `normalize_phase` for each column of
/// `x` (`[..., rows, cols]`): the component of largest magnitude (the first
/// one) becomes real and positive (negated columns for real numbers, the
/// phase `conj(z) / |z|` for complex ones; zero columns are kept). Returns
/// the columns and the factors (`[..., cols]`).
fn normalize_columns(e: &mut Emit, x: &Atom) -> Result<(Atom, Atom)> {
    let aval = x.aval();
    let shape = aval.shape.clone();
    let rank = shape.rank();
    let rows_dim = rank - 2;
    let nrows = shape[rows_dim];
    let dtype = aval.dtype;
    let real = dtype.real_dtype();
    let magnitudes = e.op(ABS, std::slice::from_ref(x))?;
    let reduce = |axes| Params::Reduce { axes };
    let largest = e.op_with(
        REDUCE_MAX,
        std::slice::from_ref(&magnitudes),
        reduce(vec![rows_dim]),
    )?;
    let largest = along_rows(e, &largest, &shape)?;
    let is_largest = e.op(EQ, &[magnitudes, largest])?;
    let row = e.op_with(
        IOTA,
        &[],
        Params::Iota {
            dtype: DType::I32,
            shape: shape.clone(),
            dimension: rows_dim,
        },
    )?;
    let past = e.op_with(
        BROADCAST_IN_DIM,
        &[i32_lit(i32::try_from(nrows).unwrap_or(i32::MAX))],
        Params::BroadcastInDim {
            shape: shape.clone(),
            broadcast_dimensions: Vec::new(),
        },
    )?;
    let candidates = e.op(SELECT_N, &[is_largest, past, row.clone()])?;
    let first = e.op_with(REDUCE_MIN, &[candidates], reduce(vec![rows_dim]))?;
    let first = along_rows(e, &first, &shape)?;
    let chosen = e.op(EQ, &[row, first])?;
    let zeros = e.op_with(
        BROADCAST_IN_DIM,
        &[literal(dtype, 0.0)],
        Params::BroadcastInDim {
            shape: shape.clone(),
            broadcast_dimensions: Vec::new(),
        },
    )?;
    let picked = e.op(SELECT_N, &[chosen, zeros, x.clone()])?;
    let value = e.op_with(REDUCE_SUM, &[picked], reduce(vec![rows_dim]))?;
    let factor = if dtype.is_complex() {
        let magnitude = e.op(ABS, std::slice::from_ref(&value))?;
        let zeros = filled(e, real, 0.0, &magnitude.aval().shape)?;
        let zero = e.op(EQ, &[magnitude.clone(), zeros])?;
        let magnitude = e.op_with(
            CONVERT_ELEMENT_TYPE,
            &[magnitude],
            Params::Convert { new_dtype: dtype },
        )?;
        let conj = e.op(CONJ, &[value])?;
        let phase = e.op(DIV, &[conj, magnitude])?;
        let one = e.op_with(
            BROADCAST_IN_DIM,
            &[literal(dtype, 1.0)],
            Params::BroadcastInDim {
                shape: phase.aval().shape,
                broadcast_dimensions: Vec::new(),
            },
        )?;
        e.op(SELECT_N, &[zero, phase, one])?
    } else {
        let zeros = filled(e, dtype, 0.0, &value.aval().shape)?;
        let negative = e.op(LT, &[value.clone(), zeros])?;
        let fshape = value.aval().shape;
        let full = |e: &mut Emit, v: f64| {
            e.op_with(
                BROADCAST_IN_DIM,
                &[literal(dtype, v)],
                Params::BroadcastInDim {
                    shape: fshape.clone(),
                    broadcast_dimensions: Vec::new(),
                },
            )
        };
        let (one, minus_one) = (full(e, 1.0)?, full(e, -1.0)?);
        e.op(SELECT_N, &[negative, one, minus_one])?
    };
    let spread = along_rows(e, &factor, &shape)?;
    let normalized = e.op(MUL, &[x.clone(), spread])?;
    Ok((normalized, factor))
}

/// The phases of the native `eigh` for eigenvectors `v` (columns).
fn eigh_phases_function(v: &AVal) -> Result<Function> {
    let input = Var::new(v.clone());
    let mut e = Emit { eqns: Vec::new() };
    let (normalized, _) = normalize_columns(&mut e, &Atom::Var(input.clone()))?;
    Ok(Function {
        constvars: Vec::new(),
        invars: vec![input],
        eqns: e.eqns,
        outvars: vec![normalized],
    })
}

/// The phases of the native `svd` for `u` and `vt` (`k` singular values):
/// those of the columns of `u`, applied to the first `k` rows of `vt`
/// (conjugated); the other rows of `vt` (with `full_matrices`) are the
/// conjugates of columns of `V`, normalized as such.
fn svd_phases_function(u: &AVal, vt: &AVal, k: usize) -> Result<Function> {
    let (ui, vi) = (Var::new(u.clone()), Var::new(vt.clone()));
    let mut e = Emit { eqns: Vec::new() };
    let (un, factors) = normalize_columns(&mut e, &Atom::Var(ui.clone()))?;
    let rank = vt.shape.rank();
    let vrows = vt.shape[rank - 2];
    let fk = {
        let mut start = vec![0; rank - 1];
        let mut limit = factors.aval().shape.dims().to_vec();
        start[rank - 2] = 0;
        limit[rank - 2] = k;
        e.op_with(
            SLICE,
            &[factors],
            Params::Slice {
                start_indices: start,
                limit_indices: limit,
                strides: vec![1; rank - 1],
            },
        )?
    };
    let vt_atom = Atom::Var(vi.clone());
    let head = if vrows == k {
        vt_atom.clone()
    } else {
        rows(&mut e, &vt_atom, 0, k)?
    };
    let fk = conj_any(&mut e, &fk)?;
    // The factor of row `i` of `vt`: along the columns.
    let spread = e.op_with(
        BROADCAST_IN_DIM,
        &[fk],
        Params::BroadcastInDim {
            shape: head.aval().shape,
            broadcast_dimensions: (0..rank - 1).collect(),
        },
    )?;
    let head = e.op(MUL, &[head, spread])?;
    let vtn = if vrows == k {
        head
    } else {
        let tail = rows(&mut e, &vt_atom, k, vrows)?;
        let columns = adjoint_any(&mut e, &tail)?;
        let (columns, _) = normalize_columns(&mut e, &columns)?;
        let tail = adjoint_any(&mut e, &columns)?;
        e.op_with(
            CONCATENATE,
            &[head, tail],
            Params::Concatenate {
                dimension: rank - 2,
            },
        )?
    };
    Ok(Function {
        constvars: Vec::new(),
        invars: vec![ui, vi],
        eqns: e.eqns,
        outvars: vec![un, vtn],
    })
}

/// Calls a function of `build` (made once per key and kept for the life of
/// the process: the lowering emits a function once per function object, so
/// they must not be dropped and their addresses reused).
fn call_function(
    cx: &mut dyn LowerCx,
    key: String,
    name: &str,
    build: impl FnOnce() -> Result<Function>,
    inputs: &[HloValue],
    outputs: &[AVal],
) -> Result<Vec<HloValue>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Arc<Function>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let cached = cache
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&key)
        .cloned();
    let f = match cached {
        Some(f) => f,
        None => {
            let f = Arc::new(build()?);
            cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(key)
                .or_insert(f)
                .clone()
        }
    };
    let symbol = cx.function(&f, name)?;
    Ok(cx.op("func.call", inputs, &format!("callee = @{symbol}"), outputs))
}

/// The eigenvectors `v` with the phases of the native `eigh`.
pub(crate) fn eigh_phases(cx: &mut dyn LowerCx, v: HloValue) -> Result<HloValue> {
    let aval = v.aval.clone();
    let out = call_function(
        cx,
        format!("eigh {aval:?}"),
        "eigh_phases",
        || eigh_phases_function(&aval),
        &[v],
        std::slice::from_ref(&aval),
    )?;
    Ok(out.into_iter().next().expect("one result"))
}

/// `u` and `vt` with the phases of the native `svd`.
pub(crate) fn svd_phases(
    cx: &mut dyn LowerCx,
    u: HloValue,
    vt: HloValue,
    k: usize,
) -> Result<(HloValue, HloValue)> {
    let (ua, va) = (u.aval.clone(), vt.aval.clone());
    let mut out = call_function(
        cx,
        format!("svd {ua:?} {va:?} {k}"),
        "svd_phases",
        || svd_phases_function(&ua, &va, k),
        &[u, vt],
        &[ua.clone(), va.clone()],
    )?;
    let vt = out.pop().expect("vt");
    Ok((out.pop().expect("u"), vt))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal interpreter for the tests of this crate.
    pub(crate) struct Interp;

    impl ruxla_ir::EvalCx for Interp {
        fn eval_function(&self, f: &Function, args: &[HostArray]) -> Result<Vec<HostArray>> {
            let mut env: HashMap<u64, HostArray> = HashMap::new();
            for (v, x) in &f.constvars {
                env.insert(v.id(), x.clone());
            }
            for (v, x) in f.invars.iter().zip(args) {
                env.insert(v.id(), x.clone());
            }
            let read = |env: &HashMap<u64, HostArray>, a: &Atom| match a {
                Atom::Var(v) => env[&v.id()].clone(),
                Atom::Lit(l) => l.value().clone(),
            };
            for eqn in &f.eqns {
                let inputs: Vec<HostArray> = eqn.inputs.iter().map(|a| read(&env, a)).collect();
                let outs = eqn.prim.eval(self, &inputs, &eqn.params)?;
                for (v, x) in eqn.outputs.iter().zip(outs) {
                    env.insert(v.id(), x);
                }
            }
            Ok(f.outvars.iter().map(|a| read(&env, a)).collect())
        }
    }

    #[test]
    fn layouts() {
        assert_eq!(layout(0, true), "dense<> : tensor<0xindex>");
        assert_eq!(layout(1, true), "dense<0> : tensor<1xindex>");
        assert_eq!(layout(2, true), "dense<[0, 1]> : tensor<2xindex>");
        assert_eq!(layout(3, true), "dense<[1, 2, 0]> : tensor<3xindex>");
        assert_eq!(layout(4, true), "dense<[2, 3, 1, 0]> : tensor<4xindex>");
        assert_eq!(layout(2, false), "dense<[1, 0]> : tensor<2xindex>");
    }

    #[test]
    fn the_pivots_function_is_well_typed_and_correct() {
        let pivots = HostArray::from_vec(vec![2i32, 2, 2, 1, 1, 2], [2, 3]);
        let f = pivots_to_permutation_function(&pivots.aval(), 4).unwrap();
        f.check().unwrap();
        let out = ruxla_ir::EvalCx::eval_function(&Interp, &f, &[pivots]).unwrap();
        let expected =
            ruxla_kernels::linalg::lu_pivots_to_permutation(&[2, 2, 2, 1, 1, 2], 2, 3, 4);
        assert_eq!(expected, [2, 0, 1, 3, 1, 0, 2, 3]);
        assert_eq!(out[0].to_vec::<i32>().unwrap(), expected);
    }
}
