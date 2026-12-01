//! Importing functions written in JAX into ruxla's IR.
//!
//! The Python function `ruxla.export_jaxpr(fn, *args)` traces a JAX
//! function, rewrites its jaxpr into the primitives that ruxla's IR has
//! (inlining calls, expanding the PRNG on raw `u32` key data, and so on),
//! and writes it as a JSON document. [`from_json`] reads the document into a
//! [`Function`], which ruxla runs like a function traced from Rust: with the
//! interpreter, compiled ahead of time to Rust (`ruxla-codegen`), or lowered
//! to XLA.
//!
//! The document's format is described in `python/ruxla/_jaxpr.py`: a
//! function of variables (ids, element types, and shapes), constants and
//! literals (base64 of their little-endian bytes), and equations (the
//! primitive's name, the inputs, the outputs, and the parameters as JSON
//! values). The primitives and most parameters have JAX's names, which are
//! also ruxla's.
//!
//! # Examples
//!
//! ```
//! use ruxla_ir::HostArray;
//!
//! // `jnp.sin(x)` for `x: f32[2]`, as `ruxla.export_jaxpr` writes it.
//! let doc = r#"{"format_version": 1, "function": {
//!     "invars": [{"id": 0, "dtype": "f32", "shape": [2]}], "constvars": [],
//!     "eqns": [{"prim": "sin", "inputs": [{"var": 0}],
//!               "outputs": [{"id": 1, "dtype": "f32", "shape": [2]}],
//!               "params": {"accuracy": null}}],
//!     "outvars": [{"var": 1}]}}"#;
//! let f = ruxla_import::from_json(doc).unwrap();
//! assert_eq!(f.to_string(), "{ lambda ; a:f32[2]. let\n    b:f32[2] = sin a\n  in (b,) }");
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use ruxla_ir::{
    AVal, Atom, DType, DotDims, EighImplementation, Eqn, Function, GatherDims, GatherScatterMode,
    HostArray, Literal, Params, Precision, Prim, RoundingMethod, ScatterDims, Shape, SvdAlgorithm,
    Var,
};
use serde_json::{Map, Value};

/// The version of the JSON document that this crate reads.
pub const FORMAT_VERSION: u64 = 1;

/// Errors while importing a document.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The text is not JSON.
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// The document does not have the expected structure.
    #[error("malformed document: {0}")]
    Malformed(String),
    /// The document uses a primitive or parameter that ruxla does not have.
    #[error("{prim}: unsupported: {message}")]
    Unsupported {
        /// The primitive.
        prim: String,
        /// What is not supported.
        message: String,
    },
    /// The imported function is not well formed (its types do not check).
    #[error(transparent)]
    Ir(#[from] ruxla_ir::Error),
}

/// A specialized result type.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Reads the JSON document written by `ruxla.export_jaxpr` into a function,
/// and checks that its types agree with ruxla's shape inference.
///
/// # Errors
///
/// Returns an error if the text is not such a document, if it uses a
/// primitive or parameter that ruxla does not have, or if the function's
/// types do not check.
pub fn from_json(text: &str) -> Result<Function> {
    let doc: Value = serde_json::from_str(text)?;
    from_value(&doc)
}

/// [`from_json`] from a parsed document.
///
/// # Errors
///
/// As [`from_json`].
pub fn from_value(doc: &Value) -> Result<Function> {
    let version = doc
        .get("format_version")
        .and_then(Value::as_u64)
        .ok_or_else(|| malformed("no format_version"))?;
    if version != FORMAT_VERSION {
        return Err(malformed(format!(
            "format version {version}; this build reads version {FORMAT_VERSION}"
        )));
    }
    let f = Reader::default().function(field(doc, "function")?)?;
    f.check()?;
    Ok(f)
}

fn malformed(m: impl Into<String>) -> Error {
    Error::Malformed(m.into())
}

fn unsupported(prim: &str, m: impl Into<String>) -> Error {
    Error::Unsupported {
        prim: prim.to_string(),
        message: m.into(),
    }
}

fn field<'a>(v: &'a Value, name: &str) -> Result<&'a Value> {
    v.get(name)
        .ok_or_else(|| malformed(format!("missing field {name:?} in {}", short(v))))
}

fn short(v: &Value) -> String {
    let s = v.to_string();
    if s.len() > 200 {
        format!("{}...", &s[..200])
    } else {
        s
    }
}

fn array<'a>(v: &'a Value, what: &str) -> Result<&'a Vec<Value>> {
    v.as_array()
        .ok_or_else(|| malformed(format!("{what} is not a list: {}", short(v))))
}

fn uint(v: &Value, what: &str) -> Result<usize> {
    v.as_u64().map(|x| x as usize).ok_or_else(|| {
        malformed(format!(
            "{what} is not a non-negative integer: {}",
            short(v)
        ))
    })
}

fn int(v: &Value, what: &str) -> Result<i64> {
    v.as_i64()
        .ok_or_else(|| malformed(format!("{what} is not an integer: {}", short(v))))
}

fn uints(v: &Value, what: &str) -> Result<Vec<usize>> {
    array(v, what)?.iter().map(|x| uint(x, what)).collect()
}

fn boolean(v: &Value, what: &str) -> Result<bool> {
    v.as_bool()
        .ok_or_else(|| malformed(format!("{what} is not a boolean: {}", short(v))))
}

fn float(v: &Value, what: &str) -> Result<f64> {
    v.as_f64()
        .ok_or_else(|| malformed(format!("{what} is not a number: {}", short(v))))
}

fn dtype(v: &Value) -> Result<DType> {
    let name = v
        .as_str()
        .ok_or_else(|| malformed(format!("element type is not a string: {}", short(v))))?;
    DType::from_name(name).ok_or_else(|| malformed(format!("unknown element type {name:?}")))
}

/// Decodes standard base64 (with padding), the encoding of the data of
/// constants and literals in the documents.
///
/// # Errors
///
/// Returns [`Error::Malformed`] if `s` is not base64.
pub fn base64(s: &str) -> Result<Vec<u8>> {
    fn digit(c: u8) -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    }
    let bytes = s.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err(malformed("base64 of a length that is not a multiple of 4"));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.chunks(4) {
        let pad = chunk.iter().rev().take_while(|&&c| c == b'=').count();
        let mut n = 0u32;
        for &c in &chunk[..4 - pad] {
            n = n << 6 | digit(c).ok_or_else(|| malformed("invalid base64"))?;
        }
        n <<= 6 * pad as u32;
        let b = n.to_be_bytes();
        out.extend_from_slice(&b[1..4 - pad]);
    }
    Ok(out)
}

#[derive(Default)]
struct Reader {
    vars: HashMap<u64, Var>,
}

impl Reader {
    fn aval(v: &Value) -> Result<AVal> {
        Ok(AVal::new(
            Shape::from(uints(field(v, "shape")?, "shape")?),
            dtype(field(v, "dtype")?)?,
        ))
    }

    /// Defines the variable `v` (`{"id", "dtype", "shape"}`).
    fn define(&mut self, v: &Value) -> Result<Var> {
        let id = field(v, "id")?
            .as_u64()
            .ok_or_else(|| malformed("variable id"))?;
        let var = Var::new(Self::aval(v)?);
        if self.vars.insert(id, var.clone()).is_some() {
            return Err(malformed(format!("variable {id} is defined twice")));
        }
        Ok(var)
    }

    fn atom(&self, a: &Value) -> Result<Atom> {
        if let Some(id) = a.get("var") {
            let id = id.as_u64().ok_or_else(|| malformed("variable id"))?;
            return self
                .vars
                .get(&id)
                .cloned()
                .map(Atom::Var)
                .ok_or_else(|| malformed(format!("variable {id} is used before it is defined")));
        }
        let data = field(a, "lit")?
            .as_str()
            .ok_or_else(|| malformed("literal data"))?;
        let value =
            HostArray::from_bytes(&base64(data)?, Shape::scalar(), dtype(field(a, "dtype")?)?)?;
        Ok(Atom::Lit(Literal::new(value)))
    }

    fn function(&mut self, f: &Value) -> Result<Function> {
        let mut constvars = Vec::new();
        for c in array(field(f, "constvars")?, "constvars")? {
            let v = self.define(c)?;
            let data = field(c, "data")?
                .as_str()
                .ok_or_else(|| malformed("constant data"))?;
            let a = v.aval().clone();
            let value = HostArray::from_bytes(&base64(data)?, a.shape, a.dtype)?;
            constvars.push((v, value));
        }
        let invars = array(field(f, "invars")?, "invars")?
            .iter()
            .map(|v| self.define(v))
            .collect::<Result<Vec<_>>>()?;
        let mut eqns = Vec::new();
        for e in array(field(f, "eqns")?, "eqns")? {
            self.eqn(e, &mut eqns)?;
        }
        let outvars = array(field(f, "outvars")?, "outvars")?
            .iter()
            .map(|a| self.atom(a))
            .collect::<Result<Vec<_>>>()?;
        Ok(Function {
            constvars,
            invars,
            eqns,
            outvars,
        })
    }

    /// Reads the equation `e` and appends it to `eqns` (after the
    /// broadcasts of its scalar operands, if any).
    fn eqn(&mut self, e: &Value, eqns: &mut Vec<Eqn>) -> Result<()> {
        let name = field(e, "prim")?
            .as_str()
            .ok_or_else(|| malformed("primitive name"))?;
        let mut inputs = array(field(e, "inputs")?, "inputs")?
            .iter()
            .map(|a| self.atom(a))
            .collect::<Result<Vec<_>>>()?;
        let empty = Map::new();
        let params = match e.get("params") {
            Some(Value::Object(m)) => m,
            _ => &empty,
        };
        let prim = ruxla_prims::by_name(name)
            .ok_or_else(|| unsupported(name, "ruxla has no such primitive"))?;
        let params = self.params(name, params, &inputs)?;
        broadcast_scalars(&prim, &params, &mut inputs, eqns);
        let outputs = array(field(e, "outputs")?, "outputs")?
            .iter()
            .map(|v| self.define(v))
            .collect::<Result<Vec<_>>>()?;
        eqns.push(Eqn {
            prim,
            inputs,
            params,
            outputs,
            loc: None,
        });
        Ok(())
    }

    fn sub_function(&mut self, v: &Value) -> Result<Arc<Function>> {
        let f = field(v, "function")?;
        Ok(Arc::new(self.function(f)?))
    }

    fn params(&mut self, name: &str, p: &Map<String, Value>, inputs: &[Atom]) -> Result<Params> {
        let get = |k: &str| {
            p.get(k)
                .ok_or_else(|| malformed(format!("{name}: missing parameter {k:?}")))
        };
        // Parameters that must be absent (null) because ruxla's primitive
        // does not have them.
        let null = |k: &str| -> Result<()> {
            match p.get(k) {
                None | Some(Value::Null) => Ok(()),
                Some(v) => Err(unsupported(name, format!("parameter {k} = {}", short(v)))),
            }
        };
        Ok(match name {
            "convert_element_type" | "bitcast_convert_type" => Params::Convert {
                new_dtype: dtype(get("new_dtype")?)?,
            },
            "round" => Params::Round {
                method: match get("rounding_method")? {
                    Value::Number(n) if n.as_u64() == Some(0) => RoundingMethod::AwayFromZero,
                    Value::Number(n) if n.as_u64() == Some(1) => RoundingMethod::ToNearestEven,
                    Value::String(s) if s == "AWAY_FROM_ZERO" => RoundingMethod::AwayFromZero,
                    Value::String(s) if s == "TO_NEAREST_EVEN" => RoundingMethod::ToNearestEven,
                    v => return Err(unsupported(name, format!("rounding method {v}"))),
                },
            },
            "integer_pow" => Params::IntegerPow {
                y: int(get("y")?, "y")? as i32,
            },
            "broadcast_in_dim" => Params::BroadcastInDim {
                shape: Shape::from(uints(get("shape")?, "shape")?),
                broadcast_dimensions: uints(get("broadcast_dimensions")?, "broadcast_dimensions")?,
            },
            "reshape" => {
                null("dimensions")?;
                Params::Reshape {
                    new_sizes: Shape::from(uints(get("new_sizes")?, "new_sizes")?),
                }
            }
            "transpose" => Params::Transpose {
                permutation: uints(get("permutation")?, "permutation")?,
            },
            "reduce_sum" | "reduce_max" | "reduce_min" => Params::Reduce {
                axes: uints(get("axes")?, "axes")?,
            },
            "argmax" | "argmin" => {
                let axes = uints(get("axes")?, "axes")?;
                let [axis] = axes[..] else {
                    return Err(unsupported(name, format!("axes {axes:?}")));
                };
                Params::ArgMinMax {
                    axis,
                    index_dtype: dtype(get("index_dtype")?)?,
                }
            }
            "dot_general" => {
                let dn = array(get("dimension_numbers")?, "dimension_numbers")?;
                let pair = |i: usize| -> Result<(Vec<usize>, Vec<usize>)> {
                    let x = array(
                        dn.get(i).ok_or_else(|| malformed("dimension_numbers"))?,
                        "dimension_numbers",
                    )?;
                    match &x[..] {
                        [a, b] => Ok((uints(a, "dims")?, uints(b, "dims")?)),
                        _ => Err(malformed("dimension_numbers")),
                    }
                };
                let (lc, rc) = pair(0)?;
                let (lb, rb) = pair(1)?;
                Params::DotGeneral {
                    dimension_numbers: DotDims {
                        lhs_contracting: lc,
                        rhs_contracting: rc,
                        lhs_batch: lb,
                        rhs_batch: rb,
                    },
                    precision: precision(name, p.get("precision"))?,
                    preferred_element_type: opt_dtype(p.get("preferred_element_type"))?,
                }
            }
            "conv_general_dilated" => {
                let dn = get("dimension_numbers")?;
                Params::ConvGeneralDilated {
                    window_strides: uints(get("window_strides")?, "window_strides")?,
                    padding: pairs(get("padding")?)?,
                    lhs_dilation: uints(get("lhs_dilation")?, "lhs_dilation")?,
                    rhs_dilation: uints(get("rhs_dilation")?, "rhs_dilation")?,
                    dimension_numbers: ruxla_ir::ConvDims {
                        lhs_spec: uints(field(dn, "lhs_spec")?, "lhs_spec")?,
                        rhs_spec: uints(field(dn, "rhs_spec")?, "rhs_spec")?,
                        out_spec: uints(field(dn, "out_spec")?, "out_spec")?,
                    },
                    feature_group_count: uint(get("feature_group_count")?, "feature_group_count")?,
                    batch_group_count: uint(get("batch_group_count")?, "batch_group_count")?,
                    precision: precision(name, p.get("precision"))?,
                    preferred_element_type: opt_dtype(p.get("preferred_element_type"))?,
                }
            }
            "iota" => Params::Iota {
                dtype: dtype(get("dtype")?)?,
                shape: Shape::from(uints(get("shape")?, "shape")?),
                dimension: uint(get("dimension")?, "dimension")?,
            },
            "slice" => {
                let start_indices = uints(get("start_indices")?, "start_indices")?;
                let strides = match p.get("strides") {
                    None | Some(Value::Null) => vec![1; start_indices.len()],
                    Some(v) => uints(v, "strides")?,
                };
                Params::Slice {
                    start_indices,
                    limit_indices: uints(get("limit_indices")?, "limit_indices")?,
                    strides,
                }
            }
            "dynamic_slice" => Params::DynamicSlice {
                slice_sizes: uints(get("slice_sizes")?, "slice_sizes")?,
            },
            "concatenate" => Params::Concatenate {
                dimension: uint(get("dimension")?, "dimension")?,
            },
            "pad" => Params::Pad {
                padding_config: array(get("padding_config")?, "padding_config")?
                    .iter()
                    .map(|t| match &array(t, "padding_config")?[..] {
                        [lo, hi, interior] => Ok((
                            int(lo, "padding")?,
                            int(hi, "padding")?,
                            uint(interior, "interior padding")?,
                        )),
                        _ => Err(malformed("padding_config")),
                    })
                    .collect::<Result<_>>()?,
            },
            "rev" => Params::Rev {
                dimensions: uints(get("dimensions")?, "dimensions")?,
            },
            "sort" => Params::Sort {
                dimension: uint(get("dimension")?, "dimension")?,
                is_stable: boolean(get("is_stable")?, "is_stable")?,
                num_keys: uint(get("num_keys")?, "num_keys")?,
            },
            "cumsum" | "cumprod" | "cummax" | "cummin" | "cumlogsumexp" => Params::Cumulative {
                axis: uint(get("axis")?, "axis")?,
                reverse: boolean(get("reverse")?, "reverse")?,
            },
            "top_k" => {
                let rank = inputs[0].aval().shape.rank();
                let axis = match p.get("axis") {
                    None | Some(Value::Null) => rank.saturating_sub(1),
                    Some(v) => {
                        let a = int(v, "axis")?;
                        if a < 0 {
                            (rank as i64 + a) as usize
                        } else {
                            a as usize
                        }
                    }
                };
                Params::TopK {
                    k: uint(get("k")?, "k")?,
                    axis,
                    is_stable: p.get("is_stable").and_then(Value::as_bool).unwrap_or(false),
                }
            }
            "gather" => {
                null("fill_value")?;
                let dn = get("dimension_numbers")?;
                let opt = |k: &str| -> Result<Vec<usize>> {
                    match dn.get(k) {
                        None | Some(Value::Null) => Ok(Vec::new()),
                        Some(v) => uints(v, k),
                    }
                };
                Params::Gather {
                    dimension_numbers: GatherDims {
                        offset_dims: opt("offset_dims")?,
                        collapsed_slice_dims: opt("collapsed_slice_dims")?,
                        start_index_map: opt("start_index_map")?,
                        operand_batching_dims: opt("operand_batching_dims")?,
                        start_indices_batching_dims: opt("start_indices_batching_dims")?,
                    },
                    slice_sizes: uints(get("slice_sizes")?, "slice_sizes")?,
                    mode: mode(name, get("mode")?)?,
                    indices_are_sorted: boolean(get("indices_are_sorted")?, "indices_are_sorted")?,
                    unique_indices: boolean(get("unique_indices")?, "unique_indices")?,
                }
            }
            "scatter" | "scatter-add" | "scatter-mul" | "scatter-min" | "scatter-max" => {
                let dn = get("dimension_numbers")?;
                let opt = |k: &str| -> Result<Vec<usize>> {
                    match dn.get(k) {
                        None | Some(Value::Null) => Ok(Vec::new()),
                        Some(v) => uints(v, k),
                    }
                };
                Params::Scatter {
                    dimension_numbers: ScatterDims {
                        update_window_dims: opt("update_window_dims")?,
                        inserted_window_dims: opt("inserted_window_dims")?,
                        scatter_dims_to_operand_dims: opt("scatter_dims_to_operand_dims")?,
                        operand_batching_dims: opt("operand_batching_dims")?,
                        scatter_indices_batching_dims: opt("scatter_indices_batching_dims")?,
                    },
                    mode: mode(name, get("mode")?)?,
                    indices_are_sorted: boolean(get("indices_are_sorted")?, "indices_are_sorted")?,
                    unique_indices: boolean(get("unique_indices")?, "unique_indices")?,
                }
            }
            "triangular_solve" => Params::TriangularSolve {
                left_side: boolean(get("left_side")?, "left_side")?,
                lower: boolean(get("lower")?, "lower")?,
                transpose_a: boolean(get("transpose_a")?, "transpose_a")?,
                conjugate_a: boolean(get("conjugate_a")?, "conjugate_a")?,
                unit_diagonal: boolean(get("unit_diagonal")?, "unit_diagonal")?,
            },
            "qr" => {
                null("use_magma")?;
                Params::Qr {
                    full_matrices: boolean(get("full_matrices")?, "full_matrices")?,
                    pivoting: boolean(get("pivoting")?, "pivoting")?,
                }
            }
            "schur" => {
                null("select_callable")?;
                if p.get("sort_eig_vals").and_then(Value::as_bool) == Some(true) {
                    return Err(unsupported(name, "sorted eigenvalues"));
                }
                Params::Schur {
                    compute_schur_vectors: boolean(
                        get("compute_schur_vectors")?,
                        "compute_schur_vectors",
                    )?,
                }
            }
            "ormqr" => Params::Ormqr {
                left: boolean(get("left")?, "left")?,
                transpose: boolean(get("transpose")?, "transpose")?,
            },
            "symmetric_product" => Params::SymmetricProduct {
                alpha: float(get("alpha")?, "alpha")?,
                beta: float(get("beta")?, "beta")?,
            },
            "tridiagonal" => Params::Tridiagonal {
                lower: boolean(get("lower")?, "lower")?,
            },
            "tridiagonal_solve" => Params::TridiagonalSolve {
                perturb_singular: boolean(get("perturb_singular")?, "perturb_singular")?,
            },
            "eig" => {
                null("implementation")?;
                Params::Eig {
                    compute_left_eigenvectors: boolean(
                        get("compute_left_eigenvectors")?,
                        "compute_left_eigenvectors",
                    )?,
                    compute_right_eigenvectors: boolean(
                        get("compute_right_eigenvectors")?,
                        "compute_right_eigenvectors",
                    )?,
                    enable_eigvec_derivs: boolean(
                        get("enable_eigvec_derivs")?,
                        "enable_eigvec_derivs",
                    )?,
                }
            }
            "eigh" | "svd" => {
                let algorithm = match p.get("algorithm") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(a)) => Some(a.as_str()),
                    Some(_) => return Err(malformed("algorithm")),
                };
                let subset_by_index = match p.get("subset_by_index") {
                    None | Some(Value::Null) => None,
                    Some(Value::Array(range)) => match &range[..] {
                        [start, end] => Some((
                            uint(start, "subset_by_index")?,
                            uint(end, "subset_by_index")?,
                        )),
                        _ => return Err(malformed("subset_by_index")),
                    },
                    Some(_) => return Err(malformed("subset_by_index")),
                };
                if name == "eigh" {
                    Params::Eigh {
                        lower: boolean(get("lower")?, "lower")?,
                        sort_eigenvalues: boolean(get("sort_eigenvalues")?, "sort_eigenvalues")?,
                        subset_by_index,
                        algorithm: algorithm
                            .map(|a| {
                                EighImplementation::from_name(a)
                                    .ok_or_else(|| malformed(format!("eigh algorithm {a}")))
                            })
                            .transpose()?,
                    }
                } else {
                    Params::Svd {
                        full_matrices: boolean(get("full_matrices")?, "full_matrices")?,
                        compute_uv: boolean(get("compute_uv")?, "compute_uv")?,
                        subset_by_index,
                        algorithm: algorithm
                            .map(|a| {
                                SvdAlgorithm::from_name(a)
                                    .ok_or_else(|| malformed(format!("svd algorithm {a}")))
                            })
                            .transpose()?,
                    }
                }
            }
            "cond" => Params::Cond {
                branches: array(get("branches")?, "branches")?
                    .iter()
                    .map(|b| self.sub_function(b))
                    .collect::<Result<_>>()?,
            },
            "while" => Params::While {
                cond: self.sub_function(get("cond_jaxpr")?)?,
                body: self.sub_function(get("body_jaxpr")?)?,
                cond_nconsts: uint(get("cond_nconsts")?, "cond_nconsts")?,
                body_nconsts: uint(get("body_nconsts")?, "body_nconsts")?,
            },
            "scan" => Params::Scan {
                body: self.sub_function(get("jaxpr")?)?,
                length: uint(get("length")?, "length")?,
                reverse: boolean(get("reverse")?, "reverse")?,
                num_consts: uint(get("num_consts")?, "num_consts")?,
                num_carry: uint(get("num_carry")?, "num_carry")?,
            },
            _ => {
                // Elementwise and other primitives without parameters in
                // ruxla. JAX's optional parameters must have their default.
                for k in ["accuracy", "out_dtype"] {
                    null(k)?;
                }
                for (k, v) in p {
                    if !matches!(k.as_str(), "accuracy" | "out_dtype") && !is_opaque(v) {
                        return Err(unsupported(name, format!("parameter {k} = {}", short(v))));
                    }
                }
                Params::None
            }
        })
    }
}

/// JAX's elementwise primitives broadcast scalars and dimensions of size 1
/// (`lt x 4:i32[]` for `x: i32[4, 4]`, `mul x y` for `x: f32[4]` and `y:
/// f32[1]`), but ruxla's want operands of the same shape: if the primitive
/// rejects the inputs and they broadcast to a common shape, they are
/// broadcast to it (with equations appended to `eqns`).
fn broadcast_scalars(prim: &Prim, params: &Params, inputs: &mut [Atom], eqns: &mut Vec<Eqn>) {
    let avals: Vec<AVal> = inputs.iter().map(Atom::aval).collect();
    if inputs.len() < 2 || prim.abstract_eval(&avals, params).is_ok() {
        return;
    }
    let rank = avals.iter().map(|a| a.shape.rank()).max().unwrap_or(0);
    let mut dims = vec![1usize; rank];
    for a in &avals {
        let r = a.shape.rank();
        if r == 0 {
            continue;
        }
        if r != rank {
            return;
        }
        for (d, &n) in dims.iter_mut().zip(a.shape.dims()) {
            if n != 1 {
                if *d != 1 && *d != n {
                    return;
                }
                *d = n;
            }
        }
    }
    let shape = Shape::from(dims);
    for x in inputs.iter_mut() {
        let a = x.aval();
        if a.shape == shape {
            continue;
        }
        let out = Var::new(AVal::new(shape.clone(), a.dtype));
        let broadcast_dimensions = (0..a.shape.rank()).collect();
        eqns.push(Eqn {
            prim: ruxla_prims::BROADCAST_IN_DIM,
            inputs: vec![x.clone()],
            params: Params::BroadcastInDim {
                shape: shape.clone(),
                broadcast_dimensions,
            },
            outputs: vec![out.clone()],
            loc: None,
        });
        *x = Atom::Var(out);
    }
}

/// A parameter that ruxla does not use (shardings, layouts).
fn is_opaque(v: &Value) -> bool {
    v.is_null() || v.get("opaque").is_some()
}

fn pairs(v: &Value) -> Result<Vec<(i64, i64)>> {
    array(v, "padding")?
        .iter()
        .map(|t| match &array(t, "padding")?[..] {
            [lo, hi] => Ok((int(lo, "padding")?, int(hi, "padding")?)),
            _ => Err(malformed("padding")),
        })
        .collect()
}

fn opt_dtype(v: Option<&Value>) -> Result<Option<DType>> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(v) => dtype(v).map(Some),
    }
}

fn precision(prim: &str, v: Option<&Value>) -> Result<Precision> {
    let one = |v: &Value| -> Result<Precision> {
        Ok(match v {
            Value::Null => Precision::Default,
            Value::String(s) if s == "DEFAULT" => Precision::Default,
            Value::String(s) if s == "HIGH" => Precision::High,
            Value::String(s) if s == "HIGHEST" => Precision::Highest,
            v => return Err(unsupported(prim, format!("precision {}", short(v)))),
        })
    };
    match v {
        None | Some(Value::Null) => Ok(Precision::Default),
        Some(Value::Array(ps)) => {
            let ps = ps.iter().map(one).collect::<Result<Vec<_>>>()?;
            Ok(ps.into_iter().max_by_key(|p| *p as u8).unwrap_or_default())
        }
        Some(v) => one(v),
    }
}

fn mode(prim: &str, v: &Value) -> Result<GatherScatterMode> {
    Ok(match v {
        Value::String(s) if s == "CLIP" => GatherScatterMode::Clip,
        Value::String(s) if s == "FILL_OR_DROP" => GatherScatterMode::FillOrDrop,
        Value::String(s) if s == "PROMISE_IN_BOUNDS" => GatherScatterMode::PromiseInBounds,
        Value::Number(n) if n.as_u64() == Some(0) => GatherScatterMode::Clip,
        Value::Number(n) if n.as_u64() == Some(1) => GatherScatterMode::FillOrDrop,
        Value::Number(n) if n.as_u64() == Some(2) => GatherScatterMode::PromiseInBounds,
        v => return Err(unsupported(prim, format!("mode {}", short(v)))),
    })
}

/// The primitive named `name`, if ruxla has it.
pub fn primitive(name: &str) -> Option<Prim> {
    ruxla_prims::by_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_decodes() {
        assert_eq!(base64("").unwrap(), b"");
        assert_eq!(base64("Zg==").unwrap(), b"f");
        assert_eq!(base64("Zm8=").unwrap(), b"fo");
        assert_eq!(base64("Zm9v").unwrap(), b"foo");
        assert_eq!(base64("AACAPw==").unwrap(), 1.0f32.to_le_bytes());
        assert!(base64("Zm9").is_err());
    }

    #[test]
    fn rejects_unknown_primitives() {
        let doc = r#"{"format_version": 1, "function": {
            "invars": [{"id": 0, "dtype": "f32", "shape": []}], "constvars": [],
            "eqns": [{"prim": "frobnicate", "inputs": [{"var": 0}],
                      "outputs": [{"id": 1, "dtype": "f32", "shape": []}], "params": {}}],
            "outvars": [{"var": 1}]}}"#;
        let e = from_json(doc).unwrap_err();
        assert!(e.to_string().contains("frobnicate"), "{e}");
    }

    #[test]
    fn checks_types() {
        // The output is declared i32, but `sin` gives f32.
        let doc = r#"{"format_version": 1, "function": {
            "invars": [{"id": 0, "dtype": "f32", "shape": []}], "constvars": [],
            "eqns": [{"prim": "sin", "inputs": [{"var": 0}],
                      "outputs": [{"id": 1, "dtype": "i32", "shape": []}], "params": {}}],
            "outvars": [{"var": 1}]}}"#;
        assert!(matches!(from_json(doc), Err(Error::Ir(_))));
    }

    #[test]
    fn reads_constants_and_literals() {
        // c + 2.0 with the constant c = [1.0, 3.0].
        let doc = r#"{"format_version": 1, "function": {
            "invars": [], "constvars": [{"id": 0, "dtype": "f32", "shape": [2], "data": "AACAPwAAQEA="}],
            "eqns": [{"prim": "add", "inputs": [{"var": 0}, {"lit": "AAAAQA==", "dtype": "f32"}],
                      "outputs": [{"id": 1, "dtype": "f32", "shape": [2]}], "params": {}}],
            "outvars": [{"var": 1}]}}"#;
        let f = from_json(doc).unwrap();
        let out = ruxla_interp::eval(&f, &[]).unwrap();
        assert_eq!(out[0].to_vec::<f32>().unwrap(), [3.0, 5.0]);
    }

    #[test]
    fn reads_linear_algebra() {
        // `lax.linalg.qr(x, pivoting=True, full_matrices=False)` and
        // `jnp.linalg.eigh(s)`, as `ruxla.export_jaxpr` writes them.
        let doc = r#"{"format_version": 1, "function": {
            "invars": [{"id": 0, "dtype": "f32", "shape": [4, 3]},
                       {"id": 1, "dtype": "f32", "shape": [3, 3]}], "constvars": [],
            "eqns": [
              {"prim": "qr", "inputs": [{"var": 0}],
               "outputs": [{"id": 2, "dtype": "f32", "shape": [4, 3]},
                           {"id": 3, "dtype": "f32", "shape": [3, 3]},
                           {"id": 4, "dtype": "i32", "shape": [3]}],
               "params": {"pivoting": true, "full_matrices": false, "use_magma": null}},
              {"prim": "eigh", "inputs": [{"var": 1}],
               "outputs": [{"id": 5, "dtype": "f32", "shape": [3, 3]},
                           {"id": 6, "dtype": "f32", "shape": [3]}],
               "params": {"lower": true, "sort_eigenvalues": true,
                          "subset_by_index": null, "algorithm": null}}],
            "outvars": [{"var": 4}, {"var": 6}]}}"#;
        let f = from_json(doc).unwrap();
        let x = ruxla_ir::HostArray::from_vec(
            vec![
                1.0f32, 0.0, 5.0, 2.0, 0.1, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            ],
            [4, 3],
        );
        let s = ruxla_ir::HostArray::from_vec(
            vec![2.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 3.0],
            [3, 3],
        );
        let out = ruxla_interp::eval(&f, &[x, s]).unwrap();
        assert_eq!(out[0].to_vec::<i32>().unwrap(), [2, 0, 1]);
        assert_eq!(out[1].to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0]);
        // A subset of the eigenvalues (which JAX computes on TPU only).
        let partial = doc
            .replace(r#""subset_by_index": null"#, r#""subset_by_index": [1, 3]"#)
            .replace(
                r#"{"id": 5, "dtype": "f32", "shape": [3, 3]}"#,
                r#"{"id": 5, "dtype": "f32", "shape": [3, 2]}"#,
            )
            .replace(
                r#"{"id": 6, "dtype": "f32", "shape": [3]}"#,
                r#"{"id": 6, "dtype": "f32", "shape": [2]}"#,
            );
        let f = from_json(&partial).unwrap();
        let s = ruxla_ir::HostArray::from_vec(
            vec![2.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 3.0],
            [3, 3],
        );
        let x = ruxla_ir::HostArray::from_vec(vec![0.0f32; 12], [4, 3]);
        let out = ruxla_interp::eval(&f, &[x, s]).unwrap();
        assert_eq!(out[1].to_vec::<f32>().unwrap(), [2.0, 3.0]);
        // JAX's names of the algorithms.
        let jacobi = doc.replace(r#""algorithm": null"#, r#""algorithm": "JACOBI""#);
        let f = from_json(&jacobi).unwrap();
        assert!(matches!(
            f.eqns[1].params,
            Params::Eigh {
                algorithm: Some(EighImplementation::Jacobi),
                ..
            }
        ));
    }
}
