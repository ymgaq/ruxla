//! Printing functions in the jaxpr format.

use std::collections::HashMap;
use std::fmt::{self, Write};

use ruxla_kernels::Value;
use ruxla_kernels::array::GatherScatterMode;

use crate::function::{Atom, Eqn, Function, Params, Precision, RoundingMethod, SelectPrim, Var};

impl fmt::Display for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut p = Printer::default();
        p.function(self, 0)?;
        f.write_str(&p.out)
    }
}

/// Names variables `a`, ..., `z`, `ba`, ... in order of appearance.
#[derive(Default)]
struct Printer {
    out: String,
    names: HashMap<u64, String>,
}

enum Entry<'a> {
    Text(String),
    Function(&'a Function),
    Functions(Vec<&'a Function>),
}

impl Printer {
    fn name(&mut self, v: &Var) -> String {
        let n = self.names.len();
        self.names
            .entry(v.id())
            .or_insert_with(|| alphabetic(n))
            .clone()
    }

    fn binder(&mut self, v: &Var) -> String {
        format!("{}:{}", self.name(v), v.aval())
    }

    fn atom(&mut self, a: &Atom) -> String {
        match a {
            Atom::Var(v) => self.name(v),
            Atom::Lit(l) => format!("{}:{}", scalar(l.value().get(0)), l.value().aval()),
        }
    }

    fn function(&mut self, f: &Function, indent: usize) -> fmt::Result {
        let consts: Vec<String> = f.constvars.iter().map(|(v, _)| self.binder(v)).collect();
        let ins: Vec<String> = f.invars.iter().map(|v| self.binder(v)).collect();
        let sep = |v: &[String]| {
            if v.is_empty() {
                String::new()
            } else {
                format!(" {}", v.join(" "))
            }
        };
        write!(self.out, "{{ lambda{} ;{}. let", sep(&consts), sep(&ins))?;
        for eqn in &f.eqns {
            write!(self.out, "\n{:w$}", "", w = indent + 4)?;
            self.eqn(eqn, indent + 4)?;
        }
        let outs: Vec<String> = f.outvars.iter().map(|a| self.atom(a)).collect();
        let trailing = if outs.len() == 1 { "," } else { "" };
        write!(
            self.out,
            "\n{:w$}in ({}{trailing}) }}",
            "",
            outs.join(", "),
            w = indent + 2
        )
    }

    fn eqn(&mut self, eqn: &Eqn, indent: usize) -> fmt::Result {
        let outs: Vec<String> = eqn.outputs.iter().map(|v| self.binder(v)).collect();
        write!(self.out, "{} = {}", outs.join(" "), eqn.prim)?;
        self.params(&eqn.params, indent)?;
        for a in &eqn.inputs {
            let s = self.atom(a);
            write!(self.out, " {s}")?;
        }
        Ok(())
    }

    fn params(&mut self, params: &Params, indent: usize) -> fmt::Result {
        let entries: Vec<(&str, String)> = match params {
            Params::None => return Ok(()),
            Params::Convert { new_dtype } => vec![("new_dtype", new_dtype.to_string())],
            Params::Extern { name, module, .. } => vec![
                ("name", name.clone()),
                ("module", format!("<{} bytes>", module.len())),
            ],
            Params::Round { method } => vec![(
                "rounding_method",
                String::from(match method {
                    RoundingMethod::AwayFromZero => "AWAY_FROM_ZERO",
                    RoundingMethod::ToNearestEven => "TO_NEAREST_EVEN",
                }),
            )],
            Params::IntegerPow { y } => vec![("y", y.to_string())],
            Params::BroadcastInDim {
                shape,
                broadcast_dimensions,
            } => vec![
                ("broadcast_dimensions", tuple(broadcast_dimensions)),
                ("shape", tuple(shape)),
            ],
            Params::Reshape { new_sizes } => vec![("new_sizes", tuple(new_sizes))],
            Params::Transpose { permutation } => vec![("permutation", tuple(permutation))],
            Params::Reduce { axes } => vec![("axes", tuple(axes))],
            Params::ArgMinMax { axis, index_dtype } => {
                vec![
                    ("axes", tuple(&[*axis])),
                    ("index_dtype", index_dtype.to_string()),
                ]
            }
            Params::DotGeneral {
                dimension_numbers: d,
                precision,
                preferred_element_type,
            } => vec![
                (
                    "dimension_numbers",
                    format!(
                        "(({}, {}), ({}, {}))",
                        list(&d.lhs_contracting),
                        list(&d.rhs_contracting),
                        list(&d.lhs_batch),
                        list(&d.rhs_batch)
                    ),
                ),
                ("precision", precision_name(*precision)),
                (
                    "preferred_element_type",
                    preferred_element_type.map_or(String::from("None"), |d| d.to_string()),
                ),
            ],
            Params::ConvGeneralDilated {
                window_strides,
                padding,
                lhs_dilation,
                rhs_dilation,
                dimension_numbers: d,
                feature_group_count,
                batch_group_count,
                precision,
                preferred_element_type,
            } => vec![
                ("batch_group_count", batch_group_count.to_string()),
                (
                    "dimension_numbers",
                    format!(
                        "ConvDimensionNumbers(lhs_spec={}, rhs_spec={}, out_spec={})",
                        tuple(&d.lhs_spec),
                        tuple(&d.rhs_spec),
                        tuple(&d.out_spec)
                    ),
                ),
                ("feature_group_count", feature_group_count.to_string()),
                ("lhs_dilation", tuple(lhs_dilation)),
                ("padding", pairs(padding)),
                ("precision", precision_name(*precision)),
                (
                    "preferred_element_type",
                    preferred_element_type.map_or(String::from("None"), |d| d.to_string()),
                ),
                ("rhs_dilation", tuple(rhs_dilation)),
                ("window_strides", tuple(window_strides)),
            ],
            Params::ReduceWindow {
                window_dimensions,
                window_strides,
                padding,
                base_dilation,
                window_dilation,
            } => vec![
                ("base_dilation", tuple(base_dilation)),
                ("padding", pairs(padding)),
                ("window_dilation", tuple(window_dilation)),
                ("window_dimensions", tuple(window_dimensions)),
                ("window_strides", tuple(window_strides)),
            ],
            Params::SelectAndScatterAdd {
                select_prim,
                window_dimensions,
                window_strides,
                padding,
            } => vec![
                ("padding", pairs(padding)),
                ("select_prim", select_name(*select_prim)),
                ("window_dimensions", tuple(window_dimensions)),
                ("window_strides", tuple(window_strides)),
            ],
            Params::SelectAndGatherAdd {
                select_prim,
                window_dimensions,
                window_strides,
                padding,
                base_dilation,
                window_dilation,
            } => vec![
                ("base_dilation", tuple(base_dilation)),
                ("padding", pairs(padding)),
                ("select_prim", select_name(*select_prim)),
                ("window_dilation", tuple(window_dilation)),
                ("window_dimensions", tuple(window_dimensions)),
                ("window_strides", tuple(window_strides)),
            ],
            Params::Iota {
                dtype,
                shape,
                dimension,
            } => vec![
                ("dimension", dimension.to_string()),
                ("dtype", dtype.to_string()),
                ("shape", tuple(shape)),
            ],
            Params::Slice {
                start_indices,
                limit_indices,
                strides,
            } => vec![
                ("limit_indices", tuple(limit_indices)),
                ("start_indices", tuple(start_indices)),
                (
                    "strides",
                    if strides.iter().all(|&s| s == 1) {
                        String::from("None")
                    } else {
                        tuple(strides)
                    },
                ),
            ],
            Params::DynamicSlice { slice_sizes } => vec![("slice_sizes", tuple(slice_sizes))],
            Params::Concatenate { dimension } => vec![("dimension", dimension.to_string())],
            Params::Pad { padding_config } => {
                let items: Vec<String> = padding_config
                    .iter()
                    .map(|(l, h, i)| format!("({l}, {h}, {i})"))
                    .collect();
                let trailing = if items.len() == 1 { "," } else { "" };
                vec![(
                    "padding_config",
                    format!("({}{trailing})", items.join(", ")),
                )]
            }
            Params::Rev { dimensions } => vec![("dimensions", tuple(dimensions))],
            Params::Sort {
                dimension,
                is_stable,
                num_keys,
            } => vec![
                ("dimension", dimension.to_string()),
                ("is_stable", py_bool(*is_stable)),
                ("num_keys", num_keys.to_string()),
            ],
            Params::Cumulative { axis, reverse } => {
                vec![("axis", axis.to_string()), ("reverse", py_bool(*reverse))]
            }
            // JAX prints the integer value of the `FftType` enum.
            Params::Fft {
                fft_type,
                fft_lengths,
            } => vec![
                ("fft_lengths", tuple(fft_lengths)),
                ("fft_type", fft_type.index().to_string()),
            ],
            Params::TopK { k, axis, is_stable } => vec![
                ("axis", axis.to_string()),
                ("is_stable", py_bool(*is_stable)),
                ("k", k.to_string()),
            ],
            Params::TriangularSolve {
                left_side,
                lower,
                transpose_a,
                conjugate_a,
                unit_diagonal,
            } => vec![
                ("conjugate_a", py_bool(*conjugate_a)),
                ("left_side", py_bool(*left_side)),
                ("lower", py_bool(*lower)),
                ("transpose_a", py_bool(*transpose_a)),
                ("unit_diagonal", py_bool(*unit_diagonal)),
            ],
            Params::LuPivotsToPermutation { permutation_size } => {
                vec![("permutation_size", permutation_size.to_string())]
            }
            Params::Qr {
                full_matrices,
                pivoting,
            } => vec![
                ("full_matrices", py_bool(*full_matrices)),
                ("pivoting", py_bool(*pivoting)),
                ("use_magma", String::from("None")),
            ],
            Params::Eigh {
                lower,
                sort_eigenvalues,
                subset_by_index,
                algorithm,
            } => vec![
                (
                    "algorithm",
                    algorithm.map_or_else(
                        || String::from("None"),
                        |a| format!("EighImplementation.{}", a.name()),
                    ),
                ),
                ("lower", py_bool(*lower)),
                ("sort_eigenvalues", py_bool(*sort_eigenvalues)),
                ("subset_by_index", py_range(*subset_by_index)),
            ],
            Params::Schur {
                compute_schur_vectors,
            } => vec![
                ("compute_schur_vectors", py_bool(*compute_schur_vectors)),
                ("select_callable", String::from("None")),
                ("sort_eig_vals", String::from("False")),
            ],
            Params::Ormqr { left, transpose } => {
                vec![("left", py_bool(*left)), ("transpose", py_bool(*transpose))]
            }
            Params::SymmetricProduct { alpha, beta } => {
                vec![
                    ("alpha", format!("{alpha:?}")),
                    ("beta", format!("{beta:?}")),
                ]
            }
            Params::HostCallback { callback, .. } => {
                vec![("callback", callback.name().to_string())]
            }
            Params::Tridiagonal { lower } => vec![("lower", py_bool(*lower))],
            Params::TridiagonalSolve { perturb_singular } => {
                vec![("perturb_singular", py_bool(*perturb_singular))]
            }
            Params::Eig {
                compute_left_eigenvectors,
                compute_right_eigenvectors,
                enable_eigvec_derivs,
            } => vec![
                (
                    "compute_left_eigenvectors",
                    py_bool(*compute_left_eigenvectors),
                ),
                (
                    "compute_right_eigenvectors",
                    py_bool(*compute_right_eigenvectors),
                ),
                ("enable_eigvec_derivs", py_bool(*enable_eigvec_derivs)),
                ("implementation", String::from("None")),
            ],
            Params::Svd {
                full_matrices,
                compute_uv,
                subset_by_index,
                algorithm,
            } => vec![
                (
                    "algorithm",
                    algorithm.map_or_else(
                        || String::from("None"),
                        |a| format!("SvdAlgorithm.{}", a.name()),
                    ),
                ),
                ("compute_uv", py_bool(*compute_uv)),
                ("full_matrices", py_bool(*full_matrices)),
                ("subset_by_index", py_range(*subset_by_index)),
            ],
            Params::Gather {
                dimension_numbers: d,
                slice_sizes,
                mode,
                indices_are_sorted,
                unique_indices,
            } => vec![
                (
                    "dimension_numbers",
                    format!(
                        "GatherDimensionNumbers(offset_dims={}, collapsed_slice_dims={}, start_index_map={}, \
                         operand_batching_dims={}, start_indices_batching_dims={})",
                        tuple(&d.offset_dims),
                        tuple(&d.collapsed_slice_dims),
                        tuple(&d.start_index_map),
                        tuple(&d.operand_batching_dims),
                        tuple(&d.start_indices_batching_dims)
                    ),
                ),
                ("fill_value", String::from("None")),
                ("indices_are_sorted", py_bool(*indices_are_sorted)),
                ("mode", mode_name(*mode)),
                ("slice_sizes", tuple(slice_sizes)),
                ("unique_indices", py_bool(*unique_indices)),
            ],
            Params::Scatter {
                dimension_numbers: d,
                mode,
                indices_are_sorted,
                unique_indices,
            } => vec![
                (
                    "dimension_numbers",
                    format!(
                        "ScatterDimensionNumbers(update_window_dims={}, inserted_window_dims={}, \
                         scatter_dims_to_operand_dims={}, operand_batching_dims={}, \
                         scatter_indices_batching_dims={})",
                        tuple(&d.update_window_dims),
                        tuple(&d.inserted_window_dims),
                        tuple(&d.scatter_dims_to_operand_dims),
                        tuple(&d.operand_batching_dims),
                        tuple(&d.scatter_indices_batching_dims)
                    ),
                ),
                ("indices_are_sorted", py_bool(*indices_are_sorted)),
                ("mode", mode_name(*mode)),
                ("unique_indices", py_bool(*unique_indices)),
            ],
            Params::Cond { branches } => {
                return self.multiline(
                    vec![(
                        "branches",
                        Entry::Functions(branches.iter().map(AsRef::as_ref).collect()),
                    )],
                    indent,
                );
            }
            Params::While {
                cond,
                body,
                cond_nconsts,
                body_nconsts,
            } => {
                return self.multiline(
                    vec![
                        ("body_jaxpr", Entry::Function(body)),
                        ("body_nconsts", Entry::Text(body_nconsts.to_string())),
                        ("cond_jaxpr", Entry::Function(cond)),
                        ("cond_nconsts", Entry::Text(cond_nconsts.to_string())),
                    ],
                    indent,
                );
            }
            Params::Scan {
                body,
                length,
                reverse,
                num_consts,
                num_carry,
            } => {
                return self.multiline(
                    vec![
                        ("jaxpr", Entry::Function(body)),
                        ("length", Entry::Text(length.to_string())),
                        ("num_carry", Entry::Text(num_carry.to_string())),
                        ("num_consts", Entry::Text(num_consts.to_string())),
                        ("reverse", Entry::Text(py_bool(*reverse))),
                    ],
                    indent,
                );
            }
            Params::CustomJvp {
                call,
                jvp,
                num_consts,
            } => {
                return self.multiline(
                    vec![
                        ("call_jaxpr", Entry::Function(call)),
                        ("jvp", Entry::Function(jvp)),
                        ("num_consts", Entry::Text(num_consts.to_string())),
                    ],
                    indent,
                );
            }
            Params::CustomVjp {
                call,
                fwd,
                bwd,
                num_consts,
            } => {
                return self.multiline(
                    vec![
                        ("bwd", Entry::Function(bwd)),
                        ("call_jaxpr", Entry::Function(call)),
                        ("fwd", Entry::Function(fwd)),
                        ("num_consts", Entry::Text(num_consts.to_string())),
                    ],
                    indent,
                );
            }
            Params::CustomLin { bwd, num_res } => {
                return self.multiline(
                    vec![
                        ("bwd", Entry::Function(bwd)),
                        ("num_res", Entry::Text(num_res.to_string())),
                    ],
                    indent,
                );
            }
            Params::Checkpoint { body } => {
                return self.multiline(
                    vec![
                        ("jaxpr", Entry::Function(body)),
                        ("prevent_cse", Entry::Text(py_bool(true))),
                    ],
                    indent,
                );
            }
            Params::Jit { name, body } => {
                return self.multiline(
                    vec![
                        ("jaxpr", Entry::Function(body)),
                        ("name", Entry::Text(name.clone())),
                    ],
                    indent,
                );
            }
        };
        let joined: Vec<String> = entries.iter().map(|(k, v)| format!("{k}={v}")).collect();
        write!(self.out, "[{}]", joined.join(" "))
    }

    fn multiline(&mut self, entries: Vec<(&str, Entry<'_>)>, indent: usize) -> fmt::Result {
        let pad = " ".repeat(indent + 2);
        self.out.push('[');
        for (name, entry) in entries {
            write!(self.out, "\n{pad}{name}=")?;
            match entry {
                Entry::Text(t) => self.out.push_str(&t),
                Entry::Function(f) => self.function(f, indent + 2)?,
                Entry::Functions(fs) => {
                    self.out.push('(');
                    for f in fs {
                        write!(self.out, "\n{pad}  ")?;
                        self.function(f, indent + 4)?;
                    }
                    write!(self.out, "\n{pad})")?;
                }
            }
        }
        write!(self.out, "\n{:indent$}]", "")
    }
}

fn scalar(v: Value) -> String {
    match v {
        Value::Bool(b) => py_bool(b),
        Value::Int(i) => i.to_string(),
        Value::UInt(u) => u.to_string(),
        Value::Float(f) => format!("{f:?}"),
        // As Python prints complex numbers.
        Value::Complex(re, im) => {
            let sign = if im.is_sign_negative() { "-" } else { "+" };
            format!("({re:?}{sign}{:?}j)", im.abs())
        }
    }
}

fn mode_name(mode: GatherScatterMode) -> String {
    String::from(match mode {
        GatherScatterMode::Clip => "GatherScatterMode.CLIP",
        GatherScatterMode::FillOrDrop => "GatherScatterMode.FILL_OR_DROP",
        GatherScatterMode::PromiseInBounds => "GatherScatterMode.PROMISE_IN_BOUNDS",
    })
}

fn alphabetic(mut n: usize) -> String {
    let mut digits = Vec::new();
    loop {
        digits.push(b'a' + (n % 26) as u8);
        n /= 26;
        if n == 0 {
            break;
        }
    }
    digits.reverse();
    String::from_utf8(digits).expect("ASCII")
}

/// `None` or a Python pair `(start, end)`.
fn py_range(range: Option<(usize, usize)>) -> String {
    range.map_or_else(|| String::from("None"), |(a, b)| format!("({a}, {b})"))
}

fn py_bool(b: bool) -> String {
    String::from(if b { "True" } else { "False" })
}

fn tuple(items: &[usize]) -> String {
    match items {
        [x] => format!("({x},)"),
        _ => format!(
            "({})",
            items
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn precision_name(precision: Precision) -> String {
    String::from(match precision {
        Precision::Default => "None",
        Precision::High => "HIGH",
        Precision::Highest => "HIGHEST",
    })
}

fn select_name(select_prim: SelectPrim) -> String {
    String::from(match select_prim {
        SelectPrim::Ge => "ge",
        SelectPrim::Le => "le",
    })
}

/// Formats `(low, high)` pairs as a Python tuple of tuples.
fn pairs(items: &[(i64, i64)]) -> String {
    let parts: Vec<String> = items.iter().map(|(l, h)| format!("({l}, {h})")).collect();
    let trailing = if parts.len() == 1 { "," } else { "" };
    format!("({}{trailing})", parts.join(", "))
}

fn list(items: &[usize]) -> String {
    format!(
        "[{}]",
        items
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_tuples() {
        assert_eq!(alphabetic(0), "a");
        assert_eq!(alphabetic(26), "ba");
        assert_eq!(tuple(&[3]), "(3,)");
        assert_eq!(tuple(&[]), "()");
        assert_eq!(list(&[1, 2]), "[1, 2]");
        assert_eq!(pairs(&[(1, -1)]), "((1, -1),)");
        assert_eq!(pairs(&[]), "()");
        assert_eq!(scalar(Value::Complex(1.0, -2.5)), "(1.0-2.5j)");
    }
}
