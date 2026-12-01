//! A binary serialization of functions.
//!
//! The format starts with the magic bytes `RXIR` and a format version.
//! Variables are numbered in order of first appearance, so functions that
//! differ only in variable ids serialize to the same bytes (usable as cache
//! keys); they get fresh ids when read back. Primitives are stored by name
//! and resolved with a lookup function (normally `ruxla_prims::by_name`).
//!
//! # Examples
//!
//! ```
//! use ruxla_ir::{AVal, DType, Function, Var, serialize};
//!
//! let x = Var::new(AVal::new([2], DType::F32));
//! let f = Function { invars: vec![x.clone()], outvars: vec![x.into()], ..Function::default() };
//! let g = serialize::from_bytes(&serialize::to_bytes(&f), &|_| None).unwrap();
//! assert_eq!(g.to_string(), f.to_string());
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use ruxla_kernels::DType;
use ruxla_kernels::array::{DotDims, GatherDims, GatherScatterMode, ScatterDims};
use ruxla_kernels::fft::FftType;
use ruxla_kernels::window::ConvDims;

use crate::error::{Error, Result};
use crate::function::{
    Atom, EighImplementation, Eqn, Function, Literal, Params, Precision, RoundingMethod,
    SelectPrim, SvdAlgorithm, Var,
};
use crate::host::HostArray;
use crate::primitive::Prim;
use crate::shape::{AVal, Shape};

const MAGIC: &[u8; 4] = b"RXIR";

/// The version of the format written by [`to_bytes`].
pub const FORMAT_VERSION: u32 = 1;

/// Serializes a function.
pub fn to_bytes(f: &Function) -> Vec<u8> {
    let mut w = Writer::default();
    w.buf.extend_from_slice(MAGIC);
    w.u32(FORMAT_VERSION);
    w.function(f);
    w.buf
}

/// Reads a function written by [`to_bytes`], resolving primitives by name.
///
/// # Errors
///
/// Returns [`Error::Malformed`] if the bytes are not a function of this
/// format version, or name an unknown primitive.
pub fn from_bytes(bytes: &[u8], lookup: &dyn Fn(&str) -> Option<Prim>) -> Result<Function> {
    let mut r = Reader {
        bytes,
        pos: 0,
        vars: HashMap::new(),
        lookup,
    };
    if r.take(4)? != MAGIC {
        return Err(Error::Malformed(String::from(
            "not a serialized ruxla function",
        )));
    }
    let version = r.u32()?;
    if version != FORMAT_VERSION {
        return Err(Error::Malformed(format!(
            "format version {version}; this build reads version {FORMAT_VERSION}"
        )));
    }
    let f = r.function()?;
    if r.pos != bytes.len() {
        return Err(Error::Malformed(String::from("trailing bytes")));
    }
    Ok(f)
}

#[derive(Default)]
struct Writer {
    buf: Vec<u8>,
    vars: HashMap<u64, u64>,
}

impl Writer {
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }
    fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }
    fn usizes(&mut self, v: &[usize]) {
        self.usize(v.len());
        v.iter().for_each(|&x| self.usize(x));
    }
    fn pairs(&mut self, v: &[(i64, i64)]) {
        self.usize(v.len());
        for &(lo, hi) in v {
            self.i64(lo);
            self.i64(hi);
        }
    }
    fn precision(&mut self, p: Precision) {
        self.u8(match p {
            Precision::Default => 0,
            Precision::High => 1,
            Precision::Highest => 2,
        });
    }
    fn opt_dtype(&mut self, d: Option<DType>) {
        match d {
            None => self.u8(0),
            Some(d) => {
                self.u8(1);
                self.dtype(d);
            }
        }
    }
    fn select_prim(&mut self, p: SelectPrim) {
        self.u8(match p {
            SelectPrim::Ge => 0,
            SelectPrim::Le => 1,
        });
    }
    fn str(&mut self, s: &str) {
        self.usize(s.len());
        self.buf.extend_from_slice(s.as_bytes());
    }
    fn dtype(&mut self, d: DType) {
        self.str(d.name());
    }
    fn aval(&mut self, a: &AVal) {
        self.dtype(a.dtype);
        self.usizes(&a.shape);
    }
    fn var(&mut self, v: &Var) {
        let next = self.vars.len() as u64;
        let i = *self.vars.entry(v.id()).or_insert(next);
        self.u64(i);
        self.aval(v.aval());
    }
    fn host(&mut self, h: &HostArray) {
        self.aval(&h.aval());
        // Elements in little-endian order.
        let size = h.dtype().size_in_bytes();
        let mut bytes = h.to_bytes();
        if cfg!(target_endian = "big") {
            bytes.chunks_exact_mut(size).for_each(<[u8]>::reverse);
        }
        self.usize(bytes.len());
        self.buf.extend_from_slice(&bytes);
    }
    fn atom(&mut self, a: &Atom) {
        match a {
            Atom::Var(v) => {
                self.u8(0);
                self.var(v);
            }
            Atom::Lit(l) => {
                self.u8(1);
                self.host(l.value());
            }
        }
    }
    fn function(&mut self, f: &Function) {
        self.usize(f.constvars.len());
        for (v, h) in &f.constvars {
            self.var(v);
            self.host(h);
        }
        self.usize(f.invars.len());
        f.invars.iter().for_each(|v| self.var(v));
        self.usize(f.eqns.len());
        for e in &f.eqns {
            self.str(e.prim.name());
            self.usize(e.inputs.len());
            e.inputs.iter().for_each(|a| self.atom(a));
            self.params(&e.params);
            self.usize(e.outputs.len());
            e.outputs.iter().for_each(|v| self.var(v));
        }
        self.usize(f.outvars.len());
        f.outvars.iter().for_each(|a| self.atom(a));
    }
    fn mode(&mut self, m: GatherScatterMode) {
        self.u8(match m {
            GatherScatterMode::Clip => 0,
            GatherScatterMode::FillOrDrop => 1,
            GatherScatterMode::PromiseInBounds => 2,
        });
    }
    fn params(&mut self, p: &Params) {
        match p {
            Params::None => self.u8(0),
            Params::Convert { new_dtype } => {
                self.u8(1);
                self.dtype(*new_dtype);
            }
            Params::Round { method } => {
                self.u8(2);
                self.bool(*method == RoundingMethod::ToNearestEven);
            }
            Params::IntegerPow { y } => {
                self.u8(3);
                self.i64(i64::from(*y));
            }
            Params::BroadcastInDim {
                shape,
                broadcast_dimensions,
            } => {
                self.u8(4);
                self.usizes(shape);
                self.usizes(broadcast_dimensions);
            }
            Params::Reshape { new_sizes } => {
                self.u8(5);
                self.usizes(new_sizes);
            }
            Params::Transpose { permutation } => {
                self.u8(6);
                self.usizes(permutation);
            }
            Params::Reduce { axes } => {
                self.u8(7);
                self.usizes(axes);
            }
            Params::ArgMinMax { axis, index_dtype } => {
                self.u8(8);
                self.usize(*axis);
                self.dtype(*index_dtype);
            }
            Params::DotGeneral {
                dimension_numbers: d,
                precision,
                preferred_element_type,
            } => {
                self.u8(9);
                for v in [
                    &d.lhs_contracting,
                    &d.rhs_contracting,
                    &d.lhs_batch,
                    &d.rhs_batch,
                ] {
                    self.usizes(v);
                }
                self.u8(match precision {
                    Precision::Default => 0,
                    Precision::High => 1,
                    Precision::Highest => 2,
                });
                match preferred_element_type {
                    None => self.u8(0),
                    Some(d) => {
                        self.u8(1);
                        self.dtype(*d);
                    }
                }
            }
            Params::Iota {
                dtype,
                shape,
                dimension,
            } => {
                self.u8(10);
                self.dtype(*dtype);
                self.usizes(shape);
                self.usize(*dimension);
            }
            Params::Slice {
                start_indices,
                limit_indices,
                strides,
            } => {
                self.u8(11);
                self.usizes(start_indices);
                self.usizes(limit_indices);
                self.usizes(strides);
            }
            Params::DynamicSlice { slice_sizes } => {
                self.u8(12);
                self.usizes(slice_sizes);
            }
            Params::Concatenate { dimension } => {
                self.u8(13);
                self.usize(*dimension);
            }
            Params::Pad { padding_config } => {
                self.u8(14);
                self.usize(padding_config.len());
                for &(lo, hi, int) in padding_config {
                    self.i64(lo);
                    self.i64(hi);
                    self.usize(int);
                }
            }
            Params::Rev { dimensions } => {
                self.u8(15);
                self.usizes(dimensions);
            }
            Params::Sort {
                dimension,
                is_stable,
                num_keys,
            } => {
                self.u8(23);
                self.usize(*dimension);
                self.bool(*is_stable);
                self.usize(*num_keys);
            }
            Params::Cumulative { axis, reverse } => {
                self.u8(40);
                self.usize(*axis);
                self.bool(*reverse);
            }
            Params::Fft {
                fft_type,
                fft_lengths,
            } => {
                self.u8(80);
                self.u8(fft_type.index());
                self.usizes(fft_lengths);
            }
            Params::TopK { k, axis, is_stable } => {
                self.u8(41);
                self.usize(*k);
                self.usize(*axis);
                self.bool(*is_stable);
            }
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
            } => {
                self.u8(50);
                self.usizes(window_strides);
                self.pairs(padding);
                self.usizes(lhs_dilation);
                self.usizes(rhs_dilation);
                self.usizes(&d.lhs_spec);
                self.usizes(&d.rhs_spec);
                self.usizes(&d.out_spec);
                self.usize(*feature_group_count);
                self.usize(*batch_group_count);
                self.precision(*precision);
                self.opt_dtype(*preferred_element_type);
            }
            Params::ReduceWindow {
                window_dimensions,
                window_strides,
                padding,
                base_dilation,
                window_dilation,
            } => {
                self.u8(51);
                self.usizes(window_dimensions);
                self.usizes(window_strides);
                self.pairs(padding);
                self.usizes(base_dilation);
                self.usizes(window_dilation);
            }
            Params::SelectAndScatterAdd {
                select_prim,
                window_dimensions,
                window_strides,
                padding,
            } => {
                self.u8(52);
                self.select_prim(*select_prim);
                self.usizes(window_dimensions);
                self.usizes(window_strides);
                self.pairs(padding);
            }
            Params::SelectAndGatherAdd {
                select_prim,
                window_dimensions,
                window_strides,
                padding,
                base_dilation,
                window_dilation,
            } => {
                self.u8(53);
                self.select_prim(*select_prim);
                self.usizes(window_dimensions);
                self.usizes(window_strides);
                self.pairs(padding);
                self.usizes(base_dilation);
                self.usizes(window_dilation);
            }
            Params::TriangularSolve {
                left_side,
                lower,
                transpose_a,
                conjugate_a,
                unit_diagonal,
            } => {
                self.u8(70);
                self.bool(*left_side);
                self.bool(*lower);
                self.bool(*transpose_a);
                self.bool(*conjugate_a);
                self.bool(*unit_diagonal);
            }
            Params::LuPivotsToPermutation { permutation_size } => {
                self.u8(71);
                self.usize(*permutation_size);
            }
            Params::Qr {
                full_matrices,
                pivoting,
            } => {
                self.u8(72);
                self.bool(*full_matrices);
                self.bool(*pivoting);
            }
            Params::Eigh {
                lower,
                sort_eigenvalues,
                subset_by_index,
                algorithm,
            } => {
                // Tag 73 is the format without a subset or an algorithm, 82
                // with a subset, 84 with an algorithm (and a subset flag).
                let tag = match (subset_by_index, algorithm) {
                    (None, None) => 73,
                    (Some(_), None) => 82,
                    (_, Some(_)) => 84,
                };
                self.u8(tag);
                self.bool(*lower);
                self.bool(*sort_eigenvalues);
                if tag == 84 {
                    self.bool(subset_by_index.is_some());
                }
                if let Some((start, end)) = subset_by_index {
                    self.usize(*start);
                    self.usize(*end);
                }
                if let Some(a) = algorithm {
                    self.u8(*a as u8);
                }
            }
            Params::Schur {
                compute_schur_vectors,
            } => {
                self.u8(76);
                self.bool(*compute_schur_vectors);
            }
            Params::Ormqr { left, transpose } => {
                self.u8(77);
                self.bool(*left);
                self.bool(*transpose);
            }
            Params::SymmetricProduct { alpha, beta } => {
                self.u8(81);
                self.u64(alpha.to_bits());
                self.u64(beta.to_bits());
            }
            // A Rust function cannot be written: the tag makes reading fail
            // with a clear message.
            Params::HostCallback { callback, .. } => {
                self.u8(86);
                self.usize(callback.name().len());
                for b in callback.name().bytes() {
                    self.u8(b);
                }
            }
            Params::Tridiagonal { lower } => {
                self.u8(79);
                self.bool(*lower);
            }
            Params::TridiagonalSolve { perturb_singular } => {
                self.u8(78);
                self.bool(*perturb_singular);
            }
            Params::Eig {
                compute_left_eigenvectors,
                compute_right_eigenvectors,
                enable_eigvec_derivs,
            } => {
                self.u8(75);
                self.bool(*compute_left_eigenvectors);
                self.bool(*compute_right_eigenvectors);
                self.bool(*enable_eigvec_derivs);
            }
            Params::Svd {
                full_matrices,
                compute_uv,
                subset_by_index,
                algorithm,
            } => {
                // Tag 74 is the format without a subset or an algorithm, 83
                // with a subset, 85 with an algorithm (and a subset flag).
                let tag = match (subset_by_index, algorithm) {
                    (None, None) => 74,
                    (Some(_), None) => 83,
                    (_, Some(_)) => 85,
                };
                self.u8(tag);
                self.bool(*full_matrices);
                self.bool(*compute_uv);
                if tag == 85 {
                    self.bool(subset_by_index.is_some());
                }
                if let Some((start, end)) = subset_by_index {
                    self.usize(*start);
                    self.usize(*end);
                }
                if let Some(a) = algorithm {
                    self.u8(*a as u8);
                }
            }
            Params::Gather {
                dimension_numbers: d,
                slice_sizes,
                mode,
                indices_are_sorted,
                unique_indices,
            } => {
                self.u8(16);
                for v in [
                    &d.offset_dims,
                    &d.collapsed_slice_dims,
                    &d.start_index_map,
                    &d.operand_batching_dims,
                    &d.start_indices_batching_dims,
                    slice_sizes,
                ] {
                    self.usizes(v);
                }
                self.mode(*mode);
                self.bool(*indices_are_sorted);
                self.bool(*unique_indices);
            }
            Params::Scatter {
                dimension_numbers: d,
                mode,
                indices_are_sorted,
                unique_indices,
            } => {
                self.u8(17);
                for v in [
                    &d.update_window_dims,
                    &d.inserted_window_dims,
                    &d.scatter_dims_to_operand_dims,
                    &d.operand_batching_dims,
                    &d.scatter_indices_batching_dims,
                ] {
                    self.usizes(v);
                }
                self.mode(*mode);
                self.bool(*indices_are_sorted);
                self.bool(*unique_indices);
            }
            Params::Cond { branches } => {
                self.u8(18);
                self.usize(branches.len());
                branches.iter().for_each(|b| self.function(b));
            }
            Params::While {
                cond,
                body,
                cond_nconsts,
                body_nconsts,
            } => {
                self.u8(19);
                self.function(cond);
                self.function(body);
                self.usize(*cond_nconsts);
                self.usize(*body_nconsts);
            }
            Params::Scan {
                body,
                length,
                reverse,
                num_consts,
                num_carry,
            } => {
                self.u8(20);
                self.function(body);
                self.usize(*length);
                self.bool(*reverse);
                self.usize(*num_consts);
                self.usize(*num_carry);
            }
            Params::CustomJvp {
                call,
                jvp,
                num_consts,
            } => {
                self.u8(30);
                self.function(call);
                self.function(jvp);
                self.usize(*num_consts);
            }
            Params::CustomVjp {
                call,
                fwd,
                bwd,
                num_consts,
            } => {
                self.u8(31);
                self.function(call);
                self.function(fwd);
                self.function(bwd);
                self.usize(*num_consts);
            }
            Params::CustomLin { bwd, num_res } => {
                self.u8(32);
                self.function(bwd);
                self.usize(*num_res);
            }
            Params::Checkpoint { body } => {
                self.u8(33);
                self.function(body);
            }
            Params::Jit { name, body } => {
                self.u8(21);
                self.str(name);
                self.function(body);
            }
            Params::Extern {
                name,
                module,
                inputs,
                outputs,
            } => {
                self.u8(22);
                self.str(name);
                self.str(module);
                self.usize(inputs.len());
                inputs.iter().for_each(|a| self.aval(a));
                self.usize(outputs.len());
                outputs.iter().for_each(|a| self.aval(a));
            }
        }
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    vars: HashMap<u64, Var>,
    lookup: &'a dyn Fn(&str) -> Option<Prim>,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.bytes.len());
        let end = end.ok_or_else(|| Error::Malformed(String::from("unexpected end of input")))?;
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }
    fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?)
            .map_err(|_| Error::Malformed(String::from("size out of range")))
    }
    /// Reads a length, which cannot exceed the remaining bytes.
    fn len(&mut self) -> Result<usize> {
        let n = self.usize()?;
        if n > self.bytes.len() - self.pos {
            return Err(Error::Malformed(String::from("length exceeds the input")));
        }
        Ok(n)
    }
    fn pairs(&mut self) -> Result<Vec<(i64, i64)>> {
        let n = self.len()?;
        (0..n).map(|_| Ok((self.i64()?, self.i64()?))).collect()
    }
    fn precision(&mut self) -> Result<Precision> {
        Ok(match self.u8()? {
            0 => Precision::Default,
            1 => Precision::High,
            2 => Precision::Highest,
            p => return Err(Error::Malformed(format!("invalid precision {p}"))),
        })
    }
    fn opt_dtype(&mut self) -> Result<Option<DType>> {
        Ok(if self.bool()? {
            Some(self.dtype()?)
        } else {
            None
        })
    }
    fn select_prim(&mut self) -> Result<SelectPrim> {
        Ok(match self.u8()? {
            0 => SelectPrim::Ge,
            1 => SelectPrim::Le,
            p => return Err(Error::Malformed(format!("invalid select_prim {p}"))),
        })
    }
    fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            b => Err(Error::Malformed(format!("invalid bool {b}"))),
        }
    }
    fn usizes(&mut self) -> Result<Vec<usize>> {
        let n = self.len()?;
        (0..n).map(|_| self.usize()).collect()
    }
    fn str(&mut self) -> Result<String> {
        let n = self.len()?;
        String::from_utf8(self.take(n)?.to_vec())
            .map_err(|_| Error::Malformed(String::from("invalid UTF-8")))
    }
    fn dtype(&mut self) -> Result<DType> {
        let s = self.str()?;
        DType::from_name(&s).ok_or_else(|| Error::Malformed(format!("unknown element type {s}")))
    }
    fn shape(&mut self) -> Result<Shape> {
        let s = Shape::from(self.usizes()?);
        // Arrays of this shape could not exist.
        let fits = s
            .checked_size()
            .and_then(|n| n.checked_mul(16))
            .is_some_and(|b| isize::try_from(b).is_ok());
        if !fits {
            return Err(Error::Malformed(format!("shape [{s}] is too large")));
        }
        Ok(s)
    }
    fn aval(&mut self) -> Result<AVal> {
        let dtype = self.dtype()?;
        Ok(AVal {
            dtype,
            shape: self.shape()?,
        })
    }
    fn var(&mut self) -> Result<Var> {
        let id = self.u64()?;
        let aval = self.aval()?;
        Ok(self
            .vars
            .entry(id)
            .or_insert_with(|| Var::new(aval))
            .clone())
    }
    fn host(&mut self) -> Result<HostArray> {
        let aval = self.aval()?;
        let n = self.len()?;
        let mut bytes = self.take(n)?.to_vec();
        if cfg!(target_endian = "big") {
            bytes
                .chunks_exact_mut(aval.dtype.size_in_bytes())
                .for_each(<[u8]>::reverse);
        }
        HostArray::from_bytes(&bytes, aval.shape, aval.dtype)
    }
    fn atom(&mut self) -> Result<Atom> {
        match self.u8()? {
            0 => Ok(Atom::Var(self.var()?)),
            1 => {
                let h = self.host()?;
                if h.shape().rank() != 0 {
                    return Err(Error::Malformed(String::from("literals must be scalars")));
                }
                Ok(Atom::Lit(Literal::new(h)))
            }
            t => Err(Error::Malformed(format!("invalid atom tag {t}"))),
        }
    }
    fn function(&mut self) -> Result<Function> {
        let n = self.len()?;
        let constvars = (0..n)
            .map(|_| Ok((self.var()?, self.host()?)))
            .collect::<Result<_>>()?;
        let n = self.len()?;
        let invars = (0..n).map(|_| self.var()).collect::<Result<_>>()?;
        let n = self.len()?;
        let mut eqns = Vec::with_capacity(n);
        for _ in 0..n {
            let name = self.str()?;
            let prim = (self.lookup)(&name)
                .ok_or_else(|| Error::Malformed(format!("unknown primitive {name}")))?;
            let k = self.len()?;
            let inputs = (0..k).map(|_| self.atom()).collect::<Result<_>>()?;
            let params = self.params()?;
            let k = self.len()?;
            let outputs = (0..k).map(|_| self.var()).collect::<Result<_>>()?;
            eqns.push(Eqn {
                prim,
                inputs,
                params,
                outputs,
                loc: None,
            });
        }
        let n = self.len()?;
        let outvars = (0..n).map(|_| self.atom()).collect::<Result<_>>()?;
        Ok(Function {
            constvars,
            invars,
            eqns,
            outvars,
        })
    }
    fn mode(&mut self) -> Result<GatherScatterMode> {
        Ok(match self.u8()? {
            0 => GatherScatterMode::Clip,
            1 => GatherScatterMode::FillOrDrop,
            2 => GatherScatterMode::PromiseInBounds,
            m => return Err(Error::Malformed(format!("invalid mode {m}"))),
        })
    }
    fn params(&mut self) -> Result<Params> {
        let tag = self.u8()?;
        Ok(match tag {
            0 => Params::None,
            1 => Params::Convert {
                new_dtype: self.dtype()?,
            },
            2 => Params::Round {
                method: if self.bool()? {
                    RoundingMethod::ToNearestEven
                } else {
                    RoundingMethod::AwayFromZero
                },
            },
            3 => Params::IntegerPow {
                y: i32::try_from(self.i64()?)
                    .map_err(|_| Error::Malformed(String::from("exponent out of range")))?,
            },
            4 => Params::BroadcastInDim {
                shape: self.shape()?,
                broadcast_dimensions: self.usizes()?,
            },
            5 => Params::Reshape {
                new_sizes: self.shape()?,
            },
            6 => Params::Transpose {
                permutation: self.usizes()?,
            },
            7 => Params::Reduce {
                axes: self.usizes()?,
            },
            8 => Params::ArgMinMax {
                axis: self.usize()?,
                index_dtype: self.dtype()?,
            },
            9 => {
                let d = DotDims {
                    lhs_contracting: self.usizes()?,
                    rhs_contracting: self.usizes()?,
                    lhs_batch: self.usizes()?,
                    rhs_batch: self.usizes()?,
                };
                let precision = match self.u8()? {
                    0 => Precision::Default,
                    1 => Precision::High,
                    2 => Precision::Highest,
                    p => return Err(Error::Malformed(format!("invalid precision {p}"))),
                };
                let preferred_element_type = if self.bool()? {
                    Some(self.dtype()?)
                } else {
                    None
                };
                Params::DotGeneral {
                    dimension_numbers: d,
                    precision,
                    preferred_element_type,
                }
            }
            10 => Params::Iota {
                dtype: self.dtype()?,
                shape: self.shape()?,
                dimension: self.usize()?,
            },
            11 => Params::Slice {
                start_indices: self.usizes()?,
                limit_indices: self.usizes()?,
                strides: self.usizes()?,
            },
            12 => Params::DynamicSlice {
                slice_sizes: self.usizes()?,
            },
            13 => Params::Concatenate {
                dimension: self.usize()?,
            },
            14 => {
                let n = self.len()?;
                let padding_config = (0..n)
                    .map(|_| Ok((self.i64()?, self.i64()?, self.usize()?)))
                    .collect::<Result<_>>()?;
                Params::Pad { padding_config }
            }
            15 => Params::Rev {
                dimensions: self.usizes()?,
            },
            16 => Params::Gather {
                dimension_numbers: GatherDims {
                    offset_dims: self.usizes()?,
                    collapsed_slice_dims: self.usizes()?,
                    start_index_map: self.usizes()?,
                    operand_batching_dims: self.usizes()?,
                    start_indices_batching_dims: self.usizes()?,
                },
                slice_sizes: self.usizes()?,
                mode: self.mode()?,
                indices_are_sorted: self.bool()?,
                unique_indices: self.bool()?,
            },
            17 => Params::Scatter {
                dimension_numbers: ScatterDims {
                    update_window_dims: self.usizes()?,
                    inserted_window_dims: self.usizes()?,
                    scatter_dims_to_operand_dims: self.usizes()?,
                    operand_batching_dims: self.usizes()?,
                    scatter_indices_batching_dims: self.usizes()?,
                },
                mode: self.mode()?,
                indices_are_sorted: self.bool()?,
                unique_indices: self.bool()?,
            },
            18 => {
                let n = self.len()?;
                let branches = (0..n)
                    .map(|_| self.function().map(Arc::new))
                    .collect::<Result<_>>()?;
                Params::Cond { branches }
            }
            19 => Params::While {
                cond: Arc::new(self.function()?),
                body: Arc::new(self.function()?),
                cond_nconsts: self.usize()?,
                body_nconsts: self.usize()?,
            },
            20 => Params::Scan {
                body: Arc::new(self.function()?),
                length: self.usize()?,
                reverse: self.bool()?,
                num_consts: self.usize()?,
                num_carry: self.usize()?,
            },
            21 => Params::Jit {
                name: self.str()?,
                body: Arc::new(self.function()?),
            },
            22 => {
                let name = self.str()?;
                let module: Arc<str> = self.str()?.into();
                let n = self.usize()?;
                let inputs = (0..n).map(|_| self.aval()).collect::<Result<Vec<_>>>()?;
                let n = self.usize()?;
                let outputs = (0..n).map(|_| self.aval()).collect::<Result<Vec<_>>>()?;
                Params::Extern {
                    name,
                    module,
                    inputs,
                    outputs,
                }
            }
            23 => Params::Sort {
                dimension: self.usize()?,
                is_stable: self.bool()?,
                num_keys: self.usize()?,
            },
            40 => Params::Cumulative {
                axis: self.usize()?,
                reverse: self.bool()?,
            },
            80 => {
                let t = self.u8()?;
                Params::Fft {
                    fft_type: FftType::from_index(t)
                        .ok_or_else(|| Error::Malformed(format!("invalid FFT type {t}")))?,
                    fft_lengths: self.usizes()?,
                }
            }
            41 => Params::TopK {
                k: self.usize()?,
                axis: self.usize()?,
                is_stable: self.bool()?,
            },
            50 => Params::ConvGeneralDilated {
                window_strides: self.usizes()?,
                padding: self.pairs()?,
                lhs_dilation: self.usizes()?,
                rhs_dilation: self.usizes()?,
                dimension_numbers: ConvDims {
                    lhs_spec: self.usizes()?,
                    rhs_spec: self.usizes()?,
                    out_spec: self.usizes()?,
                },
                feature_group_count: self.usize()?,
                batch_group_count: self.usize()?,
                precision: self.precision()?,
                preferred_element_type: self.opt_dtype()?,
            },
            51 => Params::ReduceWindow {
                window_dimensions: self.usizes()?,
                window_strides: self.usizes()?,
                padding: self.pairs()?,
                base_dilation: self.usizes()?,
                window_dilation: self.usizes()?,
            },
            52 => Params::SelectAndScatterAdd {
                select_prim: self.select_prim()?,
                window_dimensions: self.usizes()?,
                window_strides: self.usizes()?,
                padding: self.pairs()?,
            },
            53 => Params::SelectAndGatherAdd {
                select_prim: self.select_prim()?,
                window_dimensions: self.usizes()?,
                window_strides: self.usizes()?,
                padding: self.pairs()?,
                base_dilation: self.usizes()?,
                window_dilation: self.usizes()?,
            },
            70 => Params::TriangularSolve {
                left_side: self.bool()?,
                lower: self.bool()?,
                transpose_a: self.bool()?,
                conjugate_a: self.bool()?,
                unit_diagonal: self.bool()?,
            },
            71 => Params::LuPivotsToPermutation {
                permutation_size: self.usize()?,
            },
            72 => Params::Qr {
                full_matrices: self.bool()?,
                pivoting: self.bool()?,
            },
            73 | 82 | 84 => {
                let lower = self.bool()?;
                let sort_eigenvalues = self.bool()?;
                let has_subset = tag == 82 || (tag == 84 && self.bool()?);
                let subset_by_index = if has_subset {
                    Some((self.usize()?, self.usize()?))
                } else {
                    None
                };
                let algorithm = if tag == 84 {
                    Some(match self.u8()? {
                        0 => EighImplementation::Qr,
                        1 => EighImplementation::Jacobi,
                        2 => EighImplementation::Qdwh,
                        _ => return Err(Error::Malformed(String::from("eigh algorithm"))),
                    })
                } else {
                    None
                };
                Params::Eigh {
                    lower,
                    sort_eigenvalues,
                    subset_by_index,
                    algorithm,
                }
            }
            76 => Params::Schur {
                compute_schur_vectors: self.bool()?,
            },
            77 => Params::Ormqr {
                left: self.bool()?,
                transpose: self.bool()?,
            },
            81 => Params::SymmetricProduct {
                alpha: f64::from_bits(self.u64()?),
                beta: f64::from_bits(self.u64()?),
            },
            86 => {
                let len = self.usize()?;
                let name: Vec<u8> = (0..len).map(|_| self.u8()).collect::<Result<_>>()?;
                return Err(Error::Malformed(format!(
                    "the host callback `{}` cannot be read back (Rust functions are not serialized)",
                    String::from_utf8_lossy(&name)
                )));
            }
            79 => Params::Tridiagonal {
                lower: self.bool()?,
            },
            78 => Params::TridiagonalSolve {
                perturb_singular: self.bool()?,
            },
            75 => Params::Eig {
                compute_left_eigenvectors: self.bool()?,
                compute_right_eigenvectors: self.bool()?,
                enable_eigvec_derivs: self.bool()?,
            },
            74 | 83 | 85 => {
                let full_matrices = self.bool()?;
                let compute_uv = self.bool()?;
                let has_subset = tag == 83 || (tag == 85 && self.bool()?);
                let subset_by_index = if has_subset {
                    Some((self.usize()?, self.usize()?))
                } else {
                    None
                };
                let algorithm = if tag == 85 {
                    Some(match self.u8()? {
                        0 => SvdAlgorithm::Default,
                        1 => SvdAlgorithm::Qr,
                        2 => SvdAlgorithm::Jacobi,
                        3 => SvdAlgorithm::Polar,
                        4 => SvdAlgorithm::DivideAndConquer,
                        _ => return Err(Error::Malformed(String::from("svd algorithm"))),
                    })
                } else {
                    None
                };
                Params::Svd {
                    full_matrices,
                    compute_uv,
                    subset_by_index,
                    algorithm,
                }
            }
            30 => Params::CustomJvp {
                call: Arc::new(self.function()?),
                jvp: Arc::new(self.function()?),
                num_consts: self.usize()?,
            },
            31 => Params::CustomVjp {
                call: Arc::new(self.function()?),
                fwd: Arc::new(self.function()?),
                bwd: Arc::new(self.function()?),
                num_consts: self.usize()?,
            },
            32 => Params::CustomLin {
                bwd: Arc::new(self.function()?),
                num_res: self.usize()?,
            },
            33 => Params::Checkpoint {
                body: Arc::new(self.function()?),
            },
            t => return Err(Error::Malformed(format!("invalid parameter tag {t}"))),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_parameters_round_trip() {
        let all = [
            Params::ConvGeneralDilated {
                window_strides: vec![2, 1],
                padding: vec![(1, -1), (0, 2)],
                lhs_dilation: vec![1, 2],
                rhs_dilation: vec![2, 1],
                dimension_numbers: ConvDims {
                    lhs_spec: vec![0, 3, 1, 2],
                    rhs_spec: vec![3, 2, 0, 1],
                    out_spec: vec![0, 3, 1, 2],
                },
                feature_group_count: 2,
                batch_group_count: 1,
                precision: Precision::Highest,
                preferred_element_type: Some(DType::F32),
            },
            Params::ReduceWindow {
                window_dimensions: vec![1, 2],
                window_strides: vec![1, 2],
                padding: vec![(0, 0), (0, 1)],
                base_dilation: vec![1, 1],
                window_dilation: vec![2, 1],
            },
            Params::SelectAndScatterAdd {
                select_prim: SelectPrim::Ge,
                window_dimensions: vec![2],
                window_strides: vec![2],
                padding: vec![(1, 0)],
            },
            Params::SelectAndGatherAdd {
                select_prim: SelectPrim::Le,
                window_dimensions: vec![2],
                window_strides: vec![1],
                padding: vec![(0, 0)],
                base_dilation: vec![2],
                window_dilation: vec![1],
            },
            Params::Fft {
                fft_type: FftType::Irfft,
                fft_lengths: vec![4, 6],
            },
        ];
        for p in all {
            let mut w = Writer::default();
            w.params(&p);
            let mut r = Reader {
                bytes: &w.buf,
                pos: 0,
                vars: HashMap::new(),
                lookup: &|_| None,
            };
            assert_eq!(r.params().unwrap(), p);
            assert_eq!(r.pos, w.buf.len());
        }
    }

    #[test]
    fn rejects_bad_input() {
        assert!(from_bytes(b"nope", &|_| None).is_err());
        let mut bytes = to_bytes(&Function::default());
        bytes.push(0);
        assert!(from_bytes(&bytes, &|_| None).is_err());
    }

    #[test]
    fn rejects_shapes_that_overflow() {
        let x = Var::new(AVal::new([1 << 33, 1 << 33, 0], DType::F32));
        let f = Function {
            invars: vec![x.clone()],
            outvars: vec![x.into()],
            ..Function::default()
        };
        assert!(from_bytes(&to_bytes(&f), &|_| None).is_err());
    }

    #[test]
    fn equal_functions_give_equal_bytes() {
        let make = || {
            let x = Var::new(AVal::new([2], DType::I32));
            let c = Var::new(AVal::new([2], DType::I32));
            Function {
                constvars: vec![(c.clone(), HostArray::from_vec(vec![1, 2], [2]))],
                invars: vec![x],
                outvars: vec![
                    Atom::Var(c),
                    Atom::Lit(Literal::new(HostArray::scalar(1.5f32))),
                ],
                ..Function::default()
            }
        };
        assert_eq!(to_bytes(&make()), to_bytes(&make()));
        let g = from_bytes(&to_bytes(&make()), &|_| None).unwrap();
        assert_eq!(g.to_string(), make().to_string());
    }
}
