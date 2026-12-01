//! `conv_general_dilated`, following JAX's `lax.conv_general_dilated_p`.

use ruxla_ir::Atom;
use ruxla_ir::ad::{AdCx, Tangent, TransposeInput};
use ruxla_ir::batching::{BatchCx, Batched};
use ruxla_ir::lowering::{HloValue, LowerCx, i64_array};
use ruxla_ir::{
    AVal, ConvDims, DType, Error, EvalCx, HostArray, Params, Precision, Prim, Primitive, Result,
    Shape, Value,
};
use ruxla_kernels::window::{self as w, ConvWindow};
use ruxla_kernels::{Buffer, with_buffer};

use crate::ad::{self as adh, add_tangents, convert};
use crate::batching::{self, literal};
use crate::structural::{BROADCAST_IN_DIM, RESHAPE, REV, TRANSPOSE};
use crate::util::{arity, wrong_params};

/// `conv_general_dilated`.
#[derive(Debug)]
pub(crate) struct ConvGeneralDilated;

/// A convolution with strides, padding, input and kernel dilation, and
/// feature and batch groups ([`Params::ConvGeneralDilated`]), as XLA's
/// `Conv`.
pub static CONV_GENERAL_DILATED: Prim = Prim::new(&ConvGeneralDilated);

/// The parameters of `conv_general_dilated`, borrowed.
#[derive(Clone, Copy)]
pub(crate) struct Conv<'a> {
    pub(crate) window_strides: &'a [usize],
    pub(crate) padding: &'a [(i64, i64)],
    pub(crate) lhs_dilation: &'a [usize],
    pub(crate) rhs_dilation: &'a [usize],
    pub(crate) dims: &'a ConvDims,
    pub(crate) feature_group_count: usize,
    pub(crate) batch_group_count: usize,
    pub(crate) precision: Precision,
    pub(crate) preferred_element_type: Option<DType>,
}

impl Conv<'_> {
    fn from_params(params: &Params) -> Result<Conv<'_>> {
        match params {
            Params::ConvGeneralDilated {
                window_strides,
                padding,
                lhs_dilation,
                rhs_dilation,
                dimension_numbers,
                feature_group_count,
                batch_group_count,
                precision,
                preferred_element_type,
            } => Ok(Conv {
                window_strides,
                padding,
                lhs_dilation,
                rhs_dilation,
                dims: dimension_numbers,
                feature_group_count: *feature_group_count,
                batch_group_count: *batch_group_count,
                precision: *precision,
                preferred_element_type: *preferred_element_type,
            }),
            _ => Err(wrong_params("conv_general_dilated")),
        }
    }

    fn window(&self) -> ConvWindow<'_> {
        ConvWindow {
            strides: self.window_strides,
            padding: self.padding,
            lhs_dilation: self.lhs_dilation,
            rhs_dilation: self.rhs_dilation,
        }
    }
}

/// Builds the parameters of `conv_general_dilated`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_params(
    window_strides: Vec<usize>,
    padding: Vec<(i64, i64)>,
    lhs_dilation: Vec<usize>,
    rhs_dilation: Vec<usize>,
    dimension_numbers: ConvDims,
    feature_group_count: usize,
    batch_group_count: usize,
    precision: Precision,
    preferred_element_type: Option<DType>,
) -> Params {
    Params::ConvGeneralDilated {
        window_strides,
        padding,
        lhs_dilation,
        rhs_dilation,
        dimension_numbers,
        feature_group_count,
        batch_group_count,
        precision,
        preferred_element_type,
    }
}

fn is_permutation(spec: &[usize], rank: usize) -> bool {
    let mut seen = vec![false; rank];
    spec.len() == rank
        && spec
            .iter()
            .all(|&d| d < rank && !std::mem::replace(&mut seen[d], true))
}

/// Checks the operands and parameters as JAX's shape and dtype rules do,
/// and returns the result.
fn conv_check(lhs: &AVal, rhs: &AVal, c: &Conv<'_>) -> Result<AVal> {
    let name = "conv_general_dilated";
    let err = |m: String| Err(Error::type_error(name, m));
    if lhs.dtype != rhs.dtype || lhs.dtype == DType::Bool {
        return err(format!("cannot convolve {lhs} with {rhs}"));
    }
    if let Some(to) = c.preferred_element_type {
        let from = lhs.dtype;
        let compatible = if from.is_int() {
            to.is_int() || to.is_float()
        } else {
            to.is_float()
        };
        if !compatible || to.size_in_bytes() < from.size_in_bytes() {
            return err(format!("cannot compute a convolution of {from} as {to}"));
        }
    }
    let rank = lhs.shape.rank();
    if rhs.shape.rank() != rank || rank < 2 {
        return err(format!(
            "lhs and rhs must have the same rank of at least 2, got {lhs} and {rhs}"
        ));
    }
    let d = c.dims;
    if !is_permutation(&d.lhs_spec, rank)
        || !is_permutation(&d.rhs_spec, rank)
        || !is_permutation(&d.out_spec, rank)
    {
        return err(format!("invalid dimension numbers {d:?} for rank {rank}"));
    }
    let n = rank - 2;
    if c.window_strides.len() != n
        || c.padding.len() != n
        || c.lhs_dilation.len() != n
        || c.rhs_dilation.len() != n
    {
        return err(format!(
            "window_strides, padding, lhs_dilation, and rhs_dilation need {n} entries"
        ));
    }
    if c.window_strides
        .iter()
        .chain(c.lhs_dilation)
        .chain(c.rhs_dilation)
        .any(|&s| s == 0)
    {
        return err(String::from("strides and dilations must be positive"));
    }
    let (fgc, bgc) = (c.feature_group_count, c.batch_group_count);
    if fgc == 0 || bgc == 0 {
        return err(String::from(
            "feature_group_count and batch_group_count must be positive",
        ));
    }
    let lhs_features = lhs.shape[d.lhs_spec[1]];
    let rhs_in = rhs.shape[d.rhs_spec[1]];
    let rhs_out = rhs.shape[d.rhs_spec[0]];
    if !lhs_features.is_multiple_of(fgc) {
        return err(format!(
            "feature_group_count must divide lhs feature dimension size, but {fgc} does not divide {lhs_features}"
        ));
    }
    if lhs_features / fgc != rhs_in {
        return err(format!(
            "lhs feature dimension size divided by feature_group_count must equal the rhs input feature dimension size, but {lhs_features} // {fgc} != {rhs_in}"
        ));
    }
    if !rhs_out.is_multiple_of(fgc) {
        return err(format!(
            "rhs output feature dimension size must be a multiple of feature_group_count, but {rhs_out} is not a multiple of {fgc}"
        ));
    }
    let lhs_batch = lhs.shape[d.lhs_spec[0]];
    if bgc > 1 && !lhs_batch.is_multiple_of(bgc) {
        return err(format!(
            "batch_group_count must divide lhs batch dimension size, but {bgc} does not divide {lhs_batch}"
        ));
    }
    if !rhs_out.is_multiple_of(bgc) {
        return err(format!(
            "rhs output feature dimension size must be a multiple of batch_group_count, but {rhs_out} is not a multiple of {bgc}"
        ));
    }
    if bgc > 1 && fgc > 1 {
        return err(format!(
            "at most one of batch_group_count and feature_group_count may be > 1, got batch_group_count={bgc} and feature_group_count={fgc}"
        ));
    }
    for k in 0..n {
        let dilated = w::dilate_dim(lhs.shape[d.lhs_spec[2 + k]], c.lhs_dilation[k]) as i64;
        let (lo, hi) = c.padding[k];
        if dilated + lo + hi < 0 {
            return err(format!(
                "negative padding {:?} is larger than the size of the dimension",
                c.padding[k]
            ));
        }
    }
    let shape = w::conv_shape(&lhs.shape, &rhs.shape, &c.window(), d, bgc);
    Ok(AVal::new(
        shape,
        c.preferred_element_type.unwrap_or(lhs.dtype),
    ))
}

/// Formats `(low, high)` pairs as a `tensor<Nx2xi64>` attribute.
pub(crate) fn padding_attr(padding: &[(i64, i64)]) -> String {
    if padding.is_empty() {
        return String::from("dense<> : tensor<0x2xi64>");
    }
    let rows: Vec<String> = padding
        .iter()
        .map(|(lo, hi)| format!("[{lo}, {hi}]"))
        .collect();
    format!(
        "dense<[{}]> : tensor<{}x2xi64>",
        rows.join(", "),
        padding.len()
    )
}

/// Applies a primitive with one output, in a batching or a differentiation
/// context.
pub(crate) trait Emit {
    /// Applies `prim`.
    fn emit(&mut self, prim: Prim, inputs: &[Atom], params: Params) -> Result<Atom>;
}

impl Emit for dyn BatchCx + '_ {
    fn emit(&mut self, prim: Prim, inputs: &[Atom], params: Params) -> Result<Atom> {
        batching::bind1(self, prim, inputs, params)
    }
}

impl Emit for dyn AdCx + '_ {
    fn emit(&mut self, prim: Prim, inputs: &[Atom], params: Params) -> Result<Atom> {
        adh::bind1(self, prim, inputs, params)
    }
}

/// JAX's `lax.reshape(x, new_sizes, dimensions)`: a transpose by
/// `dimensions` (unless it is the identity), then a reshape (unless the
/// shape is the same).
fn reshape<C: Emit + ?Sized>(
    cx: &mut C,
    x: &Atom,
    new_sizes: Vec<usize>,
    dimensions: &[usize],
) -> Result<Atom> {
    let mut x = x.clone();
    if dimensions.iter().enumerate().any(|(i, &d)| i != d) {
        x = cx.emit(
            TRANSPOSE,
            &[x],
            Params::Transpose {
                permutation: dimensions.to_vec(),
            },
        )?;
    }
    if x.aval().shape.dims() == new_sizes.as_slice() {
        return Ok(x);
    }
    cx.emit(
        RESHAPE,
        &[x],
        Params::Reshape {
            new_sizes: new_sizes.into(),
        },
    )
}

/// JAX's `_reshape_axis_into`: merges dimension `src` into dimension `dst`
/// (numbered after `src` is removed) as its major part.
pub(crate) fn reshape_axis_into<C: Emit + ?Sized>(
    cx: &mut C,
    src: usize,
    dst: usize,
    x: &Atom,
) -> Result<Atom> {
    let shape = x.aval().shape;
    let rank = shape.rank();
    let mut perm: Vec<usize> = (0..rank).filter(|&i| i != src).collect();
    perm.insert(dst, src);
    let mut new_shape: Vec<usize> = shape
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != src)
        .map(|(_, &d)| d)
        .collect();
    new_shape[dst] *= shape[src];
    reshape(cx, x, new_shape, &perm)
}

/// JAX's `_reshape_axis_out_of`: splits dimension `src` into `size1` and
/// the rest.
pub(crate) fn reshape_axis_out_of<C: Emit + ?Sized>(
    cx: &mut C,
    src: usize,
    size1: usize,
    x: &Atom,
) -> Result<Atom> {
    let mut shape = x.aval().shape.dims().to_vec();
    let size2 = shape[src] / size1;
    shape.splice(src..=src, [size1, size2]);
    let rank = x.aval().shape.rank();
    let identity: Vec<usize> = (0..rank).collect();
    reshape(cx, x, shape, &identity)
}

fn dilate_shape(shape: &[usize], dilation: &[usize]) -> Vec<usize> {
    shape
        .iter()
        .zip(dilation)
        .map(|(&d, &k)| w::dilate_dim(d, k))
        .collect()
}

fn take(shape: &[usize], dims: &[usize]) -> Vec<usize> {
    dims.iter().map(|&d| shape[d]).collect()
}

/// JAX's `_conv_general_vjp_lhs_padding`.
pub(crate) fn vjp_lhs_padding(
    in_shape: &[usize],
    window_dimensions: &[usize],
    window_strides: &[usize],
    out_shape: &[usize],
    padding: &[(i64, i64)],
    lhs_dilation: &[usize],
    rhs_dilation: &[usize],
) -> Vec<(i64, i64)> {
    let lhs_dilated = dilate_shape(in_shape, lhs_dilation);
    let rhs_dilated = dilate_shape(window_dimensions, rhs_dilation);
    let out_dilated = dilate_shape(out_shape, window_strides);
    (0..in_shape.len())
        .map(|i| {
            let before = rhs_dilated[i] as i64 - padding[i].0 - 1;
            let after =
                lhs_dilated[i] as i64 + rhs_dilated[i] as i64 - 1 - out_dilated[i] as i64 - before;
            (before, after)
        })
        .collect()
}

/// JAX's `_conv_general_vjp_rhs_padding`.
fn vjp_rhs_padding(
    in_shape: &[usize],
    window_dimensions: &[usize],
    window_strides: &[usize],
    out_shape: &[usize],
    padding: &[(i64, i64)],
    lhs_dilation: &[usize],
    rhs_dilation: &[usize],
) -> Vec<(i64, i64)> {
    let lhs_dilated = dilate_shape(in_shape, lhs_dilation);
    let rhs_dilated = dilate_shape(window_dimensions, rhs_dilation);
    let out_dilated = dilate_shape(out_shape, window_strides);
    (0..in_shape.len())
        .map(|i| {
            let lo = padding[i].0;
            let from_lhs = out_dilated[i] as i64 - lhs_dilated[i] as i64;
            let from_rhs = rhs_dilated[i] as i64 - lo - 1;
            (lo, from_lhs + from_rhs)
        })
        .collect()
}

/// `(spec[1], spec[0], spec[2..])`.
fn spec_transpose(spec: &[usize]) -> Vec<usize> {
    let mut s = spec.to_vec();
    s.swap(0, 1);
    s
}

impl Primitive for ConvGeneralDilated {
    fn name(&self) -> &'static str {
        "conv_general_dilated"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 2)?;
        let c = Conv::from_params(params)?;
        Ok(vec![conv_check(&inputs[0], &inputs[1], &c)?])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let c = Conv::from_params(params)?;
        let out = conv_check(&inputs[0].aval(), &inputs[1].aval(), &c)?;
        // The operands are converted to the result type, then convolved.
        let (l, r) = (inputs[0].convert(out.dtype), inputs[1].convert(out.dtype));
        let b = with_buffer!(l.buffer(), |a| Buffer::from_vec(w::conv_general_dilated(
            a,
            l.shape(),
            r.as_slice().expect("same types"),
            r.shape(),
            &c.window(),
            c.dims,
            c.feature_group_count,
            c.batch_group_count,
        )));
        Ok(vec![HostArray::from_buffer(b, out.shape)])
    }

    /// JAX's `_conv_general_dilated_batch_rule`.
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let c = Conv::from_params(params)?;
        let (lhs, rhs) = (&inputs[0], &inputs[1]);
        let (lhs_spec, rhs_spec, out_spec) = (&c.dims.lhs_spec, &c.dims.rhs_spec, &c.dims.out_spec);
        let with_groups = |fgc: usize, bgc: usize| {
            conv_params(
                c.window_strides.to_vec(),
                c.padding.to_vec(),
                c.lhs_dilation.to_vec(),
                c.rhs_dilation.to_vec(),
                c.dims.clone(),
                fgc,
                bgc,
                c.precision,
                c.preferred_element_type,
            )
        };
        let size = cx.axis_size();
        // Reshaping a batch of size 0 into a batch or feature dimension does
        // not work: the result is an empty array.
        if size == 0 {
            let out = conv_check(&lhs.example_aval(), &rhs.example_aval(), &c)?;
            let mut shape = vec![0];
            shape.extend(out.shape.iter());
            let zero = literal(out.dtype, Value::Int(0));
            let full = batching::bind1(
                cx,
                BROADCAST_IN_DIM,
                &[zero],
                Params::BroadcastInDim {
                    shape: Shape::from(shape),
                    broadcast_dimensions: Vec::new(),
                },
            )?;
            return Ok(vec![Batched::mapped(full, 0)]);
        }
        let (fgc, bgc) = (c.feature_group_count, c.batch_group_count);
        let cx: &mut dyn BatchCx = cx;
        match (lhs.bdim, rhs.bdim) {
            (Some(lb), Some(rb)) => {
                let (new_lhs, params) = if bgc > 1 {
                    (
                        reshape_axis_into(cx, lb, lhs_spec[0], &lhs.atom)?,
                        with_groups(fgc, bgc * size),
                    )
                } else {
                    (
                        reshape_axis_into(cx, lb, lhs_spec[1], &lhs.atom)?,
                        with_groups(fgc * size, bgc),
                    )
                };
                let new_rhs = reshape_axis_into(cx, rb, rhs_spec[0], &rhs.atom)?;
                let out = cx.emit(CONV_GENERAL_DILATED, &[new_lhs, new_rhs], params)?;
                let out = reshape_axis_out_of(cx, out_spec[1], size, &out)?;
                Ok(vec![Batched::mapped(out, out_spec[1])])
            }
            (Some(lb), None) => {
                let new_lhs = if bgc == 1 {
                    reshape_axis_into(cx, lb, lhs_spec[0], &lhs.atom)?
                } else {
                    let x = reshape_axis_out_of(
                        cx,
                        lhs_spec[0] + usize::from(lb <= lhs_spec[0]),
                        bgc,
                        &lhs.atom,
                    )?;
                    let x = reshape_axis_into(
                        cx,
                        lb + usize::from(lhs_spec[0] < lb),
                        lhs_spec[0] + 1,
                        &x,
                    )?;
                    reshape_axis_into(cx, lhs_spec[0], lhs_spec[0], &x)?
                };
                let out = cx.emit(
                    CONV_GENERAL_DILATED,
                    &[new_lhs, rhs.atom.clone()],
                    with_groups(fgc, bgc),
                )?;
                let out = reshape_axis_out_of(cx, out_spec[0], size, &out)?;
                Ok(vec![Batched::mapped(out, out_spec[0])])
            }
            (None, Some(rb)) => {
                if fgc == 1 && bgc == 1 {
                    let new_rhs = reshape_axis_into(cx, rb, rhs_spec[0], &rhs.atom)?;
                    let out = cx.emit(
                        CONV_GENERAL_DILATED,
                        &[lhs.atom.clone(), new_rhs],
                        with_groups(fgc, bgc),
                    )?;
                    let out = reshape_axis_out_of(cx, out_spec[1], size, &out)?;
                    return Ok(vec![Batched::mapped(out, out_spec[1])]);
                }
                // Groups must stay outermost: they are factored out of the
                // output features, the batch is merged into the rest, and
                // the groups are put back (likewise in the result).
                let groups = if fgc > 1 { fgc } else { bgc };
                let r = reshape_axis_out_of(
                    cx,
                    rhs_spec[0] + usize::from(rb <= rhs_spec[0]),
                    groups,
                    &rhs.atom,
                )?;
                let r =
                    reshape_axis_into(cx, rb + usize::from(rhs_spec[0] < rb), rhs_spec[0] + 1, &r)?;
                let r = reshape_axis_into(cx, rhs_spec[0], rhs_spec[0], &r)?;
                let out = cx.emit(
                    CONV_GENERAL_DILATED,
                    &[lhs.atom.clone(), r],
                    with_groups(fgc, bgc),
                )?;
                let out = reshape_axis_out_of(cx, out_spec[1], groups, &out)?;
                let out = reshape_axis_out_of(cx, out_spec[1] + 1, size, &out)?;
                let out = reshape_axis_into(cx, out_spec[1], out_spec[1] + 1, &out)?;
                Ok(vec![Batched::mapped(out, out_spec[1])])
            }
            (None, None) => Err(Error::Malformed(String::from(
                "the batching rule of conv_general_dilated was called without batched operands",
            ))),
        }
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let c = Conv::from_params(params)?;
        let d = c.dims;
        let rank = d.lhs_spec.len();
        // `[b, 0, 1, f]`: the role of each dimension of an operand.
        let layout = |spec: &[usize], first: &str, second: &str| {
            let mut names = vec![String::new(); rank];
            names[spec[0]] = first.to_string();
            names[spec[1]] = second.to_string();
            for (k, &s) in spec[2..].iter().enumerate() {
                names[s] = k.to_string();
            }
            format!("[{}]", names.join(", "))
        };
        let precision = match c.precision {
            Precision::Default => "DEFAULT",
            Precision::High => "HIGH",
            Precision::Highest => "HIGHEST",
        };
        let n = rank - 2;
        let reversal = if n == 0 {
            String::from("array<i1>")
        } else {
            format!("array<i1: {}>", vec!["false"; n].join(", "))
        };
        let attrs = format!(
            "batch_group_count = {} : i64, dimension_numbers = #stablehlo.conv<{}x{}->{}>, \
             feature_group_count = {} : i64, lhs_dilation = {}, padding = {}, \
             precision_config = [#stablehlo<precision {precision}>, #stablehlo<precision {precision}>], \
             rhs_dilation = {}, window_reversal = {reversal}, window_strides = {}",
            c.batch_group_count,
            layout(&d.lhs_spec, "b", "f"),
            layout(&d.rhs_spec, "o", "i"),
            layout(&d.out_spec, "b", "f"),
            c.feature_group_count,
            i64_array(c.lhs_dilation),
            padding_attr(c.padding),
            i64_array(c.rhs_dilation),
            i64_array(c.window_strides),
        );
        Ok(vec![cx.op1(
            "stablehlo.convolution",
            inputs,
            &attrs,
            &outputs[0],
        )])
    }

    /// JAX's `ad.defbilinear`: `conv(tl, r) + conv(l, tr)`.
    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let ans = adh::bind1(cx, CONV_GENERAL_DILATED, primals, params.clone())?;
        let a = tangents[0]
            .as_ref()
            .map(|t| {
                adh::bind1(
                    cx,
                    CONV_GENERAL_DILATED,
                    &[t.clone(), primals[1].clone()],
                    params.clone(),
                )
            })
            .transpose()?;
        let b = tangents[1]
            .as_ref()
            .map(|t| {
                adh::bind1(
                    cx,
                    CONV_GENERAL_DILATED,
                    &[primals[0].clone(), t.clone()],
                    params.clone(),
                )
            })
            .transpose()?;
        Ok((vec![ans], vec![add_tangents(cx, a, b)?]))
    }

    /// JAX's `_conv_general_dilated_transpose_lhs` and
    /// `_conv_general_dilated_transpose_rhs`.
    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        let c = Conv::from_params(params)?;
        let Some(g) = &cotangents[0] else {
            return Ok(vec![None, None]);
        };
        match (inputs[0].is_linear(), inputs[1].is_linear()) {
            (true, false) => {
                let lhs = transpose_lhs(cx, g, &inputs[0].aval(), inputs[1].constant(), &c)?;
                Ok(vec![Some(lhs), None])
            }
            (false, true) => {
                let rhs = transpose_rhs(cx, g, inputs[0].constant(), &inputs[1].aval(), &c)?;
                Ok(vec![None, rhs])
            }
            _ => Err(Error::unsupported(
                "conv_general_dilated",
                "a convolution of two linear values is not linear",
            )),
        }
    }
}

fn transpose_lhs(
    cx: &mut dyn AdCx,
    g: &Atom,
    lhs: &AVal,
    rhs: &Atom,
    c: &Conv<'_>,
) -> Result<Atom> {
    let d = c.dims;
    let rhs_shape = rhs.aval().shape;
    let (lhs_sdims, rhs_sdims, out_sdims) = (&d.lhs_spec[2..], &d.rhs_spec[2..], &d.out_spec[2..]);
    let t_rhs_spec = spec_transpose(&d.rhs_spec);
    let mut fgc = c.feature_group_count;
    let bgc = c.batch_group_count;
    let mut rhs = rhs.clone();
    if fgc > 1 {
        rhs = reshape_axis_out_of(cx, d.rhs_spec[0], fgc, &rhs)?;
        rhs = reshape_axis_into(cx, d.rhs_spec[0], d.rhs_spec[1], &rhs)?;
    } else if bgc > 1 {
        rhs = reshape_axis_out_of(cx, d.rhs_spec[0], bgc, &rhs)?;
        rhs = reshape_axis_into(cx, d.rhs_spec[0], d.rhs_spec[1], &rhs)?;
        fgc = bgc;
    }
    let dims = ConvDims {
        lhs_spec: d.out_spec.clone(),
        rhs_spec: t_rhs_spec,
        out_spec: d.lhs_spec.clone(),
    };
    let padding = vjp_lhs_padding(
        &take(&lhs.shape, lhs_sdims),
        &take(&rhs_shape, rhs_sdims),
        c.window_strides,
        &take(&g.aval().shape, out_sdims),
        c.padding,
        c.lhs_dilation,
        c.rhs_dilation,
    );
    let revd = adh::bind1(
        cx,
        REV,
        &[rhs],
        Params::Rev {
            dimensions: rhs_sdims.to_vec(),
        },
    )?;
    let revd = convert(cx, &revd, g.aval().dtype)?;
    let out = adh::bind1(
        cx,
        CONV_GENERAL_DILATED,
        &[g.clone(), revd],
        conv_params(
            c.lhs_dilation.to_vec(),
            padding,
            c.window_strides.to_vec(),
            c.rhs_dilation.to_vec(),
            dims,
            fgc,
            1,
            c.precision,
            c.preferred_element_type,
        ),
    )?;
    let mut out = convert(cx, &out, lhs.dtype)?;
    if bgc > 1 {
        out = reshape_axis_out_of(cx, d.lhs_spec[1], bgc, &out)?;
        out = reshape_axis_into(cx, d.lhs_spec[1], d.lhs_spec[0], &out)?;
    }
    Ok(out)
}

fn transpose_rhs(
    cx: &mut dyn AdCx,
    g: &Atom,
    lhs: &Atom,
    rhs: &AVal,
    c: &Conv<'_>,
) -> Result<Tangent> {
    let g_aval = g.aval();
    if g_aval.shape.size() == 0 {
        // Avoids convolutions whose kernel has spatial size 0.
        return Ok(None);
    }
    let d = c.dims;
    let lhs_shape = lhs.aval().shape;
    let (lhs_sdims, rhs_sdims, out_sdims) = (&d.lhs_spec[2..], &d.rhs_spec[2..], &d.out_spec[2..]);
    let (mut fgc, mut bgc) = (c.feature_group_count, c.batch_group_count);
    if bgc > 1 {
        fgc = bgc;
        bgc = 1;
    } else if fgc > 1 {
        bgc = fgc;
        fgc = 1;
    }
    let dims = ConvDims {
        lhs_spec: spec_transpose(&d.lhs_spec),
        rhs_spec: spec_transpose(&d.out_spec),
        out_spec: spec_transpose(&d.rhs_spec),
    };
    let padding = vjp_rhs_padding(
        &take(&lhs_shape, lhs_sdims),
        &take(&rhs.shape, rhs_sdims),
        c.window_strides,
        &take(&g_aval.shape, out_sdims),
        c.padding,
        c.lhs_dilation,
        c.rhs_dilation,
    );
    let lhs = convert(cx, lhs, g_aval.dtype)?;
    let out = adh::bind1(
        cx,
        CONV_GENERAL_DILATED,
        &[lhs, g.clone()],
        conv_params(
            c.rhs_dilation.to_vec(),
            padding,
            c.lhs_dilation.to_vec(),
            c.window_strides.to_vec(),
            dims,
            fgc,
            bgc,
            c.precision,
            c.preferred_element_type,
        ),
    )?;
    Ok(Some(convert(cx, &out, rhs.dtype)?))
}
