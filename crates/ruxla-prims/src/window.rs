//! Windowed reductions (`reduce_window_sum`, `reduce_window_max`,
//! `reduce_window_min`) and the primitives of their derivatives
//! (`select_and_scatter_add`, `select_and_gather_add`), following JAX's
//! `jax._src.lax.windowed_reductions`.

use ruxla_ir::Atom;
use ruxla_ir::ad::{AdCx, Tangent, TransposeInput};
use ruxla_ir::batching::{BatchCx, Batched};
use ruxla_ir::lowering::{HloValue, LowerCx, Region, i64_array};
use ruxla_ir::{
    AVal, DType, Error, EvalCx, HostArray, Params, Prim, Primitive, Result, SelectPrim, Shape,
};
use ruxla_kernels::array::ReduceOp;
use ruxla_kernels::window::{self as w, Window};
use ruxla_kernels::{Buffer, Element, Ops, Value, with_buffer, with_dtype};

use crate::ad::{bind1, scalar};
use crate::batching::{self, batched_operand, bdim_at_front};
use crate::conv::{padding_attr, vjp_lhs_padding};
use crate::elementwise::compare;
use crate::structural::{PAD, SLICE};
use crate::structural_ad as sad;
use crate::util::{arity, wrong_params};

/// The parameters of a window, borrowed.
#[derive(Clone, Copy)]
struct Win<'a> {
    dimensions: &'a [usize],
    strides: &'a [usize],
    padding: &'a [(i64, i64)],
    base_dilation: &'a [usize],
    window_dilation: &'a [usize],
}

impl Win<'_> {
    fn kernel(&self) -> Window<'_> {
        Window {
            dimensions: self.dimensions,
            strides: self.strides,
            padding: self.padding,
            base_dilation: self.base_dilation,
            window_dilation: self.window_dilation,
        }
    }

    /// The window with a dimension of size 1 inserted at `at` (for a batch
    /// dimension).
    fn insert(&self, at: usize) -> OwnedWin {
        let ins = |v: &[usize], x: usize| {
            let mut v = v.to_vec();
            v.insert(at, x);
            v
        };
        let mut padding = self.padding.to_vec();
        padding.insert(at, (0, 0));
        OwnedWin {
            dimensions: ins(self.dimensions, 1),
            strides: ins(self.strides, 1),
            padding,
            base_dilation: ins(self.base_dilation, 1),
            window_dilation: ins(self.window_dilation, 1),
        }
    }
}

/// The parameters of a window.
struct OwnedWin {
    dimensions: Vec<usize>,
    strides: Vec<usize>,
    padding: Vec<(i64, i64)>,
    base_dilation: Vec<usize>,
    window_dilation: Vec<usize>,
}

impl OwnedWin {
    fn reduce_window(self) -> Params {
        Params::ReduceWindow {
            window_dimensions: self.dimensions,
            window_strides: self.strides,
            padding: self.padding,
            base_dilation: self.base_dilation,
            window_dilation: self.window_dilation,
        }
    }

    fn select_and_scatter_add(self, select_prim: SelectPrim) -> Params {
        Params::SelectAndScatterAdd {
            select_prim,
            window_dimensions: self.dimensions,
            window_strides: self.strides,
            padding: self.padding,
        }
    }

    fn select_and_gather_add(self, select_prim: SelectPrim) -> Params {
        Params::SelectAndGatherAdd {
            select_prim,
            window_dimensions: self.dimensions,
            window_strides: self.strides,
            padding: self.padding,
            base_dilation: self.base_dilation,
            window_dilation: self.window_dilation,
        }
    }
}

/// Unit dilations of `n` dimensions.
const ONES: [usize; 16] = [1; 16];

fn ones(n: usize) -> Vec<usize> {
    vec![1; n]
}

/// The window of `reduce_window_*` or `select_and_gather_add` parameters
/// (and their `select_prim`), or of `select_and_scatter_add` parameters
/// with unit dilations.
fn window_of<'a>(name: &'static str, params: &'a Params) -> Result<(Win<'a>, Option<SelectPrim>)> {
    match params {
        Params::ReduceWindow {
            window_dimensions,
            window_strides,
            padding,
            base_dilation,
            window_dilation,
        } => Ok((
            Win {
                dimensions: window_dimensions,
                strides: window_strides,
                padding,
                base_dilation,
                window_dilation,
            },
            None,
        )),
        Params::SelectAndGatherAdd {
            select_prim,
            window_dimensions,
            window_strides,
            padding,
            base_dilation,
            window_dilation,
        } => Ok((
            Win {
                dimensions: window_dimensions,
                strides: window_strides,
                padding,
                base_dilation,
                window_dilation,
            },
            Some(*select_prim),
        )),
        Params::SelectAndScatterAdd {
            select_prim,
            window_dimensions,
            window_strides,
            padding,
        } => {
            let n = window_dimensions.len();
            if n > ONES.len() {
                return Err(Error::unsupported(name, "more than 16 dimensions"));
            }
            Ok((
                Win {
                    dimensions: window_dimensions,
                    strides: window_strides,
                    padding,
                    base_dilation: &ONES[..n],
                    window_dilation: &ONES[..n],
                },
                Some(*select_prim),
            ))
        }
        _ => Err(wrong_params(name)),
    }
}

/// JAX's `_common_reduce_window_shape_rule`: checks the window against an
/// operand of shape `shape` and returns the shape of the result.
fn window_shape(name: &'static str, shape: &Shape, win: &Win<'_>) -> Result<Vec<usize>> {
    let rank = shape.rank();
    let lens = [
        win.dimensions.len(),
        win.strides.len(),
        win.padding.len(),
        win.base_dilation.len(),
        win.window_dilation.len(),
    ];
    if lens.iter().any(|&n| n != rank) {
        return Err(Error::type_error(
            name,
            format!("the window needs {rank} entries for an operand of shape [{shape}]"),
        ));
    }
    if win
        .dimensions
        .iter()
        .chain(win.strides)
        .chain(win.base_dilation)
        .chain(win.window_dilation)
        .any(|&d| d == 0)
    {
        return Err(Error::type_error(
            name,
            "window dimensions, strides, and dilations must be positive",
        ));
    }
    if win.padding.iter().any(|&(lo, hi)| lo < 0 || hi < 0) {
        return Err(Error::type_error(
            name,
            format!("padding must not be negative, got {:?}", win.padding),
        ));
    }
    Ok(w::reduce_window_shape(shape, &win.kernel()))
}

/// The attributes of `stablehlo.reduce_window`.
fn reduce_window_attrs(win: &Win<'_>) -> String {
    format!(
        "base_dilations = {}, padding = {}, window_dilations = {}, window_dimensions = {}, \
         window_strides = {}",
        i64_array(win.base_dilation),
        padding_attr(win.padding),
        i64_array(win.window_dilation),
        i64_array(win.dimensions),
        i64_array(win.strides),
    )
}

/// The identity of a reduction (or of the selection of `select_and_*`) as
/// a scalar.
fn identity(op: ReduceOp, dtype: DType) -> HostArray {
    with_dtype!(dtype, |T| HostArray::from_vec(
        vec![match op {
            ReduceOp::Sum => T::from_value(Value::Int(0)),
            ReduceOp::Max => <T as Ops>::lowest(),
            ReduceOp::Min => <T as Ops>::highest(),
        }],
        Shape::scalar()
    ))
}

/// The reduction whose identity pads the operand of a selection.
fn chooser(select_prim: SelectPrim) -> ReduceOp {
    match select_prim {
        SelectPrim::Ge => ReduceOp::Max,
        SelectPrim::Le => ReduceOp::Min,
    }
}

fn direction(select_prim: SelectPrim) -> &'static str {
    match select_prim {
        SelectPrim::Ge => "GE",
        SelectPrim::Le => "LE",
    }
}

/// `reduce_window_sum`, `reduce_window_max`, `reduce_window_min`.
#[derive(Debug)]
pub(crate) struct ReduceWindow {
    name: &'static str,
    op: ReduceOp,
}

/// Sums over windows ([`Params::ReduceWindow`]).
pub static REDUCE_WINDOW_SUM: Prim = Prim::new(&ReduceWindow {
    name: "reduce_window_sum",
    op: ReduceOp::Sum,
});
/// The maximum over windows, propagating NaN.
pub static REDUCE_WINDOW_MAX: Prim = Prim::new(&ReduceWindow {
    name: "reduce_window_max",
    op: ReduceOp::Max,
});
/// The minimum over windows, propagating NaN.
pub static REDUCE_WINDOW_MIN: Prim = Prim::new(&ReduceWindow {
    name: "reduce_window_min",
    op: ReduceOp::Min,
});

impl Primitive for ReduceWindow {
    fn name(&self) -> &'static str {
        self.name
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name, inputs, 1)?;
        let Params::ReduceWindow { .. } = params else {
            return Err(wrong_params(self.name));
        };
        let (win, _) = window_of(self.name, params)?;
        let x = &inputs[0];
        // Complex numbers have no order for the max and min windows (whose
        // derivatives select elements).
        let unordered = x.dtype.is_complex() && self.op != ReduceOp::Sum;
        if x.dtype == DType::Bool || unordered || !self.op.binary().supports(x.dtype) {
            return Err(Error::type_error(
                self.name,
                format!("does not accept {} operands", x.dtype),
            ));
        }
        Ok(vec![AVal::new(
            window_shape(self.name, &x.shape, &win)?,
            x.dtype,
        )])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let (win, _) = window_of(self.name, params)?;
        let x = &inputs[0];
        let shape = window_shape(self.name, x.shape(), &win)?;
        let b = with_buffer!(x.buffer(), |v| Buffer::from_vec(w::reduce_window(
            v,
            x.shape(),
            &win.kernel(),
            self.op
        )));
        Ok(vec![HostArray::from_buffer(b, shape)])
    }

    /// JAX's `_reduce_window_batch_rule`: the batch dimension gets a window
    /// of size 1.
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let (win, _) = window_of(self.name, params)?;
        let x = &inputs[0];
        let b = batched_operand(self.name, x)?;
        let out = batching::bind1(
            cx,
            Prim::new(self),
            std::slice::from_ref(&x.atom),
            win.insert(b).reduce_window(),
        )?;
        Ok(vec![Batched::mapped(out, b)])
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let (win, _) = window_of(self.name, params)?;
        let dtype = inputs[0].aval.dtype;
        let init = cx.constant(&identity(self.op, dtype));
        let scalar = AVal::scalar(dtype);
        let op = self.op;
        let mut body = |cx: &mut dyn LowerCx, args: &[HloValue]| {
            let (a, b) = (&args[0], &args[1]);
            Ok(vec![match op {
                ReduceOp::Sum => cx.op1("stablehlo.add", args, "", &scalar),
                ReduceOp::Max => cx.min_max("stablehlo.maximum", a, b, &scalar),
                ReduceOp::Min => cx.min_max("stablehlo.minimum", a, b, &scalar),
            }])
        };
        let mut regions = [Region {
            args: vec![AVal::scalar(dtype), AVal::scalar(dtype)],
            body: &mut body,
        }];
        cx.op_with_regions(
            "stablehlo.reduce_window",
            &[inputs[0].clone(), init],
            &reduce_window_attrs(&win),
            &mut regions,
            outputs,
        )
    }

    /// `reduce_window_sum` is linear; the maximum and the minimum take the
    /// tangent of the selected element with `select_and_gather_add`, as
    /// JAX's `_reduce_window_chooser_jvp_rule`.
    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let (win, _) = window_of(self.name, params)?;
        let select_prim = match self.op {
            ReduceOp::Sum => {
                return sad::linear_jvp(cx, Prim::new(self), primals, tangents, params);
            }
            ReduceOp::Max => SelectPrim::Ge,
            ReduceOp::Min => SelectPrim::Le,
        };
        let ans = bind1(cx, Prim::new(self), primals, params.clone())?;
        let t = tangents[0]
            .as_ref()
            .map(|t| {
                bind1(
                    cx,
                    SELECT_AND_GATHER_ADD,
                    &[t.clone(), primals[0].clone()],
                    win.insert_none().select_and_gather_add(select_prim),
                )
            })
            .transpose()?;
        Ok((vec![ans], vec![t]))
    }

    /// JAX's `_reduce_window_sum_transpose_rule`: the cotangent, padded
    /// (with holes for the strides), summed over windows with the base
    /// dilation as strides.
    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        if self.op != ReduceOp::Sum {
            return Err(Error::unsupported(
                self.name,
                "only reduce_window_sum is linear",
            ));
        }
        let (win, _) = window_of(self.name, params)?;
        let Some(ct) = &cotangents[0] else {
            return Ok(vec![None]);
        };
        let operand = inputs[0].aval();
        let rank = operand.shape.rank();
        let pads = vjp_lhs_padding(
            &operand.shape,
            win.dimensions,
            win.strides,
            &ct.aval().shape,
            win.padding,
            win.base_dilation,
            win.window_dilation,
        );
        let padding_config = pads
            .iter()
            .zip(win.strides)
            .map(|(&(lo, hi), &s)| (lo, hi, s - 1))
            .collect();
        let padded = bind1(
            cx,
            PAD,
            &[ct.clone(), scalar(ct.aval().dtype, Value::Int(0))],
            Params::Pad { padding_config },
        )?;
        let result = bind1(
            cx,
            REDUCE_WINDOW_SUM,
            &[padded],
            Params::ReduceWindow {
                window_dimensions: win.dimensions.to_vec(),
                window_strides: win.base_dilation.to_vec(),
                padding: vec![(0, 0); rank],
                base_dilation: ones(rank),
                window_dilation: win.window_dilation.to_vec(),
            },
        )?;
        Ok(vec![Some(result)])
    }
}

impl Win<'_> {
    /// The window as owned parameters.
    fn insert_none(&self) -> OwnedWin {
        OwnedWin {
            dimensions: self.dimensions.to_vec(),
            strides: self.strides.to_vec(),
            padding: self.padding.to_vec(),
            base_dilation: self.base_dilation.to_vec(),
            window_dilation: self.window_dilation.to_vec(),
        }
    }
}

/// Checks the operands of `select_and_*`: the same type, a float or an
/// integer (complex numbers are not ordered).
fn check_pair(name: &'static str, a: &AVal, b: &AVal, floats_only: bool) -> Result<()> {
    if a.dtype != b.dtype
        || a.dtype == DType::Bool
        || a.dtype.is_complex()
        || (floats_only && !a.dtype.is_float())
    {
        return Err(Error::type_error(
            name,
            format!("does not accept operands {a} and {b}"),
        ));
    }
    Ok(())
}

/// `select_and_scatter_add`.
#[derive(Debug)]
pub(crate) struct SelectAndScatterAdd;

/// For each window of the operand (the second input), adds the source
/// element (the first input) at the selected element: the gradient of
/// max (`ge`) or min (`le`) pooling ([`Params::SelectAndScatterAdd`]).
pub static SELECT_AND_SCATTER_ADD: Prim = Prim::new(&SelectAndScatterAdd);

impl Primitive for SelectAndScatterAdd {
    fn name(&self) -> &'static str {
        "select_and_scatter_add"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        let name = self.name();
        arity(name, inputs, 2)?;
        let Params::SelectAndScatterAdd { .. } = params else {
            return Err(wrong_params(name));
        };
        let (win, _) = window_of(name, params)?;
        let (source, operand) = (&inputs[0], &inputs[1]);
        check_pair(name, source, operand, false)?;
        let windows = window_shape(name, &operand.shape, &win)?;
        if source.shape.dims() != windows.as_slice() {
            return Err(Error::type_error(
                name,
                format!("the source must have the shape of the windows {windows:?}, got {source}"),
            ));
        }
        Ok(vec![operand.clone()])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let (win, select_prim) = window_of(self.name(), params)?;
        let ge = select_prim == Some(SelectPrim::Ge);
        let (source, operand) = (&inputs[0], &inputs[1]);
        let b = with_buffer!(source.buffer(), |s| Buffer::from_vec(
            w::select_and_scatter_add(
                s,
                operand.as_slice().expect("same types"),
                operand.shape(),
                win.dimensions,
                win.strides,
                win.padding,
                ge,
            )
        ));
        Ok(vec![HostArray::from_buffer(b, operand.shape().clone())])
    }

    /// JAX's `_select_and_scatter_add_batch_rule`.
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let (win, select_prim) = window_of(self.name(), params)?;
        let source = bdim_at_front(cx, &inputs[0])?;
        let operand = bdim_at_front(cx, &inputs[1])?;
        let out = batching::bind1(
            cx,
            SELECT_AND_SCATTER_ADD,
            &[source, operand],
            win.insert(0)
                .select_and_scatter_add(select_prim.expect("select_prim")),
        )?;
        Ok(vec![Batched::mapped(out, 0)])
    }

    /// As JAX lowers it on CPU: the operand is padded with the identity of
    /// the selection, and the result is sliced back.
    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let (win, select_prim) = window_of(self.name(), params)?;
        let select_prim = select_prim.expect("select_prim");
        let (source, mut operand) = (inputs[0].clone(), inputs[1].clone());
        let aval = operand.aval.clone();
        let dtype = aval.dtype;
        let rank = aval.shape.rank();
        let padded = win.padding.iter().any(|&p| p != (0, 0));
        if padded {
            let pad_value = cx.constant(&identity(chooser(select_prim), dtype));
            let shape: Vec<usize> = (0..rank)
                .map(|i| (aval.shape[i] as i64 + win.padding[i].0 + win.padding[i].1) as usize)
                .collect();
            let lows: Vec<i64> = win.padding.iter().map(|p| p.0).collect();
            let highs: Vec<i64> = win.padding.iter().map(|p| p.1).collect();
            let list = |v: &[i64]| {
                if v.is_empty() {
                    String::from("array<i64>")
                } else {
                    let items: Vec<String> = v.iter().map(ToString::to_string).collect();
                    format!("array<i64: {}>", items.join(", "))
                }
            };
            let attrs = format!(
                "edge_padding_high = {}, edge_padding_low = {}, interior_padding = {}",
                list(&highs),
                list(&lows),
                i64_array(&vec![0; rank]),
            );
            operand = cx.op1(
                "stablehlo.pad",
                &[operand, pad_value],
                &attrs,
                &AVal::new(shape, dtype),
            );
        }
        let zero = cx.constant(&identity(ReduceOp::Sum, dtype));
        let scalar = AVal::scalar(dtype);
        let pred = AVal::scalar(DType::Bool);
        let dir = direction(select_prim);
        let mut select = |cx: &mut dyn LowerCx, args: &[HloValue]| {
            Ok(vec![compare(cx, dir, &args[0], &args[1], &pred)])
        };
        let mut scatter = |cx: &mut dyn LowerCx, args: &[HloValue]| {
            Ok(vec![cx.op1("stablehlo.add", args, "", &scalar)])
        };
        let mut regions = [
            Region {
                args: vec![scalar.clone(), scalar.clone()],
                body: &mut select,
            },
            Region {
                args: vec![scalar.clone(), scalar.clone()],
                body: &mut scatter,
            },
        ];
        let attrs = format!(
            "padding = {}, window_dimensions = {}, window_strides = {}",
            padding_attr(&vec![(0, 0); rank]),
            i64_array(win.dimensions),
            i64_array(win.strides),
        );
        let out_aval = operand.aval.clone();
        let out = cx.op_with_regions(
            "stablehlo.select_and_scatter",
            &[operand, source, zero],
            &attrs,
            &mut regions,
            std::slice::from_ref(&out_aval),
        )?;
        if !padded {
            return Ok(out);
        }
        let starts: Vec<usize> = win.padding.iter().map(|p| p.0 as usize).collect();
        let limits: Vec<usize> = (0..rank).map(|i| starts[i] + aval.shape[i]).collect();
        let attrs = format!(
            "limit_indices = {}, start_indices = {}, strides = {}",
            i64_array(&limits),
            i64_array(&starts),
            i64_array(&ones(rank)),
        );
        Ok(vec![cx.op1("stablehlo.slice", &out, &attrs, &outputs[0])])
    }

    /// JAX's `_select_and_scatter_add_jvp`: linear in the source.
    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let ans = bind1(cx, SELECT_AND_SCATTER_ADD, primals, params.clone())?;
        let t = tangents[0]
            .as_ref()
            .map(|t| {
                bind1(
                    cx,
                    SELECT_AND_SCATTER_ADD,
                    &[t.clone(), primals[1].clone()],
                    params.clone(),
                )
            })
            .transpose()?;
        Ok((vec![ans], vec![t]))
    }

    /// JAX's `_select_and_scatter_add_transpose`: `select_and_gather_add`.
    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        if !inputs[0].is_linear() || inputs[1].is_linear() {
            return Err(Error::unsupported(self.name(), "linear only in the source"));
        }
        let (win, select_prim) = window_of(self.name(), params)?;
        let Some(t) = &cotangents[0] else {
            return Ok(vec![None, None]);
        };
        let source_t = bind1(
            cx,
            SELECT_AND_GATHER_ADD,
            &[t.clone(), inputs[1].constant().clone()],
            win.insert_none()
                .select_and_gather_add(select_prim.expect("select_prim")),
        )?;
        Ok(vec![Some(source_t), None])
    }
}

/// `select_and_gather_add`.
#[derive(Debug)]
pub(crate) struct SelectAndGatherAdd;

/// For each window of the operand (the second input), the element of the
/// tangents (the first input) at the selected element: the JVP of max
/// (`ge`) or min (`le`) pooling ([`Params::SelectAndGatherAdd`]).
pub static SELECT_AND_GATHER_ADD: Prim = Prim::new(&SelectAndGatherAdd);

impl Primitive for SelectAndGatherAdd {
    fn name(&self) -> &'static str {
        "select_and_gather_add"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        let name = self.name();
        arity(name, inputs, 2)?;
        let Params::SelectAndGatherAdd { .. } = params else {
            return Err(wrong_params(name));
        };
        let (win, _) = window_of(name, params)?;
        let (tangents, operand) = (&inputs[0], &inputs[1]);
        check_pair(name, tangents, operand, true)?;
        if tangents.shape != operand.shape {
            return Err(Error::type_error(
                name,
                format!("tangents and operand shapes must match, got {tangents} and {operand}"),
            ));
        }
        Ok(vec![AVal::new(
            window_shape(name, &operand.shape, &win)?,
            operand.dtype,
        )])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let (win, select_prim) = window_of(self.name(), params)?;
        let ge = select_prim == Some(SelectPrim::Ge);
        let (tangents, operand) = (&inputs[0], &inputs[1]);
        let shape = window_shape(self.name(), operand.shape(), &win)?;
        let b = with_buffer!(tangents.buffer(), |t| Buffer::from_vec(
            w::select_and_gather_add(
                t,
                operand.as_slice().expect("same types"),
                operand.shape(),
                &win.kernel(),
                ge,
            )
        ));
        Ok(vec![HostArray::from_buffer(b, shape)])
    }

    /// JAX's `_select_and_gather_add_batching_rule`.
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let (win, select_prim) = window_of(self.name(), params)?;
        let t = bdim_at_front(cx, &inputs[0])?;
        let x = bdim_at_front(cx, &inputs[1])?;
        let out = batching::bind1(
            cx,
            SELECT_AND_GATHER_ADD,
            &[t, x],
            win.insert(0)
                .select_and_gather_add(select_prim.expect("select_prim")),
        )?;
        Ok(vec![Batched::mapped(out, 0)])
    }

    /// JAX's `_select_and_gather_add_lowering`: a `reduce_window` of pairs.
    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let (win, select_prim) = window_of(self.name(), params)?;
        let select_prim = select_prim.expect("select_prim");
        let dtype = inputs[1].aval.dtype;
        let init = cx.constant(&identity(chooser(select_prim), dtype));
        let zero = cx.constant(&identity(ReduceOp::Sum, dtype));
        let scalar = AVal::scalar(dtype);
        let pred = AVal::scalar(DType::Bool);
        let dir = direction(select_prim);
        let mut body = |cx: &mut dyn LowerCx, args: &[HloValue]| {
            let (kx, vx, ky, vy) = (&args[0], &args[1], &args[2], &args[3]);
            let which = compare(cx, dir, kx, ky, &pred);
            let k = cx.op1(
                "stablehlo.select",
                &[which.clone(), kx.clone(), ky.clone()],
                "",
                &scalar,
            );
            let v = cx.op1(
                "stablehlo.select",
                &[which, vx.clone(), vy.clone()],
                "",
                &scalar,
            );
            Ok(vec![k, v])
        };
        let mut regions = [Region {
            args: vec![scalar.clone(); 4],
            body: &mut body,
        }];
        let results = [outputs[0].clone(), outputs[0].clone()];
        let mut out = cx.op_with_regions(
            "stablehlo.reduce_window",
            &[inputs[1].clone(), inputs[0].clone(), init, zero],
            &reduce_window_attrs(&win),
            &mut regions,
            &results,
        )?;
        Ok(vec![out.remove(1)])
    }

    /// JAX's `_select_and_gather_add_jvp`: linear in the tangents.
    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let ans = bind1(cx, SELECT_AND_GATHER_ADD, primals, params.clone())?;
        let t = tangents[0]
            .as_ref()
            .map(|t| {
                bind1(
                    cx,
                    SELECT_AND_GATHER_ADD,
                    &[t.clone(), primals[1].clone()],
                    params.clone(),
                )
            })
            .transpose()?;
        Ok((vec![ans], vec![t]))
    }

    /// JAX's `_select_and_gather_add_transpose`: `select_and_scatter_add`,
    /// with the operand dilated for a base dilation (not supported with a
    /// window dilation, as in JAX).
    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        let name = self.name();
        if !inputs[0].is_linear() || inputs[1].is_linear() {
            return Err(Error::unsupported(name, "linear only in the tangents"));
        }
        let (win, select_prim) = window_of(name, params)?;
        let select_prim = select_prim.expect("select_prim");
        if win.window_dilation.iter().any(|&d| d != 1) {
            return Err(Error::unsupported(
                name,
                format!(
                    "VJP not implemented for select_and_gather (MaxPool) with window dilation, \
                     got window_dilation={:?}",
                    win.window_dilation
                ),
            ));
        }
        let Some(t) = &cotangents[0] else {
            return Ok(vec![None, None]);
        };
        let mut operand = inputs[1].constant().clone();
        let rank = operand.aval().shape.rank();
        let dilated = win.base_dilation.iter().any(|&d| d != 1);
        if dilated {
            let dtype = operand.aval().dtype;
            let pad_value = identity(chooser(select_prim), dtype).get(0);
            operand = bind1(
                cx,
                PAD,
                &[operand, scalar(dtype, pad_value)],
                Params::Pad {
                    padding_config: win.base_dilation.iter().map(|&d| (0, 0, d - 1)).collect(),
                },
            )?;
        }
        let mut result = bind1(
            cx,
            SELECT_AND_SCATTER_ADD,
            &[t.clone(), operand],
            Params::SelectAndScatterAdd {
                select_prim,
                window_dimensions: win.dimensions.to_vec(),
                window_strides: win.strides.to_vec(),
                padding: win.padding.to_vec(),
            },
        )?;
        if dilated {
            let shape = result.aval().shape;
            result = bind1(
                cx,
                SLICE,
                &[result],
                Params::Slice {
                    start_indices: vec![0; rank],
                    limit_indices: shape.dims().to_vec(),
                    strides: win.base_dilation.to_vec(),
                },
            )?;
        }
        Ok(vec![Some(result), None])
    }
}
