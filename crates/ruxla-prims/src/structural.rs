//! Primitives that rearrange elements.

use ruxla_ir::Atom;
use ruxla_ir::ad::{AdCx, Tangent, TransposeInput};
use ruxla_ir::batching::{BatchCx, Batched};
use ruxla_ir::lowering::{HloValue, LowerCx, i64_array};
use ruxla_ir::{
    AVal, DType, Error, EvalCx, HostArray, Params, Prim, Primitive, Result, Shape, Value,
};
use ruxla_kernels::array as k;
use ruxla_kernels::{Buffer, with_buffer, with_dtype};

use crate::batching::{self, batched_operand};
use crate::structural_ad as sad;
use crate::util::{arity, check_axes, indices, integer, wrong_params};

macro_rules! prim {
    ($ty:ident, $name:literal, $static:ident, $doc:literal) => {
        #[derive(Debug)]
        pub(crate) struct $ty;
        #[doc = $doc]
        pub static $static: Prim = Prim::new(&$ty);
    };
}

prim!(
    BroadcastInDim,
    "broadcast_in_dim",
    BROADCAST_IN_DIM,
    "Broadcasts to a larger shape ([`Params::BroadcastInDim`])."
);
prim!(
    Reshape,
    "reshape",
    RESHAPE,
    "Changes the shape, keeping the elements in row-major order."
);
prim!(
    Transpose,
    "transpose",
    TRANSPOSE,
    "Permutes the dimensions."
);
prim!(Slice, "slice", SLICE, "A static slice, with strides.");
prim!(
    DynamicSlice,
    "dynamic_slice",
    DYNAMIC_SLICE,
    "A slice at run-time start indices (one integer scalar per dimension), clamped to stay in bounds."
);
prim!(
    DynamicUpdateSlice,
    "dynamic_update_slice",
    DYNAMIC_UPDATE_SLICE,
    "Writes an update at run-time start indices, clamped to stay in bounds."
);
prim!(
    Concatenate,
    "concatenate",
    CONCATENATE,
    "Joins arrays along a dimension."
);
prim!(
    Pad,
    "pad",
    PAD,
    "Pads with a scalar value; negative padding removes elements."
);
prim!(Rev, "rev", REV, "Reverses dimensions.");
prim!(Iota, "iota", IOTA, "The indices along a dimension.");

fn out(x: &HostArray, b: Buffer, shape: impl Into<Shape>) -> Vec<HostArray> {
    let _ = x;
    vec![HostArray::from_buffer(b, shape)]
}

impl Primitive for BroadcastInDim {
    fn name(&self) -> &'static str {
        "broadcast_in_dim"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let Params::BroadcastInDim {
            shape,
            broadcast_dimensions: dims,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        let ok = dims.len() == x.shape.rank()
            && dims.windows(2).all(|w| w[0] < w[1])
            && dims
                .iter()
                .enumerate()
                .all(|(i, &d)| d < shape.rank() && (x.shape[i] == 1 || x.shape[i] == shape[d]));
        if !ok {
            return Err(Error::type_error(
                self.name(),
                format!("cannot broadcast {x} to [{shape}] with {dims:?}"),
            ));
        }
        Ok(vec![AVal::new(shape.clone(), x.dtype)])
    }
    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::BroadcastInDim {
            shape,
            broadcast_dimensions,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        let b = with_buffer!(x.buffer(), |v| Buffer::from_vec(k::broadcast_in_dim(
            v,
            x.shape(),
            shape,
            broadcast_dimensions
        )));
        Ok(out(x, b, shape.clone()))
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::BroadcastInDim {
            shape,
            broadcast_dimensions,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        // As in JAX, the batch dimension moves to the front, which keeps the
        // broadcast dimensions increasing.
        let x = batching::bdim_at_front(cx, &inputs[0])?;
        let mut dims = vec![0];
        dims.extend(broadcast_dimensions.iter().map(|&d| d + 1));
        let n = cx.axis_size();
        let out = batching::bind1(
            cx,
            BROADCAST_IN_DIM,
            &[x],
            Params::BroadcastInDim {
                shape: batching::insert_dim(shape.dims(), 0, n).into(),
                broadcast_dimensions: dims,
            },
        )?;
        Ok(vec![Batched::mapped(out, 0)])
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::BroadcastInDim {
            broadcast_dimensions: dims,
            ..
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let attrs = format!("broadcast_dimensions = {}", i64_array(dims));
        Ok(vec![cx.op1(
            "stablehlo.broadcast_in_dim",
            inputs,
            &attrs,
            &outputs[0],
        )])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        sad::linear_jvp(cx, Prim::new(self), primals, tangents, params)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        sad::broadcast_in_dim_transpose(cx, &cotangents[0], &inputs[0], params)
    }
}

impl Primitive for Reshape {
    fn name(&self) -> &'static str {
        "reshape"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let Params::Reshape { new_sizes } = params else {
            return Err(wrong_params(self.name()));
        };
        if new_sizes.checked_size() != Some(inputs[0].shape.size()) {
            return Err(Error::type_error(
                self.name(),
                format!("cannot reshape {} to [{new_sizes}]", inputs[0]),
            ));
        }
        Ok(vec![AVal::new(new_sizes.clone(), inputs[0].dtype)])
    }
    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::Reshape { new_sizes } = params else {
            return Err(wrong_params(self.name()));
        };
        Ok(vec![inputs[0].clone().reshape(new_sizes.clone())])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::Reshape { new_sizes } = params else {
            return Err(wrong_params(self.name()));
        };
        let x = batching::bdim_at_front(cx, &inputs[0])?;
        let n = cx.axis_size();
        let out = batching::bind1(
            cx,
            RESHAPE,
            &[x],
            Params::Reshape {
                new_sizes: batching::insert_dim(new_sizes.dims(), 0, n).into(),
            },
        )?;
        Ok(vec![Batched::mapped(out, 0)])
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        Ok(vec![cx.op1("stablehlo.reshape", inputs, "", &outputs[0])])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        sad::linear_jvp(cx, Prim::new(self), primals, tangents, params)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        let _ = params;
        sad::reshape_transpose(cx, &cotangents[0], &inputs[0])
    }
}

impl Primitive for Transpose {
    fn name(&self) -> &'static str {
        "transpose"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let Params::Transpose { permutation } = params else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        if permutation.len() != x.shape.rank() {
            return Err(Error::type_error(
                self.name(),
                format!("{permutation:?} is not a permutation for {x}"),
            ));
        }
        check_axes(self.name(), permutation, x.shape.rank())?;
        Ok(vec![AVal::new(
            permutation.iter().map(|&p| x.shape[p]).collect::<Vec<_>>(),
            x.dtype,
        )])
    }
    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::Transpose { permutation } = params else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        let shape: Vec<usize> = permutation.iter().map(|&p| x.shape()[p]).collect();
        let b = with_buffer!(x.buffer(), |v| Buffer::from_vec(k::transpose(
            v,
            x.shape(),
            permutation
        )));
        Ok(out(x, b, shape))
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::Transpose { permutation } = params else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        let b = batched_operand(self.name(), x)?;
        let mut perm = vec![b];
        perm.extend(permutation.iter().map(|&p| batching::batched_dim(p, b)));
        let out = batching::bind1(
            cx,
            TRANSPOSE,
            std::slice::from_ref(&x.atom),
            Params::Transpose { permutation: perm },
        )?;
        Ok(vec![Batched::mapped(out, 0)])
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::Transpose { permutation } = params else {
            return Err(wrong_params(self.name()));
        };
        let attrs = format!("permutation = {}", i64_array(permutation));
        Ok(vec![cx.op1(
            "stablehlo.transpose",
            inputs,
            &attrs,
            &outputs[0],
        )])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        sad::linear_jvp(cx, Prim::new(self), primals, tangents, params)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        let _ = inputs;
        sad::transpose_transpose(cx, &cotangents[0], params)
    }
}

fn slice_shape(
    name: &'static str,
    x: &AVal,
    start: &[usize],
    limit: &[usize],
    step: &[usize],
) -> Result<Vec<usize>> {
    let r = x.shape.rank();
    if start.len() != r || limit.len() != r || step.len() != r {
        return Err(Error::type_error(
            name,
            format!("slice bounds must have one entry per dimension of {x}"),
        ));
    }
    (0..r)
        .map(|i| {
            if start[i] > limit[i] || limit[i] > x.shape[i] || step[i] == 0 {
                Err(Error::type_error(
                    name,
                    format!(
                        "invalid slice {}..{} step {} of {x}",
                        start[i], limit[i], step[i]
                    ),
                ))
            } else {
                Ok((limit[i] - start[i]).div_ceil(step[i]))
            }
        })
        .collect()
}

impl Primitive for Slice {
    fn name(&self) -> &'static str {
        "slice"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let Params::Slice {
            start_indices,
            limit_indices,
            strides,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let shape = slice_shape(
            self.name(),
            &inputs[0],
            start_indices,
            limit_indices,
            strides,
        )?;
        Ok(vec![AVal::new(shape, inputs[0].dtype)])
    }
    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::Slice {
            start_indices,
            limit_indices,
            strides,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        let shape = slice_shape(
            self.name(),
            &x.aval(),
            start_indices,
            limit_indices,
            strides,
        )?;
        let b = with_buffer!(x.buffer(), |v| Buffer::from_vec(k::slice(
            v,
            x.shape(),
            start_indices,
            limit_indices,
            strides
        )));
        Ok(out(x, b, shape))
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::Slice {
            start_indices,
            limit_indices,
            strides,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        let b = batched_operand(self.name(), x)?;
        let n = cx.axis_size();
        let out = batching::bind1(
            cx,
            SLICE,
            std::slice::from_ref(&x.atom),
            Params::Slice {
                start_indices: batching::insert_dim(start_indices, b, 0),
                limit_indices: batching::insert_dim(limit_indices, b, n),
                strides: batching::insert_dim(strides, b, 1),
            },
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
        let Params::Slice {
            start_indices,
            limit_indices,
            strides,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let attrs = format!(
            "start_indices = {}, limit_indices = {}, strides = {}",
            i64_array(start_indices),
            i64_array(limit_indices),
            i64_array(strides)
        );
        Ok(vec![cx.op1("stablehlo.slice", inputs, &attrs, &outputs[0])])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        sad::linear_jvp(cx, SLICE, primals, tangents, params)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        sad::slice_transpose(cx, &cotangents[0], &inputs[0], params)
    }
}

/// Checks run-time start indices: one integer scalar per dimension, all of
/// one type.
fn check_starts(name: &'static str, x: &AVal, starts: &[AVal]) -> Result<()> {
    if starts.len() != x.shape.rank() {
        return Err(Error::type_error(
            name,
            format!("expected {} start indices for {x}", x.shape.rank()),
        ));
    }
    for s in starts {
        integer(name, s)?;
        if s.shape.rank() != 0 || s.dtype != starts[0].dtype {
            return Err(Error::type_error(
                name,
                format!("start indices must be scalars of one type, got {s}"),
            ));
        }
    }
    Ok(())
}

fn starts(inputs: &[HostArray]) -> Vec<i64> {
    inputs.iter().map(|s| indices(s)[0]).collect()
}

impl Primitive for DynamicSlice {
    fn name(&self) -> &'static str {
        "dynamic_slice"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        let Params::DynamicSlice { slice_sizes } = params else {
            return Err(wrong_params(self.name()));
        };
        let Some((x, rest)) = inputs.split_first() else {
            return Err(Error::type_error(self.name(), "expected an operand"));
        };
        check_starts(self.name(), x, rest)?;
        if slice_sizes.len() != x.shape.rank()
            || slice_sizes.iter().zip(x.shape.dims()).any(|(s, n)| s > n)
        {
            return Err(Error::type_error(
                self.name(),
                format!("invalid slice sizes {slice_sizes:?} for {x}"),
            ));
        }
        Ok(vec![AVal::new(slice_sizes.clone(), x.dtype)])
    }
    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::DynamicSlice { slice_sizes } = params else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        let s = starts(&inputs[1..]);
        let b = with_buffer!(x.buffer(), |v| Buffer::from_vec(k::dynamic_slice(
            v,
            x.shape(),
            &s,
            slice_sizes
        )));
        Ok(out(x, b, slice_sizes.clone()))
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::DynamicSlice { slice_sizes } = params else {
            return Err(wrong_params(self.name()));
        };
        // A gather, as in JAX.
        crate::indexing::batch_dynamic_slice(cx, &inputs[0], &inputs[1..], slice_sizes)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::DynamicSlice { slice_sizes } = params else {
            return Err(wrong_params(self.name()));
        };
        let attrs = format!("slice_sizes = {}", i64_array(slice_sizes));
        Ok(vec![cx.op1(
            "stablehlo.dynamic_slice",
            inputs,
            &attrs,
            &outputs[0],
        )])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        // `_dynamic_slice_jvp`: the tangent sliced at the same indices.
        sad::linear_jvp(cx, DYNAMIC_SLICE, primals, tangents, params)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        _: &Params,
    ) -> Result<Vec<Tangent>> {
        sad::dynamic_slice_transpose(cx, &cotangents[0], inputs)
    }
}

impl Primitive for DynamicUpdateSlice {
    fn name(&self) -> &'static str {
        "dynamic_update_slice"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        if *params != Params::None {
            return Err(wrong_params(self.name()));
        }
        if inputs.len() < 2 {
            return Err(Error::type_error(
                self.name(),
                "expected an operand and an update",
            ));
        }
        let (x, u) = (&inputs[0], &inputs[1]);
        check_starts(self.name(), x, &inputs[2..])?;
        let fits = u.shape.rank() == x.shape.rank()
            && u.shape.iter().zip(x.shape.dims()).all(|(a, b)| a <= b);
        if u.dtype != x.dtype || !fits {
            return Err(Error::type_error(
                self.name(),
                format!("update {u} does not fit {x}"),
            ));
        }
        Ok(vec![x.clone()])
    }
    fn eval(&self, _: &dyn EvalCx, inputs: &[HostArray], _: &Params) -> Result<Vec<HostArray>> {
        let (x, u) = (&inputs[0], &inputs[1]);
        let s = starts(&inputs[2..]);
        let b = with_buffer!(x.buffer(), |v| Buffer::from_vec(k::dynamic_update_slice(
            v,
            x.shape(),
            u.as_slice().expect("same types"),
            u.shape(),
            &s
        )));
        Ok(out(x, b, x.shape().clone()))
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        if *params != Params::None {
            return Err(wrong_params(self.name()));
        }
        // A scatter, as in JAX.
        crate::indexing::batch_dynamic_update_slice(cx, &inputs[0], &inputs[1], &inputs[2..])
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        Ok(vec![cx.op1(
            "stablehlo.dynamic_update_slice",
            inputs,
            "",
            &outputs[0],
        )])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        _: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        sad::dynamic_update_slice_jvp(cx, primals, tangents)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        _: &Params,
    ) -> Result<Vec<Tangent>> {
        sad::dynamic_update_slice_transpose(cx, &cotangents[0], inputs)
    }
}

impl Primitive for Concatenate {
    fn name(&self) -> &'static str {
        "concatenate"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        let Params::Concatenate { dimension } = params else {
            return Err(wrong_params(self.name()));
        };
        let Some(first) = inputs.first() else {
            return Err(Error::type_error(self.name(), "expected operands"));
        };
        if *dimension >= first.shape.rank() {
            return Err(Error::type_error(
                self.name(),
                format!("dimension {dimension} is out of bounds for {first}"),
            ));
        }
        let mut shape = first.shape.dims().to_vec();
        shape[*dimension] = 0;
        for x in inputs {
            let compatible = x.dtype == first.dtype
                && x.shape.rank() == first.shape.rank()
                && (0..shape.len()).all(|i| i == *dimension || x.shape[i] == first.shape[i]);
            if !compatible {
                return Err(Error::type_error(
                    self.name(),
                    format!("cannot join {x} with {first}"),
                ));
            }
            shape[*dimension] += x.shape[*dimension];
        }
        Ok(vec![AVal::new(shape, first.dtype)])
    }
    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::Concatenate { dimension } = params else {
            return Err(wrong_params(self.name()));
        };
        let avals: Vec<AVal> = inputs.iter().map(HostArray::aval).collect();
        let shape = self.abstract_eval(&avals, params)?.remove(0).shape;
        let b = with_buffer!(inputs[0].buffer(), |first| {
            let parts: Vec<(&[_], &[usize])> =
                std::iter::once((first.as_slice(), inputs[0].shape().dims()))
                    .chain(
                        inputs[1..]
                            .iter()
                            .map(|x| (x.as_slice().expect("same types"), x.shape().dims())),
                    )
                    .collect();
            Buffer::from_vec(k::concatenate(&parts, *dimension))
        });
        Ok(vec![HostArray::from_buffer(b, shape)])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::Concatenate { dimension } = params else {
            return Err(wrong_params(self.name()));
        };
        // As in JAX, every operand gets its batch dimension first.
        let atoms = inputs
            .iter()
            .map(|x| batching::bdim_at_front(cx, x))
            .collect::<Result<Vec<_>>>()?;
        let out = batching::bind1(
            cx,
            CONCATENATE,
            &atoms,
            Params::Concatenate {
                dimension: dimension + 1,
            },
        )?;
        Ok(vec![Batched::mapped(out, 0)])
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::Concatenate { dimension } = *params else {
            return Err(wrong_params(self.name()));
        };
        let attrs = format!("dimension = {dimension} : i64");
        Ok(vec![cx.op1(
            "stablehlo.concatenate",
            inputs,
            &attrs,
            &outputs[0],
        )])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        sad::linear_jvp_all(cx, CONCATENATE, primals, tangents, params)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        sad::concatenate_transpose(cx, &cotangents[0], inputs, params)
    }
}

fn padded_shape(x: &AVal, config: &[(i64, i64, usize)]) -> Option<Vec<usize>> {
    if config.len() != x.shape.rank() {
        return None;
    }
    let dims = x
        .shape
        .iter()
        .zip(config)
        .map(|(&n, &(lo, hi, int))| {
            let (n, int) = (n as i128, int as i128);
            let inner = if n == 0 { 0 } else { n + (n - 1) * int };
            usize::try_from(i128::from(lo) + i128::from(hi) + inner).ok()
        })
        .collect::<Option<Vec<usize>>>()?;
    Shape::new(&dims).checked_size().map(|_| dims)
}

impl Primitive for Pad {
    fn name(&self) -> &'static str {
        "pad"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 2)?;
        let Params::Pad { padding_config } = params else {
            return Err(wrong_params(self.name()));
        };
        let (x, v) = (&inputs[0], &inputs[1]);
        if v.shape.rank() != 0 || v.dtype != x.dtype {
            return Err(Error::type_error(
                self.name(),
                format!("the padding value must be a scalar like {x}, got {v}"),
            ));
        }
        let shape = padded_shape(x, padding_config).ok_or_else(|| {
            Error::type_error(
                self.name(),
                format!("invalid padding {padding_config:?} of {x}"),
            )
        })?;
        Ok(vec![AVal::new(shape, x.dtype)])
    }
    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::Pad { padding_config } = params else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        let shape = padded_shape(&x.aval(), padding_config).expect("checked");
        let b = with_buffer!(x.buffer(), |v| {
            let value = inputs[1].as_slice().expect("same types")[0];
            Buffer::from_vec(k::pad(v, x.shape(), value, padding_config))
        });
        Ok(out(x, b, shape))
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::Pad { padding_config } = params else {
            return Err(wrong_params(self.name()));
        };
        let (x, value) = (&inputs[0], &inputs[1]);
        // As in JAX: an unbatched operand is broadcast at the front, and the
        // batch dimension is not padded.
        let (operand, b) = match x.bdim {
            Some(b) => (x.atom.clone(), b),
            None => (batching::bdim_at_front(cx, x)?, 0),
        };
        let mut config = padding_config.clone();
        config.insert(b, (0, 0, 0));
        let params = Params::Pad {
            padding_config: config,
        };
        if value.bdim.is_none() {
            let out = batching::bind1(cx, PAD, &[operand, value.atom.clone()], params)?;
            return Ok(vec![Batched::mapped(out, b)]);
        }
        // A padding value that differs between examples: pad with zeros and
        // a mask, and select the padding value where the mask is false.
        let aval = operand.aval();
        let zero = batching::literal(aval.dtype, Value::Int(0));
        let padded = batching::bind1(cx, PAD, &[operand, zero], params.clone())?;
        let ones = batching::bind1(
            cx,
            BROADCAST_IN_DIM,
            &[batching::literal(DType::Bool, Value::Bool(true))],
            Params::BroadcastInDim {
                shape: aval.shape.clone(),
                broadcast_dimensions: vec![],
            },
        )?;
        let no = batching::literal(DType::Bool, Value::Bool(false));
        let mask = batching::bind1(cx, PAD, &[ones, no], params)?;
        let value = batching::bind1(
            cx,
            BROADCAST_IN_DIM,
            std::slice::from_ref(&value.atom),
            Params::BroadcastInDim {
                shape: padded.aval().shape,
                broadcast_dimensions: vec![b],
            },
        )?;
        let out = batching::bind1(
            cx,
            crate::elementwise::SELECT_N,
            &[mask, value, padded],
            Params::None,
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
        let Params::Pad { padding_config } = params else {
            return Err(wrong_params(self.name()));
        };
        let list = |f: fn(&(i64, i64, usize)) -> i64| {
            let items: Vec<String> = padding_config.iter().map(|c| f(c).to_string()).collect();
            if items.is_empty() {
                String::from("array<i64>")
            } else {
                format!("array<i64: {}>", items.join(", "))
            }
        };
        let attrs = format!(
            "edge_padding_low = {}, edge_padding_high = {}, interior_padding = {}",
            list(|c| c.0),
            list(|c| c.1),
            list(|c| c.2 as i64)
        );
        Ok(vec![cx.op1("stablehlo.pad", inputs, &attrs, &outputs[0])])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        sad::linear_jvp_all(cx, PAD, primals, tangents, params)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        sad::pad_transpose(cx, &cotangents[0], inputs, params)
    }
}

impl Primitive for Rev {
    fn name(&self) -> &'static str {
        "rev"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let Params::Rev { dimensions } = params else {
            return Err(wrong_params(self.name()));
        };
        check_axes(self.name(), dimensions, inputs[0].shape.rank())?;
        Ok(vec![inputs[0].clone()])
    }
    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::Rev { dimensions } = params else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        let b = with_buffer!(x.buffer(), |v| Buffer::from_vec(k::rev(
            v,
            x.shape(),
            dimensions
        )));
        Ok(out(x, b, x.shape().clone()))
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::Rev { dimensions } = params else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        let b = batched_operand(self.name(), x)?;
        let out = batching::bind1(
            cx,
            REV,
            std::slice::from_ref(&x.atom),
            Params::Rev {
                dimensions: dimensions
                    .iter()
                    .map(|&d| batching::batched_dim(d, b))
                    .collect(),
            },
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
        let Params::Rev { dimensions } = params else {
            return Err(wrong_params(self.name()));
        };
        let attrs = format!("dimensions = {}", i64_array(dimensions));
        Ok(vec![cx.op1(
            "stablehlo.reverse",
            inputs,
            &attrs,
            &outputs[0],
        )])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        sad::linear_jvp(cx, REV, primals, tangents, params)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        _: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        sad::rev_transpose(cx, &cotangents[0], params)
    }
}

impl Primitive for Iota {
    fn name(&self) -> &'static str {
        "iota"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 0)?;
        let Params::Iota {
            dtype,
            shape,
            dimension,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        if *dimension >= shape.rank() || *dtype == DType::Bool {
            return Err(Error::type_error(
                self.name(),
                format!("invalid iota of {dtype}[{shape}] along {dimension}"),
            ));
        }
        Ok(vec![AVal::new(shape.clone(), *dtype)])
    }
    fn eval(&self, _: &dyn EvalCx, _: &[HostArray], params: &Params) -> Result<Vec<HostArray>> {
        let Params::Iota {
            dtype,
            shape,
            dimension,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let b = with_dtype!(*dtype, |T| Buffer::from_vec(k::iota::<T>(
            shape, *dimension
        )));
        Ok(vec![HostArray::from_buffer(b, shape.clone())])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let _ = (cx, inputs, params);
        Err(Error::Malformed(String::from(
            "iota has no operands and is never batched",
        )))
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::Iota { dimension, .. } = params else {
            return Err(wrong_params(self.name()));
        };
        let attrs = format!("iota_dimension = {dimension} : i64");
        Ok(vec![cx.op1("stablehlo.iota", inputs, &attrs, &outputs[0])])
    }
}
