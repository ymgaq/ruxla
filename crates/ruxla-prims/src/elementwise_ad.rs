//! Differentiation rules of the elementwise primitives, following JAX's
//! (`jax._src.lax.lax`).

use ruxla_ir::ad::{AdCx, Tangent, TransposeInput};
use ruxla_ir::{AVal, Atom, DType, Error, Params, Result, RoundingMethod, Value};
use ruxla_kernels::{BinaryOp, TernaryOp, UnaryOp};

use crate::ad::{
    add_tangents, bind1, convert, full, instantiate, mul_tangent, neg_tangent, sub_tangents, zeros,
};
use crate::elementwise::*;

fn c(cx: &mut dyn AdCx, like: &Atom, v: f64) -> Result<Atom> {
    full(cx, &like.aval(), Value::Float(v))
}

fn un(cx: &mut dyn AdCx, prim: ruxla_ir::Prim, x: &Atom) -> Result<Atom> {
    bind1(cx, prim, std::slice::from_ref(x), Params::None)
}

fn bin(cx: &mut dyn AdCx, prim: ruxla_ir::Prim, x: &Atom, y: &Atom) -> Result<Atom> {
    bind1(cx, prim, &[x.clone(), y.clone()], Params::None)
}

/// `select(pred, a, b)` (`which` false picks `b`).
fn select(cx: &mut dyn AdCx, pred: &Atom, on_true: &Atom, on_false: &Atom) -> Result<Atom> {
    bind1(
        cx,
        SELECT_N,
        &[pred.clone(), on_false.clone(), on_true.clone()],
        Params::None,
    )
}

/// JAX's `_replace_zero`: 1 where `x` is 0.
fn replace_zero(cx: &mut dyn AdCx, x: &Atom) -> Result<Atom> {
    let zero = c(cx, x, 0.0)?;
    let one = c(cx, x, 1.0)?;
    let is_zero = bin(cx, EQ, x, &zero)?;
    select(cx, &is_zero, &one, x)
}

/// The JVP of a unary primitive at `x` (with output `ans`).
pub(crate) fn unary_jvp(
    cx: &mut dyn AdCx,
    op: UnaryOp,
    x: &Atom,
    t: &Tangent,
) -> Result<(Atom, Tangent)> {
    let (prim, params) = unary_prim(op);
    let ans = bind1(cx, prim, std::slice::from_ref(x), params)?;
    let Some(g) = t else {
        return Ok((ans, None));
    };
    let tangent = match op {
        UnaryOp::Neg => un(cx, NEG, g)?,
        UnaryOp::Abs if x.aval().dtype.is_complex() => {
            // As JAX's `_abs_jvp_rule`: real(g * conj(x) / ans), with 1
            // for ans where it is 0.
            let ac = convert(cx, &ans, x.aval().dtype)?;
            let safe = replace_zero(cx, &ac)?;
            let xc = un(cx, crate::complex::CONJ, x)?;
            let r = bin(cx, DIV, &xc, &safe)?;
            let t = bin(cx, MUL, g, &r)?;
            un(cx, crate::complex::REAL, &t)?
        }
        UnaryOp::Sign if x.aval().dtype.is_complex() => {
            // As JAX's `_sign_jvp_rule`: ans * i dtheta with dtheta =
            // imag(conj(ans) g) / |x| (|x| replaced by 1 where it is 0).
            let ac = un(cx, crate::complex::CONJ, &ans)?;
            let p = bin(cx, MUL, &ac, g)?;
            let im = un(cx, crate::complex::IMAG, &p)?;
            let ax = un(cx, ABS, x)?;
            let safe = replace_zero(cx, &ax)?;
            let dtheta = bin(cx, DIV, &im, &safe)?;
            let zero = c(cx, &dtheta, 0.0)?;
            let i = bin(cx, crate::complex::COMPLEX, &zero, &dtheta)?;
            bin(cx, MUL, &ans, &i)?
        }
        // Piecewise constant.
        UnaryOp::Sign
        | UnaryOp::Floor
        | UnaryOp::Ceil
        | UnaryOp::Round
        | UnaryOp::RoundEven
        | UnaryOp::Not => {
            return Ok((ans, None));
        }
        UnaryOp::Abs => {
            let s = un(cx, SIGN, x)?;
            bin(cx, MUL, &s, g)?
        }
        UnaryOp::Exp => bin(cx, MUL, g, &ans)?,
        UnaryOp::Expm1 => {
            let one = c(cx, &ans, 1.0)?;
            let a1 = bin(cx, ADD, &ans, &one)?;
            bin(cx, MUL, g, &a1)?
        }
        UnaryOp::Log => bin(cx, DIV, g, x)?,
        UnaryOp::Log1p => {
            let one = c(cx, x, 1.0)?;
            let x1 = bin(cx, ADD, &one, x)?;
            bin(cx, DIV, g, &x1)?
        }
        UnaryOp::Sqrt => {
            let half = c(cx, x, 0.5)?;
            let r = bin(cx, DIV, &half, &ans)?;
            bin(cx, MUL, g, &r)?
        }
        UnaryOp::Rsqrt => {
            let mh = c(cx, x, -0.5)?;
            let r = bin(cx, DIV, &ans, x)?;
            let r = bin(cx, MUL, &mh, &r)?;
            bin(cx, MUL, g, &r)?
        }
        UnaryOp::Cbrt => {
            let third = c(cx, x, 1.0 / 3.0)?;
            let p = bind1(
                cx,
                INTEGER_POW,
                std::slice::from_ref(&ans),
                Params::IntegerPow { y: -2 },
            )?;
            let r = bin(cx, MUL, &third, &p)?;
            bin(cx, MUL, g, &r)?
        }
        UnaryOp::Sin => {
            let cos = un(cx, COS, x)?;
            bin(cx, MUL, g, &cos)?
        }
        UnaryOp::Cos => {
            let sin = un(cx, SIN, x)?;
            let m = bin(cx, MUL, g, &sin)?;
            un(cx, NEG, &m)?
        }
        UnaryOp::Tan => {
            let one = c(cx, x, 1.0)?;
            let sq = un(cx, SQUARE, &ans)?;
            let r = bin(cx, ADD, &one, &sq)?;
            bin(cx, MUL, g, &r)?
        }
        UnaryOp::Tanh => {
            // (g + g * ans) * (1 - ans), as JAX writes it.
            let ga = bin(cx, MUL, g, &ans)?;
            let s = bin(cx, ADD, g, &ga)?;
            let one = c(cx, x, 1.0)?;
            let r = bin(cx, SUB, &one, &ans)?;
            bin(cx, MUL, &s, &r)?
        }
        UnaryOp::Logistic => {
            let one = c(cx, &ans, 1.0)?;
            let r = bin(cx, SUB, &one, &ans)?;
            let r = bin(cx, MUL, &ans, &r)?;
            bin(cx, MUL, g, &r)?
        }
        UnaryOp::Square => {
            let two = c(cx, x, 2.0)?;
            let r = bin(cx, MUL, &two, x)?;
            bin(cx, MUL, g, &r)?
        }
        UnaryOp::ErfInv => {
            let k = c(cx, x, std::f64::consts::PI.sqrt() / 2.0)?;
            let sq = un(cx, SQUARE, &ans)?;
            let e = un(cx, EXP, &sq)?;
            let r = bin(cx, MUL, &k, &e)?;
            bin(cx, MUL, g, &r)?
        }
        UnaryOp::Lgamma => {
            let d = un(cx, DIGAMMA, x)?;
            bin(cx, MUL, g, &d)?
        }
        UnaryOp::Digamma => {
            let one = c(cx, x, 1.0)?;
            let p = bin(cx, POLYGAMMA, &one, x)?;
            bin(cx, MUL, g, &p)?
        }
        UnaryOp::Erf | UnaryOp::Erfc => {
            // (+-2 / sqrt(pi)) * (g * exp(-x^2)).
            let sign = if op == UnaryOp::Erf { 1.0 } else { -1.0 };
            let k = c(cx, x, sign * 2.0 / std::f64::consts::PI.sqrt())?;
            let sq = un(cx, SQUARE, x)?;
            let n = un(cx, NEG, &sq)?;
            let e = un(cx, EXP, &n)?;
            let r = bin(cx, MUL, g, &e)?;
            bin(cx, MUL, &k, &r)?
        }
        UnaryOp::BesselI0e => {
            // g * (bessel_i1e(x) - sign(x) * ans).
            let i1e = un(cx, BESSEL_I1E, x)?;
            let s = un(cx, SIGN, x)?;
            let sa = bin(cx, MUL, &s, &ans)?;
            let d = bin(cx, SUB, &i1e, &sa)?;
            bin(cx, MUL, g, &d)?
        }
        UnaryOp::BesselI1e => {
            // As JAX's `_bessel_i1e_jvp`: bessel_i0e(x) - ans * (sign(x) +
            // 1 / x), and 0.5 for |x| <= eps.
            let eps = match x.aval().dtype {
                DType::F16 => f64::from(ruxla_kernels::f16::EPSILON),
                DType::BF16 => f64::from(ruxla_kernels::bf16::EPSILON),
                DType::F32 => f64::from(f32::EPSILON),
                _ => f64::EPSILON,
            };
            let ax = un(cx, ABS, x)?;
            let e = c(cx, x, eps)?;
            let not_tiny = bin(cx, GT, &ax, &e)?;
            let safe = select(cx, &not_tiny, x, &e)?;
            let i0e = un(cx, BESSEL_I0E, &safe)?;
            let s = un(cx, SIGN, &safe)?;
            let r = bind1(
                cx,
                INTEGER_POW,
                std::slice::from_ref(&safe),
                Params::IntegerPow { y: -1 },
            )?;
            let t = bin(cx, ADD, &s, &r)?;
            let t = bin(cx, MUL, &ans, &t)?;
            let d = bin(cx, SUB, &i0e, &t)?;
            let half = c(cx, x, 0.5)?;
            let d = select(cx, &not_tiny, &d, &half)?;
            bin(cx, MUL, g, &d)?
        }
    };
    Ok((ans, Some(tangent)))
}

/// The transpose of `neg`.
pub(crate) fn unary_transpose(
    cx: &mut dyn AdCx,
    op: UnaryOp,
    ct: &Tangent,
) -> Result<Vec<Tangent>> {
    match op {
        UnaryOp::Neg => Ok(vec![neg_tangent(cx, ct)?]),
        _ => Err(Error::unsupported(op.name(), "not linear")),
    }
}

/// `1` where `x == z`, `0.5` where also `y == z`, `0` elsewhere: JAX's
/// `_balanced_eq`, which splits the derivative of `max` and `min` at ties.
fn balanced_eq(cx: &mut dyn AdCx, x: &Atom, z: &Atom, y: &Atom) -> Result<Atom> {
    let xz = bin(cx, EQ, x, z)?;
    let yz = bin(cx, EQ, y, z)?;
    let one = c(cx, z, 1.0)?;
    let half = c(cx, z, 0.5)?;
    let zero = c(cx, z, 0.0)?;
    let tie = select(cx, &yz, &half, &one)?;
    select(cx, &xz, &tie, &zero)
}

/// The JVP of a binary primitive.
pub(crate) fn binary_jvp(
    cx: &mut dyn AdCx,
    op: BinaryOp,
    x: &Atom,
    y: &Atom,
    tx: &Tangent,
    ty: &Tangent,
) -> Result<(Atom, Tangent)> {
    let ans = bin(cx, binary_prim(op), x, y)?;
    let t = match op {
        BinaryOp::Add => add_tangents(cx, tx.clone(), ty.clone())?,
        BinaryOp::Sub => sub_tangents(cx, tx.clone(), ty.clone())?,
        BinaryOp::Mul => {
            let a = mul_tangent(cx, tx, y)?;
            let b = ty.as_ref().map(|ty| bin(cx, MUL, x, ty)).transpose()?;
            add_tangents(cx, a, b)?
        }
        BinaryOp::Div => {
            let a = tx.as_ref().map(|tx| bin(cx, DIV, tx, y)).transpose()?;
            let b = match ty {
                Some(ty) => {
                    let n = un(cx, NEG, ty)?;
                    let n = bin(cx, MUL, &n, x)?;
                    let p = bind1(
                        cx,
                        INTEGER_POW,
                        std::slice::from_ref(y),
                        Params::IntegerPow { y: -2 },
                    )?;
                    Some(bin(cx, MUL, &n, &p)?)
                }
                None => None,
            };
            add_tangents(cx, a, b)?
        }
        BinaryOp::Max | BinaryOp::Min => {
            let a = match tx {
                Some(tx) => {
                    let w = balanced_eq(cx, x, &ans, y)?;
                    Some(bin(cx, MUL, tx, &w)?)
                }
                None => None,
            };
            let b = match ty {
                Some(ty) => {
                    let w = balanced_eq(cx, y, &ans, x)?;
                    Some(bin(cx, MUL, ty, &w)?)
                }
                None => None,
            };
            add_tangents(cx, a, b)?
        }
        BinaryOp::Pow => {
            // d/dx = y * x^(y - 1) (0 where y == 0); d/dy = log(x) * ans
            // (0 where x == 0), as JAX's `_pow_jvp_lhs` and `_pow_jvp_rhs`.
            let a = match tx {
                Some(tx) => {
                    let zero = c(cx, y, 0.0)?;
                    let one = c(cx, y, 1.0)?;
                    let y0 = bin(cx, EQ, y, &zero)?;
                    let ym1 = bin(cx, SUB, y, &one)?;
                    let p = bin(cx, POW, x, &ym1)?;
                    let j = bin(cx, MUL, y, &p)?;
                    let j = select(cx, &y0, &zero, &j)?;
                    Some(bin(cx, MUL, tx, &j)?)
                }
                None => None,
            };
            let b = match ty {
                Some(ty) => {
                    let zero = c(cx, x, 0.0)?;
                    let one = c(cx, x, 1.0)?;
                    let x0 = bin(cx, EQ, x, &zero)?;
                    let safe = select(cx, &x0, &one, x)?;
                    let l = un(cx, LOG, &safe)?;
                    let j = bin(cx, MUL, &l, &ans)?;
                    let j = select(cx, &x0, &zero, &j)?;
                    Some(bin(cx, MUL, ty, &j)?)
                }
                None => None,
            };
            add_tangents(cx, a, b)?
        }
        BinaryOp::Atan2 => {
            let x2 = un(cx, SQUARE, x)?;
            let y2 = un(cx, SQUARE, y)?;
            let d = bin(cx, ADD, &x2, &y2)?;
            let a = match tx {
                Some(tx) => {
                    let r = bin(cx, DIV, y, &d)?;
                    Some(bin(cx, MUL, tx, &r)?)
                }
                None => None,
            };
            let b = match ty {
                Some(ty) => {
                    let nx = un(cx, NEG, x)?;
                    let r = bin(cx, DIV, &nx, &d)?;
                    Some(bin(cx, MUL, ty, &r)?)
                }
                None => None,
            };
            add_tangents(cx, a, b)?
        }
        BinaryOp::Rem => {
            let b = match ty {
                Some(ty) => {
                    let q = bin(cx, DIV, x, y)?;
                    let s = un(cx, SIGN, &q)?;
                    let aq = un(cx, ABS, &q)?;
                    let f = un(cx, FLOOR, &aq)?;
                    let r = bin(cx, MUL, &s, &f)?;
                    let n = un(cx, NEG, ty)?;
                    Some(bin(cx, MUL, &n, &r)?)
                }
                None => None,
            };
            add_tangents(cx, tx.clone(), b)?
        }
        BinaryOp::Igamma | BinaryOp::Igammac => {
            // d/da = g * igamma_grad_a(a, x); d/dx = g * exp(-x + (a - 1)
            // log(x) - lgamma(a)); igammac's are their negations.
            let a = match tx {
                Some(tx) => {
                    let d = bin(cx, IGAMMA_GRAD_A, x, y)?;
                    Some(bin(cx, MUL, tx, &d)?)
                }
                None => None,
            };
            let b = match ty {
                Some(ty) => {
                    let ny = un(cx, NEG, y)?;
                    let one = c(cx, x, 1.0)?;
                    let am1 = bin(cx, SUB, x, &one)?;
                    let ly = un(cx, LOG, y)?;
                    let t = bin(cx, MUL, &am1, &ly)?;
                    let t = bin(cx, ADD, &ny, &t)?;
                    let lg = un(cx, LGAMMA, x)?;
                    let t = bin(cx, SUB, &t, &lg)?;
                    let e = un(cx, EXP, &t)?;
                    Some(bin(cx, MUL, ty, &e)?)
                }
                None => None,
            };
            let (a, b) = if op == BinaryOp::Igammac {
                (neg_tangent(cx, &a)?, neg_tangent(cx, &b)?)
            } else {
                (a, b)
            };
            add_tangents(cx, a, b)?
        }
        BinaryOp::Polygamma => {
            if tx.is_some() {
                return Err(Error::unsupported(
                    op.name(),
                    "the derivative with respect to the order is not supported",
                ));
            }
            match ty {
                Some(ty) => {
                    let one = c(cx, x, 1.0)?;
                    let m1 = bin(cx, ADD, x, &one)?;
                    let p = bin(cx, POLYGAMMA, &m1, y)?;
                    Some(bin(cx, MUL, ty, &p)?)
                }
                None => None,
            }
        }
        // JAX defines no derivatives of these.
        BinaryOp::IgammaGradA | BinaryOp::RandomGammaGrad | BinaryOp::Zeta => {
            if tx.is_some() || ty.is_some() {
                return Err(Error::unsupported(op.name(), "not differentiable"));
            }
            None
        }
        // Integer and boolean operations have no tangents.
        BinaryOp::And
        | BinaryOp::Or
        | BinaryOp::Xor
        | BinaryOp::ShiftLeft
        | BinaryOp::ShiftRightLogical
        | BinaryOp::ShiftRightArithmetic => None,
    };
    Ok((ans, t))
}

/// The JVP of a ternary primitive.
pub(crate) fn ternary_jvp(
    cx: &mut dyn AdCx,
    op: TernaryOp,
    primals: &[Atom],
    tangents: &[Tangent],
) -> Result<(Atom, Tangent)> {
    let ans = bind1(cx, ternary_prim(op), primals, Params::None)?;
    match op {
        TernaryOp::RegularizedIncompleteBeta => {
            if tangents[0].is_some() || tangents[1].is_some() {
                return Err(Error::unsupported(
                    op.name(),
                    "the derivative with respect to a and b is not supported",
                ));
            }
            let Some(g) = &tangents[2] else {
                return Ok((ans, None));
            };
            // As JAX's `betainc_gradx`: exp((b - 1) log1p(-x) + (a - 1)
            // log(x) - lbeta(a, b)) * g.
            let (a, b, x) = (&primals[0], &primals[1], &primals[2]);
            let la = un(cx, LGAMMA, a)?;
            let lb = un(cx, LGAMMA, b)?;
            let ab = bin(cx, ADD, a, b)?;
            let lab = un(cx, LGAMMA, &ab)?;
            let lbeta = bin(cx, ADD, &la, &lb)?;
            let lbeta = bin(cx, SUB, &lbeta, &lab)?;
            let one = c(cx, x, 1.0)?;
            let bm1 = bin(cx, SUB, b, &one)?;
            let nx = un(cx, NEG, x)?;
            let l1 = un(cx, LOG1P, &nx)?;
            let t1 = bin(cx, MUL, &bm1, &l1)?;
            let am1 = bin(cx, SUB, a, &one)?;
            let lx = un(cx, LOG, x)?;
            let t2 = bin(cx, MUL, &am1, &lx)?;
            let t = bin(cx, ADD, &t1, &t2)?;
            let t = bin(cx, SUB, &t, &lbeta)?;
            let partial = un(cx, EXP, &t)?;
            Ok((ans, Some(bin(cx, MUL, &partial, g)?)))
        }
    }
}

/// The transpose of a binary primitive that is linear in its linear inputs.
pub(crate) fn binary_transpose(
    cx: &mut dyn AdCx,
    op: BinaryOp,
    ct: &Tangent,
    inputs: &[TransposeInput],
) -> Result<Vec<Tangent>> {
    let (x, y) = (&inputs[0], &inputs[1]);
    let lin = |i: &TransposeInput, t: Tangent| if i.is_linear() { t } else { None };
    Ok(match op {
        BinaryOp::Add => vec![lin(x, ct.clone()), lin(y, ct.clone())],
        BinaryOp::Sub => vec![lin(x, ct.clone()), lin(y, neg_tangent(cx, ct)?)],
        BinaryOp::Mul => match (x.is_linear(), y.is_linear()) {
            (true, false) => vec![mul_tangent(cx, ct, y.constant())?, None],
            (false, true) => vec![None, mul_tangent(cx, ct, x.constant())?],
            _ => {
                return Err(Error::unsupported(
                    op.name(),
                    "a product of two linear values is not linear",
                ));
            }
        },
        BinaryOp::Div if x.is_linear() && !y.is_linear() => {
            let t = ct
                .as_ref()
                .map(|ct| bin(cx, DIV, ct, y.constant()))
                .transpose()?;
            vec![t, None]
        }
        _ => return Err(Error::unsupported(op.name(), "not linear in these inputs")),
    })
}

/// The JVP of `select_n`: the cases' tangents selected the same way.
pub(crate) fn select_n_jvp(
    cx: &mut dyn AdCx,
    primals: &[Atom],
    tangents: &[Tangent],
) -> Result<(Atom, Tangent)> {
    let ans = bind1(cx, SELECT_N, primals, Params::None)?;
    if tangents[1..].iter().all(Option::is_none) {
        return Ok((ans, None));
    }
    let aval = ans.aval();
    let mut args = vec![primals[0].clone()];
    for t in &tangents[1..] {
        args.push(instantiate(cx, t, &aval)?);
    }
    Ok((ans, Some(bind1(cx, SELECT_N, &args, Params::None)?)))
}

/// The transpose of `select_n` (linear in the cases): the cotangent goes to
/// the case that was selected, zeros to the others.
pub(crate) fn select_n_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    inputs: &[TransposeInput],
) -> Result<Vec<Tangent>> {
    if inputs[0].is_linear() {
        return Err(Error::unsupported(
            "select_n",
            "the predicate is not linear",
        ));
    }
    let Some(ct) = ct else {
        return Ok(vec![None; inputs.len()]);
    };
    let which = inputs[0].constant().clone();
    let aval = ct.aval();
    let z = zeros(cx, &aval)?;
    let mut out = vec![None];
    for (i, input) in inputs[1..].iter().enumerate() {
        if !input.is_linear() {
            out.push(None);
            continue;
        }
        let mut args = vec![which.clone()];
        for k in 0..inputs.len() - 1 {
            args.push(if k == i { ct.clone() } else { z.clone() });
        }
        out.push(Some(bind1(cx, SELECT_N, &args, Params::None)?));
    }
    Ok(out)
}

/// The JVP of `clamp(lo, x, hi)`.
pub(crate) fn clamp_jvp(
    cx: &mut dyn AdCx,
    primals: &[Atom],
    tangents: &[Tangent],
) -> Result<(Atom, Tangent)> {
    let (lo, x, hi) = (&primals[0], &primals[1], &primals[2]);
    let ans = bind1(cx, CLAMP, primals, Params::None)?;
    let aval = ans.aval();
    let pick = |cx: &mut dyn AdCx, cond: Atom, t: &Tangent| -> Result<Tangent> {
        match t {
            None => Ok(None),
            Some(t) => {
                let t = instantiate_like(cx, t, &aval)?;
                let z = zeros(cx, &aval)?;
                Ok(Some(select(cx, &cond, &t, &z)?))
            }
        }
    };
    let lo_b = broadcast_like(cx, lo, &aval)?;
    let hi_b = broadcast_like(cx, hi, &aval)?;
    // JAX's rules: the operand's tangent where lo < x < hi, lo's where
    // lo > x (and lo < hi), hi's where hi < x.
    let gt = bin(cx, GT, x, &lo_b)?;
    let lt = bin(cx, LT, x, &hi_b)?;
    let inside = bin(cx, AND, &gt, &lt)?;
    let lo_x = bin(cx, GT, &lo_b, x)?;
    let lo_hi = bin(cx, LT, &lo_b, &hi_b)?;
    let below = bin(cx, AND, &lo_x, &lo_hi)?;
    let above = bin(cx, LT, &hi_b, x)?;
    let a = pick(cx, inside, &tangents[1])?;
    let b = pick(cx, below, &tangents[0])?;
    let c2 = pick(cx, above, &tangents[2])?;
    let t = add_tangents(cx, a, b)?;
    Ok((ans, add_tangents(cx, t, c2)?))
}

/// A scalar bound broadcast to the operand's shape.
fn broadcast_like(cx: &mut dyn AdCx, x: &Atom, aval: &AVal) -> Result<Atom> {
    if x.aval().shape == aval.shape {
        return Ok(x.clone());
    }
    bind1(
        cx,
        crate::structural::BROADCAST_IN_DIM,
        std::slice::from_ref(x),
        Params::BroadcastInDim {
            shape: aval.shape.clone(),
            broadcast_dimensions: Vec::new(),
        },
    )
}

fn instantiate_like(cx: &mut dyn AdCx, t: &Atom, aval: &AVal) -> Result<Atom> {
    broadcast_like(cx, t, aval)
}

/// The JVP of `integer_pow`.
pub(crate) fn integer_pow_jvp(
    cx: &mut dyn AdCx,
    x: &Atom,
    t: &Tangent,
    y: i32,
) -> Result<(Atom, Tangent)> {
    let ans = bind1(
        cx,
        INTEGER_POW,
        std::slice::from_ref(x),
        Params::IntegerPow { y },
    )?;
    let Some(g) = t else {
        return Ok((ans, None));
    };
    if y == 0 {
        return Ok((ans, None));
    }
    let k = c(cx, x, f64::from(y))?;
    let p = if y == 1 {
        c(cx, x, 1.0)?
    } else {
        bind1(
            cx,
            INTEGER_POW,
            std::slice::from_ref(x),
            Params::IntegerPow { y: y - 1 },
        )?
    };
    let r = bin(cx, MUL, &k, &p)?;
    Ok((ans, Some(bin(cx, MUL, g, &r)?)))
}

/// The JVP of `convert_element_type`: the tangent converted, if the result
/// is a float.
pub(crate) fn convert_jvp(
    cx: &mut dyn AdCx,
    x: &Atom,
    t: &Tangent,
    to: DType,
) -> Result<(Atom, Tangent)> {
    let ans = convert(cx, x, to)?;
    let t = match t {
        Some(t) if to.is_inexact() => Some(convert(cx, t, to)?),
        _ => None,
    };
    Ok((ans, t))
}

/// The transpose of `convert_element_type`: the cotangent converted back.
pub(crate) fn convert_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    input: &TransposeInput,
) -> Result<Vec<Tangent>> {
    let dtype = input.aval().dtype;
    Ok(vec![
        ct.as_ref().map(|ct| convert(cx, ct, dtype)).transpose()?,
    ])
}

/// `round` is piecewise constant.
pub(crate) fn round_jvp(
    cx: &mut dyn AdCx,
    x: &Atom,
    method: RoundingMethod,
) -> Result<(Atom, Tangent)> {
    let ans = bind1(cx, ROUND, std::slice::from_ref(x), Params::Round { method })?;
    Ok((ans, None))
}
