//! The primitives of ruxla: shape inference, evaluation (with
//! `ruxla-kernels`), lowering to StableHLO, batching rules (`vmap`, following
//! JAX's rules; see [`batching`]), and differentiation rules (`jvp` and
//! `transpose`, ported from JAX's).
//!
//! The set follows `jax.lax`. Elementwise primitives are entries of tables
//! keyed by the operations of `ruxla-kernels` ([`unary_prim`],
//! [`binary_prim`], [`compare_prim`]).

pub mod ad;
pub mod batching;
mod complex;
mod control;
mod control_ad;
mod conv;
mod cumulative;
mod custom;
mod elementwise;
mod elementwise_ad;
mod extern_call;
mod fft;
mod host_callback;
mod indexing;
mod indexing_ad;
mod linalg;
mod linalg_ad;
mod linalg_lower;
mod random;
mod sort;
mod special;
mod structural;
mod structural_ad;
mod top_k;
mod util;
mod window;

use ruxla_ir::Prim;

pub use complex::{COMPLEX, CONJ, IMAG, REAL};
pub use control::{COND, JIT, SCAN, WHILE};
pub use conv::CONV_GENERAL_DILATED;
pub use cumulative::{CUMLOGSUMEXP, CUMMAX, CUMMIN, CUMPROD, CUMSUM};
pub use custom::{CHECKPOINT, CUSTOM_JVP_CALL, CUSTOM_LIN, CUSTOM_VJP_CALL};
pub use elementwise::{
    ABS, ADD, AND, ATAN2, BESSEL_I0E, BESSEL_I1E, BITCAST_CONVERT_TYPE, CBRT, CEIL, CLAMP,
    CONVERT_ELEMENT_TYPE, COS, DIGAMMA, DIV, EQ, ERF, ERF_INV, ERFC, EXP, EXPM1, FLOOR, GE, GT,
    IGAMMA, IGAMMA_GRAD_A, IGAMMAC, INTEGER_POW, IS_FINITE, LE, LGAMMA, LOG, LOG1P, LOGISTIC, LT,
    MAX, MIN, MUL, NE, NEG, NOT, OR, POLYGAMMA, POW, RANDOM_GAMMA_GRAD,
    REGULARIZED_INCOMPLETE_BETA, REM, ROUND, RSQRT, SELECT_N, SHIFT_LEFT, SHIFT_RIGHT_ARITHMETIC,
    SHIFT_RIGHT_LOGICAL, SIGN, SIN, SQRT, SQUARE, SUB, TAN, TANH, XOR, ZETA, binary_prim,
    compare_prim, ternary_prim, unary_prim,
};
pub use extern_call::EXTERN_CALL;
pub use fft::FFT;
pub use host_callback::HOST_CALLBACK;
pub use indexing::{
    ARGMAX, ARGMIN, DOT_GENERAL, GATHER, REDUCE_MAX, REDUCE_MIN, REDUCE_SUM, SCATTER, SCATTER_ADD,
    SCATTER_MAX, SCATTER_MIN, SCATTER_MUL,
};
pub use linalg::{
    CHOLESKY, CHOLESKY_UPDATE, EIG, EIGH, HESSENBERG, HOUSEHOLDER_PRODUCT, LU,
    LU_PIVOTS_TO_PERMUTATION, ORMQR, QR, SCHUR, SVD, SYMMETRIC_PRODUCT, TRIANGULAR_SOLVE,
    TRIDIAGONAL, TRIDIAGONAL_SOLVE,
};
#[doc(hidden)]
pub use linalg_lower::pivots_to_permutation_function;
pub use random::{THREEFRY2X32, lowering_function as threefry2x32_lowering_function};
pub use sort::SORT;
pub use structural::{
    BROADCAST_IN_DIM, CONCATENATE, DYNAMIC_SLICE, DYNAMIC_UPDATE_SLICE, IOTA, PAD, RESHAPE, REV,
    SLICE, TRANSPOSE,
};
pub use top_k::TOP_K;
pub use window::{
    REDUCE_WINDOW_MAX, REDUCE_WINDOW_MIN, REDUCE_WINDOW_SUM, SELECT_AND_GATHER_ADD,
    SELECT_AND_SCATTER_ADD,
};

/// Returns every primitive.
pub fn all() -> Vec<Prim> {
    vec![
        NEG,
        ABS,
        SIGN,
        NOT,
        FLOOR,
        CEIL,
        EXP,
        EXPM1,
        LOG,
        LOG1P,
        SQRT,
        RSQRT,
        CBRT,
        SIN,
        COS,
        TAN,
        TANH,
        LOGISTIC,
        SQUARE,
        ERF_INV,
        LGAMMA,
        DIGAMMA,
        ERF,
        ERFC,
        BESSEL_I0E,
        BESSEL_I1E,
        ADD,
        SUB,
        MUL,
        DIV,
        REM,
        POW,
        MAX,
        MIN,
        ATAN2,
        AND,
        OR,
        XOR,
        SHIFT_LEFT,
        SHIFT_RIGHT_LOGICAL,
        SHIFT_RIGHT_ARITHMETIC,
        IGAMMA,
        IGAMMAC,
        IGAMMA_GRAD_A,
        RANDOM_GAMMA_GRAD,
        POLYGAMMA,
        ZETA,
        REGULARIZED_INCOMPLETE_BETA,
        EQ,
        NE,
        LT,
        LE,
        GT,
        GE,
        IS_FINITE,
        ROUND,
        INTEGER_POW,
        CONVERT_ELEMENT_TYPE,
        BITCAST_CONVERT_TYPE,
        SELECT_N,
        CLAMP,
        REAL,
        IMAG,
        COMPLEX,
        CONJ,
        BROADCAST_IN_DIM,
        RESHAPE,
        TRANSPOSE,
        SLICE,
        DYNAMIC_SLICE,
        DYNAMIC_UPDATE_SLICE,
        CONCATENATE,
        PAD,
        REV,
        IOTA,
        REDUCE_SUM,
        REDUCE_MAX,
        REDUCE_MIN,
        ARGMAX,
        ARGMIN,
        SORT,
        THREEFRY2X32,
        CUMSUM,
        CUMPROD,
        CUMMAX,
        CUMMIN,
        CUMLOGSUMEXP,
        TOP_K,
        FFT,
        DOT_GENERAL,
        CONV_GENERAL_DILATED,
        REDUCE_WINDOW_SUM,
        REDUCE_WINDOW_MAX,
        REDUCE_WINDOW_MIN,
        SELECT_AND_SCATTER_ADD,
        SELECT_AND_GATHER_ADD,
        CHOLESKY,
        TRIANGULAR_SOLVE,
        TRIDIAGONAL,
        TRIDIAGONAL_SOLVE,
        CHOLESKY_UPDATE,
        SYMMETRIC_PRODUCT,
        LU,
        LU_PIVOTS_TO_PERMUTATION,
        QR,
        EIGH,
        SVD,
        EIG,
        SCHUR,
        HESSENBERG,
        HOUSEHOLDER_PRODUCT,
        ORMQR,
        GATHER,
        SCATTER,
        SCATTER_ADD,
        SCATTER_MUL,
        SCATTER_MIN,
        SCATTER_MAX,
        COND,
        WHILE,
        SCAN,
        JIT,
        CUSTOM_JVP_CALL,
        CUSTOM_VJP_CALL,
        CUSTOM_LIN,
        CHECKPOINT,
        EXTERN_CALL,
        HOST_CALLBACK,
    ]
}

/// Returns the primitive with the given name.
pub fn by_name(name: &str) -> Option<Prim> {
    all().into_iter().find(|p| p.name() == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique() {
        let names: std::collections::HashSet<&str> = all().iter().map(|p| p.name()).collect();
        assert_eq!(names.len(), all().len());
    }
}
