use core::arch::aarch64::*;

use crate::simd::{
    Arith, Load, Store, Vectorize,
    lane::{f32x2, f64x2},
};

impl Vectorize for float64x2_t {
    fn vectorize<F: FnOnce() -> R, R>(f: F) -> R {
        #[target_feature(enable = "neon")]
        fn inner<F: FnOnce() -> R, R>(f: F) -> R {
            f()
        }
        unsafe { inner(f) }
    }
}

impl Load<f32x2> for float64x2_t {
    #[inline(always)]
    fn load(val: &f32x2) -> Self {
        unsafe { vcvt_f64_f32(vld1_f32(val.0.as_ptr())) }
    }
}

impl Store<f32x2> for float64x2_t {
    #[inline(always)]
    fn store(self, val: &mut f32x2) {
        unsafe { vst1_f32(val.0.as_mut_ptr(), vcvt_f32_f64(self)) }
    }
}

impl Load<f64x2> for float64x2_t {
    #[inline(always)]
    fn load(val: &f64x2) -> Self {
        unsafe { vld1q_f64(val.0.as_ptr()) }
    }
}

impl Store<f64x2> for float64x2_t {
    #[inline(always)]
    fn store(self, val: &mut f64x2) {
        unsafe { vst1q_f64(val.0.as_mut_ptr(), self) }
    }
}

impl Arith<f64> for float64x2_t {
    #[inline(always)]
    fn zero() -> Self {
        unsafe { vdupq_n_f64(0.0) }
    }

    #[inline(always)]
    fn set(val: f64) -> Self {
        unsafe { vdupq_n_f64(val) }
    }

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        unsafe { vmulq_f64(self, other) }
    }

    #[inline(always)]
    fn div(self, other: Self) -> Self {
        unsafe { vdivq_f64(self, other) }
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        unsafe { vaddq_f64(self, other) }
    }

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        unsafe { vsubq_f64(self, other) }
    }

    #[inline(always)]
    fn fma(self, a: Self, b: Self) -> Self {
        unsafe { vfmaq_f64(b, self, a) }
    }

    #[inline(always)]
    fn fms(self, a: Self, b: Self) -> Self {
        // In theory we could propagate this negative up to remove it
        // Not worth it, I think...
        unsafe { vnegq_f64(vfmsq_f64(b, self, a)) }
    }

    #[inline(always)]
    fn fnma(self, a: Self, b: Self) -> Self {
        unsafe { vfmsq_f64(b, self, a) }
    }

    #[inline(always)]
    fn fnms(self, a: Self, b: Self) -> Self {
        unsafe { vnegq_f64(vfmaq_f64(b, self, a)) }
    }

    #[inline(always)]
    fn radd(self) -> f64 {
        unsafe { vaddvq_f64(self) }
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        unsafe { vmaxq_f64(self, other) }
    }
}
