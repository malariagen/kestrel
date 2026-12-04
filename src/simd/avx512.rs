use core::arch::x86_64::*;

use crate::simd::{
    Arith, Load, Store, Vectorize,
    lane::{f32x8, f64x8},
};

impl Vectorize for __m512d {
    fn vectorize<F: FnOnce() -> R, R>(f: F) -> R {
        #[target_feature(enable = "avx512f,avx512bw,avx512cd,avx512dq,avx512vl")]
        fn inner<F: FnOnce() -> R, R>(f: F) -> R {
            f()
        }
        unsafe { inner(f) }
    }
}

impl Load<f32x8> for __m512d {
    #[inline(always)]
    fn load(val: &f32x8) -> Self {
        unsafe { _mm512_cvtps_pd(_mm256_load_ps(val.0.as_ptr())) }
    }
}

impl Load<f64x8> for __m512d {
    #[inline(always)]
    fn load(val: &f64x8) -> Self {
        unsafe { _mm512_load_pd(val.0.as_ptr()) }
    }
}

impl Store<f32x8> for __m512d {
    #[inline(always)]
    fn store(self, val: &mut f32x8) {
        unsafe { _mm256_store_ps(val.0.as_mut_ptr(), _mm512_cvtpd_ps(self)) }
    }
}

impl Store<f64x8> for __m512d {
    #[inline(always)]
    fn store(self, val: &mut f64x8) {
        unsafe { _mm512_store_pd(val.0.as_mut_ptr(), self) }
    }
}

impl Arith<f64> for __m512d {
    #[inline(always)]
    fn zero() -> Self {
        unsafe { _mm512_setzero_pd() }
    }

    #[inline(always)]
    fn set(val: f64) -> Self {
        unsafe { _mm512_set1_pd(val) }
    }

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        unsafe { _mm512_mul_pd(self, other) }
    }

    #[inline(always)]
    fn div(self, other: Self) -> Self {
        unsafe { _mm512_div_pd(self, other) }
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        unsafe { _mm512_add_pd(self, other) }
    }

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        unsafe { _mm512_sub_pd(self, other) }
    }

    #[inline(always)]
    fn fma(self, a: Self, b: Self) -> Self {
        unsafe { _mm512_fmadd_pd(self, a, b) }
    }

    #[inline(always)]
    fn fms(self, a: Self, b: Self) -> Self {
        unsafe { _mm512_fmsub_pd(self, a, b) }
    }

    #[inline(always)]
    fn fnma(self, a: Self, b: Self) -> Self {
        unsafe { _mm512_fnmadd_pd(self, a, b) }
    }

    #[inline(always)]
    fn fnms(self, a: Self, b: Self) -> Self {
        unsafe { _mm512_fnmsub_pd(self, a, b) }
    }

    #[inline(always)]
    fn radd(self) -> f64 {
        unsafe { _mm512_reduce_add_pd(self) }
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        unsafe { _mm512_max_pd(self, other) }
    }
}
