use crate::simd::{Arith, Load, Store, Vectorize};

impl Vectorize for f64 {
    #[inline(always)]
    fn vectorize<F: FnOnce() -> R, R>(f: F) -> R {
        f()
    }
}

impl Load<f32> for f64 {
    #[inline(always)]
    fn load(val: &f32) -> Self {
        *val as f64
    }
}

impl Store<f32> for f64 {
    #[inline(always)]
    fn store(self, val: &mut f32) {
        *val = self as f32;
    }
}

impl Load<f64> for f64 {
    #[inline(always)]
    fn load(val: &f64) -> Self {
        *val
    }
}

impl Store<f64> for f64 {
    #[inline(always)]
    fn store(self, val: &mut f64) {
        *val = self;
    }
}

impl Arith<f64> for f64 {
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }

    #[inline(always)]
    fn set(val: f64) -> Self {
        val
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self + other
    }

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self - other
    }

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        self * other
    }

    #[inline(always)]
    fn div(self, other: Self) -> Self {
        self / other
    }

    #[inline(always)]
    fn fma(self, a: Self, b: Self) -> Self {
        self.mul_add(a, b)
    }

    #[inline(always)]
    fn fms(self, a: Self, b: Self) -> Self {
        self.mul_add(a, -b)
    }

    #[inline(always)]
    fn fnma(self, a: Self, b: Self) -> Self {
        (-self).mul_add(a, b)
    }

    #[inline(always)]
    fn fnms(self, a: Self, b: Self) -> Self {
        (-self).mul_add(a, -b)
    }

    #[inline(always)]
    fn radd(self) -> f64 {
        self
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        self.max(other)
    }
}
