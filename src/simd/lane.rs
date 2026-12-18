use crate::simd::Lane;

impl Lane<f32> for f32 {
    const N: usize = 1;

    #[inline(always)]
    fn get(&self, _i: usize) -> f32 {
        *self
    }

    #[inline(always)]
    fn set(&mut self, _i: usize, val: f32) {
        *self = val;
    }

    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
}

#[repr(align(8))]
#[derive(Clone, Copy, Debug)]
#[allow(non_camel_case_types)]
pub struct f32x2(pub [f32; 2]);

impl Lane<f32> for f32x2 {
    const N: usize = 2;

    #[inline(always)]
    fn get(&self, i: usize) -> f32 {
        self.0[i]
    }

    #[inline(always)]
    fn set(&mut self, i: usize, val: f32) {
        self.0[i] = val;
    }

    #[inline(always)]
    fn zero() -> Self {
        Self([0.0; Self::N])
    }
}

#[repr(align(16))]
#[derive(Clone, Copy, Debug)]
#[allow(non_camel_case_types)]
pub struct f32x4(pub [f32; 4]);

impl Lane<f32> for f32x4 {
    const N: usize = 4;

    #[inline(always)]
    fn get(&self, i: usize) -> f32 {
        self.0[i]
    }

    #[inline(always)]
    fn set(&mut self, i: usize, val: f32) {
        self.0[i] = val;
    }

    #[inline(always)]
    fn zero() -> Self {
        Self([0.0; Self::N])
    }
}

#[repr(align(32))]
#[derive(Clone, Copy, Debug)]
#[allow(non_camel_case_types)]
pub struct f32x8(pub [f32; 8]);

impl Lane<f32> for f32x8 {
    const N: usize = 8;

    #[inline(always)]
    fn get(&self, i: usize) -> f32 {
        self.0[i]
    }

    #[inline(always)]
    fn set(&mut self, i: usize, val: f32) {
        self.0[i] = val;
    }

    #[inline(always)]
    fn zero() -> Self {
        Self([0.0; Self::N])
    }
}

impl Lane<f64> for f64 {
    const N: usize = 1;

    #[inline(always)]
    fn get(&self, _i: usize) -> f64 {
        *self
    }

    #[inline(always)]
    fn set(&mut self, _i: usize, val: f64) {
        *self = val;
    }

    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
}

#[repr(align(16))]
#[derive(Clone, Copy, Debug)]
#[allow(non_camel_case_types)]
pub struct f64x2(pub [f64; 2]);

impl Lane<f64> for f64x2 {
    const N: usize = 2;

    #[inline(always)]
    fn get(&self, i: usize) -> f64 {
        self.0[i]
    }

    #[inline(always)]
    fn set(&mut self, i: usize, val: f64) {
        self.0[i] = val;
    }

    #[inline(always)]
    fn zero() -> Self {
        Self([0.0; Self::N])
    }
}

#[repr(align(32))]
#[derive(Clone, Copy, Debug)]
#[allow(non_camel_case_types)]
pub struct f64x4(pub [f64; 4]);

impl Lane<f64> for f64x4 {
    const N: usize = 4;

    #[inline(always)]
    fn get(&self, i: usize) -> f64 {
        self.0[i]
    }

    #[inline(always)]
    fn set(&mut self, i: usize, val: f64) {
        self.0[i] = val;
    }

    #[inline(always)]
    fn zero() -> Self {
        Self([0.0; Self::N])
    }
}

#[repr(align(64))]
#[derive(Clone, Copy, Debug)]
#[allow(non_camel_case_types)]
pub struct f64x8(pub [f64; 8]);

impl Lane<f64> for f64x8 {
    const N: usize = 8;

    #[inline(always)]
    fn get(&self, i: usize) -> f64 {
        self.0[i]
    }

    #[inline(always)]
    fn set(&mut self, i: usize, val: f64) {
        self.0[i] = val;
    }

    #[inline(always)]
    fn zero() -> Self {
        Self([0.0; Self::N])
    }
}
