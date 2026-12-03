use crate::simd::Lane;

#[repr(align(16))]
#[derive(Clone, Copy, Debug)]
#[allow(non_camel_case_types)]
pub struct f64x2([f64; 2]);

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
