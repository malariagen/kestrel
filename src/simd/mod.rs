#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "x86_64")]
pub mod avx512;
pub mod lane;
#[cfg(target_arch = "aarch64")]
pub mod neon;
pub mod scalar;
pub mod simd;

// TODO need to make a Register/SIMD type
// That type knows what it's scalar value is, and then it impls Arith
// for that type

// Then we have a data/storage type (arrays of scalars) that can be load/store
// And the SIMD type knows its native storage type

pub trait LoadStore<L>: Load<L> + Store<L> {}

impl<T, L> LoadStore<L> for T where T: Load<L> + Store<L> {}

pub trait Load<L> {
    fn load(val: &L) -> Self;
}

pub trait Store<L> {
    fn store(self, val: &mut L);
}

#[allow(unused)]
pub trait Arith<T>: Copy {
    fn zero() -> Self;
    fn set(val: T) -> Self;
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    fn div(self, other: Self) -> Self;
    fn fma(self, a: Self, b: Self) -> Self;
    fn fms(self, a: Self, b: Self) -> Self;
    fn fnma(self, a: Self, b: Self) -> Self;
    fn fnms(self, a: Self, b: Self) -> Self;
    fn radd(self) -> T;
    fn max(self, other: Self) -> Self;
}

pub trait Lane<T>: Copy + Sync {
    const N: usize;

    fn get(&self, i: usize) -> T;
    fn set(&mut self, i: usize, val: T);
    fn zero() -> Self;
}

pub trait Vectorize {
    // Inspired by
    // https://docs.rs/fearless_simd/latest/fearless_simd/trait.Simd.html#tymethod.vectorize
    fn vectorize<F: FnOnce() -> R, R>(f: F) -> R;
}
