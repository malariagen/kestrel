use crate::{
    algebra::Vector, lanevector::LaneVector, log::{Kahan, Log}, simd::{Arith, Lane, Load, lane::{f32x8, f64x8}},
};

#[inline(always)]
pub fn compute_jacquard_obj<S, M: Lane<f32>>(p_mat: &LaneVector<f32, M, 9>, x: &Vector<9>, eps: f64) -> f64
where
    S: Arith<f64> + Log + Load<M>,
{
    let b = compute_obj_lane::<S, M>(p_mat.lanes(), x, eps);
    let r = compute_obj_lane::<f64, f32>(p_mat.rem(), x, eps);

    let n = p_mat.len() as f64;

    return -(b + r) / n;
}

// #[target_feature(enable = "avx512f")]
// pub fn compute_obj2_lane(blocks: &[[f32x8; 9]], x: &[f64; 9], eps: f64) -> f64 {
//     compute_obj_lane::<__m512d, _>(blocks, x, eps)
// }

#[inline(always)]
fn compute_obj_lane<S, M: Lane<f32>>(blocks: &[[M; 9]], x: &[f64; 9], eps: f64) -> f64
where
    S: Arith<f64> + Log + Load<M>,
{
    // 9
    let zx: [S; 9] = std::array::from_fn(|i| S::set(x[i]));

    // 12
    let mut zs = Kahan::new();
    let ze = S::set(eps);

    for block in blocks.iter() {
        // This computes a dot product between x and a row of p
        // In theory this could be manually unrolled a few times
        // But in practice that's slower.

        // 13
        let mut d = ze;
        for col in 0..9 {
            let c = S::load(&block[col]);
            // This memory access gets put directly in the fmadd instruction
            d = zx[col].fma(c, d);
        }

        let l = Log::log(d);

        zs.add(l);
    }

    zs.sum()
}

// MUST look at assembly. Essential!
// Making a function call requires spilling registers so they can be restored after.

// For big functions you need to manually re-order instructions to
// get the compiler to generate different code (e.g. avoid spillage)
// even though in theory they're the equivalent.
