use crate::{
    algebra::Vector,
    lanevector::LaneVector,
    log::Log,
    simd::{Arith, Lane, Load},
};

pub trait AlleleObjective<const A: usize, const G: usize>: Lane<f32> {
    fn compute_objective<S>(likelihood_mats: &LaneVector<f32, Self, G>, x: &Vector<A>, eps: f64) -> f64
    where
        S: Arith<f64> + Load<Self> + Log;
}

impl<M: Lane<f32>> AlleleObjective<2, 3> for M {
    #[inline(always)]
    fn compute_objective<S>(likelihood_mats: &LaneVector<f32, M, 3>, x: &Vector<2>, eps: f64) -> f64
    where
        S: Arith<f64> + Load<Self> + Log,
    {
        compute_obj_generic2::<S, M>(likelihood_mats, x, eps)
    }
}

impl<M: Lane<f32>> AlleleObjective<3, 6> for M {
    #[inline(always)]
    fn compute_objective<S>(likelihood_mats: &LaneVector<f32, M, 6>, x: &Vector<3>, eps: f64) -> f64
    where
        S: Arith<f64> + Load<Self> + Log,
    {
        compute_obj_generic3::<S, M>(likelihood_mats, x, eps)
    }
}

impl<M: Lane<f32>> AlleleObjective<4, 10> for M {
    #[inline(always)]
    fn compute_objective<S>(likelihood_mats: &LaneVector<f32, M, 10>, x: &Vector<4>, eps: f64) -> f64
    where
        S: Arith<f64> + Load<Self> + Log,
    {
        compute_obj_generic4::<S, M>(likelihood_mats, x, eps)
    }
}

#[inline(always)]
fn compute_obj_generic2<S, M: Lane<f32>>(likelihood_mats: &LaneVector<f32, M, 3>, x: &Vector<2>, eps: f64) -> f64
where
    S: Arith<f64> + Log + Load<M>,
{
    let blocks = likelihood_mats.lanes();
    let remainder = likelihood_mats.rem();

    let b = compute_obj_lane2::<S, M>(blocks, x, eps);
    let r = compute_obj_lane2::<f64, f32>(remainder, x, eps);

    let n = likelihood_mats.len() as f64;

    -(b + r) / n
}

#[inline(always)]
fn compute_obj_generic3<S, M: Lane<f32>>(likelihood_mats: &LaneVector<f32, M, 6>, x: &Vector<3>, eps: f64) -> f64
where
    S: Arith<f64> + Log + Load<M>,
{
    let blocks = likelihood_mats.lanes();
    let remainder = likelihood_mats.rem();

    let b = compute_obj_lane3::<S, M>(blocks, x, eps);
    let r = compute_obj_lane3::<f64, f32>(remainder, x, eps);

    let n = likelihood_mats.len() as f64;

    -(b + r) / n
}

#[inline(always)]
fn compute_obj_generic4<S, M: Lane<f32>>(likelihood_mats: &LaneVector<f32, M, 10>, x: &Vector<4>, eps: f64) -> f64
where
    S: Arith<f64> + Log + Load<M>,
{
    let blocks = likelihood_mats.lanes();
    let remainder = likelihood_mats.rem();

    let b = compute_obj_lane4::<S, M>(blocks, x, eps);
    let r = compute_obj_lane4::<f64, f32>(remainder, x, eps);

    let n = likelihood_mats.len() as f64;

    -(b + r) / n
}

#[inline(always)]
fn compute_obj_lane2<S, M: Lane<f32>>(blocks: &[[M; 3]], x: &Vector<2>, eps: f64) -> f64
where
    S: Arith<f64> + Log + Load<M>,
{
    // 4
    let mut zs = S::zero();
    let ze = S::set(eps);

    let x0 = S::set(x[0]);
    let x1 = S::set(x[1]);

    // 4
    let x00 = x0.mul(x0);
    let x11 = x1.mul(x1);
    let x01 = x0.mul(x1);
    let tx01 = x01.add(x01);

    for block in blocks.iter() {
        let mut p = ze;

        p = x00.fma(S::load(&block[0]), p);
        p = tx01.fma(S::load(&block[1]), p);
        p = x11.fma(S::load(&block[2]), p);

        let l = Log::log(p);

        zs = l.add(zs);
    }

    zs.radd()
}

#[inline(always)]
fn compute_obj_lane3<S, M: Lane<f32>>(blocks: &[[M; 6]], x: &Vector<3>, eps: f64) -> f64
where
    S: Arith<f64> + Log + Load<M>,
{
    // 2
    let mut zs = S::zero();
    let ze = S::set(eps);

    let x0 = S::set(x[0]);
    let x1 = S::set(x[1]);
    let x2 = S::set(x[2]);

    // 10
    let x00 = x0.mul(x0);
    let x11 = x1.mul(x1);
    let x22 = x2.mul(x2);

    let x01 = x0.mul(x1);
    let x02 = x0.mul(x2);
    let x12 = x1.mul(x2);

    let tx01 = x01.add(x01);
    let tx02 = x02.add(x02);
    let tx12 = x12.add(x12);

    // No stack spillage, very good
    for block in blocks.iter() {
        let mut p = ze;

        p = x00.fma(S::load(&block[0]), p);
        p = tx01.fma(S::load(&block[1]), p);
        p = x11.fma(S::load(&block[2]), p);
        p = tx02.fma(S::load(&block[3]), p);
        p = tx12.fma(S::load(&block[4]), p);
        p = x22.fma(S::load(&block[5]), p);

        let l = Log::log(p);

        zs = l.add(zs);
    }

    zs.radd()
}

#[inline(always)]
fn compute_obj_lane4<S, M>(blocks: &[[M; 10]], x: &Vector<4>, eps: f64) -> f64
where
    S: Arith<f64> + Log + Load<M>,
{
    // 2
    let mut zs = S::zero();
    let ze = S::set(eps);

    let x0 = S::set(x[0]);
    let x1 = S::set(x[1]);
    let x2 = S::set(x[2]);
    let x3 = S::set(x[3]);

    // 10
    let x00 = x0.mul(x0);
    let x11 = x1.mul(x1);
    let x22 = x2.mul(x2);
    let x33 = x3.mul(x3);

    let x01 = x0.mul(x1);
    let x02 = x0.mul(x2);
    let x03 = x0.mul(x3);
    let x12 = x1.mul(x2);
    let x13 = x1.mul(x3);
    let x23 = x2.mul(x3);

    let tx01 = x01.add(x01);
    let tx02 = x02.add(x02);
    let tx03 = x03.add(x03);
    let tx12 = x12.add(x12);
    let tx13 = x13.add(x13);
    let tx23 = x23.add(x23);

    // No stack spillage, very good
    for block in blocks.iter() {
        let mut p = ze;

        p = x00.fma(S::load(&block[0]), p);
        p = tx01.fma(S::load(&block[1]), p);
        p = x11.fma(S::load(&block[2]), p);
        p = tx02.fma(S::load(&block[3]), p);
        p = tx12.fma(S::load(&block[4]), p);
        p = x22.fma(S::load(&block[5]), p);
        p = tx03.fma(S::load(&block[6]), p);
        p = tx13.fma(S::load(&block[7]), p);
        p = tx23.fma(S::load(&block[8]), p);
        p = x33.fma(S::load(&block[9]), p);

        let l = Log::log(p);

        zs = l.add(zs);
    }

    zs.radd()
}
