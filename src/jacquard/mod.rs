use crate::{
    algebra::{Matrix, Vector},
    jacquard::{grad_hess::compute_jacquard_grad_hess, objective::compute_jacquard_obj},
    lanevector::LaneVector,
    log::Log,
    simd::{Arith, Lane, Load, LoadStore, Vectorize},
    sqp::{GradHess, Objective},
};

mod grad_hess;
mod objective;

pub struct JacquardCoefficientData<'a, M: Lane<f32>> {
    pub lv: &'a LaneVector<f32, M, 9>,
}

impl<S, M: Lane<f32>> Objective<S, 9> for JacquardCoefficientData<'_, M>
where
    S: Arith<f64> + Log + Vectorize + Load<M>,
{
    fn objective(&self, x: &Vector<9>, eps: f64) -> f64 {
        S::vectorize(
            #[inline(always)]
            || compute_jacquard_obj::<S, M>(&self.lv, x, eps),
        )
    }
}

impl<S, M: Lane<f32>, L: Lane<f64>> GradHess<S, L, 9> for JacquardCoefficientData<'_, M>
where
    S: Arith<f64> + Vectorize + Load<M> + LoadStore<L>,
{
    fn grad_hess(&self, x: &Vector<9>, eps: f64) -> (Vector<9>, Matrix<9>) {
        S::vectorize(
            #[inline(always)]
            || compute_jacquard_grad_hess::<S, M, L>(&self.lv, x, eps),
        )
    }
}
