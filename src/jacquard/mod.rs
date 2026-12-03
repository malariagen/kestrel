use crate::{algebra::{Matrix, Vector}, jacquard::{grad_hess::compute_jacquard_grad_hess, objective::compute_jacquard_obj}, lanevector::LaneVector, log::Log, simd::{Arith, Lane, LoadStore, Vectorize}, sqp::{GradHess, Objective}};

mod grad_hess;
mod objective;

pub struct JacquardCoefficientData<'a, L: Lane<f64>> {
    pub lv: &'a LaneVector<L, 9>
}

impl<S, L: Lane<f64>> Objective<S, 9> for JacquardCoefficientData<'_, L> where S: Arith<f64> + Log + Vectorize + LoadStore<L> {
    fn objective(&self, x: &Vector<9>, eps: f64) -> f64 {
        S::vectorize(#[inline(always)] || compute_jacquard_obj::<S, L>(&self.lv, x, eps))

    }
}

impl<S, L: Lane<f64>> GradHess<S, 9> for JacquardCoefficientData<'_, L> where S: Arith<f64> + Vectorize + LoadStore<L> {
    fn grad_hess(&self, x: &Vector<9>, eps: f64) -> (Vector<9>, Matrix<9>) {
        S::vectorize(#[inline(always)] || compute_jacquard_grad_hess::<S, L>(&self.lv, x, eps))
    }
}