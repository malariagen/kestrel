use crate::{algebra::{Matrix, Vector}, jacquard::{grad_hess::compute_jacquard_grad_hess, objective::compute_jacquard_obj}, lanevector::LaneVector, log::Log, simd::{Arith, Lane, Vectorize}, sqp::{GradHess, Objective}};

mod grad_hess;
mod objective;

pub struct JacquardCoefficientData<'a, L: Lane<f64>> {
    pub lv: &'a LaneVector<L, 9>
}

impl<L: Lane<f64>> Objective<9> for JacquardCoefficientData<'_, L> where L::Reg: Arith<f64> + Log {
    fn objective(&self, x: &Vector<9>, eps: f64) -> f64 {
        L::Reg::vectorize(#[inline(always)] || compute_jacquard_obj(&self.lv, x, eps))

    }
}

impl<L: Lane<f64>> GradHess<9> for JacquardCoefficientData<'_, L> where L::Reg: Arith<f64> {
    fn grad_hess(&self, x: &Vector<9>, eps: f64) -> (Vector<9>, Matrix<9>) {
        L::Reg::vectorize(#[inline(always)] || compute_jacquard_grad_hess(&self.lv, x, eps))
    }
}