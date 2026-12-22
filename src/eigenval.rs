use std::num::NonZeroU64;

use crate::algebra::{Matrix, Vector};

pub struct SymmetricEigen<const N: usize> {
    pub iters: u64,
    pub eigenvals: Vector<N>,
    pub eigenvectors: Matrix<N>,
}

impl<const N: usize> SymmetricEigen<N> {

    fn new(iters: u64, mut d: Vector<N>, mut v: Matrix<N>) -> Self {
        eigensort(&mut d, &mut v);
        SymmetricEigen { iters, eigenvals: d, eigenvectors: v }
    }

    // See Numerical Recipes, Section 11.1
    // This should be used for N <= 10
    // For larger N use QR
    pub fn new_jacobi(m: &Matrix<N>, max_iter: NonZeroU64) -> Option<Self> {

        let mut d = [0.0; N];

        // Initialize to identity matrix
        let mut v = [[0.0; N]; N];
        for i in 0..N {
            v[i][i] = 1.0;
        }

        if N == 0 {
            return Some(SymmetricEigen::new(0, d, v));
        }

        if N == 1 {
            d[0] = m[0][0];
            return Some(SymmetricEigen::new(0, d, v));
        }

        // A 2x2 matrix can be diagonalized in a single iteration
        if N == 2 {
            let a = m[0][0];
            let b = m[0][1];
            let c = m[1][1];

            let iters = if b.abs() <= f64::EPSILON * a.abs().max(c.abs()) {
                // Already a diagonal matrix, do nothing
                d[0] = a;
                d[1] = c;
                0
            } else {
                let theta = 0.5 * (c - a) / b;
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                d[0] = (-t).mul_add(b, a);
                d[1] = t.mul_add(b, c);

                let cos = 1.0 / t.hypot(1.0);
                let sin = t * cos;
                v[0][0] = cos;
                v[0][1] = sin;
                v[1][0] = -sin;
                v[1][1] = cos;
                1
            };

            return Some(SymmetricEigen::new(iters, d, v));
        }

        let mut a = *m;
        for i in 0..N {
            d[i] = a[i][i];
        }

        for iter in 0..max_iter.get() {
            // This is a temporary accumulator that we keep to reduce numerical errors.
            // The changes to the diagonal are accumulated for a full sweep, and then we
            // increment the diagonal afterward.
            let mut z = [0.0; N];

            let mut did_a_sweep = false;

            // Sweep over every off-diagonal element in the upper triangle
            for p in 0..N {
                for q in (p + 1)..N {
                    let a_qq = a[q][q];
                    let a_pp = a[p][p];
                    let a_pq = a[p][q];

                    // This is similar to the convergence check that nalgebra
                    // uses for its eigenval algorithm. We take max instead of
                    // sum to avoid possible overflow.
                    if a_pq.abs() <= f64::EPSILON * a_pp.abs().max(a_qq.abs()) {
                        continue;
                    }

                    did_a_sweep = true;

                    let theta = 0.5 * (a_qq - a_pp) / a_pq;
                    let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                    let c = 1.0 / t.hypot(1.0);
                    let s = t * c;
                    let tau = s / (1.0 + c);

                    a[p][q] = 0.0;

                    z[p] = (-t).mul_add(a_pq, z[p]);
                    z[q] = t.mul_add(a_pq, z[q]);

                    a[p][p] = (-t).mul_add(a_pq, a_pp);
                    a[q][q] = t.mul_add(a_pq, a_qq);

                    // Now we need to update the rows and columns

                    // 0 <= j < p
                    for j in 0..p {
                        let a_jp = a[j][p];
                        let a_jq = a[j][q];
                        a[j][p] = (-s).mul_add(tau.mul_add(a_jp, a_jq), a_jp);
                        a[j][q] = s.mul_add((-tau).mul_add(a_jq, a_jp), a_jq);
                    }

                    // p < j < q
                    for j in (p + 1)..q {
                        let a_pj = a[p][j];
                        let a_jq = a[j][q];
                        a[p][j] = (-s).mul_add(tau.mul_add(a_pj, a_jq), a_pj);
                        a[j][q] = s.mul_add((-tau).mul_add(a_jq, a_pj), a_jq);
                    }

                    // q < j < N
                    for j in (q + 1)..N {
                        let a_pj = a[p][j];
                        let a_qj = a[q][j];
                        a[p][j] = (-s).mul_add(tau.mul_add(a_pj, a_qj), a_pj);
                        a[q][j] = s.mul_add((-tau).mul_add(a_qj, a_pj), a_qj);
                    }

                    // Update the eigenvectors
                    for j in 0..N {
                        let v_jp = v[j][p];
                        let v_jq = v[j][q];
                        v[j][p] = (-s).mul_add(tau.mul_add(v_jp, v_jq), v_jp);
                        v[j][q] = s.mul_add((-tau).mul_add(v_jq, v_jp), v_jq);
                    }
                }
            }

            if !did_a_sweep {
                return Some(SymmetricEigen::new(iter + 1, d, v));
            }

            for i in 0..N {
                d[i] += z[i];
                a[i][i] = d[i];
            }
        }

        None
    }

    pub fn recompose(&self) -> Matrix<N> {
        let mut a = [[0.0; N]; N];

        // Eigenvector q_k is the k'th column of Q
        // we calculate lambda_k * q_k q_k^T (outer product).
        // If take the first n sums then that is rank-n approximation.
        // Usually the Hessian will be convex, so the smallest eigenvalues
        // will be last. Add those first so they don't get swamped by the
        // larger ones.
        for k in (0..N).rev() {
            let lambda = self.eigenvals[k];
            for i in 0..N {
                let p = lambda * self.eigenvectors[i][k];
                for j in 0..N {
                    a[i][j] = p.mul_add(self.eigenvectors[j][k], a[i][j])
                }
            }
        }

        a
    }

}

// Sorts the eigenvalues in decreasing order and updates the columns
// (eigenvectors) of v to match. This uses selection sort, which is
// O(n^2), but for n <= 10 is the fastest anyway.
fn eigensort<const N: usize>(d: &mut Vector<N>, v: &mut Matrix<N>) {

    for i in 0..N.saturating_sub(1) {
        let mut k = i;
        let mut p = d[i];
        for j in (i+1)..N {
            if d[j] > p {
                k = j;
                p = d[j];
            }
        }

        if k != i {
            d[k] = d[i];
            d[i] = p;
            for j in 0..N {
                let p = v[j][i];
                v[j][i] = v[j][k];
                v[j][k] = p;
            }
        }
    }
}