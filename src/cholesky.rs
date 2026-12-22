use crate::algebra::{Matrix, Vector};

// A modified Cholesky factorization, based on GMW81.
// This will add a small diagonal correction matrix to a
// in order to make it positive definite.
pub fn modify_gmw_n<const N: usize>(n: usize, a: &Matrix<N>, l: &mut Matrix<N>, d: &mut Vector<N>) {
    assert!(n <= N);

    let mut gamma = 0.0f64;
    for i in 0..n {
        gamma = gamma.max(a[i][i].abs());
    }

    let mut xi = 0.0f64;
    for i in 0..n {
        for j in (i + 1)..n {
            xi = xi.max(a[i][j].abs());
        }
    }

    let delta = f64::EPSILON * 1.0f64.max(gamma + xi);

    let t = ((n as f64) * (n as f64) - 1.0).sqrt();

    // If n <= 1 then xi == 0
    let ratio = if n <= 1 { 0.0 } else { xi / t };

    let beta2 = gamma.max(ratio).max(f64::EPSILON);

    let mut p = [0.0; N];

    for j in 0..n {
        let mut s_jj = 0.0;
        for s in 0..j {
            p[s] = d[s] * l[j][s];
            s_jj = p[s].mul_add(l[j][s], s_jj);
        }

        let c_jj = a[j][j] - s_jj;

        l[j][j] = 1.0;

        let mut theta_j = 0.0f64;

        for i in (j + 1)..n {
            let mut s_ij = 0.0;
            for s in 0..j {
                s_ij = p[s].mul_add(l[i][s], s_ij);
            }
            let c_ij = a[i][j] - s_ij;

            theta_j = theta_j.max(c_ij.abs());

            l[i][j] = c_ij;
        }

        let d_j = c_jj.abs().max(theta_j * theta_j / beta2).max(delta);

        for i in (j + 1)..n {
            l[i][j] /= d_j;
        }

        d[j] = d_j;
    }
}

// An unmodified Cholesky factorization of a symmetric matrix a.
// This will succeed iff a is positive definite.
// In theory, one can use complete pivoting to handle the case when a is PSD,
// which will give some zero d values.
// For symmetric indefinite matrices, one can use an LBL^T factorization instead
pub struct Cholesky<const N: usize> {
    l: Matrix<N>,
    d: Vector<N>,
}

impl<const N: usize> Cholesky<N> {
    pub fn new(n: usize, a: &Matrix<N>) -> Self {
        // This removes the bounds checks in the assembly
        assert!(n <= N);

        let mut l = [[0.0; N]; N];
        let mut d = [0.0; N];

        let mut t = [0.0f64; N];

        for j in 0..n {
            l[j][j] = 1.0;

            let mut s_jj = 0.0;
            for s in 0..j {
                t[s] = d[s] * l[j][s];
                s_jj = t[s].mul_add(l[j][s], s_jj);
            }

            let c_jj = a[j][j] - s_jj;
            let d_j = c_jj;

            for i in (j + 1)..n {
                let mut s_ij = 0.0;
                for s in 0..j {
                    s_ij = t[s].mul_add(l[i][s], s_ij);
                }
                let c_ij = a[i][j] - s_ij;

                l[i][j] = c_ij / d_j;
            }

            d[j] = d_j;
        }

        Cholesky { l, d }
    }

    pub fn solve(&self, n: usize, b: &Vector<N>) -> Vector<N> {
        assert!(n <= N);

        let mut y = *b;

        forward_substitution(n, &self.l, &mut y);

        // Diagonal scaling
        for i in 0..n {
            y[i] /= self.d[i];
        }

        backward_substitution(n, &self.l, &mut y);

        y
    }
}

pub fn unmodified_n<const N: usize>(n: usize, a: &Matrix<N>, l: &mut Matrix<N>, d: &mut Vector<N>) {
    // This removes the bounds checks in the assembly
    assert!(n <= N);

    let mut p = [0.0; N];

    for j in 0..n {
        l[j][j] = 1.0;

        let mut s_jj = 0.0;
        for s in 0..j {
            p[s] = d[s] * l[j][s];
            s_jj = p[s].mul_add(l[j][s], s_jj);
        }

        let c_jj = a[j][j] - s_jj;
        let d_j = c_jj;

        for i in (j + 1)..n {
            let mut s_ij = 0.0;
            for s in 0..j {
                s_ij = p[s].mul_add(l[i][s], s_ij);
            }
            let c_ij = a[i][j] - s_ij;

            l[i][j] = c_ij / d_j;
        }

        d[j] = d_j;
    }
}

// This solves LDL^T x = b and returns it in b
pub fn solve_ldl_mut_n<const N: usize>(n: usize, l: &Matrix<N>, d: &Vector<N>, b: &mut Vector<N>) {
    assert!(n <= N);

    forward_substitution(n, l, b);

    // Diagonal scaling
    for i in 0..n {
        b[i] /= d[i];
    }

    backward_substitution(n, l, b);
}

// Solve L x = b and store it in b, where L is lower triangular and has 1 along diagonal
pub fn forward_substitution<const N: usize>(n: usize, l: &Matrix<N>, b: &mut Vector<N>) {
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..i {
            s = b[j].mul_add(l[i][j], s);
        }
        // Normally we also divide by l[i][i], but here we know that is 1
        b[i] -= s;
    }
}

// Solve L^T x = b and store it in b, where L is lower triangular and has 1 along diagonal
pub fn backward_substitution<const N: usize>(n: usize, l: &Matrix<N>, b: &mut Vector<N>) {
    for i in (0..n).rev() {
        let mut s = 0.0;
        for j in (i + 1)..n {
            s = b[j].mul_add(l[j][i], s);
        }
        // Normally we also divide by l[i][i], but here we know that is 1
        b[i] -= s;
    }
}

// Tikhonov regularization
pub fn regularize_matrix<const N: usize>(a: &mut Matrix<N>, lambda: f64) {
    for i in 0..N {
        a[i][i] += lambda;
    }
}

// Hmmm... perhaps consider eigenvalue clamping... and/or Ruiz
// Generally avoid equilibration unless you know a matrix is already
// invertible, since you have no way of knowing if you're scaling
// a rounding error close to a zero eigenvalue or not. For Cholesky
// factorization probably not necessary (already stable wrt diagonal scaling).

pub struct SymmetricEquilibration<const N: usize> {
    pub s: Vector<N>
}

impl<const N: usize> SymmetricEquilibration<N> {
    // This is Bunch's algorithm, modified to use diagonals sorted by magnitude
    // instead of sequentially. It reduces to Jacobi equilibration on PSD
    // matrices but can also handle indefinite matrices.
    // https://dl.acm.org/doi/pdf/10.1145/321662.321670
    // The equilibrated matrix will be of the form tilde(A) = SAS, and all non-zero
    // diagonal elements will be within (0.25, 1.0]
    pub fn new(a: &mut Matrix<N>) -> Self {
        // Get diagonal indices sorted by decreasing absolute value of the diagonal
        let mut indices: [usize; N] = std::array::from_fn(|i| i);
        indices.sort_unstable_by(|&i, &j| a[j][j].abs().total_cmp(&a[i][i].abs()));

        let mut scale = [0.0; N];
        for (k, &i) in indices.iter().enumerate() {
            let mut d = a[i][i].abs().sqrt();
            for &j in indices[..k].iter() {
                let t = a[i][j].abs();
                if t > d {
                    d = t;
                }
            }
            scale[i] = if d == 0.0 {
                0.0
            } else {
                // Using a power of two means there is no rounding error
                // when scaling (just shifts exponent)
                let s = round_inv_pow_2(d);
                // Scale the row and column of this diagonal
                // The Bunch paper only does the lower triangle
                for j in 0..N {
                    a[i][j] *= s;
                    a[j][i] *= s;
                }
                s
            };
        }

        // Now do a second sweep for diagonal elements that are zero
        for (k, &i) in indices.iter().enumerate() {
            let mut d = scale[i];
            if d == 0.0 {
                for &j in indices[k+1..].iter() {
                    let t = a[j][i].abs();
                    if t > d {
                        d = t;
                    }
                }

                scale[i] = if d == 0.0 {
                    // Still zero! The matrix has a row or column
                    // that is zero, so just use 1.0
                    1.0
                } else {
                    let s = round_inv_pow_2(d);

                    // Scale row and column
                    for j in 0..N {
                        a[i][j] *= s;
                        a[j][i] *= s;
                    }

                    s
                };
            }
        }

        SymmetricEquilibration { s: scale }
    }

    pub fn scale_vector(&self, v: &mut Vector<N>) {
        for i in 0..N {
            v[i] *= self.s[i];
        }
    }

    pub fn unscale_vector(&self, v: &mut Vector<N>) {
        for i in 0..N {
            v[i] /= self.s[i];
        }
    }
}

pub struct PivotingCholesky<const N: usize> {
    p: [usize; N],
    l: Matrix<N>,
    d: Vector<N>,
    rank: usize,
}

// A positive semidefinite matrix satisfies abs(a[i][j]) <= sqrt(a[i][i] * a[j][j])
// (See Matrix Calculations chapter on Cholesky Decomposition)
// So if any diagonal element is zero (or small enough to be zero)
// we set it and the corresponding row and column to zero.
pub fn fixup_psd_matrix<const N: usize>(a: &mut Matrix<N>) -> bool {
    let mut fixup = false;
    let tol = calc_tolerance(N, a);
    for i in 0..N {
        if a[i][i] <= tol {
            fixup = true;
            for j in 0..N {
                a[i][j] = 0.0;
                a[j][i] = 0.0;
            }
        }
    }
    fixup
}

// See "LAPACK-Style Codes for Level 2 and 3 Pivoted Cholesky Factorizations", C. Lucas
// This is the tolerance they use there for zero elements, which seems reasonable
fn calc_tolerance<const N: usize>(n: usize, a: &Matrix<N>) -> f64 {
    assert!(n <= N);

    let mut max_diag = 0.0;
    for i in 0..n {
        max_diag = a[i][i].max(max_diag);
    }

    (n as f64) * (f64::EPSILON / 2.0) * max_diag
}

// Pre-condition: diagonal elements of a are >= 0
impl<const N: usize> PivotingCholesky<N> {
    // a is passed in mutably (and consumed) because we need to swap its rows and columns
    // during the factorization
    pub fn new(n: usize, mut a: Matrix<N>) -> Self {
        // This removes the bounds checks in the assembly
        assert!(n <= N);

        let mut chol = PivotingCholesky { l: [[0.0f64; N]; N], d: [0.0f64; N], p: [0; N], rank: 0 };

        let mut schur_d = [0.0f64; N];
        // Initialize arrays
        for i in 0..n {
            // Identity matrix
            chol.l[i][i] = 1.0;
            // Permutation matrix: permuted row/column i -> p[i]
            chol.p[i] = i;
            schur_d[i] = a[i][i];
        }

        let tol = calc_tolerance(n, &a);

        // Temporary array for storing dot products
        let mut t = [0.0; N];

        for j in 0..n {
            let mut max_piv = 0.0;
            let mut piv = 0;
            for k in j..n {
                if schur_d[k] > max_piv {
                    max_piv = schur_d[k];
                    piv = k;
                }
            }

            if max_piv <= tol {
                chol.rank = j;
                return chol;
            }

            // Pivot has been chosen, now swap!
            chol.p.swap(j, piv);
            schur_d.swap(j, piv);

            // Swap rows
            a.swap(j, piv);
            // Swap columns
            for r in 0..n {
                a[r].swap(j, piv);
            }

            chol.l.swap(j, piv);
            for r in 0..n {
                chol.l[r].swap(j, piv);
            }

            let mut s_jj = 0.0;
            for s in 0..j {
                t[s] = chol.d[s] * chol.l[j][s];
                s_jj = t[s].mul_add(chol.l[j][s], s_jj);
            }

            let d_j = a[j][j] - s_jj;

            // Guard in case d_j gets very small (prevent division by close to zero)
            // This should match schur_d but may not due to rounding
            if d_j <= tol {
                chol.rank = j;
                return chol;
            }

            for i in (j + 1)..n {
                let mut s_ij = 0.0;
                for s in 0..j {
                    s_ij = t[s].mul_add(chol.l[i][s], s_ij);
                }
                let c_ij = a[i][j] - s_ij;

                chol.l[i][j] = c_ij / d_j;
                // It is possible that this could be negative, but that is ok
                // max_piv = 0.0 will exclude it
                schur_d[i] -= chol.l[i][j] * c_ij;
            }

            chol.d[j] = d_j;
        }

        chol.rank = n;

        chol
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn solve(&self, n: usize, b: &Vector<N>) -> Vector<N> {
        assert!(n <= N);
        assert!(self.rank == n);

        let mut y = [0.0; N];
        for i in 0..n {
            y[i] = b[self.p[i]];
        }

        forward_substitution(n, &self.l, &mut y);

        // Diagonal scaling
        for i in 0..n {
            y[i] /= self.d[i];
        }

        backward_substitution(n, &self.l, &mut y);

        let mut x = [0.0; N];
        for i in 0..n {
            x[self.p[i]] = y[i];
        }

        x
    }
}

// Rounds all normal numbers to the nearest power of two (toward zero)
// This prevents over/underflow
// Pre-condition: x is non-subnormal, since zeroing out a subnormal
// number would turn it into literal zero, which isn't a power of two.
fn round_pow_2(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }

    let bits = x.to_bits();
    // Zero out the fractional part, which rounds toward zero
    let rounded = bits & 0xfff0_0000_0000_0000;

    f64::from_bits(rounded)
}

// d is a non-zero positive number or +-inf/nan
// Rounds 1/d to the nearest representable power of two (toward zero)
fn round_inv_pow_2(d: f64) -> f64 {
    if !d.is_finite() {
        return d;
    }

    let bits = d.to_bits();
    if bits <= 0x0008_0000_0000_0000 {
        // 0 < d <= 2^-1023: clamp to largest finite power of two (2^1023)
        f64::from_bits(0x7fe0_0000_0000_0000)
    } else if bits < 0x0010_0000_0000_0000 {
        // 2^-1023 < d < 2^-1022: 2^1022
        f64::from_bits(0x7fd0_0000_0000_0000)
    } else if bits <= 0x7fd0_0000_0000_0000 {
        // 2^-1022 <= d <= 2^1022: normal power of two in [2^-1022, 2^1022]
        f64::from_bits((0x7fe0_0000_0000_0000 - bits) & 0x7ff0_0000_0000_0000)
    } else if bits <= 0x7fe0_0000_0000_0000 {
        // 2^1022 < d <= 2^1023: subnormal 2^-1023
        f64::from_bits(0x0008_0000_0000_0000)
    } else {
        // 2^1023 < d <= f64::MAX: subnormal 2^-1024
        f64::from_bits(0x0004_0000_0000_0000)
    }
}

#[cfg(test)]
mod tests {
    use crate::cholesky::round_pow_2;

    #[test]
    fn test_round_pow_2() {
        let in_out = vec![(1.0, 1.0), (10.0, 8.0), (16.0, 16.0), (0.0, 0.0), (f64::INFINITY, f64::INFINITY)];

        for (input, output) in in_out.iter() {
            assert_eq!(round_pow_2(*input), *output);
        }
    }
}