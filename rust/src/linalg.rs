use nalgebra::{DMatrix, SymmetricEigen};

/// Numerically stable log-sum-exp over a slice.
#[inline]
pub fn logsumexp_slice(xs: &[f64]) -> f64 {
    let mut max_val = f64::NEG_INFINITY;
    for &x in xs {
        if x > max_val {
            max_val = x;
        }
    }
    if !max_val.is_finite() {
        return max_val;
    }
    let mut sum = 0.0_f64;
    for &x in xs {
        sum += (x - max_val).exp();
    }
    max_val + sum.ln()
}

/// Solve A * X = B using Cholesky when A is symmetric positive definite,
/// falling back to SVD least-squares when A is ill-conditioned or singular.
pub fn solve_spd_or_lstsq(a: &DMatrix<f64>, b: &DMatrix<f64>) -> DMatrix<f64> {
    if a.nrows() == a.ncols() {
        if let Some(chol) = a.clone().cholesky() {
            return chol.solve(b);
        }
    }
    let svd = a.clone().svd(true, true);
    svd.solve(b, 1e-12)
        .unwrap_or_else(|_| DMatrix::zeros(a.ncols(), b.ncols()))
}

/// Symmetrize a square matrix, clip eigenvalues to at least `floor`, and reconstruct.
pub fn symmetric_eigen_clip(mat: &DMatrix<f64>, floor: f64) -> DMatrix<f64> {
    let n = mat.nrows();
    let mut sym = DMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            sym[(i, j)] = 0.5 * (mat[(i, j)] + mat[(j, i)]);
        }
    }
    let eig = SymmetricEigen::new(sym);
    let mut clipped = eig.eigenvalues;
    for i in 0..n {
        if !clipped[i].is_finite() || clipped[i] < floor {
            clipped[i] = floor;
        }
    }
    let diag = DMatrix::from_diagonal(&clipped);
    &eig.eigenvectors * diag * eig.eigenvectors.transpose()
}

/// SVD Moore-Penrose pseudoinverse for symmetric/general matrices.
pub fn pinv_sym(mat: &DMatrix<f64>, rcond: f64) -> DMatrix<f64> {
    let n = mat.nrows();
    let m = mat.ncols();
    let svd = mat.clone().svd(true, true);
    svd.pseudo_inverse(rcond)
        .unwrap_or_else(|_| DMatrix::zeros(m, n))
}
