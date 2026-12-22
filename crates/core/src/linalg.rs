//! Dense linear algebra: Cholesky, LU, least squares (Householder QR) and the
//! symmetric eigendecomposition (cyclic Jacobi).

use crate::error::{Error, Result};
use crate::matrix::{Matrix, dot};

fn check_square(a: &Matrix, what: &str) -> Result<usize> {
    if a.rows() != a.cols() {
        return Err(Error::shape(format!(
            "{what} needs a square matrix, got {}×{}",
            a.rows(),
            a.cols()
        )));
    }
    Ok(a.rows())
}

/// Lower-triangular `L` with `a = L Lᵀ`, for a symmetric positive-definite `a`.
///
/// A pivot that is only rounding noise next to its diagonal entry (at most
/// `n · ε · a_jj`) counts as zero, so a singular (e.g. rank-deficient Gram) matrix is
/// reported as not positive definite instead of being factorised into garbage.
pub fn cholesky(a: &Matrix) -> Result<Matrix> {
    let n = check_square(a, "cholesky")?;
    let mut l = Matrix::zeros(n, n);
    for j in 0..n {
        let mut d = a[(j, j)];
        for k in 0..j {
            d -= l[(j, k)] * l[(j, k)];
        }
        let noise = n as f64 * f64::EPSILON * a[(j, j)].abs();
        if d <= noise || !d.is_finite() {
            return Err(Error::linalg("matrix is not positive definite"));
        }
        let d = d.sqrt();
        l[(j, j)] = d;
        for i in j + 1..n {
            let mut s = a[(i, j)];
            for k in 0..j {
                s -= l[(i, k)] * l[(j, k)];
            }
            l[(i, j)] = s / d;
        }
    }
    Ok(l)
}

/// Solves `L Lᵀ x = b` given the Cholesky factor `L`.
pub fn cholesky_solve(l: &Matrix, b: &[f64]) -> Vec<f64> {
    let n = l.rows();
    assert_eq!(b.len(), n);
    let mut y = b.to_vec();
    for i in 0..n {
        for k in 0..i {
            y[i] -= l[(i, k)] * y[k];
        }
        y[i] /= l[(i, i)];
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            y[i] -= l[(k, i)] * y[k];
        }
        y[i] /= l[(i, i)];
    }
    y
}

/// LU decomposition with partial pivoting, packed in one matrix, plus the row permutation.
struct Lu {
    lu: Matrix,
    perm: Vec<usize>,
    sign: f64,
}

fn lu(a: &Matrix) -> Result<Lu> {
    let n = check_square(a, "LU")?;
    let mut lu = a.clone();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut sign = 1.0;
    // Rounding noise is judged against the original size of the pivot's own row and column:
    // comparing with the largest entry anywhere would call diag(1e10, 1e-5) singular.
    let magnitudes = a.map(f64::abs);
    let mut row_max: Vec<f64> = magnitudes
        .iter_rows()
        .map(|row| row.iter().copied().fold(0.0, f64::max))
        .collect();
    let col_max = magnitudes.column_maxs();
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| lu[(i, k)].abs().total_cmp(&lu[(j, k)].abs()))
            .unwrap_or(k);
        if lu[(p, k)].abs() <= 1e-13 * row_max[p].min(col_max[k]) {
            return Err(Error::linalg("matrix is singular"));
        }
        if p != k {
            for c in 0..n {
                let t = lu[(k, c)];
                lu[(k, c)] = lu[(p, c)];
                lu[(p, c)] = t;
            }
            perm.swap(k, p);
            row_max.swap(k, p);
            sign = -sign;
        }
        for i in k + 1..n {
            let f = lu[(i, k)] / lu[(k, k)];
            lu[(i, k)] = f;
            for c in k + 1..n {
                let v = lu[(k, c)];
                lu[(i, c)] -= f * v;
            }
        }
    }
    Ok(Lu { lu, perm, sign })
}

impl Lu {
    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.lu.rows();
        let mut x: Vec<f64> = self.perm.iter().map(|&p| b[p]).collect();
        for i in 0..n {
            for k in 0..i {
                x[i] -= self.lu[(i, k)] * x[k];
            }
        }
        for i in (0..n).rev() {
            for k in i + 1..n {
                x[i] -= self.lu[(i, k)] * x[k];
            }
            x[i] /= self.lu[(i, i)];
        }
        x
    }
}

/// Solves the square system `a x = b`.
pub fn solve(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    if b.len() != a.rows() {
        return Err(Error::shape(format!(
            "solve: {} equations, {} right-hand sides",
            a.rows(),
            b.len()
        )));
    }
    Ok(lu(a)?.solve(b))
}

pub fn inverse(a: &Matrix) -> Result<Matrix> {
    let n = check_square(a, "inverse")?;
    let f = lu(a)?;
    let mut inv = Matrix::zeros(n, n);
    let mut e = vec![0.0; n];
    for c in 0..n {
        e.iter_mut().for_each(|x| *x = 0.0);
        e[c] = 1.0;
        inv.set_column(c, &f.solve(&e));
    }
    Ok(inv)
}

pub fn determinant(a: &Matrix) -> Result<f64> {
    check_square(a, "determinant")?;
    match lu(a) {
        Ok(f) => Ok(f.sign * (0..a.rows()).map(|i| f.lu[(i, i)]).product::<f64>()),
        Err(Error::Linalg(_)) => Ok(0.0),
        Err(e) => Err(e),
    }
}

/// Least-squares solution of `a x ≈ b` (minimises `‖a x − b‖²`) by Householder QR.
///
/// `a` must have at least as many rows as columns and full column rank. A column counts as
/// dependent on the earlier ones when what is left of it is negligible next to its own
/// length, so columns may differ widely in scale.
pub fn lstsq(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let (m, n) = a.shape();
    if b.len() != m {
        return Err(Error::shape(format!(
            "lstsq: {m} rows, {} targets",
            b.len()
        )));
    }
    if m < n {
        return Err(Error::shape(format!(
            "lstsq needs at least as many rows as columns, got {m}×{n}"
        )));
    }
    let mut r = a.clone();
    let mut y = b.to_vec();
    let column_norms: Vec<f64> = (0..n)
        .map(|c| (0..m).map(|i| a[(i, c)] * a[(i, c)]).sum::<f64>().sqrt())
        .collect();
    for (k, column_norm) in column_norms.iter().enumerate() {
        let norm = (k..m).map(|i| r[(i, k)] * r[(i, k)]).sum::<f64>().sqrt();
        if norm <= 1e-12 * column_norm {
            return Err(Error::linalg(
                "matrix is rank deficient (collinear columns)",
            ));
        }
        let alpha = if r[(k, k)] > 0.0 { -norm } else { norm };
        let mut v: Vec<f64> = (k..m).map(|i| r[(i, k)]).collect();
        v[0] -= alpha;
        let vnorm2 = dot(&v, &v);
        if vnorm2 == 0.0 {
            continue;
        }
        for c in k..n {
            let s = (k..m).map(|i| v[i - k] * r[(i, c)]).sum::<f64>() * 2.0 / vnorm2;
            for i in k..m {
                r[(i, c)] -= s * v[i - k];
            }
        }
        let s = (k..m).map(|i| v[i - k] * y[i]).sum::<f64>() * 2.0 / vnorm2;
        for i in k..m {
            y[i] -= s * v[i - k];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let s = (i + 1..n).map(|k| r[(i, k)] * x[k]).sum::<f64>();
        x[i] = (y[i] - s) / r[(i, i)];
    }
    Ok(x)
}

/// Eigenvalues and eigenvectors of a symmetric matrix, by the cyclic Jacobi method.
///
/// Returns the eigenvalues in descending order and a matrix whose column `i` is the
/// unit eigenvector of eigenvalue `i`. Each eigenvector's sign is chosen so that its
/// largest-magnitude entry is positive, which makes the result deterministic.
pub fn symmetric_eigen(a: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    let n = check_square(a, "symmetric_eigen")?;
    let mut m = a.clone();
    let mut v = Matrix::identity(n);
    let total = a.frobenius_norm().max(f64::MIN_POSITIVE);
    for _sweep in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| m[(i, j)] * m[(i, j)])
            .sum::<f64>()
            .sqrt();
        if off <= 1e-14 * total {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = m[(p, q)];
                if apq.abs() <= f64::MIN_POSITIVE {
                    continue;
                }
                let theta = (m[(q, q)] - m[(p, p)]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (mkp, mkq) = (m[(k, p)], m[(k, q)]);
                    m[(k, p)] = c * mkp - s * mkq;
                    m[(k, q)] = s * mkp + c * mkq;
                }
                for k in 0..n {
                    let (mpk, mqk) = (m[(p, k)], m[(q, k)]);
                    m[(p, k)] = c * mpk - s * mqk;
                    m[(q, k)] = s * mpk + c * mqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[(k, p)], v[(k, q)]);
                    v[(k, p)] = c * vkp - s * vkq;
                    v[(k, q)] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| m[(j, j)].total_cmp(&m[(i, i)]));
    let values = order.iter().map(|&i| m[(i, i)]).collect();
    let mut vectors = v.select_columns(&order);
    for c in 0..n {
        let col = vectors.column(c);
        let biggest = col
            .iter()
            .copied()
            .max_by(|a, b| a.abs().total_cmp(&b.abs()))
            .unwrap_or(0.0);
        if biggest < 0.0 {
            vectors.set_column(c, &col.iter().map(|x| -x).collect::<Vec<_>>());
        }
    }
    Ok((values, vectors))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f64], b: &[f64]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9)
    }

    fn spd() -> Matrix {
        Matrix::from_rows(&[[4.0, 2.0, 0.6], [2.0, 5.0, 1.0], [0.6, 1.0, 3.0]])
    }

    #[test]
    fn cholesky_reconstructs_and_solves() {
        let a = spd();
        let l = cholesky(&a).unwrap();
        assert!(close(l.matmul(&l.transpose()).as_slice(), a.as_slice()));
        let x = cholesky_solve(&l, &[1.0, 2.0, 3.0]);
        assert!(close(&a.matvec(&x), &[1.0, 2.0, 3.0]));
        assert!(cholesky(&Matrix::from_rows(&[[1.0, 2.0], [2.0, 1.0]])).is_err());
    }

    #[test]
    fn cholesky_rejects_numerically_singular_matrices() {
        // Rank one: x xᵀ with x = (√0.1, 3√0.1). In floating point the second pivot is
        // rounding noise (~1e-16), not zero, and must not be accepted as positive.
        let a = Matrix::from_rows(&[[0.1, 0.3], [0.3, 0.9]]);
        assert!(cholesky(&a).is_err());
        // Gram matrix of two exactly proportional centred columns.
        let x = Matrix::from_rows(&[[-1.5, -4.5], [-0.5, -1.5], [0.5, 1.5], [1.5, 4.5]]);
        assert!(cholesky(&x.gram()).is_err());
        // A tiny but genuine pivot is still fine.
        let ok = Matrix::from_rows(&[[1.0, 1.0], [1.0, 1.0 + 1e-8]]);
        assert!(cholesky(&ok).is_ok());
    }

    #[test]
    fn solve_inverse_determinant() {
        let a = Matrix::from_rows(&[[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [3.0, 0.0, 1.0]]);
        let x = solve(&a, &[3.0, 2.0, 4.0]).unwrap();
        assert!(close(&a.matvec(&x), &[3.0, 2.0, 4.0]));
        let inv = inverse(&a).unwrap();
        assert!(close(
            a.matmul(&inv).as_slice(),
            Matrix::identity(3).as_slice()
        ));
        assert!((determinant(&a).unwrap() + 5.0).abs() < 1e-12);
        let singular = Matrix::from_rows(&[[1.0, 2.0], [2.0, 4.0]]);
        assert!(solve(&singular, &[1.0, 1.0]).is_err());
        assert_eq!(determinant(&singular).unwrap(), 0.0);
    }

    #[test]
    fn lstsq_fits_an_exact_line() {
        let a = Matrix::from_rows(&[[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]]);
        let x = lstsq(&a, &[1.0, 3.0, 5.0, 7.0]).unwrap();
        assert!(close(&x, &[1.0, 2.0]));
        let collinear = Matrix::from_rows(&[[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]]);
        assert!(lstsq(&collinear, &[1.0, 2.0, 3.0]).is_err());
    }

    #[test]
    fn eigen_decomposition_reconstructs() {
        let a = spd();
        let (values, vectors) = symmetric_eigen(&a).unwrap();
        assert!(values.windows(2).all(|w| w[0] >= w[1]));
        for (i, &lambda) in values.iter().enumerate() {
            let v = vectors.column(i);
            let av = a.matvec(&v);
            assert!(close(
                &av,
                &v.iter().map(|x| x * lambda).collect::<Vec<_>>()
            ));
        }
        let trace: f64 = values.iter().sum();
        assert!((trace - 12.0).abs() < 1e-9);
    }

    #[test]
    fn badly_scaled_matrices_are_not_singular() {
        let d = Matrix::from_rows(&[[1e10, 0.0], [0.0, 1e-5]]);
        assert!((determinant(&d).unwrap() - 1e5).abs() < 1e-6);
        // Still singular, whatever the scale of the dependent row or column.
        for singular in [
            [[1e10, 2e10], [1.0, 2.0]],
            [[1.0, 1e10], [0.3, 0.3e10]],
            [[1e10, 0.0], [0.0, 0.0]],
        ] {
            assert_eq!(determinant(&Matrix::from_rows(&singular)).unwrap(), 0.0);
        }
    }

    #[test]
    fn lstsq_accepts_columns_of_very_different_scale() {
        let a = Matrix::from_rows(&[[1e9, 1e-4], [2e9, 0.0], [3e9, 1e-4], [4e9, -1e-4]]);
        let b = a.matvec(&[2.0, 3.0]);
        let x = lstsq(&a, &b).unwrap();
        assert!((x[0] - 2.0).abs() < 1e-9);
        let zero = Matrix::from_rows(&[[1.0, 0.0], [2.0, 0.0]]);
        assert!(lstsq(&zero, &[1.0, 2.0]).is_err());
    }
}
