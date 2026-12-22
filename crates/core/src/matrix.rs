//! A dense, row-major matrix of `f64`.
//!
//! Records are stored one per row, features one per column, the same layout as
//! scikit-learn's `X`.

use std::fmt;
use std::ops::{Index, IndexMut};

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Wraps `data` (row-major) as a `rows × cols` matrix.
    ///
    /// # Panics
    ///
    /// If `data.len() != rows * cols`.
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "a {rows}×{cols} matrix needs {} values, got {}",
            rows * cols,
            data.len()
        );
        Self { rows, cols, data }
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::filled(rows, cols, 0.0)
    }

    pub fn filled(rows: usize, cols: usize, value: f64) -> Self {
        Self::new(rows, cols, vec![value; rows * cols])
    }

    pub fn identity(n: usize) -> Self {
        Self::from_fn(n, n, |r, c| if r == c { 1.0 } else { 0.0 })
    }

    pub fn from_fn(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> f64) -> Self {
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                data.push(f(r, c));
            }
        }
        Self::new(rows, cols, data)
    }

    /// Builds a matrix from rows of equal length.
    ///
    /// ```
    /// # use rubigo_core::Matrix;
    /// let m = Matrix::from_rows(&[[1.0, 2.0], [3.0, 4.0]]);
    /// assert_eq!(m[(1, 0)], 3.0);
    /// ```
    ///
    /// # Panics
    ///
    /// If the rows have different lengths.
    pub fn from_rows<R: AsRef<[f64]>>(rows: &[R]) -> Self {
        let cols = rows.first().map_or(0, |r| r.as_ref().len());
        let mut data = Vec::with_capacity(rows.len() * cols);
        for (i, row) in rows.iter().enumerate() {
            let row = row.as_ref();
            assert_eq!(
                row.len(),
                cols,
                "row {i} has {} values, not {cols}",
                row.len()
            );
            data.extend_from_slice(row);
        }
        Self::new(rows.len(), cols, data)
    }

    /// A single-column matrix.
    pub fn column_vector(values: &[f64]) -> Self {
        Self::new(values.len(), 1, values.to_vec())
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    pub fn into_vec(self) -> Vec<f64> {
        self.data
    }

    pub fn get(&self, r: usize, c: usize) -> Option<f64> {
        (r < self.rows && c < self.cols).then(|| self.data[r * self.cols + c])
    }

    pub fn row(&self, r: usize) -> &[f64] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    pub fn row_mut(&mut self, r: usize) -> &mut [f64] {
        &mut self.data[r * self.cols..(r + 1) * self.cols]
    }

    pub fn iter_rows(&self) -> impl ExactSizeIterator<Item = &[f64]> + '_ {
        // `chunks_exact(0)` panics, so a zero-width matrix yields empty rows explicitly.
        (0..self.rows).map(move |r| self.row(r))
    }

    pub fn column(&self, c: usize) -> Vec<f64> {
        (0..self.rows).map(|r| self[(r, c)]).collect()
    }

    pub fn set_column(&mut self, c: usize, values: &[f64]) {
        assert_eq!(values.len(), self.rows);
        for (r, v) in values.iter().enumerate() {
            self[(r, c)] = *v;
        }
    }

    pub fn transpose(&self) -> Matrix {
        let mut out = Matrix::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.data[c * self.rows + r] = self.data[r * self.cols + c];
            }
        }
        out
    }

    /// Matrix product `self × other`.
    ///
    /// # Panics
    ///
    /// If `self.cols() != other.rows()`.
    pub fn matmul(&self, other: &Matrix) -> Matrix {
        assert_eq!(
            self.cols, other.rows,
            "cannot multiply {}×{} by {}×{}",
            self.rows, self.cols, other.rows, other.cols
        );
        let mut out = Matrix::zeros(self.rows, other.cols);
        // i-k-j order: the inner loop walks both `other` and `out` contiguously.
        for i in 0..self.rows {
            let out_row = &mut out.data[i * other.cols..(i + 1) * other.cols];
            for k in 0..self.cols {
                let a = self.data[i * self.cols + k];
                if a == 0.0 {
                    continue;
                }
                let b_row = &other.data[k * other.cols..(k + 1) * other.cols];
                for (o, b) in out_row.iter_mut().zip(b_row) {
                    *o += a * b;
                }
            }
        }
        out
    }

    /// `selfᵀ × self`, the Gram matrix of the columns (symmetric, `cols × cols`).
    pub fn gram(&self) -> Matrix {
        let n = self.cols;
        let mut out = Matrix::zeros(n, n);
        for row in self.iter_rows() {
            for i in 0..n {
                let a = row[i];
                if a == 0.0 {
                    continue;
                }
                for (o, &b) in out.data[i * n + i..(i + 1) * n].iter_mut().zip(&row[i..]) {
                    *o += a * b;
                }
            }
        }
        for i in 0..n {
            for j in 0..i {
                out.data[i * n + j] = out.data[j * n + i];
            }
        }
        out
    }

    /// `self × v`.
    pub fn matvec(&self, v: &[f64]) -> Vec<f64> {
        assert_eq!(
            self.cols,
            v.len(),
            "matvec: {} columns, vector of {}",
            self.cols,
            v.len()
        );
        self.iter_rows().map(|row| dot(row, v)).collect()
    }

    /// `selfᵀ × v`.
    pub fn t_matvec(&self, v: &[f64]) -> Vec<f64> {
        assert_eq!(
            self.rows,
            v.len(),
            "t_matvec: {} rows, vector of {}",
            self.rows,
            v.len()
        );
        let mut out = vec![0.0; self.cols];
        for (row, &s) in self.iter_rows().zip(v) {
            for (o, x) in out.iter_mut().zip(row) {
                *o += s * x;
            }
        }
        out
    }

    pub fn select_rows(&self, indices: &[usize]) -> Matrix {
        let mut data = Vec::with_capacity(indices.len() * self.cols);
        for &i in indices {
            data.extend_from_slice(self.row(i));
        }
        Matrix::new(indices.len(), self.cols, data)
    }

    pub fn select_columns(&self, indices: &[usize]) -> Matrix {
        Matrix::from_fn(self.rows, indices.len(), |r, c| self[(r, indices[c])])
    }

    /// Places `other`'s columns to the right of `self`'s.
    pub fn hstack(&self, other: &Matrix) -> Matrix {
        assert_eq!(
            self.rows, other.rows,
            "hstack needs the same number of rows"
        );
        Matrix::from_fn(self.rows, self.cols + other.cols, |r, c| {
            if c < self.cols {
                self[(r, c)]
            } else {
                other[(r, c - self.cols)]
            }
        })
    }

    /// Places `other`'s rows below `self`'s.
    pub fn vstack(&self, other: &Matrix) -> Matrix {
        assert_eq!(
            self.cols, other.cols,
            "vstack needs the same number of columns"
        );
        let mut data = self.data.clone();
        data.extend_from_slice(&other.data);
        Matrix::new(self.rows + other.rows, self.cols, data)
    }

    pub fn map(&self, f: impl Fn(f64) -> f64) -> Matrix {
        Matrix::new(
            self.rows,
            self.cols,
            self.data.iter().map(|&x| f(x)).collect(),
        )
    }

    pub fn scale(&self, s: f64) -> Matrix {
        self.map(|x| x * s)
    }

    pub fn add(&self, other: &Matrix) -> Matrix {
        self.zip_with(other, |a, b| a + b)
    }

    pub fn sub(&self, other: &Matrix) -> Matrix {
        self.zip_with(other, |a, b| a - b)
    }

    fn zip_with(&self, other: &Matrix, f: impl Fn(f64, f64) -> f64) -> Matrix {
        assert_eq!(
            self.shape(),
            other.shape(),
            "element-wise operation on different shapes"
        );
        let data = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(&a, &b)| f(a, b))
            .collect();
        Matrix::new(self.rows, self.cols, data)
    }

    /// The mean of every column. A constant column's mean is exactly its value, so that
    /// centring it gives zeros rather than rounding noise.
    pub fn column_means(&self) -> Vec<f64> {
        let mut sums = vec![0.0; self.cols];
        for row in self.iter_rows() {
            for (s, x) in sums.iter_mut().zip(row) {
                *s += x;
            }
        }
        let n = self.rows.max(1) as f64;
        self.column_mins()
            .iter()
            .zip(self.column_maxs())
            .zip(&sums)
            .map(|((&min, max), sum)| if min == max { min } else { sum / n })
            .collect()
    }

    /// Per-column variance with `ddof` delta degrees of freedom (0: population, 1: sample).
    pub fn column_variances(&self, ddof: usize) -> Vec<f64> {
        let means = self.column_means();
        let mut sums = vec![0.0; self.cols];
        for row in self.iter_rows() {
            for ((s, x), m) in sums.iter_mut().zip(row).zip(&means) {
                *s += (x - m) * (x - m);
            }
        }
        let n = self.rows.saturating_sub(ddof).max(1) as f64;
        sums.iter().map(|s| s / n).collect()
    }

    pub fn column_stds(&self, ddof: usize) -> Vec<f64> {
        self.column_variances(ddof)
            .into_iter()
            .map(f64::sqrt)
            .collect()
    }

    pub fn column_mins(&self) -> Vec<f64> {
        self.column_fold(f64::INFINITY, f64::min)
    }

    pub fn column_maxs(&self) -> Vec<f64> {
        self.column_fold(f64::NEG_INFINITY, f64::max)
    }

    fn column_fold(&self, init: f64, f: impl Fn(f64, f64) -> f64) -> Vec<f64> {
        let mut out = vec![init; self.cols];
        for row in self.iter_rows() {
            for (o, &x) in out.iter_mut().zip(row) {
                *o = f(*o, x);
            }
        }
        out
    }

    /// Covariance matrix of the columns (`cols × cols`, sample estimate with `n − 1`).
    pub fn covariance(&self) -> Matrix {
        let means = self.column_means();
        let centred = Matrix::from_fn(self.rows, self.cols, |r, c| self[(r, c)] - means[c]);
        centred
            .gram()
            .scale(1.0 / self.rows.saturating_sub(1).max(1) as f64)
    }

    pub fn frobenius_norm(&self) -> f64 {
        self.data.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    /// Whether every value is finite (no NaN or infinity).
    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|x| x.is_finite())
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = f64;

    fn index(&self, (r, c): (usize, usize)) -> &f64 {
        assert!(
            r < self.rows && c < self.cols,
            "index ({r}, {c}) out of bounds for {}×{}",
            self.rows,
            self.cols
        );
        &self.data[r * self.cols + c]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut f64 {
        assert!(
            r < self.rows && c < self.cols,
            "index ({r}, {c}) out of bounds for {}×{}",
            self.rows,
            self.cols
        );
        &mut self.data[r * self.cols + c]
    }
}

impl fmt::Display for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let precision = f.precision().unwrap_or(4);
        for row in self.iter_rows() {
            f.write_str("[")?;
            for (i, x) in row.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{x:>10.precision$}")?;
            }
            f.write_str("]\n")?;
        }
        Ok(())
    }
}

impl<const N: usize> From<Vec<[f64; N]>> for Matrix {
    fn from(rows: Vec<[f64; N]>) -> Self {
        Matrix::from_rows(&rows)
    }
}

impl From<Vec<Vec<f64>>> for Matrix {
    fn from(rows: Vec<Vec<f64>>) -> Self {
        Matrix::from_rows(&rows)
    }
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn squared_euclidean(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_matches_hand_computation() {
        let a = Matrix::from_rows(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let b = Matrix::from_rows(&[[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]);
        assert_eq!(
            a.matmul(&b),
            Matrix::from_rows(&[[58.0, 64.0], [139.0, 154.0]])
        );
    }

    #[test]
    fn gram_equals_transpose_times_self() {
        let a = Matrix::from_rows(&[[1.0, 2.0], [3.0, -1.0], [0.5, 4.0]]);
        assert_eq!(a.gram(), a.transpose().matmul(&a));
    }

    #[test]
    fn matvec_and_t_matvec() {
        let a = Matrix::from_rows(&[[1.0, 2.0], [3.0, 4.0]]);
        assert_eq!(a.matvec(&[1.0, 1.0]), vec![3.0, 7.0]);
        assert_eq!(a.t_matvec(&[1.0, 1.0]), vec![4.0, 6.0]);
    }

    #[test]
    fn column_statistics() {
        let a = Matrix::from_rows(&[[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]]);
        assert_eq!(a.column_means(), vec![3.0, 20.0]);
        assert_eq!(a.column_variances(1), vec![4.0, 100.0]);
        assert_eq!(a.column_mins(), vec![1.0, 10.0]);
        assert_eq!(a.column_maxs(), vec![5.0, 30.0]);
        let cov = a.covariance();
        assert!((cov[(0, 1)] - 20.0).abs() < 1e-12);
    }

    #[test]
    fn selection_and_stacking() {
        let a = Matrix::from_rows(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        assert_eq!(a.select_rows(&[1]).as_slice(), &[4.0, 5.0, 6.0]);
        assert_eq!(a.select_columns(&[2, 0]).as_slice(), &[3.0, 1.0, 6.0, 4.0]);
        assert_eq!(a.hstack(&a).cols(), 6);
        assert_eq!(a.vstack(&a).rows(), 4);
        assert_eq!(a.transpose().shape(), (3, 2));
    }

    #[test]
    fn zero_width_rows_iterate() {
        let a = Matrix::zeros(3, 0);
        assert_eq!(a.iter_rows().count(), 3);
    }

    #[test]
    fn constant_columns_have_an_exact_mean_and_no_variance() {
        let a = Matrix::new(100_000, 1, vec![0.1; 100_000]);
        assert_eq!(a.column_means(), vec![0.1]);
        assert_eq!(a.column_variances(0), vec![0.0]);
    }
}
