//! Per-record normalisation to unit norm.

use rubigo_core::{Dataset, Fit, Matrix, ParamGuard, Result, Transformer};

/// The norm a [`Normalizer`] divides each record by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Norm {
    /// Sum of absolute values.
    L1,
    /// Euclidean length.
    #[default]
    L2,
    /// Largest absolute value.
    Max,
}

impl Norm {
    /// The norm of `values`.
    pub fn of(self, values: &[f64]) -> f64 {
        match self {
            Norm::L1 => values.iter().map(|v| v.abs()).sum(),
            Norm::L2 => {
                let sum: f64 = values.iter().map(|v| v * v).sum();
                let largest = Norm::Max.of(values);
                if sum.is_normal() || largest == 0.0 || !largest.is_finite() {
                    return sum.sqrt();
                }
                // The squares over- or underflowed: take the largest value out first.
                let sum: f64 = values.iter().map(|v| (v / largest).powi(2)).sum();
                largest * sum.sqrt()
            }
            Norm::Max => values.iter().fold(0.0, |m, v| m.max(v.abs())),
        }
    }
}

/// Rescales every record (row) independently to unit norm. All-zero rows stay zero.
///
/// It is stateless: it learns nothing, works on any number of features, and implements
/// [`Transformer`] directly. Its [`Fit`] implementation only returns a copy of itself, so
/// it can be a step of a [`Pipeline`](rubigo_core::Pipeline).
///
/// ```
/// use rubigo_core::{Matrix, Transformer};
/// use rubigo_preprocessing::{Norm, Normalizer};
///
/// let x = Matrix::from_rows(&[[3.0, 4.0], [1.0, -1.0]]);
/// assert_eq!(Normalizer::new(Norm::L2).transform(&x).row(0), &[0.6, 0.8]);
/// assert_eq!(Normalizer::new(Norm::L1).transform(&x).row(1), &[0.5, -0.5]);
/// ```
#[derive(Clone, Debug, Default)]
pub struct Normalizer {
    norm: Norm,
}

impl Normalizer {
    pub fn new(norm: Norm) -> Self {
        Self { norm }
    }

    /// The norm records are divided by ([`Norm::L2`] for `Normalizer::default()`).
    pub fn norm(&self) -> Norm {
        self.norm
    }
}

impl ParamGuard for Normalizer {
    fn check(&self) -> Result<()> {
        Ok(())
    }
}

impl<T> Fit<T> for Normalizer {
    type Object = Normalizer;

    /// Returns a copy: there is nothing to learn.
    fn fit(&self, _dataset: &Dataset<T>) -> Result<Normalizer> {
        self.check()?;
        Ok(self.clone())
    }
}

impl Transformer for Normalizer {
    fn transform(&self, records: &Matrix) -> Matrix {
        let mut out = records.clone();
        for r in 0..out.rows() {
            let row = out.row_mut(r);
            let norm = self.norm.of(row);
            if norm > 0.0 {
                row.iter_mut().for_each(|v| *v /= norm);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_norm_gives_unit_rows() {
        let x = Matrix::from_rows(&[[1.0, -2.0, 2.0], [0.5, 0.0, 0.0], [-4.0, 1.0, 3.0]]);
        for norm in [Norm::L1, Norm::L2, Norm::Max] {
            let z = Normalizer::new(norm).transform(&x);
            for row in z.iter_rows() {
                assert!((norm.of(row) - 1.0).abs() < 1e-12, "{norm:?}");
            }
        }
        let z = Normalizer::new(Norm::Max).transform(&x);
        assert_eq!(z.row(0), &[0.5, -1.0, 1.0]);
    }

    #[test]
    fn zero_rows_stay_zero() {
        let x = Matrix::zeros(2, 3);
        assert_eq!(Normalizer::default().transform(&x), x);
    }

    #[test]
    fn fit_is_trivial_and_width_independent() {
        let d = Dataset::new(Matrix::from_rows(&[[1.0, 1.0]]), vec![1usize]);
        let fitted = Normalizer::new(Norm::L1).fit(&d).unwrap();
        assert_eq!(fitted.norm(), Norm::L1);
        let z = fitted.transform(&Matrix::from_rows(&[[1.0, 1.0, 2.0]]));
        assert_eq!(z.row(0), &[0.25, 0.25, 0.5]);
    }

    #[test]
    fn l2_handles_values_whose_squares_overflow_or_vanish() {
        let x = Matrix::from_rows(&[[3e200, 4e200], [3e-200, 4e-200]]);
        let z = Normalizer::new(Norm::L2).transform(&x);
        for row in z.iter_rows() {
            assert!((row[0] - 0.6).abs() < 1e-12 && (row[1] - 0.8).abs() < 1e-12);
        }
    }
}
