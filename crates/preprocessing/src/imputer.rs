//! Filling in missing values.

use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Error, Fit, Matrix, ParamGuard, Result, Transformer, ensure};

use crate::scalers::percentile;

/// The value a [`SimpleImputer`] puts in place of a missing one, per column.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Strategy {
    /// The mean of the column's present values.
    #[default]
    Mean,
    /// The median of the column's present values.
    Median,
    /// The most frequent present value (the smallest one on ties).
    MostFrequent,
    /// This value, in every column.
    Constant(f64),
}

/// Hyperparameters of a [`SimpleImputer`]; build with [`SimpleImputer::params`].
#[derive(Clone, Debug, Default)]
pub struct SimpleImputerParams {
    strategy: Strategy,
}

impl SimpleImputerParams {
    /// How to compute the fill value (default [`Strategy::Mean`]).
    pub fn strategy(mut self, strategy: Strategy) -> Self {
        self.strategy = strategy;
        self
    }
}

impl ParamGuard for SimpleImputerParams {
    fn check(&self) -> Result<()> {
        if let Strategy::Constant(value) = self.strategy {
            ensure!(
                value.is_finite(),
                "the fill value must be finite, got {value}"
            );
        }
        Ok(())
    }
}

/// Replaces missing values, encoded as NaN, by a per-column statistic.
///
/// This is the only transformer of the crate that accepts NaN in its input, both when
/// fitting (missing values are skipped when computing the statistics) and when
/// transforming. Infinite values are still rejected at fit time. Put it first in a
/// [`Pipeline`](rubigo_core::Pipeline) so the later steps see complete data.
///
/// ```
/// use rubigo_core::prelude::*;
/// use rubigo_preprocessing::{SimpleImputer, Strategy};
///
/// let x = Matrix::from_rows(&[[1.0, f64::NAN], [f64::NAN, 4.0], [3.0, 8.0]]);
/// let imputer = SimpleImputer::params().strategy(Strategy::Median).fit(&Dataset::from(x.clone()))?;
/// assert_eq!(imputer.statistics(), &[2.0, 6.0]);
/// assert_eq!(imputer.transform(&x), Matrix::from_rows(&[[1.0, 6.0], [2.0, 4.0], [3.0, 8.0]]));
/// # Ok::<(), rubigo_core::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct SimpleImputer {
    statistics: Vec<f64>,
}

impl SimpleImputer {
    /// Default hyperparameters: fill with the column mean.
    pub fn params() -> SimpleImputerParams {
        SimpleImputerParams::default()
    }

    /// The fill value of every column.
    pub fn statistics(&self) -> &[f64] {
        &self.statistics
    }

    pub fn n_features(&self) -> usize {
        self.statistics.len()
    }
}

/// The most frequent value of `sorted`, the smallest one on ties.
fn mode(sorted: &[f64]) -> f64 {
    let (mut best, mut best_count) = (sorted[0], 0);
    for run in sorted.chunk_by(|a, b| a == b) {
        if run.len() > best_count {
            (best, best_count) = (run[0], run.len());
        }
    }
    best
}

impl<T> Fit<T> for SimpleImputerParams {
    type Object = SimpleImputer;

    /// # Errors
    ///
    /// A non-finite constant, an empty dataset, infinite values, or (for the statistical
    /// strategies) a column with no values present at all.
    fn fit(&self, dataset: &Dataset<T>) -> Result<SimpleImputer> {
        self.check()?;
        dataset.ensure_samples(1)?;
        let records = dataset.records();
        if records.as_slice().iter().any(|v| v.is_infinite()) {
            return Err(Error::invalid_parameter(
                "the records contain infinite values",
            ));
        }
        let mut statistics = Vec::with_capacity(records.cols());
        for c in 0..records.cols() {
            if let Strategy::Constant(value) = self.strategy {
                statistics.push(value);
                continue;
            }
            let mut present: Vec<f64> = records
                .column(c)
                .into_iter()
                .filter(|v| !v.is_nan())
                .collect();
            if present.is_empty() {
                return Err(Error::invalid_parameter(format!(
                    "column {c} has no values to compute a {:?} from",
                    self.strategy
                )));
            }
            present.sort_by(f64::total_cmp);
            statistics.push(match self.strategy {
                Strategy::Mean => present.iter().sum::<f64>() / present.len() as f64,
                Strategy::Median => percentile(&present, 50.0),
                Strategy::MostFrequent => mode(&present),
                Strategy::Constant(_) => unreachable!("handled above"),
            });
        }
        Ok(SimpleImputer { statistics })
    }
}

impl Transformer for SimpleImputer {
    /// Replaces every NaN by its column's fill value; other values are left alone.
    ///
    /// # Panics
    ///
    /// If `records` does not have the number of features the imputer was fitted on.
    fn transform(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.n_features());
        let mut out = records.clone();
        for r in 0..out.rows() {
            for (value, fill) in out.row_mut(r).iter_mut().zip(&self.statistics) {
                if value.is_nan() {
                    *value = *fill;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAN: f64 = f64::NAN;

    fn data() -> Matrix {
        Matrix::from_rows(&[
            [1.0, NAN, 7.0],
            [NAN, 2.0, 7.0],
            [4.0, 2.0, NAN],
            [4.0, 5.0, 1.0],
        ])
    }

    fn statistics(strategy: Strategy) -> Vec<f64> {
        SimpleImputer::params()
            .strategy(strategy)
            .fit(&Dataset::from(data()))
            .unwrap()
            .statistics()
            .to_vec()
    }

    #[test]
    fn each_strategy() {
        assert_eq!(statistics(Strategy::Mean), [3.0, 3.0, 5.0]);
        assert_eq!(statistics(Strategy::Median), [4.0, 2.0, 7.0]);
        assert_eq!(statistics(Strategy::MostFrequent), [4.0, 2.0, 7.0]);
        assert_eq!(statistics(Strategy::Constant(-1.0)), [-1.0, -1.0, -1.0]);
    }

    #[test]
    fn most_frequent_breaks_ties_with_the_smallest() {
        assert_eq!(mode(&[1.0, 2.0, 2.0, 3.0, 3.0]), 2.0);
        assert_eq!(mode(&[5.0]), 5.0);
    }

    #[test]
    fn transform_fills_only_missing_values() {
        let imputer = SimpleImputer::params().fit(&Dataset::from(data())).unwrap();
        let z = imputer.transform(&data());
        assert!(z.is_finite());
        assert_eq!(z.row(0), &[1.0, 3.0, 7.0]);
        assert_eq!(z.row(3), &[4.0, 5.0, 1.0]);
        let new = imputer.transform(&Matrix::from_rows(&[[NAN, NAN, 0.5]]));
        assert_eq!(new.row(0), &[3.0, 3.0, 0.5]);
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let all_missing = Dataset::from(Matrix::from_rows(&[[1.0, NAN], [2.0, NAN]]));
        assert!(SimpleImputer::params().fit(&all_missing).is_err());
        let constant = SimpleImputer::params().strategy(Strategy::Constant(0.0));
        assert_eq!(
            constant.fit(&all_missing).unwrap().statistics(),
            &[0.0, 0.0]
        );
        let bad = SimpleImputer::params().strategy(Strategy::Constant(NAN));
        assert!(bad.fit(&all_missing).is_err());
        let inf = Dataset::from(Matrix::from_rows(&[[f64::INFINITY]]));
        assert!(SimpleImputer::params().fit(&inf).is_err());
        assert!(
            SimpleImputer::params()
                .fit(&Dataset::from(Matrix::zeros(0, 1)))
                .is_err()
        );
    }

    #[test]
    #[should_panic(expected = "fitted on 3 features")]
    fn transform_checks_the_width() {
        let imputer = SimpleImputer::params().fit(&Dataset::from(data())).unwrap();
        imputer.transform(&Matrix::zeros(1, 1));
    }
}
