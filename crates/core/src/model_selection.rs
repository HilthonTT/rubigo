//! Cross-validation and hyperparameter search.

use crate::dataset::Dataset;
use crate::error::{Error, Result};
use crate::traits::Fit;

/// The scores of a k-fold cross-validation, one per fold.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossValidation {
    pub scores: Vec<f64>,
}

impl CrossValidation {
    pub fn mean(&self) -> f64 {
        if self.scores.is_empty() {
            return 0.0;
        }
        self.scores.iter().sum::<f64>() / self.scores.len() as f64
    }

    /// Sample standard deviation of the fold scores.
    pub fn std(&self) -> f64 {
        let n = self.scores.len();
        if n < 2 {
            return 0.0;
        }
        let m = self.mean();
        (self.scores.iter().map(|s| (s - m) * (s - m)).sum::<f64>() / (n - 1) as f64).sqrt()
    }
}

/// Fits `params` on `k − 1` folds and scores it on the remaining one, `k` times.
///
/// The dataset is not shuffled: shuffle it first if its records are ordered, or use
/// [`stratified_cross_validate`] if they are ordered by class. `score` receives the fitted model and the validation fold.
pub fn cross_validate<T, P>(
    params: &P,
    dataset: &Dataset<T>,
    k: usize,
    score: impl Fn(&P::Object, &Dataset<T>) -> f64,
) -> Result<CrossValidation>
where
    T: Clone,
    P: Fit<T>,
{
    check_folds(k, dataset.nsamples())?;
    score_folds(params, &dataset.fold(k), score)
}

/// Like [`cross_validate`], but for classification with [stratified
/// folds](Dataset::stratified_fold): every fold has the class shares of the whole dataset,
/// so rare classes are neither missing from a training part nor from a validation part
/// (given at least `k` records each), and records sorted by class need no shuffling.
pub fn stratified_cross_validate<P>(
    params: &P,
    dataset: &Dataset<usize>,
    k: usize,
    score: impl Fn(&P::Object, &Dataset<usize>) -> f64,
) -> Result<CrossValidation>
where
    P: Fit<usize>,
{
    check_folds(k, dataset.nsamples())?;
    score_folds(params, &dataset.stratified_fold(k), score)
}

fn check_folds(k: usize, n: usize) -> Result<()> {
    if k < 2 || k > n {
        return Err(Error::invalid_parameter(format!(
            "k-fold needs 2 ≤ k ≤ {n} (the number of records), got {k}"
        )));
    }
    Ok(())
}

fn score_folds<T, P: Fit<T>>(
    params: &P,
    folds: &[(Dataset<T>, Dataset<T>)],
    score: impl Fn(&P::Object, &Dataset<T>) -> f64,
) -> Result<CrossValidation> {
    let scores = folds
        .iter()
        .map(|(train, valid)| params.fit(train).map(|model| score(&model, valid)))
        .collect::<Result<Vec<_>>>()?;
    Ok(CrossValidation { scores })
}

/// Cross-validates every candidate and returns them with their results, best first
/// (highest mean score). Candidates whose mean score is NaN come last.
pub fn grid_search<T, P>(
    candidates: Vec<P>,
    dataset: &Dataset<T>,
    k: usize,
    score: impl Fn(&P::Object, &Dataset<T>) -> f64,
) -> Result<Vec<(P, CrossValidation)>>
where
    T: Clone,
    P: Fit<T>,
{
    let mut results = candidates
        .into_iter()
        .map(|p| cross_validate(&p, dataset, k, &score).map(|cv| (p, cv)))
        .collect::<Result<Vec<_>>>()?;
    results.sort_by(|a, b| {
        let (a, b) = (a.1.mean(), b.1.mean());
        // `total_cmp` alone would rank NaN above every number.
        a.is_nan().cmp(&b.is_nan()).then(b.total_cmp(&a))
    });
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::Matrix;
    use crate::traits::Predict;

    /// Predicts the most common class seen during fitting.
    struct Majority;
    struct MajorityModel(usize);

    impl Fit<usize> for Majority {
        type Object = MajorityModel;
        fn fit(&self, d: &Dataset<usize>) -> Result<MajorityModel> {
            let counts = d.class_counts();
            let best = (0..counts.len())
                .max_by_key(|&c| counts[c])
                .ok_or(Error::EmptyDataset)?;
            Ok(MajorityModel(best))
        }
    }

    impl Predict<usize> for MajorityModel {
        fn predict(&self, x: &Matrix) -> Vec<usize> {
            vec![self.0; x.rows()]
        }
    }

    #[test]
    fn cross_validates_a_baseline() {
        let d = Dataset::new(
            Matrix::zeros(12, 1),
            vec![0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1],
        );
        let cv = cross_validate(&Majority, &d, 4, |m, v| {
            crate::metrics::accuracy(v.targets(), &m.predict(v.records()))
        })
        .unwrap();
        assert_eq!(cv.scores.len(), 4);
        assert!((cv.mean() - 2.0 / 3.0).abs() < 1e-12);
        assert!(cross_validate(&Majority, &d, 1, |_, _| 0.0).is_err());
    }

    /// Always predicts the class it is given.
    struct Always(usize);

    impl Fit<usize> for Always {
        type Object = MajorityModel;
        fn fit(&self, _: &Dataset<usize>) -> Result<MajorityModel> {
            Ok(MajorityModel(self.0))
        }
    }

    #[test]
    fn grid_search_ranks_nan_scores_last() {
        let d = Dataset::new(Matrix::zeros(4, 1), vec![0; 4]);
        let ranked = grid_search(vec![Always(0), Always(1), Always(2)], &d, 2, |m, _| {
            if m.0 == 0 { f64::NAN } else { m.0 as f64 }
        })
        .unwrap();
        let order: Vec<usize> = ranked.iter().map(|(p, _)| p.0).collect();
        assert_eq!(order, [2, 1, 0]);
    }
}
