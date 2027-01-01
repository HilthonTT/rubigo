//! Bernoulli naive Bayes for binary (present / absent) features.

use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Fit, Matrix, ParamGuard, Predict, PredictProba, Result, ensure};

use crate::common::{
    argmax_rows, check_dataset, check_positive, check_priors, log_normalize, log_priors,
};
use crate::multinomial::count_by_class;

/// Hyperparameters of [`BernoulliNb`]; build with [`BernoulliNb::params`].
#[derive(Clone, Debug, PartialEq)]
pub struct BernoulliNbParams {
    alpha: f64,
    binarize: Option<f64>,
    fit_prior: bool,
    priors: Option<Vec<f64>>,
}

impl Default for BernoulliNbParams {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            binarize: Some(0.0),
            fit_prior: true,
            priors: None,
        }
    }
}

impl BernoulliNbParams {
    /// Additive smoothing of the per-class feature frequencies (default `1.0`, must be
    /// finite and > 0).
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Values strictly above this threshold count as 1, the rest as 0 (default
    /// `Some(0.0)`). With `None` the records must already be 0 or 1.
    pub fn binarize(mut self, threshold: Option<f64>) -> Self {
        self.binarize = threshold;
        self
    }

    /// Learn class priors from the class frequencies (default `true`); uniform otherwise.
    pub fn fit_prior(mut self, fit_prior: bool) -> Self {
        self.fit_prior = fit_prior;
        self
    }

    /// Fixed class priors, overriding `fit_prior` (default `None`). They must be ≥ 0 and
    /// sum to 1; there may be more than the dataset's classes.
    pub fn priors(mut self, priors: Option<Vec<f64>>) -> Self {
        self.priors = priors;
        self
    }
}

impl ParamGuard for BernoulliNbParams {
    fn check(&self) -> Result<()> {
        check_positive("alpha", self.alpha)?;
        if let Some(t) = self.binarize {
            ensure!(
                t.is_finite(),
                "the binarize threshold must be finite, got {t}"
            );
        }
        if let Some(priors) = &self.priors {
            check_priors(priors)?;
        }
        Ok(())
    }
}

impl Fit<usize> for BernoulliNbParams {
    type Object = BernoulliNb;

    fn fit(&self, dataset: &Dataset<usize>) -> Result<BernoulliNb> {
        self.check()?;
        let n_classes = check_dataset(dataset, self.priors.as_deref())?;
        if self.binarize.is_none() {
            ensure!(
                is_binary(dataset.records()),
                "without a binarize threshold the records must be 0 or 1"
            );
        }
        let threshold = self.binarize;
        let (class_counts, feature_counts) =
            count_by_class(dataset, n_classes, |x| binary(x, threshold));
        let (alpha, features) = (self.alpha, dataset.nfeatures());
        let probability =
            |c: usize, count: f64| ((count + alpha) / (class_counts[c] as f64 + 2.0 * alpha)).ln();
        let feature_log_prob = Matrix::from_fn(n_classes, features, |c, j| {
            probability(c, feature_counts[(c, j)])
        });
        let feature_log_neg_prob = Matrix::from_fn(n_classes, features, |c, j| {
            probability(c, class_counts[c] as f64 - feature_counts[(c, j)])
        });
        Ok(BernoulliNb {
            binarize: threshold,
            class_log_prior: log_priors(&class_counts, self.priors.as_deref(), self.fit_prior),
            class_counts,
            feature_counts,
            feature_log_prob,
            feature_log_neg_prob,
        })
    }
}

fn is_binary(records: &Matrix) -> bool {
    records.as_slice().iter().all(|&x| x == 0.0 || x == 1.0)
}

fn binary(x: f64, threshold: Option<f64>) -> f64 {
    match threshold {
        Some(t) => f64::from(u8::from(x > t)),
        None => x,
    }
}

/// Bernoulli naive Bayes: every feature is an independent coin flip within each class.
///
/// Unlike [`crate::MultinomialNb`], absent features count as evidence too. Classes with
/// no training records get probability 0.
#[derive(Clone, Debug, PartialEq)]
pub struct BernoulliNb {
    binarize: Option<f64>,
    class_counts: Vec<usize>,
    class_log_prior: Vec<f64>,
    feature_counts: Matrix,
    feature_log_prob: Matrix,
    /// `ln(1 − P(feature | class))`, kept separately for precision.
    feature_log_neg_prob: Matrix,
}

impl BernoulliNb {
    pub fn params() -> BernoulliNbParams {
        BernoulliNbParams::default()
    }

    /// `ln P(class) + ln P(record | class)` for every record and class; records are
    /// binarized with the fitted threshold first.
    ///
    /// # Panics
    ///
    /// If `records` has the wrong number of features or, for a model fitted without a
    /// binarize threshold, a value other than 0 and 1. So do the predictions.
    pub fn joint_log_likelihood(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.n_features());
        assert!(
            self.binarize.is_some() || is_binary(records),
            "without a binarize threshold the records must be 0 or 1"
        );
        Matrix::from_fn(records.rows(), self.n_classes(), |r, c| {
            let prior = self.class_log_prior[c];
            if prior == f64::NEG_INFINITY {
                return prior;
            }
            let terms = records
                .row(r)
                .iter()
                .zip(self.feature_log_prob.row(c))
                .zip(self.feature_log_neg_prob.row(c));
            prior
                + terms
                    .map(|((&x, lp), ln)| {
                        let x = binary(x, self.binarize);
                        x * lp + (1.0 - x) * ln
                    })
                    .sum::<f64>()
        })
    }

    /// Log class probabilities, computed stably with log-sum-exp.
    pub fn predict_log_proba(&self, records: &Matrix) -> Matrix {
        log_normalize(self.joint_log_likelihood(records), &self.class_log_prior)
    }

    pub fn n_classes(&self) -> usize {
        self.class_counts.len()
    }

    pub fn n_features(&self) -> usize {
        self.feature_log_prob.cols()
    }

    /// The binarize threshold the model was fitted with.
    pub fn binarize(&self) -> Option<f64> {
        self.binarize
    }

    /// Number of training records of each class.
    pub fn class_counts(&self) -> &[usize] {
        &self.class_counts
    }

    /// Natural log of each class prior (`-∞` for classes without training records).
    pub fn class_log_prior(&self) -> &[f64] {
        &self.class_log_prior
    }

    /// Row `c`, column `j`: how many records of class `c` have feature `j` set.
    pub fn feature_counts(&self) -> &Matrix {
        &self.feature_counts
    }

    /// Row `c`, column `j`: smoothed `ln P(feature j = 1 | class c)`.
    pub fn feature_log_prob(&self) -> &Matrix {
        &self.feature_log_prob
    }
}

impl Predict<usize> for BernoulliNb {
    fn predict(&self, records: &Matrix) -> Vec<usize> {
        argmax_rows(&self.joint_log_likelihood(records), &self.class_log_prior)
    }
}

impl PredictProba for BernoulliNb {
    fn predict_proba(&self, records: &Matrix) -> Matrix {
        self.predict_log_proba(records).map(f64::exp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::metrics::accuracy;
    use rubigo_core::{Error, Rng};

    fn toy() -> Dataset<usize> {
        let x = Matrix::from_rows(&[[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 1.0]]);
        Dataset::new(x, vec![0, 0, 1, 1])
    }

    #[test]
    fn known_probabilities() {
        let model = BernoulliNb::params().fit(&toy()).unwrap();
        // Class 0: feature 0 set in 2 of 2 records → (2 + 1) / (2 + 2) = 0.75.
        assert!((model.feature_log_prob()[(0, 0)] - 0.75f64.ln()).abs() < 1e-12);
        assert!((model.feature_log_prob()[(1, 0)] - 0.25f64.ln()).abs() < 1e-12);
        assert!((model.feature_log_prob()[(0, 1)] - 0.5f64.ln()).abs() < 1e-12);
        // x = [1, 0]: class 0 → 0.75 · 0.5, class 1 → 0.25 · 0.25.
        let proba = model.predict_proba(&Matrix::from_rows(&[[1.0, 0.0]]));
        let (a, b) = (0.75 * 0.5, 0.25 * 0.25);
        assert!((proba[(0, 0)] - a / (a + b)).abs() < 1e-12);
    }

    #[test]
    fn absent_features_are_evidence() {
        // Multinomial NB would ignore the zeros; Bernoulli NB must not.
        let model = BernoulliNb::params().fit(&toy()).unwrap();
        assert_eq!(model.predict(&Matrix::from_rows(&[[0.0, 0.0]])), vec![1]);
    }

    #[test]
    fn binarize_threshold() {
        let x = Matrix::from_rows(&[[5.0, 0.2], [4.0, 0.1], [0.3, 6.0], [0.1, 7.0]]);
        let data = Dataset::new(x, vec![0, 0, 1, 1]);
        let model = BernoulliNb::params()
            .binarize(Some(1.0))
            .fit(&data)
            .unwrap();
        assert_eq!(
            model.feature_counts(),
            &Matrix::from_rows(&[[2.0, 0.0], [0.0, 2.0]])
        );
        assert_eq!(model.binarize(), Some(1.0));
        assert_eq!(
            model.predict(&Matrix::from_rows(&[[3.0, 0.9], [0.9, 3.0]])),
            vec![0, 1]
        );
        // Without a threshold, non-binary records are rejected.
        assert!(matches!(
            BernoulliNb::params().binarize(None).fit(&data),
            Err(Error::InvalidParameter(_))
        ));
        assert!(BernoulliNb::params().binarize(None).fit(&toy()).is_ok());
    }

    #[test]
    fn classifies_sampled_binary_features() {
        let mut rng = Rng::new(8);
        let rates = [[0.8, 0.7, 0.2, 0.1, 0.5], [0.2, 0.3, 0.8, 0.9, 0.5]];
        let mut rows = Vec::new();
        let mut targets = Vec::new();
        for i in 0..400 {
            let class = i % 2;
            let row: Vec<f64> = rates[class]
                .iter()
                .map(|&p| f64::from(u8::from(rng.bernoulli(p))))
                .collect();
            rows.push(row);
            targets.push(class);
        }
        let data = Dataset::new(Matrix::from_rows(&rows), targets);
        let (train, test) = data.split(0.5);
        let model = BernoulliNb::params().fit(&train).unwrap();
        let acc = accuracy(test.targets(), &model.predict(test.records()));
        assert!(acc > 0.85, "accuracy {acc}");
    }

    #[test]
    fn absent_classes_and_priors() {
        let model = BernoulliNb::params()
            .priors(Some(vec![0.2, 0.3, 0.5]))
            .fit(&toy())
            .unwrap();
        assert_eq!(model.n_classes(), 3);
        assert_eq!(model.class_log_prior()[2], f64::NEG_INFINITY);
        assert!((model.class_log_prior()[1] - 0.3f64.ln()).abs() < 1e-12);
        let proba = model.predict_proba(&Matrix::from_rows(&[[1.0, 1.0]]));
        assert_eq!(proba[(0, 2)], 0.0);
        let uniform = BernoulliNb::params().fit_prior(false).fit(&toy()).unwrap();
        assert_eq!(uniform.class_log_prior(), &[0.5f64.ln(); 2]);
    }

    #[test]
    fn invalid_parameters() {
        let bad = |p: BernoulliNbParams| matches!(p.fit(&toy()), Err(Error::InvalidParameter(_)));
        assert!(bad(BernoulliNb::params().alpha(-1.0)));
        assert!(bad(BernoulliNb::params().binarize(Some(f64::NAN))));
        assert!(bad(BernoulliNb::params().priors(Some(vec![-0.5, 1.5]))));
        let nan = Dataset::new(Matrix::from_rows(&[[f64::NAN]]), vec![0]);
        assert!(BernoulliNb::params().fit(&nan).is_err());
    }

    #[test]
    #[should_panic(expected = "fitted on 2 features")]
    fn wrong_feature_count_panics() {
        let model = BernoulliNb::params().fit(&toy()).unwrap();
        model.predict(&Matrix::zeros(1, 1));
    }

    #[test]
    #[should_panic(expected = "must be 0 or 1")]
    fn predicting_non_binary_records_without_a_threshold_panics() {
        let x = Matrix::from_rows(&[[0.0, 1.0], [1.0, 0.0]]);
        let model = BernoulliNb::params()
            .binarize(None)
            .fit(&Dataset::new(x, vec![0, 1]))
            .unwrap();
        model.predict(&Matrix::from_rows(&[[50.0, -3.0]]));
    }
}
