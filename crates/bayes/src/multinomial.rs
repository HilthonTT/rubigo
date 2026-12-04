//! Multinomial naive Bayes for count features (word counts, histograms, …).

use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Fit, Matrix, ParamGuard, Predict, PredictProba, Result, ensure};

use crate::common::{
    argmax_rows, check_dataset, check_positive, check_priors, log_normalize, log_priors,
};

/// Hyperparameters of [`MultinomialNb`]; build with [`MultinomialNb::params`].
#[derive(Clone, Debug, PartialEq)]
pub struct MultinomialNbParams {
    alpha: f64,
    fit_prior: bool,
    priors: Option<Vec<f64>>,
}

impl Default for MultinomialNbParams {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            fit_prior: true,
            priors: None,
        }
    }
}

impl MultinomialNbParams {
    /// Additive (Laplace for 1, Lidstone below 1) smoothing of the feature counts
    /// (default `1.0`, must be finite and > 0).
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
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

impl ParamGuard for MultinomialNbParams {
    fn check(&self) -> Result<()> {
        check_positive("alpha", self.alpha)?;
        if let Some(priors) = &self.priors {
            check_priors(priors)?;
        }
        Ok(())
    }
}

impl Fit<usize> for MultinomialNbParams {
    type Object = MultinomialNb;

    fn fit(&self, dataset: &Dataset<usize>) -> Result<MultinomialNb> {
        self.check()?;
        let n_classes = check_dataset(dataset, self.priors.as_deref())?;
        ensure!(
            dataset.records().as_slice().iter().all(|&x| x >= 0.0),
            "multinomial naive Bayes needs counts ≥ 0, but the records contain negative values"
        );
        let (class_counts, feature_counts) = count_by_class(dataset, n_classes, |x| x);
        let features = dataset.nfeatures() as f64;
        let feature_log_prob = Matrix::from_fn(n_classes, dataset.nfeatures(), |c, j| {
            let total: f64 = feature_counts.row(c).iter().sum();
            ((feature_counts[(c, j)] + self.alpha) / (total + self.alpha * features)).ln()
        });
        Ok(MultinomialNb {
            class_log_prior: log_priors(&class_counts, self.priors.as_deref(), self.fit_prior),
            class_counts,
            feature_counts,
            feature_log_prob,
        })
    }
}

/// The number of records of each class, and the sum of `value(x)` over each class's
/// records for every feature (`n_classes × n_features`).
pub(crate) fn count_by_class(
    dataset: &Dataset<usize>,
    n_classes: usize,
    value: impl Fn(f64) -> f64,
) -> (Vec<usize>, Matrix) {
    let mut class_counts = vec![0; n_classes];
    let mut feature_counts = Matrix::zeros(n_classes, dataset.nfeatures());
    for (record, &class) in dataset.iter() {
        class_counts[class] += 1;
        for (sum, &x) in feature_counts.row_mut(class).iter_mut().zip(record) {
            *sum += value(x);
        }
    }
    (class_counts, feature_counts)
}

/// Multinomial naive Bayes: each class draws its feature counts from its own
/// multinomial distribution, estimated with additive smoothing.
///
/// Classes with no training records get probability 0.
#[derive(Clone, Debug, PartialEq)]
pub struct MultinomialNb {
    class_counts: Vec<usize>,
    class_log_prior: Vec<f64>,
    feature_counts: Matrix,
    feature_log_prob: Matrix,
}

impl MultinomialNb {
    pub fn params() -> MultinomialNbParams {
        MultinomialNbParams::default()
    }

    /// `ln P(class) + ln P(record | class)` (up to a per-record constant).
    pub fn joint_log_likelihood(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.n_features());
        Matrix::from_fn(records.rows(), self.n_classes(), |r, c| {
            let prior = self.class_log_prior[c];
            if prior == f64::NEG_INFINITY {
                return prior;
            }
            let x = records.row(r);
            prior
                + x.iter()
                    .zip(self.feature_log_prob.row(c))
                    .map(|(x, lp)| x * lp)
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

    /// Number of training records of each class.
    pub fn class_counts(&self) -> &[usize] {
        &self.class_counts
    }

    /// Natural log of each class prior (`-∞` for classes without training records).
    pub fn class_log_prior(&self) -> &[f64] {
        &self.class_log_prior
    }

    /// Row `c`, column `j`: total count of feature `j` over the records of class `c`.
    pub fn feature_counts(&self) -> &Matrix {
        &self.feature_counts
    }

    /// Row `c`, column `j`: smoothed `ln P(feature j | class c)`.
    pub fn feature_log_prob(&self) -> &Matrix {
        &self.feature_log_prob
    }
}

impl Predict<usize> for MultinomialNb {
    fn predict(&self, records: &Matrix) -> Vec<usize> {
        argmax_rows(&self.joint_log_likelihood(records), &self.class_log_prior)
    }
}

impl PredictProba for MultinomialNb {
    fn predict_proba(&self, records: &Matrix) -> Matrix {
        self.predict_log_proba(records).map(f64::exp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::metrics::accuracy;
    use rubigo_core::{Error, Rng};

    /// Two "documents" per class over a three-word vocabulary.
    fn docs() -> Dataset<usize> {
        let x = Matrix::from_rows(&[
            [3.0, 0.0, 1.0],
            [2.0, 1.0, 0.0],
            [0.0, 4.0, 1.0],
            [1.0, 3.0, 0.0],
        ]);
        Dataset::new(x, vec![0, 0, 1, 1])
    }

    #[test]
    fn known_smoothed_probabilities() {
        let model = MultinomialNb::params().fit(&docs()).unwrap();
        assert_eq!(
            model.feature_counts(),
            &Matrix::from_rows(&[[5.0, 1.0, 1.0], [1.0, 7.0, 1.0]])
        );
        // Class 0: (5 + 1) / (7 + 3) = 0.6.
        assert!((model.feature_log_prob()[(0, 0)] - 0.6f64.ln()).abs() < 1e-12);
        assert!((model.feature_log_prob()[(1, 1)] - (8.0f64 / 12.0).ln()).abs() < 1e-12);
        let proba = model.predict_proba(&Matrix::from_rows(&[[1.0, 0.0, 0.0]]));
        // Equal priors: P(0) = 0.6 / (0.6 + 2 / 12).
        assert!((proba[(0, 0)] - 0.6 / (0.6 + 2.0 / 12.0)).abs() < 1e-12);
        assert_eq!(
            model.predict(&Matrix::from_rows(&[[0.0, 2.0, 0.0]])),
            vec![1]
        );
    }

    #[test]
    fn lidstone_and_priors() {
        let lidstone = MultinomialNb::params().alpha(0.5).fit(&docs()).unwrap();
        assert!((lidstone.feature_log_prob()[(0, 0)] - (5.5f64 / 8.5).ln()).abs() < 1e-12);
        let unbalanced = Dataset::new(docs().records().clone(), vec![0, 0, 0, 1]);
        let fitted = MultinomialNb::params().fit(&unbalanced).unwrap();
        assert!((fitted.class_log_prior()[0] - 0.75f64.ln()).abs() < 1e-12);
        let uniform = MultinomialNb::params()
            .fit_prior(false)
            .fit(&unbalanced)
            .unwrap();
        assert_eq!(uniform.class_log_prior(), &[0.5f64.ln(); 2]);
        let fixed = MultinomialNb::params()
            .priors(Some(vec![0.1, 0.9]))
            .fit(&unbalanced)
            .unwrap();
        assert!((fixed.class_log_prior()[1] - 0.9f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn classifies_sampled_word_counts() {
        let mut rng = Rng::new(3);
        let topics = [[0.6, 0.3, 0.05, 0.05], [0.05, 0.05, 0.3, 0.6]];
        let mut rows = Vec::new();
        let mut targets = Vec::new();
        for i in 0..200 {
            let class = i % 2;
            let mut row = [0.0; 4];
            for _ in 0..20 {
                row[rng.weighted_index(&topics[class])] += 1.0;
            }
            rows.push(row);
            targets.push(class);
        }
        let data = Dataset::new(Matrix::from_rows(&rows), targets);
        let (train, test) = data.split(0.5);
        let model = MultinomialNb::params().fit(&train).unwrap();
        let acc = accuracy(test.targets(), &model.predict(test.records()));
        assert!(acc > 0.97, "accuracy {acc}");
    }

    #[test]
    fn absent_classes_get_zero_probability() {
        let data = docs().with_target_names(["a", "b", "c"]);
        let model = MultinomialNb::params().fit_prior(false).fit(&data).unwrap();
        assert_eq!(model.n_classes(), 3);
        let proba = model.predict_proba(&Matrix::from_rows(&[[0.0, 0.0, 9.0]]));
        assert_eq!(proba[(0, 2)], 0.0);
        assert!((proba[(0, 0)] + proba[(0, 1)] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn invalid_parameters_and_data() {
        let bad = |p: MultinomialNbParams, d: &Dataset<usize>| {
            matches!(p.fit(d), Err(Error::InvalidParameter(_)))
        };
        assert!(bad(MultinomialNb::params().alpha(0.0), &docs()));
        assert!(bad(MultinomialNb::params().alpha(f64::INFINITY), &docs()));
        assert!(bad(
            MultinomialNb::params().priors(Some(vec![0.6])),
            &docs()
        ));
        let negative = Dataset::new(Matrix::from_rows(&[[1.0, -1.0]]), vec![0]);
        assert!(bad(MultinomialNb::params(), &negative));
        let nan = Dataset::new(Matrix::from_rows(&[[1.0, f64::NAN]]), vec![0]);
        assert!(bad(MultinomialNb::params(), &nan));
        let empty = Dataset::new(Matrix::zeros(0, 3), Vec::new());
        assert!(matches!(
            MultinomialNb::params().fit(&empty),
            Err(Error::EmptyDataset)
        ));
    }

    #[test]
    #[should_panic(expected = "fitted on 3 features")]
    fn wrong_feature_count_panics() {
        let model = MultinomialNb::params().fit(&docs()).unwrap();
        model.predict_proba(&Matrix::zeros(2, 2));
    }
}
