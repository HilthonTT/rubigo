//! Gaussian naive Bayes for continuous features.

use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Error, Fit, Matrix, ParamGuard, Predict, PredictProba, Result, ensure};

use crate::common::{
    argmax_rows, check_dataset, check_finite, check_priors, log_normalize, log_priors,
};

/// Hyperparameters of [`GaussianNb`]; build with [`GaussianNb::params`].
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianNbParams {
    var_smoothing: f64,
    priors: Option<Vec<f64>>,
}

impl Default for GaussianNbParams {
    fn default() -> Self {
        Self {
            var_smoothing: 1e-9,
            priors: None,
        }
    }
}

impl GaussianNbParams {
    /// Share of the largest feature variance added to every variance for numerical
    /// stability (default `1e-9`, must be finite and ≥ 0).
    pub fn var_smoothing(mut self, var_smoothing: f64) -> Self {
        self.var_smoothing = var_smoothing;
        self
    }

    /// Fixed class priors instead of the class frequencies (default: `None`).
    /// They must be ≥ 0 and sum to 1; there may be more than the dataset's classes.
    pub fn priors(mut self, priors: Option<Vec<f64>>) -> Self {
        self.priors = priors;
        self
    }
}

impl ParamGuard for GaussianNbParams {
    fn check(&self) -> Result<()> {
        ensure!(
            self.var_smoothing.is_finite() && self.var_smoothing >= 0.0,
            "var_smoothing must be finite and ≥ 0, got {}",
            self.var_smoothing
        );
        if let Some(priors) = &self.priors {
            check_priors(priors)?;
        }
        Ok(())
    }
}

impl Fit<usize> for GaussianNbParams {
    type Object = GaussianNb;

    fn fit(&self, dataset: &Dataset<usize>) -> Result<GaussianNb> {
        self.check()?;
        let n_classes = check_dataset(dataset, self.priors.as_deref())?;
        let mut model = GaussianNb::empty(self, n_classes, dataset.nfeatures());
        model.absorb(dataset);
        Ok(model)
    }
}

/// Count, mean and (population) variance of a set of records, mergeable across batches.
#[derive(Clone, Debug, PartialEq)]
struct Moments {
    count: usize,
    mean: Vec<f64>,
    var: Vec<f64>,
}

impl Moments {
    fn empty(features: usize) -> Self {
        Self {
            count: 0,
            mean: vec![0.0; features],
            var: vec![0.0; features],
        }
    }

    fn of(records: &Matrix) -> Self {
        Self {
            count: records.rows(),
            mean: records.column_means(),
            var: records.column_variances(0),
        }
    }

    /// Combines two sets of moments exactly (Chan, Golub & LeVeque's pairwise update).
    fn merge(&mut self, other: &Moments) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = other.clone();
            return;
        }
        let (na, nb) = (self.count as f64, other.count as f64);
        let n = na + nb;
        for j in 0..self.mean.len() {
            let delta = other.mean[j] - self.mean[j];
            let m2 = self.var[j] * na + other.var[j] * nb + delta * delta * na * nb / n;
            self.mean[j] += delta * nb / n;
            self.var[j] = m2 / n;
        }
        self.count += other.count;
    }
}

/// Gaussian naive Bayes: each feature is normally distributed within each class,
/// independently of the others.
///
/// Every variance gets `epsilon = var_smoothing × (largest feature variance)` added, as
/// in scikit-learn, so constant features do not divide by zero. Classes with no training
/// records get probability 0. [`GaussianNb::update`] learns from more data without
/// revisiting the old: fitting on `a` then updating with `b` equals fitting on both.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianNb {
    var_smoothing: f64,
    priors: Option<Vec<f64>>,
    classes: Vec<Moments>,
    overall: Moments,
    epsilon: f64,
    means: Matrix,
    variances: Matrix,
    class_log_prior: Vec<f64>,
    /// `−½ Σⱼ ln(2π σ²_cj)` per class.
    log_norm: Vec<f64>,
}

impl GaussianNb {
    pub fn params() -> GaussianNbParams {
        GaussianNbParams::default()
    }

    fn empty(params: &GaussianNbParams, n_classes: usize, features: usize) -> Self {
        Self {
            var_smoothing: params.var_smoothing,
            priors: params.priors.clone(),
            classes: vec![Moments::empty(features); n_classes],
            overall: Moments::empty(features),
            epsilon: 0.0,
            means: Matrix::zeros(n_classes, features),
            variances: Matrix::zeros(n_classes, features),
            class_log_prior: vec![f64::NEG_INFINITY; n_classes],
            log_norm: vec![0.0; n_classes],
        }
    }

    /// Updates the model with more records (incremental, "partial fit" learning).
    ///
    /// The records must have the fitted number of features and every label must be one
    /// of the fitted classes (pass priors or target names at fit time to reserve classes
    /// that only appear later).
    pub fn update(&mut self, dataset: &Dataset<usize>) -> Result<()> {
        dataset.ensure_samples(1)?;
        if dataset.nfeatures() != self.n_features() {
            return Err(Error::shape(format!(
                "the model was fitted on {} features but the records have {}",
                self.n_features(),
                dataset.nfeatures()
            )));
        }
        check_finite(dataset.records())?;
        if let Some(&label) = dataset.targets().iter().find(|&&t| t >= self.n_classes()) {
            return Err(Error::shape(format!(
                "label {label} is not one of the {} fitted classes",
                self.n_classes()
            )));
        }
        self.absorb(dataset);
        Ok(())
    }

    /// Merges a validated dataset into the moments and recomputes the derived values.
    fn absorb(&mut self, dataset: &Dataset<usize>) {
        let records = dataset.records();
        for (class, moments) in self.classes.iter_mut().enumerate() {
            let members: Vec<usize> = (0..dataset.nsamples())
                .filter(|&i| dataset.targets()[i] == class)
                .collect();
            if !members.is_empty() {
                moments.merge(&Moments::of(&records.select_rows(&members)));
            }
        }
        self.overall.merge(&Moments::of(records));
        self.refresh();
    }

    fn refresh(&mut self) {
        let largest = self.overall.var.iter().copied().fold(0.0, f64::max);
        // The floor only matters when every feature is constant: it turns 0/0 into a
        // finite score for exact matches and −∞ otherwise, never NaN.
        self.epsilon = (self.var_smoothing * largest).max(f64::MIN_POSITIVE);
        let features = self.n_features();
        for (c, m) in self.classes.iter().enumerate() {
            self.means.row_mut(c).copy_from_slice(&m.mean);
            for j in 0..features {
                self.variances[(c, j)] = m.var[j] + self.epsilon;
            }
            self.log_norm[c] = -0.5
                * self
                    .variances
                    .row(c)
                    .iter()
                    .map(|v| (2.0 * std::f64::consts::PI * v).ln())
                    .sum::<f64>();
        }
        let counts = self.class_counts();
        self.class_log_prior = log_priors(&counts, self.priors.as_deref(), true);
    }

    /// `ln P(class) + ln P(record | class)` for every record and class.
    pub fn joint_log_likelihood(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.n_features());
        Matrix::from_fn(records.rows(), self.n_classes(), |r, c| {
            let prior = self.class_log_prior[c];
            if prior == f64::NEG_INFINITY {
                return prior;
            }
            let x = records.row(r);
            let quad: f64 = x
                .iter()
                .zip(self.means.row(c))
                .zip(self.variances.row(c))
                .map(|((x, m), v)| (x - m) * (x - m) / v)
                .sum();
            prior + self.log_norm[c] - 0.5 * quad
        })
    }

    /// Log class probabilities, computed stably with log-sum-exp.
    pub fn predict_log_proba(&self, records: &Matrix) -> Matrix {
        log_normalize(self.joint_log_likelihood(records), &self.class_log_prior)
    }

    pub fn n_classes(&self) -> usize {
        self.classes.len()
    }

    pub fn n_features(&self) -> usize {
        self.overall.mean.len()
    }

    /// Number of training records of each class.
    pub fn class_counts(&self) -> Vec<usize> {
        self.classes.iter().map(|m| m.count).collect()
    }

    /// Natural log of each class prior (`-∞` for classes without training records).
    pub fn class_log_prior(&self) -> &[f64] {
        &self.class_log_prior
    }

    /// Per-class feature means: row `c`, column `j` is the mean of feature `j` in class `c`.
    pub fn means(&self) -> &Matrix {
        &self.means
    }

    /// Per-class feature variances, including the smoothing `epsilon`.
    pub fn variances(&self) -> &Matrix {
        &self.variances
    }

    /// The value added to every variance.
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }
}

impl Predict<usize> for GaussianNb {
    fn predict(&self, records: &Matrix) -> Vec<usize> {
        argmax_rows(&self.joint_log_likelihood(records), &self.class_log_prior)
    }
}

impl PredictProba for GaussianNb {
    fn predict_proba(&self, records: &Matrix) -> Matrix {
        self.predict_log_proba(records).map(f64::exp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::datasets::make_blobs;
    use rubigo_core::metrics::accuracy;

    fn toy() -> Dataset<usize> {
        let x = Matrix::from_rows(&[[1.0, 2.0], [3.0, 4.0], [10.0, 0.0], [14.0, 2.0]]);
        Dataset::new(x, vec![0, 0, 1, 1])
    }

    #[test]
    fn known_means_variances_and_priors() {
        let model = GaussianNb::params().fit(&toy()).unwrap();
        assert_eq!(
            model.means(),
            &Matrix::from_rows(&[[2.0, 3.0], [12.0, 1.0]])
        );
        // Largest overall variance is feature 0: mean 7, var (36+16+9+49)/4 = 27.5.
        let eps = 27.5e-9;
        assert!((model.epsilon() - eps).abs() < 1e-18);
        assert!((model.variances()[(0, 0)] - (1.0 + eps)).abs() < 1e-15);
        assert!((model.variances()[(1, 0)] - (4.0 + eps)).abs() < 1e-15);
        assert_eq!(model.class_log_prior(), &[0.5f64.ln(); 2]);
        assert_eq!(model.class_counts(), vec![2, 2]);
    }

    #[test]
    fn probabilities_match_a_hand_computation() {
        let model = GaussianNb::params().var_smoothing(0.0).fit(&toy()).unwrap();
        let x = [5.0, 3.0];
        let density = |m: &[f64], v: &[f64]| -> f64 {
            x.iter()
                .zip(m)
                .zip(v)
                .map(|((x, m), v)| {
                    (-(x - m) * (x - m) / (2.0 * v)).exp() / (2.0 * std::f64::consts::PI * v).sqrt()
                })
                .product()
        };
        let p0 = density(&[2.0, 3.0], &[1.0, 1.0]);
        let p1 = density(&[12.0, 1.0], &[4.0, 1.0]);
        let proba = model.predict_proba(&Matrix::from_rows(&[x]));
        assert!((proba[(0, 0)] - p0 / (p0 + p1)).abs() < 1e-9);
        assert!((proba[(0, 0)] + proba[(0, 1)] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn separates_blobs() {
        let data = make_blobs(300, 3, 4, 1.0, 11);
        let (train, test) = data.split(0.7);
        let model = GaussianNb::params().fit(&train).unwrap();
        let acc = accuracy(test.targets(), &model.predict(test.records()));
        assert!(acc > 0.97, "accuracy {acc}");
        let proba = model.predict_proba(test.records());
        for row in proba.iter_rows() {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn update_equals_fitting_everything() {
        let data = make_blobs(120, 3, 3, 2.0, 5);
        let (a, b) = data.split(0.4);
        let full = GaussianNb::params().fit(&data).unwrap();
        let mut incremental = GaussianNb::params().fit(&a).unwrap();
        incremental.update(&b).unwrap();
        assert_eq!(incremental.class_counts(), full.class_counts());
        for (x, y) in incremental
            .means()
            .as_slice()
            .iter()
            .zip(full.means().as_slice())
        {
            assert!((x - y).abs() < 1e-10);
        }
        for (x, y) in incremental
            .variances()
            .as_slice()
            .iter()
            .zip(full.variances().as_slice())
        {
            assert!((x - y).abs() < 1e-10);
        }
        assert_eq!(
            incremental.predict(data.records()),
            full.predict(data.records())
        );
    }

    #[test]
    fn update_rejects_bad_batches() {
        let mut model = GaussianNb::params().fit(&toy()).unwrap();
        let wide = Dataset::new(Matrix::zeros(1, 3), vec![0]);
        assert!(matches!(model.update(&wide), Err(Error::Shape(_))));
        let new_class = Dataset::new(Matrix::zeros(1, 2), vec![2]);
        assert!(matches!(model.update(&new_class), Err(Error::Shape(_))));
        let nan = Dataset::new(Matrix::filled(1, 2, f64::NAN), vec![0]);
        assert!(model.update(&nan).is_err());
    }

    #[test]
    fn priors_shift_the_decision_and_reserve_classes() {
        let midpoint = Matrix::from_rows(&[[7.0, 2.0]]);
        let even = GaussianNb::params().fit(&toy()).unwrap();
        let skewed = GaussianNb::params()
            .priors(Some(vec![0.999, 0.001, 0.0]))
            .fit(&toy())
            .unwrap();
        assert_eq!(skewed.n_classes(), 3);
        assert!(skewed.predict_proba(&midpoint)[(0, 0)] > even.predict_proba(&midpoint)[(0, 0)]);
        assert_eq!(skewed.predict_proba(&midpoint)[(0, 2)], 0.0);
        let mut later = skewed.clone();
        later
            .update(&Dataset::new(Matrix::from_rows(&[[50.0, 50.0]]), vec![2]))
            .unwrap();
        assert_eq!(later.class_counts(), vec![2, 2, 1]);
    }

    #[test]
    fn absent_classes_are_never_predicted() {
        let data = toy().with_target_names(["a", "b", "c"]);
        let model = GaussianNb::params().fit(&data).unwrap();
        assert_eq!(model.n_classes(), 3);
        let proba = model.predict_proba(&Matrix::from_rows(&[[0.0, 0.0], [100.0, 100.0]]));
        assert_eq!((proba[(0, 2)], proba[(1, 2)]), (0.0, 0.0));
    }

    #[test]
    fn constant_data_does_not_produce_nan() {
        let data = Dataset::new(Matrix::filled(4, 2, 3.0), vec![0, 0, 1, 1]);
        let model = GaussianNb::params().fit(&data).unwrap();
        let proba = model.predict_proba(&Matrix::from_rows(&[[3.0, 3.0], [9.0, 9.0]]));
        assert!(proba.is_finite());
        assert!((proba[(0, 0)] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn absent_classes_stay_impossible_when_every_likelihood_vanishes() {
        // Constant features leave only the floor epsilon as variance, so a record off the
        // constant has likelihood 0 under every class. Class 0 has no records and must
        // still be neither predicted nor given probability.
        let data = Dataset::new(Matrix::filled(4, 2, 3.0), vec![1, 1, 2, 2]);
        let model = GaussianNb::params().fit(&data).unwrap();
        let far = Matrix::from_rows(&[[9.0, 9.0]]);
        assert_eq!(model.predict(&far), vec![1]);
        let proba = model.predict_proba(&far);
        assert_eq!(proba[(0, 0)], 0.0);
        assert!((proba[(0, 1)] - 0.5).abs() < 1e-12);
        assert!((proba[(0, 2)] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn invalid_parameters_and_data() {
        let bad = |p: GaussianNbParams| matches!(p.fit(&toy()), Err(Error::InvalidParameter(_)));
        assert!(bad(GaussianNb::params().var_smoothing(-1.0)));
        assert!(bad(GaussianNb::params().var_smoothing(f64::NAN)));
        assert!(bad(GaussianNb::params().priors(Some(vec![0.2, 0.2]))));
        assert!(matches!(
            GaussianNb::params().priors(Some(vec![1.0])).fit(&toy()),
            Err(Error::Shape(_))
        ));
        let empty = Dataset::new(Matrix::zeros(0, 2), Vec::new());
        assert!(matches!(
            GaussianNb::params().fit(&empty),
            Err(Error::EmptyDataset)
        ));
        let inf = Dataset::new(Matrix::filled(2, 1, f64::INFINITY), vec![0, 1]);
        assert!(GaussianNb::params().fit(&inf).is_err());
    }

    #[test]
    #[should_panic(expected = "fitted on 2 features")]
    fn wrong_feature_count_panics() {
        let model = GaussianNb::params().fit(&toy()).unwrap();
        model.predict(&Matrix::zeros(1, 3));
    }
}
