//! Gradient boosting: shallow regression trees fitted one after another to the gradient
//! of the loss (Friedman, 2001).

use rubigo_core::metrics::mean_squared_error;
use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Fit, Matrix, ParamGuard, Predict, PredictProba, Result, Rng, ensure};

use crate::cart::{TreeConfig, normalise};
use crate::common::{argmax, check_records, check_regression, columns};
use crate::tree::grow_regressor;
use crate::{DecisionTreeRegressor, MaxFeatures};

/// Hyperparameters shared by both boosting models.
#[derive(Clone, Debug, PartialEq)]
struct BoostConfig {
    n_estimators: usize,
    learning_rate: f64,
    max_depth: usize,
    subsample: f64,
    min_samples_leaf: usize,
    seed: u64,
}

impl Default for BoostConfig {
    fn default() -> Self {
        Self {
            n_estimators: 100,
            learning_rate: 0.1,
            max_depth: 3,
            subsample: 1.0,
            min_samples_leaf: 1,
            seed: 0,
        }
    }
}

impl BoostConfig {
    fn check(&self) -> Result<()> {
        ensure!(self.n_estimators >= 1, "n_estimators must be at least 1");
        ensure!(
            self.learning_rate.is_finite() && self.learning_rate > 0.0,
            "learning_rate must be finite and > 0, got {}",
            self.learning_rate
        );
        ensure!(self.max_depth >= 1, "max_depth must be at least 1");
        ensure!(
            self.subsample.is_finite() && self.subsample > 0.0 && self.subsample <= 1.0,
            "subsample must be in (0, 1], got {}",
            self.subsample
        );
        ensure!(
            self.min_samples_leaf >= 1,
            "min_samples_leaf must be at least 1"
        );
        Ok(())
    }

    fn tree(&self) -> TreeConfig {
        TreeConfig {
            max_depth: Some(self.max_depth),
            min_samples_leaf: self.min_samples_leaf,
            ..TreeConfig::new(MaxFeatures::All)
        }
    }

    /// The records one stage is fitted on: all of them, or a random `subsample` share
    /// drawn without replacement (stochastic gradient boosting).
    fn draw(&self, n: usize, rng: &mut Rng) -> Vec<usize> {
        if self.subsample >= 1.0 {
            return (0..n).collect();
        }
        let m = ((self.subsample * n as f64).round() as usize).clamp(1, n);
        let mut samples = rng.sample_indices(n, m);
        samples.sort_unstable();
        samples
    }
}

/// Generates the setters for a params struct with a `boost` field.
macro_rules! boost_setters {
    () => {
        /// Number of boosting stages (at least 1).
        pub fn n_estimators(mut self, n_estimators: usize) -> Self {
            self.boost.n_estimators = n_estimators;
            self
        }

        /// Shrinkage applied to every tree's contribution (> 0). Smaller values need more
        /// stages but generalise better.
        pub fn learning_rate(mut self, learning_rate: f64) -> Self {
            self.boost.learning_rate = learning_rate;
            self
        }

        /// Depth of every tree (at least 1).
        pub fn max_depth(mut self, max_depth: usize) -> Self {
            self.boost.max_depth = max_depth;
            self
        }

        /// Share of the records, in `(0, 1]`, each stage is fitted on.
        pub fn subsample(mut self, subsample: f64) -> Self {
            self.boost.subsample = subsample;
            self
        }

        /// Every leaf keeps at least this many records (at least 1).
        pub fn min_samples_leaf(mut self, min_samples_leaf: usize) -> Self {
            self.boost.min_samples_leaf = min_samples_leaf;
            self
        }

        /// Seed for the subsampling (unused when `subsample` is 1).
        pub fn seed(mut self, seed: u64) -> Self {
            self.boost.seed = seed;
            self
        }
    };
}

/// Mean of the trees' normalised importances, normalised again.
fn mean_importances<'a>(
    trees: impl Iterator<Item = &'a DecisionTreeRegressor>,
    n_features: usize,
) -> Vec<f64> {
    let mut total = vec![0.0; n_features];
    for tree in trees {
        let importances = tree.feature_importances();
        total.iter_mut().zip(importances).for_each(|(t, v)| *t += v);
    }
    normalise(total)
}

/// Hyperparameters of a [`GradientBoostingRegressor`].
///
/// Defaults: 100 stages, learning rate 0.1, depth 3, subsample 1, `min_samples_leaf = 1`,
/// seed 0.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct GradientBoostingRegressorParams {
    boost: BoostConfig,
}

impl GradientBoostingRegressorParams {
    boost_setters!();
}

impl ParamGuard for GradientBoostingRegressorParams {
    fn check(&self) -> Result<()> {
        self.boost.check()
    }
}

impl Fit<f64> for GradientBoostingRegressorParams {
    type Object = GradientBoostingRegressor;

    fn fit(&self, dataset: &Dataset<f64>) -> Result<GradientBoostingRegressor> {
        self.check()?;
        check_regression(dataset)?;
        let (records, targets) = (dataset.records(), dataset.targets());
        let columns = columns(dataset);
        let config = self.boost.tree();
        let rate = self.boost.learning_rate;
        let mut rng = Rng::new(self.boost.seed);

        let init = targets.iter().sum::<f64>() / targets.len() as f64;
        let mut raw = vec![init; targets.len()];
        let mut trees = Vec::with_capacity(self.boost.n_estimators);
        let mut train_loss = Vec::with_capacity(self.boost.n_estimators);
        for _ in 0..self.boost.n_estimators {
            // The negative gradient of ½(y − F)² is the residual.
            let residuals: Vec<f64> = targets.iter().zip(&raw).map(|(y, f)| y - f).collect();
            let samples = self.boost.draw(targets.len(), &mut rng);
            let tree = grow_regressor(&columns, &residuals, &config, samples, &mut rng)?;
            for (f, row) in raw.iter_mut().zip(records.iter_rows()) {
                *f += rate * tree.predict_row(row);
            }
            train_loss.push(mean_squared_error(targets, &raw));
            trees.push(tree);
        }
        Ok(GradientBoostingRegressor {
            init,
            trees,
            learning_rate: rate,
            n_features: dataset.nfeatures(),
            train_loss,
        })
    }
}

/// A fitted gradient-boosting regressor (squared loss): the mean target plus the
/// shrunken sum of its trees.
///
/// ```
/// use rubigo_core::datasets::make_friedman1;
/// use rubigo_core::metrics::r2_score;
/// use rubigo_core::prelude::*;
/// use rubigo_trees::GradientBoostingRegressor;
///
/// let data = make_friedman1(300, 5, 0.0, 1);
/// let model = GradientBoostingRegressor::params().fit(&data)?;
/// assert!(r2_score(data.targets(), &model.predict(data.records())) > 0.9);
/// # Ok::<(), rubigo_core::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct GradientBoostingRegressor {
    init: f64,
    trees: Vec<DecisionTreeRegressor>,
    learning_rate: f64,
    n_features: usize,
    train_loss: Vec<f64>,
}

impl GradientBoostingRegressor {
    pub fn params() -> GradientBoostingRegressorParams {
        GradientBoostingRegressorParams::default()
    }

    /// The starting prediction: the mean training target.
    pub fn init(&self) -> f64 {
        self.init
    }

    /// The fitted trees, one per stage; each predicts a step before shrinkage.
    pub fn trees(&self) -> &[DecisionTreeRegressor] {
        &self.trees
    }

    pub fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Mean squared error on the whole training set after each stage.
    pub fn train_loss(&self) -> &[f64] {
        &self.train_loss
    }

    /// The trees' normalised variance-decrease importances, averaged and normalised.
    pub fn feature_importances(&self) -> Vec<f64> {
        mean_importances(self.trees.iter(), self.n_features)
    }
}

impl Predict<f64> for GradientBoostingRegressor {
    fn predict(&self, records: &Matrix) -> Vec<f64> {
        assert_features(records, self.n_features);
        records
            .iter_rows()
            .map(|row| {
                let steps: f64 = self.trees.iter().map(|t| t.predict_row(row)).sum();
                self.init + self.learning_rate * steps
            })
            .collect()
    }
}

/// Hyperparameters of a [`GradientBoostingClassifier`].
///
/// Defaults: 100 stages, learning rate 0.1, depth 3, subsample 1, `min_samples_leaf = 1`,
/// seed 0.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct GradientBoostingClassifierParams {
    boost: BoostConfig,
}

impl GradientBoostingClassifierParams {
    boost_setters!();
}

impl ParamGuard for GradientBoostingClassifierParams {
    fn check(&self) -> Result<()> {
        self.boost.check()
    }
}

/// Smallest probability used for logs, so empty classes and perfect fits stay finite.
const EPS: f64 = 1e-15;

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Class probabilities from raw scores: a sigmoid for one score, a softmax otherwise.
fn probabilities(raw: &[f64], out: &mut [f64]) {
    if let [score] = raw {
        let p = sigmoid(*score);
        out[0] = 1.0 - p;
        out[1] = p;
        return;
    }
    let max = raw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    out.iter_mut()
        .zip(raw)
        .for_each(|(o, r)| *o = (r - max).exp());
    let total: f64 = out.iter().sum();
    out.iter_mut().for_each(|o| *o /= total);
}

impl Fit<usize> for GradientBoostingClassifierParams {
    type Object = GradientBoostingClassifier;

    fn fit(&self, dataset: &Dataset<usize>) -> Result<GradientBoostingClassifier> {
        self.check()?;
        check_records(dataset)?;
        let n_classes = dataset.n_classes();
        ensure!(
            n_classes >= 2,
            "gradient boosting needs at least two classes, got {n_classes}"
        );
        let (records, targets) = (dataset.records(), dataset.targets());
        let n = targets.len();
        let columns = columns(dataset);
        let config = self.boost.tree();
        let rate = self.boost.learning_rate;
        let mut rng = Rng::new(self.boost.seed);

        // Binary problems need one score (the log-odds of class 1), others one per class.
        let outputs = if n_classes == 2 { 1 } else { n_classes };
        let priors: Vec<f64> = dataset
            .class_counts()
            .iter()
            .map(|&c| (c as f64 / n as f64).clamp(EPS, 1.0 - EPS))
            .collect();
        let init: Vec<f64> = if outputs == 1 {
            vec![(priors[1] / priors[0]).ln()]
        } else {
            priors.iter().map(|p| p.ln()).collect()
        };
        // In the multiclass Newton step scikit-learn scales by (K − 1)/K.
        let newton_scale = if outputs == 1 {
            1.0
        } else {
            (n_classes as f64 - 1.0) / n_classes as f64
        };

        let mut raw = Matrix::from_fn(n, outputs, |_, k| init[k]);
        let mut proba = Matrix::zeros(n, n_classes);
        let mut stages = Vec::with_capacity(self.boost.n_estimators);
        let mut train_loss = Vec::with_capacity(self.boost.n_estimators);
        let mut leaves = vec![0usize; n];
        for _ in 0..self.boost.n_estimators {
            for i in 0..n {
                probabilities(raw.row(i), proba.row_mut(i));
            }
            let samples = self.boost.draw(n, &mut rng);
            let mut stage = Vec::with_capacity(outputs);
            for k in 0..outputs {
                // Score k models class k, or class 1 in the binary case.
                let class = if outputs == 1 { 1 } else { k };
                let p = |i: usize| proba[(i, class)];
                let residuals: Vec<f64> = (0..n)
                    .map(|i| f64::from(u8::from(targets[i] == class)) - p(i))
                    .collect();
                let mut tree =
                    grow_regressor(&columns, &residuals, &config, samples.clone(), &mut rng)?;

                // Newton step per leaf: Σ residual / Σ p(1 − p) over its in-bag records.
                for (leaf, row) in leaves.iter_mut().zip(records.iter_rows()) {
                    *leaf = tree.tree().leaf(row);
                }
                let n_nodes = tree.n_nodes();
                let (mut numerator, mut denominator) = (vec![0.0; n_nodes], vec![0.0; n_nodes]);
                for &s in &samples {
                    numerator[leaves[s]] += residuals[s];
                    denominator[leaves[s]] += p(s) * (1.0 - p(s));
                }
                for node in 0..n_nodes {
                    if tree.tree().nodes()[node].split.is_none() {
                        let step = if denominator[node] < 1e-150 {
                            0.0
                        } else {
                            newton_scale * numerator[node] / denominator[node]
                        };
                        tree.tree_mut().set_value(node, step);
                    }
                }
                for (i, &leaf) in leaves.iter().enumerate() {
                    raw[(i, k)] += rate * tree.tree().value(leaf)[0];
                }
                stage.push(tree);
            }
            stages.push(stage);

            for i in 0..n {
                probabilities(raw.row(i), proba.row_mut(i));
            }
            let loss = (0..n)
                .map(|i| -proba[(i, targets[i])].max(EPS).ln())
                .sum::<f64>()
                / n as f64;
            train_loss.push(loss);
        }

        Ok(GradientBoostingClassifier {
            init,
            stages,
            learning_rate: rate,
            n_classes,
            n_features: dataset.nfeatures(),
            train_loss,
        })
    }
}

/// A fitted gradient-boosting classifier (log-loss).
///
/// Binary problems boost one score, the log-odds of class 1; with `K > 2` classes every
/// stage fits one tree per class and the scores go through a softmax. Leaf values are a
/// Newton step on the loss, as in Friedman (2001) and scikit-learn.
///
/// ```
/// use rubigo_core::datasets::make_moons;
/// use rubigo_core::metrics::accuracy;
/// use rubigo_core::prelude::*;
/// use rubigo_trees::GradientBoostingClassifier;
///
/// let data = make_moons(200, 0.15, 3);
/// let model = GradientBoostingClassifier::params().n_estimators(50).fit(&data)?;
/// assert!(accuracy(data.targets(), &model.predict(data.records())) > 0.95);
/// # Ok::<(), rubigo_core::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct GradientBoostingClassifier {
    init: Vec<f64>,
    stages: Vec<Vec<DecisionTreeRegressor>>,
    learning_rate: f64,
    n_classes: usize,
    n_features: usize,
    train_loss: Vec<f64>,
}

impl GradientBoostingClassifier {
    pub fn params() -> GradientBoostingClassifierParams {
        GradientBoostingClassifierParams::default()
    }

    /// The starting raw scores: the prior log-odds (binary) or log-priors (multiclass).
    pub fn init(&self) -> &[f64] {
        &self.init
    }

    /// The fitted trees: one entry per stage, holding one tree (binary) or one per class.
    pub fn stages(&self) -> &[Vec<DecisionTreeRegressor>] {
        &self.stages
    }

    pub fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Mean log-loss on the whole training set after each stage.
    pub fn train_loss(&self) -> &[f64] {
        &self.train_loss
    }

    /// The trees' normalised variance-decrease importances, averaged and normalised.
    pub fn feature_importances(&self) -> Vec<f64> {
        mean_importances(self.stages.iter().flatten(), self.n_features)
    }

    /// The raw scores before the sigmoid or softmax: one column for a binary problem
    /// (the log-odds of class 1), one per class otherwise.
    ///
    /// # Panics
    ///
    /// If `records` does not have the number of features the model was fitted on.
    pub fn decision_function(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.n_features);
        let outputs = self.init.len();
        let mut raw = Matrix::from_fn(records.rows(), outputs, |_, k| self.init[k]);
        for (r, row) in records.iter_rows().enumerate() {
            let scores = raw.row_mut(r);
            for stage in &self.stages {
                for (score, tree) in scores.iter_mut().zip(stage) {
                    *score += self.learning_rate * tree.predict_row(row);
                }
            }
        }
        raw
    }
}

impl PredictProba for GradientBoostingClassifier {
    fn predict_proba(&self, records: &Matrix) -> Matrix {
        let raw = self.decision_function(records);
        let mut proba = Matrix::zeros(records.rows(), self.n_classes);
        for (r, scores) in raw.iter_rows().enumerate() {
            probabilities(scores, proba.row_mut(r));
        }
        proba
    }
}

impl Predict<usize> for GradientBoostingClassifier {
    fn predict(&self, records: &Matrix) -> Vec<usize> {
        self.predict_proba(records)
            .iter_rows()
            .map(argmax)
            .collect()
    }
}
