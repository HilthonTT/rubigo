//! AdaBoost: weak classifiers fitted one after another, each concentrating on the records
//! the previous ones got wrong (Freund & Schapire, 1997; SAMME for several classes: Zhu et
//! al., 2009).

use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Fit, Matrix, ParamGuard, Predict, PredictProba, Result, Rng, ensure};

use crate::cart::{TreeConfig, normalise};
use crate::common::{argmax, check_records, columns};
use crate::tree::grow_classifier;
use crate::{DecisionTreeClassifier, MaxFeatures, SplitCriterion};

/// Floor of a tree's error rate, which bounds the weight of a perfect tree's vote.
const MIN_ERROR: f64 = 1e-10;

/// Hyperparameters of an [`AdaBoostClassifier`].
///
/// Defaults: 50 trees, learning rate 1, depth 1 (decision stumps), `min_samples_leaf = 1`.
#[derive(Clone, Debug, PartialEq)]
pub struct AdaBoostClassifierParams {
    n_estimators: usize,
    learning_rate: f64,
    max_depth: usize,
    min_samples_leaf: usize,
}

impl Default for AdaBoostClassifierParams {
    fn default() -> Self {
        Self {
            n_estimators: 50,
            learning_rate: 1.0,
            max_depth: 1,
            min_samples_leaf: 1,
        }
    }
}

impl AdaBoostClassifierParams {
    /// Maximum number of trees (at least 1); boosting stops early once a tree makes no
    /// mistakes or does no better than chance.
    pub fn n_estimators(mut self, n_estimators: usize) -> Self {
        self.n_estimators = n_estimators;
        self
    }

    /// Shrinks every tree's vote, and with it how fast the record weights change (> 0).
    pub fn learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Depth of every tree (at least 1). Several classes often need more than a stump.
    pub fn max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Every leaf keeps at least this many records (at least 1).
    pub fn min_samples_leaf(mut self, min_samples_leaf: usize) -> Self {
        self.min_samples_leaf = min_samples_leaf;
        self
    }
}

impl ParamGuard for AdaBoostClassifierParams {
    fn check(&self) -> Result<()> {
        ensure!(self.n_estimators >= 1, "n_estimators must be at least 1");
        ensure!(
            self.learning_rate.is_finite() && self.learning_rate > 0.0,
            "learning_rate must be finite and > 0, got {}",
            self.learning_rate
        );
        ensure!(self.max_depth >= 1, "max_depth must be at least 1");
        ensure!(
            self.min_samples_leaf >= 1,
            "min_samples_leaf must be at least 1"
        );
        Ok(())
    }
}

impl Fit<usize> for AdaBoostClassifierParams {
    type Object = AdaBoostClassifier;

    fn fit(&self, dataset: &Dataset<usize>) -> Result<AdaBoostClassifier> {
        self.check()?;
        check_records(dataset)?;
        let (records, targets) = (dataset.records(), dataset.targets());
        let (n, n_classes) = (targets.len(), dataset.n_classes());
        // Chance level depends on the classes that occur, not on those merely named.
        let present = dataset.class_counts().iter().filter(|&&c| c > 0).count();
        let chance_error = 1.0 - 1.0 / present as f64;
        let columns = columns(dataset);
        let config = TreeConfig {
            max_depth: Some(self.max_depth),
            min_samples_leaf: self.min_samples_leaf,
            ..TreeConfig::new(MaxFeatures::All)
        };
        // Trees that look at every feature draw nothing from the generator.
        let mut rng = Rng::new(0);

        // The weights always have mean 1, so they sum to n.
        let mut weights = vec![1.0; n];
        let (mut trees, mut votes, mut errors) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..self.n_estimators {
            let tree = grow_classifier(
                &columns,
                targets,
                Some(&weights),
                n_classes,
                SplitCriterion::Gini,
                &config,
                (0..n).collect(),
                &mut rng,
            )?;
            let wrong: Vec<bool> = records
                .iter_rows()
                .zip(targets)
                .map(|(row, &t)| argmax(tree.proba_row(row)) != t)
                .collect();
            let missed = weights.iter().zip(&wrong).filter(|(_, w)| **w);
            let error = missed.map(|(w, _)| w).sum::<f64>() / n as f64;
            if error >= chance_error && error > 0.0 {
                if trees.is_empty() {
                    // Nothing to boost, but one tree is still a model.
                    (trees, votes, errors) = (vec![tree], vec![1.0], vec![error]);
                }
                break;
            }
            // SAMME: ln((1 − e)/e) + ln(K − 1), positive for any tree better than chance.
            let e = error.max(MIN_ERROR);
            let vote =
                self.learning_rate * (((1.0 - e) / e).ln() + (present.max(2) as f64 - 1.0).ln());
            trees.push(tree);
            votes.push(vote);
            errors.push(error);
            if error == 0.0 {
                break;
            }
            // Raise the missed records by e^vote, as lowering the others by e^−vote: the
            // same after normalising, and it cannot overflow.
            for (w, &missed) in weights.iter_mut().zip(&wrong) {
                if !missed {
                    *w *= (-vote).exp();
                }
            }
            let scale = n as f64 / weights.iter().sum::<f64>();
            weights.iter_mut().for_each(|w| *w *= scale);
        }
        Ok(AdaBoostClassifier {
            trees,
            votes,
            errors,
            n_classes,
            n_features: dataset.nfeatures(),
        })
    }
}

/// A fitted AdaBoost classifier: a weighted vote of shallow trees.
///
/// ```
/// use rubigo_core::datasets::make_circles;
/// use rubigo_core::metrics::accuracy;
/// use rubigo_core::prelude::*;
/// use rubigo_trees::AdaBoostClassifier;
///
/// // No single stump can separate a ring from its centre, but fifty together can.
/// let data = make_circles(300, 0.4, 0.05, 1);
/// let model = AdaBoostClassifier::params().fit(&data)?;
/// assert!(accuracy(data.targets(), &model.predict(data.records())) > 0.95);
/// # Ok::<(), rubigo_core::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct AdaBoostClassifier {
    trees: Vec<DecisionTreeClassifier>,
    votes: Vec<f64>,
    errors: Vec<f64>,
    n_classes: usize,
    n_features: usize,
}

impl AdaBoostClassifier {
    pub fn params() -> AdaBoostClassifierParams {
        AdaBoostClassifierParams::default()
    }

    /// The fitted trees, which can be fewer than `n_estimators`.
    pub fn trees(&self) -> &[DecisionTreeClassifier] {
        &self.trees
    }

    /// The weight of each tree's vote.
    pub fn estimator_weights(&self) -> &[f64] {
        &self.votes
    }

    /// Each tree's error rate on the weighted training records it was fitted on.
    pub fn estimator_errors(&self) -> &[f64] {
        &self.errors
    }

    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// The trees' normalised importances, averaged with the weights of their votes.
    pub fn feature_importances(&self) -> Vec<f64> {
        let mut total = vec![0.0; self.n_features];
        for (tree, vote) in self.trees.iter().zip(&self.votes) {
            let importances = tree.feature_importances();
            total
                .iter_mut()
                .zip(importances)
                .for_each(|(t, v)| *t += vote * v);
        }
        normalise(total)
    }
}

impl PredictProba for AdaBoostClassifier {
    /// Each class's share of the weighted votes. A confidence that ranks records well,
    /// but not a calibrated probability.
    fn predict_proba(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.n_features);
        let total: f64 = self.votes.iter().sum();
        let mut proba = Matrix::zeros(records.rows(), self.n_classes);
        for (r, row) in records.iter_rows().enumerate() {
            let out = proba.row_mut(r);
            for (tree, vote) in self.trees.iter().zip(&self.votes) {
                out[argmax(tree.proba_row(row))] += vote / total;
            }
        }
        proba
    }
}

impl Predict<usize> for AdaBoostClassifier {
    fn predict(&self, records: &Matrix) -> Vec<usize> {
        self.predict_proba(records)
            .iter_rows()
            .map(argmax)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::datasets::{make_blobs, make_moons};
    use rubigo_core::metrics::accuracy;

    fn score(model: &AdaBoostClassifier, data: &Dataset<usize>) -> f64 {
        accuracy(data.targets(), &model.predict(data.records()))
    }

    #[test]
    fn the_first_rounds_match_a_hand_calculation() {
        // Labels 0 0 1 1 0: the best stump (x <= 1.5) misses only the last record.
        let x = Matrix::from_rows(&[[0.0], [1.0], [2.0], [3.0], [4.0]]);
        let data = Dataset::new(x, vec![0, 0, 1, 1, 0]);
        let model = AdaBoostClassifier::params()
            .n_estimators(3)
            .fit(&data)
            .unwrap();
        assert!((model.estimator_errors()[0] - 0.2).abs() < 1e-12);
        assert!((model.estimator_weights()[0] - 4f64.ln()).abs() < 1e-12);
        // The missed record now weighs as much as the other four together (1/2 to 1/8
        // each), so the second stump gets it right at the price of two others.
        assert!((model.estimator_errors()[1] - 0.25).abs() < 1e-12);
        assert!((model.estimator_weights()[1] - 3f64.ln()).abs() < 1e-12);
        assert_eq!(score(&model, &data), 1.0);
    }

    #[test]
    fn boosting_beats_a_single_stump_on_new_records() {
        let (train, test) = make_moons(600, 0.2, 5).train_test_split(0.3, &mut Rng::new(1));
        let stump = AdaBoostClassifier::params().n_estimators(1);
        let stump = score(&stump.fit(&train).unwrap(), &test);
        let boosted = score(&AdaBoostClassifier::params().fit(&train).unwrap(), &test);
        assert!(boosted > stump + 0.05, "{boosted} vs {stump}");
        assert!(boosted > 0.9);
    }

    #[test]
    fn several_classes_and_probabilities() {
        let data = make_blobs(300, 4, 3, 1.0, 2);
        let model = AdaBoostClassifier::params()
            .max_depth(2)
            .fit(&data)
            .unwrap();
        assert!(score(&model, &data) > 0.95);
        for row in model.predict_proba(data.records()).iter_rows() {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        }
        assert!((model.feature_importances().iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn stops_at_a_perfect_or_a_useless_tree() {
        let x = Matrix::from_rows(&[[0.0], [1.0]]);
        let model = AdaBoostClassifier::params()
            .fit(&Dataset::new(x.clone(), vec![0, 1]))
            .unwrap();
        assert_eq!(model.trees().len(), 1);
        assert_eq!(model.predict(&x), [0, 1]);

        // Constant features: no tree can do better than chance.
        let x = Matrix::zeros(4, 1);
        let data = Dataset::new(x.clone(), vec![0, 1, 0, 1]);
        let model = AdaBoostClassifier::params().fit(&data).unwrap();
        assert_eq!(model.trees().len(), 1);
        assert_eq!(model.predict(&x), [0; 4]);

        // A single class.
        let data = Dataset::new(x.clone(), vec![1; 4]);
        let model = AdaBoostClassifier::params().fit(&data).unwrap();
        assert_eq!(model.predict(&x), [1; 4]);
    }

    #[test]
    fn rejects_bad_hyperparameters() {
        let data = make_moons(20, 0.1, 1);
        for params in [
            AdaBoostClassifier::params().n_estimators(0),
            AdaBoostClassifier::params().learning_rate(0.0),
            AdaBoostClassifier::params().max_depth(0),
            AdaBoostClassifier::params().min_samples_leaf(0),
        ] {
            assert!(params.fit(&data).is_err());
        }
    }
}
