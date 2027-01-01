//! Random forests: bagged decision trees with random feature subsets at every split.

use rubigo_core::metrics::{accuracy, r2_score};
use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Fit, Matrix, ParamGuard, Predict, PredictProba, Result, Rng, ensure};

use crate::cart::{TreeConfig, normalise, tree_config_setters};
use crate::common::{argmax, check_records, check_regression, columns, parallel_map, thread_count};
use crate::tree::{grow_classifier, grow_regressor};
use crate::{DecisionTreeClassifier, DecisionTreeRegressor, MaxFeatures, SplitCriterion, Splitter};

/// Settings common to both forests.
#[derive(Clone, Debug, PartialEq)]
struct ForestConfig {
    n_trees: usize,
    bootstrap: bool,
    seed: u64,
    threads: Option<usize>,
}

impl ForestConfig {
    fn check(&self) -> Result<()> {
        ensure!(self.n_trees >= 1, "n_trees must be at least 1");
        ensure!(
            self.threads != Some(0),
            "threads must be at least 1 (or None for every core)"
        );
        Ok(())
    }

    /// Grows `n_trees` models in parallel; each gets its records (a bootstrap sample or
    /// all of them) and its own generator, and is returned with its out-of-bag records.
    fn grow<M: Send>(
        &self,
        n_samples: usize,
        grow_one: impl Fn(Vec<usize>, &mut Rng) -> Result<M> + Sync,
    ) -> Result<Vec<(M, Vec<usize>)>> {
        let threads = thread_count(self.threads);
        parallel_map(self.n_trees, threads, self.seed, |_, mut rng| {
            if !self.bootstrap {
                return Ok((grow_one((0..n_samples).collect(), &mut rng)?, Vec::new()));
            }
            let samples: Vec<usize> = (0..n_samples).map(|_| rng.below(n_samples)).collect();
            let mut in_bag = vec![false; n_samples];
            samples.iter().for_each(|&s| in_bag[s] = true);
            let out_of_bag = (0..n_samples).filter(|&s| !in_bag[s]).collect();
            Ok((grow_one(samples, &mut rng)?, out_of_bag))
        })
        .into_iter()
        .collect()
    }
}

/// Generates the forest-level setters for a params struct with a `forest` field.
macro_rules! forest_setters {
    () => {
        /// Number of trees (at least 1).
        pub fn n_trees(mut self, n_trees: usize) -> Self {
            self.forest.n_trees = n_trees;
            self
        }

        /// Whether each tree sees a bootstrap sample (drawn with replacement) instead of
        /// every record. Needed for the out-of-bag score.
        pub fn bootstrap(mut self, bootstrap: bool) -> Self {
            self.forest.bootstrap = bootstrap;
            self
        }

        /// Seed for the bootstrap samples and feature subsets.
        pub fn seed(mut self, seed: u64) -> Self {
            self.forest.seed = seed;
            self
        }

        /// Number of threads (`None`: every core). The forest is the same for any value.
        pub fn threads(mut self, threads: Option<usize>) -> Self {
            self.forest.threads = threads;
            self
        }
    };
}

impl Default for ForestConfig {
    fn default() -> Self {
        Self {
            n_trees: 100,
            bootstrap: true,
            seed: 0,
            threads: None,
        }
    }
}

/// Mean of the trees' normalised importances, normalised again.
fn mean_importances(per_tree: impl Iterator<Item = Vec<f64>>, n_features: usize) -> Vec<f64> {
    let mut total = vec![0.0; n_features];
    for importances in per_tree {
        total.iter_mut().zip(importances).for_each(|(t, v)| *t += v);
    }
    normalise(total)
}

/// Hyperparameters of a [`RandomForestClassifier`].
///
/// Defaults: 100 trees, bootstrap on, Gini, `max_features = Sqrt`, unlimited depth,
/// `min_samples_split = 2`, `min_samples_leaf = 1`, `min_impurity_decrease = 0`, seed 0,
/// every core.
#[derive(Clone, Debug, PartialEq)]
pub struct RandomForestClassifierParams {
    forest: ForestConfig,
    criterion: SplitCriterion,
    tree: TreeConfig,
}

impl Default for RandomForestClassifierParams {
    fn default() -> Self {
        Self {
            forest: ForestConfig::default(),
            criterion: SplitCriterion::Gini,
            tree: TreeConfig::new(MaxFeatures::Sqrt),
        }
    }
}

impl RandomForestClassifierParams {
    forest_setters!();
    tree_config_setters!();

    /// The impurity measure the trees' splits minimise.
    pub fn criterion(mut self, criterion: SplitCriterion) -> Self {
        self.criterion = criterion;
        self
    }
}

impl ParamGuard for RandomForestClassifierParams {
    fn check(&self) -> Result<()> {
        self.forest.check()?;
        self.tree.check()
    }
}

impl Fit<usize> for RandomForestClassifierParams {
    type Object = RandomForestClassifier;

    fn fit(&self, dataset: &Dataset<usize>) -> Result<RandomForestClassifier> {
        self.check()?;
        check_records(dataset)?;
        let columns = columns(dataset);
        let n_classes = dataset.n_classes();
        let grown = self.forest.grow(dataset.nsamples(), |samples, rng| {
            grow_classifier(
                &columns,
                dataset.targets(),
                None,
                n_classes,
                self.criterion,
                &self.tree,
                samples,
                rng,
            )
        })?;

        // Out-of-bag votes: every record, scored by the trees that did not see it.
        let records = dataset.records();
        let mut votes = Matrix::zeros(dataset.nsamples(), n_classes);
        let mut voted = vec![false; dataset.nsamples()];
        for (tree, out_of_bag) in &grown {
            for &s in out_of_bag {
                let proba = tree.proba_row(records.row(s));
                votes
                    .row_mut(s)
                    .iter_mut()
                    .zip(proba)
                    .for_each(|(v, p)| *v += p);
                voted[s] = true;
            }
        }
        let scored: Vec<usize> = (0..dataset.nsamples()).filter(|&s| voted[s]).collect();
        let oob_score = (!scored.is_empty()).then(|| {
            let actual: Vec<usize> = scored.iter().map(|&s| dataset.targets()[s]).collect();
            let predicted: Vec<usize> = scored.iter().map(|&s| argmax(votes.row(s))).collect();
            accuracy(&actual, &predicted)
        });

        Ok(RandomForestClassifier {
            trees: grown.into_iter().map(|(tree, _)| tree).collect(),
            n_classes,
            n_features: dataset.nfeatures(),
            oob_score,
        })
    }
}

/// A fitted random-forest classifier: predicts the class with the highest mean leaf
/// probability over its trees.
///
/// ```
/// use rubigo_core::datasets::make_moons;
/// use rubigo_core::metrics::accuracy;
/// use rubigo_core::prelude::*;
/// use rubigo_trees::RandomForestClassifier;
///
/// let data = make_moons(200, 0.2, 1);
/// let forest = RandomForestClassifier::params().n_trees(20).seed(7).fit(&data)?;
/// assert!(accuracy(data.targets(), &forest.predict(data.records())) > 0.95);
/// assert!(forest.oob_score().unwrap() > 0.85);
/// # Ok::<(), rubigo_core::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct RandomForestClassifier {
    trees: Vec<DecisionTreeClassifier>,
    n_classes: usize,
    n_features: usize,
    oob_score: Option<f64>,
}

impl RandomForestClassifier {
    pub fn params() -> RandomForestClassifierParams {
        RandomForestClassifierParams::default()
    }

    /// Hyperparameters for extremely randomised trees ("Extra Trees"): a forest with
    /// [`Splitter::Random`] thresholds, each tree grown on every record (no bootstrap, so
    /// no out-of-bag score). Usually about as accurate as a random forest and faster to fit.
    ///
    /// ```
    /// use rubigo_core::datasets::make_moons;
    /// use rubigo_core::metrics::accuracy;
    /// use rubigo_core::prelude::*;
    /// use rubigo_trees::RandomForestClassifier;
    ///
    /// let data = make_moons(200, 0.2, 1);
    /// let model = RandomForestClassifier::extra_trees().n_trees(30).fit(&data)?;
    /// assert!(accuracy(data.targets(), &model.predict(data.records())) > 0.95);
    /// # Ok::<(), rubigo_core::Error>(())
    /// ```
    pub fn extra_trees() -> RandomForestClassifierParams {
        Self::params().bootstrap(false).splitter(Splitter::Random)
    }

    pub fn trees(&self) -> &[DecisionTreeClassifier] {
        &self.trees
    }

    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Accuracy of each training record predicted by only the trees that did not see it
    /// (records every tree saw are skipped). `None` without bootstrap.
    pub fn oob_score(&self) -> Option<f64> {
        self.oob_score
    }

    /// The trees' normalised impurity-decrease importances, averaged and normalised.
    pub fn feature_importances(&self) -> Vec<f64> {
        mean_importances(
            self.trees
                .iter()
                .map(DecisionTreeClassifier::feature_importances),
            self.n_features,
        )
    }
}

impl PredictProba for RandomForestClassifier {
    fn predict_proba(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.n_features);
        let mut proba = Matrix::zeros(records.rows(), self.n_classes);
        let scale = 1.0 / self.trees.len() as f64;
        for (r, row) in records.iter_rows().enumerate() {
            let out = proba.row_mut(r);
            for tree in &self.trees {
                out.iter_mut()
                    .zip(tree.proba_row(row))
                    .for_each(|(o, p)| *o += p * scale);
            }
        }
        proba
    }
}

impl Predict<usize> for RandomForestClassifier {
    fn predict(&self, records: &Matrix) -> Vec<usize> {
        let proba = self.predict_proba(records);
        proba.iter_rows().map(argmax).collect()
    }
}

/// Hyperparameters of a [`RandomForestRegressor`].
///
/// Defaults: 100 trees, bootstrap on, `max_features = All`, unlimited depth,
/// `min_samples_split = 2`, `min_samples_leaf = 1`, `min_impurity_decrease = 0`, seed 0,
/// every core.
#[derive(Clone, Debug, PartialEq)]
pub struct RandomForestRegressorParams {
    forest: ForestConfig,
    tree: TreeConfig,
}

impl Default for RandomForestRegressorParams {
    fn default() -> Self {
        Self {
            forest: ForestConfig::default(),
            tree: TreeConfig::new(MaxFeatures::All),
        }
    }
}

impl RandomForestRegressorParams {
    forest_setters!();
    tree_config_setters!();
}

impl ParamGuard for RandomForestRegressorParams {
    fn check(&self) -> Result<()> {
        self.forest.check()?;
        self.tree.check()
    }
}

impl Fit<f64> for RandomForestRegressorParams {
    type Object = RandomForestRegressor;

    fn fit(&self, dataset: &Dataset<f64>) -> Result<RandomForestRegressor> {
        self.check()?;
        check_regression(dataset)?;
        let columns = columns(dataset);
        let grown = self.forest.grow(dataset.nsamples(), |samples, rng| {
            grow_regressor(&columns, dataset.targets(), &self.tree, samples, rng)
        })?;

        let records = dataset.records();
        let mut sums = vec![0.0; dataset.nsamples()];
        let mut counts = vec![0usize; dataset.nsamples()];
        for (tree, out_of_bag) in &grown {
            for &s in out_of_bag {
                sums[s] += tree.predict_row(records.row(s));
                counts[s] += 1;
            }
        }
        let scored: Vec<usize> = (0..dataset.nsamples()).filter(|&s| counts[s] > 0).collect();
        let oob_score = (!scored.is_empty()).then(|| {
            let actual: Vec<f64> = scored.iter().map(|&s| dataset.targets()[s]).collect();
            let predicted: Vec<f64> = scored.iter().map(|&s| sums[s] / counts[s] as f64).collect();
            r2_score(&actual, &predicted)
        });

        Ok(RandomForestRegressor {
            trees: grown.into_iter().map(|(tree, _)| tree).collect(),
            n_features: dataset.nfeatures(),
            oob_score,
        })
    }
}

/// A fitted random-forest regressor: predicts the mean of its trees' predictions.
///
/// ```
/// use rubigo_core::datasets::make_friedman1;
/// use rubigo_core::prelude::*;
/// use rubigo_trees::RandomForestRegressor;
///
/// let data = make_friedman1(300, 6, 0.5, 2);
/// let forest = RandomForestRegressor::params().n_trees(30).fit(&data)?;
/// assert!(forest.oob_score().unwrap() > 0.6);
/// # Ok::<(), rubigo_core::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct RandomForestRegressor {
    trees: Vec<DecisionTreeRegressor>,
    n_features: usize,
    oob_score: Option<f64>,
}

impl RandomForestRegressor {
    pub fn params() -> RandomForestRegressorParams {
        RandomForestRegressorParams::default()
    }

    /// Hyperparameters for extremely randomised trees ("Extra Trees"): a forest with
    /// [`Splitter::Random`] thresholds, each tree grown on every record (no bootstrap, so
    /// no out-of-bag score). Usually about as accurate as a random forest and faster to fit.
    ///
    /// ```
    /// use rubigo_core::datasets::make_friedman1;
    /// use rubigo_core::metrics::r2_score;
    /// use rubigo_core::prelude::*;
    /// use rubigo_trees::RandomForestRegressor;
    ///
    /// let data = make_friedman1(300, 6, 0.5, 2);
    /// let model = RandomForestRegressor::extra_trees().n_trees(30).fit(&data)?;
    /// assert!(r2_score(data.targets(), &model.predict(data.records())) > 0.9);
    /// # Ok::<(), rubigo_core::Error>(())
    /// ```
    pub fn extra_trees() -> RandomForestRegressorParams {
        Self::params().bootstrap(false).splitter(Splitter::Random)
    }

    pub fn trees(&self) -> &[DecisionTreeRegressor] {
        &self.trees
    }

    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// R² of each training record predicted by only the trees that did not see it
    /// (records every tree saw are skipped). `None` without bootstrap.
    pub fn oob_score(&self) -> Option<f64> {
        self.oob_score
    }

    /// The trees' normalised variance-decrease importances, averaged and normalised.
    pub fn feature_importances(&self) -> Vec<f64> {
        mean_importances(
            self.trees
                .iter()
                .map(DecisionTreeRegressor::feature_importances),
            self.n_features,
        )
    }
}

impl Predict<f64> for RandomForestRegressor {
    fn predict(&self, records: &Matrix) -> Vec<f64> {
        assert_features(records, self.n_features);
        let scale = 1.0 / self.trees.len() as f64;
        records
            .iter_rows()
            .map(|row| self.trees.iter().map(|t| t.predict_row(row)).sum::<f64>() * scale)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::datasets::{make_friedman1, make_moons};

    #[test]
    fn extra_trees_generalise_and_differ_from_a_plain_forest() {
        let mut rng = Rng::new(4);
        let (train, test) = make_moons(600, 0.25, 3).train_test_split(0.3, &mut rng);
        let params = RandomForestClassifier::extra_trees().n_trees(50).seed(1);
        let model = params.fit(&train).unwrap();
        assert!(accuracy(test.targets(), &model.predict(test.records())) > 0.88);
        assert_eq!(model.oob_score(), None);
        assert_eq!(model, params.threads(Some(1)).fit(&train).unwrap());
        // Without bootstrap, only the thresholds can make the trees differ.
        assert_ne!(model.trees()[0], model.trees()[1]);

        let (train, test) = make_friedman1(600, 6, 0.5, 2).train_test_split(0.3, &mut rng);
        let model = RandomForestRegressor::extra_trees().fit(&train).unwrap();
        assert!(r2_score(test.targets(), &model.predict(test.records())) > 0.8);
    }

    #[test]
    fn random_splits_respect_the_minimum_leaf_size() {
        let data = make_friedman1(200, 5, 0.5, 2);
        let model = RandomForestRegressor::extra_trees()
            .n_trees(5)
            .min_samples_leaf(7)
            .fit(&data)
            .unwrap();
        for tree in model.trees() {
            assert!(tree.n_leaves() > 1);
            let leaves = tree.tree().nodes().iter().filter(|n| n.split.is_none());
            assert!(leaves.map(|n| n.n_samples).min().unwrap() >= 7);
        }
    }
}
