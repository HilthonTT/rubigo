//! Single CART decision trees for classification and regression.

use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Fit, Matrix, ParamGuard, Predict, PredictProba, Result, Rng};

use crate::cart::{self, ClassCriterion, Tree, TreeConfig, VarianceCriterion, tree_config_setters};
use crate::common::{argmax, check_records, check_regression, columns};

/// How a classification tree measures the impurity of a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SplitCriterion {
    /// Gini impurity `1 − Σ pₖ²`: the chance of mislabelling a random record.
    #[default]
    Gini,
    /// Shannon entropy `−Σ pₖ log₂ pₖ`, in bits.
    Entropy,
}

/// Hyperparameters of a [`DecisionTreeClassifier`].
///
/// Defaults: Gini, unlimited depth, `min_samples_split = 2`, `min_samples_leaf = 1`,
/// `min_impurity_decrease = 0`, every feature at every split, seed 0.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionTreeClassifierParams {
    criterion: SplitCriterion,
    tree: TreeConfig,
    seed: u64,
}

impl Default for DecisionTreeClassifierParams {
    fn default() -> Self {
        Self {
            criterion: SplitCriterion::Gini,
            tree: TreeConfig::new(crate::MaxFeatures::All),
            seed: 0,
        }
    }
}

impl DecisionTreeClassifierParams {
    /// The impurity measure splits minimise.
    pub fn criterion(mut self, criterion: SplitCriterion) -> Self {
        self.criterion = criterion;
        self
    }

    tree_config_setters!();

    /// Seed for the feature subsampling (only used when `max_features` is not `All`).
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

impl ParamGuard for DecisionTreeClassifierParams {
    fn check(&self) -> Result<()> {
        self.tree.check()
    }
}

impl Fit<usize> for DecisionTreeClassifierParams {
    type Object = DecisionTreeClassifier;

    fn fit(&self, dataset: &Dataset<usize>) -> Result<DecisionTreeClassifier> {
        self.check()?;
        check_records(dataset)?;
        let samples = (0..dataset.nsamples()).collect();
        grow_classifier(
            &columns(dataset),
            dataset.targets(),
            None,
            dataset.n_classes(),
            self.criterion,
            &self.tree,
            samples,
            &mut Rng::new(self.seed),
        )
    }
}

/// Grows a classification tree on `samples` (indices into `targets`, repeats allowed).
/// `weights` says how much each record counts (`None`: 1 each).
#[allow(clippy::too_many_arguments)]
pub(crate) fn grow_classifier(
    columns: &Matrix,
    targets: &[usize],
    weights: Option<&[f64]>,
    n_classes: usize,
    kind: SplitCriterion,
    config: &TreeConfig,
    samples: Vec<usize>,
    rng: &mut Rng,
) -> Result<DecisionTreeClassifier> {
    let criterion = ClassCriterion {
        targets,
        weights,
        n_classes,
        kind,
    };
    let tree = cart::build(&criterion, columns, samples, config, rng)?;
    Ok(DecisionTreeClassifier { tree, n_classes })
}

/// A fitted classification tree (CART). Each leaf stores the class distribution of its
/// training records, which [`PredictProba`] returns.
///
/// ```
/// use rubigo_core::prelude::*;
/// use rubigo_trees::DecisionTreeClassifier;
///
/// // XOR: no single split helps, but a depth-2 tree is exact.
/// let x = Matrix::from_rows(&[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]);
/// let data = Dataset::new(x.clone(), vec![0, 1, 1, 0]);
/// let tree = DecisionTreeClassifier::params().fit(&data)?;
/// assert_eq!(tree.predict(&x), vec![0, 1, 1, 0]);
/// assert_eq!(tree.depth(), 2);
/// # Ok::<(), rubigo_core::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionTreeClassifier {
    tree: Tree,
    n_classes: usize,
}

impl DecisionTreeClassifier {
    pub fn params() -> DecisionTreeClassifierParams {
        DecisionTreeClassifierParams::default()
    }

    /// Length of the longest root-to-leaf path (0 for a single leaf).
    pub fn depth(&self) -> usize {
        self.tree.depth()
    }

    pub fn n_leaves(&self) -> usize {
        self.tree.n_leaves()
    }

    /// Number of nodes, internal and leaves.
    pub fn n_nodes(&self) -> usize {
        self.tree.nodes().len()
    }

    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    pub fn n_features(&self) -> usize {
        self.tree.n_features()
    }

    /// Total impurity decrease brought by each feature, normalised to sum to 1 (all
    /// zeros if the tree is a single leaf).
    pub fn feature_importances(&self) -> Vec<f64> {
        self.tree.feature_importances()
    }

    /// The class distribution of the leaf `row` falls into.
    pub(crate) fn proba_row(&self, row: &[f64]) -> &[f64] {
        self.tree.predict_row(row)
    }

    /// The tree as indented text, like scikit-learn's `export_text`:
    ///
    /// ```text
    /// |--- petal_width <= 0.8
    /// |   |--- class: setosa (50 samples, p = 1.00)
    /// |--- petal_width >  0.8
    /// ...
    /// ```
    ///
    /// Missing names fall back to `x<i>` for features and the class number for classes.
    pub fn render(&self, feature_names: &[String], class_names: &[String]) -> String {
        self.tree.render(feature_names, |proba, n| {
            let class = argmax(proba);
            let name = class_names
                .get(class)
                .cloned()
                .unwrap_or_else(|| class.to_string());
            format!("class: {name} ({n} samples, p = {:.2})", proba[class])
        })
    }
}

impl Predict<usize> for DecisionTreeClassifier {
    fn predict(&self, records: &Matrix) -> Vec<usize> {
        assert_features(records, self.n_features());
        records
            .iter_rows()
            .map(|r| argmax(self.proba_row(r)))
            .collect()
    }
}

impl PredictProba for DecisionTreeClassifier {
    fn predict_proba(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.n_features());
        let data = records
            .iter_rows()
            .flat_map(|r| self.proba_row(r).iter().copied())
            .collect();
        Matrix::new(records.rows(), self.n_classes, data)
    }
}

/// Hyperparameters of a [`DecisionTreeRegressor`].
///
/// Defaults: unlimited depth, `min_samples_split = 2`, `min_samples_leaf = 1`,
/// `min_impurity_decrease = 0`, every feature at every split, seed 0.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionTreeRegressorParams {
    tree: TreeConfig,
    seed: u64,
}

impl Default for DecisionTreeRegressorParams {
    fn default() -> Self {
        Self {
            tree: TreeConfig::new(crate::MaxFeatures::All),
            seed: 0,
        }
    }
}

impl DecisionTreeRegressorParams {
    tree_config_setters!();

    /// Seed for the feature subsampling (only used when `max_features` is not `All`).
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

impl ParamGuard for DecisionTreeRegressorParams {
    fn check(&self) -> Result<()> {
        self.tree.check()
    }
}

impl Fit<f64> for DecisionTreeRegressorParams {
    type Object = DecisionTreeRegressor;

    fn fit(&self, dataset: &Dataset<f64>) -> Result<DecisionTreeRegressor> {
        self.check()?;
        check_regression(dataset)?;
        let samples = (0..dataset.nsamples()).collect();
        grow_regressor(
            &columns(dataset),
            dataset.targets(),
            &self.tree,
            samples,
            &mut Rng::new(self.seed),
        )
    }
}

/// Grows a regression tree on `samples` (indices into `targets`, repeats allowed).
pub(crate) fn grow_regressor(
    columns: &Matrix,
    targets: &[f64],
    config: &TreeConfig,
    samples: Vec<usize>,
    rng: &mut Rng,
) -> Result<DecisionTreeRegressor> {
    let criterion = VarianceCriterion::new(targets);
    let tree = cart::build(&criterion, columns, samples, config, rng)?;
    Ok(DecisionTreeRegressor { tree })
}

/// A fitted regression tree (CART): splits minimise the variance of the targets and
/// each leaf predicts the mean target of its training records.
///
/// ```
/// use rubigo_core::prelude::*;
/// use rubigo_trees::DecisionTreeRegressor;
///
/// let x = Matrix::from_rows(&[[1.0], [2.0], [3.0], [4.0]]);
/// let data = Dataset::new(x, vec![1.0, 1.0, 5.0, 5.0]);
/// let tree = DecisionTreeRegressor::params().fit(&data)?;
/// assert_eq!(tree.predict(&Matrix::from_rows(&[[0.0], [3.5]])), vec![1.0, 5.0]);
/// # Ok::<(), rubigo_core::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionTreeRegressor {
    tree: Tree,
}

impl DecisionTreeRegressor {
    pub fn params() -> DecisionTreeRegressorParams {
        DecisionTreeRegressorParams::default()
    }

    /// Length of the longest root-to-leaf path (0 for a single leaf).
    pub fn depth(&self) -> usize {
        self.tree.depth()
    }

    pub fn n_leaves(&self) -> usize {
        self.tree.n_leaves()
    }

    /// Number of nodes, internal and leaves.
    pub fn n_nodes(&self) -> usize {
        self.tree.nodes().len()
    }

    pub fn n_features(&self) -> usize {
        self.tree.n_features()
    }

    /// Total variance decrease brought by each feature, normalised to sum to 1 (all
    /// zeros if the tree is a single leaf).
    pub fn feature_importances(&self) -> Vec<f64> {
        self.tree.feature_importances()
    }

    pub(crate) fn predict_row(&self, row: &[f64]) -> f64 {
        self.tree.predict_row(row)[0]
    }

    /// Mutable access for gradient boosting, which replaces leaf values.
    pub(crate) fn tree_mut(&mut self) -> &mut Tree {
        &mut self.tree
    }

    pub(crate) fn tree(&self) -> &Tree {
        &self.tree
    }

    /// The tree as indented text, like scikit-learn's `export_text`; leaves show the
    /// predicted value and the number of training records. Missing feature names fall
    /// back to `x<i>`.
    pub fn render(&self, feature_names: &[String]) -> String {
        self.tree.render(feature_names, |value, n| {
            format!("value: {:.4} ({n} samples)", value[0])
        })
    }
}

impl Predict<f64> for DecisionTreeRegressor {
    fn predict(&self, records: &Matrix) -> Vec<f64> {
        assert_features(records, self.n_features());
        records.iter_rows().map(|r| self.predict_row(r)).collect()
    }
}
