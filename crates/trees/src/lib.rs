//! Tree models for [Rubigo](https://github.com/HilthonTT/rubigo).
//!
//! * [`DecisionTreeClassifier`] / [`DecisionTreeRegressor`]: CART trees (Gini or entropy
//!   for classes, variance for real targets), with feature importances and a text
//!   rendering
//! * [`RandomForestClassifier`] / [`RandomForestRegressor`]: bagged trees with random
//!   feature subsets, grown in parallel, with an out-of-bag score; their `extra_trees()`
//!   presets grow extremely randomised trees
//! * [`GradientBoostingClassifier`] / [`GradientBoostingRegressor`]: boosted shallow trees
//!   for log-loss (binary and softmax multiclass) and squared loss
//! * [`AdaBoostClassifier`]: a weighted vote of stumps (SAMME)
//! * [`IsolationForest`]: anomaly detection by how easily a record is isolated
//!
//! The predictive models share one CART implementation: at each node the candidate features are
//! sorted once and every threshold between distinct values is scored with running
//! statistics. Records go left when `x[feature] <= threshold`. All randomness comes from
//! a `seed`, and forests give the same result for any number of threads.
//!
//! ```
//! use rubigo_core::datasets::make_moons;
//! use rubigo_core::metrics::accuracy;
//! use rubigo_core::prelude::*;
//! use rubigo_trees::{DecisionTreeClassifier, RandomForestClassifier};
//!
//! let (train, test) = make_moons(400, 0.3, 1).train_test_split(0.25, &mut Rng::new(2));
//! let tree = DecisionTreeClassifier::params().max_depth(Some(4)).fit(&train)?;
//! let forest = RandomForestClassifier::params().n_trees(50).seed(3).fit(&train)?;
//! println!("{}", tree.render(&train.feature_names(), &[]));
//! assert!(accuracy(test.targets(), &forest.predict(test.records())) > 0.8);
//! # Ok::<(), rubigo_core::Error>(())
//! ```

mod adaboost;
mod boosting;
mod cart;
mod common;
mod forest;
mod isolation;
mod tree;

pub use adaboost::{AdaBoostClassifier, AdaBoostClassifierParams};
pub use boosting::{
    GradientBoostingClassifier, GradientBoostingClassifierParams, GradientBoostingRegressor,
    GradientBoostingRegressorParams,
};
pub use cart::{MaxFeatures, Splitter};
pub use forest::{
    RandomForestClassifier, RandomForestClassifierParams, RandomForestRegressor,
    RandomForestRegressorParams,
};
pub use isolation::{IsolationForest, IsolationForestParams};
pub use tree::{
    DecisionTreeClassifier, DecisionTreeClassifierParams, DecisionTreeRegressor,
    DecisionTreeRegressorParams, SplitCriterion,
};
