//! # Rubigo
//!
//! A machine-learning framework in pure Rust with zero dependencies.
//!
//! This crate re-exports the whole framework. Each algorithm family lives in its own
//! crate and can be switched off with Cargo features:
//!
//! | Module | Crate | Contents |
//! |---|---|---|
//! | (root) | `rubigo-core` | [`Matrix`], [`Dataset`], traits, [`metrics`], [`model_selection`], [`datasets`], [`csv`] |
//! | [`linear`] | `rubigo-linear` | OLS, ridge, lasso, elastic net, logistic regression |
//! | [`trees`] | `rubigo-trees` | decision trees, random forests, gradient boosting, AdaBoost, isolation forests |
//! | [`bayes`] | `rubigo-bayes` | Gaussian, multinomial and Bernoulli naive Bayes |
//! | [`neighbors`] | `rubigo-neighbors` | k-d tree, k-nearest-neighbour classifier and regressor |
//! | [`clustering`] | `rubigo-clustering` | k-means, DBSCAN, Gaussian mixtures, agglomerative |
//! | [`reduction`] | `rubigo-reduction` | PCA, random projection |
//! | [`preprocessing`] | `rubigo-preprocessing` | scalers, normaliser, one-hot, polynomial features |
//! | [`svm`] | `rubigo-svm` | kernel SVM (SMO), linear SVM |
//! | [`autograd`] | `rubigo-autograd` | tensors with reverse-mode autodiff, layers, optimizers |
//! | [`nn`] | `rubigo-nn` | CNN layers, losses, optimizers, schedules, multi-threaded training |
//! | [`vision`] | `rubigo-vision` | image codecs, CIFAR, the animal classifier |

pub use rubigo_core::*;

#[cfg(feature = "autograd")]
pub use rubigo_autograd as autograd;
#[cfg(feature = "bayes")]
pub use rubigo_bayes as bayes;
#[cfg(feature = "clustering")]
pub use rubigo_clustering as clustering;
#[cfg(feature = "linear")]
pub use rubigo_linear as linear;
#[cfg(feature = "neighbors")]
pub use rubigo_neighbors as neighbors;
#[cfg(feature = "nn")]
pub use rubigo_nn as nn;
#[cfg(feature = "preprocessing")]
pub use rubigo_preprocessing as preprocessing;
#[cfg(feature = "reduction")]
pub use rubigo_reduction as reduction;
#[cfg(feature = "svm")]
pub use rubigo_svm as svm;
#[cfg(feature = "trees")]
pub use rubigo_trees as trees;
#[cfg(feature = "vision")]
pub use rubigo_vision as vision;
