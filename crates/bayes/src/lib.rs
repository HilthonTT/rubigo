//! Naive Bayes classifiers for [Rubigo](https://github.com/HilthonTT/rubigo).
//!
//! Naive Bayes assumes the features are independent within each class, so a class's
//! likelihood is a product of one-feature distributions. Training is a single pass over
//! the data and prediction is cheap; all three models work in log space and normalise
//! with log-sum-exp, so long feature vectors do not underflow.
//!
//! * [`GaussianNb`]: continuous features, one normal distribution per class and feature;
//!   supports incremental learning with [`GaussianNb::update`]
//! * [`MultinomialNb`]: counts (word counts, histograms) with additive smoothing
//! * [`BernoulliNb`]: binary features (optionally thresholded), where absences count too
//!
//! Classes that have no training records (e.g. reserved by target names or priors) are
//! never predicted: their probability is 0.
//!
//! ```
//! use rubigo_bayes::GaussianNb;
//! use rubigo_core::datasets::make_blobs;
//! use rubigo_core::prelude::*;
//!
//! let (train, test) = make_blobs(200, 3, 2, 1.0, 42).split(0.8);
//! let model = GaussianNb::params().fit(&train)?;
//! let predictions = model.predict(test.records());
//! assert!(rubigo_core::metrics::accuracy(test.targets(), &predictions) > 0.9);
//!
//! let proba = model.predict_proba(test.records());
//! assert_eq!(proba.cols(), 3);
//! # Ok::<(), rubigo_core::Error>(())
//! ```

mod bernoulli;
mod common;
mod gaussian;
mod multinomial;

pub use bernoulli::{BernoulliNb, BernoulliNbParams};
pub use gaussian::{GaussianNb, GaussianNbParams};
pub use multinomial::{MultinomialNb, MultinomialNbParams};
