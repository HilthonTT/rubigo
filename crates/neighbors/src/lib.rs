//! Nearest-neighbour search and neighbour-based models for
//! [Rubigo](https://github.com/HilthonTT/rubigo).
//!
//! Search structures, both implementing [`NearestNeighbors`] and returning identical,
//! deterministically ordered results (by distance, ties by index):
//!
//! * [`KdTree`]: median splits on the widest dimension; fast exact queries in low
//!   dimensions for every coordinate-bounded [`Distance`](rubigo_core::Distance) (falls back to a scan for cosine)
//! * [`BruteForce`]: a linear scan, for any metric and dimension
//!
//! Models:
//!
//! * [`KNeighborsClassifier`]: (distance-weighted) vote of the `k` nearest records
//! * [`KNeighborsRegressor`]: (distance-weighted) mean of the `k` nearest targets
//! * [`NearestCentroid`]: the class with the closest mean
//!
//! ```
//! use rubigo_core::datasets::make_moons;
//! use rubigo_core::prelude::*;
//! use rubigo_neighbors::{KNeighborsClassifier, Weights};
//!
//! let (train, test) = make_moons(300, 0.1, 7).split(0.8);
//! let model = KNeighborsClassifier::params()
//!     .k(7)
//!     .weights(Weights::Distance)
//!     .fit(&train)?;
//! let predictions = model.predict(test.records());
//! assert!(rubigo_core::metrics::accuracy(test.targets(), &predictions) > 0.9);
//!
//! let proba = model.predict_proba(test.records());
//! assert_eq!(proba.cols(), 2);
//! # Ok::<(), rubigo_core::Error>(())
//! ```

mod centroid;
mod common;
mod kdtree;
mod knn;
mod search;

pub use centroid::{NearestCentroid, NearestCentroidParams};
pub use kdtree::KdTree;
pub use knn::{
    Algorithm, KNeighborsClassifier, KNeighborsClassifierParams, KNeighborsRegressor,
    KNeighborsRegressorParams, Weights,
};
pub use search::{BruteForce, NearestNeighbors, Neighbor};
