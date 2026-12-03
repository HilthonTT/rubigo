//! Clustering for [Rubigo](https://github.com/HilthonTT/rubigo): grouping unlabelled
//! records.
//!
//! | Algorithm | Finds | Predicts new records |
//! |-----------|-------|----------------------|
//! | [`KMeans`] | `k` convex clusters around centroids (Lloyd + k-means++) | nearest centroid |
//! | [`Dbscan`] | dense regions of any shape, plus noise | the cluster of a core sample within `eps` |
//! | [`GaussianMixture`] | `k` Gaussian components (EM), soft assignments | most likely component, probabilities, densities |
//! | [`AgglomerativeClustering`] | a full merge tree (dendrogram), cut into clusters | — (transductive) |
//!
//! Every algorithm follows the params → fit → model pattern of [`rubigo_core`]. Fitting
//! works on any [`Dataset`](rubigo_core::Dataset): targets are ignored, so a bare
//! matrix can be wrapped with `Dataset::from(matrix)`. Randomised algorithms take a
//! `seed` and give the same result for the same seed.
//!
//! ```
//! use rubigo_clustering::KMeans;
//! use rubigo_core::datasets::make_blobs;
//! use rubigo_core::metrics::adjusted_rand_index;
//! use rubigo_core::prelude::*;
//!
//! let data = make_blobs(300, 3, 2, 0.5, 7);
//! let model = KMeans::params().n_clusters(3).seed(1).fit(&data)?;
//!
//! let labels = model.predict(data.records());
//! assert!(adjusted_rand_index(&labels, data.targets()) > 0.99);
//! assert_eq!(model.centroids().shape(), (3, 2));
//! # Ok::<(), rubigo_core::Error>(())
//! ```

mod agglomerative;
mod dbscan;
mod gmm;
mod kmeans;

pub use agglomerative::{AgglomerativeClustering, AgglomerativeParams, Linkage};
pub use dbscan::{Dbscan, DbscanParams};
pub use gmm::{CovarianceType, GaussianMixture, GaussianMixtureParams};
pub use kmeans::{KMeans, KMeansInit, KMeansParams};

use rubigo_core::{Error, Matrix, Result};

/// Rejects records containing NaN or infinity, which no clustering algorithm can place.
fn ensure_finite(records: &Matrix) -> Result<()> {
    if records.is_finite() {
        Ok(())
    } else {
        Err(Error::invalid_parameter(
            "the records contain NaN or infinite values",
        ))
    }
}

/// `(0..len).map(f)`, spread over the available cores; the order of results is kept, so
/// the output does not depend on the number of threads.
fn parallel_map<T: Send>(len: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(len);
    if threads <= 1 {
        return (0..len).map(f).collect();
    }
    let chunk = len.div_ceil(threads);
    let f = &f;
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|t| scope.spawn(move || (t * chunk..len.min((t + 1) * chunk)).map(f).collect()))
            .collect();
        workers
            .into_iter()
            .flat_map(|w| -> Vec<T> { w.join().unwrap_or_else(|e| std::panic::resume_unwind(e)) })
            .collect()
    })
}

/// Index and squared Euclidean distance of the centre (row of `centres`) closest to `x`.
fn nearest(x: &[f64], centres: &Matrix) -> (usize, f64) {
    centres
        .iter_rows()
        .map(|c| rubigo_core::matrix::squared_euclidean(x, c))
        .enumerate()
        .fold(
            (0, f64::INFINITY),
            |best, (i, d)| {
                if d < best.1 { (i, d) } else { best }
            },
        )
}
