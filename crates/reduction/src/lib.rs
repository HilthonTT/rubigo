//! Dimensionality reduction for [Rubigo](https://github.com/HilthonTT/rubigo).
//!
//! * [`Pca`]: principal component analysis, from the eigendecomposition of the covariance
//!   matrix, with optional whitening and an exact inverse when every component is kept
//! * [`RandomProjection`]: Gaussian or sparse (Achlioptas / Li) random projections, sized
//!   by hand or by the Johnson–Lindenstrauss bound ([`johnson_lindenstrauss_min_dim`])
//!
//! Both follow the params → fit → model pattern of `rubigo-core`: they ignore the targets,
//! so they fit on any `Dataset<T>` and can be the first step of a
//! [`Pipeline`](rubigo_core::Pipeline).
//!
//! ```
//! use rubigo_core::prelude::*;
//! use rubigo_reduction::{NComponents, Pca};
//!
//! // Points on the line y = 2x, plus a little noise in the orthogonal direction.
//! let x = Matrix::from_rows(&[
//!     [0.0, 0.1], [1.0, 1.9], [2.0, 4.1], [3.0, 5.9], [4.0, 8.0],
//! ]);
//! let pca = Pca::params()
//!     .n_components(NComponents::Variance(0.99))
//!     .fit(&Dataset::from(x.clone()))?;
//!
//! assert_eq!(pca.n_components(), 1); // one axis explains > 99 % of the variance
//! let projected = pca.transform(&x);
//! assert_eq!(projected.shape(), (5, 1));
//! let restored = pca.inverse_transform(&projected);
//! assert!((restored[(2, 1)] - 4.0).abs() < 0.1);
//! # Ok::<(), rubigo_core::Error>(())
//! ```

mod pca;
mod random_projection;

pub use pca::{NComponents, Pca, PcaParams};
pub use random_projection::{
    Dimension, Projection, RandomProjection, RandomProjectionParams, johnson_lindenstrauss_min_dim,
};

use rubigo_core::{Dataset, Error, Result};

/// Rejects empty datasets, datasets with fewer than `min` records, and non-finite values.
fn validate_records<T>(dataset: &Dataset<T>, min: usize) -> Result<()> {
    dataset.ensure_samples(min)?;
    if !dataset.records().is_finite() {
        return Err(Error::invalid_parameter(
            "the records contain NaN or infinite values",
        ));
    }
    Ok(())
}
