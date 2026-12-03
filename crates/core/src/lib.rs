//! The core of [Rubigo](https://github.com/HilthonTT/rubigo): the types and traits
//! every algorithm crate builds on.
//!
//! * [`Matrix`]: dense row-major `f64` records, with [`linalg`] for decompositions
//! * [`Dataset`]: records plus targets, with splitting, folds and bootstrapping
//! * [`Fit`], [`Predict`], [`PredictProba`], [`Transformer`], [`ParamGuard`]: the
//!   params → fit → model pattern
//! * [`metrics`], [`model_selection`], [`datasets`], [`csv`], [`Distance`], [`Rng`]

pub mod csv;
pub mod dataset;
pub mod datasets;
pub mod distance;
pub mod error;
pub mod linalg;
pub mod matrix;
pub mod metrics;
pub mod model_selection;
pub mod pipeline;
pub mod rng;
pub mod traits;

pub use dataset::Dataset;
pub use distance::Distance;
pub use error::{Error, Result};
pub use matrix::Matrix;
pub use pipeline::{FittedPipeline, Pipeline};
pub use rng::Rng;
pub use traits::{Fit, InverseTransformer, ParamGuard, Predict, PredictProba, Transformer};

/// Everything needed to fit and use models: `use rubigo_core::prelude::*;`.
pub mod prelude {
    pub use crate::dataset::Dataset;
    pub use crate::distance::Distance;
    pub use crate::error::{Error, Result};
    pub use crate::matrix::Matrix;
    pub use crate::pipeline::Pipeline;
    pub use crate::rng::Rng;
    pub use crate::traits::{
        Fit, InverseTransformer, ParamGuard, Predict, PredictProba, Transformer,
    };
}
