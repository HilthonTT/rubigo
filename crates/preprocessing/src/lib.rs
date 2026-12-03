//! Preprocessing for [Rubigo](https://github.com/HilthonTT/rubigo): feature scaling,
//! normalisation, encoding, feature expansion and imputation.
//!
//! * scalers, each with an exact [`InverseTransformer`](rubigo_core::InverseTransformer):
//!   [`StandardScaler`], [`MinMaxScaler`], [`MaxAbsScaler`], [`RobustScaler`]
//! * [`Normalizer`]: rescales every record to unit L1, L2 or max norm
//! * [`OneHotEncoder`]: expands integer category codes into indicator columns
//! * [`PolynomialFeatures`]: polynomial and interaction terms
//! * [`SimpleImputer`]: fills in missing values (NaN), the only transformer here that
//!   accepts NaN in its input
//! * [`LabelEncoder`]: maps string labels to class indices and back
//!
//! The transformers follow the params → fit → model pattern of `rubigo-core` and ignore the
//! targets, so they fit on any `Dataset<T>` and can be the first step of a
//! [`Pipeline`](rubigo_core::Pipeline):
//!
//! ```
//! use rubigo_core::prelude::*;
//! use rubigo_preprocessing::{PolynomialFeatures, StandardScaler};
//!
//! let x = Matrix::from_rows(&[[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]);
//! let data = Dataset::new(x.clone(), vec![0usize, 1, 1]);
//!
//! let scaler = StandardScaler::params().fit(&data)?;
//! let scaled = scaler.transform(&x);
//! assert!((scaled[(0, 0)] + 1.224_744_871).abs() < 1e-8);
//! assert_eq!(scaler.inverse_transform(&scaled), x);
//!
//! // Steps chain: scale, then add squares and the interaction term.
//! let steps = Pipeline::new(StandardScaler::params(), PolynomialFeatures::params())
//!     .fit(&data)?;
//! assert_eq!(steps.transform(&x).cols(), 6); // 1, a, b, a², ab, b²
//! # Ok::<(), rubigo_core::Error>(())
//! ```

mod imputer;
mod label;
mod normalizer;
mod one_hot;
mod polynomial;
mod scalers;

pub use imputer::{SimpleImputer, SimpleImputerParams, Strategy};
pub use label::LabelEncoder;
pub use normalizer::{Norm, Normalizer};
pub use one_hot::{OneHotEncoder, OneHotEncoderParams, Unknown};
pub use polynomial::{PolynomialFeatures, PolynomialFeaturesParams};
pub use scalers::{
    MaxAbsScaler, MaxAbsScalerParams, MinMaxScaler, MinMaxScalerParams, RobustScaler,
    RobustScalerParams, StandardScaler, StandardScalerParams,
};

use rubigo_core::{Dataset, Error, Result};

/// Rejects empty datasets and datasets with NaN or infinite values.
fn validate_records<T>(dataset: &Dataset<T>) -> Result<()> {
    dataset.ensure_samples(1)?;
    if !dataset.records().is_finite() {
        return Err(Error::invalid_parameter(
            "the records contain NaN or infinite values",
        ));
    }
    Ok(())
}

/// Checks that `names` has one entry per input feature.
///
/// # Panics
///
/// With a message naming both lengths.
#[track_caller]
fn assert_names<S>(names: &[S], expected: usize) {
    assert_eq!(
        names.len(),
        expected,
        "expected {expected} input feature names, got {}",
        names.len()
    );
}
