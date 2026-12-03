//! Linear models for [Rubigo](https://github.com/HilthonTT/rubigo).
//!
//! | Model | Task | Penalty | Solver |
//! |---|---|---|---|
//! | [`LinearRegression`] | regression | none | Householder QR least squares |
//! | [`Ridge`] | regression | `α‖w‖²` | Cholesky of `XᵀX + αI` |
//! | [`ElasticNet`] / [`Lasso`] | regression | `αρ‖w‖₁ + α(1−ρ)/2 ‖w‖²` | cyclic coordinate descent |
//! | [`LogisticRegression`] | classification | `α/2 ‖W‖²` | L-BFGS on the softmax log-loss |
//!
//! Intercepts are never penalised: the regression models centre the data, solve for the
//! weights and recover the intercept from the means.
//!
//! ```
//! use rubigo_core::datasets::{make_blobs, make_regression};
//! use rubigo_core::metrics::{accuracy, r2_score};
//! use rubigo_core::prelude::*;
//! use rubigo_linear::{Lasso, LinearRegression, LogisticRegression};
//!
//! // Regression: recover y = X·w + 2.
//! let (data, true_weights) = make_regression(100, 3, 2.0, 0.1, 42);
//! let ols = LinearRegression::params().fit(&data)?;
//! assert!((ols.intercept() - 2.0).abs() < 0.1);
//! assert!(r2_score(data.targets(), &ols.predict(data.records())) > 0.99);
//! let lasso = Lasso::params().alpha(0.1).fit(&data)?;
//! assert_eq!(lasso.coefficients().len(), true_weights.len());
//!
//! // Classification: three Gaussian blobs.
//! let blobs = make_blobs(150, 3, 2, 1.0, 7);
//! let model = LogisticRegression::params().alpha(0.5).fit(&blobs)?;
//! let predicted = model.predict(blobs.records());
//! assert!(accuracy(blobs.targets(), &predicted) > 0.95);
//! assert_eq!(model.predict_proba(blobs.records()).cols(), 3);
//! # Ok::<(), rubigo_core::Error>(())
//! ```

mod common;
mod elastic_net;
mod lbfgs;
mod logistic;
mod ols;
mod ridge;

pub use elastic_net::{ElasticNet, ElasticNetParams, Lasso};
pub use logistic::{LogisticRegression, LogisticRegressionParams};
pub use ols::{LinearRegression, LinearRegressionParams};
pub use ridge::{Ridge, RidgeParams};
