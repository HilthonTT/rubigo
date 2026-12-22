//! Data checks and centring shared by the regression models.

use rubigo_core::{Dataset, Error, Matrix, Result, ensure};

/// Returns an error unless every record is finite.
pub(crate) fn check_finite_records(records: &Matrix) -> Result<()> {
    if records.is_finite() {
        Ok(())
    } else {
        Err(Error::invalid_parameter(
            "the records contain NaN or infinite values",
        ))
    }
}

/// Returns an error unless `value` is finite and at least zero.
pub(crate) fn check_non_negative(name: &str, value: f64) -> Result<()> {
    ensure!(
        value.is_finite() && value >= 0.0,
        "{name} must be finite and ≥ 0, got {value}"
    );
    Ok(())
}

/// A regression problem ready for an intercept-free solver.
///
/// With an intercept the columns of `x` and the targets `y` are centred, so the solver
/// only finds the weights and the intercept is recovered afterwards as
/// `ȳ − x̄ · w` (centring is what keeps the intercept out of any penalty).
pub(crate) struct Centred {
    pub x: Matrix,
    pub y: Vec<f64>,
    pub x_mean: Vec<f64>,
    pub y_mean: f64,
}

impl Centred {
    /// Validates a regression dataset (non-empty, finite) and centres it if asked.
    pub fn new(dataset: &Dataset<f64>, fit_intercept: bool) -> Result<Self> {
        dataset.ensure_samples(1)?;
        check_finite_records(dataset.records())?;
        ensure!(
            dataset.targets().iter().all(|t| t.is_finite()),
            "the targets contain NaN or infinite values"
        );
        let (n, p) = (dataset.nsamples(), dataset.nfeatures());
        if !fit_intercept {
            return Ok(Self {
                x: dataset.records().clone(),
                y: dataset.targets().to_vec(),
                x_mean: vec![0.0; p],
                y_mean: 0.0,
            });
        }
        let x_mean = dataset.records().column_means();
        let y_mean = Matrix::column_vector(dataset.targets()).column_means()[0];
        let x = Matrix::from_fn(n, p, |r, c| dataset.records()[(r, c)] - x_mean[c]);
        let y = dataset.targets().iter().map(|t| t - y_mean).collect();
        Ok(Self {
            x,
            y,
            x_mean,
            y_mean,
        })
    }

    /// The intercept matching `weights` found on the centred data.
    pub fn intercept(&self, weights: &[f64]) -> f64 {
        self.y_mean - rubigo_core::matrix::dot(&self.x_mean, weights)
    }
}

/// `X · w + b` for every record.
#[track_caller]
pub(crate) fn linear_predict(records: &Matrix, weights: &[f64], intercept: f64) -> Vec<f64> {
    rubigo_core::traits::assert_features(records, weights.len());
    records
        .matvec(weights)
        .into_iter()
        .map(|v| v + intercept)
        .collect()
}
