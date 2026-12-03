//! Validation shared by the models.

use rubigo_core::{Distance, Error, Matrix, Result, ensure};

/// Returns an error unless the metric's parameters are valid (Minkowski needs `p ≥ 1`).
pub(crate) fn check_distance(distance: Distance) -> Result<()> {
    if let Distance::Minkowski(p) = distance {
        ensure!(
            p.is_finite() && p >= 1.0,
            "the Minkowski exponent p must be finite and ≥ 1, got {p}"
        );
    }
    Ok(())
}

/// Returns an error if `records` contains NaN or infinity.
pub(crate) fn check_finite(records: &Matrix) -> Result<()> {
    if records.is_finite() {
        Ok(())
    } else {
        Err(Error::invalid_parameter(
            "the records contain NaN or infinite values",
        ))
    }
}
