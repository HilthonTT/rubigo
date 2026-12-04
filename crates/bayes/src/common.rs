//! Checks and log-space arithmetic shared by the three classifiers.

use rubigo_core::{Dataset, Error, Matrix, Result, ensure};

/// Returns an error unless `priors` is a probability distribution (non-empty, every
/// entry finite and ≥ 0, summing to 1).
pub(crate) fn check_priors(priors: &[f64]) -> Result<()> {
    ensure!(!priors.is_empty(), "priors must not be empty");
    ensure!(
        priors.iter().all(|p| p.is_finite() && *p >= 0.0),
        "priors must be finite and ≥ 0, got {priors:?}"
    );
    let sum: f64 = priors.iter().sum();
    ensure!((sum - 1.0).abs() <= 1e-6, "priors must sum to 1, got {sum}");
    Ok(())
}

/// Returns an error unless `value` is finite and strictly positive.
pub(crate) fn check_positive(name: &str, value: f64) -> Result<()> {
    ensure!(
        value.is_finite() && value > 0.0,
        "{name} must be finite and > 0, got {value}"
    );
    Ok(())
}

/// Validates a classification dataset (non-empty, finite records) and returns the number
/// of classes: the dataset's, or the length of `priors` when those cover more classes.
pub(crate) fn check_dataset(dataset: &Dataset<usize>, priors: Option<&[f64]>) -> Result<usize> {
    dataset.ensure_samples(1)?;
    check_finite(dataset.records())?;
    let n_classes = dataset.n_classes();
    match priors {
        Some(p) if p.len() < n_classes => Err(Error::shape(format!(
            "{} priors given but the dataset has {n_classes} classes",
            p.len()
        ))),
        Some(p) => Ok(p.len()),
        None => Ok(n_classes),
    }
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

/// The log prior of every class.
///
/// User `priors` win; otherwise the class frequencies when `fit_prior`, else uniform.
/// Classes with no training records always get `-∞`: the model knows nothing about
/// them, so it never predicts them.
pub(crate) fn log_priors(counts: &[usize], priors: Option<&[f64]>, fit_prior: bool) -> Vec<f64> {
    let total: usize = counts.iter().sum();
    let n = counts.len() as f64;
    counts
        .iter()
        .enumerate()
        .map(|(c, &count)| {
            if count == 0 {
                return f64::NEG_INFINITY;
            }
            match priors {
                Some(p) => p[c].ln(),
                None if fit_prior => (count as f64 / total as f64).ln(),
                None => (1.0 / n).ln(),
            }
        })
        .collect()
}

/// Whether each class can be predicted at all: its log prior is not `-∞`. Falls back to
/// every class when none can.
fn possible_classes(log_prior: &[f64]) -> Vec<bool> {
    let possible: Vec<bool> = log_prior.iter().map(|&p| p > f64::NEG_INFINITY).collect();
    if possible.contains(&true) {
        possible
    } else {
        vec![true; log_prior.len()]
    }
}

/// Normalises each row of joint log-likelihoods into log-probabilities with the
/// log-sum-exp trick. A row where every class is impossible (`-∞`, e.g. when the
/// likelihoods underflow) becomes uniform over the classes whose prior (`log_prior`) is
/// not `-∞`, so classes without training records keep probability 0.
pub(crate) fn log_normalize(mut jll: Matrix, log_prior: &[f64]) -> Matrix {
    let possible = possible_classes(log_prior);
    let uniform = -(possible.iter().filter(|&&p| p).count() as f64).ln();
    for r in 0..jll.rows() {
        let row = jll.row_mut(r);
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if max == f64::NEG_INFINITY {
            for (v, &p) in row.iter_mut().zip(&possible) {
                *v = if p { uniform } else { f64::NEG_INFINITY };
            }
            continue;
        }
        let log_sum = max + row.iter().map(|v| (v - max).exp()).sum::<f64>().ln();
        for v in row.iter_mut() {
            *v -= log_sum;
        }
    }
    jll
}

/// The index of the largest value in each row; ties go to the lowest index. A row where
/// every value is `-∞` goes to the lowest class whose prior (`log_prior`) is not `-∞`,
/// as in [`log_normalize`].
pub(crate) fn argmax_rows(scores: &Matrix, log_prior: &[f64]) -> Vec<usize> {
    let fallback = possible_classes(log_prior)
        .iter()
        .position(|&p| p)
        .unwrap_or(0);
    scores
        .iter_rows()
        .map(|row| {
            row.iter()
                .enumerate()
                .fold((fallback, f64::NEG_INFINITY), |best, (c, &v)| {
                    if v > best.1 { (c, v) } else { best }
                })
                .0
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalisation_is_stable_and_sums_to_one() {
        let jll = Matrix::from_rows(&[[-1000.0, -1001.0], [0.0, f64::NEG_INFINITY]]);
        let p = log_normalize(jll, &[0.0; 2]).map(f64::exp);
        assert!((p[(0, 0)] - 1.0 / (1.0 + (-1.0f64).exp())).abs() < 1e-12);
        assert_eq!((p[(1, 0)], p[(1, 1)]), (1.0, 0.0));
        let impossible = log_normalize(Matrix::filled(1, 4, f64::NEG_INFINITY), &[0.0; 4]);
        assert!((impossible[(0, 3)].exp() - 0.25).abs() < 1e-12);
        // Uniform over the classes that have a prior only.
        let prior = [f64::NEG_INFINITY, 0.0, f64::NEG_INFINITY, 0.0];
        let impossible = log_normalize(Matrix::filled(1, 4, f64::NEG_INFINITY), &prior);
        let p = impossible.map(f64::exp);
        assert_eq!(p.row(0), &[0.0, 0.5, 0.0, 0.5]);
        assert_eq!(argmax_rows(&impossible, &prior), vec![1]);
        let none = [f64::NEG_INFINITY; 2];
        let all = log_normalize(Matrix::filled(1, 2, f64::NEG_INFINITY), &none).map(f64::exp);
        assert_eq!(all.row(0), &[0.5, 0.5]);
    }

    #[test]
    fn priors_validation_and_absent_classes() {
        assert!(check_priors(&[0.5, 0.5]).is_ok());
        assert!(check_priors(&[]).is_err());
        assert!(check_priors(&[0.7, 0.7]).is_err());
        assert!(check_priors(&[1.5, -0.5]).is_err());
        let lp = log_priors(&[3, 0, 1], None, true);
        assert!((lp[0] - 0.75f64.ln()).abs() < 1e-12);
        assert_eq!(lp[1], f64::NEG_INFINITY);
        assert_eq!(log_priors(&[3, 1], None, false), vec![0.5f64.ln(); 2]);
    }

    #[test]
    fn argmax_ties_go_low() {
        let m = Matrix::from_rows(&[[1.0, 3.0, 3.0], [f64::NEG_INFINITY; 3]]);
        assert_eq!(argmax_rows(&m, &[0.0; 3]), vec![1, 0]);
        assert_eq!(
            argmax_rows(&m, &[f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0]),
            vec![1, 2]
        );
    }
}
