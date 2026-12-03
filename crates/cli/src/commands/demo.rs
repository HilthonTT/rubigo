//! `rubigo demo`: every model on built-in synthetic datasets, as a leaderboard.

use rubigo::datasets;

use super::AppResult;
use super::models::{self, CLASSIFIERS, REGRESSORS};
use crate::args::Options;

pub fn run(opts: &Options) -> AppResult {
    opts.allow(&["model", "folds", "seed", "samples"])?;
    let folds: usize = opts.get("folds", 5)?;
    let seed: u64 = opts.get("seed", 42)?;
    let n: usize = opts.get("samples", 400)?;
    let spec = opts.string("model", "all");
    let classifiers = models::select(CLASSIFIERS, &spec).unwrap_or_default();
    let regressors = models::select(REGRESSORS, &spec).unwrap_or_default();
    if classifiers.is_empty() && regressors.is_empty() {
        return Err(format!("unknown model `{spec}` (run `rubigo models`)").into());
    }
    let started = std::time::Instant::now();

    let classification = [
        (
            "two moons (noise 0.25)",
            datasets::make_moons(n, 0.25, seed),
        ),
        (
            "circles (noise 0.1)",
            datasets::make_circles(n, 0.5, 0.1, seed),
        ),
        ("4 blobs in 5-D", datasets::make_blobs(n, 4, 5, 2.5, seed)),
        (
            "linear, 10% label noise",
            datasets::make_linear_classification(n, 8, 0.1, seed),
        ),
    ];
    for (name, data) in &classification {
        if classifiers.is_empty() {
            break;
        }
        println!(
            "── {name}: {} rows, {} features ──",
            data.nsamples(),
            data.nfeatures()
        );
        super::fit::report(
            models::compare(&classifiers, data, folds, seed),
            "accuracy",
            true,
        );
        println!();
    }

    let regression = [
        (
            "Friedman #1 (non-linear)",
            datasets::make_friedman1(n, 8, 1.0, seed),
        ),
        (
            "linear, 10 features",
            datasets::make_regression(n, 10, 3.0, 5.0, seed).0,
        ),
    ];
    for (name, data) in &regression {
        if regressors.is_empty() {
            break;
        }
        println!(
            "── {name}: {} rows, {} features ──",
            data.nsamples(),
            data.nfeatures()
        );
        super::fit::report(models::compare(&regressors, data, folds, seed), "R²", false);
        println!();
    }
    println!(
        "{folds}-fold cross-validation, {:.1}s in total",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
