//! Data checks and the deterministic thread pool shared by the models.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use rubigo_core::{Dataset, Error, Matrix, Result, Rng, ensure};

/// Returns an error unless the dataset has records and all of them are finite.
pub(crate) fn check_records<T>(dataset: &Dataset<T>) -> Result<()> {
    dataset.ensure_samples(1)?;
    if dataset.records().is_finite() {
        Ok(())
    } else {
        Err(Error::invalid_parameter(
            "the records contain NaN or infinite values",
        ))
    }
}

/// [`check_records`] plus finite targets.
pub(crate) fn check_regression(dataset: &Dataset<f64>) -> Result<()> {
    check_records(dataset)?;
    ensure!(
        dataset.targets().iter().all(|t| t.is_finite()),
        "the targets contain NaN or infinite values"
    );
    Ok(())
}

/// The record matrix with one row per feature, so the tree builder reads each feature's
/// values contiguously.
pub(crate) fn columns<T>(dataset: &Dataset<T>) -> Matrix {
    dataset.records().transpose()
}

/// Index of the largest value (the first one on ties).
pub(crate) fn argmax(values: &[f64]) -> usize {
    values
        .iter()
        .enumerate()
        .fold((0, f64::NEG_INFINITY), |best, (i, &v)| {
            if v > best.1 { (i, v) } else { best }
        })
        .0
}

/// Resolves the `threads` hyperparameter: `None` means every available core.
pub(crate) fn thread_count(threads: Option<usize>) -> usize {
    threads.unwrap_or_else(|| thread::available_parallelism().map_or(1, |n| n.get()))
}

/// Runs `job(i, rng_i)` for `i in 0..n` on up to `threads` threads and returns the
/// results in index order.
///
/// Every job's generator is drawn from `seed` in index order before any work starts, so
/// the results do not depend on the number of threads or on scheduling.
pub(crate) fn parallel_map<T, F>(n: usize, threads: usize, seed: u64, job: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize, Rng) -> T + Sync,
{
    let mut master = Rng::new(seed);
    let rngs: Vec<Rng> = (0..n).map(|_| master.fork()).collect();
    let threads = threads.clamp(1, n.max(1));
    if threads == 1 {
        return rngs
            .into_iter()
            .enumerate()
            .map(|(i, r)| job(i, r))
            .collect();
    }

    let next = AtomicUsize::new(0);
    let mut results: Vec<(usize, T)> = thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break done;
                        }
                        done.push((i, job(i, rngs[i].clone())));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    });
    results.sort_unstable_by_key(|(i, _)| *i);
    results.into_iter().map(|(_, t)| t).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_map_is_ordered_and_thread_independent() {
        let run = |threads| parallel_map(37, threads, 5, |i, mut rng| (i, rng.next_u64()));
        let one = run(1);
        assert_eq!(one, run(4));
        assert_eq!(one, run(64));
        assert!(one.iter().enumerate().all(|(i, (j, _))| i == *j));
    }

    #[test]
    fn argmax_prefers_the_first_maximum() {
        assert_eq!(argmax(&[0.2, 0.5, 0.5]), 1);
        assert_eq!(argmax(&[1.0]), 0);
    }
}
