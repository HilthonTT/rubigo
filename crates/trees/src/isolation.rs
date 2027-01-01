//! Isolation forests: anomaly detection with random trees (Liu et al., 2008).
//!
//! Random splits separate an outlier from the rest after a few cuts, while a record in a
//! dense region needs many. The mean depth at which a record ends up alone is therefore a
//! measure of how normal it is, with no distances or densities to compute.

use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Fit, Matrix, ParamGuard, Predict, Result, Rng, ensure};

use crate::cart::random_threshold;
use crate::common::{check_records, parallel_map, thread_count};

/// Hyperparameters of an [`IsolationForest`].
///
/// Defaults: 100 trees on 256 records each, no contamination (a fixed threshold of 0.5),
/// seed 0, every core.
#[derive(Clone, Debug, PartialEq)]
pub struct IsolationForestParams {
    n_trees: usize,
    max_samples: usize,
    contamination: Option<f64>,
    seed: u64,
    threads: Option<usize>,
}

impl Default for IsolationForestParams {
    fn default() -> Self {
        Self {
            n_trees: 100,
            max_samples: 256,
            contamination: None,
            seed: 0,
            threads: None,
        }
    }
}

impl IsolationForestParams {
    /// Number of trees (at least 1).
    pub fn n_trees(mut self, n_trees: usize) -> Self {
        self.n_trees = n_trees;
        self
    }

    /// Records each tree is grown on, drawn without replacement (at least 2; all of them
    /// if the dataset is smaller). Small samples work well: they keep clusters of
    /// outliers from hiding each other.
    pub fn max_samples(mut self, max_samples: usize) -> Self {
        self.max_samples = max_samples;
        self
    }

    /// The expected share of outliers, in `(0, 0.5]`. The threshold is then set so that
    /// about this share of the training records is predicted to be one. `None` uses a
    /// score of 0.5, which is about that of a uniformly random record.
    pub fn contamination(mut self, contamination: Option<f64>) -> Self {
        self.contamination = contamination;
        self
    }

    /// Seed for the samples and splits.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Number of threads (`None`: every core). The forest is the same for any value.
    pub fn threads(mut self, threads: Option<usize>) -> Self {
        self.threads = threads;
        self
    }
}

impl ParamGuard for IsolationForestParams {
    fn check(&self) -> Result<()> {
        ensure!(self.n_trees >= 1, "n_trees must be at least 1");
        ensure!(self.max_samples >= 2, "max_samples must be at least 2");
        if let Some(c) = self.contamination {
            ensure!(
                c > 0.0 && c <= 0.5,
                "contamination must be in (0, 0.5], got {c}"
            );
        }
        ensure!(
            self.threads != Some(0),
            "threads must be at least 1 (or None for every core)"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Node {
    Split {
        feature: usize,
        threshold: f64,
        left: usize,
        right: usize,
    },
    /// The path length of the records that end here.
    Leaf(f64),
}

/// Mean path length of an unsuccessful search in a binary search tree of `n` records,
/// `2H(n − 1) − 2(n − 1)/n` with the harmonic number `H`: the depth still to be expected
/// below a leaf holding `n` records, and the yardstick for a whole tree.
fn expected_depth(n: usize) -> f64 {
    if n < 2 {
        return 0.0;
    }
    let harmonic: f64 = (1..n).map(|i| 1.0 / i as f64).sum();
    2.0 * harmonic - 2.0 * (n - 1) as f64 / n as f64
}

/// Grows one isolation tree; node 0 is the root.
fn grow(records: &Matrix, samples: Vec<usize>, rng: &mut Rng) -> Vec<Node> {
    // Deeper than an average leaf, a record is normal enough not to need its exact depth.
    let max_depth = (samples.len() as f64).log2().ceil() as usize;
    let mut features: Vec<usize> = (0..records.cols()).collect();
    let mut nodes = vec![Node::Leaf(0.0)];
    let mut stack = vec![(0, samples, 0)];
    while let Some((id, samples, depth)) = stack.pop() {
        let leaf = Node::Leaf(depth as f64 + expected_depth(samples.len()));
        nodes[id] = leaf;
        if depth >= max_depth || samples.len() < 2 {
            continue;
        }
        // The first feature, in random order, on which the records differ.
        rng.shuffle(&mut features);
        let split = features.iter().find_map(|&f| {
            let values = samples.iter().map(|&s| records[(s, f)]);
            let (low, high) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
            (low < high).then_some((f, low, high))
        });
        let Some((feature, low, high)) = split else {
            continue; // all equal
        };
        let threshold = random_threshold(low, high, rng);
        let (below, above): (Vec<usize>, Vec<usize>) = samples
            .into_iter()
            .partition(|&s| records[(s, feature)] <= threshold);
        let (left, right) = (nodes.len(), nodes.len() + 1);
        nodes.extend([Node::Leaf(0.0), Node::Leaf(0.0)]);
        nodes[id] = Node::Split {
            feature,
            threshold,
            left,
            right,
        };
        stack.push((right, above, depth + 1));
        stack.push((left, below, depth + 1));
    }
    nodes
}

fn path_length(nodes: &[Node], row: &[f64]) -> f64 {
    let mut id = 0;
    loop {
        match nodes[id] {
            Node::Leaf(length) => return length,
            Node::Split {
                feature,
                threshold,
                left,
                right,
            } => {
                id = if row[feature] <= threshold {
                    left
                } else {
                    right
                }
            }
        }
    }
}

impl<T> Fit<T> for IsolationForestParams {
    type Object = IsolationForest;

    /// Learns from the records alone; the targets are ignored.
    ///
    /// # Errors
    ///
    /// Invalid hyperparameters, fewer than two records, or non-finite values.
    fn fit(&self, dataset: &Dataset<T>) -> Result<IsolationForest> {
        self.check()?;
        dataset.ensure_samples(2)?;
        check_records(dataset)?;
        let records = dataset.records();
        let n = records.rows();
        let m = self.max_samples.min(n);
        let trees = parallel_map(
            self.n_trees,
            thread_count(self.threads),
            self.seed,
            |_, mut rng| {
                let samples = rng.sample_indices(n, m);
                grow(records, samples, &mut rng)
            },
        );
        let mut forest = IsolationForest {
            trees,
            n_features: records.cols(),
            scale: expected_depth(m),
            threshold: 0.5,
        };
        if let Some(contamination) = self.contamination {
            let mut scores = forest.score_samples(records);
            scores.sort_by(|a, b| b.total_cmp(a));
            // Halfway between the last outlier and the first inlier.
            let outliers = ((contamination * n as f64).round() as usize).clamp(1, n - 1);
            forest.threshold = scores[outliers - 1] / 2.0 + scores[outliers] / 2.0;
        }
        Ok(forest)
    }
}

/// A fitted isolation forest. [`Predict<bool>`] tells whether a record is an outlier.
///
/// ```
/// use rubigo_core::datasets::make_blobs;
/// use rubigo_core::prelude::*;
/// use rubigo_trees::IsolationForest;
///
/// let data = make_blobs(300, 1, 2, 1.0, 1);
/// let forest = IsolationForest::params().contamination(Some(0.02)).fit(&data)?;
/// let centre = data.records().column_means();
/// let far = vec![centre[0] + 50.0, centre[1]];
/// assert_eq!(forest.predict(&Matrix::from_rows(&[centre, far])), [false, true]);
/// # Ok::<(), rubigo_core::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct IsolationForest {
    trees: Vec<Vec<Node>>,
    n_features: usize,
    /// Expected path length in a tree, which the measured ones are compared with.
    scale: f64,
    threshold: f64,
}

impl IsolationForest {
    pub fn params() -> IsolationForestParams {
        IsolationForestParams::default()
    }

    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Records scoring above this are predicted to be outliers.
    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    /// The anomaly score of every record, in `(0, 1]`: `2^(−mean path length / expected
    /// path length)`. Near 1 is a clear outlier, well below 0.5 is normal. (scikit-learn
    /// returns the negative of this.)
    ///
    /// # Panics
    ///
    /// If `records` does not have the number of features the forest was fitted on.
    pub fn score_samples(&self, records: &Matrix) -> Vec<f64> {
        assert_features(records, self.n_features);
        records
            .iter_rows()
            .map(|row| {
                let total: f64 = self.trees.iter().map(|t| path_length(t, row)).sum();
                (-(total / self.trees.len() as f64) / self.scale).exp2()
            })
            .collect()
    }
}

impl Predict<bool> for IsolationForest {
    /// Whether each record is an outlier: its score exceeds the
    /// [`threshold`](IsolationForest::threshold).
    fn predict(&self, records: &Matrix) -> Vec<bool> {
        self.score_samples(records)
            .into_iter()
            .map(|score| score > self.threshold)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::datasets::make_blobs;
    use rubigo_core::metrics::roc_auc;

    /// 300 normal records and 15 scattered far around them (label 1).
    fn with_outliers() -> Dataset<usize> {
        let mut rng = Rng::new(9);
        let mut rows: Vec<Vec<f64>> = (0..300)
            .map(|_| (0..3).map(|_| rng.gaussian(0.0, 1.0)).collect())
            .collect();
        for i in 0..15 {
            let mut row: Vec<f64> = (0..3).map(|_| rng.uniform(-9.0, 9.0)).collect();
            row[i % 3] = if i % 2 == 0 { 8.0 } else { -8.0 };
            rows.push(row);
        }
        let labels = (0..315).map(|i| usize::from(i >= 300)).collect();
        Dataset::new(Matrix::from_rows(&rows), labels)
    }

    #[test]
    fn expected_depth_matches_known_values() {
        assert_eq!(expected_depth(1), 0.0);
        assert_eq!(expected_depth(2), 1.0);
        assert!((expected_depth(3) - 5.0 / 3.0).abs() < 1e-12);
        assert!((expected_depth(256) - 10.248689926).abs() < 1e-8);
    }

    #[test]
    fn outliers_score_higher_and_contamination_sets_their_share() {
        let data = with_outliers();
        let forest = IsolationForest::params()
            .contamination(Some(15.0 / 315.0))
            .fit(&data)
            .unwrap();
        let scores = forest.score_samples(data.records());
        assert!(scores.iter().all(|s| *s > 0.0 && *s <= 1.0));
        assert!(roc_auc(data.targets(), &scores) > 0.98);
        let flagged = forest.predict(data.records());
        assert_eq!(flagged.iter().filter(|f| **f).count(), 15);
    }

    #[test]
    fn the_forest_does_not_depend_on_the_number_of_threads() {
        let data = make_blobs(100, 2, 2, 1.0, 3);
        let params = IsolationForest::params().n_trees(20).seed(5);
        let one = params.clone().threads(Some(1)).fit(&data).unwrap();
        assert_eq!(one, params.clone().threads(Some(4)).fit(&data).unwrap());
        assert_ne!(one, params.seed(6).fit(&data).unwrap());
    }

    #[test]
    fn identical_records_are_all_normal() {
        let forest = IsolationForest::params()
            .fit(&Dataset::from(Matrix::zeros(50, 2)))
            .unwrap();
        let scores = forest.score_samples(&Matrix::zeros(1, 2));
        assert!((scores[0] - 0.5).abs() < 1e-12);
        assert_eq!(forest.predict(&Matrix::zeros(1, 2)), [false]);
    }

    #[test]
    fn rejects_bad_input() {
        let data = make_blobs(20, 2, 2, 1.0, 3);
        for params in [
            IsolationForest::params().n_trees(0),
            IsolationForest::params().max_samples(1),
            IsolationForest::params().contamination(Some(0.0)),
            IsolationForest::params().contamination(Some(0.6)),
            IsolationForest::params().contamination(Some(f64::NAN)),
            IsolationForest::params().threads(Some(0)),
        ] {
            assert!(params.fit(&data).is_err());
        }
        let one = Dataset::from(Matrix::zeros(1, 2));
        assert!(IsolationForest::params().fit(&one).is_err());
        let nan = Dataset::from(Matrix::from_rows(&[[f64::NAN], [1.0]]));
        assert!(IsolationForest::params().fit(&nan).is_err());
    }
}
