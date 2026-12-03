//! k-means: Lloyd's algorithm with k-means++ seeding.

use rubigo_core::matrix::squared_euclidean;
use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Fit, Matrix, ParamGuard, Predict, Result, Rng, Transformer, ensure};

use crate::{ensure_finite, nearest, parallel_map};

/// How [`KMeans`] picks its starting centroids.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KMeansInit {
    /// Greedy k-means++ (Arthur & Vassilvitskii, 2007): each new centroid is drawn with
    /// probability proportional to its squared distance from the nearest centroid so
    /// far, keeping the best of `2 + ln k` candidates. Spreads the centroids out.
    #[default]
    KMeansPlusPlus,
    /// `k` distinct records chosen uniformly at random.
    Random,
}

/// Hyperparameters of [`KMeans`].
///
/// | Setter | Default | Meaning |
/// |--------|---------|---------|
/// | [`n_clusters`](Self::n_clusters) | 8 | number of clusters `k` |
/// | [`init`](Self::init) | [`KMeansInit::KMeansPlusPlus`] | how centroids are seeded |
/// | [`n_init`](Self::n_init) | 10 | independent runs; the lowest inertia wins |
/// | [`max_iter`](Self::max_iter) | 300 | Lloyd iterations per run |
/// | [`tol`](Self::tol) | 1e-4 | convergence threshold on centroid movement |
/// | [`seed`](Self::seed) | 0 | random seed |
#[derive(Clone, Debug)]
pub struct KMeansParams {
    n_clusters: usize,
    init: KMeansInit,
    n_init: usize,
    max_iter: usize,
    tol: f64,
    seed: u64,
}

impl Default for KMeansParams {
    fn default() -> Self {
        Self {
            n_clusters: 8,
            init: KMeansInit::default(),
            n_init: 10,
            max_iter: 300,
            tol: 1e-4,
            seed: 0,
        }
    }
}

impl KMeansParams {
    /// Number of clusters (at least 1, at most the number of records).
    pub fn n_clusters(mut self, n_clusters: usize) -> Self {
        self.n_clusters = n_clusters;
        self
    }

    /// How the starting centroids are chosen.
    pub fn init(mut self, init: KMeansInit) -> Self {
        self.init = init;
        self
    }

    /// Number of runs from different starting centroids; the one with the lowest
    /// inertia is kept. Runs execute in parallel.
    pub fn n_init(mut self, n_init: usize) -> Self {
        self.n_init = n_init;
        self
    }

    /// Maximum number of Lloyd iterations in each run.
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// A run stops once the summed squared movement of the centroids in one iteration
    /// is at most `tol` times the mean per-feature variance of the data (the
    /// scikit-learn convention, which makes `tol` independent of the data's scale).
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Seed for centroid initialisation; the same seed gives the same model.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

impl ParamGuard for KMeansParams {
    fn check(&self) -> Result<()> {
        ensure!(self.n_clusters >= 1, "n_clusters must be at least 1");
        ensure!(self.n_init >= 1, "n_init must be at least 1");
        ensure!(self.max_iter >= 1, "max_iter must be at least 1");
        ensure!(
            self.tol.is_finite() && self.tol >= 0.0,
            "tol must be a finite non-negative number, got {}",
            self.tol
        );
        Ok(())
    }
}

impl<T> Fit<T> for KMeansParams {
    type Object = KMeans;

    /// Clusters the dataset's records; its targets are ignored.
    ///
    /// # Errors
    ///
    /// Invalid hyperparameters, an empty dataset, fewer records than `n_clusters`, or
    /// non-finite values.
    fn fit(&self, dataset: &Dataset<T>) -> Result<KMeans> {
        self.check()?;
        dataset.ensure_samples(self.n_clusters)?;
        let records = dataset.records();
        ensure_finite(records)?;

        let variances = records.column_variances(0);
        let mean_variance = variances.iter().sum::<f64>() / variances.len().max(1) as f64;
        let threshold = self.tol * mean_variance;

        let mut rng = Rng::new(self.seed);
        let rngs: Vec<Rng> = (0..self.n_init).map(|_| rng.fork()).collect();
        let runs = parallel_map(self.n_init, |r| {
            self.run(records, rngs[r].clone(), threshold)
        });
        // `min_by` keeps the first of equal elements, so ties go to the earliest run.
        Ok(runs
            .into_iter()
            .min_by(|a, b| a.inertia.total_cmp(&b.inertia))
            .expect("n_init is at least 1"))
    }
}

impl KMeansParams {
    /// One complete run of Lloyd's algorithm from fresh centroids.
    fn run(&self, x: &Matrix, mut rng: Rng, threshold: f64) -> KMeans {
        let k = self.n_clusters;
        let mut centroids = match self.init {
            KMeansInit::KMeansPlusPlus => plus_plus(x, k, &mut rng),
            KMeansInit::Random => x.select_rows(&rng.sample_indices(x.rows(), k)),
        };
        let mut labels = vec![0; x.rows()];
        let mut distances = vec![0.0; x.rows()];
        let mut n_iter = 0;
        for iteration in 1..=self.max_iter {
            n_iter = iteration;
            assign(x, &centroids, &mut labels, &mut distances);
            let updated = update(x, &centroids, &labels, &distances);
            let shift: f64 = centroids
                .iter_rows()
                .zip(updated.iter_rows())
                .map(|(a, b)| squared_euclidean(a, b))
                .sum();
            centroids = updated;
            if shift <= threshold {
                break;
            }
        }
        // Labels and inertia must describe the final centroids.
        let inertia = assign(x, &centroids, &mut labels, &mut distances);
        KMeans {
            centroids,
            labels,
            inertia,
            n_iter,
        }
    }
}

/// Greedy k-means++ seeding.
fn plus_plus(x: &Matrix, k: usize, rng: &mut Rng) -> Matrix {
    let n = x.rows();
    let trials = 2 + (k as f64).ln() as usize;
    let distances_to = |c: usize| -> Vec<f64> {
        x.iter_rows()
            .map(|row| squared_euclidean(row, x.row(c)))
            .collect()
    };
    let mut chosen = vec![rng.below(n)];
    let mut closest = distances_to(chosen[0]);
    while chosen.len() < k {
        let total: f64 = closest.iter().sum();
        let mut best: Option<(usize, f64, Vec<f64>)> = None;
        for _ in 0..trials {
            // When every record already sits on a centroid (duplicates), any one will do.
            let candidate = if total > 0.0 {
                rng.weighted_index(&closest)
            } else {
                rng.below(n)
            };
            let merged: Vec<f64> = closest
                .iter()
                .zip(distances_to(candidate))
                .map(|(&a, b)| a.min(b))
                .collect();
            let potential: f64 = merged.iter().sum();
            if best.as_ref().is_none_or(|(_, p, _)| potential < *p) {
                best = Some((candidate, potential, merged));
            }
        }
        let (candidate, _, merged) = best.expect("at least two trials");
        chosen.push(candidate);
        closest = merged;
    }
    x.select_rows(&chosen)
}

/// Assigns every record to its nearest centroid; returns the inertia.
fn assign(x: &Matrix, centroids: &Matrix, labels: &mut [usize], distances: &mut [f64]) -> f64 {
    for ((row, label), distance) in x
        .iter_rows()
        .zip(labels.iter_mut())
        .zip(distances.iter_mut())
    {
        (*label, *distance) = nearest(row, centroids);
    }
    distances.iter().sum()
}

/// New centroids: the mean of each cluster. An empty cluster is moved onto the record
/// farthest from its own centroid (taken from a cluster that can spare it).
fn update(x: &Matrix, old: &Matrix, labels: &[usize], distances: &[f64]) -> Matrix {
    let (k, d) = old.shape();
    let mut sums = Matrix::zeros(k, d);
    let mut counts = vec![0usize; k];
    for (row, &label) in x.iter_rows().zip(labels) {
        counts[label] += 1;
        for (s, v) in sums.row_mut(label).iter_mut().zip(row) {
            *s += v;
        }
    }

    let empty: Vec<usize> = (0..k).filter(|&c| counts[c] == 0).collect();
    if !empty.is_empty() {
        let mut farthest: Vec<usize> = (0..x.rows()).collect();
        farthest.sort_by(|&a, &b| distances[b].total_cmp(&distances[a]).then(a.cmp(&b)));
        let mut farthest = farthest.into_iter();
        for cluster in empty {
            let Some(i) = farthest.by_ref().find(|&i| counts[labels[i]] > 1) else {
                break; // every record is alone in its cluster: keep the old centroid
            };
            let donor = labels[i];
            counts[donor] -= 1;
            for (s, v) in sums.row_mut(donor).iter_mut().zip(x.row(i)) {
                *s -= v;
            }
            counts[cluster] = 1;
            sums.row_mut(cluster).copy_from_slice(x.row(i));
        }
    }

    Matrix::from_fn(k, d, |c, j| {
        if counts[c] == 0 {
            old[(c, j)]
        } else {
            sums[(c, j)] / counts[c] as f64
        }
    })
}

/// A fitted k-means model: `k` centroids, each record belonging to the nearest one.
///
/// Implements [`Predict<usize>`] (index of the nearest centroid) and [`Transformer`]
/// (Euclidean distance to every centroid, one column per cluster).
#[derive(Clone, Debug)]
pub struct KMeans {
    centroids: Matrix,
    labels: Vec<usize>,
    inertia: f64,
    n_iter: usize,
}

impl KMeans {
    /// Default hyperparameters; see [`KMeansParams`].
    pub fn params() -> KMeansParams {
        KMeansParams::default()
    }

    /// The cluster centres, one row per cluster (`n_clusters × n_features`).
    pub fn centroids(&self) -> &Matrix {
        &self.centroids
    }

    /// Number of clusters.
    pub fn n_clusters(&self) -> usize {
        self.centroids.rows()
    }

    /// The cluster of every training record.
    pub fn labels(&self) -> &[usize] {
        &self.labels
    }

    /// Sum of squared distances from the training records to their centroids.
    pub fn inertia(&self) -> f64 {
        self.inertia
    }

    /// Lloyd iterations run by the best of the `n_init` runs.
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }
}

impl Predict<usize> for KMeans {
    /// The index of the nearest centroid for each record.
    fn predict(&self, records: &Matrix) -> Vec<usize> {
        assert_features(records, self.centroids.cols());
        records
            .iter_rows()
            .map(|row| nearest(row, &self.centroids).0)
            .collect()
    }
}

impl Transformer for KMeans {
    /// Euclidean distance from each record (row) to each centroid (column).
    fn transform(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.centroids.cols());
        Matrix::from_fn(records.rows(), self.n_clusters(), |r, c| {
            squared_euclidean(records.row(r), self.centroids.row(c)).sqrt()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::Error;
    use rubigo_core::datasets::make_blobs;
    use rubigo_core::metrics::adjusted_rand_index;

    #[test]
    fn recovers_well_separated_blobs() {
        let data = make_blobs(400, 4, 3, 0.6, 3);
        for init in [KMeansInit::KMeansPlusPlus, KMeansInit::Random] {
            let model = KMeans::params()
                .n_clusters(4)
                .init(init)
                .fit(&data)
                .unwrap();
            let ari = adjusted_rand_index(model.labels(), data.targets());
            assert!(ari > 0.99, "{init:?}: ARI {ari}");
            assert_eq!(model.predict(data.records()), model.labels());
            assert!(model.n_iter() >= 1 && model.n_iter() <= 300);
        }
    }

    #[test]
    fn inertia_matches_labels_and_centroids() {
        let data = make_blobs(200, 3, 2, 1.0, 5);
        let model = KMeans::params().n_clusters(3).fit(&data).unwrap();
        let expected: f64 = data
            .records()
            .iter_rows()
            .zip(model.labels())
            .map(|(row, &l)| squared_euclidean(row, model.centroids().row(l)))
            .sum();
        assert!((model.inertia() - expected).abs() < 1e-9);
        // Each centroid is the mean of its members.
        for c in 0..3 {
            let members: Vec<usize> = (0..200).filter(|&i| model.labels()[i] == c).collect();
            let mean = data.records().select_rows(&members).column_means();
            for (a, b) in mean.iter().zip(model.centroids().row(c)) {
                assert!((a - b).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn transform_gives_distances_to_centroids() {
        let x = Matrix::from_rows(&[[0.0, 0.0], [0.0, 1.0], [10.0, 0.0], [10.0, 1.0]]);
        let model = KMeans::params()
            .n_clusters(2)
            .fit(&Dataset::from(x))
            .unwrap();
        let distances = model.transform(&Matrix::from_rows(&[[5.0, 0.5]]));
        assert_eq!(distances.shape(), (1, 2));
        assert!((distances[(0, 0)] - 5.0).abs() < 1e-12);
        assert!((distances[(0, 1)] - 5.0).abs() < 1e-12);
        assert!((model.inertia() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn same_seed_same_model() {
        let data = make_blobs(300, 5, 4, 2.0, 11);
        let fit = |seed| {
            KMeans::params()
                .n_clusters(5)
                .seed(seed)
                .fit(&data)
                .unwrap()
        };
        let (a, b) = (fit(9), fit(9));
        assert_eq!(a.centroids(), b.centroids());
        assert_eq!(a.labels(), b.labels());
        assert_eq!(a.inertia(), b.inertia());
    }

    #[test]
    fn more_runs_never_hurt() {
        let data = make_blobs(300, 6, 2, 2.5, 4);
        let one = KMeans::params()
            .n_clusters(6)
            .n_init(1)
            .init(KMeansInit::Random);
        let many = one.clone().n_init(10);
        assert!(many.fit(&data).unwrap().inertia() <= one.fit(&data).unwrap().inertia());
    }

    #[test]
    fn duplicates_and_k_equal_to_n() {
        // Three distinct points, five clusters: some clusters must end up on duplicates.
        let x = Matrix::from_rows(&[[1.0], [1.0], [1.0], [5.0], [9.0]]);
        let model = KMeans::params()
            .n_clusters(5)
            .fit(&Dataset::from(x.clone()))
            .unwrap();
        assert_eq!(model.inertia(), 0.0);
        assert!(model.centroids().is_finite());

        let single = KMeans::params()
            .n_clusters(1)
            .fit(&Dataset::from(Matrix::from_rows(&[[2.0, 3.0]])))
            .unwrap();
        assert_eq!(single.centroids().row(0), &[2.0, 3.0]);
        assert_eq!(single.labels(), &[0]);
    }

    #[test]
    fn empty_cluster_is_relocated() {
        // Random init may put two centroids in one blob; relocation must still find
        // three non-empty clusters.
        let x = Matrix::from_rows(&[[0.0], [0.1], [0.2], [50.0], [50.1], [100.0], [100.1]]);
        let model = KMeans::params()
            .n_clusters(3)
            .init(KMeansInit::Random)
            .fit(&Dataset::from(x))
            .unwrap();
        let mut seen = model.labels().to_vec();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 3);
    }

    #[test]
    fn rejects_bad_input() {
        let data = Dataset::from(Matrix::from_rows(&[[0.0], [1.0]]));
        for params in [
            KMeans::params().n_clusters(0),
            KMeans::params().n_init(0),
            KMeans::params().max_iter(0),
            KMeans::params().tol(-1.0),
            KMeans::params().tol(f64::NAN),
        ] {
            assert!(matches!(params.fit(&data), Err(Error::InvalidParameter(_))));
        }
        assert!(matches!(
            KMeans::params().n_clusters(3).fit(&data),
            Err(Error::Shape(_))
        ));
        assert!(matches!(
            KMeans::params().fit(&Dataset::from(Matrix::zeros(0, 2))),
            Err(Error::EmptyDataset)
        ));
        let nan = Dataset::from(Matrix::from_rows(&[[0.0], [f64::NAN]]));
        assert!(KMeans::params().n_clusters(1).fit(&nan).is_err());
    }

    #[test]
    #[should_panic(expected = "fitted on 2 features")]
    fn predict_checks_width() {
        let model = KMeans::params()
            .n_clusters(1)
            .fit(&Dataset::from(Matrix::from_rows(&[[0.0, 1.0]])))
            .unwrap();
        model.predict(&Matrix::zeros(1, 3));
    }
}
