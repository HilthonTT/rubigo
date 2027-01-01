//! DBSCAN: density-based clustering with noise.

use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Distance, Fit, Matrix, ParamGuard, Predict, Result, ensure};

use crate::{ensure_finite, parallel_map};

/// Hyperparameters of [`Dbscan`].
///
/// | Setter | Default | Meaning |
/// |--------|---------|---------|
/// | [`eps`](Self::eps) | 0.5 | neighbourhood radius |
/// | [`min_points`](Self::min_points) | 5 | neighbours (the record itself included) that make a core sample |
/// | [`distance`](Self::distance) | [`Distance::Euclidean`] | metric for the neighbourhood |
#[derive(Clone, Debug)]
pub struct DbscanParams {
    eps: f64,
    min_points: usize,
    distance: Distance,
}

impl Default for DbscanParams {
    fn default() -> Self {
        Self {
            eps: 0.5,
            min_points: 5,
            distance: Distance::Euclidean,
        }
    }
}

impl DbscanParams {
    /// Two records are neighbours when their distance is at most `eps` (> 0).
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// A record is a *core sample* when at least `min_points` records, itself
    /// included, lie within `eps` of it. `1` makes every record a core sample.
    pub fn min_points(mut self, min_points: usize) -> Self {
        self.min_points = min_points;
        self
    }

    /// The metric measuring `eps`.
    pub fn distance(mut self, distance: Distance) -> Self {
        self.distance = distance;
        self
    }
}

impl ParamGuard for DbscanParams {
    fn check(&self) -> Result<()> {
        ensure!(
            self.eps.is_finite() && self.eps > 0.0,
            "eps must be a finite positive number, got {}",
            self.eps
        );
        ensure!(self.min_points >= 1, "min_points must be at least 1");
        if let Distance::Minkowski(p) = self.distance {
            ensure!(
                p.is_finite() && p >= 1.0,
                "Minkowski p must be at least 1, got {p}"
            );
        }
        Ok(())
    }
}

impl<T> Fit<T> for DbscanParams {
    type Object = Dbscan;

    /// Clusters the dataset's records; its targets are ignored.
    ///
    /// Neighbourhoods are found by brute force: O(n²) distance evaluations (spread
    /// over all cores) and memory proportional to the total number of neighbour pairs.
    ///
    /// # Errors
    ///
    /// Invalid hyperparameters, an empty dataset or non-finite values.
    fn fit(&self, dataset: &Dataset<T>) -> Result<Dbscan> {
        self.check()?;
        dataset.ensure_samples(1)?;
        let x = dataset.records();
        ensure_finite(x)?;

        let n = x.rows();
        let neighbours: Vec<Vec<usize>> = parallel_map(n, |i| {
            (0..n)
                // A record is always its own neighbour, although the cosine distance of a
                // zero vector to itself is 1.
                .filter(|&j| j == i || self.distance.distance(x.row(i), x.row(j)) <= self.eps)
                .collect()
        });
        let is_core: Vec<bool> = neighbours
            .iter()
            .map(|list| list.len() >= self.min_points)
            .collect();

        // Grow a cluster from every unvisited core sample, in index order, so the
        // labelling is deterministic. Border records join the first cluster to reach them.
        let mut labels: Vec<Option<usize>> = vec![None; n];
        let mut n_clusters = 0;
        let mut stack = Vec::new();
        for seed in 0..n {
            if !is_core[seed] || labels[seed].is_some() {
                continue;
            }
            labels[seed] = Some(n_clusters);
            stack.push(seed);
            while let Some(i) = stack.pop() {
                for &j in &neighbours[i] {
                    if labels[j].is_none() {
                        labels[j] = Some(n_clusters);
                        if is_core[j] {
                            stack.push(j);
                        }
                    }
                }
            }
            n_clusters += 1;
        }

        let core_samples: Vec<usize> = (0..n).filter(|&i| is_core[i]).collect();
        Ok(Dbscan {
            core_records: x.select_rows(&core_samples),
            core_labels: core_samples
                .iter()
                .map(|&i| labels[i].expect("core samples are clustered"))
                .collect(),
            labels,
            n_clusters,
            core_samples,
            eps: self.eps,
            distance: self.distance,
        })
    }
}

/// A fitted DBSCAN clustering (Ester et al., 1996).
///
/// Clusters are maximal sets of records connected through *core samples* (records with
/// at least `min_points` neighbours within `eps`); records reachable from no core
/// sample are noise and labelled `None`. Clusters are numbered in order of their
/// lowest-index core sample.
///
/// DBSCAN is transductive — the clustering describes the training records — but
/// [`Predict<Option<usize>>`] extends it to new records the way the training border
/// points were assigned: a record joins the cluster of the nearest core sample within
/// `eps`, or is noise. Prediction does not create clusters or merge existing ones.
#[derive(Clone, Debug)]
pub struct Dbscan {
    labels: Vec<Option<usize>>,
    n_clusters: usize,
    core_samples: Vec<usize>,
    core_records: Matrix,
    core_labels: Vec<usize>,
    eps: f64,
    distance: Distance,
}

impl Dbscan {
    /// Default hyperparameters; see [`DbscanParams`].
    pub fn params() -> DbscanParams {
        DbscanParams::default()
    }

    /// The cluster of every training record, `None` for noise.
    pub fn labels(&self) -> &[Option<usize>] {
        &self.labels
    }

    /// Number of clusters found (noise not counted).
    pub fn n_clusters(&self) -> usize {
        self.n_clusters
    }

    /// Indices of the training records that are core samples, in increasing order.
    pub fn core_samples(&self) -> &[usize] {
        &self.core_samples
    }

    /// Number of training records labelled as noise.
    pub fn n_noise(&self) -> usize {
        self.labels.iter().filter(|l| l.is_none()).count()
    }
}

impl Predict<Option<usize>> for Dbscan {
    /// The cluster of the nearest core sample within `eps`, or `None` (noise).
    fn predict(&self, records: &Matrix) -> Vec<Option<usize>> {
        assert_features(records, self.core_records.cols());
        records
            .iter_rows()
            .map(|row| {
                self.core_records
                    .iter_rows()
                    .zip(&self.core_labels)
                    .map(|(core, &label)| (self.distance.distance(row, core), label))
                    .filter(|&(d, _)| d <= self.eps)
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|(_, label)| label)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::Error;
    use rubigo_core::datasets::{make_blobs, make_moons};
    use rubigo_core::metrics::adjusted_rand_index;

    fn flatten(labels: &[Option<usize>]) -> Vec<usize> {
        labels.iter().map(|l| l.map_or(0, |c| c + 1)).collect()
    }

    #[test]
    fn separates_moons_that_kmeans_cannot() {
        let data = make_moons(300, 0.05, 2);
        let model = Dbscan::params().eps(0.2).min_points(5).fit(&data).unwrap();
        assert_eq!(model.n_clusters(), 2);
        assert!(model.n_noise() <= 3, "{} noise points", model.n_noise());
        let ari = adjusted_rand_index(&flatten(model.labels()), data.targets());
        assert!(ari > 0.97, "ARI {ari}");
    }

    #[test]
    fn recovers_blobs() {
        let data = make_blobs(300, 3, 2, 0.3, 6);
        let model = Dbscan::params().eps(0.6).fit(&data).unwrap();
        assert_eq!(model.n_clusters(), 3);
        let ari = adjusted_rand_index(&flatten(model.labels()), data.targets());
        assert!(ari > 0.98, "ARI {ari}");
    }

    #[test]
    fn hand_built_example_with_noise_and_border() {
        let x = Matrix::from_rows(&[
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [10.0, 10.0], // noise
            [2.0, 0.0],   // border: one neighbour (2) besides itself
            [20.0, 20.0],
            [20.0, 21.0],
            [21.0, 20.0],
        ]);
        let model = Dbscan::params()
            .eps(1.5)
            .min_points(3)
            .fit(&Dataset::from(x))
            .unwrap();
        assert_eq!(
            model.labels(),
            &[
                Some(0),
                Some(0),
                Some(0),
                None,
                Some(0),
                Some(1),
                Some(1),
                Some(1)
            ]
        );
        assert_eq!(model.core_samples(), &[0, 1, 2, 5, 6, 7]);
        assert_eq!(model.n_clusters(), 2);
        assert_eq!(model.n_noise(), 1);

        let new = Matrix::from_rows(&[[0.5, 0.5], [20.5, 20.0], [50.0, 50.0], [2.9, 0.0]]);
        // (2.9, 0) is within eps of the border record (2, 0) but of no core sample.
        assert_eq!(model.predict(&new), vec![Some(0), Some(1), None, None]);
    }

    #[test]
    fn other_metrics_and_edge_cases() {
        let x = Matrix::from_rows(&[[0.0, 0.0], [1.0, 1.0], [5.0, 5.0]]);
        // Manhattan distance of 2 between the first two records.
        let manhattan = Dbscan::params()
            .eps(1.5)
            .min_points(2)
            .distance(Distance::Manhattan)
            .fit(&Dataset::from(x.clone()))
            .unwrap();
        assert_eq!(manhattan.n_clusters(), 0);
        let chebyshev = Dbscan::params()
            .eps(1.5)
            .min_points(2)
            .distance(Distance::Chebyshev)
            .fit(&Dataset::from(x))
            .unwrap();
        assert_eq!(chebyshev.labels(), &[Some(0), Some(0), None]);

        let single = Dbscan::params()
            .min_points(1)
            .fit(&Dataset::from(Matrix::from_rows(&[[3.0]])))
            .unwrap();
        assert_eq!(single.labels(), &[Some(0)]);

        let duplicates = Dbscan::params()
            .fit(&Dataset::from(Matrix::filled(6, 2, 1.0)))
            .unwrap();
        assert_eq!(duplicates.labels(), &[Some(0); 6]);
    }

    #[test]
    fn rejects_bad_input() {
        let data = Dataset::from(Matrix::from_rows(&[[0.0], [1.0]]));
        for params in [
            Dbscan::params().eps(0.0),
            Dbscan::params().eps(f64::INFINITY),
            Dbscan::params().min_points(0),
            Dbscan::params().distance(Distance::Minkowski(0.5)),
        ] {
            assert!(matches!(params.fit(&data), Err(Error::InvalidParameter(_))));
        }
        assert!(matches!(
            Dbscan::params().fit(&Dataset::from(Matrix::zeros(0, 1))),
            Err(Error::EmptyDataset)
        ));
        let inf = Dataset::from(Matrix::from_rows(&[[f64::INFINITY]]));
        assert!(Dbscan::params().fit(&inf).is_err());
    }

    #[test]
    fn a_zero_vector_is_its_own_neighbour_under_cosine_distance() {
        let x = Matrix::from_rows(&[[0.0, 0.0], [1.0, 0.0]]);
        let model = Dbscan::params()
            .distance(Distance::Cosine)
            .eps(0.1)
            .min_points(1)
            .fit(&Dataset::from(x))
            .unwrap();
        assert_eq!(model.labels(), [Some(0), Some(1)]);
    }
}
