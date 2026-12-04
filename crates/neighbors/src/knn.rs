//! k-nearest-neighbour classification and regression.

use rubigo_core::traits::assert_features;
use rubigo_core::{
    Dataset, Distance, Fit, Matrix, ParamGuard, Predict, PredictProba, Result, ensure,
};

use crate::common::{check_distance, check_finite};
use crate::{BruteForce, KdTree, NearestNeighbors, Neighbor};

/// How the `k` neighbours' votes (or targets) are weighted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Weights {
    /// Every neighbour counts the same.
    #[default]
    Uniform,
    /// Neighbours count `1 / distance`. Neighbours at distance 0 (exact matches), if
    /// any, decide alone with equal weight.
    Distance,
}

/// Which search structure answers the neighbour queries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Algorithm {
    /// A k-d tree for coordinate-bounded metrics with at most 15 features, otherwise
    /// brute force.
    #[default]
    Auto,
    /// Always a [`KdTree`] (not available with cosine distance).
    KdTree,
    /// Always [`BruteForce`].
    BruteForce,
}

/// Largest number of features for which [`Algorithm::Auto`] picks a k-d tree.
const AUTO_KD_TREE_MAX_FEATURES: usize = 15;

/// The hyperparameters shared by both models.
#[derive(Clone, Debug, PartialEq)]
struct Settings {
    k: usize,
    weights: Weights,
    distance: Distance,
    algorithm: Algorithm,
    leaf_size: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            k: 5,
            weights: Weights::Uniform,
            distance: Distance::Euclidean,
            algorithm: Algorithm::Auto,
            leaf_size: KdTree::DEFAULT_LEAF_SIZE,
        }
    }
}

impl Settings {
    fn check(&self) -> Result<()> {
        ensure!(self.k >= 1, "k must be at least 1, got 0");
        ensure!(self.leaf_size >= 1, "leaf_size must be at least 1, got 0");
        check_distance(self.distance)?;
        ensure!(
            !(self.algorithm == Algorithm::KdTree && !self.distance.is_coordinate_bounded()),
            "a k-d tree cannot prune with {:?} distance; use Algorithm::BruteForce or Auto",
            self.distance
        );
        Ok(())
    }

    /// Validates the records against the settings and builds the searcher.
    fn index<T>(&self, dataset: &Dataset<T>) -> Result<Searcher> {
        dataset.ensure_samples(self.k)?;
        check_finite(dataset.records())?;
        let records = dataset.records().clone();
        let use_tree = match self.algorithm {
            Algorithm::KdTree => true,
            Algorithm::BruteForce => false,
            Algorithm::Auto => {
                self.distance.is_coordinate_bounded() && records.cols() <= AUTO_KD_TREE_MAX_FEATURES
            }
        };
        Ok(if use_tree {
            Searcher::KdTree(KdTree::with_leaf_size(records, self.leaf_size))
        } else {
            Searcher::BruteForce(BruteForce::new(records))
        })
    }
}

/// The fitted search structure.
#[derive(Clone, Debug, PartialEq)]
enum Searcher {
    KdTree(KdTree),
    BruteForce(BruteForce),
}

impl Searcher {
    fn as_dyn(&self) -> &dyn NearestNeighbors {
        match self {
            Searcher::KdTree(t) => t,
            Searcher::BruteForce(b) => b,
        }
    }

    fn algorithm(&self) -> Algorithm {
        match self {
            Searcher::KdTree(_) => Algorithm::KdTree,
            Searcher::BruteForce(_) => Algorithm::BruteForce,
        }
    }
}

/// Defines a params struct wrapping [`Settings`] with chained setters.
macro_rules! knn_params {
    ($(#[$doc:meta])* $name:ident, $model:ident) => {
        $(#[$doc])*
        #[derive(Clone, Debug, Default, PartialEq)]
        pub struct $name {
            settings: Settings,
        }

        impl $name {
            /// Number of neighbours consulted (default 5, must be ≥ 1 and at most the
            /// number of training records).
            pub fn k(mut self, k: usize) -> Self {
                self.settings.k = k;
                self
            }

            /// How neighbours are weighted (default [`Weights::Uniform`]).
            pub fn weights(mut self, weights: Weights) -> Self {
                self.settings.weights = weights;
                self
            }

            /// The metric (default [`Distance::Euclidean`]; Minkowski needs `p ≥ 1`).
            pub fn distance(mut self, distance: Distance) -> Self {
                self.settings.distance = distance;
                self
            }

            /// The search structure (default [`Algorithm::Auto`]).
            pub fn algorithm(mut self, algorithm: Algorithm) -> Self {
                self.settings.algorithm = algorithm;
                self
            }

            /// Maximum points per k-d tree leaf (default 16, must be ≥ 1).
            pub fn leaf_size(mut self, leaf_size: usize) -> Self {
                self.settings.leaf_size = leaf_size;
                self
            }
        }

        impl ParamGuard for $name {
            fn check(&self) -> Result<()> {
                self.settings.check()
            }
        }

        impl $model {
            pub fn params() -> $name {
                $name::default()
            }

            /// The `k` nearest training records of every record: `(training row,
            /// distance)` pairs sorted by distance.
            ///
            /// # Panics
            ///
            /// If `records` does not have the fitted number of features.
            pub fn kneighbors(&self, records: &Matrix) -> Vec<Vec<Neighbor>> {
                assert_features(records, self.n_features());
                let searcher = self.searcher.as_dyn();
                records
                    .iter_rows()
                    .map(|r| searcher.k_nearest(r, self.settings.k, self.settings.distance))
                    .collect()
            }

            pub fn k(&self) -> usize {
                self.settings.k
            }

            pub fn weights(&self) -> Weights {
                self.settings.weights
            }

            pub fn distance(&self) -> Distance {
                self.settings.distance
            }

            /// The search structure in use: [`Algorithm::KdTree`] or
            /// [`Algorithm::BruteForce`] (never `Auto`).
            pub fn algorithm(&self) -> Algorithm {
                self.searcher.algorithm()
            }

            pub fn n_features(&self) -> usize {
                self.searcher.as_dyn().n_features()
            }

            /// The weight of every neighbour, in order.
            fn neighbor_weights(&self, neighbors: &[Neighbor]) -> Vec<f64> {
                neighbor_weights(neighbors, self.settings.weights)
            }
        }
    };
}

fn neighbor_weights(neighbors: &[Neighbor], weights: Weights) -> Vec<f64> {
    match weights {
        Weights::Uniform => vec![1.0; neighbors.len()],
        Weights::Distance => {
            // 1/d overflows for d = 0 (and subnormal d): such matches decide alone.
            let exact = |d: f64| (1.0 / d).is_infinite();
            if neighbors.iter().any(|&(_, d)| exact(d)) {
                neighbors
                    .iter()
                    .map(|&(_, d)| f64::from(u8::from(exact(d))))
                    .collect()
            } else {
                // `nearest / d` is `1 / d` up to a common factor, which the vote's
                // normalisation removes, but it stays in (0, 1]: the sum of the raw
                // inverses can overflow for tiny distances (two at 1e-308).
                let nearest = neighbors
                    .iter()
                    .map(|&(_, d)| d)
                    .fold(f64::INFINITY, f64::min);
                if nearest.is_infinite() {
                    // Every distance overflowed: nothing tells them apart.
                    vec![1.0; neighbors.len()]
                } else {
                    neighbors.iter().map(|&(_, d)| nearest / d).collect()
                }
            }
        }
    }
}

knn_params!(
    /// Hyperparameters of [`KNeighborsClassifier`]; build with
    /// [`KNeighborsClassifier::params`].
    KNeighborsClassifierParams,
    KNeighborsClassifier
);

knn_params!(
    /// Hyperparameters of [`KNeighborsRegressor`]; build with
    /// [`KNeighborsRegressor::params`].
    KNeighborsRegressorParams,
    KNeighborsRegressor
);

/// Classifies a record by a (weighted) vote among its `k` nearest training records.
///
/// [`PredictProba`] gives each class's share of the vote; [`Predict`] the class with the
/// largest share, ties going to the lowest class.
#[derive(Clone, Debug, PartialEq)]
pub struct KNeighborsClassifier {
    settings: Settings,
    searcher: Searcher,
    targets: Vec<usize>,
    n_classes: usize,
}

impl Fit<usize> for KNeighborsClassifierParams {
    type Object = KNeighborsClassifier;

    fn fit(&self, dataset: &Dataset<usize>) -> Result<KNeighborsClassifier> {
        self.check()?;
        let searcher = self.settings.index(dataset)?;
        Ok(KNeighborsClassifier {
            settings: self.settings.clone(),
            searcher,
            targets: dataset.targets().to_vec(),
            n_classes: dataset.n_classes(),
        })
    }
}

impl KNeighborsClassifier {
    pub fn n_classes(&self) -> usize {
        self.n_classes
    }
}

impl PredictProba for KNeighborsClassifier {
    fn predict_proba(&self, records: &Matrix) -> Matrix {
        let mut proba = Matrix::zeros(records.rows(), self.n_classes);
        for (r, neighbors) in self.kneighbors(records).iter().enumerate() {
            let weights = self.neighbor_weights(neighbors);
            let total: f64 = weights.iter().sum();
            let row = proba.row_mut(r);
            for (&(i, _), w) in neighbors.iter().zip(&weights) {
                row[self.targets[i]] += w / total;
            }
        }
        proba
    }
}

impl Predict<usize> for KNeighborsClassifier {
    fn predict(&self, records: &Matrix) -> Vec<usize> {
        self.predict_proba(records)
            .iter_rows()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .fold((0, f64::NEG_INFINITY), |best, (c, &p)| {
                        if p > best.1 { (c, p) } else { best }
                    })
                    .0
            })
            .collect()
    }
}

/// Predicts the (weighted) mean target of a record's `k` nearest training records.
#[derive(Clone, Debug, PartialEq)]
pub struct KNeighborsRegressor {
    settings: Settings,
    searcher: Searcher,
    targets: Vec<f64>,
}

impl Fit<f64> for KNeighborsRegressorParams {
    type Object = KNeighborsRegressor;

    fn fit(&self, dataset: &Dataset<f64>) -> Result<KNeighborsRegressor> {
        self.check()?;
        let searcher = self.settings.index(dataset)?;
        ensure!(
            dataset.targets().iter().all(|t| t.is_finite()),
            "the targets contain NaN or infinite values"
        );
        Ok(KNeighborsRegressor {
            settings: self.settings.clone(),
            searcher,
            targets: dataset.targets().to_vec(),
        })
    }
}

impl Predict<f64> for KNeighborsRegressor {
    fn predict(&self, records: &Matrix) -> Vec<f64> {
        self.kneighbors(records)
            .iter()
            .map(|neighbors| {
                let weights = self.neighbor_weights(neighbors);
                let total: f64 = weights.iter().sum();
                neighbors
                    .iter()
                    .zip(&weights)
                    .map(|(&(i, _), w)| self.targets[i] * w)
                    .sum::<f64>()
                    / total
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::Error;
    use rubigo_core::datasets::{make_blobs, make_friedman1, make_moons};
    use rubigo_core::metrics::{accuracy, r2_score};

    fn line() -> Dataset<usize> {
        let x = Matrix::from_rows(&[[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]]);
        Dataset::new(x, vec![0, 0, 0, 1, 1, 1])
    }

    #[test]
    fn known_votes_and_probabilities() {
        let model = KNeighborsClassifier::params().k(3).fit(&line()).unwrap();
        let x = Matrix::from_rows(&[[1.5], [9.0], [6.5]]);
        assert_eq!(model.predict(&x), vec![0, 1, 1]);
        let proba = model.predict_proba(&x);
        // 6.5: neighbours 10 (3.5), 2 (4.5), 11 (4.5) → two votes for class 1.
        assert!((proba[(2, 1)] - 2.0 / 3.0).abs() < 1e-12);
        assert_eq!(proba[(0, 0)], 1.0);
        let neighbors = model.kneighbors(&Matrix::from_rows(&[[6.5]]));
        assert_eq!(neighbors[0], vec![(3, 3.5), (2, 4.5), (4, 4.5)]);
    }

    #[test]
    fn distance_weights_and_exact_matches() {
        let model = KNeighborsClassifier::params()
            .k(3)
            .weights(Weights::Distance)
            .fit(&line())
            .unwrap();
        // 5.9: neighbours 2 (3.9, class 0), 3 (4.1, class 1) and 1 (4.9, class 0).
        let x = Matrix::from_rows(&[[5.9]]);
        let (w0, w1) = (1.0 / 3.9 + 1.0 / 4.9, 1.0 / 4.1);
        let proba = model.predict_proba(&x);
        assert!((proba[(0, 1)] - w1 / (w0 + w1)).abs() < 1e-12);
        // One close neighbour outweighs two far ones, which would win a plain vote.
        let data = Dataset::new(Matrix::from_rows(&[[0.0], [3.0], [3.2]]), vec![1, 0, 0]);
        let query = Matrix::from_rows(&[[0.5]]);
        let fit = |weights| {
            KNeighborsClassifier::params()
                .k(3)
                .weights(weights)
                .fit(&data)
                .unwrap()
                .predict(&query)
        };
        assert_eq!(fit(Weights::Uniform), vec![0]);
        assert_eq!(fit(Weights::Distance), vec![1]);
        // An exact match decides alone.
        let exact = model.predict_proba(&Matrix::from_rows(&[[10.0]]));
        assert_eq!((exact[(0, 0)], exact[(0, 1)]), (0.0, 1.0));
    }

    #[test]
    fn distance_weights_do_not_overflow_on_tiny_distances() {
        // Manhattan distances of 1e-308 are normal numbers, but their
        // inverses sum past f64::MAX; the vote must still be normalised.
        let x = Matrix::from_rows(&[[1e-308], [-1e-308], [5.0]]);
        let data = Dataset::new(x, vec![1, 1, 0]);
        let query = Matrix::from_rows(&[[0.0]]);
        let model = KNeighborsClassifier::params()
            .k(2)
            .weights(Weights::Distance)
            .distance(Distance::Manhattan)
            .fit(&data)
            .unwrap();
        assert_eq!(model.predict(&query), vec![1]);
        assert_eq!(model.predict_proba(&query)[(0, 1)], 1.0);

        let regressor = KNeighborsRegressor::params()
            .k(2)
            .weights(Weights::Distance)
            .distance(Distance::Manhattan)
            .fit(&data.map_targets(|&t| 3.0 * t as f64))
            .unwrap();
        assert!((regressor.predict(&query)[0] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn distance_weights_with_infinite_distances_are_finite() {
        // Finite records whose Euclidean distance overflows to +∞: 1/∞ weighs nothing,
        // so every neighbour would get weight 0 and the vote would be 0/0.
        let x = Matrix::from_rows(&[[1e308, 1e308], [-1e308, -1e308]]);
        let data = Dataset::new(x, vec![0, 1]);
        let model = KNeighborsClassifier::params()
            .k(2)
            .weights(Weights::Distance)
            .fit(&data)
            .unwrap();
        let proba = model.predict_proba(&Matrix::from_rows(&[[-1e308, 1e308]]));
        assert!(proba.is_finite(), "{proba:?}");
        assert!((proba[(0, 0)] + proba[(0, 1)] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn classifies_blobs_and_moons() {
        let (train, test) = make_blobs(300, 3, 4, 1.5, 3).split(0.7);
        let model = KNeighborsClassifier::params().fit(&train).unwrap();
        assert_eq!(model.algorithm(), Algorithm::KdTree);
        let acc = accuracy(test.targets(), &model.predict(test.records()));
        assert!(acc > 0.95, "blobs accuracy {acc}");
        for row in model.predict_proba(test.records()).iter_rows() {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }

        let (train, test) = make_moons(400, 0.15, 4).split(0.75);
        let model = KNeighborsClassifier::params()
            .k(7)
            .weights(Weights::Distance)
            .fit(&train)
            .unwrap();
        let acc = accuracy(test.targets(), &model.predict(test.records()));
        assert!(acc > 0.92, "moons accuracy {acc}");
    }

    #[test]
    fn every_algorithm_agrees() {
        let (train, test) = make_blobs(200, 4, 3, 3.0, 9).split(0.6);
        for distance in [
            Distance::Euclidean,
            Distance::Manhattan,
            Distance::Chebyshev,
        ] {
            let fit = |algorithm| {
                KNeighborsClassifier::params()
                    .k(4)
                    .distance(distance)
                    .algorithm(algorithm)
                    .leaf_size(3)
                    .fit(&train)
                    .unwrap()
            };
            let (tree, brute) = (fit(Algorithm::KdTree), fit(Algorithm::BruteForce));
            assert_eq!(brute.algorithm(), Algorithm::BruteForce);
            assert_eq!(
                tree.predict_proba(test.records()),
                brute.predict_proba(test.records())
            );
        }
        let cosine = KNeighborsClassifier::params()
            .distance(Distance::Cosine)
            .fit(&train)
            .unwrap();
        assert_eq!(cosine.algorithm(), Algorithm::BruteForce);
        let wide = make_blobs(60, 2, 20, 1.0, 1);
        let model = KNeighborsClassifier::params().fit(&wide).unwrap();
        assert_eq!(model.algorithm(), Algorithm::BruteForce);
    }

    #[test]
    fn regressor_known_answers() {
        let x = Matrix::from_rows(&[[0.0], [1.0], [2.0], [3.0]]);
        let data = Dataset::new(x, vec![0.0, 10.0, 20.0, 30.0]);
        let model = KNeighborsRegressor::params().k(2).fit(&data).unwrap();
        assert_eq!(
            model.predict(&Matrix::from_rows(&[[0.4], [2.6]])),
            vec![5.0, 25.0]
        );
        let weighted = KNeighborsRegressor::params()
            .k(2)
            .weights(Weights::Distance)
            .fit(&data)
            .unwrap();
        // 0.25: neighbours 0 (0.25) and 1 (0.75) → (0·4 + 10·4/3) / (4 + 4/3) = 2.5.
        let y = weighted.predict(&Matrix::from_rows(&[[0.25], [3.0]]));
        assert!((y[0] - 2.5).abs() < 1e-12);
        assert_eq!(y[1], 30.0);
        let one = KNeighborsRegressor::params().k(1).fit(&data).unwrap();
        assert_eq!(one.predict(data.records()), data.targets());
    }

    #[test]
    fn regressor_fits_friedman() {
        let (train, test) = make_friedman1(800, 5, 0.0, 2).split(0.8);
        let model = KNeighborsRegressor::params()
            .k(7)
            .weights(Weights::Distance)
            .fit(&train)
            .unwrap();
        let r2 = r2_score(test.targets(), &model.predict(test.records()));
        assert!(r2 > 0.7, "R² {r2}");
    }

    #[test]
    fn invalid_parameters_and_data() {
        let bad = |p: KNeighborsClassifierParams| {
            matches!(p.fit(&line()), Err(Error::InvalidParameter(_)))
        };
        assert!(bad(KNeighborsClassifier::params().k(0)));
        assert!(bad(KNeighborsClassifier::params().leaf_size(0)));
        assert!(bad(
            KNeighborsClassifier::params().distance(Distance::Minkowski(0.5))
        ));
        assert!(bad(
            KNeighborsClassifier::params().distance(Distance::Minkowski(f64::NAN))
        ));
        assert!(bad(KNeighborsClassifier::params()
            .distance(Distance::Cosine)
            .algorithm(Algorithm::KdTree)));
        assert!(matches!(
            KNeighborsClassifier::params().k(7).fit(&line()),
            Err(Error::Shape(_))
        ));
        let nan = Dataset::new(Matrix::from_rows(&[[f64::NAN]]), vec![0]);
        assert!(bad_data(
            KNeighborsClassifier::params().k(1).fit(&nan).err()
        ));
        let empty: Dataset<f64> = Dataset::new(Matrix::zeros(0, 1), Vec::new());
        assert!(matches!(
            KNeighborsRegressor::params().fit(&empty),
            Err(Error::EmptyDataset)
        ));
        let inf_target = Dataset::new(Matrix::from_rows(&[[1.0]]), vec![f64::INFINITY]);
        assert!(bad_data(
            KNeighborsRegressor::params().k(1).fit(&inf_target).err()
        ));
    }

    fn bad_data(error: Option<Error>) -> bool {
        matches!(error, Some(Error::InvalidParameter(_)))
    }

    #[test]
    #[should_panic(expected = "fitted on 1 features")]
    fn classifier_wrong_feature_count_panics() {
        let model = KNeighborsClassifier::params().k(1).fit(&line()).unwrap();
        model.predict(&Matrix::zeros(1, 2));
    }

    #[test]
    #[should_panic(expected = "fitted on 1 features")]
    fn regressor_wrong_feature_count_panics() {
        let data = line().map_targets(|&t| t as f64);
        let model = KNeighborsRegressor::params().k(1).fit(&data).unwrap();
        model.predict(&Matrix::zeros(1, 3));
    }
}
