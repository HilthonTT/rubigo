//! The nearest-centroid classifier.

use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Distance, Fit, Matrix, ParamGuard, Predict, Result};

use crate::common::{check_distance, check_finite};

/// Hyperparameters of [`NearestCentroid`]; build with [`NearestCentroid::params`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NearestCentroidParams {
    distance: Distance,
}

impl NearestCentroidParams {
    /// The metric used to find the closest centroid (default [`Distance::Euclidean`];
    /// Minkowski needs `p ≥ 1`).
    pub fn distance(mut self, distance: Distance) -> Self {
        self.distance = distance;
        self
    }
}

impl ParamGuard for NearestCentroidParams {
    fn check(&self) -> Result<()> {
        check_distance(self.distance)
    }
}

impl Fit<usize> for NearestCentroidParams {
    type Object = NearestCentroid;

    fn fit(&self, dataset: &Dataset<usize>) -> Result<NearestCentroid> {
        self.check()?;
        dataset.ensure_samples(1)?;
        check_finite(dataset.records())?;
        let mut classes = Vec::new();
        let mut centroids = Vec::new();
        for class in 0..dataset.n_classes() {
            let members: Vec<usize> = (0..dataset.nsamples())
                .filter(|&i| dataset.targets()[i] == class)
                .collect();
            if !members.is_empty() {
                classes.push(class);
                centroids.push(dataset.records().select_rows(&members).column_means());
            }
        }
        let centroids = Matrix::new(classes.len(), dataset.nfeatures(), centroids.concat());
        Ok(NearestCentroid {
            distance: self.distance,
            classes,
            centroids,
            n_classes: dataset.n_classes(),
        })
    }
}

/// Assigns each record to the class whose mean (centroid) is closest.
///
/// A fast, parameter-free baseline. Classes without training records have no centroid
/// and are never predicted.
#[derive(Clone, Debug, PartialEq)]
pub struct NearestCentroid {
    distance: Distance,
    classes: Vec<usize>,
    centroids: Matrix,
    n_classes: usize,
}

impl NearestCentroid {
    pub fn params() -> NearestCentroidParams {
        NearestCentroidParams::default()
    }

    /// The classes that have a centroid, in increasing order.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    /// Row `i` is the mean of the training records of class `classes()[i]`.
    pub fn centroids(&self) -> &Matrix {
        &self.centroids
    }

    pub fn distance(&self) -> Distance {
        self.distance
    }

    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    pub fn n_features(&self) -> usize {
        self.centroids.cols()
    }
}

impl Predict<usize> for NearestCentroid {
    fn predict(&self, records: &Matrix) -> Vec<usize> {
        assert_features(records, self.n_features());
        records
            .iter_rows()
            .map(|x| {
                let (best, _) = self
                    .centroids
                    .iter_rows()
                    .map(|c| self.distance.distance(x, c))
                    .enumerate()
                    .fold(
                        (0, f64::INFINITY),
                        |best, (i, d)| {
                            if d < best.1 { (i, d) } else { best }
                        },
                    );
                self.classes[best]
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::Error;
    use rubigo_core::datasets::make_blobs;
    use rubigo_core::metrics::accuracy;

    #[test]
    fn known_centroids_and_predictions() {
        let x = Matrix::from_rows(&[[0.0, 0.0], [2.0, 2.0], [10.0, 10.0], [12.0, 8.0]]);
        let data = Dataset::new(x, vec![0, 0, 2, 2]);
        let model = NearestCentroid::params().fit(&data).unwrap();
        assert_eq!(model.classes(), &[0, 2]);
        assert_eq!(model.n_classes(), 3);
        assert_eq!(
            model.centroids(),
            &Matrix::from_rows(&[[1.0, 1.0], [11.0, 9.0]])
        );
        let queries = Matrix::from_rows(&[[3.0, 4.0], [7.0, 7.0], [-5.0, 0.0]]);
        assert_eq!(model.predict(&queries), vec![0, 2, 0]);
    }

    #[test]
    fn classifies_blobs_with_any_metric() {
        let (train, test) = make_blobs(300, 3, 3, 1.0, 5).split(0.7);
        for distance in [
            Distance::Euclidean,
            Distance::Manhattan,
            Distance::Minkowski(4.0),
        ] {
            let model = NearestCentroid::params()
                .distance(distance)
                .fit(&train)
                .unwrap();
            let acc = accuracy(test.targets(), &model.predict(test.records()));
            assert!(acc > 0.97, "{distance:?}: accuracy {acc}");
        }
    }

    #[test]
    fn invalid_parameters_and_data() {
        let data = make_blobs(10, 2, 2, 1.0, 1);
        assert!(matches!(
            NearestCentroid::params()
                .distance(Distance::Minkowski(0.0))
                .fit(&data),
            Err(Error::InvalidParameter(_))
        ));
        let nan = Dataset::new(Matrix::from_rows(&[[f64::NAN]]), vec![0]);
        assert!(matches!(
            NearestCentroid::params().fit(&nan),
            Err(Error::InvalidParameter(_))
        ));
        let empty = Dataset::new(Matrix::zeros(0, 1), Vec::<usize>::new());
        assert!(matches!(
            NearestCentroid::params().fit(&empty),
            Err(Error::EmptyDataset)
        ));
    }

    #[test]
    #[should_panic(expected = "fitted on 2 features")]
    fn wrong_feature_count_panics() {
        let model = NearestCentroid::params()
            .fit(&make_blobs(10, 2, 2, 1.0, 1))
            .unwrap();
        model.predict(&Matrix::zeros(1, 1));
    }
}
