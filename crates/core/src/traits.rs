//! The traits every Rubigo algorithm implements.
//!
//! The pattern follows scikit-learn and linfa: a *params* value holds the hyperparameters
//! (built with chained setters), [`Fit::fit`] checks them with [`ParamGuard::check`] and
//! learns from a [`Dataset`], and returns a separate *fitted model* that implements
//! [`Predict`] or [`Transformer`].
//!
//! ```ignore
//! let model = LogisticRegression::params().alpha(0.1).fit(&train)?;
//! let predictions = model.predict(test.records());
//! ```

use crate::dataset::Dataset;
use crate::error::Result;
use crate::matrix::Matrix;

/// Validates hyperparameters before fitting.
pub trait ParamGuard {
    /// Returns [`crate::Error::InvalidParameter`] describing the first bad value.
    fn check(&self) -> Result<()>;
}

/// Learns a model from a dataset with targets of type `T`.
pub trait Fit<T> {
    type Object;

    fn fit(&self, dataset: &Dataset<T>) -> Result<Self::Object>;
}

/// Predicts one target per record.
pub trait Predict<T> {
    /// # Panics
    ///
    /// If `records` does not have the number of features the model was fitted on.
    fn predict(&self, records: &Matrix) -> Vec<T>;

    /// Predicts the targets of a dataset's records, keeping its names.
    fn predict_dataset<U>(&self, dataset: &Dataset<U>) -> Dataset<T> {
        Dataset::new(dataset.records().clone(), self.predict(dataset.records()))
            .with_feature_names(dataset.feature_names())
    }
}

/// Class probabilities: row `i`, column `c` is P(record `i` belongs to class `c`).
pub trait PredictProba {
    fn predict_proba(&self, records: &Matrix) -> Matrix;
}

/// Maps records to new records (scaling, projection, feature expansion, …).
pub trait Transformer {
    fn transform(&self, records: &Matrix) -> Matrix;

    /// The names of the output columns, given those of the input columns. `None`, the
    /// default, means that each column is still the same feature, as after scaling.
    /// Transformers that build new features override it.
    fn output_names(&self, _input_names: &[String]) -> Option<Vec<String>> {
        None
    }

    /// Transforms a dataset's records and keeps its targets. The features are renamed
    /// according to [`output_names`](Self::output_names).
    fn transform_dataset<T: Clone>(&self, dataset: &Dataset<T>) -> Dataset<T> {
        let transformed = dataset
            .clone()
            .with_records(self.transform(dataset.records()));
        match self.output_names(&dataset.feature_names()) {
            Some(names) => transformed.with_feature_names(names),
            None => transformed,
        }
    }
}

/// Maps transformed records back to the original space (e.g. un-scaling).
pub trait InverseTransformer {
    fn inverse_transform(&self, records: &Matrix) -> Matrix;
}

/// Asserts that `records` has `expected` columns; used by `predict` implementations.
///
/// # Panics
///
/// With a message naming both widths.
#[track_caller]
pub fn assert_features(records: &Matrix, expected: usize) {
    assert_eq!(
        records.cols(),
        expected,
        "the model was fitted on {expected} features but the records have {}",
        records.cols()
    );
}
