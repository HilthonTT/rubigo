//! Chaining a transformer (e.g. a scaler) with a model, fitted and applied together.
//!
//! ```ignore
//! let model = Pipeline::new(StandardScaler::params(), LogisticRegression::params())
//!     .fit(&train)?;
//! let predictions = model.predict(test.records()); // scaled, then classified
//! ```

use crate::dataset::Dataset;
use crate::error::Result;
use crate::matrix::Matrix;
use crate::traits::{Fit, InverseTransformer, Predict, PredictProba, Transformer};

/// Unfitted: fits `first`, transforms the data with it, then fits `second` on the result.
#[derive(Clone, Debug)]
pub struct Pipeline<A, B> {
    pub first: A,
    pub second: B,
}

impl<A, B> Pipeline<A, B> {
    pub fn new(first: A, second: B) -> Self {
        Self { first, second }
    }

    /// Appends another step: `Pipeline::new(a, b).then(c)` runs a, b, then c.
    pub fn then<C>(self, next: C) -> Pipeline<Self, C> {
        Pipeline::new(self, next)
    }
}

/// A fitted [`Pipeline`].
#[derive(Clone, Debug)]
pub struct FittedPipeline<A, B> {
    pub first: A,
    pub second: B,
}

impl<T, A, B> Fit<T> for Pipeline<A, B>
where
    T: Clone,
    A: Fit<T>,
    A::Object: Transformer,
    B: Fit<T>,
{
    type Object = FittedPipeline<A::Object, B::Object>;

    fn fit(&self, dataset: &Dataset<T>) -> Result<Self::Object> {
        let first = self.first.fit(dataset)?;
        let transformed = first.transform_dataset(dataset);
        let second = self.second.fit(&transformed)?;
        Ok(FittedPipeline { first, second })
    }
}

impl<T, A: Transformer, B: Predict<T>> Predict<T> for FittedPipeline<A, B> {
    fn predict(&self, records: &Matrix) -> Vec<T> {
        self.second.predict(&self.first.transform(records))
    }
}

impl<A: Transformer, B: PredictProba> PredictProba for FittedPipeline<A, B> {
    fn predict_proba(&self, records: &Matrix) -> Matrix {
        self.second.predict_proba(&self.first.transform(records))
    }
}

impl<A: Transformer, B: Transformer> Transformer for FittedPipeline<A, B> {
    fn transform(&self, records: &Matrix) -> Matrix {
        self.second.transform(&self.first.transform(records))
    }

    fn output_names(&self, input_names: &[String]) -> Option<Vec<String>> {
        let first = self.first.output_names(input_names);
        let second = self
            .second
            .output_names(first.as_deref().unwrap_or(input_names));
        second.or(first)
    }
}

/// Undoes the steps in reverse order.
impl<A: InverseTransformer, B: InverseTransformer> InverseTransformer for FittedPipeline<A, B> {
    fn inverse_transform(&self, records: &Matrix) -> Matrix {
        self.first
            .inverse_transform(&self.second.inverse_transform(records))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Learns the column means and subtracts them.
    struct Centre;
    struct Centred(Vec<f64>);

    impl<T> Fit<T> for Centre {
        type Object = Centred;
        fn fit(&self, d: &Dataset<T>) -> Result<Centred> {
            Ok(Centred(d.records().column_means()))
        }
    }

    impl Transformer for Centred {
        fn transform(&self, x: &Matrix) -> Matrix {
            Matrix::from_fn(x.rows(), x.cols(), |r, c| x[(r, c)] - self.0[c])
        }
    }

    /// Predicts 1 when the first feature is positive.
    struct Sign;
    struct SignModel;

    impl Fit<usize> for Sign {
        type Object = SignModel;
        fn fit(&self, _: &Dataset<usize>) -> Result<SignModel> {
            Ok(SignModel)
        }
    }

    impl Predict<usize> for SignModel {
        fn predict(&self, x: &Matrix) -> Vec<usize> {
            x.iter_rows().map(|r| usize::from(r[0] > 0.0)).collect()
        }
    }

    #[test]
    fn transforms_before_predicting() {
        let d = Dataset::new(Matrix::from_rows(&[[10.0], [12.0]]), vec![0, 1]);
        let model = Pipeline::new(Centre, Sign).fit(&d).unwrap();
        assert_eq!(
            model.predict(&Matrix::from_rows(&[[10.5], [11.5]])),
            vec![0, 1]
        );
        let chained = Pipeline::new(Centre, Centre).then(Sign).fit(&d).unwrap();
        assert_eq!(chained.predict(&Matrix::from_rows(&[[11.5]])), vec![1]);
    }
}
