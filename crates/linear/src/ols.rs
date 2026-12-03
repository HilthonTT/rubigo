//! Ordinary least squares.

use rubigo_core::{Dataset, Fit, Matrix, ParamGuard, Predict, Result, linalg};

use crate::common::{Centred, linear_predict};

/// Hyperparameters of [`LinearRegression`].
#[derive(Clone, Debug)]
pub struct LinearRegressionParams {
    fit_intercept: bool,
}

impl Default for LinearRegressionParams {
    fn default() -> Self {
        Self {
            fit_intercept: true,
        }
    }
}

impl LinearRegressionParams {
    /// Whether to learn an intercept (default `true`); without one the fitted plane
    /// passes through the origin.
    pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }
}

impl ParamGuard for LinearRegressionParams {
    fn check(&self) -> Result<()> {
        Ok(())
    }
}

impl Fit<f64> for LinearRegressionParams {
    type Object = LinearRegression;

    /// Minimises `‖y − Xw − b‖²` with a Householder QR least-squares solve.
    ///
    /// # Errors
    ///
    /// On an empty dataset, non-finite values, fewer records than features, or
    /// collinear features (use [`crate::Ridge`] for those).
    fn fit(&self, dataset: &Dataset<f64>) -> Result<LinearRegression> {
        self.check()?;
        let data = Centred::new(dataset, self.fit_intercept)?;
        let coefficients = linalg::lstsq(&data.x, &data.y)?;
        Ok(LinearRegression {
            intercept: data.intercept(&coefficients),
            coefficients,
        })
    }
}

/// A fitted ordinary-least-squares model `ŷ = X·w + b`.
#[derive(Clone, Debug)]
pub struct LinearRegression {
    coefficients: Vec<f64>,
    intercept: f64,
}

impl LinearRegression {
    /// The hyperparameters to fit a model with: `LinearRegression::params().fit(&data)`.
    pub fn params() -> LinearRegressionParams {
        LinearRegressionParams::default()
    }

    /// One weight per feature.
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    /// The intercept `b` (0 when fitted without one).
    pub fn intercept(&self) -> f64 {
        self.intercept
    }
}

impl Predict<f64> for LinearRegression {
    fn predict(&self, records: &Matrix) -> Vec<f64> {
        linear_predict(records, &self.coefficients, self.intercept)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::Error;
    use rubigo_core::datasets::make_regression;
    use rubigo_core::metrics::r2_score;

    #[test]
    fn exact_line() {
        // y = 2x + 1
        let x = Matrix::from_rows(&[[0.0], [1.0], [2.0], [3.0]]);
        let data = Dataset::new(x, vec![1.0, 3.0, 5.0, 7.0]);
        let model = LinearRegression::params().fit(&data).unwrap();
        assert!((model.coefficients()[0] - 2.0).abs() < 1e-12);
        assert!((model.intercept() - 1.0).abs() < 1e-12);
        let pred = model.predict(&Matrix::from_rows(&[[10.0]]));
        assert!((pred[0] - 21.0).abs() < 1e-10);
    }

    #[test]
    fn known_answer_with_noise() {
        // Least-squares line through (0,0), (1,1), (2,1): slope ½, intercept ⅙.
        let x = Matrix::from_rows(&[[0.0], [1.0], [2.0]]);
        let data = Dataset::new(x, vec![0.0, 1.0, 1.0]);
        let model = LinearRegression::params().fit(&data).unwrap();
        assert!((model.coefficients()[0] - 0.5).abs() < 1e-12);
        assert!((model.intercept() - 1.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn recovers_true_weights() {
        let (data, weights) = make_regression(200, 5, 3.0, 0.1, 1);
        let model = LinearRegression::params().fit(&data).unwrap();
        for (w, t) in model.coefficients().iter().zip(&weights) {
            assert!((w - t).abs() < 0.05, "{w} vs {t}");
        }
        assert!((model.intercept() - 3.0).abs() < 0.05);
        assert!(r2_score(data.targets(), &model.predict(data.records())) > 0.999);
    }

    #[test]
    fn without_intercept_passes_through_origin() {
        let x = Matrix::from_rows(&[[1.0], [2.0], [3.0]]);
        let data = Dataset::new(x, vec![3.0, 5.0, 7.0]); // y = 2x + 1
        let model = LinearRegression::params()
            .fit_intercept(false)
            .fit(&data)
            .unwrap();
        assert_eq!(model.intercept(), 0.0);
        // Σxy / Σx² = 34 / 14
        assert!((model.coefficients()[0] - 34.0 / 14.0).abs() < 1e-12);
    }

    #[test]
    fn data_errors() {
        let empty = Dataset::new(Matrix::zeros(0, 2), Vec::<f64>::new());
        assert!(matches!(
            LinearRegression::params().fit(&empty),
            Err(Error::EmptyDataset)
        ));
        let nan = Dataset::new(Matrix::from_rows(&[[f64::NAN], [1.0]]), vec![1.0, 2.0]);
        assert!(LinearRegression::params().fit(&nan).is_err());
        let bad_target = Dataset::new(Matrix::from_rows(&[[0.0], [1.0]]), vec![1.0, f64::INFINITY]);
        assert!(LinearRegression::params().fit(&bad_target).is_err());
        // A constant feature is collinear with the intercept.
        let constant = Dataset::new(
            Matrix::from_rows(&[[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]),
            vec![0.0, 1.0, 2.0],
        );
        assert!(matches!(
            LinearRegression::params().fit(&constant),
            Err(Error::Linalg(_))
        ));
    }

    #[test]
    #[should_panic(expected = "fitted on 1 features")]
    fn wrong_feature_count_panics() {
        let data = Dataset::new(Matrix::from_rows(&[[0.0], [1.0]]), vec![0.0, 1.0]);
        let model = LinearRegression::params().fit(&data).unwrap();
        model.predict(&Matrix::zeros(1, 2));
    }
}
