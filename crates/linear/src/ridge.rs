//! Ridge regression: least squares with an L2 penalty.

use rubigo_core::{Dataset, Fit, Matrix, ParamGuard, Predict, Result, linalg};

use crate::common::{Centred, check_non_negative, linear_predict};

/// Hyperparameters of [`Ridge`].
#[derive(Clone, Debug)]
pub struct RidgeParams {
    alpha: f64,
    fit_intercept: bool,
}

impl Default for RidgeParams {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            fit_intercept: true,
        }
    }
}

impl RidgeParams {
    /// Strength of the L2 penalty `α‖w‖²` (default 1.0, must be ≥ 0). Larger values
    /// shrink the weights towards zero; 0 is ordinary least squares.
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Whether to learn an (unpenalised) intercept (default `true`).
    pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }
}

impl ParamGuard for RidgeParams {
    fn check(&self) -> Result<()> {
        check_non_negative("alpha", self.alpha)
    }
}

impl Fit<f64> for RidgeParams {
    type Object = Ridge;

    /// Minimises `‖y − Xw − b‖² + α‖w‖²` in closed form: `w = (XᵀX + αI)⁻¹ Xᵀy` on the
    /// centred data, solved with a Cholesky factorisation.
    ///
    /// # Errors
    ///
    /// On invalid parameters, an empty dataset, non-finite values, or (only possible
    /// with `alpha = 0`) a singular `XᵀX`.
    fn fit(&self, dataset: &Dataset<f64>) -> Result<Ridge> {
        self.check()?;
        let data = Centred::new(dataset, self.fit_intercept)?;
        let mut gram = data.x.gram();
        for i in 0..gram.rows() {
            gram[(i, i)] += self.alpha;
        }
        let l = linalg::cholesky(&gram)?;
        let coefficients = linalg::cholesky_solve(&l, &data.x.t_matvec(&data.y));
        Ok(Ridge {
            intercept: data.intercept(&coefficients),
            coefficients,
        })
    }
}

/// A fitted ridge regression model `ŷ = X·w + b`.
#[derive(Clone, Debug)]
pub struct Ridge {
    coefficients: Vec<f64>,
    intercept: f64,
}

impl Ridge {
    /// The hyperparameters to fit a model with: `Ridge::params().alpha(0.5).fit(&data)`.
    pub fn params() -> RidgeParams {
        RidgeParams::default()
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

impl Predict<f64> for Ridge {
    fn predict(&self, records: &Matrix) -> Vec<f64> {
        linear_predict(records, &self.coefficients, self.intercept)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LinearRegression;
    use rubigo_core::Error;
    use rubigo_core::datasets::make_regression;

    #[test]
    fn known_answer_one_feature() {
        // Centred x = (−1, 0, 1), y = (−2, 0, 2): w = Σxy / (Σx² + α) = 4 / (2 + 2) = 1.
        let x = Matrix::from_rows(&[[1.0], [2.0], [3.0]]);
        let data = Dataset::new(x, vec![3.0, 5.0, 7.0]);
        let model = Ridge::params().alpha(2.0).fit(&data).unwrap();
        assert!((model.coefficients()[0] - 1.0).abs() < 1e-12);
        // b = ȳ − x̄·w = 5 − 2 = 3: the intercept is not shrunk.
        assert!((model.intercept() - 3.0).abs() < 1e-12);
    }

    #[test]
    fn alpha_zero_matches_ols() {
        let (data, _) = make_regression(100, 4, -2.0, 0.5, 3);
        let ridge = Ridge::params().alpha(0.0).fit(&data).unwrap();
        let ols = LinearRegression::params().fit(&data).unwrap();
        for (a, b) in ridge.coefficients().iter().zip(ols.coefficients()) {
            assert!((a - b).abs() < 1e-9);
        }
        assert!((ridge.intercept() - ols.intercept()).abs() < 1e-9);
    }

    #[test]
    fn shrinkage_grows_with_alpha() {
        let (data, weights) = make_regression(100, 4, 0.0, 0.1, 4);
        let norm = |a: f64| {
            let m = Ridge::params().alpha(a).fit(&data).unwrap();
            m.coefficients().iter().map(|w| w * w).sum::<f64>()
        };
        let (small, medium, large) = (norm(0.1), norm(10.0), norm(1e4));
        assert!(small > medium && medium > large);
        assert!(large < 0.1 * weights.iter().map(|w| w * w).sum::<f64>());
    }

    #[test]
    fn handles_collinear_and_wide_data() {
        // Duplicate columns break OLS but not ridge, which splits the weight evenly.
        let x = Matrix::from_rows(&[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]);
        let data = Dataset::new(x, vec![2.0, 4.0, 6.0]);
        let model = Ridge::params().alpha(1e-6).fit(&data).unwrap();
        let w = model.coefficients();
        assert!((w[0] - w[1]).abs() < 1e-9 && (w[0] - 1.0).abs() < 1e-5);
        // More features than records.
        let (wide, _) = make_regression(5, 20, 0.0, 0.0, 5);
        assert!(Ridge::params().fit(&wide).is_ok());
    }

    #[test]
    fn alpha_zero_with_collinear_features_is_an_error() {
        // The second column is 3× the first, so XᵀX is singular; rounding must not let
        // the Cholesky factorisation through with arbitrary weights.
        let x = Matrix::from_rows(&[[1.0, 3.0], [2.0, 6.0], [3.0, 9.0], [4.0, 12.0]]);
        let data = Dataset::new(x, vec![1.0, 2.0, 3.0, 5.0]);
        assert!(matches!(
            Ridge::params().alpha(0.0).fit(&data),
            Err(Error::Linalg(_))
        ));
    }

    #[test]
    fn constant_feature_gets_zero_weight() {
        let x = Matrix::from_rows(&[[1.0, 4.0], [2.0, 4.0], [3.0, 4.0]]);
        let model = Ridge::params()
            .fit(&Dataset::new(x, vec![1.0, 2.0, 3.0]))
            .unwrap();
        assert_eq!(model.coefficients()[1], 0.0);
    }

    #[test]
    fn invalid_parameters() {
        let (data, _) = make_regression(10, 2, 0.0, 0.0, 6);
        for alpha in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                Ridge::params().alpha(alpha).fit(&data),
                Err(Error::InvalidParameter(_))
            ));
        }
        let empty = Dataset::new(Matrix::zeros(0, 2), Vec::<f64>::new());
        assert!(matches!(
            Ridge::params().fit(&empty),
            Err(Error::EmptyDataset)
        ));
    }

    #[test]
    #[should_panic(expected = "fitted on 2 features")]
    fn wrong_feature_count_panics() {
        let (data, _) = make_regression(10, 2, 0.0, 0.0, 7);
        Ridge::params()
            .fit(&data)
            .unwrap()
            .predict(&Matrix::zeros(1, 3));
    }
}
