//! Elastic net and lasso: least squares with a mixed L1/L2 penalty, fitted by cyclic
//! coordinate descent.

use rubigo_core::{Dataset, Fit, Matrix, ParamGuard, Predict, Result, ensure};

use crate::common::{Centred, check_non_negative, linear_predict};

/// Hyperparameters of [`ElasticNet`].
#[derive(Clone, Debug)]
pub struct ElasticNetParams {
    alpha: f64,
    l1_ratio: f64,
    max_iter: usize,
    tol: f64,
    fit_intercept: bool,
}

impl Default for ElasticNetParams {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            l1_ratio: 0.5,
            max_iter: 1000,
            tol: 1e-4,
            fit_intercept: true,
        }
    }
}

impl ElasticNetParams {
    /// Overall penalty strength `α` (default 1.0, must be ≥ 0).
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// The L1 share `ρ` of the penalty, in `[0, 1]` (default 0.5): 1 is the lasso, 0 is
    /// ridge. Values near 0 converge slowly with coordinate descent.
    pub fn l1_ratio(mut self, l1_ratio: f64) -> Self {
        self.l1_ratio = l1_ratio;
        self
    }

    /// Maximum number of passes over the features (default 1000, must be ≥ 1).
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Stopping tolerance (default 1e-4, must be > 0): descent stops once the duality gap
    /// is below `tol · ‖y‖²` (as in scikit-learn).
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Whether to learn an (unpenalised) intercept (default `true`).
    pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }
}

impl ParamGuard for ElasticNetParams {
    fn check(&self) -> Result<()> {
        check_non_negative("alpha", self.alpha)?;
        ensure!(
            (0.0..=1.0).contains(&self.l1_ratio),
            "l1_ratio must be in [0, 1], got {}",
            self.l1_ratio
        );
        ensure!(self.max_iter >= 1, "max_iter must be at least 1");
        ensure!(
            self.tol.is_finite() && self.tol > 0.0,
            "tol must be finite and > 0, got {}",
            self.tol
        );
        Ok(())
    }
}

/// Soft-thresholding operator `sign(z) · max(|z| − γ, 0)`, the proximal map of `γ|·|`.
fn soft_threshold(z: f64, gamma: f64) -> f64 {
    if z > gamma {
        z - gamma
    } else if z < -gamma {
        z + gamma
    } else {
        0.0
    }
}

impl Fit<f64> for ElasticNetParams {
    type Object = ElasticNet;

    /// Minimises scikit-learn's objective
    ///
    /// `1/(2n) ‖y − Xw − b‖² + α ρ ‖w‖₁ + α (1 − ρ)/2 ‖w‖²`
    ///
    /// by cyclic coordinate descent. With the residual `r = y − Xw` kept up to date,
    /// coordinate `j` has the closed-form minimiser
    ///
    /// `w_j = S(x_jᵀ(r + x_j w_j) / n, αρ) / (‖x_j‖²/n + α(1 − ρ))`
    ///
    /// where `S(z, γ) = sign(z)·max(|z| − γ, 0)` is soft-thresholding. After a pass
    /// whose largest weight change is small relative to the largest weight, the duality
    /// gap is computed and descent stops once it is below `tol · ‖y‖²`. (Without an L1
    /// penalty the gap is replaced by how much one more pass could still gain.) Running
    /// out of iterations is not an error: check [`ElasticNet::converged`].
    ///
    /// # Errors
    ///
    /// On invalid parameters, an empty dataset or non-finite values.
    fn fit(&self, dataset: &Dataset<f64>) -> Result<ElasticNet> {
        self.check()?;
        let data = Centred::new(dataset, self.fit_intercept)?;
        let (n, p) = data.x.shape();
        let nf = n as f64;
        // Column-major copy: coordinate descent walks one feature at a time.
        let columns: Vec<Vec<f64>> = (0..p).map(|j| data.x.column(j)).collect();
        let col_sq: Vec<f64> = columns.iter().map(|c| dot(c, c)).collect();
        // Scaled by n so the inner loop works with plain sums.
        let l1 = self.alpha * self.l1_ratio * nf;
        let l2 = self.alpha * (1.0 - self.l1_ratio) * nf;
        let gap_tol = self.tol * dot(&data.y, &data.y);

        let mut w = vec![0.0; p];
        let mut residual = data.y.clone();
        let mut converged = false;
        let mut n_iter = 0;
        while n_iter < self.max_iter {
            n_iter += 1;
            let (mut max_change, mut max_weight) = (0.0_f64, 0.0_f64);
            for j in 0..p {
                let denominator = col_sq[j] + l2;
                if denominator == 0.0 {
                    continue; // an all-zero (e.g. constant, centred) feature
                }
                let old = w[j];
                let column = &columns[j];
                let rho = dot(column, &residual) + col_sq[j] * old;
                let new = soft_threshold(rho, l1) / denominator;
                if new != old {
                    let delta = old - new;
                    for (r, x) in residual.iter_mut().zip(column) {
                        *r += delta * x;
                    }
                    w[j] = new;
                }
                max_change = max_change.max((new - old).abs());
                max_weight = max_weight.max(new.abs());
            }
            let small_step = max_weight == 0.0 || max_change / max_weight < self.tol;
            if (small_step || n_iter == self.max_iter)
                // `<=`: a constant target has ‖y‖² = 0 and an optimal gap of exactly 0.
                && optimality_gap(&columns, &data.y, &residual, &w, l1, l2) <= gap_tol
            {
                converged = true;
                break;
            }
        }
        Ok(ElasticNet {
            intercept: data.intercept(&w),
            coefficients: w,
            n_iter,
            converged,
        })
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    rubigo_core::matrix::dot(a, b)
}

/// How far the weights `w` are from optimal: the duality gap, or without an L1 penalty the
/// decrease in the objective that exact steps along each coordinate would still give.
fn optimality_gap(columns: &[Vec<f64>], y: &[f64], r: &[f64], w: &[f64], l1: f64, l2: f64) -> f64 {
    if l1 > 0.0 {
        return duality_gap(columns, y, r, w, l1, l2);
    }
    // With l1 = 0 no rescaling makes the residual dual feasible, so `duality_gap` could come
    // out negative far from the optimum.
    columns
        .iter()
        .zip(w)
        .map(|(c, wj)| {
            let curvature = dot(c, c) + l2;
            let gradient = dot(c, r) - l2 * wj;
            if curvature > 0.0 {
                gradient * gradient / (2.0 * curvature)
            } else {
                0.0
            }
        })
        .sum()
}

/// The duality gap of the (n-scaled) elastic-net problem
/// `½‖r‖² + l1‖w‖₁ + (l2/2)‖w‖²` at weights `w` with residual `r = y − Xw`.
///
/// The dual point is the residual rescaled to satisfy the dual constraint
/// `‖Xᵀθ − l2·w‖∞ ≤ l1`; the gap bounds how far the primal objective is from optimal.
fn duality_gap(columns: &[Vec<f64>], y: &[f64], r: &[f64], w: &[f64], l1: f64, l2: f64) -> f64 {
    let dual_norm = columns
        .iter()
        .zip(w)
        .map(|(c, wj)| (dot(c, r) - l2 * wj).abs())
        .fold(0.0, f64::max);
    let r_norm2 = dot(r, r);
    let w_norm2 = dot(w, w);
    let w_norm1: f64 = w.iter().map(|x| x.abs()).sum();
    let scale = if dual_norm > l1 { l1 / dual_norm } else { 1.0 };
    0.5 * r_norm2 * (1.0 + scale * scale) + l1 * w_norm1 - scale * dot(r, y)
        + 0.5 * l2 * (1.0 + scale * scale) * w_norm2
}

/// A fitted elastic-net (or lasso) model `ŷ = X·w + b`.
#[derive(Clone, Debug)]
pub struct ElasticNet {
    coefficients: Vec<f64>,
    intercept: f64,
    n_iter: usize,
    converged: bool,
}

impl ElasticNet {
    /// The hyperparameters to fit a model with:
    /// `ElasticNet::params().alpha(0.1).l1_ratio(0.7).fit(&data)`.
    pub fn params() -> ElasticNetParams {
        ElasticNetParams::default()
    }

    /// Lasso hyperparameters: [`ElasticNet::params`] with `l1_ratio = 1`, a pure L1
    /// penalty that sets the weights of irrelevant features exactly to zero.
    pub fn lasso() -> ElasticNetParams {
        ElasticNetParams::default().l1_ratio(1.0)
    }

    /// One weight per feature; L1 penalties make some exactly zero.
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    /// The intercept `b` (0 when fitted without one).
    pub fn intercept(&self) -> f64 {
        self.intercept
    }

    /// Number of coordinate-descent passes run.
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }

    /// Whether the duality gap met the tolerance before `max_iter` ran out.
    pub fn converged(&self) -> bool {
        self.converged
    }
}

impl Predict<f64> for ElasticNet {
    fn predict(&self, records: &Matrix) -> Vec<f64> {
        linear_predict(records, &self.coefficients, self.intercept)
    }
}

/// The lasso: an [`ElasticNet`] with a pure L1 penalty. `Lasso::params()` is
/// [`ElasticNet::lasso`] and fitting it returns an [`ElasticNet`].
#[derive(Clone, Copy, Debug)]
pub struct Lasso;

impl Lasso {
    /// [`ElasticNet`] hyperparameters with `l1_ratio = 1`.
    pub fn params() -> ElasticNetParams {
        ElasticNet::lasso()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LinearRegression, Ridge};
    use rubigo_core::datasets::make_regression;
    use rubigo_core::{Error, Matrix};

    #[test]
    fn soft_threshold_known_values() {
        assert_eq!(soft_threshold(3.0, 1.0), 2.0);
        assert_eq!(soft_threshold(-3.0, 1.0), -2.0);
        assert_eq!(soft_threshold(0.5, 1.0), 0.0);
    }

    #[test]
    fn lasso_one_feature_known_answer() {
        // Centred x = (−1, 0, 1), y = 2x: w = S(Σxy/n, α) / (Σx²/n) = (4/3 − α)/(2/3).
        let x = Matrix::from_rows(&[[1.0], [2.0], [3.0]]);
        let data = Dataset::new(x, vec![2.0, 4.0, 6.0]);
        let model = Lasso::params().alpha(0.5).fit(&data).unwrap();
        assert!(model.converged());
        assert!((model.coefficients()[0] - (4.0 / 3.0 - 0.5) * 1.5).abs() < 1e-12);
        // A large enough α zeroes the weight; the intercept is then the mean.
        let zero = Lasso::params().alpha(2.0).fit(&data).unwrap();
        assert_eq!(zero.coefficients()[0], 0.0);
        assert!((zero.intercept() - 4.0).abs() < 1e-12);
    }

    #[test]
    fn lasso_zeroes_irrelevant_features() {
        let (data, mut weights) = make_regression(200, 10, 1.0, 0.5, 11);
        // Make the last six features irrelevant.
        for w in &mut weights[4..] {
            *w = 0.0;
        }
        let mut rng = rubigo_core::Rng::new(11);
        let y: Vec<f64> = data
            .records()
            .matvec(&weights)
            .iter()
            .map(|clean| clean + 1.0 + rng.gaussian(0.0, 0.5))
            .collect();
        let data = Dataset::new(data.records().clone(), y);
        let model = Lasso::params().alpha(0.2).fit(&data).unwrap();
        assert!(model.converged());
        let w = model.coefficients();
        assert!(w[4..].iter().all(|&v| v == 0.0), "{w:?}");
        for (a, t) in w[..4].iter().zip(&weights) {
            assert!((a - t).abs() < 0.4, "{a} vs {t}");
        }
    }

    #[test]
    fn alpha_zero_matches_ols() {
        let (data, _) = make_regression(100, 3, 2.0, 0.3, 12);
        let net = ElasticNet::params()
            .alpha(0.0)
            .tol(1e-10)
            .fit(&data)
            .unwrap();
        let ols = LinearRegression::params().fit(&data).unwrap();
        assert!(net.converged());
        for (a, b) in net.coefficients().iter().zip(ols.coefficients()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        assert!((net.intercept() - ols.intercept()).abs() < 1e-5);
    }

    #[test]
    fn l1_ratio_zero_matches_ridge() {
        // ElasticNet's ridge term α/2‖w‖² on a 1/(2n) loss equals Ridge with alpha·n.
        let (data, _) = make_regression(80, 3, 0.0, 0.5, 13);
        let alpha = 0.3;
        let net = ElasticNet::params()
            .alpha(alpha)
            .l1_ratio(0.0)
            .tol(1e-12)
            .fit(&data)
            .unwrap();
        let ridge = Ridge::params().alpha(alpha * 80.0).fit(&data).unwrap();
        for (a, b) in net.coefficients().iter().zip(ridge.coefficients()) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn stronger_penalty_is_sparser() {
        let (data, _) = make_regression(100, 8, 0.0, 1.0, 14);
        let zeros = |alpha: f64| {
            let m = ElasticNet::params().alpha(alpha).fit(&data).unwrap();
            m.coefficients().iter().filter(|&&w| w == 0.0).count()
        };
        assert!(zeros(0.01) <= zeros(1.0) && zeros(1.0) <= zeros(100.0));
        assert_eq!(zeros(100.0), 8);
    }

    #[test]
    fn reports_non_convergence() {
        let (data, _) = make_regression(100, 8, 0.0, 1.0, 15);
        let model = ElasticNet::params()
            .alpha(1e-3)
            .tol(1e-12)
            .max_iter(1)
            .fit(&data)
            .unwrap();
        assert_eq!(model.n_iter(), 1);
        assert!(!model.converged());
    }

    #[test]
    fn constant_feature_and_no_intercept() {
        let x = Matrix::from_rows(&[[1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [4.0, 5.0]]);
        let data = Dataset::new(x, vec![2.0, 4.0, 6.0, 8.0]);
        let model = Lasso::params().alpha(0.01).fit(&data).unwrap();
        assert_eq!(model.coefficients()[1], 0.0);
        let origin = Lasso::params()
            .alpha(0.01)
            .fit_intercept(false)
            .fit(&data)
            .unwrap();
        assert_eq!(origin.intercept(), 0.0);
    }

    #[test]
    fn constant_target_converges_immediately() {
        // Centred y is all zeros: w = 0 is optimal with a duality gap of exactly 0, so the
        // tolerance tol·‖y‖² = 0 must count as met.
        let x = Matrix::from_rows(&[[1.0], [2.0], [3.0]]);
        let data = Dataset::new(x, vec![5.0, 5.0, 5.0]);
        let model = Lasso::params().alpha(0.1).fit(&data).unwrap();
        assert!(model.converged());
        assert_eq!(model.n_iter(), 1);
        assert_eq!(model.coefficients(), &[0.0]);
        assert!((model.intercept() - 5.0).abs() < 1e-12);
    }

    #[test]
    fn invalid_parameters() {
        let (data, _) = make_regression(10, 2, 0.0, 0.0, 16);
        let bad = [
            ElasticNet::params().alpha(-1.0),
            ElasticNet::params().alpha(f64::NAN),
            ElasticNet::params().l1_ratio(1.5),
            ElasticNet::params().l1_ratio(f64::NAN),
            ElasticNet::params().max_iter(0),
            ElasticNet::params().tol(0.0),
            ElasticNet::params().tol(f64::INFINITY),
        ];
        for params in bad {
            assert!(matches!(params.fit(&data), Err(Error::InvalidParameter(_))));
        }
        let empty = Dataset::new(Matrix::zeros(0, 2), Vec::<f64>::new());
        assert!(matches!(
            Lasso::params().fit(&empty),
            Err(Error::EmptyDataset)
        ));
    }

    #[test]
    #[should_panic(expected = "fitted on 2 features")]
    fn wrong_feature_count_panics() {
        let (data, _) = make_regression(10, 2, 0.0, 0.0, 17);
        Lasso::params()
            .fit(&data)
            .unwrap()
            .predict(&Matrix::zeros(1, 1));
    }

    #[test]
    fn stopping_early_without_an_l1_penalty_is_not_convergence() {
        // Strongly correlated features make coordinate descent slow.
        let x = Matrix::from_fn(20, 2, |r, c| {
            r as f64 + if c == 1 && r % 2 == 0 { 0.5 } else { 0.0 }
        });
        let y = (0..20)
            .map(|r| if r % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let d = Dataset::new(x, y);
        let params = ElasticNet::params().alpha(1e-6).l1_ratio(0.0);
        assert!(!params.clone().max_iter(1).fit(&d).unwrap().converged());
        assert!(params.max_iter(1_000_000).fit(&d).unwrap().converged());
    }
}
