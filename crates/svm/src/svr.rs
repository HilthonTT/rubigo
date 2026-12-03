//! Kernel ε-support-vector regression.

use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Error, Fit, Matrix, ParamGuard, Predict, Result, ensure};

use crate::kernel::{Kernel, KernelCache};
use crate::smo::{Problem, solve};

/// Hyperparameters of an [`Svr`]; build with [`Svr::params`].
#[derive(Clone, Debug)]
pub struct SvrParams {
    c: f64,
    epsilon: f64,
    kernel: Kernel,
    tol: f64,
    max_iter: usize,
    cache_size: f64,
}

impl Default for SvrParams {
    fn default() -> Self {
        Self {
            c: 1.0,
            epsilon: 0.1,
            kernel: Kernel::default(),
            tol: 1e-3,
            max_iter: 1_000_000,
            cache_size: 200.0,
        }
    }
}

impl SvrParams {
    /// The penalty on errors larger than `epsilon` (default 1).
    pub fn c(mut self, c: f64) -> Self {
        self.c = c;
        self
    }

    /// The half-width of the tube within which errors cost nothing (default 0.1, ≥ 0).
    pub fn epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// The kernel (default RBF with [`Gamma::Scale`](crate::Gamma::Scale)).
    pub fn kernel(mut self, kernel: Kernel) -> Self {
        self.kernel = kernel;
        self
    }

    /// Stop when the maximal KKT violation falls below this (default `1e-3`).
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// The most SMO steps (default 1 000 000); check [`Svr::converged`].
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Memory for cached kernel rows, in MB (default 200).
    pub fn cache_size(mut self, megabytes: f64) -> Self {
        self.cache_size = megabytes;
        self
    }
}

impl ParamGuard for SvrParams {
    fn check(&self) -> Result<()> {
        crate::check_common(self.c, self.tol, self.max_iter)?;
        ensure!(
            self.epsilon.is_finite() && self.epsilon >= 0.0,
            "epsilon must be finite and non-negative, got {}",
            self.epsilon
        );
        ensure!(
            self.cache_size.is_finite() && self.cache_size >= 0.0,
            "cache_size must be a non-negative number of MB, got {}",
            self.cache_size
        );
        self.kernel.check()
    }
}

/// A fitted ε-support-vector regressor: `f(x) = Σ βᵢ K(xᵢ, x) + b`.
///
/// Training solves the ε-SVR dual over `α, α* ∈ [0, C]` with `β = α − α*`, as one
/// SMO problem with two variables per record (libsvm's formulation, same solver and
/// kernel cache as [`Svc`](crate::Svc)). Records predicted within `epsilon` of their target
/// get `β = 0` and are not support vectors.
#[derive(Clone, Debug)]
pub struct Svr {
    kernel: Kernel,
    support: Vec<usize>,
    support_vectors: Matrix,
    dual_coef: Vec<f64>,
    intercept: f64,
    objective: f64,
    n_iter: usize,
    converged: bool,
}

impl Svr {
    /// Default hyperparameters: `C = 1`, `epsilon = 0.1`, RBF kernel with `γ = scale`.
    pub fn params() -> SvrParams {
        SvrParams::default()
    }

    /// The kernel, with `γ` resolved to the value used.
    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// The support vectors, in training order.
    pub fn support_vectors(&self) -> &Matrix {
        &self.support_vectors
    }

    /// The training-set index of each support vector.
    pub fn support(&self) -> &[usize] {
        &self.support
    }

    /// The coefficient `βᵢ = αᵢ − αᵢ*` of each support vector, in `[−C, C]`, summing to 0.
    pub fn dual_coef(&self) -> &[f64] {
        &self.dual_coef
    }

    pub fn intercept(&self) -> f64 {
        self.intercept
    }

    /// The final value of the dual objective
    /// `½ βᵀKβ + ε Σ(α + α*) − Σ yᵢβᵢ`.
    pub fn dual_objective(&self) -> f64 {
        self.objective
    }

    /// The SMO steps taken.
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }

    /// Whether training met the tolerance before `max_iter`.
    pub fn converged(&self) -> bool {
        self.converged
    }

    pub fn n_features(&self) -> usize {
        self.support_vectors.cols()
    }
}

impl Fit<f64> for SvrParams {
    type Object = Svr;

    /// # Errors
    ///
    /// Invalid hyperparameters, an empty dataset, or non-finite records or targets.
    fn fit(&self, dataset: &Dataset<f64>) -> Result<Svr> {
        self.check()?;
        dataset.ensure_samples(1)?;
        let records = dataset.records();
        let targets = dataset.targets();
        if !records.is_finite() || targets.iter().any(|t| !t.is_finite()) {
            return Err(Error::invalid_parameter(
                "the records or targets contain NaN or infinite values",
            ));
        }
        let n = records.rows();
        let kernel = self.kernel.resolve(records);
        let mut cache = KernelCache::new(records, kernel, self.cache_size);
        // Variables 0..n are α (y = +1), n..2n are α* (y = −1), both on record t mod n.
        let problem = Problem {
            kernel: &mut cache,
            sample: (0..2 * n).map(|t| t % n).collect(),
            y: (0..2 * n).map(|t| if t < n { 1.0 } else { -1.0 }).collect(),
            p: (0..2 * n)
                .map(|t| {
                    if t < n {
                        self.epsilon - targets[t]
                    } else {
                        self.epsilon + targets[t - n]
                    }
                })
                .collect(),
            c: vec![self.c; 2 * n],
        };
        let solution = solve(problem, self.tol, self.max_iter);
        let beta: Vec<f64> = (0..n)
            .map(|i| solution.alpha[i] - solution.alpha[i + n])
            .collect();
        let support: Vec<usize> = (0..n).filter(|&i| beta[i] != 0.0).collect();
        Ok(Svr {
            kernel,
            support_vectors: records.select_rows(&support),
            dual_coef: support.iter().map(|&i| beta[i]).collect(),
            support,
            intercept: -solution.rho,
            objective: solution.objective,
            n_iter: solution.n_iter,
            converged: solution.converged,
        })
    }
}

impl Predict<f64> for Svr {
    /// # Panics
    ///
    /// If `records` does not have the number of features the model was fitted on.
    fn predict(&self, records: &Matrix) -> Vec<f64> {
        assert_features(records, self.n_features());
        records
            .iter_rows()
            .map(|x| {
                self.intercept
                    + self
                        .support_vectors
                        .iter_rows()
                        .zip(&self.dual_coef)
                        .map(|(sv, beta)| beta * self.kernel.compute(x, sv))
                        .sum::<f64>()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::Rng;
    use rubigo_core::datasets::make_regression;
    use rubigo_core::metrics::{mean_absolute_error, r2_score};

    #[test]
    fn linear_kernel_recovers_a_line() {
        let x = Matrix::from_fn(30, 1, |r, _| r as f64 / 10.0);
        let y: Vec<f64> = x.column(0).iter().map(|v| 2.0 * v - 1.0).collect();
        let model = Svr::params()
            .kernel(Kernel::Linear)
            .c(100.0)
            .epsilon(0.01)
            .tol(1e-6)
            .fit(&Dataset::new(x.clone(), y.clone()))
            .unwrap();
        assert!(model.converged());
        let predicted = model.predict(&x);
        assert!(mean_absolute_error(&y, &predicted) < 0.011);
        // Most points lie strictly inside the tube: few support vectors.
        assert!(model.support().len() <= 4, "{:?}", model.support());
        let slope = model
            .dual_coef()
            .iter()
            .zip(model.support_vectors().iter_rows())
            .map(|(b, sv)| b * sv[0])
            .sum::<f64>();
        assert!((slope - 2.0).abs() < 0.02 && (model.intercept() + 1.0).abs() < 0.02);
    }

    #[test]
    fn rbf_fits_a_sine() {
        let mut rng = Rng::new(1);
        let x = Matrix::from_fn(150, 1, |_, _| rng.uniform(0.0, 6.0));
        let y: Vec<f64> = x
            .column(0)
            .iter()
            .map(|v| v.sin() + rng.gaussian(0.0, 0.05))
            .collect();
        let data = Dataset::new(x, y);
        let (train, test) = data.split(0.7);
        let model = Svr::params().c(10.0).fit(&train).unwrap();
        let r2 = r2_score(test.targets(), &model.predict(test.records()));
        assert!(r2 > 0.97, "r² {r2}");
    }

    #[test]
    fn dual_coefficients_satisfy_the_constraints() {
        let (data, _) = make_regression(60, 3, 0.0, 5.0, 2);
        let c = 0.5;
        let model = Svr::params().c(c).fit(&data).unwrap();
        assert!(model.dual_coef().iter().all(|b| b.abs() <= c + 1e-12));
        assert!(model.dual_coef().iter().sum::<f64>().abs() < 1e-9);
        assert_eq!(model.support_vectors().rows(), model.support().len());
    }

    #[test]
    fn constant_targets_need_no_support_vectors() {
        let data = Dataset::new(Matrix::from_fn(5, 2, |r, c| (r + c) as f64), vec![3.0; 5]);
        let model = Svr::params().fit(&data).unwrap();
        assert!(model.support().is_empty());
        assert_eq!(model.predict(&Matrix::zeros(1, 2)), vec![3.0]);
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let data = Dataset::new(Matrix::zeros(2, 1), vec![0.0, 1.0]);
        assert!(Svr::params().epsilon(-0.1).fit(&data).is_err());
        assert!(Svr::params().c(0.0).fit(&data).is_err());
        assert!(
            Svr::params()
                .fit(&Dataset::new(Matrix::zeros(0, 1), vec![]))
                .is_err()
        );
        let nan = Dataset::new(Matrix::zeros(2, 1), vec![0.0, f64::NAN]);
        assert!(Svr::params().fit(&nan).is_err());
    }

    #[test]
    #[should_panic(expected = "fitted on 1 features")]
    fn predict_checks_the_width() {
        let data = Dataset::new(Matrix::from_rows(&[[0.0], [1.0]]), vec![0.0, 1.0]);
        Svr::params()
            .fit(&data)
            .unwrap()
            .predict(&Matrix::zeros(1, 2));
    }
}
