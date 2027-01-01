//! Linear SVM trained by dual coordinate descent.

use rubigo_core::matrix::dot;
use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Fit, Matrix, ParamGuard, Predict, Result, Rng, ensure};

use crate::ClassWeight;

/// The loss on margin violations `ξ = max(0, 1 − y wᵀx)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Loss {
    /// `C ξ`: the classic SVM; the multipliers are bounded by `C`.
    Hinge,
    /// `C ξ²`: differentiable, usually converges faster (scikit-learn's default).
    #[default]
    SquaredHinge,
}

/// Hyperparameters of a [`LinearSvc`]; build with [`LinearSvc::params`].
#[derive(Clone, Debug)]
pub struct LinearSvcParams {
    c: f64,
    loss: Loss,
    tol: f64,
    max_iter: usize,
    fit_intercept: bool,
    intercept_scaling: f64,
    class_weight: ClassWeight,
    seed: u64,
}

impl Default for LinearSvcParams {
    fn default() -> Self {
        Self {
            c: 1.0,
            loss: Loss::SquaredHinge,
            tol: 1e-4,
            max_iter: 1000,
            fit_intercept: true,
            intercept_scaling: 1.0,
            class_weight: ClassWeight::Uniform,
            seed: 0,
        }
    }
}

impl LinearSvcParams {
    /// The penalty on margin violations (default 1).
    pub fn c(mut self, c: f64) -> Self {
        self.c = c;
        self
    }

    /// Hinge or squared hinge (default [`Loss::SquaredHinge`]).
    pub fn loss(mut self, loss: Loss) -> Self {
        self.loss = loss;
        self
    }

    /// Stop when the spread of the projected gradient falls below this (default `1e-4`).
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// The most passes over the data per binary problem (default 1000); check
    /// [`LinearSvc::converged`].
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Whether to learn an intercept (default `true`).
    pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    /// The value of the constant feature appended to learn the intercept (default 1). As
    /// in liblinear the intercept is regularised; a larger value weakens that.
    pub fn intercept_scaling(mut self, intercept_scaling: f64) -> Self {
        self.intercept_scaling = intercept_scaling;
        self
    }

    /// Per-class multipliers of `C` (default [`ClassWeight::Uniform`]).
    pub fn class_weight(mut self, class_weight: ClassWeight) -> Self {
        self.class_weight = class_weight;
        self
    }

    /// Seed of the random order in which coordinates are visited (default 0).
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

impl ParamGuard for LinearSvcParams {
    fn check(&self) -> Result<()> {
        crate::check_common(self.c, self.tol, self.max_iter)?;
        ensure!(
            self.intercept_scaling.is_finite() && self.intercept_scaling > 0.0,
            "intercept_scaling must be finite and positive, got {}",
            self.intercept_scaling
        );
        self.class_weight.check()
    }
}

/// A fitted linear support vector classifier: `f(x) = wᵀx + b`.
///
/// Each binary problem is solved in the dual by coordinate descent with shrinking
/// (Hsieh, Chang, Lin, Keerthi & Sundararajan, 2008, "A dual coordinate descent method for
/// large-scale linear SVM"), the algorithm of liblinear: one pass costs `O(nnz(X))` and
/// no kernel matrix is formed. With `k > 2` classes it trains `k` one-vs-rest classifiers
/// and predicts the class with the largest decision value; with two classes it trains one,
/// whose positive side is the larger label.
#[derive(Clone, Debug)]
pub struct LinearSvc {
    classes: Vec<usize>,
    weights: Matrix,
    intercepts: Vec<f64>,
    n_iter: Vec<usize>,
    converged: bool,
}

impl LinearSvc {
    /// Default hyperparameters: `C = 1`, squared hinge loss, `tol = 1e-4`, 1000 passes.
    pub fn params() -> LinearSvcParams {
        LinearSvcParams::default()
    }

    /// The distinct class labels seen during fitting, sorted.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    /// The weight vectors, one row per binary classifier (one row for two classes, one per
    /// class otherwise).
    pub fn weights(&self) -> &Matrix {
        &self.weights
    }

    /// The intercept of each binary classifier (0 without `fit_intercept`).
    pub fn intercepts(&self) -> &[f64] {
        &self.intercepts
    }

    /// The passes over the data taken by each binary classifier.
    pub fn n_iter(&self) -> &[usize] {
        &self.n_iter
    }

    /// Whether every binary problem met the tolerance before `max_iter`.
    pub fn converged(&self) -> bool {
        self.converged
    }

    pub fn n_features(&self) -> usize {
        self.weights.cols()
    }

    /// `X wᵀ + b`: one row per record, one column per binary classifier.
    ///
    /// # Panics
    ///
    /// If `records` does not have the number of features the model was fitted on.
    pub fn decision_function(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.n_features());
        let mut out = records.matmul(&self.weights.transpose());
        for r in 0..out.rows() {
            for (value, b) in out.row_mut(r).iter_mut().zip(&self.intercepts) {
                *value += b;
            }
        }
        out
    }
}

/// The result of one binary problem: weights, intercept, passes, convergence.
struct Binary {
    w: Vec<f64>,
    intercept: f64,
    n_iter: usize,
    converged: bool,
}

impl LinearSvcParams {
    /// Dual coordinate descent for labels `y ∈ {−1, +1}` and per-record penalties `c`.
    fn solve_binary(&self, x: &Matrix, y: &[f64], c: &[f64], rng: &mut Rng) -> Binary {
        let (n, d) = x.shape();
        let bias = if self.fit_intercept {
            self.intercept_scaling
        } else {
            0.0
        };
        // Hinge: αᵢ ∈ [0, Cᵢ]; squared hinge: αᵢ ≥ 0 with a diagonal term 1 / (2Cᵢ).
        let (upper, diagonal): (Vec<f64>, Vec<f64>) = c
            .iter()
            .map(|&ci| match self.loss {
                Loss::Hinge => (ci, 0.0),
                Loss::SquaredHinge => (f64::INFINITY, 0.5 / ci),
            })
            .unzip();
        let qd: Vec<f64> = (0..n)
            .map(|i| dot(x.row(i), x.row(i)) + bias * bias + diagonal[i])
            .collect();

        let mut w = vec![0.0; d];
        let mut w_bias = 0.0;
        let mut alpha = vec![0.0; n];
        let mut index: Vec<usize> = (0..n).collect();
        let mut active = n;
        let (mut pg_max_old, mut pg_min_old) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut n_iter = 0;
        let mut converged = false;

        while n_iter < self.max_iter {
            n_iter += 1;
            rng.shuffle(&mut index[..active]);
            let (mut pg_max, mut pg_min) = (f64::NEG_INFINITY, f64::INFINITY);
            let mut s = 0;
            while s < active {
                let i = index[s];
                let xi = x.row(i);
                let g = y[i] * (dot(&w, xi) + w_bias * bias) - 1.0 + diagonal[i] * alpha[i];
                // The projected gradient; variables stuck at a bound are shrunk away.
                let pg = if alpha[i] == 0.0 {
                    if g > pg_max_old {
                        active -= 1;
                        index.swap(s, active);
                        continue;
                    }
                    g.min(0.0)
                } else if alpha[i] == upper[i] {
                    if g < pg_min_old {
                        active -= 1;
                        index.swap(s, active);
                        continue;
                    }
                    g.max(0.0)
                } else {
                    g
                };
                pg_max = pg_max.max(pg);
                pg_min = pg_min.min(pg);
                if pg.abs() > 1e-12 {
                    let old = alpha[i];
                    alpha[i] = (old - g / qd[i]).clamp(0.0, upper[i]);
                    let step = (alpha[i] - old) * y[i];
                    for (wj, xj) in w.iter_mut().zip(xi) {
                        *wj += step * xj;
                    }
                    w_bias += step * bias;
                }
                s += 1;
            }

            if pg_max - pg_min <= self.tol {
                if active == n {
                    converged = true;
                    break;
                }
                // Converged on the active set: check every variable once more.
                active = n;
                (pg_max_old, pg_min_old) = (f64::INFINITY, f64::NEG_INFINITY);
                continue;
            }
            pg_max_old = if pg_max <= 0.0 { f64::INFINITY } else { pg_max };
            pg_min_old = if pg_min >= 0.0 {
                f64::NEG_INFINITY
            } else {
                pg_min
            };
        }
        Binary {
            w,
            intercept: w_bias * bias,
            n_iter,
            converged,
        }
    }
}

impl Fit<usize> for LinearSvcParams {
    type Object = LinearSvc;

    /// # Errors
    ///
    /// Invalid hyperparameters, fewer than 2 records or classes, non-finite values, or
    /// [`ClassWeight::Manual`] weights missing a class.
    fn fit(&self, dataset: &Dataset<usize>) -> Result<LinearSvc> {
        self.check()?;
        let classes = crate::validate_classification(dataset)?;
        let targets = dataset.targets();
        let weights = self.class_weight.resolve(&classes, targets)?;
        let class_of: Vec<usize> = targets
            .iter()
            .map(|t| classes.binary_search(t).expect("every target is a class"))
            .collect();
        let c: Vec<f64> = class_of.iter().map(|&k| self.c * weights[k]).collect();

        // Two classes: one problem with the larger label positive; otherwise one per class.
        let positives: Vec<usize> = if classes.len() == 2 {
            vec![1]
        } else {
            (0..classes.len()).collect()
        };
        let mut rng = Rng::new(self.seed);
        let d = dataset.nfeatures();
        let mut w = Matrix::zeros(positives.len(), d);
        let mut intercepts = Vec::with_capacity(positives.len());
        let mut n_iter = Vec::with_capacity(positives.len());
        let mut converged = true;
        for (row, &positive) in positives.iter().enumerate() {
            let y: Vec<f64> = class_of
                .iter()
                .map(|&k| if k == positive { 1.0 } else { -1.0 })
                .collect();
            let binary = self.solve_binary(dataset.records(), &y, &c, &mut rng);
            w.row_mut(row).copy_from_slice(&binary.w);
            intercepts.push(binary.intercept);
            n_iter.push(binary.n_iter);
            converged &= binary.converged;
        }
        Ok(LinearSvc {
            classes,
            weights: w,
            intercepts,
            n_iter,
            converged,
        })
    }
}

impl Predict<usize> for LinearSvc {
    /// The sign of the decision value for two classes, otherwise the class whose
    /// one-vs-rest classifier is most confident.
    ///
    /// # Panics
    ///
    /// If `records` does not have the number of features the model was fitted on.
    fn predict(&self, records: &Matrix) -> Vec<usize> {
        let decisions = self.decision_function(records);
        decisions
            .iter_rows()
            .map(|values| {
                if let [value] = values {
                    return self.classes[usize::from(*value > 0.0)];
                }
                // Reversed, so that ties go to the smaller label as in the other models.
                let best = (0..values.len())
                    .rev()
                    .max_by(|&a, &b| values[a].total_cmp(&values[b]))
                    .expect("at least three classes");
                self.classes[best]
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Kernel, Svc};
    use rubigo_core::datasets::{make_blobs, make_linear_classification};
    use rubigo_core::metrics::accuracy;

    fn train_accuracy(model: &LinearSvc, data: &Dataset<usize>) -> f64 {
        accuracy(data.targets(), &model.predict(data.records()))
    }

    #[test]
    fn separable_data_is_classified_perfectly() {
        let data = make_linear_classification(300, 4, 0.0, 1);
        for loss in [Loss::Hinge, Loss::SquaredHinge] {
            let model = LinearSvc::params()
                .c(100.0)
                .loss(loss)
                .max_iter(5000)
                .fit(&data)
                .unwrap();
            assert_eq!(train_accuracy(&model, &data), 1.0, "{loss:?}");
            assert_eq!(model.weights().shape(), (1, 4));
        }
    }

    #[test]
    fn hinge_loss_matches_the_kernel_svm() {
        // With the intercept scaled up, its regularisation is negligible and the problem is
        // the same as SVC with a linear kernel.
        let data = make_linear_classification(100, 2, 0.05, 2);
        let linear = LinearSvc::params()
            .loss(Loss::Hinge)
            .intercept_scaling(30.0)
            .tol(1e-6)
            .max_iter(100_000)
            .fit(&data)
            .unwrap();
        assert!(linear.converged());
        let kernel = Svc::params()
            .kernel(Kernel::Linear)
            .tol(1e-6)
            .fit(&data)
            .unwrap();
        let w_kernel = kernel.dual_coef().matmul(kernel.support_vectors());
        for j in 0..2 {
            let diff = (linear.weights()[(0, j)] - w_kernel[(0, j)]).abs();
            assert!(diff < 1e-3, "weight {j}: {diff}");
        }
        assert!((linear.intercepts()[0] - kernel.intercepts()[0]).abs() < 1e-3);
    }

    #[test]
    fn multiclass_one_vs_rest() {
        let data = make_blobs(300, 3, 4, 1.0, 3);
        let (train, test) = data.split(0.7);
        let model = LinearSvc::params().fit(&train).unwrap();
        assert_eq!(model.weights().shape(), (3, 4));
        assert_eq!(model.intercepts().len(), 3);
        let acc = accuracy(test.targets(), &model.predict(test.records()));
        assert!(acc >= 0.95, "accuracy {acc}");
    }

    #[test]
    fn without_intercept_the_boundary_passes_through_the_origin() {
        let data = make_linear_classification(100, 2, 0.0, 4);
        let model = LinearSvc::params().fit_intercept(false).fit(&data).unwrap();
        assert_eq!(model.intercepts(), &[0.0]);
        assert!(train_accuracy(&model, &data) > 0.95);
    }

    #[test]
    fn deterministic_with_a_seed() {
        let data = make_blobs(90, 3, 3, 2.0, 5);
        let a = LinearSvc::params().seed(1).fit(&data).unwrap();
        let b = LinearSvc::params().seed(1).fit(&data).unwrap();
        assert_eq!(a.weights(), b.weights());
    }

    #[test]
    fn hinge_multipliers_are_bounded_by_c() {
        // Overlapping classes: every update is clipped to [0, C], so the weights stay
        // within C · Σ‖xᵢ‖.
        let data = make_linear_classification(200, 2, 0.2, 6);
        let c = 0.01;
        let model = LinearSvc::params()
            .c(c)
            .loss(Loss::Hinge)
            .fit(&data)
            .unwrap();
        let bound: f64 = data
            .records()
            .iter_rows()
            .map(|r| dot(r, r).sqrt() + 1.0)
            .sum::<f64>()
            * c;
        let norm = dot(model.weights().row(0), model.weights().row(0)).sqrt();
        assert!(norm <= bound);
        assert!(model.converged());
    }

    #[test]
    fn balanced_weights_favour_the_rare_class() {
        let mut rows = vec![];
        let mut targets = vec![];
        for i in 0..40 {
            rows.push([i as f64 / 40.0]);
            targets.push(0);
        }
        for i in 0..4 {
            rows.push([0.8 + i as f64 / 40.0]);
            targets.push(1);
        }
        let data = Dataset::new(Matrix::from_rows(&rows), targets);
        let probe = Matrix::from_rows(&[[0.8]]);
        let plain = LinearSvc::params().c(0.5).fit(&data).unwrap();
        let balanced = LinearSvc::params()
            .c(0.5)
            .class_weight(ClassWeight::Balanced)
            .fit(&data)
            .unwrap();
        assert!(
            balanced.decision_function(&probe)[(0, 0)] > plain.decision_function(&probe)[(0, 0)]
        );
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let data = make_blobs(20, 2, 2, 1.0, 1);
        for params in [
            LinearSvc::params().c(-1.0),
            LinearSvc::params().tol(f64::NAN),
            LinearSvc::params().max_iter(0),
            LinearSvc::params().intercept_scaling(0.0),
        ] {
            assert!(params.fit(&data).is_err(), "{params:?}");
        }
        let one_class = Dataset::new(Matrix::zeros(3, 1), vec![0, 0, 0]);
        assert!(LinearSvc::params().fit(&one_class).is_err());
        let inf = Dataset::new(Matrix::from_rows(&[[0.0], [f64::INFINITY]]), vec![0, 1]);
        assert!(LinearSvc::params().fit(&inf).is_err());
    }

    #[test]
    #[should_panic(expected = "fitted on 2 features")]
    fn predict_checks_the_width() {
        let model = LinearSvc::params()
            .fit(&make_blobs(20, 2, 2, 1.0, 1))
            .unwrap();
        model.predict(&Matrix::zeros(1, 1));
    }

    #[test]
    fn ties_go_to_the_smallest_label() {
        let model = LinearSvc {
            classes: vec![0, 1, 2],
            weights: Matrix::zeros(3, 1),
            intercepts: vec![0.0; 3],
            n_iter: vec![1; 3],
            converged: true,
        };
        assert_eq!(model.predict(&Matrix::from_rows(&[[1.0]])), [0]);
    }
}
