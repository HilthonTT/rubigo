//! Multinomial logistic regression fitted with L-BFGS.

use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Error, Fit, Matrix, ParamGuard, Predict, PredictProba, Result, ensure};

use crate::common::{check_finite_records, check_non_negative};
use crate::lbfgs;

/// Hyperparameters of [`LogisticRegression`].
#[derive(Clone, Debug)]
pub struct LogisticRegressionParams {
    alpha: f64,
    fit_intercept: bool,
    max_iter: usize,
    tol: f64,
}

impl Default for LogisticRegressionParams {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            fit_intercept: true,
            max_iter: 100,
            tol: 1e-6,
        }
    }
}

impl LogisticRegressionParams {
    /// Strength of the L2 penalty `α/2 ‖W‖²` added to the summed log-loss (default 1.0,
    /// must be ≥ 0). This is scikit-learn's `C = 1/α`; 0 means no penalty (the weights
    /// then grow without bound on separable data, limited only by `max_iter`).
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Whether to learn an (unpenalised) intercept per class (default `true`).
    pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    /// Maximum number of L-BFGS iterations (default 100, must be ≥ 1).
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Stop once every entry of the gradient of the mean loss is at most `tol` in
    /// absolute value (default 1e-6, must be > 0).
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }
}

impl ParamGuard for LogisticRegressionParams {
    fn check(&self) -> Result<()> {
        check_non_negative("alpha", self.alpha)?;
        ensure!(self.max_iter >= 1, "max_iter must be at least 1");
        ensure!(
            self.tol.is_finite() && self.tol > 0.0,
            "tol must be finite and > 0, got {}",
            self.tol
        );
        Ok(())
    }
}

/// The penalised multinomial log-loss, divided by the number of records.
struct Objective<'a> {
    records: &'a Matrix,
    /// Index into the present classes of each record's label.
    labels: Vec<usize>,
    n_classes: usize,
    alpha: f64,
    fit_intercept: bool,
}

impl Objective<'_> {
    /// Value and gradient at `theta`, laid out as the `K × p` weights (row-major) followed
    /// by the `K` intercepts.
    ///
    /// `L = 1/n [Σᵢ (logsumexp(zᵢ) − zᵢ,yᵢ) + α/2 ‖W‖²]` with `zᵢ = W xᵢ + b`; the
    /// gradient is `1/n [(P − Y)ᵀ X + α W]` for the weights and `1/n Σᵢ (pᵢ − yᵢ)` for
    /// the intercepts, where `P` holds the softmax probabilities and `Y` the one-hot labels.
    fn evaluate(&self, theta: &[f64]) -> (f64, Vec<f64>) {
        let (n, p) = self.records.shape();
        let k = self.n_classes;
        let (weights, intercepts) = theta.split_at(k * p);
        let mut grad = vec![0.0; theta.len()];
        let mut loss = 0.0;
        let mut scores = vec![0.0; k];
        for (row, &label) in self.records.iter_rows().zip(&self.labels) {
            scores_into(row, weights, intercepts, &mut scores);
            log_softmax_in_place(&mut scores);
            loss -= scores[label];
            for (c, &log_p) in scores.iter().enumerate() {
                let residual = log_p.exp() - f64::from(u8::from(c == label));
                for (g, x) in grad[c * p..(c + 1) * p].iter_mut().zip(row) {
                    *g += residual * x;
                }
                grad[k * p + c] += residual;
            }
        }
        let squared: f64 = weights.iter().map(|w| w * w).sum();
        loss += 0.5 * self.alpha * squared;
        for (g, w) in grad[..k * p].iter_mut().zip(weights) {
            *g += self.alpha * w;
        }
        if !self.fit_intercept {
            grad[k * p..].iter_mut().for_each(|g| *g = 0.0);
        }
        let scale = 1.0 / n as f64;
        grad.iter_mut().for_each(|g| *g *= scale);
        (loss * scale, grad)
    }
}

/// `scores[c] = W[c] · x + b[c]`.
fn scores_into(x: &[f64], weights: &[f64], intercepts: &[f64], scores: &mut [f64]) {
    let p = x.len();
    for (c, s) in scores.iter_mut().enumerate() {
        *s = rubigo_core::matrix::dot(&weights[c * p..(c + 1) * p], x) + intercepts[c];
    }
}

/// Replaces scores with log-softmax probabilities and returns their log-sum-exp.
///
/// Subtracting the maximum score first keeps `exp` from overflowing:
/// `logsumexp(z) = m + ln Σ exp(zᵢ − m)`.
fn log_softmax_in_place(scores: &mut [f64]) -> f64 {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lse = max + scores.iter().map(|s| (s - max).exp()).sum::<f64>().ln();
    scores.iter_mut().for_each(|s| *s -= lse);
    lse
}

impl Fit<usize> for LogisticRegressionParams {
    type Object = LogisticRegression;

    /// Minimises the L2-penalised multinomial (softmax) log-loss with L-BFGS, starting
    /// from all-zero parameters. Not converging within `max_iter` is not an error: check
    /// [`LogisticRegression::converged`].
    ///
    /// # Errors
    ///
    /// On invalid parameters, an empty dataset, non-finite records, or fewer than two
    /// distinct classes among the targets.
    fn fit(&self, dataset: &Dataset<usize>) -> Result<LogisticRegression> {
        self.check()?;
        dataset.ensure_samples(1)?;
        check_finite_records(dataset.records())?;
        let counts = dataset.class_counts();
        let classes: Vec<usize> = (0..counts.len()).filter(|&c| counts[c] > 0).collect();
        if classes.len() < 2 {
            return Err(Error::invalid_parameter(format!(
                "logistic regression needs at least 2 classes, the targets have {}",
                classes.len()
            )));
        }
        let mut position = vec![0; counts.len()];
        for (i, &c) in classes.iter().enumerate() {
            position[c] = i;
        }
        let objective = Objective {
            records: dataset.records(),
            labels: dataset.targets().iter().map(|&t| position[t]).collect(),
            n_classes: classes.len(),
            alpha: self.alpha,
            fit_intercept: self.fit_intercept,
        };
        let (k, p) = (classes.len(), dataset.nfeatures());
        let options = lbfgs::Options {
            max_iter: self.max_iter,
            grad_tol: self.tol,
            memory: 10,
        };
        let outcome = lbfgs::minimize(|t| objective.evaluate(t), vec![0.0; k * p + k], &options);
        let (weights, intercepts) = outcome.x.split_at(k * p);
        Ok(LogisticRegression {
            coefficients: Matrix::new(k, p, weights.to_vec()),
            intercepts: intercepts.to_vec(),
            classes,
            n_classes: counts.len(),
            loss: outcome.value,
            n_iter: outcome.n_iter,
            converged: outcome.converged,
        })
    }
}

/// A fitted multinomial logistic regression classifier:
/// `P(class c | x) = softmax(W x + b)_c`.
///
/// Only the classes present in the training targets are modelled; they are listed by
/// [`LogisticRegression::classes`] and index the rows of the coefficients. Probabilities
/// still have one column per class label `0..n_classes`, with zeros for absent classes.
#[derive(Clone, Debug)]
pub struct LogisticRegression {
    coefficients: Matrix,
    intercepts: Vec<f64>,
    classes: Vec<usize>,
    n_classes: usize,
    loss: f64,
    n_iter: usize,
    converged: bool,
}

impl LogisticRegression {
    /// The hyperparameters to fit a model with:
    /// `LogisticRegression::params().alpha(0.1).fit(&data)`.
    pub fn params() -> LogisticRegressionParams {
        LogisticRegressionParams::default()
    }

    /// The weights, one row per class in [`LogisticRegression::classes`] and one column
    /// per feature.
    pub fn coefficients(&self) -> &Matrix {
        &self.coefficients
    }

    /// One intercept per class in [`LogisticRegression::classes`] (zeros when fitted
    /// without intercepts).
    pub fn intercepts(&self) -> &[f64] {
        &self.intercepts
    }

    /// The class labels seen during fitting, in increasing order.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    /// Number of probability columns: the largest label (or number of target names)
    /// of the training dataset plus one.
    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    /// The final value of the penalised mean log-loss.
    pub fn loss(&self) -> f64 {
        self.loss
    }

    /// Number of L-BFGS iterations run.
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }

    /// Whether L-BFGS met the gradient tolerance before `max_iter` ran out.
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// The raw scores `W x + b`: one row per record, one column per class in
    /// [`LogisticRegression::classes`].
    ///
    /// # Panics
    ///
    /// If `records` does not have the number of features the model was fitted on.
    pub fn decision_function(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.coefficients.cols());
        let k = self.classes.len();
        let mut out = Matrix::zeros(records.rows(), k);
        for (r, row) in records.iter_rows().enumerate() {
            scores_into(
                row,
                self.coefficients.as_slice(),
                &self.intercepts,
                out.row_mut(r),
            );
        }
        out
    }
}

impl Predict<usize> for LogisticRegression {
    /// The most probable class of each record.
    fn predict(&self, records: &Matrix) -> Vec<usize> {
        let scores = self.decision_function(records);
        scores
            .iter_rows()
            .map(|row| {
                let best = (1..row.len()).fold(0, |b, c| if row[c] > row[b] { c } else { b });
                self.classes[best]
            })
            .collect()
    }
}

impl PredictProba for LogisticRegression {
    /// Softmax probabilities: one row per record, one column per class label
    /// `0..n_classes`; each row sums to 1.
    ///
    /// # Panics
    ///
    /// If `records` does not have the number of features the model was fitted on.
    fn predict_proba(&self, records: &Matrix) -> Matrix {
        let mut scores = self.decision_function(records);
        let mut out = Matrix::zeros(records.rows(), self.n_classes);
        for r in 0..records.rows() {
            let row = scores.row_mut(r);
            log_softmax_in_place(row);
            for (&class, &log_p) in self.classes.iter().zip(row.iter()) {
                out[(r, class)] = log_p.exp();
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::datasets::{make_blobs, make_linear_classification};
    use rubigo_core::metrics::accuracy;

    #[test]
    fn softmax_is_stable() {
        let mut scores = [1000.0, 1000.0, -1000.0];
        let lse = log_softmax_in_place(&mut scores);
        assert!((lse - (1000.0 + 2f64.ln())).abs() < 1e-9);
        assert!((scores[0].exp() - 0.5).abs() < 1e-12);
        assert_eq!(scores[2].exp(), 0.0);
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let data = make_blobs(30, 3, 4, 2.0, 1);
        let objective = Objective {
            records: data.records(),
            labels: data.targets().to_vec(),
            n_classes: 3,
            alpha: 0.7,
            fit_intercept: true,
        };
        let mut rng = rubigo_core::Rng::new(2);
        let theta: Vec<f64> = (0..15).map(|_| rng.gaussian(0.0, 0.3)).collect();
        let (_, grad) = objective.evaluate(&theta);
        let h = 1e-6;
        for i in 0..theta.len() {
            let mut plus = theta.clone();
            let mut minus = theta.clone();
            plus[i] += h;
            minus[i] -= h;
            let numeric = (objective.evaluate(&plus).0 - objective.evaluate(&minus).0) / (2.0 * h);
            assert!(
                (numeric - grad[i]).abs() < 1e-6 * (1.0 + numeric.abs()),
                "coordinate {i}: {numeric} vs {}",
                grad[i]
            );
        }
    }

    #[test]
    fn classifies_blobs() {
        let data = make_blobs(300, 4, 3, 1.5, 1);
        let (train, test) = data.train_test_split(0.3, &mut rubigo_core::Rng::new(4));
        let model = LogisticRegression::params().fit(&train).unwrap();
        assert_eq!(model.coefficients().shape(), (4, 3));
        assert_eq!(model.intercepts().len(), 4);
        assert!(accuracy(test.targets(), &model.predict(test.records())) >= 0.95);
    }

    #[test]
    fn binary_linear_problem() {
        let data = make_linear_classification(400, 3, 0.0, 5);
        let model = LogisticRegression::params().alpha(0.1).fit(&data).unwrap();
        assert!(accuracy(data.targets(), &model.predict(data.records())) >= 0.97);
        assert_eq!(model.predict_proba(data.records()).cols(), 2);
    }

    #[test]
    fn probabilities_sum_to_one_and_match_predictions() {
        let data = make_blobs(120, 3, 2, 3.0, 6);
        let model = LogisticRegression::params().fit(&data).unwrap();
        let proba = model.predict_proba(data.records());
        let predictions = model.predict(data.records());
        for (row, &pred) in proba.iter_rows().zip(&predictions) {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(row.iter().all(|&p| (0.0..=1.0).contains(&p)));
            let argmax = (0..row.len()).fold(0, |b, c| if row[c] > row[b] { c } else { b });
            assert_eq!(argmax, pred);
        }
    }

    #[test]
    fn converges_and_is_deterministic() {
        let data = make_blobs(150, 3, 2, 2.0, 7);
        let a = LogisticRegression::params()
            .max_iter(500)
            .fit(&data)
            .unwrap();
        let b = LogisticRegression::params()
            .max_iter(500)
            .fit(&data)
            .unwrap();
        assert!(a.converged());
        assert!(a.n_iter() > 0 && a.n_iter() < 500);
        assert_eq!(a.coefficients(), b.coefficients());
    }

    #[test]
    fn symmetric_known_answer() {
        // Two mirror-image points. Only the differences d = w₁ − w₀ and b₁ − b₀ matter to
        // the log-loss; the penalty then splits the weights as ±d/2 and symmetry makes the
        // intercepts equal. The objective is −2 ln σ(d) + α d²/4, minimised (α = 1) where
        // d = 4 σ(−d).
        let x = Matrix::from_rows(&[[-1.0], [1.0]]);
        let data = Dataset::new(x, vec![0, 1]);
        let model = LogisticRegression::params()
            .tol(1e-10)
            .max_iter(200)
            .fit(&data)
            .unwrap();
        assert!(model.converged());
        let w = model.coefficients();
        assert!((w[(0, 0)] + w[(1, 0)]).abs() < 1e-8);
        assert!((model.intercepts()[0] - model.intercepts()[1]).abs() < 1e-8);
        let d = w[(1, 0)] - w[(0, 0)];
        let sigma_minus_d = 1.0 / (1.0 + d.exp());
        assert!((4.0 * sigma_minus_d - d).abs() < 1e-7, "d = {d}");
    }

    #[test]
    fn stronger_penalty_gives_smaller_weights() {
        let data = make_blobs(100, 2, 2, 1.0, 8);
        let norm = |alpha: f64| {
            let m = LogisticRegression::params()
                .alpha(alpha)
                .fit(&data)
                .unwrap();
            m.coefficients().frobenius_norm()
        };
        assert!(norm(0.01) > norm(1.0) && norm(1.0) > norm(100.0));
    }

    #[test]
    fn absent_class_gets_zero_probability() {
        let x = Matrix::from_rows(&[[0.0], [0.1], [5.0], [5.1]]);
        let data = Dataset::new(x, vec![0, 0, 2, 2]);
        let model = LogisticRegression::params().fit(&data).unwrap();
        assert_eq!(model.classes(), &[0, 2]);
        assert_eq!(model.n_classes(), 3);
        let proba = model.predict_proba(&Matrix::from_rows(&[[5.0]]));
        assert_eq!(proba.shape(), (1, 3));
        assert_eq!(proba[(0, 1)], 0.0);
        assert_eq!(
            model.predict(&Matrix::from_rows(&[[5.0], [0.0]])),
            vec![2, 0]
        );
    }

    #[test]
    fn no_intercept_and_constant_feature() {
        let x = Matrix::from_rows(&[[-2.0, 1.0], [-1.0, 1.0], [1.0, 1.0], [2.0, 1.0]]);
        let data = Dataset::new(x, vec![0, 0, 1, 1]);
        let model = LogisticRegression::params()
            .fit_intercept(false)
            .fit(&data)
            .unwrap();
        assert_eq!(model.intercepts(), &[0.0, 0.0]);
        assert_eq!(model.predict(data.records()), vec![0, 0, 1, 1]);
    }

    #[test]
    fn data_and_parameter_errors() {
        let single = Dataset::new(Matrix::from_rows(&[[0.0], [1.0]]), vec![1, 1]);
        assert!(matches!(
            LogisticRegression::params().fit(&single),
            Err(Error::InvalidParameter(_))
        ));
        let empty = Dataset::new(Matrix::zeros(0, 2), Vec::<usize>::new());
        assert!(matches!(
            LogisticRegression::params().fit(&empty),
            Err(Error::EmptyDataset)
        ));
        let nan = Dataset::new(Matrix::from_rows(&[[f64::NAN], [1.0]]), vec![0, 1]);
        assert!(LogisticRegression::params().fit(&nan).is_err());
        let data = make_blobs(10, 2, 2, 1.0, 9);
        for params in [
            LogisticRegression::params().alpha(-1.0),
            LogisticRegression::params().alpha(f64::NAN),
            LogisticRegression::params().max_iter(0),
            LogisticRegression::params().tol(-1e-3),
            LogisticRegression::params().tol(f64::NAN),
        ] {
            assert!(matches!(params.fit(&data), Err(Error::InvalidParameter(_))));
        }
    }

    #[test]
    #[should_panic(expected = "fitted on 2 features")]
    fn wrong_feature_count_panics() {
        let data = make_blobs(20, 2, 2, 1.0, 10);
        let model = LogisticRegression::params().fit(&data).unwrap();
        model.predict_proba(&Matrix::zeros(1, 3));
    }
}
