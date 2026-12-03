//! Kernel C-support-vector classification.

use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Fit, Matrix, ParamGuard, Predict, Result, ensure};

use crate::ClassWeight;
use crate::kernel::{Kernel, KernelCache};
use crate::smo::{Problem, solve};

/// Hyperparameters of an [`Svc`]; build with [`Svc::params`].
#[derive(Clone, Debug)]
pub struct SvcParams {
    c: f64,
    kernel: Kernel,
    tol: f64,
    max_iter: usize,
    class_weight: ClassWeight,
    cache_size: f64,
}

impl Default for SvcParams {
    fn default() -> Self {
        Self {
            c: 1.0,
            kernel: Kernel::default(),
            tol: 1e-3,
            max_iter: 1_000_000,
            class_weight: ClassWeight::Uniform,
            cache_size: 200.0,
        }
    }
}

impl SvcParams {
    /// The penalty on margin violations (default 1): larger fits the training data more
    /// closely, smaller gives a wider, more regularised margin.
    pub fn c(mut self, c: f64) -> Self {
        self.c = c;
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

    /// The most SMO steps per binary problem (default 1 000 000). Reaching it is not an
    /// error: check [`Svc::converged`].
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Per-class multipliers of `C` (default [`ClassWeight::Uniform`]).
    pub fn class_weight(mut self, class_weight: ClassWeight) -> Self {
        self.class_weight = class_weight;
        self
    }

    /// Memory for cached kernel rows, in MB (default 200). The whole kernel matrix is
    /// cached when it fits.
    pub fn cache_size(mut self, megabytes: f64) -> Self {
        self.cache_size = megabytes;
        self
    }
}

impl ParamGuard for SvcParams {
    fn check(&self) -> Result<()> {
        crate::check_common(self.c, self.tol, self.max_iter)?;
        self.kernel.check()?;
        self.class_weight.check()?;
        ensure!(
            self.cache_size.is_finite() && self.cache_size >= 0.0,
            "cache_size must be a non-negative number of MB, got {}",
            self.cache_size
        );
        Ok(())
    }
}

/// The binary classifier for one pair of classes.
#[derive(Clone, Debug)]
struct PairModel {
    /// The two classes (positions in `classes`); positive decisions favour `positive`.
    negative: usize,
    positive: usize,
    /// `(index into the support vectors, αᵢ yᵢ)` for this pair's support vectors.
    coefficients: Vec<(usize, f64)>,
    intercept: f64,
    objective: f64,
    n_iter: usize,
    converged: bool,
}

/// A fitted kernel support vector classifier.
///
/// Training solves the C-SVM dual
/// `min ½ αᵀQα − Σα, 0 ≤ αᵢ ≤ C·weight(yᵢ), Σ αᵢyᵢ = 0` with SMO and libsvm's
/// second-order working-set selection (Fan, Chen & Lin, 2005), caching kernel rows in an
/// LRU cache (the whole Gram matrix when it fits in `cache_size`). There is no shrinking
/// heuristic, so each step costs `O(n)` plus any kernel rows not yet cached.
///
/// With `k > 2` classes it trains `k(k − 1)/2` one-vs-one classifiers, each on the
/// records of its two classes, and predicts by majority vote (ties go to the smaller
/// label), like libsvm. For the pair of classes `(a, b)` with `a < b`, a positive decision
/// value favours `b`: for two classes, positive means the larger label.
#[derive(Clone, Debug)]
pub struct Svc {
    classes: Vec<usize>,
    kernel: Kernel,
    support: Vec<usize>,
    support_vectors: Matrix,
    n_support: Vec<usize>,
    pairs: Vec<PairModel>,
}

impl Svc {
    /// Default hyperparameters: `C = 1`, RBF kernel with `γ = scale`, `tol = 1e-3`.
    pub fn params() -> SvcParams {
        SvcParams::default()
    }

    /// The distinct class labels seen during fitting, sorted.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    /// The kernel, with `γ` resolved to the value used.
    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// The support vectors (records with a non-zero multiplier in some binary problem),
    /// grouped by class in label order, then in training order.
    pub fn support_vectors(&self) -> &Matrix {
        &self.support_vectors
    }

    /// The training-set index of each support vector.
    pub fn support(&self) -> &[usize] {
        &self.support
    }

    /// How many support vectors each class has, in the order of [`Svc::classes`].
    pub fn n_support(&self) -> &[usize] {
        &self.n_support
    }

    /// The dual coefficients `αᵢ yᵢ`: one row per binary problem (in the order of the
    /// [`decision_function`](Svc::decision_function) columns), one column per support
    /// vector, 0 where a vector does not take part in that problem. Every entry lies in
    /// `[−C·weight, C·weight]` and each row sums to 0.
    pub fn dual_coef(&self) -> Matrix {
        let mut coef = Matrix::zeros(self.pairs.len(), self.support.len());
        for (p, pair) in self.pairs.iter().enumerate() {
            for &(s, value) in &pair.coefficients {
                coef[(p, s)] = value;
            }
        }
        coef
    }

    /// The intercept `b` of each binary problem: decision values are `Σ αᵢyᵢ K(xᵢ, x) + b`.
    pub fn intercepts(&self) -> Vec<f64> {
        self.pairs.iter().map(|p| p.intercept).collect()
    }

    /// The class pairs `(a, b)` of the binary problems, in order; positive decision values
    /// favour `b`.
    pub fn class_pairs(&self) -> Vec<(usize, usize)> {
        self.pairs
            .iter()
            .map(|p| (self.classes[p.negative], self.classes[p.positive]))
            .collect()
    }

    /// The final value of the dual objective `½ αᵀQα − Σα` of each binary problem.
    pub fn dual_objective(&self) -> Vec<f64> {
        self.pairs.iter().map(|p| p.objective).collect()
    }

    /// The SMO steps taken for each binary problem.
    pub fn n_iter(&self) -> Vec<usize> {
        self.pairs.iter().map(|p| p.n_iter).collect()
    }

    /// Whether every binary problem met the tolerance before `max_iter`.
    pub fn converged(&self) -> bool {
        self.pairs.iter().all(|p| p.converged)
    }

    pub fn n_features(&self) -> usize {
        self.support_vectors.cols()
    }

    /// The decision values: one row per record, one column per binary problem (one
    /// column for two classes; `k(k − 1)/2` columns, in the order of
    /// [`Svc::class_pairs`], otherwise). Positive values favour the larger label of the
    /// pair.
    ///
    /// # Panics
    ///
    /// If `records` does not have the number of features the model was fitted on.
    pub fn decision_function(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.n_features());
        let mut out = Matrix::zeros(records.rows(), self.pairs.len());
        let mut similarities = vec![0.0; self.support.len()];
        for (r, x) in records.iter_rows().enumerate() {
            for (k, sv) in similarities
                .iter_mut()
                .zip(self.support_vectors.iter_rows())
            {
                *k = self.kernel.compute(x, sv);
            }
            for (value, pair) in out.row_mut(r).iter_mut().zip(&self.pairs) {
                *value = pair.intercept
                    + pair
                        .coefficients
                        .iter()
                        .map(|&(s, coef)| coef * similarities[s])
                        .sum::<f64>();
            }
        }
        out
    }
}

impl Fit<usize> for SvcParams {
    type Object = Svc;

    /// # Errors
    ///
    /// Invalid hyperparameters, fewer than 2 records or classes, non-finite values, or
    /// [`ClassWeight::Manual`] weights missing a class.
    fn fit(&self, dataset: &Dataset<usize>) -> Result<Svc> {
        self.check()?;
        let classes = crate::validate_classification(dataset)?;
        let targets = dataset.targets();
        let weights = self.class_weight.resolve(&classes, targets)?;
        let records = dataset.records();
        let kernel = self.kernel.resolve(records);
        let class_of: Vec<usize> = targets
            .iter()
            .map(|t| classes.binary_search(t).expect("every target is a class"))
            .collect();

        // Train every pair, remembering the (training index, αy) of its support vectors.
        let mut raw_pairs = Vec::new();
        let mut is_support = vec![false; records.rows()];
        for negative in 0..classes.len() {
            for positive in negative + 1..classes.len() {
                let members: Vec<usize> = (0..records.rows())
                    .filter(|&i| class_of[i] == negative || class_of[i] == positive)
                    .collect();
                let subset = records.select_rows(&members);
                let y: Vec<f64> = members
                    .iter()
                    .map(|&i| if class_of[i] == positive { 1.0 } else { -1.0 })
                    .collect();
                let c = members
                    .iter()
                    .map(|&i| self.c * weights[class_of[i]])
                    .collect();
                let mut cache = KernelCache::new(&subset, kernel, self.cache_size);
                let problem = Problem {
                    kernel: &mut cache,
                    sample: (0..members.len()).collect(),
                    y: y.clone(),
                    p: vec![-1.0; members.len()],
                    c,
                };
                let solution = solve(problem, self.tol, self.max_iter);
                let coefficients: Vec<(usize, f64)> = solution
                    .alpha
                    .iter()
                    .enumerate()
                    .filter(|&(_, &a)| a > 0.0)
                    .map(|(t, &a)| (members[t], a * y[t]))
                    .collect();
                for &(i, _) in &coefficients {
                    is_support[i] = true;
                }
                raw_pairs.push(PairModel {
                    negative,
                    positive,
                    coefficients,
                    intercept: -solution.rho,
                    objective: solution.objective,
                    n_iter: solution.n_iter,
                    converged: solution.converged,
                });
            }
        }

        // Number the support vectors by class, then training order, and re-index the pairs.
        let mut support: Vec<usize> = (0..records.rows()).filter(|&i| is_support[i]).collect();
        support.sort_by_key(|&i| (class_of[i], i));
        let mut position = vec![usize::MAX; records.rows()];
        for (s, &i) in support.iter().enumerate() {
            position[i] = s;
        }
        let mut n_support = vec![0; classes.len()];
        for &i in &support {
            n_support[class_of[i]] += 1;
        }
        let pairs = raw_pairs
            .into_iter()
            .map(|mut pair| {
                for entry in &mut pair.coefficients {
                    entry.0 = position[entry.0];
                }
                pair
            })
            .collect();
        Ok(Svc {
            support_vectors: records.select_rows(&support),
            classes,
            kernel,
            support,
            n_support,
            pairs,
        })
    }
}

impl Predict<usize> for Svc {
    /// The majority vote of the one-vs-one classifiers (the sign of the decision value for
    /// two classes).
    ///
    /// # Panics
    ///
    /// If `records` does not have the number of features the model was fitted on.
    fn predict(&self, records: &Matrix) -> Vec<usize> {
        let decisions = self.decision_function(records);
        decisions
            .iter_rows()
            .map(|values| {
                let mut votes = vec![0usize; self.classes.len()];
                for (value, pair) in values.iter().zip(&self.pairs) {
                    let winner = if *value > 0.0 {
                        pair.positive
                    } else {
                        pair.negative
                    };
                    votes[winner] += 1;
                }
                // The first maximum: ties go to the smaller label.
                let best = (0..votes.len())
                    .rev()
                    .max_by_key(|&c| votes[c])
                    .expect("at least two classes");
                self.classes[best]
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gamma;
    use rubigo_core::datasets::{make_blobs, make_circles, make_linear_classification};
    use rubigo_core::metrics::accuracy;

    fn train_accuracy(model: &Svc, data: &Dataset<usize>) -> f64 {
        accuracy(data.targets(), &model.predict(data.records()))
    }

    #[test]
    fn hand_solved_two_points() {
        let data = Dataset::new(Matrix::from_rows(&[[-1.0], [1.0]]), vec![0, 1]);
        let model = Svc::params()
            .kernel(Kernel::Linear)
            .c(10.0)
            .fit(&data)
            .unwrap();
        let coef = model.dual_coef();
        assert!((coef[(0, 0)] + 0.5).abs() < 1e-12 && (coef[(0, 1)] - 0.5).abs() < 1e-12);
        assert!(model.intercepts()[0].abs() < 1e-12);
        assert_eq!(model.n_support(), &[1, 1]);
        assert!((model.dual_objective()[0] + 0.5).abs() < 1e-12);
        // The decision function is exactly f(x) = x.
        let f = model.decision_function(&Matrix::from_rows(&[[0.25], [-3.0]]));
        assert!((f[(0, 0)] - 0.25).abs() < 1e-12 && (f[(1, 0)] + 3.0).abs() < 1e-12);
    }

    #[test]
    fn separable_data_is_classified_perfectly() {
        let data = make_linear_classification(200, 3, 0.0, 4);
        let model = Svc::params()
            .kernel(Kernel::Linear)
            .c(1000.0)
            .fit(&data)
            .unwrap();
        assert!(model.converged());
        assert_eq!(train_accuracy(&model, &data), 1.0);
        assert!(model.support().len() < 40);
    }

    #[test]
    fn rbf_separates_circles_where_linear_fails() {
        let data = make_circles(300, 0.5, 0.05, 2);
        let (train, test) = data.split(0.7);
        let rbf = Svc::params().c(10.0).fit(&train).unwrap();
        let test_accuracy = accuracy(test.targets(), &rbf.predict(test.records()));
        assert!(test_accuracy >= 0.95, "rbf accuracy {test_accuracy}");
        let linear = Svc::params().kernel(Kernel::Linear).fit(&train).unwrap();
        assert!(train_accuracy(&linear, &train) < 0.75);
        assert!(rbf.kernel().gamma().is_some());
    }

    #[test]
    fn polynomial_kernel_on_circles() {
        // x² + y² is a degree-2 polynomial: a quadratic kernel separates the circles.
        let data = make_circles(200, 0.5, 0.02, 3);
        let model = Svc::params()
            .c(10.0)
            .kernel(Kernel::Polynomial {
                degree: 2,
                gamma: Gamma::Value(1.0),
                coef0: 1.0,
            })
            .fit(&data)
            .unwrap();
        assert!(train_accuracy(&model, &data) >= 0.98);
    }

    #[test]
    fn multiclass_blobs() {
        let data = make_blobs(300, 4, 2, 1.0, 5);
        let (train, test) = data.split(0.7);
        let model = Svc::params().fit(&train).unwrap();
        assert_eq!(model.classes(), &[0, 1, 2, 3]);
        assert_eq!(model.class_pairs().len(), 6);
        assert_eq!(model.decision_function(test.records()).shape(), (90, 6));
        let acc = accuracy(test.targets(), &model.predict(test.records()));
        assert!(acc >= 0.95, "accuracy {acc}");
        assert_eq!(
            model.n_support().iter().sum::<usize>(),
            model.support().len()
        );
    }

    #[test]
    fn labels_need_not_be_contiguous() {
        let x = Matrix::from_rows(&[[0.0], [0.2], [5.0], [5.2], [10.0], [10.2]]);
        let data = Dataset::new(x.clone(), vec![3, 3, 7, 7, 9, 9]);
        let model = Svc::params()
            .kernel(Kernel::Linear)
            .c(100.0)
            .fit(&data)
            .unwrap();
        assert_eq!(model.classes(), &[3, 7, 9]);
        assert_eq!(model.class_pairs(), vec![(3, 7), (3, 9), (7, 9)]);
        assert_eq!(model.predict(&x), data.targets());
    }

    #[test]
    fn dual_coefficients_satisfy_the_constraints() {
        let data = make_circles(120, 0.6, 0.15, 6); // overlapping: many bounded multipliers
        let c = 0.5;
        let model = Svc::params().c(c).fit(&data).unwrap();
        let coef = model.dual_coef();
        assert!(coef.as_slice().iter().all(|a| a.abs() <= c + 1e-12));
        assert!(coef.as_slice().iter().any(|a| (a.abs() - c).abs() < 1e-12));
        let row_sum: f64 = coef.row(0).iter().sum();
        assert!(row_sum.abs() < 1e-9);
        // Support vectors of class 0 (the negative class) have negative coefficients.
        let n0 = model.n_support()[0];
        assert!(coef.row(0)[..n0].iter().all(|&a| a < 0.0));
        assert!(coef.row(0)[n0..].iter().all(|&a| a > 0.0));
    }

    #[test]
    fn kkt_conditions_hold_approximately() {
        let data = make_circles(150, 0.5, 0.1, 7);
        let c = 2.0;
        let model = Svc::params().c(c).tol(1e-5).fit(&data).unwrap();
        let f = model.decision_function(data.records());
        let coef = model.dual_coef();
        let mut alpha = vec![0.0; data.nsamples()];
        for (s, &i) in model.support().iter().enumerate() {
            alpha[i] = coef[(0, s)].abs();
        }
        for (i, &t) in data.targets().iter().enumerate() {
            let margin = if t == 1 { f[(i, 0)] } else { -f[(i, 0)] };
            if alpha[i] == 0.0 {
                assert!(margin >= 1.0 - 1e-3, "non-support vector inside the margin");
            } else if alpha[i] < c {
                assert!(
                    (margin - 1.0).abs() < 1e-3,
                    "free support vector off the margin"
                );
            } else {
                assert!(margin <= 1.0 + 1e-3);
            }
        }
    }

    #[test]
    fn class_weights_shift_the_boundary() {
        let x = Matrix::from_rows(&[[0.0], [1.0], [2.0], [3.0]]);
        let data = Dataset::new(x, vec![0, 0, 1, 1]);
        let probe = Matrix::from_rows(&[[1.5]]);
        let plain = Svc::params()
            .kernel(Kernel::Linear)
            .c(0.05)
            .fit(&data)
            .unwrap();
        let heavy = Svc::params()
            .kernel(Kernel::Linear)
            .c(0.05)
            .class_weight(ClassWeight::Manual(vec![1.0, 10.0]))
            .fit(&data)
            .unwrap();
        assert!(heavy.decision_function(&probe)[(0, 0)] > plain.decision_function(&probe)[(0, 0)]);
        let balanced = Svc::params().class_weight(ClassWeight::Balanced).fit(&data);
        assert!(balanced.is_ok());
    }

    #[test]
    fn small_cache_gives_the_same_model() {
        let data = make_circles(100, 0.5, 0.05, 8);
        let full = Svc::params().fit(&data).unwrap();
        let tiny = Svc::params().cache_size(0.0).fit(&data).unwrap();
        assert_eq!(full.support(), tiny.support());
        assert_eq!(full.intercepts(), tiny.intercepts());
    }

    #[test]
    fn max_iter_is_reported() {
        let data = make_circles(100, 0.5, 0.05, 9);
        let model = Svc::params().max_iter(3).fit(&data).unwrap();
        assert!(!model.converged());
        assert_eq!(model.n_iter(), vec![3]);
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let data = make_blobs(20, 2, 2, 1.0, 1);
        for params in [
            Svc::params().c(0.0),
            Svc::params().c(f64::INFINITY),
            Svc::params().tol(0.0),
            Svc::params().max_iter(0),
            Svc::params().cache_size(-1.0),
            Svc::params().kernel(Kernel::rbf(-1.0)),
            Svc::params().class_weight(ClassWeight::Manual(vec![1.0, 0.0])),
            Svc::params().class_weight(ClassWeight::Manual(vec![1.0])),
        ] {
            assert!(params.fit(&data).is_err(), "{params:?}");
        }
        let one_class = Dataset::new(Matrix::zeros(3, 1), vec![1, 1, 1]);
        assert!(Svc::params().fit(&one_class).is_err());
        let single = Dataset::new(Matrix::zeros(1, 1), vec![0]);
        assert!(Svc::params().fit(&single).is_err());
        let nan = Dataset::new(Matrix::from_rows(&[[0.0], [f64::NAN]]), vec![0, 1]);
        assert!(Svc::params().fit(&nan).is_err());
    }

    #[test]
    #[should_panic(expected = "fitted on 2 features")]
    fn predict_checks_the_width() {
        let model = Svc::params().fit(&make_blobs(20, 2, 2, 1.0, 1)).unwrap();
        model.predict(&Matrix::zeros(1, 3));
    }
}
