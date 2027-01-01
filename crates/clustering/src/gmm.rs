//! Gaussian mixture models fitted with expectation–maximisation.

use std::f64::consts::PI;

use rubigo_core::linalg::cholesky;
use rubigo_core::traits::assert_features;
use rubigo_core::{
    Dataset, Error, Fit, Matrix, ParamGuard, Predict, PredictProba, Result, Rng, ensure,
};

use crate::kmeans::KMeans;
use crate::{ensure_finite, parallel_map};

/// The shape of each component's covariance matrix.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CovarianceType {
    /// A general covariance matrix per component: `d(d + 1)/2` parameters each.
    #[default]
    Full,
    /// A diagonal covariance per component (axis-aligned ellipsoids): `d` parameters.
    Diagonal,
    /// One variance per component (spheres): a single parameter.
    Spherical,
}

/// Hyperparameters of [`GaussianMixture`].
///
/// | Setter | Default | Meaning |
/// |--------|---------|---------|
/// | [`n_components`](Self::n_components) | 1 | number of Gaussians |
/// | [`covariance`](Self::covariance) | [`CovarianceType::Full`] | covariance shape |
/// | [`max_iter`](Self::max_iter) | 100 | EM iterations per run |
/// | [`tol`](Self::tol) | 1e-3 | convergence threshold on the lower bound |
/// | [`reg_covar`](Self::reg_covar) | 1e-6 | added to every covariance diagonal |
/// | [`n_init`](Self::n_init) | 1 | runs; the highest lower bound wins |
/// | [`seed`](Self::seed) | 0 | seed for the k-means initialisation |
#[derive(Clone, Debug)]
pub struct GaussianMixtureParams {
    n_components: usize,
    covariance: CovarianceType,
    max_iter: usize,
    tol: f64,
    reg_covar: f64,
    n_init: usize,
    seed: u64,
}

impl Default for GaussianMixtureParams {
    fn default() -> Self {
        Self {
            n_components: 1,
            covariance: CovarianceType::default(),
            max_iter: 100,
            tol: 1e-3,
            reg_covar: 1e-6,
            n_init: 1,
            seed: 0,
        }
    }
}

impl GaussianMixtureParams {
    /// Number of mixture components (at least 1, at most the number of records).
    pub fn n_components(mut self, n_components: usize) -> Self {
        self.n_components = n_components;
        self
    }

    /// The covariance shape shared by all components.
    pub fn covariance(mut self, covariance: CovarianceType) -> Self {
        self.covariance = covariance;
        self
    }

    /// Maximum number of EM iterations in each run.
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// EM stops once the per-record log-likelihood lower bound changes by less than
    /// `tol` between iterations.
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Non-negative value added to the covariance diagonals, keeping them positive
    /// definite when a component collapses onto few (or identical) records.
    pub fn reg_covar(mut self, reg_covar: f64) -> Self {
        self.reg_covar = reg_covar;
        self
    }

    /// Number of EM runs from different k-means initialisations; the run with the
    /// highest lower bound is kept. Runs execute in parallel.
    pub fn n_init(mut self, n_init: usize) -> Self {
        self.n_init = n_init;
        self
    }

    /// Seed for the k-means initialisation; the same seed gives the same model.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

impl ParamGuard for GaussianMixtureParams {
    fn check(&self) -> Result<()> {
        ensure!(self.n_components >= 1, "n_components must be at least 1");
        ensure!(self.max_iter >= 1, "max_iter must be at least 1");
        ensure!(self.n_init >= 1, "n_init must be at least 1");
        ensure!(
            self.tol.is_finite() && self.tol >= 0.0,
            "tol must be a finite non-negative number, got {}",
            self.tol
        );
        ensure!(
            self.reg_covar.is_finite() && self.reg_covar >= 0.0,
            "reg_covar must be a finite non-negative number, got {}",
            self.reg_covar
        );
        Ok(())
    }
}

impl<T> Fit<T> for GaussianMixtureParams {
    type Object = GaussianMixture;

    /// Fits the mixture to the dataset's records with EM; its targets are ignored.
    ///
    /// Each run starts from a one-run k-means clustering (hard responsibilities) and
    /// alternates E and M steps until the lower bound settles or `max_iter` is reached
    /// ([`GaussianMixture::converged`] tells which).
    ///
    /// # Errors
    ///
    /// Invalid hyperparameters, an empty dataset, fewer records than `n_components`,
    /// non-finite values, or [`Error::Linalg`] if a covariance is not positive definite
    /// (raise `reg_covar`).
    fn fit(&self, dataset: &Dataset<T>) -> Result<GaussianMixture> {
        self.check()?;
        dataset.ensure_samples(self.n_components)?;
        let x = dataset.records();
        ensure_finite(x)?;

        let unlabelled = Dataset::from(x.clone());
        let mut rng = Rng::new(self.seed);
        let seeds: Vec<u64> = (0..self.n_init).map(|_| rng.next_u64()).collect();
        let runs = parallel_map(self.n_init, |r| self.run(&unlabelled, seeds[r]));
        let mut best: Option<GaussianMixture> = None;
        for run in runs {
            let run = run?;
            if best
                .as_ref()
                .is_none_or(|b| run.lower_bound > b.lower_bound)
            {
                best = Some(run);
            }
        }
        Ok(best.expect("n_init is at least 1"))
    }
}

impl GaussianMixtureParams {
    /// One EM run initialised from k-means with the given seed.
    fn run(&self, data: &Dataset, seed: u64) -> Result<GaussianMixture> {
        let x = data.records();
        let k = self.n_components;
        let kmeans = KMeans::params()
            .n_clusters(k)
            .n_init(1)
            .seed(seed)
            .fit(data)?;
        let hard = Matrix::from_fn(
            x.rows(),
            k,
            |i, c| {
                if kmeans.labels()[i] == c { 1.0 } else { 0.0 }
            },
        );
        let mut mixture = Mixture::m_step(x, &hard, self.covariance, self.reg_covar)?;

        let mut lower_bound = f64::NEG_INFINITY;
        let mut converged = false;
        let mut n_iter = 0;
        for iteration in 1..=self.max_iter {
            n_iter = iteration;
            let (bound, responsibilities) = mixture.e_step(x);
            mixture = Mixture::m_step(x, &responsibilities, self.covariance, self.reg_covar)?;
            let change = bound - lower_bound;
            lower_bound = bound;
            if change.abs() < self.tol {
                converged = true;
                break;
            }
        }

        Ok(GaussianMixture {
            covariance_type: self.covariance,
            covariances: mixture
                .factors
                .iter()
                .map(|f| f.covariance(x.cols()))
                .collect(),
            mixture,
            converged,
            n_iter,
            lower_bound,
        })
    }
}

/// A component's covariance, kept in the form the density needs.
#[derive(Clone, Debug)]
enum Factor {
    /// Lower-triangular Cholesky factor `L` of the covariance `L Lᵀ`.
    Full(Matrix),
    /// The variance of every feature.
    Diagonal(Vec<f64>),
    /// One variance for all features.
    Spherical(f64),
}

impl Factor {
    /// `ln |Σ|`.
    fn log_det(&self, d: usize) -> f64 {
        match self {
            Factor::Full(l) => 2.0 * (0..d).map(|i| l[(i, i)].ln()).sum::<f64>(),
            Factor::Diagonal(v) => v.iter().map(|v| v.ln()).sum(),
            Factor::Spherical(v) => d as f64 * v.ln(),
        }
    }

    /// `diffᵀ Σ⁻¹ diff`; `diff` is used as scratch space.
    fn mahalanobis(&self, diff: &mut [f64]) -> f64 {
        match self {
            Factor::Full(l) => {
                // Forward substitution: L y = diff, then |y|².
                for i in 0..diff.len() {
                    let row = l.row(i);
                    let s: f64 = row[..i].iter().zip(&diff[..i]).map(|(a, b)| a * b).sum();
                    diff[i] = (diff[i] - s) / row[i];
                }
                diff.iter().map(|y| y * y).sum()
            }
            Factor::Diagonal(v) => diff.iter().zip(v).map(|(x, v)| x * x / v).sum(),
            Factor::Spherical(v) => diff.iter().map(|x| x * x).sum::<f64>() / v,
        }
    }

    /// The covariance as a full `d × d` matrix.
    fn covariance(&self, d: usize) -> Matrix {
        match self {
            Factor::Full(l) => l.matmul(&l.transpose()),
            Factor::Diagonal(v) => Matrix::from_fn(d, d, |i, j| if i == j { v[i] } else { 0.0 }),
            Factor::Spherical(v) => Matrix::identity(d).scale(*v),
        }
    }
}

/// The parameters of a mixture: what EM updates.
#[derive(Clone, Debug)]
struct Mixture {
    weights: Vec<f64>,
    means: Matrix,
    factors: Vec<Factor>,
    log_dets: Vec<f64>,
}

impl Mixture {
    /// Maximum-likelihood parameters given responsibilities (`n × k`).
    fn m_step(x: &Matrix, resp: &Matrix, kind: CovarianceType, reg: f64) -> Result<Mixture> {
        let (n, d) = x.shape();
        let k = resp.cols();
        // The epsilon keeps an abandoned component from dividing by zero.
        let nk: Vec<f64> = (0..k)
            .map(|c| resp.column(c).iter().sum::<f64>() + 10.0 * f64::EPSILON)
            .collect();
        let means = Matrix::from_fn(k, d, |c, j| {
            (0..n).map(|i| resp[(i, c)] * x[(i, j)]).sum::<f64>() / nk[c]
        });

        let mut factors = Vec::with_capacity(k);
        let mut diff = vec![0.0; d];
        for c in 0..k {
            let mean = means.row(c);
            let factor = match kind {
                CovarianceType::Full => {
                    let mut cov = Matrix::zeros(d, d);
                    for (i, row) in x.iter_rows().enumerate() {
                        let r = resp[(i, c)];
                        if r == 0.0 {
                            continue;
                        }
                        for ((t, a), m) in diff.iter_mut().zip(row).zip(mean) {
                            *t = a - m;
                        }
                        for a in 0..d {
                            let s = r * diff[a];
                            for (o, b) in cov.row_mut(a)[..=a].iter_mut().zip(&diff) {
                                *o += s * b;
                            }
                        }
                    }
                    let cov = Matrix::from_fn(d, d, |a, b| {
                        let v = cov[(a.max(b), a.min(b))] / nk[c];
                        if a == b { v + reg } else { v }
                    });
                    Factor::Full(cholesky(&cov).map_err(|_| {
                        Error::linalg(format!(
                            "the covariance of component {c} is not positive definite; \
                             increase reg_covar"
                        ))
                    })?)
                }
                CovarianceType::Diagonal | CovarianceType::Spherical => {
                    let mut variances = vec![0.0; d];
                    for (i, row) in x.iter_rows().enumerate() {
                        let r = resp[(i, c)];
                        for ((v, a), m) in variances.iter_mut().zip(row).zip(mean) {
                            *v += r * (a - m) * (a - m);
                        }
                    }
                    let variances: Vec<f64> = variances.iter().map(|v| v / nk[c] + reg).collect();
                    if kind == CovarianceType::Diagonal {
                        Factor::Diagonal(variances)
                    } else {
                        Factor::Spherical(variances.iter().sum::<f64>() / d.max(1) as f64)
                    }
                }
            };
            factors.push(factor);
        }

        let log_dets: Vec<f64> = factors.iter().map(|f| f.log_det(d)).collect();
        if log_dets.iter().any(|v| !v.is_finite()) {
            return Err(Error::linalg(
                "a covariance is singular; increase reg_covar",
            ));
        }
        Ok(Mixture {
            weights: nk.iter().map(|v| v / n as f64).collect(),
            means,
            factors,
            log_dets,
        })
    }

    /// `ln(weight_c) + ln N(xᵢ | component c)` for every record `i` and component `c`.
    fn weighted_log_prob(&self, x: &Matrix) -> Matrix {
        let d = x.cols();
        let k = self.weights.len();
        let constant = d as f64 * (2.0 * PI).ln();
        let mut diff = vec![0.0; d];
        let mut out = Matrix::zeros(x.rows(), k);
        for (i, row) in x.iter_rows().enumerate() {
            for c in 0..k {
                for ((t, a), m) in diff.iter_mut().zip(row).zip(self.means.row(c)) {
                    *t = a - m;
                }
                let distance = self.factors[c].mahalanobis(&mut diff);
                out[(i, c)] = self.weights[c].ln() - 0.5 * (constant + self.log_dets[c] + distance);
            }
        }
        out
    }

    /// Per-record log densities and responsibilities (rows of `weighted_log_prob`
    /// normalised with log-sum-exp).
    fn log_densities(&self, x: &Matrix) -> (Vec<f64>, Matrix) {
        let mut log_prob = self.weighted_log_prob(x);
        let mut densities = Vec::with_capacity(x.rows());
        for i in 0..x.rows() {
            let row = log_prob.row_mut(i);
            let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if max == f64::NEG_INFINITY {
                // So far from every component that each density underflows to zero (or its
                // distance overflows): the record says nothing, so only the weights are left.
                row.copy_from_slice(&self.weights);
                densities.push(max);
                continue;
            }
            let norm = max + row.iter().map(|v| (v - max).exp()).sum::<f64>().ln();
            for v in row.iter_mut() {
                *v = (*v - norm).exp();
            }
            densities.push(norm);
        }
        (densities, log_prob)
    }

    /// The E step: the mean log-likelihood (lower bound) and the responsibilities.
    fn e_step(&self, x: &Matrix) -> (f64, Matrix) {
        let (densities, responsibilities) = self.log_densities(x);
        let bound = densities.iter().sum::<f64>() / x.rows() as f64;
        (bound, responsibilities)
    }
}

/// A fitted Gaussian mixture model.
///
/// The density is `p(x) = Σ_c weight_c · N(x | mean_c, Σ_c)`. Implements
/// [`Predict<usize>`] (most probable component) and [`PredictProba`] (posterior
/// probability of every component, one column each). Like k-means, components are
/// numbered arbitrarily.
#[derive(Clone, Debug)]
pub struct GaussianMixture {
    covariance_type: CovarianceType,
    mixture: Mixture,
    covariances: Vec<Matrix>,
    converged: bool,
    n_iter: usize,
    lower_bound: f64,
}

impl GaussianMixture {
    /// Default hyperparameters; see [`GaussianMixtureParams`].
    pub fn params() -> GaussianMixtureParams {
        GaussianMixtureParams::default()
    }

    /// Number of components.
    pub fn n_components(&self) -> usize {
        self.mixture.weights.len()
    }

    /// The covariance shape the model was fitted with.
    pub fn covariance_type(&self) -> CovarianceType {
        self.covariance_type
    }

    /// Mixing weights (they sum to 1).
    pub fn weights(&self) -> &[f64] {
        &self.mixture.weights
    }

    /// Component means, one row per component (`n_components × n_features`).
    pub fn means(&self) -> &Matrix {
        &self.mixture.means
    }

    /// Component covariances as full `n_features × n_features` matrices (diagonal for
    /// [`CovarianceType::Diagonal`], a multiple of the identity for
    /// [`CovarianceType::Spherical`]), `reg_covar` included.
    pub fn covariances(&self) -> &[Matrix] {
        &self.covariances
    }

    /// Whether the best run met `tol` before `max_iter` iterations.
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// EM iterations of the best run.
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }

    /// The best run's final lower bound: mean log-likelihood per training record.
    pub fn lower_bound(&self) -> f64 {
        self.lower_bound
    }

    /// The log density `ln p(x)` of each record.
    ///
    /// # Panics
    ///
    /// If `records` does not have the number of features the model was fitted on.
    pub fn score_samples(&self, records: &Matrix) -> Vec<f64> {
        assert_features(records, self.mixture.means.cols());
        self.mixture.log_densities(records).0
    }

    /// Mean log density of the records (0 for no records).
    pub fn score(&self, records: &Matrix) -> f64 {
        let densities = self.score_samples(records);
        densities.iter().sum::<f64>() / densities.len().max(1) as f64
    }

    /// Number of free parameters: weights, means and covariances.
    pub fn n_parameters(&self) -> usize {
        let (k, d) = self.mixture.means.shape();
        let covariance = match self.covariance_type {
            CovarianceType::Full => k * d * (d + 1) / 2,
            CovarianceType::Diagonal => k * d,
            CovarianceType::Spherical => k,
        };
        (k - 1) + k * d + covariance
    }

    /// Bayesian information criterion on `records`: `−2 ln L + p ln n`. Lower is
    /// better; compare models with different `n_components` to choose one.
    pub fn bic(&self, records: &Matrix) -> f64 {
        let log_likelihood: f64 = self.score_samples(records).iter().sum();
        -2.0 * log_likelihood + self.n_parameters() as f64 * (records.rows() as f64).ln()
    }

    /// Akaike information criterion on `records`: `−2 ln L + 2p`. Lower is better.
    pub fn aic(&self, records: &Matrix) -> f64 {
        let log_likelihood: f64 = self.score_samples(records).iter().sum();
        -2.0 * log_likelihood + 2.0 * self.n_parameters() as f64
    }
}

impl Predict<usize> for GaussianMixture {
    /// The component with the highest posterior probability for each record.
    fn predict(&self, records: &Matrix) -> Vec<usize> {
        assert_features(records, self.mixture.means.cols());
        let (_, responsibilities) = self.mixture.log_densities(records);
        responsibilities
            .iter_rows()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .fold((0, f64::NEG_INFINITY), |best, (c, &v)| {
                        if v > best.1 { (c, v) } else { best }
                    })
                    .0
            })
            .collect()
    }
}

impl PredictProba for GaussianMixture {
    /// Posterior probability (responsibility) of each component for each record.
    ///
    /// # Panics
    ///
    /// If `records` does not have the number of features the model was fitted on.
    fn predict_proba(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.mixture.means.cols());
        self.mixture.log_densities(records).1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::datasets::make_blobs;
    use rubigo_core::metrics::adjusted_rand_index;

    const KINDS: [CovarianceType; 3] = [
        CovarianceType::Full,
        CovarianceType::Diagonal,
        CovarianceType::Spherical,
    ];

    #[test]
    fn recovers_blobs_with_every_covariance_type() {
        let data = make_blobs(300, 3, 2, 0.7, 21);
        for kind in KINDS {
            let model = GaussianMixture::params()
                .n_components(3)
                .covariance(kind)
                .fit(&data)
                .unwrap();
            let ari = adjusted_rand_index(&model.predict(data.records()), data.targets());
            assert!(ari > 0.99, "{kind:?}: ARI {ari}");
            assert!(model.converged(), "{kind:?}");
            assert!((model.weights().iter().sum::<f64>() - 1.0).abs() < 1e-9);
            for w in model.weights() {
                assert!((w - 1.0 / 3.0).abs() < 0.02, "{kind:?}: weight {w}");
            }
            let proba = model.predict_proba(data.records());
            assert_eq!(proba.shape(), (300, 3));
            for row in proba.iter_rows() {
                assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn single_component_is_the_maximum_likelihood_gaussian() {
        let data = make_blobs(200, 1, 3, 1.5, 4);
        let x = data.records();
        let model = GaussianMixture::params().reg_covar(0.0).fit(&data).unwrap();
        let mean = x.column_means();
        for (a, b) in mean.iter().zip(model.means().row(0)) {
            assert!((a - b).abs() < 1e-9);
        }
        let expected = x.covariance().scale(199.0 / 200.0); // population covariance
        let got = &model.covariances()[0];
        assert!(got.sub(&expected).frobenius_norm() < 1e-9);
        assert_eq!(model.weights().len(), 1);
        assert!((model.weights()[0] - 1.0).abs() < 1e-9);
        // Lower bound = mean log-likelihood of the training data.
        assert!((model.score(x) - model.lower_bound()).abs() < 1e-9);
    }

    #[test]
    fn score_samples_matches_the_normal_density() {
        let x = Matrix::column_vector(&[-1.0, 1.0]); // mean 0, variance 1
        for kind in KINDS {
            let model = GaussianMixture::params()
                .covariance(kind)
                .reg_covar(0.0)
                .fit(&Dataset::from(x.clone()))
                .unwrap();
            let log_density = model.score_samples(&Matrix::column_vector(&[0.0, 2.0]));
            let expected = |z: f64| -0.5 * (2.0 * PI).ln() - 0.5 * z * z;
            assert!((log_density[0] - expected(0.0)).abs() < 1e-12, "{kind:?}");
            assert!((log_density[1] - expected(2.0)).abs() < 1e-12, "{kind:?}");
        }
    }

    #[test]
    fn full_covariance_captures_correlation() {
        // A thin diagonal line: correlated features.
        let mut rng = Rng::new(3);
        let rows: Vec<[f64; 2]> = (0..300)
            .map(|_| {
                let t = rng.gaussian(0.0, 2.0);
                [t, t + rng.gaussian(0.0, 0.1)]
            })
            .collect();
        let data = Dataset::from(Matrix::from(rows));
        let bounds: Vec<f64> = KINDS
            .iter()
            .map(|&kind| {
                GaussianMixture::params()
                    .covariance(kind)
                    .fit(&data)
                    .unwrap()
                    .lower_bound()
            })
            .collect();
        assert!(bounds[0] > bounds[1] + 1.0, "{bounds:?}");
        assert!(bounds[1] >= bounds[2] - 1e-9, "{bounds:?}");
    }

    #[test]
    fn bic_prefers_the_true_number_of_components() {
        let data = make_blobs(300, 3, 2, 0.8, 12);
        let bics: Vec<f64> = (1..=5)
            .map(|k| {
                GaussianMixture::params()
                    .n_components(k)
                    .n_init(2)
                    .fit(&data)
                    .unwrap()
                    .bic(data.records())
            })
            .collect();
        let best = (0..5).min_by(|&a, &b| bics[a].total_cmp(&bics[b])).unwrap();
        assert_eq!(best + 1, 3, "{bics:?}");
    }

    #[test]
    fn same_seed_same_model_and_edge_cases() {
        let data = make_blobs(200, 4, 2, 1.5, 6);
        let params = GaussianMixture::params().n_components(4).n_init(3).seed(5);
        let (a, b) = (params.fit(&data).unwrap(), params.fit(&data).unwrap());
        assert_eq!(a.means(), b.means());
        assert_eq!(a.lower_bound(), b.lower_bound());

        // Identical records: the covariance is reg_covar alone.
        let same = GaussianMixture::params()
            .fit(&Dataset::from(Matrix::filled(5, 2, 3.0)))
            .unwrap();
        assert!((same.covariances()[0][(0, 0)] - 1e-6).abs() < 1e-15);
        assert!(same.score_samples(&Matrix::filled(1, 2, 3.0))[0].is_finite());

        // One record per component.
        let x = Matrix::from_rows(&[[0.0], [10.0]]);
        let model = GaussianMixture::params()
            .n_components(2)
            .fit(&Dataset::from(x.clone()))
            .unwrap();
        let mut labels = model.predict(&x);
        labels.sort_unstable();
        assert_eq!(labels, vec![0, 1]);
    }

    #[test]
    fn rejects_bad_input() {
        let data = Dataset::from(Matrix::from_rows(&[[0.0], [1.0]]));
        for params in [
            GaussianMixture::params().n_components(0),
            GaussianMixture::params().max_iter(0),
            GaussianMixture::params().n_init(0),
            GaussianMixture::params().tol(-1.0),
            GaussianMixture::params().reg_covar(f64::NAN),
        ] {
            assert!(matches!(params.fit(&data), Err(Error::InvalidParameter(_))));
        }
        assert!(matches!(
            GaussianMixture::params().n_components(3).fit(&data),
            Err(Error::Shape(_))
        ));
        let nan = Dataset::from(Matrix::from_rows(&[[f64::NAN]]));
        assert!(GaussianMixture::params().fit(&nan).is_err());
        // Identical records with no regularisation have a singular covariance.
        let same = Dataset::from(Matrix::filled(4, 2, 1.0));
        assert!(matches!(
            GaussianMixture::params().reg_covar(0.0).fit(&same),
            Err(Error::Linalg(_))
        ));
    }

    #[test]
    fn records_beyond_every_component_get_the_mixing_weights() {
        let data = make_blobs(60, 2, 2, 0.3, 1);
        let model = GaussianMixture::params()
            .n_components(2)
            .fit(&data)
            .unwrap();
        let proba = model.predict_proba(&Matrix::from_rows(&[[1e200, 1e200]]));
        assert_eq!(proba.row(0), model.weights());
    }
}
