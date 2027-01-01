//! Random projections that approximately preserve pairwise distances.

use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Error, Fit, Matrix, ParamGuard, Result, Rng, Transformer, ensure};

/// The smallest number of dimensions a random projection may have so that, with good
/// probability, every pairwise squared distance among `n_samples` points is preserved
/// within a factor `1 ± eps` (the Johnson–Lindenstrauss lemma, in the form of Dasgupta &
/// Gupta):
///
/// `n_components ≥ 4 ln(n_samples) / (eps² / 2 − eps³ / 3)`.
///
/// The bound does not depend on the number of features, and is often pessimistic.
///
/// ```
/// use rubigo_reduction::johnson_lindenstrauss_min_dim;
/// assert_eq!(johnson_lindenstrauss_min_dim(1_000_000, 0.5), 663);
/// assert_eq!(johnson_lindenstrauss_min_dim(1_000, 0.1), 5920);
/// ```
///
/// # Panics
///
/// If `eps` is not in `(0, 1)`.
pub fn johnson_lindenstrauss_min_dim(n_samples: usize, eps: f64) -> usize {
    assert!(eps > 0.0 && eps < 1.0, "eps must be in (0, 1), got {eps}");
    let denominator = eps * eps / 2.0 - eps * eps * eps / 3.0;
    (4.0 * (n_samples.max(1) as f64).ln() / denominator) as usize
}

/// The distribution of the entries of the projection matrix.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Projection {
    /// Dense entries drawn from `N(0, 1 / n_components)`.
    #[default]
    Gaussian,
    /// Sparse entries: `±√(1 / (density · n_components))` each with probability
    /// `density / 2`, and 0 otherwise (Achlioptas, 2003; Li, Hastie & Church, 2006).
    /// `None` uses `density = 1 / √n_features` (Li et al.); `Some(1.0 / 3.0)` is
    /// Achlioptas' original scheme.
    Sparse { density: Option<f64> },
}

/// The output dimension of a [`RandomProjection`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Dimension {
    /// Exactly this many components.
    Count(usize),
    /// [`johnson_lindenstrauss_min_dim`]`(n_samples, eps)` components, for the number of
    /// samples seen by `fit`.
    Auto { eps: f64 },
}

impl Default for Dimension {
    fn default() -> Self {
        Dimension::Auto { eps: 0.1 }
    }
}

/// Hyperparameters of a [`RandomProjection`]; build with [`RandomProjection::params`].
#[derive(Clone, Debug, Default)]
pub struct RandomProjectionParams {
    projection: Projection,
    dimension: Dimension,
    seed: u64,
}

impl RandomProjectionParams {
    /// Gaussian or sparse entries (default [`Projection::Gaussian`]).
    pub fn projection(mut self, projection: Projection) -> Self {
        self.projection = projection;
        self
    }

    /// Projects to exactly `n` components.
    pub fn n_components(mut self, n: usize) -> Self {
        self.dimension = Dimension::Count(n);
        self
    }

    /// Chooses the number of components from the Johnson–Lindenstrauss bound for distortion
    /// `eps` (this is the default, with `eps = 0.1`).
    pub fn eps(mut self, eps: f64) -> Self {
        self.dimension = Dimension::Auto { eps };
        self
    }

    /// Seed of the random matrix (default 0).
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

impl ParamGuard for RandomProjectionParams {
    fn check(&self) -> Result<()> {
        match self.dimension {
            Dimension::Count(n) => ensure!(n > 0, "n_components must be at least 1"),
            Dimension::Auto { eps } => {
                ensure!(eps > 0.0 && eps < 1.0, "eps must be in (0, 1), got {eps}");
            }
        }
        if let Projection::Sparse {
            density: Some(density),
        } = self.projection
        {
            ensure!(
                density > 0.0 && density <= 1.0,
                "density must be in (0, 1], got {density}"
            );
        }
        Ok(())
    }
}

/// A fitted random projection: `transform(x) = x · Rᵀ` for a random
/// `n_components × n_features` matrix `R` drawn once at fit time.
///
/// Fitting only looks at the shape of the data (and its number of samples, to size the
/// projection with [`Dimension::Auto`]); the values are ignored apart from validation.
#[derive(Clone, Debug)]
pub struct RandomProjection {
    components: Matrix,
    density: f64,
}

impl RandomProjection {
    /// Default hyperparameters: Gaussian entries, dimension from the JL bound with
    /// `eps = 0.1`, seed 0.
    pub fn params() -> RandomProjectionParams {
        RandomProjectionParams::default()
    }

    /// The projection matrix `R`, one row per output component.
    pub fn components(&self) -> &Matrix {
        &self.components
    }

    /// The share of non-zero entries the projection was drawn with (1 for Gaussian).
    pub fn density(&self) -> f64 {
        self.density
    }

    pub fn n_components(&self) -> usize {
        self.components.rows()
    }

    pub fn n_features(&self) -> usize {
        self.components.cols()
    }
}

impl<T> Fit<T> for RandomProjectionParams {
    type Object = RandomProjection;

    /// # Errors
    ///
    /// Invalid hyperparameters, an empty dataset, non-finite values, or (with
    /// [`Dimension::Auto`]) a Johnson–Lindenstrauss dimension larger than the number of
    /// features, in which case projecting would not reduce anything.
    fn fit(&self, dataset: &Dataset<T>) -> Result<RandomProjection> {
        self.check()?;
        crate::validate_records(dataset, 1)?;
        let d = dataset.nfeatures();
        let k = match self.dimension {
            Dimension::Count(k) => k,
            Dimension::Auto { eps } => {
                let k = johnson_lindenstrauss_min_dim(dataset.nsamples(), eps);
                if k > d {
                    return Err(Error::invalid_parameter(format!(
                        "eps = {eps} with {} samples needs {k} components, more than the \
                         {d} features: increase eps or set n_components",
                        dataset.nsamples()
                    )));
                }
                k.max(1)
            }
        };

        let mut rng = Rng::new(self.seed);
        let (components, density) = match self.projection {
            Projection::Gaussian => {
                let std = 1.0 / (k as f64).sqrt();
                (Matrix::from_fn(k, d, |_, _| rng.gaussian(0.0, std)), 1.0)
            }
            Projection::Sparse { density } => {
                let density = density.unwrap_or(1.0 / (d as f64).sqrt());
                let value = 1.0 / (density * k as f64).sqrt();
                let entry = |rng: &mut Rng| {
                    let u = rng.next_f64();
                    if u < density / 2.0 {
                        -value
                    } else if u < density {
                        value
                    } else {
                        0.0
                    }
                };
                (Matrix::from_fn(k, d, |_, _| entry(&mut rng)), density)
            }
        };
        Ok(RandomProjection {
            components,
            density,
        })
    }
}

impl Transformer for RandomProjection {
    /// Projects the records to `n_components` dimensions.
    ///
    /// # Panics
    ///
    /// If `records` does not have `n_features` columns.
    fn transform(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.n_features());
        records.matmul(&self.components.transpose())
    }

    /// `rp0`, `rp1`, …: every output column mixes all the input features.
    fn output_names(&self, _input_names: &[String]) -> Option<Vec<String>> {
        Some((0..self.n_components()).map(|i| format!("rp{i}")).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::matrix::squared_euclidean;

    fn data(n: usize, d: usize, seed: u64) -> Matrix {
        let mut rng = Rng::new(seed);
        Matrix::from_fn(n, d, |_, _| rng.gaussian(0.0, 1.0))
    }

    /// The largest relative error of the pairwise squared distances.
    fn max_distortion(x: &Matrix, z: &Matrix) -> f64 {
        let mut worst: f64 = 0.0;
        for i in 0..x.rows() {
            for j in i + 1..x.rows() {
                let before = squared_euclidean(x.row(i), x.row(j));
                let after = squared_euclidean(z.row(i), z.row(j));
                worst = worst.max((after / before - 1.0).abs());
            }
        }
        worst
    }

    #[test]
    fn jl_bound_matches_known_values() {
        assert_eq!(johnson_lindenstrauss_min_dim(1_000_000, 0.5), 663);
        assert_eq!(johnson_lindenstrauss_min_dim(100, 0.5), 221);
        assert_eq!(johnson_lindenstrauss_min_dim(1, 0.5), 0);
        assert!(
            johnson_lindenstrauss_min_dim(1000, 0.1) > johnson_lindenstrauss_min_dim(1000, 0.2)
        );
    }

    #[test]
    #[should_panic(expected = "eps must be in (0, 1)")]
    fn jl_bound_rejects_bad_eps() {
        johnson_lindenstrauss_min_dim(10, 1.0);
    }

    #[test]
    fn gaussian_projection_preserves_distances() {
        let x = data(30, 2000, 1);
        let rp = RandomProjection::params()
            .eps(0.5)
            .seed(3)
            .fit(&Dataset::from(x.clone()))
            .unwrap();
        assert_eq!(rp.n_components(), johnson_lindenstrauss_min_dim(30, 0.5));
        let z = rp.transform(&x);
        assert_eq!(z.shape(), (30, rp.n_components()));
        assert!(max_distortion(&x, &z) < 0.5);
        assert_eq!(rp.density(), 1.0);
    }

    #[test]
    fn sparse_projection_preserves_distances() {
        let x = data(30, 2000, 2);
        let rp = RandomProjection::params()
            .projection(Projection::Sparse { density: None })
            .n_components(600)
            .fit(&Dataset::from(x.clone()))
            .unwrap();
        let expected = 1.0 / 2000f64.sqrt();
        assert_eq!(rp.density(), expected);
        let nonzero = rp
            .components()
            .as_slice()
            .iter()
            .filter(|v| **v != 0.0)
            .count();
        let share = nonzero as f64 / (600.0 * 2000.0);
        assert!((share / expected - 1.0).abs() < 0.05, "share {share}");
        assert!(max_distortion(&x, &rp.transform(&x)) < 0.5);
    }

    #[test]
    fn achlioptas_entries_take_three_values() {
        let x = Dataset::from(data(5, 50, 3));
        let rp = RandomProjection::params()
            .projection(Projection::Sparse {
                density: Some(1.0 / 3.0),
            })
            .n_components(10)
            .fit(&x)
            .unwrap();
        let v = (3.0f64 / 10.0).sqrt();
        assert!(
            rp.components()
                .as_slice()
                .iter()
                .all(|&e| e == 0.0 || (e.abs() - v).abs() < 1e-12)
        );
    }

    #[test]
    fn the_seed_makes_it_deterministic() {
        let x = Dataset::from(data(4, 20, 4));
        let params = RandomProjection::params().n_components(5);
        let a = params.clone().seed(9).fit(&x).unwrap();
        let b = params.clone().seed(9).fit(&x).unwrap();
        let c = params.seed(10).fit(&x).unwrap();
        assert_eq!(a.components(), b.components());
        assert_ne!(a.components(), c.components());
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let small = Dataset::from(data(100, 10, 5));
        // eps = 0.1 with 100 samples needs thousands of components.
        assert!(RandomProjection::params().fit(&small).is_err());
        assert!(
            RandomProjection::params()
                .n_components(0)
                .fit(&small)
                .is_err()
        );
        assert!(RandomProjection::params().eps(1.0).fit(&small).is_err());
        let bad_density = Projection::Sparse { density: Some(0.0) };
        assert!(
            RandomProjection::params()
                .projection(bad_density)
                .n_components(2)
                .fit(&small)
                .is_err()
        );
        let nan = Dataset::from(Matrix::from_rows(&[[f64::NAN, 1.0]]));
        assert!(
            RandomProjection::params()
                .n_components(1)
                .fit(&nan)
                .is_err()
        );
        assert!(
            RandomProjection::params()
                .n_components(1)
                .fit(&Dataset::from(Matrix::zeros(0, 3)))
                .is_err()
        );
    }

    #[test]
    #[should_panic(expected = "fitted on 10 features")]
    fn transform_checks_the_width() {
        let rp = RandomProjection::params()
            .n_components(3)
            .fit(&Dataset::from(data(5, 10, 6)))
            .unwrap();
        rp.transform(&Matrix::zeros(2, 9));
    }
}
