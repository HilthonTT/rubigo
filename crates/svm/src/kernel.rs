//! Kernel functions and the kernel-row cache used by the SMO solver.

use rubigo_core::matrix::{dot, squared_euclidean};
use rubigo_core::{Matrix, Result, ensure};

/// The `γ` of a kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Gamma {
    /// `1 / (n_features · Var(X))`, where `Var(X)` is the variance of every entry of the
    /// training records (1 if that variance is 0): scikit-learn's default, which adapts
    /// to the scale of the data.
    #[default]
    Scale,
    /// `1 / n_features`.
    Auto,
    /// This value (finite and positive).
    Value(f64),
}

impl Gamma {
    fn check(self) -> Result<()> {
        if let Gamma::Value(g) = self {
            ensure!(
                g.is_finite() && g > 0.0,
                "gamma must be finite and positive, got {g}"
            );
        }
        Ok(())
    }

    /// The numeric value for training records `x`.
    fn resolve(self, x: &Matrix) -> f64 {
        let d = x.cols().max(1) as f64;
        match self {
            Gamma::Value(g) => g,
            Gamma::Auto => 1.0 / d,
            Gamma::Scale => {
                let values = x.as_slice();
                let n = values.len().max(1) as f64;
                if values.windows(2).all(|w| w[0] == w[1]) {
                    return 1.0; // the rounding error of the mean is not variance
                }
                let mean = values.iter().sum::<f64>() / n;
                let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
                if var > 0.0 { 1.0 / (d * var) } else { 1.0 }
            }
        }
    }
}

/// A positive-semidefinite similarity `K(a, b)` that implicitly maps records into a
/// feature space where the SVM is linear.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kernel {
    /// `a · b`.
    Linear,
    /// `exp(−γ ‖a − b‖²)`, the Gaussian radial basis function.
    Rbf { gamma: Gamma },
    /// `(γ a · b + coef0)^degree`.
    Polynomial {
        degree: u32,
        gamma: Gamma,
        coef0: f64,
    },
    /// `tanh(γ a · b + coef0)` (not positive semidefinite for every parameter choice).
    Sigmoid { gamma: Gamma, coef0: f64 },
}

impl Default for Kernel {
    /// [`Kernel::Rbf`] with [`Gamma::Scale`], as in scikit-learn.
    fn default() -> Self {
        Kernel::Rbf {
            gamma: Gamma::Scale,
        }
    }
}

impl Kernel {
    /// An RBF kernel with a fixed `γ`.
    pub fn rbf(gamma: f64) -> Self {
        Kernel::Rbf {
            gamma: Gamma::Value(gamma),
        }
    }

    /// A polynomial kernel with [`Gamma::Scale`].
    pub fn polynomial(degree: u32, coef0: f64) -> Self {
        Kernel::Polynomial {
            degree,
            gamma: Gamma::Scale,
            coef0,
        }
    }

    pub(crate) fn check(&self) -> Result<()> {
        match *self {
            Kernel::Linear => Ok(()),
            Kernel::Rbf { gamma } => gamma.check(),
            Kernel::Polynomial {
                degree,
                gamma,
                coef0,
            } => {
                ensure!(degree >= 1, "the polynomial degree must be at least 1");
                ensure!(coef0.is_finite(), "coef0 must be finite, got {coef0}");
                gamma.check()
            }
            Kernel::Sigmoid { gamma, coef0 } => {
                ensure!(coef0.is_finite(), "coef0 must be finite, got {coef0}");
                gamma.check()
            }
        }
    }

    /// The same kernel with [`Gamma::Scale`] / [`Gamma::Auto`] replaced by their value for
    /// the training records `x`.
    pub(crate) fn resolve(&self, x: &Matrix) -> Kernel {
        let fixed = |gamma: Gamma| Gamma::Value(gamma.resolve(x));
        match *self {
            Kernel::Linear => Kernel::Linear,
            Kernel::Rbf { gamma } => Kernel::Rbf {
                gamma: fixed(gamma),
            },
            Kernel::Polynomial {
                degree,
                gamma,
                coef0,
            } => Kernel::Polynomial {
                degree,
                gamma: fixed(gamma),
                coef0,
            },
            Kernel::Sigmoid { gamma, coef0 } => Kernel::Sigmoid {
                gamma: fixed(gamma),
                coef0,
            },
        }
    }

    /// The `γ` of this kernel, if it has one and it has a value (fitted models always do).
    pub fn gamma(&self) -> Option<f64> {
        match *self {
            Kernel::Linear => None,
            Kernel::Rbf { gamma }
            | Kernel::Polynomial { gamma, .. }
            | Kernel::Sigmoid { gamma, .. } => match gamma {
                Gamma::Value(g) => Some(g),
                Gamma::Scale | Gamma::Auto => None,
            },
        }
    }

    /// `K(a, b)`.
    ///
    /// # Panics
    ///
    /// If `γ` is still [`Gamma::Scale`] or [`Gamma::Auto`], which only have a value for
    /// some training data; the kernels of fitted models are always resolved.
    pub fn compute(&self, a: &[f64], b: &[f64]) -> f64 {
        let gamma = || {
            self.gamma()
                .expect("Gamma::Scale and Gamma::Auto need training data to have a value")
        };
        match *self {
            Kernel::Linear => dot(a, b),
            Kernel::Rbf { .. } => (-gamma() * squared_euclidean(a, b)).exp(),
            Kernel::Polynomial { degree, coef0, .. } => {
                (gamma() * dot(a, b) + coef0).powi(degree as i32)
            }
            Kernel::Sigmoid { coef0, .. } => (gamma() * dot(a, b) + coef0).tanh(),
        }
    }
}

/// Rows of the kernel matrix of a training set, computed on demand and kept in a
/// least-recently-used cache of at most `capacity` rows.
///
/// When the whole matrix fits (`capacity ≥ n`, the usual case for a few thousand records
/// with the default 200 MB), every row is computed once and this is the full Gram
/// matrix; otherwise the least recently used row is evicted, as in libsvm.
pub(crate) struct KernelCache<'a> {
    records: &'a Matrix,
    kernel: Kernel,
    diagonal: Vec<f64>,
    rows: Vec<Option<Vec<f64>>>,
    last_used: Vec<u64>,
    clock: u64,
    cached: usize,
    capacity: usize,
}

impl<'a> KernelCache<'a> {
    /// A cache using at most about `megabytes` MB (and at least two rows).
    pub(crate) fn new(records: &'a Matrix, kernel: Kernel, megabytes: f64) -> Self {
        let n = records.rows();
        let row_bytes = (n.max(1) * size_of::<f64>()) as f64;
        let capacity = ((megabytes * 1024.0 * 1024.0 / row_bytes) as usize).clamp(2, n.max(2));
        let diagonal = records.iter_rows().map(|r| kernel.compute(r, r)).collect();
        Self {
            records,
            kernel,
            diagonal,
            rows: vec![None; n],
            last_used: vec![0; n],
            clock: 0,
            cached: 0,
            capacity,
        }
    }

    /// `K(i, i)` for every record.
    pub(crate) fn diagonal(&self) -> &[f64] {
        &self.diagonal
    }

    /// Makes sure row `i` is cached, never evicting row `keep`.
    fn ensure(&mut self, i: usize, keep: Option<usize>) {
        self.clock += 1;
        self.last_used[i] = self.clock;
        if self.rows[i].is_some() {
            return;
        }
        if self.cached == self.capacity {
            let victim = (0..self.rows.len())
                .filter(|&t| self.rows[t].is_some() && Some(t) != keep)
                .min_by_key(|&t| self.last_used[t])
                .expect("the cache holds at least two rows");
            self.rows[victim] = None;
            self.cached -= 1;
        }
        let a = self.records.row(i);
        let row = self
            .records
            .iter_rows()
            .map(|b| self.kernel.compute(a, b))
            .collect();
        self.rows[i] = Some(row);
        self.cached += 1;
    }

    /// Row `i` of the kernel matrix.
    pub(crate) fn row(&mut self, i: usize) -> &[f64] {
        self.ensure(i, None);
        self.rows[i].as_deref().expect("just cached")
    }

    /// Rows `i` and `j` of the kernel matrix.
    pub(crate) fn pair(&mut self, i: usize, j: usize) -> (&[f64], &[f64]) {
        self.ensure(i, None);
        self.ensure(j, Some(i));
        let i_row = self.rows[i].as_deref().expect("just cached");
        let j_row = self.rows[j].as_deref().expect("just cached");
        (i_row, j_row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_values() {
        let (a, b) = ([1.0, 2.0], [3.0, -1.0]);
        assert_eq!(Kernel::Linear.compute(&a, &b), 1.0);
        assert!((Kernel::rbf(0.5).compute(&a, &b) - (-0.5f64 * 13.0).exp()).abs() < 1e-15);
        let poly = Kernel::Polynomial {
            degree: 3,
            gamma: Gamma::Value(2.0),
            coef0: 1.0,
        };
        assert_eq!(poly.compute(&a, &b), 27.0);
        let sigmoid = Kernel::Sigmoid {
            gamma: Gamma::Value(0.1),
            coef0: 0.0,
        };
        assert!((sigmoid.compute(&a, &b) - 0.1f64.tanh()).abs() < 1e-15);
    }

    #[test]
    fn gamma_resolution() {
        let x = Matrix::from_rows(&[[0.0, 2.0], [2.0, 0.0]]); // entries 0, 2, 2, 0: var 1
        assert_eq!(Kernel::default().resolve(&x).gamma(), Some(0.5));
        let auto = Kernel::Rbf { gamma: Gamma::Auto };
        assert_eq!(auto.resolve(&x).gamma(), Some(0.5));
        assert_eq!(
            Kernel::default()
                .resolve(&Matrix::filled(2, 2, 3.0))
                .gamma(),
            Some(1.0)
        );
        assert_eq!(Kernel::Linear.resolve(&x), Kernel::Linear);
        assert_eq!(Kernel::default().gamma(), None);
    }

    #[test]
    fn invalid_kernels() {
        assert!(Kernel::rbf(0.0).check().is_err());
        assert!(Kernel::rbf(f64::NAN).check().is_err());
        assert!(Kernel::polynomial(0, 1.0).check().is_err());
        assert!(Kernel::polynomial(2, f64::INFINITY).check().is_err());
        assert!(Kernel::polynomial(2, 1.0).check().is_ok());
    }

    #[test]
    #[should_panic(expected = "need training data")]
    fn unresolved_gamma_panics() {
        Kernel::default().compute(&[1.0], &[2.0]);
    }

    #[test]
    fn cache_evicts_the_least_recently_used_row() {
        let x = Matrix::from_rows(&[[1.0], [2.0], [3.0]]);
        let mut cache = KernelCache::new(&x, Kernel::Linear, 0.0); // capacity 2
        assert_eq!(cache.capacity, 2);
        assert_eq!(cache.row(0), &[1.0, 2.0, 3.0]);
        let (r1, r2) = cache.pair(1, 2);
        assert_eq!((r1, r2), (&[2.0, 4.0, 6.0][..], &[3.0, 6.0, 9.0][..]));
        assert!(cache.rows[0].is_none());
        let (r2, r0) = cache.pair(2, 0);
        assert_eq!((r2[0], r0[2]), (3.0, 3.0));
        assert!(cache.rows[1].is_none());
        assert_eq!(cache.diagonal(), &[1.0, 4.0, 9.0]);
    }

    #[test]
    fn scale_gamma_of_constant_records_is_one() {
        // The mean of three 0.1s is not exactly 0.1.
        let x = Matrix::from_rows(&[[0.1], [0.1], [0.1]]);
        assert_eq!(Gamma::Scale.resolve(&x), 1.0);
    }
}
