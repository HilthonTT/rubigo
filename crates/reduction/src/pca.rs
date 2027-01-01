//! Principal component analysis.

use rubigo_core::linalg::symmetric_eigen;
use rubigo_core::traits::assert_features;
use rubigo_core::{
    Dataset, Error, Fit, InverseTransformer, Matrix, ParamGuard, Result, Transformer, ensure,
};

/// How many principal components a [`Pca`] keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum NComponents {
    /// `min(n_samples, n_features)` components: every direction the data can span.
    #[default]
    All,
    /// Exactly this many components (at least 1, at most `min(n_samples, n_features)`).
    Count(usize),
    /// The fewest components whose explained-variance ratios add up to at least this
    /// fraction, in `(0, 1]`.
    Variance(f64),
}

impl From<usize> for NComponents {
    fn from(count: usize) -> Self {
        NComponents::Count(count)
    }
}

/// Hyperparameters of a [`Pca`]; build with [`Pca::params`].
#[derive(Clone, Debug, Default)]
pub struct PcaParams {
    n_components: NComponents,
    whiten: bool,
}

impl PcaParams {
    /// How many components to keep (default [`NComponents::All`]); a plain `usize` means
    /// [`NComponents::Count`].
    pub fn n_components(mut self, n_components: impl Into<NComponents>) -> Self {
        self.n_components = n_components.into();
        self
    }

    /// Whether to divide each projected coordinate by the square root of its explained
    /// variance, so that the output has unit variance per component (default `false`).
    pub fn whiten(mut self, whiten: bool) -> Self {
        self.whiten = whiten;
        self
    }
}

impl ParamGuard for PcaParams {
    fn check(&self) -> Result<()> {
        match self.n_components {
            NComponents::All => {}
            NComponents::Count(k) => ensure!(k > 0, "n_components must be at least 1"),
            NComponents::Variance(v) => ensure!(
                v > 0.0 && v <= 1.0,
                "the variance fraction must be in (0, 1], got {v}"
            ),
        }
        Ok(())
    }
}

/// A fitted principal component analysis.
///
/// The components are the eigenvectors of the sample covariance matrix (computed with
/// `n − 1`), found with the Jacobi method of [`symmetric_eigen`]. That costs `O(d³)` in
/// the number of features `d` and `O(n d²)` in the number of samples, which is fine for
/// up to a few hundred features; it is not a randomized or truncated SVD.
///
/// Each component's sign is chosen so that its largest-magnitude entry is positive, so
/// results are deterministic.
#[derive(Clone, Debug)]
pub struct Pca {
    mean: Vec<f64>,
    components: Matrix,
    explained_variance: Vec<f64>,
    explained_variance_ratio: Vec<f64>,
    singular_values: Vec<f64>,
    whiten: bool,
}

impl Pca {
    /// Default hyperparameters: keep every component, no whitening.
    pub fn params() -> PcaParams {
        PcaParams::default()
    }

    /// The principal axes, one unit-length component per row (`n_components × n_features`),
    /// in decreasing order of explained variance.
    pub fn components(&self) -> &Matrix {
        &self.components
    }

    /// The variance of the data along each component (the covariance eigenvalues).
    pub fn explained_variance(&self) -> &[f64] {
        &self.explained_variance
    }

    /// Each component's share of the total variance; the shares sum to at most 1.
    pub fn explained_variance_ratio(&self) -> &[f64] {
        &self.explained_variance_ratio
    }

    /// The singular values of the centred data matrix, `√((n − 1) · explained_variance)`.
    pub fn singular_values(&self) -> &[f64] {
        &self.singular_values
    }

    /// The per-feature mean subtracted before projecting.
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// Whether the projections are whitened.
    pub fn is_whitened(&self) -> bool {
        self.whiten
    }

    pub fn n_components(&self) -> usize {
        self.components.rows()
    }

    pub fn n_features(&self) -> usize {
        self.mean.len()
    }

    /// The factor each projected coordinate is divided by: `√variance` when whitening
    /// (1 for a zero-variance component, so it maps to 0 instead of NaN), otherwise 1.
    fn whitening_scale(&self, component: usize) -> f64 {
        let std = self.explained_variance[component].sqrt();
        if self.whiten && std > 0.0 { std } else { 1.0 }
    }
}

impl<T> Fit<T> for PcaParams {
    type Object = Pca;

    /// # Errors
    ///
    /// Invalid hyperparameters, fewer than 2 records, non-finite values, or more
    /// components requested than `min(n_samples, n_features)`.
    fn fit(&self, dataset: &Dataset<T>) -> Result<Pca> {
        self.check()?;
        crate::validate_records(dataset, 2)?;
        let records = dataset.records();
        let (n, d) = records.shape();
        let max_components = n.min(d);

        let (eigenvalues, eigenvectors) = symmetric_eigen(&records.covariance())?;
        // The zero eigenvalues of a singular covariance come out as rounding noise of either
        // sign. Whitening would divide by its square root and blow the noise up.
        let largest = eigenvalues.iter().copied().fold(0.0, f64::max);
        let noise = d as f64 * f64::EPSILON * largest;
        let variances: Vec<f64> = eigenvalues
            .iter()
            .map(|&v| if v <= noise { 0.0 } else { v })
            .collect();
        let total: f64 = variances.iter().sum();
        let ratios: Vec<f64> = variances
            .iter()
            .map(|&v| if total > 0.0 { v / total } else { 0.0 })
            .collect();

        let k = match self.n_components {
            NComponents::All => max_components,
            NComponents::Count(k) if k > max_components => {
                return Err(Error::invalid_parameter(format!(
                    "n_components = {k} but at most min(n_samples, n_features) = \
                     {max_components} components exist"
                )));
            }
            NComponents::Count(k) => k,
            NComponents::Variance(fraction) => {
                let mut cumulative = 0.0;
                let reached = ratios.iter().position(|&r| {
                    cumulative += r;
                    cumulative >= fraction - 1e-12
                });
                reached
                    .map_or(max_components, |i| i + 1)
                    .min(max_components)
            }
        };

        let components = Matrix::from_fn(k, d, |c, f| eigenvectors[(f, c)]);
        let explained_variance = variances[..k].to_vec();
        let singular_values = explained_variance
            .iter()
            .map(|v| (v * (n - 1) as f64).sqrt())
            .collect();
        Ok(Pca {
            mean: records.column_means(),
            components,
            explained_variance,
            explained_variance_ratio: ratios[..k].to_vec(),
            singular_values,
            whiten: self.whiten,
        })
    }
}

impl Transformer for Pca {
    /// Centres the records and projects them onto the components (`n × n_components`).
    ///
    /// # Panics
    ///
    /// If `records` does not have `n_features` columns.
    fn transform(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.n_features());
        let k = self.n_components();
        let mut out = Matrix::zeros(records.rows(), k);
        let mut centred = vec![0.0; self.n_features()];
        for (r, row) in records.iter_rows().enumerate() {
            for ((c, x), m) in centred.iter_mut().zip(row).zip(&self.mean) {
                *c = x - m;
            }
            for (j, value) in out.row_mut(r).iter_mut().enumerate() {
                let projection = rubigo_core::matrix::dot(&centred, self.components.row(j));
                *value = projection / self.whitening_scale(j);
            }
        }
        out
    }

    /// `pc0`, `pc1`, …: every output column mixes all the input features.
    fn output_names(&self, _input_names: &[String]) -> Option<Vec<String>> {
        Some((0..self.n_components()).map(|i| format!("pc{i}")).collect())
    }
}

impl InverseTransformer for Pca {
    /// Maps projected records back to the original feature space. The round trip is exact
    /// (up to rounding) when every component is kept; otherwise it is the closest point in
    /// the span of the components.
    ///
    /// # Panics
    ///
    /// If `records` does not have `n_components` columns.
    fn inverse_transform(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.n_components());
        let mut out = Matrix::zeros(records.rows(), self.n_features());
        for (r, row) in records.iter_rows().enumerate() {
            let target = out.row_mut(r);
            target.copy_from_slice(&self.mean);
            for (j, &z) in row.iter().enumerate() {
                let coefficient = z * self.whitening_scale(j);
                for (t, &axis) in target.iter_mut().zip(self.components.row(j)) {
                    *t += coefficient * axis;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::Rng;

    /// Gaussian cloud stretched 10× along the unit vector (cos 30°, sin 30°).
    fn stretched(n: usize, seed: u64) -> (Matrix, [f64; 2]) {
        let mut rng = Rng::new(seed);
        let axis = [30f64.to_radians().cos(), 30f64.to_radians().sin()];
        let mut x = Matrix::zeros(n, 2);
        for r in 0..n {
            let (a, b) = (rng.gaussian(0.0, 10.0), rng.gaussian(0.0, 1.0));
            x[(r, 0)] = 5.0 + a * axis[0] - b * axis[1];
            x[(r, 1)] = -3.0 + a * axis[1] + b * axis[0];
        }
        (x, axis)
    }

    fn fit(params: PcaParams, x: &Matrix) -> Pca {
        params.fit(&Dataset::from(x.clone())).unwrap()
    }

    #[test]
    fn recovers_the_principal_axis() {
        let (x, axis) = stretched(2000, 1);
        let pca = fit(Pca::params(), &x);
        let first = pca.components().row(0);
        let alignment = (first[0] * axis[0] + first[1] * axis[1]).abs();
        assert!(alignment > 0.999, "alignment {alignment}");
        assert!((pca.explained_variance()[0] / 100.0 - 1.0).abs() < 0.1);
        assert!((pca.explained_variance()[1] - 1.0).abs() < 0.1);
        assert!((pca.mean()[0] - 5.0).abs() < 0.5 && (pca.mean()[1] + 3.0).abs() < 0.5);
    }

    #[test]
    fn components_are_orthonormal() {
        let (x, _) = stretched(200, 2);
        let x = x.hstack(&Matrix::from_fn(200, 2, |r, c| {
            ((r * 7 + c * 3) % 11) as f64
        }));
        let c = fit(Pca::params(), &x).components().clone();
        let gram = c.matmul(&c.transpose());
        for i in 0..4 {
            for j in 0..4 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((gram[(i, j)] - expected).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn ratios_are_sorted_and_sum_to_at_most_one() {
        let (x, _) = stretched(300, 3);
        let pca = fit(Pca::params(), &x);
        let ratios = pca.explained_variance_ratio();
        assert!(ratios.windows(2).all(|w| w[0] >= w[1]));
        let sum: f64 = ratios.iter().sum();
        assert!(sum <= 1.0 + 1e-12 && (sum - 1.0).abs() < 1e-9);
        let one = fit(Pca::params().n_components(1), &x);
        assert!(one.explained_variance_ratio().iter().sum::<f64>() < 1.0);
    }

    #[test]
    fn round_trip_with_all_components_is_exact() {
        let (x, _) = stretched(50, 4);
        let x = x.hstack(&Matrix::from_fn(50, 1, |r, _| (r as f64).sin()));
        for whiten in [false, true] {
            let pca = fit(Pca::params().whiten(whiten), &x);
            let back = pca.inverse_transform(&pca.transform(&x));
            assert!(back.sub(&x).frobenius_norm() < 1e-9, "whiten = {whiten}");
        }
    }

    #[test]
    fn projection_has_the_explained_variance() {
        let (x, _) = stretched(500, 5);
        let pca = fit(Pca::params(), &x);
        let z = pca.transform(&x);
        let var = z.column_variances(1);
        for (v, e) in var.iter().zip(pca.explained_variance()) {
            assert!((v - e).abs() < 1e-8 * e.max(1.0));
        }
        let means = z.column_means();
        assert!(means.iter().all(|m| m.abs() < 1e-9));
        let singular = pca.singular_values()[0];
        assert!((singular * singular / 499.0 - pca.explained_variance()[0]).abs() < 1e-8);
    }

    #[test]
    fn whitening_gives_unit_variance() {
        let (x, _) = stretched(500, 6);
        let z = fit(Pca::params().whiten(true), &x).transform(&x);
        for v in z.column_variances(1) {
            assert!((v - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn variance_fraction_picks_the_fewest_components() {
        let (x, _) = stretched(500, 7);
        assert_eq!(
            fit(Pca::params().n_components(NComponents::Variance(0.9)), &x).n_components(),
            1
        );
        assert_eq!(
            fit(Pca::params().n_components(NComponents::Variance(1.0)), &x).n_components(),
            2
        );
    }

    #[test]
    fn truncated_reconstruction_projects_onto_the_axis() {
        // Exactly collinear data: one component reconstructs it perfectly.
        let x = Matrix::from_fn(10, 3, |r, c| (r as f64) * [1.0, -2.0, 0.5][c] + 1.0);
        let pca = fit(Pca::params().n_components(1), &x);
        let back = pca.inverse_transform(&pca.transform(&x));
        assert!(back.sub(&x).frobenius_norm() < 1e-9);
        assert!((pca.explained_variance_ratio()[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn constant_data_does_not_divide_by_zero() {
        let x = Matrix::filled(5, 2, 3.0);
        let pca = fit(Pca::params().whiten(true), &x);
        assert_eq!(pca.explained_variance(), &[0.0, 0.0]);
        assert_eq!(pca.explained_variance_ratio(), &[0.0, 0.0]);
        let z = pca.transform(&x);
        assert!(z.is_finite() && z.frobenius_norm() == 0.0);
        assert_eq!(pca.inverse_transform(&z), x);
    }

    #[test]
    fn fewer_samples_than_features() {
        let x = Matrix::from_rows(&[
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 2.0],
        ]);
        let pca = fit(Pca::params(), &x);
        assert_eq!(pca.n_components(), 3);
        let back = pca.inverse_transform(&pca.transform(&x));
        assert!(back.sub(&x).frobenius_norm() < 1e-9);
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let x = Dataset::from(Matrix::from_rows(&[[1.0, 2.0], [3.0, 5.0], [0.0, 1.0]]));
        assert!(Pca::params().n_components(0).fit(&x).is_err());
        assert!(Pca::params().n_components(3).fit(&x).is_err());
        for v in [0.0, -0.5, 1.5, f64::NAN] {
            let params = Pca::params().n_components(NComponents::Variance(v));
            assert!(params.check().is_err());
        }
        let single = Dataset::from(Matrix::from_rows(&[[1.0, 2.0]]));
        assert!(Pca::params().fit(&single).is_err());
        let nan = Dataset::from(Matrix::from_rows(&[[1.0, f64::NAN], [0.0, 1.0]]));
        assert!(Pca::params().fit(&nan).is_err());
        assert!(matches!(
            Pca::params().fit(&Dataset::from(Matrix::zeros(0, 2))),
            Err(Error::EmptyDataset)
        ));
    }

    #[test]
    #[should_panic(expected = "fitted on 2 features")]
    fn transform_checks_the_width() {
        let (x, _) = stretched(20, 8);
        fit(Pca::params(), &x).transform(&Matrix::zeros(1, 3));
    }

    #[test]
    #[should_panic(expected = "fitted on 1 features")]
    fn inverse_transform_checks_the_width() {
        let (x, _) = stretched(20, 9);
        fit(Pca::params().n_components(1), &x).inverse_transform(&Matrix::zeros(1, 2));
    }

    #[test]
    fn whitening_does_not_amplify_rounding_noise() {
        // 4 records in 6-D span at most 3 directions, so the 4th component is noise.
        let mut rng = Rng::new(3);
        let x = Matrix::from_fn(4, 6, |_, _| rng.normal() as f64);
        let pca = fit(Pca::params().whiten(true), &x);
        assert_eq!(pca.explained_variance()[3], 0.0);
        let z = pca.transform(&x);
        for r in 0..4 {
            assert!(z[(r, 3)].abs() < 1e-9, "{}", z[(r, 3)]);
        }
    }

    #[test]
    fn transformed_datasets_do_not_keep_the_old_feature_names() {
        use rubigo_core::Pipeline;

        let x = Matrix::from_rows(&[[1.0, 2.0], [2.0, 1.0], [3.0, 5.0]]);
        let data = Dataset::from(x).with_feature_names(["age", "income"]);
        let pca = Pca::params().fit(&data).unwrap();
        assert_eq!(pca.transform_dataset(&data).feature_names(), ["pc0", "pc1"]);

        // A pipeline names its output like its last renaming step.
        let twice = Pipeline::new(Pca::params().whiten(true), Pca::params())
            .fit(&data)
            .unwrap();
        let z = twice.transform_dataset(&data);
        assert_eq!(z.feature_names(), ["pc0", "pc1"]);
    }

    #[test]
    fn pipelines_of_invertible_steps_are_invertible() {
        let x = Matrix::from_rows(&[[1.0, 2.0], [2.0, 1.0], [3.0, 5.0]]);
        let data = Dataset::from(x);
        let steps = rubigo_core::Pipeline::new(Pca::params().whiten(true), Pca::params());
        let model = steps.fit(&data).unwrap();
        let back = model.inverse_transform(&model.transform(data.records()));
        for (a, b) in back.as_slice().iter().zip(data.records().as_slice()) {
            assert!((a - b).abs() < 1e-9, "{a} {b}");
        }
    }
}
