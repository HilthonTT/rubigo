//! Per-feature scalers: each learns a shift and a scale per column and maps
//! `x ↦ (x − shift) / scale`, with an exact inverse.

use rubigo_core::traits::assert_features;
use rubigo_core::{
    Dataset, Fit, InverseTransformer, Matrix, ParamGuard, Result, Transformer, ensure,
};

/// The affine map `x ↦ (x − shift) / scale` shared by every scaler.
#[derive(Clone, Debug)]
struct Affine {
    shift: Vec<f64>,
    scale: Vec<f64>,
}

impl Affine {
    fn apply(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.shift.len());
        let mut out = records.clone();
        for row in out.as_mut_slice().chunks_exact_mut(self.shift.len().max(1)) {
            for ((x, shift), scale) in row.iter_mut().zip(&self.shift).zip(&self.scale) {
                *x = (*x - shift) / scale;
            }
        }
        out
    }

    fn invert(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.shift.len());
        let mut out = records.clone();
        for row in out.as_mut_slice().chunks_exact_mut(self.shift.len().max(1)) {
            for ((x, shift), scale) in row.iter_mut().zip(&self.shift).zip(&self.scale) {
                *x = *x * scale + shift;
            }
        }
        out
    }
}

/// Replaces a scale that is zero, or negligible next to the column's magnitude (a constant
/// column whose spread is only rounding error), by 1, so constant columns are not blown up
/// into NaN or noise.
fn guard_scale(scale: f64, magnitude: f64) -> f64 {
    if scale <= 10.0 * f64::EPSILON * magnitude || scale == 0.0 {
        1.0
    } else {
        scale
    }
}

fn column_magnitudes(records: &Matrix) -> Vec<f64> {
    records.map(f64::abs).column_maxs()
}

/// Implements `Transformer` and `InverseTransformer` through the scaler's `affine` field.
macro_rules! affine_transformer {
    ($scaler:ty) => {
        impl Transformer for $scaler {
            /// # Panics
            ///
            /// If `records` does not have the number of features the scaler was fitted on.
            fn transform(&self, records: &Matrix) -> Matrix {
                self.affine.apply(records)
            }
        }

        impl InverseTransformer for $scaler {
            /// # Panics
            ///
            /// If `records` does not have the number of features the scaler was fitted on.
            fn inverse_transform(&self, records: &Matrix) -> Matrix {
                self.affine.invert(records)
            }
        }

        impl $scaler {
            pub fn n_features(&self) -> usize {
                self.affine.shift.len()
            }
        }
    };
}

// ---------------------------------------------------------------------------------------

/// Hyperparameters of a [`StandardScaler`]; build with [`StandardScaler::params`].
#[derive(Clone, Debug)]
pub struct StandardScalerParams {
    with_mean: bool,
    with_std: bool,
}

impl Default for StandardScalerParams {
    fn default() -> Self {
        Self {
            with_mean: true,
            with_std: true,
        }
    }
}

impl StandardScalerParams {
    /// Whether to subtract the mean (default `true`).
    pub fn with_mean(mut self, with_mean: bool) -> Self {
        self.with_mean = with_mean;
        self
    }

    /// Whether to divide by the standard deviation (default `true`).
    pub fn with_std(mut self, with_std: bool) -> Self {
        self.with_std = with_std;
        self
    }
}

impl ParamGuard for StandardScalerParams {
    fn check(&self) -> Result<()> {
        Ok(())
    }
}

/// Standardises each feature to zero mean and unit variance: `(x − mean) / std`, with the
/// population standard deviation (`n` in the denominator, like scikit-learn). Constant
/// columns get a scale of 1, so they map to 0 instead of NaN.
#[derive(Clone, Debug)]
pub struct StandardScaler {
    mean: Vec<f64>,
    variance: Vec<f64>,
    affine: Affine,
}

impl StandardScaler {
    /// Default hyperparameters: centre and scale.
    pub fn params() -> StandardScalerParams {
        StandardScalerParams::default()
    }

    /// The per-feature means of the training data (learned even with `with_mean(false)`).
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// The per-feature population variances of the training data.
    pub fn variance(&self) -> &[f64] {
        &self.variance
    }

    /// What each feature is divided by: its standard deviation, 1 for a constant feature,
    /// and 1 everywhere with `with_std(false)`.
    pub fn scale(&self) -> &[f64] {
        &self.affine.scale
    }
}

impl<T> Fit<T> for StandardScalerParams {
    type Object = StandardScaler;

    /// # Errors
    ///
    /// An empty dataset or non-finite values.
    fn fit(&self, dataset: &Dataset<T>) -> Result<StandardScaler> {
        self.check()?;
        crate::validate_records(dataset)?;
        let records = dataset.records();
        let mean = records.column_means();
        let variance = records.column_variances(0);
        let shift = if self.with_mean {
            mean.clone()
        } else {
            vec![0.0; mean.len()]
        };
        let scale = if self.with_std {
            variance
                .iter()
                .zip(column_magnitudes(records))
                .map(|(v, m)| guard_scale(v.sqrt(), m))
                .collect()
        } else {
            vec![1.0; mean.len()]
        };
        Ok(StandardScaler {
            mean,
            variance,
            affine: Affine { shift, scale },
        })
    }
}

affine_transformer!(StandardScaler);

// ---------------------------------------------------------------------------------------

/// Hyperparameters of a [`MinMaxScaler`]; build with [`MinMaxScaler::params`].
#[derive(Clone, Debug)]
pub struct MinMaxScalerParams {
    feature_range: (f64, f64),
}

impl Default for MinMaxScalerParams {
    fn default() -> Self {
        Self {
            feature_range: (0.0, 1.0),
        }
    }
}

impl MinMaxScalerParams {
    /// The interval `(low, high)` the training data is mapped onto (default `(0, 1)`).
    pub fn feature_range(mut self, low: f64, high: f64) -> Self {
        self.feature_range = (low, high);
        self
    }
}

impl ParamGuard for MinMaxScalerParams {
    fn check(&self) -> Result<()> {
        let (low, high) = self.feature_range;
        ensure!(
            low.is_finite() && high.is_finite() && low < high,
            "feature_range must be finite with low < high, got ({low}, {high})"
        );
        Ok(())
    }
}

/// Maps each feature linearly so that its training minimum and maximum land on the ends of
/// `feature_range`. Constant columns map to the low end. New data outside the training
/// range maps outside `feature_range` (no clipping).
#[derive(Clone, Debug)]
pub struct MinMaxScaler {
    data_min: Vec<f64>,
    data_max: Vec<f64>,
    feature_range: (f64, f64),
    affine: Affine,
}

impl MinMaxScaler {
    /// Default hyperparameters: map onto `(0, 1)`.
    pub fn params() -> MinMaxScalerParams {
        MinMaxScalerParams::default()
    }

    /// The per-feature minima of the training data.
    pub fn data_min(&self) -> &[f64] {
        &self.data_min
    }

    /// The per-feature maxima of the training data.
    pub fn data_max(&self) -> &[f64] {
        &self.data_max
    }

    pub fn feature_range(&self) -> (f64, f64) {
        self.feature_range
    }
}

impl<T> Fit<T> for MinMaxScalerParams {
    type Object = MinMaxScaler;

    /// # Errors
    ///
    /// An invalid range, an empty dataset or non-finite values.
    fn fit(&self, dataset: &Dataset<T>) -> Result<MinMaxScaler> {
        self.check()?;
        crate::validate_records(dataset)?;
        let records = dataset.records();
        let (low, high) = self.feature_range;
        let data_min = records.column_mins();
        let data_max = records.column_maxs();
        let magnitudes = column_magnitudes(records);
        let scale: Vec<f64> = data_min
            .iter()
            .zip(&data_max)
            .zip(&magnitudes)
            .map(|((min, max), &m)| guard_scale(max - min, m) / (high - low))
            .collect();
        let shift = data_min
            .iter()
            .zip(&scale)
            .map(|(min, s)| min - low * s)
            .collect();
        Ok(MinMaxScaler {
            data_min,
            data_max,
            feature_range: self.feature_range,
            affine: Affine { shift, scale },
        })
    }
}

affine_transformer!(MinMaxScaler);

// ---------------------------------------------------------------------------------------

/// Hyperparameters of a [`MaxAbsScaler`] (it has none); build with [`MaxAbsScaler::params`].
#[derive(Clone, Debug, Default)]
pub struct MaxAbsScalerParams;

impl ParamGuard for MaxAbsScalerParams {
    fn check(&self) -> Result<()> {
        Ok(())
    }
}

/// Divides each feature by its largest absolute training value, so it lands in `[-1, 1]`.
/// It does not shift the data, so zeros stay zeros (sparsity is preserved). All-zero
/// columns get a scale of 1.
#[derive(Clone, Debug)]
pub struct MaxAbsScaler {
    max_abs: Vec<f64>,
    affine: Affine,
}

impl MaxAbsScaler {
    pub fn params() -> MaxAbsScalerParams {
        MaxAbsScalerParams
    }

    /// The per-feature maximum absolute values of the training data.
    pub fn max_abs(&self) -> &[f64] {
        &self.max_abs
    }

    /// What each feature is divided by (the maximum absolute value, or 1 for a zero column).
    pub fn scale(&self) -> &[f64] {
        &self.affine.scale
    }
}

impl<T> Fit<T> for MaxAbsScalerParams {
    type Object = MaxAbsScaler;

    /// # Errors
    ///
    /// An empty dataset or non-finite values.
    fn fit(&self, dataset: &Dataset<T>) -> Result<MaxAbsScaler> {
        self.check()?;
        crate::validate_records(dataset)?;
        let max_abs = column_magnitudes(dataset.records());
        let scale = max_abs
            .iter()
            .map(|&m| if m == 0.0 { 1.0 } else { m })
            .collect();
        Ok(MaxAbsScaler {
            affine: Affine {
                shift: vec![0.0; max_abs.len()],
                scale,
            },
            max_abs,
        })
    }
}

affine_transformer!(MaxAbsScaler);

// ---------------------------------------------------------------------------------------

/// Hyperparameters of a [`RobustScaler`]; build with [`RobustScaler::params`].
#[derive(Clone, Debug)]
pub struct RobustScalerParams {
    with_centering: bool,
    with_scaling: bool,
    quantile_range: (f64, f64),
}

impl Default for RobustScalerParams {
    fn default() -> Self {
        Self {
            with_centering: true,
            with_scaling: true,
            quantile_range: (25.0, 75.0),
        }
    }
}

impl RobustScalerParams {
    /// Whether to subtract the median (default `true`).
    pub fn with_centering(mut self, with_centering: bool) -> Self {
        self.with_centering = with_centering;
        self
    }

    /// Whether to divide by the quantile range (default `true`).
    pub fn with_scaling(mut self, with_scaling: bool) -> Self {
        self.with_scaling = with_scaling;
        self
    }

    /// The percentiles `(low, high)` whose difference is the scale (default `(25, 75)`,
    /// the interquartile range). Both in `[0, 100]` with `low < high`.
    pub fn quantile_range(mut self, low: f64, high: f64) -> Self {
        self.quantile_range = (low, high);
        self
    }
}

impl ParamGuard for RobustScalerParams {
    fn check(&self) -> Result<()> {
        let (low, high) = self.quantile_range;
        ensure!(
            (0.0..=100.0).contains(&low) && (0.0..=100.0).contains(&high) && low < high,
            "quantile_range must satisfy 0 ≤ low < high ≤ 100, got ({low}, {high})"
        );
        Ok(())
    }
}

/// Scales features with statistics that ignore outliers: `(x − median) / IQR`, where the
/// interquartile range is the difference of the 75th and 25th percentiles (configurable
/// with `quantile_range`). Percentiles interpolate linearly between data points (NumPy's
/// default). Columns with a zero range get a scale of 1.
#[derive(Clone, Debug)]
pub struct RobustScaler {
    median: Vec<f64>,
    affine: Affine,
}

impl RobustScaler {
    /// Default hyperparameters: centre on the median, divide by the interquartile range.
    pub fn params() -> RobustScalerParams {
        RobustScalerParams::default()
    }

    /// The per-feature medians of the training data (learned even without centering).
    pub fn median(&self) -> &[f64] {
        &self.median
    }

    /// What is subtracted from each feature: the median, or 0 without centering.
    pub fn center(&self) -> &[f64] {
        &self.affine.shift
    }

    /// What each feature is divided by: the quantile range (1 when it is zero or scaling
    /// is off).
    pub fn scale(&self) -> &[f64] {
        &self.affine.scale
    }
}

/// The `q`-th percentile of sorted `values`, interpolating linearly.
pub(crate) fn percentile(sorted: &[f64], q: f64) -> f64 {
    let position = q / 100.0 * (sorted.len() - 1) as f64;
    let below = position.floor() as usize;
    let above = (below + 1).min(sorted.len() - 1);
    let fraction = position - below as f64;
    sorted[below] + fraction * (sorted[above] - sorted[below])
}

impl<T> Fit<T> for RobustScalerParams {
    type Object = RobustScaler;

    /// # Errors
    ///
    /// An invalid quantile range, an empty dataset or non-finite values.
    fn fit(&self, dataset: &Dataset<T>) -> Result<RobustScaler> {
        self.check()?;
        crate::validate_records(dataset)?;
        let records = dataset.records();
        let magnitudes = column_magnitudes(records);
        let (low, high) = self.quantile_range;
        let d = records.cols();
        let (mut median, mut shift, mut scale) = (vec![0.0; d], vec![0.0; d], vec![1.0; d]);
        for c in 0..d {
            let mut column = records.column(c);
            column.sort_by(f64::total_cmp);
            median[c] = percentile(&column, 50.0);
            if self.with_centering {
                shift[c] = median[c];
            }
            if self.with_scaling {
                let range = percentile(&column, high) - percentile(&column, low);
                scale[c] = guard_scale(range, magnitudes[c]);
            }
        }
        Ok(RobustScaler {
            median,
            affine: Affine { shift, scale },
        })
    }
}

affine_transformer!(RobustScaler);

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::Pipeline;

    fn data() -> Matrix {
        Matrix::from_rows(&[
            [1.0, -2.0, 5.0],
            [2.0, 0.0, 5.0],
            [3.0, 4.0, 5.0],
            [10.0, 6.0, 5.0],
        ])
    }

    fn close(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12)
    }

    fn assert_round_trip(scaler: &(impl Transformer + InverseTransformer), x: &Matrix) {
        let back = scaler.inverse_transform(&scaler.transform(x));
        assert!(back.sub(x).frobenius_norm() < 1e-12, "{back}");
    }

    #[test]
    fn standard_scaler_standardises() {
        let x = data();
        let scaler = StandardScaler::params()
            .fit(&Dataset::from(x.clone()))
            .unwrap();
        assert!(close(scaler.mean(), &[4.0, 2.0, 5.0]));
        assert!(close(scaler.variance(), &[12.5, 10.0, 0.0]));
        assert!(close(&scaler.scale()[2..], &[1.0]));
        let z = scaler.transform(&x);
        let means = z.column_means();
        let vars = z.column_variances(0);
        assert!(close(&means, &[0.0, 0.0, 0.0]));
        assert!(close(&vars, &[1.0, 1.0, 0.0]));
        assert_round_trip(&scaler, &x);
    }

    #[test]
    fn standard_scaler_flags() {
        let x = data();
        let d = Dataset::from(x.clone());
        let no_mean = StandardScaler::params().with_mean(false).fit(&d).unwrap();
        let z = no_mean.transform(&x);
        assert!((z[(0, 0)] - 1.0 / 12.5f64.sqrt()).abs() < 1e-12);
        let neither = StandardScaler::params()
            .with_mean(false)
            .with_std(false)
            .fit(&d)
            .unwrap();
        assert_eq!(neither.transform(&x), x);
        assert_round_trip(&no_mean, &x);
    }

    #[test]
    fn constant_columns_with_rounding_noise_are_not_blown_up() {
        let x = Matrix::filled(3, 1, 0.1);
        let scaler = StandardScaler::params()
            .fit(&Dataset::from(x.clone()))
            .unwrap();
        assert_eq!(scaler.scale(), &[1.0]);
        assert!(
            scaler
                .transform(&x)
                .as_slice()
                .iter()
                .all(|v| v.abs() < 1e-15)
        );
    }

    #[test]
    fn single_sample_is_fine() {
        let x = Matrix::from_rows(&[[3.0, -1.0]]);
        let d = Dataset::from(x.clone());
        let standard = StandardScaler::params().fit(&d).unwrap();
        assert_eq!(standard.transform(&x), Matrix::zeros(1, 2));
        let minmax = MinMaxScaler::params().fit(&d).unwrap();
        assert_eq!(minmax.transform(&x), Matrix::zeros(1, 2));
        let robust = RobustScaler::params().fit(&d).unwrap();
        assert_eq!(robust.transform(&x), Matrix::zeros(1, 2));
        let maxabs = MaxAbsScaler::params().fit(&d).unwrap();
        assert_eq!(maxabs.transform(&x), Matrix::from_rows(&[[1.0, -1.0]]));
    }

    #[test]
    fn min_max_scaler_maps_onto_the_range() {
        let x = data();
        let d = Dataset::from(x.clone());
        let scaler = MinMaxScaler::params().fit(&d).unwrap();
        assert!(close(scaler.data_min(), &[1.0, -2.0, 5.0]));
        assert!(close(scaler.data_max(), &[10.0, 6.0, 5.0]));
        let z = scaler.transform(&x);
        assert!(close(&z.column(0), &[0.0, 1.0 / 9.0, 2.0 / 9.0, 1.0]));
        assert!(close(&z.column(1), &[0.0, 0.25, 0.75, 1.0]));
        assert!(close(&z.column(2), &[0.0; 4]));
        assert_round_trip(&scaler, &x);

        let shifted = MinMaxScaler::params()
            .feature_range(-1.0, 1.0)
            .fit(&d)
            .unwrap();
        let z = shifted.transform(&x);
        assert!(close(&z.column(1), &[-1.0, -0.5, 0.5, 1.0]));
        assert!(close(&z.column(2), &[-1.0; 4]));
        assert_eq!(shifted.feature_range(), (-1.0, 1.0));
        assert_round_trip(&shifted, &x);
        // New data outside the training range is not clipped.
        let outside = shifted.transform(&Matrix::from_rows(&[[19.0, 10.0, 5.0]]));
        assert!(close(outside.row(0), &[3.0, 2.0, -1.0]));
    }

    #[test]
    fn max_abs_scaler_keeps_zeros() {
        let x = Matrix::from_rows(&[[1.0, -4.0, 0.0], [-2.0, 2.0, 0.0], [0.0, 1.0, 0.0]]);
        let scaler = MaxAbsScaler::params()
            .fit(&Dataset::from(x.clone()))
            .unwrap();
        assert!(close(scaler.scale(), &[2.0, 4.0, 1.0]));
        assert!(close(scaler.max_abs(), &[2.0, 4.0, 0.0]));
        let z = scaler.transform(&x);
        assert!(close(z.row(0), &[0.5, -1.0, 0.0]));
        assert!(close(z.row(2), &[0.0, 0.25, 0.0]));
        assert_round_trip(&scaler, &x);
    }

    #[test]
    fn robust_scaler_uses_median_and_iqr() {
        let x = data();
        let d = Dataset::from(x.clone());
        let scaler = RobustScaler::params().fit(&d).unwrap();
        // Column 0 sorted: 1 2 3 10 → median 2.5, q25 1.75, q75 4.75.
        assert!(close(scaler.median(), &[2.5, 2.0, 5.0]));
        assert!(close(scaler.center(), &[2.5, 2.0, 5.0]));
        assert!(close(scaler.scale(), &[3.0, 5.0, 1.0]));
        assert_round_trip(&scaler, &x);

        let wide = RobustScaler::params()
            .quantile_range(0.0, 100.0)
            .with_centering(false)
            .fit(&d)
            .unwrap();
        assert!(close(wide.scale(), &[9.0, 8.0, 1.0]));
        assert!(close(wide.center(), &[0.0; 3]));
        let off = RobustScaler::params().with_scaling(false).fit(&d).unwrap();
        assert!(close(off.scale(), &[1.0; 3]));
    }

    #[test]
    fn robust_scaler_ignores_outliers() {
        let mut rows: Vec<[f64; 1]> = (0..99).map(|i| [i as f64]).collect();
        rows.push([1e9]);
        let scaler = RobustScaler::params()
            .fit(&Dataset::from(Matrix::from_rows(&rows)))
            .unwrap();
        assert!((scaler.median()[0] - 49.5).abs() < 1e-9);
        assert!((scaler.scale()[0] - 49.5).abs() < 1e-9);
    }

    #[test]
    fn percentiles_interpolate() {
        let v = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(percentile(&v, 0.0), 1.0);
        assert_eq!(percentile(&v, 100.0), 4.0);
        assert_eq!(percentile(&v, 50.0), 2.5);
        assert_eq!(percentile(&[7.0], 25.0), 7.0);
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let empty = Dataset::from(Matrix::zeros(0, 2));
        let nan = Dataset::from(Matrix::from_rows(&[[1.0, f64::NAN]]));
        let inf = Dataset::from(Matrix::from_rows(&[[1.0, f64::INFINITY]]));
        for d in [&empty, &nan, &inf] {
            assert!(StandardScaler::params().fit(d).is_err());
            assert!(MinMaxScaler::params().fit(d).is_err());
            assert!(MaxAbsScaler::params().fit(d).is_err());
            assert!(RobustScaler::params().fit(d).is_err());
        }
        let ok = Dataset::from(Matrix::from_rows(&[[1.0]]));
        assert!(
            MinMaxScaler::params()
                .feature_range(1.0, 1.0)
                .fit(&ok)
                .is_err()
        );
        assert!(
            MinMaxScaler::params()
                .feature_range(0.0, f64::NAN)
                .fit(&ok)
                .is_err()
        );
        assert!(
            RobustScaler::params()
                .quantile_range(75.0, 25.0)
                .fit(&ok)
                .is_err()
        );
        assert!(
            RobustScaler::params()
                .quantile_range(-1.0, 50.0)
                .fit(&ok)
                .is_err()
        );
    }

    #[test]
    fn scalers_work_in_a_pipeline() {
        let x = data();
        let d = Dataset::new(x.clone(), vec![0usize, 0, 1, 1]);
        let chained = Pipeline::new(StandardScaler::params(), MinMaxScaler::params())
            .fit(&d)
            .unwrap();
        let z = chained.transform(&x);
        assert!(close(&z.column(1), &[0.0, 0.25, 0.75, 1.0]));
    }

    #[test]
    #[should_panic(expected = "fitted on 3 features")]
    fn transform_checks_the_width() {
        let scaler = StandardScaler::params()
            .fit(&Dataset::from(data()))
            .unwrap();
        scaler.transform(&Matrix::zeros(1, 2));
    }

    #[test]
    #[should_panic(expected = "fitted on 3 features")]
    fn inverse_transform_checks_the_width() {
        let scaler = RobustScaler::params().fit(&Dataset::from(data())).unwrap();
        scaler.inverse_transform(&Matrix::zeros(1, 4));
    }

    #[test]
    fn long_constant_columns_map_to_zero() {
        // The rounding error of a sum of 100 000 terms must not pass for spread.
        let x = Matrix::new(100_000, 1, vec![0.1; 100_000]);
        let scaler = StandardScaler::params()
            .fit(&Dataset::from(x.clone()))
            .unwrap();
        assert_eq!(scaler.scale(), &[1.0]);
        assert!(scaler.transform(&x).as_slice().iter().all(|&z| z == 0.0));
    }
}
