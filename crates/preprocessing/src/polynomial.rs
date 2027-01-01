//! Polynomial and interaction features.

use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Fit, Matrix, ParamGuard, Result, Transformer, ensure};

/// Hyperparameters of [`PolynomialFeatures`]; build with [`PolynomialFeatures::params`].
#[derive(Clone, Debug)]
pub struct PolynomialFeaturesParams {
    degree: usize,
    interaction_only: bool,
    include_bias: bool,
}

impl Default for PolynomialFeaturesParams {
    fn default() -> Self {
        Self {
            degree: 2,
            interaction_only: false,
            include_bias: true,
        }
    }
}

impl PolynomialFeaturesParams {
    /// The highest total degree of a term (default 2, at least 1).
    pub fn degree(mut self, degree: usize) -> Self {
        self.degree = degree;
        self
    }

    /// Only products of distinct features, no powers like `a²` (default `false`).
    pub fn interaction_only(mut self, interaction_only: bool) -> Self {
        self.interaction_only = interaction_only;
        self
    }

    /// Whether to start with a constant column of ones (default `true`).
    pub fn include_bias(mut self, include_bias: bool) -> Self {
        self.include_bias = include_bias;
        self
    }
}

impl ParamGuard for PolynomialFeaturesParams {
    fn check(&self) -> Result<()> {
        ensure!(self.degree >= 1, "degree must be at least 1");
        Ok(())
    }
}

/// Every product of input features up to a total degree.
///
/// The output columns are in scikit-learn's order: the bias, then the terms of degree 1,
/// 2, … and, within a degree, the index combinations in lexicographic order. For inputs
/// `[a, b]` and degree 2 that is `1, a, b, a², a·b, b²`.
///
/// ```
/// use rubigo_core::prelude::*;
/// use rubigo_preprocessing::PolynomialFeatures;
///
/// let x = Matrix::from_rows(&[[2.0, 3.0]]);
/// let poly = PolynomialFeatures::params().fit(&Dataset::from(x.clone()))?;
/// assert_eq!(poly.transform(&x).row(0), &[1.0, 2.0, 3.0, 4.0, 6.0, 9.0]);
/// assert_eq!(poly.feature_names(&["a", "b"]), ["1", "a", "b", "a^2", "a b", "b^2"]);
/// # Ok::<(), rubigo_core::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct PolynomialFeatures {
    n_features: usize,
    /// The input indices multiplied together for each output column (empty: the bias).
    terms: Vec<Vec<usize>>,
}

impl PolynomialFeatures {
    /// Default hyperparameters: degree 2, with powers and the bias column.
    pub fn params() -> PolynomialFeaturesParams {
        PolynomialFeaturesParams::default()
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    pub fn n_output_features(&self) -> usize {
        self.terms.len()
    }

    /// The exponent of every input feature in every output column
    /// (`n_output_features` rows of `n_features` exponents).
    pub fn powers(&self) -> Vec<Vec<u32>> {
        self.terms
            .iter()
            .map(|term| {
                let mut exponents = vec![0; self.n_features];
                term.iter().for_each(|&i| exponents[i] += 1);
                exponents
            })
            .collect()
    }

    /// Names of the output columns, e.g. `"1"`, `"a"`, `"a^2"`, `"a b"`.
    ///
    /// # Panics
    ///
    /// If `input_names` does not have one name per input feature.
    pub fn feature_names<S: AsRef<str>>(&self, input_names: &[S]) -> Vec<String> {
        crate::assert_names(input_names, self.n_features);
        self.powers()
            .iter()
            .map(|exponents| {
                let factors: Vec<String> = exponents
                    .iter()
                    .enumerate()
                    .filter(|&(_, &e)| e > 0)
                    .map(|(i, &e)| match e {
                        1 => input_names[i].as_ref().to_owned(),
                        _ => format!("{}^{e}", input_names[i].as_ref()),
                    })
                    .collect();
                if factors.is_empty() {
                    "1".to_owned()
                } else {
                    factors.join(" ")
                }
            })
            .collect()
    }
}

/// Appends to `out` every non-decreasing (or, with `distinct`, increasing) sequence of
/// `length` indices from `start..n` extending `prefix`, in lexicographic order.
fn combinations(
    n: usize,
    length: usize,
    distinct: bool,
    start: usize,
    prefix: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
) {
    if prefix.len() == length {
        out.push(prefix.clone());
        return;
    }
    for i in start..n {
        prefix.push(i);
        let next = if distinct { i + 1 } else { i };
        combinations(n, length, distinct, next, prefix, out);
        prefix.pop();
    }
}

impl<T> Fit<T> for PolynomialFeaturesParams {
    type Object = PolynomialFeatures;

    /// # Errors
    ///
    /// A degree of 0, an empty dataset or non-finite values.
    fn fit(&self, dataset: &Dataset<T>) -> Result<PolynomialFeatures> {
        self.check()?;
        crate::validate_records(dataset)?;
        let n = dataset.nfeatures();
        let mut terms = Vec::new();
        let first = if self.include_bias { 0 } else { 1 };
        for length in first..=self.degree {
            combinations(
                n,
                length,
                self.interaction_only,
                0,
                &mut Vec::new(),
                &mut terms,
            );
        }
        Ok(PolynomialFeatures {
            n_features: n,
            terms,
        })
    }
}

impl Transformer for PolynomialFeatures {
    /// # Panics
    ///
    /// If `records` does not have the number of features the transformer was fitted on.
    fn transform(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.n_features);
        let mut out = Matrix::zeros(records.rows(), self.terms.len());
        for (r, row) in records.iter_rows().enumerate() {
            for (value, term) in out.row_mut(r).iter_mut().zip(&self.terms) {
                *value = term.iter().map(|&i| row[i]).product();
            }
        }
        out
    }

    fn output_names(&self, input_names: &[String]) -> Option<Vec<String>> {
        Some(self.feature_names(input_names))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fit(params: PolynomialFeaturesParams, n_features: usize) -> PolynomialFeatures {
        params
            .fit(&Dataset::from(Matrix::zeros(1, n_features)))
            .unwrap()
    }

    #[test]
    fn sklearn_column_order() {
        let poly = fit(PolynomialFeatures::params().degree(3), 2);
        assert_eq!(
            poly.feature_names(&["a", "b"]),
            [
                "1", "a", "b", "a^2", "a b", "b^2", "a^3", "a^2 b", "a b^2", "b^3"
            ]
        );
        let x = Matrix::from_rows(&[[2.0, -1.0]]);
        assert_eq!(
            poly.transform(&x).row(0),
            &[1.0, 2.0, -1.0, 4.0, -2.0, 1.0, 8.0, -4.0, 2.0, -1.0]
        );
        assert_eq!(poly.powers()[7], vec![2, 1]);
    }

    #[test]
    fn interaction_only_without_bias() {
        let poly = fit(
            PolynomialFeatures::params()
                .degree(3)
                .interaction_only(true)
                .include_bias(false),
            3,
        );
        assert_eq!(
            poly.feature_names(&["a", "b", "c"]),
            ["a", "b", "c", "a b", "a c", "b c", "a b c"]
        );
        let x = Matrix::from_rows(&[[2.0, 3.0, 5.0]]);
        assert_eq!(
            poly.transform(&x).row(0),
            &[2.0, 3.0, 5.0, 6.0, 10.0, 15.0, 30.0]
        );
    }

    #[test]
    fn output_size_is_the_binomial_coefficient() {
        // C(n + d, d) terms with the bias.
        for (n, d, expected) in [(1, 4, 5), (3, 2, 10), (4, 3, 35), (5, 1, 6)] {
            let poly = fit(PolynomialFeatures::params().degree(d), n);
            assert_eq!(poly.n_output_features(), expected, "n = {n}, d = {d}");
        }
    }

    #[test]
    fn degree_one_is_identity_plus_bias() {
        let x = Matrix::from_rows(&[[1.5, -2.0], [0.0, 4.0]]);
        let poly = PolynomialFeatures::params()
            .degree(1)
            .include_bias(false)
            .fit(&Dataset::from(x.clone()))
            .unwrap();
        assert_eq!(poly.transform(&x), x);
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let d = Dataset::from(Matrix::zeros(2, 2));
        assert!(PolynomialFeatures::params().degree(0).fit(&d).is_err());
        assert!(
            PolynomialFeatures::params()
                .fit(&Dataset::from(Matrix::zeros(0, 2)))
                .is_err()
        );
    }

    #[test]
    #[should_panic(expected = "fitted on 2 features")]
    fn transform_checks_the_width() {
        fit(PolynomialFeatures::params(), 2).transform(&Matrix::zeros(1, 3));
    }
}
