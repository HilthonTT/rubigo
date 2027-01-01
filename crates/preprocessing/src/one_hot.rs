//! One-hot encoding of integer category codes.

use rubigo_core::traits::assert_features;
use rubigo_core::{Dataset, Error, Fit, Matrix, ParamGuard, Result, Transformer, ensure};

/// What [`OneHotEncoder`] does with a category it did not see during fitting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Unknown {
    /// [`OneHotEncoder::try_transform`] returns an error, and
    /// [`Transformer::transform`] panics.
    #[default]
    Error,
    /// The record gets all zeros in that column's indicator block.
    Ignore,
}

/// Hyperparameters of a [`OneHotEncoder`]; build with [`OneHotEncoder::params`].
#[derive(Clone, Debug, Default)]
pub struct OneHotEncoderParams {
    columns: Option<Vec<usize>>,
    handle_unknown: Unknown,
}

impl OneHotEncoderParams {
    /// The columns to encode (default: all of them). The others pass through unchanged.
    pub fn columns(mut self, columns: impl IntoIterator<Item = usize>) -> Self {
        self.columns = Some(columns.into_iter().collect());
        self
    }

    /// What to do with unseen categories (default [`Unknown::Error`]).
    pub fn handle_unknown(mut self, handle_unknown: Unknown) -> Self {
        self.handle_unknown = handle_unknown;
        self
    }
}

impl ParamGuard for OneHotEncoderParams {
    fn check(&self) -> Result<()> {
        if let Some(columns) = &self.columns {
            let mut sorted = columns.clone();
            sorted.sort_unstable();
            ensure!(
                sorted.windows(2).all(|w| w[0] != w[1]),
                "the columns to encode contain duplicates: {columns:?}"
            );
        }
        Ok(())
    }
}

/// The integer a category code stands for, if `value` is one.
fn category_code(value: f64) -> Option<i64> {
    let in_range = value.abs() < 9.0e15; // integers are exact in f64 below 2^53
    (value.is_finite() && value.fract() == 0.0 && in_range).then_some(value as i64)
}

/// Expands columns of integer category codes into one indicator column per category.
///
/// Each encoded column is replaced, in place, by a block of 0/1 columns, one per category
/// seen during fitting, in increasing order of the code; columns that are not encoded pass
/// through unchanged at their position. Codes are `f64` values holding integers (negative
/// codes are fine); anything else in an encoded column is an error at fit time and an
/// unknown category at transform time.
///
/// ```
/// use rubigo_core::prelude::*;
/// use rubigo_preprocessing::OneHotEncoder;
///
/// // Column 0 is a category (0, 1 or 2), column 1 is numeric.
/// let x = Matrix::from_rows(&[[0.0, 1.5], [2.0, -0.5], [1.0, 3.0]]);
/// let encoder = OneHotEncoder::params().columns([0]).fit(&Dataset::from(x.clone()))?;
/// let z = encoder.transform(&x);
/// assert_eq!(z.row(1), &[0.0, 0.0, 1.0, -0.5]);
/// assert_eq!(encoder.feature_names(&["colour", "size"]), ["colour_0", "colour_1", "colour_2", "size"]);
/// # Ok::<(), rubigo_core::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct OneHotEncoder {
    /// Per input column: its sorted categories, or `None` when it passes through.
    categories: Vec<Option<Vec<i64>>>,
    handle_unknown: Unknown,
}

impl OneHotEncoder {
    /// Default hyperparameters: encode every column, error on unknown categories.
    pub fn params() -> OneHotEncoderParams {
        OneHotEncoderParams::default()
    }

    /// The sorted categories learned for input column `column`, or `None` if it is not
    /// encoded (or out of range).
    pub fn categories(&self, column: usize) -> Option<&[i64]> {
        self.categories.get(column)?.as_deref()
    }

    /// The input columns that are encoded, in increasing order.
    pub fn encoded_columns(&self) -> Vec<usize> {
        (0..self.categories.len())
            .filter(|&c| self.categories[c].is_some())
            .collect()
    }

    pub fn handle_unknown(&self) -> Unknown {
        self.handle_unknown
    }

    pub fn n_features(&self) -> usize {
        self.categories.len()
    }

    /// The number of columns [`transform`](Transformer::transform) produces.
    pub fn n_output_features(&self) -> usize {
        self.categories
            .iter()
            .map(|c| c.as_ref().map_or(1, Vec::len))
            .sum()
    }

    /// Names of the output columns: `"{name}_{category}"` for indicator columns, the input
    /// name for pass-through columns.
    ///
    /// # Panics
    ///
    /// If `input_names` does not have one name per input feature.
    pub fn feature_names<S: AsRef<str>>(&self, input_names: &[S]) -> Vec<String> {
        crate::assert_names(input_names, self.n_features());
        let mut names = Vec::with_capacity(self.n_output_features());
        for (name, categories) in input_names.iter().zip(&self.categories) {
            let name = name.as_ref();
            match categories {
                Some(categories) => names.extend(categories.iter().map(|c| format!("{name}_{c}"))),
                None => names.push(name.to_owned()),
            }
        }
        names
    }

    /// Encodes the records, returning an error for an unknown category when
    /// `handle_unknown` is [`Unknown::Error`].
    ///
    /// # Panics
    ///
    /// If `records` does not have the number of features the encoder was fitted on.
    pub fn try_transform(&self, records: &Matrix) -> Result<Matrix> {
        assert_features(records, self.n_features());
        let mut out = Matrix::zeros(records.rows(), self.n_output_features());
        for (r, row) in records.iter_rows().enumerate() {
            let target = out.row_mut(r);
            let mut offset = 0;
            for (c, (&value, categories)) in row.iter().zip(&self.categories).enumerate() {
                let Some(categories) = categories else {
                    target[offset] = value;
                    offset += 1;
                    continue;
                };
                let position =
                    category_code(value).and_then(|code| categories.binary_search(&code).ok());
                match (position, self.handle_unknown) {
                    (Some(p), _) => target[offset + p] = 1.0,
                    (None, Unknown::Ignore) => {}
                    (None, Unknown::Error) => {
                        return Err(Error::invalid_parameter(format!(
                            "unknown category {value} in column {c} of record {r}; \
                             known categories: {categories:?}"
                        )));
                    }
                }
                offset += categories.len();
            }
        }
        Ok(out)
    }
}

impl<T> Fit<T> for OneHotEncoderParams {
    type Object = OneHotEncoder;

    /// # Errors
    ///
    /// Duplicate or out-of-range columns, an empty dataset, non-finite values, or an
    /// encoded column holding a value that is not an integer.
    fn fit(&self, dataset: &Dataset<T>) -> Result<OneHotEncoder> {
        self.check()?;
        crate::validate_records(dataset)?;
        let records = dataset.records();
        let d = records.cols();
        let mut encode = vec![self.columns.is_none(); d];
        for &c in self.columns.iter().flatten() {
            if c >= d {
                return Err(Error::shape(format!(
                    "column {c} cannot be encoded: the records have {d} features"
                )));
            }
            encode[c] = true;
        }

        let mut categories = Vec::with_capacity(d);
        for (c, &encoded) in encode.iter().enumerate() {
            if !encoded {
                categories.push(None);
                continue;
            }
            let mut codes = Vec::with_capacity(records.rows());
            for row in records.iter_rows() {
                let code = category_code(row[c]).ok_or_else(|| {
                    Error::invalid_parameter(format!(
                        "column {c} holds {}, but OneHotEncoder expects integer category codes",
                        row[c]
                    ))
                })?;
                codes.push(code);
            }
            codes.sort_unstable();
            codes.dedup();
            categories.push(Some(codes));
        }
        Ok(OneHotEncoder {
            categories,
            handle_unknown: self.handle_unknown,
        })
    }
}

impl Transformer for OneHotEncoder {
    /// Encodes the records; see [`OneHotEncoder::try_transform`] for a fallible version.
    ///
    /// # Panics
    ///
    /// On an unknown category when `handle_unknown` is [`Unknown::Error`], or if `records`
    /// does not have the number of features the encoder was fitted on.
    fn transform(&self, records: &Matrix) -> Matrix {
        self.try_transform(records)
            .unwrap_or_else(|e| panic!("OneHotEncoder::transform: {e}"))
    }

    fn output_names(&self, input_names: &[String]) -> Option<Vec<String>> {
        Some(self.feature_names(input_names))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data() -> Matrix {
        Matrix::from_rows(&[
            [3.0, 0.5, -1.0],
            [1.0, 1.5, 4.0],
            [3.0, 2.5, -1.0],
            [2.0, 3.5, 4.0],
        ])
    }

    fn fit(params: OneHotEncoderParams) -> OneHotEncoder {
        params.fit(&Dataset::from(data())).unwrap()
    }

    #[test]
    fn encodes_selected_columns_in_place() {
        let encoder = fit(OneHotEncoder::params().columns([0, 2]));
        assert_eq!(encoder.categories(0), Some(&[1, 2, 3][..]));
        assert_eq!(encoder.categories(1), None);
        assert_eq!(encoder.categories(2), Some(&[-1, 4][..]));
        assert_eq!(encoder.encoded_columns(), vec![0, 2]);
        assert_eq!(encoder.n_output_features(), 6);
        let z = encoder.transform(&data());
        assert_eq!(z.row(0), &[0.0, 0.0, 1.0, 0.5, 1.0, 0.0]);
        assert_eq!(z.row(3), &[0.0, 1.0, 0.0, 3.5, 0.0, 1.0]);
        assert_eq!(
            encoder.feature_names(&["a", "b", "c"]),
            ["a_1", "a_2", "a_3", "b", "c_-1", "c_4"]
        );
    }

    #[test]
    fn every_column_by_default_and_rows_sum_to_the_column_count() {
        let x = Matrix::from_rows(&[[0.0, 1.0], [1.0, 1.0], [2.0, 0.0]]);
        let encoder = OneHotEncoder::params()
            .fit(&Dataset::from(x.clone()))
            .unwrap();
        let z = encoder.transform(&x);
        assert_eq!(z.shape(), (3, 5));
        for row in z.iter_rows() {
            assert_eq!(row.iter().sum::<f64>(), 2.0);
        }
    }

    #[test]
    fn unknown_categories() {
        let strict = fit(OneHotEncoder::params().columns([0]));
        let unseen = Matrix::from_rows(&[[7.0, 0.0, 0.0]]);
        assert!(strict.try_transform(&unseen).is_err());
        let fraction = Matrix::from_rows(&[[1.5, 0.0, 0.0]]);
        assert!(strict.try_transform(&fraction).is_err());

        let lenient = fit(OneHotEncoder::params()
            .columns([0])
            .handle_unknown(Unknown::Ignore));
        assert_eq!(lenient.handle_unknown(), Unknown::Ignore);
        let z = lenient.try_transform(&unseen).unwrap();
        assert_eq!(z.row(0), &[0.0, 0.0, 0.0, 0.0, 0.0]);
        let nan = Matrix::from_rows(&[[f64::NAN, 1.0, 2.0]]);
        assert_eq!(lenient.transform(&nan).row(0), &[0.0, 0.0, 0.0, 1.0, 2.0]);
    }

    #[test]
    #[should_panic(expected = "unknown category 7")]
    fn transform_panics_on_unknown_categories() {
        fit(OneHotEncoder::params().columns([0])).transform(&Matrix::from_rows(&[[7.0, 0.0, 0.0]]));
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let d = Dataset::from(data());
        assert!(OneHotEncoder::params().columns([0, 0]).fit(&d).is_err());
        assert!(matches!(
            OneHotEncoder::params().columns([3]).fit(&d),
            Err(Error::Shape(_))
        ));
        // Column 1 holds non-integers.
        assert!(OneHotEncoder::params().fit(&d).is_err());
        assert!(
            OneHotEncoder::params()
                .fit(&Dataset::from(Matrix::zeros(0, 1)))
                .is_err()
        );
        let nan = Dataset::from(Matrix::from_rows(&[[f64::NAN]]));
        assert!(OneHotEncoder::params().fit(&nan).is_err());
    }

    #[test]
    fn single_sample_single_category() {
        let x = Matrix::from_rows(&[[5.0]]);
        let encoder = OneHotEncoder::params()
            .fit(&Dataset::from(x.clone()))
            .unwrap();
        assert_eq!(encoder.transform(&x), Matrix::from_rows(&[[1.0]]));
    }

    #[test]
    #[should_panic(expected = "fitted on 3 features")]
    fn transform_checks_the_width() {
        fit(OneHotEncoder::params().columns([0])).transform(&Matrix::zeros(1, 2));
    }

    #[test]
    #[should_panic(expected = "expected 3 input feature names")]
    fn feature_names_checks_the_length() {
        fit(OneHotEncoder::params().columns([0])).feature_names(&["a"]);
    }

    #[test]
    fn transformed_datasets_get_the_encoded_names() {
        let data = Dataset::from(Matrix::from_rows(&[[3.0, 0.5], [1.0, 1.5]]))
            .with_feature_names(["colour", "size"]);
        let encoder = OneHotEncoder::params().columns([0]).fit(&data).unwrap();
        assert_eq!(
            encoder.transform_dataset(&data).feature_names(),
            ["colour_1", "colour_3", "size"]
        );
    }
}
