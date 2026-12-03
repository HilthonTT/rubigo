//! Encoding string labels as class indices.

use rubigo_core::{Error, Result};

/// Maps string labels to class indices `0..n_classes` (in sorted label order) and back.
///
/// Use it to turn text targets into the `usize` targets classifiers expect; the classes
/// double as target names.
///
/// ```
/// use rubigo_core::{Dataset, Matrix};
/// use rubigo_preprocessing::LabelEncoder;
///
/// let labels = ["cat", "dog", "cat", "bird"];
/// let encoder = LabelEncoder::fit(&labels)?;
/// assert_eq!(encoder.classes(), ["bird", "cat", "dog"]);
///
/// let targets = encoder.transform(&labels)?;
/// assert_eq!(targets, [1, 2, 1, 0]);
/// assert_eq!(encoder.inverse_transform(&[2, 0])?, ["dog", "bird"]);
///
/// let data = Dataset::new(Matrix::zeros(4, 1), targets).with_target_names(encoder.classes());
/// assert_eq!(data.class_name(2), "dog");
/// # Ok::<(), rubigo_core::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabelEncoder {
    classes: Vec<String>,
}

impl LabelEncoder {
    /// Learns the distinct labels.
    ///
    /// # Errors
    ///
    /// If `labels` is empty.
    pub fn fit<S: AsRef<str>>(labels: &[S]) -> Result<Self> {
        if labels.is_empty() {
            return Err(Error::EmptyDataset);
        }
        let mut classes: Vec<String> = labels.iter().map(|l| l.as_ref().to_owned()).collect();
        classes.sort_unstable();
        classes.dedup();
        Ok(Self { classes })
    }

    /// The distinct labels in sorted order; label `classes()[i]` is encoded as `i`.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    pub fn n_classes(&self) -> usize {
        self.classes.len()
    }

    /// The index of one label, or `None` if it was not seen during fitting.
    pub fn encode(&self, label: &str) -> Option<usize> {
        self.classes
            .binary_search_by(|c| c.as_str().cmp(label))
            .ok()
    }

    /// The indices of `labels`.
    ///
    /// # Errors
    ///
    /// If a label was not seen during fitting.
    pub fn transform<S: AsRef<str>>(&self, labels: &[S]) -> Result<Vec<usize>> {
        labels
            .iter()
            .map(|label| {
                let label = label.as_ref();
                self.encode(label)
                    .ok_or_else(|| Error::invalid_parameter(format!("unknown label {label:?}")))
            })
            .collect()
    }

    /// The labels of class indices.
    ///
    /// # Errors
    ///
    /// If an index is not below `n_classes`.
    pub fn inverse_transform(&self, indices: &[usize]) -> Result<Vec<&str>> {
        indices
            .iter()
            .map(|&i| {
                self.classes.get(i).map(String::as_str).ok_or_else(|| {
                    Error::invalid_parameter(format!(
                        "class index {i} out of range for {} classes",
                        self.n_classes()
                    ))
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let labels = vec!["b".to_string(), "a".into(), "c".into(), "a".into()];
        let encoder = LabelEncoder::fit(&labels).unwrap();
        assert_eq!(encoder.n_classes(), 3);
        let codes = encoder.transform(&labels).unwrap();
        assert_eq!(codes, [1, 0, 2, 0]);
        assert_eq!(
            encoder.inverse_transform(&codes).unwrap(),
            ["b", "a", "c", "a"]
        );
        assert_eq!(encoder.encode("c"), Some(2));
        assert_eq!(encoder.encode("z"), None);
    }

    #[test]
    fn errors() {
        assert!(LabelEncoder::fit::<&str>(&[]).is_err());
        let encoder = LabelEncoder::fit(&["x"]).unwrap();
        assert!(encoder.transform(&["y"]).is_err());
        assert!(encoder.inverse_transform(&[1]).is_err());
    }
}
