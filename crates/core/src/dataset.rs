//! Records (a [`Matrix`], one row per sample) paired with targets.

use crate::error::{Error, Result};
use crate::matrix::Matrix;
use crate::rng::Rng;

/// A table of records with one target per record.
///
/// * classification: `Dataset<usize>` (class indices `0..n_classes`)
/// * regression: `Dataset<f64>`
/// * unsupervised learning: `Dataset<()>`, made with `Dataset::from(matrix)`
#[derive(Clone, Debug, PartialEq)]
pub struct Dataset<T = ()> {
    records: Matrix,
    targets: Vec<T>,
    feature_names: Vec<String>,
    target_names: Vec<String>,
}

impl<T> Dataset<T> {
    /// # Panics
    ///
    /// If there is not exactly one target per record; see [`Dataset::try_new`].
    pub fn new(records: Matrix, targets: Vec<T>) -> Self {
        match Self::try_new(records, targets) {
            Ok(d) => d,
            Err(e) => panic!("{e}"),
        }
    }

    pub fn try_new(records: Matrix, targets: Vec<T>) -> Result<Self> {
        if records.rows() != targets.len() {
            return Err(Error::shape(format!(
                "{} records but {} targets",
                records.rows(),
                targets.len()
            )));
        }
        Ok(Self {
            records,
            targets,
            feature_names: Vec::new(),
            target_names: Vec::new(),
        })
    }

    pub fn with_feature_names<S: Into<String>>(
        mut self,
        names: impl IntoIterator<Item = S>,
    ) -> Self {
        self.feature_names = names.into_iter().map(Into::into).collect();
        self
    }

    /// Names of the classes (for classification) or of the target (for regression).
    pub fn with_target_names<S: Into<String>>(
        mut self,
        names: impl IntoIterator<Item = S>,
    ) -> Self {
        self.target_names = names.into_iter().map(Into::into).collect();
        self
    }

    pub fn records(&self) -> &Matrix {
        &self.records
    }

    pub fn targets(&self) -> &[T] {
        &self.targets
    }

    pub fn into_parts(self) -> (Matrix, Vec<T>) {
        (self.records, self.targets)
    }

    /// The feature names, or `x0, x1, …` when none were given.
    pub fn feature_names(&self) -> Vec<String> {
        if self.feature_names.len() == self.nfeatures() {
            self.feature_names.clone()
        } else {
            (0..self.nfeatures()).map(|i| format!("x{i}")).collect()
        }
    }

    pub fn target_names(&self) -> &[String] {
        &self.target_names
    }

    pub fn nsamples(&self) -> usize {
        self.records.rows()
    }

    pub fn nfeatures(&self) -> usize {
        self.records.cols()
    }

    pub fn is_empty(&self) -> bool {
        self.nsamples() == 0
    }

    /// Iterates over `(record, target)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (&[f64], &T)> + '_ {
        self.records.iter_rows().zip(&self.targets)
    }

    /// Replaces the records, keeping targets and names (e.g. after a transform).
    ///
    /// # Panics
    ///
    /// If the number of rows changes.
    pub fn with_records(self, records: Matrix) -> Self {
        assert_eq!(
            records.rows(),
            self.nsamples(),
            "with_records cannot change the number of rows"
        );
        let feature_names = if records.cols() == self.nfeatures() {
            self.feature_names
        } else {
            Vec::new()
        };
        Self {
            records,
            feature_names,
            ..self
        }
    }

    pub fn map_targets<U>(self, f: impl FnMut(&T) -> U) -> Dataset<U> {
        Dataset {
            targets: self.targets.iter().map(f).collect(),
            records: self.records,
            feature_names: self.feature_names,
            target_names: self.target_names,
        }
    }

    /// Returns an error unless the dataset has at least `min` records.
    pub fn ensure_samples(&self, min: usize) -> Result<()> {
        match self.nsamples() {
            0 => Err(Error::EmptyDataset),
            n if n < min => Err(Error::shape(format!(
                "need at least {min} records, got {n}"
            ))),
            _ => Ok(()),
        }
    }

    /// Returns an error unless `records` has as many columns as this dataset.
    pub fn ensure_same_features(&self, records: &Matrix) -> Result<()> {
        if records.cols() != self.nfeatures() {
            return Err(Error::shape(format!(
                "expected {} features, got {}",
                self.nfeatures(),
                records.cols()
            )));
        }
        Ok(())
    }
}

impl<T: Clone> Dataset<T> {
    pub fn select(&self, indices: &[usize]) -> Self {
        Self {
            records: self.records.select_rows(indices),
            targets: indices.iter().map(|&i| self.targets[i].clone()).collect(),
            feature_names: self.feature_names.clone(),
            target_names: self.target_names.clone(),
        }
    }

    /// The records in a random order.
    pub fn shuffle(&self, rng: &mut Rng) -> Self {
        let mut order: Vec<usize> = (0..self.nsamples()).collect();
        rng.shuffle(&mut order);
        self.select(&order)
    }

    /// Splits into the first `ratio` of the records and the rest, without shuffling.
    pub fn split(&self, ratio: f64) -> (Self, Self) {
        let n = self.nsamples();
        let cut = ((n as f64) * ratio.clamp(0.0, 1.0)).round() as usize;
        let first: Vec<usize> = (0..cut).collect();
        let second: Vec<usize> = (cut..n).collect();
        (self.select(&first), self.select(&second))
    }

    /// Shuffles, then holds out `test_ratio` of the records: returns `(train, test)`.
    pub fn train_test_split(&self, test_ratio: f64, rng: &mut Rng) -> (Self, Self) {
        self.shuffle(rng).split(1.0 - test_ratio)
    }

    /// `k` (train, validation) pairs; every record is in exactly one validation fold.
    /// Records are not shuffled: call [`Dataset::shuffle`] first if they are ordered.
    ///
    /// # Panics
    ///
    /// If `k < 2` or `k` is larger than the number of records.
    pub fn fold(&self, k: usize) -> Vec<(Self, Self)> {
        let n = self.nsamples();
        assert!(k >= 2 && k <= n, "k-fold needs 2 ≤ k ≤ {n}, got {k}");
        (0..k)
            .map(|f| {
                let (start, end) = (f * n / k, (f + 1) * n / k);
                let train: Vec<usize> = (0..start).chain(end..n).collect();
                let valid: Vec<usize> = (start..end).collect();
                (self.select(&train), self.select(&valid))
            })
            .collect()
    }

    /// Bootstrap sample: `n` records drawn with replacement.
    pub fn bootstrap(&self, n: usize, rng: &mut Rng) -> Self {
        let len = self.nsamples();
        // Nothing to draw from: an empty dataset gives an empty sample, not a `% 0` panic.
        let n = if len == 0 { 0 } else { n };
        let indices: Vec<usize> = (0..n).map(|_| rng.below(len)).collect();
        self.select(&indices)
    }
}

impl Dataset<usize> {
    /// Number of classes: the number of target names, or the largest label + 1.
    pub fn n_classes(&self) -> usize {
        let from_labels = self.targets.iter().max().map_or(0, |m| m + 1);
        from_labels.max(self.target_names.len())
    }

    /// How many records each class has.
    pub fn class_counts(&self) -> Vec<usize> {
        let mut counts = vec![0; self.n_classes()];
        for &t in &self.targets {
            counts[t] += 1;
        }
        counts
    }

    /// The name of class `c`, or its number when there are no names.
    pub fn class_name(&self, c: usize) -> String {
        self.target_names
            .get(c)
            .cloned()
            .unwrap_or_else(|| c.to_string())
    }

    /// Like [`Dataset::fold`], but every fold has (almost) the same share of each class as
    /// the whole dataset: the counts of a class differ by at most one between folds. The
    /// records may therefore be sorted by class.
    ///
    /// # Panics
    ///
    /// If `k < 2` or `k` is larger than the number of records.
    pub fn stratified_fold(&self, k: usize) -> Vec<(Self, Self)> {
        let n = self.nsamples();
        assert!(k >= 2 && k <= n, "k-fold needs 2 ≤ k ≤ {n}, got {k}");
        // Deal the records out class by class, like cards. Going on with the next fold at
        // each new class also keeps the fold sizes within one of each other.
        let mut by_class: Vec<usize> = (0..n).collect();
        by_class.sort_by_key(|&i| self.targets[i]);
        let mut fold_of = vec![0; n];
        for (position, &i) in by_class.iter().enumerate() {
            fold_of[i] = position % k;
        }
        (0..k)
            .map(|f| {
                let (valid, train): (Vec<usize>, Vec<usize>) =
                    (0..n).partition(|&i| fold_of[i] == f);
                (self.select(&train), self.select(&valid))
            })
            .collect()
    }

    /// Like [`Dataset::train_test_split`], but keeps each class's share the same in both parts.
    pub fn stratified_split(&self, test_ratio: f64, rng: &mut Rng) -> (Self, Self) {
        let mut train = Vec::new();
        let mut test = Vec::new();
        for class in 0..self.n_classes() {
            let mut members: Vec<usize> = (0..self.nsamples())
                .filter(|&i| self.targets[i] == class)
                .collect();
            rng.shuffle(&mut members);
            let cut = ((members.len() as f64) * test_ratio.clamp(0.0, 1.0)).round() as usize;
            test.extend_from_slice(&members[..cut]);
            train.extend_from_slice(&members[cut..]);
        }
        rng.shuffle(&mut train);
        rng.shuffle(&mut test);
        (self.select(&train), self.select(&test))
    }
}

impl From<Matrix> for Dataset<()> {
    fn from(records: Matrix) -> Self {
        let n = records.rows();
        Dataset::new(records, vec![(); n])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy() -> Dataset<usize> {
        let x = Matrix::from_fn(10, 2, |r, c| (r * 2 + c) as f64);
        Dataset::new(x, (0..10).map(|i| i % 2).collect())
    }

    #[test]
    fn bootstrap_of_an_empty_dataset_is_empty() {
        let empty = Dataset::new(Matrix::zeros(0, 2), Vec::<usize>::new());
        let sample = empty.bootstrap(5, &mut Rng::new(1));
        assert_eq!(sample.nsamples(), 0);
    }

    #[test]
    fn folds_cover_every_record_once() {
        let d = toy();
        let folds = d.fold(3);
        assert_eq!(folds.len(), 3);
        let total: usize = folds.iter().map(|(_, v)| v.nsamples()).sum();
        assert_eq!(total, 10);
        for (t, v) in &folds {
            assert_eq!(t.nsamples() + v.nsamples(), 10);
        }
    }

    #[test]
    fn split_and_stratify() {
        let d = toy();
        let (a, b) = d.split(0.8);
        assert_eq!((a.nsamples(), b.nsamples()), (8, 2));
        let (train, test) = d.stratified_split(0.4, &mut Rng::new(1));
        assert_eq!(test.class_counts(), vec![2, 2]);
        assert_eq!(train.class_counts(), vec![3, 3]);
    }

    #[test]
    fn mismatched_targets_are_an_error() {
        assert!(Dataset::try_new(Matrix::zeros(3, 1), vec![0usize; 2]).is_err());
    }

    #[test]
    fn default_feature_names() {
        assert_eq!(toy().feature_names(), vec!["x0", "x1"]);
        let named = toy().with_feature_names(["a", "b"]);
        assert_eq!(named.feature_names(), vec!["a", "b"]);
    }

    #[test]
    fn stratified_folds_share_out_every_class() {
        // Sorted by class: 7 of class 0, 5 of class 1, 3 of class 2.
        let targets: Vec<usize> = [vec![0; 7], vec![1; 5], vec![2; 3]].concat();
        let data = Dataset::new(Matrix::from_fn(15, 1, |r, _| r as f64), targets);
        let folds = data.stratified_fold(3);
        let mut seen = Vec::new();
        for (train, valid) in &folds {
            assert_eq!((train.nsamples(), valid.nsamples()), (10, 5));
            let counts = valid.class_counts();
            assert!((2..=3).contains(&counts[0]), "{counts:?}");
            assert!((1..=2).contains(&counts[1]), "{counts:?}");
            assert_eq!(counts[2], 1);
            seen.extend(valid.records().as_slice().iter().map(|&v| v as usize));
        }
        seen.sort_unstable();
        assert_eq!(seen, (0..15).collect::<Vec<_>>());
    }
}
