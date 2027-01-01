//! Metrics for classification, regression and clustering.

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfusionMatrix {
    classes: usize,
    counts: Vec<usize>,
}

impl ConfusionMatrix {
    pub fn new(classes: usize) -> Self {
        Self {
            classes,
            counts: vec![0; classes * classes],
        }
    }

    /// Builds the matrix from paired labels; `classes` is at least the largest label + 1.
    ///
    /// # Panics
    ///
    /// If the slices have different lengths.
    pub fn from_predictions(actual: &[usize], predicted: &[usize]) -> Self {
        assert_eq!(
            actual.len(),
            predicted.len(),
            "one prediction per label is needed"
        );
        let classes = actual.iter().chain(predicted).max().map_or(0, |m| m + 1);
        let mut cm = Self::new(classes);
        for (&a, &p) in actual.iter().zip(predicted) {
            cm.record(a, p);
        }
        cm
    }

    pub fn classes(&self) -> usize {
        self.classes
    }

    pub fn record(&mut self, actual: usize, predicted: usize) {
        self.counts[actual * self.classes + predicted] += 1;
    }

    pub fn merge(&mut self, other: &ConfusionMatrix) {
        assert_eq!(self.classes, other.classes);
        for (a, b) in self.counts.iter_mut().zip(&other.counts) {
            *a += b;
        }
    }

    pub fn count(&self, actual: usize, predicted: usize) -> usize {
        self.counts[actual * self.classes + predicted]
    }

    pub fn total(&self) -> usize {
        self.counts.iter().sum()
    }

    pub fn correct(&self) -> usize {
        (0..self.classes).map(|c| self.count(c, c)).sum()
    }

    pub fn accuracy(&self) -> f64 {
        ratio(self.correct(), self.total())
    }

    pub fn recall(&self, class: usize) -> f64 {
        ratio(
            self.count(class, class),
            (0..self.classes).map(|p| self.count(class, p)).sum(),
        )
    }

    pub fn precision(&self, class: usize) -> f64 {
        ratio(
            self.count(class, class),
            (0..self.classes).map(|a| self.count(a, class)).sum(),
        )
    }

    /// Harmonic mean of precision and recall for `class` (0 when both are 0).
    pub fn f1_score(&self, class: usize) -> f64 {
        let (p, r) = (self.precision(class), self.recall(class));
        if p + r == 0.0 {
            0.0
        } else {
            2.0 * p * r / (p + r)
        }
    }

    /// Unweighted mean of the per-class precisions.
    pub fn macro_precision(&self) -> f64 {
        self.macro_average(Self::precision)
    }

    /// Unweighted mean of the per-class recalls ("balanced accuracy").
    pub fn macro_recall(&self) -> f64 {
        self.macro_average(Self::recall)
    }

    /// Unweighted mean of the per-class F1 scores. Unlike accuracy, every class counts
    /// equally, so a model cannot score well by ignoring a rare class.
    pub fn macro_f1(&self) -> f64 {
        self.macro_average(Self::f1_score)
    }

    /// Matthews correlation coefficient, generalised to several classes (Gorodkin, 2004).
    /// 1 is a perfect prediction, 0 no better than chance, −1 total disagreement.
    pub fn mcc(&self) -> f64 {
        let n = self.classes;
        let total = self.total() as f64;
        let correct = self.correct() as f64;
        let actual: Vec<f64> = (0..n)
            .map(|a| (0..n).map(|p| self.count(a, p)).sum::<usize>() as f64)
            .collect();
        let predicted: Vec<f64> = (0..n)
            .map(|p| (0..n).map(|a| self.count(a, p)).sum::<usize>() as f64)
            .collect();
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
        let numerator = correct * total - dot(&actual, &predicted);
        let denominator = ((total * total - dot(&predicted, &predicted))
            * (total * total - dot(&actual, &actual)))
        .sqrt();
        if denominator == 0.0 {
            0.0
        } else {
            numerator / denominator
        }
    }

    /// Averages over the classes that occur as a label or a prediction. A class with
    /// neither (a gap in the label numbers) has no score, which is not a score of 0.
    fn macro_average(&self, metric: fn(&Self, usize) -> f64) -> f64 {
        let occurs =
            |c: usize| (0..self.classes).any(|o| self.count(c, o) > 0 || self.count(o, c) > 0);
        let scores: Vec<f64> = (0..self.classes)
            .filter(|&c| occurs(c))
            .map(|c| metric(self, c))
            .collect();
        mean(scores.iter().copied(), scores.len())
    }

    pub fn render(&self, labels: &[String]) -> String {
        let name = |i: usize| labels.get(i).map_or_else(|| i.to_string(), |s| s.clone());
        let longest = (0..self.classes)
            .map(|i| name(i).chars().count())
            .max()
            .unwrap_or(0);
        // Wide enough that long class names do not run together.
        let (first, width) = (20.max(longest + 2), 8.max(longest + 2));
        let percent = width - 1;
        let mut out = format!("{:<first$}", "actual \\ predicted");
        for p in 0..self.classes {
            out += &format!("{:>width$}", name(p));
        }
        out += &format!("{:>10}\n", "recall");
        for a in 0..self.classes {
            out += &format!("{:<first$}", name(a));
            for p in 0..self.classes {
                out += &format!("{:>width$}", self.count(a, p));
            }
            out += &format!("{:>9.1}%\n", self.recall(a) * 100.0);
        }
        out += &format!("{:<first$}", "precision");
        for p in 0..self.classes {
            out += &format!("{:>percent$.1}%", self.precision(p) * 100.0);
        }
        out += &format!("\n{:<first$}", "f1");
        for c in 0..self.classes {
            out += &format!("{:>percent$.1}%", self.f1_score(c) * 100.0);
        }
        out += &format!(
            "\n\naccuracy: {:.2}% ({} / {})\n",
            self.accuracy() * 100.0,
            self.correct(),
            self.total()
        );
        out += &format!(
            "macro f1: {:.2}%   balanced accuracy: {:.2}%   mcc: {:.3}\n",
            self.macro_f1() * 100.0,
            self.macro_recall() * 100.0,
            self.mcc()
        );
        out
    }
}

fn ratio(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

// ---------------------------------------------------------------- classification

/// Share of predictions equal to the labels.
pub fn accuracy(actual: &[usize], predicted: &[usize]) -> f64 {
    assert_eq!(
        actual.len(),
        predicted.len(),
        "one prediction per label is needed"
    );
    ratio(
        actual.iter().zip(predicted).filter(|(a, p)| a == p).count(),
        actual.len(),
    )
}

/// Mean negative log-likelihood of the true classes; `probabilities` has one row per
/// record and one column per class. Probabilities are clipped to `[1e-15, 1]`. A label
/// without a column, a class the model never saw in training, has probability 0.
pub fn log_loss(actual: &[usize], probabilities: &crate::Matrix) -> f64 {
    assert_eq!(
        actual.len(),
        probabilities.rows(),
        "one probability row per label is needed"
    );
    if actual.is_empty() {
        return 0.0;
    }
    let total: f64 = actual
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let p = probabilities.row(i).get(c).copied().unwrap_or(0.0);
            -p.clamp(1e-15, 1.0).ln()
        })
        .sum();
    total / actual.len() as f64
}

/// Area under the ROC curve for a binary problem: the probability that a random
/// positive (label 1) scores higher than a random negative (ties count half).
pub fn roc_auc(actual: &[usize], scores: &[f64]) -> f64 {
    assert_eq!(actual.len(), scores.len(), "one score per label is needed");
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    // Mann–Whitney U with average ranks for ties.
    let mut ranks = vec![0.0; scores.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j + 1 < order.len() && scores[order[j + 1]] == scores[order[i]] {
            j += 1;
        }
        let rank = (i + j) as f64 / 2.0 + 1.0;
        for &k in &order[i..=j] {
            ranks[k] = rank;
        }
        i = j + 1;
    }
    let positives = actual.iter().filter(|&&a| a == 1).count() as f64;
    let negatives = actual.len() as f64 - positives;
    if positives == 0.0 || negatives == 0.0 {
        return 0.5;
    }
    let rank_sum: f64 = actual
        .iter()
        .zip(&ranks)
        .filter(|(a, _)| **a == 1)
        .map(|(_, r)| r)
        .sum();
    (rank_sum - positives * (positives + 1.0) / 2.0) / (positives * negatives)
}

// ---------------------------------------------------------------- regression

fn check_pair(actual: &[f64], predicted: &[f64]) {
    assert_eq!(
        actual.len(),
        predicted.len(),
        "one prediction per target is needed"
    );
}

pub fn mean_squared_error(actual: &[f64], predicted: &[f64]) -> f64 {
    check_pair(actual, predicted);
    mean(
        actual.iter().zip(predicted).map(|(a, p)| (a - p) * (a - p)),
        actual.len(),
    )
}

pub fn root_mean_squared_error(actual: &[f64], predicted: &[f64]) -> f64 {
    mean_squared_error(actual, predicted).sqrt()
}

pub fn mean_absolute_error(actual: &[f64], predicted: &[f64]) -> f64 {
    check_pair(actual, predicted);
    mean(
        actual.iter().zip(predicted).map(|(a, p)| (a - p).abs()),
        actual.len(),
    )
}

/// Coefficient of determination: 1 is perfect, 0 is no better than predicting the mean.
pub fn r2_score(actual: &[f64], predicted: &[f64]) -> f64 {
    check_pair(actual, predicted);
    let m = mean(actual.iter().copied(), actual.len());
    let total: f64 = actual.iter().map(|a| (a - m) * (a - m)).sum();
    let residual: f64 = actual
        .iter()
        .zip(predicted)
        .map(|(a, p)| (a - p) * (a - p))
        .sum();
    // The mean of equal targets can be off by a rounding error, which must not count as spread.
    if total == 0.0 || actual.windows(2).all(|w| w[0] == w[1]) {
        if residual == 0.0 { 1.0 } else { 0.0 }
    } else {
        1.0 - residual / total
    }
}

fn mean(values: impl Iterator<Item = f64>, n: usize) -> f64 {
    if n == 0 {
        0.0
    } else {
        values.sum::<f64>() / n as f64
    }
}

// ---------------------------------------------------------------- clustering

/// Mean silhouette coefficient (−1 … 1; higher means tighter, better separated clusters).
/// Records labelled `None` (noise) are ignored. Uses Euclidean distance, O(n²).
pub fn silhouette_score(records: &crate::Matrix, labels: &[Option<usize>]) -> f64 {
    assert_eq!(
        records.rows(),
        labels.len(),
        "one label per record is needed"
    );
    let clusters = labels.iter().flatten().max().map_or(0, |m| m + 1);
    if clusters < 2 {
        return 0.0;
    }
    let mut total = 0.0;
    let mut counted = 0;
    for (i, label) in labels.iter().enumerate() {
        let Some(own) = *label else { continue };
        let mut sums = vec![0.0; clusters];
        let mut counts = vec![0usize; clusters];
        for (j, other) in labels.iter().enumerate() {
            if let (Some(c), true) = (*other, i != j) {
                sums[c] += crate::matrix::squared_euclidean(records.row(i), records.row(j)).sqrt();
                counts[c] += 1;
            }
        }
        if counts[own] == 0 {
            counted += 1; // a singleton cluster scores 0
            continue;
        }
        let a = sums[own] / counts[own] as f64;
        let b = (0..clusters)
            .filter(|&c| c != own && counts[c] > 0)
            .map(|c| sums[c] / counts[c] as f64)
            .fold(f64::INFINITY, f64::min);
        // a = b = 0 (the record coincides with every other one) scores 0, not 0/0.
        if b.is_finite() && a.max(b) > 0.0 {
            total += (b - a) / a.max(b);
        }
        counted += 1;
    }
    if counted == 0 {
        0.0
    } else {
        total / counted as f64
    }
}

/// Adjusted Rand index between two labellings (1: identical up to renaming, ≈0: random).
pub fn adjusted_rand_index(a: &[usize], b: &[usize]) -> f64 {
    assert_eq!(a.len(), b.len(), "both labellings need the same length");
    let n = a.len();
    let ka = a.iter().max().map_or(0, |m| m + 1);
    let kb = b.iter().max().map_or(0, |m| m + 1);
    let mut table = vec![0usize; ka * kb];
    for (&x, &y) in a.iter().zip(b) {
        table[x * kb + y] += 1;
    }
    let pairs = |m: usize| (m * m.saturating_sub(1)) as f64 / 2.0;
    let index: f64 = table.iter().map(|&m| pairs(m)).sum();
    let rows: f64 = (0..ka)
        .map(|i| pairs((0..kb).map(|j| table[i * kb + j]).sum()))
        .sum();
    let cols: f64 = (0..kb)
        .map(|j| pairs((0..ka).map(|i| table[i * kb + j]).sum()))
        .sum();
    let expected = rows * cols / pairs(n).max(1.0);
    let max = (rows + cols) / 2.0;
    if max == expected {
        1.0
    } else {
        (index - expected) / (max - expected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_accuracy_precision_recall() {
        let mut cm = ConfusionMatrix::new(2);
        cm.record(0, 0);
        cm.record(0, 0);
        cm.record(0, 1);
        cm.record(1, 1);
        assert_eq!(cm.accuracy(), 0.75);
        assert!((cm.recall(0) - 2.0 / 3.0).abs() < 1e-6);
        assert_eq!(cm.precision(1), 0.5);

        let mut other = ConfusionMatrix::new(2);
        other.record(1, 0);
        cm.merge(&other);
        assert_eq!(cm.total(), 5);
        assert!(
            cm.render(&["a".into(), "b".into()])
                .contains("accuracy: 60.00%")
        );
    }

    #[test]
    fn computes_f1_and_macro_averages() {
        let mut cm = ConfusionMatrix::new(2);
        for (actual, predicted, times) in [(0, 0, 2), (0, 1, 1), (1, 1, 1)] {
            for _ in 0..times {
                cm.record(actual, predicted);
            }
        }
        // class 0: precision 1, recall 2/3; class 1: precision 1/2, recall 1.
        assert!((cm.f1_score(0) - 0.8).abs() < 1e-6);
        assert!((cm.f1_score(1) - 2.0 / 3.0).abs() < 1e-6);
        assert!((cm.macro_f1() - (0.8 + 2.0 / 3.0) / 2.0).abs() < 1e-6);
        assert!((cm.macro_recall() - (2.0 / 3.0 + 1.0) / 2.0).abs() < 1e-6);
        assert!((cm.macro_precision() - 0.75).abs() < 1e-6);
        let empty = ConfusionMatrix::new(3);
        assert_eq!(
            (empty.f1_score(0), empty.macro_f1(), empty.mcc()),
            (0.0, 0.0, 0.0)
        );
    }

    #[test]
    fn mcc_matches_the_binary_formula_and_its_extremes() {
        // Binary MCC = (TP·TN − FP·FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN)).
        let (tp, tn, fp, fun) = (6usize, 3usize, 1usize, 2usize);
        let mut cm = ConfusionMatrix::new(2);
        let mut add = |a, p, n| (0..n).for_each(|_| cm.record(a, p));
        add(1, 1, tp);
        add(0, 0, tn);
        add(0, 1, fp);
        add(1, 0, fun);
        let (tp, tn, fp, fun) = (tp as f64, tn as f64, fp as f64, fun as f64);
        let expected =
            (tp * tn - fp * fun) / ((tp + fp) * (tp + fun) * (tn + fp) * (tn + fun)).sqrt();
        assert!((cm.mcc() - expected).abs() < 1e-6);

        let mut perfect = ConfusionMatrix::new(3);
        (0..3).for_each(|c| perfect.record(c, c));
        assert!((perfect.mcc() - 1.0).abs() < 1e-6);
        // Always predicting one class carries no information.
        let mut constant = ConfusionMatrix::new(3);
        (0..3).for_each(|c| constant.record(c, 0));
        assert_eq!(constant.mcc(), 0.0);
    }

    #[test]
    fn from_predictions_and_accuracy() {
        let cm = ConfusionMatrix::from_predictions(&[0, 1, 2, 2], &[0, 2, 2, 2]);
        assert_eq!(cm.classes(), 3);
        assert_eq!(cm.correct(), 3);
        assert_eq!(accuracy(&[0, 1, 2, 2], &[0, 2, 2, 2]), 0.75);
    }

    #[test]
    fn regression_metrics() {
        let y = [1.0, 2.0, 3.0, 4.0];
        let p = [1.0, 2.0, 4.0, 3.0];
        assert_eq!(mean_squared_error(&y, &p), 0.5);
        assert_eq!(mean_absolute_error(&y, &p), 0.5);
        assert!((r2_score(&y, &p) - 0.6).abs() < 1e-12);
        assert_eq!(r2_score(&y, &y), 1.0);
    }

    #[test]
    fn auc_and_log_loss() {
        assert_eq!(roc_auc(&[0, 0, 1, 1], &[0.1, 0.4, 0.35, 0.8]), 0.75);
        assert_eq!(roc_auc(&[0, 1], &[0.2, 0.9]), 1.0);
        let probs = crate::Matrix::from_rows(&[[0.9, 0.1], [0.2, 0.8]]);
        let expected = -(0.9f64.ln() + 0.8f64.ln()) / 2.0;
        assert!((log_loss(&[0, 1], &probs) - expected).abs() < 1e-12);
    }

    #[test]
    fn clustering_metrics() {
        assert_eq!(adjusted_rand_index(&[0, 0, 1, 1], &[1, 1, 0, 0]), 1.0);
        let x = crate::Matrix::from_rows(&[[0.0], [0.1], [10.0], [10.1]]);
        let s = silhouette_score(&x, &[Some(0), Some(0), Some(1), Some(1)]);
        assert!(s > 0.95, "{s}");
    }

    #[test]
    fn silhouette_of_coincident_points_is_zero_not_nan() {
        // Every distance is 0, so a = b = 0 for every record: s(i) is 0, not 0/0.
        let x = crate::Matrix::zeros(4, 2);
        let s = silhouette_score(&x, &[Some(0), Some(0), Some(1), Some(1)]);
        assert_eq!(s, 0.0);
    }

    #[test]
    fn r2_of_constant_targets_ignores_rounding() {
        // The mean of three 0.1s is not exactly 0.1.
        let actual = [0.1; 3];
        assert_eq!(r2_score(&actual, &actual), 1.0);
        assert_eq!(r2_score(&actual, &[0.2; 3]), 0.0);
    }

    #[test]
    fn long_class_names_do_not_run_together() {
        let mut cm = ConfusionMatrix::new(2);
        cm.record(0, 0);
        cm.record(1, 1);
        let text = cm.render(&["automobile".into(), "a very long class name".into()]);
        let mut lines = text.lines();
        let header = lines.next().unwrap();
        assert!(header.contains(" automobile "), "{header}");
        assert!(header.contains(" a very long class name "), "{header}");
        for line in lines.take(2) {
            assert_eq!(line.chars().count(), header.chars().count(), "{line}");
        }
    }

    #[test]
    fn macro_averages_skip_classes_that_never_occur() {
        // Labels 0 and 2 only: class 1 must not count as a class scoring 0.
        let cm = ConfusionMatrix::from_predictions(&[0, 2, 2], &[0, 2, 2]);
        assert_eq!(cm.macro_f1(), 1.0);
        assert_eq!(cm.macro_recall(), 1.0);
        assert_eq!(cm.macro_precision(), 1.0);
        // A class that is predicted but never correct still counts.
        let cm = ConfusionMatrix::from_predictions(&[0, 0], &[0, 1]);
        assert_eq!(cm.macro_precision(), 0.5);
        assert_eq!(ConfusionMatrix::new(3).macro_f1(), 0.0);
    }

    #[test]
    fn log_loss_accepts_a_class_the_model_never_saw() {
        let p = crate::Matrix::from_rows(&[[0.5, 0.5]]);
        assert!((log_loss(&[2], &p) + 1e-15f64.ln()).abs() < 1e-9);
    }
}
