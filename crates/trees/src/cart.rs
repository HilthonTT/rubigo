//! The CART core shared by every model in this crate.
//!
//! A [`Tree`] is grown greedily by [`build`]: at each node, the candidate features' values
//! are sorted once and swept from left to right while a [`Criterion`] keeps running
//! statistics for both children, so every threshold (the midpoint between two distinct
//! consecutive values) is scored in `O(1)` or `O(classes)`. The criterion decides what a
//! node's impurity and value are: class counts with Gini or entropy for classification,
//! sums of targets with the variance for regression.

use rubigo_core::{Matrix, Result, Rng, ensure};

use crate::SplitCriterion;

/// How many features each split considers, drawn at random at every node.
///
/// Fewer features make the trees of a forest less alike, which is what makes averaging
/// them work; a single tree normally looks at [`MaxFeatures::All`].
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum MaxFeatures {
    /// Every feature.
    #[default]
    All,
    /// `⌈√d⌉` of the `d` features (the usual choice for classification forests).
    Sqrt,
    /// `⌈log₂ d⌉` of the `d` features (at least one).
    Log2,
    /// A share in `(0, 1]` of the features, rounded up.
    Fraction(f64),
    /// Exactly this many features (at least 1, at most the number of features).
    Count(usize),
}

impl MaxFeatures {
    fn check(self) -> Result<()> {
        match self {
            MaxFeatures::Fraction(f) => ensure!(
                f.is_finite() && f > 0.0 && f <= 1.0,
                "max_features fraction must be in (0, 1], got {f}"
            ),
            MaxFeatures::Count(k) => ensure!(k >= 1, "max_features count must be at least 1"),
            _ => {}
        }
        Ok(())
    }

    /// The number of features to try out of `n_features`.
    pub(crate) fn resolve(self, n_features: usize) -> Result<usize> {
        let d = n_features as f64;
        let k = match self {
            MaxFeatures::All => n_features,
            MaxFeatures::Sqrt => d.sqrt().ceil() as usize,
            MaxFeatures::Log2 => d.log2().ceil() as usize,
            // The slack keeps a product that should be whole (0.07 × 100 evaluates to
            // 7.000000000000001) from rounding up to the next integer.
            MaxFeatures::Fraction(f) => (f * d - 1e-9).ceil() as usize,
            MaxFeatures::Count(k) => {
                ensure!(
                    k <= n_features,
                    "max_features is {k} but the records have only {n_features} features"
                );
                k
            }
        };
        Ok(k.clamp(1, n_features.max(1)))
    }
}

/// How a node chooses the threshold of each feature it considers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Splitter {
    /// The best of all thresholds (CART).
    #[default]
    Best,
    /// One threshold drawn uniformly between the feature's smallest and largest value in
    /// the node, as in extremely randomised trees (Geurts et al., 2006). The best of the
    /// features is still taken. Faster, as nothing is sorted, and a stronger regulariser.
    Random,
}

/// The hyperparameters that shape one tree, shared by every model's params.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TreeConfig {
    pub max_depth: Option<usize>,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
    pub min_impurity_decrease: f64,
    pub max_features: MaxFeatures,
    pub splitter: Splitter,
}

impl TreeConfig {
    pub fn new(max_features: MaxFeatures) -> Self {
        Self {
            max_depth: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            min_impurity_decrease: 0.0,
            max_features,
            splitter: Splitter::Best,
        }
    }

    pub fn check(&self) -> Result<()> {
        if let Some(depth) = self.max_depth {
            ensure!(depth >= 1, "max_depth must be at least 1, got {depth}");
        }
        ensure!(
            self.min_samples_split >= 2,
            "min_samples_split must be at least 2, got {}",
            self.min_samples_split
        );
        ensure!(
            self.min_samples_leaf >= 1,
            "min_samples_leaf must be at least 1, got {}",
            self.min_samples_leaf
        );
        ensure!(
            self.min_impurity_decrease.is_finite() && self.min_impurity_decrease >= 0.0,
            "min_impurity_decrease must be finite and ≥ 0, got {}",
            self.min_impurity_decrease
        );
        self.max_features.check()
    }
}

/// Generates the chained setters for the [`TreeConfig`] stored in a params struct's
/// `tree` field.
macro_rules! tree_config_setters {
    () => {
        /// Maximum depth of a tree (the root is at depth 0); `None` grows until the
        /// leaves are pure or too small to split.
        pub fn max_depth(mut self, max_depth: Option<usize>) -> Self {
            self.tree.max_depth = max_depth;
            self
        }

        /// A node with fewer records than this is not split (at least 2).
        pub fn min_samples_split(mut self, min_samples_split: usize) -> Self {
            self.tree.min_samples_split = min_samples_split;
            self
        }

        /// Every leaf keeps at least this many records (at least 1).
        pub fn min_samples_leaf(mut self, min_samples_leaf: usize) -> Self {
            self.tree.min_samples_leaf = min_samples_leaf;
            self
        }

        /// A split is made only if it lowers the impurity, weighted by the node's share
        /// of the training records, by at least this much.
        pub fn min_impurity_decrease(mut self, min_impurity_decrease: f64) -> Self {
            self.tree.min_impurity_decrease = min_impurity_decrease;
            self
        }

        /// How many features each split considers.
        pub fn max_features(mut self, max_features: $crate::MaxFeatures) -> Self {
            self.tree.max_features = max_features;
            self
        }

        /// How the threshold of each considered feature is chosen.
        pub fn splitter(mut self, splitter: $crate::Splitter) -> Self {
            self.tree.splitter = splitter;
            self
        }
    };
}
pub(crate) use tree_config_setters;

/// Running statistics of the records in a node, from which impurity and value follow.
pub(crate) trait Criterion {
    type Stats: Clone;

    /// Statistics of no records.
    fn empty(&self) -> Self::Stats;
    fn add(&self, stats: &mut Self::Stats, sample: usize);
    fn remove(&self, stats: &mut Self::Stats, sample: usize);
    /// Total weight of the records (their number unless they are weighted).
    fn weight(&self, stats: &Self::Stats) -> f64;
    /// Impurity per record (0 for a pure node).
    fn impurity(&self, stats: &Self::Stats) -> f64;
    /// Whether no split could make the node purer (all targets equal).
    fn is_pure(&self, stats: &Self::Stats, samples: &[usize]) -> bool;
    /// How many numbers make up a node's value.
    fn value_width(&self) -> usize;
    /// Appends the node's value (class distribution or mean target).
    fn push_value(&self, stats: &Self::Stats, values: &mut Vec<f64>);

    fn stats(&self, samples: &[usize]) -> Self::Stats {
        let mut stats = self.empty();
        for &s in samples {
            self.add(&mut stats, s);
        }
        stats
    }
}

/// Class counts scored by Gini impurity or entropy.
pub(crate) struct ClassCriterion<'a> {
    pub targets: &'a [usize],
    /// How much each record counts; `None` means 1 each.
    pub weights: Option<&'a [f64]>,
    pub n_classes: usize,
    pub kind: SplitCriterion,
}

#[derive(Clone, Debug)]
pub(crate) struct ClassCounts {
    counts: Vec<f64>,
    total: f64,
}

impl ClassCriterion<'_> {
    fn weight_of(&self, sample: usize) -> f64 {
        self.weights.map_or(1.0, |w| w[sample])
    }
}

impl Criterion for ClassCriterion<'_> {
    type Stats = ClassCounts;

    fn empty(&self) -> ClassCounts {
        ClassCounts {
            counts: vec![0.0; self.n_classes],
            total: 0.0,
        }
    }

    fn add(&self, stats: &mut ClassCounts, sample: usize) {
        let w = self.weight_of(sample);
        stats.counts[self.targets[sample]] += w;
        stats.total += w;
    }

    fn remove(&self, stats: &mut ClassCounts, sample: usize) {
        let w = self.weight_of(sample);
        stats.counts[self.targets[sample]] -= w;
        stats.total -= w;
    }

    fn weight(&self, stats: &ClassCounts) -> f64 {
        stats.total
    }

    fn impurity(&self, stats: &ClassCounts) -> f64 {
        if stats.total <= 0.0 {
            return 0.0;
        }
        let n = stats.total;
        match self.kind {
            SplitCriterion::Gini => {
                1.0 - stats.counts.iter().map(|c| (c / n) * (c / n)).sum::<f64>()
            }
            SplitCriterion::Entropy => stats
                .counts
                .iter()
                .filter(|&&c| c > 0.0)
                .map(|c| -(c / n) * (c / n).log2())
                .sum(),
        }
    }

    fn is_pure(&self, stats: &ClassCounts, _samples: &[usize]) -> bool {
        stats.counts.contains(&stats.total)
    }

    fn value_width(&self) -> usize {
        self.n_classes
    }

    fn push_value(&self, stats: &ClassCounts, values: &mut Vec<f64>) {
        let n = if stats.total > 0.0 { stats.total } else { 1.0 };
        values.extend(stats.counts.iter().map(|c| c / n));
    }
}

/// Mean squared error (variance) of real targets.
pub(crate) struct VarianceCriterion<'a> {
    targets: &'a [f64],
}

impl<'a> VarianceCriterion<'a> {
    pub fn new(targets: &'a [f64]) -> Self {
        Self { targets }
    }
}

/// Sums of the targets shifted by `shift`, the first target added to an empty set.
///
/// Shifting by a value of the set itself keeps the running `Σy²` well conditioned in
/// every node: with a single global centre, a node whose targets are far from it (say
/// all near 1e9) would lose its variance to cancellation in `Σy²/n − mean²`.
#[derive(Clone, Debug)]
pub(crate) struct Moments {
    n: f64,
    shift: f64,
    sum: f64,
    sum_sq: f64,
}

impl Criterion for VarianceCriterion<'_> {
    type Stats = Moments;

    fn empty(&self) -> Moments {
        Moments {
            n: 0.0,
            shift: 0.0,
            sum: 0.0,
            sum_sq: 0.0,
        }
    }

    fn add(&self, stats: &mut Moments, sample: usize) {
        if stats.n <= 0.0 {
            *stats = Moments {
                shift: self.targets[sample],
                ..self.empty()
            };
        }
        let y = self.targets[sample] - stats.shift;
        stats.n += 1.0;
        stats.sum += y;
        stats.sum_sq += y * y;
    }

    fn remove(&self, stats: &mut Moments, sample: usize) {
        let y = self.targets[sample] - stats.shift;
        stats.n -= 1.0;
        stats.sum -= y;
        stats.sum_sq -= y * y;
    }

    fn weight(&self, stats: &Moments) -> f64 {
        stats.n
    }

    fn impurity(&self, stats: &Moments) -> f64 {
        if stats.n <= 0.0 {
            return 0.0;
        }
        let mean = stats.sum / stats.n;
        (stats.sum_sq / stats.n - mean * mean).max(0.0)
    }

    fn is_pure(&self, _stats: &Moments, samples: &[usize]) -> bool {
        let first = self.targets[samples[0]];
        samples.iter().all(|&s| self.targets[s] == first)
    }

    fn value_width(&self) -> usize {
        1
    }

    fn push_value(&self, stats: &Moments, values: &mut Vec<f64>) {
        values.push(stats.shift + stats.sum / stats.n.max(1.0));
    }
}

/// An internal node's test: records with `x[feature] <= threshold` go left.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Split {
    pub feature: usize,
    pub threshold: f64,
    pub left: usize,
    pub right: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Node {
    /// `None` for a leaf.
    pub split: Option<Split>,
    pub n_samples: usize,
    pub impurity: f64,
}

/// A fitted binary tree. Node 0 is the root; every node (not only leaves) carries a
/// value of `width` numbers.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Tree {
    nodes: Vec<Node>,
    values: Vec<f64>,
    width: usize,
    n_features: usize,
    depth: usize,
    /// Total weighted impurity decrease per feature, not normalised.
    importances: Vec<f64>,
}

impl Tree {
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn n_leaves(&self) -> usize {
        self.nodes.iter().filter(|n| n.split.is_none()).count()
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// The leaf `row` falls into. NaN values go right.
    pub fn leaf(&self, row: &[f64]) -> usize {
        let mut id = 0;
        while let Some(split) = self.nodes[id].split {
            id = if row[split.feature] <= split.threshold {
                split.left
            } else {
                split.right
            };
        }
        id
    }

    pub fn value(&self, node: usize) -> &[f64] {
        &self.values[node * self.width..(node + 1) * self.width]
    }

    /// Overwrites the value of a single-output tree's node (used by boosting).
    pub fn set_value(&mut self, node: usize, value: f64) {
        debug_assert_eq!(self.width, 1);
        self.values[node] = value;
    }

    /// The value of the leaf `row` falls into.
    pub fn predict_row(&self, row: &[f64]) -> &[f64] {
        self.value(self.leaf(row))
    }

    /// Impurity decrease per feature, normalised to sum to 1 (all zeros without splits).
    pub fn feature_importances(&self) -> Vec<f64> {
        normalise(self.importances.clone())
    }

    /// Text rendering in the style of scikit-learn's `export_text`. Features without a
    /// name are called `x<i>`; `leaf` describes a leaf from its value and record count.
    pub fn render(
        &self,
        feature_names: &[String],
        leaf: impl Fn(&[f64], usize) -> String,
    ) -> String {
        enum Item {
            Node(usize, usize),
            Line(String),
        }
        let mut out = String::new();
        let mut stack = vec![Item::Node(0, 0)];
        while let Some(item) = stack.pop() {
            let (id, depth) = match item {
                Item::Line(line) => {
                    out.push_str(&line);
                    continue;
                }
                Item::Node(id, depth) => (id, depth),
            };
            let indent = "|   ".repeat(depth);
            let node = &self.nodes[id];
            let Some(split) = node.split else {
                let text = leaf(self.value(id), node.n_samples);
                out.push_str(&format!("{indent}|--- {text}\n"));
                continue;
            };
            let feature = feature_names
                .get(split.feature)
                .cloned()
                .unwrap_or_else(|| format!("x{}", split.feature));
            let threshold = format_threshold(split.threshold);
            out.push_str(&format!("{indent}|--- {feature} <= {threshold}\n"));
            // Popped in reverse: left subtree, right header, right subtree.
            stack.push(Item::Node(split.right, depth + 1));
            stack.push(Item::Line(format!(
                "{indent}|--- {feature} >  {threshold}\n"
            )));
            stack.push(Item::Node(split.left, depth + 1));
        }
        out
    }
}

/// Four decimals, or four significant digits for values too small for that to show.
fn format_threshold(t: f64) -> String {
    if t != 0.0 && t.abs() < 1e-3 {
        let s = format!("{t:.3e}");
        let (digits, exponent) = s.split_once('e').unwrap_or((&s, "0"));
        let digits = digits.trim_end_matches('0').trim_end_matches('.');
        return format!("{digits}e{exponent}");
    }
    let s = format!("{t:.4}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.into() }
}

/// Scales `values` to sum to 1, leaving them alone (all zeros) if the sum is 0.
pub(crate) fn normalise(mut values: Vec<f64>) -> Vec<f64> {
    let total: f64 = values.iter().sum();
    if total > 0.0 {
        values.iter_mut().for_each(|v| *v /= total);
    }
    values
}

/// The best split found for a node.
struct Candidate {
    feature: usize,
    threshold: f64,
    /// `w_left · impurity_left + w_right · impurity_right`, with the children's weights.
    children_impurity: f64,
}

/// A node waiting to be expanded: its records are `samples[start..end]`.
struct Pending<S> {
    node: usize,
    stats: S,
    start: usize,
    end: usize,
    depth: usize,
}

/// Grows a tree on the records `samples` (duplicates allowed, as in a bootstrap sample).
///
/// `columns` is the transposed record matrix (one row per feature), so a feature's values
/// are contiguous. `rng` drives the feature subsampling of [`MaxFeatures`].
pub(crate) fn build<C: Criterion>(
    criterion: &C,
    columns: &Matrix,
    mut samples: Vec<usize>,
    config: &TreeConfig,
    rng: &mut Rng,
) -> Result<Tree> {
    let n_features = columns.rows();
    let max_features = config.max_features.resolve(n_features)?;
    let mut tree = Tree {
        nodes: Vec::new(),
        values: Vec::new(),
        width: criterion.value_width(),
        n_features,
        depth: 0,
        importances: vec![0.0; n_features],
    };
    let mut search = SplitSearch {
        features: (0..n_features).collect(),
        pairs: Vec::with_capacity(samples.len()),
        max_features,
        min_samples_leaf: config.min_samples_leaf,
        splitter: config.splitter,
    };

    let stats = criterion.stats(&samples);
    let total = criterion.weight(&stats);
    let node = push_node(&mut tree, criterion, &stats, samples.len());
    let mut stack = vec![Pending {
        node,
        stats,
        start: 0,
        end: samples.len(),
        depth: 0,
    }];
    while let Some(Pending {
        node,
        stats,
        start,
        end,
        depth,
    }) = stack.pop()
    {
        tree.depth = tree.depth.max(depth);
        let n = end - start;
        let node_samples = &mut samples[start..end];
        let impurity = tree.nodes[node].impurity;
        let can_split = config.max_depth.is_none_or(|d| depth < d)
            && n >= config.min_samples_split
            && n >= 2 * config.min_samples_leaf
            && !criterion.is_pure(&stats, node_samples);
        if !can_split {
            continue;
        }
        let Some(best) = search.best(criterion, columns, node_samples, &stats, rng) else {
            continue;
        };
        let decrease = (criterion.weight(&stats) * impurity - best.children_impurity).max(0.0);
        if decrease / total + 1e-12 < config.min_impurity_decrease {
            continue;
        }

        let column = columns.row(best.feature);
        let mid = partition(node_samples, |s| column[s] <= best.threshold);
        let left_stats = criterion.stats(&node_samples[..mid]);
        let right_stats = criterion.stats(&node_samples[mid..]);
        let left = push_node(&mut tree, criterion, &left_stats, mid);
        let right = push_node(&mut tree, criterion, &right_stats, n - mid);
        tree.nodes[node].split = Some(Split {
            feature: best.feature,
            threshold: best.threshold,
            left,
            right,
        });
        tree.importances[best.feature] += decrease;
        stack.push(Pending {
            node: right,
            stats: right_stats,
            start: start + mid,
            end,
            depth: depth + 1,
        });
        stack.push(Pending {
            node: left,
            stats: left_stats,
            start,
            end: start + mid,
            depth: depth + 1,
        });
    }
    Ok(tree)
}

fn push_node<C: Criterion>(tree: &mut Tree, criterion: &C, stats: &C::Stats, n: usize) -> usize {
    tree.nodes.push(Node {
        split: None,
        n_samples: n,
        impurity: criterion.impurity(stats),
    });
    criterion.push_value(stats, &mut tree.values);
    tree.nodes.len() - 1
}

/// Moves the items satisfying `goes_left` to the front; returns how many there are.
fn partition(items: &mut [usize], goes_left: impl Fn(usize) -> bool) -> usize {
    let mut mid = 0;
    for i in 0..items.len() {
        if goes_left(items[i]) {
            items.swap(i, mid);
            mid += 1;
        }
    }
    mid
}

/// Scratch buffers for the split search, reused across nodes.
struct SplitSearch {
    features: Vec<usize>,
    pairs: Vec<(f64, usize)>,
    max_features: usize,
    min_samples_leaf: usize,
    splitter: Splitter,
}

impl SplitSearch {
    /// Sweeps the thresholds of up to `max_features` non-constant features, drawn in a
    /// random order (constant features do not count, as in scikit-learn).
    fn best<C: Criterion>(
        &mut self,
        criterion: &C,
        columns: &Matrix,
        samples: &[usize],
        stats: &C::Stats,
        rng: &mut Rng,
    ) -> Option<Candidate> {
        if self.max_features < self.features.len() {
            rng.shuffle(&mut self.features);
        }
        let n = samples.len();
        let mut best: Option<Candidate> = None;
        let mut tried = 0;
        for &feature in &self.features {
            if tried == self.max_features {
                break;
            }
            let column = columns.row(feature);
            if self.splitter == Splitter::Random {
                let (low, high) = samples
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &s| {
                        (lo.min(column[s]), hi.max(column[s]))
                    });
                if low == high {
                    continue;
                }
                tried += 1;
                let threshold = random_threshold(low, high, rng);
                let (mut left, mut right) = (criterion.empty(), criterion.empty());
                let mut n_left = 0;
                for &s in samples {
                    if column[s] <= threshold {
                        criterion.add(&mut left, s);
                        n_left += 1;
                    } else {
                        criterion.add(&mut right, s);
                    }
                }
                if n_left < self.min_samples_leaf || n - n_left < self.min_samples_leaf {
                    continue;
                }
                let score = children_impurity(criterion, &left, &right);
                if best.as_ref().is_none_or(|b| score < b.children_impurity) {
                    best = Some(Candidate {
                        feature,
                        threshold,
                        children_impurity: score,
                    });
                }
                continue;
            }
            self.pairs.clear();
            self.pairs.extend(samples.iter().map(|&s| (column[s], s)));
            self.pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            if self.pairs[0].0 == self.pairs[n - 1].0 {
                continue;
            }
            tried += 1;

            let mut left = criterion.empty();
            let mut right = stats.clone();
            for i in 0..n - 1 {
                let (value, sample) = self.pairs[i];
                criterion.add(&mut left, sample);
                criterion.remove(&mut right, sample);
                let next = self.pairs[i + 1].0;
                if value == next {
                    continue;
                }
                let (n_left, n_right) = (i + 1, n - i - 1);
                if n_left < self.min_samples_leaf {
                    continue;
                }
                if n_right < self.min_samples_leaf {
                    break;
                }
                let score = children_impurity(criterion, &left, &right);
                if best.as_ref().is_none_or(|b| score < b.children_impurity) {
                    best = Some(Candidate {
                        feature,
                        threshold: midpoint(value, next),
                        children_impurity: score,
                    });
                }
            }
        }
        best
    }
}

fn children_impurity<C: Criterion>(criterion: &C, left: &C::Stats, right: &C::Stats) -> f64 {
    criterion.weight(left) * criterion.impurity(left)
        + criterion.weight(right) * criterion.impurity(right)
}

/// A random threshold in `[low, high)`, which leaves records on both sides.
pub(crate) fn random_threshold(low: f64, high: f64, rng: &mut Rng) -> f64 {
    let u = rng.next_f64();
    // Not `low + u · (high − low)`, whose difference can overflow.
    let t = low * (1.0 - u) + high * u;
    if t >= low && t < high { t } else { low }
}

/// A threshold strictly between `a < b` when one exists, otherwise `a`.
fn midpoint(a: f64, b: f64) -> f64 {
    let m = a / 2.0 + b / 2.0;
    if m > a && m < b { m } else { a }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_features_resolves_and_clamps() {
        assert_eq!(MaxFeatures::All.resolve(10).unwrap(), 10);
        assert_eq!(MaxFeatures::Sqrt.resolve(10).unwrap(), 4);
        assert_eq!(MaxFeatures::Log2.resolve(10).unwrap(), 4);
        assert_eq!(MaxFeatures::Log2.resolve(1).unwrap(), 1);
        assert_eq!(MaxFeatures::Fraction(0.25).resolve(10).unwrap(), 3);
        // 0.07 × 100 is 7.000000000000001 in floating point; that must not round up to 8.
        assert_eq!(MaxFeatures::Fraction(0.07).resolve(100).unwrap(), 7);
        assert_eq!(MaxFeatures::Fraction(0.14).resolve(100).unwrap(), 14);
        assert_eq!(MaxFeatures::Count(2).resolve(10).unwrap(), 2);
        assert!(MaxFeatures::Count(11).resolve(10).is_err());
        assert!(MaxFeatures::Fraction(0.0).check().is_err());
        assert!(MaxFeatures::Fraction(f64::NAN).check().is_err());
        assert!(MaxFeatures::Count(0).check().is_err());
    }

    #[test]
    fn midpoint_stays_between_neighbours() {
        assert_eq!(midpoint(1.0, 2.0), 1.5);
        let a = 1.0_f64;
        let b = f64::from_bits(a.to_bits() + 1);
        assert_eq!(midpoint(a, b), a);
        assert!(midpoint(f64::MAX / 1.5, f64::MAX).is_finite());
    }

    #[test]
    fn partition_moves_matches_first() {
        let mut items = vec![5, 2, 8, 1, 9];
        let mid = partition(&mut items, |x| x < 5);
        assert_eq!(mid, 2);
        assert!(items[..mid].iter().all(|&x| x < 5));
        assert!(items[mid..].iter().all(|&x| x >= 5));
    }

    #[test]
    fn impurities_have_known_values() {
        let targets = [0, 0, 1, 1];
        let gini = ClassCriterion {
            targets: &targets,
            weights: None,
            n_classes: 2,
            kind: SplitCriterion::Gini,
        };
        let entropy = ClassCriterion {
            kind: SplitCriterion::Entropy,
            ..gini
        };
        let all = [0, 1, 2, 3];
        assert!((gini.impurity(&gini.stats(&all)) - 0.5).abs() < 1e-12);
        assert!((entropy.impurity(&entropy.stats(&all)) - 1.0).abs() < 1e-12);
        assert_eq!(gini.impurity(&gini.stats(&[0, 1])), 0.0);

        let y = [1.0, 3.0, 5.0, 7.0];
        let var = VarianceCriterion::new(&y);
        assert!((var.impurity(&var.stats(&all)) - 5.0).abs() < 1e-12);
        let mut value = Vec::new();
        var.push_value(&var.stats(&all), &mut value);
        assert_eq!(value, vec![4.0]);
    }

    #[test]
    fn small_thresholds_are_not_rounded_to_zero() {
        assert_eq!(format_threshold(2.5e-7), "2.5e-7");
        assert_eq!(format_threshold(-1.23456e-5), "-1.235e-5");
        assert_eq!(format_threshold(0.0), "0");
        assert_eq!(format_threshold(1.25), "1.25");
        assert_eq!(format_threshold(-3.0), "-3");
    }
}
