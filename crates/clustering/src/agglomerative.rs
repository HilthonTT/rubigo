//! Agglomerative (bottom-up hierarchical) clustering.

use rubigo_core::matrix::squared_euclidean;
use rubigo_core::{Dataset, Fit, ParamGuard, Result, ensure};

use crate::{ensure_finite, parallel_map};

/// How the distance between two clusters is measured.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Linkage {
    /// Ward's method: merge the pair that least increases the total within-cluster
    /// sum of squares. Gives compact clusters of similar size.
    #[default]
    Ward,
    /// The distance between the closest pair of members. Follows elongated shapes but
    /// is prone to chaining.
    Single,
    /// The distance between the farthest pair of members.
    Complete,
    /// The mean distance over all pairs of members (UPGMA).
    Average,
}

/// Hyperparameters of [`AgglomerativeClustering`].
///
/// | Setter | Default | Meaning |
/// |--------|---------|---------|
/// | [`n_clusters`](Self::n_clusters) | 2 | clusters to cut the tree into |
/// | [`distance_threshold`](Self::distance_threshold) | none | cut at a merge distance instead |
/// | [`linkage`](Self::linkage) | [`Linkage::Ward`] | cluster distance |
#[derive(Clone, Debug)]
pub struct AgglomerativeParams {
    n_clusters: usize,
    distance_threshold: Option<f64>,
    linkage: Linkage,
}

impl Default for AgglomerativeParams {
    fn default() -> Self {
        Self {
            n_clusters: 2,
            distance_threshold: None,
            linkage: Linkage::default(),
        }
    }
}

impl AgglomerativeParams {
    /// Number of clusters to cut the merge tree into (at least 1, at most the number of
    /// records). Ignored when a [`distance_threshold`](Self::distance_threshold) is set.
    pub fn n_clusters(mut self, n_clusters: usize) -> Self {
        self.n_clusters = n_clusters;
        self
    }

    /// Cut the tree where the merge distance reaches `threshold` instead of at a fixed
    /// number of clusters: only merges at a distance strictly below it are applied.
    /// Takes precedence over [`n_clusters`](Self::n_clusters).
    pub fn distance_threshold(mut self, threshold: f64) -> Self {
        self.distance_threshold = Some(threshold);
        self
    }

    /// How cluster distances are measured.
    pub fn linkage(mut self, linkage: Linkage) -> Self {
        self.linkage = linkage;
        self
    }
}

impl ParamGuard for AgglomerativeParams {
    fn check(&self) -> Result<()> {
        ensure!(self.n_clusters >= 1, "n_clusters must be at least 1");
        if let Some(t) = self.distance_threshold {
            ensure!(
                t.is_finite() && t >= 0.0,
                "distance_threshold must be a finite non-negative number, got {t}"
            );
        }
        Ok(())
    }
}

impl<T> Fit<T> for AgglomerativeParams {
    type Object = AgglomerativeClustering;

    /// Builds the full merge tree of the dataset's records (targets are ignored), then
    /// cuts it.
    ///
    /// Uses the nearest-neighbour-chain algorithm with Lance–Williams updates on a
    /// condensed Euclidean distance matrix: O(n²) time and `n(n − 1)/2` `f64`s of
    /// memory, so about 400 MB for 10 000 records. Beyond a few tens of thousands of
    /// records use [`KMeans`](crate::KMeans) or [`Dbscan`](crate::Dbscan) instead.
    ///
    /// # Errors
    ///
    /// Invalid hyperparameters, an empty dataset, fewer records than `n_clusters`
    /// (without a distance threshold), non-finite values, or values so large that the
    /// distances between them overflow.
    fn fit(&self, dataset: &Dataset<T>) -> Result<AgglomerativeClustering> {
        self.check()?;
        match self.distance_threshold {
            Some(_) => dataset.ensure_samples(1)?,
            None => dataset.ensure_samples(self.n_clusters)?,
        }
        let x = dataset.records();
        ensure_finite(x)?;

        let n = x.rows();
        let rows = parallel_map(n, |i| {
            (i + 1..n)
                .map(|j| squared_euclidean(x.row(i), x.row(j)).sqrt())
                .collect::<Vec<_>>()
        });
        let condensed = Condensed {
            n,
            values: rows.concat(),
        };
        // The Ward update squares distances and multiplies them by cluster sizes.
        let limit = (f64::MAX / (4.0 * n as f64)).sqrt();
        ensure!(
            condensed.values.iter().all(|&v| v < limit),
            "the distances between records are too large to cluster; scale the features first"
        );
        let tree = nn_chain(condensed, self.linkage);

        let applied = match self.distance_threshold {
            Some(t) => tree.iter().take_while(|m| m.distance < t).count(),
            None => n - self.n_clusters,
        };
        let labels = cut(n, &tree[..applied]);

        Ok(AgglomerativeClustering {
            labels,
            n_clusters: n - applied,
            children: tree.iter().map(|m| m.children).collect(),
            distances: tree.iter().map(|m| m.distance).collect(),
            counts: tree.iter().map(|m| m.count).collect(),
        })
    }
}

/// The upper triangle of a symmetric distance matrix, row by row.
struct Condensed {
    n: usize,
    values: Vec<f64>,
}

impl Condensed {
    fn index(&self, i: usize, j: usize) -> usize {
        let (i, j) = if i < j { (i, j) } else { (j, i) };
        self.n * i - i * (i + 1) / 2 + (j - i - 1)
    }

    fn get(&self, i: usize, j: usize) -> f64 {
        self.values[self.index(i, j)]
    }

    fn set(&mut self, i: usize, j: usize, value: f64) {
        let index = self.index(i, j);
        self.values[index] = value;
    }
}

/// One merge of the dendrogram.
#[derive(Clone, Copy, Debug)]
struct Merge {
    children: [usize; 2],
    distance: f64,
    count: usize,
}

/// The full dendrogram in scipy's convention: merges sorted by distance; ids below `n`
/// are records, id `n + i` is the cluster created by merge `i`.
fn nn_chain(mut d: Condensed, linkage: Linkage) -> Vec<Merge> {
    let n = d.n;
    let mut size = vec![1usize; n];
    let mut active = vec![true; n];
    // Merges between representative records, in the order the chain finds them.
    let mut raw: Vec<(usize, usize, f64)> = Vec::with_capacity(n.saturating_sub(1));
    let mut chain: Vec<usize> = Vec::new();

    for _ in 1..n {
        if chain.is_empty() {
            chain.push(active.iter().position(|&a| a).expect("two clusters remain"));
        }
        // Grow the chain until its last two clusters are each other's nearest neighbour.
        let (a, b) = loop {
            let a = chain[chain.len() - 1];
            let previous = chain.len().checked_sub(2).map(|i| chain[i]);
            // Preferring the previous link on ties guarantees termination.
            let (mut nearest, mut best) = match previous {
                Some(p) => (p, d.get(a, p)),
                None => (usize::MAX, f64::INFINITY),
            };
            for c in (0..n).filter(|&c| active[c] && c != a) {
                let distance = d.get(a, c);
                if distance < best {
                    (nearest, best) = (c, distance);
                }
            }
            if Some(nearest) == previous {
                chain.truncate(chain.len() - 2);
                break (a, nearest);
            }
            chain.push(nearest);
        };

        let dab = d.get(a, b);
        let (sa, sb) = (size[a] as f64, size[b] as f64);
        // The merged cluster lives on in slot `keep`.
        let (keep, gone) = (a.min(b), a.max(b));
        for k in (0..n).filter(|&k| active[k] && k != a && k != b) {
            let (dka, dkb, sk) = (d.get(k, a), d.get(k, b), size[k] as f64);
            let updated = match linkage {
                Linkage::Single => dka.min(dkb),
                Linkage::Complete => dka.max(dkb),
                Linkage::Average => (sa * dka + sb * dkb) / (sa + sb),
                Linkage::Ward => (((sk + sa) * dka * dka + (sk + sb) * dkb * dkb - sk * dab * dab)
                    / (sa + sb + sk))
                    .max(0.0)
                    .sqrt(),
            };
            d.set(k, keep, updated);
        }
        active[gone] = false;
        size[keep] += size[gone];
        raw.push((a, b, dab));
    }

    // Sorting is valid because all four linkages are monotone (no inversions).
    raw.sort_by(|x, y| x.2.total_cmp(&y.2));
    let mut sets = UnionFind::new(n);
    let mut id: Vec<usize> = (0..n).collect(); // cluster id of each root
    raw.iter()
        .enumerate()
        .map(|(m, &(a, b, distance))| {
            let (ra, rb) = (sets.find(a), sets.find(b));
            let (ia, ib) = (id[ra], id[rb]);
            let root = sets.union(ra, rb);
            id[root] = n + m;
            Merge {
                children: [ia.min(ib), ia.max(ib)],
                distance,
                count: sets.size[root],
            }
        })
        .collect()
}

/// Labels after applying `merges`: clusters numbered by their lowest-index record.
fn cut(n: usize, merges: &[Merge]) -> Vec<usize> {
    // Rebuild membership from the merge ids: record `i` for i < n, merge `id - n` above.
    let mut sets = UnionFind::new(n);
    let mut representative: Vec<usize> = (0..n).collect();
    for merge in merges {
        let [a, b] = merge.children.map(|c| representative[c]);
        let (ra, rb) = (sets.find(a), sets.find(b));
        representative.push(sets.union(ra, rb));
    }
    let mut cluster_of_root = vec![usize::MAX; n];
    let mut next = 0;
    (0..n)
        .map(|i| {
            let root = sets.find(i);
            if cluster_of_root[root] == usize::MAX {
                cluster_of_root[root] = next;
                next += 1;
            }
            cluster_of_root[root]
        })
        .collect()
}

/// Disjoint sets over `0..n` with path halving and union by size.
struct UnionFind {
    parent: Vec<usize>,
    size: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
        }
    }

    fn find(&mut self, mut i: usize) -> usize {
        while self.parent[i] != i {
            self.parent[i] = self.parent[self.parent[i]];
            i = self.parent[i];
        }
        i
    }

    /// Joins two roots; returns the new root.
    fn union(&mut self, a: usize, b: usize) -> usize {
        let (big, small) = if self.size[a] >= self.size[b] {
            (a, b)
        } else {
            (b, a)
        };
        self.parent[small] = big;
        self.size[big] += self.size[small];
        big
    }
}

/// A fitted agglomerative clustering: the complete merge tree and its cut.
///
/// Every record starts as its own cluster and the two closest clusters (by
/// [`Linkage`], on Euclidean distances) are merged until one remains. The merge tree is
/// exposed in the layout of scipy's linkage matrix: merge `i` joins
/// [`children()[i]`](Self::children) at [`distances()[i]`](Self::distances) into a
/// cluster of [`counts()[i]`](Self::counts) records with id `n_samples + i`; ids
/// below `n_samples` are the records themselves. Merges are sorted by distance.
///
/// The clustering is transductive: there is no `predict` for new records, since
/// adding a record could change every merge. Fit a classifier on the
/// [`labels`](Self::labels) to label new data.
#[derive(Clone, Debug)]
pub struct AgglomerativeClustering {
    labels: Vec<usize>,
    n_clusters: usize,
    children: Vec<[usize; 2]>,
    distances: Vec<f64>,
    counts: Vec<usize>,
}

impl AgglomerativeClustering {
    /// Default hyperparameters; see [`AgglomerativeParams`].
    pub fn params() -> AgglomerativeParams {
        AgglomerativeParams::default()
    }

    /// The cluster of every training record; clusters are numbered in order of their
    /// first record.
    pub fn labels(&self) -> &[usize] {
        &self.labels
    }

    /// Number of clusters after the cut.
    pub fn n_clusters(&self) -> usize {
        self.n_clusters
    }

    /// The two clusters joined by each of the `n_samples − 1` merges (smaller id first).
    pub fn children(&self) -> &[[usize; 2]] {
        &self.children
    }

    /// The linkage distance of each merge, non-decreasing. For Ward this is
    /// `√(2·|A|·|B| / (|A| + |B|)) · ‖mean(A) − mean(B)‖`, as in scipy.
    pub fn distances(&self) -> &[f64] {
        &self.distances
    }

    /// Number of records in the cluster each merge creates.
    pub fn counts(&self) -> &[usize] {
        &self.counts
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rubigo_core::datasets::{make_blobs, make_moons};
    use rubigo_core::metrics::adjusted_rand_index;
    use rubigo_core::{Error, Matrix, Rng};

    const LINKAGES: [Linkage; 4] = [
        Linkage::Ward,
        Linkage::Single,
        Linkage::Complete,
        Linkage::Average,
    ];

    fn fit(x: &Matrix, params: AgglomerativeParams) -> AgglomerativeClustering {
        params.fit(&Dataset::from(x.clone())).unwrap()
    }

    #[test]
    fn recovers_blobs_with_every_linkage() {
        let data = make_blobs(240, 4, 2, 0.5, 19);
        for linkage in LINKAGES {
            let model = AgglomerativeClustering::params()
                .n_clusters(4)
                .linkage(linkage)
                .fit(&data)
                .unwrap();
            let ari = adjusted_rand_index(model.labels(), data.targets());
            assert!(ari > 0.99, "{linkage:?}: ARI {ari}");
            assert_eq!(model.n_clusters(), 4);
        }
    }

    #[test]
    fn single_linkage_follows_moons() {
        let data = make_moons(200, 0.04, 1);
        let model = AgglomerativeClustering::params()
            .linkage(Linkage::Single)
            .fit(&data)
            .unwrap();
        assert!(adjusted_rand_index(model.labels(), data.targets()) > 0.99);
    }

    #[test]
    fn hand_computed_dendrograms() {
        let x = Matrix::column_vector(&[0.0, 1.0, 3.0, 7.0]);
        let expect = |linkage, distances: [f64; 3]| {
            let model = fit(&x, AgglomerativeClustering::params().linkage(linkage));
            assert_eq!(model.children(), &[[0, 1], [2, 4], [3, 5]], "{linkage:?}");
            assert_eq!(model.counts(), &[2, 3, 4]);
            for (got, want) in model.distances().iter().zip(distances) {
                assert!((got - want).abs() < 1e-12, "{linkage:?}: {got} vs {want}");
            }
        };
        expect(Linkage::Single, [1.0, 2.0, 4.0]);
        expect(Linkage::Complete, [1.0, 3.0, 7.0]);
        expect(Linkage::Average, [1.0, 2.5, 17.0 / 3.0]);
        expect(
            Linkage::Ward,
            [
                1.0,
                (4.0f64 / 3.0).sqrt() * 2.5,
                1.5f64.sqrt() * (7.0 - 4.0 / 3.0),
            ],
        );
    }

    /// Cluster distance straight from the definitions, for checking the fast path.
    fn naive_distance(x: &Matrix, a: &[usize], b: &[usize], linkage: Linkage) -> f64 {
        let pairs = || {
            a.iter()
                .flat_map(|&i| b.iter().map(move |&j| (i, j)))
                .map(|(i, j)| squared_euclidean(x.row(i), x.row(j)).sqrt())
        };
        match linkage {
            Linkage::Single => pairs().fold(f64::INFINITY, f64::min),
            Linkage::Complete => pairs().fold(0.0, f64::max),
            Linkage::Average => pairs().sum::<f64>() / (a.len() * b.len()) as f64,
            Linkage::Ward => {
                let (ma, mb) = (
                    x.select_rows(a).column_means(),
                    x.select_rows(b).column_means(),
                );
                let (na, nb) = (a.len() as f64, b.len() as f64);
                (2.0 * na * nb / (na + nb)).sqrt() * squared_euclidean(&ma, &mb).sqrt()
            }
        }
    }

    #[test]
    fn matches_naive_agglomeration() {
        let mut rng = Rng::new(17);
        let x = Matrix::from_fn(25, 3, |_, _| rng.uniform(-5.0, 5.0));
        for linkage in LINKAGES {
            let model = fit(&x, AgglomerativeClustering::params().linkage(linkage));
            let mut clusters: Vec<Vec<usize>> = (0..25).map(|i| vec![i]).collect();
            let mut naive = Vec::new();
            while clusters.len() > 1 {
                let mut best = (0, 1, f64::INFINITY);
                for i in 0..clusters.len() {
                    for j in i + 1..clusters.len() {
                        let d = naive_distance(&x, &clusters[i], &clusters[j], linkage);
                        if d < best.2 {
                            best = (i, j, d);
                        }
                    }
                }
                let merged = clusters.remove(best.1);
                clusters[best.0].extend(merged);
                naive.push(best.2);
            }
            naive.sort_by(f64::total_cmp);
            for (got, want) in model.distances().iter().zip(&naive) {
                assert!((got - want).abs() < 1e-9, "{linkage:?}: {got} vs {want}");
            }
        }
    }

    #[test]
    fn ward_distances_add_up_to_the_total_sum_of_squares() {
        let data = make_blobs(60, 3, 2, 1.0, 2);
        let model = AgglomerativeClustering::params().fit(&data).unwrap();
        let total: f64 = data.records().column_variances(0).iter().sum::<f64>() * 60.0;
        let merged: f64 = model.distances().iter().map(|d| d * d / 2.0).sum();
        assert!((merged - total).abs() < 1e-8 * total);
    }

    #[test]
    fn distance_threshold_cuts_the_tree() {
        let x = Matrix::column_vector(&[0.0, 0.5, 1.0, 10.0, 10.5, 30.0]);
        let model = fit(
            &x,
            AgglomerativeClustering::params()
                .linkage(Linkage::Single)
                .distance_threshold(2.0)
                .n_clusters(1), // ignored
        );
        assert_eq!(model.labels(), &[0, 0, 0, 1, 1, 2]);
        assert_eq!(model.n_clusters(), 3);
        assert_eq!(model.children().len(), 5);

        let all_separate = fit(
            &x,
            AgglomerativeClustering::params().distance_threshold(0.0),
        );
        assert_eq!(all_separate.n_clusters(), 6);
    }

    #[test]
    fn edge_cases() {
        let x = Matrix::column_vector(&[4.0, 1.0, 2.0]);
        let separate = fit(&x, AgglomerativeClustering::params().n_clusters(3));
        assert_eq!(separate.labels(), &[0, 1, 2]);
        let together = fit(&x, AgglomerativeClustering::params().n_clusters(1));
        assert_eq!(together.labels(), &[0, 0, 0]);

        let single = fit(
            &Matrix::from_rows(&[[1.0, 2.0]]),
            AgglomerativeClustering::params().n_clusters(1),
        );
        assert_eq!(single.labels(), &[0]);
        assert!(single.children().is_empty());

        let duplicates = fit(
            &Matrix::filled(5, 2, 1.0),
            AgglomerativeClustering::params(),
        );
        assert_eq!(duplicates.distances(), &[0.0; 4]);
        assert_eq!(duplicates.counts().last(), Some(&5));
        assert_eq!(duplicates.n_clusters(), 2);
    }

    #[test]
    fn rejects_bad_input() {
        let data = Dataset::from(Matrix::from_rows(&[[0.0], [1.0]]));
        for params in [
            AgglomerativeClustering::params().n_clusters(0),
            AgglomerativeClustering::params().distance_threshold(-1.0),
            AgglomerativeClustering::params().distance_threshold(f64::NAN),
        ] {
            assert!(matches!(params.fit(&data), Err(Error::InvalidParameter(_))));
        }
        assert!(matches!(
            AgglomerativeClustering::params().n_clusters(3).fit(&data),
            Err(Error::Shape(_))
        ));
        assert!(matches!(
            AgglomerativeClustering::params().fit(&Dataset::from(Matrix::zeros(0, 1))),
            Err(Error::EmptyDataset)
        ));
        let nan = Dataset::from(Matrix::from_rows(&[[0.0], [f64::NAN]]));
        assert!(AgglomerativeClustering::params().fit(&nan).is_err());
    }

    #[test]
    fn overflowing_distances_are_an_error() {
        let d = Dataset::from(Matrix::from_rows(&[[1e200], [-1e200], [0.0]]));
        for linkage in LINKAGES {
            let result = AgglomerativeClustering::params().linkage(linkage).fit(&d);
            assert!(result.is_err(), "{linkage:?}");
        }
    }
}
