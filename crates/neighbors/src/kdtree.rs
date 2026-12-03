//! A k-d tree for exact nearest-neighbour search in low dimensions.

use rubigo_core::{Distance, Matrix};

use crate::search::{KBest, NearestNeighbors, Neighbor, assert_point, sort_neighbors};

/// Pruning compares a lower bound with a computed distance; this relative slack keeps
/// rounding (e.g. `sqrt(x²) < |x|` by an ulp) from pruning a branch holding a tie.
const PRUNE_SLACK: f64 = 1e-9;

#[derive(Clone, Debug, PartialEq)]
enum Node {
    /// Points at positions `start..end` of the reordered matrix.
    Leaf { start: usize, end: usize },
    /// Points in `left` have `x[dim] ≤ value`, points in `right` have `x[dim] ≥ value`.
    Split {
        dim: usize,
        value: f64,
        left: usize,
        right: usize,
    },
}

/// A k-d tree: recursively splits the points at the median of their widest dimension
/// until at most `leaf_size` remain, then answers queries by visiting the closest
/// regions first and skipping any region that cannot hold a closer point.
///
/// Pruning relies on [`Distance::axis_bound`], so it works for every metric that is
/// [coordinate-bounded](Distance::is_coordinate_bounded); queries with any other metric
/// (cosine) fall back to a linear scan. Results are exact and identical to
/// [`crate::BruteForce`], including tie order. Trees pay off in low dimensions
/// (roughly up to 15–20 features); beyond that prefer brute force.
///
/// ```
/// use rubigo_core::{Distance, Matrix};
/// use rubigo_neighbors::{KdTree, NearestNeighbors};
///
/// let points = Matrix::from_rows(&[[0.0, 0.0], [5.0, 5.0], [1.0, 1.0]]);
/// let tree = KdTree::new(points);
/// let nearest = tree.k_nearest(&[0.9, 0.8], 2, Distance::Euclidean);
/// assert_eq!(nearest[0].0, 2);
/// assert_eq!(nearest[1].0, 0);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct KdTree {
    /// The points, reordered so that every leaf is a contiguous block of rows.
    points: Matrix,
    /// `indices[position]` is the original row of the point stored at `position`.
    indices: Vec<usize>,
    nodes: Vec<Node>,
    leaf_size: usize,
}

impl KdTree {
    /// Default maximum number of points per leaf.
    pub const DEFAULT_LEAF_SIZE: usize = 16;

    /// Builds a tree over `points` (one per row) with the default leaf size.
    pub fn new(points: Matrix) -> Self {
        Self::with_leaf_size(points, Self::DEFAULT_LEAF_SIZE)
    }

    /// Builds a tree with at most `leaf_size` points per leaf (a `leaf_size` of 0 is
    /// treated as 1). Smaller leaves prune more but cost more nodes.
    pub fn with_leaf_size(points: Matrix, leaf_size: usize) -> Self {
        let leaf_size = leaf_size.max(1);
        let mut order: Vec<usize> = (0..points.rows()).collect();
        let mut nodes = Vec::new();
        build(&points, &mut order, 0, leaf_size, &mut nodes);
        Self {
            points: points.select_rows(&order),
            indices: order,
            nodes,
            leaf_size,
        }
    }

    pub fn leaf_size(&self) -> usize {
        self.leaf_size
    }

    /// Depth of the tree (a single leaf has depth 1).
    pub fn depth(&self) -> usize {
        fn depth(nodes: &[Node], node: usize) -> usize {
            match nodes[node] {
                Node::Leaf { .. } => 1,
                Node::Split { left, right, .. } => 1 + depth(nodes, left).max(depth(nodes, right)),
            }
        }
        depth(&self.nodes, 0)
    }

    fn search_k(&self, node: usize, point: &[f64], distance: Distance, best: &mut KBest) {
        match self.nodes[node] {
            Node::Leaf { start, end } => {
                for position in start..end {
                    let d = distance.distance(point, self.points.row(position));
                    best.offer(self.indices[position], d);
                }
            }
            Node::Split {
                dim,
                value,
                left,
                right,
            } => {
                let gap = point[dim] - value;
                let (near, far) = if gap < 0.0 {
                    (left, right)
                } else {
                    (right, left)
                };
                self.search_k(near, point, distance, best);
                if may_hold(distance.axis_bound(gap), best.threshold()) {
                    self.search_k(far, point, distance, best);
                }
            }
        }
    }

    fn search_radius(
        &self,
        node: usize,
        point: &[f64],
        radius: f64,
        distance: Distance,
        found: &mut Vec<Neighbor>,
    ) {
        match self.nodes[node] {
            Node::Leaf { start, end } => {
                for position in start..end {
                    let d = distance.distance(point, self.points.row(position));
                    if d <= radius {
                        found.push((self.indices[position], d));
                    }
                }
            }
            Node::Split {
                dim,
                value,
                left,
                right,
            } => {
                let gap = point[dim] - value;
                let (near, far) = if gap < 0.0 {
                    (left, right)
                } else {
                    (right, left)
                };
                self.search_radius(near, point, radius, distance, found);
                if may_hold(distance.axis_bound(gap), radius) {
                    self.search_radius(far, point, radius, distance, found);
                }
            }
        }
    }

    /// Distances to every stored point, by original index (for unprunable metrics).
    fn scan(&self, point: &[f64], distance: Distance) -> impl Iterator<Item = Neighbor> {
        self.points
            .iter_rows()
            .zip(&self.indices)
            .map(move |(row, &i)| (i, distance.distance(point, row)))
    }
}

/// Whether a region whose points are at least `bound` away may beat `threshold`.
fn may_hold(bound: f64, threshold: f64) -> bool {
    bound * (1.0 - PRUNE_SLACK) <= threshold
}

/// Builds the subtree over `order[..]` (positions `offset..offset + order.len()`) and
/// returns its node index. Reorders `order` in place.
fn build(
    points: &Matrix,
    order: &mut [usize],
    offset: usize,
    leaf_size: usize,
    nodes: &mut Vec<Node>,
) -> usize {
    let id = nodes.len();
    let leaf = Node::Leaf {
        start: offset,
        end: offset + order.len(),
    };
    nodes.push(leaf);
    if order.len() <= leaf_size {
        return id;
    }
    let (dim, spread) = widest_dimension(points, order);
    if spread <= 0.0 {
        // Every point is identical: nothing to split on.
        return id;
    }
    let mid = order.len() / 2;
    order.select_nth_unstable_by(mid, |&a, &b| points[(a, dim)].total_cmp(&points[(b, dim)]));
    let value = points[(order[mid], dim)];
    let (low, high) = order.split_at_mut(mid);
    let left = build(points, low, offset, leaf_size, nodes);
    let right = build(points, high, offset + mid, leaf_size, nodes);
    nodes[id] = Node::Split {
        dim,
        value,
        left,
        right,
    };
    id
}

/// The dimension with the largest `max − min` among the given rows, and that spread.
fn widest_dimension(points: &Matrix, order: &[usize]) -> (usize, f64) {
    (0..points.cols())
        .map(|dim| {
            let (lo, hi) = order
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &i| {
                    let x = points[(i, dim)];
                    (lo.min(x), hi.max(x))
                });
            (dim, hi - lo)
        })
        .fold(
            (0, 0.0),
            |best, cur| if cur.1 > best.1 { cur } else { best },
        )
}

impl NearestNeighbors for KdTree {
    fn len(&self) -> usize {
        self.points.rows()
    }

    fn n_features(&self) -> usize {
        self.points.cols()
    }

    fn k_nearest(&self, point: &[f64], k: usize, distance: Distance) -> Vec<Neighbor> {
        assert_point(point, self.n_features());
        if k == 0 || self.is_empty() {
            return Vec::new();
        }
        let mut best = KBest::new(k);
        if distance.is_coordinate_bounded() {
            self.search_k(0, point, distance, &mut best);
        } else {
            for (i, d) in self.scan(point, distance) {
                best.offer(i, d);
            }
        }
        best.into_sorted()
    }

    fn within_radius(&self, point: &[f64], radius: f64, distance: Distance) -> Vec<Neighbor> {
        assert_point(point, self.n_features());
        let mut found = Vec::new();
        if self.is_empty() {
            return found;
        }
        if distance.is_coordinate_bounded() {
            self.search_radius(0, point, radius, distance, &mut found);
        } else {
            found.extend(self.scan(point, distance).filter(|&(_, d)| d <= radius));
        }
        sort_neighbors(&mut found);
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BruteForce;
    use rubigo_core::Rng;

    const METRICS: [Distance; 6] = [
        Distance::Euclidean,
        Distance::SquaredEuclidean,
        Distance::Manhattan,
        Distance::Chebyshev,
        Distance::Minkowski(3.0),
        Distance::Cosine,
    ];

    fn random_points(n: usize, d: usize, seed: u64) -> Matrix {
        let mut rng = Rng::new(seed);
        Matrix::from_fn(n, d, |_, _| rng.uniform(-5.0, 5.0))
    }

    /// Integer coordinates on a small grid: many duplicate points and tied distances.
    fn grid_points(n: usize, d: usize, seed: u64) -> Matrix {
        let mut rng = Rng::new(seed);
        Matrix::from_fn(n, d, |_, _| rng.below(4) as f64)
    }

    fn agrees_with_brute_force(points: Matrix, leaf_size: usize, seed: u64) {
        let tree = KdTree::with_leaf_size(points.clone(), leaf_size);
        let brute = BruteForce::new(points.clone());
        let queries = random_points(25, points.cols(), seed);
        for metric in METRICS {
            for q in queries.iter_rows().chain(points.iter_rows().take(5)) {
                for k in [1, 3, 10, points.rows() + 5] {
                    assert_eq!(
                        tree.k_nearest(q, k, metric),
                        brute.k_nearest(q, k, metric),
                        "{metric:?}, k = {k}"
                    );
                }
                let radius = match metric {
                    Distance::SquaredEuclidean => 9.0,
                    Distance::Cosine => 0.2,
                    _ => 3.0,
                };
                assert_eq!(
                    tree.within_radius(q, radius, metric),
                    brute.within_radius(q, radius, metric),
                    "{metric:?} radius"
                );
            }
        }
    }

    #[test]
    fn matches_brute_force_on_random_data() {
        agrees_with_brute_force(random_points(300, 2, 1), 16, 2);
        agrees_with_brute_force(random_points(200, 5, 3), 4, 4);
        agrees_with_brute_force(random_points(100, 3, 5), 1, 6);
    }

    #[test]
    fn matches_brute_force_with_duplicates_and_ties() {
        agrees_with_brute_force(grid_points(200, 2, 7), 3, 8);
        agrees_with_brute_force(grid_points(150, 3, 9), 1, 10);
    }

    #[test]
    fn structure_and_edge_cases() {
        let tree = KdTree::with_leaf_size(random_points(64, 2, 11), 4);
        assert_eq!(tree.len(), 64);
        assert_eq!(tree.leaf_size(), 4);
        assert!((5..=8).contains(&tree.depth()), "depth {}", tree.depth());

        let same = KdTree::with_leaf_size(Matrix::filled(50, 3, 1.0), 2);
        assert_eq!(same.depth(), 1);
        let near = same.k_nearest(&[0.0; 3], 3, Distance::Euclidean);
        assert_eq!(near.iter().map(|n| n.0).collect::<Vec<_>>(), vec![0, 1, 2]);

        let empty = KdTree::new(Matrix::zeros(0, 2));
        assert!(empty.is_empty());
        assert!(
            empty
                .k_nearest(&[0.0, 0.0], 3, Distance::Euclidean)
                .is_empty()
        );
        assert!(
            empty
                .within_radius(&[0.0, 0.0], 1.0, Distance::Euclidean)
                .is_empty()
        );

        let tree = KdTree::with_leaf_size(random_points(10, 2, 12), 0);
        assert_eq!(tree.leaf_size(), 1);
        assert!(
            tree.k_nearest(&[0.0, 0.0], 0, Distance::Euclidean)
                .is_empty()
        );
        assert!(
            tree.within_radius(&[0.0, 0.0], -1.0, Distance::Euclidean)
                .is_empty()
        );
    }

    #[test]
    #[should_panic(expected = "query has 1")]
    fn wrong_dimension_panics() {
        KdTree::new(Matrix::zeros(3, 2)).k_nearest(&[0.0], 1, Distance::Euclidean);
    }
}
