//! The nearest-neighbour search interface and the brute-force searcher.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rubigo_core::{Distance, Matrix};

/// A neighbour: the row index of the point in the searched matrix, and its distance.
pub type Neighbor = (usize, f64);

/// Finds the stored points closest to a query point.
///
/// Results are sorted by distance, ties broken by the lower index, so every
/// implementation returns exactly the same neighbours for the same query.
pub trait NearestNeighbors {
    /// Number of stored points.
    fn len(&self) -> usize;

    /// Whether no points are stored.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of features (coordinates) per point.
    fn n_features(&self) -> usize;

    /// The `k` points closest to `point` (all of them when `k` exceeds [`Self::len`]).
    ///
    /// # Panics
    ///
    /// If `point` does not have [`Self::n_features`] coordinates.
    fn k_nearest(&self, point: &[f64], k: usize, distance: Distance) -> Vec<Neighbor>;

    /// Every point at distance ≤ `radius` from `point`.
    ///
    /// # Panics
    ///
    /// If `point` does not have [`Self::n_features`] coordinates.
    fn within_radius(&self, point: &[f64], radius: f64, distance: Distance) -> Vec<Neighbor>;
}

/// Checks every stored point: O(n) per query, but works for any metric and any
/// dimension, and has no build cost.
#[derive(Clone, Debug, PartialEq)]
pub struct BruteForce {
    points: Matrix,
}

impl BruteForce {
    /// Stores `points`, one per row.
    pub fn new(points: Matrix) -> Self {
        Self { points }
    }

    /// The stored points.
    pub fn points(&self) -> &Matrix {
        &self.points
    }
}

impl NearestNeighbors for BruteForce {
    fn len(&self) -> usize {
        self.points.rows()
    }

    fn n_features(&self) -> usize {
        self.points.cols()
    }

    fn k_nearest(&self, point: &[f64], k: usize, distance: Distance) -> Vec<Neighbor> {
        assert_point(point, self.n_features());
        let mut best = KBest::new(k);
        for (i, row) in self.points.iter_rows().enumerate() {
            best.offer(i, distance.distance(point, row));
        }
        best.into_sorted()
    }

    fn within_radius(&self, point: &[f64], radius: f64, distance: Distance) -> Vec<Neighbor> {
        assert_point(point, self.n_features());
        let mut found: Vec<Neighbor> = self
            .points
            .iter_rows()
            .enumerate()
            .map(|(i, row)| (i, distance.distance(point, row)))
            .filter(|&(_, d)| d <= radius)
            .collect();
        sort_neighbors(&mut found);
        found
    }
}

#[track_caller]
pub(crate) fn assert_point(point: &[f64], features: usize) {
    assert_eq!(
        point.len(),
        features,
        "the searcher holds points with {features} features but the query has {}",
        point.len()
    );
}

/// Sorts by distance, then index.
pub(crate) fn sort_neighbors(neighbors: &mut [Neighbor]) {
    neighbors.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
}

/// A neighbour ordered by `(distance, index)`, so a max-heap keeps the worst on top.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    distance: f64,
    index: usize,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then(self.index.cmp(&other.index))
    }
}

/// The `k` best candidates seen so far, in a bounded max-heap.
pub(crate) struct KBest {
    k: usize,
    heap: BinaryHeap<Candidate>,
}

impl KBest {
    pub fn new(k: usize) -> Self {
        Self {
            k,
            heap: BinaryHeap::with_capacity(k.saturating_add(1).min(1024)),
        }
    }

    /// Keeps the candidate if it is among the `k` best so far.
    pub fn offer(&mut self, index: usize, distance: f64) {
        let candidate = Candidate { distance, index };
        if self.heap.len() < self.k {
            self.heap.push(candidate);
        } else if let Some(mut worst) = self.heap.peek_mut()
            && candidate < *worst
        {
            *worst = candidate;
        }
    }

    /// The distance a candidate must beat (or tie) to be kept; infinite until full.
    pub fn threshold(&self) -> f64 {
        if self.heap.len() < self.k {
            f64::INFINITY
        } else {
            self.heap.peek().map_or(f64::NEG_INFINITY, |c| c.distance)
        }
    }

    pub fn into_sorted(self) -> Vec<Neighbor> {
        self.heap
            .into_sorted_vec()
            .into_iter()
            .map(|c| (c.index, c.distance))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brute_force_known_answers() {
        let points = Matrix::from_rows(&[[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 3.0]]);
        let search = BruteForce::new(points);
        assert_eq!(search.len(), 4);
        let near = search.k_nearest(&[0.1, 0.0], 2, Distance::Euclidean);
        assert_eq!(near.iter().map(|n| n.0).collect::<Vec<_>>(), vec![0, 1]);
        assert!((near[0].1 - 0.1).abs() < 1e-12);
        let all = search.k_nearest(&[0.0, 0.0], 10, Distance::Manhattan);
        assert_eq!(all, vec![(0, 0.0), (1, 1.0), (2, 2.0), (3, 6.0)]);
        assert!(
            search
                .k_nearest(&[0.0, 0.0], 0, Distance::Euclidean)
                .is_empty()
        );
        let ball = search.within_radius(&[0.0, 0.0], 2.0, Distance::Euclidean);
        assert_eq!(ball, vec![(0, 0.0), (1, 1.0), (2, 2.0)]);
    }

    #[test]
    fn ties_go_to_the_lower_index() {
        let points = Matrix::from_rows(&[[1.0], [-1.0], [1.0], [-1.0]]);
        let search = BruteForce::new(points);
        let near = search.k_nearest(&[0.0], 3, Distance::Euclidean);
        assert_eq!(near, vec![(0, 1.0), (1, 1.0), (2, 1.0)]);
    }

    #[test]
    fn heap_threshold() {
        let mut best = KBest::new(2);
        assert_eq!(best.threshold(), f64::INFINITY);
        best.offer(0, 3.0);
        best.offer(1, 1.0);
        assert_eq!(best.threshold(), 3.0);
        best.offer(2, 2.0);
        assert_eq!(best.threshold(), 2.0);
        assert_eq!(best.into_sorted(), vec![(1, 1.0), (2, 2.0)]);
    }

    #[test]
    #[should_panic(expected = "query has 3")]
    fn wrong_dimension_panics() {
        BruteForce::new(Matrix::zeros(2, 2)).k_nearest(&[0.0; 3], 1, Distance::Euclidean);
    }
}
