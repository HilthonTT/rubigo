//! k-nearest neighbours: k-d tree versus brute-force search, then classification and
//! regression with uniform and distance weights.
//!
//! Run with `cargo run --release -p rubigo-neighbors --example knn`.

use std::time::Instant;

use rubigo_core::datasets::{make_friedman1, make_moons};
use rubigo_core::metrics::{accuracy, r2_score};
use rubigo_core::prelude::*;
use rubigo_neighbors::{
    BruteForce, KNeighborsClassifier, KNeighborsRegressor, KdTree, NearestCentroid,
    NearestNeighbors, Weights,
};

fn time_queries(name: &str, searcher: &dyn NearestNeighbors, queries: &Matrix) -> Vec<usize> {
    let start = Instant::now();
    let nearest: Vec<usize> = queries
        .iter_rows()
        .map(|q| searcher.k_nearest(q, 5, Distance::Euclidean)[0].0)
        .collect();
    println!(
        "{name:<12} {} queries in {:>8.2?}",
        queries.rows(),
        start.elapsed()
    );
    nearest
}

fn main() -> Result<()> {
    let mut rng = Rng::new(1);
    let points = Matrix::from_fn(20_000, 3, |_, _| rng.uniform(0.0, 100.0));
    let queries = Matrix::from_fn(2_000, 3, |_, _| rng.uniform(0.0, 100.0));

    let start = Instant::now();
    let tree = KdTree::new(points.clone());
    println!(
        "built a k-d tree of depth {} in {:.2?}",
        tree.depth(),
        start.elapsed()
    );
    let from_tree = time_queries("k-d tree", &tree, &queries);
    let from_scan = time_queries("brute force", &BruteForce::new(points), &queries);
    assert_eq!(from_tree, from_scan, "both searches are exact");

    let (train, test) = make_moons(1_000, 0.25, 3).train_test_split(0.3, &mut rng);
    for weights in [Weights::Uniform, Weights::Distance] {
        let model = KNeighborsClassifier::params()
            .k(15)
            .weights(weights)
            .fit(&train)?;
        let acc = accuracy(test.targets(), &model.predict(test.records()));
        println!("moons, k = 15, {weights:?} weights: accuracy {acc:.3}");
    }
    let centroid = NearestCentroid::params().fit(&train)?;
    let acc = accuracy(test.targets(), &centroid.predict(test.records()));
    println!("moons, nearest centroid:           accuracy {acc:.3}");

    let (train, test) = make_friedman1(2_000, 5, 0.5, 4).train_test_split(0.25, &mut rng);
    for k in [1, 5, 15] {
        let model = KNeighborsRegressor::params()
            .k(k)
            .weights(Weights::Distance)
            .fit(&train)?;
        let r2 = r2_score(test.targets(), &model.predict(test.records()));
        println!("friedman #1, k = {k:>2}: R² {r2:.3}");
    }
    Ok(())
}
