//! Compares a decision tree, a random forest and gradient boosting on noisy moons
//! (classification) and Friedman #1 (regression), and prints a small tree.
//!
//! ```text
//! cargo run --release -p rubigo-trees --example compare_trees
//! ```

use std::time::Instant;

use rubigo_core::datasets::{make_friedman1, make_moons};
use rubigo_core::metrics::{accuracy, r2_score};
use rubigo_core::prelude::*;
use rubigo_trees::{
    DecisionTreeClassifier, DecisionTreeRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
};

fn main() -> Result<()> {
    let mut rng = Rng::new(42);

    println!("Classification: make_moons(1000, noise 0.3), 25% held out");
    let (train, test) = make_moons(1000, 0.3, 1).train_test_split(0.25, &mut rng);
    let score = |predicted: Vec<usize>| accuracy(test.targets(), &predicted);

    let start = Instant::now();
    let tree = DecisionTreeClassifier::params().fit(&train)?;
    let tree_time = start.elapsed();
    let start = Instant::now();
    let forest = RandomForestClassifier::params().seed(7).fit(&train)?;
    let forest_time = start.elapsed();
    let start = Instant::now();
    let boosting = GradientBoostingClassifier::params().fit(&train)?;
    let boosting_time = start.elapsed();

    println!(
        "  decision tree      accuracy {:.3}  ({} leaves, depth {}, {tree_time:.1?})",
        score(tree.predict(test.records())),
        tree.n_leaves(),
        tree.depth()
    );
    println!(
        "  random forest      accuracy {:.3}  (OOB {:.3}, {forest_time:.1?})",
        score(forest.predict(test.records())),
        forest.oob_score().unwrap_or(f64::NAN)
    );
    println!(
        "  gradient boosting  accuracy {:.3}  (train log-loss {:.3}, {boosting_time:.1?})",
        score(boosting.predict(test.records())),
        boosting.train_loss().last().copied().unwrap_or(f64::NAN)
    );

    let small = DecisionTreeClassifier::params()
        .max_depth(Some(3))
        .fit(&train)?;
    let classes = ["upper moon".to_string(), "lower moon".to_string()];
    println!(
        "\nA depth-3 tree:\n{}",
        small.render(&train.feature_names(), &classes)
    );

    println!("Regression: make_friedman1(1000, 10 features, noise 1), 25% held out");
    let names: Vec<String> = (0..10).map(|i| format!("x{i}")).collect();
    let (train, test) = make_friedman1(1000, 10, 1.0, 2).train_test_split(0.25, &mut rng);
    let r2 = |predicted: Vec<f64>| r2_score(test.targets(), &predicted);

    let tree = DecisionTreeRegressor::params()
        .min_samples_leaf(5)
        .fit(&train)?;
    let forest = RandomForestRegressor::params().seed(7).fit(&train)?;
    let boosting = GradientBoostingRegressor::params().fit(&train)?;
    println!(
        "  decision tree      R² {:.3}",
        r2(tree.predict(test.records()))
    );
    println!(
        "  random forest      R² {:.3}",
        r2(forest.predict(test.records()))
    );
    println!(
        "  gradient boosting  R² {:.3}",
        r2(boosting.predict(test.records()))
    );

    println!("\nForest feature importances (only x0–x4 drive the target):");
    for (name, importance) in names.iter().zip(forest.feature_importances()) {
        let bar = "#".repeat((importance * 100.0).round() as usize);
        println!("  {name:>3} {importance:.3} {bar}");
    }
    Ok(())
}
