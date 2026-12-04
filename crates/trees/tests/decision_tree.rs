use rubigo_core::datasets::{make_friedman1, make_moons};
use rubigo_core::metrics::{accuracy, r2_score};
use rubigo_core::prelude::*;
use rubigo_trees::{DecisionTreeClassifier, DecisionTreeRegressor, MaxFeatures, SplitCriterion};

/// The four XOR corners, each repeated five times: class 1 when exactly one coordinate
/// is positive. No single axis-aligned split reduces the impurity.
fn xor_corners() -> Dataset<usize> {
    let mut rows = Vec::new();
    let mut targets = Vec::new();
    for _ in 0..5 {
        for (x, y) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
            rows.push([x, y]);
            targets.push(usize::from((x > 0.0) != (y > 0.0)));
        }
    }
    Dataset::new(Matrix::from_rows(&rows), targets)
}

/// A 10 × 10 grid labelled like XOR: every first split has zero gain.
fn xor_grid() -> Dataset<usize> {
    let mut rows = Vec::new();
    let mut targets = Vec::new();
    for i in 0..10 {
        for j in 0..10 {
            let (x, y) = (i as f64 - 4.5, j as f64 - 4.5);
            rows.push([x, y]);
            targets.push(usize::from((x > 0.0) != (y > 0.0)));
        }
    }
    Dataset::new(Matrix::from_rows(&rows), targets)
}

fn names(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| s.to_string()).collect()
}

#[test]
fn fits_xor_perfectly_with_two_levels() {
    let grid = xor_grid();
    let tree = DecisionTreeClassifier::params().fit(&grid).unwrap();
    assert_eq!(tree.predict(grid.records()), grid.targets());

    let data = xor_corners();
    for criterion in [SplitCriterion::Gini, SplitCriterion::Entropy] {
        let tree = DecisionTreeClassifier::params()
            .criterion(criterion)
            .fit(&data)
            .unwrap();
        assert_eq!(tree.predict(data.records()), data.targets());
        assert_eq!(tree.depth(), 2);
        assert_eq!(tree.n_leaves(), 4);
        assert_eq!(tree.n_nodes(), 7);
    }
}

#[test]
fn max_depth_is_respected() {
    let data = make_moons(300, 0.3, 1);
    for depth in 1..=6 {
        let tree = DecisionTreeClassifier::params()
            .max_depth(Some(depth))
            .fit(&data)
            .unwrap();
        assert!(tree.depth() <= depth);
        assert!(tree.n_leaves() <= 1 << depth);
    }
    let stump = DecisionTreeClassifier::params()
        .max_depth(Some(1))
        .fit(&data)
        .unwrap();
    assert_eq!((stump.depth(), stump.n_leaves()), (1, 2));
}

#[test]
fn unlimited_tree_memorises_distinct_records() {
    let data = make_moons(300, 0.3, 2);
    let tree = DecisionTreeClassifier::params().fit(&data).unwrap();
    assert_eq!(accuracy(data.targets(), &tree.predict(data.records())), 1.0);
}

#[test]
fn leaves_respect_min_samples() {
    let data = make_moons(200, 0.3, 3);
    let tree = DecisionTreeClassifier::params()
        .min_samples_leaf(40)
        .fit(&data)
        .unwrap();
    assert!(tree.n_leaves() <= 200 / 40);
    // With 50 records per leaf at least, probabilities are multiples of 1/n ≥ 1/200.
    let proba = tree.predict_proba(data.records());
    for row in proba.iter_rows() {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    let no_split = DecisionTreeClassifier::params()
        .min_samples_split(201)
        .fit(&data)
        .unwrap();
    assert_eq!(no_split.n_leaves(), 1);
}

#[test]
fn min_impurity_decrease_prunes_weak_splits() {
    let data = make_moons(200, 0.3, 4);
    let full = DecisionTreeClassifier::params().fit(&data).unwrap();
    let pruned = DecisionTreeClassifier::params()
        .min_impurity_decrease(0.01)
        .fit(&data)
        .unwrap();
    assert!(pruned.n_leaves() < full.n_leaves());
    let none = DecisionTreeClassifier::params()
        .min_impurity_decrease(1.0)
        .fit(&data)
        .unwrap();
    assert_eq!(none.n_leaves(), 1);
}

#[test]
fn leaf_probabilities_are_class_frequencies() {
    // Weighted Gini of the candidate stumps: 2.4 after x = 1, 2.83 after x = 2, but 2.0
    // after x = 10, where the right side {2, 2, 2} is pure.
    let x = Matrix::from_rows(&[[0.0], [1.0], [2.0], [10.0], [11.0], [12.0], [13.0]]);
    let data = Dataset::new(x, vec![0, 0, 1, 1, 2, 2, 2]);
    let stump = DecisionTreeClassifier::params()
        .max_depth(Some(1))
        .fit(&data)
        .unwrap();
    let proba = stump.predict_proba(&Matrix::from_rows(&[[-5.0], [10.4], [10.6]]));
    let expected = [[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]];
    for (row, want) in proba.iter_rows().zip(expected) {
        for (p, w) in row.iter().zip(want) {
            assert!((p - w).abs() < 1e-12, "{row:?} vs {want:?}");
        }
    }
    // The threshold is the midpoint between 10 and 11.
    assert!(stump.render(&[], &[]).contains("|--- x0 <= 10.5\n"));
}

#[test]
fn single_class_gives_one_leaf() {
    let data = Dataset::new(Matrix::from_fn(10, 2, |r, c| (r * c) as f64), vec![3; 10]);
    let tree = DecisionTreeClassifier::params().fit(&data).unwrap();
    assert_eq!((tree.n_leaves(), tree.depth(), tree.n_classes()), (1, 0, 4));
    assert_eq!(tree.predict(data.records()), vec![3; 10]);
    assert_eq!(tree.feature_importances(), vec![0.0, 0.0]);
}

#[test]
fn constant_features_and_duplicates_cannot_be_split() {
    let data = Dataset::new(Matrix::filled(6, 3, 1.5), vec![0, 1, 1, 0, 1, 1]);
    let tree = DecisionTreeClassifier::params().fit(&data).unwrap();
    assert_eq!(tree.n_leaves(), 1);
    assert_eq!(tree.predict(&Matrix::zeros(1, 3)), vec![1]);
    let proba = tree.predict_proba(&Matrix::zeros(1, 3));
    assert!((proba[(0, 1)] - 2.0 / 3.0).abs() < 1e-12);

    // Repeated values: only the boundary between distinct values can be a threshold.
    let x = Matrix::from_rows(&[[1.0], [1.0], [1.0], [2.0], [2.0]]);
    let tree = DecisionTreeClassifier::params()
        .fit(&Dataset::new(x, vec![0, 0, 1, 1, 1]))
        .unwrap();
    assert_eq!(tree.n_leaves(), 2);
    assert_eq!(
        tree.predict(&Matrix::from_rows(&[[1.0], [2.0]])),
        vec![0, 1]
    );
}

#[test]
fn importances_go_to_the_informative_feature() {
    let x = Matrix::from_fn(100, 3, |r, c| match c {
        0 => r as f64,
        1 => ((r * 37) % 11) as f64,
        _ => 0.0,
    });
    let y = (0..100).map(|r| usize::from(r >= 50)).collect();
    let tree = DecisionTreeClassifier::params()
        .fit(&Dataset::new(x, y))
        .unwrap();
    assert_eq!(tree.feature_importances(), vec![1.0, 0.0, 0.0]);

    let xor = DecisionTreeClassifier::params().fit(&xor_grid()).unwrap();
    let importances = xor.feature_importances();
    assert!((importances.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(importances[0] > 0.0 && importances[1] > 0.0);
}

#[test]
fn render_looks_like_export_text() {
    let tree = DecisionTreeClassifier::params()
        .fit(&xor_corners())
        .unwrap();
    let text = tree.render(&names(&["x", "y"]), &names(&["same", "different"]));
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 10, "{text}");
    assert!(lines[0].starts_with("|--- "), "{text}");
    assert!(lines[0].contains(" <= 0"), "{text}");
    assert!(lines[1].starts_with("|   |--- "), "{text}");
    assert!(lines[2].starts_with("|   |   |--- class: "), "{text}");
    assert!(text.contains("class: same (5 samples, p = 1.00)"), "{text}");
    assert!(
        text.contains("class: different (5 samples, p = 1.00)"),
        "{text}"
    );
    assert_eq!(text.matches(" >  ").count(), 3, "{text}");
}

#[test]
fn feature_subsampling_is_seeded() {
    let data = make_moons(200, 0.3, 5);
    let fit = |seed| {
        DecisionTreeClassifier::params()
            .max_features(MaxFeatures::Count(1))
            .seed(seed)
            .fit(&data)
            .unwrap()
    };
    assert_eq!(fit(1), fit(1));
    assert!((0..5).any(|s| fit(s) != fit(s + 5)));
}

#[test]
fn invalid_classifier_params_are_rejected() {
    let data = xor_grid();
    let p = DecisionTreeClassifier::params;
    assert!(p().max_depth(Some(0)).fit(&data).is_err());
    assert!(p().min_samples_split(1).fit(&data).is_err());
    assert!(p().min_samples_leaf(0).fit(&data).is_err());
    assert!(p().min_impurity_decrease(-0.1).fit(&data).is_err());
    assert!(p().min_impurity_decrease(f64::NAN).fit(&data).is_err());
    assert!(
        p().max_features(MaxFeatures::Fraction(1.5))
            .fit(&data)
            .is_err()
    );
    assert!(p().max_features(MaxFeatures::Count(0)).fit(&data).is_err());
    assert!(p().max_features(MaxFeatures::Count(3)).fit(&data).is_err());
    assert!(p().check().is_ok());
}

#[test]
fn invalid_data_is_an_error() {
    let empty = Dataset::new(Matrix::zeros(0, 2), Vec::<usize>::new());
    assert!(DecisionTreeClassifier::params().fit(&empty).is_err());
    let nan = Dataset::new(Matrix::from_rows(&[[f64::NAN], [1.0]]), vec![0, 1]);
    assert!(DecisionTreeClassifier::params().fit(&nan).is_err());
    let bad_target = Dataset::new(Matrix::from_rows(&[[0.0], [1.0]]), vec![0.0, f64::INFINITY]);
    assert!(DecisionTreeRegressor::params().fit(&bad_target).is_err());
}

#[test]
#[should_panic(expected = "features")]
fn classifier_checks_the_feature_count() {
    let tree = DecisionTreeClassifier::params().fit(&xor_grid()).unwrap();
    tree.predict(&Matrix::zeros(1, 3));
}

#[test]
fn regression_stump_has_known_split_and_values() {
    let x = Matrix::from_rows(&[[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]);
    let data = Dataset::new(x, vec![1.0, 2.0, 3.0, 10.0, 11.0, 12.0]);
    let stump = DecisionTreeRegressor::params()
        .max_depth(Some(1))
        .fit(&data)
        .unwrap();
    assert_eq!(
        stump.predict(&Matrix::from_rows(&[[0.0], [3.4], [3.6], [9.0]])),
        vec![2.0, 2.0, 11.0, 11.0]
    );
    assert_eq!(
        stump.render(&names(&["size"])),
        "|--- size <= 3.5\n|   |--- value: 2.0000 (3 samples)\n|--- size >  3.5\n|   |--- value: 11.0000 (3 samples)\n"
    );
    let full = DecisionTreeRegressor::params().fit(&data).unwrap();
    assert_eq!(full.predict(data.records()), data.targets());
    assert_eq!(full.n_leaves(), 6);
}

#[test]
fn regression_handles_constant_targets_and_duplicates() {
    let x = Matrix::from_fn(20, 2, |r, c| (r + c) as f64);
    let tree = DecisionTreeRegressor::params()
        .fit(&Dataset::new(x, vec![4.25; 20]))
        .unwrap();
    assert_eq!(tree.n_leaves(), 1);
    assert_eq!(tree.predict(&Matrix::zeros(1, 2)), vec![4.25]);

    let dupes = Dataset::new(Matrix::filled(4, 1, 2.0), vec![1.0, 2.0, 3.0, 4.0]);
    let tree = DecisionTreeRegressor::params().fit(&dupes).unwrap();
    assert_eq!(tree.n_leaves(), 1);
    assert_eq!(tree.predict(&Matrix::zeros(1, 1)), vec![2.5]);
}

#[test]
fn regression_tree_learns_friedman1() {
    let (train, test) = make_friedman1(800, 8, 0.0, 6).split(0.75);
    let tree = DecisionTreeRegressor::params()
        .min_samples_leaf(3)
        .fit(&train)
        .unwrap();
    let r2 = r2_score(test.targets(), &tree.predict(test.records()));
    assert!(r2 > 0.5, "R² {r2}");
    let importances = tree.feature_importances();
    let noise = importances[5..].iter().copied().fold(0.0, f64::max);
    for informative in [0, 1, 3] {
        assert!(importances[informative] > noise, "{importances:?}");
    }
}

#[test]
#[should_panic(expected = "features")]
fn regressor_checks_the_feature_count() {
    let data = Dataset::new(Matrix::from_rows(&[[0.0], [1.0]]), vec![0.0, 1.0]);
    let tree = DecisionTreeRegressor::params().fit(&data).unwrap();
    tree.predict(&Matrix::zeros(1, 2));
}

/// Fits a depth-2 regression tree on `x = 0, 1, …` and checks it reproduces `y` (up to
/// rounding), which the best depth-2 tree does for these targets.
fn assert_depth_two_tree_is_exact(y: Vec<f64>) {
    let x = Matrix::from_fn(y.len(), 1, |i, _| i as f64);
    let data = Dataset::new(x.clone(), y.clone());
    let tree = DecisionTreeRegressor::params()
        .max_depth(Some(2))
        .fit(&data)
        .unwrap();
    for (p, t) in tree.predict(&x).iter().zip(&y) {
        assert!((p - t).abs() < 1e-6, "predicted {p}, target {t}");
    }
}

#[test]
fn regressor_resolves_small_differences_on_large_targets() {
    // The right half sits at 1e9 and steps by 1 at x = 15. Variances computed around the
    // global mean lose that step to cancellation in Σy².
    let y = (0..20)
        .map(|i| match i {
            0..10 => 0.0,
            10..15 => 1e9,
            _ => 1e9 + 1.0,
        })
        .collect();
    assert_depth_two_tree_is_exact(y);
}

#[test]
fn regressor_is_not_blinded_by_an_outlier() {
    // Once the outlier is split off, the rest is a clean 0/1 step at x = 5.5.
    let y = (0..12)
        .map(|i| match i {
            0 => 1e9,
            1..6 => 0.0,
            _ => 1.0,
        })
        .collect();
    assert_depth_two_tree_is_exact(y);
}
