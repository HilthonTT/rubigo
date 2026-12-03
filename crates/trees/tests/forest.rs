use rubigo_core::datasets::{make_blobs, make_friedman1, make_moons};
use rubigo_core::metrics::{accuracy, r2_score};
use rubigo_core::prelude::*;
use rubigo_trees::{
    DecisionTreeClassifier, MaxFeatures, RandomForestClassifier, RandomForestRegressor,
};

#[test]
fn forest_beats_a_single_tree_on_noisy_moons() {
    let (train, test) = make_moons(600, 0.35, 1).split(0.5);
    let tree = DecisionTreeClassifier::params().fit(&train).unwrap();
    let forest = RandomForestClassifier::params()
        .n_trees(60)
        .seed(2)
        .fit(&train)
        .unwrap();
    let tree_acc = accuracy(test.targets(), &tree.predict(test.records()));
    let forest_acc = accuracy(test.targets(), &forest.predict(test.records()));
    assert!(
        forest_acc > tree_acc,
        "forest {forest_acc} vs tree {tree_acc}"
    );
    assert!(forest_acc > 0.8, "forest {forest_acc}");

    let oob = forest.oob_score().unwrap();
    assert!(
        (oob - forest_acc).abs() < 0.08,
        "oob {oob} vs test {forest_acc}"
    );
    assert_eq!(forest.n_trees(), 60);
}

#[test]
fn forest_is_identical_for_any_thread_count() {
    let data = make_moons(300, 0.3, 3);
    let fit = |threads| {
        RandomForestClassifier::params()
            .n_trees(23)
            .seed(9)
            .threads(threads)
            .fit(&data)
            .unwrap()
    };
    let single = fit(Some(1));
    assert_eq!(single, fit(Some(3)));
    assert_eq!(single, fit(Some(64)));
    assert_eq!(single, fit(None));

    let regression = make_friedman1(200, 5, 0.5, 3);
    let fit = |threads| {
        RandomForestRegressor::params()
            .n_trees(15)
            .max_features(MaxFeatures::Fraction(0.6))
            .threads(threads)
            .fit(&regression)
            .unwrap()
    };
    assert_eq!(fit(Some(1)), fit(Some(4)));
}

#[test]
fn seeds_change_the_forest() {
    let data = make_moons(200, 0.3, 4);
    let fit = |seed| {
        RandomForestClassifier::params()
            .n_trees(5)
            .seed(seed)
            .fit(&data)
            .unwrap()
    };
    assert_eq!(fit(1), fit(1));
    assert_ne!(fit(1), fit(2));
}

#[test]
fn multiclass_probabilities_are_averaged() {
    let data = make_blobs(300, 4, 3, 1.5, 5);
    let forest = RandomForestClassifier::params()
        .n_trees(30)
        .max_depth(Some(6))
        .fit(&data)
        .unwrap();
    let proba = forest.predict_proba(data.records());
    assert_eq!(proba.shape(), (300, 4));
    for row in proba.iter_rows() {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
    assert!(accuracy(data.targets(), &forest.predict(data.records())) > 0.95);
    let importances = forest.feature_importances();
    assert!((importances.iter().sum::<f64>() - 1.0).abs() < 1e-9);
}

#[test]
fn oob_needs_bootstrap() {
    let data = make_moons(100, 0.2, 6);
    let forest = RandomForestClassifier::params()
        .n_trees(5)
        .bootstrap(false)
        .fit(&data)
        .unwrap();
    assert_eq!(forest.oob_score(), None);
    // Without bootstrap or feature sampling every tree is the same full tree.
    let all = RandomForestClassifier::params()
        .n_trees(3)
        .bootstrap(false)
        .max_features(MaxFeatures::All)
        .fit(&data)
        .unwrap();
    assert!(all.trees().windows(2).all(|w| w[0] == w[1]));
}

#[test]
fn single_class_forest() {
    let data = Dataset::new(Matrix::from_fn(12, 2, |r, c| (r + c) as f64), vec![0; 12]);
    let forest = RandomForestClassifier::params()
        .n_trees(4)
        .fit(&data)
        .unwrap();
    assert_eq!(forest.predict(data.records()), vec![0; 12]);
    assert_eq!(forest.feature_importances(), vec![0.0, 0.0]);
    assert_eq!(forest.oob_score(), Some(1.0));
}

#[test]
fn regressor_learns_friedman1_and_finds_informative_features() {
    let (train, test) = make_friedman1(600, 10, 0.5, 7).split(0.75);
    let forest = RandomForestRegressor::params()
        .n_trees(40)
        .seed(1)
        .fit(&train)
        .unwrap();
    let r2 = r2_score(test.targets(), &forest.predict(test.records()));
    assert!(r2 > 0.75, "R² {r2}");
    let oob = forest.oob_score().unwrap();
    assert!(oob > 0.7, "oob {oob}");

    let importances = forest.feature_importances();
    let informative = importances[..5].iter().copied().fold(f64::MAX, f64::min);
    let noise = importances[5..].iter().copied().fold(0.0, f64::max);
    assert!(informative > noise, "{importances:?}");
}

#[test]
fn invalid_forest_params_are_rejected() {
    let data = make_moons(20, 0.1, 8);
    assert!(
        RandomForestClassifier::params()
            .n_trees(0)
            .fit(&data)
            .is_err()
    );
    assert!(
        RandomForestClassifier::params()
            .threads(Some(0))
            .fit(&data)
            .is_err()
    );
    assert!(
        RandomForestClassifier::params()
            .min_samples_leaf(0)
            .fit(&data)
            .is_err()
    );
    let regression = make_friedman1(20, 5, 0.0, 8);
    assert!(
        RandomForestRegressor::params()
            .n_trees(0)
            .fit(&regression)
            .is_err()
    );
    assert!(
        RandomForestRegressor::params()
            .max_features(MaxFeatures::Count(6))
            .fit(&regression)
            .is_err()
    );
}

#[test]
#[should_panic(expected = "features")]
fn forest_checks_the_feature_count() {
    let data = make_moons(30, 0.1, 9);
    let forest = RandomForestClassifier::params()
        .n_trees(2)
        .fit(&data)
        .unwrap();
    forest.predict(&Matrix::zeros(1, 3));
}
