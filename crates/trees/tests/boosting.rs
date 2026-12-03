use rubigo_core::datasets::{make_blobs, make_friedman1, make_moons};
use rubigo_core::metrics::{accuracy, log_loss, r2_score};
use rubigo_core::prelude::*;
use rubigo_trees::{GradientBoostingClassifier, GradientBoostingRegressor};

#[test]
fn regressor_reaches_high_r2_on_friedman1() {
    let (train, test) = make_friedman1(800, 10, 0.5, 1).split(0.75);
    let model = GradientBoostingRegressor::params().fit(&train).unwrap();
    let r2 = r2_score(test.targets(), &model.predict(test.records()));
    assert!(r2 > 0.8, "R² {r2}");

    let loss = model.train_loss();
    assert_eq!(loss.len(), 100);
    assert!(loss.windows(2).all(|w| w[1] <= w[0] + 1e-12));

    let importances = model.feature_importances();
    let informative = importances[..5].iter().copied().fold(f64::MAX, f64::min);
    let noise = importances[5..].iter().copied().fold(0.0, f64::max);
    assert!(informative > noise, "{importances:?}");
    assert!((importances.iter().sum::<f64>() - 1.0).abs() < 1e-9);
}

#[test]
fn one_full_step_stump_is_exact_on_a_step() {
    let x = Matrix::from_rows(&[[1.0], [2.0], [3.0], [4.0]]);
    let data = Dataset::new(x, vec![1.0, 1.0, 5.0, 5.0]);
    let model = GradientBoostingRegressor::params()
        .n_estimators(1)
        .learning_rate(1.0)
        .max_depth(1)
        .fit(&data)
        .unwrap();
    assert_eq!(model.init(), 3.0);
    assert_eq!(model.predict(data.records()), data.targets());
    assert_eq!(model.train_loss(), [0.0]);
}

#[test]
fn binary_newton_step_has_the_known_value() {
    // Balanced and separable: the prior log-odds is 0, every p is ½, so each leaf's
    // Newton step is Σ(±½) / Σ¼ = ±2.
    let x = Matrix::from_rows(&[[0.0], [1.0], [2.0], [3.0]]);
    let data = Dataset::new(x, vec![0, 0, 1, 1]);
    let model = GradientBoostingClassifier::params()
        .n_estimators(1)
        .learning_rate(1.0)
        .fit(&data)
        .unwrap();
    assert_eq!(model.init(), [0.0]);
    let raw = model.decision_function(data.records());
    assert_eq!(raw.shape(), (4, 1));
    for (r, want) in raw.iter_rows().zip([-2.0, -2.0, 2.0, 2.0]) {
        assert!((r[0] - want).abs() < 1e-12, "{r:?}");
    }
    let proba = model.predict_proba(data.records());
    let p = 1.0 / (1.0 + (-2.0f64).exp());
    assert!((proba[(3, 1)] - p).abs() < 1e-12);
    assert!((proba[(0, 0)] - p).abs() < 1e-12);
}

#[test]
fn binary_classifier_learns_moons() {
    let (train, test) = make_moons(500, 0.25, 2).split(0.7);
    let model = GradientBoostingClassifier::params().fit(&train).unwrap();
    let acc = accuracy(test.targets(), &model.predict(test.records()));
    assert!(acc > 0.9, "accuracy {acc}");
    let proba = model.predict_proba(test.records());
    assert!(log_loss(test.targets(), &proba) < 0.35);
    let loss = model.train_loss();
    assert!(loss[loss.len() - 1] < loss[0] / 2.0, "{loss:?}");
}

#[test]
fn multiclass_classifier_uses_one_tree_per_class() {
    let (train, test) = make_blobs(400, 3, 4, 2.0, 3).split(0.75);
    let model = GradientBoostingClassifier::params()
        .n_estimators(40)
        .fit(&train)
        .unwrap();
    assert_eq!(model.stages().len(), 40);
    assert!(model.stages().iter().all(|s| s.len() == 3));
    assert_eq!(model.decision_function(test.records()).cols(), 3);
    let proba = model.predict_proba(test.records());
    for row in proba.iter_rows() {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
    let acc = accuracy(test.targets(), &model.predict(test.records()));
    assert!(acc > 0.95, "accuracy {acc}");
}

#[test]
fn subsampling_is_seeded_and_still_learns() {
    let data = make_friedman1(300, 5, 0.3, 4);
    let fit = |seed| {
        GradientBoostingRegressor::params()
            .n_estimators(30)
            .subsample(0.5)
            .min_samples_leaf(5)
            .seed(seed)
            .fit(&data)
            .unwrap()
    };
    assert_eq!(fit(1), fit(1));
    assert_ne!(fit(1), fit(2));
    let r2 = r2_score(data.targets(), &fit(1).predict(data.records()));
    assert!(r2 > 0.8, "R² {r2}");

    let moons = make_moons(200, 0.2, 4);
    let clf = GradientBoostingClassifier::params()
        .subsample(0.6)
        .seed(3)
        .fit(&moons)
        .unwrap();
    assert!(accuracy(moons.targets(), &clf.predict(moons.records())) > 0.95);
}

#[test]
fn missing_classes_keep_scores_finite() {
    // Labels 0 and 2 only: class 1 has a zero prior.
    let x = Matrix::from_fn(20, 1, |r, _| r as f64);
    let y = (0..20).map(|r| if r < 10 { 0 } else { 2 }).collect();
    let model = GradientBoostingClassifier::params()
        .n_estimators(10)
        .fit(&Dataset::new(x.clone(), y))
        .unwrap();
    let proba = model.predict_proba(&x);
    assert!(proba.is_finite());
    assert_eq!(
        model.predict(&Matrix::from_rows(&[[0.0], [19.0]])),
        vec![0, 2]
    );
}

#[test]
fn invalid_boosting_input_is_rejected() {
    let data = make_friedman1(30, 5, 0.0, 5);
    let p = GradientBoostingRegressor::params;
    assert!(p().n_estimators(0).fit(&data).is_err());
    assert!(p().learning_rate(0.0).fit(&data).is_err());
    assert!(p().learning_rate(f64::NAN).fit(&data).is_err());
    assert!(p().max_depth(0).fit(&data).is_err());
    assert!(p().subsample(0.0).fit(&data).is_err());
    assert!(p().subsample(1.5).fit(&data).is_err());
    assert!(p().min_samples_leaf(0).fit(&data).is_err());

    let one_class = Dataset::new(Matrix::zeros(5, 2), vec![0; 5]);
    assert!(
        GradientBoostingClassifier::params()
            .fit(&one_class)
            .is_err()
    );
    let nan = Dataset::new(Matrix::from_rows(&[[f64::NAN], [0.0]]), vec![0, 1]);
    assert!(GradientBoostingClassifier::params().fit(&nan).is_err());
}

#[test]
#[should_panic(expected = "features")]
fn boosting_checks_the_feature_count() {
    let data = make_moons(40, 0.1, 6);
    let model = GradientBoostingClassifier::params()
        .n_estimators(2)
        .fit(&data)
        .unwrap();
    model.predict(&Matrix::zeros(1, 1));
}
