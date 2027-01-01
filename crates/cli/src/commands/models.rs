//! The models `rubigo fit` and `rubigo demo` can cross-validate, by name.
//!
//! Every model runs behind a [`SimpleImputer`] (column medians; it changes nothing if no
//! value is missing) and a [`StandardScaler`], fitted on the training folds only, so
//! distance- and gradient-based models see comparable features and no information leaks
//! from the validation fold. Trees are unaffected by the scaling.

use rubigo::autograd::{MlpClassifier, MlpRegressor};
use rubigo::bayes::GaussianNb;
use rubigo::linear::{ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge};
use rubigo::metrics;
use rubigo::model_selection::{CrossValidation, cross_validate, stratified_cross_validate};
use rubigo::neighbors::{KNeighborsClassifier, KNeighborsRegressor, NearestCentroid};
use rubigo::preprocessing::{SimpleImputer, StandardScaler, Strategy};
use rubigo::svm::{LinearSvc, Svc, Svr};
use rubigo::trees::{
    AdaBoostClassifier, DecisionTreeClassifier, DecisionTreeRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
};
use rubigo::{Dataset, Fit, Pipeline, Predict, Result};

/// Cross-validates one model: `(dataset, folds, seed) → scores`.
pub type Runner<T> = fn(&Dataset<T>, usize, u64) -> Result<CrossValidation>;

pub struct Model<T: 'static> {
    pub name: &'static str,
    pub description: &'static str,
    pub run: Runner<T>,
}

fn classify<P>(params: P, data: &Dataset<usize>, folds: usize) -> Result<CrossValidation>
where
    P: Fit<usize>,
    P::Object: Predict<usize>,
{
    let imputer = SimpleImputer::params().strategy(Strategy::Median);
    let pipeline = Pipeline::new(imputer, StandardScaler::params()).then(params);
    stratified_cross_validate(&pipeline, data, folds, |model, valid| {
        metrics::accuracy(valid.targets(), &model.predict(valid.records()))
    })
}

fn regress<P>(params: P, data: &Dataset<f64>, folds: usize) -> Result<CrossValidation>
where
    P: Fit<f64>,
    P::Object: Predict<f64>,
{
    let imputer = SimpleImputer::params().strategy(Strategy::Median);
    let pipeline = Pipeline::new(imputer, StandardScaler::params()).then(params);
    cross_validate(&pipeline, data, folds, |model, valid| {
        metrics::r2_score(valid.targets(), &model.predict(valid.records()))
    })
}

pub static CLASSIFIERS: &[Model<usize>] = &[
    Model {
        name: "logistic",
        description: "multinomial logistic regression (L2, L-BFGS)",
        run: |d, k, _| classify(LogisticRegression::params().max_iter(300), d, k),
    },
    Model {
        name: "gaussian-nb",
        description: "Gaussian naive Bayes",
        run: |d, k, _| classify(GaussianNb::params(), d, k),
    },
    Model {
        name: "knn",
        description: "k-nearest neighbours (k = 5, k-d tree)",
        run: |d, k, _| classify(KNeighborsClassifier::params(), d, k),
    },
    Model {
        name: "nearest-centroid",
        description: "nearest class mean",
        run: |d, k, _| classify(NearestCentroid::params(), d, k),
    },
    Model {
        name: "tree",
        description: "CART decision tree (Gini)",
        run: |d, k, seed| classify(DecisionTreeClassifier::params().seed(seed), d, k),
    },
    Model {
        name: "forest",
        description: "random forest (100 trees)",
        run: |d, k, seed| classify(RandomForestClassifier::params().seed(seed), d, k),
    },
    Model {
        name: "extra-trees",
        description: "extremely randomised trees (100 trees)",
        run: |d, k, seed| classify(RandomForestClassifier::extra_trees().seed(seed), d, k),
    },
    Model {
        name: "adaboost",
        description: "AdaBoost (up to 50 trees of depth 2)",
        run: |d, k, _| classify(AdaBoostClassifier::params().max_depth(2), d, k),
    },
    Model {
        name: "boosting",
        description: "gradient-boosted trees (100 × depth 3)",
        run: |d, k, seed| classify(GradientBoostingClassifier::params().seed(seed), d, k),
    },
    Model {
        name: "svm",
        description: "support vector machine (RBF kernel, SMO)",
        run: |d, k, _| classify(Svc::params(), d, k),
    },
    Model {
        name: "linear-svm",
        description: "linear support vector machine (dual coordinate descent)",
        run: |d, k, _| classify(LinearSvc::params(), d, k),
    },
    Model {
        name: "mlp",
        description: "multi-layer perceptron (100 ReLU units, Adam, autograd)",
        run: |d, k, seed| classify(MlpClassifier::params().seed(seed), d, k),
    },
];

pub static REGRESSORS: &[Model<f64>] = &[
    Model {
        name: "linear",
        description: "ordinary least squares",
        run: |d, k, _| regress(LinearRegression::params(), d, k),
    },
    Model {
        name: "ridge",
        description: "ridge regression (α = 1)",
        run: |d, k, _| regress(Ridge::params(), d, k),
    },
    Model {
        name: "lasso",
        description: "lasso (α = 0.1, coordinate descent)",
        run: |d, k, _| regress(Lasso::params().alpha(0.1), d, k),
    },
    Model {
        name: "elastic-net",
        description: "elastic net (α = 0.1, l1 ratio 0.5)",
        run: |d, k, _| regress(ElasticNet::params().alpha(0.1), d, k),
    },
    Model {
        name: "knn",
        description: "k-nearest neighbours (k = 5, distance-weighted)",
        run: |d, k, _| {
            let params =
                KNeighborsRegressor::params().weights(rubigo::neighbors::Weights::Distance);
            regress(params, d, k)
        },
    },
    Model {
        name: "tree",
        description: "CART regression tree (depth ≤ 8)",
        run: |d, k, seed| {
            regress(
                DecisionTreeRegressor::params()
                    .max_depth(Some(8))
                    .seed(seed),
                d,
                k,
            )
        },
    },
    Model {
        name: "forest",
        description: "random forest (100 trees)",
        run: |d, k, seed| regress(RandomForestRegressor::params().seed(seed), d, k),
    },
    Model {
        name: "extra-trees",
        description: "extremely randomised trees (100 trees)",
        run: |d, k, seed| regress(RandomForestRegressor::extra_trees().seed(seed), d, k),
    },
    Model {
        name: "boosting",
        description: "gradient-boosted trees (100 × depth 3)",
        run: |d, k, seed| regress(GradientBoostingRegressor::params().seed(seed), d, k),
    },
    Model {
        name: "svr",
        description: "support vector regression (RBF kernel)",
        run: |d, k, _| regress(Svr::params(), d, k),
    },
    Model {
        name: "mlp",
        description: "multi-layer perceptron (100 ReLU units, Adam, autograd)",
        run: |d, k, seed| regress(MlpRegressor::params().seed(seed), d, k),
    },
];

/// Picks models by comma-separated names, or all of them for `all`.
pub fn select<'a, T>(
    models: &'a [Model<T>],
    spec: &str,
) -> std::result::Result<Vec<&'a Model<T>>, String> {
    if spec == "all" {
        return Ok(models.iter().collect());
    }
    spec.split(',')
        .map(str::trim)
        .map(|name| {
            models.iter().find(|m| m.name == name).ok_or_else(|| {
                let names: Vec<&str> = models.iter().map(|m| m.name).collect();
                format!(
                    "unknown model `{name}` (choose from: {}, or all)",
                    names.join(", ")
                )
            })
        })
        .collect()
}

/// Picks models for `rubigo demo`, where one list may name classifiers and regressors
/// together: each name is looked up in both tables (`knn` names one of each), and a
/// name found in neither is an error.
#[allow(clippy::type_complexity)]
pub fn select_both(
    spec: &str,
) -> std::result::Result<(Vec<&'static Model<usize>>, Vec<&'static Model<f64>>), String> {
    if spec == "all" {
        return Ok((CLASSIFIERS.iter().collect(), REGRESSORS.iter().collect()));
    }
    let (mut classifiers, mut regressors) = (Vec::new(), Vec::new());
    for name in spec.split(',').map(str::trim) {
        let classifier = CLASSIFIERS.iter().find(|m| m.name == name);
        let regressor = REGRESSORS.iter().find(|m| m.name == name);
        if classifier.is_none() && regressor.is_none() {
            return Err(format!("unknown model `{name}` (run `rubigo models`)"));
        }
        classifiers.extend(classifier);
        regressors.extend(regressor);
    }
    Ok((classifiers, regressors))
}

/// Rejects a fold count cross-validation cannot use on `n` rows, so the command fails
/// instead of printing a failure for every model and exiting successfully.
pub fn check_folds(folds: usize, n: usize) -> std::result::Result<(), String> {
    if folds < 2 || folds > n {
        return Err(format!(
            "--folds must be between 2 and the number of rows ({n}), got {folds}"
        ));
    }
    Ok(())
}

pub struct Outcome {
    pub name: &'static str,
    pub result: Result<CrossValidation>,
    pub seconds: f64,
}

/// Runs each model and returns the outcomes, best mean score first (failures last).
pub fn compare<T>(
    models: &[&Model<T>],
    data: &Dataset<T>,
    folds: usize,
    seed: u64,
) -> Vec<Outcome> {
    let mut outcomes: Vec<Outcome> = models
        .iter()
        .map(|m| {
            let start = std::time::Instant::now();
            let result = (m.run)(data, folds, seed);
            Outcome {
                name: m.name,
                result,
                seconds: start.elapsed().as_secs_f64(),
            }
        })
        .collect();
    // A NaN mean ranks with the failures: `total_cmp` would put it above every score.
    let score = |o: &Outcome| match o.result.as_ref().map(CrossValidation::mean) {
        Ok(mean) if !mean.is_nan() => mean,
        _ => f64::NEG_INFINITY,
    };
    outcomes.sort_by(|a, b| score(b).total_cmp(&score(a)));
    outcomes
}

/// Formats `mean ± std` as a percentage (accuracy) or a plain number (R²).
pub fn format_score(cv: &CrossValidation, percent: bool) -> String {
    if percent {
        format!("{:5.1}% ± {:4.1}%", cv.mean() * 100.0, cv.std() * 100.0)
    } else {
        format!("{:6.3} ± {:5.3}", cv.mean(), cv.std())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_and_selectable() {
        for names in [
            CLASSIFIERS.iter().map(|m| m.name).collect::<Vec<_>>(),
            REGRESSORS.iter().map(|m| m.name).collect::<Vec<_>>(),
        ] {
            let mut sorted = names.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), names.len());
        }
        assert_eq!(select(CLASSIFIERS, "all").unwrap().len(), CLASSIFIERS.len());
        assert_eq!(select(CLASSIFIERS, "tree, knn").unwrap()[1].name, "knn");
        assert!(select(REGRESSORS, "logistic").is_err());
    }

    #[test]
    fn demo_selection_mixes_classifiers_and_regressors() {
        let names = |models: &[&Model<usize>]| models.iter().map(|m| m.name).collect::<Vec<_>>();
        let (c, r) = select_both("svm,svr").unwrap();
        assert_eq!(names(&c), ["svm"]);
        assert_eq!(r.iter().map(|m| m.name).collect::<Vec<_>>(), ["svr"]);
        // `logistic` is only a classifier: it must not be dropped because of `svr`.
        let (c, r) = select_both("logistic, svr").unwrap();
        assert_eq!(names(&c), ["logistic"]);
        assert_eq!(r.len(), 1);
        let (c, r) = select_both("knn").unwrap();
        assert_eq!((c.len(), r.len()), (1, 1));
        assert!(select_both("knn,nope").is_err());
        let (c, r) = select_both("all").unwrap();
        assert_eq!((c.len(), r.len()), (CLASSIFIERS.len(), REGRESSORS.len()));
    }

    #[test]
    fn fold_counts_are_checked() {
        assert!(check_folds(1, 10).is_err());
        assert!(check_folds(0, 10).is_err());
        assert!(check_folds(11, 10).is_err());
        assert!(check_folds(5, 0).is_err());
        assert!(check_folds(2, 10).is_ok() && check_folds(10, 10).is_ok());
    }

    #[test]
    fn every_classifier_learns_separated_blobs() {
        let data = rubigo::datasets::make_blobs(60, 2, 2, 0.5, 3);
        for model in CLASSIFIERS.iter().filter(|m| m.name != "mlp") {
            let cv = (model.run)(&data, 3, 1).unwrap_or_else(|e| panic!("{}: {e}", model.name));
            assert!(cv.mean() > 0.9, "{}: {}", model.name, cv.mean());
        }
    }

    #[test]
    fn every_regressor_fits_a_line() {
        let (data, _) = rubigo::datasets::make_regression(60, 2, 1.0, 0.1, 3);
        for model in REGRESSORS.iter().filter(|m| m.name != "mlp") {
            let cv = (model.run)(&data, 3, 1).unwrap_or_else(|e| panic!("{}: {e}", model.name));
            assert!(cv.mean() > 0.5, "{}: {}", model.name, cv.mean());
        }
    }

    #[test]
    fn nan_scores_rank_below_real_ones() {
        fn run(score: f64) -> Result<CrossValidation> {
            Ok(CrossValidation {
                scores: vec![score],
            })
        }
        let models = [
            Model::<usize> {
                name: "nan",
                description: "",
                run: |_, _, _| run(f64::NAN),
            },
            Model {
                name: "poor",
                description: "",
                run: |_, _, _| run(-5.0),
            },
        ];
        let data = Dataset::new(rubigo::Matrix::zeros(2, 1), vec![0, 1]);
        let ranked = compare(&models.iter().collect::<Vec<_>>(), &data, 2, 1);
        assert_eq!(ranked[0].name, "poor");
    }

    #[test]
    fn gaps_are_filled_in() {
        let data = rubigo::datasets::make_blobs(60, 2, 2, 0.5, 3);
        let mut records = data.records().clone();
        records[(0, 0)] = f64::NAN;
        records[(31, 1)] = f64::NAN;
        let data = data.with_records(records);
        let (chosen, _) = select_both("logistic,forest").unwrap();
        for model in chosen {
            assert!((model.run)(&data, 3, 1).unwrap().mean() > 0.9);
        }
    }
}
