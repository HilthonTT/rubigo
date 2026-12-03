//! The models `rubigo fit` and `rubigo demo` can cross-validate, by name.
//!
//! Every model runs behind a [`StandardScaler`] fitted on the training folds only, so
//! distance- and gradient-based models see comparable features and no information leaks
//! from the validation fold. Trees are unaffected by the scaling.

use rubigo::autograd::{MlpClassifier, MlpRegressor};
use rubigo::bayes::GaussianNb;
use rubigo::linear::{ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge};
use rubigo::metrics;
use rubigo::model_selection::{CrossValidation, cross_validate};
use rubigo::neighbors::{KNeighborsClassifier, KNeighborsRegressor, NearestCentroid};
use rubigo::preprocessing::StandardScaler;
use rubigo::svm::{LinearSvc, Svc, Svr};
use rubigo::trees::{
    DecisionTreeClassifier, DecisionTreeRegressor, GradientBoostingClassifier,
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
    let pipeline = Pipeline::new(StandardScaler::params(), params);
    cross_validate(&pipeline, data, folds, |model, valid| {
        metrics::accuracy(valid.targets(), &model.predict(valid.records()))
    })
}

fn regress<P>(params: P, data: &Dataset<f64>, folds: usize) -> Result<CrossValidation>
where
    P: Fit<f64>,
    P::Object: Predict<f64>,
{
    let pipeline = Pipeline::new(StandardScaler::params(), params);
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
    let score = |o: &Outcome| {
        o.result
            .as_ref()
            .map_or(f64::NEG_INFINITY, CrossValidation::mean)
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
}
