# Guide

## Adding Rubigo to a project

Rubigo is not on crates.io yet; depend on the repository:

```toml
[dependencies]
rubigo = { git = "https://github.com/HilthonTT/rubigo" }
# or only what you need:
rubigo = { git = "https://github.com/HilthonTT/rubigo", default-features = false, features = ["linear", "trees"] }
```

The features are `linear`, `trees`, `bayes`, `neighbors`, `clustering`, `reduction`,
`preprocessing`, `svm`, `autograd`, `nn` and `vision`, all on by default. `rubigo-core` is always
included. Each crate can also be used on its own (`rubigo-trees`, …).

## Data

Records are a [`Matrix`](../crates/core/src/matrix.rs): dense, row-major `f64`, one row per
sample. A `Dataset<T>` pairs them with one target per row:

| Task | Target type | Example |
|------|-------------|---------|
| classification | `usize` (class `0..n`) | `Dataset::new(x, vec![0, 1, 1])` |
| regression | `f64` | `Dataset::new(x, vec![2.5, 3.1, 0.4])` |
| unsupervised | `()` | `Dataset::from(x)` |

```rust
use rubigo::prelude::*;

let x = Matrix::from_rows(&[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);
let data = Dataset::new(x, vec![0, 1, 1])
    .with_feature_names(["height", "weight"])
    .with_target_names(["small", "large"]);
```

Datasets can be shuffled, split (`split`, `train_test_split`, `stratified_split`), folded
(`fold(k)`), bootstrapped and subset (`select`).

**From CSV:** `rubigo::csv::Csv::read("data.csv")?` detects the delimiter and the header;
then `.classification(Some("species"))`, `.regression(None)` (the last column) or
`.unlabeled()`. Text class labels are numbered in sorted order and kept as the target names.

**Synthetic data** for experiments, all seeded: `make_blobs`, `make_moons`, `make_circles`,
`make_linear_classification`, `make_regression` (returns the true weights) and
`make_friedman1`, in `rubigo::datasets`.

## Params → fit → model

Every algorithm comes as two types: `FooParams` holds hyperparameters and `Foo` is the fitted
model. `Foo::params()` returns the defaults; setters chain:

```rust
use rubigo::trees::{RandomForestClassifier, MaxFeatures};

let params = RandomForestClassifier::params()
    .n_trees(200)
    .max_depth(Some(12))
    .max_features(MaxFeatures::Sqrt)
    .seed(7);
let forest = params.fit(&train)?;           // Fit<usize>
let labels = forest.predict(test.records()); // Predict<usize>
let proba = forest.predict_proba(test.records()); // PredictProba: rows × classes
println!("out-of-bag accuracy: {:?}", forest.oob_score());
```

`fit` first runs `ParamGuard::check`, so an out-of-range value is an
`Error::InvalidParameter` naming it, before any work is done. Bad data (empty, NaN, a
mismatched number of targets) is also an `Err`. `predict` panics when the records have a
different number of features than the model was fitted on, as indexing out of bounds would.

The traits, all in `rubigo::prelude`:

| Trait | Implemented by |
|-------|----------------|
| `Fit<T>` | every `…Params`; unsupervised ones for any `T` |
| `Predict<T>` | classifiers (`usize`), regressors (`f64`), k-means / GMM (cluster index), DBSCAN (`Option<usize>`) |
| `PredictProba` | logistic regression, naive Bayes, k-NN, trees, forests, boosting, GMM, MLP |
| `Transformer` | scalers, normaliser, one-hot, polynomial features, imputer, PCA, random projection, k-means (distances) |
| `InverseTransformer` | scalers, PCA |

## Pipelines

`Pipeline` fits a transformer, transforms the data, then fits the next step on the result;
the fitted pipeline applies the same chain when predicting:

```rust
use rubigo::preprocessing::{PolynomialFeatures, StandardScaler};
use rubigo::linear::Ridge;

let model = Pipeline::new(PolynomialFeatures::params().degree(3), StandardScaler::params())
    .then(Ridge::params().alpha(0.1))
    .fit(&train)?;
```

Because the scaler is fitted inside the pipeline, cross-validating a pipeline never leaks
statistics from the validation fold.

## Model selection

```rust
use rubigo::model_selection::{cross_validate, grid_search, stratified_cross_validate};
use rubigo::metrics::accuracy;
use rubigo::neighbors::KNeighborsClassifier;

let score = |model: &KNeighborsClassifier, valid: &Dataset<usize>| {
    accuracy(valid.targets(), &model.predict(valid.records()))
};
let cv = cross_validate(&KNeighborsClassifier::params().k(7), &data, 5, score)?;
println!("{:.3} ± {:.3}", cv.mean(), cv.std());
// For classes that are rare or sorted: the same share of each class in every fold.
let cv = stratified_cross_validate(&KNeighborsClassifier::params().k(7), &data, 5, score)?;

let candidates = (1..=15).step_by(2).map(|k| KNeighborsClassifier::params().k(k)).collect();
let ranked = grid_search(candidates, &data, 5, score)?; // best first
```

Metrics (`rubigo::metrics`): `accuracy`, `ConfusionMatrix` (precision, recall, F1, macro
averages, Matthews correlation, a printable table), `log_loss`, `top_k_accuracy`, `roc_auc`,
`roc_curve`, `average_precision`, `mean_squared_error`, `root_mean_squared_error`,
`mean_absolute_error`, `median_absolute_error`, `r2_score`, `silhouette_score`,
`adjusted_rand_index` and `normalized_mutual_information`.

## The algorithm crates

Defaults follow scikit-learn where it has an equivalent, so results are comparable.

- **Linear** (`rubigo::linear`): `LinearRegression` (QR least squares), `Ridge` (Cholesky),
  `ElasticNet` and `Lasso` (coordinate descent with a duality-gap stopping rule),
  `LogisticRegression` (multinomial, L2, L-BFGS; `alpha` = 1/C).
- **Trees** (`rubigo::trees`): `DecisionTreeClassifier` / `Regressor` (Gini or entropy,
  depth, leaf size, feature subsampling, `render` as text, feature importances),
  `RandomForestClassifier` / `Regressor` (parallel, identical results for any thread count,
  out-of-bag score; `extra_trees()` instead of `params()` for extremely randomised trees),
  `GradientBoostingClassifier` / `Regressor` (Newton leaf values, subsampling, training-loss
  history), `AdaBoostClassifier` (SAMME), `IsolationForest` (outlier detection; predicts `bool`).
- **Naive Bayes** (`rubigo::bayes`): `GaussianNb` (with `update` for streaming data),
  `MultinomialNb`, `BernoulliNb`.
- **Neighbours** (`rubigo::neighbors`): `KdTree` and `BruteForce` searchers behind the
  `NearestNeighbors` trait, `KNeighborsClassifier` / `Regressor` (uniform or distance
  weights, any `Distance`), `NearestCentroid`.
- **SVM** (`rubigo::svm`): `Svc` (linear, RBF, polynomial or sigmoid kernel; one-vs-one
  multiclass; class weights), `Svr`, `LinearSvc` (hinge or squared hinge).
- **Clustering** (`rubigo::clustering`): `KMeans`, `Dbscan`, `GaussianMixture` (full,
  diagonal or spherical covariances; BIC and AIC), `AgglomerativeClustering` (a SciPy-style
  linkage matrix).
- **Reduction** (`rubigo::reduction`): `Pca` (a component count or a variance fraction,
  whitening), `RandomProjection` (Gaussian or sparse; `johnson_lindenstrauss_min_dim`).
- **Preprocessing** (`rubigo::preprocessing`): `StandardScaler`, `MinMaxScaler`,
  `MaxAbsScaler`, `RobustScaler`, `Normalizer`, `OneHotEncoder`, `PolynomialFeatures`,
  `SimpleImputer` (the only transformer that accepts NaN), `LabelEncoder`.

## Deep learning

There are two neural-network crates with different trade-offs:

- **`rubigo-autograd`** is a define-by-run engine like PyTorch's: build any computation from
  `Tensor` operations (with NumPy broadcasting, `matmul`, reductions, softmax, …) and call
  `backward()`. It has `nn` modules (`Linear`, `Sequential`, `LayerNorm`, `Dropout`,
  activations), `optim` (SGD with momentum and Nesterov, Adam, AdamW, RMSprop, gradient clipping),
  `gradcheck`, and the ready-made `MlpClassifier` and `MlpRegressor`, which implement `Fit`
  and `Predict` like every other model. Use it for experiments and new architectures.
- **`rubigo-nn`** is a layer library with hand-written, gradient-checked back-propagation,
  tuned for convolutional networks: im2col convolutions, batch normalisation across threads,
  residual blocks, and multi-threaded training. `rubigo-vision` is built on it. Use it for
  image models and speed.

See `cargo run --release -p rubigo-autograd --example moons` and
`cargo run -p rubigo-nn --example xor`.
