# The `rubigo` command

Run it with `cargo run --release -- <COMMAND>`, or install it with
`cargo install --path crates/cli` and run `rubigo <COMMAND>`. `rubigo help` lists every option.

| Command | Does |
|---------|------|
| `fit <DATA.csv>` | Cross-validates models on a CSV file and ranks them |
| `cluster <DATA.csv>` | Clusters the rows of a CSV file |
| `demo` | Runs every model on built-in synthetic datasets |
| `models` | Lists the model names `fit` and `demo` accept |
| `vision <COMMAND>` | The animal classifier: `train`, `evaluate`, `predict`, `expand`, `export-samples`, `info` (see [vision.md](vision.md)) |

## CSV files

The delimiter (`,`, `;` or tab) and a header row are detected; fields may be quoted, and
quoted fields may contain line breaks. Every column except the target must be numeric. An empty
cell, `NA`, `N/A`, `NaN`, `null`, `none` or `?` is a missing value, which `fit` and `cluster`
fill with the column median (for `fit`, that of the training folds). The target can be text
(`setosa`, `spam`, …), but a row without one is an error.

## `fit`

```bash
rubigo fit flowers.csv --target species
rubigo fit houses.csv --target price --model ridge,forest,boosting --folds 10
```

```
flowers.csv: 150 rows, 3 features, 3 classes (alpha, beta, gamma)
5-fold cross-validation, features standardised per fold

model             accuracy                  time
logistic           99.3% ±  1.5%           0.00s
svm                99.3% ±  1.5%           0.00s
knn                99.3% ±  1.5%           0.00s
forest             96.7% ±  3.3%           0.00s
```

| Option | Default | |
|--------|---------|---|
| `--target <COLUMN>` | last column | name or 0-based index |
| `--task <TASK>` | `auto` | `classification` or `regression`; `auto` picks classification when the target is text or has at most 20 distinct whole numbers |
| `--model <NAMES>` | `all` | comma-separated, see `rubigo models` |
| `--folds <K>` | 5 | |
| `--seed <N>` | 42 | for the shuffle and the models |

The rows are shuffled once, then each model is fitted behind a `StandardScaler` on the
training folds. Classification uses stratified folds and is scored by accuracy, regression by R². A model that fails on
the data (for example ordinary least squares with collinear columns) is listed as failed with
the reason; the others still run.

## `cluster`

```bash
rubigo cluster flowers.csv --algorithm gmm --k 3 --target species --out clusters.csv
```

```
Gaussian mixture: mean log-likelihood -2.465, BIC 884.8, converged: true

cluster       rows
0               50
1               51
2               49

silhouette score: 0.625
adjusted Rand index vs --target: 0.980
normalised mutual information: 0.970
```

| Option | Default | |
|--------|---------|---|
| `--algorithm` | `kmeans` | `kmeans`, `dbscan`, `gmm`, `agglomerative` |
| `--k <N>` | 3 | clusters for k-means, the mixture and agglomerative |
| `--eps <R>`, `--min-points <N>` | 0.5, 5 | DBSCAN |
| `--linkage` | `ward` | agglomerative: `ward`, `single`, `complete`, `average` |
| `--target <COLUMN>` | none | left out of the features and compared with the clusters (adjusted Rand index, normalised mutual information) |
| `--no-scale` | off | skip standardising the features |
| `--out <FILE>` | none | write the rows plus a `cluster` column (`noise` for DBSCAN outliers) |

## `demo`

Cross-validates every classifier on two moons, concentric circles, Gaussian blobs and a noisy
linear problem, and every regressor on Friedman #1 and a linear problem: a quick way to see
which model family suits which shape of data. `--samples`, `--folds`, `--seed` and `--model`
adjust it. It takes a few seconds in release mode.
