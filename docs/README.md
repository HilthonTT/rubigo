# Documentation

| Guide | Read it to… |
|-------|-------------|
| [Guide](guide.md) | use the framework: data, the params → fit → model pattern, pipelines, cross-validation, every algorithm crate |
| [CLI](cli.md) | rank models on a CSV file, cluster data, run the demo |
| [Architecture](architecture.md) | understand the crates and how the algorithms work |
| [Vision](vision.md) | classify photos with the pre-trained CNN, and use `rubigo-vision` and `rubigo-nn` from Rust |
| [Vision training](vision-training.md) | train, tune and reproduce the CNN |
| [Model format](model-format.md) | read or write the CNN's `.bin` model files |

Also see [the dataset](../data/README.md), [the pre-trained models](../models/README.md)
and [CONTRIBUTING.md](../CONTRIBUTING.md).

## Repository layout

```
crates/core/           rubigo-core: Matrix, linear algebra, Dataset, traits, metrics, CSV
crates/linear/         rubigo-linear: least squares, ridge, lasso, elastic net, logistic
crates/trees/          rubigo-trees: decision trees, forests, boosting, outlier detection
crates/bayes/          rubigo-bayes: naive Bayes
crates/neighbors/      rubigo-neighbors: k-d tree, k-NN, nearest centroid
crates/svm/            rubigo-svm: kernel SVM, SVR, linear SVM
crates/clustering/     rubigo-clustering: k-means, DBSCAN, Gaussian mixtures, agglomerative
crates/reduction/      rubigo-reduction: PCA, random projection
crates/preprocessing/  rubigo-preprocessing: scalers, encoders, polynomial features, imputer
crates/autograd/       rubigo-autograd: tensors with autodiff, modules, optimizers, MLPs
crates/nn/             rubigo-nn: CNN layers, losses, optimizers, schedules, model format
crates/vision/         rubigo-vision: image codecs, CIFAR, the animal classifier
crates/rubigo/         rubigo: re-exports everything, one Cargo feature per family
crates/cli/            the `rubigo` command, one file per sub-command
docs/                  these guides
models/                pre-trained CNN models (committed)
data/                  the CIFAR dataset, once downloaded (git-ignored)
scripts/               dataset download; logo generator
assets/                logo, banner and figures
```
