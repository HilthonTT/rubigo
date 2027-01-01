<p align="center">
  <img src="assets/banner.svg" width="720" alt="Rubigo: machine learning in pure Rust">
</p>

<p align="center">
  A machine-learning framework written from scratch in pure Rust with <b>zero dependencies</b>:<br>
  classic algorithms in the spirit of scikit-learn, and neural networks with autograd.
</p>

<p align="center">
  <a href="https://github.com/HilthonTT/rubigo/actions/workflows/ci.yml"><img src="https://github.com/HilthonTT/rubigo/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
</p>

*Rubigo* is Latin for rust. Everything, from the linear algebra to the JPEG decoder, is built
on the Rust standard library alone, with no `unsafe` code.

## What's inside

| Crate | Algorithms |
|-------|------------|
| [`rubigo-core`](crates/core) | `Matrix` and linear algebra (Cholesky, LU, QR least squares, symmetric eigendecomposition), `Dataset`, the `Fit` / `Predict` / `Transformer` traits, `Pipeline`, metrics, cross-validation, grid search, CSV loading, synthetic datasets |
| [`rubigo-linear`](crates/linear) | ordinary least squares, ridge, lasso, elastic net (coordinate descent), multinomial logistic regression (L-BFGS) |
| [`rubigo-trees`](crates/trees) | CART decision trees, random forests (parallel, out-of-bag score), Extra Trees, gradient boosting for regression and classification, AdaBoost, isolation forests |
| [`rubigo-bayes`](crates/bayes) | Gaussian, multinomial and Bernoulli naive Bayes, with incremental updates |
| [`rubigo-neighbors`](crates/neighbors) | k-d tree, k-nearest-neighbour classifier and regressor, nearest centroid |
| [`rubigo-svm`](crates/svm) | kernel SVM classifier and ε-SVR (SMO with second-order working-set selection), linear SVM (dual coordinate descent) |
| [`rubigo-clustering`](crates/clustering) | k-means (k-means++), DBSCAN, Gaussian mixtures (EM), agglomerative clustering (Ward, single, complete, average) |
| [`rubigo-reduction`](crates/reduction) | PCA (with whitening), Gaussian and sparse random projections |
| [`rubigo-preprocessing`](crates/preprocessing) | standard, min-max, max-abs and robust scalers, normaliser, one-hot encoder, polynomial features, imputer, label encoder |
| [`rubigo-autograd`](crates/autograd) | n-dimensional tensors with reverse-mode autodiff and broadcasting, `Linear` / `LayerNorm` / `Dropout` modules, SGD, Adam, AdamW, RMSprop, MLP classifier and regressor |
| [`rubigo-nn`](crates/nn) | CNN layers (Conv2d, BatchNorm, residual blocks, pooling), losses, optimizers, learning-rate schedules, multi-threaded training |
| [`rubigo-vision`](crates/vision) | JPEG, PNG, BMP and PPM codecs, CIFAR-10/100, a pre-trained CNN that recognises animals (81% on 6 classes) |
| [`rubigo`](crates/rubigo) | all of the above in one crate, each family behind a Cargo feature |

## Quick start

Every algorithm follows the same pattern: configure the hyperparameters, `fit`, then `predict`.

```rust
use rubigo::prelude::*;
use rubigo::datasets::make_moons;
use rubigo::metrics::accuracy;
use rubigo::preprocessing::StandardScaler;
use rubigo::svm::Svc;

let data = make_moons(500, 0.2, 42);
let (train, test) = data.train_test_split(0.25, &mut Rng::new(1));

// Scale the features, then fit a kernel SVM; the scaler only ever sees the training data.
let model = Pipeline::new(StandardScaler::params(), Svc::params().c(10.0)).fit(&train)?;
let predicted = model.predict(test.records());
println!("accuracy: {:.1}%", accuracy(test.targets(), &predicted) * 100.0);
```

Hyperparameters are checked before fitting (`Svc::params().c(-1.0).fit(&train)` returns
`Error::InvalidParameter`), and every model is reproducible from its seed.

From the command line:

```bash
cargo run --release -- demo                           # every model on synthetic datasets
cargo run --release -- fit data.csv --target label    # rank the models on your CSV file
cargo run --release -- cluster data.csv --algorithm gmm --k 3
cargo run --release -- vision predict my-photo.jpg    # the pre-trained animal classifier
```

```
data.csv: 150 rows, 3 features, 3 classes (alpha, beta, gamma)
5-fold cross-validation, features standardised per fold

model             accuracy                  time
logistic           99.3% ±  1.5%           0.00s
svm                99.3% ±  1.5%           0.00s
knn                99.3% ±  1.5%           0.00s
forest             96.7% ±  3.3%           0.00s
```

Or train a network with autograd:

```rust
use rubigo::autograd::{Tensor, loss, nn::{Linear, Module, Relu, Sequential}, optim::{Adam, Optimizer}};

let mut rng = Rng::new(0);
let net = Sequential::new()
    .add(Linear::new(2, 32, &mut rng))
    .add(Relu)
    .add(Linear::new(32, 2, &mut rng));
let mut opt = Adam::new(net.parameters(), 0.01);
let x = Tensor::from_matrix(train.records());
for _ in 0..200 {
    opt.zero_grad();
    let loss = loss::cross_entropy(&net.forward(&x), train.targets());
    loss.backward();
    opt.step();
}
```

## Documentation

The full documentation is at **[hilthontt.github.io/rubigo](https://hilthontt.github.io/rubigo/)**
(source in [`website/`](website)). The same guides are also here as Markdown:

- [Guide](docs/guide.md): the API pattern, datasets, pipelines, cross-validation, every crate
- [CLI](docs/cli.md): `fit`, `cluster`, `demo`, `models` and `vision`
- [Architecture](docs/architecture.md): how the workspace is organised and how the algorithms work
- Vision: [the animal classifier](docs/vision.md), [training it](docs/vision-training.md),
  [the model format](docs/model-format.md), [the dataset](data/README.md),
  [pre-trained models](models/README.md)
- [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)
- API reference: `cargo doc --workspace --no-deps --open`

Runnable examples live in each crate's `examples/` folder, for instance
`cargo run --release -p rubigo-trees --example compare_trees`.

## Acknowledgements

The API design follows [linfa](https://github.com/rust-ml/linfa) and
[scikit-learn](https://scikit-learn.org); the from-scratch spirit and the autograd tensors
were inspired by [C-ML](https://github.com/jaywyawhare/C-ML). The vision crate started out as
Pawnet, inspired by [m-jovanovic/digit-recognizer](https://github.com/m-jovanovic/digit-recognizer).

## License

[MIT](LICENSE)
