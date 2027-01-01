# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed
- **Pawnet is now Rubigo, a machine-learning framework.** The CNN that recognises animals is
  one application of it, in the `rubigo-vision` crate (formerly `pawnet`); the layer library
  is `rubigo-nn` (formerly `pawnet-nn`). The binary is `rubigo`, and the vision commands moved
  under `rubigo vision` (`rubigo vision train`, `rubigo vision predict`, …). `model::pawnet_cnn`
  is now `model::animal_cnn`.
- The models are `models/animals.bin` and `models/ensemble/animals-seed*.bin`. New model
  files start with a `RUBIGO` header; files written by Pawnet still load.
- `ConfusionMatrix` moved to `rubigo-core` and returns `f64`; the random-number generator is
  shared through `rubigo-core` too.
- New logo and banner (`scripts/make_logo.py`): a white cube on dark whose inner edges
  form a small neural network, readable down to favicon size.
- The website matches the logo, in a light and a dark theme, and gained full-text search
  (Ctrl+K), an outline of each page and copy buttons on code blocks.

### Added
- **`rubigo-core`:** `Matrix` and linear algebra (Cholesky, LU, QR least squares, Jacobi
  eigendecomposition); `Dataset` with splits, folds, stratification and bootstrapping; the
  `Fit`, `Predict`, `PredictProba`, `Transformer`, `InverseTransformer` and `ParamGuard`
  traits; `Pipeline`; `cross_validate` and `grid_search`; classification, regression and
  clustering metrics; distances; a CSV reader; synthetic datasets.
- **`rubigo-linear`:** least squares, ridge, lasso, elastic net, multinomial logistic
  regression (L-BFGS).
- **`rubigo-trees`:** decision trees, random forests and gradient boosting, for
  classification and regression.
- **`rubigo-bayes`:** Gaussian (with incremental updates), multinomial and Bernoulli naive Bayes.
- **`rubigo-neighbors`:** k-d tree, k-nearest-neighbour classifier and regressor, nearest centroid.
- **`rubigo-svm`:** kernel SVM classifier and ε-SVR (SMO), linear SVM (dual coordinate descent).
- **`rubigo-clustering`:** k-means, DBSCAN, Gaussian mixtures, agglomerative clustering.
- **`rubigo-reduction`:** PCA and random projections.
- **`rubigo-preprocessing`:** scalers, normaliser, one-hot encoder, polynomial features,
  imputer, label encoder.
- **`rubigo-autograd`:** tensors with reverse-mode automatic differentiation, modules,
  optimizers, and MLP classifier and regressor estimators.
- **Extra Trees, AdaBoost and isolation forests** in `rubigo-trees`:
  `RandomForestClassifier::extra_trees()` and `RandomForestRegressor::extra_trees()` grow
  extremely randomised trees (`Splitter::Random`, also available on every other tree and forest),
  `AdaBoostClassifier` boosts stumps with SAMME, and `IsolationForest` finds outliers.
- **Stratified cross-validation:** `Dataset::stratified_fold` and
  `model_selection::stratified_cross_validate`.
- **Metrics:** `roc_curve`, `average_precision`, `top_k_accuracy`, `median_absolute_error` and
  `normalized_mutual_information`.
- **Missing values in CSV files:** `Csv::allow_missing` reads gaps as NaN for `SimpleImputer`.
- A fitted `Pipeline` of invertible steps implements `InverseTransformer`.
- **Autograd:** `silu`, `softplus` and `elu` (also as modules, and `Activation::Silu` for the
  MLPs), the Huber loss, and the `RmsProp` optimizer.
- **CLI:** the `extra-trees` and `adaboost` models; `fit` and `cluster` fill missing features with
  the column median instead of stopping, and `cluster --target` also prints the normalised mutual
  information.
- **`rubigo`:** one crate that re-exports everything, with a Cargo feature per family.
- **CLI:** `rubigo fit` ranks models on a CSV file by cross-validation, `rubigo cluster`
  clusters one, `rubigo demo` runs every model on synthetic datasets, `rubigo models` lists them.
- **Hyperparameter checks:** `TrainConfig::check`, `ModelOptions::check`, `AugmentOptions::check`
  and `LrSchedule::check` validate every setting up front, and the new
  `Error::InvalidParameter` variant reports which one is out of range. `train::train` runs the
  check itself, and the CLI runs it before loading the dataset.
- **More metrics:** `ConfusionMatrix::f1_score`, `macro_f1`, `macro_precision`, `macro_recall`
  and `mcc` (multiclass Matthews correlation). `evaluate` prints a per-class F1 row, macro F1,
  balanced accuracy and MCC.
- `Network::is_finite` tells whether every parameter and buffer is finite.
- **PNG output:** `RgbImage::encode_png` and `RgbImage::save`, which picks PNG or PPM from the
  file extension. Heat maps and `export-samples` now write PNG files that any viewer or browser
  can open (`--explain map.ppm` and `export-samples --format ppm` still write PPM).
- **JPEG support:** a from-scratch JPEG decoder for baseline and progressive files, with any
  chroma subsampling, restart markers, greyscale and CMYK. Photos are turned upright using their
  EXIF orientation.
- **Strided convolutions:** `Conv2d::with_stride`, and `train --pool stride` downsamples with a
  learned 3×3 convolution of stride 2 instead of pooling. The stride is stored only when it is
  not 1, so stride-1 models are written exactly as before.
- `predict --top N` lists the N most likely classes, and `predict --json` prints the results as
  JSON.
- **Batch normalisation:** a `BatchNorm` layer (`train --batch-norm`). Its statistics cover the
  whole mini-batch even though the batch is split across threads: the threads add up their
  partial sums at a barrier, in a fixed order, so training stays reproducible.
- **Skip connections:** a `Residual` layer that adds the input of an earlier layer
  (`train --residual` adds a two-convolution residual block to every stage).
- **Pooling:** `AvgPool2d` (`--pool avg`) and `GlobalAvgPool` (`--global-pool`, which replaces
  the 128-unit hidden layer).
- **Optimizers and schedules:** AdamW (`--optimizer adamw --weight-decay W`), RMSprop
  (`--optimizer rmsprop`), cosine annealing (`--schedule cosine[:min]`) and linear warm-up
  (`--warmup N`).
- **Early stopping:** `train --patience N` stops after N epochs without a new best model.
- **Augmentation:** colour jitter (`--jitter`), cutout (`--cutout`) and mixup (`--mixup`).
- **More datasets:** `--dataset cifar10` trains on all ten CIFAR-10 classes and
  `--dataset cifar100` on CIFAR-100 (`scripts/download_data.sh cifar100`). `evaluate` picks the
  dataset from the model's classes.
- A batch-level training API: `Network::accumulate_batch`, `Layer::forward_batch` and
  `Layer::backward_batch`, `Reducer`/`SharedReduce`, and `Target` for mixed labels.
- **PNG support:** a from-scratch PNG decoder with its own DEFLATE decompressor. Every colour
  type and bit depth, interlaced images, and CRC and Adler-32 checks; transparency becomes white.
- **Heat maps:** `predict --explain OUT` saves the pixels behind each prediction (SmoothGrad on
  gradient × input), also for ensembles and `--tta`. `Network::input_gradient` exposes the
  underlying gradient.
- **Validation split:** `train --val FRACTION` (default 0.1) holds out training images and
  keeps the epoch with the best validation accuracy, so test accuracy stays honest. `--val 0`
  restores the old behaviour.
- **Training logs:** `train --log FILE` writes per-epoch loss and accuracy as CSV.
- Project logo (`assets/logo.svg`).
- `docs/usage.md` and a documentation index (`docs/README.md`).

### Changed
- **Breaking:** `model::pawnet_cnn` returns `Result<Network>` instead of panicking on invalid
  options. `pawnet::Error` and `pawnet_nn::Error` are `#[non_exhaustive]`.
- `predict --explain DIR` names its heat maps `<image>-heatmap.png` (was `.ppm`), and
  `export-samples` writes `.png` files by default.
- **Faster convolutions:** `Conv2d` now uses im2col and blocked matrix multiplication, and max
  pooling has a 2×2 fast path. A training step is about 4× faster and inference about 5× faster.
- Model files are now format version 3, which stores non-trainable state (batch-norm running
  statistics). Version 1 and 2 files still load.
- `LrSchedule::rate` takes the total number of epochs, and the `train::train` callback returns
  `ControlFlow` so it can stop training.
- `Augment` gained colour and cutout fields and is no longer `Eq`.
- The train/validation split uses a fixed seed of its own, so runs with different `--seed`
  values hold out the same images, and a given seed trains a different model than before.
- Training now runs each layer over a thread's whole sub-batch, so the same seed no longer
  reproduces models trained with 0.2.0 bit for bit.
- Renamed the project to **Pawnet**: the crates are now `pawnet-nn`, `pawnet` and `pawnet-cli`,
  and the binary is `pawnet`. The models are now `models/pawnet.bin` and
  `models/ensemble/pawnet-seed<n>.bin`, and model files start with `PAWNET`; files written
  before the rename still load.
- `rubigo fit` and `rubigo demo` cross-validate classifiers on stratified folds, so their
  accuracies differ slightly from before.
- The README is now a short overview; the details moved to `docs/`.
- `Predictor` has a new required method, `logit_gradient`, used by the heat maps.

### Fixed
- `ConfusionMatrix` macro averages (and so balanced accuracy) ignore classes that occur neither
  as a label nor as a prediction. A gap in the label numbers counted as a class scoring 0, so
  perfect predictions of the labels 0 and 2 had a macro F1 of 0.67.
- `log_loss` no longer panics on a class the model never saw, which happens when a
  cross-validation fold holds every record of a class.
- Datasets transformed by `Pca`, `RandomProjection`, `OneHotEncoder` or `PolynomialFeatures` are
  given new feature names (`pc0`, `colour_1`, …). They kept the names of the input columns when
  the number of columns happened to be the same. The names come from the new
  `Transformer::output_names`.
- `Csv::read` no longer takes the first row of a headerless file for a header because it contains
  a missing-value marker such as `NA` or `?`.
- `GaussianMixture::predict_proba` returned NaN for records extremely far from every component.
- `Dbscan` with the cosine distance did not count a zero vector as its own neighbour.
- `BernoulliNb` without a binarize threshold panics when asked to predict values other than 0
  and 1, which it already rejected when fitting, instead of returning meaningless probabilities.
- `LinearSvc` breaks ties in favour of the smallest class like every other model.
- Autograd: the gradients of `powf(0.0)` at 0 and of `gelu` at huge inputs are no longer NaN, and
  `clip_grad_norm` no longer sets gradients to 0 when their squares overflow.
- `predict --explain DIR` numbers the heat maps of images that share a file name instead of
  overwriting them, and `predict --json` prints nothing instead of half an array when an image
  cannot be read.
- Commands that take no positional arguments reject them (`rubigo demo svm` ran every model).
- `train --width` is limited to 4096 instead of panicking on larger values, and `expand` rejects
  shifts as large as the image and non-finite angles.
- Model files with extra bytes after the last layer are rejected.
- Rendered decision trees show small thresholds (`2.5e-7`) instead of `0`, and
  `ConfusionMatrix::render` widens its columns so that long class names do not run together.
- **CSV:** quoted fields may contain line breaks (`to_csv_string` already wrote them, but
  `Csv::parse` could not read them back). A `"` in the middle of a field (`5" pipe`) is an
  ordinary character, a quote that is never closed is an error, and written cells that start
  with `#` are quoted so they are not read back as comments. A headerless file whose first
  row had a missing value lost that row, and an empty class label became a class of its own;
  both now report the missing value.
- `linalg::lstsq`, `determinant`, `inverse` and `solve` (and so `LinearRegression`) no longer
  call a matrix singular only because its rows or columns differ widely in scale.
- `Matrix::column_means` is exact for constant columns. With many rows, `StandardScaler` took
  the rounding error for spread and mapped a constant column to ±1 instead of 0.
- `Pca` with `whiten(true)` no longer blows up the rounding noise of components without
  variance, which exist whenever there are no more records than features.
- `r2_score` of constant targets, and `Gamma::Scale` on constant records, no longer divide by a
  rounding error.
- `ElasticNet::converged` could be `true` far from the optimum without an L1 penalty.
- `grid_search`, `rubigo fit` and `rubigo demo` rank a NaN score last instead of first.
- `Distance::Minkowski` no longer overflows or collapses to 0 for large exponents,
  `Distance::Cosine` is never negative, and `minkowski:inf` is rejected when parsed.
- `AgglomerativeClustering` returns an error instead of panicking when distances overflow.
- `Normalizer` (L2) and `clip_gradients` handle values whose squares overflow.
- A crafted progressive JPEG of repeated refinement scans (about 40 bytes each, thanks to EOB
  runs) made the decoder sweep every block of the image again for each scan: a 180 KB file
  took nearly three minutes to decode. Like libjpeg, the decoder now tracks which bits of each
  coefficient are already decoded and skips scans that repeat them or arrive out of order.
- An 8 KB JPEG could make the decoder allocate about 0.5 GB of coefficients: the size check
  counted MCUs, which hold up to 64 blocks each. It now counts blocks.
- `train` saved a model full of NaN weights when the learning rate was NaN or training
  diverged. Training now stops with `Error::Diverged` as soon as the loss or weights stop
  being finite.
- `train --mixup nan` (or `TrainConfig::mixup(f32::NAN)`) hung forever in the Beta sampler.
  `Rng::gamma` now panics on a shape that is not finite and positive, and the config check
  rejects it first.
- `train` silently accepted a negative or NaN `--lr`, `--l2` or `--weight-decay`, a
  `--batch-size` or `--threads` of 0 (quietly treated as 1), schedules such as `exp:-1`
  (alternating-sign learning rate) or `step:0.5:0`, and a `--cutout` larger than the image.
  All of these are now errors, and an unknown `--optimizer` is reported before the dataset loads.
- `expand` into a folder that held a larger expansion removes the leftover `data_batch_*.bin`
  files, which `train` would otherwise have loaded as extra training images.
- Flags given a value are honoured: `--tta=false` or `--resume=no` now turn the flag off instead
  of on, and an unrecognised value such as `--json=maybe` is an error.
- The validation split no longer depends on `--seed`. A `train --resume` without the original
  seed used to hold out a different 10%, mostly images the model had already trained on.
- A model file whose convolution needs an enormous im2col buffer (e.g. a 1000×1000 kernel with
  padding 1000 on a 1×1 input) is rejected on load instead of aborting the first prediction.
- JPEG: a scan stops once its data runs out instead of decoding padding bits for every
  remaining block, so a 66 KB file of empty scans decodes in 0.2 s instead of 36 s.
- PNG: `tRNS` transparency is honoured. Transparent palette entries and colour-keyed grey or RGB
  pixels become white like other transparent pixels, instead of showing their stored colour.
- `--help` says which commands accept `--dataset`, `--data`, `--model` and `--threads`.
- Saving a model writes a temporary file and renames it, so an interrupted save can no longer
  corrupt the previous model.
- Model files with oversized layer shapes, or with no layers, are rejected with an error instead of crashing.
- PPM: samples above `maxval` are rejected instead of wrapping around, and a huge header no longer allocates gigabytes.
- BMP: 32-bit `BI_BITFIELDS` colour masks are honoured.
- `predict` and `evaluate` report a model with the wrong input size or classes instead of panicking.
- `train --resume` no longer overwrites the resumed model with a worse epoch.
- `--clip` rejects zero and negative norms.
- `expand` refuses to write into its source folder, even when the path is spelled differently.
- Unknown commands are reported before option errors.
- `cargo doc` no longer overwrites the library docs with the binary's.

## [0.2.0] - 2026-10-21

### Added
- **Regularisation:** `Dropout` layer, L2 weight decay (`--l2`) and gradient clipping (`--clip`).
- **Activation functions:** LeakyReLU, ELU, Sigmoid, Tanh and Softplus alongside ReLU (`--activation`).
- **Mean-squared-error loss** as an alternative to cross-entropy (`--loss mse`).
- **Weight initialisers:** He, Xavier, uniform and zero (`--init`).
- **Learning-rate schedules:** constant, exponential, step and time-based (`--schedule`).
- `TrainConfig` builder API (`TrainConfig::new().epochs(30).l2(1e-4)…`).
- **Ensembles:** `--model` accepts several files or a folder and averages the predictions.
- **Offline dataset expansion:** the `expand` command writes flipped, shifted and rotated copies.
- **Photo preprocessing:** `--fit crop|pad|stretch`, `--auto-contrast`, and test-time augmentation (`--tta`).
- Pre-trained models in `models/`: a single model and a 3-model ensemble.
- Docs (`docs/`), contributing guide, issue and PR templates, `.editorconfig`.
- Examples: `cargo run -p pawnet-nn --example xor` and `cargo run -p pawnet --example classify`.

### Changed
- Split into a Cargo workspace: `pawnet-nn` (framework), `pawnet` (library) and
  `pawnet-cli` (binary).
- Model files are now format version 2. Version 1 files still load.
- The default network adds 25% dropout before the output layer.
- Training accepts any number of `data_batch_<n>.bin` files.

## [0.1.0] - 2026-10-21

### Added
- First release: a from-scratch CNN in pure Rust, trained on the CIFAR-10 animal classes,
  with `train`, `evaluate`, `predict`, `export-samples` and `info` commands.
