//! Multi-layer perceptrons trained with [`Adam`] on mini-batches, plugged into the
//! Rubigo [`Fit`] / [`Predict`] traits like scikit-learn's `MLPClassifier` and
//! `MLPRegressor`.
//!
//! The networks are sensitive to feature scale: standardise the records first (e.g. with
//! a scaler from `rubigo-preprocessing` in a [`Pipeline`](rubigo_core::Pipeline)).
//!
//! ```
//! use rubigo_autograd::{MlpClassifier, Activation};
//! use rubigo_core::{datasets, metrics, Fit, Predict};
//!
//! let data = datasets::make_moons(200, 0.1, 0);
//! let model = MlpClassifier::params()
//!     .hidden(&[16, 16])
//!     .activation(Activation::Tanh)
//!     .learning_rate(0.01)
//!     .epochs(100)
//!     .fit(&data)?;
//! let accuracy = metrics::accuracy(data.targets(), &model.predict(data.records()));
//! assert!(accuracy > 0.9);
//! # Ok::<(), rubigo_core::Error>(())
//! ```

use rubigo_core::traits::assert_features;
use rubigo_core::{
    Dataset, Error, Fit, Matrix, ParamGuard, Predict, PredictProba, Result, Rng, ensure,
};

use crate::loss::{cross_entropy, mse};
use crate::nn::{Init, Linear, Module};
use crate::optim::{Adam, Optimizer};
use crate::tensor::{Tensor, no_grad};

/// The non-linearity between hidden layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Activation {
    /// `max(x, 0)`; weights use Kaiming initialisation.
    #[default]
    Relu,
    /// Hyperbolic tangent; weights use Xavier initialisation.
    Tanh,
    /// Logistic function; weights use Xavier initialisation.
    Sigmoid,
    /// GELU (tanh approximation); weights use Kaiming initialisation.
    Gelu,
    /// SiLU / swish; weights use Kaiming initialisation.
    Silu,
}

impl Activation {
    /// Applies the activation elementwise.
    pub fn apply(self, x: &Tensor) -> Tensor {
        match self {
            Activation::Relu => x.relu(),
            Activation::Tanh => x.tanh(),
            Activation::Sigmoid => x.sigmoid(),
            Activation::Gelu => x.gelu(),
            Activation::Silu => x.silu(),
        }
    }

    fn init(self) -> Init {
        match self {
            Activation::Relu | Activation::Gelu | Activation::Silu => Init::KaimingNormal,
            Activation::Tanh | Activation::Sigmoid => Init::XavierUniform,
        }
    }
}

/// Hyperparameters shared by the classifier and the regressor.
#[derive(Clone, Debug, PartialEq)]
struct Config {
    hidden: Vec<usize>,
    activation: Activation,
    learning_rate: f64,
    epochs: usize,
    batch_size: usize,
    alpha: f64,
    tol: f64,
    n_iter_no_change: usize,
    seed: u64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            hidden: vec![100],
            activation: Activation::default(),
            learning_rate: 1e-3,
            epochs: 200,
            batch_size: 32,
            alpha: 1e-4,
            tol: 1e-4,
            n_iter_no_change: 10,
            seed: 0,
        }
    }
}

impl Config {
    fn check(&self) -> Result<()> {
        ensure!(
            self.hidden.iter().all(|&h| h > 0),
            "hidden layer sizes must be positive, got {:?}",
            self.hidden
        );
        ensure!(
            self.learning_rate.is_finite() && self.learning_rate > 0.0,
            "learning_rate must be a finite positive number, got {}",
            self.learning_rate
        );
        ensure!(self.epochs >= 1, "epochs must be at least 1");
        ensure!(self.batch_size >= 1, "batch_size must be at least 1");
        ensure!(
            self.alpha.is_finite() && self.alpha >= 0.0,
            "alpha must be a finite non-negative number, got {}",
            self.alpha
        );
        ensure!(
            self.tol.is_finite() && self.tol >= 0.0,
            "tol must be a finite non-negative number, got {}",
            self.tol
        );
        ensure!(
            self.n_iter_no_change >= 1,
            "n_iter_no_change must be at least 1"
        );
        Ok(())
    }

    /// Trains a network with `outputs` outputs on `records`; `loss(output, rows)` scores
    /// the network's output for the given rows of the dataset.
    fn train(
        &self,
        records: &Matrix,
        outputs: usize,
        loss: impl Fn(&Tensor, &[usize]) -> Tensor,
    ) -> Result<(Network, Vec<f64>)> {
        if !records.is_finite() {
            return Err(Error::invalid_parameter(
                "the records contain NaN or infinite values",
            ));
        }
        let mut rng = Rng::new(self.seed);
        let network = Network::new(
            records.cols(),
            &self.hidden,
            outputs,
            self.activation,
            &mut rng,
        );
        let mut optimizer = Adam::new(network.parameters(), self.learning_rate);
        let weights: Vec<Tensor> = network.layers.iter().map(|l| l.weight().clone()).collect();

        let n = records.rows();
        let mut order: Vec<usize> = (0..n).collect();
        let mut curve = Vec::with_capacity(self.epochs);
        let (mut best, mut stale) = (f64::INFINITY, 0);
        for epoch in 0..self.epochs {
            rng.shuffle(&mut order);
            let mut total = 0.0;
            for batch in order.chunks(self.batch_size) {
                let x = Tensor::from_matrix(&records.select_rows(batch));
                let mut objective = loss(&network.forward(&x), batch);
                if self.alpha > 0.0 {
                    // scikit-learn's penalty: α/2 · Σ‖W‖² / batch size (biases excluded).
                    let penalty = weights
                        .iter()
                        .map(|w| w.powf(2.0).sum())
                        .reduce(|a, b| a.add(&b))
                        .expect("at least one layer");
                    objective =
                        objective.add(&penalty.mul_scalar(0.5 * self.alpha / batch.len() as f64));
                }
                optimizer.zero_grad();
                objective.backward();
                optimizer.step();
                total += objective.item() * batch.len() as f64;
            }
            let epoch_loss = total / n as f64;
            if !epoch_loss.is_finite() {
                return Err(Error::NotConverged(format!(
                    "the training loss became {epoch_loss} in epoch {}; lower the learning \
                     rate or standardise the data",
                    epoch + 1
                )));
            }
            curve.push(epoch_loss);
            if epoch_loss > best - self.tol {
                stale += 1;
                if stale >= self.n_iter_no_change {
                    break;
                }
            } else {
                stale = 0;
            }
            best = best.min(epoch_loss);
        }
        Ok((network, curve))
    }
}

/// Fully connected layers with an activation between them (none after the last).
#[derive(Clone, Debug)]
struct Network {
    layers: Vec<Linear>,
    activation: Activation,
}

impl Network {
    fn new(
        inputs: usize,
        hidden: &[usize],
        outputs: usize,
        activation: Activation,
        rng: &mut Rng,
    ) -> Network {
        let sizes: Vec<usize> = std::iter::once(inputs)
            .chain(hidden.iter().copied())
            .chain(std::iter::once(outputs))
            .collect();
        let last = sizes.len() - 2;
        let layers = sizes
            .windows(2)
            .enumerate()
            .map(|(i, w)| {
                let init = if i == last {
                    Init::XavierUniform
                } else {
                    activation.init()
                };
                Linear::with_init(w[0], w[1], init, rng)
            })
            .collect();
        Network { layers, activation }
    }

    /// Output of the last layer for a batch, without recording a graph.
    fn infer(&self, records: &Matrix) -> Tensor {
        no_grad(|| self.forward(&Tensor::from_matrix(records)))
    }
}

impl Module for Network {
    fn forward(&self, input: &Tensor) -> Tensor {
        let last = self.layers.len() - 1;
        self.layers
            .iter()
            .enumerate()
            .fold(input.clone(), |x, (i, layer)| {
                let y = layer.forward(&x);
                if i < last {
                    self.activation.apply(&y)
                } else {
                    y
                }
            })
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.layers.iter().flat_map(Linear::parameters).collect()
    }
}

macro_rules! mlp_params {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        ///
        /// | Setter | Default | Meaning |
        /// |--------|---------|---------|
        /// | [`hidden`](Self::hidden) | `[100]` | sizes of the hidden layers |
        /// | [`activation`](Self::activation) | [`Activation::Relu`] | hidden non-linearity |
        /// | [`learning_rate`](Self::learning_rate) | 1e-3 | Adam step size |
        /// | [`epochs`](Self::epochs) | 200 | maximum passes over the data |
        /// | [`batch_size`](Self::batch_size) | 32 | records per gradient step |
        /// | [`alpha`](Self::alpha) | 1e-4 | L2 penalty on the weights |
        /// | [`tol`](Self::tol) | 1e-4 | minimum improvement of the epoch loss |
        /// | [`n_iter_no_change`](Self::n_iter_no_change) | 10 | epochs without improvement before stopping |
        /// | [`seed`](Self::seed) | 0 | initialisation and shuffling seed |
        #[derive(Clone, Debug, Default, PartialEq)]
        pub struct $name {
            config: Config,
        }

        impl $name {
            /// Sizes of the hidden layers, input side first; empty for a linear model.
            pub fn hidden(mut self, sizes: &[usize]) -> Self {
                self.config.hidden = sizes.to_vec();
                self
            }

            /// The non-linearity after every hidden layer.
            pub fn activation(mut self, activation: Activation) -> Self {
                self.config.activation = activation;
                self
            }

            /// Adam's step size.
            pub fn learning_rate(mut self, learning_rate: f64) -> Self {
                self.config.learning_rate = learning_rate;
                self
            }

            /// Maximum number of passes over the training data (scikit-learn's
            /// `max_iter`).
            pub fn epochs(mut self, epochs: usize) -> Self {
                self.config.epochs = epochs;
                self
            }

            /// Number of records per mini-batch; the last batch of an epoch may be
            /// smaller.
            pub fn batch_size(mut self, batch_size: usize) -> Self {
                self.config.batch_size = batch_size;
                self
            }

            /// Strength of the L2 penalty `α/2 · Σ‖W‖² / batch size` on the weights
            /// (not the biases).
            pub fn alpha(mut self, alpha: f64) -> Self {
                self.config.alpha = alpha;
                self
            }

            /// Training stops once the epoch loss has failed to improve on the best so
            /// far by at least `tol` for [`n_iter_no_change`](Self::n_iter_no_change)
            /// epochs in a row. `0` only stops on no improvement at all.
            pub fn tol(mut self, tol: f64) -> Self {
                self.config.tol = tol;
                self
            }

            /// Epochs without sufficient improvement before stopping early.
            pub fn n_iter_no_change(mut self, n: usize) -> Self {
                self.config.n_iter_no_change = n;
                self
            }

            /// Seed for weight initialisation and batch shuffling; the same seed gives
            /// the same model.
            pub fn seed(mut self, seed: u64) -> Self {
                self.config.seed = seed;
                self
            }
        }

        impl ParamGuard for $name {
            fn check(&self) -> Result<()> {
                self.config.check()
            }
        }
    };
}

mlp_params!(
    /// Hyperparameters of [`MlpClassifier`].
    MlpClassifierParams
);
mlp_params!(
    /// Hyperparameters of [`MlpRegressor`].
    MlpRegressorParams
);

/// A multi-layer perceptron classifier: hidden layers with a non-linearity, then a
/// linear layer with one output per class, trained by minimising softmax cross-entropy.
#[derive(Clone, Debug)]
pub struct MlpClassifier {
    network: Network,
    n_classes: usize,
    loss_curve: Vec<f64>,
}

impl MlpClassifier {
    /// Default hyperparameters, to customise and [`fit`](Fit::fit).
    pub fn params() -> MlpClassifierParams {
        MlpClassifierParams::default()
    }

    /// Number of classes the model predicts.
    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    /// The mean training loss (including the penalty) after each epoch.
    pub fn loss_curve(&self) -> &[f64] {
        &self.loss_curve
    }

    /// The trained layers, input side first.
    pub fn layers(&self) -> &[Linear] {
        &self.network.layers
    }

    /// Raw class scores (logits), one row per record.
    pub fn decision_function(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.network.layers[0].inputs());
        self.network.infer(records).to_matrix()
    }
}

impl Fit<usize> for MlpClassifierParams {
    type Object = MlpClassifier;

    /// # Errors
    ///
    /// Invalid hyperparameters, an empty dataset, non-finite records, or a loss that
    /// diverges during training.
    fn fit(&self, dataset: &Dataset<usize>) -> Result<MlpClassifier> {
        self.check()?;
        dataset.ensure_samples(1)?;
        let n_classes = dataset.n_classes();
        let targets = dataset.targets();
        let (network, loss_curve) =
            self.config
                .train(dataset.records(), n_classes, |logits, rows| {
                    let batch: Vec<usize> = rows.iter().map(|&r| targets[r]).collect();
                    cross_entropy(logits, &batch)
                })?;
        Ok(MlpClassifier {
            network,
            n_classes,
            loss_curve,
        })
    }
}

impl Predict<usize> for MlpClassifier {
    fn predict(&self, records: &Matrix) -> Vec<usize> {
        self.decision_function(records)
            .iter_rows()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .fold((0, f64::NEG_INFINITY), |best, (c, &v)| {
                        if v > best.1 { (c, v) } else { best }
                    })
                    .0
            })
            .collect()
    }
}

impl PredictProba for MlpClassifier {
    fn predict_proba(&self, records: &Matrix) -> Matrix {
        assert_features(records, self.network.layers[0].inputs());
        no_grad(|| {
            self.network
                .forward(&Tensor::from_matrix(records))
                .softmax(1)
                .to_matrix()
        })
    }
}

/// A multi-layer perceptron regressor: hidden layers with a non-linearity, then a single
/// linear output, trained by minimising the mean squared error.
///
/// Targets are not rescaled: if they are large, standardise them too or raise the
/// learning rate.
#[derive(Clone, Debug)]
pub struct MlpRegressor {
    network: Network,
    loss_curve: Vec<f64>,
}

impl MlpRegressor {
    /// Default hyperparameters, to customise and [`fit`](Fit::fit).
    pub fn params() -> MlpRegressorParams {
        MlpRegressorParams::default()
    }

    /// The mean training loss (MSE plus the penalty) after each epoch.
    pub fn loss_curve(&self) -> &[f64] {
        &self.loss_curve
    }

    /// The trained layers, input side first.
    pub fn layers(&self) -> &[Linear] {
        &self.network.layers
    }
}

impl Fit<f64> for MlpRegressorParams {
    type Object = MlpRegressor;

    /// # Errors
    ///
    /// Invalid hyperparameters, an empty dataset, non-finite records or targets, or a
    /// loss that diverges during training.
    fn fit(&self, dataset: &Dataset<f64>) -> Result<MlpRegressor> {
        self.check()?;
        dataset.ensure_samples(1)?;
        let targets = dataset.targets();
        if !targets.iter().all(|t| t.is_finite()) {
            return Err(Error::invalid_parameter(
                "the targets contain NaN or infinite values",
            ));
        }
        let (network, loss_curve) = self.config.train(dataset.records(), 1, |output, rows| {
            let batch: Vec<f64> = rows.iter().map(|&r| targets[r]).collect();
            mse(output, &Tensor::new(batch, &[rows.len(), 1]))
        })?;
        Ok(MlpRegressor {
            network,
            loss_curve,
        })
    }
}

impl Predict<f64> for MlpRegressor {
    fn predict(&self, records: &Matrix) -> Vec<f64> {
        assert_features(records, self.network.layers[0].inputs());
        self.network.infer(records).to_vec()
    }
}
