//! Neural-network building blocks on top of [`Tensor`], in the style of `torch.nn`.
//!
//! ```
//! use rubigo_autograd::nn::{Linear, Module, Relu, Sequential};
//! use rubigo_autograd::Tensor;
//! use rubigo_core::Rng;
//!
//! let mut rng = Rng::new(0);
//! let model = Sequential::new()
//!     .add(Linear::new(4, 8, &mut rng))
//!     .add(Relu)
//!     .add(Linear::new(8, 3, &mut rng));
//! let y = model.forward(&Tensor::zeros(&[5, 4]));
//! assert_eq!(y.shape(), &[5, 3]);
//! assert_eq!(model.parameters().len(), 4);
//! ```

use std::cell::{Cell, RefCell};

use rubigo_core::Rng;

use crate::tensor::Tensor;

/// A differentiable function with trainable parameters.
pub trait Module {
    /// Applies the module to a batch.
    fn forward(&self, input: &Tensor) -> Tensor;

    /// The trainable tensors, to hand to an [`Optimizer`](crate::optim::Optimizer).
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    /// Switches between training and evaluation behaviour (e.g. [`Dropout`]).
    fn set_training(&self, _training: bool) {}

    /// Clears the gradients of all parameters.
    fn zero_grad(&self) {
        self.parameters().iter().for_each(Tensor::zero_grad);
    }

    /// Total number of trainable scalars.
    fn num_parameters(&self) -> usize {
        self.parameters().iter().map(Tensor::numel).sum()
    }
}

/// Weight initialisation schemes for [`Linear`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Init {
    /// He/Kaiming normal: `N(0, 2 / fan_in)`, suited to ReLU-like activations.
    #[default]
    KaimingNormal,
    /// Glorot/Xavier uniform: `U(±√(6 / (fan_in + fan_out)))`, suited to tanh and
    /// sigmoid.
    XavierUniform,
}

/// A fully connected layer `y = x·W + b` with `W` of shape `[in, out]` and `b` of shape
/// `[out]`. Accepts inputs of shape `[batch, in]` (or `[in]`, or any `[…, in]`).
#[derive(Clone, Debug)]
pub struct Linear {
    weight: Tensor,
    bias: Tensor,
}

impl Linear {
    /// A layer with Kaiming-normal weights and zero biases.
    pub fn new(inputs: usize, outputs: usize, rng: &mut Rng) -> Linear {
        Linear::with_init(inputs, outputs, Init::default(), rng)
    }

    /// A layer with the given weight initialisation and zero biases.
    pub fn with_init(inputs: usize, outputs: usize, init: Init, rng: &mut Rng) -> Linear {
        let data = match init {
            Init::KaimingNormal => {
                let std = (2.0 / inputs.max(1) as f64).sqrt();
                (0..inputs * outputs)
                    .map(|_| rng.gaussian(0.0, std))
                    .collect()
            }
            Init::XavierUniform => {
                let limit = (6.0 / (inputs + outputs).max(1) as f64).sqrt();
                (0..inputs * outputs)
                    .map(|_| rng.uniform(-limit, limit))
                    .collect()
            }
        };
        Linear {
            weight: Tensor::param(data, &[inputs, outputs]),
            bias: Tensor::zeros(&[outputs]).requires_grad(),
        }
    }

    /// A layer from existing tensors (`weight` `[in, out]`, `bias` `[out]`), which should
    /// [require gradients](Tensor::requires_grad) to be trainable.
    ///
    /// # Panics
    ///
    /// If the shapes do not match.
    pub fn from_tensors(weight: Tensor, bias: Tensor) -> Linear {
        assert!(
            weight.ndim() == 2 && bias.shape() == [weight.shape()[1]],
            "Linear needs weight [in, out] and bias [out], got {:?} and {:?}",
            weight.shape(),
            bias.shape()
        );
        Linear { weight, bias }
    }

    /// The `[in, out]` weight matrix.
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// The `[out]` bias vector.
    pub fn bias(&self) -> &Tensor {
        &self.bias
    }

    /// Number of input features.
    pub fn inputs(&self) -> usize {
        self.weight.shape()[0]
    }

    /// Number of output features.
    pub fn outputs(&self) -> usize {
        self.weight.shape()[1]
    }
}

impl Module for Linear {
    fn forward(&self, input: &Tensor) -> Tensor {
        input.matmul(&self.weight).add(&self.bias)
    }

    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.bias.clone()]
    }
}

/// Modules applied one after another.
#[derive(Default)]
pub struct Sequential {
    layers: Vec<Box<dyn Module>>,
}

impl Sequential {
    /// An empty sequence (the identity).
    pub fn new() -> Sequential {
        Sequential::default()
    }

    /// Appends a module and returns the sequence, for chaining.
    #[allow(clippy::should_implement_trait)]
    pub fn add(mut self, module: impl Module + 'static) -> Sequential {
        self.layers.push(Box::new(module));
        self
    }

    /// Appends a module in place.
    pub fn push(&mut self, module: impl Module + 'static) {
        self.layers.push(Box::new(module));
    }

    /// Number of modules.
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// Whether the sequence is empty.
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl Module for Sequential {
    fn forward(&self, input: &Tensor) -> Tensor {
        self.layers
            .iter()
            .fold(input.clone(), |x, layer| layer.forward(&x))
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.layers.iter().flat_map(|l| l.parameters()).collect()
    }

    fn set_training(&self, training: bool) {
        self.layers.iter().for_each(|l| l.set_training(training));
    }
}

macro_rules! activation_module {
    ($(#[$doc:meta])* $name:ident, |$x:ident| $body:expr) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $name;

        impl Module for $name {
            fn forward(&self, $x: &Tensor) -> Tensor {
                $body
            }
        }
    };
}

activation_module!(
    /// [`Tensor::relu`] as a module.
    Relu,
    |x| x.relu()
);
activation_module!(
    /// [`Tensor::tanh`] as a module.
    Tanh,
    |x| x.tanh()
);
activation_module!(
    /// [`Tensor::sigmoid`] as a module.
    Sigmoid,
    |x| x.sigmoid()
);
activation_module!(
    /// [`Tensor::gelu`] as a module.
    Gelu,
    |x| x.gelu()
);

activation_module!(
    /// [`Tensor::silu`] as a module.
    Silu,
    |x| x.silu()
);
activation_module!(
    /// [`Tensor::softplus`] as a module.
    Softplus,
    |x| x.softplus()
);
activation_module!(
    /// [`Tensor::elu`] with `α = 1` as a module.
    Elu,
    |x| x.elu(1.0)
);

/// Inverted dropout: in training mode, zeroes each element with probability `p` and
/// scales the survivors by `1 / (1 − p)`; in evaluation mode, the identity.
/// Starts in training mode.
#[derive(Debug)]
pub struct Dropout {
    p: f64,
    rng: RefCell<Rng>,
    training: Cell<bool>,
}

impl Dropout {
    /// # Panics
    ///
    /// If `p` is not in `[0, 1)`.
    pub fn new(p: f64, seed: u64) -> Dropout {
        assert!(
            (0.0..1.0).contains(&p),
            "dropout probability must be in [0, 1), got {p}"
        );
        Dropout {
            p,
            rng: RefCell::new(Rng::new(seed)),
            training: Cell::new(true),
        }
    }

    /// Whether the module is in training mode.
    pub fn is_training(&self) -> bool {
        self.training.get()
    }
}

impl Module for Dropout {
    fn forward(&self, input: &Tensor) -> Tensor {
        if !self.training.get() || self.p == 0.0 {
            return input.clone();
        }
        let keep = 1.0 / (1.0 - self.p);
        let mut rng = self.rng.borrow_mut();
        let mask = (0..input.numel())
            .map(|_| if rng.bernoulli(self.p) { 0.0 } else { keep })
            .collect();
        input.mul(&Tensor::new(mask, input.shape()))
    }

    fn set_training(&self, training: bool) {
        self.training.set(training);
    }
}

/// Layer normalisation over the last axis (Ba et al., 2016):
/// `(x − mean) / √(var + ε) · γ + β`, with learnable `γ` (ones) and `β` (zeros).
#[derive(Clone, Debug)]
pub struct LayerNorm {
    gamma: Tensor,
    beta: Tensor,
    eps: f64,
}

impl LayerNorm {
    /// Normalises vectors of `features` values, with `ε = 1e-5`.
    pub fn new(features: usize) -> LayerNorm {
        LayerNorm {
            gamma: Tensor::ones(&[features]).requires_grad(),
            beta: Tensor::zeros(&[features]).requires_grad(),
            eps: 1e-5,
        }
    }

    /// Sets the `ε` added to the variance.
    pub fn eps(mut self, eps: f64) -> LayerNorm {
        self.eps = eps;
        self
    }
}

impl Module for LayerNorm {
    fn forward(&self, input: &Tensor) -> Tensor {
        let axis = input
            .ndim()
            .checked_sub(1)
            .expect("LayerNorm needs at least a 1-D input");
        let centred = input.sub(&input.mean_axis(axis, true));
        let variance = centred.powf(2.0).mean_axis(axis, true);
        centred
            .div(&variance.add_scalar(self.eps).sqrt())
            .mul(&self.gamma)
            .add(&self.beta)
    }

    fn parameters(&self) -> Vec<Tensor> {
        vec![self.gamma.clone(), self.beta.clone()]
    }
}
