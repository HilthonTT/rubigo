//! Reverse-mode automatic differentiation for [Rubigo](https://github.com/HilthonTT/rubigo):
//! n-dimensional `f64` tensors that record a dynamic (define-by-run) graph as you compute,
//! in the spirit of PyTorch's autograd.
//!
//! * [`Tensor`]: the differentiable array, with broadcasting arithmetic (also through
//!   `+ - * /`), elementwise functions, [`matmul`](Tensor::matmul), reshapes, reductions
//!   and [`softmax`](Tensor::softmax); [`backward`](Tensor::backward) fills the leaves'
//!   [`grad`](Tensor::grad)
//! * [`no_grad`] to compute without building a graph, [`gradcheck`] to verify gradients
//! * [`loss`]: cross-entropy, MSE, Huber and binary cross-entropy with logits
//! * [`nn`]: [`Module`](nn::Module)s such as [`Linear`](nn::Linear) and
//!   [`Sequential`](nn::Sequential); [`optim`]: [`Sgd`](optim::Sgd),
//!   [`Adam`](optim::Adam), [`AdamW`](optim::AdamW) and [`RmsProp`](optim::RmsProp)
//! * [`MlpClassifier`] and [`MlpRegressor`]: ready-made networks behind the Rubigo
//!   [`Fit`](rubigo_core::Fit) / [`Predict`](rubigo_core::Predict) traits
//!
//! ```
//! use rubigo_autograd::Tensor;
//!
//! // y = Σ (x·w + b)², differentiated with respect to w and b.
//! let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
//! let w = Tensor::param(vec![0.5, -1.0], &[2, 1]);
//! let b = Tensor::param(vec![0.1], &[1]);
//! let z = &x.matmul(&w) + &b; // [2, 1]; b is broadcast
//! let y = (&z * &z).sum();
//! y.backward();
//!
//! // ∂y/∂w = xᵀ · 2z and ∂y/∂b = Σ 2z
//! let two_z: Vec<f64> = z.data().iter().map(|v| 2.0 * v).collect();
//! assert_eq!(b.grad().unwrap(), vec![two_z[0] + two_z[1]]);
//! assert_eq!(
//!     w.grad().unwrap(),
//!     vec![1.0 * two_z[0] + 3.0 * two_z[1], 2.0 * two_z[0] + 4.0 * two_z[1]]
//! );
//! ```
//!
//! # Semantics
//!
//! * Only tensors marked with [`requires_grad`](Tensor::requires_grad) (or built from
//!   one) are recorded; everything else is a constant and costs no graph memory.
//! * Gradients accumulate in leaves across `backward` calls until
//!   [`zero_grad`](Tensor::zero_grad); a tensor used several times receives the sum of
//!   all contributions.
//! * The graph is kept after `backward` and freed when the last handle to its output is
//!   dropped. Both the backward pass and the freeing are iterative, so graphs of any
//!   depth are fine.
//! * Tensors are `Rc`-based and therefore not `Send`: each thread builds its own graphs.

pub mod check;
pub mod loss;
pub mod mlp;
pub mod nn;
mod ops;
pub mod optim;
pub mod shape;
mod tensor;

pub use check::gradcheck;
pub use mlp::{Activation, MlpClassifier, MlpClassifierParams, MlpRegressor, MlpRegressorParams};
pub use tensor::{Tensor, is_grad_enabled, no_grad};
