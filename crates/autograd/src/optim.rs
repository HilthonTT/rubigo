//! Gradient-descent optimizers, in the style of `torch.optim`: each owns handles to the
//! parameters it updates and reads their accumulated gradients in [`Optimizer::step`].
//!
//! ```
//! use rubigo_autograd::optim::{Adam, Optimizer};
//! use rubigo_autograd::Tensor;
//!
//! // Minimise (x − 3)².
//! let x = Tensor::scalar(0.0).requires_grad();
//! let mut opt = Adam::new(vec![x.clone()], 0.1);
//! for _ in 0..300 {
//!     opt.zero_grad();
//!     x.add_scalar(-3.0).powf(2.0).backward();
//!     opt.step();
//! }
//! assert!((x.item() - 3.0).abs() < 1e-2);
//! ```

use crate::tensor::Tensor;

/// Updates parameters from their gradients.
pub trait Optimizer {
    /// Applies one update to every parameter that has a gradient; parameters without
    /// one (e.g. unused in the last forward pass) are left alone.
    fn step(&mut self);

    /// The parameters being optimised.
    fn parameters(&self) -> &[Tensor];

    /// Clears the gradients of all parameters; call it before each `backward`.
    fn zero_grad(&self) {
        self.parameters().iter().for_each(Tensor::zero_grad);
    }

    /// The current learning rate.
    fn learning_rate(&self) -> f64;

    /// Changes the learning rate, e.g. from a schedule.
    fn set_learning_rate(&mut self, learning_rate: f64);
}

/// Scales all gradients down so their combined L2 norm is at most `max_norm`, like
/// `torch.nn.utils.clip_grad_norm_`. Returns the norm before clipping.
pub fn clip_grad_norm(parameters: &[Tensor], max_norm: f64) -> f64 {
    let grads: Vec<Option<Vec<f64>>> = parameters.iter().map(Tensor::grad).collect();
    let l2 = |unit: f64| {
        let squares = grads.iter().flatten().flatten().map(|g| (g / unit).powi(2));
        squares.sum::<f64>().sqrt()
    };
    // Measuring in units of the largest gradient keeps the squares of exploding gradients
    // (the very case clipping is for) from overflowing; 1 is exact in the usual case.
    let (mut unit, mut norm) = (1.0, l2(1.0));
    if norm == f64::INFINITY {
        let values = grads.iter().flatten().flatten();
        unit = values.fold(0.0, |m: f64, g| m.max(g.abs()));
        norm = l2(unit);
    }
    if norm * unit > max_norm && norm > 0.0 {
        for (p, g) in parameters.iter().zip(&grads) {
            if let Some(g) = g {
                let clipped = g.iter().map(|v| v / unit * (max_norm / norm)).collect();
                p.set_grad(Some(clipped));
            }
        }
    }
    norm * unit
}

/// Allocates zeroed per-parameter state once.
fn state_for(state: &mut Vec<Vec<f64>>, params: &[Tensor]) {
    if state.len() != params.len() {
        *state = params.iter().map(|p| vec![0.0; p.numel()]).collect();
    }
}

/// Stochastic gradient descent with optional momentum, Nesterov momentum and L2 weight
/// decay, matching `torch.optim.SGD`:
/// `g ← g + λθ`, `v ← μv + g`, `θ ← θ − η·(nesterov ? g + μv : v)`.
#[derive(Clone, Debug)]
pub struct Sgd {
    params: Vec<Tensor>,
    learning_rate: f64,
    momentum: f64,
    nesterov: bool,
    weight_decay: f64,
    velocity: Vec<Vec<f64>>,
}

impl Sgd {
    /// Plain SGD with learning rate `learning_rate`.
    pub fn new(params: Vec<Tensor>, learning_rate: f64) -> Sgd {
        Sgd {
            params,
            learning_rate,
            momentum: 0.0,
            nesterov: false,
            weight_decay: 0.0,
            velocity: Vec::new(),
        }
    }

    /// Momentum factor `μ` (default 0).
    pub fn momentum(mut self, momentum: f64) -> Sgd {
        self.momentum = momentum;
        self
    }

    /// Uses Nesterov momentum (default off).
    pub fn nesterov(mut self, nesterov: bool) -> Sgd {
        self.nesterov = nesterov;
        self
    }

    /// L2 penalty `λ` added to the gradient (default 0).
    pub fn weight_decay(mut self, weight_decay: f64) -> Sgd {
        self.weight_decay = weight_decay;
        self
    }
}

impl Optimizer for Sgd {
    fn step(&mut self) {
        state_for(&mut self.velocity, &self.params);
        for (p, v) in self.params.iter().zip(&mut self.velocity) {
            let Some(grad) = p.grad() else { continue };
            let mut theta = p.data_mut();
            for ((t, mut g), v) in theta.iter_mut().zip(grad).zip(v.iter_mut()) {
                g += self.weight_decay * *t;
                let update = if self.momentum == 0.0 {
                    g
                } else {
                    *v = self.momentum * *v + g;
                    if self.nesterov {
                        g + self.momentum * *v
                    } else {
                        *v
                    }
                };
                *t -= self.learning_rate * update;
            }
        }
    }

    fn parameters(&self) -> &[Tensor] {
        &self.params
    }

    fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    fn set_learning_rate(&mut self, learning_rate: f64) {
        self.learning_rate = learning_rate;
    }
}

/// Shared moment estimates of [`Adam`] and [`AdamW`].
#[derive(Clone, Debug)]
struct Moments {
    beta1: f64,
    beta2: f64,
    eps: f64,
    /// Number of updates each parameter has received. Kept per parameter, as in
    /// PyTorch, so a parameter that had no gradient in early steps still gets the full
    /// bias correction on its first update.
    steps: Vec<i32>,
    m: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
}

impl Moments {
    fn new() -> Moments {
        Moments {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            steps: Vec::new(),
            m: Vec::new(),
            v: Vec::new(),
        }
    }

    /// One Adam update. `l2` is added to the gradient (coupled weight decay); `decoupled`
    /// shrinks the weights directly (AdamW).
    fn step(&mut self, params: &[Tensor], learning_rate: f64, l2: f64, decoupled: f64) {
        state_for(&mut self.m, params);
        state_for(&mut self.v, params);
        if self.steps.len() != params.len() {
            self.steps = vec![0; params.len()];
        }
        for (((p, m), v), step) in params
            .iter()
            .zip(&mut self.m)
            .zip(&mut self.v)
            .zip(&mut self.steps)
        {
            let Some(grad) = p.grad() else { continue };
            *step = step.saturating_add(1);
            let c1 = 1.0 - self.beta1.powi(*step);
            let c2 = 1.0 - self.beta2.powi(*step);
            let mut theta = p.data_mut();
            for (((t, mut g), m), v) in theta
                .iter_mut()
                .zip(grad)
                .zip(m.iter_mut())
                .zip(v.iter_mut())
            {
                g += l2 * *t;
                *m = self.beta1 * *m + (1.0 - self.beta1) * g;
                *v = self.beta2 * *v + (1.0 - self.beta2) * g * g;
                *t -= learning_rate * decoupled * *t;
                *t -= learning_rate * (*m / c1) / ((*v / c2).sqrt() + self.eps);
            }
        }
    }
}

macro_rules! adam_setters {
    ($name:ident) => {
        impl $name {
            /// Decay rates of the first and second moment estimates (default 0.9, 0.999).
            pub fn betas(mut self, beta1: f64, beta2: f64) -> $name {
                self.moments.beta1 = beta1;
                self.moments.beta2 = beta2;
                self
            }

            /// Term added to the denominator for stability (default 1e-8).
            pub fn eps(mut self, eps: f64) -> $name {
                self.moments.eps = eps;
                self
            }
        }
    };
}

/// Adam (Kingma & Ba, 2015) with optional L2 weight decay added to the gradient, matching
/// `torch.optim.Adam`.
#[derive(Clone, Debug)]
pub struct Adam {
    params: Vec<Tensor>,
    learning_rate: f64,
    weight_decay: f64,
    moments: Moments,
}

impl Adam {
    /// Adam with learning rate `learning_rate` (1e-3 is the usual default).
    pub fn new(params: Vec<Tensor>, learning_rate: f64) -> Adam {
        Adam {
            params,
            learning_rate,
            weight_decay: 0.0,
            moments: Moments::new(),
        }
    }

    /// L2 penalty `λ` added to the gradient (default 0). For decoupled decay use
    /// [`AdamW`].
    pub fn weight_decay(mut self, weight_decay: f64) -> Adam {
        self.weight_decay = weight_decay;
        self
    }
}

adam_setters!(Adam);

impl Optimizer for Adam {
    fn step(&mut self) {
        self.moments
            .step(&self.params, self.learning_rate, self.weight_decay, 0.0);
    }

    fn parameters(&self) -> &[Tensor] {
        &self.params
    }

    fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    fn set_learning_rate(&mut self, learning_rate: f64) {
        self.learning_rate = learning_rate;
    }
}

/// AdamW (Loshchilov & Hutter, 2019): Adam with weight decay decoupled from the
/// gradient, `θ ← θ − η·λ·θ` each step, matching `torch.optim.AdamW`.
#[derive(Clone, Debug)]
pub struct AdamW {
    params: Vec<Tensor>,
    learning_rate: f64,
    weight_decay: f64,
    moments: Moments,
}

impl AdamW {
    /// AdamW with learning rate `learning_rate` and weight decay 0.01.
    pub fn new(params: Vec<Tensor>, learning_rate: f64) -> AdamW {
        AdamW {
            params,
            learning_rate,
            weight_decay: 0.01,
            moments: Moments::new(),
        }
    }

    /// Decoupled weight decay `λ` (default 0.01).
    pub fn weight_decay(mut self, weight_decay: f64) -> AdamW {
        self.weight_decay = weight_decay;
        self
    }
}

adam_setters!(AdamW);

impl Optimizer for AdamW {
    fn step(&mut self) {
        self.moments
            .step(&self.params, self.learning_rate, 0.0, self.weight_decay);
    }

    fn parameters(&self) -> &[Tensor] {
        &self.params
    }

    fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    fn set_learning_rate(&mut self, learning_rate: f64) {
        self.learning_rate = learning_rate;
    }
}

/// RMSprop (Hinton, 2012) with optional momentum and L2 weight decay, matching
/// `torch.optim.RMSprop`: `v ← αv + (1 − α)g²`, then a step along `g / (√v + ε)`.
///
/// Dividing by the recent size of each gradient gives every parameter its own step size,
/// without Adam's bias correction or running mean of the gradient.
#[derive(Clone, Debug)]
pub struct RmsProp {
    params: Vec<Tensor>,
    learning_rate: f64,
    alpha: f64,
    eps: f64,
    momentum: f64,
    weight_decay: f64,
    square_avg: Vec<Vec<f64>>,
    velocity: Vec<Vec<f64>>,
}

impl RmsProp {
    /// RMSprop with learning rate `learning_rate` (0.01 is the usual default).
    pub fn new(params: Vec<Tensor>, learning_rate: f64) -> RmsProp {
        RmsProp {
            params,
            learning_rate,
            alpha: 0.99,
            eps: 1e-8,
            momentum: 0.0,
            weight_decay: 0.0,
            square_avg: Vec::new(),
            velocity: Vec::new(),
        }
    }

    /// Decay rate `α` of the running mean of squared gradients (default 0.99).
    pub fn alpha(mut self, alpha: f64) -> RmsProp {
        self.alpha = alpha;
        self
    }

    /// Term added to the denominator for stability (default 1e-8).
    pub fn eps(mut self, eps: f64) -> RmsProp {
        self.eps = eps;
        self
    }

    /// Momentum factor (default 0).
    pub fn momentum(mut self, momentum: f64) -> RmsProp {
        self.momentum = momentum;
        self
    }

    /// L2 penalty `λ` added to the gradient (default 0).
    pub fn weight_decay(mut self, weight_decay: f64) -> RmsProp {
        self.weight_decay = weight_decay;
        self
    }
}

impl Optimizer for RmsProp {
    fn step(&mut self) {
        state_for(&mut self.square_avg, &self.params);
        state_for(&mut self.velocity, &self.params);
        for ((p, square_avg), velocity) in self
            .params
            .iter()
            .zip(&mut self.square_avg)
            .zip(&mut self.velocity)
        {
            let Some(grad) = p.grad() else { continue };
            let mut theta = p.data_mut();
            for (((t, mut g), s), v) in theta
                .iter_mut()
                .zip(grad)
                .zip(square_avg.iter_mut())
                .zip(velocity.iter_mut())
            {
                g += self.weight_decay * *t;
                *s = self.alpha * *s + (1.0 - self.alpha) * g * g;
                *v = self.momentum * *v + g / (s.sqrt() + self.eps);
                *t -= self.learning_rate * *v;
            }
        }
    }

    fn parameters(&self) -> &[Tensor] {
        &self.params
    }

    fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    fn set_learning_rate(&mut self, learning_rate: f64) {
        self.learning_rate = learning_rate;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipping_survives_gradients_whose_squares_overflow() {
        let p = Tensor::param(vec![0.0, 0.0], &[2]);
        for (gradient, max_norm) in [
            ([3.0, 4.0], 1.0),
            ([3e200, -4e200], 1.0),
            ([3e200, 4e200], 50.0),
        ] {
            p.set_grad(Some(gradient.to_vec()));
            let norm = clip_grad_norm(std::slice::from_ref(&p), max_norm);
            assert!((norm / gradient[0].hypot(gradient[1]) - 1.0).abs() < 1e-12);
            let g = p.grad().unwrap();
            assert!((g[0] - 0.6 * max_norm).abs() < 1e-12 * max_norm, "{g:?}");
            assert!(
                (g[1].abs() - 0.8 * max_norm).abs() < 1e-12 * max_norm,
                "{g:?}"
            );
        }
        // Small gradients are left exactly as they were.
        p.set_grad(Some(vec![0.1, 0.2]));
        clip_grad_norm(std::slice::from_ref(&p), 1.0);
        assert_eq!(p.grad().unwrap(), [0.1, 0.2]);
    }

    #[test]
    fn rmsprop_takes_the_documented_steps() {
        let p = Tensor::param(vec![1.0], &[1]);
        let mut opt = RmsProp::new(vec![p.clone()], 0.1).alpha(0.9).momentum(0.5);
        p.set_grad(Some(vec![2.0]));
        opt.step(); // v = 0.1 · 4, step = 2 / √0.4
        let first = 2.0 / 0.4f64.sqrt();
        assert!((p.item() - (1.0 - 0.1 * first)).abs() < 1e-7);
        opt.step(); // v = 0.9 · 0.4 + 0.1 · 4
        let second = 0.5 * first + 2.0 / 0.76f64.sqrt();
        assert!((p.item() - (1.0 - 0.1 * (first + second))).abs() < 1e-7);
    }
}
