//! Numerical gradient checking, like PyTorch's `torch.autograd.gradcheck`.

use crate::tensor::{Tensor, no_grad};

/// Compares the gradients [`Tensor::backward`] computes for `f` at `inputs` with central
/// finite differences `(f(x + ε) − f(x − ε)) / 2ε`, and returns the largest error
/// `|analytic − numeric| / max(1, |analytic|, |numeric|)` over every element of every
/// input that [requires gradients](Tensor::requires_grad).
///
/// A non-scalar output is first reduced to `Σ wᵢ·yᵢ` with fixed, distinct weights, so
/// every output element (not just their sum) is checked. The inputs' gradients are
/// cleared before and left holding the analytic gradient afterwards.
///
/// ```
/// use rubigo_autograd::{Tensor, gradcheck};
/// let x = Tensor::param(vec![0.3, -1.2, 2.0], &[3]);
/// let error = gradcheck(|t| t[0].tanh().mul(&t[0]), &[x], 1e-6);
/// assert!(error < 1e-6);
/// ```
pub fn gradcheck(f: impl Fn(&[Tensor]) -> Tensor, inputs: &[Tensor], eps: f64) -> f64 {
    let project = |y: &Tensor| -> Tensor {
        if y.numel() == 1 {
            y.sum()
        } else {
            let weights: Vec<f64> = (0..y.numel())
                .map(|i| 0.5 + ((i as f64) * 0.618_034).fract())
                .collect();
            y.mul(&Tensor::new(weights, y.shape())).sum()
        }
    };
    inputs.iter().for_each(Tensor::zero_grad);
    project(&f(inputs)).backward();

    let mut worst: f64 = 0.0;
    for input in inputs.iter().filter(|t| t.needs_grad()) {
        let analytic = input.grad().unwrap_or_else(|| vec![0.0; input.numel()]);
        for (i, &a) in analytic.iter().enumerate() {
            let original = input.data()[i];
            let evaluate = |x: f64| {
                input.data_mut()[i] = x;
                no_grad(|| project(&f(inputs)).item())
            };
            let numeric = (evaluate(original + eps) - evaluate(original - eps)) / (2.0 * eps);
            input.data_mut()[i] = original;
            let error = (a - numeric).abs() / 1f64.max(a.abs()).max(numeric.abs());
            worst = worst.max(if error.is_nan() { f64::INFINITY } else { error });
        }
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wrong_backward_is_caught() {
        // y = x², but the backward claims dy/dx = x.
        let square_with_bug = |x: &Tensor| {
            let data = x.data().iter().map(|v| v * v).collect();
            Tensor::from_op(
                data,
                x.shape().to_vec(),
                vec![x.clone()],
                "bug",
                |g, _, p| {
                    let x = p[0].data();
                    vec![Some(g.iter().zip(x.iter()).map(|(g, x)| g * x).collect())]
                },
            )
        };
        let x = Tensor::param(vec![0.5, -2.0], &[2]);
        assert!(gradcheck(|t| square_with_bug(&t[0]), std::slice::from_ref(&x), 1e-6) > 0.1);
        assert!(gradcheck(|t| t[0].powf(2.0), &[x], 1e-6) < 1e-8);
    }
}
