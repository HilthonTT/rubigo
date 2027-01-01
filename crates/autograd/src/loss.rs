//! Loss functions. Each returns a scalar tensor averaged over the batch, ready for
//! [`Tensor::backward`].

use crate::ops::{log_sum_exp, sigmoid, softmax_lanes};
use crate::tensor::Tensor;

/// Softmax cross-entropy between `logits` of shape `[n, classes]` and integer class
/// `targets`, averaged over the `n` rows: `mean(logsumexp(xᵢ) − xᵢ[targetᵢ])`.
///
/// Fused and numerically stable: it never forms `ln(softmax)`, and its gradient is the
/// familiar `(softmax − one_hot) / n`.
///
/// ```
/// use rubigo_autograd::{Tensor, loss::cross_entropy};
/// let logits = Tensor::param(vec![2.0, 0.0, 0.0, 2.0], &[2, 2]);
/// let loss = cross_entropy(&logits, &[0, 1]);
/// assert!((loss.item() - (1.0 + (-2.0f64).exp()).ln()).abs() < 1e-12);
/// loss.backward();
/// ```
///
/// # Panics
///
/// If `logits` is not 2-D, the number of targets differs from the number of rows, or a
/// target is not a valid class index.
pub fn cross_entropy(logits: &Tensor, targets: &[usize]) -> Tensor {
    let &[n, classes] = logits.shape() else {
        panic!(
            "cross_entropy needs logits of shape [n, classes], got {:?}",
            logits.shape()
        );
    };
    assert_eq!(
        targets.len(),
        n,
        "cross_entropy: {n} rows of logits but {} targets",
        targets.len()
    );
    if let Some(&bad) = targets.iter().find(|&&t| t >= classes) {
        panic!("cross_entropy: target {bad} is not a class index below {classes}");
    }
    let (loss, probabilities) = {
        let x = logits.data();
        let mut total = 0.0;
        for (row, &t) in x.chunks(classes.max(1)).zip(targets) {
            total += log_sum_exp(row.iter().copied()) - row[t];
        }
        (total / n.max(1) as f64, softmax_lanes(&x, n, classes, 1))
    };
    let targets = targets.to_vec();
    Tensor::from_op(
        vec![loss],
        Vec::new(),
        vec![logits.clone()],
        "cross_entropy",
        move |grad, _, _| {
            let scale = grad[0] / n.max(1) as f64;
            let mut gx: Vec<f64> = probabilities.iter().map(|p| p * scale).collect();
            for (i, &t) in targets.iter().enumerate() {
                gx[i * classes + t] -= scale;
            }
            vec![Some(gx)]
        },
    )
}

/// Mean squared error `mean((prediction − target)²)`.
///
/// # Panics
///
/// If the shapes differ. Unlike the arithmetic ops this does not broadcast, because
/// comparing e.g. `[n, 1]` predictions with `[n]` targets would silently build an
/// `n × n` matrix.
pub fn mse(prediction: &Tensor, target: &Tensor) -> Tensor {
    assert_eq!(
        prediction.shape(),
        target.shape(),
        "mse: prediction and target shapes differ"
    );
    (prediction - target).powf(2.0).mean()
}

/// Huber loss, averaged over all elements: `½e²` for errors `e = prediction − target` up
/// to `delta`, `delta · (|e| − ½delta)` beyond.
///
/// Quadratic near the target like [`mse`] but linear far from it, so a few outliers
/// cannot dominate the gradient.
///
/// ```
/// use rubigo_autograd::{Tensor, loss::huber};
/// let prediction = Tensor::param(vec![0.5, 10.0], &[2]);
/// let loss = huber(&prediction, &Tensor::zeros(&[2]), 1.0);
/// assert_eq!(loss.item(), (0.125 + 9.5) / 2.0);
/// loss.backward();
/// assert_eq!(prediction.grad().unwrap(), vec![0.25, 0.5]);
/// ```
///
/// # Panics
///
/// If the shapes differ or `delta` is not positive.
pub fn huber(prediction: &Tensor, target: &Tensor, delta: f64) -> Tensor {
    assert_eq!(
        prediction.shape(),
        target.shape(),
        "huber: prediction and target shapes differ"
    );
    assert!(delta > 0.0, "huber: delta must be positive, got {delta}");
    let n = prediction.numel().max(1) as f64;
    let loss = {
        let (x, y) = (prediction.data(), target.data());
        let total: f64 = x
            .iter()
            .zip(y.iter())
            .map(|(x, y)| {
                let e = (x - y).abs();
                if e <= delta {
                    0.5 * e * e
                } else {
                    delta * (e - 0.5 * delta)
                }
            })
            .sum();
        total / n
    };
    Tensor::from_op(
        vec![loss],
        Vec::new(),
        vec![prediction.clone(), target.clone()],
        "huber",
        move |grad, _, parents| {
            // The derivative is the error itself, clipped to ±delta.
            let (x, y) = (parents[0].data(), parents[1].data());
            let side = |sign: f64| {
                let errors = x.iter().zip(y.iter()).map(|(x, y)| x - y);
                errors
                    .map(|e| sign * grad[0] / n * e.clamp(-delta, delta))
                    .collect()
            };
            vec![
                parents[0].needs_grad().then(|| side(1.0)),
                parents[1].needs_grad().then(|| side(-1.0)),
            ]
        },
    )
}

/// Binary cross-entropy on raw scores (logits) with targets in `[0, 1]`, averaged over
/// all elements: `mean(max(x, 0) − x·y + ln(1 + e^(−|x|)))`.
///
/// Stable for any logit and equal to `−[y ln σ(x) + (1 − y) ln(1 − σ(x))]`; the gradient
/// with respect to the logits is `(σ(x) − y) / n`.
///
/// # Panics
///
/// If the shapes differ.
pub fn binary_cross_entropy_with_logits(logits: &Tensor, targets: &Tensor) -> Tensor {
    assert_eq!(
        logits.shape(),
        targets.shape(),
        "binary_cross_entropy_with_logits: logits and target shapes differ"
    );
    let n = logits.numel().max(1) as f64;
    let loss = {
        let (x, y) = (logits.data(), targets.data());
        x.iter()
            .zip(y.iter())
            .map(|(&x, &y)| x.max(0.0) - x * y + (-x.abs()).exp().ln_1p())
            .sum::<f64>()
            / n
    };
    Tensor::from_op(
        vec![loss],
        Vec::new(),
        vec![logits.clone(), targets.clone()],
        "binary_cross_entropy_with_logits",
        move |grad, _, parents| {
            let (x, y) = (parents[0].data(), parents[1].data());
            let scale = grad[0] / n;
            let gx = parents[0].needs_grad().then(|| {
                x.iter()
                    .zip(y.iter())
                    .map(|(&x, &y)| scale * (sigmoid(x) - y))
                    .collect()
            });
            let gy = parents[1]
                .needs_grad()
                .then(|| x.iter().map(|&x| -scale * x).collect());
            vec![gx, gy]
        },
    )
}
