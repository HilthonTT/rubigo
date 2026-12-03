//! Limited-memory BFGS: unconstrained minimisation of a smooth function from its value
//! and gradient, with a weak-Wolfe line search.

use std::collections::VecDeque;

use rubigo_core::matrix::dot;

/// Settings for [`minimize`].
#[derive(Clone, Debug)]
pub(crate) struct Options {
    /// Maximum number of iterations (line searches).
    pub max_iter: usize,
    /// Stop once the largest absolute gradient entry is at most this.
    pub grad_tol: f64,
    /// Number of correction pairs `(s, y)` kept to approximate the inverse Hessian.
    pub memory: usize,
}

/// What [`minimize`] found.
#[derive(Clone, Debug)]
pub(crate) struct Outcome {
    pub x: Vec<f64>,
    pub value: f64,
    pub n_iter: usize,
    /// Whether the gradient (or, at machine precision, the objective) stopped changing.
    pub converged: bool,
}

/// Sufficient-decrease (Armijo) constant of the Wolfe conditions.
const C1: f64 = 1e-4;
/// Curvature constant of the weak Wolfe conditions.
const C2: f64 = 0.9;
/// Maximum function evaluations per line search.
const MAX_LINE_SEARCH: usize = 50;

/// Minimises `f`, which returns the value and gradient at a point, starting from `x0`.
///
/// Each iteration computes the direction `d = −H g` with the two-loop recursion over the
/// last `memory` steps `s = Δx` and gradient changes `y = Δg` (scaling the initial
/// inverse Hessian by `sᵀy / yᵀy`), then picks a step length satisfying the weak Wolfe
/// conditions by bracketing and bisection.
pub(crate) fn minimize<F>(mut f: F, x0: Vec<f64>, options: &Options) -> Outcome
where
    F: FnMut(&[f64]) -> (f64, Vec<f64>),
{
    let mut x = x0;
    let (mut value, mut grad) = f(&x);
    let mut history: VecDeque<(Vec<f64>, Vec<f64>, f64)> = VecDeque::new();
    let mut n_iter = 0;
    let mut converged = inf_norm(&grad) <= options.grad_tol;

    while !converged && n_iter < options.max_iter && value.is_finite() {
        n_iter += 1;
        let mut direction = two_loop(&grad, &history);
        let mut slope = dot(&grad, &direction);
        if slope >= 0.0 || !slope.is_finite() {
            // Not a descent direction (numerical trouble): restart from steepest descent.
            history.clear();
            direction = grad.iter().map(|g| -g).collect();
            slope = -dot(&grad, &grad);
        }
        // Without curvature information, start with a step of unit length.
        let initial_step = if history.is_empty() {
            1.0 / inf_norm(&grad).max(1.0)
        } else {
            1.0
        };
        let Some(step) = line_search(&mut f, &x, value, slope, &direction, initial_step) else {
            break;
        };

        let s: Vec<f64> = direction.iter().map(|d| step.alpha * d).collect();
        let y: Vec<f64> = step.grad.iter().zip(&grad).map(|(a, b)| a - b).collect();
        let previous = value;
        x = step.x;
        value = step.value;
        grad = step.grad;

        let sy = dot(&s, &y);
        if sy > f64::EPSILON * dot(&y, &y).sqrt() * dot(&s, &s).sqrt() {
            if history.len() == options.memory {
                history.pop_front();
            }
            history.push_back((s, y, 1.0 / sy));
        }

        let relative_decrease = (previous - value) / previous.abs().max(value.abs()).max(1.0);
        converged = inf_norm(&grad) <= options.grad_tol || relative_decrease <= f64::EPSILON;
    }
    Outcome {
        x,
        value,
        n_iter,
        converged,
    }
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// The two-loop recursion: `−H g` for the L-BFGS inverse-Hessian approximation `H`.
fn two_loop(grad: &[f64], history: &VecDeque<(Vec<f64>, Vec<f64>, f64)>) -> Vec<f64> {
    let mut q = grad.to_vec();
    let mut alphas = Vec::with_capacity(history.len());
    for (s, y, rho) in history.iter().rev() {
        let a = rho * dot(s, &q);
        axpy(-a, y, &mut q);
        alphas.push(a);
    }
    if let Some((s, y, _)) = history.back() {
        let gamma = dot(s, y) / dot(y, y);
        q.iter_mut().for_each(|v| *v *= gamma);
    }
    for ((s, y, rho), a) in history.iter().zip(alphas.into_iter().rev()) {
        let b = rho * dot(y, &q);
        axpy(a - b, s, &mut q);
    }
    q.iter_mut().for_each(|v| *v = -*v);
    q
}

/// `y += a · x`.
fn axpy(a: f64, x: &[f64], y: &mut [f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

struct Step {
    alpha: f64,
    x: Vec<f64>,
    value: f64,
    grad: Vec<f64>,
}

/// Finds a step length `α` along `direction` satisfying the weak Wolfe conditions
///
/// * sufficient decrease: `f(x + αd) ≤ f(x) + c₁ α gᵀd`
/// * curvature: `∇f(x + αd)ᵀd ≥ c₂ gᵀd`
///
/// by doubling `α` until the minimum is bracketed, then bisecting (Lewis & Overton).
/// Non-finite values count as too long a step. If the search gives up without meeting
/// the curvature condition it returns the best sufficient-decrease point it saw, or
/// `None` when there was none.
fn line_search<F>(
    f: &mut F,
    x: &[f64],
    value: f64,
    slope: f64,
    direction: &[f64],
    initial: f64,
) -> Option<Step>
where
    F: FnMut(&[f64]) -> (f64, Vec<f64>),
{
    let (mut low, mut high) = (0.0, f64::INFINITY);
    let mut alpha = initial;
    let mut fallback: Option<Step> = None;
    for _ in 0..MAX_LINE_SEARCH {
        let trial: Vec<f64> = x
            .iter()
            .zip(direction)
            .map(|(a, d)| a + alpha * d)
            .collect();
        let (v, g) = f(&trial);
        if !v.is_finite() || v > value + C1 * alpha * slope {
            high = alpha;
        } else {
            let step = Step {
                alpha,
                x: trial,
                value: v,
                grad: g,
            };
            if dot(&step.grad, direction) >= C2 * slope {
                return Some(step);
            }
            low = alpha;
            if fallback.as_ref().is_none_or(|b| step.value < b.value) {
                fallback = Some(step);
            }
        }
        alpha = if high.is_finite() {
            0.5 * (low + high)
        } else {
            2.0 * alpha
        };
    }
    fallback.filter(|s| s.value < value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> Options {
        Options {
            max_iter: 500,
            grad_tol: 1e-8,
            memory: 10,
        }
    }

    #[test]
    fn minimises_a_quadratic() {
        // f(x) = Σ (i + 1)(x_i − i)², minimum at x_i = i.
        let f = |x: &[f64]| {
            let value = x
                .iter()
                .enumerate()
                .map(|(i, v)| (i as f64 + 1.0) * (v - i as f64).powi(2))
                .sum();
            let grad = x
                .iter()
                .enumerate()
                .map(|(i, v)| 2.0 * (i as f64 + 1.0) * (v - i as f64))
                .collect();
            (value, grad)
        };
        let out = minimize(f, vec![0.0; 5], &options());
        assert!(out.converged);
        for (i, v) in out.x.iter().enumerate() {
            assert!((v - i as f64).abs() < 1e-7);
        }
    }

    #[test]
    fn minimises_rosenbrock() {
        let f = |x: &[f64]| {
            let (a, b) = (x[0], x[1]);
            let value = (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2);
            let grad = vec![
                -2.0 * (1.0 - a) - 400.0 * a * (b - a * a),
                200.0 * (b - a * a),
            ];
            (value, grad)
        };
        let out = minimize(f, vec![-1.2, 1.0], &options());
        assert!(out.converged);
        assert!((out.x[0] - 1.0).abs() < 1e-5 && (out.x[1] - 1.0).abs() < 1e-5);
        assert!(out.value < 1e-10);
    }

    #[test]
    fn already_optimal_start_takes_no_steps() {
        let out = minimize(|x| (x[0] * x[0], vec![2.0 * x[0]]), vec![0.0], &options());
        assert!(out.converged);
        assert_eq!(out.n_iter, 0);
    }
}
