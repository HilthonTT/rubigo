//! Sequential minimal optimisation (SMO) for the SVM dual, following libsvm.
//!
//! Solves
//!
//! ```text
//! min_α  ½ αᵀ Q α + pᵀ α    subject to  yᵀ α = 0,  0 ≤ αₜ ≤ Cₜ,
//! ```
//!
//! with `Qₛₜ = yₛ yₜ K(xₛ, xₜ)` and `y ∈ {−1, +1}`, by repeatedly optimising two variables
//! in closed form. The pair is chosen with the second-order working-set selection of Fan,
//! Chen & Lin (2005, "Working set selection using second order information for training
//! SVM", JMLR 6), and the solver stops when the maximal KKT violation
//! `max_{I_up} −yG − min_{I_low} −yG` drops below `tol`. There is no shrinking.
//!
//! C-SVC uses one variable per record and `p = −1`; ε-SVR uses two per record
//! (`α` and `α*`), which [`Problem::sample`] maps back to the same kernel row.

use crate::kernel::KernelCache;

/// Curvature used when the kernel is not positive definite along the chosen direction.
const TAU: f64 = 1e-12;

/// One dual problem.
pub(crate) struct Problem<'k, 'x> {
    pub kernel: &'k mut KernelCache<'x>,
    /// The record (kernel row) of each variable.
    pub sample: Vec<usize>,
    pub y: Vec<f64>,
    pub p: Vec<f64>,
    /// Upper bound `Cₜ` of each variable.
    pub c: Vec<f64>,
}

/// The optimum (or the last iterate, if `max_iter` was reached).
#[derive(Clone, Debug)]
pub(crate) struct Solution {
    pub alpha: Vec<f64>,
    /// The decision function is `Σ αₜ yₜ K(xₜ, x) − rho`.
    pub rho: f64,
    /// `½ αᵀ Q α + pᵀ α` at `alpha`.
    pub objective: f64,
    pub n_iter: usize,
    pub converged: bool,
}

pub(crate) fn solve(problem: Problem<'_, '_>, tol: f64, max_iter: usize) -> Solution {
    let Problem {
        kernel,
        sample,
        y,
        p,
        c,
    } = problem;
    let l = y.len();
    let qd: Vec<f64> = sample.iter().map(|&s| kernel.diagonal()[s]).collect();
    let mut alpha = vec![0.0; l];
    let mut gradient = p.clone(); // ∇f(α) = Qα + p, with α = 0
    let upper = |alpha: &[f64], t: usize| alpha[t] >= c[t];
    let lower = |alpha: &[f64], t: usize| alpha[t] <= 0.0;

    let mut n_iter = 0;
    let mut converged = false;
    while n_iter < max_iter {
        // First variable: the maximal violating index in I_up.
        let mut g_max = f64::NEG_INFINITY;
        let mut i = usize::MAX;
        for t in 0..l {
            let in_up = if y[t] > 0.0 {
                !upper(&alpha, t)
            } else {
                !lower(&alpha, t)
            };
            if in_up && -y[t] * gradient[t] >= g_max {
                g_max = -y[t] * gradient[t];
                i = t;
            }
        }
        if i == usize::MAX {
            converged = true;
            break;
        }

        // Second variable: the index of I_low that most decreases the objective.
        let k_i = kernel.row(sample[i]);
        let mut g_max2 = f64::NEG_INFINITY;
        let mut j = usize::MAX;
        let mut best = f64::INFINITY;
        for t in 0..l {
            let in_low = if y[t] > 0.0 {
                !lower(&alpha, t)
            } else {
                !upper(&alpha, t)
            };
            if !in_low {
                continue;
            }
            let violation = y[t] * gradient[t];
            g_max2 = g_max2.max(violation);
            let gradient_diff = g_max + violation;
            if gradient_diff > 0.0 {
                // ‖φ(xᵢ) − φ(xₜ)‖² = Kᵢᵢ + Kₜₜ − 2Kᵢₜ.
                let curvature = qd[i] + qd[t] - 2.0 * k_i[sample[t]];
                let gain = -gradient_diff * gradient_diff / curvature.max(TAU);
                if gain <= best {
                    best = gain;
                    j = t;
                }
            }
        }
        if g_max + g_max2 < tol || j == usize::MAX {
            converged = true;
            break;
        }
        n_iter += 1;

        // Optimise αᵢ and αⱼ analytically, keeping yᵢαᵢ + yⱼαⱼ fixed and both in [0, C].
        let (k_i, k_j) = kernel.pair(sample[i], sample[j]);
        let q_ij = y[i] * y[j] * k_i[sample[j]];
        let (old_i, old_j) = (alpha[i], alpha[j]);
        let (c_i, c_j) = (c[i], c[j]);
        let (mut a_i, mut a_j) = (old_i, old_j);
        if y[i] != y[j] {
            let curvature = (qd[i] + qd[j] + 2.0 * q_ij).max(TAU);
            let delta = (-gradient[i] - gradient[j]) / curvature;
            let diff = a_i - a_j;
            a_i += delta;
            a_j += delta;
            if diff > 0.0 {
                if a_j < 0.0 {
                    (a_j, a_i) = (0.0, diff);
                }
            } else if a_i < 0.0 {
                (a_i, a_j) = (0.0, -diff);
            }
            if diff > c_i - c_j {
                if a_i > c_i {
                    (a_i, a_j) = (c_i, c_i - diff);
                }
            } else if a_j > c_j {
                (a_j, a_i) = (c_j, c_j + diff);
            }
        } else {
            let curvature = (qd[i] + qd[j] - 2.0 * q_ij).max(TAU);
            let delta = (gradient[i] - gradient[j]) / curvature;
            let sum = a_i + a_j;
            a_i -= delta;
            a_j += delta;
            if sum > c_i {
                if a_i > c_i {
                    (a_i, a_j) = (c_i, sum - c_i);
                }
            } else if a_j < 0.0 {
                (a_j, a_i) = (0.0, sum);
            }
            if sum > c_j {
                if a_j > c_j {
                    (a_j, a_i) = (c_j, sum - c_j);
                }
            } else if a_i < 0.0 {
                (a_i, a_j) = (0.0, sum);
            }
        }
        alpha[i] = a_i;
        alpha[j] = a_j;

        let (d_i, d_j) = (y[i] * (a_i - old_i), y[j] * (a_j - old_j));
        for t in 0..l {
            gradient[t] += y[t] * (k_i[sample[t]] * d_i + k_j[sample[t]] * d_j);
        }
    }

    let objective = alpha
        .iter()
        .zip(gradient.iter().zip(&p))
        .map(|(a, (g, p))| a * (g + p))
        .sum::<f64>()
        / 2.0;
    let rho = compute_rho(&alpha, &gradient, &y, &c);
    Solution {
        alpha,
        rho,
        objective,
        n_iter,
        converged,
    }
}

/// The offset: the average of `yG` over free variables, or the middle of its feasible
/// interval when every variable is at a bound.
fn compute_rho(alpha: &[f64], gradient: &[f64], y: &[f64], c: &[f64]) -> f64 {
    let (mut upper_bound, mut lower_bound) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut free, mut free_sum) = (0usize, 0.0);
    for t in 0..alpha.len() {
        let yg = y[t] * gradient[t];
        let at_upper = alpha[t] >= c[t];
        let at_lower = alpha[t] <= 0.0;
        if at_upper || at_lower {
            // Which side bounds rho depends on the label and the bound reached.
            if (at_upper && y[t] < 0.0) || (at_lower && y[t] > 0.0) {
                upper_bound = upper_bound.min(yg);
            } else {
                lower_bound = lower_bound.max(yg);
            }
        } else {
            free += 1;
            free_sum += yg;
        }
    }
    if free > 0 {
        free_sum / free as f64
    } else {
        (upper_bound + lower_bound) / 2.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::Kernel;
    use rubigo_core::Matrix;

    fn classification(x: &Matrix, y: &[f64], c: f64, kernel: Kernel, max_iter: usize) -> Solution {
        let mut cache = KernelCache::new(x, kernel, 1.0);
        let problem = Problem {
            kernel: &mut cache,
            sample: (0..y.len()).collect(),
            y: y.to_vec(),
            p: vec![-1.0; y.len()],
            c: vec![c; y.len()],
        };
        solve(problem, 1e-6, max_iter)
    }

    #[test]
    fn two_points_hand_solved() {
        // x = ∓1: the maximal margin is w = 1, b = 0, with α = ½ each and
        // dual objective ½(α₁ + α₂)² − (α₁ + α₂) = −½.
        let x = Matrix::from_rows(&[[-1.0], [1.0]]);
        let s = classification(&x, &[-1.0, 1.0], 10.0, Kernel::Linear, 100);
        assert!(s.converged);
        assert_eq!(s.n_iter, 1);
        assert!((s.alpha[0] - 0.5).abs() < 1e-12 && (s.alpha[1] - 0.5).abs() < 1e-12);
        assert!(s.rho.abs() < 1e-12);
        assert!((s.objective + 0.5).abs() < 1e-12);

        // With C = 0.1 both multipliers are capped.
        let s = classification(&x, &[-1.0, 1.0], 0.1, Kernel::Linear, 100);
        assert_eq!(s.alpha, vec![0.1, 0.1]);
        assert!((s.objective - (0.5 * 0.04 - 0.2)).abs() < 1e-12);
    }

    #[test]
    fn objective_decreases_and_constraints_hold() {
        let x = Matrix::from_fn(40, 2, |r, c| ((r * 37 + c * 11) % 17) as f64 / 4.0);
        let y: Vec<f64> = (0..40)
            .map(|r| {
                if x[(r, 0)] + 0.3 * x[(r, 1)] > 2.5 {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect();
        let mut previous = 0.0;
        for max_iter in 1..30 {
            let s = classification(&x, &y, 1.0, Kernel::rbf(0.5), max_iter);
            assert!(s.objective <= previous + 1e-12, "iteration {max_iter}");
            previous = s.objective;
            assert!(s.alpha.iter().all(|&a| (0.0..=1.0).contains(&a)));
            let balance: f64 = s.alpha.iter().zip(&y).map(|(a, y)| a * y).sum();
            assert!(balance.abs() < 1e-9);
        }
        let full = classification(&x, &y, 1.0, Kernel::rbf(0.5), 100_000);
        assert!(full.converged);
        assert!(full.objective <= previous);
    }
}
