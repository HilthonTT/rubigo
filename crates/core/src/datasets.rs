//! Synthetic datasets for examples, tests and benchmarks, all reproducible from a seed.

use crate::dataset::Dataset;
use crate::matrix::Matrix;
use crate::rng::Rng;

/// Isotropic Gaussian blobs: `n` records spread evenly over `centers` clusters whose
/// centres are drawn uniformly from `[-10, 10]` in every feature.
pub fn make_blobs(
    n: usize,
    centers: usize,
    features: usize,
    std: f64,
    seed: u64,
) -> Dataset<usize> {
    assert!(centers > 0, "make_blobs needs at least one centre");
    let mut rng = Rng::new(seed);
    let means: Vec<Vec<f64>> = (0..centers)
        .map(|_| (0..features).map(|_| rng.uniform(-10.0, 10.0)).collect())
        .collect();
    let mut data = Vec::with_capacity(n * features);
    let mut targets = Vec::with_capacity(n);
    for i in 0..n {
        let c = i % centers;
        data.extend(means[c].iter().map(|&m| rng.gaussian(m, std)));
        targets.push(c);
    }
    Dataset::new(Matrix::new(n, features, data), targets).shuffle(&mut rng)
}

/// Two interleaving half circles (2 features, 2 classes): not linearly separable.
pub fn make_moons(n: usize, noise: f64, seed: u64) -> Dataset<usize> {
    let mut rng = Rng::new(seed);
    let mut rows = Vec::with_capacity(n);
    let mut targets = Vec::with_capacity(n);
    for i in 0..n {
        let class = i % 2;
        let t = std::f64::consts::PI * rng.next_f64();
        let (x, y) = if class == 0 {
            (t.cos(), t.sin())
        } else {
            (1.0 - t.cos(), 0.5 - t.sin())
        };
        rows.push([x + rng.gaussian(0.0, noise), y + rng.gaussian(0.0, noise)]);
        targets.push(class);
    }
    Dataset::new(Matrix::from_rows(&rows), targets)
        .with_feature_names(["x", "y"])
        .shuffle(&mut rng)
}

/// A small circle (class 1) inside a large one (class 0); `factor` is the ratio of radii.
pub fn make_circles(n: usize, factor: f64, noise: f64, seed: u64) -> Dataset<usize> {
    let mut rng = Rng::new(seed);
    let mut rows = Vec::with_capacity(n);
    let mut targets = Vec::with_capacity(n);
    for i in 0..n {
        let class = i % 2;
        let r = if class == 0 { 1.0 } else { factor };
        let t = 2.0 * std::f64::consts::PI * rng.next_f64();
        rows.push([
            r * t.cos() + rng.gaussian(0.0, noise),
            r * t.sin() + rng.gaussian(0.0, noise),
        ]);
        targets.push(class);
    }
    Dataset::new(Matrix::from_rows(&rows), targets)
        .with_feature_names(["x", "y"])
        .shuffle(&mut rng)
}

/// A linear regression problem: features ~ N(0, 1), `y = X·w + bias + N(0, noise²)` with
/// weights drawn uniformly from `[-5, 5]`. Returns the dataset and the true weights.
pub fn make_regression(
    n: usize,
    features: usize,
    bias: f64,
    noise: f64,
    seed: u64,
) -> (Dataset<f64>, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let weights: Vec<f64> = (0..features).map(|_| rng.uniform(-5.0, 5.0)).collect();
    let x = Matrix::from_fn(n, features, |_, _| rng.gaussian(0.0, 1.0));
    let y = x
        .matvec(&weights)
        .into_iter()
        .map(|v| v + bias + rng.gaussian(0.0, noise))
        .collect();
    (Dataset::new(x, y), weights)
}

/// Friedman #1, a non-linear regression benchmark: features uniform in `[0, 1]`,
/// `y = 10 sin(π x₀ x₁) + 20 (x₂ − ½)² + 10 x₃ + 5 x₄ + N(0, noise²)`; features beyond the
/// fifth are irrelevant. `features` must be at least 5.
pub fn make_friedman1(n: usize, features: usize, noise: f64, seed: u64) -> Dataset<f64> {
    assert!(features >= 5, "make_friedman1 needs at least 5 features");
    let mut rng = Rng::new(seed);
    let x = Matrix::from_fn(n, features, |_, _| rng.next_f64());
    let y = x
        .iter_rows()
        .map(|r| {
            10.0 * (std::f64::consts::PI * r[0] * r[1]).sin()
                + 20.0 * (r[2] - 0.5).powi(2)
                + 10.0 * r[3]
                + 5.0 * r[4]
        })
        .collect::<Vec<_>>();
    let y = y
        .into_iter()
        .map(|v| v + rng.gaussian(0.0, noise))
        .collect();
    Dataset::new(x, y)
}

/// Binary classification with a linear boundary: features ~ N(0, 1), class 1 when
/// `X·w > 0` for random weights `w`, then a share `flip` of the labels is flipped.
pub fn make_linear_classification(
    n: usize,
    features: usize,
    flip: f64,
    seed: u64,
) -> Dataset<usize> {
    let mut rng = Rng::new(seed);
    let w: Vec<f64> = (0..features).map(|_| rng.gaussian(0.0, 1.0)).collect();
    let x = Matrix::from_fn(n, features, |_, _| rng.gaussian(0.0, 1.0));
    let y = x
        .matvec(&w)
        .into_iter()
        .map(|s| usize::from(s > 0.0) ^ usize::from(rng.bernoulli(flip)))
        .collect();
    Dataset::new(x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_and_reproducibility() {
        let a = make_blobs(90, 3, 4, 1.0, 7);
        assert_eq!((a.nsamples(), a.nfeatures(), a.n_classes()), (90, 4, 3));
        assert_eq!(a.class_counts(), vec![30, 30, 30]);
        assert_eq!(a, make_blobs(90, 3, 4, 1.0, 7));
        assert_eq!(make_moons(50, 0.1, 1).class_counts(), vec![25, 25]);
        assert_eq!(make_circles(40, 0.5, 0.0, 1).nfeatures(), 2);
        let (r, w) = make_regression(30, 3, 1.0, 0.0, 2);
        assert_eq!((r.nsamples(), w.len()), (30, 3));
        assert_eq!(make_friedman1(20, 7, 0.0, 3).nfeatures(), 7);
        assert_eq!(make_linear_classification(20, 2, 0.0, 3).n_classes(), 2);
    }
}
