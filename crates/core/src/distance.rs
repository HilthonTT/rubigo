//! Distance functions between records.

use crate::matrix::{dot, squared_euclidean};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Distance {
    #[default]
    Euclidean,
    SquaredEuclidean,
    Manhattan,
    /// Largest difference in any one feature.
    Chebyshev,
    /// `(Σ |aᵢ − bᵢ|ᵖ)^(1/p)`; `p` must be at least 1.
    Minkowski(f64),
    /// `1 − cos(angle between a and b)`; 1 when either vector is zero.
    Cosine,
}

impl Distance {
    pub fn distance(&self, a: &[f64], b: &[f64]) -> f64 {
        debug_assert_eq!(a.len(), b.len());
        match *self {
            Distance::Euclidean => squared_euclidean(a, b).sqrt(),
            Distance::SquaredEuclidean => squared_euclidean(a, b),
            Distance::Manhattan => a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum(),
            Distance::Chebyshev => a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max),
            Distance::Minkowski(p) => {
                // Relative to the largest gap, no power overflows or vanishes, however large p.
                let largest = Distance::Chebyshev.distance(a, b);
                if largest == 0.0 || !largest.is_finite() {
                    return largest;
                }
                let sum: f64 = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| ((x - y).abs() / largest).powf(p))
                    .sum();
                largest * sum.powf(1.0 / p)
            }
            Distance::Cosine => {
                let norms = dot(a, a).sqrt() * dot(b, b).sqrt();
                if norms == 0.0 {
                    1.0
                } else {
                    // Rounding can push the cosine of parallel vectors just past 1.
                    (1.0 - dot(a, b) / norms).clamp(0.0, 2.0)
                }
            }
        }
    }

    /// Whether `|a − b|` along a single feature is a lower bound of the distance, which
    /// tree-based search uses to prune. True for every metric except cosine.
    pub fn is_coordinate_bounded(&self) -> bool {
        !matches!(self, Distance::Cosine)
    }

    /// The distance contributed by a gap of `gap` along one feature, in this metric's
    /// units (squared for [`Distance::SquaredEuclidean`]).
    pub fn axis_bound(&self, gap: f64) -> f64 {
        match self {
            Distance::SquaredEuclidean => gap * gap,
            _ => gap.abs(),
        }
    }
}

impl std::str::FromStr for Distance {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "euclidean" | "l2" => Distance::Euclidean,
            "sqeuclidean" | "squared-euclidean" => Distance::SquaredEuclidean,
            "manhattan" | "l1" | "cityblock" => Distance::Manhattan,
            "chebyshev" | "linf" => Distance::Chebyshev,
            "cosine" => Distance::Cosine,
            other => match other.strip_prefix("minkowski:").map(str::parse::<f64>) {
                Some(Ok(p)) if p.is_finite() && p >= 1.0 => Distance::Minkowski(p),
                _ => {
                    return Err(format!(
                        "unknown distance `{s}` (euclidean, sqeuclidean, manhattan, chebyshev, cosine, \
                         minkowski:<p> with a finite p >= 1)"
                    ));
                }
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        let (a, b) = ([0.0, 0.0], [3.0, 4.0]);
        assert_eq!(Distance::Euclidean.distance(&a, &b), 5.0);
        assert_eq!(Distance::SquaredEuclidean.distance(&a, &b), 25.0);
        assert_eq!(Distance::Manhattan.distance(&a, &b), 7.0);
        assert_eq!(Distance::Chebyshev.distance(&a, &b), 4.0);
        assert!((Distance::Minkowski(2.0).distance(&a, &b) - 5.0).abs() < 1e-12);
        assert!(Distance::Cosine.distance(&[1.0, 0.0], &[2.0, 0.0]).abs() < 1e-12);
        assert_eq!(
            "minkowski:3".parse::<Distance>(),
            Ok(Distance::Minkowski(3.0))
        );
    }

    #[test]
    fn minkowski_survives_large_exponents() {
        let d = Distance::Minkowski(400.0);
        assert!((d.distance(&[0.0, 0.0], &[0.01, 0.005]) - 0.01).abs() < 1e-9);
        assert!((d.distance(&[0.0, 0.0], &[100.0, 50.0]) - 100.0).abs() < 1e-9);
        assert_eq!(d.distance(&[1.0], &[1.0]), 0.0);
        assert!("minkowski:inf".parse::<Distance>().is_err());
    }

    #[test]
    fn cosine_distance_is_never_negative() {
        for i in 1..200 {
            let a = [0.1 * i as f64, 0.7, 1.3 / i as f64];
            let b = a.map(|v| v * 3.0);
            assert!(Distance::Cosine.distance(&a, &b) >= 0.0);
        }
    }
}
