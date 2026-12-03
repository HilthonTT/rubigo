//! Shape arithmetic: element counts, NumPy-style broadcasting and reductions back to a
//! smaller shape.

/// Number of elements in a tensor of this shape (1 for a scalar, shape `[]`).
pub fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// The shape two operands broadcast to, following NumPy's rules: shapes are aligned on
/// the right, and each pair of dimensions must be equal or contain a 1.
///
/// Returns `None` when the shapes are incompatible.
///
/// ```
/// use rubigo_autograd::shape::broadcast_shapes;
/// assert_eq!(broadcast_shapes(&[4, 1, 3], &[2, 1]), Some(vec![4, 2, 3]));
/// assert_eq!(broadcast_shapes(&[3], &[4]), None);
/// ```
pub fn broadcast_shapes(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let ndim = a.len().max(b.len());
    let dim = |shape: &[usize], d: usize| {
        let offset = ndim - shape.len();
        if d < offset { 1 } else { shape[d - offset] }
    };
    (0..ndim)
        .map(|d| match (dim(a, d), dim(b, d)) {
            (x, y) if x == y => Some(x),
            (1, y) => Some(y),
            (x, 1) => Some(x),
            _ => None,
        })
        .collect()
}

/// For every flat index of a tensor of shape `out`, the flat index of the element of a
/// tensor of shape `src` that broadcasting reads there.
///
/// `src` must broadcast to `out` (see [`broadcast_shapes`]).
pub(crate) fn broadcast_map(src: &[usize], out: &[usize]) -> Vec<usize> {
    let ndim = out.len();
    debug_assert!(src.len() <= ndim);
    let offset = ndim - src.len();
    // Strides of `src` laid over `out`'s axes; 0 where `src` is broadcast.
    let mut strides = vec![0; ndim];
    let mut stride = 1;
    for d in (0..src.len()).rev() {
        if src[d] != 1 {
            strides[d + offset] = stride;
        }
        stride *= src[d];
    }
    let n = numel(out);
    let mut map = Vec::with_capacity(n);
    let mut index = vec![0; ndim];
    let mut position = 0;
    for _ in 0..n {
        map.push(position);
        for d in (0..ndim).rev() {
            index[d] += 1;
            position += strides[d];
            if index[d] < out[d] {
                break;
            }
            position -= strides[d] * out[d];
            index[d] = 0;
        }
    }
    map
}

/// Sums `values` (of shape `from`) down to shape `to`, the inverse of broadcasting `to`
/// up to `from`: every axis that broadcasting stretched or prepended is summed out.
/// This is how gradients flow back through a broadcast.
///
/// # Panics
///
/// If `to` does not broadcast to `from`, or `values` does not have `from`'s length.
///
/// ```
/// use rubigo_autograd::shape::sum_to_shape;
/// // Column sums of a 2×3 matrix:
/// let g = sum_to_shape(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], &[3]);
/// assert_eq!(g, vec![5.0, 7.0, 9.0]);
/// // Row sums, keeping the axis:
/// let g = sum_to_shape(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], &[2, 1]);
/// assert_eq!(g, vec![6.0, 15.0]);
/// ```
pub fn sum_to_shape(values: &[f64], from: &[usize], to: &[usize]) -> Vec<f64> {
    assert_eq!(
        values.len(),
        numel(from),
        "sum_to_shape: {} values for shape {from:?}",
        values.len()
    );
    assert!(
        broadcast_shapes(to, from).as_deref() == Some(from),
        "sum_to_shape: shape {to:?} does not broadcast to {from:?}"
    );
    if from == to {
        return values.to_vec();
    }
    let mut out = vec![0.0; numel(to)];
    for (&v, &i) in values.iter().zip(&broadcast_map(to, from)) {
        out[i] += v;
    }
    out
}

/// Splits `shape` around `axis` into `(outer, len, inner)`: element `(o, l, i)` of the
/// lane decomposition sits at flat index `(o * len + l) * inner + i`.
pub(crate) fn lanes(shape: &[usize], axis: usize) -> (usize, usize, usize) {
    assert!(
        axis < shape.len(),
        "axis {axis} is out of range for a tensor of shape {shape:?}"
    );
    (
        numel(&shape[..axis]),
        shape[axis],
        numel(&shape[axis + 1..]),
    )
}

/// Row-major strides of `shape`.
pub(crate) fn strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * shape[d + 1];
    }
    strides
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcasting_rules() {
        assert_eq!(broadcast_shapes(&[], &[2, 3]), Some(vec![2, 3]));
        assert_eq!(broadcast_shapes(&[2, 3], &[3]), Some(vec![2, 3]));
        assert_eq!(broadcast_shapes(&[2, 1], &[1, 3]), Some(vec![2, 3]));
        assert_eq!(broadcast_shapes(&[2, 3], &[2]), None);
    }

    #[test]
    fn broadcast_map_reads_the_right_elements() {
        assert_eq!(broadcast_map(&[3], &[2, 3]), vec![0, 1, 2, 0, 1, 2]);
        assert_eq!(broadcast_map(&[2, 1], &[2, 3]), vec![0, 0, 0, 1, 1, 1]);
        assert_eq!(broadcast_map(&[], &[2]), vec![0, 0]);
        assert_eq!(broadcast_map(&[2, 2], &[2, 2]), vec![0, 1, 2, 3]);
    }

    #[test]
    fn sum_to_shape_reduces_prepended_and_stretched_axes() {
        let v: Vec<f64> = (0..12).map(f64::from).collect();
        assert_eq!(sum_to_shape(&v, &[2, 2, 3], &[]), vec![66.0]);
        assert_eq!(
            sum_to_shape(&v, &[2, 2, 3], &[2, 1]),
            vec![
                0.0 + 1.0 + 2.0 + 6.0 + 7.0 + 8.0,
                3.0 + 4.0 + 5.0 + 9.0 + 10.0 + 11.0
            ]
        );
        assert_eq!(strides(&[2, 3, 4]), vec![12, 4, 1]);
        assert_eq!(lanes(&[2, 3, 4], 1), (2, 3, 4));
    }

    #[test]
    #[should_panic(expected = "does not broadcast")]
    fn sum_to_shape_rejects_incompatible_shapes() {
        sum_to_shape(&[0.0; 6], &[2, 3], &[2]);
    }
}
