//! Differentiable operations on [`Tensor`]: arithmetic with broadcasting, elementwise
//! functions, matrix products, shape changes, reductions and softmax.

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::shape::{broadcast_map, broadcast_shapes, lanes, numel, strides};
use crate::tensor::Tensor;

/// √(2/π), used by the tanh approximation of GELU.
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
const GELU_COEFF: f64 = 0.044_715;

/// How two operands of a binary op line up after broadcasting.
struct Broadcast {
    shape: Vec<usize>,
    /// Output index → index into each operand; `None` when the operand already has the
    /// output's shape.
    a: Option<Vec<usize>>,
    b: Option<Vec<usize>>,
}

impl Broadcast {
    fn new(a: &[usize], b: &[usize], op: &str) -> Broadcast {
        let shape = broadcast_shapes(a, b)
            .unwrap_or_else(|| panic!("{op}: shapes {a:?} and {b:?} cannot be broadcast together"));
        let map = |s: &[usize]| (s != shape.as_slice()).then(|| broadcast_map(s, &shape));
        Broadcast {
            a: map(a),
            b: map(b),
            shape,
        }
    }

    fn ia(&self, i: usize) -> usize {
        self.a.as_ref().map_or(i, |m| m[i])
    }

    fn ib(&self, i: usize) -> usize {
        self.b.as_ref().map_or(i, |m| m[i])
    }
}

/// `out (n×m) += a (n×k) · b (k×m)`.
fn matmul_acc(a: &[f64], b: &[f64], out: &mut [f64], n: usize, k: usize, m: usize) {
    for i in 0..n {
        let row = &mut out[i * m..(i + 1) * m];
        for (p, &aip) in a[i * k..(i + 1) * k].iter().enumerate() {
            if aip != 0.0 {
                for (o, &bpj) in row.iter_mut().zip(&b[p * m..(p + 1) * m]) {
                    *o += aip * bpj;
                }
            }
        }
    }
}

/// `out (n×k) += g (n×m) · bᵀ` where `b` is `k×m`.
fn matmul_nt_acc(g: &[f64], b: &[f64], out: &mut [f64], n: usize, k: usize, m: usize) {
    for i in 0..n {
        let g_row = &g[i * m..(i + 1) * m];
        for p in 0..k {
            let b_row = &b[p * m..(p + 1) * m];
            out[i * k + p] += g_row.iter().zip(b_row).map(|(x, y)| x * y).sum::<f64>();
        }
    }
}

/// `out (k×m) += aᵀ · g` where `a` is `n×k` and `g` is `n×m`.
fn matmul_tn_acc(a: &[f64], g: &[f64], out: &mut [f64], n: usize, k: usize, m: usize) {
    for i in 0..n {
        let g_row = &g[i * m..(i + 1) * m];
        for (p, &aip) in a[i * k..(i + 1) * k].iter().enumerate() {
            if aip != 0.0 {
                for (o, &gij) in out[p * m..(p + 1) * m].iter_mut().zip(g_row) {
                    *o += aip * gij;
                }
            }
        }
    }
}

/// Moves the axes of row-major `data` (of `shape`) so that output axis `d` is input axis
/// `axes[d]`.
fn permute_data(data: &[f64], shape: &[usize], axes: &[usize]) -> Vec<f64> {
    let in_strides = strides(shape);
    let out_shape: Vec<usize> = axes.iter().map(|&a| shape[a]).collect();
    let moved: Vec<usize> = axes.iter().map(|&a| in_strides[a]).collect();
    let mut out = Vec::with_capacity(data.len());
    let mut index = vec![0; shape.len()];
    let mut position = 0;
    for _ in 0..data.len() {
        out.push(data[position]);
        for d in (0..out_shape.len()).rev() {
            index[d] += 1;
            position += moved[d];
            if index[d] < out_shape[d] {
                break;
            }
            position -= moved[d] * out_shape[d];
            index[d] = 0;
        }
    }
    out
}

impl Tensor {
    // ------------------------------------------------------------------ helpers

    /// An elementwise op `y = f(x)` whose derivative `df(x, y)` may use the input or the
    /// output.
    fn unary(
        &self,
        op: &'static str,
        f: impl Fn(f64) -> f64,
        df: impl Fn(f64, f64) -> f64 + 'static,
    ) -> Tensor {
        let data = self.data().iter().map(|&x| f(x)).collect();
        Tensor::from_op(
            data,
            self.shape().to_vec(),
            vec![self.clone()],
            op,
            move |grad, out, parents| {
                let x = parents[0].data();
                let dx = grad
                    .iter()
                    .zip(x.iter())
                    .zip(out)
                    .map(|((&g, &x), &y)| g * df(x, y))
                    .collect();
                vec![Some(dx)]
            },
        )
    }

    /// A broadcasting elementwise op `z = f(x, y)` with partial derivatives `dfdx` and
    /// `dfdy`; gradients are summed back to each operand's shape.
    fn binary(
        &self,
        other: &Tensor,
        op: &'static str,
        f: fn(f64, f64) -> f64,
        dfdx: fn(f64, f64) -> f64,
        dfdy: fn(f64, f64) -> f64,
    ) -> Tensor {
        let bc = Broadcast::new(self.shape(), other.shape(), op);
        let data = {
            let (a, b) = (self.data(), other.data());
            (0..numel(&bc.shape))
                .map(|i| f(a[bc.ia(i)], b[bc.ib(i)]))
                .collect()
        };
        let shape = bc.shape.clone();
        Tensor::from_op(
            data,
            shape,
            vec![self.clone(), other.clone()],
            op,
            move |grad, _, parents| {
                let (a, b) = (parents[0].data(), parents[1].data());
                let reduce =
                    |len: usize, index: &dyn Fn(usize) -> usize, d: fn(f64, f64) -> f64| {
                        let mut out = vec![0.0; len];
                        for (i, &g) in grad.iter().enumerate() {
                            let (ia, ib) = (bc.ia(i), bc.ib(i));
                            out[index(i)] += g * d(a[ia], b[ib]);
                        }
                        out
                    };
                let ga = parents[0]
                    .needs_grad()
                    .then(|| reduce(a.len(), &|i| bc.ia(i), dfdx));
                let gb = parents[1]
                    .needs_grad()
                    .then(|| reduce(b.len(), &|i| bc.ib(i), dfdy));
                vec![ga, gb]
            },
        )
    }

    // ------------------------------------------------------------------ arithmetic

    /// `self + other`, broadcasting.
    ///
    /// # Panics
    ///
    /// If the shapes cannot be broadcast together (as do all binary ops).
    pub fn add(&self, other: &Tensor) -> Tensor {
        self.binary(other, "add", |x, y| x + y, |_, _| 1.0, |_, _| 1.0)
    }

    /// `self - other`, broadcasting.
    pub fn sub(&self, other: &Tensor) -> Tensor {
        self.binary(other, "sub", |x, y| x - y, |_, _| 1.0, |_, _| -1.0)
    }

    /// `self * other` elementwise (Hadamard product), broadcasting.
    pub fn mul(&self, other: &Tensor) -> Tensor {
        self.binary(other, "mul", |x, y| x * y, |_, y| y, |x, _| x)
    }

    /// `self / other` elementwise, broadcasting.
    pub fn div(&self, other: &Tensor) -> Tensor {
        self.binary(
            other,
            "div",
            |x, y| x / y,
            |_, y| 1.0 / y,
            |x, y| -x / (y * y),
        )
    }

    /// `-self`.
    pub fn neg(&self) -> Tensor {
        self.unary("neg", |x| -x, |_, _| -1.0)
    }

    /// `self + c` for a constant `c`.
    pub fn add_scalar(&self, c: f64) -> Tensor {
        self.unary("add_scalar", |x| x + c, |_, _| 1.0)
    }

    /// `self * c` for a constant `c`.
    pub fn mul_scalar(&self, c: f64) -> Tensor {
        self.unary("mul_scalar", |x| x * c, move |_, _| c)
    }

    /// `self ^ p` elementwise for a constant exponent `p`.
    pub fn powf(&self, p: f64) -> Tensor {
        self.unary(
            "powf",
            |x| x.powf(p),
            move |x, _| {
                // x⁰ is constant; the formula would give 0 · ∞ = NaN at x = 0.
                if p == 0.0 { 0.0 } else { p * x.powf(p - 1.0) }
            },
        )
    }

    // ------------------------------------------------------------------ elementwise functions

    /// `eˣ` elementwise.
    pub fn exp(&self) -> Tensor {
        self.unary("exp", f64::exp, |_, y| y)
    }

    /// Natural logarithm elementwise.
    pub fn ln(&self) -> Tensor {
        self.unary("ln", f64::ln, |x, _| 1.0 / x)
    }

    /// Square root elementwise.
    pub fn sqrt(&self) -> Tensor {
        self.unary("sqrt", f64::sqrt, |_, y| 0.5 / y)
    }

    /// `|x|` elementwise (subgradient 0 at 0).
    pub fn abs(&self) -> Tensor {
        self.unary("abs", f64::abs, |x, _| {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        })
    }

    /// `max(x, 0)` elementwise (gradient 0 at 0).
    pub fn relu(&self) -> Tensor {
        self.unary(
            "relu",
            |x| x.max(0.0),
            |x, _| if x > 0.0 { 1.0 } else { 0.0 },
        )
    }

    /// `x` for positive `x`, `slope · x` otherwise.
    pub fn leaky_relu(&self, slope: f64) -> Tensor {
        self.unary(
            "leaky_relu",
            |x| if x > 0.0 { x } else { slope * x },
            move |x, _| if x > 0.0 { 1.0 } else { slope },
        )
    }

    /// The logistic function `1 / (1 + e⁻ˣ)`, computed without overflow.
    pub fn sigmoid(&self) -> Tensor {
        self.unary("sigmoid", sigmoid, |_, y| y * (1.0 - y))
    }

    /// Hyperbolic tangent elementwise.
    pub fn tanh(&self) -> Tensor {
        self.unary("tanh", f64::tanh, |_, y| 1.0 - y * y)
    }

    /// GELU with the tanh approximation (Hendrycks & Gimpel, 2016):
    /// `½x(1 + tanh(√(2/π)(x + 0.044715x³)))`.
    pub fn gelu(&self) -> Tensor {
        self.unary(
            "gelu",
            |x| 0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x)).tanh()),
            |x, _| {
                let t = (SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x)).tanh();
                if t.abs() == 1.0 {
                    return 0.5 * (1.0 + t); // saturated; x² below could overflow to 0 · ∞
                }
                0.5 * (1.0 + t)
                    + 0.5 * x * (1.0 - t * t) * SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_COEFF * x * x)
            },
        )
    }

    /// SiLU, also called swish (Ramachandran et al., 2017): `x · sigmoid(x)`.
    pub fn silu(&self) -> Tensor {
        self.unary(
            "silu",
            |x| x * sigmoid(x),
            |x, _| {
                let s = sigmoid(x);
                s + x * s * (1.0 - s)
            },
        )
    }

    /// Softplus, a smooth ReLU: `ln(1 + eˣ)`, computed without overflow. Its derivative is
    /// the [`sigmoid`](Self::sigmoid).
    pub fn softplus(&self) -> Tensor {
        self.unary(
            "softplus",
            |x| x.max(0.0) + (-x.abs()).exp().ln_1p(),
            |x, _| sigmoid(x),
        )
    }

    /// ELU (Clevert et al., 2016): `x` for positive `x`, `α(eˣ − 1)` otherwise.
    pub fn elu(&self, alpha: f64) -> Tensor {
        self.unary(
            "elu",
            move |x| if x > 0.0 { x } else { alpha * x.exp_m1() },
            move |x, _| if x > 0.0 { 1.0 } else { alpha * x.exp() },
        )
    }

    // ------------------------------------------------------------------ matrix products

    /// Matrix product, following NumPy's `matmul` rules:
    ///
    /// * 2-D × 2-D: `[n, k] · [k, m] → [n, m]`;
    /// * 1-D operands are promoted to a row (left) or column (right) vector and the added
    ///   dimension removed again: `[k] · [k, m] → [m]`, `[n, k] · [k] → [n]`,
    ///   `[k] · [k] → []` (the dot product);
    /// * more than 2-D: a stack of matrices in the last two axes, with the leading
    ///   (batch) axes broadcast, e.g. `[b, n, k] · [k, m] → [b, n, m]`.
    ///
    /// # Panics
    ///
    /// If either operand is a scalar, the inner dimensions differ, or the batch axes
    /// cannot be broadcast.
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        let (a_shape, b_shape) = (self.shape(), other.shape());
        assert!(
            !a_shape.is_empty() && !b_shape.is_empty(),
            "matmul needs tensors of at least one dimension, got {a_shape:?} and {b_shape:?}"
        );
        let (a_vec, b_vec) = (a_shape.len() == 1, b_shape.len() == 1);
        let a2 = if a_vec {
            vec![1, a_shape[0]]
        } else {
            a_shape.to_vec()
        };
        let b2 = if b_vec {
            vec![b_shape[0], 1]
        } else {
            b_shape.to_vec()
        };
        let (n, k) = (a2[a2.len() - 2], a2[a2.len() - 1]);
        let (k2, m) = (b2[b2.len() - 2], b2[b2.len() - 1]);
        assert_eq!(
            k, k2,
            "matmul: inner dimensions differ ({a_shape:?} · {b_shape:?})"
        );
        let (a_batch, b_batch) = (&a2[..a2.len() - 2], &b2[..b2.len() - 2]);
        let batch = broadcast_shapes(a_batch, b_batch).unwrap_or_else(|| {
            panic!("matmul: batch dimensions of {a_shape:?} and {b_shape:?} cannot be broadcast")
        });
        let a_map = broadcast_map(a_batch, &batch);
        let b_map = broadcast_map(b_batch, &batch);

        let mut out = vec![0.0; a_map.len() * n * m];
        {
            let (a, b) = (self.data(), other.data());
            for (bi, (&ia, &ib)) in a_map.iter().zip(&b_map).enumerate() {
                matmul_acc(
                    &a[ia * n * k..(ia + 1) * n * k],
                    &b[ib * k * m..(ib + 1) * k * m],
                    &mut out[bi * n * m..(bi + 1) * n * m],
                    n,
                    k,
                    m,
                );
            }
        }
        let mut shape = batch;
        if !a_vec {
            shape.push(n);
        }
        if !b_vec {
            shape.push(m);
        }
        Tensor::from_op(
            out,
            shape,
            vec![self.clone(), other.clone()],
            "matmul",
            move |grad, _, parents| {
                let (a, b) = (parents[0].data(), parents[1].data());
                let ga = parents[0].needs_grad().then(|| {
                    let mut ga = vec![0.0; a.len()];
                    for (bi, (&ia, &ib)) in a_map.iter().zip(&b_map).enumerate() {
                        matmul_nt_acc(
                            &grad[bi * n * m..(bi + 1) * n * m],
                            &b[ib * k * m..(ib + 1) * k * m],
                            &mut ga[ia * n * k..(ia + 1) * n * k],
                            n,
                            k,
                            m,
                        );
                    }
                    ga
                });
                let gb = parents[1].needs_grad().then(|| {
                    let mut gb = vec![0.0; b.len()];
                    for (bi, (&ia, &ib)) in a_map.iter().zip(&b_map).enumerate() {
                        matmul_tn_acc(
                            &a[ia * n * k..(ia + 1) * n * k],
                            &grad[bi * n * m..(bi + 1) * n * m],
                            &mut gb[ib * k * m..(ib + 1) * k * m],
                            n,
                            k,
                            m,
                        );
                    }
                    gb
                });
                vec![ga, gb]
            },
        )
    }

    // ------------------------------------------------------------------ shape changes

    /// The same values viewed with another shape of equal size.
    ///
    /// # Panics
    ///
    /// If the sizes differ.
    pub fn reshape(&self, shape: &[usize]) -> Tensor {
        assert_eq!(
            self.numel(),
            numel(shape),
            "cannot reshape {:?} into {shape:?}",
            self.shape()
        );
        Tensor::from_op(
            self.to_vec(),
            shape.to_vec(),
            vec![self.clone()],
            "reshape",
            |grad, _, _| vec![Some(grad.to_vec())],
        )
    }

    /// Reorders the axes: axis `d` of the result is axis `axes[d]` of `self`.
    ///
    /// # Panics
    ///
    /// If `axes` is not a permutation of `0..ndim`.
    pub fn permute(&self, axes: &[usize]) -> Tensor {
        let ndim = self.ndim();
        let mut seen = vec![false; ndim];
        assert!(
            axes.len() == ndim
                && axes
                    .iter()
                    .all(|&a| a < ndim && !std::mem::replace(&mut seen[a], true)),
            "permute: {axes:?} is not a permutation of the {ndim} axes of {:?}",
            self.shape()
        );
        let in_shape = self.shape().to_vec();
        let out_shape: Vec<usize> = axes.iter().map(|&a| in_shape[a]).collect();
        let mut inverse = vec![0; ndim];
        for (d, &a) in axes.iter().enumerate() {
            inverse[a] = d;
        }
        let data = permute_data(&self.data(), &in_shape, axes);
        let grad_shape = out_shape.clone();
        Tensor::from_op(
            data,
            out_shape,
            vec![self.clone()],
            "permute",
            move |grad, _, _| vec![Some(permute_data(grad, &grad_shape, &inverse))],
        )
    }

    /// Swaps the last two axes: the matrix transpose for 2-D tensors, a batched
    /// transpose for more.
    ///
    /// # Panics
    ///
    /// If the tensor has fewer than two dimensions.
    pub fn transpose(&self) -> Tensor {
        let ndim = self.ndim();
        assert!(
            ndim >= 2,
            "transpose needs at least 2 dimensions, got shape {:?}",
            self.shape()
        );
        let mut axes: Vec<usize> = (0..ndim).collect();
        axes.swap(ndim - 2, ndim - 1);
        self.permute(&axes)
    }

    /// Repeats the values along broadcast axes to fill `shape` (NumPy `broadcast_to`).
    /// The gradient is summed back with [`sum_to_shape`](crate::shape::sum_to_shape).
    ///
    /// # Panics
    ///
    /// If the tensor does not broadcast to `shape`.
    pub fn broadcast_to(&self, shape: &[usize]) -> Tensor {
        assert!(
            broadcast_shapes(self.shape(), shape).as_deref() == Some(shape),
            "cannot broadcast {:?} to {shape:?}",
            self.shape()
        );
        let map = broadcast_map(self.shape(), shape);
        let data = {
            let x = self.data();
            map.iter().map(|&i| x[i]).collect()
        };
        let len = self.numel();
        Tensor::from_op(
            data,
            shape.to_vec(),
            vec![self.clone()],
            "broadcast_to",
            move |grad, _, _| {
                let mut out = vec![0.0; len];
                for (&g, &i) in grad.iter().zip(&map) {
                    out[i] += g;
                }
                vec![Some(out)]
            },
        )
    }

    /// Sums over the axes that broadcasting would add or stretch to get from `shape` to
    /// this tensor's shape: the inverse of [`broadcast_to`](Self::broadcast_to).
    ///
    /// # Panics
    ///
    /// If `shape` does not broadcast to this tensor's shape.
    pub fn sum_to_shape(&self, shape: &[usize]) -> Tensor {
        let from = self.shape().to_vec();
        let data = crate::shape::sum_to_shape(&self.data(), &from, shape);
        let map = broadcast_map(shape, &from);
        Tensor::from_op(
            data,
            shape.to_vec(),
            vec![self.clone()],
            "sum_to_shape",
            move |grad, _, _| vec![Some(map.iter().map(|&i| grad[i]).collect())],
        )
    }

    // ------------------------------------------------------------------ reductions

    /// The sum of all elements, as a scalar.
    pub fn sum(&self) -> Tensor {
        let total = self.data().iter().sum();
        let len = self.numel();
        Tensor::from_op(
            vec![total],
            Vec::new(),
            vec![self.clone()],
            "sum",
            move |grad, _, _| vec![Some(vec![grad[0]; len])],
        )
    }

    /// The mean of all elements, as a scalar.
    pub fn mean(&self) -> Tensor {
        self.sum().mul_scalar(1.0 / self.numel() as f64)
    }

    /// Sums along `axis`; with `keepdim` the axis stays with length 1 (handy for
    /// broadcasting the result back).
    ///
    /// # Panics
    ///
    /// If `axis` is out of range (as do all axis reductions).
    pub fn sum_axis(&self, axis: usize, keepdim: bool) -> Tensor {
        let (outer, len, inner) = lanes(self.shape(), axis);
        let mut out = vec![0.0; outer * inner];
        {
            let x = self.data();
            for o in 0..outer {
                for l in 0..len {
                    let src = &x[(o * len + l) * inner..(o * len + l + 1) * inner];
                    for (acc, &v) in out[o * inner..(o + 1) * inner].iter_mut().zip(src) {
                        *acc += v;
                    }
                }
            }
        }
        Tensor::from_op(
            out,
            reduced_shape(self.shape(), axis, keepdim),
            vec![self.clone()],
            "sum_axis",
            move |grad, _, _| {
                let mut gx = Vec::with_capacity(outer * len * inner);
                for o in 0..outer {
                    for _ in 0..len {
                        gx.extend_from_slice(&grad[o * inner..(o + 1) * inner]);
                    }
                }
                vec![Some(gx)]
            },
        )
    }

    /// Means along `axis`; see [`sum_axis`](Self::sum_axis).
    pub fn mean_axis(&self, axis: usize, keepdim: bool) -> Tensor {
        let len = lanes(self.shape(), axis).1;
        self.sum_axis(axis, keepdim).mul_scalar(1.0 / len as f64)
    }

    /// Maxima along `axis`. The gradient flows to the first maximal element of each lane.
    pub fn max_axis(&self, axis: usize, keepdim: bool) -> Tensor {
        let (outer, len, inner) = lanes(self.shape(), axis);
        assert!(len > 0, "max_axis over an empty axis");
        let mut values = vec![f64::NEG_INFINITY; outer * inner];
        let mut argmax = vec![0; outer * inner];
        {
            let x = self.data();
            for o in 0..outer {
                for i in 0..inner {
                    let r = o * inner + i;
                    for l in 0..len {
                        let v = x[(o * len + l) * inner + i];
                        if l == 0 || v > values[r] {
                            values[r] = v;
                            argmax[r] = l;
                        }
                    }
                }
            }
        }
        Tensor::from_op(
            values,
            reduced_shape(self.shape(), axis, keepdim),
            vec![self.clone()],
            "max_axis",
            move |grad, _, _| {
                let mut gx = vec![0.0; outer * len * inner];
                for o in 0..outer {
                    for i in 0..inner {
                        let r = o * inner + i;
                        gx[(o * len + argmax[r]) * inner + i] = grad[r];
                    }
                }
                vec![Some(gx)]
            },
        )
    }

    /// Softmax along `axis`: `exp(x) / Σ exp(x)`, shifted by the lane maximum so large
    /// inputs do not overflow.
    pub fn softmax(&self, axis: usize) -> Tensor {
        let (outer, len, inner) = lanes(self.shape(), axis);
        let data = softmax_lanes(&self.data(), outer, len, inner);
        Tensor::from_op(
            data,
            self.shape().to_vec(),
            vec![self.clone()],
            "softmax",
            move |grad, y, _| {
                // dx = y ⊙ (g − Σ g ⊙ y) along each lane.
                let mut gx = vec![0.0; y.len()];
                for o in 0..outer {
                    for i in 0..inner {
                        let at = |l: usize| (o * len + l) * inner + i;
                        let dot: f64 = (0..len).map(|l| grad[at(l)] * y[at(l)]).sum();
                        for l in 0..len {
                            gx[at(l)] = y[at(l)] * (grad[at(l)] - dot);
                        }
                    }
                }
                vec![Some(gx)]
            },
        )
    }

    /// Log-softmax along `axis`: `x − log Σ exp(x)`, computed stably with the log-sum-exp
    /// trick. Prefer it to `softmax(axis).ln()`.
    pub fn log_softmax(&self, axis: usize) -> Tensor {
        let (outer, len, inner) = lanes(self.shape(), axis);
        let mut data = self.to_vec();
        for o in 0..outer {
            for i in 0..inner {
                let at = |l: usize| (o * len + l) * inner + i;
                let lse = log_sum_exp((0..len).map(|l| data[at(l)]));
                for l in 0..len {
                    data[at(l)] -= lse;
                }
            }
        }
        Tensor::from_op(
            data,
            self.shape().to_vec(),
            vec![self.clone()],
            "log_softmax",
            move |grad, y, _| {
                // dx = g − softmax ⊙ Σ g along each lane, with softmax = exp(y).
                let mut gx = vec![0.0; y.len()];
                for o in 0..outer {
                    for i in 0..inner {
                        let at = |l: usize| (o * len + l) * inner + i;
                        let total: f64 = (0..len).map(|l| grad[at(l)]).sum();
                        for l in 0..len {
                            gx[at(l)] = grad[at(l)] - y[at(l)].exp() * total;
                        }
                    }
                }
                vec![Some(gx)]
            },
        )
    }
}

/// The shape left after reducing `axis`.
fn reduced_shape(shape: &[usize], axis: usize, keepdim: bool) -> Vec<usize> {
    let mut out = shape.to_vec();
    if keepdim {
        out[axis] = 1;
    } else {
        out.remove(axis);
    }
    out
}

/// Numerically stable logistic function.
pub(crate) fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// `log Σ exp(xᵢ)` without overflow.
pub(crate) fn log_sum_exp(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let max = values.clone().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return max;
    }
    max + values.map(|v| (v - max).exp()).sum::<f64>().ln()
}

/// Stable softmax of every lane of row-major data.
pub(crate) fn softmax_lanes(x: &[f64], outer: usize, len: usize, inner: usize) -> Vec<f64> {
    let mut out = x.to_vec();
    for o in 0..outer {
        for i in 0..inner {
            let at = |l: usize| (o * len + l) * inner + i;
            let max = (0..len).map(|l| x[at(l)]).fold(f64::NEG_INFINITY, f64::max);
            let mut total = 0.0;
            for l in 0..len {
                let e = (x[at(l)] - max).exp();
                out[at(l)] = e;
                total += e;
            }
            for l in 0..len {
                out[at(l)] /= total;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------- std::ops

macro_rules! binary_operator {
    ($trait:ident, $method:ident) => {
        impl $trait<&Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                Tensor::$method(self, rhs)
            }
        }
        impl $trait<Tensor> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                Tensor::$method(&self, &rhs)
            }
        }
        impl $trait<&Tensor> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                Tensor::$method(&self, rhs)
            }
        }
        impl $trait<Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                Tensor::$method(self, &rhs)
            }
        }
    };
}

binary_operator!(Add, add);
binary_operator!(Sub, sub);
binary_operator!(Mul, mul);
binary_operator!(Div, div);

macro_rules! scalar_operator {
    ($trait:ident, $method:ident, |$t:ident, $c:ident| $body:expr) => {
        impl $trait<f64> for &Tensor {
            type Output = Tensor;
            fn $method(self, $c: f64) -> Tensor {
                let $t = self;
                $body
            }
        }
        impl $trait<f64> for Tensor {
            type Output = Tensor;
            fn $method(self, $c: f64) -> Tensor {
                let $t = &self;
                $body
            }
        }
    };
}

scalar_operator!(Add, add, |t, c| t.add_scalar(c));
scalar_operator!(Sub, sub, |t, c| t.add_scalar(-c));
scalar_operator!(Mul, mul, |t, c| t.mul_scalar(c));
scalar_operator!(Div, div, |t, c| t.mul_scalar(1.0 / c));

impl Neg for &Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::neg(self)
    }
}

impl Neg for Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::neg(&self)
    }
}
