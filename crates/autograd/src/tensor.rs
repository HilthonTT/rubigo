//! The [`Tensor`] type, the dynamic graph behind it, and reverse-mode differentiation.

use std::cell::{Cell, Ref, RefCell, RefMut};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::rc::Rc;

use rubigo_core::{Matrix, Rng};

use crate::shape::numel;

/// Computes the gradients of a node's parents from the gradient of its output.
///
/// Arguments: the upstream gradient (one value per output element), the output values
/// and the parents. Returns one entry per parent, `None` when that parent needs none.
pub(crate) type BackwardFn = Box<dyn Fn(&[f64], &[f64], &[Tensor]) -> Vec<Option<Vec<f64>>>>;

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Runs `f` without recording operations on the graph, like PyTorch's
/// `torch.no_grad()`: every tensor created inside is a constant. Use it for inference
/// and for parameter updates. Nesting is allowed and the previous mode is restored even
/// if `f` panics.
///
/// ```
/// use rubigo_autograd::{Tensor, no_grad};
/// let w = Tensor::scalar(2.0).requires_grad();
/// let y = no_grad(|| &w * &w);
/// assert!(!y.needs_grad());
/// ```
pub fn no_grad<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            GRAD_ENABLED.with(|enabled| enabled.set(self.0));
        }
    }
    let _restore = Restore(GRAD_ENABLED.with(|enabled| enabled.replace(false)));
    f()
}

/// Whether operations are currently recorded (`false` inside [`no_grad`]).
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(Cell::get)
}

/// One vertex of the graph: a value and, for results of operations, how it was made.
struct Node {
    data: RefCell<Vec<f64>>,
    shape: Vec<usize>,
    grad: RefCell<Option<Vec<f64>>>,
    requires_grad: Cell<bool>,
    parents: Vec<Tensor>,
    backward: Option<BackwardFn>,
    op: &'static str,
}

impl Drop for Node {
    /// Frees long chains of nodes iteratively; the default recursive drop of
    /// `Rc<Node>` → `parents` → `Rc<Node>` … would overflow the stack on deep graphs.
    fn drop(&mut self) {
        let mut stack = std::mem::take(&mut self.parents);
        while let Some(tensor) = stack.pop() {
            if let Ok(mut node) = Rc::try_unwrap(tensor.0) {
                stack.append(&mut node.parents);
            }
        }
    }
}

/// An n-dimensional array of `f64` that remembers how it was computed, so gradients can
/// flow back through it with [`Tensor::backward`].
///
/// A `Tensor` is a cheap handle (an `Rc`): cloning it shares the same data, gradient and
/// graph node. Data is stored densely in row-major order; a scalar has shape `[]`.
///
/// Operations on tensors that [require gradients](Tensor::requires_grad) record a node
/// in a graph built as the code runs (define-by-run); calling
/// [`backward`](Tensor::backward) on a scalar result walks that graph in reverse and
/// accumulates `∂result/∂leaf` into every leaf that requires gradients.
///
/// ```
/// use rubigo_autograd::Tensor;
/// let x = Tensor::new(vec![1.0, 2.0, 3.0], &[3]).requires_grad();
/// let y = (&x * &x).sum(); // y = Σ x²
/// y.backward();
/// assert_eq!(x.grad().unwrap(), vec![2.0, 4.0, 6.0]);
/// ```
#[derive(Clone)]
pub struct Tensor(Rc<Node>);

impl Tensor {
    // ------------------------------------------------------------------ constructors

    /// A tensor with the given row-major `data` and `shape`.
    ///
    /// # Panics
    ///
    /// If `data.len()` is not the product of `shape`.
    pub fn new(data: Vec<f64>, shape: &[usize]) -> Tensor {
        assert_eq!(
            data.len(),
            numel(shape),
            "{} values cannot fill a tensor of shape {shape:?}",
            data.len()
        );
        Tensor::leaf(data, shape.to_vec())
    }

    /// A 1-D tensor holding `data`.
    pub fn vector(data: Vec<f64>) -> Tensor {
        let len = data.len();
        Tensor::leaf(data, vec![len])
    }

    /// A 0-D tensor (shape `[]`) holding `value`.
    pub fn scalar(value: f64) -> Tensor {
        Tensor::leaf(vec![value], Vec::new())
    }

    /// A tensor of the given shape filled with `value`.
    pub fn full(shape: &[usize], value: f64) -> Tensor {
        Tensor::leaf(vec![value; numel(shape)], shape.to_vec())
    }

    /// A tensor of zeros.
    pub fn zeros(shape: &[usize]) -> Tensor {
        Tensor::full(shape, 0.0)
    }

    /// A tensor of ones.
    pub fn ones(shape: &[usize]) -> Tensor {
        Tensor::full(shape, 1.0)
    }

    /// A tensor of independent standard-normal samples.
    pub fn randn(shape: &[usize], rng: &mut Rng) -> Tensor {
        let data = (0..numel(shape)).map(|_| rng.gaussian(0.0, 1.0)).collect();
        Tensor::leaf(data, shape.to_vec())
    }

    /// A tensor of independent samples drawn uniformly from `[low, high)`.
    pub fn rand_uniform(shape: &[usize], low: f64, high: f64, rng: &mut Rng) -> Tensor {
        let data = (0..numel(shape)).map(|_| rng.uniform(low, high)).collect();
        Tensor::leaf(data, shape.to_vec())
    }

    /// A 2-D tensor with the matrix's shape and values.
    pub fn from_matrix(matrix: &Matrix) -> Tensor {
        Tensor::leaf(
            matrix.as_slice().to_vec(),
            vec![matrix.rows(), matrix.cols()],
        )
    }

    /// A trainable parameter: [`Tensor::new`] followed by [`requires_grad`](Self::requires_grad).
    pub fn param(data: Vec<f64>, shape: &[usize]) -> Tensor {
        Tensor::new(data, shape).requires_grad()
    }

    /// Marks this leaf tensor as needing gradients and returns it, like PyTorch's
    /// `requires_grad_()`. Every result computed from it is recorded on the graph.
    ///
    /// # Panics
    ///
    /// If the tensor is the result of an operation; [`detach`](Self::detach) it first.
    pub fn requires_grad(self) -> Tensor {
        assert!(
            self.is_leaf(),
            "only leaf tensors can be marked as requiring gradients, not the result of `{}`; \
             call detach() first",
            self.0.op
        );
        self.0.requires_grad.set(true);
        self
    }

    fn leaf(data: Vec<f64>, shape: Vec<usize>) -> Tensor {
        Tensor(Rc::new(Node {
            data: RefCell::new(data),
            shape,
            grad: RefCell::new(None),
            requires_grad: Cell::new(false),
            parents: Vec::new(),
            backward: None,
            op: "leaf",
        }))
    }

    /// The result of an operation. It joins the graph only if gradients are enabled and
    /// one of its parents needs them; otherwise it is a plain constant.
    pub(crate) fn from_op(
        data: Vec<f64>,
        shape: Vec<usize>,
        parents: Vec<Tensor>,
        op: &'static str,
        backward: impl Fn(&[f64], &[f64], &[Tensor]) -> Vec<Option<Vec<f64>>> + 'static,
    ) -> Tensor {
        debug_assert_eq!(data.len(), numel(&shape), "{op}: data/shape mismatch");
        if !(is_grad_enabled() && parents.iter().any(Tensor::needs_grad)) {
            return Tensor::leaf(data, shape);
        }
        Tensor(Rc::new(Node {
            data: RefCell::new(data),
            shape,
            grad: RefCell::new(None),
            requires_grad: Cell::new(true),
            parents,
            backward: Some(Box::new(backward)),
            op,
        }))
    }

    // ------------------------------------------------------------------ accessors

    /// The dimensions, outermost first; `[]` for a scalar.
    pub fn shape(&self) -> &[usize] {
        &self.0.shape
    }

    /// Number of dimensions.
    pub fn ndim(&self) -> usize {
        self.0.shape.len()
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        numel(&self.0.shape)
    }

    /// The values, row-major. The returned guard dereferences to `&[f64]`.
    pub fn data(&self) -> Ref<'_, [f64]> {
        Ref::map(self.0.data.borrow(), Vec::as_slice)
    }

    /// Mutable access to the values, for optimizers and initialisation.
    ///
    /// Gradients are computed from the values at the time [`backward`](Self::backward)
    /// runs, so do not change a tensor between building a graph on it and calling
    /// `backward` (PyTorch would raise an in-place modification error).
    pub fn data_mut(&self) -> RefMut<'_, [f64]> {
        RefMut::map(self.0.data.borrow_mut(), Vec::as_mut_slice)
    }

    /// A copy of the values, row-major.
    pub fn to_vec(&self) -> Vec<f64> {
        self.0.data.borrow().clone()
    }

    /// The single value of a one-element tensor (e.g. a loss).
    ///
    /// # Panics
    ///
    /// If the tensor has more or fewer than one element.
    pub fn item(&self) -> f64 {
        assert_eq!(
            self.numel(),
            1,
            "item() needs a one-element tensor, got shape {:?}",
            self.shape()
        );
        self.0.data.borrow()[0]
    }

    /// The tensor as a [`Matrix`].
    ///
    /// # Panics
    ///
    /// If the tensor is not 2-D.
    pub fn to_matrix(&self) -> Matrix {
        assert_eq!(
            self.ndim(),
            2,
            "to_matrix() needs a 2-D tensor, got shape {:?}",
            self.shape()
        );
        Matrix::new(self.0.shape[0], self.0.shape[1], self.to_vec())
    }

    /// The accumulated gradient `∂y/∂self` from the [`backward`](Self::backward) calls
    /// since the last [`zero_grad`](Self::zero_grad), or `None` if there was none.
    /// Only leaf tensors keep their gradient, as in PyTorch.
    pub fn grad(&self) -> Option<Vec<f64>> {
        self.0.grad.borrow().clone()
    }

    /// The gradient as a constant tensor of this tensor's shape.
    pub fn grad_tensor(&self) -> Option<Tensor> {
        self.grad().map(|g| Tensor::leaf(g, self.0.shape.clone()))
    }

    /// Replaces the accumulated gradient (e.g. after clipping it).
    ///
    /// # Panics
    ///
    /// If the gradient does not have one value per element.
    pub fn set_grad(&self, grad: Option<Vec<f64>>) {
        if let Some(g) = &grad {
            assert_eq!(g.len(), self.numel(), "set_grad: wrong number of values");
        }
        *self.0.grad.borrow_mut() = grad;
    }

    /// Clears the accumulated gradient.
    pub fn zero_grad(&self) {
        *self.0.grad.borrow_mut() = None;
    }

    /// Whether gradients flow into this tensor: it is a leaf marked with
    /// [`requires_grad`](Self::requires_grad), or was computed from one with gradients
    /// enabled.
    pub fn needs_grad(&self) -> bool {
        self.0.requires_grad.get()
    }

    /// Whether this tensor was created directly rather than by an operation on the graph.
    pub fn is_leaf(&self) -> bool {
        self.0.backward.is_none()
    }

    /// Name of the operation that produced this tensor (`"leaf"` for leaves).
    pub fn op(&self) -> &'static str {
        self.0.op
    }

    /// A new leaf with a copy of the values, cut off from the graph and not requiring
    /// gradients.
    pub fn detach(&self) -> Tensor {
        Tensor::leaf(self.to_vec(), self.0.shape.clone())
    }

    /// Whether two handles point at the same tensor.
    pub fn same(&self, other: &Tensor) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    // ------------------------------------------------------------------ backward

    /// Back-propagates from this scalar: adds `∂self/∂leaf` to the gradient of every leaf
    /// it was computed from that requires gradients.
    ///
    /// Gradients accumulate across calls (call [`zero_grad`](Self::zero_grad) between
    /// steps). The graph is kept, so `backward` can run more than once.
    ///
    /// # Panics
    ///
    /// If the tensor has more than one element (use
    /// [`backward_with`](Self::backward_with)) or does not need gradients.
    pub fn backward(&self) {
        assert_eq!(
            self.numel(),
            1,
            "backward() needs a scalar; use backward_with() for a tensor of shape {:?}",
            self.shape()
        );
        self.backward_with(vec![1.0]);
    }

    /// Back-propagates with an explicit upstream gradient `∂L/∂self` (one value per
    /// element), i.e. computes the vector-Jacobian product.
    ///
    /// # Panics
    ///
    /// If `grad` has the wrong length or the tensor does not need gradients.
    pub fn backward_with(&self, grad: Vec<f64>) {
        assert_eq!(
            grad.len(),
            self.numel(),
            "backward_with: {} gradient values for shape {:?}",
            grad.len(),
            self.shape()
        );
        assert!(
            self.needs_grad(),
            "backward() on a tensor that does not require gradients: no input was marked \
             with requires_grad(), or it was computed inside no_grad()"
        );
        let order = self.topological_order();
        let mut pending: HashMap<*const Node, Vec<f64>> = HashMap::new();
        pending.insert(Rc::as_ptr(&self.0), grad);
        // `order` lists parents before children, so walking it backwards visits every
        // node after all of its consumers have contributed to its gradient.
        for tensor in order.iter().rev() {
            let Some(grad) = pending.remove(&Rc::as_ptr(&tensor.0)) else {
                continue;
            };
            let node = &tensor.0;
            let Some(backward) = &node.backward else {
                let mut slot = node.grad.borrow_mut();
                match slot.as_mut() {
                    Some(acc) => acc.iter_mut().zip(&grad).for_each(|(a, g)| *a += g),
                    None => *slot = Some(grad),
                }
                continue;
            };
            let parent_grads = backward(&grad, &node.data.borrow(), &node.parents);
            debug_assert_eq!(parent_grads.len(), node.parents.len());
            for (parent, parent_grad) in node.parents.iter().zip(parent_grads) {
                let Some(parent_grad) = parent_grad else {
                    continue;
                };
                if !parent.needs_grad() {
                    continue;
                }
                debug_assert_eq!(parent_grad.len(), parent.numel(), "{}", node.op);
                match pending.get_mut(&Rc::as_ptr(&parent.0)) {
                    Some(acc) => acc.iter_mut().zip(&parent_grad).for_each(|(a, g)| *a += g),
                    None => {
                        pending.insert(Rc::as_ptr(&parent.0), parent_grad);
                    }
                }
            }
        }
    }

    /// Every node this one depends on that needs gradients, parents before children.
    /// Iterative depth-first post-order, so deep graphs cannot overflow the stack.
    fn topological_order(&self) -> Vec<Tensor> {
        let mut order = Vec::new();
        let mut visited: HashSet<*const Node> = HashSet::new();
        let mut stack = vec![(self.clone(), false)];
        while let Some((tensor, expanded)) = stack.pop() {
            if expanded {
                order.push(tensor);
                continue;
            }
            if !visited.insert(Rc::as_ptr(&tensor.0)) {
                continue;
            }
            // The marker goes below the parents, so it pops after all of them finished.
            stack.push((tensor.clone(), true));
            for parent in &tensor.0.parents {
                if parent.needs_grad() && !visited.contains(&Rc::as_ptr(&parent.0)) {
                    stack.push((parent.clone(), false));
                }
            }
        }
        order
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", &self.0.shape)
            .field("data", &&*self.0.data.borrow())
            .field("requires_grad", &self.needs_grad())
            .field("op", &self.0.op)
            .finish()
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let data = self.0.data.borrow();
        write!(f, "tensor(")?;
        match self.0.shape.as_slice() {
            [] => write!(f, "{}", data[0])?,
            [_] => write!(f, "{:?}", *data)?,
            shape => {
                let cols = *shape.last().expect("non-empty shape");
                write!(f, "[")?;
                for (i, row) in data.chunks(cols.max(1)).enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{row:?}")?;
                }
                write!(f, "], shape={shape:?}")?;
            }
        }
        if self.needs_grad() {
            write!(f, ", requires_grad")?;
        }
        write!(f, ")")
    }
}
