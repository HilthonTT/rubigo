//! Graph mechanics: accumulation, reuse, `no_grad`, `detach`, deep graphs and errors.

use rubigo_autograd::{Tensor, is_grad_enabled, no_grad};
use rubigo_core::Matrix;

#[test]
fn a_tensor_used_twice_receives_both_contributions() {
    let x = Tensor::param(vec![3.0], &[1]);
    let y = (&(&x * &x) + &x).sum(); // y = x² + x
    y.backward();
    assert_eq!(x.grad().unwrap(), vec![7.0]);
}

#[test]
fn diamond_graphs_propagate_each_path_once() {
    let x = Tensor::scalar(2.0).requires_grad();
    let a = x.mul_scalar(3.0);
    let b = a.exp();
    let c = a.powf(2.0);
    let y = &b + &c; // y = e^{3x} + 9x²
    y.backward();
    let expected = 3.0 * 6f64.exp() + 18.0 * 2.0;
    assert!((x.grad().unwrap()[0] - expected).abs() < 1e-9);
}

#[test]
fn gradients_accumulate_until_zeroed() {
    let x = Tensor::scalar(1.5).requires_grad();
    let y = x.powf(2.0);
    y.backward();
    y.backward(); // the graph is kept, so it can be replayed
    assert_eq!(x.grad().unwrap(), vec![6.0]);
    x.zero_grad();
    assert_eq!(x.grad(), None);
    x.mul_scalar(4.0).backward();
    assert_eq!(x.grad().unwrap(), vec![4.0]);
}

#[test]
fn only_leaves_that_require_grad_get_gradients() {
    let w = Tensor::param(vec![1.0, 2.0], &[2]);
    let c = Tensor::vector(vec![3.0, 4.0]);
    let hidden = w.mul(&c);
    hidden.sum().backward();
    assert_eq!(w.grad().unwrap(), vec![3.0, 4.0]);
    assert_eq!(c.grad(), None);
    assert_eq!(hidden.grad(), None);
    assert!(!c.needs_grad() && hidden.needs_grad() && !hidden.is_leaf());
    assert_eq!(hidden.op(), "mul");
    // Operations on constants are constants.
    assert!(c.exp().is_leaf() && !c.exp().needs_grad());
}

#[test]
fn no_grad_builds_no_graph_and_restores_the_mode() {
    let w = Tensor::scalar(2.0).requires_grad();
    assert!(is_grad_enabled());
    let y = no_grad(|| {
        assert!(!is_grad_enabled());
        let nested = no_grad(|| w.mul_scalar(2.0));
        assert!(!is_grad_enabled());
        &w * &nested
    });
    assert!(is_grad_enabled());
    assert!(!y.needs_grad() && y.is_leaf());
    assert_eq!(y.item(), 8.0);

    let result = std::panic::catch_unwind(|| no_grad(|| panic!("boom")));
    assert!(result.is_err());
    assert!(is_grad_enabled(), "the mode is restored after a panic");
}

#[test]
fn detach_cuts_the_graph() {
    let x = Tensor::scalar(3.0).requires_grad();
    let y = &x * &x.detach(); // gradient flows only through the first factor
    y.backward();
    assert_eq!(x.grad().unwrap(), vec![3.0]);
}

#[test]
fn backward_with_computes_vector_jacobian_products() {
    let x = Tensor::param(vec![1.0, 2.0, 3.0], &[3]);
    let y = x.powf(2.0);
    y.backward_with(vec![1.0, 0.0, -1.0]);
    assert_eq!(x.grad().unwrap(), vec![2.0, 0.0, -6.0]);
}

#[test]
fn very_deep_graphs_neither_overflow_backward_nor_drop() {
    let x = Tensor::scalar(0.0).requires_grad();
    let mut y = x.clone();
    for _ in 0..200_000 {
        y = y.add_scalar(1e-3);
    }
    assert!((y.item() - 200.0).abs() < 1e-6);
    y.backward();
    assert_eq!(x.grad().unwrap(), vec![1.0]);
    drop(y); // frees 200k nodes iteratively
}

#[test]
fn constructors_and_accessors() {
    let m = Matrix::from_rows(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
    let t = Tensor::from_matrix(&m);
    assert_eq!(t.shape(), &[2, 3]);
    assert_eq!(t.to_matrix(), m);
    assert_eq!(t.transpose().to_matrix(), m.transpose());
    assert_eq!(Tensor::scalar(4.0).shape(), &[] as &[usize]);
    assert_eq!(Tensor::ones(&[2, 2]).sum().item(), 4.0);
    assert_eq!(Tensor::full(&[3], 2.0).to_vec(), vec![2.0; 3]);
    assert_eq!(Tensor::zeros(&[0, 3]).numel(), 0);
    assert_eq!(t.ndim(), 2);
    assert!(t.same(&t.clone()) && !t.same(&t.detach()));
    assert_eq!(
        format!("{}", Tensor::vector(vec![1.0, 2.0])),
        "tensor([1.0, 2.0])"
    );
    assert_eq!(
        format!("{}", Tensor::param(vec![1.0, 2.0], &[1, 2])),
        "tensor([[1.0, 2.0]], shape=[1, 2], requires_grad)"
    );
    let sum = t.sum_axis(0, false);
    assert_eq!(sum.to_vec(), vec![5.0, 7.0, 9.0]);
    assert_eq!(t.max_axis(1, true).to_vec(), vec![3.0, 6.0]);
    assert_eq!(t.mean_axis(1, false).to_vec(), vec![2.0, 5.0]);
    let grad = {
        let w = Tensor::param(vec![1.0, 2.0], &[2]);
        w.sum().backward();
        w.grad_tensor().unwrap()
    };
    assert_eq!(grad.shape(), &[2]);
}

#[test]
#[should_panic(expected = "cannot be broadcast")]
fn incompatible_shapes_panic() {
    let _ = Tensor::zeros(&[2, 3]).add(&Tensor::zeros(&[2]));
}

#[test]
#[should_panic(expected = "needs a scalar")]
fn backward_needs_a_scalar() {
    Tensor::param(vec![1.0, 2.0], &[2]).exp().backward();
}

#[test]
#[should_panic(expected = "does not require gradients")]
fn backward_needs_a_graph() {
    Tensor::scalar(1.0).exp().backward();
}

#[test]
#[should_panic(expected = "only leaf tensors")]
fn requires_grad_is_for_leaves() {
    let _ = Tensor::scalar(1.0).requires_grad().exp().requires_grad();
}

#[test]
#[should_panic(expected = "cannot fill")]
fn new_checks_the_length() {
    let _ = Tensor::new(vec![1.0; 5], &[2, 3]);
}

#[test]
#[should_panic(expected = "inner dimensions differ")]
fn matmul_checks_inner_dimensions() {
    let _ = Tensor::zeros(&[2, 3]).matmul(&Tensor::zeros(&[2, 3]));
}
