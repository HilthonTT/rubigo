//! Every differentiable operation checked against central finite differences.

use std::slice::from_ref;

use rubigo_autograd::loss::{binary_cross_entropy_with_logits, cross_entropy, huber, mse};
use rubigo_autograd::nn::{LayerNorm, Linear, Module, Sequential, Tanh};
use rubigo_autograd::{Tensor, gradcheck};
use rubigo_core::Rng;

const TOLERANCE: f64 = 1e-6;

/// A trainable tensor of standard-normal values.
fn randn(shape: &[usize], seed: u64) -> Tensor {
    Tensor::randn(shape, &mut Rng::new(seed)).requires_grad()
}

/// A trainable tensor of values in `[0.5, 2)`, safe for `ln`, `sqrt`, division, powers.
fn positive(shape: &[usize], seed: u64) -> Tensor {
    Tensor::rand_uniform(shape, 0.5, 2.0, &mut Rng::new(seed)).requires_grad()
}

#[track_caller]
fn check(f: impl Fn(&[Tensor]) -> Tensor, inputs: &[Tensor]) {
    let error = gradcheck(f, inputs, 1e-6);
    assert!(error < TOLERANCE, "gradient error {error}");
}

#[test]
fn binary_ops_with_equal_shapes() {
    let (a, b) = (randn(&[2, 3], 1), positive(&[2, 3], 2));
    check(|t| t[0].add(&t[1]), &[a.clone(), b.clone()]);
    check(|t| t[0].sub(&t[1]), &[a.clone(), b.clone()]);
    check(|t| t[0].mul(&t[1]), &[a.clone(), b.clone()]);
    check(|t| t[0].div(&t[1]), &[a, b]);
}

#[test]
fn binary_ops_broadcast_and_reduce_gradients_to_each_shape() {
    let cases: [(&[usize], &[usize]); 6] = [
        (&[2, 3], &[3]),
        (&[2, 1], &[1, 3]),
        (&[2, 3], &[]),
        (&[4, 1, 3], &[2, 1]),
        (&[3], &[2, 2, 3]),
        (&[2, 3], &[2, 1]),
    ];
    for (i, (sa, sb)) in cases.into_iter().enumerate() {
        let seed = 10 * i as u64;
        let (a, b) = (randn(sa, seed), positive(sb, seed + 1));
        check(|t| t[0].add(&t[1]), &[a.clone(), b.clone()]);
        check(|t| t[0].sub(&t[1]), &[a.clone(), b.clone()]);
        check(|t| t[0].mul(&t[1]), &[a.clone(), b.clone()]);
        check(|t| t[0].div(&t[1]), &[a.clone(), b.clone()]);
        // The reversed operand order exercises the other side's reduction.
        check(|t| t[1].div(&t[0].exp()), &[a, b]);
    }
}

#[test]
fn operator_overloads_match_the_methods() {
    let (a, b) = (randn(&[2, 2], 3), positive(&[2], 4));
    check(
        |t| &(&t[0] + &t[1]) * &(-&t[0]) / &t[1] - 2.0,
        &[a.clone(), b.clone()],
    );
    check(|t| (t[0].clone() * 3.0 + 1.0) / 2.0, &[a]);
}

#[test]
fn scalar_ops() {
    let x = positive(&[5], 5);
    check(|t| t[0].neg(), from_ref(&x));
    check(|t| t[0].add_scalar(2.5), from_ref(&x));
    check(|t| t[0].mul_scalar(-1.5), from_ref(&x));
    check(|t| t[0].powf(3.0), from_ref(&x));
    check(|t| t[0].powf(-0.5), &[x]);
}

#[test]
fn elementwise_functions() {
    let x = randn(&[3, 4], 6);
    check(|t| t[0].exp(), from_ref(&x));
    check(|t| t[0].relu(), from_ref(&x));
    check(|t| t[0].leaky_relu(0.1), from_ref(&x));
    check(|t| t[0].sigmoid(), from_ref(&x));
    check(|t| t[0].tanh(), from_ref(&x));
    check(|t| t[0].gelu(), from_ref(&x));
    check(|t| t[0].abs(), &[x]);
    let p = positive(&[3, 4], 7);
    check(|t| t[0].ln(), from_ref(&p));
    check(|t| t[0].sqrt(), &[p]);
}

#[test]
fn matmul_in_all_its_forms() {
    let cases: [(&[usize], &[usize]); 7] = [
        (&[3, 4], &[4, 2]),
        (&[4], &[4, 2]),
        (&[3, 4], &[4]),
        (&[4], &[4]),
        (&[2, 3, 4], &[4, 2]),
        (&[2, 3, 4], &[2, 4, 5]),
        (&[2, 1, 3, 4], &[3, 4, 2]),
    ];
    for (i, (sa, sb)) in cases.into_iter().enumerate() {
        let seed = 100 + 10 * i as u64;
        check(
            |t| t[0].matmul(&t[1]),
            &[randn(sa, seed), randn(sb, seed + 1)],
        );
    }
}

#[test]
fn matmul_shapes() {
    let shape =
        |a: &[usize], b: &[usize]| Tensor::zeros(a).matmul(&Tensor::zeros(b)).shape().to_vec();
    assert_eq!(shape(&[3, 4], &[4, 2]), vec![3, 2]);
    assert_eq!(shape(&[4], &[4, 2]), vec![2]);
    assert_eq!(shape(&[3, 4], &[4]), vec![3]);
    assert_eq!(shape(&[4], &[4]), Vec::<usize>::new());
    assert_eq!(shape(&[2, 1, 3, 4], &[5, 4, 2]), vec![2, 5, 3, 2]);
}

#[test]
fn shape_changes() {
    let x = randn(&[2, 3, 4], 8);
    check(|t| t[0].reshape(&[6, 4]), from_ref(&x));
    check(|t| t[0].permute(&[2, 0, 1]), from_ref(&x));
    check(|t| t[0].transpose(), from_ref(&x));
    check(|t| t[0].sum_to_shape(&[3, 1]), from_ref(&x));
    check(|t| t[0].sum_to_shape(&[]), &[x]);
    check(|t| t[0].broadcast_to(&[2, 3, 2]), &[randn(&[3, 1], 9)]);
    check(|t| t[0].broadcast_to(&[4, 3]), &[randn(&[3], 10)]);
}

#[test]
fn reductions() {
    let x = randn(&[2, 3, 4], 11);
    check(|t| t[0].sum(), from_ref(&x));
    check(|t| t[0].mean(), from_ref(&x));
    for axis in 0..3 {
        for keepdim in [false, true] {
            check(|t| t[0].sum_axis(axis, keepdim), from_ref(&x));
            check(|t| t[0].mean_axis(axis, keepdim), from_ref(&x));
            check(|t| t[0].max_axis(axis, keepdim), from_ref(&x));
        }
    }
}

#[test]
fn softmax_and_log_softmax_along_every_axis() {
    let x = randn(&[2, 3, 4], 12);
    for axis in 0..3 {
        check(|t| t[0].softmax(axis), from_ref(&x));
        check(|t| t[0].log_softmax(axis), from_ref(&x));
    }
}

#[test]
fn softmax_is_stable_for_huge_logits() {
    let x = Tensor::new(vec![1000.0, 1001.0, -1000.0, 0.0], &[2, 2]);
    let s = x.softmax(1).to_vec();
    let l = x.log_softmax(1).to_vec();
    assert!(s.iter().chain(&l).all(|v| v.is_finite()));
    assert!((s[0] + s[1] - 1.0).abs() < 1e-12);
    assert!((l[1] - (-(1.0 + (-1.0f64).exp()).ln())).abs() < 1e-12);
    assert!((l[2] + 1000.0).abs() < 1e-9);
}

#[test]
fn losses() {
    let logits = randn(&[4, 3], 13);
    check(|t| cross_entropy(&t[0], &[0, 2, 1, 2]), from_ref(&logits));
    // Cross-entropy equals the mean negative log-softmax of the targets.
    let manual = logits.log_softmax(1).to_vec();
    let expected = -(manual[0] + manual[5] + manual[7] + manual[11]) / 4.0;
    assert!((cross_entropy(&logits, &[0, 2, 1, 2]).item() - expected).abs() < 1e-12);

    let (p, y) = (randn(&[5, 2], 14), randn(&[5, 2], 15));
    check(|t| mse(&t[0], &t[1]), &[p, y]);

    let x = randn(&[6], 16);
    let targets = Tensor::rand_uniform(&[6], 0.0, 1.0, &mut Rng::new(17)).requires_grad();
    check(
        |t| binary_cross_entropy_with_logits(&t[0], &t[1]),
        &[x.clone(), targets.clone()],
    );
    // Agrees with the naive formula where that is stable.
    let naive = {
        let s = x.sigmoid();
        let y = targets.detach();
        (&y * &s.ln() + &(-&y + 1.0) * &(-&s + 1.0).ln())
            .mean()
            .neg()
    };
    let fused = binary_cross_entropy_with_logits(&x, &targets);
    assert!((naive.item() - fused.item()).abs() < 1e-12);
    let extreme = binary_cross_entropy_with_logits(
        &Tensor::vector(vec![800.0, -800.0]),
        &Tensor::vector(vec![0.0, 1.0]),
    );
    assert!((extreme.item() - 800.0).abs() < 1e-9);
}

#[test]
fn layer_norm() {
    let norm = LayerNorm::new(4);
    let mut inputs = vec![randn(&[3, 4], 18)];
    inputs.extend(norm.parameters());
    let gamma_beta = norm.parameters();
    // Perturb γ and β away from 1 and 0 so their gradients matter.
    gamma_beta[0]
        .data_mut()
        .copy_from_slice(&[1.5, 0.5, -1.0, 2.0]);
    gamma_beta[1]
        .data_mut()
        .copy_from_slice(&[0.1, -0.2, 0.3, 0.0]);
    check(|t| norm.forward(&t[0]), &inputs);
    let y = norm.forward(&inputs[0].detach());
    assert_eq!(y.shape(), &[3, 4]);
}

#[test]
fn a_small_mlp() {
    let mut rng = Rng::new(19);
    let model = Sequential::new()
        .add(Linear::new(3, 5, &mut rng))
        .add(Tanh)
        .add(Linear::new(5, 4, &mut rng));
    let x = randn(&[6, 3], 20);
    let mut inputs = vec![x];
    inputs.extend(model.parameters());
    check(
        |t| cross_entropy(&model.forward(&t[0]), &[0, 1, 2, 3, 0, 1]),
        &inputs,
    );
}

#[test]
fn reused_inputs_and_composite_expressions() {
    let x = randn(&[3], 21);
    check(|t| &(&t[0] * &t[0]) + &t[0], from_ref(&x));
    check(
        |t| {
            let h = t[0].tanh();
            (&h * &t[0]).add(&h.exp()).sum().mul(&h.mean())
        },
        &[x],
    );
}

#[test]
fn smooth_activations() {
    let x = randn(&[3, 4], 60);
    check(|t| t[0].silu(), from_ref(&x));
    check(|t| t[0].softplus(), from_ref(&x));
    check(|t| t[0].elu(0.7), &[x]);
    // Far from zero they neither overflow nor lose their limits.
    let far = Tensor::new(vec![-800.0, 800.0], &[2]);
    assert_eq!(far.silu().to_vec(), [0.0, 800.0]);
    assert_eq!(far.softplus().to_vec(), [0.0, 800.0]);
    assert_eq!(far.elu(1.0).to_vec(), [-1.0, 800.0]);
}

#[test]
fn huber_loss() {
    // Errors on both sides of delta, and gradients for the target too.
    let x = Tensor::param(vec![0.3, -2.0, 4.0, 0.1], &[4]);
    let y = Tensor::param(vec![0.0, 1.0, 0.5, 0.2], &[4]);
    check(|t| huber(&t[0], &t[1], 1.0), &[x, y]);
}

#[test]
fn gradients_stay_finite_where_the_formula_is_zero_times_infinity() {
    let x = Tensor::param(vec![0.0, 2.0], &[2]);
    x.powf(0.0).sum().backward();
    assert_eq!(x.grad().unwrap(), [0.0, 0.0]);

    let x = Tensor::param(vec![1e160, -1e160], &[2]);
    x.gelu().sum().backward();
    assert_eq!(x.grad().unwrap(), [1.0, 0.0]);
}
