//! Optimizers, modules and the high-level MLP estimators.

use rubigo_autograd::nn::{Dropout, Linear, Module, Relu, Sequential};
use rubigo_autograd::optim::{Adam, AdamW, Optimizer, Sgd, clip_grad_norm};
use rubigo_autograd::{Activation, MlpClassifier, MlpRegressor, Tensor};
use rubigo_core::{
    Dataset, Error, Fit, Matrix, ParamGuard, Predict, PredictProba, Rng, datasets, metrics,
};

/// `Σ cᵢ (xᵢ − tᵢ)²`, an ill-conditioned quadratic with minimum at `t`.
fn quadratic(x: &Tensor) -> Tensor {
    let target = Tensor::vector(vec![1.0, -2.0, 3.0]);
    let scale = Tensor::vector(vec![1.0, 5.0, 0.5]);
    x.sub(&target).powf(2.0).mul(&scale).sum()
}

fn minimise(mut optimizer: impl Optimizer, x: &Tensor, steps: usize) -> f64 {
    let start = quadratic(x).item();
    for _ in 0..steps {
        optimizer.zero_grad();
        quadratic(x).backward();
        optimizer.step();
    }
    let end = quadratic(x).item();
    assert!(end < start, "loss went from {start} to {end}");
    end
}

fn start() -> Tensor {
    Tensor::zeros(&[3]).requires_grad()
}

#[test]
fn every_optimizer_minimises_a_quadratic() {
    let x = start();
    assert!(minimise(Sgd::new(vec![x.clone()], 0.05), &x, 200) < 1e-6);
    let x = start();
    assert!(minimise(Sgd::new(vec![x.clone()], 0.02).momentum(0.9), &x, 300) < 1e-6);
    let x = start();
    let nesterov = Sgd::new(vec![x.clone()], 0.02).momentum(0.9).nesterov(true);
    assert!(minimise(nesterov, &x, 300) < 1e-6);
    let x = start();
    assert!(minimise(Adam::new(vec![x.clone()], 0.1), &x, 500) < 1e-4);
    let x = start();
    assert!(minimise(AdamW::new(vec![x.clone()], 0.1).weight_decay(0.0), &x, 500) < 1e-4);
}

#[test]
fn weight_decay_pulls_the_solution_towards_zero() {
    let plain = start();
    minimise(Sgd::new(vec![plain.clone()], 0.05), &plain, 500);
    let decayed = start();
    minimise(
        Sgd::new(vec![decayed.clone()], 0.05).weight_decay(1.0),
        &decayed,
        500,
    );
    let norm = |t: &Tensor| t.data().iter().map(|v| v * v).sum::<f64>();
    assert!(norm(&decayed) < norm(&plain));

    let w = Tensor::param(vec![10.0], &[1]);
    let mut adamw = AdamW::new(vec![w.clone()], 0.1).weight_decay(0.5);
    w.mul_scalar(0.0).sum().backward(); // zero gradient: only the decay acts
    adamw.step();
    assert!((w.item() - 10.0 * (1.0 - 0.1 * 0.5)).abs() < 1e-12);
}

#[test]
fn sgd_matches_the_textbook_update() {
    let x = Tensor::param(vec![1.0], &[1]);
    let mut opt = Sgd::new(vec![x.clone()], 0.1).momentum(0.5);
    for _ in 0..2 {
        opt.zero_grad();
        x.powf(2.0).sum().backward();
        opt.step();
    }
    // v₁ = 2, x₁ = 0.8; v₂ = 0.5·2 + 1.6 = 2.6, x₂ = 0.8 − 0.26
    assert!((x.item() - 0.54).abs() < 1e-12);
    assert_eq!(opt.learning_rate(), 0.1);
    opt.set_learning_rate(0.01);
    assert_eq!(opt.learning_rate(), 0.01);
}

#[test]
fn parameters_without_gradients_are_left_alone() {
    let (used, unused) = (
        Tensor::param(vec![1.0], &[1]),
        Tensor::param(vec![1.0], &[1]),
    );
    let mut opt = Adam::new(vec![used.clone(), unused.clone()], 0.1);
    used.sum().backward();
    opt.step();
    assert!(used.item() < 1.0);
    assert_eq!(unused.item(), 1.0);
}

#[test]
fn adam_bias_correction_counts_steps_per_parameter() {
    // `late` has no gradient in the first step. As in PyTorch, its first update must
    // still be fully bias-corrected: m̂ = g and v̂ = g², so it moves by exactly −lr·sign(g).
    for adamw in [false, true] {
        let (early, late) = (
            Tensor::scalar(0.0).requires_grad(),
            Tensor::scalar(0.0).requires_grad(),
        );
        let params = vec![early.clone(), late.clone()];
        let mut opt: Box<dyn Optimizer> = if adamw {
            Box::new(AdamW::new(params, 0.1))
        } else {
            Box::new(Adam::new(params, 0.1))
        };
        opt.zero_grad();
        early.mul_scalar(2.0).backward();
        opt.step();
        opt.zero_grad();
        late.mul_scalar(2.0).backward();
        opt.step();
        assert!(
            (late.item() + 0.1).abs() < 1e-6,
            "adamw = {adamw}: first update moved by {}",
            late.item()
        );
    }
}

#[test]
fn clipping_rescales_the_global_norm() {
    let a = Tensor::param(vec![0.0, 0.0], &[2]);
    let b = Tensor::param(vec![0.0], &[1]);
    a.mul(&Tensor::vector(vec![3.0, 0.0])).sum().backward();
    b.mul_scalar(4.0).sum().backward();
    let norm = clip_grad_norm(&[a.clone(), b.clone()], 1.0);
    assert!((norm - 5.0).abs() < 1e-12);
    let a = a.grad().unwrap();
    assert!((a[0] - 0.6).abs() < 1e-12 && a[1] == 0.0);
    assert!((b.grad().unwrap()[0] - 0.8).abs() < 1e-12);
}

#[test]
fn a_hand_built_network_learns_xor() {
    let mut rng = Rng::new(3);
    let model = Sequential::new()
        .add(Linear::new(2, 8, &mut rng))
        .add(Relu)
        .add(Linear::new(8, 1, &mut rng));
    assert_eq!(model.len(), 3);
    assert_eq!(model.num_parameters(), 2 * 8 + 8 + 8 + 1);
    let x = Tensor::new(vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], &[4, 2]);
    let y = Tensor::new(vec![0.0, 1.0, 1.0, 0.0], &[4, 1]);
    let mut opt = Adam::new(model.parameters(), 0.05);
    for _ in 0..500 {
        opt.zero_grad();
        rubigo_autograd::loss::binary_cross_entropy_with_logits(&model.forward(&x), &y).backward();
        opt.step();
    }
    let p = rubigo_autograd::no_grad(|| model.forward(&x).sigmoid()).to_vec();
    assert!(
        p[0] < 0.1 && p[1] > 0.9 && p[2] > 0.9 && p[3] < 0.1,
        "{p:?}"
    );
}

#[test]
fn dropout_trains_and_evaluates() {
    let dropout = Dropout::new(0.5, 1);
    let x = Tensor::ones(&[1000]);
    let y = dropout.forward(&x).to_vec();
    let zeros = y.iter().filter(|&&v| v == 0.0).count();
    assert!((400..600).contains(&zeros), "{zeros} zeros");
    assert!(y.iter().all(|&v| v == 0.0 || v == 2.0));
    let model = Sequential::new().add(dropout);
    model.set_training(false);
    assert_eq!(model.forward(&x).to_vec(), vec![1.0; 1000]);
}

#[test]
fn mlp_classifier_separates_the_moons() {
    let data = datasets::make_moons(300, 0.1, 7);
    let (train, test) = data.split(0.7);
    let model = MlpClassifier::params()
        .hidden(&[32, 32])
        .learning_rate(0.01)
        .epochs(150)
        .seed(1)
        .fit(&train)
        .unwrap();
    let accuracy = metrics::accuracy(test.targets(), &model.predict(test.records()));
    assert!(accuracy >= 0.95, "accuracy {accuracy}");

    let curve = model.loss_curve();
    assert!(curve.last().unwrap() < &(curve[0] / 4.0), "{curve:?}");
    assert_eq!(model.n_classes(), 2);
    assert_eq!(model.layers().len(), 3);

    let proba = model.predict_proba(test.records());
    assert_eq!(proba.shape(), (test.nsamples(), 2));
    for row in proba.iter_rows() {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
    let decision = model.decision_function(test.records());
    assert_eq!(decision.shape(), (test.nsamples(), 2));
}

#[test]
fn mlp_classifier_handles_several_classes_and_is_deterministic() {
    let data = datasets::make_blobs(150, 3, 2, 1.0, 4);
    let params = MlpClassifier::params()
        .hidden(&[16])
        .activation(Activation::Tanh)
        .learning_rate(0.01)
        .epochs(60);
    let a = params.fit(&data).unwrap();
    let b = params.fit(&data).unwrap();
    assert_eq!(a.loss_curve(), b.loss_curve());
    let accuracy = metrics::accuracy(data.targets(), &a.predict(data.records()));
    assert!(accuracy > 0.95, "accuracy {accuracy}");
}

#[test]
fn mlp_regressor_fits_a_smooth_function() {
    let mut rng = Rng::new(5);
    let x = Matrix::from_fn(400, 2, |_, _| rng.uniform(-2.0, 2.0));
    let y: Vec<f64> = x
        .iter_rows()
        .map(|r| r[0].sin() + 0.5 * r[1] * r[1] - 1.0)
        .collect();
    let data = Dataset::new(x, y);
    let (train, test) = data.split(0.75);
    let model = MlpRegressor::params()
        .hidden(&[32, 32])
        .activation(Activation::Tanh)
        .learning_rate(0.01)
        .epochs(200)
        .fit(&train)
        .unwrap();
    let r2 = metrics::r2_score(test.targets(), &model.predict(test.records()));
    assert!(r2 > 0.9, "R² {r2}");
    assert!(!model.loss_curve().is_empty());
    assert_eq!(model.layers().last().unwrap().outputs(), 1);
}

#[test]
fn params_are_checked_before_fitting() {
    let empty = Dataset::new(Matrix::zeros(0, 2), Vec::<usize>::new());
    let bad = [
        MlpClassifier::params().learning_rate(0.0),
        MlpClassifier::params().batch_size(0),
        MlpClassifier::params().hidden(&[4, 0]),
        MlpClassifier::params().epochs(0),
        MlpClassifier::params().alpha(-1.0),
        MlpClassifier::params().tol(f64::NAN),
        MlpClassifier::params().n_iter_no_change(0),
    ];
    for params in bad {
        assert!(params.check().is_err());
        assert!(matches!(
            params.fit(&empty),
            Err(Error::InvalidParameter(_))
        ));
    }
    assert!(MlpRegressor::params().check().is_ok());
    assert!(matches!(
        MlpClassifier::params().fit(&empty),
        Err(Error::EmptyDataset)
    ));
}

#[test]
fn non_finite_data_and_divergence_are_reported() {
    let x = Matrix::from_rows(&[[0.0, f64::NAN], [1.0, 1.0]]);
    let data = Dataset::new(x, vec![0, 1]);
    assert!(MlpClassifier::params().fit(&data).is_err());

    let y = Dataset::new(Matrix::from_rows(&[[1.0], [2.0]]), vec![1.0, f64::INFINITY]);
    assert!(MlpRegressor::params().fit(&y).is_err());

    let huge = Dataset::new(Matrix::from_rows(&[[1e200], [-1e200]]), vec![1e200, -1e200]);
    let result = MlpRegressor::params().hidden(&[4]).fit(&huge);
    assert!(matches!(result, Err(Error::NotConverged(_))), "{result:?}");
}

#[test]
#[should_panic(expected = "fitted on 2 features")]
fn predict_checks_the_feature_count() {
    let data = datasets::make_moons(20, 0.1, 0);
    let model = MlpClassifier::params().epochs(1).fit(&data).unwrap();
    model.predict(&Matrix::zeros(1, 3));
}
