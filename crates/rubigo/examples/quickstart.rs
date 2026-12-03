//! The code from the README's quick start.
//!
//! cargo run --release -p rubigo --example quickstart

use rubigo::autograd::nn::{Linear, Module, Relu, Sequential};
use rubigo::autograd::optim::{Adam, Optimizer};
use rubigo::autograd::{Tensor, loss};
use rubigo::datasets::make_moons;
use rubigo::metrics::accuracy;
use rubigo::prelude::*;
use rubigo::preprocessing::StandardScaler;
use rubigo::svm::Svc;

fn main() -> Result<()> {
    let data = make_moons(500, 0.2, 42);
    let (train, test) = data.train_test_split(0.25, &mut Rng::new(1));

    // Scale the features, then fit a kernel SVM; the scaler only ever sees the training data.
    let model = Pipeline::new(StandardScaler::params(), Svc::params().c(10.0)).fit(&train)?;
    let predicted = model.predict(test.records());
    println!(
        "SVM accuracy: {:.1}%",
        accuracy(test.targets(), &predicted) * 100.0
    );

    // Hyperparameters are checked before fitting.
    let err = Svc::params().c(-1.0).fit(&train).unwrap_err();
    println!("Svc with c = -1: {err}");

    // The same problem with a small network trained through autograd.
    let mut rng = Rng::new(0);
    let net = Sequential::new()
        .add(Linear::new(2, 32, &mut rng))
        .add(Relu)
        .add(Linear::new(32, 2, &mut rng));
    let mut opt = Adam::new(net.parameters(), 0.01);
    let x = Tensor::from_matrix(train.records());
    for epoch in 0..200 {
        opt.zero_grad();
        let loss = loss::cross_entropy(&net.forward(&x), train.targets());
        loss.backward();
        opt.step();
        if epoch % 50 == 0 {
            println!("epoch {epoch:>3}  loss {:.4}", loss.item());
        }
    }
    let logits = net
        .forward(&Tensor::from_matrix(test.records()))
        .to_matrix();
    let predicted: Vec<usize> = logits
        .iter_rows()
        .map(|r| usize::from(r[1] > r[0]))
        .collect();
    println!(
        "MLP accuracy: {:.1}%",
        accuracy(test.targets(), &predicted) * 100.0
    );
    Ok(())
}
